"""CPU-only H1-H3 & Phase 5-6 calibration and evaluation from Parquet."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


SIGNAL_COLUMNS: tuple[str, ...] = (
    "s_1step",
    "s_1step_w2",
    "s_1step_w3",
    "s_plan_raw",
    "s_plan_norm",
    "s_cos",
    "r_t",
    "z_norm",
    "elite_std",
    "goal_cost",
    "delta_goal_cost",
    "z_to_goal_dist",
    "z_step_delta",
)

PRIMARY_H1_SIGNALS: tuple[str, ...] = (
    "s_1step",
    "s_1step_w2",
    "s_1step_w3",
    "s_plan_raw",
    "s_plan_norm",
    "s_cos",
    "r_t",
    "elite_std",
    "goal_cost",
    "z_to_goal_dist",
)


def _episode_uid_series(df: pd.DataFrame) -> pd.Series:
    """Build a collision-free episode identifier across shards/envs."""
    env_col = df["env_name"].astype(str) if "env_name" in df.columns else "env"
    if "seed" in df.columns:
        return env_col + "::seed=" + df["seed"].astype(str)
    return env_col + "::ep=" + df["episode_idx"].astype(str)


def split_cal_test_by_seeds(
    df: pd.DataFrame,
    cal_seeds: list[int] | set[int],
    test_seeds: list[int] | set[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split step Parquet dataframe into disjoint calibration and test frames by seed."""
    cal_set = set(int(s) for s in cal_seeds)
    test_set = set(int(s) for s in test_seeds)
    overlap = cal_set & test_set
    if overlap:
        raise ValueError(f"cal_seeds and test_seeds overlap: {sorted(overlap)[:10]}")
    if "seed" not in df.columns:
        raise KeyError("Dataframe must contain a 'seed' column for seed-based splitting.")
    cal_df = df[df["seed"].isin(cal_set)].copy()
    test_df = df[df["seed"].isin(test_set)].copy()
    return cal_df, test_df


def select_clean_successes(cal_df: pd.DataFrame) -> pd.DataFrame:
    """Filter strictly to unperturbed successful episodes (D_cal^+)."""
    if "episode_success" not in cal_df.columns:
        raise KeyError("Dataframe must contain 'episode_success' column.")
    mask = cal_df["episode_success"].astype(bool)
    if "perturbation_active" in cal_df.columns:
        mask = mask & (~cal_df["perturbation_active"].astype(bool))
    out = cal_df[mask].copy()
    if out.empty:
        raise ValueError(
            "D_cal^+ (clean successes) is empty; cannot fit conformal calibration."
        )
    return out


def fit_plan_age_medians(
    cal_pos_df: pd.DataFrame, floor: float = 1e-8
) -> dict[int, float]:
    """Compute clean-success median s_plan_raw per plan_age (key -1 = global fallback)."""
    valid = cal_pos_df[np.isfinite(cal_pos_df["s_plan_raw"])]
    if valid.empty:
        return {-1: 1.0}
    global_med = max(float(valid["s_plan_raw"].median()), floor)
    medians: dict[int, float] = {-1: global_med}
    if "plan_age" in valid.columns:
        for age, grp in valid.groupby("plan_age"):
            medians[int(age)] = max(float(grp["s_plan_raw"].median()), floor)
    return medians


def add_derived_surprise_signals(
    df: pd.DataFrame,
    age_medians: dict[int, float] | None = None,
    floor: float = 1e-8,
) -> pd.DataFrame:
    """Add ``s_plan_norm`` and windowed ``s_1step_w2``, ``s_1step_w3`` columns."""
    out = df.copy()
    out["_ep_uid"] = _episode_uid_series(out)
    out = out.sort_values(["_ep_uid", "step_idx"]).reset_index(drop=True)

    # 1. Age-normalized plan surprise: s_plan_raw / q_{plan_age}^clean
    if age_medians is None:
        age_medians = {-1: 1.0}
    global_med = max(float(age_medians.get(-1, 1.0)), floor)
    if "plan_age" in out.columns:
        denom = out["plan_age"].map(
            lambda a: max(float(age_medians.get(int(a), global_med)), floor)
            if pd.notna(a)
            else global_med
        )
    else:
        denom = global_med
    out["s_plan_norm"] = np.where(
        np.isfinite(out["s_plan_raw"]),
        out["s_plan_raw"] / denom,
        np.nan,
    )

    # 2. Windowed 1-step surprise over valid macro-steps (w in {2, 3})
    for w in (2, 3):
        col = f"s_1step_w{w}"
        out[col] = np.nan
        valid_mask = np.isfinite(out["s_1step"])
        if valid_mask.any():
            rolled = (
                out.loc[valid_mask]
                .groupby("_ep_uid", sort=False)["s_1step"]
                .transform(lambda s: s.rolling(window=w, min_periods=1).mean())
            )
            out.loc[valid_mask, col] = rolled

    return out


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile at miscoverage level ``alpha``.

    Returns the ``ceil((1 - alpha) * (N + 1))``-th order statistic (1-indexed),
    capped at ``max(scores)`` when ``(1 - alpha) * (N + 1) > N``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    finite = np.asarray(scores, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    n = len(finite)
    if n == 0:
        return float("nan")
    rank = int(math.ceil((1.0 - alpha) * (n + 1)))
    rank = min(max(rank, 1), n)
    sorted_scores = np.sort(finite)
    return float(sorted_scores[rank - 1])


def _episode_summary_table(
    df: pd.DataFrame,
    signal: str,
    max_macro_step: int | None = None,
    max_step_idx: int | None = None,
) -> pd.DataFrame:
    """Reduce step records into one row per episode with failure label & signal stats."""
    work = df
    if "_ep_uid" not in work.columns:
        work = work.copy()
        work["_ep_uid"] = _episode_uid_series(work)

    sub = work
    if max_macro_step is not None and "macro_step" in sub.columns:
        sub = sub[sub["macro_step"] <= max_macro_step]
    if max_step_idx is not None:
        sub = sub[sub["step_idx"] <= max_step_idx]

    # Preserve episode universe even if a cutoff removed all finite values
    ep_meta = (
        work.groupby("_ep_uid", sort=False)
        .agg(
            seed=("seed", "first") if "seed" in work.columns else ("episode_idx", "first"),
            episode_idx=("episode_idx", "first"),
            env_name=("env_name", "first") if "env_name" in work.columns else ("_ep_uid", "first"),
            episode_success=("episode_success", "first"),
            ep_len=("step_idx", "count"),
            max_step=("step_idx", "max"),
        )
        .reset_index()
    )

    if sub.empty or signal not in sub.columns:
        ep_meta["score"] = np.nan
        ep_meta["y_fail"] = (~ep_meta["episode_success"].astype(bool)).astype(int)
        return ep_meta

    sig_stats = (
        sub.groupby("_ep_uid", sort=False)[signal]
        .agg(score=lambda s: float(np.nanmax(s)) if np.isfinite(s).any() else np.nan)
        .reset_index()
    )
    merged = ep_meta.merge(sig_stats, on="_ep_uid", how="left")
    merged["y_fail"] = (~merged["episode_success"].astype(bool)).astype(int)
    return merged


def calibrate_global_threshold(
    cal_pos_df: pd.DataFrame, signal: str, alpha: float
) -> dict[str, Any]:
    """Calibrate split-conformal global episode-max threshold on D_cal^+."""
    ep_df = _episode_summary_table(cal_pos_df, signal)
    scores = ep_df["score"].to_numpy(dtype=np.float64)
    finite = scores[np.isfinite(scores)]
    eta = conformal_quantile(finite, alpha)
    return {
        "signal": signal,
        "alpha": float(alpha),
        "n_cal_pos": int(len(finite)),
        "eta": float(eta),
    }


def calibrate_time_varying_band(
    cal_pos_df: pd.DataFrame,
    signal: str,
    alpha: float,
    min_bin_count: int = 25,
) -> dict[str, Any]:
    """Calibrate trajectory-level time-varying CP band on D_cal^+.

    Deduplicates step-dense signals to one value per (episode, macro_step) so
    5x env-step logging does not defeat ``min_bin_count``, pools late macro-steps
    with fewer than ``min_bin_count`` active clean-success episodes into a tail
    bin, and calibrates a leave-one-episode-out standardized trajectory-max
    multiplier so episode-level false-alarm rate targets ``alpha``.
    """
    if "macro_step" not in cal_pos_df.columns:
        raise KeyError("Dataframe must contain 'macro_step' for time-varying CP band.")

    work = cal_pos_df
    if "_ep_uid" not in work.columns:
        work = work.copy()
        work["_ep_uid"] = _episode_uid_series(work)

    valid = work[np.isfinite(work[signal])].copy()
    if valid.empty:
        return {
            "signal": signal,
            "alpha": float(alpha),
            "min_bin_count": int(min_bin_count),
            "tail_start_macro_step": None,
            "thresholds_by_macro_step": {},
            "tail_threshold": float("nan"),
            "tail_bin_count": 0,
            "bin_counts": {},
            "q_traj": float("nan"),
        }

    # 1. Deduplicate to one score per (episode, macro_step) using macro-step max.
    ep_macro = (
        valid.groupby(["_ep_uid", "macro_step"], sort=False)[signal]
        .max()
        .reset_index()
    )

    # 2. Count unique active clean-success episodes per macro_step and pool tail.
    counts = ep_macro.groupby("macro_step")["_ep_uid"].nunique().sort_index()
    tail_start: int | None = None
    for m_step, cnt in counts.items():
        if int(cnt) < min_bin_count:
            tail_start = int(m_step)
            break

    ep_macro["_bin"] = np.where(
        (tail_start is not None) & (ep_macro["macro_step"] >= tail_start),
        -1,
        ep_macro["macro_step"].astype(int),
    )

    # 3. Compute per-bin mean and std with a safe scale floor.
    all_vals = ep_macro[signal].to_numpy(dtype=np.float64)
    global_std = float(np.std(all_vals))
    scale_floor = (
        max(1e-6, 0.05 * global_std)
        if np.isfinite(global_std) and global_std > 0
        else 1e-6
    )

    bin_stats: dict[int, tuple[float, float, int]] = {}
    for b_id, grp in ep_macro.groupby("_bin", sort=True):
        vals = grp[signal].to_numpy(dtype=np.float64)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else global_std
        if not np.isfinite(sd) or sd < scale_floor:
            sd = scale_floor
        bin_stats[int(b_id)] = (mu, sd, int(len(vals)))

    ep_uids = ep_macro["_ep_uid"].unique()
    if len(ep_uids) < 2:
        thresholds: dict[int, float] = {}
        bin_counts: dict[int, int] = {}
        tail_threshold = float("nan")
        tail_count = 0
        for b_id, grp in ep_macro.groupby("_bin", sort=True):
            q_val = conformal_quantile(grp[signal].to_numpy(dtype=np.float64), alpha)
            if int(b_id) == -1:
                tail_threshold = q_val
                tail_count = int(len(grp))
            else:
                thresholds[int(b_id)] = q_val
                bin_counts[int(b_id)] = int(len(grp))
        return {
            "signal": signal,
            "alpha": float(alpha),
            "min_bin_count": int(min_bin_count),
            "tail_start_macro_step": tail_start,
            "thresholds_by_macro_step": thresholds,
            "tail_threshold": float(tail_threshold),
            "tail_bin_count": tail_count,
            "bin_counts": bin_counts,
            "q_traj": float("nan"),
        }

    # 4. Leave-one-episode-out standardized trajectory maxima for trajectory-level CP.
    bin_n: dict[int, int] = {}
    bin_sum: dict[int, float] = {}
    bin_sq: dict[int, float] = {}
    for b_id, grp in ep_macro.groupby("_bin", sort=False):
        vals = grp[signal].to_numpy(dtype=np.float64)
        bin_n[int(b_id)] = int(len(vals))
        bin_sum[int(b_id)] = float(np.sum(vals))
        bin_sq[int(b_id)] = float(np.sum(vals * vals))

    traj_max_scores: list[float] = []
    for _, ep_grp in ep_macro.groupby("_ep_uid", sort=False):
        ep_z_scores: list[float] = []
        for b_id, b_ep in ep_grp.groupby("_bin", sort=False):
            b_int = int(b_id)
            ev = b_ep[signal].to_numpy(dtype=np.float64)
            rem_n = bin_n[b_int] - len(ev)
            if rem_n >= 2:
                rem_sum = bin_sum[b_int] - float(np.sum(ev))
                rem_sq = bin_sq[b_int] - float(np.sum(ev * ev))
                mu_loo = rem_sum / rem_n
                var_loo = max((rem_sq - rem_n * mu_loo * mu_loo) / (rem_n - 1), 0.0)
                sd_loo = max(math.sqrt(var_loo), scale_floor)
            else:
                mu_loo, sd_loo, _ = bin_stats[b_int]
            ep_z_scores.extend(((ev - mu_loo) / sd_loo).tolist())
        if ep_z_scores:
            traj_max_scores.append(float(np.max(ep_z_scores)))

    q_traj = conformal_quantile(np.asarray(traj_max_scores, dtype=np.float64), alpha)

    thresholds = {}
    bin_counts = {}
    tail_threshold = float("nan")
    tail_count = 0
    for b_id, (mu, sd, cnt) in bin_stats.items():
        thr = float(mu + q_traj * sd)
        if b_id == -1:
            tail_threshold = thr
            tail_count = cnt
        else:
            thresholds[b_id] = thr
            bin_counts[b_id] = cnt

    return {
        "signal": signal,
        "alpha": float(alpha),
        "min_bin_count": int(min_bin_count),
        "tail_start_macro_step": tail_start,
        "thresholds_by_macro_step": thresholds,
        "tail_threshold": float(tail_threshold),
        "tail_bin_count": tail_count,
        "bin_counts": bin_counts,
        "q_traj": float(q_traj),
    }


def _compute_binary_metrics_from_ep_arrays(
    y_fail: np.ndarray,
    scores: np.ndarray,
    alarms: np.ndarray,
    dt_norm: np.ndarray,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, Precision, TPR, FPR, DT, and TWA for episode arrays."""
    valid_score = np.isfinite(scores)
    if valid_score.sum() >= 2 and len(np.unique(y_fail[valid_score])) == 2:
        auroc = float(roc_auc_score(y_fail[valid_score], scores[valid_score]))
        auprc = float(average_precision_score(y_fail[valid_score], scores[valid_score]))
    else:
        auroc = float("nan")
        auprc = float("nan")

    fail_mask = y_fail == 1
    succ_mask = y_fail == 0

    tp = int(np.sum(alarms & fail_mask))
    fp = int(np.sum(alarms & succ_mask))
    fn = int(np.sum((~alarms) & fail_mask))
    tn = int(np.sum((~alarms) & succ_mask))

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")

    detected_fail = alarms & fail_mask
    dt_detected_mean = (
        float(np.mean(dt_norm[detected_fail])) if detected_fail.any() else float("nan")
    )
    dt_all_fail = np.where(detected_fail, dt_norm, 1.0)
    dt_all_fail_mean = float(np.mean(dt_all_fail[fail_mask])) if fail_mask.any() else float("nan")

    # Time-Weighted Accuracy: fail gets (1 - DT) if alarmed else 0; succ gets 1 if not alarmed else 0
    twa_per_ep = np.where(
        fail_mask,
        np.where(alarms, np.clip(1.0 - dt_norm, 0.0, 1.0), 0.0),
        np.where(~alarms, 1.0, 0.0),
    )
    twa = float(np.mean(twa_per_ep)) if len(twa_per_ep) > 0 else float("nan")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "dt_detected_mean": dt_detected_mean,
        "dt_all_fail_mean": dt_all_fail_mean,
        "twa": twa,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def _evaluate_episode_alarms(
    df: pd.DataFrame,
    signal: str,
    eta: float | None = None,
    band: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute per-episode max score, alarm boolean, t_alarm, T, and DT = t_alarm / T."""
    work = df if "_ep_uid" in df.columns else add_derived_surprise_signals(df)
    ep_df = _episode_summary_table(work, signal)

    alarm_list: list[bool] = []
    dt_list: list[float] = []
    t_alarm_list: list[float] = []

    use_band = band is not None
    thr_map = band.get("thresholds_by_macro_step", {}) if band else {}
    tail_start = band.get("tail_start_macro_step") if band else None
    tail_thr = band.get("tail_threshold", float("nan")) if band else float("nan")

    grouped = {uid: grp for uid, grp in work.groupby("_ep_uid", sort=False)}
    for _, row in ep_df.iterrows():
        grp = grouped[row["_ep_uid"]].sort_values("step_idx")
        vals = grp[signal].to_numpy(dtype=np.float64)
        steps = grp["step_idx"].to_numpy(dtype=np.float64)
        t_total = max(float(steps[-1]) if len(steps) > 0 else 1.0, 1.0)

        if use_band and "macro_step" in grp.columns:
            msteps = grp["macro_step"].to_numpy(dtype=np.int64)
            thrs = np.array(
                [
                    tail_thr
                    if (tail_start is not None and int(ms) >= tail_start)
                    else thr_map.get(int(ms), tail_thr)
                    for ms in msteps
                ],
                dtype=np.float64,
            )
            hit = np.isfinite(vals) & np.isfinite(thrs) & (vals > thrs)
        elif eta is not None and np.isfinite(eta):
            hit = np.isfinite(vals) & (vals > eta)
        else:
            hit = np.zeros(len(vals), dtype=bool)

        if hit.any():
            first_idx = int(np.argmax(hit))
            t_alarm = float(steps[first_idx])
            alarm_list.append(True)
            t_alarm_list.append(t_alarm)
            dt_list.append(min(max(t_alarm / t_total, 0.0), 1.0))
        else:
            alarm_list.append(False)
            t_alarm_list.append(float("nan"))
            dt_list.append(1.0)

    ep_df["alarm"] = np.array(alarm_list, dtype=bool)
    ep_df["t_alarm"] = np.array(t_alarm_list, dtype=np.float64)
    ep_df["dt_norm"] = np.array(dt_list, dtype=np.float64)
    return ep_df


def paired_bootstrap_ci(
    y_fail: np.ndarray,
    scores: np.ndarray,
    alarms: np.ndarray,
    dt_norm: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 1,000 paired episode-level bootstrap 95% CIs."""
    n = len(y_fail)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    metrics_keys = ("auroc", "auprc", "tpr", "fpr", "precision", "dt_detected_mean", "twa")
    samples: dict[str, list[float]] = {k: [] for k in metrics_keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = _compute_binary_metrics_from_ep_arrays(
            y_fail[idx], scores[idx], alarms[idx], dt_norm[idx]
        )
        for k in metrics_keys:
            if np.isfinite(m[k]):
                samples[k].append(m[k])

    cis: dict[str, dict[str, float]] = {}
    for k, vals in samples.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            cis[k] = {
                "ci_low": float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
                "n_valid_boot": int(len(arr)),
            }
        else:
            cis[k] = {"ci_low": float("nan"), "ci_high": float("nan"), "n_valid_boot": 0}
    return cis


def evaluate_signal_h1(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    signal: str,
    *,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_boot: int = 1000,
    boot_seed: int = 42,
    early_macro_cutoffs: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[str, Any]:
    """Run full Phase 2 H1 calibration + test evaluation for one signal."""
    cal_pos_raw = select_clean_successes(cal_df)
    age_medians = fit_plan_age_medians(cal_pos_raw)
    cal_pos = add_derived_surprise_signals(cal_pos_raw, age_medians=age_medians)
    test_work = add_derived_surprise_signals(test_df, age_medians=age_medians)

    result: dict[str, Any] = {
        "signal": signal,
        "n_cal_pos_episodes": int(cal_pos["_ep_uid"].nunique()),
        "n_test_episodes": int(test_work["_ep_uid"].nunique()),
        "early_auroc": {},
        "global_cp": {},
        "time_varying_cp": {},
    }

    # Length-matched early-step AUROCs (free of episode length bias)
    for m_cut in early_macro_cutoffs:
        early_ep = _episode_summary_table(test_work, signal, max_macro_step=m_cut)
        y_e = early_ep["y_fail"].to_numpy(dtype=int)
        s_e = early_ep["score"].to_numpy(dtype=np.float64)
        valid = np.isfinite(s_e)
        if valid.sum() >= 2 and len(np.unique(y_e[valid])) == 2:
            auroc_e = float(roc_auc_score(y_e[valid], s_e[valid]))
        else:
            auroc_e = float("nan")
        result["early_auroc"][f"macro_step_le_{m_cut}"] = auroc_e

    # Calibrate & evaluate at each alpha for both global eta_alpha and time-varying eta_{alpha,t}
    for alpha in alphas:
        alpha_key = f"alpha_{alpha:.2f}"
        g_cal = calibrate_global_threshold(cal_pos, signal, alpha)
        g_ep = _evaluate_episode_alarms(test_work, signal, eta=g_cal["eta"])
        y_g = g_ep["y_fail"].to_numpy(dtype=int)
        s_g = g_ep["score"].to_numpy(dtype=np.float64)
        a_g = g_ep["alarm"].to_numpy(dtype=bool)
        dt_g = g_ep["dt_norm"].to_numpy(dtype=np.float64)
        g_metrics = _compute_binary_metrics_from_ep_arrays(y_g, s_g, a_g, dt_g)
        g_cis = paired_bootstrap_ci(y_g, s_g, a_g, dt_g, n_boot=n_boot, seed=boot_seed)
        result["global_cp"][alpha_key] = {
            **g_cal,
            **g_metrics,
            "bootstrap_ci_95": g_cis,
        }

        tv_cal = calibrate_time_varying_band(cal_pos, signal, alpha, min_bin_count=25)
        tv_ep = _evaluate_episode_alarms(test_work, signal, band=tv_cal)
        y_tv = tv_ep["y_fail"].to_numpy(dtype=int)
        s_tv = tv_ep["score"].to_numpy(dtype=np.float64)
        a_tv = tv_ep["alarm"].to_numpy(dtype=bool)
        dt_tv = tv_ep["dt_norm"].to_numpy(dtype=np.float64)
        tv_metrics = _compute_binary_metrics_from_ep_arrays(y_tv, s_tv, a_tv, dt_tv)
        tv_cis = paired_bootstrap_ci(y_tv, s_tv, a_tv, dt_tv, n_boot=n_boot, seed=boot_seed)
        result["time_varying_cp"][alpha_key] = {
            "signal": signal,
            "alpha": float(alpha),
            "tail_start_macro_step": tv_cal["tail_start_macro_step"],
            "tail_threshold": tv_cal["tail_threshold"],
            "tail_bin_count": tv_cal.get("tail_bin_count", 0),
            "q_traj": tv_cal.get("q_traj", float("nan")),
            "thresholds_by_macro_step": {
                str(k): v for k, v in tv_cal["thresholds_by_macro_step"].items()
            },
            **tv_metrics,
            "bootstrap_ci_95": tv_cis,
        }

    return result


def evaluate_all_signals_h1(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    signals: tuple[str, ...] = PRIMARY_H1_SIGNALS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_boot: int = 1000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate all H1 signals with paired bootstrap CIs."""
    present = [s for s in signals if s in cal_df.columns or s in ("s_plan_norm", "s_1step_w2", "s_1step_w3")]
    per_signal = {
        sig: evaluate_signal_h1(
            cal_df,
            test_df,
            sig,
            alphas=alphas,
            n_boot=n_boot,
            boot_seed=boot_seed,
        )
        for sig in present
    }
    return {"signals": per_signal}


def audit_qualitative_cases(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    signal: str = "s_plan_norm",
    alpha: float = 0.05,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Return top-K TP failures, FN failures (horizon-myopia cases), and FP successes."""
    cal_pos_raw = select_clean_successes(cal_df)
    age_medians = fit_plan_age_medians(cal_pos_raw)
    cal_pos = add_derived_surprise_signals(cal_pos_raw, age_medians=age_medians)
    test_work = add_derived_surprise_signals(test_df, age_medians=age_medians)

    cal_res = calibrate_global_threshold(cal_pos, signal, alpha)
    ep_df = _evaluate_episode_alarms(test_work, signal, eta=cal_res["eta"])

    # Attach auxiliary s_1step_max and goal_cost_last/max to identify myopia vs dynamics slip
    aux_rows: list[dict[str, Any]] = []
    grouped = {uid: grp for uid, grp in test_work.groupby("_ep_uid", sort=False)}
    for _, row in ep_df.iterrows():
        grp = grouped[row["_ep_uid"]].sort_values("step_idx")
        s1_vals = grp["s_1step"].to_numpy(dtype=np.float64) if "s_1step" in grp else np.array([np.nan])
        gc_vals = grp["goal_cost"].to_numpy(dtype=np.float64) if "goal_cost" in grp else np.array([np.nan])
        finite_s1 = s1_vals[np.isfinite(s1_vals)]
        finite_gc = gc_vals[np.isfinite(gc_vals)]
        aux_rows.append(
            {
                "_ep_uid": row["_ep_uid"],
                "s_1step_max": float(np.max(finite_s1)) if len(finite_s1) else float("nan"),
                "goal_cost_first": float(finite_gc[0]) if len(finite_gc) else float("nan"),
                "goal_cost_last": float(finite_gc[-1]) if len(finite_gc) else float("nan"),
            }
        )
    ep_df = ep_df.merge(pd.DataFrame(aux_rows), on="_ep_uid", how="left")

    tp_df = ep_df[(ep_df["y_fail"] == 1) & ep_df["alarm"]].sort_values("score", ascending=False).head(top_k)
    # FN failures: missed by signal, ranked by low s_1step_max + high goal_cost_last (horizon myopia)
    fn_df = ep_df[(ep_df["y_fail"] == 1) & (~ep_df["alarm"])].copy()
    fn_df["_myopia_rank"] = fn_df["s_1step_max"].fillna(0.0) - 0.1 * fn_df["goal_cost_last"].fillna(0.0)
    fn_df = fn_df.sort_values("_myopia_rank", ascending=True).head(top_k)
    fp_df = ep_df[(ep_df["y_fail"] == 0) & ep_df["alarm"]].sort_values("score", ascending=False).head(top_k)

    cols = [
        "_ep_uid",
        "seed",
        "episode_idx",
        "env_name",
        "episode_success",
        "score",
        "s_1step_max",
        "goal_cost_first",
        "goal_cost_last",
        "alarm",
        "t_alarm",
        "dt_norm",
    ]
    keep_cols = [c for c in cols if c in ep_df.columns]
    return {
        "eta": float(cal_res["eta"]),
        "tp_failures": tp_df[keep_cols].to_dict(orient="records"),
        "fn_failures_myopia": fn_df[keep_cols].to_dict(orient="records"),
        "fp_successes": fp_df[keep_cols].to_dict(orient="records"),
    }


H2_SIGNALS: tuple[str, ...] = (
    "s_1step",
    "s_plan_norm",
    "s_cos",
    "r_t",
    "elite_std",
    "goal_cost",
)

H2_GEOMETRY_COLS: tuple[str, ...] = (
    "s_1step",
    "s_plan_norm",
    "s_cos",
    "r_t",
    "z_norm",
    "elite_std",
    "goal_cost",
)


def _episode_success_rate(df: pd.DataFrame) -> tuple[float, int, int, int]:
    """Return ``(sr_pct, n_episodes, n_success, n_fail)`` over unique episodes."""
    work = df if "_ep_uid" in df.columns else df.assign(_ep_uid=_episode_uid_series(df))
    ep_succ = (
        work.groupby("_ep_uid", sort=False)["episode_success"]
        .first()
        .astype(bool)
    )
    n_ep = int(len(ep_succ))
    n_succ = int(ep_succ.sum())
    n_fail = n_ep - n_succ
    sr_pct = float(n_succ / n_ep * 100.0) if n_ep > 0 else float("nan")
    return sr_pct, n_ep, n_succ, n_fail


def _compute_latent_geometry_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize mean/peak surprise & latent geometry overall and by perturbation_active."""
    stats: dict[str, Any] = {}
    has_perturb = "perturbation_active" in df.columns
    active_mask = (
        df["perturbation_active"].astype(bool)
        if has_perturb
        else pd.Series(False, index=df.index)
    )

    def _agg_slice(sub: pd.DataFrame, prefix: str) -> None:
        for col in H2_GEOMETRY_COLS:
            if col not in sub.columns:
                stats[f"{prefix}mean_{col}"] = float("nan")
                stats[f"{prefix}peak_{col}"] = float("nan")
                continue
            vals = sub[col].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            stats[f"{prefix}mean_{col}"] = (
                float(np.mean(finite)) if len(finite) else float("nan")
            )
            stats[f"{prefix}peak_{col}"] = (
                float(np.max(finite)) if len(finite) else float("nan")
            )

    _agg_slice(df, "")
    stats["n_steps_total"] = int(len(df))
    stats["n_steps_active"] = int(active_mask.sum()) if has_perturb else 0
    _agg_slice(df[active_mask], "active_")
    _agg_slice(df[~active_mask], "inactive_")
    return stats


def fit_frozen_h2_calibration(
    clean_cal_df: pd.DataFrame,
    *,
    signals: tuple[str, ...] = H2_SIGNALS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    min_bin_count: int = 25,
) -> dict[str, Any]:
    """Fit age medians, global CP thresholds, and time-varying CP bands strictly on D_cal^+."""
    cal_pos_raw = select_clean_successes(clean_cal_df)
    age_medians = fit_plan_age_medians(cal_pos_raw)
    cal_pos = add_derived_surprise_signals(cal_pos_raw, age_medians=age_medians)

    present = [s for s in signals if s in cal_pos.columns]
    global_cal: dict[str, dict[str, dict[str, Any]]] = {}
    tv_cal: dict[str, dict[str, dict[str, Any]]] = {}

    for sig in present:
        global_cal[sig] = {}
        tv_cal[sig] = {}
        for alpha in alphas:
            akey = f"alpha_{alpha:.2f}"
            global_cal[sig][akey] = calibrate_global_threshold(cal_pos, sig, alpha)
            tv_cal[sig][akey] = calibrate_time_varying_band(
                cal_pos, sig, alpha, min_bin_count=min_bin_count
            )

    return {
        "n_cal_pos_episodes": int(cal_pos["_ep_uid"].nunique()),
        "age_medians": {int(k): float(v) for k, v in age_medians.items()},
        "signals": present,
        "alphas": [float(a) for a in alphas],
        "global_cp": global_cal,
        "time_varying_cp": tv_cal,
    }


def evaluate_h2_condition(
    clean_cal_df: pd.DataFrame,
    clean_test_df: pd.DataFrame | None,
    dist_df: pd.DataFrame,
    condition_name: str,
    *,
    signals: tuple[str, ...] = H2_SIGNALS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_boot: int = 1000,
    boot_seed: int = 42,
    frozen_cal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a distracted condition using frozen Phase 2 thresholds from D_cal^+."""
    frozen = frozen_cal or fit_frozen_h2_calibration(
        clean_cal_df, signals=signals, alphas=alphas
    )
    age_medians = frozen["age_medians"]

    clean_sr_pct = float("nan")
    if clean_test_df is not None and not clean_test_df.empty:
        clean_sr_pct, _, _, _ = _episode_success_rate(clean_test_df)

    dist_work = add_derived_surprise_signals(dist_df, age_medians=age_medians)
    plan_sr_pct, n_ep, n_succ, n_fail = _episode_success_rate(dist_work)
    sr_drop_pp = (
        float(clean_sr_pct - plan_sr_pct) if np.isfinite(clean_sr_pct) else float("nan")
    )

    per_signal: dict[str, Any] = {}
    for sig in frozen["signals"]:
        if sig not in dist_work.columns:
            continue
        sig_res: dict[str, Any] = {"global_cp": {}, "time_varying_cp": {}}
        for alpha in alphas:
            akey = f"alpha_{alpha:.2f}"
            g_cal = frozen["global_cp"][sig][akey]
            g_ep = _evaluate_episode_alarms(dist_work, sig, eta=g_cal["eta"])
            y_g = g_ep["y_fail"].to_numpy(dtype=int)
            s_g = g_ep["score"].to_numpy(dtype=np.float64)
            a_g = g_ep["alarm"].to_numpy(dtype=bool)
            dt_g = g_ep["dt_norm"].to_numpy(dtype=np.float64)
            g_m = _compute_binary_metrics_from_ep_arrays(y_g, s_g, a_g, dt_g)
            succ_mask_g = y_g == 0
            benign_fpr_g = (
                float(np.mean(a_g[succ_mask_g])) if succ_mask_g.any() else float("nan")
            )
            g_cis = (
                paired_bootstrap_ci(y_g, s_g, a_g, dt_g, n_boot=n_boot, seed=boot_seed)
                if n_boot > 0
                else {}
            )
            sig_res["global_cp"][akey] = {
                **g_cal,
                **g_m,
                "benign_ood_fpr": benign_fpr_g,
                "n_benign_ood_successes": int(succ_mask_g.sum()),
                "bootstrap_ci_95": g_cis,
            }

            tv_cal = frozen["time_varying_cp"][sig][akey]
            tv_ep = _evaluate_episode_alarms(dist_work, sig, band=tv_cal)
            y_tv = tv_ep["y_fail"].to_numpy(dtype=int)
            s_tv = tv_ep["score"].to_numpy(dtype=np.float64)
            a_tv = tv_ep["alarm"].to_numpy(dtype=bool)
            dt_tv = tv_ep["dt_norm"].to_numpy(dtype=np.float64)
            tv_m = _compute_binary_metrics_from_ep_arrays(y_tv, s_tv, a_tv, dt_tv)
            succ_mask_tv = y_tv == 0
            benign_fpr_tv = (
                float(np.mean(a_tv[succ_mask_tv]))
                if succ_mask_tv.any()
                else float("nan")
            )
            tv_cis = (
                paired_bootstrap_ci(
                    y_tv, s_tv, a_tv, dt_tv, n_boot=n_boot, seed=boot_seed
                )
                if n_boot > 0
                else {}
            )
            sig_res["time_varying_cp"][akey] = {
                "signal": sig,
                "alpha": float(alpha),
                "tail_start_macro_step": tv_cal["tail_start_macro_step"],
                "tail_threshold": tv_cal["tail_threshold"],
                "q_traj": tv_cal.get("q_traj", float("nan")),
                **tv_m,
                "benign_ood_fpr": benign_fpr_tv,
                "n_benign_ood_successes": int(succ_mask_tv.sum()),
                "bootstrap_ci_95": tv_cis,
            }
        per_signal[sig] = sig_res

    return {
        "condition": condition_name,
        "n_episodes": n_ep,
        "n_success": n_succ,
        "n_fail": n_fail,
        "clean_sr_pct": clean_sr_pct,
        "plan_sr_pct": plan_sr_pct,
        "sr_drop_pp": sr_drop_pp,
        "n_cal_pos_episodes": frozen["n_cal_pos_episodes"],
        "age_medians": age_medians,
        "latent_geometry": _compute_latent_geometry_stats(dist_work),
        "signals": per_signal,
    }


def evaluate_h2_suite(
    clean_cal_df: pd.DataFrame,
    clean_test_df: pd.DataFrame | None,
    condition_dfs: dict[str, pd.DataFrame],
    *,
    env_label: str = "env",
    signals: tuple[str, ...] = H2_SIGNALS,
    alphas: tuple[float, ...] = (0.05, 0.10),
    n_boot: int = 1000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Run frozen H2 evaluation across clean reference and all distractor conditions."""
    frozen = fit_frozen_h2_calibration(
        clean_cal_df, signals=signals, alphas=alphas
    )
    clean_ref = None
    if clean_test_df is not None and not clean_test_df.empty:
        clean_ref = evaluate_h2_condition(
            clean_cal_df,
            clean_test_df,
            clean_test_df,
            "clean",
            signals=signals,
            alphas=alphas,
            n_boot=n_boot,
            boot_seed=boot_seed,
            frozen_cal=frozen,
        )

    cond_results: dict[str, Any] = {}
    for cond_name, dist_df in condition_dfs.items():
        cond_results[cond_name] = evaluate_h2_condition(
            clean_cal_df,
            clean_test_df,
            dist_df,
            cond_name,
            signals=signals,
            alphas=alphas,
            n_boot=n_boot,
            boot_seed=boot_seed,
            frozen_cal=frozen,
        )

    return {
        "env_label": env_label,
        "frozen_calibration": frozen,
        "clean_reference": clean_ref,
        "conditions": cond_results,
    }


def build_ledger_c_rows(
    h2_suite_res: dict[str, Any],
    *,
    alpha: float = 0.05,
    signals: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Flatten ``evaluate_h2_suite`` results into Ledger C rows."""
    env_label = h2_suite_res.get("env_label", "env")
    akey = f"alpha_{alpha:.2f}"
    entries: list[tuple[str, dict[str, Any]]] = []
    if h2_suite_res.get("clean_reference") is not None:
        entries.append(("clean", h2_suite_res["clean_reference"]))
    for cname, cres in h2_suite_res.get("conditions", {}).items():
        entries.append((cname, cres))

    rows: list[dict[str, Any]] = []
    for cname, cres in entries:
        geom = cres.get("latent_geometry", {})
        sig_dict = cres.get("signals", {})
        target_sigs = signals or tuple(sig_dict.keys())
        for sig in target_sigs:
            if sig not in sig_dict:
                continue
            g = sig_dict[sig].get("global_cp", {}).get(akey, {})
            tv = sig_dict[sig].get("time_varying_cp", {}).get(akey, {})
            rows.append(
                {
                    "env": env_label,
                    "condition": cname,
                    "signal": sig,
                    "alpha": float(alpha),
                    "n_episodes": cres.get("n_episodes", 0),
                    "plan_sr_pct": cres.get("plan_sr_pct", float("nan")),
                    "sr_drop_pp": cres.get("sr_drop_pp", float("nan")),
                    "eta_frozen": g.get("eta", float("nan")),
                    "auroc": g.get("auroc", float("nan")),
                    "auprc": g.get("auprc", float("nan")),
                    "precision": g.get("precision", float("nan")),
                    "tpr": g.get("tpr", float("nan")),
                    "fpr": g.get("fpr", float("nan")),
                    "benign_ood_fpr": g.get("benign_ood_fpr", float("nan")),
                    "n_benign_ood_successes": g.get("n_benign_ood_successes", 0),
                    "dt": g.get("dt_detected_mean", float("nan")),
                    "twa": g.get("twa", float("nan")),
                    "tv_tpr": tv.get("tpr", float("nan")),
                    "tv_benign_ood_fpr": tv.get("benign_ood_fpr", float("nan")),
                    "mean_s_1step": geom.get("mean_s_1step", float("nan")),
                    "mean_s_cos": geom.get("mean_s_cos", float("nan")),
                    "mean_r_t": geom.get("mean_r_t", float("nan")),
                    "mean_z_norm": geom.get("mean_z_norm", float("nan")),
                    "active_mean_s_1step": geom.get("active_mean_s_1step", float("nan")),
                    "active_mean_s_cos": geom.get("active_mean_s_cos", float("nan")),
                    "active_mean_r_t": geom.get("active_mean_r_t", float("nan")),
                    "inactive_mean_s_1step": geom.get("inactive_mean_s_1step", float("nan")),
                }
            )
    return rows


def compute_aucsc(
    cem_calls: list[float] | np.ndarray,
    sr_pcts: list[float] | np.ndarray,
    *,
    budget_min: float | None = None,
    budget_max: float | None = None,
    normalize_by_span: bool = True,
) -> float:
    """Compute span-normalized trapezoidal AUCSC over mean N_CEM.

    X-axis ``mean_cem_calls`` is sorted and normalized using ``[budget_min,
    budget_max]`` (or ``[min(x), max(x)]``). Duplicate x values are averaged
    before integration. When ``normalize_by_span=True``, returns the mean
    success rate in ``[0, 100]`` over the strategy's covered compute range so
    narrow-budget sweeps are not artificially penalized.
    """
    x = np.asarray(cem_calls, dtype=np.float64)
    y = np.asarray(sr_pcts, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) == 0:
        return float("nan")
    if len(x) == 1:
        return float(y[0])

    # Aggregate duplicate x points by mean SR and sort ascending
    uniq_x = np.unique(x)
    uniq_y = np.array([float(np.mean(y[x == xv])) for xv in uniq_x], dtype=np.float64)
    if len(uniq_x) == 1:
        return float(uniq_y[0])

    x_lo = float(budget_min) if budget_min is not None else float(uniq_x[0])
    x_hi = float(budget_max) if budget_max is not None else float(uniq_x[-1])
    span = max(x_hi - x_lo, 1e-9)
    x_norm = (uniq_x - x_lo) / span
    raw_area = float(np.trapezoid(uniq_y, x_norm))
    norm_span = max(float(x_norm[-1] - x_norm[0]), 1e-9)
    return float(raw_area / norm_span) if normalize_by_span else raw_area


def interpolate_frontier_sr(
    frontier_points: list[tuple[float, float]] | np.ndarray,
    target_cem: float,
) -> float:
    """Linearly interpolate a Pareto frontier ``[(mean_cem, sr_pct), ...]`` at ``target_cem``."""
    pts = np.asarray(frontier_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 2:
        return float("nan")
    valid = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    pts = pts[valid]
    if len(pts) == 0 or not np.isfinite(target_cem):
        return float("nan")

    order = np.argsort(pts[:, 0])
    xs = pts[order, 0]
    ys = pts[order, 1]
    uniq_x = np.unique(xs)
    uniq_y = np.array([float(np.mean(ys[xs == xv])) for xv in uniq_x], dtype=np.float64)
    return float(np.interp(float(target_cem), uniq_x, uniq_y))


def paired_bootstrap_delta(
    ep_succ_a: list[bool] | np.ndarray,
    ep_succ_b: list[bool] | np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired episode-level bootstrap 95% CI for ``SR(A) - SR(B)`` in pp."""
    a = np.asarray(ep_succ_a, dtype=np.float64)
    b = np.asarray(ep_succ_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Paired arrays must have equal length, got {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return {
            "delta_sr_pp": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_episodes": 0,
        }

    diff = (a - b) * 100.0
    delta_obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        samp = rng.integers(0, n, size=n)
        boot_deltas[idx] = float(np.mean(diff[samp]))

    ci_low = float(np.percentile(boot_deltas, 2.5))
    ci_high = float(np.percentile(boot_deltas, 97.5))
    # Two-sided bootstrap p-value around 0
    p_pos = float(np.mean(boot_deltas <= 0.0))
    p_neg = float(np.mean(boot_deltas >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "delta_sr_pp": delta_obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "n_episodes": int(n),
    }


def _extract_episode_outcomes_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extract per-episode ``seed, episode_success, cem_calls, pred_passes`` sorted by seed."""
    work = df if "_ep_uid" in df.columns else df.assign(_ep_uid=_episode_uid_series(df))
    ep = (
        work.groupby("_ep_uid", sort=False)
        .agg(
            seed=("seed", "first") if "seed" in work.columns else ("episode_idx", "first"),
            episode_success=("episode_success", "first"),
            cem_calls=("cem_calls_cum", "max"),
            pred_passes=("pred_passes_cum", "max"),
        )
        .reset_index()
        .sort_values("seed")
        .reset_index(drop=True)
    )
    return ep


def evaluate_h3_regime(
    regime_name: str,
    condition_runs: list[dict[str, Any]],
    *,
    baseline_strategy: str = "fixed_k",
    target_budget_ratio: float = 0.5,
    n_boot: int = 1000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate compute-matched adaptive replanning Pareto frontier for one Phase 4 regime.

    Each entry in ``condition_runs`` expects ``strategy``, ``label``, ``param`` (optional),
    and ``df`` (step DataFrame) or ``ep_df`` (pre-aggregated episode DataFrame), plus optional
    ``summary`` dict (for ``eps_per_min``).
    """
    points: list[dict[str, Any]] = []
    ep_tables: dict[str, pd.DataFrame] = {}

    for run in condition_runs:
        strategy = str(run["strategy"])
        label = str(run["label"])
        ep_df = (
            run["ep_df"].copy()
            if "ep_df" in run and run["ep_df"] is not None
            else _extract_episode_outcomes_from_df(run["df"])
        )
        ep_tables[label] = ep_df
        succ_arr = ep_df["episode_success"].astype(bool).to_numpy()
        cem_arr = ep_df["cem_calls"].to_numpy(dtype=np.float64)
        pred_arr = ep_df["pred_passes"].to_numpy(dtype=np.float64)
        summary = run.get("summary") or {}

        points.append(
            {
                "regime": regime_name,
                "strategy": strategy,
                "label": label,
                "param": run.get("param"),
                "n_episodes": int(len(ep_df)),
                "n_success": int(succ_arr.sum()),
                "success_rate_pct": float(np.mean(succ_arr) * 100.0) if len(succ_arr) else float("nan"),
                "mean_cem_calls": float(np.mean(cem_arr)) if len(cem_arr) else float("nan"),
                "std_cem_calls": float(np.std(cem_arr)) if len(cem_arr) else float("nan"),
                "mean_pred_passes": float(np.mean(pred_arr)) if len(pred_arr) else float("nan"),
                "eps_per_min": float(summary.get("eps_per_min", float("nan"))),
            }
        )

    # Identify Fixed-K frontier & K=5 / K=1 / Random references
    fk_points = [p for p in points if p["strategy"] == baseline_strategy]
    frontier = [(p["mean_cem_calls"], p["success_rate_pct"]) for p in fk_points]
    all_cems = [p["mean_cem_calls"] for p in points if np.isfinite(p["mean_cem_calls"])]
    b_min = min(all_cems) if all_cems else 0.0
    b_max = max(all_cems) if all_cems else 1.0

    fk_sorted = sorted(fk_points, key=lambda p: p["mean_cem_calls"])
    fk_k5 = fk_sorted[0] if fk_sorted else None
    fk_k1 = fk_sorted[-1] if fk_sorted else None
    max_cem_ref = fk_k1["mean_cem_calls"] if fk_k1 is not None else b_max
    target_cem = float(target_budget_ratio * max_cem_ref)

    random_points = [p for p in points if p["strategy"] == "random"]

    for p in points:
        p["fixed_k_interp_sr_pct"] = interpolate_frontier_sr(
            frontier, p["mean_cem_calls"]
        )
        p["delta_vs_fixed_k_frontier_pp"] = (
            float(p["success_rate_pct"] - p["fixed_k_interp_sr_pct"])
            if np.isfinite(p["fixed_k_interp_sr_pct"])
            else float("nan")
        )

        # Paired bootstrap delta vs Fixed-K=5 (min CEM fixed baseline)
        if fk_k5 is not None and p["label"] in ep_tables and fk_k5["label"] in ep_tables:
            ep_p = ep_tables[p["label"]]
            ep_ref = ep_tables[fk_k5["label"]]
            joined = ep_p.merge(
                ep_ref, on="seed", suffixes=("_a", "_b")
            )
            if not joined.empty:
                p["delta_vs_k5_boot"] = paired_bootstrap_delta(
                    joined["episode_success_a"].to_numpy(),
                    joined["episode_success_b"].to_numpy(),
                    n_boot=n_boot,
                    seed=boot_seed,
                )
            else:
                p["delta_vs_k5_boot"] = {}
        else:
            p["delta_vs_k5_boot"] = {}

        # Paired bootstrap delta vs closest-budget Random baseline
        if random_points and p["strategy"] != "random":
            closest_rand = min(
                random_points,
                key=lambda r: abs(r["mean_cem_calls"] - p["mean_cem_calls"]),
            )
            ep_p = ep_tables[p["label"]]
            ep_r = ep_tables[closest_rand["label"]]
            joined_r = ep_p.merge(ep_r, on="seed", suffixes=("_a", "_b"))
            if not joined_r.empty:
                p["matched_random_label"] = closest_rand["label"]
                p["delta_vs_random_boot"] = paired_bootstrap_delta(
                    joined_r["episode_success_a"].to_numpy(),
                    joined_r["episode_success_b"].to_numpy(),
                    n_boot=n_boot,
                    seed=boot_seed,
                )
            else:
                p["delta_vs_random_boot"] = {}
        else:
            p["delta_vs_random_boot"] = {}

    # Strategy-level AUCSC and 50%-budget operating point
    strategies_summary: dict[str, Any] = {}
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for p in points:
        by_strat.setdefault(p["strategy"], []).append(p)

    for strat, spts in by_strat.items():
        spts_sorted = sorted(spts, key=lambda x: x["mean_cem_calls"])
        aucsc = compute_aucsc(
            [x["mean_cem_calls"] for x in spts_sorted],
            [x["success_rate_pct"] for x in spts_sorted],
            budget_min=b_min,
            budget_max=b_max,
            normalize_by_span=True,
        )
        mid_pt = min(
            spts_sorted,
            key=lambda x: abs(x["mean_cem_calls"] - target_cem),
        )
        strategies_summary[strat] = {
            "num_points": len(spts_sorted),
            "aucsc": aucsc,
            "cem_min": float(spts_sorted[0]["mean_cem_calls"]),
            "cem_max": float(spts_sorted[-1]["mean_cem_calls"]),
            "budget_50pct_point": mid_pt,
        }

    return {
        "regime": regime_name,
        "target_budget_cem": target_cem,
        "budget_min_cem": b_min,
        "budget_max_cem": b_max,
        "points": points,
        "strategies": strategies_summary,
    }


def build_ledger_d_rows(h3_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten all Phase 4 Pareto points across regimes into Ledger D rows."""
    rows: list[dict[str, Any]] = []
    for reg_name, reg_res in h3_summary.get("regimes", {}).items():
        strat_map = reg_res.get("strategies", {})
        for pt in reg_res.get("points", []):
            strat = pt["strategy"]
            aucsc = strat_map.get(strat, {}).get("aucsc", float("nan"))
            dk5 = pt.get("delta_vs_k5_boot", {})
            drnd = pt.get("delta_vs_random_boot", {})
            rows.append(
                {
                    "regime": reg_name,
                    "strategy": strat,
                    "label": pt["label"],
                    "param": pt.get("param"),
                    "n_episodes": pt["n_episodes"],
                    "success_rate_pct": pt["success_rate_pct"],
                    "mean_cem_calls": pt["mean_cem_calls"],
                    "mean_pred_passes": pt["mean_pred_passes"],
                    "eps_per_min": pt.get("eps_per_min", float("nan")),
                    "aucsc": aucsc,
                    "fixed_k_interp_sr_pct": pt.get("fixed_k_interp_sr_pct", float("nan")),
                    "delta_vs_fixed_k_frontier_pp": pt.get("delta_vs_fixed_k_frontier_pp", float("nan")),
                    "delta_vs_k5_pp": dk5.get("delta_sr_pp", float("nan")),
                    "delta_vs_k5_ci_low": dk5.get("ci_low", float("nan")),
                    "delta_vs_k5_ci_high": dk5.get("ci_high", float("nan")),
                    "delta_vs_random_pp": drnd.get("delta_sr_pp", float("nan")),
                    "delta_vs_random_ci_low": drnd.get("ci_low", float("nan")),
                    "delta_vs_random_ci_high": drnd.get("ci_high", float("nan")),
                }
            )
    return rows


def build_table2_h3_rows(h3_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract 50%-budget operating point per (regime, strategy) for Table 2."""
    rows: list[dict[str, Any]] = []
    for reg_name, reg_res in h3_summary.get("regimes", {}).items():
        for strat, sinfo in reg_res.get("strategies", {}).items():
            pt = sinfo.get("budget_50pct_point", {})
            dk5 = pt.get("delta_vs_k5_boot", {})
            drnd = pt.get("delta_vs_random_boot", {})
            rows.append(
                {
                    "regime": reg_name,
                    "strategy": strat,
                    "op_label": pt.get("label", strat),
                    "n_episodes": pt.get("n_episodes", 0),
                    "success_rate_pct": pt.get("success_rate_pct", float("nan")),
                    "mean_cem_calls": pt.get("mean_cem_calls", float("nan")),
                    "mean_pred_passes": pt.get("mean_pred_passes", float("nan")),
                    "aucsc": sinfo.get("aucsc", float("nan")),
                    "delta_vs_fixed_k_frontier_pp": pt.get("delta_vs_fixed_k_frontier_pp", float("nan")),
                    "delta_vs_k5_pp": dk5.get("delta_sr_pp", float("nan")),
                    "delta_vs_k5_ci_low": dk5.get("ci_low", float("nan")),
                    "delta_vs_k5_ci_high": dk5.get("ci_high", float("nan")),
                    "delta_vs_random_pp": drnd.get("delta_sr_pp", float("nan")),
                    "delta_vs_random_ci_low": drnd.get("ci_low", float("nan")),
                    "delta_vs_random_ci_high": drnd.get("ci_high", float("nan")),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Phase 5: Inference-Time Distractor Fixes (Offline H2 Re-Scoring & Live Eval)
# ---------------------------------------------------------------------------

PHASE5_SCALAR_SIGNALS: tuple[str, ...] = (
    "s_1step",
    "s_plan_norm",
    "s_cos",
    "goal_cost",
    "s_med_sub_w3",
    "s_med_sub_w5",
)

PHASE5_AND_GATES: dict[str, tuple[str, str]] = {
    "and_s1_elite_std": ("s_1step", "elite_std_causal"),
    "and_s1_goal_cost": ("s_1step", "goal_cost_causal"),
    "and_splan_elite_std": ("s_plan_norm", "elite_std_causal"),
    "and_s1_progress_stall": ("s_1step", "progress_stall_causal"),
}


def add_phase5_offline_signals(
    df: pd.DataFrame,
    age_medians: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Add strictly causal Phase 5 offline signals to a telemetry dataframe.

    Adds:
    - ``s_med_sub_w3``, ``s_med_sub_w5``: ``s_1step_t - median(past w macro-steps)``,
      with ``0.0`` at the first finite macro-step of each episode.
    - ``goal_cost_causal``: forward-filled causal ``goal_cost`` per episode.
    - ``elite_std_causal``: forward-filled causal ``elite_std`` per episode.
    - ``progress_stall_causal``: causal ``z_to_goal_dist`` delta across anchor
      steps (``step_idx == 0`` or finite ``s_1step``), falling back to
      ``delta_goal_cost`` if ``z_to_goal_dist`` is absent.
    """
    out = add_derived_surprise_signals(df, age_medians=age_medians)

    valid_s1 = np.isfinite(out["s_1step"]) if "s_1step" in out.columns else pd.Series(False, index=out.index)
    for w in (3, 5):
        col = f"s_med_sub_w{w}"
        out[col] = np.nan
        if valid_s1.any():
            past_med = (
                out.loc[valid_s1]
                .groupby("_ep_uid", sort=False)["s_1step"]
                .transform(lambda s: s.shift(1).rolling(window=w, min_periods=1).median())
            )
            diff_vals = np.where(
                np.isfinite(past_med.to_numpy(dtype=np.float64)),
                out.loc[valid_s1, "s_1step"].to_numpy(dtype=np.float64)
                - past_med.to_numpy(dtype=np.float64),
                0.0,
            )
            out.loc[valid_s1, col] = diff_vals

    if "goal_cost" in out.columns:
        out["goal_cost_causal"] = out.groupby("_ep_uid", sort=False)["goal_cost"].ffill()
    else:
        out["goal_cost_causal"] = np.nan

    if "elite_std" in out.columns:
        out["elite_std_causal"] = out.groupby("_ep_uid", sort=False)["elite_std"].ffill()
    else:
        out["elite_std_causal"] = np.nan

    if "z_to_goal_dist" in out.columns:
        out["progress_stall_causal"] = np.nan
        anchor_mask = valid_s1.copy()
        if "step_idx" in out.columns:
            anchor_mask = anchor_mask | (out["step_idx"] == out.groupby("_ep_uid", sort=False)["step_idx"].transform("min"))
        anchor_mask = anchor_mask & np.isfinite(out["z_to_goal_dist"])
        if anchor_mask.any():
            z_diff = (
                out.loc[anchor_mask]
                .groupby("_ep_uid", sort=False)["z_to_goal_dist"]
                .diff()
                .fillna(0.0)
            )
            out.loc[anchor_mask, "progress_stall_causal"] = z_diff
    elif "delta_goal_cost" in out.columns:
        out["progress_stall_causal"] = out["delta_goal_cost"]
    else:
        out["progress_stall_causal"] = np.nan

    return out


def _ecdf_array(sorted_ref: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Right-continuous empirical CDF values in [0, 1] preserving NaNs."""
    out = np.full(len(values), np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    if len(sorted_ref) == 0 or not finite.any():
        return out
    ranks = np.searchsorted(sorted_ref, values[finite], side="right")
    out[finite] = ranks / float(len(sorted_ref))
    return out


def calibrate_and_gate_thresholds(
    cal_df: pd.DataFrame,
    sig1: str,
    sig2: str,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Calibrate FIPER-style AND-gate ``(sig1 > tau_1) & (sig2 > tau_2)`` strictly on D_cal^+.

    Maps both signals via clean-success marginal ECDFs fitted on ``D_cal^+``,
    scores each step by ``min(F1(sig1), F2(sig2))``, and applies split-conformal
    ``conformal_quantile`` over per-episode maxima on ``D_cal^+`` so clean
    false-alarm rate stays bounded by ``alpha``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    cal_pos = select_clean_successes(cal_df)
    if "_ep_uid" not in cal_pos.columns:
        cal_pos = cal_pos.copy()
        cal_pos["_ep_uid"] = _episode_uid_series(cal_pos)

    v1 = cal_pos[sig1].to_numpy(dtype=np.float64) if sig1 in cal_pos.columns else np.array([])
    v2 = cal_pos[sig2].to_numpy(dtype=np.float64) if sig2 in cal_pos.columns else np.array([])
    both_finite = np.isfinite(v1) & np.isfinite(v2)
    ref1 = np.sort(v1[both_finite])
    ref2 = np.sort(v2[both_finite])

    if len(ref1) == 0 or len(ref2) == 0:
        return {
            "sig1": sig1,
            "sig2": sig2,
            "alpha": float(alpha),
            "n_cal_pos": 0,
            "q_star": float("nan"),
            "tau_1": float("nan"),
            "tau_2": float("nan"),
            "cal_fpr": float("nan"),
            "ref1": ref1,
            "ref2": ref2,
        }

    f1 = _ecdf_array(ref1, v1)
    f2 = _ecdf_array(ref2, v2)
    joint_step = np.where(both_finite, np.minimum(f1, f2), np.nan)

    tmp = cal_pos[["_ep_uid"]].copy()
    tmp["_joint"] = joint_step
    ep_max = (
        tmp.groupby("_ep_uid", sort=False)["_joint"]
        .agg(lambda s: float(np.nanmax(s)) if np.isfinite(s).any() else np.nan)
        .to_numpy(dtype=np.float64)
    )
    finite_ep = ep_max[np.isfinite(ep_max)]
    q_star = conformal_quantile(finite_ep, alpha)
    if not np.isfinite(q_star):
        q_star = 1.0 - alpha

    tau_1 = float(np.quantile(ref1, min(max(q_star, 0.0), 1.0)))
    tau_2 = float(np.quantile(ref2, min(max(q_star, 0.0), 1.0)))

    # Guarantee finite-sample empirical clean FPR <= alpha when ties occur at tau_1/tau_2
    tmp["_hit"] = both_finite & (v1 > tau_1) & (v2 > tau_2)
    cal_ep_alarm = tmp.groupby("_ep_uid", sort=False)["_hit"].any().to_numpy(dtype=bool)
    cal_fpr = float(np.mean(cal_ep_alarm)) if len(cal_ep_alarm) else float("nan")
    if np.isfinite(cal_fpr) and cal_fpr > alpha:
        for q_try in np.linspace(min(q_star + 0.01, 1.0), 1.0, 20):
            t1_try = float(np.quantile(ref1, float(q_try)))
            t2_try = float(np.quantile(ref2, float(q_try)))
            hit_try = both_finite & (v1 > t1_try) & (v2 > t2_try)
            tmp["_hit"] = hit_try
            fpr_try = float(tmp.groupby("_ep_uid", sort=False)["_hit"].any().mean())
            tau_1, tau_2, cal_fpr, q_star = t1_try, t2_try, fpr_try, float(q_try)
            if fpr_try <= alpha:
                break

    return {
        "sig1": sig1,
        "sig2": sig2,
        "alpha": float(alpha),
        "n_cal_pos": int(len(finite_ep)),
        "q_star": float(q_star),
        "tau_1": tau_1,
        "tau_2": tau_2,
        "cal_fpr": cal_fpr,
        "ref1": ref1,
        "ref2": ref2,
    }


def _evaluate_and_gate_on_df(
    df: pd.DataFrame,
    gate_cal: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate a calibrated AND-gate over all episodes in ``df``."""
    work = df if "_ep_uid" in df.columns else add_phase5_offline_signals(df)
    sig1, sig2 = gate_cal["sig1"], gate_cal["sig2"]
    tau_1, tau_2 = gate_cal["tau_1"], gate_cal["tau_2"]
    ref1, ref2 = gate_cal["ref1"], gate_cal["ref2"]

    rows: list[dict[str, Any]] = []
    for uid, grp in work.groupby("_ep_uid", sort=False):
        grp_s = grp.sort_values("step_idx")
        v1 = grp_s[sig1].to_numpy(dtype=np.float64) if sig1 in grp_s else np.full(len(grp_s), np.nan)
        v2 = grp_s[sig2].to_numpy(dtype=np.float64) if sig2 in grp_s else np.full(len(grp_s), np.nan)
        steps = grp_s["step_idx"].to_numpy(dtype=np.float64)
        t_total = max(float(steps[-1]) if len(steps) > 0 else 1.0, 1.0)

        both = np.isfinite(v1) & np.isfinite(v2)
        joint_step = np.where(
            both,
            np.minimum(_ecdf_array(ref1, v1), _ecdf_array(ref2, v2)),
            np.nan,
        )
        score = float(np.nanmax(joint_step)) if np.isfinite(joint_step).any() else float("nan")
        hit = both & np.isfinite(tau_1) & np.isfinite(tau_2) & (v1 > tau_1) & (v2 > tau_2)
        if hit.any():
            idx = int(np.argmax(hit))
            alarm = True
            t_alarm = float(steps[idx])
            dt_norm = t_alarm / t_total
        else:
            alarm = False
            t_alarm = float("nan")
            dt_norm = float("nan")

        succ = bool(grp_s["episode_success"].iloc[0])
        rows.append(
            {
                "_ep_uid": uid,
                "seed": int(grp_s["seed"].iloc[0]) if "seed" in grp_s else int(grp_s["episode_idx"].iloc[0]),
                "y_fail": int(not succ),
                "score": score,
                "alarm": alarm,
                "t_alarm": t_alarm,
                "dt_norm": dt_norm,
            }
        )
    return pd.DataFrame(rows)


def evaluate_phase5_h2_fixes(
    clean_cal_df: pd.DataFrame,
    clean_test_df: pd.DataFrame | None,
    cond_dfs: dict[str, pd.DataFrame],
    *,
    env_label: str = "pusht",
    scalar_signals: tuple[str, ...] = PHASE5_SCALAR_SIGNALS,
    and_gates: dict[str, tuple[str, str]] | None = None,
    alphas: tuple[float, ...] = (0.05,),
    n_boot: int = 1000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Offline Phase 5 H2 re-scoring comparing scalar & FIPER AND-gated fixes."""
    gate_specs = and_gates if and_gates is not None else PHASE5_AND_GATES
    cal_pos_raw = select_clean_successes(clean_cal_df)
    age_medians = fit_plan_age_medians(cal_pos_raw)
    cal_pos = add_phase5_offline_signals(cal_pos_raw, age_medians=age_medians)

    scalar_cal: dict[str, dict[str, dict[str, Any]]] = {}
    for sig in scalar_signals:
        if sig not in cal_pos.columns:
            continue
        scalar_cal[sig] = {
            f"alpha_{a:.2f}": calibrate_global_threshold(cal_pos, sig, a)
            for a in alphas
        }

    gate_cal: dict[str, dict[str, dict[str, Any]]] = {}
    for gname, (s1, s2) in gate_specs.items():
        if s1 not in cal_pos.columns or s2 not in cal_pos.columns:
            continue
        gate_cal[gname] = {
            f"alpha_{a:.2f}": calibrate_and_gate_thresholds(cal_pos, s1, s2, alpha=a)
            for a in alphas
        }

    eval_frames: dict[str, pd.DataFrame] = {}
    if clean_test_df is not None and not clean_test_df.empty:
        eval_frames["clean"] = add_phase5_offline_signals(clean_test_df, age_medians=age_medians)
    for cname, cdf in cond_dfs.items():
        if cdf is not None and not cdf.empty:
            eval_frames[cname] = add_phase5_offline_signals(cdf, age_medians=age_medians)

    conditions_out: dict[str, Any] = {}
    flat_rows: list[dict[str, Any]] = []

    for cname, df_w in eval_frames.items():
        sr_pct, n_ep, n_succ, n_fail = _episode_success_rate(df_w)
        fixes_out: dict[str, Any] = {}

        for sig, by_alpha in scalar_cal.items():
            fixes_out[sig] = {}
            for alpha in alphas:
                akey = f"alpha_{alpha:.2f}"
                cal_info = by_alpha[akey]
                ep_df = _evaluate_episode_alarms(df_w, sig, eta=cal_info["eta"])
                y = ep_df["y_fail"].to_numpy(dtype=int)
                sc = ep_df["score"].to_numpy(dtype=np.float64)
                al = ep_df["alarm"].to_numpy(dtype=bool)
                dt = ep_df["dt_norm"].to_numpy(dtype=np.float64)
                m = _compute_binary_metrics_from_ep_arrays(y, sc, al, dt)
                succ_m = y == 0
                benign_fpr = float(np.mean(al[succ_m])) if succ_m.any() else float("nan")
                cis = paired_bootstrap_ci(y, sc, al, dt, n_boot=n_boot, seed=boot_seed) if n_boot > 0 else {}
                rec = {
                    **m,
                    "benign_ood_fpr": benign_fpr,
                    "eta": cal_info["eta"],
                    "bootstrap_ci_95": cis,
                }
                fixes_out[sig][akey] = rec
                flat_rows.append(
                    {
                        "condition": cname,
                        "fix": sig,
                        "kind": "scalar",
                        "alpha": float(alpha),
                        "n_episodes": n_ep,
                        "sr_pct": sr_pct,
                        "auroc": m["auroc"],
                        "auprc": m["auprc"],
                        "tpr": m["tpr"],
                        "precision": m["precision"],
                        "benign_ood_fpr": benign_fpr,
                        "fpr": m["fpr"],
                        "twa": m["twa"],
                    }
                )

        for gname, by_alpha in gate_cal.items():
            fixes_out[gname] = {}
            for alpha in alphas:
                akey = f"alpha_{alpha:.2f}"
                g_info = by_alpha[akey]
                ep_df = _evaluate_and_gate_on_df(df_w, g_info)
                y = ep_df["y_fail"].to_numpy(dtype=int)
                sc = ep_df["score"].to_numpy(dtype=np.float64)
                al = ep_df["alarm"].to_numpy(dtype=bool)
                dt = ep_df["dt_norm"].to_numpy(dtype=np.float64)
                m = _compute_binary_metrics_from_ep_arrays(y, sc, al, dt)
                succ_m = y == 0
                benign_fpr = float(np.mean(al[succ_m])) if succ_m.any() else float("nan")
                cis = paired_bootstrap_ci(y, sc, al, dt, n_boot=n_boot, seed=boot_seed) if n_boot > 0 else {}
                rec = {
                    **m,
                    "benign_ood_fpr": benign_fpr,
                    "q_star": g_info["q_star"],
                    "tau_1": g_info["tau_1"],
                    "tau_2": g_info["tau_2"],
                    "cal_fpr": g_info["cal_fpr"],
                    "bootstrap_ci_95": cis,
                }
                fixes_out[gname][akey] = rec
                flat_rows.append(
                    {
                        "condition": cname,
                        "fix": gname,
                        "kind": "and_gate",
                        "alpha": float(alpha),
                        "n_episodes": n_ep,
                        "sr_pct": sr_pct,
                        "auroc": m["auroc"],
                        "auprc": m["auprc"],
                        "tpr": m["tpr"],
                        "precision": m["precision"],
                        "benign_ood_fpr": benign_fpr,
                        "fpr": m["fpr"],
                        "twa": m["twa"],
                    }
                )

        conditions_out[cname] = {
            "n_episodes": n_ep,
            "n_success": n_succ,
            "n_fail": n_fail,
            "sr_pct": sr_pct,
            "fixes": fixes_out,
        }

    gate_meta = {
        g: {
            ak: {k: v for k, v in info.items() if k not in ("ref1", "ref2")}
            for ak, info in by_a.items()
        }
        for g, by_a in gate_cal.items()
    }
    return {
        "env_label": env_label,
        "n_cal_pos_episodes": int(cal_pos["_ep_uid"].nunique()),
        "alphas": [float(a) for a in alphas],
        "scalar_thresholds": scalar_cal,
        "and_gate_thresholds": gate_meta,
        "conditions": conditions_out,
        "rows": flat_rows,
    }


def evaluate_phase5_live_fixes(
    baseline_runs: dict[str, list[dict[str, Any]]],
    live_runs: dict[str, list[dict[str, Any]]],
    *,
    n_boot: int = 1000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    """Compare Phase 5 live triggers against Phase 4 baselines per regime."""
    regimes_out: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    all_regimes = sorted(live_runs.keys())
    for reg in all_regimes:
        combined = list(baseline_runs.get(reg, [])) + list(live_runs.get(reg, []))
        if not combined:
            continue

        ep_tables: dict[str, pd.DataFrame] = {}
        stats_list: list[dict[str, Any]] = []
        for run in combined:
            label = str(run["label"])
            strat = str(run["strategy"])
            df = run["df"]
            summ = run.get("summary") or {}
            ep_df = _extract_episode_outcomes_from_df(df)
            ep_tables[label] = ep_df
            n_ep = int(len(ep_df))
            sr_pct = float(ep_df["episode_success"].mean() * 100.0) if n_ep else float("nan")
            mean_cem = float(ep_df["cem_calls"].mean()) if n_ep else float("nan")
            mean_pred = float(ep_df["pred_passes"].mean()) if n_ep else float("nan")
            eps_min = float(summ.get("eps_per_min", float("nan")))
            stats_list.append(
                {
                    "regime": reg,
                    "label": label,
                    "strategy": strat,
                    "param": run.get("param"),
                    "is_phase5": label in {r["label"] for r in live_runs.get(reg, [])},
                    "n_episodes": n_ep,
                    "success_rate_pct": sr_pct,
                    "mean_cem_calls": mean_cem,
                    "mean_pred_passes": mean_pred,
                    "eps_per_min": eps_min,
                }
            )

        by_label = {s["label"]: s for s in stats_list}
        ref_k5 = next((l for l in by_label if l.startswith("fixed_k_5")), None)
        ref_fs = next((l for l in by_label if l.startswith("fixed_surprise")), None)
        ref_ada = next((l for l in by_label if l.startswith("adarep")), None)

        for s in stats_list:
            ep_a = ep_tables[s["label"]]
            for ref_name, ref_lbl in (
                ("vs_k5", ref_k5),
                ("vs_fixed_surprise", ref_fs),
                ("vs_adarep", ref_ada),
            ):
                if ref_lbl is None or ref_lbl == s["label"]:
                    s[f"delta_sr_{ref_name}"] = {}
                    s[f"delta_cem_{ref_name}"] = float("nan")
                    continue
                ep_b = ep_tables[ref_lbl]
                joined = ep_a.merge(ep_b, on="seed", suffixes=("_a", "_b"))
                if not joined.empty:
                    s[f"delta_sr_{ref_name}"] = paired_bootstrap_delta(
                        joined["episode_success_a"].to_numpy(),
                        joined["episode_success_b"].to_numpy(),
                        n_boot=n_boot,
                        seed=boot_seed,
                    )
                    s[f"delta_cem_{ref_name}"] = float(
                        np.mean(joined["cem_calls_a"].to_numpy(dtype=np.float64) - joined["cem_calls_b"].to_numpy(dtype=np.float64))
                    )
                else:
                    s[f"delta_sr_{ref_name}"] = {}
                    s[f"delta_cem_{ref_name}"] = float("nan")

            rows.append(
                {
                    "regime": reg,
                    "label": s["label"],
                    "strategy": s["strategy"],
                    "is_phase5": s["is_phase5"],
                    "n_episodes": s["n_episodes"],
                    "success_rate_pct": s["success_rate_pct"],
                    "mean_cem_calls": s["mean_cem_calls"],
                    "mean_pred_passes": s["mean_pred_passes"],
                    "eps_per_min": s["eps_per_min"],
                    "delta_sr_vs_k5_pp": s["delta_sr_vs_k5"].get("delta_sr_pp", float("nan")),
                    "delta_sr_vs_fs_pp": s["delta_sr_vs_fixed_surprise"].get("delta_sr_pp", float("nan")),
                    "delta_cem_vs_fs": s["delta_cem_vs_fixed_surprise"],
                    "delta_sr_vs_adarep_pp": s["delta_sr_vs_adarep"].get("delta_sr_pp", float("nan")),
                    "delta_cem_vs_adarep": s["delta_cem_vs_adarep"],
                }
            )

        regimes_out[reg] = stats_list

    return {"regimes": regimes_out, "rows": rows}


# ---------------------------------------------------------------------------
# Phase 6: DINO-WM (dinowm_noprop) vs LeWM Side-by-Side H1 & H2 Comparison
# ---------------------------------------------------------------------------


def _unwrap_h1_signals(h1_summary: dict[str, Any] | None) -> dict[str, Any]:
    if not h1_summary:
        return {}
    if "envs" in h1_summary and isinstance(h1_summary["envs"], dict) and h1_summary["envs"]:
        env_entry = h1_summary["envs"].get("pusht") or next(iter(h1_summary["envs"].values()))
        return dict(env_entry.get("h1", {}).get("signals", {}))
    if "h1" in h1_summary and isinstance(h1_summary["h1"], dict):
        return dict(h1_summary["h1"].get("signals", {}))
    return dict(h1_summary.get("signals", {}))


def _unwrap_h2_results(h2_summary: dict[str, Any] | None) -> dict[str, Any]:
    if not h2_summary:
        return {}
    if "results" in h2_summary and isinstance(h2_summary["results"], dict):
        return dict(h2_summary["results"])
    return dict(h2_summary)


def compare_models_h1_h2(
    lewm_h1_summary: dict[str, Any] | None,
    dinowm_h1_summary: dict[str, Any] | None,
    lewm_h2_summary: dict[str, Any] | None,
    dinowm_h2_summary: dict[str, Any] | None,
    *,
    alpha: float = 0.05,
    h2_signals: tuple[str, ...] = H2_SIGNALS,
) -> dict[str, Any]:
    """Build side-by-side H1 & H2 comparison tables for LeWM vs ``dinowm_noprop``."""
    akey = f"alpha_{float(alpha):.2f}"
    l_h1 = _unwrap_h1_signals(lewm_h1_summary)
    d_h1 = _unwrap_h1_signals(dinowm_h1_summary)

    ordered_h1 = list(dict.fromkeys([*PRIMARY_H1_SIGNALS, *l_h1.keys(), *d_h1.keys()]))
    h1_rows: list[dict[str, Any]] = []
    for sig in ordered_h1:
        if sig not in l_h1 and sig not in d_h1:
            continue
        ls = l_h1.get(sig, {})
        ds = d_h1.get(sig, {})
        lg = ls.get("global_cp", {}).get(akey, {})
        dg = ds.get("global_cp", {}).get(akey, {})
        lt = ls.get("time_varying_cp", {}).get(akey, {})
        dt = ds.get("time_varying_cp", {}).get(akey, {})
        l_au = float(lg.get("auroc", float("nan")))
        d_au = float(dg.get("auroc", float("nan")))
        h1_rows.append(
            {
                "signal": sig,
                "lewm_n_test": int(ls.get("n_test_episodes", 0)) if ls else 0,
                "dinowm_n_test": int(ds.get("n_test_episodes", 0)) if ds else 0,
                "lewm_global_auroc": l_au,
                "dinowm_global_auroc": d_au,
                "delta_auroc": (d_au - l_au) if (np.isfinite(l_au) and np.isfinite(d_au)) else float("nan"),
                "lewm_global_auprc": float(lg.get("auprc", float("nan"))),
                "dinowm_global_auprc": float(dg.get("auprc", float("nan"))),
                "lewm_global_tpr": float(lg.get("tpr", float("nan"))),
                "dinowm_global_tpr": float(dg.get("tpr", float("nan"))),
                "lewm_global_fpr": float(lg.get("fpr", float("nan"))),
                "dinowm_global_fpr": float(dg.get("fpr", float("nan"))),
                "lewm_tv_tpr": float(lt.get("tpr", float("nan"))),
                "dinowm_tv_tpr": float(dt.get("tpr", float("nan"))),
                "lewm_tv_fpr": float(lt.get("fpr", float("nan"))),
                "dinowm_tv_fpr": float(dt.get("fpr", float("nan"))),
                "lewm_twa": float(lg.get("twa", float("nan"))),
                "dinowm_twa": float(dg.get("twa", float("nan"))),
            }
        )

    l_h2 = _unwrap_h2_results(lewm_h2_summary)
    d_h2 = _unwrap_h2_results(dinowm_h2_summary)
    l_conds = l_h2.get("conditions", {}) if isinstance(l_h2.get("conditions"), dict) else {}
    d_conds = d_h2.get("conditions", {}) if isinstance(d_h2.get("conditions"), dict) else {}
    all_conds = list(dict.fromkeys([*d_conds.keys(), *l_conds.keys()]))

    h2_rows: list[dict[str, Any]] = []
    for cond in all_conds:
        lc = l_conds.get(cond, {})
        dc = d_conds.get(cond, {})
        l_sr = float(lc.get("plan_sr_pct", float("nan")))
        d_sr = float(dc.get("plan_sr_pct", float("nan")))
        l_sigs = lc.get("signals", {})
        d_sigs = dc.get("signals", {})
        sig_order = list(dict.fromkeys([*h2_signals, *l_sigs.keys(), *d_sigs.keys()]))
        for sig in sig_order:
            if sig not in l_sigs and sig not in d_sigs:
                continue
            lg = l_sigs.get(sig, {}).get("global_cp", {}).get(akey, {})
            dg = d_sigs.get(sig, {}).get("global_cp", {}).get(akey, {})
            l_au = float(lg.get("auroc", float("nan")))
            d_au = float(dg.get("auroc", float("nan")))
            l_bfpr = float(lg.get("benign_ood_fpr", float("nan")))
            d_bfpr = float(dg.get("benign_ood_fpr", float("nan")))
            h2_rows.append(
                {
                    "condition": cond,
                    "signal": sig,
                    "lewm_sr_pct": l_sr,
                    "dinowm_sr_pct": d_sr,
                    "delta_sr_pp": (d_sr - l_sr) if (np.isfinite(l_sr) and np.isfinite(d_sr)) else float("nan"),
                    "lewm_sr_drop_pp": float(lc.get("sr_drop_pp", float("nan"))),
                    "dinowm_sr_drop_pp": float(dc.get("sr_drop_pp", float("nan"))),
                    "lewm_auroc": l_au,
                    "dinowm_auroc": d_au,
                    "delta_auroc": (d_au - l_au) if (np.isfinite(l_au) and np.isfinite(d_au)) else float("nan"),
                    "lewm_tpr": float(lg.get("tpr", float("nan"))),
                    "dinowm_tpr": float(dg.get("tpr", float("nan"))),
                    "lewm_benign_ood_fpr": l_bfpr,
                    "dinowm_benign_ood_fpr": d_bfpr,
                    "delta_benign_ood_fpr": (d_bfpr - l_bfpr) if (np.isfinite(l_bfpr) and np.isfinite(d_bfpr)) else float("nan"),
                    "lewm_precision": float(lg.get("precision", float("nan"))),
                    "dinowm_precision": float(dg.get("precision", float("nan"))),
                    "lewm_twa": float(lg.get("twa", float("nan"))),
                    "dinowm_twa": float(dg.get("twa", float("nan"))),
                }
            )

    l_clean_sr = float(l_h2.get("clean_reference", {}).get("plan_sr_pct", float("nan")))
    d_clean_sr = float(d_h2.get("clean_reference", {}).get("plan_sr_pct", float("nan")))
    if not np.isfinite(l_clean_sr) and l_conds:
        l_clean_sr = float(next(iter(l_conds.values())).get("clean_sr_pct", float("nan")))
    if not np.isfinite(d_clean_sr) and d_conds:
        d_clean_sr = float(next(iter(d_conds.values())).get("clean_sr_pct", float("nan")))

    return {
        "models": ["lewm", "dinowm_noprop"],
        "alpha": float(alpha),
        "clean_sr_pct": {"lewm": l_clean_sr, "dinowm_noprop": d_clean_sr},
        "h1_rows": h1_rows,
        "h2_rows": h2_rows,
    }