"""CPU-only H1 clean failure-prediction calibration and evaluation from Parquet."""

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
    """Calibrate time-varying CP band per macro_step with N_{cal,t}^+ >= 25 tail pooling."""
    if "macro_step" not in cal_pos_df.columns:
        raise KeyError("Dataframe must contain 'macro_step' for time-varying CP band.")

    valid = cal_pos_df[np.isfinite(cal_pos_df[signal])].copy()
    if valid.empty:
        return {
            "signal": signal,
            "alpha": float(alpha),
            "min_bin_count": int(min_bin_count),
            "tail_start_macro_step": None,
            "thresholds_by_macro_step": {},
            "tail_threshold": float("nan"),
            "bin_counts": {},
        }

    counts = valid.groupby("macro_step")[signal].count().sort_index()
    thresholds: dict[int, float] = {}
    bin_counts: dict[int, int] = {}
    tail_steps: list[int] = []

    # Pool all late steps t >= t_tail where active clean-success count < min_bin_count
    tail_start: int | None = None
    for m_step, cnt in counts.items():
        if int(cnt) < min_bin_count:
            tail_start = int(m_step)
            break

    for m_step in counts.index:
        m_int = int(m_step)
        if tail_start is not None and m_int >= tail_start:
            tail_steps.append(m_int)
        else:
            vals = valid.loc[valid["macro_step"] == m_int, signal].to_numpy(dtype=np.float64)
            thresholds[m_int] = conformal_quantile(vals, alpha)
            bin_counts[m_int] = int(len(vals))

    tail_threshold = float("nan")
    tail_count = 0
    if tail_steps:
        tail_vals = valid.loc[
            valid["macro_step"].isin(tail_steps), signal
        ].to_numpy(dtype=np.float64)
        tail_count = int(len(tail_vals))
        # If pooled tail bin alone still has < min_bin_count and non-tail bins exist,
        # keep pooled tail bin quantile (safe finite-sample fallback on small smoke sets).
        tail_threshold = conformal_quantile(tail_vals, alpha)

    return {
        "signal": signal,
        "alpha": float(alpha),
        "min_bin_count": int(min_bin_count),
        "tail_start_macro_step": tail_start,
        "thresholds_by_macro_step": thresholds,
        "tail_threshold": float(tail_threshold),
        "tail_bin_count": tail_count,
        "bin_counts": bin_counts,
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

