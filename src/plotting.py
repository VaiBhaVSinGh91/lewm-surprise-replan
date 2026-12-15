"""CPU-only Table 1 formatting and publication-grade Figure 1-6 plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.calibration import (
    _episode_summary_table,
    _episode_uid_series,
    add_derived_surprise_signals,
    fit_plan_age_medians,
    select_clean_successes,
)


def _smart_sr_ylim(
    values: list[float] | np.ndarray,
    *,
    min_top: float = 20.0,
    pad_frac: float = 1.30,
    pad_abs: float = 4.0,
) -> tuple[float, float]:
    """Compute a clean percentage y-axis upper bound without crushing low-SR plots."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return (0.0, 105.0)
    vmax = float(np.max(finite))
    top = min(105.0, max(float(min_top), vmax * pad_frac + pad_abs))
    return (0.0, top)


def _style_ax(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    """Apply clean publication styling to a Matplotlib axis."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.25, linewidth=0.7)


def build_table1_rows(
    h1_results: dict[str, Any],
    *,
    env_label: str,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Flatten ``evaluate_all_signals_h1`` results into Table 1 H1 summary rows."""
    alpha_key = f"alpha_{alpha:.2f}"
    rows: list[dict[str, Any]] = []
    for sig, sig_res in h1_results.get("signals", {}).items():
        g = sig_res.get("global_cp", {}).get(alpha_key, {})
        tv = sig_res.get("time_varying_cp", {}).get(alpha_key, {})
        cis = g.get("bootstrap_ci_95", {})
        early = sig_res.get("early_auroc", {})
        rows.append(
            {
                "env": env_label,
                "signal": sig,
                "alpha": float(alpha),
                "n_cal_pos": sig_res.get("n_cal_pos_episodes", 0),
                "n_test": sig_res.get("n_test_episodes", 0),
                "eta_global": g.get("eta", float("nan")),
                "auroc": g.get("auroc", float("nan")),
                "auroc_ci_low": cis.get("auroc", {}).get("ci_low", float("nan")),
                "auroc_ci_high": cis.get("auroc", {}).get("ci_high", float("nan")),
                "auprc": g.get("auprc", float("nan")),
                "auprc_ci_low": cis.get("auprc", {}).get("ci_low", float("nan")),
                "auprc_ci_high": cis.get("auprc", {}).get("ci_high", float("nan")),
                "early_auroc_m1": early.get("macro_step_le_1", float("nan")),
                "early_auroc_m2": early.get("macro_step_le_2", float("nan")),
                "early_auroc_m3": early.get("macro_step_le_3", float("nan")),
                "early_auroc_m4": early.get("macro_step_le_4", float("nan")),
                "tpr": g.get("tpr", float("nan")),
                "fpr": g.get("fpr", float("nan")),
                "precision": g.get("precision", float("nan")),
                "dt": g.get("dt_detected_mean", float("nan")),
                "twa": g.get("twa", float("nan")),
                "tv_tpr": tv.get("tpr", float("nan")),
                "tv_fpr": tv.get("fpr", float("nan")),
                "tv_dt": tv.get("dt_detected_mean", float("nan")),
                "tv_twa": tv.get("twa", float("nan")),
            }
        )
    return rows


def _fmt_num(val: Any, digits: int = 3) -> str:
    try:
        f = float(val)
        return f"{f:.{digits}f}" if np.isfinite(f) else "NaN"
    except (TypeError, ValueError):
        return "NaN"


def format_table1_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Table 1 H1 rows as a clean Markdown table."""
    header = (
        "| Env | Signal | AUROC (95% CI) | AUPRC | Early<=2 | TPR | FPR | Prec | DT | TWA | TV-TPR | TV-FPR |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        auroc_str = (
            f"{_fmt_num(r['auroc'])} "
            f"[{_fmt_num(r['auroc_ci_low'])}, {_fmt_num(r['auroc_ci_high'])}]"
        )
        lines.append(
            f"| {r['env']} | `{r['signal']}` | {auroc_str} | "
            f"{_fmt_num(r['auprc'])} | {_fmt_num(r['early_auroc_m2'])} | "
            f"{_fmt_num(r['tpr'])} | {_fmt_num(r['fpr'])} | {_fmt_num(r['precision'])} | "
            f"{_fmt_num(r['dt'])} | {_fmt_num(r['twa'])} | "
            f"{_fmt_num(r['tv_tpr'])} | {_fmt_num(r['tv_fpr'])} |"
        )
    return "\n".join(lines) + "\n"


def plot_figure1_h1(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    audit_res: dict[str, Any],
    out_path: str | Path,
    *,
    signals: tuple[str, ...] = ("s_1step", "s_plan_norm", "s_cos", "r_t", "goal_cost"),
    title_prefix: str = "H1 Clean Failure Prediction",
) -> Path:
    """Render Figure 1: ROC/PR curves + annotated dynamics-slip vs horizon-myopia timelines."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cal_pos = select_clean_successes(cal_df)
    age_meds = fit_plan_age_medians(cal_pos)
    test_work = add_derived_surprise_signals(test_df, age_medians=age_meds)
    if "_ep_uid" not in test_work.columns:
        test_work["_ep_uid"] = _episode_uid_series(test_work)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=220)
    ax_roc, ax_pr, ax_tp, ax_fn = axes.ravel()

    # Panel A & B: ROC & PR curves across signals
    has_two_classes = False
    for sig in signals:
        if sig not in test_work.columns:
            continue
        ep_df = _episode_summary_table(test_work, sig)
        y = ep_df["y_fail"].to_numpy(dtype=int)
        s = ep_df["score"].to_numpy(dtype=np.float64)
        valid = np.isfinite(s)
        if valid.sum() >= 2 and len(np.unique(y[valid])) == 2:
            has_two_classes = True
            fpr, tpr, _ = roc_curve(y[valid], s[valid])
            auroc = roc_auc_score(y[valid], s[valid])
            ax_roc.plot(fpr, tpr, lw=2.0, label=f"{sig} ({auroc:.3f})")

            prec, rec, _ = precision_recall_curve(y[valid], s[valid])
            auprc = average_precision_score(y[valid], s[valid])
            ax_pr.plot(rec, prec, lw=2.0, label=f"{sig} ({auprc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax_roc.set_title(f"{title_prefix}: Episode ROC", fontsize=10.5, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate", fontsize=9.5)
    ax_roc.set_ylabel("True Positive Rate", fontsize=9.5)
    _style_ax(ax_roc)
    if has_two_classes:
        ax_roc.legend(fontsize=8.2, loc="lower right", frameon=True, framealpha=0.9)
    else:
        ax_roc.text(0.5, 0.5, "Single-class split", ha="center", va="center", fontsize=9.5)

    ax_pr.set_title(f"{title_prefix}: Precision-Recall", fontsize=10.5, fontweight="bold")
    ax_pr.set_xlabel("Recall (Failure TPR)", fontsize=9.5)
    ax_pr.set_ylabel("Precision", fontsize=9.5)
    _style_ax(ax_pr)
    if has_two_classes:
        ax_pr.legend(fontsize=8.2, loc="lower left", frameon=True, framealpha=0.9)
    else:
        ax_pr.text(0.5, 0.5, "Single-class split", ha="center", va="center", fontsize=9.5)

    # Helper to plot an episode timeline
    def _plot_ep(ax, ep_info: dict[str, Any] | None, subtitle: str, eta: float | None):
        _style_ax(ax)
        if not ep_info:
            ax.set_title(subtitle, fontsize=10.5, fontweight="bold")
            ax.text(0.5, 0.5, "No qualifying episode", ha="center", va="center", fontsize=9.5)
            return
        uid = ep_info["_ep_uid"]
        ep_rows = test_work[test_work["_ep_uid"] == uid].sort_values("step_idx")
        steps = ep_rows["step_idx"].to_numpy()
        s1_mask = np.isfinite(ep_rows["s_1step"])
        sp_mask = np.isfinite(ep_rows["s_plan_norm"])

        if s1_mask.any():
            ax.plot(
                steps[s1_mask],
                ep_rows.loc[s1_mask, "s_1step"],
                "o-",
                lw=1.8,
                ms=4.5,
                label="s_1step",
                color="#1f77b4",
            )
        if sp_mask.any():
            ax.plot(
                steps[sp_mask],
                ep_rows.loc[sp_mask, "s_plan_norm"],
                "s--",
                lw=1.7,
                ms=4.5,
                label="s_plan_norm",
                color="#d62728",
            )
        if eta is not None and np.isfinite(eta):
            ax.axhline(eta, color="#d62728", ls=":", lw=1.4, label=f"eta={eta:.2f}")
        t_alarm = ep_info.get("t_alarm")
        if t_alarm is not None and np.isfinite(t_alarm):
            ax.axvline(float(t_alarm), color="#ff7f0e", ls="-.", lw=1.4, label=f"alarm@{int(t_alarm)}")

        if "goal_cost" in ep_rows.columns and np.isfinite(ep_rows["goal_cost"]).any():
            gc_mask = np.isfinite(ep_rows["goal_cost"])
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.plot(
                steps[gc_mask],
                ep_rows.loc[gc_mask, "goal_cost"],
                "^-",
                lw=1.5,
                ms=5.0,
                color="#2ca02c",
                alpha=0.85,
                label="goal_cost",
            )
            ax2.set_ylabel("goal_cost", color="#2ca02c", fontsize=9.0)
            ax2.tick_params(axis="y", labelcolor="#2ca02c", labelsize=8.5)

        ax.set_title(f"{subtitle} (seed={ep_info.get('seed')})", fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Env Step", fontsize=9.5)
        ax.set_ylabel("Surprise", fontsize=9.5)
        ax.legend(fontsize=8.0, loc="upper left", frameon=True, framealpha=0.9)

    tp_ep = (audit_res.get("tp_failures") or [None])[0]
    fn_ep = (audit_res.get("fn_failures_myopia") or [None])[0]
    _plot_ep(ax_tp, tp_ep, "Dynamics-Slip Failure (Top TP)", audit_res.get("eta"))
    _plot_ep(ax_fn, fn_ep, "Horizon-Myopia Failure (Top FN)", audit_res.get("eta"))

    fig.tight_layout(pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def format_ledger_c_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Ledger C H2 distractor rows as a clean Markdown table."""
    header = (
        "| Env | Condition | Signal | SR (%) | Drop (pp) | AUROC | AUPRC | TPR | Benign-OOD FPR | DT | TWA | mean s_1step | mean r_t |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['env']} | `{r['condition']}` | `{r['signal']}` | "
            f"{_fmt_num(r['plan_sr_pct'], 1)} | {_fmt_num(r['sr_drop_pp'], 1)} | "
            f"{_fmt_num(r['auroc'])} | {_fmt_num(r['auprc'])} | "
            f"{_fmt_num(r['tpr'])} | {_fmt_num(r['benign_ood_fpr'])} | "
            f"{_fmt_num(r['dt'])} | {_fmt_num(r['twa'])} | "
            f"{_fmt_num(r['mean_s_1step'], 2)} | {_fmt_num(r['mean_r_t'], 2)} |"
        )
    return "\n".join(lines) + "\n"


def plot_figure2_h2(
    h2_suite_res: dict[str, Any],
    out_path: str | Path,
    *,
    signals: tuple[str, ...] = ("s_1step", "s_plan_norm", "s_cos", "r_t"),
    alpha: float = 0.05,
    title_prefix: str = "H2 Distractor Robustness",
) -> Path:
    """Render Figure 2: Plan SR %, Failure AUROC, and Benign-OOD FPR across conditions."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    akey = f"alpha_{alpha:.2f}"

    cond_items: list[tuple[str, dict[str, Any]]] = []
    if h2_suite_res.get("clean_reference") is not None:
        cond_items.append(("clean", h2_suite_res["clean_reference"]))
    for cname, cres in h2_suite_res.get("conditions", {}).items():
        cond_items.append((cname, cres))

    labels = [c[0] for c in cond_items]
    x = np.arange(len(labels))
    srs = [float(c[1].get("plan_sr_pct", np.nan)) for c in cond_items]

    fig, (ax_sr, ax_auc, ax_fpr) = plt.subplots(1, 3, figsize=(11.8, 3.8), dpi=220)

    # Panel 1: Plan SR (%)
    colors = [
        "#4c72b0" if lb == "clean" else ("#dd8452" if "class_a" in lb else "#55a868")
        for lb in labels
    ]
    ax_sr.bar(x, srs, color=colors, alpha=0.9, edgecolor="black", linewidth=0.6)
    if srs and np.isfinite(srs[0]) and labels[0] == "clean":
        ax_sr.axhline(srs[0], color="#4c72b0", ls="--", lw=1.3, label=f"clean={srs[0]:.1f}%")
        ax_sr.legend(fontsize=8.2, frameon=True, framealpha=0.9)
    ax_sr.set_title("Plan Success Rate (%)", fontsize=10.5, fontweight="bold")
    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.2)
    ax_sr.set_ylabel("Success Rate (%)", fontsize=9.2)
    ax_sr.set_ylim(*_smart_sr_ylim(srs, min_top=45.0, pad_frac=1.22, pad_abs=4.0))
    _style_ax(ax_sr, grid_axis="y")

    # Panel 2 & 3: AUROC & Benign-OOD FPR across signals
    for sig in signals:
        aurocs: list[float] = []
        benign_fprs: list[float] = []
        for _, cres in cond_items:
            g = cres.get("signals", {}).get(sig, {}).get("global_cp", {}).get(akey, {})
            aurocs.append(float(g.get("auroc", np.nan)))
            benign_fprs.append(float(g.get("benign_ood_fpr", np.nan)))
        ax_auc.plot(x, aurocs, "o-", lw=1.9, ms=5.5, label=sig)
        ax_fpr.plot(x, benign_fprs, "s-", lw=1.9, ms=5.5, label=sig)

    ax_auc.axhline(0.5, color="k", ls=":", lw=1.0, alpha=0.5)
    ax_auc.set_title("Failure AUROC", fontsize=10.5, fontweight="bold")
    ax_auc.set_xticks(x)
    ax_auc.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.2)
    ax_auc.set_ylabel("AUROC", fontsize=9.2)
    ax_auc.set_ylim(0.35, 1.04)
    _style_ax(ax_auc)
    ax_auc.legend(fontsize=8.0, loc="lower left", frameon=True, framealpha=0.9)

    ax_fpr.axhline(alpha, color="#d62728", ls="--", lw=1.3, label=f"target alpha={alpha:.2f}")
    ax_fpr.set_title("Benign-OOD FPR (Frozen eta)", fontsize=10.5, fontweight="bold")
    ax_fpr.set_xticks(x)
    ax_fpr.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.2)
    ax_fpr.set_ylabel("Benign-OOD FPR", fontsize=9.2)
    ax_fpr.set_ylim(-0.03, 1.05)
    _style_ax(ax_fpr)
    ax_fpr.legend(fontsize=8.0, loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_figure3_h2(
    clean_cal_df: pd.DataFrame,
    clean_test_df: pd.DataFrame | None,
    condition_dfs: dict[str, pd.DataFrame],
    h2_suite_res: dict[str, Any],
    out_path: str | Path,
    *,
    title_prefix: str = "H2 Latent Geometry Diagnostic",
) -> Path:
    """Render Figure 3: s_1step vs s_cos vs SIGReg r_t and Class B active-window timeline."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[str, dict[str, Any]]] = []
    if h2_suite_res.get("clean_reference") is not None:
        entries.append(("clean", h2_suite_res["clean_reference"]))
    for cname, cres in h2_suite_res.get("conditions", {}).items():
        entries.append((cname, cres))

    labels = [e[0] for e in entries]
    x = np.arange(len(labels))

    fig, (ax_geom, ax_scatter, ax_tl) = plt.subplots(1, 3, figsize=(11.8, 3.8), dpi=220)

    # Panel 1: Normalized geometry shifts relative to clean (or raw means)
    s1_means = [float(e[1]["latent_geometry"].get("mean_s_1step", np.nan)) for e in entries]
    sc_means = [float(e[1]["latent_geometry"].get("mean_s_cos", np.nan)) for e in entries]
    rt_means = [float(e[1]["latent_geometry"].get("mean_r_t", np.nan)) for e in entries]

    s1_base = s1_means[0] if (s1_means and np.isfinite(s1_means[0]) and s1_means[0] > 0) else 1.0
    sc_base = sc_means[0] if (sc_means and np.isfinite(sc_means[0]) and sc_means[0] > 0) else 1.0
    rt_base = rt_means[0] if (rt_means and np.isfinite(rt_means[0]) and rt_means[0] > 0) else 1.0

    w = 0.26
    ax_geom.bar(x - w, np.array(s1_means) / s1_base, width=w, label="s_1step / clean")
    ax_geom.bar(x, np.array(sc_means) / sc_base, width=w, label="s_cos / clean")
    ax_geom.bar(x + w, np.array(rt_means) / rt_base, width=w, label="r_t / clean")
    ax_geom.axhline(1.0, color="k", ls=":", lw=1.0)
    ax_geom.set_title("Relative Geometry Shift", fontsize=10.5, fontweight="bold")
    ax_geom.set_xticks(x)
    ax_geom.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.2)
    ax_geom.set_ylabel("Ratio vs Clean Mean", fontsize=9.2)
    _style_ax(ax_geom, grid_axis="y")
    ax_geom.legend(fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel 2: Step-level s_1step vs SIGReg r_t scatter for Clean vs Class A vs Class B
    pick_frames: list[tuple[str, pd.DataFrame, str]] = []
    if clean_test_df is not None and not clean_test_df.empty:
        pick_frames.append(("clean", clean_test_df, "#4c72b0"))
    for cname, cdf in condition_dfs.items():
        if "class_a" in cname and not any("class_a" in p[0] for p in pick_frames):
            pick_frames.append((cname, cdf, "#dd8452"))
        if "class_b" in cname and not any("class_b" in p[0] for p in pick_frames):
            pick_frames.append((cname, cdf, "#55a868"))
    for pname, pdf, col in pick_frames:
        sub = pdf[np.isfinite(pdf["s_1step"]) & np.isfinite(pdf["r_t"])]
        if len(sub) > 500:
            sub = sub.sample(500, random_state=42)
        if not sub.empty:
            ax_scatter.scatter(
                sub["r_t"],
                sub["s_1step"],
                s=18,
                alpha=0.45,
                color=col,
                label=pname,
            )
    ax_scatter.set_title("s_1step vs SIGReg r_t", fontsize=10.5, fontweight="bold")
    ax_scatter.set_xlabel("SIGReg Shell Drift r_t", fontsize=9.2)
    ax_scatter.set_ylabel("1-Step Surprise s_1step", fontsize=9.2)
    _style_ax(ax_scatter)
    if pick_frames:
        ax_scatter.legend(fontsize=8.0, frameon=True, framealpha=0.9)

    # Panel 3: Class B active-window timeline (10 <= step_idx < 25)
    class_b_candidates = [
        (cname, cdf) for cname, cdf in condition_dfs.items() if "class_b" in cname
    ]
    _style_ax(ax_tl)
    if class_b_candidates:
        cb_name, cb_df = class_b_candidates[min(1, len(class_b_candidates) - 1)]
        if clean_test_df is not None and not clean_test_df.empty:
            cl_grp = (
                clean_test_df[np.isfinite(clean_test_df["s_1step"])]
                .groupby("step_idx")["s_1step"]
                .mean()
            )
            if not cl_grp.empty:
                ax_tl.plot(cl_grp.index, cl_grp.values, "o--", lw=1.7, ms=4.5, color="#4c72b0", label="clean s_1step")
        cb_s1 = cb_df[np.isfinite(cb_df["s_1step"])].groupby("step_idx")["s_1step"].mean()
        cb_rt = cb_df[np.isfinite(cb_df["r_t"])].groupby("step_idx")["r_t"].mean()
        if not cb_s1.empty:
            ax_tl.plot(cb_s1.index, cb_s1.values, "s-", lw=1.8, ms=4.5, color="#55a868", label=f"{cb_name} s_1step")
        if not cb_rt.empty:
            ax_tl.plot(cb_rt.index, cb_rt.values, "^:", lw=1.6, ms=4.5, color="#c44e52", label=f"{cb_name} r_t")
        if "perturbation_active" in cb_df.columns:
            act_steps = cb_df.loc[cb_df["perturbation_active"].astype(bool), "step_idx"]
            if not act_steps.empty:
                ax_tl.axvspan(
                    float(act_steps.min()),
                    float(act_steps.max()),
                    color="#55a868",
                    alpha=0.14,
                    label="patch active",
                )
        ax_tl.set_title("Class B Active Window", fontsize=10.5, fontweight="bold")
        ax_tl.set_xlabel("Env Step", fontsize=9.2)
        ax_tl.set_ylabel("Mean Signal Value", fontsize=9.2)
        ax_tl.legend(fontsize=7.8, frameon=True, framealpha=0.9)
    else:
        ax_tl.set_title("Class B Active Window", fontsize=10.5, fontweight="bold")
        ax_tl.text(0.5, 0.5, "No Class B condition", ha="center", va="center", fontsize=9.5)

    fig.tight_layout(pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def format_table2_h3_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Table 2 H3 (50%-budget operating point) rows as Markdown."""
    header = (
        "| Regime | Strategy | Operating Point | SR (%) | Mean N_CEM | AUCSC | ΔSR vs Fixed-K Frontier | ΔSR vs K=5 (95% CI) | ΔSR vs Random (95% CI) |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        dk5 = (
            f"{_fmt_num(r['delta_vs_k5_pp'], 1)} "
            f"[{_fmt_num(r['delta_vs_k5_ci_low'], 1)}, {_fmt_num(r['delta_vs_k5_ci_high'], 1)}]"
        )
        drnd = (
            f"{_fmt_num(r['delta_vs_random_pp'], 1)} "
            f"[{_fmt_num(r['delta_vs_random_ci_low'], 1)}, {_fmt_num(r['delta_vs_random_ci_high'], 1)}]"
        )
        lines.append(
            f"| {r['regime']} | `{r['strategy']}` | `{r['op_label']}` | "
            f"{_fmt_num(r['success_rate_pct'], 1)} | {_fmt_num(r['mean_cem_calls'], 2)} | "
            f"{_fmt_num(r['aucsc'], 1)} | {_fmt_num(r['delta_vs_fixed_k_frontier_pp'], 1)} | "
            f"{dk5} | {drnd} |"
        )
    return "\n".join(lines) + "\n"


def format_ledger_d_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Ledger D (all Phase 4 sweep points) as Markdown."""
    header = (
        "| Regime | Strategy | Label | N | SR (%) | Mean N_CEM | Pred Passes | AUCSC | ΔSR vs Frontier | ΔSR vs K=5 |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['regime']} | `{r['strategy']}` | `{r['label']}` | "
            f"{int(r['n_episodes'])} | {_fmt_num(r['success_rate_pct'], 1)} | "
            f"{_fmt_num(r['mean_cem_calls'], 2)} | {_fmt_num(r['mean_pred_passes'], 0)} | "
            f"{_fmt_num(r['aucsc'], 1)} | {_fmt_num(r['delta_vs_fixed_k_frontier_pp'], 1)} | "
            f"{_fmt_num(r['delta_vs_k5_pp'], 1)} |"
        )
    return "\n".join(lines) + "\n"


def plot_figure4_h3(
    h3_summary: dict[str, Any],
    timeline_dfs: dict[str, pd.DataFrame],
    out_path: str | Path,
    *,
    title_prefix: str = "H3 Compute-Matched Adaptive Replanning (Push-T)",
) -> Path:
    """Render Figure 4: Pareto curves (1x3 for 2 regimes, 2x2 for 3 regimes) + trigger timeline."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    regimes = h3_summary.get("regimes", {})
    regime_order = list(regimes.keys())[:3]

    # Use a compact 1x(N+1) strip for 1-2 regimes so there is never an empty quadrant.
    if len(regime_order) <= 2:
        ncols = max(2, len(regime_order) + 1)
        fig, axes = plt.subplots(1, ncols, figsize=(4.0 * ncols, 3.8), dpi=220)
        axes_list = list(np.atleast_1d(axes).ravel())
        regime_axes = axes_list[: len(regime_order)]
        ax_tl = axes_list[-1]
        unused_axes = axes_list[len(regime_order) : -1]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), dpi=220)
        regime_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]
        ax_tl = axes[1, 1]
        unused_axes = []

    strat_styles = {
        "fixed_k": ("#4c72b0", "o-", "Fixed-K"),
        "random": ("#7f7f7f", "s--", "Random"),
        "planner_cost": ("#dd8452", "^:", "Planner-Cost"),
        "fixed_surprise": ("#55a868", "D-.", "Fixed-Surprise"),
        "adarep": ("#c44e52", "*-", "AdaReP"),
    }

    for ax, reg_key in zip(regime_axes, regime_order):
        reg_res = regimes[reg_key]
        pts = reg_res.get("points", [])
        by_strat: dict[str, list[dict[str, Any]]] = {}
        all_ys: list[float] = []
        for p in pts:
            by_strat.setdefault(p["strategy"], []).append(p)
            all_ys.append(float(p["success_rate_pct"]))

        for strat, spts in by_strat.items():
            spts_sorted = sorted(spts, key=lambda x: x["mean_cem_calls"])
            xs = [p["mean_cem_calls"] for p in spts_sorted]
            ys = [p["success_rate_pct"] for p in spts_sorted]
            col, fmt, nice_name = strat_styles.get(
                strat, ("#333333", "o-", strat)
            )
            auc = reg_res.get("strategies", {}).get(strat, {}).get("aucsc", float("nan"))
            lbl = f"{nice_name} ({auc:.1f})" if np.isfinite(auc) else nice_name
            ms = 8.0 if strat == "adarep" else 6.5
            ax.plot(xs, ys, fmt, color=col, lw=2.0, ms=ms, label=lbl)

        ax.set_title(f"{reg_key.replace('_', ' ').title()}: SR vs Mean N_CEM", fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Mean CEM Calls / Episode", fontsize=9.2)
        ax.set_ylabel("Success Rate (%)", fontsize=9.2)
        ax.set_ylim(*_smart_sr_ylim(all_ys, min_top=18.0, pad_frac=1.40, pad_abs=3.0))
        _style_ax(ax)
        ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)

    for ax in unused_axes:
        ax.axis("off")

    # Trigger-firing probability timeline
    _style_ax(ax_tl)
    if timeline_dfs:
        for idx, (label, df) in enumerate(timeline_dfs.items()):
            if df.empty:
                continue
            grp = (
                df.groupby("step_idx")
                .agg(
                    replan_rate=("replanned", "mean"),
                    mean_s1=("s_1step", "mean"),
                )
                .reset_index()
            )
            col = "#c44e52" if idx == 0 else "#55a868"
            short_lbl = label.replace("class_c:", "C:").replace("class_d:", "D:")
            ax_tl.plot(
                grp["step_idx"],
                grp["replan_rate"],
                "o-" if idx == 0 else "s--",
                color=col,
                lw=1.7,
                ms=3.8,
                label=short_lbl,
            )
            if "perturbation_active" in df.columns:
                act_steps = df.loc[df["perturbation_active"].astype(bool), "step_idx"]
                if not act_steps.empty and idx == 0:
                    lo, hi = float(act_steps.min()), float(act_steps.max())
                    if lo == hi:
                        ax_tl.axvline(lo, color="#dd8452", ls=":", lw=1.4, label="shock @ t=10")
                    else:
                        ax_tl.axvspan(lo, hi, color="#dd8452", alpha=0.14, label="perturbation")
        ax_tl.set_title("Trigger Firing Rate", fontsize=10.2, fontweight="bold")
        ax_tl.set_xlabel("Env Step", fontsize=9.2)
        ax_tl.set_ylabel("Fraction Replanning", fontsize=9.2)
        ax_tl.set_ylim(-0.04, 1.08)
        ax_tl.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)
    else:
        ax_tl.set_title("Trigger Firing Timeline", fontsize=10.2, fontweight="bold")
        ax_tl.text(0.5, 0.5, "No timeline data", ha="center", va="center", fontsize=9.5)

    fig.tight_layout(pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def format_phase5_h2_fixes_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Phase 5 offline H2 fix re-scoring comparison into a Markdown table."""
    header = (
        "| Condition | Fix | Kind | N | SR (%) | AUROC | TPR | Precision | Benign-OOD FPR | TWA |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['condition']} | `{r['fix']}` | {r['kind']} | "
            f"{int(r['n_episodes'])} | {_fmt_num(r['sr_pct'], 1)} | "
            f"{_fmt_num(r['auroc'], 3)} | {_fmt_num(r['tpr'], 3)} | "
            f"{_fmt_num(r['precision'], 3)} | {_fmt_num(r['benign_ood_fpr'], 3)} | "
            f"{_fmt_num(r['twa'], 3)} |"
        )
    return "\n".join(lines) + "\n"


def format_phase5_live_fixes_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Phase 5 live distractor-fix comparison vs Phase 4 baselines into Markdown."""
    header = (
        "| Regime | Condition | Strategy | N | SR (%) | Mean N_CEM | Pred Passes | "
        "ΔSR vs K=5 | ΔSR vs FS | ΔN_CEM vs FS | ΔSR vs AdaReP |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['regime']} | `{r['label']}` | `{r['strategy']}` | "
            f"{int(r['n_episodes'])} | {_fmt_num(r['success_rate_pct'], 1)} | "
            f"{_fmt_num(r['mean_cem_calls'], 2)} | {_fmt_num(r['mean_pred_passes'], 0)} | "
            f"{_fmt_num(r['delta_sr_vs_k5_pp'], 1)} | {_fmt_num(r['delta_sr_vs_fs_pp'], 1)} | "
            f"{_fmt_num(r['delta_cem_vs_fs'], 2)} | {_fmt_num(r['delta_sr_vs_adarep_pp'], 1)} |"
        )
    return "\n".join(lines) + "\n"


def _short_live_label(regime: str, label: str) -> str:
    reg_tag = "C" if "class_c" in regime else ("D" if "class_d" in regime else regime[:3])
    short = (
        label.replace("gated_median_progress", "gated_med")
        .replace("gated_reeval", "gated_reev")
        .replace("fixed_surprise_", "FS_")
        .replace("planner_cost_", "PC_")
        .replace("random_matched_", "Rnd_")
        .replace("fixed_k_", "K=")
        .replace("adarep_", "Ada_")
    )
    return f"{reg_tag}:{short}"


def plot_figure5_fixes(
    h2_fixes_res: dict[str, Any],
    live_fixes_res: dict[str, Any] | None,
    out_path: str | Path,
    *,
    title_prefix: str = "Phase 5: Zero-Retraining Inference Fixes (Push-T)",
) -> Path:
    """Render Figure 5: offline benign-OOD FPR / AUROC fixes + optional live H3 comparison."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = h2_fixes_res.get("rows", [])
    live_rows = (live_fixes_res or {}).get("rows", [])
    has_live = len(live_rows) > 0

    ncols = 3 if has_live else 2
    fig, axes = plt.subplots(
        1, ncols, figsize=(12.2 if ncols == 3 else 8.8, 4.1), dpi=220
    )
    if ncols == 2:
        ax_fpr, ax_auc = axes
        ax_live = None
    else:
        ax_fpr, ax_auc, ax_live = axes

    fix_order = [
        "s_1step",
        "s_plan_norm",
        "s_cos",
        "goal_cost",
        "s_med_sub_w3",
        "s_med_sub_w5",
        "and_s1_elite_std",
        "and_s1_goal_cost",
        "and_splan_elite_std",
        "and_s1_progress_stall",
    ]
    present_fixes = [f for f in fix_order if any(r["fix"] == f for r in rows)]
    df_rows = pd.DataFrame(rows) if rows else pd.DataFrame()

    # Panel A: Benign-OOD FPR across class_b conditions
    if not df_rows.empty and present_fixes:
        b_conds = [c for c in sorted(df_rows["condition"].unique()) if "class_b" in c]
        if not b_conds:
            b_conds = [c for c in sorted(df_rows["condition"].unique()) if c != "clean"]
        x = np.arange(len(present_fixes))
        width = 0.78 / max(len(b_conds), 1)
        colors = ["#4c72b0", "#dd8452", "#c44e52", "#8172b3"]
        for i, cond in enumerate(b_conds[:4]):
            vals = []
            for f in present_fixes:
                sub = df_rows[(df_rows["condition"] == cond) & (df_rows["fix"] == f)]
                vals.append(
                    float(sub["benign_ood_fpr"].iloc[0])
                    if not sub.empty and np.isfinite(sub["benign_ood_fpr"].iloc[0])
                    else 0.0
                )
            ax_fpr.bar(
                x + (i - (len(b_conds[:4]) - 1) / 2) * width,
                vals,
                width=width,
                color=colors[i % len(colors)],
                label=cond,
            )
        ax_fpr.axhline(0.05, color="#333333", ls="--", lw=1.1, label="alpha=0.05")
        ax_fpr.set_xticks(x)
        ax_fpr.set_xticklabels(present_fixes, rotation=35, ha="right", fontsize=7.8)
        ax_fpr.set_ylim(0, 1.05)
        ax_fpr.set_ylabel("Benign-OOD FPR", fontsize=9.2)
        ax_fpr.set_title("Benign-OOD FPR (Class B)", fontsize=10.2, fontweight="bold")
        _style_ax(ax_fpr, grid_axis="y")
        ax_fpr.legend(fontsize=7.6, frameon=True, framealpha=0.9)

        # Panel B: Mean Failure AUROC across distracted conditions
        dist_conds = [c for c in sorted(df_rows["condition"].unique()) if c != "clean"]
        a_conds = [c for c in dist_conds if "class_a" in c] or dist_conds
        au_a = [
            float(np.nanmean(df_rows[(df_rows["condition"].isin(a_conds)) & (df_rows["fix"] == f)]["auroc"]))
            for f in present_fixes
        ]
        au_b = [
            float(np.nanmean(df_rows[(df_rows["condition"].isin(b_conds)) & (df_rows["fix"] == f)]["auroc"]))
            for f in present_fixes
        ]
        ax_auc.bar(x - 0.19, np.nan_to_num(au_a, nan=0.0), width=0.36, color="#55a868", label="Class A mean")
        ax_auc.bar(x + 0.19, np.nan_to_num(au_b, nan=0.0), width=0.36, color="#8172b3", label="Class B mean")
        ax_auc.axhline(0.5, color="#888888", ls=":", lw=1.0)
        ax_auc.set_xticks(x)
        ax_auc.set_xticklabels(present_fixes, rotation=35, ha="right", fontsize=7.8)
        ax_auc.set_ylim(0.25, 1.04)
        ax_auc.set_ylabel("Failure AUROC", fontsize=9.2)
        ax_auc.set_title("Mean AUROC Under Distractors", fontsize=10.2, fontweight="bold")
        _style_ax(ax_auc, grid_axis="y")
        ax_auc.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.9)

    # Panel C: Live Regime 2/3 Compute-Matched SR vs Mean N_CEM
    if ax_live is not None and live_rows:
        df_live = pd.DataFrame(live_rows)
        for is_p5, col, marker, lbl_grp in [
            (False, "#7f7f7f", "o", "Phase 4 Baselines"),
            (True, "#c44e52", "*", "Phase 5 Live Fixes"),
        ]:
            sub = df_live[df_live["is_phase5"] == is_p5]
            if sub.empty:
                continue
            ax_live.scatter(
                sub["mean_cem_calls"],
                sub["success_rate_pct"],
                c=col,
                marker=marker,
                s=130 if is_p5 else 65,
                label=lbl_grp,
                zorder=4 if is_p5 else 3,
            )

        # Place short annotations with simple vertical staggering for overlapping coords
        placed: list[tuple[float, float]] = []
        for _, row in df_live.sort_values(["mean_cem_calls", "success_rate_pct"]).iterrows():
            px = float(row["mean_cem_calls"])
            py = float(row["success_rate_pct"])
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            dy = 5
            for ox, oy in placed:
                if abs(px - ox) < 0.25 and abs(py - oy) < 1.2:
                    dy = -11 if dy > 0 else 11
            placed.append((px, py))
            ax_live.annotate(
                _short_live_label(str(row["regime"]), str(row["label"])),
                (px, py),
                textcoords="offset points",
                xytext=(4, dy),
                fontsize=7.2,
                fontweight="bold" if bool(row["is_phase5"]) else "normal",
                color="#8c1d18" if bool(row["is_phase5"]) else "#333333",
            )

        ax_live.set_xlabel("Mean CEM Calls / Episode", fontsize=9.2)
        ax_live.set_ylabel("Success Rate (%)", fontsize=9.2)
        ax_live.set_title("Live Compute vs SR (Class C/D)", fontsize=10.2, fontweight="bold")
        ax_live.set_ylim(
            *_smart_sr_ylim(df_live["success_rate_pct"].to_numpy(), min_top=15.0, pad_frac=1.32, pad_abs=1.5)
        )
        _style_ax(ax_live)
        ax_live.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def format_phase6_h1_compare_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Phase 6 H1 side-by-side comparison (LeWM vs dinowm_noprop) as Markdown."""
    header = (
        "| Signal | LeWM AUROC | DINO-WM AUROC | ΔAUROC | LeWM TPR | DINO-WM TPR | "
        "LeWM FPR | DINO-WM FPR | LeWM TWA | DINO-WM TWA |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| `{r['signal']}` | {_fmt_num(r['lewm_global_auroc'], 3)} | "
            f"{_fmt_num(r['dinowm_global_auroc'], 3)} | {_fmt_num(r['delta_auroc'], 3)} | "
            f"{_fmt_num(r['lewm_global_tpr'], 3)} | {_fmt_num(r['dinowm_global_tpr'], 3)} | "
            f"{_fmt_num(r['lewm_global_fpr'], 3)} | {_fmt_num(r['dinowm_global_fpr'], 3)} | "
            f"{_fmt_num(r['lewm_twa'], 3)} | {_fmt_num(r['dinowm_twa'], 3)} |"
        )
    return "\n".join(lines) + "\n"


def format_phase6_h2_compare_markdown(rows: list[dict[str, Any]]) -> str:
    """Format Phase 6 H2 side-by-side comparison (LeWM vs dinowm_noprop) as Markdown."""
    header = (
        "| Condition | Signal | LeWM SR (%) | DINO-WM SR (%) | LeWM AUROC | DINO-WM AUROC | "
        "ΔAUROC | LeWM Benign FPR | DINO-WM Benign FPR | ΔFPR |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['condition']} | `{r['signal']}` | "
            f"{_fmt_num(r['lewm_sr_pct'], 1)} | {_fmt_num(r['dinowm_sr_pct'], 1)} | "
            f"{_fmt_num(r['lewm_auroc'], 3)} | {_fmt_num(r['dinowm_auroc'], 3)} | "
            f"{_fmt_num(r['delta_auroc'], 3)} | {_fmt_num(r['lewm_benign_ood_fpr'], 3)} | "
            f"{_fmt_num(r['dinowm_benign_ood_fpr'], 3)} | {_fmt_num(r['delta_benign_ood_fpr'], 3)} |"
        )
    return "\n".join(lines) + "\n"


def plot_figure6_lewm_vs_dinowm(
    compare_summary: dict[str, Any],
    out_path: str | Path,
    *,
    title_prefix: str = "Phase 6: LeWM vs DINO-WM (dinowm_noprop) on Push-T",
) -> Path:
    """Render Figure 6: H1 AUROC, H2 Plan SR, and H2 Failure AUROC / Benign-OOD FPR comparison."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), dpi=220)
    ax_h1, ax_sr, ax_h2 = axes

    h1_rows = compare_summary.get("h1_rows", [])
    h2_rows = compare_summary.get("h2_rows", [])
    clean_sr = compare_summary.get("clean_sr_pct", {})

    # Panel 1: H1 Global AUROC
    h1_focus = ["s_1step", "s_plan_norm", "s_cos", "r_t", "elite_std", "goal_cost"]
    h1_present = [r for r in h1_rows if r["signal"] in h1_focus] or h1_rows[:6]
    _style_ax(ax_h1, grid_axis="y")
    if h1_present:
        xs = np.arange(len(h1_present))
        l_vals = [float(r["lewm_global_auroc"]) if np.isfinite(r["lewm_global_auroc"]) else 0.0 for r in h1_present]
        d_vals = [float(r["dinowm_global_auroc"]) if np.isfinite(r["dinowm_global_auroc"]) else 0.0 for r in h1_present]
        ax_h1.bar(xs - 0.19, l_vals, width=0.36, color="#4c72b0", label="LeWM")
        ax_h1.bar(xs + 0.19, d_vals, width=0.36, color="#dd8452", label="dinowm_noprop")
        ax_h1.axhline(0.5, color="#888888", ls=":", lw=1.0)
        ax_h1.set_xticks(xs)
        ax_h1.set_xticklabels([r["signal"] for r in h1_present], rotation=30, ha="right", fontsize=8.2)
        ax_h1.set_ylim(0, 1.05)
        ax_h1.set_ylabel("Clean Failure AUROC", fontsize=9.2)
        ax_h1.set_title("H1 Clean Failure Detection", fontsize=10.2, fontweight="bold")
        ax_h1.legend(fontsize=8.0, frameon=True, framealpha=0.9)
    else:
        ax_h1.text(0.5, 0.5, "No H1 data", ha="center", va="center", fontsize=9.5)

    # Panel 2: Plan SR (%) across Clean & Distracted Conditions
    df_h2 = pd.DataFrame(h2_rows) if h2_rows else pd.DataFrame()
    conds_sr: list[tuple[str, float, float]] = []
    l_cl = float(clean_sr.get("lewm", float("nan")))
    d_cl = float(clean_sr.get("dinowm_noprop", float("nan")))
    if np.isfinite(l_cl) or np.isfinite(d_cl):
        conds_sr.append(("clean", l_cl, d_cl))
    if not df_h2.empty:
        for cond, sub in df_h2.groupby("condition", sort=False):
            conds_sr.append(
                (str(cond), float(sub["lewm_sr_pct"].iloc[0]), float(sub["dinowm_sr_pct"].iloc[0]))
            )
    _style_ax(ax_sr, grid_axis="y")
    if conds_sr:
        xs2 = np.arange(len(conds_sr))
        l_srs = [v[1] if np.isfinite(v[1]) else 0.0 for v in conds_sr]
        d_srs = [v[2] if np.isfinite(v[2]) else 0.0 for v in conds_sr]
        ax_sr.bar(xs2 - 0.19, l_srs, width=0.36, color="#4c72b0", label="LeWM")
        ax_sr.bar(xs2 + 0.19, d_srs, width=0.36, color="#dd8452", label="dinowm_noprop")
        ax_sr.set_xticks(xs2)
        ax_sr.set_xticklabels([v[0] for v in conds_sr], rotation=30, ha="right", fontsize=8.2)
        ax_sr.set_ylim(*_smart_sr_ylim(l_srs + d_srs, min_top=42.0, pad_frac=1.22, pad_abs=4.0))
        ax_sr.set_ylabel("Plan Success Rate (%)", fontsize=9.2)
        ax_sr.set_title("Planning SR: Clean vs Distractors", fontsize=10.2, fontweight="bold")
        ax_sr.legend(fontsize=8.0, frameon=True, framealpha=0.9)
    else:
        ax_sr.text(0.5, 0.5, "No H2 SR data", ha="center", va="center", fontsize=9.5)

    # Panel 3: H2 AUROC & Benign-OOD FPR for primary surprise (s_1step) across distractors
    _style_ax(ax_h2, grid_axis="y")
    if not df_h2.empty:
        pref_sig = "s_1step" if "s_1step" in set(df_h2["signal"]) else str(df_h2["signal"].iloc[0])
        sub = df_h2[df_h2["signal"] == pref_sig]
        xs3 = np.arange(len(sub))
        w = 0.2
        l_au = np.nan_to_num(sub["lewm_auroc"].to_numpy(dtype=np.float64), nan=0.0)
        d_au = np.nan_to_num(sub["dinowm_auroc"].to_numpy(dtype=np.float64), nan=0.0)
        l_fp = np.nan_to_num(sub["lewm_benign_ood_fpr"].to_numpy(dtype=np.float64), nan=0.0)
        d_fp = np.nan_to_num(sub["dinowm_benign_ood_fpr"].to_numpy(dtype=np.float64), nan=0.0)
        ax_h2.bar(xs3 - 1.5 * w, l_au, width=w, color="#4c72b0", label="LeWM AUROC")
        ax_h2.bar(xs3 - 0.5 * w, d_au, width=w, color="#dd8452", label="DINO-WM AUROC")
        ax_h2.bar(xs3 + 0.5 * w, l_fp, width=w, color="#8da0cb", hatch="//", label="LeWM Benign FPR")
        ax_h2.bar(xs3 + 1.5 * w, d_fp, width=w, color="#fc8d62", hatch="//", label="DINO-WM Benign FPR")
        ax_h2.set_xticks(xs3)
        ax_h2.set_xticklabels(sub["condition"].tolist(), rotation=30, ha="right", fontsize=8.2)
        ax_h2.set_ylim(0, 1.08)
        ax_h2.set_ylabel("Score / Rate", fontsize=9.2)
        ax_h2.set_title(f"H2 {pref_sig}: AUROC & Benign FPR", fontsize=10.2, fontweight="bold")
        ax_h2.legend(fontsize=7.2, ncol=2, loc="upper left", frameon=True, framealpha=0.9)
    else:
        ax_h2.text(0.5, 0.5, "No H2 distraction data", ha="center", va="center", fontsize=9.5)

    fig.tight_layout(pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out