"""CPU-only Table 1 formatting and Figure 1 plotting for Phase 2 H1 analysis."""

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

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)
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
            ax_roc.plot(fpr, tpr, lw=1.8, label=f"{sig} (AUROC={auroc:.3f})")

            prec, rec, _ = precision_recall_curve(y[valid], s[valid])
            auprc = average_precision_score(y[valid], s[valid])
            ax_pr.plot(rec, prec, lw=1.8, label=f"{sig} (AUPRC={auprc:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax_roc.set_title(f"{title_prefix}: Episode ROC")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    if has_two_classes:
        ax_roc.legend(fontsize=8, loc="lower right")
    else:
        ax_roc.text(0.5, 0.5, "Single-class split", ha="center", va="center")

    ax_pr.set_title(f"{title_prefix}: Episode Precision-Recall")
    ax_pr.set_xlabel("Recall (Failure TPR)")
    ax_pr.set_ylabel("Precision")
    if has_two_classes:
        ax_pr.legend(fontsize=8, loc="lower left")
    else:
        ax_pr.text(0.5, 0.5, "Single-class split", ha="center", va="center")

    # Helper to plot an episode timeline
    def _plot_ep(ax, ep_info: dict[str, Any] | None, subtitle: str, eta: float | None):
        if not ep_info:
            ax.set_title(subtitle)
            ax.text(0.5, 0.5, "No qualifying episode", ha="center", va="center")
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
                lw=1.6,
                ms=4,
                label="s_1step",
                color="#1f77b4",
            )
        if sp_mask.any():
            ax.plot(
                steps[sp_mask],
                ep_rows.loc[sp_mask, "s_plan_norm"],
                "s--",
                lw=1.5,
                ms=4,
                label="s_plan_norm",
                color="#d62728",
            )
        if eta is not None and np.isfinite(eta):
            ax.axhline(eta, color="#d62728", ls=":", lw=1.2, label=f"eta={eta:.2f}")
        t_alarm = ep_info.get("t_alarm")
        if t_alarm is not None and np.isfinite(t_alarm):
            ax.axvline(float(t_alarm), color="#ff7f0e", ls="-.", lw=1.2, label=f"alarm@{int(t_alarm)}")

        if "goal_cost" in ep_rows.columns and np.isfinite(ep_rows["goal_cost"]).any():
            gc_mask = np.isfinite(ep_rows["goal_cost"])
            ax2 = ax.twinx()
            ax2.plot(
                steps[gc_mask],
                ep_rows.loc[gc_mask, "goal_cost"],
                "^-",
                lw=1.3,
                ms=4,
                color="#2ca02c",
                alpha=0.8,
                label="goal_cost",
            )
            ax2.set_ylabel("goal_cost", color="#2ca02c", fontsize=8)
            ax2.tick_params(axis="y", labelcolor="#2ca02c", labelsize=8)

        ax.set_title(f"{subtitle} (seed={ep_info.get('seed')})", fontsize=10)
        ax.set_xlabel("Env Step")
        ax.set_ylabel("Surprise")
        ax.legend(fontsize=7.5, loc="upper left")

    tp_ep = (audit_res.get("tp_failures") or [None])[0]
    fn_ep = (audit_res.get("fn_failures_myopia") or [None])[0]
    _plot_ep(ax_tp, tp_ep, "Dynamics-Slip Failure (Top TP)", audit_res.get("eta"))
    _plot_ep(ax_fn, fn_ep, "Horizon-Myopia Failure (Top FN)", audit_res.get("eta"))

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
