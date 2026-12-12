"""CPU-only CLI for Phase 2 H1 conformal calibration, Table 1, and Figure 1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import (
    PRIMARY_H1_SIGNALS,
    audit_qualitative_cases,
    evaluate_all_signals_h1,
    split_cal_test_by_seeds,
)
from src.plotting import (
    build_table1_rows,
    format_table1_markdown,
    plot_figure1_h1,
)


def parse_seeds(seeds_arg: str) -> list[int]:
    seeds: list[int] = []
    for token in seeds_arg.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(token))
    return seeds


def _infer_cal_test_seeds(
    df: pd.DataFrame,
    run_meta: dict[str, Any] | None,
    cal_seeds_arg: str | None,
    test_seeds_arg: str | None,
) -> tuple[list[int], list[int]]:
    if cal_seeds_arg and test_seeds_arg:
        return parse_seeds(cal_seeds_arg), parse_seeds(test_seeds_arg)

    if run_meta:
        c_seeds = run_meta.get("cal_seeds")
        t_seeds = run_meta.get("test_seeds")
        if c_seeds and t_seeds:
            return [int(x) for x in c_seeds], [int(x) for x in t_seeds]

    all_seeds = sorted(int(x) for x in df["seed"].unique())
    if len(all_seeds) < 2:
        raise ValueError("Need at least 2 distinct seeds to split cal and test.")
    mid = len(all_seeds) // 2
    return all_seeds[:mid], all_seeds[mid:]


def analyze_dataframe(
    df: pd.DataFrame,
    *,
    env_label: str,
    cal_seeds: list[int],
    test_seeds: list[int],
    output_dir: Path,
    n_boot: int = 1000,
    boot_seed: int = 42,
    audit_signal: str = "s_plan_norm",
    audit_alpha: float = 0.05,
) -> dict[str, Any]:
    """Run H1 evaluation, Table 1 row extraction, audit, and Figure 1 for one env."""
    cal_df, test_df = split_cal_test_by_seeds(df, cal_seeds, test_seeds)
    h1_res = evaluate_all_signals_h1(
        cal_df,
        test_df,
        signals=PRIMARY_H1_SIGNALS,
        alphas=(0.05, 0.10),
        n_boot=n_boot,
        boot_seed=boot_seed,
    )
    audit_res = audit_qualitative_cases(
        cal_df,
        test_df,
        signal=audit_signal,
        alpha=audit_alpha,
        top_k=5,
    )
    fig_slug = env_label.replace("/", "_").replace(":", "_")
    fig_path = plot_figure1_h1(
        cal_df,
        test_df,
        audit_res,
        output_dir / f"figure1_{fig_slug}.png",
        title_prefix=f"H1 ({env_label})",
    )
    table_rows = build_table1_rows(h1_res, env_label=env_label, alpha=audit_alpha)
    return {
        "env_label": env_label,
        "cal_seeds": cal_seeds,
        "test_seeds": test_seeds,
        "h1": h1_res,
        "audit": audit_res,
        "figure1_path": str(fig_path),
        "table1_rows": table_rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Phase 2 H1 Parquet telemetry into Table 1 & Figure 1."
    )
    parser.add_argument(
        "--parquet",
        required=True,
        help="Path to steps.parquet (or directory containing steps*.parquet).",
    )
    parser.add_argument(
        "--run-meta",
        default=None,
        help="Optional path to run_meta.json (auto-detected next to parquet if omitted).",
    )
    parser.add_argument("--cal-seeds", default=None, help="Calibration seeds e.g. '0-99'.")
    parser.add_argument("--test-seeds", default=None, help="Test seeds e.g. '100-199'.")
    parser.add_argument("--env-label", default=None, help="Optional environment label override.")
    parser.add_argument("--output-dir", default=None, help="Output directory for H1 artifacts.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Paired bootstrap replicates.")
    parser.add_argument("--boot-seed", type=int, default=42)
    parser.add_argument("--audit-signal", default="s_plan_norm")
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pq_input = Path(args.parquet)
    if pq_input.is_dir():
        pq_path = pq_input / "steps.parquet"
        if not pq_path.exists():
            candidates = sorted(pq_input.glob("steps*.parquet"))
            if not candidates:
                raise FileNotFoundError(f"No steps*.parquet found in {pq_input}")
            pq_path = candidates[0]
    else:
        pq_path = pq_input

    output_dir = Path(args.output_dir) if args.output_dir else (pq_path.parent / "h1_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    meta_path = Path(args.run_meta) if args.run_meta else (pq_path.parent / "run_meta.json")
    run_meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else None
    )

    df = pd.read_parquet(pq_path)
    if df.empty:
        raise ValueError(f"Parquet file {pq_path} is empty.")

    env_groups: list[tuple[str, pd.DataFrame]] = []
    if "env_name" in df.columns and args.env_label is None:
        for env_name, sub in df.groupby("env_name", sort=False):
            env_groups.append((str(env_name), sub.copy()))
    else:
        label = args.env_label or (
            str(df["env_name"].iloc[0]) if "env_name" in df.columns else "env"
        )
        env_groups.append((label, df))

    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "parquet": str(pq_path),
        "run_meta": str(meta_path) if meta_path.exists() else None,
        "n_boot": int(args.n_boot),
        "alpha": float(args.alpha),
        "envs": {},
    }

    for label, sub_df in env_groups:
        cal_seeds, test_seeds = _infer_cal_test_seeds(
            sub_df, run_meta, args.cal_seeds, args.test_seeds
        )
        res = analyze_dataframe(
            sub_df,
            env_label=label,
            cal_seeds=cal_seeds,
            test_seeds=test_seeds,
            output_dir=output_dir,
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
            audit_signal=args.audit_signal,
            audit_alpha=args.alpha,
        )
        summary["envs"][label] = {
            "cal_seeds": res["cal_seeds"],
            "test_seeds": res["test_seeds"],
            "figure1_path": res["figure1_path"],
            "h1": res["h1"],
            "audit": res["audit"],
        }
        all_rows.extend(res["table1_rows"])

    table_df = pd.DataFrame(all_rows)
    csv_path = output_dir / "table1_h1.csv"
    md_path = output_dir / "table1_h1.md"
    json_path = output_dir / "h1_summary.json"
    audit_path = output_dir / "qualitative_audit.json"

    table_df.to_csv(csv_path, index=False)
    md_text = format_table1_markdown(all_rows)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    audit_path.write_text(
        json.dumps(
            {k: v["audit"] for k, v in summary["envs"].items()}, indent=2
        ),
        encoding="utf-8",
    )

    print(f"[analyze_results] Wrote {json_path}, {csv_path}, {md_path}")
    print(md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
