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
    H2_SIGNALS,
    PRIMARY_H1_SIGNALS,
    audit_qualitative_cases,
    build_ledger_c_rows,
    build_ledger_d_rows,
    build_table2_h3_rows,
    compare_models_h1_h2,
    evaluate_all_signals_h1,
    evaluate_h2_suite,
    evaluate_h3_regime,
    evaluate_phase5_h2_fixes,
    evaluate_phase5_live_fixes,
    split_cal_test_by_seeds,
)
from src.plotting import (
    build_table1_rows,
    format_ledger_c_markdown,
    format_ledger_d_markdown,
    format_phase5_h2_fixes_markdown,
    format_phase5_live_fixes_markdown,
    format_phase6_h1_compare_markdown,
    format_phase6_h2_compare_markdown,
    format_table1_markdown,
    format_table2_h3_markdown,
    plot_figure1_h1,
    plot_figure2_h2,
    plot_figure3_h2,
    plot_figure4_h3,
    plot_figure5_fixes,
    plot_figure6_lewm_vs_dinowm,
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


def _resolve_parquet_path(path_arg: str) -> Path:
    pq_input = Path(path_arg)
    if not pq_input.exists() and not pq_input.is_absolute() and (REPO_ROOT / pq_input).exists():
        pq_input = REPO_ROOT / pq_input
    if pq_input.is_dir():
        pq_path = pq_input / "steps.parquet"
        if not pq_path.exists():
            candidates = sorted(pq_input.glob("steps*.parquet"))
            if not candidates:
                raise FileNotFoundError(f"No steps*.parquet found in {pq_input}")
            pq_path = candidates[0]
        return pq_path
    return pq_input


def _discover_h2_conditions(
    conditions_args: list[str], phase3_dir: str | None
) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    for item in conditions_args:
        for token in item.split(","):
            token = token.strip()
            if not token:
                continue
            if "=" in token:
                name, p_str = token.split("=", 1)
                discovered[name.strip()] = _resolve_parquet_path(p_str.strip())
            else:
                p = _resolve_parquet_path(token)
                discovered[p.parent.name] = p

    if phase3_dir:
        root = _resolve_dir_path(phase3_dir)
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and (sub / "steps.parquet").exists():
                discovered.setdefault(sub.name, sub / "steps.parquet")

    if not discovered:
        raise ValueError(
            "H2 mode requires --conditions name=path ... or --phase3-dir <dir>."
        )
    return discovered


def run_h2_mode(args: argparse.Namespace) -> int:
    clean_pq = _resolve_parquet_path(args.clean_parquet or args.parquet)
    clean_df = pd.read_parquet(clean_pq)
    if clean_df.empty:
        raise ValueError(f"Clean parquet {clean_pq} is empty.")

    meta_path = (
        Path(args.run_meta)
        if args.run_meta
        else (clean_pq.parent / "run_meta.json")
    )
    run_meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else None
    )

    cal_seeds, clean_test_seeds = _infer_cal_test_seeds(
        clean_df,
        run_meta,
        args.cal_seeds,
        args.clean_test_seeds or args.test_seeds,
    )
    clean_cal_df, clean_test_df = split_cal_test_by_seeds(
        clean_df, cal_seeds, clean_test_seeds
    )

    env_label = args.env_label or (
        str(clean_df["env_name"].iloc[0])
        if "env_name" in clean_df.columns
        else clean_pq.parent.name
    )
    fig_slug = env_label.replace("/", "_").replace(":", "_")

    cond_paths = _discover_h2_conditions(args.conditions, args.phase3_dir)
    cond_dfs = {cname: pd.read_parquet(cpath) for cname, cpath in cond_paths.items()}

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (
            Path(args.phase3_dir) / "h2_analysis"
            if args.phase3_dir
            else clean_pq.parent / "h2_analysis"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    h2_res = evaluate_h2_suite(
        clean_cal_df,
        clean_test_df,
        cond_dfs,
        env_label=env_label,
        signals=H2_SIGNALS,
        alphas=(0.05, 0.10),
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
    )
    rows = build_ledger_c_rows(h2_res, alpha=args.alpha)
    ledger_df = pd.DataFrame(rows)

    csv_path = output_dir / "ledger_c.csv"
    md_path = output_dir / "ledger_c.md"
    json_path = output_dir / "h2_summary.json"
    fig2_path = plot_figure2_h2(
        h2_res,
        output_dir / f"figure2_{fig_slug}.png",
        alpha=args.alpha,
        title_prefix=f"H2 ({env_label})",
    )
    fig3_path = plot_figure3_h2(
        clean_cal_df,
        clean_test_df,
        cond_dfs,
        h2_res,
        output_dir / f"figure3_{fig_slug}.png",
        title_prefix=f"H2 ({env_label})",
    )

    h2_payload = {
        "mode": "h2",
        "clean_parquet": str(clean_pq),
        "cal_seeds": cal_seeds,
        "clean_test_seeds": clean_test_seeds,
        "conditions": {k: str(v) for k, v in cond_paths.items()},
        "figure2_path": str(fig2_path),
        "figure3_path": str(fig3_path),
        "results": h2_res,
    }
    ledger_df.to_csv(csv_path, index=False)
    md_text = format_ledger_c_markdown(rows)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(h2_payload, indent=2), encoding="utf-8")

    print(
        f"[analyze_results:h2] Wrote {json_path}, {csv_path}, {md_path}, "
        f"{fig2_path}, {fig3_path}"
    )
    print(md_text, flush=True)
    return 0


def _infer_strategy_and_param(
    cond_dir: Path, meta: dict[str, Any] | None
) -> tuple[str, Any]:
    if meta:
        strat = meta.get("strategy") or meta.get("trigger")
        param = meta.get("trigger_param", meta.get("param"))
        if strat:
            return str(strat), param
    name = cond_dir.name
    for prefix in ("fixed_k", "random", "planner_cost", "fixed_surprise", "adarep"):
        if name.startswith(prefix):
            suffix = name[len(prefix) :].lstrip("_")
            return prefix, (suffix or None)
    return name, None


def run_h3_mode(args: argparse.Namespace) -> int:
    raw_phase4 = Path(args.phase4_dir or args.parquet or "outputs/phase4_h3/pusht")
    if not raw_phase4.exists() and not raw_phase4.is_absolute() and (REPO_ROOT / raw_phase4).exists():
        phase4_root = REPO_ROOT / raw_phase4
    else:
        phase4_root = raw_phase4
    if not phase4_root.exists():
        raise FileNotFoundError(f"Phase 4 directory not found: {phase4_root}")

    if args.output_dir:
        raw_out = Path(args.output_dir)
        output_dir = raw_out if (raw_out.is_absolute() or raw_phase4.exists()) else (REPO_ROOT / raw_out)
    else:
        output_dir = phase4_root / "h3_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    env_label = args.env_label or phase4_root.name or "pusht"
    fig_slug = env_label.replace("/", "_").replace(":", "_")

    regimes_out: dict[str, Any] = {}
    timeline_dfs: dict[str, pd.DataFrame] = {}

    for reg_dir in sorted(phase4_root.iterdir()):
        if not reg_dir.is_dir() or reg_dir.name in ("h3_analysis", "shards"):
            continue
        cond_runs: list[dict[str, Any]] = []
        for cond_dir in sorted(reg_dir.iterdir()):
            pq_file = cond_dir / "steps.parquet"
            if not (cond_dir.is_dir() and pq_file.exists()):
                continue
            df = pd.read_parquet(pq_file)
            if df.empty:
                continue
            sum_file = cond_dir / "eval_summary.json"
            meta_file = cond_dir / "run_meta.json"
            summary = (
                json.loads(sum_file.read_text(encoding="utf-8"))
                if sum_file.exists()
                else {}
            )
            meta = (
                json.loads(meta_file.read_text(encoding="utf-8"))
                if meta_file.exists()
                else {}
            )
            strat, param = _infer_strategy_and_param(cond_dir, summary or meta)
            cond_runs.append(
                {
                    "strategy": strat,
                    "label": cond_dir.name,
                    "param": param,
                    "df": df,
                    "summary": summary,
                }
            )
            if strat in ("adarep", "fixed_surprise") and (
                "class_c" in reg_dir.name or "class_d" in reg_dir.name or "regime_2" in reg_dir.name or "regime_3" in reg_dir.name
            ):
                tl_key = f"{reg_dir.name}/{cond_dir.name}"
                if len(timeline_dfs) < 2:
                    timeline_dfs[tl_key] = df

        if cond_runs:
            regimes_out[reg_dir.name] = evaluate_h3_regime(
                reg_dir.name,
                cond_runs,
                target_budget_ratio=float(args.target_budget_ratio),
                n_boot=args.n_boot,
                boot_seed=args.boot_seed,
            )

    if not regimes_out:
        raise ValueError(
            f"No regime/condition Parquet runs found under {phase4_root}"
        )

    h3_summary = {
        "mode": "h3",
        "phase4_dir": str(phase4_root),
        "env_label": env_label,
        "n_boot": int(args.n_boot),
        "target_budget_ratio": float(args.target_budget_ratio),
        "regimes": regimes_out,
    }
    t2_rows = build_table2_h3_rows(h3_summary)
    ld_rows = build_ledger_d_rows(h3_summary)

    t2_csv = output_dir / "table2_h3.csv"
    t2_md = output_dir / "table2_h3.md"
    ld_csv = output_dir / "ledger_d.csv"
    ld_md = output_dir / "ledger_d.md"
    json_path = output_dir / "h3_summary.json"
    fig4_path = plot_figure4_h3(
        h3_summary,
        timeline_dfs,
        output_dir / f"figure4_pareto_{fig_slug}.png",
        title_prefix=f"H3 Compute-Matched Adaptive Replanning ({env_label})",
    )

    pd.DataFrame(t2_rows).to_csv(t2_csv, index=False)
    pd.DataFrame(ld_rows).to_csv(ld_csv, index=False)
    t2_md_text = format_table2_h3_markdown(t2_rows)
    ld_md_text = format_ledger_d_markdown(ld_rows)
    t2_md.write_text(t2_md_text, encoding="utf-8")
    ld_md.write_text(ld_md_text, encoding="utf-8")
    h3_summary["figure4_path"] = str(fig4_path)
    json_path.write_text(json.dumps(h3_summary, indent=2), encoding="utf-8")

    print(
        f"[analyze_results:h3] Wrote {json_path}, {t2_csv}, {t2_md}, "
        f"{ld_csv}, {ld_md}, {fig4_path}"
    )
    print(t2_md_text, flush=True)
    return 0


def _resolve_dir_path(raw: str | Path) -> Path:
    p = Path(raw)
    if not p.exists() and not p.is_absolute() and (REPO_ROOT / p).exists():
        return REPO_ROOT / p
    return p


def _collect_regime_runs(root: Path) -> dict[str, list[dict[str, Any]]]:
    runs_by_regime: dict[str, list[dict[str, Any]]] = {}
    if not root.exists():
        return runs_by_regime
    for reg_dir in sorted(root.iterdir()):
        if not reg_dir.is_dir() or reg_dir.name in ("h3_analysis", "shards", "h2_analysis"):
            continue
        reg_runs: list[dict[str, Any]] = []
        for cond_dir in sorted(reg_dir.iterdir()):
            pq_file = cond_dir / "steps.parquet"
            if not (cond_dir.is_dir() and pq_file.exists()):
                continue
            df = pd.read_parquet(pq_file)
            if df.empty:
                continue
            sum_file = cond_dir / "eval_summary.json"
            meta_file = cond_dir / "run_meta.json"
            summary = json.loads(sum_file.read_text(encoding="utf-8")) if sum_file.exists() else {}
            meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            strat, param = _infer_strategy_and_param(cond_dir, summary or meta)
            reg_runs.append(
                {
                    "strategy": strat,
                    "label": cond_dir.name,
                    "param": param,
                    "df": df,
                    "summary": summary,
                }
            )
        if reg_runs:
            runs_by_regime[reg_dir.name] = reg_runs
    return runs_by_regime


def run_phase5_mode(args: argparse.Namespace) -> int:
    clean_pq_arg = args.clean_parquet or args.parquet or "outputs/phase2_h1/pusht/steps.parquet"
    clean_pq = _resolve_parquet_path(clean_pq_arg)

    env_label = args.env_label or "pusht"
    fig_slug = env_label.replace("/", "_").replace(":", "_")

    if args.output_dir:
        raw_out = Path(args.output_dir)
        if not raw_out.is_absolute() and not raw_out.exists():
            output_dir = REPO_ROOT / raw_out
        else:
            output_dir = raw_out
    else:
        output_dir = REPO_ROOT / "outputs" / "phase5_fixes" / fig_slug
    output_dir.mkdir(parents=True, exist_ok=True)

    p3_raw = args.phase3_dir or "outputs/phase3_h2/pusht"
    p3_dir = _resolve_dir_path(p3_raw) if not args.conditions else None

    p4_confirm_dir = _resolve_dir_path(args.phase4_confirm_dir or "outputs/phase4_h3/pusht_confirm")
    p5_live_dir = _resolve_dir_path(args.phase5_live_dir or f"outputs/phase5_fixes/{fig_slug}_live")
    baseline_runs = _collect_regime_runs(p4_confirm_dir) if p4_confirm_dir.exists() else {}
    live_runs = _collect_regime_runs(p5_live_dir) if p5_live_dir.exists() else {}

    h2_fixes: dict[str, Any] = {"rows": [], "conditions": {}}
    cal_seeds: list[int] = []
    clean_test_seeds: list[int] = []
    has_offline = clean_pq.exists() and (bool(args.conditions) or (p3_dir is not None and p3_dir.exists()))
    if not has_offline and not live_runs:
        raise FileNotFoundError(
            f"Neither offline Phase 2/3 data ({clean_pq}) nor live Phase 5 runs ({p5_live_dir}) found."
        )

    if has_offline:
        clean_df = pd.read_parquet(clean_pq)
        if clean_df.empty:
            raise ValueError(f"Clean parquet {clean_pq} is empty.")
        meta_path = Path(args.run_meta) if args.run_meta else (clean_pq.parent / "run_meta.json")
        run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        cal_seeds, clean_test_seeds = _infer_cal_test_seeds(
            clean_df, run_meta, args.cal_seeds, args.clean_test_seeds or args.test_seeds
        )
        clean_cal_df, clean_test_df = split_cal_test_by_seeds(clean_df, cal_seeds, clean_test_seeds)
        cond_paths = _discover_h2_conditions(args.conditions, str(p3_dir) if p3_dir else None)
        cond_dfs = {cname: pd.read_parquet(cpath) for cname, cpath in cond_paths.items()}
        h2_fixes = evaluate_phase5_h2_fixes(
            clean_cal_df,
            clean_test_df,
            cond_dfs,
            env_label=env_label,
            alphas=(float(args.alpha),),
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
        )
        h2_rows = h2_fixes["rows"]
        pd.DataFrame(h2_rows).to_csv(output_dir / "phase5_h2_fixes.csv", index=False)
        h2_md_text = format_phase5_h2_fixes_markdown(h2_rows)
        (output_dir / "phase5_h2_fixes.md").write_text(h2_md_text, encoding="utf-8")
    else:
        h2_md_text = ""

    live_fixes: dict[str, Any] | None = None
    if live_runs:
        live_fixes = evaluate_phase5_live_fixes(
            baseline_runs,
            live_runs,
            n_boot=args.n_boot,
            boot_seed=args.boot_seed,
        )
        live_rows = live_fixes["rows"]
        pd.DataFrame(live_rows).to_csv(output_dir / "phase5_live_fixes.csv", index=False)
        live_md_text = format_phase5_live_fixes_markdown(live_rows)
        (output_dir / "phase5_live_fixes.md").write_text(live_md_text, encoding="utf-8")
        (output_dir / "phase5_live_fixes.json").write_text(
            json.dumps({"mode": "phase5_live", "rows": live_rows, "regimes": live_fixes["regimes"]}, indent=2),
            encoding="utf-8",
        )

    fig5_path = plot_figure5_fixes(
        h2_fixes,
        live_fixes,
        output_dir / f"figure5_fixes_{fig_slug}.png",
        title_prefix=f"Phase 5 Zero-Retraining Inference Fixes ({env_label})",
    )

    h2_json = output_dir / "phase5_h2_fixes.json"
    h2_csv = output_dir / "phase5_h2_fixes.csv"
    h2_md = output_dir / "phase5_h2_fixes.md"
    payload = {
        "mode": "phase5",
        "clean_parquet": str(clean_pq) if has_offline else None,
        "cal_seeds": cal_seeds,
        "clean_test_seeds": clean_test_seeds,
        "figure5_path": str(fig5_path),
        "h2_fixes": h2_fixes if has_offline else None,
        "live_fixes": live_fixes,
    }
    h2_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[analyze_results:phase5] Wrote {h2_json} and {fig5_path}")
    if h2_md_text:
        print(f"[analyze_results:phase5] Offline H2 fixes -> {h2_csv}, {h2_md}")
        print(h2_md_text, flush=True)
    if live_fixes:
        print("=== LIVE PHASE 5 COMPARISON ===")
        print(format_phase5_live_fixes_markdown(live_fixes["rows"]), flush=True)
    return 0


def _load_json_if_exists(path_arg: str | None, default_rel: str) -> dict[str, Any] | None:
    p = _resolve_dir_path(path_arg or default_rel)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def run_phase6_mode(args: argparse.Namespace) -> int:
    env_label = args.env_label or "pusht"
    fig_slug = env_label.replace("/", "_").replace(":", "_")

    if args.output_dir:
        raw_out = Path(args.output_dir)
        output_dir = raw_out if (raw_out.is_absolute() or raw_out.exists()) else (REPO_ROOT / raw_out)
    else:
        output_dir = REPO_ROOT / "outputs" / "phase6_dinowm" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    lewm_h1 = _load_json_if_exists(
        args.lewm_h1_json, f"outputs/phase2_h1/{fig_slug}/h1_analysis/h1_summary.json"
    )
    lewm_h2 = _load_json_if_exists(
        args.lewm_h2_json, f"outputs/phase3_h2/{fig_slug}/h2_analysis/h2_summary.json"
    )
    dinowm_h1 = _load_json_if_exists(
        args.dinowm_h1_json, f"outputs/phase6_dinowm/{fig_slug}_clean/h1_analysis/h1_summary.json"
    )
    dinowm_h2 = _load_json_if_exists(
        args.dinowm_h2_json, f"outputs/phase6_dinowm/{fig_slug}_h2/h2_analysis/h2_summary.json"
    )

    dino_clean_pq = _resolve_parquet_path(
        args.dinowm_clean_parquet or f"outputs/phase6_dinowm/{fig_slug}_clean/steps.parquet"
    )
    dino_p3_dir = _resolve_dir_path(
        args.dinowm_phase3_dir or f"outputs/phase6_dinowm/{fig_slug}_h2"
    )

    if dinowm_h1 is None and dino_clean_pq.exists():
        dino_df = pd.read_parquet(dino_clean_pq)
        if not dino_df.empty:
            meta_p = dino_clean_pq.parent / "run_meta.json"
            rmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else None
            cal_s, test_s = _infer_cal_test_seeds(dino_df, rmeta, args.cal_seeds, args.test_seeds)
            h1_out_dir = output_dir / "dinowm_h1"
            h1_out_dir.mkdir(parents=True, exist_ok=True)
            res_h1 = analyze_dataframe(
                dino_df,
                env_label=f"{env_label}_dinowm_noprop",
                cal_seeds=cal_s,
                test_seeds=test_s,
                output_dir=h1_out_dir,
                n_boot=args.n_boot,
                boot_seed=args.boot_seed,
                audit_signal=args.audit_signal,
                audit_alpha=args.alpha,
            )
            dinowm_h1 = {"envs": {env_label: res_h1}}

    if dinowm_h2 is None and dino_clean_pq.exists() and dino_p3_dir.exists():
        dino_df = pd.read_parquet(dino_clean_pq)
        cond_paths = _discover_h2_conditions([], str(dino_p3_dir))
        if not dino_df.empty and cond_paths:
            meta_p = dino_clean_pq.parent / "run_meta.json"
            rmeta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else None
            cal_s, clean_test_s = _infer_cal_test_seeds(
                dino_df, rmeta, args.cal_seeds, args.clean_test_seeds or args.test_seeds
            )
            cal_df, test_df = split_cal_test_by_seeds(dino_df, cal_s, clean_test_s)
            cond_dfs = {cname: pd.read_parquet(cp) for cname, cp in cond_paths.items()}
            dinowm_h2 = evaluate_h2_suite(
                cal_df,
                test_df,
                cond_dfs,
                env_label=f"{env_label}_dinowm_noprop",
                signals=H2_SIGNALS,
                alphas=(0.05, 0.10),
                n_boot=args.n_boot,
                boot_seed=args.boot_seed,
            )

    if lewm_h1 is None and dinowm_h1 is None and lewm_h2 is None and dinowm_h2 is None:
        raise FileNotFoundError("No Phase 6 LeWM or dinowm_noprop H1/H2 inputs found.")

    compare = compare_models_h1_h2(
        lewm_h1,
        dinowm_h1,
        lewm_h2,
        dinowm_h2,
        alpha=float(args.alpha),
    )

    h1_rows = compare["h1_rows"]
    h2_rows = compare["h2_rows"]
    h1_csv = output_dir / "table1_phase6_h1_compare.csv"
    h1_md = output_dir / "table1_phase6_h1_compare.md"
    h2_csv = output_dir / "ledger_c_phase6_h2_compare.csv"
    h2_md = output_dir / "ledger_c_phase6_h2_compare.md"
    fig6_path = plot_figure6_lewm_vs_dinowm(
        compare,
        output_dir / "figure6_lewm_vs_dinowm.png",
        title_prefix=f"Phase 6: LeWM vs dinowm_noprop ({env_label})",
    )
    json_path = output_dir / "phase6_summary.json"

    pd.DataFrame(h1_rows).to_csv(h1_csv, index=False)
    pd.DataFrame(h2_rows).to_csv(h2_csv, index=False)
    h1_md_text = format_phase6_h1_compare_markdown(h1_rows)
    h2_md_text = format_phase6_h2_compare_markdown(h2_rows)
    h1_md.write_text(h1_md_text, encoding="utf-8")
    h2_md.write_text(h2_md_text, encoding="utf-8")

    payload = {
        "mode": "phase6",
        "env_label": env_label,
        "alpha": float(args.alpha),
        "figure6_path": str(fig6_path),
        "comparison": compare,
        "dinowm_h1": dinowm_h1,
        "dinowm_h2": dinowm_h2,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"[analyze_results:phase6] Wrote {json_path}, {h1_md}, {h2_md}, {fig6_path}")
    print("=== PHASE 6 H1 COMPARISON ===")
    print(h1_md_text, flush=True)
    if h2_rows:
        print("=== PHASE 6 H2 COMPARISON ===")
        print(h2_md_text, flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Phase 2 H1 / Phase 3 H2 / Phase 4 H3 / Phase 5 / Phase 6 Parquet telemetry."
    )
    parser.add_argument(
        "--mode",
        choices=["h1", "h2", "h3", "phase5", "phase6"],
        default="h1",
        help="Analysis mode: h1, h2, h3, phase5, or phase6.",
    )
    parser.add_argument(
        "--parquet",
        default=None,
        help="Path to steps.parquet (or directory containing steps*.parquet) for h1.",
    )
    parser.add_argument(
        "--clean-parquet",
        default=None,
        help="Path to Phase 2 clean steps.parquet for frozen h2 calibration.",
    )
    parser.add_argument(
        "--run-meta",
        default=None,
        help="Optional path to run_meta.json (auto-detected next to parquet if omitted).",
    )
    parser.add_argument("--cal-seeds", default=None, help="Calibration seeds e.g. '0-99'.")
    parser.add_argument("--test-seeds", default=None, help="Test seeds e.g. '100-199'.")
    parser.add_argument(
        "--clean-test-seeds",
        default=None,
        help="Clean test seeds in --clean-parquet for h2 reference baseline.",
    )
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=[],
        help="H2 distracted parquet specs: name=path/to/steps.parquet ...",
    )
    parser.add_argument(
        "--phase3-dir",
        default=None,
        help="Directory containing <condition>/steps.parquet subdirectories for h2.",
    )
    parser.add_argument(
        "--phase4-dir",
        default=None,
        help="Directory containing <regime>/<condition>/steps.parquet subdirectories for h3.",
    )
    parser.add_argument(
        "--phase4-confirm-dir",
        default=None,
        help="Directory containing Phase 4 confirm baselines for phase5 live comparison.",
    )
    parser.add_argument(
        "--phase5-live-dir",
        default=None,
        help="Directory containing Phase 5 live runs (<regime>/<cond>/steps.parquet).",
    )
    parser.add_argument("--lewm-h1-json", default=None, help="Phase 2 LeWM h1_summary.json.")
    parser.add_argument("--dinowm-h1-json", default=None, help="Phase 6 dinowm_noprop h1_summary.json.")
    parser.add_argument("--lewm-h2-json", default=None, help="Phase 3 LeWM h2_summary.json.")
    parser.add_argument("--dinowm-h2-json", default=None, help="Phase 6 dinowm_noprop h2_summary.json.")
    parser.add_argument("--dinowm-clean-parquet", default=None, help="Phase 6 dinowm_noprop clean steps.parquet.")
    parser.add_argument("--dinowm-phase3-dir", default=None, help="Phase 6 dinowm_noprop H2 distractor directory.")
    parser.add_argument(
        "--target-budget-ratio",
        type=float,
        default=0.5,
        help="Target budget fraction of max Fixed-K CEM calls for Table 2 operating point.",
    )
    parser.add_argument("--env-label", default=None, help="Optional environment label override.")
    parser.add_argument("--output-dir", default=None, help="Output directory for analysis artifacts.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Paired bootstrap replicates.")
    parser.add_argument("--boot-seed", type=int, default=42)
    parser.add_argument("--audit-signal", default="s_plan_norm")
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "h2":
        return run_h2_mode(args)
    if args.mode == "h3":
        return run_h3_mode(args)
    if args.mode == "phase5":
        return run_phase5_mode(args)
    if args.mode == "phase6":
        return run_phase6_mode(args)
    if not args.parquet:
        raise ValueError("--parquet is required when --mode h1.")
    pq_path = _resolve_parquet_path(args.parquet)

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
