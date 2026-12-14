"""Phase 2 Fixed-K evaluation runner producing 32-column Parquet telemetry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

if os.environ.get("MPLBACKEND", "").startswith("module://"):
    os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import torch
import yaml
import stable_worldmodel as swm
from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.solver import CEMSolver

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.adapters import LeWMAdapter, load_world_model_adapter
from src.distractors import build_distractor
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_action_scaler,
    build_imagenet_transform,
    generate_online_goals,
    write_run_meta,
    write_steps_parquet,
)


DEFAULT_CACHE_DIR = Path(r"c:\World models\.cache\stable_worldmodel")


def ensure_stablewm_home() -> Path:
    if "STABLEWM_HOME" not in os.environ:
        if DEFAULT_CACHE_DIR.exists():
            os.environ["STABLEWM_HOME"] = str(DEFAULT_CACHE_DIR)
        else:
            local_cache = REPO_ROOT / ".cache" / "stable_worldmodel"
            local_cache.mkdir(parents=True, exist_ok=True)
            os.environ["STABLEWM_HOME"] = str(local_cache)
    return Path(os.environ["STABLEWM_HOME"])


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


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


def load_merged_task_config(env_key: str, exp_cfg: dict[str, Any]) -> dict[str, Any]:
    env_cfg_path = REPO_ROOT / "configs" / "envs" / f"{env_key}.yaml"
    if not env_cfg_path.exists():
        raise FileNotFoundError(f"Missing env config: {env_cfg_path}")
    cfg = load_yaml(env_cfg_path)
    for k in ("seed", "num_envs", "dtype", "eval_goal_mode", "model"):
        if k in exp_cfg:
            cfg[k] = exp_cfg[k]
    if "plan_config" in exp_cfg:
        cfg.setdefault("plan_config", {}).update(exp_cfg["plan_config"])
    if "solver" in exp_cfg:
        cfg.setdefault("solver", {}).update(exp_cfg["solver"])
    if "eval" in exp_cfg:
        cfg.setdefault("eval", {}).update(exp_cfg["eval"])

    task_overrides = exp_cfg.get("tasks", {}).get(env_key, {})
    for k in ("eval_goal_mode", "dtype", "num_envs", "model"):
        if k in task_overrides:
            cfg[k] = task_overrides[k]
    for k in ("eval_budget", "goal_offset_steps", "max_episode_steps", "img_size", "world_image_shape"):
        if k in task_overrides:
            cfg.setdefault("eval", {})[k] = task_overrides[k]
    cfg["task_overrides"] = task_overrides
    return cfg


def load_lewm_model(cfg: dict[str, Any]) -> torch.nn.Module:
    local_name = cfg.get("local_ckpt_name")
    if local_name:
        ckpt_dir = ensure_stablewm_home() / "checkpoints"
        obj_path = ckpt_dir / f"{local_name}_object.ckpt"
        if obj_path.exists():
            return swm.policy.AutoCostModel(local_name)
    return swm.wm.utils.load_pretrained(cfg["checkpoint_id"])


def run_logging_eval(
    cfg: dict[str, Any],
    *,
    env_key: str,
    seeds: list[int],
    num_envs: int,
    dtype: str,
    device: str,
    distractor_name: str | None = None,
    severity: str = "moderate",
    eval_budget_override: int | None = None,
    goal_offset_override: int | None = None,
    num_samples_override: int | None = None,
    n_steps_override: int | None = None,
    topk_override: int | None = None,
    model_name: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Fixed-K evaluation and return backfilled 32-column records + summary."""
    eval_cfg = cfg["eval"]
    plan_dict = dict(cfg["plan_config"])
    solver_dict = dict(cfg["solver"])
    if num_samples_override is not None:
        solver_dict["num_samples"] = int(num_samples_override)
    if n_steps_override is not None:
        solver_dict["n_steps"] = int(n_steps_override)
    if topk_override is not None:
        solver_dict["topk"] = int(topk_override)
    solver_dict["topk"] = min(solver_dict["topk"], solver_dict["num_samples"])

    eval_budget = int(
        eval_budget_override
        if eval_budget_override is not None
        else eval_cfg["eval_budget"]
    )
    goal_offset = int(
        goal_offset_override
        if goal_offset_override is not None
        else eval_cfg.get("goal_offset_steps", 25)
    )
    max_ep_steps = max(int(eval_cfg.get("max_episode_steps", 100)), eval_budget)
    goal_mode = str(
        cfg.get("eval_goal_mode", eval_cfg.get("eval_goal_mode", "online_rollout"))
    )

    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    all_records: list[dict[str, Any]] = []
    episode_successes: list[bool] = []
    cem_calls_per_ep: list[int] = []
    pred_passes_per_ep: list[int] = []
    t_start = time.perf_counter()

    selected_model = str(model_name or cfg.get("model", "lewm"))
    if selected_model == "lewm":
        model = load_lewm_model(cfg)
        adapter = LeWMAdapter(
            model=model,
            history_size=int(cfg.get("history_size", 3)),
            action_block=int(plan_dict["action_block"]),
            dtype=dtype,
            device=device,
        )
        img_size = int(eval_cfg.get("img_size", 224))
    else:
        adapter = load_world_model_adapter(
            selected_model,
            env_key=env_key,
            dtype=dtype,
            device=device,
            action_block=int(plan_dict["action_block"]),
        )
        img_size = int(eval_cfg.get("img_size", getattr(adapter, "img_size", 196)))
    world_img_shape = tuple(
        int(x) for x in eval_cfg.get("world_image_shape", cfg.get("image_shape", [224, 224]))
    )
    img_tf = build_imagenet_transform(img_size)
    process: dict[str, Any] = {}
    if "action_mean" in cfg and "action_std" in cfg:
        process["action"] = build_action_scaler(cfg["action_mean"], cfg["action_std"])
    plan_cfg = PlanConfig(**plan_dict)
    distractor = build_distractor(distractor_name, severity=severity)

    offset = 0
    while offset < len(seeds):
        batch_seeds = seeds[offset : offset + num_envs]
        bs = len(batch_seeds)
        world = swm.World(
            cfg["env_name"],
            num_envs=bs,
            image_shape=world_img_shape,
            max_episode_steps=max_ep_steps,
            **cfg.get("world_kwargs", {}),
        )
        solver = CEMSolver(
            model=adapter.model,
            batch_size=int(solver_dict.get("batch_size", 1)),
            num_samples=int(solver_dict["num_samples"]),
            var_scale=float(solver_dict.get("var_scale", 1.0)),
            n_steps=int(solver_dict["n_steps"]),
            topk=int(solver_dict["topk"]),
            device=device,
            seed=batch_seeds[0],
        )
        policy = InstrumentedWorldModelPolicy(
            adapter=adapter,
            solver=solver,
            config=plan_cfg,
            process=process,
            transform={"pixels": img_tf, "goal": img_tf},
            env_name=cfg["env_name"],
            distractor=distractor,
        )
        world.set_policy(policy)

        try:
            world.reset(seed=batch_seeds)
            goal_snapshot = generate_online_goals(
                world,
                goal_offset_steps=goal_offset,
                seed=batch_seeds[0] + 1000,
                mode=goal_mode,
            )
            policy.reset_tracking(
                clear_records=True,
                episode_seeds=batch_seeds,
                episode_id_offset=batch_seeds[0],
                env_name=cfg["env_name"],
            )

            alive = np.ones(bs, dtype=bool)
            ep_succ = np.zeros(bs, dtype=bool)

            for _ in range(eval_budget):
                actions = policy.get_action(world.infos)
                mask = alive if not alive.all() else None
                _, _, terminateds, truncateds, world.infos = world.envs.step(
                    actions, mask=mask
                )
                for gk, gv in goal_snapshot.items():
                    world.infos[gk] = gv.copy()
                ep_succ |= terminateds
                alive &= ~(terminateds | truncateds)
                if not alive.any():
                    break

            policy.finalize_episodes(ep_succ.tolist(), final_dones=[True] * bs)
            all_records.extend(dict(r) for r in policy.records)

            episode_successes.extend(bool(x) for x in ep_succ)
            cem_calls_per_ep.extend(int(x) for x in policy.cem_calls_cum)
            pred_passes_per_ep.extend(int(x) for x in policy.pred_passes_cum)
        finally:
            world.close()

        offset += bs

    wall_s = time.perf_counter() - t_start
    solve_times = [
        r["cem_solve_ms"] for r in all_records if not np.isnan(r["cem_solve_ms"])
    ]
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024**2))
        if torch.cuda.is_available() and device.startswith("cuda")
        else 0.0
    )

    task_over = cfg.get("task_overrides", {})
    cal_raw = task_over.get("cal_seeds") or task_over.get("cal_seeds_ref")
    cal_seeds = parse_seeds(cal_raw) if cal_raw else []
    test_seeds = parse_seeds(task_over["test_seeds"]) if "test_seeds" in task_over else []

    summary = {
        "model": selected_model,
        "img_size": img_size,
        "env_key": env_key,
        "env_name": cfg["env_name"],
        "dtype": dtype,
        "distractor": distractor_name or "clean",
        "severity": severity if distractor is not None else "none",
        "distractor_tag": getattr(distractor, "name", "clean"),
        "eval_goal_mode": goal_mode,
        "goal_offset_steps": goal_offset,
        "eval_budget": eval_budget,
        "num_episodes": len(seeds),
        "seeds": seeds,
        "cal_seeds": cal_seeds,
        "test_seeds": test_seeds,
        "horizon": int(plan_dict["horizon"]),
        "receding_horizon": int(plan_dict["receding_horizon"]),
        "action_block": int(plan_dict["action_block"]),
        "success_rate_pct": (
            float(np.mean(episode_successes) * 100.0) if episode_successes else 0.0
        ),
        "episode_successes": episode_successes,
        "mean_cem_calls_per_ep": (
            float(np.mean(cem_calls_per_ep)) if cem_calls_per_ep else 0.0
        ),
        "mean_pred_passes_per_ep": (
            float(np.mean(pred_passes_per_ep)) if pred_passes_per_ep else 0.0
        ),
        "mean_cem_solve_ms": float(np.mean(solve_times)) if solve_times else 0.0,
        "wall_time_s": float(wall_s),
        "eps_per_min": float(len(seeds) / max(wall_s / 60.0, 1e-9)),
        "peak_vram_mb": peak_vram_mb,
        "num_step_records": len(all_records),
    }
    return all_records, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Fixed-K LeWM evaluation and log Phase 2 32-column Parquet telemetry."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/phase2_h1.yaml",
        help="Experiment config YAML.",
    )
    parser.add_argument(
        "--env",
        default="pusht",
        choices=["pusht", "reacher"],
        help="Environment key (pusht or reacher).",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Seed range/list override (e.g. '0-199' or '0,1,2,3').",
    )
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--goal-offset-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument(
        "--distractor",
        default=None,
        help="Optional Phase 3 distractor ('clean', 'class_a', 'class_b', 'class_a:moderate', etc.).",
    )
    parser.add_argument(
        "--severity",
        default="moderate",
        help="Distractor severity ('mild', 'moderate', 'severe').",
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=["lewm", "dinowm_noprop"],
        help="World model adapter ('lewm' or 'dinowm_noprop'). Defaults to YAML model or 'lewm'.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_stablewm_home()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    exp_cfg = load_yaml(cfg_path)
    cfg = load_merged_task_config(args.env, exp_cfg)

    num_envs = int(args.num_envs or cfg.get("num_envs", 4))
    dtype = str(args.dtype or cfg.get("dtype", "float16"))

    if args.seeds:
        seeds = parse_seeds(args.seeds)
    elif "seeds" in cfg.get("task_overrides", {}):
        seeds = parse_seeds(cfg["task_overrides"]["seeds"])
    elif "test_seeds" in cfg.get("task_overrides", {}):
        seeds = parse_seeds(cfg["task_overrides"]["test_seeds"])
    else:
        n_eval = int(cfg["eval"].get("num_eval", 50))
        base_seed = int(cfg.get("seed", 42))
        seeds = [base_seed + i for i in range(n_eval)]

    dist_slug = (
        f"{args.distractor.replace(':', '_')}_{args.severity}"
        if args.distractor and args.distractor != "clean" and ":" not in args.distractor
        else (args.distractor.replace(":", "_") if args.distractor else None)
    )
    default_out = Path(exp_cfg.get("output_dir", "outputs/phase2_h1")) / args.env
    if dist_slug:
        default_out = default_out / dist_slug
    output_dir = Path(args.output_dir or default_out)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records, summary = run_logging_eval(
        cfg,
        env_key=args.env,
        seeds=seeds,
        num_envs=num_envs,
        dtype=dtype,
        device=args.device,
        distractor_name=args.distractor,
        severity=args.severity,
        eval_budget_override=args.eval_budget,
        goal_offset_override=args.goal_offset_steps,
        num_samples_override=args.num_samples,
        n_steps_override=args.n_steps,
        topk_override=args.topk,
        model_name=args.model,
    )

    write_steps_parquet(records, output_dir / "steps.parquet")
    (output_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_run_meta(
        {
            "script": "scripts/run_logging_eval.py",
            "config": str(cfg_path),
            "model": summary["model"],
            "img_size": summary["img_size"],
            "env": args.env,
            "env_name": cfg["env_name"],
            "distractor": summary["distractor"],
            "severity": summary["severity"],
            "distractor_tag": summary["distractor_tag"],
            "seeds": seeds,
            "cal_seeds": summary["cal_seeds"],
            "test_seeds": summary["test_seeds"],
            "dtype": dtype,
            "num_envs": num_envs,
            "num_steps_logged": len(records),
            "summary": summary,
        },
        output_dir / "run_meta.json",
    )
    print(
        f"[run_logging_eval:{args.env}] success={summary['success_rate_pct']:.1f}% "
        f"({sum(summary['episode_successes'])}/{summary['num_episodes']}) "
        f"eps/min={summary['eps_per_min']:.2f} "
        f"cem_ms={summary['mean_cem_solve_ms']:.1f} "
        f"vram_mb={summary['peak_vram_mb']:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
