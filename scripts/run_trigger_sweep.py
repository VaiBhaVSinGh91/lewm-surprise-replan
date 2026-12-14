"""Phase 4 compute-matched adaptive replanning sweep worker."""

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

from src.adapters import LeWMAdapter
from src.distractors import build_distractor
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_action_scaler,
    build_imagenet_transform,
    generate_online_goals,
    step_world_with_perturbations,
    write_run_meta,
    write_steps_parquet,
)
from src.triggers import build_trigger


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


def load_merged_phase4_config(env_key: str, exp_cfg: dict[str, Any]) -> dict[str, Any]:
    env_cfg_path = REPO_ROOT / "configs" / "envs" / f"{env_key}.yaml"
    if not env_cfg_path.exists():
        raise FileNotFoundError(f"Missing env config: {env_cfg_path}")
    cfg = load_yaml(env_cfg_path)
    for k in ("seed", "num_envs", "dtype", "eval_goal_mode"):
        if k in exp_cfg:
            cfg[k] = exp_cfg[k]
    if "plan_config" in exp_cfg:
        cfg.setdefault("plan_config", {}).update(exp_cfg["plan_config"])
    if "solver" in exp_cfg:
        cfg.setdefault("solver", {}).update(exp_cfg["solver"])
    if "eval" in exp_cfg:
        cfg.setdefault("eval", {}).update(exp_cfg["eval"])

    task_over = exp_cfg.get("tasks", {}).get(env_key, {})
    for k in ("eval_goal_mode", "dtype", "num_envs"):
        if k in task_over:
            cfg[k] = task_over[k]
    for k in ("eval_budget", "goal_offset_steps", "max_episode_steps"):
        if k in task_over:
            cfg.setdefault("eval", {})[k] = task_over[k]
    cfg["task_overrides"] = task_over
    return cfg


def load_lewm_model(cfg: dict[str, Any]) -> torch.nn.Module:
    local_name = cfg.get("local_ckpt_name")
    if local_name:
        ckpt_dir = ensure_stablewm_home() / "checkpoints"
        obj_path = ckpt_dir / f"{local_name}_object.ckpt"
        if obj_path.exists():
            return swm.policy.AutoCostModel(local_name)
    return swm.wm.utils.load_pretrained(cfg["checkpoint_id"])


def _resolve_regime_distractor(exp_cfg: dict[str, Any], regime_name: str):
    regimes_raw = exp_cfg.get("regimes", [])
    if isinstance(regimes_raw, dict):
        reg_map = {k: (v if isinstance(v, dict) else {"distractor": v}) for k, v in regimes_raw.items()}
    else:
        reg_map = {r["name"]: r for r in regimes_raw if isinstance(r, dict) and "name" in r}
    if regime_name in reg_map:
        reg = reg_map[regime_name]
        dist_kind = reg.get("distractor")
        if not dist_kind:
            return None
        kwargs: dict[str, Any] = {"severity": reg.get("severity", "moderate")}
        if "visual_severity" in reg:
            kwargs["visual_severity"] = reg["visual_severity"]
        return build_distractor(dist_kind, **kwargs)
    if regime_name == "clean":
        return None
    if regime_name == "class_c":
        return build_distractor("class_c", severity="severe")
    if regime_name == "class_d":
        return build_distractor("class_d", severity="severe", visual_severity="moderate")
    raise ValueError(f"Unknown Phase 4 regime {regime_name!r}")


def _resolve_trigger_strategy(
    exp_cfg: dict[str, Any], trigger_name: str, param_str: str | None
):
    trig_defs = exp_cfg.get("triggers", {})
    canonical = "random_matched" if trigger_name == "random" else trigger_name
    tcfg = dict(trig_defs.get(canonical, {}))
    kind = str(tcfg.get("kind", trigger_name))
    k_max = int(tcfg.get("k_max", 5))
    if param_str is not None:
        param: Any = [float(x.strip()) for x in param_str.split(",")] if "," in param_str else param_str
    else:
        param = tcfg.get("confirm_param", tcfg.get("threshold", tcfg.get("surprise_threshold")))

    extra: dict[str, Any] = {}
    for k in (
        "trigger_seed",
        "metric",
        "signal",
        "alpha_delta",
        "alpha_L",
        "ema_beta",
        "gamma",
        "deviation_signal",
        "window",
        "threshold",
        "gate_mode",
        "gate_threshold",
        "surprise_threshold",
    ):
        if k in tcfg:
            extra[k] = tcfg[k]

    if param_str is not None and not isinstance(param, list):
        extra.pop("surprise_threshold", None)

    if kind == "adarep":
        ad_cfg = exp_cfg.get("adarep_params", {})
        for k in ("alpha_delta", "alpha_L", "ema_beta", "gamma", "deviation_signal"):
            extra.setdefault(k, ad_cfg.get(k))
        k_max = int(ad_cfg.get("k_max", k_max))

    strategy_key = "random" if kind in ("random", "random_matched") else kind
    trig_obj = build_trigger(kind, param, k_max=k_max, **extra)
    return strategy_key, param, trig_obj


def run_trigger_condition(
    cfg: dict[str, Any],
    exp_cfg: dict[str, Any],
    *,
    env_key: str,
    regime_name: str,
    trigger_name: str,
    param_str: str | None,
    seeds: list[int],
    num_envs: int,
    dtype: str,
    device: str,
    eval_budget_override: int | None = None,
    num_samples_override: int | None = None,
    n_steps_override: int | None = None,
    topk_override: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one Phase 4 ``(regime, trigger, param)`` condition over ``seeds``."""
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
    goal_offset = int(eval_cfg.get("goal_offset_steps", 25))
    max_ep_steps = max(int(eval_cfg.get("max_episode_steps", 100)), eval_budget)
    goal_mode = str(
        cfg.get("eval_goal_mode", eval_cfg.get("eval_goal_mode", "online_rollout"))
    )

    distractor = _resolve_regime_distractor(exp_cfg, regime_name)
    strategy_key, resolved_param, trigger_obj = _resolve_trigger_strategy(
        exp_cfg, trigger_name, param_str
    )

    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    all_records: list[dict[str, Any]] = []
    episode_successes: list[bool] = []
    cem_calls_per_ep: list[int] = []
    pred_passes_per_ep: list[int] = []
    t_start = time.perf_counter()

    model = load_lewm_model(cfg)
    adapter = LeWMAdapter(
        model=model,
        history_size=int(cfg.get("history_size", 3)),
        action_block=int(plan_dict["action_block"]),
        dtype=dtype,
        device=device,
    )
    img_tf = build_imagenet_transform(int(eval_cfg.get("img_size", 224)))
    process: dict[str, Any] = {}
    if "action_mean" in cfg and "action_std" in cfg:
        process["action"] = build_action_scaler(cfg["action_mean"], cfg["action_std"])
    plan_cfg = PlanConfig(**plan_dict)

    offset = 0
    while offset < len(seeds):
        batch_seeds = seeds[offset : offset + num_envs]
        bs = len(batch_seeds)
        world = swm.World(
            cfg["env_name"],
            num_envs=bs,
            image_shape=tuple(cfg.get("image_shape", [224, 224])),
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
            trigger=trigger_obj,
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

            for step_idx in range(eval_budget):
                _, _, terminateds, truncateds = step_world_with_perturbations(
                    world,
                    policy,
                    step_idx=step_idx,
                    episode_seeds=batch_seeds,
                    alive_mask=alive,
                    goal_snapshot=goal_snapshot,
                    perturbation=distractor,
                )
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

    summary = {
        "env_key": env_key,
        "env_name": cfg["env_name"],
        "regime": regime_name,
        "strategy": strategy_key,
        "trigger": getattr(trigger_obj, "name", strategy_key),
        "trigger_kind": trigger_name,
        "trigger_param": resolved_param,
        "distractor": getattr(distractor, "name", "clean"),
        "dtype": dtype,
        "eval_budget": eval_budget,
        "num_episodes": len(seeds),
        "seeds": seeds,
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
        description="Run a single Phase 4 (regime, trigger, param) evaluation condition."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/phase4_h3.yaml",
        help="Phase 4 experiment config YAML.",
    )
    parser.add_argument("--env", default="pusht", help="Environment key (pusht).")
    parser.add_argument(
        "--regime",
        default="clean",
        help="Regime name ('clean', 'class_c', 'class_d').",
    )
    parser.add_argument(
        "--trigger",
        default="fixed_k",
        help="Trigger family ('fixed_k', 'random', 'random_matched', 'planner_cost', 'fixed_surprise', 'adarep').",
    )
    parser.add_argument(
        "--param",
        default=None,
        help="Trigger grid parameter value (e.g. '5', '0.15', '0.21', '7.0', '11.0').",
    )
    parser.add_argument("--seeds", default=None, help="Seed range/list override.")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_stablewm_home()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    exp_cfg = load_yaml(cfg_path)
    cfg = load_merged_phase4_config(args.env, exp_cfg)

    num_envs = int(args.num_envs or cfg.get("num_envs", 4))
    dtype = str(args.dtype or cfg.get("dtype", "float16"))

    if args.seeds:
        seeds = parse_seeds(args.seeds)
    elif "sweep_seeds" in cfg.get("task_overrides", {}):
        seeds = parse_seeds(cfg["task_overrides"]["sweep_seeds"])
    elif "confirm_seeds" in cfg.get("task_overrides", {}):
        seeds = parse_seeds(cfg["task_overrides"]["confirm_seeds"])
    else:
        seeds = list(range(100, 150))

    param_slug = str(args.param if args.param is not None else "confirm").replace(".", "p").replace(",", "_")
    default_out = (
        Path(exp_cfg.get("output_dir", "outputs/phase4_h3"))
        / args.env
        / args.regime
        / f"{args.trigger}_{param_slug}"
    )
    output_dir = Path(args.output_dir or default_out)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records, summary = run_trigger_condition(
        cfg,
        exp_cfg,
        env_key=args.env,
        regime_name=args.regime,
        trigger_name=args.trigger,
        param_str=args.param,
        seeds=seeds,
        num_envs=num_envs,
        dtype=dtype,
        device=args.device,
        eval_budget_override=args.eval_budget,
        num_samples_override=args.num_samples,
        n_steps_override=args.n_steps,
        topk_override=args.topk,
    )

    write_steps_parquet(records, output_dir / "steps.parquet")
    (output_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_run_meta(
        {
            "script": "scripts/run_trigger_sweep.py",
            "config": str(cfg_path),
            "env": args.env,
            "env_name": cfg["env_name"],
            "regime": args.regime,
            "strategy": summary["strategy"],
            "trigger": summary["trigger"],
            "trigger_param": summary["trigger_param"],
            "distractor": summary["distractor"],
            "seeds": seeds,
            "dtype": dtype,
            "num_envs": num_envs,
            "num_steps_logged": len(records),
            "summary": summary,
        },
        output_dir / "run_meta.json",
    )
    print(
        f"[run_trigger_sweep:{args.regime}/{args.trigger}={summary['trigger_param']}] "
        f"SR={summary['success_rate_pct']:.1f}% ({sum(summary['episode_successes'])}/{summary['num_episodes']}) "
        f"N_CEM={summary['mean_cem_calls_per_ep']:.2f} "
        f"pred={summary['mean_pred_passes_per_ep']:.0f} "
        f"eps/min={summary['eps_per_min']:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
