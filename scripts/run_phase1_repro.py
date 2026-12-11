"""Phase 1 LeWorldModel reproduction and diagnostic runner.

Supports:
  - baseline: Fixed-K (K=5) evaluation on swm/PushT-v1 and swm/ReacherDMControl-v0
  - fp16_parity: fp16 vs fp32 parity & eps/min timing comparison
  - batchnorm: BatchNorm1d eval-mode invariance & noise/color sensitivity check
  - voe: 10-episode Violation-of-Expectation (mid-episode teleport) spike sanity check
  - horizon8: horizon=8 Push-T feasibility, latency, and VRAM check
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Sanitize Jupyter/Papermill inline matplotlib backend when running in an isolated venv.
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
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_action_scaler,
    build_imagenet_transform,
    generate_online_goals,
    write_run_meta,
    write_steps_parquet,
)
from src.signals import compute_sigreg_shell_drift


DEFAULT_CACHE_DIR = Path(r"c:\World models\.cache\stable_worldmodel")


def ensure_stablewm_home() -> Path:
    """Set default STABLEWM_HOME if not already configured."""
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


def load_env_and_exp_config(
    env_key: str, exp_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Merge env YAML config with experiment YAML overrides."""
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
    return cfg


def load_lewm_model(cfg: dict[str, Any]) -> torch.nn.Module:
    """Load LeWM checkpoint via AutoCostModel if converted, else HF load_pretrained."""
    local_name = cfg.get("local_ckpt_name")
    if local_name:
        ckpt_dir = ensure_stablewm_home() / "checkpoints"
        obj_path = ckpt_dir / f"{local_name}_object.ckpt"
        if obj_path.exists():
            return swm.policy.AutoCostModel(local_name)
    return swm.wm.utils.load_pretrained(cfg["checkpoint_id"])


def build_world_and_policy(
    cfg: dict[str, Any],
    *,
    num_envs: int,
    dtype: str,
    device: str,
    horizon_override: int | None = None,
    num_samples_override: int | None = None,
    n_steps_override: int | None = None,
    topk_override: int | None = None,
    eval_budget_override: int | None = None,
    seed_override: int | None = None,
):
    """Instantiate swm.World, LeWMAdapter, CEMSolver, and InstrumentedWorldModelPolicy."""
    eval_cfg = cfg["eval"]
    plan_dict = dict(cfg["plan_config"])
    solver_dict = dict(cfg["solver"])

    if horizon_override is not None:
        plan_dict["horizon"] = int(horizon_override)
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
    max_ep_steps = max(int(eval_cfg.get("max_episode_steps", 100)), eval_budget)

    world = swm.World(
        cfg["env_name"],
        num_envs=num_envs,
        image_shape=tuple(cfg.get("image_shape", [224, 224])),
        max_episode_steps=max_ep_steps,
        **cfg.get("world_kwargs", {}),
    )

    model = load_lewm_model(cfg)
    adapter = LeWMAdapter(
        model=model,
        history_size=int(cfg.get("history_size", 3)),
        action_block=int(plan_dict["action_block"]),
        dtype=dtype,
        device=device,
    )

    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    solver = CEMSolver(
        model=adapter.model,
        batch_size=int(solver_dict.get("batch_size", 1)),
        num_samples=int(solver_dict["num_samples"]),
        var_scale=float(solver_dict.get("var_scale", 1.0)),
        n_steps=int(solver_dict["n_steps"]),
        topk=int(solver_dict["topk"]),
        device=device,
        seed=seed,
    )

    img_tf = build_imagenet_transform(int(eval_cfg.get("img_size", 224)))
    process: dict[str, Any] = {}
    if "action_mean" in cfg and "action_std" in cfg:
        process["action"] = build_action_scaler(cfg["action_mean"], cfg["action_std"])
    plan_cfg = PlanConfig(**plan_dict)
    policy = InstrumentedWorldModelPolicy(
        adapter=adapter,
        solver=solver,
        config=plan_cfg,
        process=process,
        transform={"pixels": img_tf, "goal": img_tf},
        env_name=cfg["env_name"],
    )
    world.set_policy(policy)
    return world, adapter, policy, eval_budget


def run_eval_episodes(
    cfg: dict[str, Any],
    *,
    seeds: list[int],
    num_envs: int,
    dtype: str,
    device: str,
    horizon_override: int | None = None,
    num_samples_override: int | None = None,
    n_steps_override: int | None = None,
    topk_override: int | None = None,
    eval_budget_override: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Fixed-K evaluation over ``seeds`` in vectorized batches."""
    all_records: list[dict[str, Any]] = []
    episode_successes: list[bool] = []
    cem_calls_per_ep: list[int] = []
    pred_passes_per_ep: list[int] = []
    actions_trace: list[np.ndarray] = []

    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    goal_offset = int(cfg["eval"].get("goal_offset_steps", 25))
    goal_mode = str(cfg.get("eval_goal_mode", "online_rollout"))

    offset = 0
    while offset < len(seeds):
        batch_seeds = seeds[offset : offset + num_envs]
        bs = len(batch_seeds)
        world, _, policy, eval_budget = build_world_and_policy(
            cfg,
            num_envs=bs,
            dtype=dtype,
            device=device,
            horizon_override=horizon_override,
            num_samples_override=num_samples_override,
            n_steps_override=n_steps_override,
            topk_override=topk_override,
            eval_budget_override=eval_budget_override,
            seed_override=batch_seeds[0],
        )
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
                actions_trace.append(actions.copy())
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

            for rec in policy.records:
                all_records.append(dict(rec))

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
        "env_name": cfg["env_name"],
        "dtype": dtype,
        "num_episodes": len(seeds),
        "seeds": seeds,
        "horizon": int(horizon_override or cfg["plan_config"]["horizon"]),
        "receding_horizon": int(cfg["plan_config"]["receding_horizon"]),
        "action_block": int(cfg["plan_config"]["action_block"]),
        "success_rate_pct": float(np.mean(episode_successes) * 100.0)
        if episode_successes
        else 0.0,
        "episode_successes": episode_successes,
        "mean_cem_calls_per_ep": float(np.mean(cem_calls_per_ep))
        if cem_calls_per_ep
        else 0.0,
        "mean_pred_passes_per_ep": float(np.mean(pred_passes_per_ep))
        if pred_passes_per_ep
        else 0.0,
        "mean_cem_solve_ms": float(np.mean(solve_times)) if solve_times else 0.0,
        "wall_time_s": float(wall_s),
        "eps_per_min": float(len(seeds) / max(wall_s / 60.0, 1e-9)),
        "peak_vram_mb": peak_vram_mb,
        "num_step_records": len(all_records),
    }
    return all_records, summary


def run_fp16_parity_check(
    cfg: dict[str, Any],
    *,
    seeds: list[int],
    num_envs: int,
    device: str,
    num_samples_override: int | None,
    n_steps_override: int | None,
    topk_override: int | None,
    eval_budget_override: int | None,
) -> dict[str, Any]:
    """Compare fp32 vs fp16 rollouts on the exact same seeds."""
    parity_seeds = seeds[: min(len(seeds), max(2, num_envs))]
    bs = min(num_envs, len(parity_seeds))
    budget = int(eval_budget_override or min(15, cfg["eval"]["eval_budget"]))

    recs_32, sum_32 = run_eval_episodes(
        cfg,
        seeds=parity_seeds,
        num_envs=bs,
        dtype="float32",
        device=device,
        num_samples_override=num_samples_override,
        n_steps_override=n_steps_override,
        topk_override=topk_override,
        eval_budget_override=budget,
    )
    recs_16, sum_16 = run_eval_episodes(
        cfg,
        seeds=parity_seeds,
        num_envs=bs,
        dtype="float16",
        device=device,
        num_samples_override=num_samples_override,
        n_steps_override=n_steps_override,
        topk_override=topk_override,
        eval_budget_override=budget,
    )

    s1_32 = np.array([r["s_1step"] for r in recs_32], dtype=np.float64)
    s1_16 = np.array([r["s_1step"] for r in recs_16], dtype=np.float64)
    valid = (~np.isnan(s1_32)) & (~np.isnan(s1_16))
    mean_s1_diff = (
        float(np.mean(np.abs(s1_32[valid] - s1_16[valid]))) if valid.any() else 0.0
    )

    r_32 = np.array([r["r_t"] for r in recs_32], dtype=np.float64)
    r_16 = np.array([r["r_t"] for r in recs_16], dtype=np.float64)
    n_cmp = min(len(r_32), len(r_16))
    mean_rt_diff = (
        float(np.mean(np.abs(r_32[:n_cmp] - r_16[:n_cmp]))) if n_cmp > 0 else 0.0
    )

    return {
        "env_name": cfg["env_name"],
        "seeds": parity_seeds,
        "eval_budget": budget,
        "fp32": sum_32,
        "fp16": sum_16,
        "speedup_eps_per_min": float(
            sum_16["eps_per_min"] / max(sum_32["eps_per_min"], 1e-9)
        ),
        "mean_abs_s1step_diff": mean_s1_diff,
        "mean_abs_rt_diff": mean_rt_diff,
    }


def run_batchnorm_sensitivity_check(
    cfg: dict[str, Any], *, seed: int, device: str
) -> dict[str, Any]:
    """Verify BatchNorm1d eval invariance (B=1 vs B=4) and r_t/z_norm under noise."""
    world = swm.World(
        cfg["env_name"],
        num_envs=4,
        image_shape=tuple(cfg.get("image_shape", [224, 224])),
        max_episode_steps=20,
        **cfg.get("world_kwargs", {}),
    )
    try:
        world.reset(seed=[seed, seed + 1, seed + 2, seed + 3])
        clean_rgb = world.infos["pixels"][:, 0].copy()  # (4, 224, 224, 3) uint8
    finally:
        world.close()

    model = load_lewm_model(cfg)
    adapter = LeWMAdapter(
        model=model,
        history_size=int(cfg.get("history_size", 3)),
        action_block=int(cfg["plan_config"]["action_block"]),
        dtype="float16",
        device=device,
    )
    bn_training_flags = [
        mod.training
        for mod in adapter.model.modules()
        if isinstance(mod, torch.nn.BatchNorm1d)
    ]
    tf = build_imagenet_transform(int(cfg["eval"].get("img_size", 224)))

    def prep_batch(imgs_hwc: np.ndarray) -> torch.Tensor:
        tensors = [tf(torch.from_numpy(im).permute(2, 0, 1)) for im in imgs_hwc]
        return torch.stack(tensors, dim=0)  # (B, 3, 224, 224)

    clean_t = prep_batch(clean_rgb)
    z_batch = adapter.encode(clean_t).cpu()
    z_single = adapter.encode(clean_t[:1]).cpu()
    batch_invariance_max_diff = float((z_batch[0] - z_single[0]).abs().max().item())

    rng = np.random.default_rng(seed)
    noise_stats: list[dict[str, Any]] = []
    for label, fn in [
        ("clean", lambda x: x),
        (
            "gaussian_std_15",
            lambda x: np.clip(
                x.astype(np.float32) + rng.normal(0.0, 15.0, x.shape), 0, 255
            ).astype(np.uint8),
        ),
        (
            "gaussian_std_40",
            lambda x: np.clip(
                x.astype(np.float32) + rng.normal(0.0, 40.0, x.shape), 0, 255
            ).astype(np.uint8),
        ),
        (
            "darken_0.7",
            lambda x: np.clip(x.astype(np.float32) * 0.7, 0, 255).astype(np.uint8),
        ),
    ]:
        corrupted = fn(clean_rgb)
        z = adapter.encode(prep_batch(corrupted)).cpu()
        z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1)
        r_t = compute_sigreg_shell_drift(z)
        latent_shift = torch.linalg.vector_norm(z - z_batch, ord=2, dim=-1)
        noise_stats.append(
            {
                "condition": label,
                "z_norm_mean": float(z_norm.mean().item()),
                "r_t_mean": float(r_t.mean().item()),
                "latent_shift_from_clean": float(latent_shift.mean().item()),
            }
        )

    return {
        "env_name": cfg["env_name"],
        "any_bn_training": any(bn_training_flags),
        "num_bn_layers": len(bn_training_flags),
        "batch_invariance_b1_vs_b4_max_diff": batch_invariance_max_diff,
        "conditions": noise_stats,
    }


def run_voe_teleport_check(
    cfg: dict[str, Any],
    *,
    num_episodes: int,
    num_envs: int,
    dtype: str,
    device: str,
    seed: int,
    num_samples_override: int | None,
    n_steps_override: int | None,
    topk_override: int | None,
) -> dict[str, Any]:
    """Run paired clean vs mid-episode block-teleport rollouts on Push-T.

    Teleports the T-block right before step t=10 (a block boundary when
    action_block=5) so ``s_1step`` and ``s_plan_raw`` at t=10 directly
    measure the surprise spike caused by the unphysical state jump.
    """
    action_block = int(cfg["plan_config"]["action_block"])
    teleport_before_step = 2 * action_block  # t=10 for action_block=5
    eval_budget = teleport_before_step + action_block  # 15 steps

    def _run_batch(batch_seeds: list[int], do_teleport: bool) -> list[dict[str, float]]:
        bs = len(batch_seeds)
        world, _, policy, _ = build_world_and_policy(
            cfg,
            num_envs=bs,
            dtype=dtype,
            device=device,
            num_samples_override=num_samples_override,
            n_steps_override=n_steps_override,
            topk_override=topk_override,
            eval_budget_override=eval_budget,
            seed_override=batch_seeds[0],
        )
        ep_metrics: list[dict[str, float]] = [{} for _ in range(bs)]
        try:
            world.reset(seed=batch_seeds)
            goal_snapshot = generate_online_goals(
                world,
                goal_offset_steps=int(cfg["eval"].get("goal_offset_steps", 25)),
                seed=batch_seeds[0] + 2000,
                mode=str(cfg.get("eval_goal_mode", "online_rollout")),
            )
            policy.reset_tracking(
                clear_records=True,
                episode_seeds=batch_seeds,
                episode_id_offset=batch_seeds[0],
                env_name=cfg["env_name"],
            )

            alive = np.ones(bs, dtype=bool)
            for step in range(eval_budget):
                if do_teleport and step == teleport_before_step:
                    for i in range(bs):
                        if not alive[i]:
                            continue
                        raw = world.envs.envs[i].unwrapped
                        st = raw._get_obs().copy()
                        # Teleport block >= 140px away inside workspace [120, 390]
                        st[2] = 130.0 if st[2] > 256.0 else 380.0
                        st[3] = 130.0 if st[3] > 256.0 else 380.0
                        st[4] = (st[4] + np.pi / 2.0) % (2.0 * np.pi)
                        raw._set_state(st)
                        world.infos["pixels"][i, 0] = raw.render()

                actions = policy.get_action(world.infos)
                mask = alive if not alive.all() else None
                _, _, terminateds, truncateds, world.infos = world.envs.step(
                    actions, mask=mask
                )
                for gk, gv in goal_snapshot.items():
                    world.infos[gk] = gv.copy()
                alive &= ~(terminateds | truncateds)
                if not alive.any():
                    break

            by_env: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
            for rec in policy.records:
                by_env[int(rec["env_idx"])][int(rec["step_idx"])] = rec

            for i in range(bs):
                pre = by_env[i].get(action_block, {})
                post = by_env[i].get(teleport_before_step, {})
                ep_metrics[i] = {
                    "s_1step_pre": float(pre.get("s_1step", float("nan"))),
                    "s_plan_pre": float(pre.get("s_plan_raw", float("nan"))),
                    "s_1step_post": float(post.get("s_1step", float("nan"))),
                    "s_plan_post": float(post.get("s_plan_raw", float("nan"))),
                }
        finally:
            world.close()
        return ep_metrics

    voe_seeds = [seed + i for i in range(num_episodes)]
    clean_eps: list[dict[str, float]] = []
    tele_eps: list[dict[str, float]] = []

    for start in range(0, len(voe_seeds), num_envs):
        batch = voe_seeds[start : start + num_envs]
        clean_eps.extend(_run_batch(batch, do_teleport=False))
        tele_eps.extend(_run_batch(batch, do_teleport=True))

    s1_clean = np.array([e["s_1step_post"] for e in clean_eps], dtype=np.float64)
    s1_tele = np.array([e["s_1step_post"] for e in tele_eps], dtype=np.float64)
    sp_clean = np.array([e["s_plan_post"] for e in clean_eps], dtype=np.float64)
    sp_tele = np.array([e["s_plan_post"] for e in tele_eps], dtype=np.float64)

    s1_ratio = s1_tele / np.maximum(s1_clean, 1e-6)
    sp_ratio = sp_tele / np.maximum(sp_clean, 1e-6)

    return {
        "num_episodes": num_episodes,
        "teleport_step": teleport_before_step,
        "s_1step_clean_mean": float(np.nanmean(s1_clean)),
        "s_1step_teleport_mean": float(np.nanmean(s1_tele)),
        "s_1step_spike_ratio_mean": float(np.nanmean(s1_ratio)),
        "s_1step_spike_fraction": float(np.mean(s1_tele > s1_clean)),
        "s_plan_raw_clean_mean": float(np.nanmean(sp_clean)),
        "s_plan_raw_teleport_mean": float(np.nanmean(sp_tele)),
        "s_plan_raw_spike_ratio_mean": float(np.nanmean(sp_ratio)),
        "s_plan_raw_spike_fraction": float(np.mean(sp_tele > sp_clean)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 LeWM reproduction, parity, BatchNorm1d, VoE, and horizon=8 checks."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/phase1_repro.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--envs",
        default=None,
        help="Comma-separated env keys overriding config (e.g. 'pusht' or 'pusht,reacher').",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Seed list/range (e.g. '0-49' or '0,1,2,3').",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Vectorized env pool size override.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Model inference dtype override ('float16' or 'float32').",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Compute device (default: cuda).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for steps.parquet, phase1_summary.json, and run_meta.json.",
    )
    parser.add_argument(
        "--suite",
        default="all",
        help="Comma-separated checks from {all,baseline,fp16_parity,batchnorm,voe,horizon8}.",
    )
    parser.add_argument("--eval-budget", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--voe-episodes", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_stablewm_home()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    exp_cfg = load_yaml(cfg_path)

    env_keys = (
        [e.strip() for e in args.envs.split(",") if e.strip()]
        if args.envs
        else list(exp_cfg.get("envs", ["pusht", "reacher"]))
    )
    num_envs = int(args.num_envs or exp_cfg.get("num_envs", 4))
    dtype = str(args.dtype or exp_cfg.get("dtype", "float16"))
    output_dir = Path(args.output_dir or exp_cfg.get("output_dir", "outputs/phase1_repro"))
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.seeds:
        seeds = parse_seeds(args.seeds)
    else:
        n_eval = int(exp_cfg.get("eval", {}).get("num_eval", 50))
        base_seed = int(exp_cfg.get("seed", 42))
        seeds = [base_seed + i for i in range(n_eval)]

    requested = {s.strip() for s in args.suite.split(",") if s.strip()}
    if "all" in requested:
        requested = {"baseline", "fp16_parity", "batchnorm", "voe", "horizon8"}

    summary: dict[str, Any] = {
        "config": str(cfg_path),
        "envs": env_keys,
        "seeds": seeds,
        "dtype": dtype,
        "num_envs": num_envs,
    }
    combined_records: list[dict[str, Any]] = []

    if "baseline" in requested:
        summary["baseline"] = {}
        for env_key in env_keys:
            ecfg = load_env_and_exp_config(env_key, exp_cfg)
            recs, env_sum = run_eval_episodes(
                ecfg,
                seeds=seeds,
                num_envs=num_envs,
                dtype=dtype,
                device=args.device,
                num_samples_override=args.num_samples,
                n_steps_override=args.n_steps,
                topk_override=args.topk,
                eval_budget_override=args.eval_budget,
            )
            summary["baseline"][env_key] = env_sum
            write_steps_parquet(recs, output_dir / f"steps_{env_key}.parquet")
            combined_records.extend(recs)
            print(
                f"[baseline:{env_key}] success={env_sum['success_rate_pct']:.1f}% "
                f"eps/min={env_sum['eps_per_min']:.2f} "
                f"cem_ms={env_sum['mean_cem_solve_ms']:.1f} "
                f"vram_mb={env_sum['peak_vram_mb']:.1f}",
                flush=True,
            )

    if "fp16_parity" in requested:
        pusht_cfg = load_env_and_exp_config("pusht", exp_cfg)
        parity_res = run_fp16_parity_check(
            pusht_cfg,
            seeds=seeds,
            num_envs=num_envs,
            device=args.device,
            num_samples_override=args.num_samples,
            n_steps_override=args.n_steps,
            topk_override=args.topk,
            eval_budget_override=args.eval_budget,
        )
        summary["fp16_parity"] = parity_res
        print(
            f"[fp16_parity] speedup={parity_res['speedup_eps_per_min']:.2f}x "
            f"fp32_eps/min={parity_res['fp32']['eps_per_min']:.2f} "
            f"fp16_eps/min={parity_res['fp16']['eps_per_min']:.2f} "
            f"mean_s1_diff={parity_res['mean_abs_s1step_diff']:.4f}",
            flush=True,
        )

    if "batchnorm" in requested:
        pusht_cfg = load_env_and_exp_config("pusht", exp_cfg)
        bn_res = run_batchnorm_sensitivity_check(
            pusht_cfg, seed=seeds[0], device=args.device
        )
        summary["batchnorm"] = bn_res
        print(
            f"[batchnorm] any_bn_training={bn_res['any_bn_training']} "
            f"b1_vs_b4_diff={bn_res['batch_invariance_b1_vs_b4_max_diff']:.2e}",
            flush=True,
        )

    if "voe" in requested:
        pusht_cfg = load_env_and_exp_config("pusht", exp_cfg)
        voe_res = run_voe_teleport_check(
            pusht_cfg,
            num_episodes=args.voe_episodes,
            num_envs=min(num_envs, args.voe_episodes),
            dtype=dtype,
            device=args.device,
            seed=seeds[0],
            num_samples_override=args.num_samples,
            n_steps_override=args.n_steps,
            topk_override=args.topk,
        )
        summary["voe"] = voe_res
        print(
            f"[voe] n={voe_res['num_episodes']} "
            f"s_1step_ratio={voe_res['s_1step_spike_ratio_mean']:.2f}x "
            f"({voe_res['s_1step_clean_mean']:.2f}->{voe_res['s_1step_teleport_mean']:.2f}) "
            f"s_plan_ratio={voe_res['s_plan_raw_spike_ratio_mean']:.2f}x "
            f"({voe_res['s_plan_raw_clean_mean']:.2f}->{voe_res['s_plan_raw_teleport_mean']:.2f})",
            flush=True,
        )

    if "horizon8" in requested:
        pusht_cfg = load_env_and_exp_config("pusht", exp_cfg)
        h8_budget = max(
            int(args.eval_budget or pusht_cfg["eval"]["eval_budget"]),
            8 * int(pusht_cfg["plan_config"]["action_block"]),
        )
        h8_seeds = seeds[: min(len(seeds), max(2, num_envs))]
        _, h8_sum = run_eval_episodes(
            pusht_cfg,
            seeds=h8_seeds,
            num_envs=min(num_envs, len(h8_seeds)),
            dtype=dtype,
            device=args.device,
            horizon_override=8,
            num_samples_override=args.num_samples,
            n_steps_override=args.n_steps,
            topk_override=args.topk,
            eval_budget_override=h8_budget,
        )
        summary["horizon8"] = h8_sum
        print(
            f"[horizon8] feasible=True eps/min={h8_sum['eps_per_min']:.2f} "
            f"cem_ms={h8_sum['mean_cem_solve_ms']:.1f} "
            f"vram_mb={h8_sum['peak_vram_mb']:.1f}",
            flush=True,
        )

    write_steps_parquet(combined_records, output_dir / "steps.parquet")
    (output_dir / "phase1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_run_meta(
        {
            "script": "scripts/run_phase1_repro.py",
            "suite": sorted(requested),
            "envs": env_keys,
            "seeds": seeds,
            "dtype": dtype,
            "num_envs": num_envs,
            "num_steps_logged": len(combined_records),
            "summary": summary,
        },
        output_dir / "run_meta.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
