"""Phase 1 verification and parity test suite for lewm-surprise-replan."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CACHE_DIR = Path(r"c:\World models\.cache\stable_worldmodel")
if "STABLEWM_HOME" not in os.environ and DEFAULT_CACHE_DIR.exists():
    os.environ["STABLEWM_HOME"] = str(DEFAULT_CACHE_DIR)

import stable_worldmodel as swm
from stable_worldmodel.policy import PlanConfig, WorldModelPolicy
from stable_worldmodel.solver import CEMSolver

from scripts.launch_dual_t4 import (
    merge_parquet_shards,
    merge_phase1_summaries,
    preserve_run_meta,
)
from src.adapters import LeWMAdapter
from src.instrumentation import (
    STEP_PARQUET_SCHEMA,
    InstrumentedWorldModelPolicy,
    build_imagenet_transform,
    generate_online_goals,
)
from src.signals import (
    compute_elite_std,
    compute_s_1step,
    compute_s_cos,
    compute_s_plan_raw,
    compute_sigreg_shell_drift,
)


def _load_pusht_model() -> torch.nn.Module:
    cache_home = Path(
        os.environ.get("STABLEWM_HOME", swm.data.utils.get_cache_dir())
    )
    obj_ckpt = cache_home / "checkpoints" / "pusht" / "lewm_object.ckpt"
    if obj_ckpt.exists():
        return swm.policy.AutoCostModel("pusht/lewm")
    return swm.wm.utils.load_pretrained("quentinll/lewm-pusht")


def _run_vanilla_batch(
    model: torch.nn.Module,
    batch_seeds: list[int],
    eval_budget: int = 25,
    goal_offset_steps: int = 25,
) -> dict[str, Any]:
    n_envs = len(batch_seeds)
    world = swm.World(
        "swm/PushT-v1",
        num_envs=n_envs,
        image_shape=(224, 224),
        max_episode_steps=100,
    )
    try:
        img_tf = build_imagenet_transform(224)
        plan_cfg = PlanConfig(
            horizon=5,
            receding_horizon=5,
            history_len=1,
            action_block=5,
            warm_start=True,
        )
        solver = CEMSolver(
            model=model,
            batch_size=1,
            num_samples=300,
            var_scale=1.0,
            n_steps=30,
            topk=30,
            device="cuda",
            seed=batch_seeds[0],
        )
        cem_calls = np.zeros(n_envs, dtype=np.int64)
        orig_solve = solver.solve

        def counted_solve(info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
            # Match WorldModelPolicy.get_action replan mask (empty buffer and not dead)
            dead = (
                np.asarray(world.infos.get("terminated"), dtype=bool).reshape(n_envs)
                if "terminated" in world.infos
                else np.zeros(n_envs, dtype=bool)
            )
            replan_idx = [
                i
                for i in range(n_envs)
                if len(policy._action_buffer[i]) == 0 and not dead[i]
            ]
            for i in replan_idx:
                cem_calls[i] += 1
            return orig_solve(info_dict, init_action=init_action)

        solver.solve = counted_solve  # type: ignore[method-assign]

        policy = WorldModelPolicy(
            solver=solver,
            config=plan_cfg,
            transform={"pixels": img_tf, "goal": img_tf},
        )
        world.set_policy(policy)
        world.reset(seed=batch_seeds)
        goal_snapshot = generate_online_goals(
            world,
            goal_offset_steps=goal_offset_steps,
            seed=batch_seeds[0] + 1000,
            mode="online_rollout",
        )

        actions_seq: list[np.ndarray] = []
        alive = np.ones(n_envs, dtype=bool)
        ep_succ = np.zeros(n_envs, dtype=bool)
        final_rewards = np.zeros(n_envs, dtype=np.float64)

        for _ in range(eval_budget):
            actions = policy.get_action(world.infos)
            actions_seq.append(actions.copy())
            mask = alive if not alive.all() else None
            _, rewards, terminateds, truncateds, world.infos = world.envs.step(
                actions, mask=mask
            )
            for gk, gv in goal_snapshot.items():
                world.infos[gk] = gv.copy()
            final_rewards = np.where(alive, rewards, final_rewards)
            ep_succ |= terminateds
            alive &= ~(terminateds | truncateds)
            if not alive.any():
                break

        return {
            "actions": actions_seq,
            "cem_calls_cum": cem_calls,
            "episode_successes": ep_succ,
            "final_states": world.infos["state"].copy(),
            "final_rewards": final_rewards,
        }
    finally:
        world.close()


def _run_instrumented_batch(
    model: torch.nn.Module,
    batch_seeds: list[int],
    eval_budget: int = 25,
    goal_offset_steps: int = 25,
) -> dict[str, Any]:
    n_envs = len(batch_seeds)
    world = swm.World(
        "swm/PushT-v1",
        num_envs=n_envs,
        image_shape=(224, 224),
        max_episode_steps=100,
    )
    try:
        img_tf = build_imagenet_transform(224)
        plan_cfg = PlanConfig(
            horizon=5,
            receding_horizon=5,
            history_len=1,
            action_block=5,
            warm_start=True,
        )
        adapter = LeWMAdapter(
            model=model,
            history_size=3,
            action_block=5,
            dtype="float32",
            device="cuda",
        )
        solver = CEMSolver(
            model=adapter.model,
            batch_size=1,
            num_samples=300,
            var_scale=1.0,
            n_steps=30,
            topk=30,
            device="cuda",
            seed=batch_seeds[0],
        )
        policy = InstrumentedWorldModelPolicy(
            adapter=adapter,
            solver=solver,
            config=plan_cfg,
            transform={"pixels": img_tf, "goal": img_tf},
        )
        world.set_policy(policy)
        world.reset(seed=batch_seeds)
        goal_snapshot = generate_online_goals(
            world,
            goal_offset_steps=goal_offset_steps,
            seed=batch_seeds[0] + 1000,
            mode="online_rollout",
        )
        policy.reset_tracking(clear_records=True)

        actions_seq: list[np.ndarray] = []
        alive = np.ones(n_envs, dtype=bool)
        ep_succ = np.zeros(n_envs, dtype=bool)
        final_rewards = np.zeros(n_envs, dtype=np.float64)

        for _ in range(eval_budget):
            actions = policy.get_action(world.infos)
            actions_seq.append(actions.copy())
            mask = alive if not alive.all() else None
            _, rewards, terminateds, truncateds, world.infos = world.envs.step(
                actions, mask=mask
            )
            for gk, gv in goal_snapshot.items():
                world.infos[gk] = gv.copy()
            final_rewards = np.where(alive, rewards, final_rewards)
            ep_succ |= terminateds
            alive &= ~(terminateds | truncateds)
            if not alive.any():
                break

        return {
            "actions": actions_seq,
            "cem_calls_cum": policy.cem_calls_cum.copy(),
            "pred_passes_cum": policy.pred_passes_cum.copy(),
            "episode_successes": ep_succ,
            "final_states": world.infos["state"].copy(),
            "final_rewards": final_rewards,
            "records": list(policy.records),
            "policy": policy,
        }
    finally:
        world.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_fixed_k_parity_10_seeds() -> None:
    """Compare InstrumentedWorldModelPolicy (Fixed-K=5) vs vanilla WorldModelPolicy on 10 seeds."""
    model = _load_pusht_model().to("cuda").eval()
    model.requires_grad_(False)

    seed_batches = [
        [100, 101, 102, 103],
        [104, 105, 106, 107],
        [108, 109],
    ]
    all_records: list[dict[str, Any]] = []

    for batch_seeds in seed_batches:
        vanilla = _run_vanilla_batch(model, batch_seeds, eval_budget=25)
        inst = _run_instrumented_batch(model, batch_seeds, eval_budget=25)

        assert len(vanilla["actions"]) == len(inst["actions"])
        for step_idx, (a_van, a_inst) in enumerate(
            zip(vanilla["actions"], inst["actions"])
        ):
            np.testing.assert_allclose(
                a_inst,
                a_van,
                rtol=1e-5,
                atol=1e-6,
                equal_nan=True,
                err_msg=f"Action mismatch at step={step_idx} for seeds={batch_seeds}",
            )

        np.testing.assert_array_equal(
            inst["cem_calls_cum"],
            vanilla["cem_calls_cum"],
            err_msg=f"cem_calls_cum mismatch for seeds={batch_seeds}",
        )
        np.testing.assert_array_equal(
            inst["episode_successes"],
            vanilla["episode_successes"],
            err_msg=f"Episode outcome mismatch for seeds={batch_seeds}",
        )
        np.testing.assert_allclose(
            inst["final_states"],
            vanilla["final_states"],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            inst["final_rewards"],
            vanilla["final_rewards"],
            rtol=1e-5,
            atol=1e-5,
        )
        all_records.extend(inst["records"])

    # Confirm t=0 NaN invariants across all 10 episodes from the parity run
    t0_rows = [r for r in all_records if r["step_idx"] == 0]
    assert len(t0_rows) == 10
    for row in t0_rows:
        assert math.isnan(row["s_1step"]), "t=0 s_1step must be NaN, not 0.0"
        assert math.isnan(row["s_plan_raw"]), "t=0 s_plan_raw must be NaN, not 0.0"
        assert math.isnan(row["s_cos"]), "t=0 s_cos must be NaN, not 0.0"
        assert math.isfinite(row["r_t"])
        assert math.isfinite(row["z_norm"])
        assert math.isfinite(row["elite_std"])

    # Confirm block-boundary finite signals at t=5, 10, ... and NaN mid-block
    for row in all_records:
        step_i = row["step_idx"]
        if step_i > 0 and step_i % 5 == 0:
            assert math.isfinite(row["s_1step"])
            assert math.isfinite(row["s_plan_raw"])
            assert math.isfinite(row["s_cos"])
        else:
            assert math.isnan(row["s_1step"])
            assert math.isnan(row["s_plan_raw"])
            assert math.isnan(row["s_cos"])


class _DummyEmbedModel(torch.nn.Module):
    """Lightweight deterministic model to unit-test masking, t=0 NaN, and Parquet schema."""

    def __init__(self, embed_dim: int = 16, act_dim: int = 2) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.act_dim = act_dim
        self.bn = torch.nn.BatchNorm1d(embed_dim)
        self.bn.eval()
        self.proj = torch.nn.Linear(3, embed_dim)
        self.action_encoder = torch.nn.Linear(act_dim, embed_dim)
        self.action_encoder.emb_dim = embed_dim  # type: ignore[attr-defined]
        self.predictor = torch.nn.Module()
        self.predictor.num_frames = 3  # type: ignore[attr-defined]
        self.predictor.input_dim = embed_dim  # type: ignore[attr-defined]

    def encode(self, info: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        mean_rgb = pixels.mean(dim=(-2, -1))
        emb = self.bn(self.proj(mean_rgb.reshape(b * t, 3))).reshape(b, t, self.embed_dim)
        out = dict(info)
        out["emb"] = emb
        return out

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return emb + 0.1 * act_emb

    def rollout(
        self,
        info: dict[str, torch.Tensor],
        action_sequence: torch.Tensor,
        history_size: int = 3,
    ) -> dict[str, torch.Tensor]:
        b, s, t = action_sequence.shape[:3]
        h_init = info["pixels"].shape[2]
        enc = self.encode({"pixels": info["pixels"][:, 0]})
        z0 = enc["emb"].unsqueeze(1).expand(b, s, h_init, self.embed_dim)
        act_emb = self.action_encoder(action_sequence[..., : self.act_dim])
        preds = [z0[:, :, -1, :]]
        for step in range(t - h_init + 1):
            preds.append(preds[-1] + 0.1 * act_emb[:, :, min(step, t - 1), :])
        out = dict(info)
        out["predicted_emb"] = torch.stack(preds, dim=2)
        return out


class _DummyEnv:
    def __init__(self, num_envs: int = 3, act_dim: int = 2) -> None:
        import gymnasium as gym

        self.num_envs = num_envs
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(num_envs, act_dim), dtype=np.float32
        )


class _DummySolver:
    def __init__(self, num_samples: int = 10, n_steps: int = 2) -> None:
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.calls: list[int] = []
        self._n_envs = 0
        self._config: Any = None
        self._act_dim = 0

    def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
        self._n_envs = n_envs
        self._config = config
        self._act_dim = int(np.prod(action_space.shape[1:])) * config.action_block

    @property
    def action_dim(self) -> int:
        return self._act_dim

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def horizon(self) -> int:
        return int(self._config.horizon)

    def solve(
        self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
    ) -> dict[str, Any]:
        bs = len(info_dict["pixels"])
        self.calls.append(bs)
        actions = torch.full(
            (bs, self._config.horizon, self._act_dim), 0.25, dtype=torch.float32
        )
        var = torch.full(
            (bs, self._config.horizon, self._act_dim), 0.5, dtype=torch.float32
        )
        return {"actions": actions, "var": [var]}

    def __call__(
        self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
    ) -> dict[str, Any]:
        return self.solve(info_dict, init_action=init_action)


def test_t0_nan_and_terminated_env_zero_cem_calls(tmp_path: Path) -> None:
    """Verify t=0 NaN surprise, zero post-termination CEM calls, and Parquet/JSON schemas."""
    model = _DummyEmbedModel(embed_dim=16, act_dim=2)
    adapter = LeWMAdapter(
        model=model,
        history_size=3,
        action_block=1,
        dtype="float32",
        device="cpu",
    )
    solver = _DummySolver(num_samples=10, n_steps=2)
    cfg = PlanConfig(
        horizon=3,
        receding_horizon=2,
        history_len=1,
        action_block=1,
        warm_start=True,
    )
    policy = InstrumentedWorldModelPolicy(adapter=adapter, solver=solver, config=cfg)
    policy.set_env(_DummyEnv(num_envs=3, act_dim=2))

    def make_info(
        terminated: list[bool],
        truncated: list[bool] | None = None,
        flush: list[bool] | None = None,
        val_offset: float = 0.0,
    ) -> dict[str, Any]:
        pixels = torch.zeros((3, 1, 3, 8, 8), dtype=torch.float32)
        for i in range(3):
            pixels[i] = 0.1 * (i + 1) + val_offset
        info: dict[str, Any] = {
            "pixels": pixels,
            "goal": torch.zeros((3, 1, 3, 8, 8), dtype=torch.float32),
            "reward": np.array([0.1, 0.2, 0.3], dtype=np.float64),
            "terminated": np.array(terminated, dtype=bool)[:, None],
            "truncated": np.array(truncated or [False, False, False], dtype=bool)[:, None],
        }
        if flush is not None:
            info["_needs_flush"] = np.array(flush, dtype=bool)
        return info

    # Step 0: all 3 active -> CEM runs for batch size 3; t=0 s_1step/s_plan_raw must be NaN
    act0 = policy.get_action(make_info([False, False, False], val_offset=0.0))
    assert act0.shape == (3, 2)
    assert solver.calls == [3]
    np.testing.assert_array_equal(policy.cem_calls_cum, [1, 1, 1])
    assert len(policy.records) == 3
    for row in policy.records:
        assert row["step_idx"] == 0
        assert math.isnan(row["s_1step"])
        assert math.isnan(row["s_plan_raw"])
        assert math.isnan(row["s_cos"])

    # Step 1: env 1 terminates -> only 2 active, buffer still has 1 action left (receding_horizon=2)
    act1 = policy.get_action(make_info([False, True, False], val_offset=0.05))
    assert np.isnan(act1[1]).all()
    assert not policy.active_mask[1]
    assert solver.calls == [3]  # no CEM call yet
    np.testing.assert_array_equal(policy.cem_calls_cum, [1, 1, 1])
    pred_at_term = policy.pred_passes_cum[1]

    # Step 2: buffers for active envs (0 and 2) empty -> replan ONLY for 2 active envs
    act2 = policy.get_action(make_info([False, True, False], val_offset=0.10))
    assert np.isnan(act2[1]).all()
    assert solver.calls == [3, 2]
    np.testing.assert_array_equal(policy.cem_calls_cum, [2, 1, 2])
    assert policy.pred_passes_cum[1] == pred_at_term

    # Step 3: env 0 truncates, env 2 still active; env 1 still dead even if terminated flag flips False without _needs_flush
    policy.get_action(
        make_info([False, False, False], truncated=[True, False, False], val_offset=0.15)
    )
    assert not policy.active_mask[0]
    assert not policy.active_mask[1]
    assert policy.active_mask[2]
    cem_env0_frozen = int(policy.cem_calls_cum[0])
    pred_env0_frozen = int(policy.pred_passes_cum[0])

    # Step 4: only env 2 replans (batch size 1); env 0 and 1 have 0 CEM calls and frozen counters
    policy.get_action(make_info([False, False, False], val_offset=0.20))
    assert solver.calls == [3, 2, 1]
    assert policy.cem_calls_cum[0] == cem_env0_frozen
    assert policy.pred_passes_cum[0] == pred_env0_frozen
    assert policy.cem_calls_cum[1] == 1
    assert policy.pred_passes_cum[1] == pred_at_term
    assert policy.cem_calls_cum[2] == 3

    # Step 5: all remaining env 2 terminates -> zero solver calls when all inactive
    policy.get_action(make_info([False, False, True], val_offset=0.25))
    assert not policy.active_mask.any()
    assert solver.calls == [3, 2, 1]
    act_dead = policy.get_action(make_info([False, False, True], val_offset=0.30))
    assert np.isnan(act_dead).all()
    assert solver.calls == [3, 2, 1]

    # Verify Parquet + run_meta.json schema completeness
    pq_path, meta_path = policy.save_artifacts(
        tmp_path / "unit_out",
        run_meta={"env_name": "dummy", "seed": 0},
    )
    table = pq.read_table(pq_path)
    assert table.schema.equals(STEP_PARQUET_SCHEMA), (
        f"Schema mismatch:\n{table.schema}\nvs\n{STEP_PARQUET_SCHEMA}"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "env_name",
        "seed",
        "timestamp_utc",
        "torch_version",
        "cuda_available",
        "git_commit",
        "num_steps_logged",
        "cem_calls_total",
        "pred_passes_total",
    ):
        assert key in meta, f"Missing key {key} in run_meta.json"
    assert meta["num_steps_logged"] == len(policy.records)
    assert meta["cem_calls_total"] == int(policy.cem_calls_cum.sum())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_predict_one_step_variable_length_t_lt_L_and_eval_bn() -> None:
    """Verify LeWMAdapter.predict_one_step matches LeWM.rollout for t=1,2,3 without padding."""
    model = _load_pusht_model().to("cuda")
    # Put model intentionally in train() to verify adapter enforces BatchNorm1d eval safety
    model.train()
    adapter = LeWMAdapter(
        model=model,
        history_size=3,
        action_block=5,
        dtype="float32",
        device="cuda",
    )
    for mod in adapter.model.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            assert not mod.training

    torch.manual_seed(7)
    pixels = torch.randn((1, 1, 3, 224, 224), device="cuda", dtype=torch.float32)
    z0 = adapter.encode(pixels)[:, -1, :]  # (1, 192) - must not raise BatchNorm1d error
    assert z0.shape == (1, 192)
    assert torch.isfinite(z0).all()

    for hist_len in (1, 2, 3):
        z_hist = torch.randn((1, hist_len, 192), device="cuda", dtype=torch.float32)
        act_hist = torch.randn((1, hist_len, 10), device="cuda", dtype=torch.float32)
        pred_adapter = adapter.predict_one_step(z_hist, act_hist)

        with torch.no_grad():
            act_emb = model.action_encoder(act_hist)
            pred_direct = model.predict(z_hist, act_emb)[:, -1, :].float()

        torch.testing.assert_close(pred_adapter, pred_direct, rtol=1e-5, atol=1e-6)


def test_signal_math_helpers() -> None:
    """Sanity-check all Phase 1 signal formulas in src/signals.py."""
    z_a = torch.tensor([[3.0, 4.0], [1.0, 0.0]], dtype=torch.float32)
    z_b = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    torch.testing.assert_close(compute_s_1step(z_a, z_b), torch.tensor([5.0, math.sqrt(2.0)]))
    torch.testing.assert_close(compute_s_plan_raw(z_a, z_b), torch.tensor([5.0, math.sqrt(2.0)]))
    s_cos = compute_s_cos(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]))
    torch.testing.assert_close(s_cos, torch.tensor([1.0]))
    r_t = compute_sigreg_shell_drift(torch.tensor([[1.0, 1.0]]))  # norm=sqrt(2), d=2 -> r_t=0
    torch.testing.assert_close(r_t, torch.tensor([0.0]), atol=1e-6, rtol=1e-6)
    std_3d = compute_elite_std(torch.ones((2, 5, 10)))
    torch.testing.assert_close(std_3d, torch.ones(2))
    elites_4d = torch.stack([torch.zeros((2, 5, 10)), torch.ones((2, 5, 10))], dim=1)
    assert compute_elite_std(elites_4d).shape == (2,)


def test_launch_dual_t4_dry_run_and_merge(tmp_path: Path) -> None:
    """Verify launch_dual_t4.py --dry-run (dual + single GPU) and shard merge logic."""
    launcher = REPO_ROOT / "scripts" / "launch_dual_t4.py"
    assert launcher.exists(), "scripts/launch_dual_t4.py missing"

    proc_dual = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--dry-run",
            "--gpus",
            "0,1",
            "--seeds",
            "0-9",
            "--config",
            "configs/envs/pusht.yaml",
            "--output-dir",
            str(tmp_path / "dual_out"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan_dual = json.loads(proc_dual.stdout)
    assert plan_dual["dry_run"] is True
    assert plan_dual["gpus"] == ["0", "1"]
    assert len(plan_dual["shards"]) == 2
    assert plan_dual["shards"][0]["CUDA_VISIBLE_DEVICES"] == "0"
    assert plan_dual["shards"][1]["CUDA_VISIBLE_DEVICES"] == "1"
    assert plan_dual["shards"][0]["seeds"] == [0, 1, 2, 3, 4]
    assert plan_dual["shards"][1]["seeds"] == [5, 6, 7, 8, 9]

    proc_single = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--dry-run",
            "--gpus",
            "0",
            "--seeds",
            "0-3",
            "--config",
            "configs/envs/reacher.yaml",
            "--output-dir",
            str(tmp_path / "single_out"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan_single = json.loads(proc_single.stdout)
    assert plan_single["gpus"] == ["0"]
    assert len(plan_single["shards"]) == 1
    assert plan_single["shards"][0]["seeds"] == [0, 1, 2, 3]

    # Verify shard Parquet merge & run_meta preservation
    from src.instrumentation import write_run_meta, write_steps_parquet

    s0 = tmp_path / "merge_out" / "shards" / "gpu_0_shard_0"
    s1 = tmp_path / "merge_out" / "shards" / "gpu_1_shard_1"
    row_base = {
        "env_name": "swm/PushT-v1",
        "seed": 0,
        "env_idx": 0,
        "episode_idx": 0,
        "step_idx": 0,
        "macro_step": 0,
        "plan_age": 0,
        "active": True,
        "replanned": True,
        "done": False,
        "episode_success": False,
        "steps_since_replan": 0,
        "cem_calls_cum": 1,
        "pred_passes_cum": 100,
        "s_1step": float("nan"),
        "s_plan_raw": float("nan"),
        "s_cos": float("nan"),
        "r_t": 0.5,
        "z_norm": 13.8,
        "elite_std": 0.4,
        "cem_solve_ms": 10.0,
        "goal_cost": 1.2,
        "delta_goal_cost": float("nan"),
        "z_to_goal_dist": 2.5,
        "z_step_delta": float("nan"),
        "action_norm": 0.35,
        "env_dist_to_goal": 100.0,
        "perturbation_active": False,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "success": False,
    }
    write_steps_parquet([row_base], s0 / "pusht_steps.parquet")
    row1 = dict(row_base, seed=1, episode_idx=1)
    write_steps_parquet([row1], s1 / "pusht_steps.parquet")
    write_run_meta({"env": "pusht", "num_steps_logged": 1}, s0 / "run_meta.json")
    write_run_meta({"env": "pusht", "num_steps_logged": 1}, s1 / "run_meta.json")
    (s0 / "phase1_summary.json").write_text(
        json.dumps(
            {
                "config": "c",
                "envs": ["pusht"],
                "seeds": [0],
                "dtype": "float16",
                "num_envs": 1,
                "baseline": {
                    "pusht": {
                        "env_name": "swm/PushT-v1",
                        "dtype": "float16",
                        "num_episodes": 1,
                        "seeds": [0],
                        "horizon": 5,
                        "receding_horizon": 5,
                        "action_block": 5,
                        "episode_successes": [True],
                        "mean_cem_calls_per_ep": 2.0,
                        "mean_pred_passes_per_ep": 90000.0,
                        "mean_cem_solve_ms": 1000.0,
                        "wall_time_s": 5.0,
                        "peak_vram_mb": 200.0,
                        "num_step_records": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (s1 / "phase1_summary.json").write_text(
        json.dumps(
            {
                "config": "c",
                "envs": ["pusht"],
                "seeds": [1],
                "dtype": "float16",
                "num_envs": 1,
                "baseline": {
                    "pusht": {
                        "env_name": "swm/PushT-v1",
                        "dtype": "float16",
                        "num_episodes": 1,
                        "seeds": [1],
                        "horizon": 5,
                        "receding_horizon": 5,
                        "action_block": 5,
                        "episode_successes": [False],
                        "mean_cem_calls_per_ep": 2.0,
                        "mean_pred_passes_per_ep": 90000.0,
                        "mean_cem_solve_ms": 1000.0,
                        "wall_time_s": 6.0,
                        "peak_vram_mb": 210.0,
                        "num_step_records": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    merged = merge_parquet_shards([s0, s1], tmp_path / "merge_out")
    assert len(merged) == 1
    merged_tbl = pq.read_table(merged[0])
    assert merged_tbl.num_rows == 2
    assert merged_tbl.schema.equals(STEP_PARQUET_SCHEMA)

    shards_meta = [
        {"shard_id": "s0", "gpu_id": "0", "seeds": [0], "configs": [], "shard_dir": s0},
        {"shard_id": "s1", "gpu_id": "1", "seeds": [1], "configs": [], "shard_dir": s1},
    ]
    merged_sum = merge_phase1_summaries(shards_meta, tmp_path / "merge_out")
    assert merged_sum is not None
    assert (tmp_path / "merge_out" / "phase1_summary.json").exists()
    assert merged_sum["baseline"]["pusht"]["num_episodes"] == 2
    assert merged_sum["baseline"]["pusht"]["success_rate_pct"] == 50.0

    out_meta_path = preserve_run_meta(
        shards_meta, tmp_path / "merge_out", merged, [], merged_summary=merged_sum
    )
    out_meta = json.loads(out_meta_path.read_text(encoding="utf-8"))
    assert out_meta["num_shards"] == 2
    assert out_meta["all_seeds"] == [0, 1]
    assert out_meta["summary"]["baseline"]["pusht"]["num_episodes"] == 2


def test_no_phase2_to_6_scaffolding() -> None:
    """Audit Phase 1/2 repo files to ensure no premature Phase 3-6 scaffolding exists."""
    forbidden = re.compile(
        r"(DINOWMAdapter|OpTTAAdapter|AdaReP|distractor|phase[3-6]|\bClass\s+[AB]\b|epsilon_0|alpha_delta)",
        re.IGNORECASE,
    )
    scan_roots = [
        REPO_ROOT / "src",
        REPO_ROOT / "configs",
        REPO_ROOT / "scripts",
        REPO_ROOT / "notebooks",
    ]
    hits: list[str] = []
    for root in scan_roots:
        if not root.exists():
            continue
        for file_path in root.rglob("*"):
            if not file_path.is_file() or "__pycache__" in file_path.parts:
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if forbidden.search(line):
                    hits.append(f"{file_path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "Found premature Phase 2-6 scaffolding:\n" + "\n".join(hits)


def test_mplbackend_module_sanitized(tmp_path: Path) -> None:
    """Simulate Kaggle Papermill MPLBACKEND=module://... and verify Agg sanitization."""
    bad_env = dict(os.environ)
    bad_env["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"

    # 1. Direct run_phase1_repro.py CLI must sanitize MPLBACKEND before importing matplotlib/swm
    proc_runner = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_phase1_repro.py"), "--help"],
        cwd=str(REPO_ROOT),
        env=bad_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Phase 1" in proc_runner.stdout

    # 2. Import run_phase1_repro + matplotlib in a subprocess with bad MPLBACKEND
    proc_import = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, scripts.run_phase1_repro, matplotlib; "
            "assert os.environ.get('MPLBACKEND') == 'Agg'; "
            "assert matplotlib.get_backend().lower() == 'agg'",
        ],
        cwd=str(REPO_ROOT),
        env=bad_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_import.returncode == 0

    # 3. launch_dual_t4.py must sanitize MPLBACKEND in spawned shard worker env
    worker_script = tmp_path / "check_mpl_worker.py"
    worker_script.write_text(
        "import argparse, os, matplotlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--seeds')\n"
        "p.add_argument('--output-dir')\n"
        "p.add_argument('--device')\n"
        "p.add_argument('--config', default=None)\n"
        "p.parse_known_args()\n"
        "assert os.environ.get('MPLBACKEND') == 'Agg', os.environ.get('MPLBACKEND')\n"
        "assert matplotlib.get_backend().lower() == 'agg'\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "launch_dual_t4.py"),
            "--script",
            str(worker_script),
            "--gpus",
            "0",
            "--seeds",
            "0",
            "--output-dir",
            str(tmp_path / "mpl_out"),
        ],
        cwd=str(REPO_ROOT),
        env=bad_env,
        capture_output=True,
        text=True,
        check=True,
    )

    # 4. Notebook cells explicitly export MPLBACKEND=Agg
    nb = json.loads(
        (REPO_ROOT / "notebooks" / "kaggle_phase1_repro.ipynb").read_text(
            encoding="utf-8"
        )
    )
    cells_by_id = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert 'os.environ["MPLBACKEND"] = "Agg"' in cells_by_id["p1-env-setup"]
    for cid in ("p1-verify-ckpts", "p1-swm-fovs", "p1-run-dual-t4", "p1-inspect-outputs"):
        assert '"MPLBACKEND": "Agg"' in cells_by_id[cid], f"Missing Agg in {cid}"

