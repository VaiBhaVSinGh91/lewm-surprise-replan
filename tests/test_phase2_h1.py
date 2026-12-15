"""Phase 2 (H1 clean failure prediction) verification tests."""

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
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_worldmodel.policy import PlanConfig

from src.adapters import LeWMAdapter
from src.calibration import (
    _compute_binary_metrics_from_ep_arrays,
    _evaluate_episode_alarms,
    add_derived_surprise_signals,
    audit_qualitative_cases,
    calibrate_global_threshold,
    calibrate_time_varying_band,
    conformal_quantile,
    evaluate_all_signals_h1,
    fit_plan_age_medians,
    paired_bootstrap_ci,
    select_clean_successes,
    split_cal_test_by_seeds,
)
from src.instrumentation import (
    STEP_PARQUET_SCHEMA,
    InstrumentedWorldModelPolicy,
    build_action_scaler,
)
from src.signals import (
    compute_action_norm,
    compute_delta_goal_cost,
    compute_z_step_delta,
    compute_z_to_goal_dist,
)


class _DummyPhase2Model(torch.nn.Module):
    def __init__(self, embed_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.act_dim = act_dim
        self.proj = torch.nn.Linear(3, embed_dim)
        self.action_encoder = torch.nn.Linear(act_dim * 2, embed_dim)
        self.action_encoder.emb_dim = embed_dim  # type: ignore[attr-defined]
        self.predictor = torch.nn.Module()
        self.predictor.num_frames = 3  # type: ignore[attr-defined]
        self.predictor.input_dim = embed_dim  # type: ignore[attr-defined]

    def encode(self, info: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pixels = info["pixels"].float()
        b, t = pixels.shape[:2]
        mean_rgb = pixels.mean(dim=(-2, -1))
        out = dict(info)
        out["emb"] = self.proj(mean_rgb.reshape(b * t, 3)).reshape(b, t, self.embed_dim)
        return out

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return emb + 0.05 * act_emb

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
        act_emb = self.action_encoder(action_sequence)
        preds = [z0[:, :, -1, :]]
        for step in range(t - h_init + 1):
            preds.append(preds[-1] + 0.05 * act_emb[:, :, min(step, t - 1), :])
        out = dict(info)
        out["predicted_emb"] = torch.stack(preds, dim=2)
        return out


class _DummyEnv:
    def __init__(self, num_envs: int = 2, act_dim: int = 2) -> None:
        import gymnasium as gym

        self.num_envs = num_envs
        self.seeds = np.array([10 + i for i in range(num_envs)], dtype=np.int64)
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(num_envs, act_dim), dtype=np.float32
        )


class _DummyCostSolver:
    def __init__(self, num_samples: int = 10, n_steps: int = 2) -> None:
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.call_count = 0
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
        self.call_count += 1
        bs = len(info_dict["pixels"])
        actions = torch.full(
            (bs, self._config.horizon, self._act_dim), 0.5, dtype=torch.float32
        )
        var = torch.full(
            (bs, self._config.horizon, self._act_dim), 0.25, dtype=torch.float32
        )
        base_cost = 10.0 - 2.5 * self.call_count
        costs = [base_cost + 0.5 * i for i in range(bs)]
        return {"actions": actions, "var": [var], "costs": costs}

    def __call__(
        self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
    ) -> dict[str, Any]:
        return self.solve(info_dict, init_action=init_action)


def test_phase2_signal_helpers() -> None:
    """Verify Phase 2 signal computation helpers in src/signals.py."""
    z_t = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    z_goal = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    z_prev = torch.tensor([[3.0, 1.0]], dtype=torch.float32)
    torch.testing.assert_close(compute_z_to_goal_dist(z_t, z_goal), torch.tensor([5.0]))
    torch.testing.assert_close(compute_z_step_delta(z_t, z_prev), torch.tensor([3.0]))
    torch.testing.assert_close(
        compute_action_norm(torch.tensor([[0.6, 0.8]])), torch.tensor([1.0])
    )
    assert math.isnan(compute_delta_goal_cost(5.0, float("nan")))
    assert math.isnan(compute_delta_goal_cost(float("nan"), 5.0))
    assert compute_delta_goal_cost(3.5, 5.0) == pytest.approx(-1.5)


def test_phase2_parquet_schema_nan_invariants_and_backfill(tmp_path: Path) -> None:
    """Verify all 32 H1 Parquet columns, NaN invariants, plan_age, and finalize_episodes."""
    model = _DummyPhase2Model(embed_dim=8, act_dim=2)
    adapter = LeWMAdapter(
        model=model,
        history_size=3,
        action_block=2,
        dtype="float32",
        device="cpu",
    )
    solver = _DummyCostSolver(num_samples=10, n_steps=2)
    cfg = PlanConfig(
        horizon=3,
        receding_horizon=2,
        history_len=1,
        action_block=2,
        warm_start=True,
    )
    scaler = build_action_scaler([0.0, 0.0], [0.5, 0.5])
    policy = InstrumentedWorldModelPolicy(
        adapter=adapter,
        solver=solver,
        config=cfg,
        process={"action": scaler},
        env_name="swm/PushT-v1",
    )
    policy.set_env(_DummyEnv(num_envs=2, act_dim=2))
    policy.reset_tracking(
        clear_records=True,
        episode_seeds=[100, 101],
        episode_id_offset=100,
        env_name="swm/PushT-v1",
    )

    # 6 env steps with action_block=2, receding_horizon=2 => replan at t=0 and t=4
    for step_idx in range(6):
        pixels = torch.full((2, 1, 3, 8, 8), 0.1 * (step_idx + 1), dtype=torch.float32)
        goal = torch.zeros((2, 1, 3, 8, 8), dtype=torch.float32)
        state = np.tile(np.array([[10.0 * step_idx, 0.0]], dtype=np.float64), (2, 1))
        goal_state = np.tile(np.array([[100.0, 0.0]], dtype=np.float64), (2, 1))
        info = {
            "pixels": pixels,
            "goal": goal,
            "state": state,
            "goal_state": goal_state,
            "reward": np.array([0.0, 0.0], dtype=np.float64),
            "terminated": np.array([[False], [False]], dtype=bool),
            "truncated": np.array([[False], [False]], dtype=bool),
        }
        act = policy.get_action(info)
        # 0.5 * std(0.5) + mean(0.0) = 0.25 => norm = sqrt(0.25^2 + 0.25^2)
        np.testing.assert_allclose(act, np.full((2, 2), 0.25, dtype=np.float32))

    # Backfill episode_success: ep 100 -> True, ep 101 -> False
    policy.finalize_episodes([True, False], final_dones=[True, True], episode_ids=[100, 101])

    pq_path, _ = policy.save_artifacts(tmp_path / "p2_out", run_meta={"env_name": "swm/PushT-v1"})
    table = pq.read_table(pq_path)
    assert table.schema.equals(STEP_PARQUET_SCHEMA)
    expected_h1_cols = {
        "macro_step",
        "plan_age",
        "replanned",
        "done",
        "episode_success",
        "goal_cost",
        "delta_goal_cost",
        "z_to_goal_dist",
        "z_step_delta",
        "action_norm",
        "env_dist_to_goal",
        "perturbation_active",
    }
    assert expected_h1_cols.issubset(set(table.schema.names))

    rows = table.to_pylist()
    assert len(rows) == 12
    for row in rows:
        ep_id = row["episode_idx"]
        t = row["step_idx"]
        assert row["env_name"] == "swm/PushT-v1"
        assert row["seed"] == ep_id
        assert row["macro_step"] == t // 2
        assert row["perturbation_active"] is False
        assert row["episode_success"] is (ep_id == 100)
        assert row["done"] is (t == 5)
        assert math.isfinite(row["z_to_goal_dist"])
        assert math.isfinite(row["env_dist_to_goal"])
        assert row["action_norm"] == pytest.approx(math.sqrt(0.25**2 + 0.25**2), rel=1e-4)

        if t == 0:
            assert math.isnan(row["s_1step"])
            assert math.isnan(row["s_plan_raw"])
            assert math.isnan(row["s_cos"])
            assert math.isnan(row["z_step_delta"])
            assert row["replanned"] is True
            assert row["plan_age"] == 0
            assert math.isfinite(row["goal_cost"])
            assert math.isnan(row["delta_goal_cost"])
        elif t == 4:
            # Second replan
            assert row["replanned"] is True
            assert row["steps_since_replan"] == 0
            if row["step_idx"] == 0:
                assert row["plan_age"] == 0
            else:
                assert row["plan_age"] >= 1
            assert math.isfinite(row["goal_cost"])
            assert math.isfinite(row["delta_goal_cost"])
            assert row["delta_goal_cost"] == pytest.approx(-2.5, abs=1e-4)
            assert math.isfinite(row["z_step_delta"])
        else:
            # Non-replan steps (t=1,2,3,5)
            assert row["replanned"] is False
            assert math.isnan(row["goal_cost"])
            assert math.isnan(row["delta_goal_cost"])
            assert math.isfinite(row["z_step_delta"])


def test_phase2_strictly_phase2_only_audit() -> None:
    """Audit repo to confirm no unrequested OpTTA adapter scaffolding exists."""
    forbidden = re.compile(
        r"(OpTTAAdapter)",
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
    assert not hits, "Found premature Phase 3-6 scaffolding:\n" + "\n".join(hits)


def _make_synthetic_step_df(
    seeds: list[int],
    success_fn: Any,
    *,
    lengths_fn: Any | None = None,
    perturbed_seeds: set[int] | None = None,
    fail_outlier: float = 0.0,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    perturbed = perturbed_seeds or set()
    for ep_i, seed in enumerate(seeds):
        succ = bool(success_fn(seed))
        n_macro = int(lengths_fn(seed)) if lengths_fn is not None else 5
        for m in range(n_macro):
            t = m * 5
            base_s1 = 1.0 + 0.05 * seed if succ else 4.0 + 0.05 * seed
            base_sp = (2.0 + 0.5 * (m % 5)) if succ else (8.0 + 0.5 * (m % 5))
            if (not succ) and fail_outlier > 0.0:
                base_s1 += fail_outlier
                base_sp += fail_outlier
            rows.append(
                {
                    "env_name": "swm/PushT-v1",
                    "seed": int(seed),
                    "env_idx": 0,
                    "episode_idx": int(ep_i),
                    "step_idx": int(t),
                    "macro_step": int(m),
                    "plan_age": int(m % 5),
                    "active": True,
                    "replanned": (m % 5 == 0),
                    "done": (m == n_macro - 1),
                    "episode_success": succ,
                    "steps_since_replan": int((m % 5) * 5),
                    "cem_calls_cum": 1,
                    "pred_passes_cum": 100,
                    "s_1step": float("nan") if t == 0 else base_s1,
                    "s_plan_raw": float("nan") if t == 0 else base_sp,
                    "s_cos": float("nan") if t == 0 else (0.02 if succ else 0.12),
                    "r_t": 0.4 if succ else 1.2,
                    "z_norm": 13.5,
                    "elite_std": 0.3 if succ else 0.6,
                    "cem_solve_ms": 10.0,
                    "goal_cost": 1.0 if (m % 5 == 0) else float("nan"),
                    "delta_goal_cost": float("nan"),
                    "z_to_goal_dist": 2.0 if succ else 6.0,
                    "z_step_delta": float("nan") if t == 0 else 0.5,
                    "action_norm": 0.3,
                    "env_dist_to_goal": 10.0 if succ else 150.0,
                    "perturbation_active": (seed in perturbed),
                    "reward": 0.0,
                    "terminated": succ and (m == n_macro - 1),
                    "truncated": (not succ) and (m == n_macro - 1),
                    "success": succ and (m == n_macro - 1),
                }
            )
    return pd.DataFrame(rows)


def test_calibration_quantile_and_zero_failure_leakage() -> None:
    """Verify split-conformal quantile formula and zero leakage of failures/perturbations."""
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    # ceil((1 - 0.10) * 11) = ceil(9.9) = 10 -> 10.0
    assert conformal_quantile(scores, alpha=0.10) == pytest.approx(10.0)
    # ceil((1 - 0.30) * 11) = ceil(7.7) = 8 -> 8.0
    assert conformal_quantile(scores, alpha=0.30) == pytest.approx(8.0)

    # Overlapping seeds must raise
    df_all = _make_synthetic_step_df(
        list(range(20)),
        success_fn=lambda s: s % 2 == 0,
        perturbed_seeds={2},  # perturbed clean-labeled seed must also be excluded
        fail_outlier=1e6,
    )
    with pytest.raises(ValueError, match="overlap"):
        split_cal_test_by_seeds(df_all, [0, 1, 2], [2, 3])

    cal_df, test_df = split_cal_test_by_seeds(df_all, list(range(10)), list(range(10, 20)))
    assert set(cal_df["seed"].unique()) == set(range(10))
    assert set(test_df["seed"].unique()) == set(range(10, 20))

    cal_pos = select_clean_successes(cal_df)
    assert cal_pos["episode_success"].all()
    assert (~cal_pos["perturbation_active"]).all()
    assert 2 not in set(cal_pos["seed"].unique())

    # Compare against a cal_df with NO failures at all: eta and age_medians must be identical
    cal_df_no_fail = cal_df[cal_df["episode_success"]].copy()
    med_with_fail = fit_plan_age_medians(cal_pos)
    med_clean_only = fit_plan_age_medians(select_clean_successes(cal_df_no_fail))
    assert med_with_fail == med_clean_only

    eta_with_fail = calibrate_global_threshold(cal_pos, "s_1step", alpha=0.10)["eta"]
    eta_clean_only = calibrate_global_threshold(
        select_clean_successes(cal_df_no_fail), "s_1step", alpha=0.10
    )["eta"]
    assert eta_with_fail == pytest.approx(eta_clean_only)
    assert eta_with_fail < 100.0  # 1e6 failure outlier did NOT leak


def test_time_varying_band_tail_pooling_and_age_norm() -> None:
    """Verify N_{cal,t}^+ >= 25 tail-bin pooling, s_plan_norm, DT/TWA, and bootstrap CI."""
    # 30 clean success episodes in cal: lengths = 6 for first 15, 3 for next 15
    # macro_step 1,2 have 30 counts (>=25); macro_step 3,4,5 have 15 counts (<25 -> pooled = 45 >= 25!)
    cal_df = _make_synthetic_step_df(
        list(range(30)),
        success_fn=lambda s: True,
        lengths_fn=lambda s: 6 if s < 15 else 3,
    )
    cal_pos = select_clean_successes(cal_df)
    age_meds = fit_plan_age_medians(cal_pos, floor=1e-8)
    cal_derived = add_derived_surprise_signals(cal_pos, age_medians=age_meds, floor=1e-8)

    # Check s_plan_norm median on D_cal^+ at each plan_age > 0 is ~1.0
    for age in (1, 2, 3, 4):
        sub = cal_derived[(cal_derived["plan_age"] == age) & np.isfinite(cal_derived["s_plan_norm"])]
        if not sub.empty:
            assert float(sub["s_plan_norm"].median()) == pytest.approx(1.0, abs=1e-6)

    # Check floor safety when age median is 0
    zero_med = fit_plan_age_medians(
        cal_pos.assign(s_plan_raw=0.0), floor=1e-8
    )
    assert all(v >= 1e-8 for v in zero_med.values())

    band = calibrate_time_varying_band(cal_derived, "s_plan_norm", alpha=0.10, min_bin_count=25)
    assert band["tail_start_macro_step"] == 3
    assert set(band["thresholds_by_macro_step"].keys()) == {1, 2}
    assert band["tail_bin_count"] == 45
    assert math.isfinite(band["tail_threshold"])

    # Verify DT, TWA, and 1,000-rep bootstrap CI on synthetic test episodes
    test_df = _make_synthetic_step_df(
        list(range(30, 50)),
        success_fn=lambda s: s % 2 == 0,
        lengths_fn=lambda s: 6,
    )
    res = evaluate_all_signals_h1(
        cal_df, test_df, signals=("s_1step", "s_plan_norm"), alphas=(0.05, 0.10), n_boot=1000
    )
    sp = res["signals"]["s_plan_norm"]
    g10 = sp["global_cp"]["alpha_0.10"]
    assert g10["auroc"] == pytest.approx(1.0)
    assert g10["tpr"] == pytest.approx(1.0)
    assert 0.0 <= g10["dt_detected_mean"] <= 1.0
    assert 0.0 <= g10["twa"] <= 1.0
    ci_auroc = g10["bootstrap_ci_95"]["auroc"]
    assert ci_auroc["n_valid_boot"] == 1000
    assert ci_auroc["ci_low"] <= g10["auroc"] <= ci_auroc["ci_high"]

    # Explicit DT / TWA formula check on 2 episodes
    m = _compute_binary_metrics_from_ep_arrays(
        y_fail=np.array([1, 0]),
        scores=np.array([10.0, 1.0]),
        alarms=np.array([True, False]),
        dt_norm=np.array([0.25, 1.0]),
    )
    assert m["dt_detected_mean"] == pytest.approx(0.25)
    # Fail alarmed at DT=0.25 -> (1 - 0.25) = 0.75; succ unalarmed -> 1.0; mean = 0.875
    assert m["twa"] == pytest.approx(0.875)

    audit = audit_qualitative_cases(cal_df, test_df, signal="s_plan_norm", alpha=0.05, top_k=5)
    assert len(audit["tp_failures"]) == 5


def test_launch_dual_t4_phase2_logging_eval_dry_run(tmp_path: Path) -> None:
    """Verify scripts/launch_dual_t4.py --worker-script scripts/run_logging_eval.py --dry-run."""
    launcher = REPO_ROOT / "scripts" / "launch_dual_t4.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--dry-run",
            "--worker-script",
            "scripts/run_logging_eval.py",
            "--gpus",
            "0,1",
            "--config",
            "configs/experiments/phase2_h1.yaml",
            "--seeds",
            "0-19",
            "--output-dir",
            str(tmp_path / "p2_dry"),
            "--env",
            "pusht",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert len(plan["shards"]) == 2
    assert plan["shards"][0]["seeds"] == list(range(0, 10))
    assert plan["shards"][1]["seeds"] == list(range(10, 20))
    assert any("run_logging_eval.py" in part for part in plan["shards"][0]["cmd"])
    assert any("run_logging_eval.py" in part for part in plan["shards"][1]["cmd"])

