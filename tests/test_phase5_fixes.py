"""Phase 5 (Zero-Retraining Inference-Time Distractor Fixes) verification tests."""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stable_worldmodel.policy import PlanConfig

from src.adapters import LeWMAdapter
from src.calibration import (
    add_phase5_offline_signals,
    calibrate_and_gate_thresholds,
    evaluate_phase5_h2_fixes,
)
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_imagenet_transform,
)
from src.triggers import (
    GatedSurpriseTrigger,
    MedianSubSurpriseTrigger,
    build_trigger,
)


def test_median_sub_surprise_trigger_strictly_causal() -> None:
    """Verify MedianSubSurpriseTrigger is strictly causal and falls back cleanly at first macro-step."""
    def _run_seq(seq: list[float]) -> tuple[list[float], list[bool]]:
        trig = MedianSubSurpriseTrigger(threshold=2.0, window=3, signal="s_1step", k_max=5)
        trig.reset(n_envs=1, episode_seeds=[42])
        scores: list[float] = []
        fires: list[bool] = []
        for idx, val in enumerate(seq, start=1):
            fired = trig.should_replan(
                0,
                plan_age=idx,
                step_idx=idx * 5,
                macro_step=idx,
                signals={"s_1step": val},
            )
            scores.append(trig.last_score[0])
            fires.append(fired)
        return scores, fires

    # Two sequences identical on macro-steps 1..3, differing wildly at step 4
    scores_a, fires_a = _run_seq([2.0, 2.5, 5.5, 0.1])
    scores_b, fires_b = _run_seq([2.0, 2.5, 5.5, 999.0])

    assert scores_a[:3] == scores_b[:3]
    assert fires_a[:3] == fires_b[:3]
    # Macro-step 1 has < 1 prior macro-step -> score=0.0, False
    assert scores_a[0] == pytest.approx(0.0)
    assert fires_a[0] is False
    # Macro-step 2: 2.5 - median([2.0]) = 0.5 <= 2.0
    assert scores_a[1] == pytest.approx(0.5)
    assert fires_a[1] is False
    # Macro-step 3: 5.5 - median([2.0, 2.5]) = 5.5 - 2.25 = 3.25 > 2.0 -> True
    assert scores_a[2] == pytest.approx(3.25)
    assert fires_a[2] is True

    built = build_trigger("median_sub", 2.0, window=3)
    assert isinstance(built, MedianSubSurpriseTrigger)


def test_gated_surprise_goal_progress_and_reeval_cost_accounting() -> None:
    """Verify goal_progress (0 extra passes) and reeval_cost (exact M passes + masking)."""
    # 1. goal_progress gate unit logic (zero extra predictor passes)
    gp = GatedSurpriseTrigger(
        surprise_threshold=3.0, gate_threshold=0.5, gate_mode="goal_progress", k_max=5
    )
    gp.reset(n_envs=1, episode_seeds=[0])
    assert gp.wants_reeval(plan_age=1, signals={"s_1step": 10.0}) is False
    # High s_1step, but z_to_goal_dist <= z_hat_to_goal_dist (no stall) -> False
    assert (
        gp.should_replan(
            0,
            plan_age=1,
            step_idx=5,
            macro_step=1,
            signals={"s_1step": 10.0, "z_to_goal_dist": 1.0, "z_hat_to_goal_dist": 1.5},
        )
        is False
    )
    # High s_1step AND stall > 0.5 -> True
    assert (
        gp.should_replan(
            0,
            plan_age=2,
            step_idx=10,
            macro_step=2,
            signals={"s_1step": 10.0, "z_to_goal_dist": 2.5, "z_hat_to_goal_dist": 1.5},
        )
        is True
    )

    # 2. reeval_cost gate inside InstrumentedWorldModelPolicy:
    #    - runs predict_remaining_cost ONLY for active envs with s_1step > tau_s
    #    - increments pred_passes_cum by exact M remaining macro-blocks
    #    - triggers CEM ONLY when j_reeval - last_goal_cost > tau_j
    #    - terminated env logs zero reevals & zero CEM calls
    from tests.test_phase2_h1 import _DummyEnv, _DummyPhase2Model

    class _ReevalTrackingAdapter(LeWMAdapter):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.reeval_calls: list[tuple[int, int]] = []
            self.override_j: list[float] | None = None

        @torch.no_grad()
        def predict_remaining_cost(
            self,
            z_hist: torch.Tensor,
            a_hist: torch.Tensor,
            remaining_actions: torch.Tensor,
            z_goal: torch.Tensor,
        ) -> tuple[torch.Tensor, int]:
            j_vals, passes = super().predict_remaining_cost(
                z_hist, a_hist, remaining_actions, z_goal
            )
            self.reeval_calls.append((z_hist.shape[0], remaining_actions.shape[1]))
            if self.override_j is not None:
                j_vals = torch.tensor(self.override_j, dtype=torch.float32)
            return j_vals, passes

    class _CountingSolver:
        def __init__(self) -> None:
            self.num_samples = 10
            self.n_steps = 2
            self.batch_sizes: list[int] = []
            self._act_dim = 0
            self._config: Any = None

        def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None:
            self._config = config
            self._act_dim = int(np.prod(action_space.shape[1:])) * config.action_block

        @property
        def action_dim(self) -> int:
            return self._act_dim

        @property
        def n_envs(self) -> int:
            return 3

        @property
        def horizon(self) -> int:
            return int(self._config.horizon)

        def solve(
            self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
        ) -> dict[str, Any]:
            bs = len(info_dict["pixels"])
            self.batch_sizes.append(bs)
            actions = torch.full(
                (bs, self._config.horizon, self._act_dim), 0.1, dtype=torch.float32
            )
            var = torch.full(
                (bs, self._config.horizon, self._act_dim), 0.2, dtype=torch.float32
            )
            return {"actions": actions, "var": [var], "costs": [5.0] * bs}

        def __call__(
            self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
        ) -> dict[str, Any]:
            return self.solve(info_dict, init_action=init_action)

    tf = build_imagenet_transform(224)
    model = _DummyPhase2Model(embed_dim=8, act_dim=2)
    adapter = _ReevalTrackingAdapter(
        model=model, history_size=3, action_block=2, dtype="float32", device="cpu"
    )
    solver = _CountingSolver()
    cfg = PlanConfig(
        horizon=5, receding_horizon=5, history_len=1, action_block=2, warm_start=True
    )
    trig = build_trigger(
        "gated_surprise", [1.0, 10.0], gate_mode="reeval_cost", k_max=5
    )
    assert isinstance(trig, GatedSurpriseTrigger)

    policy = InstrumentedWorldModelPolicy(
        adapter=adapter,
        solver=solver,
        config=cfg,
        transform={"pixels": tf, "goal": tf},
        env_name="swm/PushT-v1",
        trigger=trig,
    )
    policy.set_env(_DummyEnv(num_envs=3, act_dim=2))
    policy.reset_tracking(
        clear_records=True,
        episode_seeds=[10, 11, 12],
        episode_id_offset=10,
        env_name="swm/PushT-v1",
    )

    base_pix = np.full((3, 1, 224, 224, 3), 80, dtype=np.uint8)
    goal = np.full((3, 1, 224, 224, 3), 50, dtype=np.uint8)
    # Step 0: all 3 replan (100 CEM passes each)
    policy.get_action(
        {
            "pixels": base_pix.copy(),
            "goal": goal.copy(),
            "reward": np.zeros(3),
            "terminated": np.zeros((3, 1), dtype=bool),
            "truncated": np.zeros((3, 1), dtype=bool),
        }
    )
    assert solver.batch_sizes == [3]
    assert adapter.reeval_calls == []
    assert policy.pred_passes_cum.tolist() == [100, 100, 100]

    # Step 1: env 2 terminates -> frozen
    policy.get_action(
        {
            "pixels": base_pix.copy(),
            "goal": goal.copy(),
            "reward": np.zeros(3),
            "terminated": np.array([[False], [False], [True]]),
            "truncated": np.zeros((3, 1), dtype=bool),
        }
    )
    assert not policy.active_mask[2]
    assert policy.pred_passes_cum[2] == 100

    # Step 2 (block boundary, 4 remaining blocks M=4):
    # Spike pixels on BOTH env 0 and env 1 (s_1step > 1.0) so both pass wants_reeval.
    # Set j_reeval: env 0 -> 8.0 (delta=3.0 <= 10.0, benign!), env 1 -> 25.0 (delta=20.0 > 10.0, shock!).
    step2_pix = base_pix.copy()
    step2_pix[0] = 255
    step2_pix[1] = 255
    adapter.override_j = [8.0, 25.0]
    policy.get_action(
        {
            "pixels": step2_pix,
            "goal": goal.copy(),
            "reward": np.zeros(3),
            "terminated": np.zeros((3, 1), dtype=bool),
            "truncated": np.zeros((3, 1), dtype=bool),
        }
    )
    # Only 1 batched reeval call on the 2 active gated envs with M=4 remaining blocks!
    assert adapter.reeval_calls == [(2, 4)]
    # Only env 1 triggered CEM replan (batch size 1); env 0 reused cached plan; env 2 frozen!
    assert solver.batch_sizes == [3, 1]
    assert policy.cem_calls_cum.tolist() == [1, 2, 1]
    # pred_passes_cum:
    # - env 0: 100 + 1 (1-step) + 4 (reeval) = 105
    # - env 1: 100 + 1 (1-step) + 4 (reeval) + 100 (CEM) = 205
    # - env 2: frozen at 100
    assert policy.pred_passes_cum.tolist() == [105, 205, 100]


def test_phase5_fiper_and_gating_calibration_zero_leakage_and_causality() -> None:
    """Verify causal offline s_med_sub and D_cal^+ FIPER AND-gating (FPR <= alpha, zero leakage)."""
    from tests.test_phase2_h1 import _make_synthetic_step_df

    cal_df = _make_synthetic_step_df(
        list(range(40)),
        success_fn=lambda s: s < 30,  # 30 clean successes, 10 failures
        fail_outlier=1e6,
    )
    # Verify causal s_med_sub_w3: changing future step_idx=20 does not alter step_idx=10
    df_a = add_phase5_offline_signals(cal_df[cal_df["seed"] == 0].copy())
    cal_mut = cal_df[cal_df["seed"] == 0].copy()
    cal_mut.loc[cal_mut["step_idx"] == 20, "s_1step"] = 9999.0
    df_b = add_phase5_offline_signals(cal_mut)
    v_a = df_a.loc[df_a["step_idx"] == 10, "s_med_sub_w3"].iloc[0]
    v_b = df_b.loc[df_b["step_idx"] == 10, "s_med_sub_w3"].iloc[0]
    assert v_a == pytest.approx(v_b)

    # Zero leakage into FIPER AND-gate calibration
    cal_only_pos = cal_df[cal_df["episode_success"]].copy()
    g_full = calibrate_and_gate_thresholds(cal_df, "s_1step", "elite_std", alpha=0.05)
    g_pos = calibrate_and_gate_thresholds(cal_only_pos, "s_1step", "elite_std", alpha=0.05)
    assert g_full["tau_1"] == pytest.approx(g_pos["tau_1"])
    assert g_full["tau_2"] == pytest.approx(g_pos["tau_2"])
    assert g_full["cal_fpr"] <= 0.05

    # End-to-end offline H2 fix comparison
    test_df = _make_synthetic_step_df(
        list(range(100, 110)),
        success_fn=lambda s: s < 105,
    )
    dist_df = test_df.copy()
    dist_df.loc[dist_df["episode_success"], "s_1step"] += 5.0  # benign-OOD spike on successes
    res = evaluate_phase5_h2_fixes(
        cal_df, test_df, {"class_b_mod": dist_df}, alphas=(0.05,), n_boot=20
    )
    assert len(res["rows"]) > 0
    assert any(r["fix"] == "and_s1_elite_std" for r in res["rows"])


def test_phase5_strictly_no_phase6_scaffolding() -> None:
    """Audit repo to confirm zero Phase 6 scaffolding (DINOWMAdapter, OpTTAAdapter, phase6)."""
    forbidden = re.compile(
        r"(DINOWMAdapter|OpTTAAdapter|phase6)",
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
    assert not hits, "Found premature Phase 6 scaffolding:\n" + "\n".join(hits)


def test_launch_dual_t4_phase5_dry_run(tmp_path: Path) -> None:
    """Verify launch_dual_t4.py --dry-run with phase5_fixes.yaml and Phase 5 triggers."""
    launcher = REPO_ROOT / "scripts" / "launch_dual_t4.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(launcher),
            "--dry-run",
            "--worker-script",
            "scripts/run_trigger_sweep.py",
            "--gpus",
            "0,1",
            "--config",
            "configs/experiments/phase5_fixes.yaml",
            "--seeds",
            "100-199",
            "--output-dir",
            str(tmp_path / "p5_dry"),
            "--env",
            "pusht",
            "--regime",
            "class_d",
            "--trigger",
            "gated_reeval",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert len(plan["shards"]) == 2
    assert plan["shards"][0]["seeds"] == list(range(100, 150))
    assert plan["shards"][1]["seeds"] == list(range(150, 200))
    for shard in plan["shards"]:
        cmd_str = " ".join(shard["cmd"])
        assert "run_trigger_sweep.py" in cmd_str
        assert "phase5_fixes.yaml" in cmd_str
        assert "--regime class_d" in cmd_str
        assert "--trigger gated_reeval" in cmd_str


def test_kaggle_phase5_notebook_valid_nbformat_and_ast() -> None:
    """Validate notebooks/kaggle_phase5_fixes.ipynb nbformat=4 and Python syntax."""
    nb_path = REPO_ROOT / "notebooks" / "kaggle_phase5_fixes.ipynb"
    assert nb_path.exists(), "Missing notebooks/kaggle_phase5_fixes.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if src.lstrip().startswith("%%bash"):
            continue
        ast.parse(src)

