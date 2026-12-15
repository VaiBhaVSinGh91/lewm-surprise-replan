"""Phase 4 (H3: Compute-Matched Adaptive Replanning) verification tests."""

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
    build_ledger_d_rows,
    build_table2_h3_rows,
    compute_aucsc,
    evaluate_h3_regime,
    interpolate_frontier_sr,
    paired_bootstrap_delta,
)
from src.distractors import (
    ClassCPhysicalShock,
    ClassDCombinedDistractor,
    apply_distractor_to_infos,
    apply_physical_perturbation,
    build_distractor,
)
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_imagenet_transform,
)
from src.triggers import (
    AdaRePTrigger,
    FixedIntervalTrigger,
    FixedSurpriseTrigger,
    PlannerCostTrigger,
    RandomMatchedTrigger,
    build_trigger,
)


def test_fixed_interval_trigger_5_parity_with_default_none() -> None:
    """Verify FixedIntervalTrigger(5) matches trigger=None actions, cem_calls_cum, and records."""
    from tests.test_phase2_h1 import _DummyCostSolver, _DummyEnv, _DummyPhase2Model

    tf = build_imagenet_transform(224)

    def _run(use_trigger: bool) -> dict[str, Any]:
        torch.manual_seed(0)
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
            horizon=5,
            receding_horizon=5,
            history_len=1,
            action_block=2,
            warm_start=True,
        )
        trig = FixedIntervalTrigger(k=5, k_max=5) if use_trigger else None
        policy = InstrumentedWorldModelPolicy(
            adapter=adapter,
            solver=solver,
            config=cfg,
            transform={"pixels": tf, "goal": tf},
            env_name="swm/PushT-v1",
            trigger=trig,
        )
        policy.set_env(_DummyEnv(num_envs=2, act_dim=2))
        policy.reset_tracking(
            clear_records=True,
            episode_seeds=[100, 101],
            episode_id_offset=100,
            env_name="swm/PushT-v1",
        )
        actions = []
        rng = np.random.default_rng(9)
        for step_idx in range(14):
            pix = rng.integers(10, 200, size=(2, 1, 224, 224, 3), dtype=np.uint8)
            goal = rng.integers(10, 200, size=(2, 1, 224, 224, 3), dtype=np.uint8)
            info = {
                "pixels": pix,
                "goal": goal,
                "reward": np.zeros(2, dtype=np.float64),
                "terminated": np.zeros((2, 1), dtype=bool),
                "truncated": np.zeros((2, 1), dtype=bool),
            }
            actions.append(policy.get_action(info))
        return {
            "actions": actions,
            "cem_calls_cum": policy.cem_calls_cum.copy(),
            "pred_passes_cum": policy.pred_passes_cum.copy(),
            "records": policy.records,
        }

    res_none = _run(False)
    res_trig = _run(True)
    for a0, a1 in zip(res_none["actions"], res_trig["actions"]):
        np.testing.assert_allclose(a0, a1, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(res_none["cem_calls_cum"], res_trig["cem_calls_cum"])
    np.testing.assert_array_equal(res_none["pred_passes_cum"], res_trig["pred_passes_cum"])
    assert len(res_none["records"]) == len(res_trig["records"])
    for r0, r1 in zip(res_none["records"], res_trig["records"]):
        assert r0["replanned"] == r1["replanned"]
        assert r0["plan_age"] == r1["plan_age"]


def test_masked_subbatch_early_replan_and_terminated_env_zero_cem() -> None:
    """Verify early trigger replans ONLY the spiked env while terminated envs trigger zero CEM."""
    from tests.test_phase2_h1 import _DummyEnv, _DummyPhase2Model

    class _BatchRecordingSolver:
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
            return {"actions": actions, "var": [var], "costs": [1.0] * bs}

        def __call__(
            self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None
        ) -> dict[str, Any]:
            return self.solve(info_dict, init_action=init_action)

    tf = build_imagenet_transform(224)
    model = _DummyPhase2Model(embed_dim=8, act_dim=2)
    adapter = LeWMAdapter(
        model=model,
        history_size=3,
        action_block=2,
        dtype="float32",
        device="cpu",
    )
    solver = _BatchRecordingSolver()
    cfg = PlanConfig(
        horizon=5,
        receding_horizon=5,
        history_len=1,
        action_block=2,
        warm_start=True,
    )
    trig = FixedSurpriseTrigger(threshold=1.5, signal="s_1step", k_max=5)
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

    # Step 0: all 3 envs replan (batch size 3)
    base_pix = np.full((3, 1, 224, 224, 3), 100, dtype=np.uint8)
    goal = np.full((3, 1, 224, 224, 3), 50, dtype=np.uint8)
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

    # Step 1: env 2 terminates -> active_mask[2] = False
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
    cem_env2_frozen = int(policy.cem_calls_cum[2])
    pred_env2_frozen = int(policy.pred_passes_cum[2])

    # Step 2 (block boundary with action_block=2):
    # Spike pixels ONLY on env 0 (black -> white jump) while env 1 stays smooth
    step2_pix = base_pix.copy()
    step2_pix[0] = 255  # huge latent spike on env 0 only
    policy.get_action(
        {
            "pixels": step2_pix,
            "goal": goal.copy(),
            "reward": np.zeros(3),
            "terminated": np.zeros((3, 1), dtype=bool),
            "truncated": np.zeros((3, 1), dtype=bool),
        }
    )
    # Only env 0 spiked -> solver ran for sub-batch size 1!
    assert solver.batch_sizes == [3, 1]
    assert policy.cem_calls_cum[0] == 2
    assert policy.cem_calls_cum[1] == 1  # env 1 reused cached plan
    assert policy.cem_calls_cum[2] == cem_env2_frozen
    assert policy.pred_passes_cum[2] == pred_env2_frozen


def test_random_trigger_rng_isolation_and_adarep_math() -> None:
    """Verify RandomMatchedTrigger does not perturb torch RNG and AdaReP math is exact."""
    # 1. Torch RNG isolation
    def _run_torch_with_random_trigger(trig_seed: int) -> torch.Tensor:
        torch.manual_seed(12345)
        trig = RandomMatchedTrigger(p=0.5, trigger_seed=trig_seed, k_max=5)
        trig.reset(n_envs=2, episode_seeds=[100, 101])
        for m in range(1, 5):
            _ = trig.should_replan(0, plan_age=m, step_idx=m * 5, macro_step=m, signals={})
            _ = trig.should_replan(1, plan_age=m, step_idx=m * 5, macro_step=m, signals={})
        return torch.randn(16)

    t_a = _run_torch_with_random_trigger(111)
    t_b = _run_torch_with_random_trigger(999)
    torch.testing.assert_close(t_a, t_b)

    # 2. AdaRePTrigger exact math:
    # L_hat = z_macro_delta / (macro_action_norm + gamma)
    # EMA: d_bar = beta*d + (1-beta)*prev_d, L_bar = beta*L_hat + (1-beta)*prev_L
    # eps_t = eps0 * exp(-alpha_delta * d_bar) * exp(-alpha_L * L_bar)
    eps0, ad, aL, beta, gamma = 10.0, 0.1, 0.05, 0.5, 1e-6
    ada = AdaRePTrigger(
        epsilon_0=eps0, alpha_delta=ad, alpha_L=aL, ema_beta=beta, gamma=gamma, k_max=5
    )
    ada.reset(n_envs=1, episode_seeds=[0])

    # Step 1: first update sets d_bar = 2.0, L_hat = 4.0 / (2.0 + 1e-6)
    d1, zd1, an1 = 2.0, 4.0, 2.0
    L1 = zd1 / (an1 + gamma)
    eps1_expected = eps0 * math.exp(-ad * d1) * math.exp(-aL * L1)
    trig1 = ada.should_replan(
        0,
        plan_age=1,
        step_idx=5,
        macro_step=1,
        signals={"s_1step": d1, "z_macro_delta": zd1, "macro_action_norm": an1},
    )
    assert ada.last_eps[0] == pytest.approx(eps1_expected, rel=1e-9)
    assert trig1 is (d1 > eps1_expected)

    # Step 2: high surprise & high sensitivity -> eps_t drops below d2 -> triggers
    d2, zd2, an2 = 8.0, 12.0, 1.0
    L2 = zd2 / (an2 + gamma)
    d_bar2 = beta * d2 + (1.0 - beta) * d1
    L_bar2 = beta * L2 + (1.0 - beta) * L1
    eps2_expected = eps0 * math.exp(-ad * d_bar2) * math.exp(-aL * L_bar2)
    assert eps2_expected < eps1_expected
    trig2 = ada.should_replan(
        0,
        plan_age=2,
        step_idx=10,
        macro_step=2,
        signals={"s_1step": d2, "z_macro_delta": zd2, "macro_action_norm": an2},
    )
    assert ada.last_eps[0] == pytest.approx(eps2_expected, rel=1e-9)
    assert trig2 is True

    # Ceiling enforcement when plan_age >= k_max even at low surprise
    assert (
        ada.should_replan(
            0,
            plan_age=5,
            step_idx=25,
            macro_step=5,
            signals={"s_1step": 0.01, "z_macro_delta": 0.01, "macro_action_norm": 1.0},
        )
        is True
    )

    # PlannerCostTrigger NaN safety
    pc = PlannerCostTrigger(threshold=0.2, metric="elite_std", k_max=5)
    assert pc.should_replan(0, plan_age=1, step_idx=5, macro_step=1, signals={"elite_std": float("nan")}) is False
    assert pc.should_replan(0, plan_age=5, step_idx=25, macro_step=5, signals={"elite_std": float("nan")}) is True
    assert isinstance(build_trigger("adarep", 10.0, alpha_delta=0.06, alpha_L=0.03), AdaRePTrigger)


def test_class_c_and_d_determinism_and_perturbation_window() -> None:
    """Verify Class C & Class D physical + visual determinism (N=1 vs N=4) on PushT-v1."""
    import stable_worldmodel as swm

    dist_c = build_distractor("class_c", "severe")
    dist_d = build_distractor("class_d", "severe")
    assert isinstance(dist_c, ClassCPhysicalShock)
    assert isinstance(dist_d, ClassDCombinedDistractor)
    assert dist_c.is_active(10) and not dist_c.is_active(9) and not dist_c.is_active(15)
    assert dist_d.is_active(10) and dist_d.is_active(20) and not dist_d.is_active(25)

    seeds = [200, 201, 202, 203]

    # Run N=4 with Class D shock at step 10, then compare slot 0 & slot 2 vs N=1
    w4 = swm.World("swm/PushT-v1", num_envs=4, image_shape=(224, 224), max_episode_steps=50)
    try:
        w4.reset(seed=seeds)
        act_c4 = apply_physical_perturbation(w4, dist_d, step_idx=10, episode_seeds=seeds)
        assert act_c4.tolist() == [True, True, True, True]
        info4 = {"pixels": w4.infos["pixels"].copy(), "goal": w4.infos["goal"].copy()}
        vis4 = apply_distractor_to_infos(info4, dist_d, episode_seeds=seeds, step_indices=[10] * 4)
        assert vis4.tolist() == [True, True, True, True]
        state4 = w4.infos["state"].copy()
        pix4 = info4["pixels"].copy()
    finally:
        w4.close()

    for idx, s in enumerate(seeds):
        w1 = swm.World("swm/PushT-v1", num_envs=1, image_shape=(224, 224), max_episode_steps=50)
        try:
            w1.reset(seed=[s])
            act_c1 = apply_physical_perturbation(w1, dist_d, step_idx=10, episode_seeds=[s])
            assert act_c1.tolist() == [True]
            info1 = {"pixels": w1.infos["pixels"].copy(), "goal": w1.infos["goal"].copy()}
            apply_distractor_to_infos(info1, dist_d, episode_seeds=[s], step_indices=[10])
            np.testing.assert_allclose(w1.infos["state"][0], state4[idx], atol=1e-6)
            np.testing.assert_array_equal(info1["pixels"][0], pix4[idx])
        finally:
            w1.close()


def test_phase4_strictly_no_phase5_or_6_scaffolding() -> None:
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
    assert not hits, "Found premature Phase 5-6 scaffolding:\n" + "\n".join(hits)


def test_h3_calibration_aucsc_frontier_and_bootstrap() -> None:
    """Verify H3 compute_aucsc, interpolate_frontier_sr, paired_bootstrap_delta, and regime eval."""
    import pandas as pd

    # 1. Exact trapezoidal AUCSC (span-normalized default + raw unnormalized option)
    assert compute_aucsc([2.0, 4.0], [20.0, 60.0]) == pytest.approx(40.0)
    assert compute_aucsc(
        [2.0, 4.0], [20.0, 60.0], budget_min=2.0, budget_max=6.0
    ) == pytest.approx(40.0)
    assert compute_aucsc(
        [2.0, 4.0],
        [20.0, 60.0],
        budget_min=2.0,
        budget_max=6.0,
        normalize_by_span=False,
    ) == pytest.approx(20.0)

    # 2. Linear frontier interpolation
    assert interpolate_frontier_sr([(2.0, 20.0), (4.0, 60.0)], 3.0) == pytest.approx(40.0)
    assert interpolate_frontier_sr([(2.0, 20.0), (4.0, 60.0)], 5.0) == pytest.approx(60.0)

    # 3. Paired bootstrap delta (1,000 resamples)
    a = np.array([True, True, True, False, True, False, True, False, True, False])
    b = np.array([False, True, False, False, True, False, False, False, False, False])
    # 60% vs 20% -> +40.0 pp
    delta_res = paired_bootstrap_delta(a, b, n_boot=1000, seed=42)
    assert delta_res["delta_sr_pp"] == pytest.approx(40.0)
    assert delta_res["ci_low"] <= delta_res["delta_sr_pp"] <= delta_res["ci_high"]
    assert 0.0 <= delta_res["p_value"] <= 1.0

    # 4. Regime evaluation + Ledger D + Table 2 row builders
    seeds = list(range(10))
    fk5_ep = pd.DataFrame(
        {"seed": seeds, "episode_success": [s < 2 for s in seeds], "cem_calls": [2] * 10, "pred_passes": [90000] * 10}
    )
    fk2_ep = pd.DataFrame(
        {"seed": seeds, "episode_success": [s < 3 for s in seeds], "cem_calls": [5] * 10, "pred_passes": [225000] * 10}
    )
    rand_ep = pd.DataFrame(
        {"seed": seeds, "episode_success": [s < 2 for s in seeds], "cem_calls": [3] * 10, "pred_passes": [135000] * 10}
    )
    ada_ep = pd.DataFrame(
        {"seed": seeds, "episode_success": [s < 6 for s in seeds], "cem_calls": [3] * 10, "pred_passes": [135000] * 10}
    )
    reg_res = evaluate_h3_regime(
        "class_c",
        [
            {"strategy": "fixed_k", "label": "fixed_k_5", "param": 5, "ep_df": fk5_ep},
            {"strategy": "fixed_k", "label": "fixed_k_2", "param": 2, "ep_df": fk2_ep},
            {"strategy": "random", "label": "random_0.2", "param": 0.2, "ep_df": rand_ep},
            {"strategy": "adarep", "label": "adarep_9.5", "param": 9.5, "ep_df": ada_ep},
        ],
        n_boot=200,
    )
    ada_pt = [p for p in reg_res["points"] if p["label"] == "adarep_9.5"][0]
    assert ada_pt["success_rate_pct"] == pytest.approx(60.0)
    assert ada_pt["fixed_k_interp_sr_pct"] == pytest.approx(20.0 + (1.0 / 3.0) * 10.0)
    assert ada_pt["delta_vs_k5_boot"]["delta_sr_pp"] == pytest.approx(40.0)
    assert ada_pt["delta_vs_random_boot"]["delta_sr_pp"] == pytest.approx(40.0)
    assert reg_res["strategies"]["adarep"]["aucsc"] == pytest.approx(60.0)

    h3_summary = {"regimes": {"class_c": reg_res}}
    ledger_rows = build_ledger_d_rows(h3_summary)
    table2_rows = build_table2_h3_rows(h3_summary)
    assert len(ledger_rows) == 4
    assert len(table2_rows) == 3


def test_launch_dual_t4_phase4_trigger_sweep_dry_run(tmp_path: Path) -> None:
    """Verify launch_dual_t4.py --worker-script scripts/run_trigger_sweep.py --dry-run."""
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
            "configs/experiments/phase4_h3.yaml",
            "--seeds",
            "100-149",
            "--output-dir",
            str(tmp_path / "p4_dry"),
            "--regime",
            "class_c",
            "--trigger",
            "adarep",
            "--param",
            "9.5",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert len(plan["shards"]) == 2
    assert plan["shards"][0]["seeds"] == list(range(100, 125))
    assert plan["shards"][1]["seeds"] == list(range(125, 150))
    for shard in plan["shards"]:
        cmd_str = " ".join(shard["cmd"])
        assert "run_trigger_sweep.py" in cmd_str
        assert "--regime class_c" in cmd_str
        assert "--trigger adarep" in cmd_str
        assert "--param 9.5" in cmd_str


def test_kaggle_phase4_notebook_valid_nbformat_and_ast() -> None:
    """Validate notebooks/kaggle_phase4_h3.ipynb nbformat=4 and Python syntax."""
    nb_path = REPO_ROOT / "notebooks" / "kaggle_phase4_h3.ipynb"
    assert nb_path.exists(), "Missing notebooks/kaggle_phase4_h3.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 7
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if src.lstrip().startswith("%%bash"):
            continue
        ast.parse(src)

