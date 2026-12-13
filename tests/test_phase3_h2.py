"""Phase 3 (H2: Distractor Robustness & Benign-OOD Audit) verification tests."""

from __future__ import annotations

import ast
import json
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
    build_ledger_c_rows,
    evaluate_h2_condition,
    evaluate_h2_suite,
    fit_frozen_h2_calibration,
    select_clean_successes,
)
from src.distractors import (
    ClassAHueDistractor,
    ClassBMovingPatchDistractor,
    apply_distractor_to_infos,
    build_distractor,
    build_fov_bg_options,
    PUSHT_DEFAULT_VARIATIONS,
)
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_imagenet_transform,
)


def _make_sample_rgb_batch(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(n, 1, 224, 224, 3), dtype=np.uint8)


def test_class_a_and_b_determinism_batch_invariance_and_goal_rules() -> None:
    """Verify Class A & B bit-exact determinism, N=1 vs N=4 parity, and goal/window rules."""
    rng_frames = np.random.default_rng(123)
    base_pixels = rng_frames.integers(30, 220, size=(4, 1, 224, 224, 3), dtype=np.uint8)
    base_goal = rng_frames.integers(30, 220, size=(4, 1, 224, 224, 3), dtype=np.uint8)
    seeds_4 = [100, 101, 102, 103]

    # --- Class A: transforms both pixels & goal identically, active on all steps ---
    dist_a = build_distractor("class_a", "moderate")
    assert isinstance(dist_a, ClassAHueDistractor)
    assert dist_a.apply_to_goal is True

    for step_idx in (0, 5, 15, 30):
        info_4 = {"pixels": base_pixels.copy(), "goal": base_goal.copy()}
        out_4 = dict(info_4)
        mask_4 = apply_distractor_to_infos(
            out_4, dist_a, episode_seeds=seeds_4, step_indices=[step_idx] * 4
        )
        assert mask_4.tolist() == [True, True, True, True]
        assert out_4["perturbation_active"].reshape(-1).tolist() == [True, True, True, True]
        assert not np.array_equal(out_4["pixels"], base_pixels)
        assert not np.array_equal(out_4["goal"], base_goal)

        # Identical pixel & goal transform on the same frame
        same_frame = base_pixels[0, 0].copy()
        np.testing.assert_array_equal(
            dist_a.transform_frame(same_frame, episode_seed=100, step_idx=step_idx),
            dist_a.transform_goal(same_frame, episode_seed=100),
        )

        # Bit-for-bit match: N=1 vs N=4 across each env slot
        for env_i, ep_seed in enumerate(seeds_4):
            out_1 = {
                "pixels": base_pixels[env_i : env_i + 1].copy(),
                "goal": base_goal[env_i : env_i + 1].copy(),
            }
            apply_distractor_to_infos(
                out_1, dist_a, episode_seeds=[ep_seed], step_indices=[step_idx]
            )
            np.testing.assert_array_equal(out_1["pixels"][0], out_4["pixels"][env_i])
            np.testing.assert_array_equal(out_1["goal"][0], out_4["goal"][env_i])

    # --- Class B: pixels ONLY (goal untouched), active ONLY on 10 <= step_idx < 25 ---
    dist_b = build_distractor("class_b", "moderate")
    assert isinstance(dist_b, ClassBMovingPatchDistractor)
    assert dist_b.apply_to_goal is False

    for step_idx in (0, 9, 10, 17, 24, 25, 30):
        expected_active = 10 <= step_idx < 25
        info_4 = {"pixels": base_pixels.copy(), "goal": base_goal.copy()}
        mask_4 = apply_distractor_to_infos(
            info_4, dist_b, episode_seeds=seeds_4, step_indices=[step_idx] * 4
        )
        assert mask_4.tolist() == [expected_active] * 4
        assert info_4["perturbation_active"].reshape(-1).tolist() == [expected_active] * 4
        # Goal must NEVER change for Class B
        np.testing.assert_array_equal(info_4["goal"], base_goal)

        if expected_active:
            assert not np.array_equal(info_4["pixels"], base_pixels)
        else:
            np.testing.assert_array_equal(info_4["pixels"], base_pixels)

        # Bit-for-bit match across repeated calls and N=1 vs N=4
        for env_i, ep_seed in enumerate(seeds_4):
            out_1 = {
                "pixels": base_pixels[env_i : env_i + 1].copy(),
                "goal": base_goal[env_i : env_i + 1].copy(),
            }
            apply_distractor_to_infos(
                out_1, dist_b, episode_seeds=[ep_seed], step_indices=[step_idx]
            )
            np.testing.assert_array_equal(out_1["pixels"][0], info_4["pixels"][env_i])
            np.testing.assert_array_equal(out_1["goal"][0], base_goal[env_i])

    # Confirm build_fov_bg_options preserves PushT default variations
    fov_opts = build_fov_bg_options(["background.color"])
    for key in PUSHT_DEFAULT_VARIATIONS:
        assert key in fov_opts["variation"]
    assert "background.color" in fov_opts["variation"]


def test_policy_distractor_hook_logs_perturbation_active_without_mutating_infos() -> None:
    """Verify InstrumentedWorldModelPolicy logs perturbation_active without mutating infos."""
    from tests.test_phase2_h1 import _DummyCostSolver, _DummyEnv, _DummyPhase2Model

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
    dist_b = ClassBMovingPatchDistractor(severity="moderate", start_step=10, end_step=25)
    tf = build_imagenet_transform(224)
    policy = InstrumentedWorldModelPolicy(
        adapter=adapter,
        solver=solver,
        config=cfg,
        transform={"pixels": tf, "goal": tf},
        env_name="swm/PushT-v1",
        distractor=dist_b,
    )
    policy.set_env(_DummyEnv(num_envs=2, act_dim=2))
    policy.reset_tracking(
        clear_records=True,
        episode_seeds=[100, 101],
        episode_id_offset=100,
        env_name="swm/PushT-v1",
    )

    orig_pixels = _make_sample_rgb_batch(2, seed=5)
    orig_goal = _make_sample_rgb_batch(2, seed=6)
    for step_idx in range(26):
        info = {
            "pixels": orig_pixels.copy(),
            "goal": orig_goal.copy(),
            "reward": np.array([0.0, 0.0], dtype=np.float64),
            "terminated": np.array([[False], [False]], dtype=bool),
            "truncated": np.array([[False], [False]], dtype=bool),
        }
        snapshot_pixels = info["pixels"].copy()
        snapshot_goal = info["goal"].copy()
        policy.get_action(info)
        # Caller's infos must remain unmutated
        np.testing.assert_array_equal(info["pixels"], snapshot_pixels)
        np.testing.assert_array_equal(info["goal"], snapshot_goal)

    by_step = {
        (r["env_idx"], r["step_idx"]): r["perturbation_active"] for r in policy.records
    }
    for env_i in (0, 1):
        for t in range(26):
            assert by_step[(env_i, t)] is (10 <= t < 25)


def test_phase3_strictly_no_phase4_to_6_scaffolding() -> None:
    """Audit repo to confirm strictly Phase 3 only (zero Phase 4-6 scaffolding)."""
    forbidden = re.compile(
        r"(DINOWMAdapter|OpTTAAdapter|AdaReP|phase[4-6]|\bClass\s+[CD]\b|epsilon_0|alpha_delta)",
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
    assert not hits, "Found premature Phase 4-6 scaffolding:\n" + "\n".join(hits)


def test_h2_frozen_calibration_benign_ood_fpr_and_geometry() -> None:
    """Verify H2 freezes D_cal^+ thresholds, computes benign_ood_fpr, and splits active geometry."""
    from tests.test_phase2_h1 import _make_synthetic_step_df

    clean_cal_df = _make_synthetic_step_df(
        list(range(10)),
        success_fn=lambda s: s % 2 == 0,
        fail_outlier=1e6,
    )
    clean_only_cal_df = clean_cal_df[clean_cal_df["episode_success"]].copy()
    frozen_full = fit_frozen_h2_calibration(clean_cal_df, alphas=(0.05, 0.10))
    frozen_pos_only = fit_frozen_h2_calibration(clean_only_cal_df, alphas=(0.05, 0.10))
    assert frozen_full["age_medians"] == frozen_pos_only["age_medians"]
    assert frozen_full["global_cp"]["s_1step"]["alpha_0.05"]["eta"] == pytest.approx(
        frozen_pos_only["global_cp"]["s_1step"]["alpha_0.05"]["eta"]
    )
    eta_s1_05 = frozen_full["global_cp"]["s_1step"]["alpha_0.05"]["eta"]

    clean_test_df = _make_synthetic_step_df(
        [100, 101, 102, 103],
        success_fn=lambda s: s in (100, 101),
    )

    # Distracted dataset:
    # - ep 200 (success=True): low s_1step (< eta_s1_05) -> TN
    # - ep 201 (success=True): high s_1step (> eta_s1_05) -> FP (benign_ood_fpr = 1/2 = 0.5)
    # - ep 202, 203 (success=False): high s_1step -> TP
    # Also perturbation_active=True strictly on macro_step in {2, 3} with higher s_1step/r_t
    dist_df = _make_synthetic_step_df(
        [200, 201, 202, 203],
        success_fn=lambda s: s in (200, 201),
    )
    dist_df["perturbation_active"] = dist_df["macro_step"].isin([2, 3])
    dist_df.loc[dist_df["seed"] == 200, "s_1step"] = np.where(
        dist_df.loc[dist_df["seed"] == 200, "step_idx"] == 0, np.nan, 0.5
    )
    dist_df.loc[dist_df["seed"] == 201, "s_1step"] = np.where(
        dist_df.loc[dist_df["seed"] == 201, "step_idx"] == 0,
        np.nan,
        eta_s1_05 + 5.0,
    )
    dist_df.loc[dist_df["seed"].isin([202, 203]), "s_1step"] = np.where(
        dist_df.loc[dist_df["seed"].isin([202, 203]), "step_idx"] == 0,
        np.nan,
        eta_s1_05 + 25.0,
    )
    # Inject higher active-window geometry (keep seed 200 below eta so it remains TN)
    act_finite = (
        dist_df["perturbation_active"]
        & np.isfinite(dist_df["s_1step"])
        & (dist_df["seed"] != 200)
    )
    dist_df.loc[act_finite, "s_1step"] += 10.0
    dist_df.loc[dist_df["perturbation_active"], "r_t"] = 4.5
    dist_df.loc[~dist_df["perturbation_active"], "r_t"] = 0.5

    cond_res = evaluate_h2_condition(
        clean_cal_df,
        clean_test_df,
        dist_df,
        "class_b:moderate",
        alphas=(0.05, 0.10),
        n_boot=20,
    )
    # Frozen thresholds & medians must be untouched by distracted data
    assert cond_res["age_medians"] == frozen_full["age_medians"]
    s1_05 = cond_res["signals"]["s_1step"]["global_cp"]["alpha_0.05"]
    assert s1_05["eta"] == pytest.approx(eta_s1_05)
    assert s1_05["n_benign_ood_successes"] == 2
    assert s1_05["benign_ood_fpr"] == pytest.approx(0.5)
    assert s1_05["tpr"] == pytest.approx(1.0)
    assert cond_res["clean_sr_pct"] == pytest.approx(50.0)
    assert cond_res["plan_sr_pct"] == pytest.approx(50.0)
    assert cond_res["sr_drop_pp"] == pytest.approx(0.0)

    geom = cond_res["latent_geometry"]
    assert geom["n_steps_active"] == 8  # 4 episodes * 2 active macro_steps
    assert geom["active_mean_s_1step"] > geom["inactive_mean_s_1step"]
    assert geom["active_mean_r_t"] == pytest.approx(4.5)
    assert geom["inactive_mean_r_t"] == pytest.approx(0.5)

    suite = evaluate_h2_suite(
        clean_cal_df,
        clean_test_df,
        {"class_b:moderate": dist_df},
        env_label="pusht",
        alphas=(0.05,),
        n_boot=10,
    )
    rows = build_ledger_c_rows(suite, alpha=0.05, signals=("s_1step",))
    assert len(rows) == 2
    assert rows[1]["condition"] == "class_b:moderate"
    assert rows[1]["benign_ood_fpr"] == pytest.approx(0.5)
    assert rows[1]["eta_frozen"] == pytest.approx(eta_s1_05)


def test_launch_dual_t4_phase3_distractor_dry_run(tmp_path: Path) -> None:
    """Verify launch_dual_t4.py --dry-run forwards --distractor and --severity across GPUs."""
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
            "configs/experiments/phase3_h2.yaml",
            "--seeds",
            "100-119",
            "--output-dir",
            str(tmp_path / "p3_dry"),
            "--env",
            "pusht",
            "--distractor",
            "class_a",
            "--severity",
            "moderate",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert len(plan["shards"]) == 2
    assert plan["shards"][0]["seeds"] == list(range(100, 110))
    assert plan["shards"][1]["seeds"] == list(range(110, 120))
    for shard in plan["shards"]:
        cmd = shard["cmd"]
        assert "run_logging_eval.py" in " ".join(cmd)
        assert "--distractor" in cmd and "class_a" in cmd
        assert "--severity" in cmd and "moderate" in cmd


def test_kaggle_phase3_notebook_valid_nbformat_and_ast() -> None:
    """Validate notebooks/kaggle_phase3_h2.ipynb nbformat=4 and Python syntax."""
    nb_path = REPO_ROOT / "notebooks" / "kaggle_phase3_h2.ipynb"
    assert nb_path.exists(), "Missing notebooks/kaggle_phase3_h2.ipynb"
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

