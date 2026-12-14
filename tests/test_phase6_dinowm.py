"""Phase 6 (DINO-WM / dinowm_noprop H1 & H2 extension) verification tests."""

from __future__ import annotations

import ast
import json
import math
import os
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

DEFAULT_CACHE_DIR = Path(r"c:\World models\.cache\stable_worldmodel")
if "STABLEWM_HOME" not in os.environ and DEFAULT_CACHE_DIR.exists():
    os.environ["STABLEWM_HOME"] = str(DEFAULT_CACHE_DIR)

import stable_worldmodel as swm
from stable_worldmodel.policy import PlanConfig
from stable_worldmodel.solver import CEMSolver

from src.adapters import (
    DINOWMAdapter,
    load_world_model_adapter,
    patch_prejepa_unpickle,
)
from src.calibration import (
    add_derived_surprise_signals,
    calibrate_time_varying_band,
    compare_models_h1_h2,
    fit_plan_age_medians,
    select_clean_successes,
)
from src.distractors import build_distractor
from src.instrumentation import (
    InstrumentedWorldModelPolicy,
    build_imagenet_transform,
    generate_online_goals,
)


def _has_local_dinowm_ckpt() -> bool:
    home = Path(os.environ.get("STABLEWM_HOME", swm.data.utils.get_cache_dir()))
    return (home / "checkpoints" / "pusht" / "dinowm_noprop_object.ckpt").exists()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_local_dinowm_ckpt(),
    reason="CUDA GPU and pusht/dinowm_noprop_object.ckpt required",
)
def test_patch_prejepa_unpickle_and_dinowm_adapter_shapes_and_caches() -> None:
    """Verify patch_prejepa_unpickle, DINOWMAdapter shapes (t<L and t>=L), distances, and cache clearing."""
    patch_prejepa_unpickle()
    adapter = load_world_model_adapter(
        "dinowm_noprop", env_key="pusht", dtype="float16", device="cuda"
    )
    assert isinstance(adapter, DINOWMAdapter)
    assert adapter.has_sigreg is False
    assert adapter.img_size == 196
    assert adapter.latent_shape == (196, 384)

    # 1. Encode shapes: 5D -> (B, T, 196, 384), 4D -> (B, 196, 384)
    pix_5d = torch.randn((2, 2, 3, 196, 196), device="cuda", dtype=torch.float32)
    z_5d = adapter.encode(pix_5d)
    assert z_5d.shape == (2, 2, 196, 384)
    assert z_5d.dtype == torch.float32
    assert torch.isfinite(z_5d).all()

    z_4d = adapter.encode(pix_5d[:, 0])
    assert z_4d.shape == (2, 196, 384)

    # 2. predict_one_step for variable length t < L (1, 2) and t >= L (3)
    for hist_len in (1, 2, 3):
        z_hist = torch.randn((2, hist_len, 196, 384), device="cuda", dtype=torch.float32)
        act_hist = torch.randn((2, hist_len, 10), device="cuda", dtype=torch.float32)
        z_next = adapter.predict_one_step(z_hist, act_hist)
        assert z_next.shape == (2, 196, 384)
        assert z_next.dtype == torch.float32
        assert torch.isfinite(z_next).all()

    # 3. Patch-flattened latent_distance & cosine_distance
    d_l2 = adapter.latent_distance(z_5d[:, 0], z_5d[:, 1])
    d_cos = adapter.cosine_distance(z_5d[:, 0], z_5d[:, 1])
    assert d_l2.shape == (2,)
    assert d_cos.shape == (2,)
    assert (d_l2 >= 0).all()
    assert torch.isfinite(d_cos).all()

    # 4. plan_cem clears _init_cached_info/_goal_cached_info across S=num_samples vs S=1
    #    and across repeated (id, step_idx) resets (different pixels/goal must produce different outputs)
    plan_cfg = PlanConfig(horizon=5, receding_horizon=5, action_block=5, warm_start=True)
    solver = CEMSolver(
        model=adapter.model,
        batch_size=1,
        num_samples=16,
        var_scale=1.0,
        n_steps=2,
        topk=4,
        device="cuda",
        seed=42,
    )
    from gymnasium.spaces import Box

    solver.configure(
        action_space=Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=plan_cfg,
    )

    info_ep1 = {
        "pixels": torch.zeros((1, 1, 3, 196, 196), dtype=torch.float32),
        "goal": torch.ones((1, 1, 3, 196, 196), dtype=torch.float32),
        "action": torch.zeros((1, 1, 10), dtype=torch.float32),
        "id": torch.tensor([[0]], dtype=torch.long),
        "step_idx": torch.tensor([[0]], dtype=torch.long),
    }
    out1 = adapter.plan_cem(info_ep1, solver=solver, compute_z_hat=True)
    assert out1["z_hat_plan"].shape == (1, 5, 196, 384)
    assert not hasattr(adapter.model, "_init_cached_info")
    assert not hasattr(adapter.model, "_goal_cached_info")

    # Episode 2 with IDENTICAL id=0, step_idx=0 but different pixels/goal must NOT hit stale cache
    info_ep2 = {
        "pixels": torch.ones((1, 1, 3, 196, 196), dtype=torch.float32) * 2.0,
        "goal": torch.zeros((1, 1, 3, 196, 196), dtype=torch.float32),
        "action": torch.zeros((1, 1, 10), dtype=torch.float32),
        "id": torch.tensor([[0]], dtype=torch.long),
        "step_idx": torch.tensor([[0]], dtype=torch.long),
    }
    out2 = adapter.plan_cem(info_ep2, solver=solver, compute_z_hat=True)
    assert out2["z_hat_plan"].shape == (1, 5, 196, 384)
    assert not torch.allclose(out1["z_hat_plan"], out2["z_hat_plan"])


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_local_dinowm_ckpt(),
    reason="CUDA GPU and pusht/dinowm_noprop_object.ckpt required",
)
def test_dinowm_instrumented_policy_and_zero_post_termination_cem() -> None:
    """Verify DINOWMAdapter in InstrumentedWorldModelPolicy on 224x224 PushT + Class B, r_t=NaN, and termination."""
    adapter = load_world_model_adapter(
        "dinowm_noprop", env_key="pusht", dtype="float16", device="cuda"
    )
    plan_cfg = PlanConfig(horizon=5, receding_horizon=5, action_block=5, warm_start=True)
    solver = CEMSolver(
        model=adapter.model,
        batch_size=1,
        num_samples=16,
        var_scale=1.0,
        n_steps=2,
        topk=4,
        device="cuda",
        seed=7,
    )
    orig_solve = solver.solve
    solve_calls: list[int] = []

    def spy_solve(info_dict: dict, init_action: torch.Tensor | None = None) -> dict:
        solve_calls.append(len(info_dict["pixels"]))
        return orig_solve(info_dict, init_action=init_action)

    solver.solve = spy_solve  # type: ignore[method-assign]

    tf = build_imagenet_transform(196)
    dist_b = build_distractor("class_b", "moderate")
    policy = InstrumentedWorldModelPolicy(
        adapter=adapter,
        solver=solver,
        config=plan_cfg,
        transform={"pixels": tf, "goal": tf},
        env_name="swm/PushT-v1",
        distractor=dist_b,
    )

    world = swm.World("swm/PushT-v1", num_envs=2, image_shape=(224, 224), max_episode_steps=50)
    try:
        world.set_policy(policy)
        world.reset(seed=[100, 101])
        goal_snap = generate_online_goals(
            world, goal_offset_steps=25, seed=1100, mode="online_pusht_near_block"
        )
        policy.reset_tracking(
            clear_records=True, episode_seeds=[100, 101], episode_id_offset=100, env_name="swm/PushT-v1"
        )

        # Step 0..10 (11 steps, action_block=5 -> CEM at step 0 only)
        for step_i in range(11):
            if step_i == 6:
                # Simulate env 1 terminating at step 6 -> zero post-termination CEM calls
                world.infos["terminated"][1, 0] = True
            act = policy.get_action(world.infos)
            if step_i >= 6:
                assert np.isnan(act[1]).all()
            _, _, _, _, world.infos = world.envs.step(
                act, mask=np.array([True, False]) if step_i >= 6 else None
            )
            for k, v in goal_snap.items():
                world.infos[k] = v.copy()

        assert solve_calls == [2]
        assert policy.cem_calls_cum.tolist() == [1, 1]
        assert not policy.active_mask[1]

        t0_rows = [r for r in policy.records if r["step_idx"] == 0]
        assert len(t0_rows) == 2
        for r in t0_rows:
            assert math.isnan(r["s_1step"])
            assert math.isnan(r["s_plan_raw"])
            assert math.isnan(r["s_cos"])
            assert math.isnan(r["r_t"])

        for r in policy.records:
            assert math.isnan(r["r_t"]), "DINOWMAdapter (has_sigreg=False) must log r_t=NaN"
            if r["step_idx"] in (5, 10):
                assert math.isfinite(r["s_1step"])
                assert math.isfinite(r["s_plan_raw"])
            if r["step_idx"] == 10:
                assert r["perturbation_active"] is True
            else:
                assert r["perturbation_active"] is False
    finally:
        world.close()


def test_phase6_tail_bin_pooling_at_n_cal_pos_50_alpha_005() -> None:
    """Verify N_{cal,t}^+ >= 25 tail-bin pooling check at N_cal_pos=50, alpha=0.05."""
    from tests.test_phase2_h1 import _make_synthetic_step_df

    # 50 clean successes: 30 of length 6, 20 of length 3
    # macro_step 1, 2 have 50 (>=25); macro_step 3, 4, 5 have 30? Wait:
    # Make 20 of length 6 and 30 of length 3 -> macro_step 1,2 have 50 (>=25), macro_step 3,4,5 have 20 (<25 -> pooled=60 >= 25!)
    cal_df = _make_synthetic_step_df(
        list(range(50)),
        success_fn=lambda s: True,
        lengths_fn=lambda s: 6 if s < 20 else 3,
    )
    cal_pos = select_clean_successes(cal_df)
    meds = fit_plan_age_medians(cal_pos)
    cal_derived = add_derived_surprise_signals(cal_pos, age_medians=meds)
    band = calibrate_time_varying_band(
        cal_derived, "s_plan_norm", alpha=0.05, min_bin_count=25
    )
    assert band["tail_start_macro_step"] == 3
    assert set(band["thresholds_by_macro_step"].keys()) == {1, 2}
    assert band["bin_counts"] == {1: 50, 2: 50}
    assert band["tail_bin_count"] == 60
    assert math.isfinite(band["tail_threshold"])


def test_compare_models_h1_h2_schema() -> None:
    """Verify compare_models_h1_h2 builds valid H1 & H2 comparison tables."""
    lewm_h1 = {
        "signals": {
            "s_1step": {
                "global_cp": {
                    "alpha_0.05": {"auroc": 0.865, "tpr": 0.044, "fpr": 0.031, "twa": 0.330}
                }
            },
            "s_plan_norm": {
                "global_cp": {
                    "alpha_0.05": {"auroc": 0.881, "tpr": 0.441, "fpr": 0.062, "twa": 0.488}
                }
            },
        }
    }
    dino_h1 = {
        "signals": {
            "s_1step": {
                "global_cp": {
                    "alpha_0.05": {"auroc": 0.780, "tpr": 0.300, "fpr": 0.040, "twa": 0.450}
                }
            },
            "s_plan_norm": {
                "global_cp": {
                    "alpha_0.05": {"auroc": 0.810, "tpr": 0.350, "fpr": 0.050, "twa": 0.480}
                }
            },
        }
    }
    lewm_h2 = {
        "clean_reference": {
            "plan_sr_pct": 32.0,
            "sr_drop_pp": 0.0,
            "signals": {
                "s_1step": {"global_cp": {"alpha_0.05": {"auroc": 0.865, "tpr": 0.044, "benign_ood_fpr": 0.031}}},
            },
        },
        "conditions": {
            "class_b_moderate": {
                "plan_sr_pct": 28.0,
                "sr_drop_pp": 4.0,
                "signals": {
                    "s_1step": {"global_cp": {"alpha_0.05": {"auroc": 0.614, "tpr": 0.208, "benign_ood_fpr": 0.250}}},
                },
            }
        },
    }
    dino_h2 = {
        "clean_reference": {
            "plan_sr_pct": 40.0,
            "sr_drop_pp": 0.0,
            "signals": {
                "s_1step": {"global_cp": {"alpha_0.05": {"auroc": 0.780, "tpr": 0.300, "benign_ood_fpr": 0.040}}},
            },
        },
        "conditions": {
            "class_b_moderate": {
                "plan_sr_pct": 36.0,
                "sr_drop_pp": 4.0,
                "signals": {
                    "s_1step": {"global_cp": {"alpha_0.05": {"auroc": 0.700, "tpr": 0.320, "benign_ood_fpr": 0.120}}},
                },
            }
        },
    }
    res = compare_models_h1_h2(lewm_h1, dino_h1, lewm_h2, dino_h2, alpha=0.05)
    assert len(res["h1_rows"]) == 2
    assert len(res["h2_rows"]) == 1
    assert res["h1_rows"][0]["delta_auroc"] == pytest.approx(0.780 - 0.865)
    assert res["h2_rows"][0]["dinowm_benign_ood_fpr"] == pytest.approx(0.120)


def test_launch_dual_t4_phase6_dinowm_dry_run(tmp_path: Path) -> None:
    """Verify launch_dual_t4.py --worker-script scripts/run_logging_eval.py --model dinowm_noprop --dry-run."""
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
            "configs/experiments/phase6_dinowm.yaml",
            "--seeds",
            "100-149",
            "--output-dir",
            str(tmp_path / "p6_dry"),
            "--env",
            "pusht",
            "--model",
            "dinowm_noprop",
            "--distractor",
            "class_b",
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
    assert plan["shards"][0]["seeds"] == list(range(100, 125))
    assert plan["shards"][1]["seeds"] == list(range(125, 150))
    for shard in plan["shards"]:
        cmd_str = " ".join(shard["cmd"])
        assert "run_logging_eval.py" in cmd_str
        assert "--model dinowm_noprop" in cmd_str
        assert "--distractor class_b" in cmd_str
        assert "--severity moderate" in cmd_str


def test_kaggle_phase6_notebook_valid_nbformat_and_ast() -> None:
    """Validate notebooks/kaggle_phase6_dinowm.ipynb nbformat=4 and Python syntax."""
    nb_path = REPO_ROOT / "notebooks" / "kaggle_phase6_dinowm.ipynb"
    assert nb_path.exists(), "Missing notebooks/kaggle_phase6_dinowm.ipynb"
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

