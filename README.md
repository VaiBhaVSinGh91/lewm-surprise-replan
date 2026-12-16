# Online Latent Surprise in LeWorldModel

**Failure Prediction, Visual Distractor Fragility, and Compute-Matched Replanning**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25289734.svg)](https://doi.org/10.5281/zenodo.25289734)
[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-b31b1b.svg)](paper/main.pdf)
[![HF Dataset](https://img.shields.io/badge/HuggingFace-Telemetry%20Dataset-ffd21e.svg)](https://huggingface.co/datasets/Vaikaen/lewm-surprise-replan-telemetry)
[![Report](https://img.shields.io/badge/Technical%20Report-REPORT.md-0366d6.svg)](REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains the complete 6-phase experimental suite (>5,800 evaluated episodes), split-conformal analysis pipeline, Kaggle T4x2 evaluation notebooks, saved Parquet/JSON telemetry (`results/`), and compiled LaTeX paper (`paper/main.pdf`) studying runtime failure prediction (**H1**), visual distractor robustness and benign-OOD false alarms (**H2**), compute-matched adaptive replanning (**H3**), zero-retraining inference fixes (**Phase 5**), and architectural comparison between end-to-end **LeWM+SIGReg** (`quentinll/lewm-pusht`, `quentinll/lewm-reacher`) and frozen **DINO-WM** (`quentinll/dinowm_noprop-pusht`, **Phase 6**).

![Phase 6 Architectural Comparison: LeWM vs DINO-WM](paper/figures/fig6_lewm_vs_dinowm.png)

---

## Key Findings

1. **Online Latent Surprise Predicts Clean Rollout Failures on Contact-Rich Tasks (H1):**
   On `swm/PushT-v1` ($N=200$, $35.0\%$ SR, $N_{\mathrm{test}}=100$), zero-failure-data split-conformal calibration yields **0.894 AUROC** (raw plan surprise $s_t^{(\mathrm{plan})}$), **0.881 AUROC** (age-normalized $\tilde{s}_t^{(\mathrm{plan})}$), and **0.865 AUROC** (1-step surprise $s_t^{(1)}$), outperforming planner goal cost $J_{t_0}^*$ (**0.818**) and elite action std (**0.736**), while trajectory-level time-varying conformal bands strictly control clean FPR ($\le 0.031$). On smooth `swm/ReacherDMControl-v0` ($N=150$), $s_t^{(1)}$ drops to **0.522 AUROC**, confirming failure detection is specific to unmodeled contact/dynamics surprises.
2. **Moving Distractors Silently Break Scalar Surprise (H2):**
   Under **Class B** transient moving checkerboard patches on `PushT-v1`, planning success barely changes (`32.0% -> 28.0%`), yet $s_t^{(1)}$ AUROC collapses (`0.865 -> 0.567`) and **benign-OOD false-positive rate (FPR) jumps from 0.031 to 0.250 (moderate) and 0.857 (severe)**—and similarly from **0.000 to 1.000** on frozen `dinowm_noprop`. Conversely, **Class A** static hue shifts collapse LeWM SR (`32.0% -> 3.0%`) while frozen DINOv2 remains invariant (`16.0% -> 16.0%`, `0.000` benign FPR), albeit running **$97.5\times$ slower** in aggregate throughput (`0.45` vs. `43.89 eps/min`).
3. **Terminal-Only JEPA Planning Breaks Mid-Horizon Replanning (H3):**
   Because `LeWM.criterion` scores only terminal distance at $\tau_0 + 25$ (25 environment steps ahead), interrupting an active action block shifts the planning horizon forward in a $50$-step episode. Open-loop `Fixed-K=5` leads (`34.0%` clean SR at `1.74` CEM calls; `11.0%` at `1.92` CEM calls under Class C shocks), while Class D visual distractors inflate naive surprise CEM calls by **+20.9%** (`3.01 -> 3.64`) and AdaReP by **+26.7%** (`3.22 -> 4.08`).
4. **Zero-Retraining FIPER AND-Gating Fixes Visual False Alarms (Phase 5):**
   Pairing $s_t^{(1)}$ with planner goal cost (`and_s1_goal_cost`) cuts `class_b_severe` benign-OOD FPR from **0.857 to 0.071** (`-78.6` pp) and restores AUROC (`0.567 -> 0.838`) at 0 GPU cost—achieving **+12.5 pp higher failure recall** than standalone `goal_cost` (`0.556` vs. `0.431`). Online `gated_median_progress` (`N=100`) eliminates Class D visual-distractor replanning inflation (`3.64 -> 2.60` CEM calls/ep, **-1.04**).

---

## Summary Table

| Phase | Regime / Model | Main Result | Link |
| :--- | :--- | :--- | :--- |
| **Phase 1** | PushT (`N=50`) & VoE (`N=10`) | `42.0%` SR (`43.89` eps/min, `1.96x` fp16 speedup), `8.20x` VoE $s_t^{(1)}$ spike | [phase1_summary.json](results/phase1_repro_kaggle/phase1_summary.json) |
| **Phase 2 (H1)** | PushT (`N=200`) / Reacher (`N=150`) | $s_t^{(\mathrm{plan})}$ `0.894`, $s_t^{(1)}$ `0.865` AUROC (`PushT`); `0.522` (`Reacher`) | [table1_h1.md](results/phase2_h1/pusht/h1_analysis/table1_h1.md) |
| **Phase 3 (H2)** | PushT 6 distractors (`N=600`) | Class B Sev: `28%` SR, $s_t^{(1)}$ `0.857` benign FPR vs. $J_{t_0}^*$ `0.036` | [ledger_c.md](results/phase3_h2/pusht/h2_analysis/ledger_c.md) |
| **Phase 4 (H3)** | PushT `100`-seed confirm (`C & D`) | `Fixed-K=5`: `11.0%` (`1.92` CEM); Class D inflates FS `+20.9%`, AdaReP `+26.7%` | [table2_h3.md](results/phase4_h3/pusht_confirm/h3_analysis/table2_h3.md) |
| **Phase 5** | PushT offline & live (`N=100`) | `and_s1_goal_cost` FPR `0.857 -> 0.071` (`0.556` TPR); `gated_median_progress` `-1.04` CEM (Class D) | [phase5_live_fixes.md](results/phase5_fixes/pusht/phase5_live_fixes.md) |
| **Phase 6** | `dinowm_noprop` PushT (`N=300`) | Clean `16.0%` SR (`97.5x` slower), $s_t^{(1)}$ `0.720` AUROC; Class A `0.000` FPR, Class B Sev `1.000` FPR | [table1_phase6_h1_compare.md](results/phase6_dinowm/comparison/table1_phase6_h1_compare.md) |

---

## Repository Structure

```text
lewm-surprise-replan/
├── configs/experiments/          # YAML configs for Phases 1–6
├── notebooks/                    # Kaggle T4x2 notebooks for Phases 1–6
├── paper/                        # LaTeX source, BibTeX, copied PNGs, and compiled main.pdf
├── results/                      # Full Phase 1–6 Parquet telemetry, JSON summaries, CSV/MD tables, PNGs
├── scripts/                      # Evaluation, dual-GPU shard launcher, and CPU analysis CLIs
│   ├── analyze_results.py        # CPU analysis (h1, h2, h3, phase5, phase6 modes)
│   ├── launch_dual_t4.py         # Dual-T4 shard runner + Parquet/meta merger
│   ├── run_logging_eval.py       # Phase 2/3/6 instrumented rollout logger
│   ├── run_phase1_repro.py       # Phase 1 baseline, fp16 parity, BatchNorm, VoE, H=8
│   └── run_trigger_sweep.py      # Phase 4/5 adaptive trigger Pareto & confirmation runner
├── src/                          # Core library modules
│   ├── adapters.py               # LeWM / DINO-WM checkpoint loaders, goal resolvers, scaling fixes
│   ├── calibration.py            # Split-conformal bands, bootstrap CIs, H1–H3 & Phases 5–6 evaluators
│   ├── distractors.py            # Deterministic Class A/B/C/D visual & physical perturbations
│   ├── instrumentation.py        # Instrumented CEM solver & macro-step telemetry collector
│   ├── plotting.py               # Publication figures & Markdown/CSV table formatters
│   ├── signals.py                # 1-step, plan-rollout, cosine, SIGReg shell drift, planner signals
│   └── triggers.py               # Fixed-K, Random, Planner-Cost, Fixed-Surprise, AdaReP, Phase 5 gates
└── tests/                        # 39-test pytest suite covering parity, determinism, and calibration
```

---

## Quickstart & CPU Reproduction

### 1. Environment Setup (Python 3.10+ / Windows or Linux)

```bash
pip install -r requirements.lock
python -m pytest -q
```

### 2. Regenerate All Analysis Tables & Figures Locally (CPU, 0 GPU Hours)

Every metric, table, and figure in `paper/main.pdf` and `REPORT.md` can be deterministically recomputed from the checked-in `results/` Parquet files:

```bash
# Phase 2 (H1): PushT-v1
python scripts/analyze_results.py --mode h1 \
  --parquet results/phase2_h1/pusht/steps.parquet \
  --cal-seeds 0-99 --test-seeds 100-199 --env-label pusht \
  --output-dir outputs/repro/h1_pusht

# Phase 3 (H2): Distractor Robustness & Benign-OOD Audit
python scripts/analyze_results.py --mode h2 \
  --clean-parquet results/phase2_h1/pusht/steps.parquet \
  --cal-seeds 0-99 --clean-test-seeds 100-199 --env-label pusht \
  --phase3-dir results/phase3_h2/pusht \
  --output-dir outputs/repro/h2_pusht

# Phase 4 (H3): 100-Seed Adaptive Replanning Confirmation
python scripts/analyze_results.py --mode h3 \
  --phase4-dir results/phase4_h3/pusht_confirm --env-label pusht \
  --output-dir outputs/repro/h3_confirm

# Phase 5: Zero-Retraining Inference Fixes (Offline + Live)
python scripts/analyze_results.py --mode phase5 \
  --clean-parquet results/phase2_h1/pusht/steps.parquet \
  --cal-seeds 0-99 --clean-test-seeds 100-199 --env-label pusht \
  --phase3-dir results/phase3_h2/pusht \
  --phase4-confirm-dir results/phase4_h3/pusht_confirm \
  --phase5-live-dir results/phase5_fixes/pusht_live \
  --output-dir outputs/repro/phase5

# Phase 6: LeWM vs. Frozen DINO-WM Comparison
python scripts/analyze_results.py --mode phase6 \
  --lewm-h1-json results/phase2_h1/pusht/h1_analysis/h1_summary.json \
  --lewm-h2-json results/phase3_h2/pusht/h2_analysis/h2_summary.json \
  --dinowm-h1-json results/phase6_dinowm/pusht_clean/h1_analysis/h1_summary.json \
  --dinowm-h2-json results/phase6_dinowm/pusht_h2/h2_analysis/h2_summary.json \
  --output-dir outputs/repro/phase6
```

### 3. Running GPU Rollouts

The complete GPU rollout suite was executed on Kaggle T4x2 GPUs via the sharded launcher `scripts/launch_dual_t4.py` and the self-contained notebooks in [`notebooks/`](notebooks/). See [`REPORT.md`](REPORT.md) for full experimental methodology and hardware diagnostics.

---

## Citation

If you use this codebase, diagnostic protocol, or telemetry in your research, please cite:

```bibtex
@misc{singh2026lewmreplan,
  title     = {Online Latent Surprise in LeWorldModel: Failure Prediction, Visual Distractor Fragility, and Compute-Matched Replanning},
  author    = {Singh, Vaibhav},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25289734},
  url       = {[https://doi.org/10.5281/zenodo.25289734](https://doi.org/10.5281/zenodo.25289734)}
}
```