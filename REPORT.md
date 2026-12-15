# Technical Report: Runtime Failure Prediction, Distractor Robustness, and Adaptive Replanning in JEPA World Models

> **Compiled Paper:** [paper/main.pdf](paper/main.pdf) | **Repository Guide:** [README.md](README.md) | **All Raw Telemetry & Tables:** [`results/`](results/)

---

## 1. Executive Summary

This report documents the end-to-end engineering, verification, and 6-phase experimental evaluation of **runtime latent surprise** for failure detection and adaptive Cross-Entropy Method (CEM) replanning in pixel-based Joint-Embedding Predictive Architectures (**LeWorldModel + SIGReg** vs. frozen **DINO-WM**). Across more than **5,800** evaluation episodes on `swm/PushT-v1` and `swm/ReacherDMControl-v0` (Kaggle T4x2 GPU rollouts + zero-failure-data split-conformal calibration), we establish three core results:

1. **H1 — Clean Failure Prediction:** On contact-rich `PushT-v1`, online latent surprise achieves **0.894 AUROC** ($s_t^{(\mathrm{plan})}$), **0.881 AUROC** ($\tilde{s}_t^{(\mathrm{plan})}$), and **0.865 AUROC** ($s_t^{(1)}$), outperforming planner goal cost $J_{t_0}^*$ (**0.818**) and elite action std (**0.736**). Trajectory-level time-varying conformal bands strictly control clean FPR ($\le 0.031$ on Push-T; $0.000$ on Reacher). On smooth `ReacherDMControl-v0`, $s_t^{(1)}$ drops to **0.522 AUROC**, confirming specificity to unmodeled contact/dynamics surprises.
2. **H2 — Distractor Robustness & Benign-OOD False Alarms:** Moving checkerboard patches (**Class B**) leave planning success nearly unchanged (`32.0% -> 28.0%` on LeWM; `16.0% -> 16.0%` on `dinowm_noprop`), yet collapse $s_t^{(1)}$ AUROC and inflate **benign-OOD FPR** to **0.250–0.857** (LeWM) and **0.875–1.000** (`dinowm_noprop`). Static hue shifts (**Class A**) instead collapse LeWM SR (`32.0% -> 3.0%`) while frozen DINOv2 remains completely invariant (`16.0% -> 16.0%`, `0.000` benign FPR), albeit running **$97.5\times$ slower** in aggregate throughput (`0.45` vs. `43.89 eps/min`).
3. **H3 & Phase 5 — Terminal-Only Cost Bottleneck & Zero-Retraining Fixes:** Because `LeWM.criterion` scores only the terminal latent $\tau_0 + 25$, mid-horizon replanning shifts arrival past the 50-step budget, allowing open-loop `Fixed-K=5` to beat dense replanning even under Class C physical shocks. Meanwhile, Class D visual distractors inflate naive surprise CEM calls by **+20.9%** (`3.01 -> 3.64`) and AdaReP by **+26.7%** (`3.22 -> 4.08`). Pairing surprise with planner goal cost via **FIPER AND-gating** (`and_s1_goal_cost`) cuts `class_b_severe` benign-OOD FPR from **0.857 to 0.071** offline (with **+12.5 pp** higher failure recall than standalone `goal_cost`), and online `gated_median_progress` removes Class D CEM inflation completely (`3.64 -> 2.60`, **-1.04** calls/ep).

---

## 2. Phase 1: Reproduction, Online Audits, and Sanity Checks

**Data:** [`results/phase1_repro_kaggle/`](results/phase1_repro_kaggle/phase1_summary.json)

Before testing hypotheses, running pretrained Hugging Face checkpoints (`quentinll/lewm-pusht`, `quentinll/lewm-reacher`) without multi-GB offline replay HDF5 files uncovered three critical engineering issues fixed in [`src/adapters.py`](src/adapters.py):
- **Action-scaler mismatch:** `eval.py` fits a `StandardScaler` on expert actions (`std ~ [0.208, 0.206]`); omitting it caused `0.0%` SR.
- **Online Push-T goal rendering:** `PushT._set_goal_state` fails to update the rendered green target block unless synced via the `online_pusht_near_block` near-block rollout adapter.
- **Reacher goal distance (`goal_offset_steps`):** At `25` steps (`~1.70 rad` distance vs. `0.05 rad` success threshold), SR was `4.0%`; tightening `goal_offset_steps=10` in Phase 2 recovered `36.7%` SR.

| Metric / Check | Observed Value |
| :--- | :--- |
| PushT Baseline (`N=50`, `H=5, K=5, B=5`) | **42.0% SR** (`21/50`), `1.70` CEM calls/ep, `43.89 eps/min`, `214.7 MB` VRAM |
| `fp16` vs `fp32` Parity (`N=4`, PushT) | **1.96x** throughput speedup (`47.90` vs `24.46 eps/min`), mean `|ds_1step| = 0.570`, `|dr_t| = 0.089` |
| `BatchNorm` Eval / Batch Invariance | `any_bn_training = False` (2 BN layers), `B=1` vs `B=4` max diff `9.77e-4` |
| VoE Mid-Episode Teleport (`tau=10, N=10`) | `s_1step` **8.20x** spike (`3.63 -> 18.26`, `100%` episodes spiked) |
| Horizon `H=8` (`N=4`, PushT) | `25.0% SR` (`1/4`), `1.75` CEM calls/ep, `1,492.3 ms`/CEM vs `1,031.0 ms` (`H=5`) |

---

## 3. Phase 2 (H1): Online Failure Prediction on Clean Episodes

**Data & Figures:** [`results/phase2_h1/`](results/phase2_h1/) | [PushT Figure](paper/figures/fig1_pusht.png) | [Reacher Figure](paper/figures/fig1_reacher.png)

Split-conformal calibration uses clean successes strictly ($\mathcal{D}_{\mathrm{cal}}^+$, 50/50 seed split; `N_cal=100, N_cal+=38, N_test=100` on PushT at `35.0%` SR; `N_cal=75, N_cal+=27, N_test=75` on Reacher at `36.7%` SR) at significance $\alpha = 0.05$. Trajectory-level time-varying conformal bands deduplicate step-dense signals to one value per `(episode, macro_step)`, pool late bins with $N_{\mathrm{cal},b}^+ < 25$ into a single tail bin, and calibrate over leave-one-episode-out standardized trajectory maxima so episode-level FPR targets $\alpha$.

| Environment ($N_{\mathrm{test}}$) | Signal | AUROC (95% CI) | AUPRC | Early $\le 2$ | G-TPR / G-FPR | TV-TPR / TV-FPR | DT ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PushT-v1` (100) | $s_t^{(\mathrm{plan})}$ raw | **0.894** [0.822, 0.954] | **0.948** | 0.773 | 0.471 / 0.062 | 0.279 / 0.000 | 0.364 |
| `PushT-v1` (100) | $\tilde{s}_t^{(\mathrm{plan})}$ | 0.881 [0.800, 0.945] | 0.938 | 0.748 | 0.441 / 0.062 | 0.235 / 0.000 | 0.374 |
| `PushT-v1` (100) | $s_t^{(1)}$ (primary) | 0.865 [0.769, 0.941] | 0.905 | 0.741 | 0.044 / 0.031 | 0.029 / 0.000 | 0.340 |
| `PushT-v1` (100) | $s_t^{(\cos)}$ | 0.847 [0.746, 0.927] | 0.888 | 0.722 | 0.074 / 0.031 | 0.029 / 0.000 | 0.429 |
| `PushT-v1` (100) | $J_{t_0}^*$ (goal cost) | 0.818 [0.733, 0.896] | 0.916 | **0.788** | 0.471 / 0.062 | **0.485 / 0.031** | **0.080** |
| `PushT-v1` (100) | $\sigma_{t_0}^{\mathrm{elite}}$ | 0.736 [0.632, 0.826] | 0.874 | 0.600 | 0.368 / 0.031 | 0.206 / 0.031 | 0.224 |
| `PushT-v1` (100) | $r_t$ (SIGReg drift) | 0.566 [0.443, 0.687] | 0.754 | 0.522 | 0.206 / 0.094 | 0.132 / 0.094 | 0.210 |
| `ReacherDMControl-v0` (75) | $s_t^{(1)}$ | 0.522 [0.369, 0.669] | 0.732 | 0.454 | 0.064 / 0.000 | 0.043 / 0.000 | 0.578 |
| `ReacherDMControl-v0` (75) | $s_t^{(\mathrm{plan})}$ raw | 0.654 [0.499, 0.783] | 0.786 | 0.426 | 0.085 / 0.036 | 0.000 / 0.000 | 0.689 |

- At $\alpha = 0.05$, a single noisy clean success pushed Push-T's $s_t^{(1)}$ threshold to `10.78` (`G-TPR = 0.044`, `TV-TPR = 0.029` at `0.000` TV-FPR), whereas relaxing to global $\alpha = 0.10$ recovers `0.691` TPR / `0.062` FPR (precision `0.959`), and $s_t^{(\mathrm{plan})}$ reaches `0.471` G-TPR (`0.062` FPR) and `0.279` TV-TPR (`0.000` FPR).
- Because $J_{t_0}^*$ is evaluated at environment step $\tau = 0$ prior to action execution whereas $s_t^{(1)}$ first fires at $\tau = 5$, $J_{t_0}^*$ achieves the earliest detection time (`DT = 0.080`) by flagging hard initial configurations while surprise catches mid-rollout contact slips.

---

## 4. Phase 3 (H2): Distractor Robustness & Benign-OOD Audit

**Data & Figures:** [`results/phase3_h2/`](results/phase3_h2/) | [Severity Sweep Figure](paper/figures/fig2_h2_pusht.png) | [Latent Geometry Figure](paper/figures/fig3_geom_pusht.png)

Frozen clean thresholds were audited across `600` distracted Push-T episodes and `225` Reacher episodes (`seeds 100-199` / `75-149`):
- **Push-T Class A (Static hue shift `10/20/30 deg`):** Planning SR collapses (`32.0% -> 24.0% -> 5.0% -> 3.0%`). Latent shell norm holds (`r_t: 1.12 -> 0.85`), meaning color shifts do not eject latents from SIGReg's isotropic Gaussian shell, yet break downstream goal alignment.
- **Push-T Class B (Moving checkerboard patch `0.10/0.18/0.28` during env steps `tau in [10, 25)`, macro-steps `{2, 3, 4}`):** Planning SR stays resilient (`32.0% -> 28.0%`), yet patch prediction error knocks latents off the SIGReg shell during `[10, 25)` (`r_t: 1.07 -> 2.86`, `s_1step: 3.0 -> 10.74`). Consequently:
  - $s_t^{(1)}$ AUROC drops `0.865 -> 0.614` (`class_b_moderate`) `-> 0.567` (`class_b_severe`), and **benign-OOD FPR climbs `0.031 -> 0.250 -> 0.857`**.
  - Even cosine surprise $s_t^{(\cos)}$ reaches `0.893` benign-OOD FPR (`0.460` AUROC).
  - Planner goal cost $J_{t_0}^*$ preserves **0.845 AUROC** and **0.036 benign-OOD FPR** across all Class B severities.
- **Reacher (`N=75` per condition):** Clean `37.3%` SR drops under Class A (`24.0%` mod, `16.0%` sev) with `0.000–0.056` $s_t^{(1)}$ benign FPR; Class B moderate maintains `33.3%` SR with `0.040` benign FPR.

---

## 5. Phase 4 (H3): Compute-Matched Adaptive Replanning

**Data & Figures:** [`results/phase4_h3/`](results/phase4_h3/) | [Pareto Sweep Figure](paper/figures/fig4_sweep_pusht.png) | [100-Seed Confirm Figure](paper/figures/fig4_confirm_pusht.png)

Evaluating masked sub-batch CEM triggers (`seeds 100-149` 4-point sweep; `seeds 100-199` 100-seed confirmation) on `PushT-v1`:
- **Clean (`N=50`):** `Fixed-K=5` reaches **34.0% SR** at `1.74` CEM calls/ep, while denser open-loop replanning degrades monotonically (`K=4`: `10.0%`, `K=3`: `8.0%`, `K=2`: `4.0%`).
- **Class C (Physical impulse `tau=10`) & Class D (`Class C + class_b_moderate`, `N=100`):**
  - Open-loop `Fixed-K=5` achieves **11.0% SR** at **1.92** CEM calls in both regimes.
  - Across the 50-seed sweeps, all adaptive strategies exceed the Fixed-$K$ span-normalized AUCSC (`8.3–11.6` vs. `6.0` on Class C; `6.2–11.4` vs. `5.4` on Class D), and at matched high-compute budgets ($N_{\mathrm{CEM}} > 2$, `N=100`), `planner_cost_0.21` beats the Fixed-$K$ frontier by **+4.0 pp** (Class C: `10.0%` @ `3.78`, `ΔSR vs K=5 = -1.0 [-5.0, +2.0] pp`) and **+5.0 pp** (Class D: `9.0%` @ `3.66`, `ΔSR vs Random = +5.0 [0.0, +10.0] pp`).
  - Adding the visual distractor in Class D inflates naive `fixed_surprise_7.0` CEM calls by **+20.9%** (`3.01 -> 3.64`) and `adarep_11.0` by **+26.7%** (`3.22 -> 4.08`, dropping SR `6.0% -> 4.0%`, `ΔSR vs K=5 = -7.0 [-13.0, -1.0] pp`), because AdaReP's EMA mismatch $\bar{d}_t$ shrinks its threshold $\epsilon_t$ throughout $\tau \in [10, 25)$. Meanwhile `planner_cost_0.21` shows zero visual inflation (`3.78 -> 3.66`).
- **Root Cause (`LeWM.criterion`):** LeWM optimizes strictly terminal latent distance $d_{\mathrm{lat}}(\hat{z}_{t_0+5}^{(t_0)}, z_g)^2$ (`25` env steps ahead). Replanning mid-episode repeatedly shifts the arrival horizon toward `tau=35..40` near the `50`-step ceiling (`0/8` on seeds `200-207` at `K=1` regardless of `warm_start`).

---

## 6. Phase 5: Zero-Retraining Inference Fixes

**Data & Figure:** [`results/phase5_fixes/`](results/phase5_fixes/) | [Phase 5 Figure](paper/figures/fig5_fixes_pusht.png)

1. **Offline H2 Gating (0 GPU Hours):**
   - `and_s1_goal_cost`: slashes `class_b_severe` benign-OOD FPR **0.857 -> 0.071 (-78.6 pp)** and improves AUROC **0.567 -> 0.838** (precision `0.952`, TWA `0.566`); reduces `class_b_moderate` FPR **0.250 -> 0.071** (AUROC `0.841`); restores `class_a_severe` AUROC **0.553 -> 0.931** (`0.000` FPR).
   - **Tradeoff vs. standalone `goal_cost`:** Standalone `goal_cost` already achieves `0.845` AUROC and `0.036` benign-OOD FPR (`0.431` TPR) under moderate/severe Class B; `and_s1_goal_cost` matches this distractor stability while achieving **+12.5 pp higher failure recall** (`0.556` vs. `0.431`) and higher TWA on severe Class B (`0.566` vs. `0.560`), and lifting clean $s_t^{(1)}$ global recall nearly $10\times$ (`0.044 -> 0.412`).
   - **Why temporal median subtraction fails offline:** `s_med_sub_w3/w5` leave `class_b_severe` benign-OOD FPR at `0.857–0.893` (`0.347–0.353` AUROC) because the single-step onset spike at $\tau = 10$ still dominates episode-max scoring.
2. **Online Phase 4 Live Gating (`N=100`, `seeds 100-199`):**
   - `gated_median_progress` achieves **7.0% SR** @ `2.67` CEM calls in Class C (**-0.34** CEM/ep vs. `fixed_surprise_7.0`) and **5.0% SR** @ `2.60` CEM calls in Class D (**-1.04** CEM/ep vs. `3.64` for `fixed_surprise_7.0` and `-1.48` vs. `4.08` for `adarep_11.0`).
   - `gated_reeval` (calibrated threshold `80.0` vs. Class D median shock `78.12`) misses roughly half of genuine shocks (`3.0%` SR @ `3.01` CEM calls in Class D).

---

## 7. Phase 6: End-to-End LeWM+SIGReg vs. Frozen DINO-WM (`dinowm_noprop`)

**Data & Figure:** [`results/phase6_dinowm/`](results/phase6_dinowm/) | [Phase 6 Comparison Figure](paper/figures/fig6_lewm_vs_dinowm.png)

Evaluated `quentinll/dinowm_noprop-pusht` (`41.7M` params, $196 \times 384$ frozen DINOv2-small patch tokens at its native `196x196` resolution with the same expert action scaler as LeWM) over `300` Push-T episodes (`100` clean + `200` across Class A/B mod & sev; `0.45 eps/min`, `4,073.5 MB` VRAM — **$97.5\times$ slower** in aggregate throughput than LeWM's `43.89 eps/min`):
- **Clean H1:** `16.0%` SR (`N_cal+=8, N_test=50`; clamping the finite-sample conformal index at $N_{\mathrm{cal}}^+ = 8$ gives coverage $8/9$, i.e., $\alpha_{\mathrm{eff}} \approx 0.111$). $s_t^{(1)}$ drops to **0.720 AUROC** (`-0.145` vs. LeWM's `0.865`, `0.310` TV-TPR at `0.000` TV-FPR), underperforming its own `goal_cost` (**0.851 AUROC**), because MSE over all 196 background+foreground patches dilutes contact-failure surprise.
- **H2 Static vs. Moving Distractors:** Frozen DINOv2 completely resists Class A hue shifts (`16.0% -> 18.0% -> 16.0%` SR, `0.000` benign FPR), yet under Class B moving patches planning SR remains `16.0%` while $s_t^{(1)}$ benign-OOD FPR still spikes to **0.875 (moderate)** and **1.000 (severe)** while `goal_cost` stays at `0.000` benign FPR (`0.929` AUROC).

---

## 8. Verification & Test Status

- **Unit & Parity Test Suite:** `python -m pytest -q` passed **39 / 39** tests locally.
- **CPU Table & Figure Regeneration:** Verified via `scripts/analyze_results.py` across `--mode h1`, `h2`, `h3`, `phase5`, and `phase6` directly from `results/`.
- **LaTeX Paper Compilation:** Compiled `paper/main.tex` via Tectonic into `paper/main.pdf` with zero errors and zero undefined citations.