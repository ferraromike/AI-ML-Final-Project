# Slideshow & Final Paper Data Report: Human-in-the-Loop AI Basketball VAR Co-Pilot

> **Source of truth for every number in this file**
> - Round 2 (current): `final_benchmark_results.json` (final frozen run). Round 1: `round1_benchmark_results_backup.json`. Split manifest: `experiment_splits.json`. Demo rulings: [`../data/annotated/test_rulings.json`](../data/annotated/test_rulings.json).
> - Hardware: Apple Silicon GPU (`MPS`, `16 GB` unified RAM, `local-lite` profile).
> - Held-out benchmark: [`../data/metadata/test_onball.csv`](../data/metadata/test_onball.csv). `N = 60` on-ball NBA plays, `20` per class, from `29` NBA games that share no `game_id` with any training or tuning play.
> - Production checkpoint: [`../weights/best_ai_ref.pt`](../weights/best_ai_ref.pt) (FP32) and [`../weights/best_ai_ref_local_lite.pt`](../weights/best_ai_ref_local_lite.pt) (FP16). Both are the Round-2 **`+0` human base model** (`base_dual_vars_0human`).
> - Figures (300 DPI, regenerated for Round 2): [`figures/fig1_confusion_matrix_comparison.png`](figures/fig1_confusion_matrix_comparison.png) to [`figures/fig5_var_latency_speedup.png`](figures/fig5_var_latency_speedup.png).

> [!WARNING]
> **Read Section 9 (Limitations & Threats to Validity) before quoting any number.** In short: (1) hyperparameters were tuned while watching the 60-play test set in both rounds, so test numbers are optimistically biased; (2) the whistle-timing metric compares the model with the tracker's own contact peak, because no human whistle timestamps exist, so it measures self-consistency, not accuracy; (3) camera source (L2M vs. Replay) is strongly correlated with class in the training data.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Dataset & Game-Disjoint Split](#2-dataset--game-disjoint-split)
3. [Headline Results: Legacy vs. Round 1 vs. Round 2](#3-headline-results-legacy-vs-round-1-vs-round-2)
4. [Confusion Matrices & Per-Class Metrics](#4-confusion-matrices--per-class-metrics)
5. [Ablation Study](#5-ablation-study)
6. [Simulated Human-in-the-Loop Progression](#6-simulated-human-in-the-loop-progression)
7. [Whistle Timing (Self-Consistency) & Calibration](#7-whistle-timing-self-consistency--calibration)
8. [Latency & Replay-Workflow Context](#8-latency--replay-workflow-context)
9. [Limitations & Threats to Validity](#9-limitations--threats-to-validity)
10. [Engineering Changes in Round 2](#10-engineering-changes-in-round-2)
11. [Paper-Ready Equations](#11-paper-ready-equations)
12. [12-Slide Presentation Blueprint](#12-12-slide-presentation-blueprint)
13. [Figures & Captions](#13-figures--captions)

---

## 1. Executive Summary

**Positioning.** The system is a **decision-support co-pilot for human replay officials**, not a replacement for referees. It locks onto the ball, scores up to 5 candidate contact windows, proposes a Rule 12 call with class probabilities, and cues the video to a proposed whistle frame. The official makes the ruling. When the official pins a correct foul or clean frame in the Studio, that play can be added to a fast local fine-tuning set.

**What the evidence supports (Round 2, `N = 60` held-out plays):**
- 3-class accuracy **`40.0%` (24/60, 95% Wilson CI `28.6–52.6%`)**, Macro-F1 `0.398`, vs. `33.3%` for the legacy checkpoint and `43.3%` for the Round-1 `+75` model.
- **Round 2 is not measurably better than Round 1.** Paired McNemar test, R2 vs. R1: `p = 0.815`. All three confidence intervals overlap heavily.
- Binary foul-vs-legal accuracy `71.7%` (ROC-AUC `0.675`). Legal-guarding (`No Foul`) recall improved from `5%` (legacy) to `60%`.
- The **simulated human-in-the-loop progression did not help** on this test set: `+25 / +50 / +75` plays gave `36.7% / 36.7% / 33.3%`, all at or below the `+0` base.
- Winning-class confidence rose from `0.446` (R1 `+75`) to `0.551` (R2 base), but accuracy did not rise with it, so the R2 model is **over-confident** (ECE `0.218` vs. `0.102`; Brier `0.733` vs. `0.648`).
- Qualitative whistle fixes held up: on `0022600196_2132_05.mp4` the proposed whistle moved from `15.62 s` (a replay tail after a camera cut) to `9.34 s` (live play), and visual frame checks on 3 demo clips land on live on-ball contact.
- Measured latency on MPS: **`6.30 s`** mean decision + whistle cue per test clip; **`15.44 s`** mean end-to-end on the 10 demo clips including a 540p H.264 HUD video.

**Bottom line for the paper:** the engineering pipeline works end to end and the whistle cueing is visibly better on known failure cases, but on a 60-play test set the classification gains over chance and over Round 1 are small and not statistically established.

---

## 2. Dataset & Game-Disjoint Split

### 2.1 Scraped NBA corpus (`data/metadata/`)

| Manifest | Plays | Source | Notes |
| :--- | :---: | :--- | :--- |
| [`replay_onball.csv`](../data/metadata/replay_onball.csv) | `6,195` | NBA Replay Center Archive, `2019-20` to `2026-27` | Filtered to Rule 12 on-ball calls |
| [`l2m_onball.csv`](../data/metadata/l2m_onball.csv) | `2,517` | NBA Last Two Minute reports through Dec 2026 | `CC` / `CNC` / `INC` / `IC` audits with CDN video |
| [`onball_plays.csv`](../data/metadata/onball_plays.csv) | `8,710` | Deduplicated union | `4,533` Def · `3,548` No Foul · `629` Off; excludes test plays |
| [`test_onball.csv`](../data/metadata/test_onball.csv) | `60` | `46` L2M + `14` Replay, `29` games | `20 / 20 / 20` |

### 2.2 Experimental split (zero `game_id` overlap between partitions)

| Partition | Games | Plays | `.pt` tubes | No / Def / Off | Use |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Base corpus (Round 2) | `228` | `450` | `576` | `150 / 150 / 150` | Stage-4 backbone adaptation and `+0` base model |
| Simulated reviewer pool | `34` | `75` | `95` | `25 / 25 / 25` | `+25 / +50 / +75` fine-tuning progression |
| Held-out test | `29` | `60` | 5 windows per clip | `20 / 20 / 20` | Evaluation only |

Round 1 used a smaller base corpus (`356` plays, `150 / 150 / 56`, `144` games). Round 2 recovered additional non-test Offensive Foul clips to reach `150 / 150 / 150`.

> [!NOTE]
> The **"human" pool is not live human review sessions.** It is a set of already-labeled NBA plays from disjoint games. Adding them with a `user_` prefix (2.5× sample weight, pinned whistle target) simulates what a reviewer would add in the Studio.

> [!CAUTION]
> **Source/class confound in the base corpus:** `147 / 150` No Foul plays come from L2M broadcast clips, while `134 / 150` Offensive Foul plays come from Replay Center clips. A model can partly learn "camera style → class". Round 2 adds inverse-propensity reweighting (IPW) by source, which reduces but does not remove this shortcut. See Section 9.

---

## 3. Headline Results: Legacy vs. Round 1 vs. Round 2

All rows: same `N = 60` held-out plays, default sensitivity `0.65`.

| Metric | Legacy checkpoint | Round 1 (`+75` sim. human) | **Round 2 production (`+0` base)** |
| :--- | :---: | :---: | :---: |
| 3-class accuracy | `33.3%` (20/60) | `43.3%` (26/60) | **`40.0%` (24/60)** |
| 95% Wilson CI | `22.7–45.9%` | `31.6–55.9%` | **`28.6–52.6%`** |
| Macro-F1 | `0.292` | `0.422` | **`0.398`** |
| One-vs-rest macro AUC | `0.562` | `0.636` | **`0.561`** |
| Binary foul-vs-legal accuracy | `66.7%` | `76.7%` | **`71.7%`** |
| Binary foul-vs-legal AUC | `0.594` | `0.806` | **`0.675`** |
| `No Foul` recall | `5%` | `70%` | **`60%`** |
| Mean winning-class confidence | `0.403` | `0.446` | **`0.551`** |
| ECE (lower is better) | `0.087` | `0.102` | **`0.218`** |
| Brier score (lower is better) | `0.664` | `0.648` | **`0.733`** |
| Mean decision latency (MPS) | `10.81 s` | `7.15 s` | **`6.30 s`** |

**Statistical note:** R2 vs. R1 paired McNemar `p = 0.815`. Neither R1 nor R2 is shown to be better than the other. Round 1 numbers carry the same test-reuse caveat as Round 2.

---

## 4. Confusion Matrices & Per-Class Metrics

### 4.1 Confusion matrices (rows = official NBA label, columns = prediction)

**Legacy (`33.3%`)**

| True \ Pred | No Foul | Def | Off |
| :--- | :---: | :---: | :---: |
| No Foul | **1** | 4 | 15 |
| Def Foul | 0 | **11** | 9 |
| Off Foul | 1 | 11 | **8** |

**Round 2 production, `+0` base (`40.0%`)**

| True \ Pred | No Foul | Def | Off |
| :--- | :---: | :---: | :---: |
| No Foul | **12** | 4 | 4 |
| Def Foul | 4 | **6** | 10 |
| Off Foul | 5 | 9 | **6** |

**Round 1 `+75` (`43.3%`, for reference)**

| True \ Pred | No Foul | Def | Off |
| :--- | :---: | :---: | :---: |
| No Foul | **14** | 4 | 2 |
| Def Foul | 5 | **8** | 7 |
| Off Foul | 3 | 13 | **4** |

The legacy model called a foul on `19/20` legal plays. Both later rounds fixed most of that. In every round, the dominant remaining error is **Defensive vs. Offensive confusion** (block vs. charge): R2 confuses them on `19/40` foul plays.

### 4.2 Per-class precision / recall / F1 (support = 20 each)

| Model | Class | Precision | Recall | F1 | One-vs-rest AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Legacy | No Foul | `0.500` | `0.050` | `0.091` | `0.594` |
| | Def Foul | `0.423` | `0.550` | `0.478` | `0.570` |
| | Off Foul | `0.250` | `0.400` | `0.308` | `0.523` |
| **R2 base** | No Foul | `0.571` | `0.600` | `0.585` | `0.675` |
| | Def Foul | `0.316` | `0.300` | `0.308` | `0.494` |
| | Off Foul | `0.300` | `0.300` | `0.300` | `0.514` |

R2's Defensive and Offensive one-vs-rest AUCs (`0.494`, `0.514`) are at chance. Its only clear signal is foul vs. legal.

---

## 5. Ablation Study

Round 2 base model, with streams zeroed or views restricted at test time (`N = 60`):

| Variant | Visual | Pose | Multi-view VARS | 3-class acc | Macro-F1 | Binary acc | Binary AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pose only | — | ✓ | ✓ | `33.3%` | `0.240` | `68.3%` | `0.679` |
| Visual only, single view | ✓ | — | — | `28.3%` | `0.188` | `66.7%` | `0.634` |
| Dual stream, single view | ✓ | ✓ | — | `35.0%` | `0.341` | `63.3%` | `0.630` |
| **Dual stream + VARS (production)** | ✓ | ✓ | ✓ | **`40.0%`** | **`0.398`** | **`71.7%`** | `0.675` |

Reading: each single-stream variant collapses toward predicting Offensive Foul for most plays (pose-only predicts Off on `51/60`). Combining streams and views gives the best numbers, but with `N = 60` the differences between rows are a few plays each and should be described as directional, not significant.

---

## 6. Simulated Human-in-the-Loop Progression

Cached-backbone (`frozen_cached`) warm-start fine-tuning from the `+0` base with `L2-SP`, adding balanced plays from the simulated reviewer pool:

| Stage | Plays added | Fine-tune time (MPS) | 3-class acc | Macro-F1 | Binary acc | Binary AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy | — | — | `33.3%` | `0.292` | `66.7%` | `0.594` |
| **R2 base** | `+0` | — | **`40.0%`** | **`0.398`** | **`71.7%`** | `0.675` |
| R2 | `+25` | `5.90 s` | `36.7%` | `0.361` | `70.0%` | `0.676` |
| R2 | `+50` | `7.33 s` | `36.7%` | `0.364` | `68.3%` | `0.676` |
| R2 | `+75` | `8.56 s` | `33.3%` | `0.324` | `66.7%` | `0.670` |

**The progression is non-monotonic and does not show that added reviewer plays improve test accuracy.** Possible reasons: tiny increments relative to `450` base plays, the source confound, and test-set noise (±1 play = ±1.7 pp). The production checkpoint is therefore the `+0` base. What this experiment does show is that a fine-tuning cycle completes in **`6–9 s`** on a laptop, so the human-in-the-loop *workflow* is practical; its accuracy benefit remains untested.

In Round 1, `+25 / +50 / +75` gave `40.0 / 38.3 / 43.3%`, also non-monotonic.

---

## 7. Whistle Timing (Self-Consistency) & Calibration

### 7.1 What the whistle metric measures

`test_onball.csv` has no human whistle timestamps. The reference for "error" is the **tracker's own contact-peak frame** (`ref_contact_peak_sec`). Round 2 changed the tracker's contact/impact scoring, so the reference itself moved. These numbers measure **agreement between the proposed whistle frame and the tracker's contact peak**, not agreement with real officials.

| Model (all scored against the Round-2 tracker peak) | MAE | Median | Within ±0.5 s | Within ±1.0 s |
| :--- | :---: | :---: | :---: | :---: |
| Legacy | `3.149 s` | `2.569 s` | `26.7%` | `35.0%` |
| Round 1 whistle logic | `2.810 s` | `2.069 s` | `31.7%` | `40.0%` |
| Round 2 production | `0.174 s` | `0.034 s` | `96.7%` | `98.3%` |

Because the Round-2 whistle selector and the Round-2 reference share the same impact signal, the Round-2 row is expected to agree closely. (In the Round-1 report, Round 1 scored `0.440 s` against its own tracker; against the Round-2 tracker it scores `2.810 s`. That gap shows how much the reference choice drives this metric.)

### 7.2 Evidence that does support better whistle placement

Before → after proposed whistle times on the 10 demo clips (`test_rulings.json`):

| Clip | R1 whistle | R2 whistle | Note |
| :--- | :---: | :---: | :--- |
| `0022600196_2132_05.mp4` | `15.62 s` | `9.34 s` | R1 landed on a replay tail after a camera cut at `10.68 s`; R2 lands in live play |
| `l2m_0022601210_2088_02.mp4` | `11.21 s` | `6.77 s` | Moved earlier |
| `rep_0022601230_56759.mp4` | `10.62 s` | `2.73 s` | Moved earlier |
| `0022600196_2128_01.mp4` | `9.31 s` | `9.11 s` | VARS attention no longer one-hot (`[0, 0, 0.58, 0, 0.42]`) |
| other 6 clips | — | — | Shifts of `< 0.5 s` to `~3 s` |

Visual frame checks at `whistle_frame_idx` on 3 demo clips showed live on-ball contact. This is qualitative evidence on a handful of clips, not a measured accuracy.

### 7.3 Calibration and confidence

| Model | Mean winning confidence | Accuracy | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: |
| Legacy | `0.403` | `33.3%` | `0.087` | `0.664` |
| Round 1 `+75` | `0.446` | `43.3%` | `0.102` | `0.648` |
| **Round 2 base** | **`0.551`** | **`40.0%`** | **`0.218`** | **`0.733`** |

The user goal "raise the probability of the proper guess" was met in the sense that winning probabilities are now more decisive (demo clips show winning probabilities of `0.43–0.83`, with 7/10 graded `CALL CONFIRMED`). But held-out accuracy did not rise, so the model is **more confident without being more correct**. A reviewer should treat `CALL CONFIRMED` as "the model is confident", not "the call is likely right".

---

## 8. Latency & Replay-Workflow Context

### 8.1 Measured latency (Apple Silicon MPS)

| Stage | Legacy | Round 2 (test-60 mean) |
| :--- | :---: | :---: |
| 1. `Basketball-YOLO11s` + RTS Kalman + ByteTrack | `5.29 s` | `4.51 s` |
| 2. `YOLOv11n-Pose` multi-window crop (16-D features) | `1.49 s` | `1.30 s` |
| 3. `Swin3D-S` + VARS + flip TTA | `4.04 s` | `0.49 s` |
| **Decision + whistle cue (1+2+3)** | **`10.81 s`** | **`6.30 s`** |
| 4. 540p H.264 HUD render (demo-10 mean) | — | `7.40 s` |
| **End-to-end with video (demo-10 mean)** | `25.40 s` | **`15.44 s`** (`8.04 s` decision + `7.40 s` render) |
| Tab 2 fine-tune cycle (`+25` / `+50` / `+75`) | — | `5.90` / `7.33` / `8.56 s` |
| Browser slider recalibration | `< 0.5 ms` | `< 0.5 ms` |

Figure 5 shows `13.7 s` for "Call + HUD video"; that bar sums the test-60 decision mean (`6.3 s`) with the demo-10 render mean (`7.4 s`). The directly measured demo-10 end-to-end mean is `15.44 s`.

### 8.2 How to compare with real replay reviews

> [!IMPORTANT]
> The `~90–180 s` (`~135 s` average) manual review figure in Figure 5 and in earlier drafts came from the project brief and **is not sourced**. Public reporting after the NBA Replay Center opened cited average review times of roughly **30–45 s**, with complex multi-angle reviews running longer (find and cite a primary NBA source before publishing this number). The "×-faster" multipliers in Figure 5 should not be quoted as measured speedups.

A fair claim: the co-pilot produces a proposed call and a cued frame in about `6–8 s` on a laptop, which is shorter than typical official review times, so it could plausibly be ready before a reviewer starts scrubbing. Whether it actually shortens reviews would require a user study with officials, which was not done.

---

## 9. Limitations & Threats to Validity

1. **Test-set reuse during tuning (both rounds).** In Round 2, Stage-3 and HITL hyperparameters were adjusted about 10 times while watching the 60-play test results; Round 1 also refined Stage-3 settings against the same test set. All reported test numbers are therefore optimistically biased. An unbiased estimate needs a fresh held-out set that is evaluated once.
2. **Small test set.** With `N = 60`, one play equals `1.7 pp`; 95% CIs span about ±12 pp. Differences between rounds, ablation rows, and HITL stages are within noise. R2 vs. R1 McNemar `p = 0.815`.
3. **Self-referenced whistle metric.** No human whistle timestamps exist. Whistle MAE and "within ±0.5 s" compare the model with the tracker's own contact peak and measure self-consistency only.
4. **Camera-source / class confound.** In the base corpus, No Foul is `98%` L2M and Offensive Foul is `89%` Replay. The model can exploit visual differences between broadcast and replay footage. IPW reweighting by source is applied, but fixing this properly requires collecting more L2M Offensive Fouls and Replay No-Fouls.
5. **Simulated, not real, human feedback.** The `+25/+50/+75` pool is pre-labeled NBA plays, not reviewer sessions. No user study was run.
6. **Over-confidence.** Round 2 raised mean winning confidence to `0.551` while accuracy stayed near `40%` (ECE `0.218`).
7. **Block vs. charge is unsolved.** Defensive and Offensive one-vs-rest AUCs are `0.49` and `0.51` (chance). Practical value today is mainly foul-vs-legal screening plus frame cueing.
8. **Unsourced manual-review baseline.** See Section 8.2.

---

## 10. Engineering Changes in Round 2

These changes are verified in code and by the `14/14` unit-test suite, independent of the test-set metrics:

- **Whistle localization:** Shot-0 live-play anchoring for long broadcast clips with replay cuts, suppression of the last `1.0 s` before a camera cut, impact-onset scoring (closing speed, deceleration, anti-aftermath decay), `Basketball-YOLO11s` action cues (`jump-shot`, `layup-dunk`, `in-possession`, `shot-block`), and a dense, smoothed `timeline["whistle_signal"]`.
- **VARS attention:** scores soft-clamped with `2.6·tanh(s/2.6)` before masking, preventing one-hot collapse onto a single window.
- **Role encoder:** 3-phase temporal contrast pooling (`Pre-Contact [0:5]`, `Impact [5:11]`, `Post-Contact [11:16]`).
- **Calibration shared with the UI:** one formula in Python and JavaScript (Section 11.3), removing the case where a called foul showed a shorter bar than No Foul.
- **New ruling fields:** `foul_probability`, `ruling_confidence`, `review_grade`, `camera_views`, `window_center_frames`, `shot_cut_frames`.
- **Bug fixes:** an MPS subnormal-float NaN in the whistle loss (all HITL train losses were NaN before), and compounding of Stage-3 bias and temperature.
- **Data:** base corpus rebalanced to `150 / 150 / 150`; source IPW reweighting; label smoothing lowered to `0.025`.
- **UI:** NBA Replay Center / Hawk-Eye style console (SMPTE timecode, jog/shuttle transport and hotkeys, `CAM 01–05` matrix, multi-track timeline, Rule 12B verdict banner).

---

## 11. Paper-Ready Equations

### 11.1 VARS gated multi-view attention (soft-clamped)

$$
a_{b,v} = 2.6\,\tanh\!\left(\frac{\mathbf{w}^\top\big(\tanh(\mathbf{U}\,\mathrm{LN}(\mathbf{z}_{b,v})) \odot \sigma(\mathbf{V}\,\mathrm{LN}(\mathbf{z}_{b,v}))\big)}{2.6}\right),\qquad
\alpha_{b,v} = \frac{m_{b,v}\,e^{a_{b,v}}}{\sum_k m_{b,k}\,e^{a_{b,k}}}
$$

with $\mathbf{z}_{b,v} = [\mathbf{f}^{\text{vis}}_{b,v} \,\|\, \mathbf{f}^{\text{kin}}_{b,v}] \in \mathbb{R}^{768+192}$ and pooled $\mathbf{z}_b = \sum_v \alpha_{b,v}\mathbf{z}_{b,v}$.

### 11.2 3-phase temporal contrast (role encoder)

For hidden states $\mathbf{h}_t$ and raw features $\mathbf{r}_t$ over $T = 16$ frames:

$$
\mathbf{p} = \big[\bar{\mathbf{h}}_{\text{imp}},\; \bar{\mathbf{h}}_{\text{imp}} - \bar{\mathbf{h}}_{\text{pre}},\; \bar{\mathbf{h}}_{\text{post}} - \bar{\mathbf{h}}_{\text{imp}},\; \bar{\mathbf{r}}_{\text{pre}},\; \max_{t \in \text{imp}} \mathbf{r}_t,\; \bar{\mathbf{r}}_{\text{post}} - \bar{\mathbf{r}}_{\text{pre}}\big]
$$

with pre $= [0,5)$, impact $= [5,11)$, post $= [11,16)$; the role embedding is $\text{base\_pool} + \text{MLP}(\mathbf{p})$.

### 11.3 Shared whistle calibration (`apply_whistle_calibration`, identical in the UI)

1. Charge/block bias $b \in [-0.5, 0.5]$: $p_1 \propto p_1 e^{-1.35b}$, $p_2 \propto p_2 e^{1.35b}$, rescaled so $p_1 + p_2$ is unchanged.
2. Sensitivity $s \in [0.05, 0.95]$: $u = (s - 0.65)/0.35$, $g = \exp(1.45u + 0.32)$, $\tilde p_{1,2} \propto g\,p_{1,2}$, $\tilde p_0 \propto p_0$, renormalized.
3. Threshold $\tau = \mathrm{clip}(0.53 - 0.15u,\ 0.30,\ 0.74)$. Predict `No Foul` iff $\tilde p_0 > \max(\tilde p_1, \tilde p_2)$ **and** $\tilde p_1 + \tilde p_2 < \tau$; otherwise predict $\arg\max_{c\in\{1,2\}}\tilde p_c$.

### 11.4 Training objective

$$
\mathcal{L} = \mathcal{L}_{\text{Focal}} + 0.20\,\mathcal{L}_{\text{ViewFocal}} + 0.28\,\mathcal{L}_{\text{WhistleKL}} + \tfrac{\lambda}{2}\lVert\boldsymbol\theta - \boldsymbol\theta_0\rVert_2^2
$$

Focal loss with $\gamma = 1.35$, label smoothing `0.025` (Round 2), class weights $w_c \propto (N/3n_c)^{0.60}$, source IPW sample weights, and `2.5×` weight on `user_` plays. Whistle KL uses a Gaussian target ($\sigma = 0.85$ for pinned frames, $1.50$ for heuristic or pseudo impact-onset targets) and a weak uniform target on legal windows. The last term is `L2-SP` (Li, Grandvalet & Davoine, ICML 2018).

---

## 12. 12-Slide Presentation Blueprint

1. **Title.** *A Human-in-the-Loop VAR Co-Pilot for NBA Rule 12 On-Ball Foul Review.* One line: decision support for replay officials, not automated refereeing.
2. **Problem.** Replay reviews require scrubbing multiple angles to find first contact. Full-court video models struggle because contact is `< 8%` of the frame and player IDs swap mid-collision.
3. **Data.** `8,710` scraped Rule 12 plays (Replay Center + L2M). Game-disjoint split: `450` base plays (`150/150/150`), `75` simulated-reviewer plays, `60` test plays from `29` unseen games.
4. **Tracking & pose.** One smoothed ball box (YOLO11s + RTS Kalman), Offense/Defense tracking, 16-D Rule 12 pose features.
5. **Model.** Swin3D-S (`768-D`) + 3-phase role encoder (`192-D`) + soft-clamped VARS attention over 5 windows; shared calibration formula.
6. **Studio.** Replay Center style console: SMPTE timecode, jog/shuttle, `CAM 01–05`, multi-track timeline, Rule 12B verdict banner; Tab 2 fine-tunes in `6–9 s`.
7. **Results (Fig. 1).** Legacy `33.3%` → R2 `40.0%` (CI `28.6–52.6%`); R1 `43.3%`. R2 vs. R1 not significant (`p = 0.815`). Legal-play recall `5% → 60%`.
8. **Simulated HITL (Fig. 2).** `+0 / +25 / +50 / +75` → `40.0 / 36.7 / 36.7 / 33.3%`. Workflow is fast; accuracy benefit not shown.
9. **Ablation (Fig. 3).** Single streams collapse toward one class; dual stream + VARS is best, differences are a few plays.
10. **Whistle & calibration (Fig. 4).** Replay-tail bug fixed (`15.62 s → 9.34 s`). Whistle numbers are self-consistency vs. tracker peak. Confidence up (`0.45 → 0.55`), calibration worse (ECE `0.10 → 0.22`).
11. **Latency (Fig. 5).** `6.3 s` decision + cue, `15.4 s` with HUD video on a laptop. Manual-review baseline in the figure is unsourced; NBA-reported averages are closer to `30–45 s`.
12. **Limitations & next steps.** Test reuse, `N = 60`, self-referenced whistle metric, source/class confound, block vs. charge at chance. Next: fresh test set, human whistle timestamps, de-confounded data, a user study with officials.

---

## 13. Figures & Captions

### Figure 1 — Confusion matrices
![Figure 1](figures/fig1_confusion_matrix_comparison.png)
> *Row-normalized confusion matrices on the 60-play game-disjoint test set. Left: legacy checkpoint (`33.3%`), which calls a foul on 19 of 20 legal plays. Right: Round-2 production model (`40.0%`, 95% CI `28.6–52.6%`). Most remaining errors are Defensive/Offensive confusion.*

### Figure 2 — Simulated human-in-the-loop progression
![Figure 2](figures/fig2_human_in_the_loop_progression.png)
> *Test metrics after adding `0/25/50/75` pre-labeled plays from 34 disjoint games (simulating a reviewer). Each cycle takes `5.9–8.6 s`. Accuracy does not improve with added plays; the progression is non-monotonic and within test-set noise.*

### Figure 3 — Ablation
![Figure 3](figures/fig3_ablation_study.png)
> *Test-time ablations of the Round-2 base model. Dual stream with multi-view VARS gives the highest accuracy (`40.0%`) and Macro-F1 (`0.398`); single-stream variants collapse toward Offensive Foul. Differences are a few plays on `N = 60`.*

### Figure 4 — ROC curves, whistle self-consistency, calibration
![Figure 4](figures/fig4_roc_and_calibration.png)
> *Left: one-vs-rest and binary ROC curves for the Round-2 model (binary foul-vs-legal AUC `0.675`; Defensive and Offensive AUCs near chance). Right: whistle agreement with the tracker's own contact peak (not human whistle times) and calibration quality `(1 − ECE)`, which is lower for Round 2 (`78.2%`) than for the legacy model (`91.3%`). The panel title's "Accuracy" wording refers to self-consistency for the whistle bars.*

### Figure 5 — Latency
![Figure 5](figures/fig5_var_latency_speedup.png)
> *Right: measured per-clip stage latency on Apple Silicon MPS (`4.51 s` tracking, `1.30 s` pose, `0.49 s` neural, `7.40 s` HUD render). Left: comparison bars; the "Standard NBA review ~135 s" bar is an unsourced estimate from the project brief (NBA-reported averages are closer to 30–45 s), so the ×-faster labels are illustrative, not measured.*
