# Slideshow & Final Paper Data Report: Human-in-the-Loop AI Basketball VAR Co-Pilot

> **Verified Pure-HD Single-Shot Source of Truth (`protocol = "single_shot_validation_selected_zero_test_peeking"`)**
> - **Benchmark JSON, HD Audit & Splits:** `final_benchmark_results.json`, `hd_resolution_audit.json`, & `experiment_splits.json` · **25-Clip Batch Rulings:** [`../data/annotated/test_rulings.json`](../data/annotated/test_rulings.json)
> - **Hardware:** Apple Silicon GPU (`MPS`, `16.0 GB` unified RAM, `local-lite` runtime profile)
> - **100%-HD Video Corpus (`0` Non-HD Clips Remaining):** Upgraded **`613/613` (`100%`) `320×180` SD Replay Center MP4s to native `1280×720` HD** (`data/raw/`: `1,340/1,340` HD = `657×1080p + 683×720p`; `data/test/`: `25/25` HD = `12×1080p + 13×720p`; Web App Recommended Clips: `36/36` HD = `17×1080p + 19×720p`), eliminating both HUD/box distortion and a subtle **SD-vs-HD spatial-resolution shortcut** between Replay and L2M sources
> - **Expanded Game-Disjoint Held-Out Benchmark:** [`../data/metadata/test_onball.csv`](../data/metadata/test_onball.csv) — **`N = 90` `1:1:1` balanced pure-HD on-ball NBA plays** (`30` No Foul, `30` Defensive Foul, `30` Offensive Foul; `54` L2M + `36` Replay Archive) across **`59` isolated NBA games** with **`0%` `game_id` overlap** against all `387` non-test games (`446` distinct NBA games total)
> - **Validation-Selected Installed Checkpoints (`base_dual_vars_0human`, selected purely on `Val-120` at `60.00%` val acc / `0.5905` Macro-F1 before loading `Test-90`):** [`../weights/best_ai_ref.pt`](../weights/best_ai_ref.pt) (`FP32`, `T* = 1.45`) & [`../weights/best_ai_ref_local_lite.pt`](../weights/best_ai_ref_local_lite.pt) (`FP16` compact mirror)
> - **300-DPI Figures (`N = 90`, Pure-HD + Colab Cells 4, 5 & 7):** [`figures/colab_cell4_dataset_split.png`](figures/colab_cell4_dataset_split.png), [`figures/colab_cell5_ball_box_tube.png`](figures/colab_cell5_ball_box_tube.png), [`figures/colab_cell7_training_convergence.png`](figures/colab_cell7_training_convergence.png), plus held-out benchmark figures [`figures/fig1_confusion_matrix_comparison.png`](figures/fig1_confusion_matrix_comparison.png) through [`figures/fig5_var_latency_speedup.png`](figures/fig5_var_latency_speedup.png)

> [!IMPORTANT]
> **Methodological Summary & Honest Graded-Paper Caveats (See Section 9):**
> 1. **Removing the `320×180` SD vs. `1080p` HD Resolution Shortcut:** Upgrading all `613` `320×180` Replay clips to `1280×720` HD lifted `Base-600` validation accuracy on `Val-120` by `+6.67 pp` (to **`60.00%`**, Macro-F1 `0.5905`) and Virgin `New-30` accuracy to **`46.67%` (`+20.00 pp` over Legacy `26.67%`)**. On full `Test-90`, the `Val-120`-selected `base_dual_vars_0human` model scores **`37.78%` (`34/90`, `+8.89 pp` vs. Legacy `28.89%`, paired exact McNemar `p = 0.2430`)**, while `+75` simulated reviewer plays reach **`41.11%` (`37/90`, `+12.22 pp` vs. Legacy, Macro-F1 `0.4086`; McNemar vs. Legacy `p = 0.1352`, vs. `+0` `p = 0.5488`)**. Neither comparison reaches $p < 0.05$ on `N = 90` once the SD/HD resolution shortcut is removed—an important, honest scientific finding.
> 2. **Whistle Self-Consistency vs. Tracker Peak:** No human whistle timestamps exist in NBA metadata. The **`0.070 s` MAE (`98.89%` within `±0.5 s`, `100.0%` within `±1.0 s`)** measures **agreement with `BallCentricTracker`'s impact peak**, not agreement with human officials; real whistle validation is qualitative (Section 7.2).
> 3. **Residual `Offensive Foul` Camera-Source Skew:** Replay `no_foul` clips increased `17.7×` (`3 → 53`) and `defensive_foul` is balanced (`101 L2M : 99 Replay`), but `offensive_foul` remains `183 Replay : 17 L2M` (mitigated via inverse-propensity reweighting, IPW).

---

## Table of Contents

1. [Executive Summary & Co-Pilot Positioning](#1-executive-summary--co-pilot-positioning)
2. [100%-HD Resolution Upgrade, Per-Shot Adaptive Box & `446`-Game Split](#2-100-hd-resolution-upgrade-per-shot-adaptive-box--446-game-split)
3. [Headline Pure-HD Single-Shot Results (`N = 90` & Virgin `New-30`)](#3-headline-pure-hd-single-shot-results-n--90--virgin-new-30)
4. [Confusion Matrices & Per-Class Rule 12 Performance](#4-confusion-matrices--per-class-rule-12-performance)
5. [Modality & Multi-View Architectural Ablation Study (`N = 90`)](#5-modality--multi-view-architectural-ablation-study-n--90)
6. [Simulated Reviewer-Pool Progression (`+0` → `+25` → `+50` → `+75` Plays)](#6-simulated-reviewer-pool-progression-0--25--50--75-plays)
7. [Whistle Self-Consistency, Qualitative Fixes & Probability Calibration](#7-whistle-self-consistency-qualitative-fixes--probability-calibration)
8. [Full-HD MPS Stage Latency & Simplified Web Console Workflow](#8-full-hd-mps-stage-latency--simplified-web-console-workflow)
9. [Limitations & Threats to Validity](#9-limitations--threats-to-validity)
10. [Paper-Ready Mathematical Formulation & LaTeX Equations](#10-paper-ready-mathematical-formulation--latex-equations)
11. [12-Slide Final Presentation Blueprint](#11-12-slide-final-presentation-blueprint)
12. [Publication Figures & Copy-Paste Captions (300 DPI)](#12-publication-figures--copy-paste-captions-300-dpi)

---

## 1. Executive Summary & Co-Pilot Positioning

**Human-in-the-Loop Decision Support (Not Referee Replacement).** **NBA VAR Co-Pilot** is an assistive replay review console designed to operate **alongside** human replay officials during Coach's Challenges and multi-angle reviews. Given an HD broadcast or multi-angle replay clip, it adapts a single smoothed `ball_box` per camera shot (wide court view vs. tight baseline zoom), evaluates 5 candidate contact windows with a dual-stream `Swin3D-S` + 3-Phase `YOLOv11-Pose` VARS model, proposes a calibrated NBA Rule 12 call (`No Foul`, `Defensive Foul`, `Offensive Foul`), and cues the video to a proposed impact-onset whistle frame in **`6.81 s`** mean decision time on `Test-90` (`7.64 s` decision / `15.07 s` end-to-end with a standardized `960×540` H.264 HUD video across all `25` HD clips in `data/test/`).

**Key Findings on the Pure-HD `N = 90` Game-Disjoint Benchmark (`59` Isolated NBA Games):**
- **Eliminating the SD/HD Shortcut (`613/613` `320×180 → 1280×720` HD Upgrade):** Replacing every legacy `320×180` Replay Center clip with native `1280×720` HD footage removed a spatial-blur shortcut that previously separated Replay clips from `1080p` L2M broadcast clips, while boosting `Base-600` validation accuracy on `Val-120` to **`60.00%`** (`72/120`, Macro-F1 `0.5905`).
- **Strict `Val-120`-Selected Production Model (`base_dual_vars_0human`):** Because `Base-600` (`60.00%` on `Val-120`) edged `+25/+50/+75` (`57.50% / 57.50% / 56.67%`) by 3–4 validation plays, strict zero-peeking selection installed `base_dual_vars_0human` (`best_ai_ref.pt`). On `Test-90`, it achieves **`37.78%` 3-class accuracy (`34/90`, `+8.89 pp` vs. Legacy `28.89%`, 95% Wilson CI `28.46–48.10%`, Macro-F1 `0.3650` vs. `0.2074` Legacy)**, and **`46.67%` (`14/30`, `+20.00 pp` vs. Legacy `26.67%`, Macro-F1 `0.4587`, Binary Acc `70.00%`) on the Virgin `New-30` cohort**.
- **Simulated Reviewer-Pool Progression (`+25/+50/+75`):** Adding pre-labeled reviewer batches (`8.39–10.38 s` cached fine-tuning on MPS) lifts `Test-90` 3-class accuracy to **`41.11%` (`37/90`, `+12.22 pp` vs. Legacy, CI `31.51–51.44%`, Macro-F1 `0.4086`)** at `+75` (`46.67%` / Macro-F1 `0.4663` on Virgin `New-30`; `45.83%` vs. `25.00%` Legacy on the `24` labeled clips in `data/test/`). However, paired exact McNemar tests (`+0` vs. Legacy `p = 0.2430`; `+75` vs. Legacy `p = 0.1352`; `+75` vs. `+0` `p = 0.5488`) confirm that on pure-HD footage at `N = 90`, these improvements remain **directional rather than statistically significant at $\alpha = 0.05$**.

---

## 2. 100%-HD Resolution Upgrade, Per-Shot Adaptive Box & `446`-Game Split

### 2.1 Corpus-Wide HD Upgrade & Per-Shot Adaptive Box/HUD Engineering (`hd_resolution_audit.json`)
1. **`613/613` (`100%`) SD-to-HD Upgrade (`0` Non-HD Clips Left):** Audited all `1,365` local MP4s (`669×1080p`, `83×720p`, `613×320×180` SD), upgraded every `320×180` Replay clip to true `1280×720` HD from the NBA CDN (`0` clips dropped), re-extracted all `380` affected plays (`310` Base, `34` Reviewer, `36` `Test-90`) after purging stale SD embeddings, and locked `replay_quality="hd"` + `allow_sd_fallback=False` + `>= 960×540` Web UI filtering.
2. **Per-Camera-Shot Adaptive `ball_box` & Standardized `960×540` Proportional HUD:** Multi-angle Replay clips cut between wide court shots (players `~130 px` tall) and baseline zoom shots (players `~380 px` tall). `BallCentricTracker` now computes per-shot median player height `shot_bh` (`0.78 * shot_med_bh + 0.22 * global_med_bh`) and clamps `shot_side = clip(1.75 * shot_bh * scale, 0.24 * min_dim, 0.56 * min_dim)`, while `render_annotated_video` normalizes every output MP4 to **`960×540`** with a compact `186×78` proportional scorebug.

### 2.2 Official Multi-Source NBA Manifests & Zero-Leakage `446`-Game Split

| Partition / Manifest | Isolated Games | Verified Plays | Clean HD `.pt` Tubes | Class Split (`No` / `Def` / `Off`) | Camera Source × Class (`L2M : Replay`) / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **[`onball_plays.csv`](../data/metadata/onball_plays.csv)** | — | **`8,744`** | — | `3,596` / `4,542` / `606` | Unified non-test pool (`6,195` Replay + `2,517` L2M seeds + `121` live-scraped; excludes `Test-90`) |
| **1. Pure-HD Base Corpus (`Base-600`)** | **`353`** | **`600`** | **`842`** | **`200` / `200` / `200` (`1:1:1`)** | `No` `147:53` *(17.7× more Replay)* · `Def` `101:99` · `Off` `17:183` (`100%` `>= 720p`) |
| **2. Simulated Reviewer Pool (`HITL-75`)** | **`34`** | **`75`** | **`97`** | **`25` / `25` / `25` (`1:1:1`)** | Pre-labeled disjoint plays (`user_` `2.5×` weight + pinned whistle KL) |
| **Installed Studio Corpus (`data/tubes/`)** | **`387`** | **`675`** | **`939`** | `225` / `225` / `225` (`1:1:1`) | Active in `data/tubes/` for live Tab 2 fine-tuning |
| **3. Held-Out Test ([`test_onball.csv`](../data/metadata/test_onball.csv))** | **`59`** | **`90`** | `450` eval windows | **`30` / `30` / `30` (`1:1:1`)** | `54 L2M : 36 Replay` (`25` HD MP4s in `data/test/`; `36` HD clips in Web UI; `0%` overlap) |

---

## 3. Headline Pure-HD Single-Shot Results (`N = 90` & Virgin `New-30`)

| Metric | Legacy Pre-Fix (`N = 90`) | **Selected Prod Base `+0` (`N = 90`)** | Sim. Reviewer `+75` (`N = 90`) | **Virgin `New-30` (`+0` Base / `+75` Reviewer)** |
| :--- | :---: | :---: | :---: | :---: |
| **`Val-120` Selection Acc / Macro-F1** | — | **`60.00%` / `0.5905`** *(selected)* | `56.67%` / `0.5534` | Selected strictly on `Val-120` before `Test-90` |
| **3-Class Rule 12 Accuracy** | `28.89%` (`26/90`) | **`37.78%` (`34/90`)** | `41.11%` (`37/90`) | **`46.67%` (`14/30`)** / **`46.67%` (`14/30`)** *(vs `26.67%` Legacy)* |
| **95% Wilson Confidence Interval** | `20.54–38.96%` | **`28.46–48.10%`** | `31.51–51.44%` | **`30.23–63.86%`** *(Legacy `14.18–44.45%`)* |
| **Exact Paired McNemar vs. Legacy** | — | `p = 0.2430` (`22` vs `14` wins) | `p = 0.1352` (`28` vs `17` wins) | `+75` vs `+0`: `p = 0.5488` (`7` vs `4` wins) |
| **3-Class Macro-F1** | `0.2074` | **`0.3650`** (`+0.1576`) | **`0.4086`** (`+0.2012`) | **`0.4587`** (`+0`) / **`0.4663`** (`+75`) *(vs `0.1992` Legacy)* |
| **One-vs-Rest (OvR) Macro ROC-AUC** | `0.4889` | **`0.5357`** | **`0.5461`** | **`0.5383`** (`+0`) / `0.5267` (`+75`) |
| **Binary Foul vs. Legal Acc / AUC** | `67.78%` / `0.5694` | **`62.22%` / `0.5389`** | `64.44%` / `0.5406` | **`70.00%`** (`+0`) / `66.67%` (`+75`) *(Legacy `66.67%`)* |
| **Mean Winning-Class Confidence** | `0.4406` | **`0.5701`** | `0.5695` | `0.57` range (`0.43–0.85` decisive calls) |
| **ECE / Multi-Class Brier** *(lower better)* | `0.1628` / `0.7019` | **`0.1923` / `0.7583`** | `0.2311` / `0.7469` | Higher confidence increases ECE slightly |
| **`data/test/` 24-Clip Labeled Pack Acc** | `25.00%` (`6/24`) | `29.17%` (`7/24`) | **`45.83%` (`11/24`, F1 `0.4516`)** | `+25` also reaches `45.83%` (`11/24`) |
| **Full-HD Decision + Whistle Cue (`MPS`)** | `7.313 s` *(10.81s legacy)* | **`6.813 s`** (`Test-90`) | `6.813 s` (`Test-90`) | **`7.636 s`** decision / **`15.073 s`** w/ `960×540` HUD (`25` clips) |

---

## 4. Confusion Matrices & Per-Class Rule 12 Performance

### 4.1 `3 × 3` Confusion Matrices on Pure-HD `Test-90` (`30` Plays per Class)

| Ground Truth \ Predicted | Legacy Pre-Fix (`28.89%`, F1 `0.2074`): `No / Def / Off` | **Installed Clean Base `+0` (`37.78%`, F1 `0.3650`): `No / Def / Off`** | Sim. Reviewer `+75` (`41.11%`, F1 `0.4086`): `No / Def / Off` |
| :--- | :---: | :---: | :---: |
| **True `0: No Foul` (`30`)** | **`1` (`3%`)** / `5` (`17%`) / `24` (`80%`) | **`6` (`20%`)** / `16` (`53%`) / `8` (`27%`) | **`10` (`33%`)** / `12` (`40%`) / `8` (`27%`) |
| **True `1: Def Foul` (`30`)** | `0` (`0%`) / **`3` (`10%`)** / `27` (`90%`) | `4` (`13%`) / **`12` (`40%`)** / `14` (`47%`) | `4` (`13%`) / **`15` (`50%`)** / `11` (`37%`) |
| **True `2: Off Foul` (`30`)** | `0` (`0%`) / `8` (`27%`) / **`22` (`73%`)** | `6` (`20%`) / `8` (`27%`) / **`16` (`53%`)** | `8` (`27%`) / `10` (`33%`) / **`12` (`40%`)** |

*Diagnostic Note:* On pure-HD clips, the Legacy Pre-Fix checkpoint collapses almost completely into predicting `Offensive Foul` (`73/90` predictions = `81%`, catching only `1/30` legal plays and `3/30` defensive fouls). Both `+0` Clean Base and `+75` Reviewer restore balanced 3-class predictions (`No Foul` recall `3.3% → 20.0% [+0] / 33.3% [+75]`; `Defensive Foul` recall `10.0% → 40.0% [+0] / 50.0% [+75]`).

### 4.2 Per-Class Precision, Recall, F1 & One-vs-Rest ROC-AUC (`Support = 30` Each)

| Model Variant (`N = 90`) | Rule 12 Class | Precision | Recall | F1-Score | One-vs-Rest ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Legacy Pre-Fix Baseline** | `0: No Foul (Legal)` | `1.0000` *(1 pred)* | `0.0333` | `0.0645` | `0.5694` |
| | `1: Defensive Foul` | `0.1875` | `0.1000` | `0.1304` | `0.4525` |
| | `2: Offensive Foul` | `0.3014` | `0.7333` | `0.4272` | `0.4447` |
| **Selected Prod Base (`+0`, `Base-600`)** | `0: No Foul (Legal)` | `0.3750` | `0.2000` | `0.2609` | `0.5389` |
| *(Plotted in Fig. 1 & Fig. 4)* | `1: Defensive Foul` | `0.3333` | `0.4000` | `0.3636` | `0.4789` |
| | `2: Offensive Foul` | **`0.4211`** | **`0.5333`** | **`0.4706`** | **`0.5894`** |
| **Sim. Reviewer (`+75` Plays)** | `0: No Foul (Legal)` | **`0.4545`** | **`0.3333`** | **`0.3846`** | `0.5406` |
| | `1: Defensive Foul` | **`0.4054`** | **`0.5000`** | **`0.4478`** | **`0.5081`** |
| | `2: Offensive Foul` | `0.3871` | `0.4000` | `0.3934` | **`0.5894`** |

---

## 5. Modality & Multi-View Architectural Ablation Study (`N = 90`)

| Configuration (`N = 90`, Pure-HD) | Visual (`768-D`) | 16-D Pose (`192-D`) | Multi-View VARS (`V=5`) | Reviewer Pool | 3-Class Acc (95% CI) | Macro-F1 | OvR AUC | Binary Foul Acc / AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 16-D Pose Kinematics Only** | — | Yes | Yes | `0` | `36.67%` (`27.5–47.0%`) | `0.3359` | `0.5126` | `68.89%` / `0.5528` |
| **2. `Swin3D-S` Visual (Single-View)** | Yes | — | No (`V=1`) | `0` | `30.00%` (`21.5–40.1%`) | `0.2393` | `0.4478` | `66.67%` / `0.4506` |
| **3. Dual-Stream (Single-View, No VARS)** | Yes | Yes | No (`V=1`) | `0` | `31.11%` (`22.5–41.3%`) | `0.2846` | `0.4606` | `56.67%` / `0.4250` |
| **4. Dual-Stream + VARS (`+0` Clean Base)** | **Yes** | **Yes** | **Yes (`V=5`)** | **`0`** | **`37.78%` (`28.5–48.1%`)** | **`0.3650`** | **`0.5357`** | `62.22%` / `0.5389` |
| **5. Dual-Stream + VARS (`+75` Reviewer)** | **Yes** | **Yes** | **Yes (`V=5`)** | **`+75`** | **`41.11%` (`31.5–51.4%`)** | **`0.4086`** | **`0.5461`** | `64.44%` / `0.5406` |

*Takeaway:* Single-view visual (`0/30` `No Foul` recall) and single-view dual-stream (`31.11%`) struggle when a single window misses the decisive angle; 16-D 3-phase pose kinematics over 5 windows (`36.67%`, F1 `0.3359`) carries strong physical signal on HD crops, and combining both streams with VARS multi-view pooling yields the highest Macro-F1 (`0.3650` at `+0`, `0.4086` at `+75`).

---

## 6. Simulated Reviewer-Pool Progression (`+0` → `+25` → `+50` → `+75` Plays)

| Progression Stage (Pure-HD `842` Base + `97` Reviewer Tubes) | Tune Time (`MPS`) | `Val-120` Acc / Macro-F1 | `Test-90` 3-Class Acc (95% CI) | `Test-90` Macro-F1 | Binary Foul Acc / AUC | Virgin `New-30` Acc / F1 | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Legacy Pre-Fix** | — | — | `28.89%` (`20.5–39.0%`) | `0.2074` | `67.78%` / `0.5694` | `26.67%` / `0.1992` | `0.1628` |
| **1. Clean Base (`+0`, Installed Prod)** | `0.00 s` | **`60.00%` / `0.5905`** | **`37.78%` (`28.5–48.1%`)** | **`0.3650`** | `62.22%` / `0.5389` | **`46.67%` / `0.4587`** | `0.1923` |
| **2. Sim. Reviewer (`+25` Plays)** | **`8.39 s`** | `57.50%` / `0.5677` | `41.11%` (`31.5–51.4%`) | `0.4072` | `65.56%` / `0.5539` | `43.33%` / `0.4287` | `0.1913` |
| **3. Sim. Reviewer (`+50` Plays)** | **`8.83 s`** | `57.50%` / `0.5753` | `40.00%` (`30.5–50.3%`) | `0.3880` | `63.33%` / `0.5367` | `43.33%` / `0.4287` | `0.2062` |
| **4. Sim. Reviewer (`+75` Plays)** | **`10.38 s`** | `56.67%` / `0.5534` | **`41.11%` (`31.5–51.4%`)** | **`0.4086`** | `64.44%` / `0.5406` | **`46.67%` / `0.4663`** | `0.2311` |

*Honest Assessment:* All three reviewer-tuned stages (`+25/+50/+75`) score `40.00–41.11%` on `Test-90` (above `+0`'s `37.78%`), and complete in **`8.39–10.38 s`** on MPS, but the trajectory (`37.8% → 41.1% → 40.0% → 41.1%`) plateaus after `+25` and is not statistically significant over `+0` (`p = 0.5488`). Because `Val-120` peaked at `+0` (`60.00%`), strict zero-peeking selection kept `+0` as the installed default checkpoint.

---

## 7. Whistle Self-Consistency, Qualitative Fixes & Probability Calibration

1. **Whistle Self-Consistency vs. Tracker Contact Peak (`N = 90`, No Human Whistle Ground Truth):**
   - Legacy Pre-Fix: **`2.222 s` MAE** (`0.700 s` median, `40.00%` within `±0.5 s`, `56.67%` within `±1.0 s`).
   - Upgraded VAR Co-Pilot (`+0` Base): **`0.070 s` MAE** (`0.050 s` median, **`98.89%` within `±0.5 s`**, **`100.0%` within `±1.0 s`**; `+75` is `0.078 s` MAE, `97.78%` within `±0.5 s`, `100.0%` within `±1.0 s`).
2. **Qualitative Whistle & Multi-Shot Visual Verification:**
   - **Broadcast Replay-Tail Fix:** `0022600196_2132_05.mp4` moved from `15.62 s` (post-cut replay tail) → **`9.34 s`** (live Shot-0 drive).
   - **Per-Shot Adaptive `ball_box` & `960×540` HUD Frame Inspection:** Verified on `1080p` L2M (`0022600196_2128_01`, `Box: 405 px`) and upgraded `720p` multi-angle Replay (`rep_0022600085_55754`, adapting smoothly from wide angle `Box: 269 px` → overhead zoom `Box: 341 px` → second wide angle `Box: 281 px` with a crisp proportional `186×78` scorebug).
3. **Confidence vs. Calibration Trade-Off:** Lowering label smoothing (`0.025`) and using coherent shared `0.65` calibration raised mean winning confidence from `44.06%` (Legacy) to **`57.01%`**, at a modest calibration cost (`1 - ECE = 80.8%` [`ECE = 0.1923`] vs. `83.7%` Legacy [`ECE = 0.1628`]).

---

## 8. Full-HD MPS Stage Latency & Simplified Web Console Workflow

| Pipeline Stage / Replay Workflow (`100%` `720p`/`1080p` HD Input) | Pre-Optimization Local | Upgraded VAR Co-Pilot (`MPS`) | Notes |
| :--- | :---: | :---: | :--- |
| **1. `Basketball-YOLO11s` + Per-Shot Adaptive RTS Kalman** | `5.29 s` | **`4.85 s`** (`4.851 s`) | Full `720p`/`1080p` HD decode + `8 Hz` batched scan (`batch=48`) |
| **2. `16-D YOLOv11n-Pose` Multi-Window Crop** | `1.49 s` | **`1.47 s`** (`1.471 s`) | Single-pass HD frame grab + super-batched pose (`batch=128`) |
| **3. `Swin3D-S` + Soft-Clamped VARS + Flip TTA** | `4.04 s` | **`0.49 s`** (`0.491 s`) | **`8.2×` faster** than unbatched 10-pass 224px inference |
| **Subtotal — Decision + Whistle Cue (`Test-90` Mean)** | `10.81 s` | **`6.81 s`** (`6.813 s`) | **`7.64 s`** (`7.636 s`) across the `25` full-HD `data/test/` clips |
| **4. Standardized `960×540` H.264 Broadcast HUD MP4** | `~14.59 s` | **`7.44 s`** (`7.436 s`) | Uniform `960×540` hardware `avc1`/`libx264` + `186×78` HUD |
| **End-to-End Call + `960×540` H.264 Video (`25`-Clip Mean)** | `25.40 s` | **`15.07 s`** (`15.073 s`) | Fig. 5 plots `14.2 s` (`6.81 s` Test-90 decision + `7.44 s` HUD) |
| **Tab 1 Slider Recalibration / Tab 2 Fine-Tune (`842–939` Tubes)** | `< 0.5 ms` / — | **`< 0.5 ms`** / **`8.39–10.38 s`** | Zero-round-trip ES6 math / cached warm-start `L2-SP` update |

> [!NOTE]
> **Manual NBA Review Baseline Context:** Fig. 5's `~135 s` (`90–180 s`) manual review bar is an unsourced estimate from the project brief; public reporting after the NBA Replay Center opened cited average review durations of roughly **30–45 s** (longer for complex multi-angle challenges). Quote the measured `6.81–7.64 s` decision and `15.07 s` full-HD video latencies directly.

---

## 9. Limitations & Threats to Validity

1. **Statistical Power & Effect of Removing the SD/HD Shortcut (`N = 90`):** Before upgrading the `613` `320×180` Replay clips to `1280×720` HD, `+75` scored `45.56%` (`p = 0.0275` vs. Legacy) partly because spatial blur distinguished Replay (`offensive_foul`-heavy) from `1080p` L2M (`no_foul`-heavy). On pure-HD video, `Val-120` accuracy improved (`53.3% → 60.0%`), while `Test-90` settled at `37.78%` (`+0`, `p = 0.2430`) and `41.11%` (`+75`, `p = 0.1352`), with **`46.67%` (`+20.00 pp` over Legacy)** on the untouched Virgin `New-30` cohort. Demonstrating $p < 0.05$ significance on pure-HD 3-class Rule 12 calls will require a larger (`N >= 250`) held-out benchmark and native `224×224` Colab T4 training.
2. **Historical `Orig-60` Exposure vs. Virgin `New-30`:** While Round 3 used strict `Val-120`-only single-shot selection, `Orig-60` (`33.33%` at `+0`, `38.33%` at `+75`) had prior module-design exposure; `New-30` (`46.67%`) was never inspected during design.
3. **Simulated Reviewer Pool (`p = 0.5488` vs. `+0`):** The `+25/+50/+75` pool uses pre-labeled disjoint NBA plays rather than live human officials, and its `+3.33 pp` gain on `Test-90` is within noise.
4. **Self-Referenced Whistle Metric & Residual Source Skew:** Whistle MAE (`0.070 s`) is measured against `BallCentricTracker`'s impact peak (no human whistle timestamps exist), and `offensive_foul` in `Base-600` remains `183 Replay : 17 L2M` (mitigated via IPW).

---

## 10. Paper-Ready Mathematical Formulation & LaTeX Equations

- **Per-Camera-Shot Adaptive `ball_box` Sizing:** For shot segment $s$ with per-shot blended median player height $h_s = 0.78\,h_{\text{med},s} + 0.22\,h_{\text{med}}$:
  $$L_s = \operatorname{clip}\!\Big(1.75\,h_s \cdot s_{\text{box}},\; 0.24\min(W, H),\; 0.56\min(W, H)\Big)$$
- **Soft-Clamped VARS Gated Multi-View Attention:**
  $$a_{b,v} = 2.6\,\tanh\!\left(\frac{\mathbf{w}^\top\big(\tanh(\mathbf{U}\,\mathrm{LN}(\mathbf{z}_{b,v})) \odot \sigma(\mathbf{V}\,\mathrm{LN}(\mathbf{z}_{b,v}))\big)}{2.6}\right), \qquad \alpha_{b,v} = \frac{m_{b,v}\,e^{a_{b,v}}}{\sum_{k=1}^{V} m_{b,k}\,e^{a_{b,k}}}$$
- **NBA Rule 12B 3-Phase Temporal Contrast (`OffenseDefenseRoleEncoder`):**
  $$\mathbf{p} = \Big[\bar{\mathbf{h}}_{\text{imp}},\; \bar{\mathbf{h}}_{\text{imp}} - \bar{\mathbf{h}}_{\text{pre}},\; \bar{\mathbf{h}}_{\text{post}} - \bar{\mathbf{h}}_{\text{imp}},\; \bar{\mathbf{r}}_{\text{pre}},\; \max_{t \in [5,11)} \mathbf{r}_t,\; \bar{\mathbf{r}}_{\text{post}} - \bar{\mathbf{r}}_{\text{pre}}\Big]$$
- **Coherent Shared `0.65` Calibration (`apply_whistle_calibration` & Browser UI):** Bias $p_1 \propto p_1 e^{-1.35b}, p_2 \propto p_2 e^{+1.35b}$ preserving $p_1+p_2$; sensitivity $u = (s-0.65)/0.35$, $g(s) = \exp(1.45u+0.32)$, $\tau(s) = \mathrm{clip}(0.53-0.15u, 0.30, 0.74)$; call `0: No Foul` iff $\tilde{p}_0 > \max(\tilde{p}_1, \tilde{p}_2)$ and $\tilde{p}_1+\tilde{p}_2 < \tau(s)$.
- **Multi-Task IPW + `L2-SP` Objective:** $\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_{\text{Focal}}^{\text{IPW}} + 0.20\,\mathcal{L}_{\text{ViewFocal}} + 0.28\,\mathcal{L}_{\text{WhistleKL}} + \frac{\lambda_{\text{L2-SP}}}{2}\lVert \boldsymbol{\theta} - \boldsymbol{\theta}_0 \rVert_2^2$.

---

## 11. 12-Slide Final Presentation Blueprint

1. **Title & Thesis:** *NBA VAR Co-Pilot: Human-in-the-Loop Multi-View Replay Decision Support.* Built to assist—not replace—human officials.
2. **Problem:** Multi-angle replay scrubbing interrupts games; naive full-court 3D CNNs miss `< 8%`-area on-ball contact and swap player IDs.
3. **100%-HD Data Curation & `446`-Game Zero-Leakage Split:** `8,744` non-test plays (`onball_plays.csv`); upgraded all `613` `320×180` SD clips to `1280×720` HD (`0` non-HD left) to eliminate SD/HD source shortcuts; `Base-600` (`842` tubes, `353` games), `Reviewer-75` (`97` tubes, `34` games), `Test-90` (`59` isolated games).
4. **Stage 2 — Per-Shot Adaptive `ball_box` & 16-D Rule 12 Pose:** `Basketball-YOLO11s` + referee suppression + RTS Kalman smoother + per-shot `[0.24..0.56]` box scaling across wide/zoom angles + confidence-gated `YOLOv11-Pose`.
5. **Stage 3 — `Swin3D-S` + 3-Phase Role Encoder + Soft-Clamped VARS:** `768-D` visual + `192-D` `Pre → Impact → Post` kinematics + bounded VARS view attention + coherent `0.65` calibration.
6. **Stage 4 — Simplified `NBA VAR Co-Pilot` Console:** `Play Review` & `Fine-Tune Model` tabs, **36 HD human-titled recommended test clips** (`17×1080p + 19×720p`), `< 0.5 ms` sensitivity slider, collapsible `Advanced Controls`, uniform `16:9` `960×540` HUD video, slim `Angle 1..5` pills, single `<canvas>` timeline.
7. **Pure-HD Single-Shot Results (Fig. 1):** `Base-600` reaches **`60.0%` on `Val-120`**, **`37.8%` on `Test-90` (`+8.9 pp` vs. `28.9%` Legacy, Macro-F1 `0.365` vs. `0.207`)**, and **`46.7%` (`+20.0 pp` vs. `26.7%` Legacy)** on Virgin `New-30`.
8. **Simulated Reviewer Progression (Fig. 2):** `+0 (37.8%) → +25 (41.1%, 8.4s) → +50 (40.0%, 8.8s) → +75 (41.1%, 10.4s, F1 0.409; 45.8% on 24-clip demo pack)`; directional gains (`p > 0.05` on `N = 90`).
9. **Modality & Multi-View Ablation (Fig. 3):** Multi-view VARS (`37.8%` Base, `41.1%` `+75`) outperforms single-view visual (`30.0%`, `0%` `No Foul` recall) and single-view dual-stream (`31.1%`).
10. **Whistle Self-Consistency & Multi-Shot Visual Checks (Fig. 4):** `0.070 s` self-consistency MAE (`98.9% ≤ ±0.5 s` vs. tracker peak) + verified `15.62 s → 9.34 s` live-play fix and crisp `960×540` per-shot box adaptation.
11. **Full-HD MPS Latency (Fig. 5):** **`6.81 s`** decision + whistle cue (`4.85 s` HD track + `1.47 s` pose + `0.49 s` neural) and **`15.07 s`** end-to-end with `960×540` H.264 HUD across `25` HD clips.
12. **Scientific Lessons & Next Steps:** Upgrading SD→HD exposed and removed a real resolution shortcut; next steps are `N >= 250` pure-HD testing, `224×224` Colab T4 training, human whistle ground-truth annotation, and a live official user study.

---

## 12. Publication Figures & Copy-Paste Captions (300 DPI)

### Colab Program Output A — Exploratory Data Analysis (`AI_Referee_Colab_T4.ipynb` Cell 4)
![Colab Cell 4: Full Manifest & Downloaded Pure-HD Split](figures/colab_cell4_dataset_split.png)
> *Exact `AI_Referee_Colab_T4.ipynb` Cell 4 diagnostic chart. Left: Full `onball_plays.csv` manifest (`8,744` verified non-test Rule 12 plays: `3,596` `no_foul`, `4,542` `defensive_foul`, `606` `offensive_foul`). Right: Downloaded pure-HD (`720p`/`1080p`) MP4 corpus in `data/raw/` (`1,340` clips: `679` `no_foul`, `380` `defensive_foul`, `281` `offensive_foul`).*

### Colab Program Output B — Stabilized `1:1` Ball-Box Action-Tube Crop (`AI_Referee_Colab_T4.ipynb` Cell 5)
![Colab Cell 5: Stabilized 1:1 Ball-Box Action-Tube Crop](figures/colab_cell5_ball_box_tube.png)
> *Exact `AI_Referee_Colab_T4.ipynb` Cell 5 action-tube strip (`l2m_0022600021_2151_02`, `defensive_foul`): 8 evenly spaced `224×224` frames (`f=0, 2, 4, 6, 8, 10, 12, 14` from a 16-frame tube) extracted by `BallCentricTracker` from `1920×1080` pure-HD footage, isolating the dribble drive, paint gather, defender body-contact foul at the rim, and shot release.*

### Colab Program Output C — Training Convergence & Validation Confusion Matrix (`AI_Referee_Colab_T4.ipynb` Cell 7)
![Colab Cell 7: Training Convergence & Best Val-120 Confusion Matrix](figures/colab_cell7_training_convergence.png)
> *Exact `AI_Referee_Colab_T4.ipynb` Cell 7 convergence telemetry from the installed `Val-120`-selected checkpoint (`weights/best_ai_ref.pt`, `18` epochs across `480` train plays / `120` `Val-120` plays). Left: Class-Balanced Focal Loss (`Train Loss` `1.186 → 0.310` min vs. `Val Loss`). Center: Validation Macro-F1, Balanced Accuracy, and Accuracy (`best_metrics` at epoch `11`: `60.00%` `Val-120` Accuracy, `0.5905` Macro-F1; per-class F1 `0.563` / `0.521` / `0.688`). Right: Best `Val-120` `3 × 3` confusion matrix (`[[20, 9, 11], [9, 19, 12], [2, 5, 33]]`, `72/120 = 60.00%`).*

### Figure 1 — Before vs. After Confusion Matrices (`N = 90` Pure-HD Test Set)
![Figure 1: Confusion Matrix Comparison](figures/fig1_confusion_matrix_comparison.png)
> *Row-normalized `3 × 3` confusion matrices on the pure-HD game-disjoint held-out test set (`N = 90` balanced plays across `59` isolated NBA games). Left: Legacy Pre-Fix baseline (`28.9%` accuracy, `0.207` Macro-F1), which predicts `Offensive Foul` on `73/90` plays (`3%` `No Foul` recall). Right: Strict `Val-120`-selected Clean Base VAR Co-Pilot (`+0 Human`, `37.8%` accuracy, `0.365` Macro-F1; `46.7%` on Virgin `New-30`), restoring balanced multi-class predictions (`+75` reaches `41.1%` / `0.409` Macro-F1).*

### Figure 2 — Simulated Reviewer-Pool Progression (`N = 90` Pure-HD)
![Figure 2: Simulated Reviewer Progression](figures/fig2_human_in_the_loop_progression.png)
> *Pure-HD `Test-90` performance from Legacy (`28.9%`) and Clean Base (`+0`, `37.8%`) across `+25` (`41.1%`, tuned in `8.4 s`), `+50` (`40.0%`, `8.8 s`), and `+75` (`41.1%`, `10.4 s`, Macro-F1 `0.409`) pre-labeled disjoint reviewer plays on Apple Silicon MPS.*

### Figure 3 — Modality & Multi-View Architectural Ablation (`N = 90` Pure-HD)
![Figure 3: Architectural Ablation Study](figures/fig3_ablation_study.png)
> *Architectural ablations on pure-HD `Test-90`: `16-D Pose Only` (`36.7%`, F1 `0.336`), `Swin3D-S Visual Single-View` (`30.0%`, F1 `0.239`), `Dual-Stream Single-View No VARS` (`31.1%`, F1 `0.285`), `Dual-Stream + VARS Clean Base (+0)` (`37.8%`, F1 `0.365`), and `Dual-Stream + VARS (+75 Reviewer)` (`41.1%`, F1 `0.409`).*

### Figure 4 — ROC Curves, Whistle-Peak Self-Consistency & Calibration (`N = 90`)
![Figure 4: ROC Curves and Whistle Peak Consistency](figures/fig4_roc_and_calibration.png)
> *Left: Held-out ROC curves for the `Val-120`-selected Clean Base model (`Offensive Foul AUC = 0.589`, `No Foul AUC = 0.539`, `Defensive Foul AUC = 0.479`). Right: Whistle self-consistency vs. tracker impact peak (`0.07 s` MAE, `98.9%` within `±0.5 s`, `100.0%` within `±1.0 s` — self-referenced, no human whistle timestamps) and calibration quality `(1 − ECE) = 80.8%` at `57.0%` mean winning confidence.*

### Figure 5 — Full-HD Per-Clip Stage Latency Breakdown (Apple Silicon MPS)
![Figure 5: Stage Latency Breakdown](figures/fig5_var_latency_speedup.png)
> *Right: Measured full-HD (`720p`/`1080p`) MPS stage latency per `~17 s` clip (`4.85 s` YOLO11s + per-shot RTS Kalman, `1.47 s` 16-D Pose, `0.49 s` Swin3D-S+VARS+TTA = `6.81 s` Test-90 decision+cue; `7.44 s` `960×540` H.264 HUD encode; `15.07 s` directly measured 25-clip mean vs. `14.2 s` summed bar). Left: Workflow bars; note the `~135 s` manual review bar is an unsourced project-brief estimate (public reporting cites roughly `30–45 s` typical NBA Replay Center reviews).*
