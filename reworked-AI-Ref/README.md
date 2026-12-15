# AI Referee VAR Co-Pilot Studio (`reworked-AI-Ref`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A **Human-in-the-Loop Video Assistant Referee (VAR) Co-Pilot & Single Ball-Box Multi-View Decision-Support System** built to assist **human replay officials and NBA Coach's Challenge reviews** (never to replace human referees) on **strictly on-ball NBA Rule 12 contests** (`0: No Foul`, `1: Defensive Foul`, `2: Offensive Foul`) across **Normal-RAM (`~12.7 GB`) Google Colab T4 GPUs** and **any local laptop (`local-lite`)**:

> **VAR Co-Pilot Positioning & Headline Results (Round 2, `N = 60` Game-Disjoint Test Plays):** Designed to assist human replay officials by proposing a calibrated Rule 12 call and cueing a candidate whistle frame in **`6.30 s`** mean decision time on Apple Silicon MPS (`15.44 s` end-to-end with 540p H.264 HUD video on the 10-clip demo pack), with **`5.90–8.56 s`** cached warm-start fine-tuning in Tab 2. On the `N = 60` game-disjoint test set, the Round-2 production checkpoint (`base_dual_vars_0human`, trained on `150:150:150` balanced base plays) reaches **`40.0%` 3-class accuracy (`24/60`, 95% CI `28.6–52.6%`, `Macro-F1 = 0.3977`)** and **`71.7%` binary foul-vs-legal accuracy (`ROC-AUC = 0.6750`)**, recovering `No Foul` recall from `5.0%` (Legacy `33.3%` acc) to `60.0%`. Round 2 vs. Round 1 (`43.3%` at `+75`) is **not statistically significant** (paired McNemar `p = 0.815`), and adding simulated reviewer plays (`+25/+50/+75`) was non-monotonic (`36.7% / 36.7% / 33.3%`). See **[Section 5](#5-game-disjoint-benchmark-summary--limitations-n--60-held-out-plays)** and **[`docs/SLIDESHOW_AND_PAPER_DATA.md`](docs/SLIDESHOW_AND_PAPER_DATA.md)** for full metrics and validity caveats.

1. **Single Clean Ball-Box Visual Output (`boris-gans/basketball-yolo11s-detect`, `19.2 MB`)**:
   - Renders **ONLY ONE smooth bounding box around the basketball (`ball_box`)** on output videos — zero cluttered full-court player boxes.
   - Under the hood, uses **RTS Constant-Velocity Kalman Smoothing**, **Possession/Action Occlusion Bridging** (`player-in-possession`, `player-jump-shot`, `player-layup-dunk`), **Explicit Referee Suppression** (`referee` IoU filtering), and **ByteTrack-style unclipped player tracklets** with temporal hysteresis so Offense & Defense roles and velocities never swap mid-play.
2. **Confidence-Gated `YOLOv11-Pose` + NBA Rule 12B 3-Phase Role/Contact & Impact-Onset Whistle Encoder**:
   - Enforces keypoint confidence gating (`conf >= 0.30`) inside `ball_box` crops (preventing out-of-frame joint hallucinations), aligns skeletons to tracked Offense & Defense roles, and encodes temporal order via **frame-to-frame velocity (`Δr_t`) + 1D Temporal Convolutions + Sinusoidal Positional Encoding + 4-Head Self-Attention + 3-Phase Temporal Contrast Pooling (`Pre-Contact [0..5]` → `Impact [5..11]` → `Post-Contact [11..16]`)**.
   - Proposes candidate whistle timestamps via **Impact-Onset + `Basketball-YOLO11s` Semantic Action Scoring** (`jump-shot` / `layup-dunk` / `in-possession` / `shot-block`) with Shot-0 live-play broadcast anchoring (suppressing post-cut replay tails and post-shot rebound tangles).
3. **Pretrained `Swin3D-S` (`49.8M`) + Soft-Clamped VARS Multi-View Attention Pooling**:
   - Inspired by **VARS (`SoccerNet-MVFoul`, Held et al., CVPRW 2023/2024)**, aggregates multiple replay camera angles or temporal windows per play via **Soft-Clamped Gated Multi-View Attention** (`2.6 * tanh(scores / 2.6)` preventing single-view one-hot collapse) while executing the 3D backbone only on unmasked views (`x[view_mask]`) to save T4 VRAM.
   - Trained with `shuffle=True` play-level bags + damped Class-Balanced Focal Loss, Gaussian KL whistle supervision, `L2-SP` starting-point regularization, and temperature scaling.
4. **NBA Official Replay Center (Secaucus, NJ) / Sony Hawk-Eye Broadcast VARS Console (`app.py` — Async Python Tornado + Zero-Build HTML5/CSS3/ES6 JS & `<canvas>`, optional Gradio fallback)**:
   - **Web Framework**: Non-blocking **Python Tornado** HTTP/REST server (`512 MB` upload buffer, byte-range MP4 `<video>` streaming, BLAKE2b upload/tracking caches, background thread-pool GPU execution, Colab iframe proxy) serving an obsidian-carbon **Secaucus Broadcast VARS Single-Page App** with zero Node/Webpack build steps (plus an optional `gradio.Blocks` public-tunnel mode via `--gradio` / `--share`).
   - **Tab 1 (`[01] LIVE VARS REPLAY CONSOLE`)**: Features a live **60fps SMPTE Timecode (`TC 00:MM:SS:FF`) & 4-digit frame bezel**, **Jog/Shuttle transport (`-10F/-5F/-1F/PLAY-PAUSE/+1F/+5F/+10F`, `0.25x SUPER-SLO`, `JUMP TO WHISTLE IMPACT`) + keyboard hotkeys (`Space`, `←/→`, `Shift+←/→`, `W`, `F`, `C`)**, an interactive **5-Angle `CAM 01..05` VARS Camera Matrix**, a **Multi-Track Hawk-Eye Oscilloscope Timeline** (amber contact area, smoothed crimson whistle signal, cyan closing speed, `CUT` markers), an **Official NBA Rule 12B Verdict Banner (`CALL CONFIRMED / CALL STANDS / MARGINAL`)**, and **`< 0.5 ms` coherent shared client-side calibration** (`P(Foul)` + 3-class bars with zero bar-order paradox).
   - **Tab 2 (`[02] OFFICIAL FINE-TUNE & CALIBRATION LAB`)**: Expand a balanced **Real NBA Base Dataset** from `onball_plays.csv` (`6,195` Replay + `2,517` L2M -> `8,710` deduplicated plays), inspect `Base Tubes` vs. `Official Override Tubes`, warm-start fine-tune on official frame overrides with `L2-SP` + Whistle Frame Gaussian KL loss in seconds locally, and hot-reload updated checkpoints into Tab 1.

> **Full Technical Architecture, Model Implementation Details, Web Framework Specs & Bibliography**: See the root **[`../README.md`](../README.md)**.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Pre-Seeded On-Ball Manifest + Live NBA Scrapers"]
        SEED["Pre-Seeded onball_plays.csv<br/>(8,710 Verified On-Ball Plays Ready Instantly)"]
        A1["NBA Official Replay Archive<br/>(8 Seasons 2019-27 + Bulk RSS)"]
        A2["NBA Last Two Minute (L2M) Reports<br/>(UTF-8 BOM-Safe JSON + CDN)"]
        F["Strict Two-Gate On-Ball Filter<br/>(0: No Foul | 1: Defensive Foul | 2: Offensive Foul)"]
        TAR["Google Drive .tar Tube Cache<br/>(Restores Preprocessed Tubes in ~5s)"]
        SEED --> F
        A1 --> F
        A2 --> F
        F --> TAR
    end

    subgraph S2["Stage 2: Single Ball-Box Lock + Role-Aligned Pose (Normal-RAM Safe)"]
        BY["Basketball-YOLO11s (Streamed Mini-Batches)<br/>Ball Lock + Possession Bridge + Referee Suppression"]
        TR["RTS Kalman Smoother + Unclipped ByteTrack Role MOT<br/>(Renders ONLY 1 Smooth Ball Box on Screen)"]
        YP["Single-Pass Full-Res Cropper + Confidence-Gated YOLOv11-Pose<br/>(16-D Role & Skeletal Contact Sequence)"]
        BY --> TR --> YP
    end

    subgraph S3["Stage 3 & 4: Swin3D-S + VARS Multi-View Referee + Studio UI"]
        SW["Pretrained Swin3D-S (768-D) w/ Masked Views<br/>Colab T4: 224x224 FP16 | Local-Lite: 112x112 Universal"]
        RE["Order-Aware Temporal Role/Pose Encoder (192-D)<br/>(Velocity Δr + 1D Conv + PosEmbed + Frame Attn)"]
        VA["VARS Gated Multi-View Attention Aggregator (960-D)<br/>-> Calibrated 3-Class Referee Head"]
        UI["2-Tab AI Referee Studio (app.py)<br/>Tab 1: Live Review & HUD | Tab 2: Browser Fine-Tuning"]
        YP --> SW
        YP --> RE
        SW --> VA
        RE --> VA
        VA --> UI
    end

    TAR --> BY
```

---

## 2. How Our Design Compares to Similar Tools & Research

| System / Paper | Core Approach | What We Adopted & Improved for Basketball |
| :--- | :--- | :--- |
| **NBA Replay Center (Secaucus, NJ) & Sony Hawk-Eye VAR** | Multi-angle synchronized broadcast replay desk with SMPTE timecode, jog/shuttle transport, and Rule 12B officiating review grades. | Built the 2-tab **Secaucus / Hawk-Eye VARS Console** (`CAM 01..05` VARS matrix, 60fps SMPTE timecode, jog/shuttle hotkeys, multi-track contact/whistle oscilloscope, `CALL CONFIRMED / CALL STANDS / MARGINAL` Rule 12B banner, and `< 0.5 ms` shared calibration). |
| **VARS / X-VARS (`SoccerNet-MVFoul`)** *(Held et al., CVPRW 2023/2024)* | Multi-view soccer VAR using `Swin3D`/`MViT` + **Attention View Aggregation** across replay angles. | Implemented **Soft-Clamped VARS Gated Multi-View Attention Pooling** (`ViewAttentionAggregator`) over play-grouped camera angles (`OnBallPlayBagDataset`) with masked view execution (`x[view_mask]`) and single-stage damped class balancing. |
| **HoopsRadar / BasketVision / Basketball-SORT** | Fine-tuned basketball YOLO + **Kalman filter + ByteTrack** low-confidence association & possession logic. | Used `Basketball-YOLO11s` (`boris-gans/basketball-yolo11s-detect` / `Adit-jain/Basketball-yolo11s`) semantic classes (`player-in-possession`, `jump-shot`, `layup-dunk`, `shot-block`, `referee`) for **Kalman occlusion bridging**, **Impact-Onset whistle localization**, and **hysteresis Offense/Defense tracking**, while rendering **only one clean Ball Box**. |
| **SpaceJam & POGARS** *(Pose Action Recognition)* | Confidence-filtered 2D joint sequences + temporal convolutions / positional attention over multi-person interactions. | Enforced **`keypoints.conf >= 0.30` gating** inside `ball_box` crops (`YOLOv11n-Pose` / `YOLOv11s-Pose`), role-aligned skeleton matching, and **NBA Rule 12B 3-Phase Temporal Contrast (`Pre-Contact → Impact → Post-Contact`)** in `OffenseDefenseRoleEncoder`. |

---

## 3. Normal-RAM (`~12.7 GB`) Colab T4 Hardware Budget

Standard free Google Colab T4 runtimes provide **`~12.7 GB` system RAM**, **2 vCPUs**, and **`15.0 GB` T4 VRAM**. `ai_ref/profiles.py` automatically detects host RAM (including Linux cgroup container limits) and bounds every stage:

| Resource / Stage | Normal-RAM Colab T4 (`~12.7 GB` RAM / `15 GB` VRAM) | High-RAM Colab GPU (`>= 20 GB` RAM) | Local-Lite (`MPS` / `CPU`) |
| :--- | :--- | :--- | :--- |
| **Dataset Scale** | `1,850` balanced clips (`~3,100+` tubes, 1:1:1 class split) | `3,200+` clips (`~5,200+` tubes) | `60–150` clips (or pre-trained `.pt`) |
| **Stage 2 CPU Chunk** | `8` clips double-buffered (`768px @ 10 Hz` -> `< 6.0 GB` host RAM) | `20–24` clips double-buffered (`960px @ 10 Hz`) | `3` clips (`640px @ 6 Hz`) |
| **YOLO / Pose GPU Super-Batch** | **`256` frames / `512` crops (`AutoBackend` FP16 + `NMS`, `~7–9.5 GB` VRAM)** | `256–320` frames / `512–640` crops | `8` frames / `32` crops |
| **Stage 3 VARS Training** | **`batch_size=8` plays × `accum=2` (`22` epochs, `~9–11 GB` T4 VRAM)** | `batch_size=10–14` plays (`22` epochs) | `frozen_cached` (`< 650 MB` RAM, ~5s) |

---

## 4. Quickstart

### A. Train Full-Scale Weights on Google Colab (Normal-RAM T4 Ready)
1. Open **[AI_Referee_Colab_T4.ipynb](AI_Referee_Colab_T4.ipynb)** in Google Colab and select **Runtime -> Change runtime type -> T4 GPU**.
2. Click **Runtime -> Run all**:
   - Uses pre-seeded `data/metadata/onball_plays.csv` (**`8,710` verified on-ball plays** across all 8 Replay Archive seasons + multi-season L2M reports through Dec 2026, including `629` Offensive Fouls and `1,468` `2026-27` plays) + live current-season delta scraping, downloading `1,850` 1:1:1 class-balanced & Replay/L2M-interleaved clips (`3,200` on High-RAM).
   - Archives extracted tubes to Google Drive (`onball_tubes_v4_copilot.tar`) and downloads full-precision `best_ai_ref.pt` (plus compact `best_ai_ref_local_lite.pt`).

### B. Run Locally via Web Studio or CLI
```bash
# Launch the 2-Tab AI Referee Studio Web App (http://127.0.0.1:7860)
./venv/bin/python reworked-AI-Ref/app.py

# Quick-evaluate the 10 demo clips in data/test/ (with H.264 HUD rendering)
./venv/bin/python -m ai_ref predict --test-dir

# Evaluate the full 60-play game-disjoint held-out benchmark in data/metadata/test_onball.csv
./venv/bin/python -m ai_ref predict --full-test --no-render

# Or run the full CLI workflow from reworked-AI-Ref/:
cd reworked-AI-Ref
../venv/bin/python -m ai_ref profile
../venv/bin/python -m ai_ref scrape --seed-only --max-clips 60
../venv/bin/python -m ai_ref preprocess
../venv/bin/python -m ai_ref train --epochs 12
../venv/bin/python -m ai_ref predict --video data/test/celticsfoul.mp4
```

---

## 5. Game-Disjoint Benchmark Summary & Limitations (`N = 60` Held-Out Plays)

Evaluated on **`data/metadata/test_onball.csv`** (`N = 60` `1:1:1` balanced plays across **`29` isolated NBA games** with **`0%` `game_id` overlap** against the Round-2 **`450`-play / `576`-tube (`150:150:150`) Base Corpus** across `228` games and the **`75`-play / `95`-tube (`25:25:25`) Simulated Reviewer Pool** across `34` games; Apple Silicon `MPS`):

| Model / Stage (`N = 60`) | Tab 2 Tune | 3-Class Acc (95% CI) | Macro-F1 | Binary Foul Acc / AUC | Mean Win Conf / ECE | Whistle Self-Consistency MAE* | Decision Latency (`MPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy Pre-Fix Baseline** | — | `33.33%` (`22.7–45.9%`) | `0.2923` | `66.67%` / `0.5938` | `0.4034` / `0.0867` | `3.149s` (`26.7% ≤ ±0.5s`) | `10.812s` (`25.40s` w/ HUD) |
| **Round 1 (`+75` Sim. Reviewer)** | `6.08s` | `43.33%` (`31.6–55.9%`) | `0.4215` | `76.67%` / `0.8063` | `0.4464` / `0.1024` | `2.810s` *(vs R2 ref)* | `7.154s` |
| **R2: 16-D Pose Only** *(Ablation)* | — | `33.33%` | `0.2396` | `68.33%` / `0.6787` | `0.5583` / `0.1916` | `0.183s` (`95.0% ≤ ±0.5s`) | `5.823s` |
| **R2: `Swin3D-S` Visual Single-View** | — | `28.33%` | `0.1879` | `66.67%` / `0.6338` | `0.6206` / `0.3427` | `1.424s` (`45.0% ≤ ±0.5s`) | `6.078s` |
| **R2: Dual-Stream Single-View (No VARS)** | — | `35.00%` | `0.3412` | `63.33%` / `0.6300` | `0.5428` / `0.2095` | `1.478s` (`45.0% ≤ ±0.5s`) | `6.093s` |
| **R2 Production Base (`+0`, Dual + VARS)** | `0.00s` | **`40.00%` (`28.6–52.6%`)** | **`0.3977`** | **`71.67%` / `0.6750`** | **`0.5514` / `0.2181`** | **`0.174s` (`96.7% ≤ ±0.5s`)** | **`6.299s`** (`15.44s` Demo-10 w/ HUD) |
| **R2 Sim. Reviewer (`+25` Plays)** | `5.90s` | `36.67%` (`25.6–49.3%`) | `0.3614` | `70.00%` / `0.6763` | `0.5529` / `0.2362` | `0.174s` (`96.7% ≤ ±0.5s`) | `6.299s` |
| **R2 Sim. Reviewer (`+50` Plays)** | `7.33s` | `36.67%` (`25.6–49.3%`) | `0.3643` | `68.33%` / `0.6763` | `0.5595` / `0.2286` | `0.174s` (`96.7% ≤ ±0.5s`) | `6.299s` |
| **R2 Sim. Reviewer (`+75` Plays)** | `8.56s` | `33.33%` (`22.7–45.9%`) | `0.3243` | `66.67%` / `0.6700` | `0.5607` / `0.2273` | `0.174s` (`96.7% ≤ ±0.5s`) | `6.299s` |

### Limitations & Threats to Validity
1. **No Significant R2 vs. R1 Gain & Test-Set Reuse:** R2 (`40.0%`) vs. R1 (`43.3%`) is not statistically significant (paired McNemar `p = 0.815`), and Stage-3/HITL hyperparameters were iterated while watching `Test-60`, so test scores are optimistically biased until evaluated once on a fresh held-out set.
2. **Non-Monotonic Simulated Reviewer Progression:** The `+25/+50/+75` pool consists of held-out pre-labeled NBA plays simulating reviewer saves (not live human sessions) and did not improve `Test-60` accuracy (`40.0% → 36.7% → 36.7% → 33.3%`); `best_ai_ref.pt` therefore installs the `+0` base model.
3. **\*Self-Referenced Whistle Metric vs. Qualitative Fixes:** No human whistle timestamps exist in `test_onball.csv`; `0.174s` MAE (`96.7%` within `±0.5s`) measures self-consistency against the tracker's own contact peak, not agreement with real officials. Qualitative whistle fixes were verified directly: `0022600196_2132_05.mp4` moved from `15.62s` (post-cut replay tail) to `9.34s` (live Shot 0), VARS one-hot collapse was eliminated, and visual checks on 3 demo clips land on live on-ball contact.
4. **Camera-Source / Class Confound & Over-Confidence:** Base plays correlate camera type with class (`No Foul` `147/150` L2M vs. `Offensive Foul` `134/150` Replay); inverse-propensity reweighting (IPW) mitigates but does not eliminate this shortcut. Winning confidence rose (`0.403 → 0.551`), increasing over-confidence (`ECE = 0.2181`).

- **300-DPI Figures (`docs/figures/`):** [`fig1_confusion_matrix_comparison.png`](docs/figures/fig1_confusion_matrix_comparison.png) · [`fig2_human_in_the_loop_progression.png`](docs/figures/fig2_human_in_the_loop_progression.png) · [`fig3_ablation_study.png`](docs/figures/fig3_ablation_study.png) · [`fig4_roc_and_calibration.png`](docs/figures/fig4_roc_and_calibration.png) · [`fig5_var_latency_speedup.png`](docs/figures/fig5_var_latency_speedup.png) *(note: Fig. 5's `~135s` manual review bar is an unsourced brief estimate; public reporting cites roughly `30–45s` typical NBA Replay Center reviews)*.

---

## 6. Documentation & Core Resources
- **[Slideshow Deck Blueprint, Paper Tables, LaTeX Equations & 300-DPI Figures](docs/SLIDESHOW_AND_PAPER_DATA.md)**
- **[Architecture, Kalman + Role Tracking & VARS Multi-View Math](docs/ARCHITECTURE.md)**
- **[Normal-RAM Colab T4 -> Local Studio Workflow Guide](docs/COLAB_AND_LOCAL_GUIDE.md)**
- **[Pre-Seeded + Live Multi-Source Data Pipeline](docs/DATA_PIPELINE.md)**
- **[NBA Rule 12 On-Ball Foul Criteria](docs/ON_BALL_RULES.md)**

### Key External Datasets, Officiating Standards & Pretrained Models
- **NBA Official Replay Center (Secaucus, NJ) & Video Rulebook**: [official.nba.com/replay](https://official.nba.com/replay/) · [official.nba.com/archive](https://official.nba.com/archive/) · [official.nba.com/rule-no-12-fouls-and-penalties](https://official.nba.com/rule-no-12-fouls-and-penalties/) · [videorulebook.nba.com](https://videorulebook.nba.com/)
- **NBA Last Two Minute (L2M) Officiating Reports (`stats.nba.com` / `official.nba.com`)**: [official.nba.com/2026-27-nba-officiating-last-two-minute-reports](https://official.nba.com/2026-27-nba-officiating-last-two-minute-reports/)
- **Sony Hawk-Eye Synchronized Multi-Angle Basketball Replay Workflow**: [hawkeyeinnovations.com/sports/basketball](https://www.hawkeyeinnovations.com/sports/basketball)
- **Pretrained Weights & Backbones**: `Basketball-YOLO11s` ([boris-gans/basketball-yolo11s-detect](https://huggingface.co/boris-gans/basketball-yolo11s-detect) · [Adit-jain/Basketball-yolo11s](https://huggingface.co/Adit-jain/Basketball-yolo11s)), Ultralytics `YOLOv11n-Pose` / `YOLOv11s-Pose` ([github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)), Torchvision `Swin3D-S` (*Kinetics-400*, Liu et al. CVPR 2022) & `R(2+1)D-18` (Tran et al. CVPR 2018), `SoccerNet-MVFoul` VARS / X-VARS (Held et al. CVPRW 2023/2024), `L2-SP` (Xuhong et al. ICML 2018), Focal Loss (Lin et al. ICCV 2017), and Temperature Calibration (Guo et al. ICML 2017).
