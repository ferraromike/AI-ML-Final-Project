# AI Referee VAR Co-Pilot Studio (`reworked-AI-Ref`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A **Human-in-the-Loop Video Assistant Referee (VAR) Co-Pilot & Single Ball-Box Multi-View Decision-Support System** built to assist **human replay officials and NBA Coach's Challenge reviews** (never to replace human referees) on **strictly on-ball NBA Rule 12 contests** (`0: No Foul`, `1: Defensive Foul`, `2: Offensive Foul`) across **Normal-RAM (`~12.7 GB`) Google Colab T4 GPUs** and **any local laptop (`local-lite`)**:

> **VAR Co-Pilot Positioning & Pure-HD Single-Shot Results (`N = 90` Game-Disjoint Held-Out Plays across `59` Isolated NBA Games):** All `613` legacy `320×180` SD Replay clips were upgraded to native `1280×720` HD (`0` non-HD clips left anywhere), paired with **per-shot adaptive `ball_box` sizing** and **standardized `960×540` proportional HUD rendering**. The co-pilot cues a candidate whistle frame and Rule 12 breakdown in **`6.81 s`** mean decision time on `Test-90` (`7.64 s` decision / `15.07 s` end-to-end with `960×540` H.264 HUD video across `25` HD `data/test/` clips), with **36 HD human-titled recommended test clips** (`17×1080p + 19×720p`) in Tab 1 and **`8.39–10.38 s`** cached warm-start fine-tuning in Tab 2 (`939` HD tubes across `675` non-test plays). Under strict `Val-120`-only selection (`Base-600` reached **`60.00%` `Val-120` acc**, installing `base_dual_vars_0human`), the installed model reaches **`37.78%` (`34/90`, `+8.89 pp` vs. Legacy `28.89%`, `Macro-F1 = 0.3650` vs. `0.2074`)** and **`46.67%` (`14/30`, `+20.00 pp` vs. Legacy `26.67%`)** on Virgin `New-30` (`+75` reaches **`41.11%` / `0.4086` Macro-F1**, `45.83%` on `data/test/`; directional `p > 0.05` on `N = 90` after removing the SD/HD shortcut). See **[Section 5](#5-single-shot-game-disjoint-benchmark--limitations-n--90-held-out-plays)** and **[`docs/SLIDESHOW_AND_PAPER_DATA.md`](docs/SLIDESHOW_AND_PAPER_DATA.md)**.

1. **Single Clean Ball-Box Visual Output (`boris-gans/basketball-yolo11s-detect`, `19.2 MB`)**:
   - Renders **ONLY ONE smooth per-camera-shot adaptive bounding box around the basketball (`ball_box`)** (`[0.24..0.56]` of frame height across wide court angles vs. baseline zooms) onto a standardized **`960×540` proportional HUD** — zero cluttered full-court player boxes.
   - Under the hood, uses **RTS Constant-Velocity Kalman Smoothing**, **Possession/Action Occlusion Bridging** (`player-in-possession`, `player-jump-shot`, `player-layup-dunk`), **Explicit Referee Suppression** (`referee` IoU filtering), and **ByteTrack-style unclipped player tracklets** with temporal hysteresis so Offense & Defense roles and velocities never swap mid-play.
2. **Confidence-Gated `YOLOv11-Pose` + NBA Rule 12B 3-Phase Role/Contact & Impact-Onset Whistle Encoder**:
   - Enforces keypoint confidence gating (`conf >= 0.30`) inside `ball_box` crops (preventing out-of-frame joint hallucinations), aligns skeletons to tracked Offense & Defense roles, and encodes temporal order via **frame-to-frame velocity (`Δr_t`) + 1D Temporal Convolutions + Sinusoidal Positional Encoding + 4-Head Self-Attention + 3-Phase Temporal Contrast Pooling (`Pre-Contact [0..5]` → `Impact [5..11]` → `Post-Contact [11..16]`)**.
   - Proposes candidate whistle timestamps via **Impact-Onset + `Basketball-YOLO11s` Semantic Action Scoring** (`jump-shot` / `layup-dunk` / `in-possession` / `shot-block`) with Shot-0 live-play broadcast anchoring (suppressing post-cut replay tails and post-shot rebound tangles).
3. **Pretrained `Swin3D-S` (`49.8M`) + Soft-Clamped VARS Multi-View Attention Pooling**:
   - Inspired by **VARS (`SoccerNet-MVFoul`, Held et al., CVPRW 2023/2024)**, aggregates multiple replay camera angles or temporal windows per play via **Soft-Clamped Gated Multi-View Attention** (`2.6 * tanh(scores / 2.6)` preventing single-view one-hot collapse) while executing the 3D backbone only on unmasked views (`x[view_mask]`) to save T4 VRAM.
   - Trained with `shuffle=True` play-level bags + damped Class-Balanced Focal Loss, Gaussian KL whistle supervision, `L2-SP` starting-point regularization, and temperature scaling.
4. **Simplified, Uncluttered `NBA VAR Co-Pilot` Web App (`app.py` — Async Python Tornado + Zero-Build HTML5/CSS3/ES6 JS & `<canvas>`, optional Gradio fallback)**:
   - **Web Framework**: Non-blocking **Python Tornado** HTTP/REST server (`512 MB` upload buffer, byte-range MP4 `<video>` streaming, BLAKE2b upload/tracking caches, background thread-pool GPU execution, Colab iframe proxy) serving a clean, video-first **`NBA VAR Co-Pilot` Single-Page App** with zero Node/Webpack build steps (plus an optional `gradio.Blocks` public-tunnel mode via `--gradio` / `--share`).
   - **Tab 1 (`Play Review`)**: Browse **36 HD-only (`>= 960×540`: `17×1080p + 19×720p`) human-titled recommended held-out test clips** with uniform `16:9` framing, `All | No Foul | Def Foul | Off Foul` filter pills, and 1-click/double-click `Analyze Play` (`25` HD MP4s pre-populated in `data/test/`), adjust **`Whistle Sensitivity`** (`< 0.5 ms` coherent shared calibration) with progressive-disclosure **`Advanced Controls ▾`** (housing bias, temperature, trim, checkpoint, profile, detector, box scale, speed, overlay toggles), step frames or click **`Jump to Whistle`** (`? Keys` hotkey popover), click slim **`Angle 1..5`** camera pills, scrub a single interactive **`<canvas>` Contact & Whistle Timeline**, and pin `Mark Foul [F]` / `Mark Clean [C]` overrides.
   - **Tab 2 (`Fine-Tune Model`)**: Pre-loaded with **`939` clean HD tubes across `675` non-test plays** (`600` Base / `842` tubes + `75` Reviewer / `97` tubes) and backed by `onball_plays.csv` (`8,744` verified non-test plays, `replay_quality="hd"` default), supporting cached warm-start `L2-SP` + Gaussian KL fine-tuning in **`8.39–10.38 s`** locally (`Advanced Training Options ▾` for backbone/mode/LR/gamma/dropout) with automatic Tab 1 hot-reload.

> **Full Technical Architecture, Model Implementation Details, Web Framework Specs & Bibliography**: See the root **[`../README.md`](../README.md)**.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Pre-Seeded On-Ball Manifest + Live NBA Scrapers"]
        SEED["Pre-Seeded onball_plays.csv<br/>(8,744 Verified Non-Test Plays + 90 Held-Out Test Plays)"]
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
        UI["Simplified 2-Tab NBA VAR Co-Pilot (app.py)<br/>Play Review (36 Test Clips) | Fine-Tune Model"]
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
   - Uses pre-seeded `data/metadata/onball_plays.csv` (**`8,744` verified non-test on-ball plays** across all 8 Replay Archive seasons + multi-season L2M reports through Dec 2026, including `606` Offensive Fouls and `1,527` `2026-27` plays, strictly excluding all `90` `test_onball.csv` plays) + live current-season delta scraping, downloading `1,850` 1:1:1 class-balanced & Replay/L2M-interleaved clips (`3,200` on High-RAM).
   - Archives extracted tubes to Google Drive (`onball_tubes_v4_copilot.tar`) and downloads full-precision `best_ai_ref.pt` (plus compact `best_ai_ref_local_lite.pt`).

### B. Run Locally via Web Studio or CLI
```bash
# Launch the 2-Tab AI Referee Studio Web App (http://127.0.0.1:7860)
./venv/bin/python reworked-AI-Ref/app.py

# Batch-evaluate the 25 held-out demo clips in data/test/ (with 540p H.264 HUD rendering)
./venv/bin/python -m ai_ref predict --test-dir

# Evaluate the full 90-play game-disjoint held-out benchmark in data/metadata/test_onball.csv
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

## 5. Single-Shot Game-Disjoint Benchmark & Limitations (`N = 90` Held-Out Plays)

Evaluated once under `single_shot_validation_selected_zero_test_peeking` on **100%-HD footage** (`613/613` `320×180` SD Replay clips upgraded to native `1280×720` HD; `0` non-HD clips remaining) across **`data/metadata/test_onball.csv`** (`N = 90` `1:1:1` balanced plays across **`59` isolated NBA games**; `54 L2M + 36 Replay`) with **`0%` `game_id` overlap** against the **`600`-play / `842`-tube (`200:200:200`) Pure-HD Base Corpus** (`353` games) and **`75`-play / `97`-tube (`25:25:25`) Simulated Reviewer Pool** (`34` games; `939` total HD tubes across `387` non-test games in `data/tubes/`):

| Model / Stage (`N = 90` Pure-HD) | Tab 2 Tune | `Val-120` Acc | `Test-90` 3-Class Acc (95% CI) | Macro-F1 | Binary Foul Acc / AUC | Virgin `New-30` Acc | 24-Clip `data/test/` | Whistle Peak MAE* | Decision (`MPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy Pre-Fix Baseline** | — | — | `28.89%` (`20.5–39.0%`) | `0.2074` | `67.78%` / `0.5694` | `26.67%` | `25.00%` | `2.222s` (`40.0% ≤ ±0.5s`) | `7.313s` (`25.4s` legacy HUD) |
| **16-D Pose Only** *(Ablation)* | — | — | `36.67%` (`27.5–47.0%`) | `0.3359` | `68.89%` / `0.5528` | `40.00%` | `33.33%` | `0.071s` (`98.9% ≤ ±0.5s`) | `6.337s` |
| **`Swin3D-S` Visual Single-View** | — | — | `30.00%` (`21.5–40.1%`) | `0.2393` | `66.67%` / `0.4506` | `30.00%` | `29.17%` | `1.598s` (`35.6% ≤ ±0.5s`) | `6.592s` |
| **Dual-Stream Single-View (No VARS)** | — | — | `31.11%` (`22.5–41.3%`) | `0.2846` | `56.67%` / `0.4250` | `43.33%` | `16.67%` | `1.542s` (`40.0% ≤ ±0.5s`) | `6.607s` |
| **Clean Base (`+0`, Installed Prod)** | `0.00s` | **`60.00%`** | **`37.78%` (`28.5–48.1%`)** | **`0.3650`** | `62.22%` / `0.5389` | **`46.67%`** | `29.17%` | **`0.070s` (`98.9% ≤ ±0.5s`)** | **`6.813s`** (`15.07s` 25-clip HUD) |
| **Sim. Reviewer (`+25` Plays)** | `8.39s` | `57.50%` | **`41.11%` (`31.5–51.4%`)** | `0.4072` | **`65.56%` / `0.5539`** | `43.33%` | **`45.83%`** | `0.071s` (`98.9% ≤ ±0.5s`) | **`6.813s`** |
| **Sim. Reviewer (`+50` Plays)** | `8.83s` | `57.50%` | `40.00%` (`30.5–50.3%`) | `0.3880` | `63.33%` / `0.5367` | `43.33%` | `41.67%` | `0.071s` (`98.9% ≤ ±0.5s`) | **`6.813s`** |
| **Sim. Reviewer (`+75` Plays)** | **`10.38s`** | `56.67%` | **`41.11%` (`31.5–51.4%`)** | **`0.4086`** | `64.44%` / `0.5406` | **`46.67%`** | **`45.83%`** | `0.078s` (`97.8% ≤ ±0.5s`) | **`6.813s`** |

### Key Findings & Honest Limitations
1. **Effect of Removing the `320×180` SD vs. `1080p` HD Shortcut:** Upgrading all `613` `320×180` Replay clips to `1280×720` HD removed a spatial-blur shortcut between Replay and L2M clips while lifting `Base-600` `Val-120` accuracy to **`60.00%`** (installing `base_dual_vars_0human`) and Virgin `New-30` accuracy to **`46.67%` (`+20.00 pp` over Legacy `26.67%`)**. On full `Test-90`, gains over Legacy (`+8.89 pp` at `+0`, McNemar `p = 0.2430`; `+12.22 pp` at `+75`, `p = 0.1352`) and `+75` over `+0` (`p = 0.5488`) are directional and do not reach $p < 0.05$ at `N = 90`.
2. **\*Self-Referenced Whistle Metric vs. Qualitative & Multi-Shot Checks:** No human whistle timestamps exist in NBA metadata; `0.070s` MAE (`98.89% ≤ ±0.5s`, `100.0% ≤ ±1.0s`) measures self-consistency against `BallCentricTracker`'s impact peak, not agreement with real officials. Direct visual inspection verified `0022600196_2132_05.mp4` (`15.62s` replay tail → `9.34s` live Shot 0) and per-shot `ball_box` adaptation across wide/zoom cuts on `960×540` HUD videos.
3. **Residual `Offensive Foul` Camera Skew & Manual-Review Context:** Replay `no_foul` rose `17.7×` (`3 → 53`) and `defensive_foul` is `101:99`, while `offensive_foul` remains `183 Replay : 17 L2M` (IPW-mitigated). Fig. 5's `~135s` manual review bar is an unsourced project-brief estimate (`~30–45s` in public NBA Replay Center reporting).

### Colab Program Output Charts (`AI_Referee_Colab_T4.ipynb` Cells 4, 5 & 7 — 300 DPI)

![Colab Cell 4 — Full Manifest (8,744 Plays) & Downloaded Pure-HD Split (1,340 Clips)](docs/figures/colab_cell4_dataset_split.png)
*Cell 4 (`colab_cell4_dataset_split.png`): Full `onball_plays.csv` manifest (`8,744` verified non-test plays: `3,596` `no_foul`, `4,542` `defensive_foul`, `606` `offensive_foul`) and downloaded pure-HD `data/raw/` split (`1,340` `720p`/`1080p` clips: `679` / `380` / `281`).*

![Colab Cell 5 — 8-Frame Stabilized 1:1 Ball-Box Action-Tube Crop (224x224, f=0..f=14)](docs/figures/colab_cell5_ball_box_tube.png)
*Cell 5 (`colab_cell5_ball_box_tube.png`): `224×224` stabilized `1:1` `ball_box` action-tube crop (`l2m_0022600021_2151_02`, `defensive_foul`, `f=0..f=14`) extracted via `BallCentricTracker` from pure-HD `1080p` footage.*

![Colab Cell 7 — Training & Validation Focal Loss, Macro-F1 / Accuracy Convergence, and Best Val-120 3x3 Confusion Matrix](docs/figures/colab_cell7_training_convergence.png)
*Cell 7 (`colab_cell7_training_convergence.png`): `18`-epoch Class-Balanced Focal Loss, Validation Macro-F1 / Balanced Accuracy / Accuracy convergence (best epoch `11`: `60.00%` `Val-120` Acc, `0.5905` Macro-F1), and Best Validation `3×3` Confusion Matrix `[[20, 9, 11], [9, 19, 12], [2, 5, 33]]` from `weights/best_ai_ref.pt`. (Additional held-out benchmark charts live in [`docs/SLIDESHOW_AND_PAPER_DATA.md`](docs/SLIDESHOW_AND_PAPER_DATA.md).)*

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
