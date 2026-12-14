# AI Referee VAR Co-Pilot Studio (`reworked-AI-Ref`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A **Human-in-the-Loop Video Assistant Referee (VAR) Co-Pilot & Single Ball-Box Multi-View Decision-Support System** built to assist **human replay officials and NBA Coach's Challenge reviews** (never to replace human referees) on **strictly on-ball NBA Rule 12 contests** (`0: No Foul`, `1: Defensive Foul`, `2: Offensive Foul`) across **Normal-RAM (`~12.7 GB`) Google Colab T4 GPUs** and **any local laptop (`local-lite`)**:

> **Core VAR Co-Pilot Thesis:** Manual multi-angle NBA Replay Center and Coach's Challenge reviews average **`~90–180s` (`~135s`)** of game stoppage. Paired with a human replay official or officiating analyst who reviews borderline calls and pins exact foul/non-foul frames in the VAR Studio (`Tab 1` → `Tab 2` cached warm-start fine-tuning in **`5.35–6.08s`** locally), the co-pilot continuously adapts to officiating standards—raising game-disjoint 3-class accuracy from **`33.33%` → `43.33%` (`Macro-F1: 0.2923 → 0.4215`)**, binary foul accuracy from **`66.67%` → `76.67%` (`ROC-AUC: 0.5938 → 0.8063`)**, and whistle-frame precision by **`7.3×` (`3.211s` → `0.440s` MAE; `0.059s` median error)**—while cueing an instant ball-locked multi-angle whistle timestamp in **`7.15s` (`18.9×` faster than manual VAR; `14.53s` with full 540p H.264 HUD video, `9.3×` faster)**. See **[`docs/SLIDESHOW_AND_PAPER_DATA.md`](docs/SLIDESHOW_AND_PAPER_DATA.md)** for full tables, LaTeX equations, and 300-DPI figures.

1. **Single Clean Ball-Box Visual Output (`boris-gans/basketball-yolo11s-detect`, `19.2 MB`)**:
   - Renders **ONLY ONE smooth bounding box around the basketball (`ball_box`)** on output videos — zero cluttered full-court player boxes.
   - Under the hood, uses **RTS Constant-Velocity Kalman Smoothing**, **Possession/Action Occlusion Bridging** (`player-in-possession`, `player-jump-shot`, `player-layup-dunk`), **Explicit Referee Suppression** (`referee` IoU filtering), and **ByteTrack-style unclipped player tracklets** with temporal hysteresis so Offense & Defense roles and velocities never swap mid-play.
2. **Confidence-Gated `YOLOv11-Pose` + Order-Aware `16-D` Role/Contact Encoder**:
   - Enforces keypoint confidence gating (`conf >= 0.30`) inside `ball_box` crops (preventing out-of-frame joint hallucinations), aligns skeletons to tracked Offense & Defense roles, and encodes temporal order via **frame-to-frame velocity (`Δr_t`) + 1D Temporal Convolutions + Sinusoidal Positional Encoding + Contact-Aware Frame Attention Pooling**.
3. **Pretrained `Swin3D-S` (`49.8M`) + VARS Multi-View Gated Attention Pooling**:
   - Inspired by **VARS (`SoccerNet-MVFoul`, Held et al., CVPRW)**, aggregates multiple replay camera angles or temporal windows per play via **Gated Multi-View Attention** while executing the 3D backbone only on unmasked views (`x[view_mask]`) to save T4 VRAM.
   - Trained with `shuffle=True` play-level bags + damped Class-Balanced Focal Loss (eliminating squared oversampling collapse) and calibrated temperature scaling.
4. **2-Tab Human-in-the-Loop VAR Co-Pilot Web App (`app.py` — Async Python Tornado + Zero-Build HTML5/CSS3/ES6 JS & `<canvas>`, optional Gradio fallback)**:
   - **Web Framework**: Non-blocking **Python Tornado** HTTP/REST server (`512 MB` upload buffer, byte-range MP4 `<video>` streaming, BLAKE2b upload/tracking caches, background thread-pool GPU execution, Colab iframe proxy) serving a self-contained **Vanilla HTML5 + CSS3 + ES6 JavaScript + HTML5 `<canvas>` Single-Page App** with zero Node/Webpack build steps (plus an optional `gradio.Blocks` public-tunnel mode via `--gradio` / `--share`).
   - **Tab 1 (`Live VAR Co-Pilot Desk & Replay Review`)**: Upload/drop clips, trim start/end, switch `.pt` checkpoints, adjust Whistle Sensitivity (default `0.65` with `< 0.5 ms` client-side odds & threshold scaling across `[0.25, 0.95]`), Charge/Block Balance, Temperature, Ball Box Size Multiplier, Slow-Mo (`0.5x`), and Ball Box / Spotlight / HUD toggles, **use the Frame-by-Frame Slider to confirm or override calls by pinning exact Foul / Whistle and No-Foul frames**, and save human-verified plays to your active-learning tuning set in `< 1 s`.
   - **Tab 2 (`Active-Learning Model Studio & Fast Fine-Tuner`)**: Expand a balanced multi-hundred-play **Real NBA Base Dataset** from `onball_plays.csv` (`6,195` Replay + `2,517` L2M -> `8,710` deduplicated plays; `511` clean tubes across `431` plays pre-installed in `data/tubes/`), warm-start fine-tune on human official feedback with `L2-SP` + Whistle Frame Gaussian KL loss (`frozen_cached` finishes in **`5.35–6.08s`** locally!), and hot-reload updated checkpoints into Tab 1.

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
| **VARS / SoccerNet-MVFoul** *(Held et al., CVPRW)* | Multi-view soccer VAR using `Swin3D`/`MViT` + **Attention View Aggregation** across replay angles. | Implemented **VARS Gated Multi-View Attention Pooling** (`ViewAttentionAggregator`) over play-grouped camera angles (`OnBallPlayBagDataset`) with masked view execution (`x[view_mask]`) and single-stage damped class balancing. |
| **HoopsRadar / BasketVision / Basketball-SORT** | Fine-tuned basketball YOLO + **Kalman filter + ByteTrack** low-confidence association & possession logic. | Used `Basketball-YOLO11s` semantic classes (`player-in-possession`, `jump-shot`, `layup-dunk`, `shot-block`, `referee`) internally for **Kalman occlusion bridging** and **hysteresis Offense/Defense tracking**, while keeping visual output strictly a **single clean Ball Box**. |
| **SpaceJam & POGARS** *(Pose Action Recognition)* | Confidence-filtered 2D joint sequences + temporal convolutions / positional attention over multi-person interactions. | Enforced **`keypoints.conf >= 0.30` gating** inside `ball_box` crops, role-aligned bipartite skeleton matching, and **explicit temporal velocity + positional encodings** in `OffenseDefenseRoleEncoder`. |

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

## 5. Verified Game-Disjoint Benchmark & VAR Speedup Summary (`N = 60` Held-Out Plays)

Evaluated on **`data/metadata/test_onball.csv`** (`N = 60` strictly `1:1:1` balanced plays across **`29` isolated NBA games** with **`0%` `game_id` overlap** against the `356`-play / `144`-game Base Corpus and `75`-play / `34`-game Human Active-Learning Pool; Apple Silicon `MPS`):

| Model / Progression Stage | Tab 2 Tune Time | 3-Class Acc | Macro-F1 | OvR Macro AUC | Binary Foul Acc | Binary ROC-AUC | Whistle MAE / Median | Decision Latency (`MPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy Pre-Fix Baseline** | — | `33.33%` | `0.2923` | `0.5621` | `66.67%` | `0.5938` | `3.211s` / `2.068s` | `10.812s` (`25.40s` w/ HUD) |
| **16-D Pose Kinematics Only** *(Ablation)* | — | `35.00%` | `0.2032` | `0.5400` | `66.67%` | `0.5700` | `0.388s` / `0.133s` | `6.785s` |
| **`Swin3D-S` Visual Single-View** *(Ablation)* | — | `25.00%` | `0.1821` | `0.5212` | `65.00%` | `0.7275` | `0.040s` / `0.034s` | `7.047s` |
| **Dual-Stream Single-View, No VARS** *(Ablation)* | — | `36.67%` | `0.3530` | `0.5442` | `71.67%` | `0.7350` | `0.122s` / `0.050s` | `7.059s` |
| **Clean Automated Base (`+0` Human, VARS)** | `0.00s` | `35.00%` | `0.3360` | `0.5704` | `71.67%` | `0.7612` | `0.509s` / `0.117s` | **`7.154s`** |
| **VAR Co-Pilot (`+25` Human Plays)** | **`5.35s`** | `40.00%` | `0.3924` | `0.5767` | **`76.67%`** | `0.7775` | `0.497s` / `0.092s` | **`7.154s`** |
| **VAR Co-Pilot (`+50` Human Plays)** | **`5.89s`** | `38.33%` | `0.3857` | `0.6117` | `75.00%` | `0.7988` | **`0.439s`** / `0.092s` | **`7.154s`** |
| **Production VAR Co-Pilot (`+75` Human)** | **`6.08s`** | **`43.33%`** | **`0.4215`** | **`0.6358`** | **`76.67%`** | **`0.8063`** | `0.440s` / **`0.059s`** | **`7.154s` (`18.9×` vs `135s` VAR)** |

- **300-DPI Publication Figures (`docs/figures/`):**
  - [`docs/figures/fig1_confusion_matrix_comparison.png`](docs/figures/fig1_confusion_matrix_comparison.png) — Before (`5%` Legal recall) vs. After (`70%` Legal recall, `43.3%` 3-class acc) `3×3` confusion matrices
  - [`docs/figures/fig2_human_in_the_loop_progression.png`](docs/figures/fig2_human_in_the_loop_progression.png) — Human-in-the-loop `+0 → +25 → +50 → +75` progression (`5.35–6.08s` cached fine-tuning)
  - [`docs/figures/fig3_ablation_study.png`](docs/figures/fig3_ablation_study.png) — 5-way modality & VARS multi-view ablation study
  - [`docs/figures/fig4_roc_and_calibration.png`](docs/figures/fig4_roc_and_calibration.png) — One-vs-Rest & Binary Foul ROC curves (`AUC = 0.8063`) + `7.3×` whistle timing improvement (`86.67%` within `±0.5s`)
  - [`docs/figures/fig5_var_latency_speedup.png`](docs/figures/fig5_var_latency_speedup.png) — `7.15s` decision (`18.9×` faster) & `14.53s` full 540p H.264 HUD video (`9.3×` faster) vs. `~135s` manual NBA VAR reviews

---

## 6. Documentation
- **[Slideshow Deck Blueprint, Paper Tables, LaTeX Equations & 300-DPI Figures](docs/SLIDESHOW_AND_PAPER_DATA.md)**
- **[Architecture, Kalman + Role Tracking & VARS Multi-View Math](docs/ARCHITECTURE.md)**
- **[Normal-RAM Colab T4 -> Local Studio Workflow Guide](docs/COLAB_AND_LOCAL_GUIDE.md)**
- **[Pre-Seeded + Live Multi-Source Data Pipeline](docs/DATA_PIPELINE.md)**
- **[NBA Rule 12 On-Ball Foul Criteria](docs/ON_BALL_RULES.md)**
