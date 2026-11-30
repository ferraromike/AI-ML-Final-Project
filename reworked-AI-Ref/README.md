# Reworked AI Referee Studio (`reworked-AI-Ref`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/rework/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A **Zero-Jump Ball-Focused Spatiotemporal Computer Vision Product** engineered to officiate **strictly on-ball basketball fouls** using:
1. **Basketball-Fine-Tuned `YOLO11s`** (`boris-gans/basketball-yolo11s-detect`, `19.2 MB` — trained on 12 native basketball broadcast classes including `ball_vis_full`, `ball_vis_partial`, `player-in-possession`, `player-shot-block`, and `referee`) + **Persistent Tracklets & Slew-Clamped Camera Smoothing**.
2. **Pretrained `Swin3D-S` Video Vision Transformer** (`49.8M` params, `79.5%` Kinetics-400 Top-1) fused with **`YOLOv11-Pose` 2-Player Contact Mechanics** and a **`16-D` Offense/Defense Role Self-Attention Encoder** (`960-D` fusion).
3. **2-Tab AI Referee Studio Web App (`app.py`)** giving users full live referee controls (Trim, Sensitivity, Charge/Block Balance, Temperature, Slow-Mo, Spotlight/Overlay toggles, Team Swap) **plus interactive browser-based Model Fine-Tuning**.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Full-Scale On-Ball Data + Drive Cache"]
        A1["NBA Official Replay Archive<br/>(All 8 Seasons 2019-27 + Bulk RSS)"]
        A2["NBA Last Two Minute (L2M) Reports<br/>(125+ Games + Archive)"]
        F["Strict Two-Gate On-Ball Filter<br/>(0: No Foul | 1: Defensive Foul | 2: Offensive Foul)"]
        TAR["Google Drive .tar Tube Cache<br/>(Restores 2,000+ Tubes in ~5s)"]
        A1 --> F
        A2 --> F
        F --> TAR
    end

    subgraph S2["Stage 2: Zero-Jump Basketball Lock + Role/Pose"]
        BY["Basketball-Fine-Tuned YOLO11s<br/>(ball_vis_* + player-in-possession + referee)"]
        TR["Outlier Spike Rejector + Slew-Clamped Ball Lock<br/>+ Persistent Tracklets + CIE LAB Jersey Teams"]
        YP["YOLOv11-Pose on 16 Ball-Centered Crops<br/>(16-D Offense/Defense + Wrist/Torso Contact)"]
        BY --> TR --> YP
    end

    subgraph S3["Stage 3 & 4: Swin3D-S Referee + 2-Tab Studio Web App"]
        SW["Pretrained Swin3D-S (768-D)<br/>Colab: (3, 16, 224, 224) BF16/FP16 + TTA<br/>Local-Lite: (3, 16, 112, 112) Universal"]
        RE["4-Head Role + Pose Attention (192-D)<br/>-> 960-D Calibrated Referee Head"]
        UI["2-Tab AI Referee Studio (app.py)<br/>Tab 1: Live Review & Calibration Controls<br/>Tab 2: Interactive Model Fine-Tuning"]
        YP --> SW --> RE --> UI
    end

    TAR --> BY
```

---

## 2. Models Used in the Production Stack

| Component | Model | Parameters / Size | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **Ball & Role Detector** | `boris-gans/basketball-yolo11s-detect` (`basketball_yolo11s.pt`) | `19.2 MB` | Detects 4 basketball visibility states (`ball_vis_full`, `ball_vis_partial`, `ball_vis_visible`, `ball-in-basket`), `player-in-possession` (Offense), `player-shot-block` (Defense), and rejects `referee`. |
| **Pose Contact Extractor** | Ultralytics `yolo11s-pose.pt` (Colab) / `yolo11n-pose.pt` (Local) | `6.2–20 MB` | Extracts wrist-to-arm slap distance, wrist-to-ball distance, torso collision, verticality angle, push-off extension, and landing-zone intrusion across the 16 ball-focused crops. |
| **Primary 3D Action Backbone** | Torchvision **`Swin3D-S`** (`Swin3D_S_Weights.KINETICS400_V1`) | `49.8M` (`79.5%` Kinetics-400) | High-capacity 3D shifted-window Vision Transformer; natively accepts **`224x224` on Colab** AND **`112x112` locally** using the **exact same `.pt` checkpoint**. |
| **Optional Backbones** | `Swin3D-B` (`88.0M`, `81.6%`) & `R(2+1)D-18` (`31.5M`) | Configurable | Selectable via `--backbone-arch`; all legacy `.pt` checkpoints remain auto-detected and backward compatible. |

---

## 3. Quickstart

### A. Train Full-Scale Weights on Google Colab (T4 / L4 / A100)
1. Click **[Open in Colab](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/rework/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)** and select **Runtime -> Change runtime type -> T4 GPU** (also auto-detects L4/A100 `BF16` & doubled batch sizes!).
2. Click **Runtime -> Run all**:
   - Mounts Google Drive to cache `2,000+` multi-angle ball-focused tubes in a single `onball_tubes_cache.tar` archive (reloads in ~5s on future sessions).
   - Trains `Swin3D-S` + `16-D` Role/Pose Encoder and downloads `best_ai_ref_local_lite.pt` to your computer.

### B. Launch the Local 2-Tab AI Referee Studio Web App
Drop `best_ai_ref_local_lite.pt` (or `best_ai_ref.pt`) into `reworked-AI-Ref/weights/` and run:
```bash
./venv/bin/python reworked-AI-Ref/app.py
```
- **Tab 1 (`Review Play & Live Controls`)**: Trim clips, switch `.pt` checkpoints, tune Whistle Sensitivity, Charge/Block Balance, and Temperature, toggle Ball Spotlight / Player Boxes / HUD / `0.5x` Slow-Mo, swap Offense/Defense teams, and save labeled plays to your tuning set.
- **Tab 2 (`Fine-Tune / Train Model`)**: Warm-start or fine-tune the model on custom/scraped plays (`frozen_cached` runs in seconds locally!) and hot-reload your new `.pt` weights into Tab 1.

---

## 4. Documentation
- **[Architecture & Zero-Jump Tracking Math](docs/ARCHITECTURE.md)**
- **[Full-Scale Multi-Angle Data Pipeline & Drive Cache](docs/DATA_PIPELINE.md)**
- **[Colab GPU -> Local Studio Guide](docs/COLAB_AND_LOCAL_GUIDE.md)**
- **[On-Ball Foul Rulebook Criteria](docs/ON_BALL_RULES.md)**
