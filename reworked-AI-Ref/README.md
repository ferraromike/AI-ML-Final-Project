# Reworked AI Referee (`reworked-AI-Ref`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/rework/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A **Ball-Centric Spatiotemporal Computer Vision Pipeline** engineered to officiate **on-ball basketball fouls** using **Ultralytics YOLO** (to follow the basketball and surrounding active players) and a **Pretrained Kinetics-400 `R(2+1)D-18` 3D Convolutional Network**.

Built first for high-throughput mixed-precision training and multi-window inference on a **Google Colab NVIDIA T4 GPU (`colab-t4`)**, while seamlessly scaling down to run on **any local laptop or future device (`local-lite` — CPU, Apple Silicon MPS, or entry-level GPU)** using the **exact same trained weights** with ~4x lower compute and memory.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Fresh Unified On-Ball Scrapers"]
        A1["NBA Official Replay Archive<br/>(Query Feed + Bulk RSS + CDN MP4)"]
        A2["NBA Last Two Minute (L2M) Reports<br/>(JSON/HTML + Referee Video CDN)"]
        F["Strict On-Ball Rule & NLP Filter<br/>(Rejects Off-Ball, Loose-Ball, Screens, GT, OOB)"]
        CSV["data/metadata/onball_plays.csv<br/>(0: No Foul | 1: Defensive Foul | 2: Offensive Foul)"]
        A1 --> F
        A2 --> F
        F --> CSV
    end

    subgraph S2["Stage 2: Follow the Ball (YOLO + 2D Kalman)"]
        V["Broadcast / Replay Video (.mp4)"]
        Y["Ultralytics YOLO<br/>(Sports Ball cls=32 + Court Players cls=0)"]
        K["2D Constant-Velocity Kalman Filter<br/>+ Hand-Gather Occlusion Recovery<br/>+ Camera-Cut Shot Boundaries"]
        T["Stabilized Ball-Centered RGB Tube<br/>Colab T4: (3, 16, 224, 224)<br/>Local-Lite: (3, 16, 112, 112)"]
        V --> Y --> K --> T
    end

    subgraph S3["Stage 3 & 4: Pretrained R(2+1)D-18 AI Referee"]
        R["Pretrained Kinetics-400 R(2+1)D-18<br/>+ AdaptiveAvgPool3d(1,1,1) (512-D)"]
        H["Calibrated 3-Class Referee Head<br/>(LayerNorm + GELU + Temperature Scaling)"]
        O1["Annotated Referee HUD MP4<br/>(Ball Comet Trail + Dynamic Whistle Box)"]
        O2["Local / Colab Web App<br/>(Gradio + Zero-Dep Tornado Fallback)"]
        T --> R --> H
        H --> O1
        H --> O2
    end

    CSV --> V
```

---

## 2. 3-Class On-Ball Referee Taxonomy

This system evaluates **strictly on-ball plays** (drives, jump shots, layup gathers, perimeter ball-handling contests):

| `class_id` | `class_name` | Broadcast HUD Call | Examples Included |
| :---: | :--- | :--- | :--- |
| **`0`** | `no_foul` | `NO FOUL (Legal On-Ball Guarding)` | Legal verticality contest, clean block on ball, marginal/incidental contact (`CNC`, `IC`, `Overturned to No Foul`) |
| **`1`** | `defensive_foul` | `DEFENSIVE ON-BALL FOUL` | Shooting foul on wrist/arm, illegal body-cylinder bump on driver, perimeter reach-in, blocking foul (`CC`, `INC`, `Foul Stands`) |
| **`2`** | `offensive_foul` | `OFFENSIVE ON-BALL FOUL` | Ball-handler charge into set legal defender, player-control foul, off-arm push-off while driving (`Offensive Foul`, `Overturned to Offensive Foul`) |

> **Strictly Excluded Non-On-Ball Plays**: Off-ball / away-from-play grabs, illegal/moving screens, loose-ball & rebounding fouls, goaltending / basket interference, and possession-only out-of-bounds reviews.

---

## 3. Colab T4 vs. Local-Lite Hardware Profiles

Because `R(2+1)D-18` terminates in `AdaptiveAvgPool3d((1, 1, 1))`, spatial feature maps of any resolution collapse cleanly into the same `512-D` motion representation. Consequently, **a model fine-tuned at `224x224` in FP16 on a Colab T4 GPU runs directly without modification at `112x112` on any local CPU/MPS laptop (~4x fewer FLOPs & RAM)**.

| Setting | `colab-t4` (Primary Cloud GPU) | `local-lite` (Universal Local Fallback) |
| :--- | :--- | :--- |
| **Target Hardware** | Google Colab NVIDIA T4 (16 GB VRAM) | Any Laptop / Desktop (`cpu`, Apple `mps`, small `cuda`) |
| **Precision** | Mixed Precision `FP16` (`torch.amp`) | `FP32` (`mps`/`cpu`) + Dynamic `INT8` Linear Quantization on CPU |
| **YOLO Ball Detector** | `yolo11s.pt` @ `960px` (`batch=16`) | `yolo11n.pt` @ `640px` (`batch=4`) |
| **Video Scan Rate** | `12.0 Hz` + Kalman smoothing | `5.0 Hz` + Kalman full-FPS interpolation |
| **Action Tube Shape** | `(3, 16, 224, 224)` | `(3, 16, 112, 112)` *(native Kinetics size, 4x lighter)* |
| **Inference Windows** | `3` contact-weighted temporal crops | `1` peak on-ball contact crop |
| **Training Strategy** | Differential-LR fine-tuning (`layer2..4` + head) | Frozen backbone with disk-cached `512-D` embeddings |
| **Exported Checkpoint** | `weights/best_ai_ref.pt` (~127 MB) | `weights/best_ai_ref_local_lite.pt` (~63 MB FP16 storage) |

---

## 4. Quickstart

### Option A: Google Colab T4 GPU (Recommended for Scraping & Full Training)
1. Open **[AI_Referee_Colab_T4.ipynb](AI_Referee_Colab_T4.ipynb)** in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run cells top-to-bottom to scrape NBA Replay Archive + L2M reports, extract ball-centered tubes, fine-tune `R(2+1)D-18` in FP16, preview annotated HUD videos, and download `weights/best_ai_ref_local_lite.pt` (or auto-mirror to Google Drive).

### Option B: Local Installation & CLI (macOS, Windows, Linux)
```bash
cd reworked-AI-Ref
pip install -r requirements.txt

# Inspect auto-detected hardware profile ('colab-t4' vs 'local-lite')
python -m ai_ref profile

# 1. Scrape fresh on-ball datasets (NBA Replay Archive + L2M Reports)
python scripts/1_scrape_onball_data.py --l2m-games 15 --replay-max-inspect 200 --max-clips 80

# 2. Follow the ball with YOLO & extract ball-centered action tubes
#    (Add --synthetic-demo to generate offline smoke-test tubes without scraping)
python scripts/2_preprocess_ball_tubes.py --profile auto

# 3. Train pretrained R(2+1)D-18 (auto-uses FP16 fine-tuning on T4 or fast cached embeddings locally)
python scripts/3_train_ai_referee.py --profile auto

# 4. Evaluate a basketball video clip & export annotated Referee HUD MP4
python scripts/4_run_referee_inference.py --video data/test/sample_drive.mp4 --profile auto
```

### Option C: Launch the Local / Colab Web App
Drop in any `.mp4` or `.mov` clip from your browser on any device:
```bash
python app.py --port 7860
```
- Uses **Gradio Blocks** when `gradio` is installed (and automatically generates a public share URL on Colab).
- Automatically falls back to a **zero-extra-dependency Tornado HTML5 Web UI** if `gradio` is not installed yet.

---

## 5. Repository Layout & Documentation

```text
reworked-AI-Ref/
├── README.md                          # Project overview, architecture & quickstart
├── AI_Referee_Colab_T4.ipynb          # Turnkey Google Colab T4 GPU notebook
├── app.py                             # Local / Colab Web UI launcher
├── pyproject.toml                     # Installable package & `ai-ref` CLI specification
├── requirements.txt                   # Cross-platform Python dependencies
├── scripts/
│   ├── 1_scrape_onball_data.py        # Fresh NBA Replay Archive + L2M on-ball scraper
│   ├── 2_preprocess_ball_tubes.py     # YOLO ball-tracking & action tube extractor
│   ├── 3_train_ai_referee.py          # Pretrained R(2+1)D-18 trainer (T4 & Local-Lite)
│   └── 4_run_referee_inference.py     # Video refereeing & annotated HUD renderer
├── ai_ref/                            # Core modular Python package
│   ├── constants.py                   # 3-class taxonomy, Kinetics norms & path resolution
│   ├── profiles.py                    # `colab-t4` & `local-lite` hardware profiles
│   ├── scrapers/                      # L2M scraper, Replay scraper & strict on-ball filter
│   ├── tracking/                      # YOLO + 2D Kalman ball follower & ROI cropper
│   ├── data/                          # Preprocessing, dataset & stratified loaders
│   ├── models/                        # `BallCentricR2Plus1DReferee` & quantization helpers
│   ├── training/                      # `MultiClassFocalLoss`, calibration & trainer
│   ├── inference/                     # `AIRefereeEngine` & HUD video exporter
│   ├── ui/                            # Gradio + Tornado fallback web app
│   └── cli.py                         # Unified `python -m ai_ref` CLI
├── docs/
│   ├── ARCHITECTURE.md                # Model, Kalman ball-tracking & math details
│   ├── DATA_PIPELINE.md               # Fresh Replay Archive + L2M scraping & filtering
│   ├── COLAB_AND_LOCAL_GUIDE.md       # Colab T4 training -> Local-Lite deployment guide
│   └── ON_BALL_RULES.md               # NBA Rule 12 on-ball foul definitions & exclusions
├── data/                              # Datasets, isolated test clips & annotated MP4s
├── weights/                           # YOLO detectors & trained R(2+1)D-18 checkpoints
└── tests/
    └── test_pipeline_smoke.py         # Automated end-to-end smoke & unit test suite
```

### Detailed Guides
- **[System Architecture & Math](docs/ARCHITECTURE.md)**
- **[Replay Archive + L2M Data Pipeline](docs/DATA_PIPELINE.md)**
- **[Colab T4 & Local-Lite Workflow Guide](docs/COLAB_AND_LOCAL_GUIDE.md)**
- **[On-Ball Foul Rulebook Criteria](docs/ON_BALL_RULES.md)**
