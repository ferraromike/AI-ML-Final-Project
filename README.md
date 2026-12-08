# AI Basketball Referee: Ball-Centric Multi-View Foul Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Swin3D--S%20%2B%20VARS-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv11](https://img.shields.io/badge/Ultralytics-Basketball--YOLO11s%20%2B%20Pose-00FFFF)
![Web Studio](https://img.shields.io/badge/VAR%20Studio-Tornado%20%2B%20HTML5%20Canvas-0F172A)

An end-to-end **Computer Vision, Pose Biomechanics, and Video Assistant Referee (VAR)** system that watches NBA broadcast clips, **pinpoints the exact frame of illegal contact**, and classifies **on-ball plays** into three official NBA Rule 12 outcomes:
- **`0: No Foul`** — Legal guarding position, vertical contest, clean block/strip, or incidental contact
- **`1: Defensive Foul`** — Reach-in, shooting wrist/arm slap, lateral blocking foul, or landing-space undercut
- **`2: Offensive Foul`** — Player-control charge through a set defender or off-arm push-off

> [!IMPORTANT]
> **One Clean Ball Box on Screen:** Output videos draw **only one smooth bounding box (`ball_box`) locked onto the basketball**—never cluttering the broadcast with 10 player boxes—while Offense/Defense tracking and 2D pose mechanics run under the hood.

---

## Table of Contents

1. [The Problem & Our Solution](#1-the-problem--our-solution)
2. [How the 4-Stage Pipeline Connects](#2-how-the-4-stage-pipeline-connects)
3. [Inside the Models — What Each Part Does](#3-inside-the-models--what-each-part-does)
   - [3.1 Basketball-YOLO11s: Court & Ball Detection](#31-basketball-yolo11s-court--ball-detection)
   - [3.2 Kalman Smoother & ByteTrack: Ball Lock & Player Roles](#32-kalman-smoother--bytetrack-ball-lock--player-roles)
   - [3.3 YOLOv11-Pose: 16-D Body & Contact Mechanics](#33-yolov11-pose-16-d-body--contact-mechanics)
   - [3.4 Swin3D-S: 3D Video Action Backbone](#34-swin3d-s-3d-video-action-backbone)
   - [3.5 Role Encoder & Whistle-Frame Localizer](#35-role-encoder--whistle-frame-localizer)
   - [3.6 VARS Multi-View Attention & Final Decision](#36-vars-multi-view-attention--final-decision)
   - [3.7 How the System Is Trained](#37-how-the-system-is-trained)
4. [Interactive Broadcast VAR Web Studio](#4-interactive-broadcast-var-web-studio)
5. [Project Layout, Hardware & Quickstart](#5-project-layout-hardware--quickstart)
6. [Data Sources, Pretrained Weights & References](#6-data-sources-pretrained-weights--references)

---

## 1. The Problem & Our Solution

### Why Standard Full-Court Video Models Fail

NBA broadcast footage (`1280×720`) shows 10 players, 3 referees, fans, court logos, and fast camera cuts. Feeding the entire court directly into a 3D video classifier struggles for three reasons:

1. **Tiny Signal Area:** The ball-handler collision takes up **`< 8%` of the frame**, so subtle wrist slaps and push-offs get lost.
2. **Background Shortcuts:** Models memorize jersey colors, arena floors, and TV scorebugs instead of actual contact physics.
3. **Who Initiated Contact?** Standard object boxes swap player IDs mid-collision, losing whether the defender was set *before* the drive (Charge) or slid in *late* (Block).

### How Our System Solves It

| Challenge | Our Design |
| :--- | :--- |
| **Court Clutter** | Crop a **single `1:1` action window around the basketball** so 100% of visual resolution focuses on the on-ball contest. |
| **Visuals + Physics** | Combine a **3D Video Transformer (`Swin3D-S`)** for visual contact cues with **17-keypoint Pose Kinematics** for body mechanics. |
| **Order & Timing** | Track persistent **Offense vs. Defense roles** across time and predict **both the foul call and the exact whistle frame**. |
| **Multiple Angles** | Pool multiple replay camera angles or contact windows using **VARS Gated Attention**, automatically down-weighting blocked views. |
| **Cloud → Laptop** | Train on **free Google Colab T4 GPUs** (`224×224`) and run or fine-tune the exact same checkpoint on **any laptop** (`112×112`). |

---

## 2. How the 4-Stage Pipeline Connects

The project is organized as a 4-stage pipeline that connects **official NBA video curation** all the way to an **interactive active-learning Web Studio**:

```mermaid
flowchart TD
    subgraph S1["Stage 1: Official NBA Data Curation"]
        SRC["NBA Replay Archive + Last Two Minute Reports (8,033 On-Ball Plays)"]
        FILT["Rule 12 Filter (Removes Off-Ball, Screens, and Rebound Plays)"]
        CLIPS["Balanced 3-Class MP4 Clips + Isolated Held-Out Test Set"]
        SRC --> FILT --> CLIPS
    end

    subgraph S2["Stage 2: Ball Tracking and Pose Extraction"]
        YOLO["Model 1: Basketball-YOLO11s (Finds Ball, Actions, and Referees)"]
        TRACK["Model 2: RTS Kalman Smoother + ByteTrack (Smooth Ball Box + Offense/Defense IDs)"]
        POSE["Model 3: YOLOv11-Pose (16-Frame Cropped Video + 16-D Contact Physics)"]
        CLIPS --> YOLO --> TRACK --> POSE
    end

    subgraph S3["Stage 3: Multi-View Neural Referee"]
        VIS["Model 4: Swin3D-S 3D Video Backbone (768-D Visual Features)"]
        KIN["Model 5: Temporal Role Encoder (192-D Physics + Whistle Timing)"]
        VARS["Model 6: VARS Multi-View Attention + Calibrated 3-Class Head"]
        POSE --> VIS
        POSE --> KIN
        VIS --> VARS
        KIN --> VARS
    end

    subgraph S4["Stage 4: Broadcast VAR Web Studio"]
        TAB1["Tab 1: Live VAR Video Review + Frame-by-Frame Whistle Slider"]
        TAB2["Tab 2: Fast Model Fine-Tuning (3 to 6s Locally)"]
        VARS --> TAB1
    end

    TAB1 -.->|"Save User-Pinned Foul and No-Foul Frames"| POSE
    TAB2 -.->|"Fine-Tune and Hot-Reload Weights"| VARS
```

### What Moves Between Stages

| Stage | Input | What Happens | Output |
| :--- | :--- | :--- | :--- |
| **1. Data Curation** | `official.nba.com` archives | Scrapes & filters verified Rule 12 on-ball plays (`8,033` plays in [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv)). | Labeled `.mp4` clips (`No Foul`, `Defensive`, `Offensive`). |
| **2. Tracking & Pose** | Raw `.mp4` broadcast clip | Locks a smooth `ball_box` onto the ball, tracks Carrier vs. Defender, and extracts pose joints. | Compact `.pt` action tubes (`16` cropped RGB frames + `16×16` pose features). |
| **3. Neural Referee** | `1` to `V` views of a play | Fuses 3D video features (`768-D`) + pose dynamics (`192-D`) across views via VARS attention. | Calibrated 3-class probabilities + exact `whistle_frame_idx`. |
| **4. VAR Web Studio** | User clip or sample play | Renders the single Ball-Box broadcast HUD video and lets users pin whistle frames to re-tune. | Annotated H.264 `.mp4` + updated `.pt` model checkpoints. |

---

## 3. Inside the Models — What Each Part Does

All modeling code lives inside [`reworked-AI-Ref/ai_ref/`](reworked-AI-Ref/ai_ref/). Every play view passes through **two parallel streams**—one watching pixels, one measuring body mechanics—before fusing into a single officiating ruling:

```mermaid
flowchart LR
    subgraph INPUTS["Inputs per Camera View / Window"]
        RGB["Cropped Ball-Box Video (16 Frames)"]
        POSE["2-Player Pose Sequence (16 Frames x 16 Features)"]
    end

    subgraph STREAMS["Parallel Visual + Physics Streams"]
        SWIN["Swin3D-S Video Transformer (768-D)"]
        ROLE["Temporal Role and Pose Encoder (192-D)"]
        WHISTLE["Per-Frame Whistle Scorer (16 Frame Scores)"]
        RGB --> SWIN
        POSE --> ROLE
        ROLE --> WHISTLE
    end

    subgraph DECISION["Multi-View Fusion and Ruling"]
        FUSE["Combined View Representation (960-D)"]
        ATTN["VARS Multi-View Attention Pooling"]
        CALL["Calibrated 3-Class Foul Ruling"]
        TIME["Exact Whistle Frame"]
        SWIN --> FUSE
        ROLE --> FUSE
        FUSE --> ATTN
        ATTN --> CALL
        ATTN --> TIME
        WHISTLE --> TIME
    end
```

---

### 3.1 `Basketball-YOLO11s`: Court & Ball Detection

- **Code:** [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py) · **Weights:** [`boris-gans/basketball-yolo11s-detect`](https://huggingface.co/boris-gans/basketball-yolo11s-detect)
- **Why We Need It:** Generic object detectors often lose the basketball when it blurs during a fast dribble or disappears against a player's jersey.
- **How It Works:**
  - Detects **10 basketball-specific classes**: `ball`, `rim`, `referee`, `player`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `player-dribble`, and `number`.
  - **Referee Filtering:** Automatically ignores any person overlapping a detected `referee` so officials on the sideline never trigger false contact scores.
  - **Clean Broadcast Output:** Only the smoothed basketball region (`ball_box`) is drawn on the final video; player and action boxes stay strictly internal.

---

### 3.2 Kalman Smoother & ByteTrack: Ball Lock & Player Roles

- **Code:** [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **Why We Need It:** On drives to the basket, defenders wrap both arms around the ball for 10–15 frames, hiding it from the camera. Meanwhile, colliding players overlap heavily, causing naive trackers to swap who is on Offense and who is on Defense.
- **How It Works:**
  - **Camera-Cut Awareness:** Detects replay angle cuts via color-histogram shifts so tracking resets cleanly between camera angles.
  - **Possession Bridging & RTS Kalman Smoothing:** When the ball is briefly hidden in a scrum, the tracker bridges the gap using the active ball-handler's upper-torso position, then runs a **Forward-Backward Rauch-Tung-Striebel (RTS) Kalman Smoother** so the `ball_box` glides without jitter.
  - **Persistent Offense vs. Defense IDs:** Tracks full player bodies with **ByteTrack** and uses action cues (`in-possession` / `shot` vs. `shot-block`) plus temporal hysteresis so Ball-Carrier and Defender identities never flip mid-collision.
  - **Multi-Peak Window Selection:** Picks candidate 16-frame windows around *every* distinct contact spike in a clip—not just the biggest pile-up at the end—so an early reach-in foul is never overshadowed by a later rebound.

---

### 3.3 `YOLOv11-Pose`: 16-D Body & Contact Mechanics

- **Code:** [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **Why We Need It:** NBA Rule 12 depends on *geometry and timing*—was the defender stationary, vertical, touching the ball, or slapping the shooter's wrist?
- **How It Works:** Runs `YOLOv11-Pose` inside each cropped `ball_box`, filters out low-confidence or out-of-frame joints (`conf < 0.30`), matches skeletons to the tracked **Offense** and **Defense** players, and computes **16 physical features per frame** across four officiating categories:

| Category | Features (`16-D` Total) | Officiating Question Answered |
| :--- | :--- | :--- |
| **1. Congestion & Ball Visibility** *(Dims 0–3)* | Bodies in box, ball visibility, Offense/Defense box overlap, torso closeness | Is this an isolated contest or a tight wrap-up scrum? |
| **2. Speed & Charge / Block Momentum** *(Dims 4–9)* | Carrier speed, defender speed, closing speed, **defender stationarity**, direct-drive angle, **lateral slide ratio** | Was the defender **already set** (`Offensive Charge`) or **sliding laterally** into the driver (`Defensive Block`)? |
| **3. Hand-on-Arm vs. Hand-on-Ball** *(Dims 10–11)* | Defender wrist-to-shooter-arm distance vs. defender wrist-to-ball distance | Did the defender slap the **wrist/forearm** (`Defensive Foul`) or get **all ball** (`No Foul` clean block/strip)? |
| **4. Verticality, Push-Off & Landing** *(Dims 12–15)* | Cylinder invasion, **vertical torso angle**, **off-arm extension**, **under-shooter foot intrusion** | Did the defender jump straight up (`No Foul`), lean in / undercut (`Defensive Foul`), or did the dribbler push off (`Offensive Foul`)? |

---

### 3.4 `Swin3D-S`: 3D Video Action Backbone

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) · **Weights:** Kinetics-400 Pretrained `Swin3D-S` (`49.8M` params; `R(2+1)D-18` also supported)
- **Why We Need It:** 2D stick-figure skeletons alone cannot see jersey tugs, forearm hooks, ball deflections, or subtle body recoil.
- **How It Works:**
  - Processes the 16-frame cropped RGB video tube into a rich **`768-D` 3D spatiotemporal embedding**.
  - **Train in the Cloud, Run on Any Laptop:** Because 3D Swin Transformers pool local 3D attention windows into a fixed `768-D` vector, **the exact same checkpoint trained at `224×224` on a Colab GPU loads and runs at `112×112` on a laptop** without changing weights.
  - **VRAM-Efficient Masked Execution:** Skips padded/empty camera views before running the 3D backbone, saving `~30%` GPU memory on multi-angle batches.

---

### 3.5 Role Encoder & Whistle-Frame Localizer

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`OffenseDefenseRoleEncoder`)
- **Why We Need It:** Knowing *what* contact occurred isn't enough—a referee must know **the order of events** and **the exact frame to blow the whistle**.
- **How It Works:**
  - Computes frame-to-frame velocities ($\Delta \mathbf{r}_t$) across the 16-frame pose sequence and passes them through a **1D Convolution + Positional Encoding + 4-Head Temporal Self-Attention** stack to produce a **`192-D` order-aware physics embedding**.
  - **Learned Whistle Scorer:** Outputs 16 per-frame whistle scores per window so the model learns *which exact frame* contains the foul—preventing late whistles on post-play tangles.

---

### 3.6 VARS Multi-View Attention & Final Decision

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) and [`ai_ref/inference/referee.py`](reworked-AI-Ref/ai_ref/inference/referee.py)
- **Why We Need It:** In multi-angle NBA replays, one camera angle often has a player's back blocking the view while another angle shows the wrist slap clearly. Averaging all views equally washes out the decisive angle.
- **How It Works:**
  - **VARS Gated Attention Pooling:** Inspired by *VARS* (Held et al., CVPRW 2023), each view's combined `960-D` vector (`768-D` visual + `192-D` physics) is scored by a learned attention gate $\alpha_v$ so clear, unobstructed angles dominate the play representation ($\mathbf{z}_{\text{play}} = \sum_{v=1}^{V} \alpha_v \mathbf{z}_v$).
  - **Calibrated Decision & Whistle Timestamp:** A 2-layer decision head classifies $\mathbf{z}_{\text{play}}$ into temperature-calibrated probabilities (`No Foul`, `Defensive Foul`, `Offensive Foul`), while the highest-scoring foul window and learned frame scorer pinpoint the exact `whistle_frame_idx`.

---

### 3.7 How the System Is Trained

- **Code:** [`ai_ref/training/losses.py`](reworked-AI-Ref/ai_ref/training/losses.py) and [`ai_ref/training/trainer.py`](reworked-AI-Ref/ai_ref/training/trainer.py)

Training optimizes three complementary goals simultaneously:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}} + 0.28\,\mathcal{L}_{\text{WhistleKL}} + \frac{\lambda_{\text{L2-SP}}}{2}\lVert \boldsymbol{\theta} - \boldsymbol{\theta}_0 \rVert_2^2
$$

1. **Class-Balanced Focal Loss** ($\mathcal{L}_{\text{Focal}}$): Balances rarer `Offensive Fouls` against common `Defensive Fouls` and focuses gradient updates on hard, borderline calls (with `2.5×` priority on user-labeled clips).
2. **Whistle Timing Loss** ($\mathcal{L}_{\text{WhistleKL}}$): Trains the per-frame scorer to peak sharply around the true foul frame and stay flat during clean legal defense.
3. **Knowledge-Preserving Regularization** (`L2-SP`): Anchors weights gently toward the pretrained checkpoint during Web Studio fine-tuning so teaching the AI a few new plays never causes it to forget prior NBA knowledge.

---

## 4. Interactive Broadcast VAR Web Studio

Launching [`reworked-AI-Ref/app.py`](reworked-AI-Ref/app.py) starts a zero-build **2-Tab Broadcast VAR Web Studio** (powered by an async Python Tornado server and HTML5 `<canvas>` UI—100% offline-capable with zero Node/Webpack steps):

```mermaid
sequenceDiagram
    actor User as User / Referee
    participant UI as VAR Web Studio (Browser)
    participant Server as Tornado Backend
    participant AI as AI Referee Engine

    User->>UI: Pick a sample play or drop an MP4 clip
    User->>UI: Click "Review Play with AI Referee"
    UI->>Server: POST /api/evaluate
    Server->>AI: Track ball, extract pose, and run Swin3D-S + VARS
    AI-->>UI: 3-Class Ruling + Whistle Timestamp + Single Ball-Box HUD Video
    User->>UI: Adjust Sensitivity or Charge/Block sliders
    Note over UI: Instant browser recalibration (under 0.5 ms, no server wait)
    User->>UI: Scrub Frame Slider to pin exact Foul and No-Foul frames
    UI->>Server: POST /api/add_sample (saves training tubes in under 1s)
    User->>UI: Click Fine-Tune in Tab 2
    Server->>AI: Warm-start fine-tune and hot-reload updated model into Tab 1
```

### What You Can Do in the 2 Tabs

- **Tab 1 — Live VAR Play Review & Whistle Teaching:**
  - **Broadcast VAR Video & Timeline:** Watch the rendered video (dimmed court spotlighting a **single smooth Ball Box**, gold ball trail, top-left VAR scorebug, and whistle pulse) alongside a synchronized side-by-side raw view and interactive contact/whistle timeline.
  - **Instant Slider Tuning (`< 0.5 ms`):** Drag *Whistle Sensitivity*, *Charge ↔ Block Balance*, or *Temperature* to recalibrate probabilities live in the browser without re-running the neural network.
  - **Frame-by-Frame Whistle Correction:** If the model called the right foul but blew the whistle on a later rebound instead of an earlier reach-in, scrub the **Frame Slider** (`-5f / -1f / +1f / +5f`) to click **`Mark Foul Here`** (and mark the mistimed whistle as **`No-Foul`**) to save supervision tubes in `< 1 s`.
- **Tab 2 — Model Studio & Fast Fine-Tuner:**
  - **Real NBA Base Dataset Builder:** Expand your local tuning set with hundreds of balanced real NBA clips from `onball_plays.csv` in the background.
  - **3–6 Second Local Fine-Tuning:** Precomputes and caches `Swin3D-S` visual embeddings once (`backbone_embeddings_cache.pt`), allowing a standard laptop to fine-tune the physics encoder, VARS attention, and decision head across **500+ NBA tubes in `~3–6 seconds`**, complete with live Loss/F1 charts, a `3×3` confusion matrix, and instant Tab 1 hot-reload.

---

## 5. Project Layout, Hardware & Quickstart

### Directory Overview

```text
AI-ML-Final-Project/
├── README.md                                 # Project overview & slide reference (this file)
├── reworked-AI-Ref/                          # Main AI Referee v2 pipeline & Web Studio
│   ├── AI_Referee_Colab_T4.ipynb             # Full-scale Google Colab T4 training notebook
│   ├── app.py                                # 2-Tab Broadcast VAR Web Studio launcher
│   ├── requirements.txt                      # Python dependencies
│   ├── ai_ref/
│   │   ├── scrapers/                         # NBA Replay Archive & L2M scrapers + Rule 12 filter
│   │   ├── tracking/ball_tracker.py          # Basketball-YOLO11s + Kalman + ByteTrack + Pose 16-D
│   │   ├── data/                             # GPU batch preprocessor & multi-view PlayBag dataset
│   │   ├── models/r2plus1d_referee.py        # Swin3D-S + RoleEncoder + Whistle Scorer + VARS Head
│   │   ├── training/                         # Focal + Whistle KL + L2-SP trainer & calibration
│   │   ├── inference/referee.py              # AIRefereeEngine & H.264 single Ball-Box HUD renderer
│   │   └── ui/web_app.py                     # Async Tornado server & zero-build VAR Studio UI
│   ├── docs/                                 # Deep-dive math, data pipeline, Rule 12 & Colab guides
│   ├── tests/test_pipeline_smoke.py          # Automated unit & live HTTP integration tests
│   ├── weights/                              # YOLO11s & trained AI Referee checkpoints (.pt)
│   └── data/                                 # onball_plays.csv, raw MP4s, .pt tubes & isolated test/
└── discord-bot/                              # Team engineering assistant bot ("Fred")
```

### Auto-Detected Hardware Profiles

[`ai_ref/profiles.py`](reworked-AI-Ref/ai_ref/profiles.py) automatically adapts batch sizes and crop resolutions to your machine so free Colab instances and laptops never run out of memory:

| Setting | Cloud Training (`colab-t4`, `~12.7 GB` RAM / `15 GB` T4) | Local Laptop (`local-lite`, Apple Silicon `MPS` / `CPU`) |
| :--- | :--- | :--- |
| **Dataset Scale** | `1,850` balanced NBA clips (`3,200+` on High-RAM GPUs) | `60–600` clips locally (or run pre-trained `.pt` directly) |
| **Models & Crop Size** | `Basketball-YOLO11s` + `YOLOv11s-Pose` @ `224×224` tubes | `Basketball-YOLO11s` + `YOLOv11n-Pose` @ `112×112` tubes |
| **Training Mode** | Unfreezes `Swin3D-S` Stages 3–4 + top heads (`22` epochs) | Cached-backbone fast fine-tuning (`~3–6 s` for 500+ tubes) |
| **Checkpoint Sharing** | Exports `best_ai_ref.pt` (FP32) + `local_lite.pt` (FP16) | Loads Colab `224×224` checkpoints natively with zero edits |

### Quickstart

```bash
# 1. Set up virtual environment & install dependencies
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r reworked-AI-Ref/requirements.txt

# 2. Launch the 2-Tab Broadcast VAR Web Studio (http://127.0.0.1:7860)
python reworked-AI-Ref/app.py

# 3. Optional CLI commands (from reworked-AI-Ref/)
cd reworked-AI-Ref
python -m ai_ref profile                          # Inspect detected hardware profile
python -m ai_ref predict --test-dir               # Evaluate held-out clips in data/test/
python -m unittest tests/test_pipeline_smoke.py   # Run automated test suite
```

> [!TIP]
> **Train Full-Scale Weights in the Cloud:** Open [`reworked-AI-Ref/AI_Referee_Colab_T4.ipynb`](reworked-AI-Ref/AI_Referee_Colab_T4.ipynb) in Google Colab (**Runtime → T4 GPU → Run all**), then drop the downloaded `best_ai_ref.pt` into `reworked-AI-Ref/weights/`. For deeper mathematical derivations, see [`docs/ARCHITECTURE.md`](reworked-AI-Ref/docs/ARCHITECTURE.md), [`docs/DATA_PIPELINE.md`](reworked-AI-Ref/docs/DATA_PIPELINE.md), [`docs/ON_BALL_RULES.md`](reworked-AI-Ref/docs/ON_BALL_RULES.md), and [`docs/COLAB_AND_LOCAL_GUIDE.md`](reworked-AI-Ref/docs/COLAB_AND_LOCAL_GUIDE.md).

---

## 6. Data Sources, Pretrained Weights & References

### Official NBA Data & Rules
1. **NBA Official Replay Center Archive** (2019–2026 multi-angle review clips & rulings): [official.nba.com/archive](https://official.nba.com/archive/)
2. **NBA Last Two Minute (L2M) Officiating Reports** (`CC`, `CNC`, `INC`, `IC` play audits & CDN video): [official.nba.com/2025-26-nba-officiating-last-two-minute-reports](https://official.nba.com/2025-26-nba-officiating-last-two-minute-reports/)
3. **NBA Official Rulebook — Rule 12 (Fouls & Penalties / Block-Charge & Verticality)**: [official.nba.com/rule-no-12-fouls-and-penalties](https://official.nba.com/rule-no-12-fouls-and-penalties/)

### Pretrained Checkpoints
4. **Basketball-YOLO11s (`boris-gans/basketball-yolo11s-detect`)** — 10-class basketball detector: [huggingface.co/boris-gans/basketball-yolo11s-detect](https://huggingface.co/boris-gans/basketball-yolo11s-detect)
5. **Ultralytics YOLOv11 & YOLOv11-Pose** — Object detection & 17-keypoint human pose: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
6. **Torchvision `Swin3D-S` & `R(2+1)D-18` (`KINETICS400_V1`)** — Pretrained 3D video backbones: [pytorch.org/vision/stable/models.html](https://pytorch.org/vision/stable/models.html#video-classification)

### Key Academic Foundations
7. **VARS (Multi-View Video Assistant Referee)** — Held et al., *CVPRW 2023*: [arXiv:2304.04617](https://arxiv.org/abs/2304.04617) (and *X-VARS*, *CVPRW 2024*: [arXiv:2404.06332](https://arxiv.org/abs/2404.06332))
8. **Video Swin Transformer (`Swin3D`)** — Liu et al., *CVPR 2022*: [arXiv:2106.13230](https://arxiv.org/abs/2106.13230) & **R(2+1)D** — Tran et al., *CVPR 2018*: [arXiv:1711.11248](https://arxiv.org/abs/1711.11248)
9. **Gated Attention Multiple-Instance Learning** — Ilse, Tomczak, & Welling, *ICML 2018*: [arXiv:1802.04712](https://arxiv.org/abs/1802.04712)
10. **ByteTrack & RTS Kalman Smoothing** — Zhang et al., *ECCV 2022*: [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) · Rauch, Tung, & Striebel, *AIAA 1965*: [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166)
11. **SpaceJam Basketball Pose Recognition** — Francia et al., *2022*: [github.com/simonefrancia/SpaceJam](https://github.com/simonefrancia/SpaceJam)
12. **Focal Loss, Class-Balanced Loss, Temperature Scaling & `L2-SP`** — Lin et al. (*ICCV 2017*, [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)) · Cui et al. (*CVPR 2019*, [arXiv:1901.05555](https://arxiv.org/abs/1901.05555)) · Guo et al. (*ICML 2017*, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)) · Li et al. (*ICML 2018*, [arXiv:1802.01483](https://arxiv.org/abs/1802.01483))
