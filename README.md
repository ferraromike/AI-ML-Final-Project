# AI Basketball Referee: Ball-Centric Multi-View Foul Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Swin3D--S%20%2B%20VARS-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv11](https://img.shields.io/badge/Ultralytics-Basketball--YOLO11s%20%2B%20Pose-00FFFF)
![Web Studio](https://img.shields.io/badge/Web%20Framework-Async%20Tornado%20%2B%20Vanilla%20ES6%20%2F%20Canvas-0F172A)

An end-to-end **Computer Vision, Pose Biomechanics, and Video Assistant Referee (VAR)** system that watches NBA broadcast clips, **pinpoints the exact frame of illegal contact**, and classifies **on-ball plays** into three official NBA Rule 12 outcomes:
- **`0: No Foul`** — Legal guarding position, vertical contest, clean block/strip, or incidental contact
- **`1: Defensive Foul`** — Reach-in, shooting wrist/arm slap, lateral blocking foul, or landing-space undercut
- **`2: Offensive Foul`** — Player-control charge through a set defender or off-arm push-off

> [!IMPORTANT]
> **One Clean Ball Box on Screen:** Output videos draw **only one smooth bounding box (`ball_box`) locked onto the basketball**—never cluttering the broadcast with 10 player boxes—while Offense/Defense tracking and 2D pose mechanics run under the hood.

---

## System at a Glance (Simplified Overview of Everything)

If you want the whole project explained simply in one place, here is how every piece fits together:

1. **Official NBA Data Pipeline (`Stage 1` — `ai_ref/scrapers/`):**
   - Scrapes real NBA broadcast review clips and official rulings from two public sources through the **`2026-27` season**: the **NBA Replay Center Archive** (`6,195` plays) and **NBA Last Two Minute (L2M) Officiating Reports** (`2,517` plays).
   - Filters out off-ball fouls, moving screens, loose-ball rebounds, and technicals so only **strictly on-ball Rule 12 contests** remain: **`8,710` verified training plays** in [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) plus a **strictly isolated held-out test set** in [`data/test/`](reworked-AI-Ref/data/test/) ([`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv)) with zero train/test leakage.
2. **Ball Tracking & Body Mechanics (`Stage 2` — `ai_ref/tracking/`):**
   - **`Basketball-YOLO11s`** finds the basketball, player actions (`in-possession`, `jump-shot`, `layup-dunk`, `shot-block`), and referees (ignoring referees so sideline officials never trigger false contact).
   - An **RTS Kalman Smoother** keeps a single square **`ball_box`** smoothly locked onto the basketball even when hidden in a drive scrum, while **ByteTrack** maintains persistent **Offense (Ball-Carrier)** and **Defense (Primary Defender)** identities.
   - **`YOLOv11-Pose`** extracts 17 body joints inside the cropped ball window and turns them into **16 simple physical measurements per frame** (defender set vs. sliding, hand-on-ball vs. wrist slap, vertical jump vs. lean-in, off-arm push-off, landing space).
3. **Dual-Stream Neural Referee (`Stage 3` — `ai_ref/models/` & `ai_ref/inference/`):**
   - For each 16-frame contact window (or replay angle), a **`Swin3D-S` 3D Video Transformer** reads pixel-level visual contact (`768-D`) while a **Temporal Role & Whistle Encoder** reads the 16-D body-mechanics timeline (`192-D`) and scores which frame deserves a whistle.
   - **VARS Multi-View Attention** combines multiple angles/windows by automatically giving higher weight to clear, unobstructed views.
   - **Calibrated Whistle Scaling (Default `0.65`):** Converts raw neural scores into calibrated `No Foul`, `Defensive Foul`, and `Offensive Foul` probabilities using a smooth log-odds curve and tie-guarded foul threshold centered at **`0.65`** Whistle Sensitivity.
4. **Broadcast VAR Web App (`Stage 4` — `app.py` & `ai_ref/ui/web_app.py`):**
   - Built on an **Async Python Tornado backend** paired with a **zero-build Vanilla HTML5 + CSS3 + ES6 JavaScript + HTML5 `<canvas>` frontend** (plus an optional **Gradio** public-share fallback).
   - **Tab 1** plays synchronized VAR video with the single `ball_box` HUD, recalibrates officiating sliders live in the browser in **`< 0.5 ms`**, and lets you scrub frame-by-frame to pin exact `Foul` and `No-Foul` frames.
   - **Tab 2** caches 3D video embeddings once so you can warm-start fine-tune the model on hundreds of real NBA plays + your own corrections in **`~3–6 seconds` on a laptop** and hot-reload the new weights into Tab 1.
5. **Team Engineering Bot (`discord-bot/`):**
   - Optional lightweight Discord utility bot ("Fred") used by the team during development.

---

## Table of Contents

1. [The Problem & Our Solution](#1-the-problem--our-solution)
2. [How the 4-Stage Pipeline Connects](#2-how-the-4-stage-pipeline-connects)
3. [Inside the Models — Simplified Breakdown](#3-inside-the-models--simplified-breakdown)
   - [3.1 Basketball-YOLO11s: Court & Ball Detection](#31-basketball-yolo11s-court--ball-detection)
   - [3.2 Kalman Smoother & ByteTrack: Ball Lock & Player Roles](#32-kalman-smoother--bytetrack-ball-lock--player-roles)
   - [3.3 YOLOv11-Pose: 16-D Body & Contact Mechanics](#33-yolov11-pose-16-d-body--contact-mechanics)
   - [3.4 Swin3D-S: 3D Video Action Backbone](#34-swin3d-s-3d-video-action-backbone)
   - [3.5 Role Encoder & Whistle-Frame Localizer](#35-role-encoder--whistle-frame-localizer)
   - [3.6 VARS Multi-View Attention & 0.65 Whistle Calibration](#36-vars-multi-view-attention--065-whistle-calibration)
   - [3.7 How the System Is Trained](#37-how-the-system-is-trained)
4. [Web App Framework & Broadcast VAR Studio Architecture](#4-web-app-framework--broadcast-var-studio-architecture)
5. [Project Layout, Dataset CSVs, Hardware & Quickstart](#5-project-layout-dataset-csvs-hardware--quickstart)
6. [Data Sources, Pretrained Weights & References](#6-data-sources-pretrained-weights--references)

---

## 1. The Problem & Our Solution

### Why Standard Full-Court Video Models Fail

NBA broadcast footage (`1280×720`) shows 10 players, 3 referees, fans, court logos, and fast camera cuts. Feeding the entire court directly into a 3D video classifier struggles for three reasons:

1. **Tiny Signal Area:** The ball-handler collision takes up **`< 8%` of the frame**, so subtle wrist slaps and push-offs get lost.
2. **Background Shortcuts:** Models memorize jersey colors, arena floors, and TV scorebugs instead of actual contact physics.
3. **Who Initiated Contact?** Standard object boxes swap player IDs mid-collision, losing whether the defender was set *before* the drive (Charge) or slid in *late* (Block).

### How Our System Solves It

| Challenge | Our Simplified Solution |
| :--- | :--- |
| **Court Clutter** | Crop a **single `1:1` action window around the basketball (`ball_box`)** so 100% of visual resolution focuses on the on-ball contest. |
| **Visuals + Physics** | Combine a **3D Video Transformer (`Swin3D-S`)** for pixel cues with **17-keypoint Pose Kinematics** for Rule 12 body geometry. |
| **Order & Timing** | Track persistent **Offense vs. Defense roles** across time and predict **both the foul call and the exact whistle frame**. |
| **Multiple Angles** | Pool multiple replay camera angles or contact windows using **VARS Gated Attention**, automatically down-weighting blocked views. |
| **Split-Foul Blindness** | Center default **Whistle Sensitivity at `0.65`** with smooth log-odds scaling so real collisions split across Charge/Block still trigger a whistle without false calls on clean defense. |
| **Cloud → Laptop** | Train on **free Google Colab T4 GPUs** (`224×224`) and run or fine-tune checkpoints seamlessly on **any laptop** (`MPS` / `CUDA` / `CPU`). |

---

## 2. How the 4-Stage Pipeline Connects

The project connects **official NBA data scraping** directly to an **active-learning Broadcast VAR Web Studio**:

```mermaid
flowchart TD
    subgraph S1["Stage 1: Official NBA Data Curation"]
        SRC["NBA Replay Archive (6,195) + L2M Reports (2,517) -> 8,710 Deduplicated Plays"]
        FILT["Two-Gate Rule 12 Filter + Chronological Class/Source Interleaving"]
        CLIPS["Balanced 3-Class MP4 Clips + Isolated Held-Out Test Set (test_onball.csv)"]
        SRC --> FILT --> CLIPS
    end

    subgraph S2["Stage 2: Ball Tracking and Pose Extraction"]
        YOLO["Model 1: Basketball-YOLO11s (Finds Ball, Actions, and Referees)"]
        TRACK["Model 2: RTS Kalman Smoother + ByteTrack (Smooth Ball Box + Offense/Defense IDs)"]
        POSE["Model 3: YOLOv11-Pose (16-Frame Cropped Tube + 16-D Contact Physics)"]
        CLIPS --> YOLO --> TRACK --> POSE
    end

    subgraph S3["Stage 3: Multi-View Neural Referee"]
        VIS["Model 4: Swin3D-S 3D Video Backbone (768-D Visual Features)"]
        KIN["Model 5: Temporal Role Encoder (192-D Physics + Whistle Timing)"]
        VARS["Model 6: VARS Multi-View Attention + 0.65 Calibrated 3-Class Head"]
        POSE --> VIS
        POSE --> KIN
        VIS --> VARS
        KIN --> VARS
    end

    subgraph S4["Stage 4: Tornado + HTML5 Canvas VAR Web Studio"]
        TAB1["Tab 1: Live VAR Video Review + Sub-0.5ms Sliders + Frame Scrubber"]
        TAB2["Tab 2: Cached-Backbone Fine-Tuning (3 to 6s Locally)"]
        VARS --> TAB1
    end

    TAB1 -.->|"Save User-Pinned Foul and No-Foul Frames"| POSE
    TAB2 -.->|"Warm-Start Fine-Tune and Hot-Reload Weights"| VARS
```

### What Moves Between Stages

| Stage | Input | What Happens (Plain English) | Output |
| :--- | :--- | :--- | :--- |
| **1. Data Curation** | `official.nba.com` archives & L2M reports | Scrapes & filters verified Rule 12 plays through Dec 2026, interleaving Replay + L2M clips across all 3 classes while isolating test plays. | [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) (`8,710` plays), [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv), & `.mp4` clips. |
| **2. Tracking & Pose** | Raw `.mp4` broadcast clip | Locks one smooth `ball_box` onto the ball, tracks Carrier vs. Defender, and measures 16 pose mechanics per frame. | Compact `.pt` action tubes (`16` cropped RGB frames + `16×16` pose features). |
| **3. Neural Referee** | `1` to `V` views of a play (+ flip TTA on GPU) | Fuses `Swin3D-S` (`768-D`) + Pose Dynamics (`192-D`) across views via VARS attention and `0.65` whistle calibration. | Calibrated 3-class probabilities + exact `whistle_frame_idx` / timestamp. |
| **4. VAR Web Studio** | User upload or sample play | Tornado server + HTML5 `<canvas>` UI renders the single Ball-Box broadcast HUD video, instant sliders, and 1-click model tuning. | Annotated H.264 `.mp4` + updated `.pt` model checkpoints. |

---

## 3. Inside the Models — Simplified Breakdown

All modeling code lives inside [`reworked-AI-Ref/ai_ref/`](reworked-AI-Ref/ai_ref/). Every play window passes through **two parallel streams**—one watching video pixels, one measuring body physics—before merging into a final ruling:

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
        FUSE["Combined View Vector (960-D)"]
        ATTN["VARS Multi-View Attention + Contact Prior"]
        CALL["0.65 Calibrated 3-Class Foul Ruling"]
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
- **In Simple Terms:** A specialized basketball detector that spots the ball even during fast motion blur and tells players apart from referees.
- **Key Details:**
  - Detects **10 basketball-specific classes**: `ball`, `rim`, `referee`, `player`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `player-dribble`, and `number`.
  - **Referee Suppression:** Automatically ignores any skeleton overlapping a `referee` box so sideline officials never pollute contact features.
  - **Single-Box Visual Rule:** Only the smoothed basketball window (`ball_box`) is rendered on output videos; player boxes remain strictly internal.

---

### 3.2 Kalman Smoother & ByteTrack: Ball Lock & Player Roles

- **Code:** [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **In Simple Terms:** Keeps the camera box smoothly glued to the ball when arms block it, and remembers who has the ball (Offense) vs. who is guarding (Defense).
- **Key Details:**
  - **Camera-Cut Reset:** Detects replay angle cuts via color-histogram shifts so tracking never smears across camera switches.
  - **Possession Bridging & RTS Kalman Smoother:** Bridges brief ball occlusions using the active ball-handler's upper torso, then applies a **Forward-Backward Rauch-Tung-Striebel (RTS) Kalman Smoother** for broadcast-smooth box motion.
  - **Hysteresis Offense/Defense Tracking:** **ByteTrack** tracks full player bodies while possession/block cues + temporal hysteresis keep Ball-Carrier and Defender IDs from flipping mid-collision.
  - **Contact-Peak Window Selection:** Extracts 16-frame (`~1.40 s`) windows around every real contact peak while pruning dead-ball peripheral offsets.

---

### 3.3 `YOLOv11-Pose`: 16-D Body & Contact Mechanics

- **Code:** [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **In Simple Terms:** Measures the 16 exact physical cues an NBA referee looks for under Rule 12 (feet set, vertical hands, wrist slap vs. clean ball).
- **Key Details:** Runs `YOLOv11-Pose` inside each cropped `ball_box` (filtering out joints with `conf < 0.30`), matches skeletons to Offense and Defense, and computes **16 features per frame**:

| Category | Features (`16-D` Total) | Officiating Question Answered |
| :--- | :--- | :--- |
| **1. Congestion & Visibility** *(Dims 0–3)* | Bodies in box, ball visibility, Offense/Defense overlap, torso proximity | Is this an open contest or a tight wrap-up collision? |
| **2. Charge / Block Momentum** *(Dims 4–9)* | Carrier speed, defender speed, closing speed, **defender stationarity**, direct-drive cosine, **lateral slide ratio** | Was the defender **set in position** (`Offensive Charge`) or **sliding laterally** (`Defensive Block`)? |
| **3. Wrist Slap vs. All Ball** *(Dims 10–11)* | Defender wrist-to-shooter-arm proximity vs. defender wrist-to-ball proximity | Did the defender hit the **arm/wrist** (`Defensive Foul`) or get **clean ball** (`No Foul`)? |
| **4. Verticality, Push-Off & Landing** *(Dims 12–15)* | Cylinder invasion, **vertical torso angle**, **off-arm extension**, **under-shooter foot intrusion** | Did the defender jump straight up (`No Foul`), undercut (`Defensive Foul`), or did Offense push off (`Offensive Foul`)? |

---

### 3.4 `Swin3D-S`: 3D Video Action Backbone

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) · **Weights:** Kinetics-400 Pretrained `Swin3D-S` (`49.8M` params; `R(2+1)D-18` also supported)
- **In Simple Terms:** Watches the 16-frame video crop in 3D (space + time) to catch visual details stick-figure skeletons miss—like jersey grabs, forearm hooks, and ball deflections.
- **Key Details:**
  - Produces a **`768-D` spatiotemporal visual embedding** per view, regularized during training with **visual modality dropout** so the model relies on *both* video pixels and 16-D pose physics rather than memorizing arena backgrounds.
  - **Resolution-Aware & Memory-Safe:** Evaluates `224×224`-trained Colab checkpoints at native `224×224` on GPU/Apple Silicon `MPS` (avoiding Swin3D Stage-4 window padding distortion) with automatic 4-view micro-chunking so laptop GPUs never run out of memory, while still supporting fast `112×112` `local-lite` cached fine-tuning.

---

### 3.5 Role Encoder & Whistle-Frame Localizer

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`OffenseDefenseRoleEncoder`)
- **In Simple Terms:** Reads the sequence of 16-D pose measurements in time order so it knows *who moved first* and *which exact frame* the whistle belongs on.
- **Key Details:**
  - Combines frame-to-frame velocities ($\Delta \mathbf{r}_t$) with **1D Temporal Convolutions + Sinusoidal Positional Encoding + 4-Head Self-Attention** to output a **`192-D` physics embedding**.
  - **Per-Frame Whistle Scorer:** Predicts 16 frame-level whistle logits per window so the system localizes the exact moment of illegal contact instead of blowing a late whistle on a rebound tangle.

---

### 3.6 VARS Multi-View Attention & `0.65` Whistle Calibration

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) and [`ai_ref/inference/referee.py`](reworked-AI-Ref/ai_ref/inference/referee.py) (`apply_whistle_calibration`)
- **In Simple Terms:** Combines multiple camera angles/windows (plus horizontal-flip Test-Time Augmentation on GPU/MPS) and applies an officiating sensitivity curve centered at **`0.65`**.
- **How It Works:**
  1. **VARS Gated Attention + Contact-Prior Fusion:** Scores each view's `960-D` vector (`768-D` visual + `192-D` physics) with a learned VARS gate $\alpha_v$ blended with physical contact intensity so clear, high-contact angles outweigh occluded views.
  2. **Why Default Sensitivity Is `0.65` (Smooth Log-Odds Scaling):**
     - In a 3-class softmax (`No Foul`, `Defensive Foul`, `Offensive Foul`), an obvious collision whose foul probability is split (e.g., `43% No Foul`, `36% Defensive`, `21% Offensive` → `57%` total foul) loses under naive 3-class `argmax`.
     - `apply_whistle_calibration` maps the **Whistle Sensitivity slider $s \in [0.25, 0.95]$** asymmetrically around default **`0.65`**, scales total foul odds smoothly via log-odds gain $\exp(1.35\,u + 0.08)$ (plus optional **Charge ↔ Block Balance**), and requires total foul probability to cross a calibrated threshold (`0.52` at `s = 0.65`) while staying within a tie-guard margin of `No Foul`.
     - As a result, dragging the slider smoothly updates all 3 probability bars and the ruling with zero sudden jumps—both in Python and in `< 0.5 ms` in the browser.

---

### 3.7 How the System Is Trained

- **Code:** [`ai_ref/training/losses.py`](reworked-AI-Ref/ai_ref/training/losses.py) and [`ai_ref/training/trainer.py`](reworked-AI-Ref/ai_ref/training/trainer.py)

Training optimizes play-level accuracy, per-view consistency, whistle timing, and knowledge retention together:

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}} + 0.20\,\mathcal{L}_{\text{ViewFocal}} + 0.28\,\mathcal{L}_{\text{WhistleKL}} + \frac{\lambda_{\text{L2-SP}}}{2}\lVert \boldsymbol{\theta} - \boldsymbol{\theta}_0 \rVert_2^2
$$

1. **Class-Balanced Focal Loss** ($\mathcal{L}_{\text{Focal}} + 0.20\,\mathcal{L}_{\text{ViewFocal}}$, $\gamma = 1.35$): Balances rarer `Offensive Fouls` against `Defensive Fouls` & `No Fouls` (accounting for `2.5×` priority on user-taught plays) and supervises both the pooled play decision and individual views.
2. **Whistle Timing KL Loss** ($\mathcal{L}_{\text{WhistleKL}}$): Trains the per-frame scorer to peak sharply at the true foul frame and remain flat during legal defense.
3. **`L2-SP` Warm-Start Regularization + Post-Training Calibration:** Anchors fine-tuned weights toward the pretrained checkpoint so local tuning never forgets prior NBA plays, then fits validation **Temperature Scaling ($T^*$)** and zero-mean **Vector Margin Calibration** (`calibrate_head_bias_offset`).

---

## 4. Web App Framework & Broadcast VAR Studio Architecture

### Framework Stack Summary

The Web Studio ([`reworked-AI-Ref/app.py`](reworked-AI-Ref/app.py) → [`reworked-AI-Ref/ai_ref/ui/web_app.py`](reworked-AI-Ref/ai_ref/ui/web_app.py)) is purpose-built for **instant startup, zero frontend build steps, sub-millisecond interactive calibration, and smooth HD `<video>` scrubbing**:

| Layer | Framework / Technology | Role in the System |
| :--- | :--- | :--- |
| **Primary Backend** | **Async Python Tornado** (`tornado.web.Application` + `tornado.httpserver.HTTPServer` + `asyncio`) | Non-blocking HTTP server (`512 MB` upload buffer), REST JSON API, byte-range MP4 video streaming (`StaticFileHandler`), thread-pool GPU inference offloading (`run_in_executor`), and background daemon mode for Google Colab iframes. |
| **Primary Frontend** | **Zero-Build Vanilla HTML5, CSS3, ES6 JavaScript & HTML5 `<canvas>`** | Self-contained Single-Page Application (SPA) with zero Node.js/npm/React/Webpack toolchain, 100% offline capability, synchronized dual `<video>` VAR player, `<canvas>` contact timeline & training charts, and `< 0.5 ms` client-side probability recalibration. |
| **Caching & State** | **Content-Addressed BLAKE2b LRU Cache + Thread-Safe Job Stores** | Deduplicates uploaded MP4s (`_UPLOAD_CACHE`), reuses cached `Basketball-YOLO11s` + `YOLOv11-Pose` trajectories across re-renders/teaching (`< 1 s` tube save), and invalidates cached PyTorch engines automatically on fine-tune completion. |
| **Optional Public Share UI** | **Gradio (`gradio.Blocks`)** *(fallback via `--gradio` or `--share`)* | Optional 2-tab Gradio wrapper when an instant public tunnel URL is explicitly requested, with automatic fallback to the Tornado Studio server. |

### End-to-End Web App Request Lifecycle

```mermaid
sequenceDiagram
    actor User as User / Referee
    participant UI as Vanilla ES6 + HTML5 Canvas SPA
    participant Tornado as Async Python Tornado Server
    participant AI as PyTorch AI Referee Engine

    User->>UI: Select sample play or drag-and-drop MP4 clip
    UI->>Tornado: POST /api/evaluate (multipart or cached BLAKE2b clip_id)
    Tornado->>AI: loop.run_in_executor() -> Track ball, Pose 16-D, Swin3D-S + VARS
    UI->>Tornado: Poll GET /api/eval_progress (live progress bar)
    AI-->>Tornado: Raw per-view logits + 3-Class Ruling + Single Ball-Box H.264 MP4
    Tornado-->>UI: JSON telemetry + /annotated/*.mp4 byte-range stream
    User->>UI: Drag Whistle Sensitivity (0.65 default), Charge/Block, or Temperature
    Note over UI: ES6 computeRecalibratedDecision() updates bars & call in < 0.5 ms (zero server round-trip)
    User->>UI: Scrub Frame Slider (-5f/-1f/+1f/+5f) to pin Foul & No-Foul frames
    UI->>Tornado: POST /api/add_sample (reuses cached tracking -> saves .pt tubes in < 1s)
    User->>UI: Click "Fine-Tune Model" in Tab 2
    UI->>Tornado: POST /api/tune -> Background trainer + GET /api/tune_status live Canvas charts
    Tornado->>AI: Hot-reload new weights into Tab 1 (_invalidate_engine_cache)
```

### Tornado REST API & Streaming Routes

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the self-contained 2-Tab Broadcast VAR Studio SPA (`HTML5` / `CSS3` / `ES6 JS`). |
| `/api/status` | `GET` | Returns detected hardware profile (`MPS` / `CUDA` / `CPU`), active `.pt` checkpoints, and tube dataset counts. |
| `/api/samples` & `/api/fetch_demo_clip` | `GET` / `POST` | Lists ready-to-review NBA clips from `data/test/` & `data/raw/` (or fetches an official NBA demo clip). |
| `/api/evaluate` & `/api/eval_progress` | `POST` / `GET` | Runs full tracking + `Swin3D-S` + VARS inference + H.264 HUD rendering asynchronously with real-time progress. |
| `/api/add_sample` | `POST` | Saves deterministic BLAKE2b-keyed `.pt` training tubes using user-pinned `foul_frame_idx` & `no_foul_frame_idx` in `< 1 s`. |
| `/api/build_base_dataset` & `/api/base_dataset_status` | `POST` / `GET` | Expands a class-balanced real NBA base tuning dataset from `onball_plays.csv` in a background worker thread. |
| `/api/tune` & `/api/tune_status` | `POST` / `GET` | Launches `frozen_cached` or `partial_finetune` training, streams per-epoch Loss/F1/Confusion Matrix telemetry, and hot-reloads weights. |
| `/samples/*`, `/uploads/*`, `/annotated/*` | `GET` | HTTP byte-range `<video>` streaming handlers enabling frame-accurate browser seeking and slow-motion replay. |

### What You Can Do in the 2 Tabs

- **Tab 1 — Live VAR Play Review & Frame-Level Whistle Teaching:**
  - **Synchronized Dual-Video VAR Desk:** Watch the AI-annotated broadcast output (dimmed court spotlighting a **single smooth `ball_box`**, gold trajectory trail, top-left VAR scorebug, and whistle pulse) synchronized side-by-side with the raw clip at `1.0x` or `0.5x` slow-mo.
  - **Sub-Millisecond Browser Calibration (`< 0.5 ms`):** Drag **Whistle Sensitivity** (`0.25–0.95`, default **`0.65`**), **Charge ↔ Block Balance**, or **Temperature** to recalculate probabilities and the official call instantaneously in ES6 JavaScript without re-running PyTorch.
  - **Frame-by-Frame Whistle Correction:** Scrub the interactive `<canvas>` contact timeline or step `-5f / -1f / +1f / +5f` to click **`Mark Foul Here`** (and optionally pin a mistimed rebound frame as **`Mark Clean / No-Foul`**) to teach both *what* foul happened and *when* to blow the whistle.
- **Tab 2 — Model Studio & 3–6 Second Local Fine-Tuner:**
  - **Real NBA Base Dataset Builder:** Pulls and preprocesses balanced real NBA Replay + L2M clips from `onball_plays.csv` in the background.
  - **Cached-Backbone Fast Fine-Tuning:** Caches `Swin3D-S` embeddings keyed by backbone weight fingerprint (`backbone_embeddings_cache.pt`), fine-tuning the physics encoder, VARS attention, and referee head across **500–1,200+ NBA tubes in `~3–6 seconds`** on a laptop with live `<canvas>` Loss/Macro-F1 curves and a `3×3` confusion matrix.

---

## 5. Project Layout, Dataset CSVs, Hardware & Quickstart

### Directory Overview

```text
AI-ML-Final-Project/
├── README.md                                 # Complete system, model & web framework guide (this file)
├── reworked-AI-Ref/                          # Main AI Referee v2 package & Broadcast VAR Web Studio
│   ├── AI_Referee_Colab_T4.ipynb             # Full-scale Google Colab T4 training notebook
│   ├── app.py                                # 2-Tab Broadcast VAR Web Studio launcher (Tornado / Gradio)
│   ├── requirements.txt                      # Python dependencies
│   ├── ai_ref/
│   │   ├── constants.py                      # Paths, 0.65 default whistle sensitivity & class definitions
│   │   ├── profiles.py                       # Auto-detected colab-t4 vs. local-lite hardware budgets
│   │   ├── scrapers/                         # NBA Replay Archive & L2M scrapers + Rule 12 filter
│   │   ├── tracking/ball_tracker.py          # Basketball-YOLO11s + RTS Kalman + ByteTrack + Pose 16-D
│   │   ├── data/                             # GPU batch preprocessor & multi-view PlayBag dataset
│   │   ├── models/r2plus1d_referee.py        # Swin3D-S + RoleEncoder + Whistle Scorer + VARS Head
│   │   ├── training/                         # Focal + Whistle KL + L2-SP trainer & bias/temp calibration
│   │   ├── inference/referee.py              # AIRefereeEngine, 0.65 calibration & single Ball-Box HUD
│   │   └── ui/web_app.py                     # Async Tornado REST server + zero-build HTML5/Canvas SPA
│   ├── data/
│   │   ├── metadata/
│   │   │   ├── onball_plays.csv              # 8,710 unified, class/source-interleaved training plays
│   │   │   ├── replay_onball.csv             # 6,195 NBA Replay Center Archive on-ball plays (2019–Dec 2026)
│   │   │   ├── l2m_onball.csv                # 2,517 NBA Last Two Minute (L2M) on-ball plays w/ CDN MP4s
│   │   │   └── test_onball.csv               # Isolated ground-truth manifest for held-out data/test/ clips
│   │   ├── raw/                              # Downloaded 3-class training MP4s (strictly excludes test/)
│   │   ├── tubes/                            # Preprocessed 16-frame RGB + 16-D pose .pt action tubes
│   │   ├── test/                             # Strictly isolated held-out NBA test clips (zero leakage)
│   │   └── annotated/                        # Rendered single Ball-Box VAR videos & test_rulings.json
│   ├── docs/                                 # Deep-dive math, data pipeline, Rule 12 & Colab guides
│   ├── tests/test_pipeline_smoke.py          # Automated unit & live Tornado HTTP integration tests
│   └── weights/                              # Basketball-YOLO11s, YOLOv11-Pose & AI Referee .pt weights
└── discord-bot/                              # Optional team engineering Discord bot ("Fred")
```

### Curated Official NBA Metadata Manifests (`reworked-AI-Ref/data/metadata/`)

| Manifest CSV | Verified Rows | Coverage | Purpose |
| :--- | :--- | :--- | :--- |
| [`replay_onball.csv`](reworked-AI-Ref/data/metadata/replay_onball.csv) | **`6,195`** | `2019-20` through `2026-27` (`352` in `2026-27`) | Official NBA Replay Center multi-angle video reviews filtered to Rule 12 on-ball calls. |
| [`l2m_onball.csv`](reworked-AI-Ref/data/metadata/l2m_onball.csv) | **`2,517`** | Multi-season through Dec 2026 (`1,125` in `2026-27`) | Official NBA Last Two Minute (`CC`, `CNC`, `INC`, `IC`) play-by-play audits with resolved `videos.nba.com` `.mp4` URLs. |
| [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) | **`8,710`** | `4,533` Def · `3,548` No Foul · `629` Off (`1,468` in `2026-27`) | Unified training manifest chronologically sorted & interleaved across **both classes and Replay/L2M sources** (strictly excluding all test plays). |
| [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) | **`9` labeled** (`10` clips in `data/test/`) | Nov–Dec 2026 Replay Archive + L2M (`3` per class + `celticsfoul.mp4`) | Strictly held-out ground-truth benchmark evaluated automatically by `python -m ai_ref predict --test-dir`. |

### Auto-Detected Hardware Profiles

[`ai_ref/profiles.py`](reworked-AI-Ref/ai_ref/profiles.py) automatically adapts batch sizes, scan frame rates, TTA, and crop resolutions to your machine:

| Setting | Cloud Training (`colab-t4`, `~12.7 GB` RAM / `15 GB` T4) | Local Laptop (`local-lite`, Apple Silicon `MPS` / `CPU`) |
| :--- | :--- | :--- |
| **Dataset Scale** | `1,850` balanced NBA clips (`3,200+` on High-RAM GPUs) | `60–1,230+` clips locally (or run pre-trained `.pt` directly) |
| **Tracking & Inference** | `Basketball-YOLO11s` + `YOLOv11s-Pose`, `224×224` + Flip TTA | `Basketball-YOLO11s` + `YOLOv11n-Pose`, resolution-matched eval + MPS Flip TTA |
| **Training Mode** | Unfreezes `Swin3D-S` Stages 3–4 + top heads (`24` epochs) | Cached-backbone fast fine-tuning (`~3–6 s` for 500–1,200+ tubes) |
| **Checkpoint Sharing** | Exports `best_ai_ref.pt` (FP32) + `best_ai_ref_local_lite.pt` (FP16) | Loads Colab `224×224` and local `112×112` checkpoints natively |

### Quickstart

```bash
# 1. Set up virtual environment & install dependencies
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r reworked-AI-Ref/requirements.txt

# 2. Launch the 2-Tab Broadcast VAR Web Studio (Tornado + HTML5 Canvas at http://127.0.0.1:7860)
python reworked-AI-Ref/app.py
# Optional flags: --port 7860  --host 0.0.0.0  --no-browser  --gradio  --share

# 3. CLI commands (from reworked-AI-Ref/)
cd reworked-AI-Ref
python -m ai_ref profile                                        # Inspect detected hardware profile
python -m ai_ref predict --test-dir                             # Benchmark held-out clips in data/test/ (0.65 sensitivity)
python -m ai_ref scrape --max-clips 300                         # Refresh live NBA Replay + L2M manifests & clips
python -m ai_ref preprocess                                     # Extract single Ball-Box + 16-D pose tubes
python -m ai_ref train --epochs 14                              # Train or warm-start fine-tune AI Referee
python -m unittest discover -s tests -p "test_*.py" -v          # Run full unit & live Tornado HTTP test suite
```

> [!TIP]
> **Train Full-Scale Weights in the Cloud:** Open [`reworked-AI-Ref/AI_Referee_Colab_T4.ipynb`](reworked-AI-Ref/AI_Referee_Colab_T4.ipynb) in Google Colab (**Runtime → T4 GPU → Run all**), then drop the downloaded `best_ai_ref.pt` into `reworked-AI-Ref/weights/`. For deeper mathematical derivations, see [`docs/ARCHITECTURE.md`](reworked-AI-Ref/docs/ARCHITECTURE.md), [`docs/DATA_PIPELINE.md`](reworked-AI-Ref/docs/DATA_PIPELINE.md), [`docs/ON_BALL_RULES.md`](reworked-AI-Ref/docs/ON_BALL_RULES.md), and [`docs/COLAB_AND_LOCAL_GUIDE.md`](reworked-AI-Ref/docs/COLAB_AND_LOCAL_GUIDE.md).

---

## 6. Data Sources, Pretrained Weights & References

### Official NBA Data & Rules
1. **NBA Official Replay Center Archive** (2019–2027 multi-angle review clips & rulings): [official.nba.com/archive](https://official.nba.com/archive/)
2. **NBA Last Two Minute (L2M) Officiating Reports** (`CC`, `CNC`, `INC`, `IC` play audits & CDN video through `2026-27`): [official.nba.com/2026-27-nba-officiating-last-two-minute-reports](https://official.nba.com/2026-27-nba-officiating-last-two-minute-reports/)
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
12. **Focal Loss, Class-Balanced Loss, Temperature / Vector Scaling & `L2-SP`** — Lin et al. (*ICCV 2017*, [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)) · Cui et al. (*CVPR 2019*, [arXiv:1901.05555](https://arxiv.org/abs/1901.05555)) · Guo et al. (*ICML 2017*, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)) · Li et al. (*ICML 2018*, [arXiv:1802.01483](https://arxiv.org/abs/1802.01483))
