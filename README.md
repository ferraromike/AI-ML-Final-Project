# AI Basketball Referee: Human-in-the-Loop VAR Co-Pilot & Multi-View Replay Decision Support

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Swin3D--S%20%2B%20VARS-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv11](https://img.shields.io/badge/Ultralytics-Basketball--YOLO11s%20%2B%20Pose-00FFFF)
![Web Studio](https://img.shields.io/badge/Web%20Framework-Async%20Tornado%20%2B%20Vanilla%20ES6%20%2F%20Canvas-0F172A)

A **Human-in-the-Loop Video Assistant Referee (VAR) Co-Pilot and Replay Decision-Support System** designed to operate **alongside official in-game replay centers (e.g., the NBA Replay Center) and human officials—not to replace human referees**. Built with **Ball-Centric Computer Vision, 16-D Pose Biomechanics, and Multi-View Attention**, the co-pilot watches NBA broadcast clips, **automatically cues the exact frame of illegal contact across replay angles**, and delivers calibrated decision support across three official NBA Rule 12 outcomes:
- **`0: No Foul`** — Legal guarding position, vertical contest, clean block/strip, or incidental contact
- **`1: Defensive Foul`** — Reach-in, shooting wrist/arm slap, lateral blocking foul, or landing-space undercut
- **`2: Offensive Foul`** — Player-control charge through a set defender or off-arm push-off

> [!NOTE]
> **Core Co-Pilot Idea:** During a Coach's Challenge or replay review, officials scrub several broadcast angles to find first contact. The co-pilot does that search automatically: in about **`6.3 s`** on a laptop (Apple Silicon MPS) it proposes a Rule 12 call with class probabilities and cues the video to a proposed whistle frame, and the human official decides. When the official pins the correct foul or clean frame in the Studio (`Tab 1`), that play can be added to a cached warm-start fine-tune (`Tab 2`) that finishes in **`6–9 s`**.
>
> **Current results, stated honestly (Round 2, `N = 60` game-disjoint test plays):** 3-class accuracy **`40.0%`** (95% CI `28.6–52.6%`) vs. `33.3%` for the legacy checkpoint and `43.3%` for Round 1; Round 2 vs. Round 1 is **not statistically significant** (McNemar `p = 0.815`). Binary foul-vs-legal accuracy is `71.7%`. Adding simulated reviewer plays (`+25/+50/+75`) did **not** improve test accuracy. Test numbers are optimistically biased because tuning watched the test set. See **[Section 5](#5-experimental-benchmarks--limitations)** and the **[Slideshow & Final Paper Data Report](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md)**.

> [!IMPORTANT]
> **One Clean Ball Box on Screen:** Output videos draw **only one smooth bounding box (`ball_box`) locked onto the basketball**—never cluttering the broadcast with 10 player boxes—while Offense/Defense tracking and 2D pose mechanics run under the hood.

---

## System at a Glance (Simplified Overview of Everything)

If you want the whole project explained simply in one place, here is how every piece fits together:

1. **Official NBA Data Pipeline (`Stage 1` — `ai_ref/scrapers/`):**
   - Scrapes real NBA broadcast review clips and official rulings from two public sources through the **`2026-27` season**: the **NBA Replay Center Archive** (`6,195` plays) and **NBA Last Two Minute (L2M) Officiating Reports** (`2,517` plays).
   - Filters out off-ball fouls, moving screens, loose-ball rebounds, and technicals so only **strictly on-ball Rule 12 contests** remain: **`8,710` verified plays** in [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) plus a **strictly game-disjoint `60`-play held-out test benchmark** (`20` per class across `29` isolated NBA games) in [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) and [`data/test/`](reworked-AI-Ref/data/test/) with zero `game_id` overlap.
2. **Ball Tracking & Body Mechanics (`Stage 2` — `ai_ref/tracking/`):**
   - **`Basketball-YOLO11s`** finds the basketball, player actions (`in-possession`, `jump-shot`, `layup-dunk`, `shot-block`), and referees (ignoring referees so sideline officials never trigger false contact).
   - An **RTS Kalman Smoother** keeps a single square **`ball_box`** smoothly locked onto the basketball even when hidden in a drive scrum, while **ByteTrack** maintains persistent **Offense (Ball-Carrier)** and **Defense (Primary Defender)** identities.
   - **`YOLOv11-Pose`** extracts 17 body joints inside the cropped ball window and turns them into **16 simple physical measurements per frame** (defender set vs. sliding, hand-on-ball vs. wrist slap, vertical jump vs. lean-in, off-arm push-off, landing space).
3. **Dual-Stream Neural Referee (`Stage 3` — `ai_ref/models/` & `ai_ref/inference/`):**
   - For each 16-frame contact window (or replay angle), a **`Swin3D-S` 3D Video Transformer** reads pixel-level visual contact (`768-D`) while a **3-Phase Temporal Role & Whistle Encoder** reads the 16-D body-mechanics timeline (`192-D`, explicitly contrasting **`Pre-Contact [0..5]` → `Impact [5..11]` → `Post-Contact [11..16]`** under **NBA Rule 12B**) and scores impact-onset whistle frames.
   - **Soft-Clamped VARS Multi-View Attention** combines multiple angles/windows without one-hot view collapse, automatically weighting clear, unobstructed impact views while anchoring primary whistles to live Shot-0 broadcast action rather than post-cut replay tails.
   - **Coherent Shared Whistle Calibration (Default `0.65`):** Converts raw neural scores into coherent `P(Foul)` (`Defensive + Offensive`) and 3-class probabilities (`No Foul`, `Defensive Foul`, `Offensive Foul`) identically across Python and the browser UI—eliminating any visual bar paradox when a split foul is called.
4. **NBA Official Replay Center (Secaucus, NJ) / Sony Hawk-Eye Broadcast VARS Console (`Stage 4` — `app.py` & `ai_ref/ui/web_app.py`):**
   - Modeled after the **NBA Official Replay Center (Secaucus, NJ)** and **Sony Hawk-Eye synchronized multi-angle VAR consoles**, built on an **Async Python Tornado backend** paired with a **zero-build Vanilla HTML5 + CSS3 + ES6 JavaScript + HTML5 `<canvas>` SPA** (plus an optional **Gradio** public-share fallback).
   - **Tab 1 (`[01] LIVE VARS REPLAY CONSOLE`)** features a live **60fps SMPTE Timecode (`TC 00:MM:SS:FF`) & 4-digit source frame bezel**, **Jog/Shuttle frame transport (`-10F/-5F/-1F/PLAY-PAUSE/+1F/+5F/+10F`, `0.25x SUPER-SLO`, `JUMP TO WHISTLE IMPACT`) + keyboard hotkeys (`Space`, `←/→`, `Shift+←/→`, `W`, `F`, `C`)**, an interactive **5-Angle `CAM 01..05` VARS Camera Matrix**, a **Multi-Track Hawk-Eye Oscilloscope Timeline** (contact proximity, smoothed whistle impact signal, player closing speed, `CUT` markers), an **Official NBA Rule 12B Verdict Banner (`CALL CONFIRMED / CALL STANDS / MARGINAL`)**, and **`< 0.5 ms` client-side calibration sliders**.
   - **Tab 2 (`[02] OFFICIAL FINE-TUNE & CALIBRATION LAB`)** caches 3D video embeddings once so replay analysts can warm-start fine-tune the co-pilot on balanced NBA plays + official frame overrides with `L2-SP` + Gaussian KL whistle loss in **seconds on a laptop** and hot-reload updated weights into Tab 1.
5. **Team Engineering Bot (`discord-bot/`):**
   - Optional lightweight Discord utility bot ("Fred") used by the team during development.

---

## Table of Contents

1. [The Problem & Our VAR Co-Pilot Solution](#1-the-problem--our-var-co-pilot-solution)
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
5. [Experimental Benchmarks & Limitations](#5-experimental-benchmarks--limitations)
6. [Project Layout, Dataset CSVs, Hardware & Quickstart](#6-project-layout-dataset-csvs-hardware--quickstart)
7. [Data Sources, Pretrained Weights & References](#7-data-sources-pretrained-weights--references)

---

## 1. The Problem & Our VAR Co-Pilot Solution

### Why Manual Replay Reviews Are Slow — and Why Full-Court Video Models Fail

During an NBA Coach's Challenge or late-game official review, human officials in the Replay Center scrub across multiple broadcast camera angles to find the moment of illegal contact, which stops play (public reporting puts typical reviews at roughly 30–45 s, longer for complex multi-angle cases). Yet naive end-to-end "automated referee" models fed full-court NBA broadcast footage (`1280×720` with 10 players, 3 referees, fans, court logos, and fast camera cuts) fail to assist officials for three reasons:

1. **Tiny Signal Area:** The ball-handler collision takes up **`< 8%` of the frame**, so subtle wrist slaps and push-offs get lost.
2. **Background Shortcuts:** Models memorize jersey colors, arena floors, and TV scorebugs instead of actual contact physics.
3. **Who Initiated Contact?** Standard object boxes swap player IDs mid-collision, losing whether the defender was set *before* the drive (Charge) or slid in *late* (Block).

### Why Human-in-the-Loop Co-Piloting Beats Full Automation

Rather than trying to replace human judgment on subjective Rule 12 marginal contact, our system acts as an **intelligent VAR Co-Pilot alongside the officiating crew**:
- **Instant Multi-Angle Contact Cueing:** Automatically locks onto the ball, down-weights occluded angles via VARS attention, and jumps straight to the candidate whistle frame so the human official immediately inspects the decisive moment.
- **Fast Local Retraining Workflow (`6–9 s`):** When a replay official overrides a borderline call or refines a whistle timestamp in **Tab 1**, saving that correction (`user_`-prefixed `2.5×` active-learning priority + Gaussian KL whistle target $\sigma = 0.85$) and running **Tab 2** cached warm-start fine-tuning (`L2-SP` anchored) completes in `6–9 s` on a laptop—making iterative human-in-the-loop tuning practical (though on our 60-play test set, adding simulated reviewer batches did not yet improve accuracy; see Section 5).

### How Our System Solves Each Technical Bottleneck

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

### 3.5 Role Encoder, 3-Phase Rule 12B Biomechanics & Impact-Onset Whistle Localizer

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`OffenseDefenseRoleEncoder`) & [`ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **In Simple Terms:** Reads the 16-D pose sequence in time order, compares **Pre-Contact setup vs. Impact collision vs. Post-Contact follow-through**, and proposes an impact-onset whistle frame while suppressing post-whistle rebound tangles and late replay cuts.
- **Key Details:**
  - **Velocity + Attention + 3-Phase Temporal Contrast (`192-D`):** Combines frame-to-frame velocities ($\Delta \mathbf{r}_t$), **1D Temporal Convolutions**, **Sinusoidal Positional Encoding**, and **4-Head Self-Attention** with explicit **NBA Rule 12B 3-Phase Temporal Contrast Pooling** across **`Pre-Contact [0:5]`**, **`Impact [5:11]`**, and **`Post-Contact [11:16]`** ($\mathbf{h}_{\text{imp}}, \mathbf{h}_{\text{imp}} - \mathbf{h}_{\text{pre}}, \mathbf{h}_{\text{post}} - \mathbf{h}_{\text{imp}}$). This directly separates **Charge** (defender set pre-contact + straight-line torso impact) from **Blocking Foul** (defender sliding laterally at impact) and **Legal Verticality**.
  - **Impact-Onset + Semantic Action Whistle Localization:** Fuses per-frame neural whistle logits with physical collision proximity, **impact-onset closing-speed deceleration** (with anti-aftermath decay to suppress post-shot rebound tangles), **`Basketball-YOLO11s` semantic action cues** (`player-jump-shot`, `player-layup-dunk`, `player-in-possession`, `player-shot-block`), and **Shot-0 live-play broadcast anchoring** (preventing whistles from drifting onto post-cut replay tails or dead pre-cut walk-arounds) while exporting a smooth continuous `timeline["whistle_signal"]` waveform.

---

### 3.6 VARS Multi-View Attention & Coherent Shared `0.65` Whistle Calibration

- **Code:** [`ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`ViewAttentionAggregator`) and [`ai_ref/inference/referee.py`](reworked-AI-Ref/ai_ref/inference/referee.py) (`apply_whistle_calibration`)
- **In Simple Terms:** Combines up to 5 camera angles/windows without collapsing onto a single noisy view, and applies an exact coherent probability calibration curve shared identically between Python and the browser console.
- **How It Works:**
  1. **Soft-Clamped VARS Gated Attention + Contact-Prior Fusion:** Scores each view's `960-D` vector (`768-D` visual + `192-D` physics) with a learned VARS gate $a_{b,v}$ softly bounded via $2.6\tanh(a_{b,v} / 2.6)$ prior to `view_mask` suppression—preventing one-hot attention collapse onto early dribble windows—and blends $\alpha_{b,v}$ with physical contact intensity so clear, high-impact angles dominate.
  2. **Coherent Hierarchical `0.65` Calibration (Zero Visual Bar Paradox):**
     - First, optional **Charge ↔ Block Bias** $b \in [-0.50, 0.50]$ shifts mass cleanly between `Defensive` ($p_1 \propto e^{-1.35b}$) and `Offensive` ($p_2 \propto e^{+1.35b}$) while preserving total foul mass $p_1 + p_2$.
     - Next, **Whistle Sensitivity** $s \in [0.05, 0.95]$ maps around default **`0.65`** via $u = (s - 0.65) / 0.35$, scaling both foul classes by `foul_gain` $= \exp(1.45\,u + 0.32)$ and renormalizing $[\tilde{p}_0, \tilde{p}_1, \tilde{p}_2]$ to sum to `1.0`.
     - Using threshold $\tau(s) = \text{clip}(0.53 - 0.15\,u,\, 0.30,\, 0.74)$, the system calls `0: No Foul` iff $\tilde{p}_0 > \max(\tilde{p}_1, \tilde{p}_2)$ **and** $(\tilde{p}_1 + \tilde{p}_2) < \tau(s)$, and otherwise calls the winning foul class (`1` or `2`). Slider updates run in `< 0.5 ms` in the browser, and a called foul's bar is never shorter than the `No Foul` bar.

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

### What You Can Do in the 2-Tab Secaucus Broadcast VARS Console

- **Top Secaucus Broadcast Telemetry Bar (`NBA REPLAY CENTER // VARS CO-PILOT`):**
  - Obsidian-carbon broadcast console (`#05080F` / `#0A101D` / `#0F172A`) with tabular monospace telemetry (`tabular-nums`) and 4 live LED status pills (`ACCEL` hardware accelerator, active `MODEL` checkpoint, `CORPUS` tube count, and `DECISION LATENCY: X.Xs | TARGET <15s`).
- **Tab 1 — `[01] LIVE VARS REPLAY CONSOLE`:**
  - **Broadcast Monitor Deck & SMPTE Timecode Bezel:** Live 60fps **SMPTE Timecode (`TC 00:MM:SS:FF`)**, 4-digit exact source frame readout (`FRM XXXX / YYYY`), FPS badge, and instant view-mode pills (`VARS BROADCAST HUD`, `SYNC SPLIT-SCREEN VAR`, `CLEAN ISOLATION FEED`).
  - **Jog / Shuttle Frame Transport & Hotkeys:** Frame-accurate transport (`-10F`, `-5F`, `-1F`, `PLAY / PAUSE`, `+1F`, `+5F`, `+10F`), speed presets (`0.25x SUPER-SLO`, `0.50x REPLAY`, `1.00x LIVE`), crimson **`JUMP TO WHISTLE IMPACT`** trigger, and full keyboard hotkeys (`Space` Play/Pause, `←/→` `±1F`, `Shift+←/→` `±5F`, `W` Jump to Whistle, `F` Pin Foul Impact, `C` Pin Clean Frame).
  - **Interactive 5-Angle VARS Camera Matrix (`CAM 01 .. CAM 05`) & Hawk-Eye Oscilloscope (`<canvas>`):** Click any `CAM 0X` tile (displaying timestamp, VARS attention weight `%`, contact intensity, and `PRIMARY IMPACT ANGLE` highlight) to seek straight to that window, or scrub the multi-track Hawk-Eye oscilloscope waveform (amber **Contact Proximity Index**, continuous crimson **Whistle Impact Signal**, cyan **Player Closing/Speed Energy**, dashed **`CUT` Camera Cut Markers**, and pinned Foul/Clean flags).
  - **Official NBA Rule 12B Verdict Banner & `< 0.5 ms` Shared Calibration:** Displays `OFFICIAL VARS RECOMMENDATION // NBA RULE 12B` with review confidence grade (`CALL CONFIRMED` $\ge 58\%$, `CALL STANDS` $46\text{–}58\%$, `MARGINAL — FLOOR OFFICIAL REVIEW` $< 46\%$), prominent **`FOUL PROBABILITY` (`P(Def) + P(Off)`)** or **`CLEAN CONTEST PROBABILITY`**, and 3-class Rule 12 bars recalibrated in `< 0.5 ms` in ES6 JavaScript.
- **Tab 2 — `[02] OFFICIAL FINE-TUNE & CALIBRATION LAB`:**
  - **Official Corpus Telemetry & Dataset Builder:** Tracks `Base Tubes` vs. `Official Override Tubes` and expands balanced real NBA Replay + L2M clips from `onball_plays.csv` in the background.
  - **Cached-Backbone Fast `L2-SP` Fine-Tuning:** Caches `Swin3D-S` embeddings keyed by backbone weight fingerprint (`backbone_embeddings_cache.pt`), fine-tuning the 3-phase physics encoder, VARS attention, and referee head in **seconds on an Apple Silicon laptop** with live `<canvas>` Loss/Macro-F1 curves, `3×3` confusion matrix, and automatic Tab 1 hot-reload.

---

## 5. Experimental Benchmarks & Limitations

> **Full tables, equations, slide outline, and figure captions:** [`reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md`](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md). All numbers below come from the Round-2 `final_benchmark_results.json` (Round 1 from its saved backup).

> [!WARNING]
> **Threats to validity (read before quoting numbers):**
> 1. **Test-set reuse.** In both rounds, training/fine-tuning hyperparameters were adjusted while watching the 60-play test results, so all test numbers are optimistically biased. An unbiased estimate needs a fresh test set evaluated once.
> 2. **Self-referenced whistle metric.** There are no human whistle timestamps. Whistle "error" is measured against the tracker's own contact-peak frame, so it shows self-consistency, not accuracy against officials.
> 3. **Camera-source / class confound.** In the base corpus, `147/150` No Foul plays are L2M broadcast clips and `134/150` Offensive Foul plays are Replay Center clips, so the model can partly learn camera style. Inverse-propensity reweighting by source reduces but does not remove this.
> 4. **Small test set.** With `N = 60`, one play is `1.7 pp` and 95% CIs span about ±12 pp.

### 5.1 Game-Disjoint Split (zero `game_id` overlap between partitions)

| Partition | Games | Plays | Tubes | No / Def / Off |
| :--- | :---: | :---: | :---: | :---: |
| Base corpus (Round 2) | `228` | `450` | `576` | `150 / 150 / 150` |
| Simulated reviewer pool | `34` | `75` | `95` | `25 / 25 / 25` |
| Held-out test ([`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv)) | `29` | `60` | 5 windows/clip | `20 / 20 / 20` |

The "reviewer pool" is pre-labeled NBA plays from disjoint games, added with pinned whistle targets and `2.5×` weight to **simulate** what an official would save in the Studio. No live user study was run.

### 5.2 Headline Results (`N = 60` held-out plays)

| Metric | Legacy checkpoint | Round 1 (`+75` sim. reviewer) | **Round 2 production (`+0` base)** |
| :--- | :---: | :---: | :---: |
| 3-class accuracy | `33.3%` (20/60) | `43.3%` (26/60) | **`40.0%` (24/60)** |
| 95% Wilson CI | `22.7–45.9%` | `31.6–55.9%` | **`28.6–52.6%`** |
| Macro-F1 | `0.292` | `0.422` | **`0.398`** |
| Binary foul-vs-legal accuracy / AUC | `66.7%` / `0.594` | `76.7%` / `0.806` | **`71.7%` / `0.675`** |
| `No Foul` (legal guarding) recall | `5%` | `70%` | **`60%`** |
| Mean winning-class confidence | `0.403` | `0.446` | **`0.551`** |
| ECE / Brier (lower is better) | `0.087` / `0.664` | `0.102` / `0.648` | **`0.218` / `0.733`** |
| Mean decision + whistle-cue latency (MPS) | `10.81 s` | `7.15 s` | **`6.30 s`** |

- **Round 2 vs. Round 1 is not statistically significant** (paired McNemar `p = 0.815`).
- The legacy checkpoint called a foul on `19/20` legal plays; both later rounds fixed most of that.
- Round 2 predictions are more decisive (higher winning confidence) but not more accurate, so the model is **over-confident** (higher ECE and Brier).
- Block vs. charge remains the main failure: Round 2 confuses Defensive and Offensive on `19/40` foul plays, and their one-vs-rest AUCs (`0.49`, `0.51`) are at chance.

![Confusion matrices: legacy vs. Round 2](reworked-AI-Ref/docs/figures/fig1_confusion_matrix_comparison.png)

### 5.3 Simulated Human-in-the-Loop Progression (Round 2)

| Stage | Fine-tune time (MPS) | 3-class acc | Macro-F1 | Binary acc | Binary AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `+0` base (production) | — | **`40.0%`** | **`0.398`** | **`71.7%`** | `0.675` |
| `+25` plays | `5.90 s` | `36.7%` | `0.361` | `70.0%` | `0.676` |
| `+50` plays | `7.33 s` | `36.7%` | `0.364` | `68.3%` | `0.676` |
| `+75` plays | `8.56 s` | `33.3%` | `0.324` | `66.7%` | `0.670` |

The progression is **non-monotonic**, and adding simulated reviewer plays did **not** improve test accuracy (Round 1 was also non-monotonic: `40.0 / 38.3 / 43.3%`). What it does show is that a fine-tune cycle takes `6–9 s` on a laptop, so the review-and-retrain workflow is practical; its accuracy benefit is not yet demonstrated.

![Simulated human-in-the-loop progression](reworked-AI-Ref/docs/figures/fig2_human_in_the_loop_progression.png)

### 5.4 Ablation (Round 2 base, test-time stream/view removal)

| Variant | 3-class acc | Macro-F1 | Binary acc | Binary AUC |
| :--- | :---: | :---: | :---: | :---: |
| 16-D pose only | `33.3%` | `0.240` | `68.3%` | `0.679` |
| `Swin3D-S` visual only, single view | `28.3%` | `0.188` | `66.7%` | `0.634` |
| Dual stream, single view (no VARS) | `35.0%` | `0.341` | `63.3%` | `0.630` |
| **Dual stream + VARS (production)** | **`40.0%`** | **`0.398`** | **`71.7%`** | `0.675` |

Single-stream variants collapse toward predicting Offensive Foul. The full model is best, but row differences are a few plays and should be read as directional.

![Ablation study](reworked-AI-Ref/docs/figures/fig3_ablation_study.png)

### 5.5 Whistle Placement & Calibration

**Whistle self-consistency vs. tracker contact peak** (no human whistle timestamps available; all rows scored against the Round-2 tracker peak):

| Whistle logic | MAE | Median | Within ±0.5 s | Within ±1.0 s |
| :--- | :---: | :---: | :---: | :---: |
| Legacy | `3.15 s` | `2.57 s` | `26.7%` | `35.0%` |
| Round 1 | `2.81 s` | `2.07 s` | `31.7%` | `40.0%` |
| Round 2 | `0.17 s` | `0.03 s` | `96.7%` | `98.3%` |

Round 2's whistle selector and this reference share the same impact signal, so close agreement is expected and is **not** evidence of matching real officials. The concrete evidence is qualitative: on `0022600196_2132_05.mp4` the proposed whistle moved from `15.62 s` (a replay tail after a camera cut) to `9.34 s` (live play), VARS attention no longer collapses onto one window, and visual checks of the whistle frame on 3 demo clips show live on-ball contact.

![ROC curves, whistle self-consistency, calibration](reworked-AI-Ref/docs/figures/fig4_roc_and_calibration.png)

### 5.6 Latency (Apple Silicon MPS)

| Stage | Legacy | Round 2 |
| :--- | :---: | :---: |
| Ball tracking (`Basketball-YOLO11s` + RTS Kalman + ByteTrack) | `5.29 s` | `4.51 s` |
| 16-D pose multi-window crop (`YOLOv11n-Pose`) | `1.49 s` | `1.30 s` |
| `Swin3D-S` + VARS + flip TTA | `4.04 s` | `0.49 s` |
| **Decision + whistle cue (test-60 mean)** | **`10.81 s`** | **`6.30 s`** |
| End-to-end incl. 540p H.264 HUD video (demo-10 mean) | `25.40 s` | `15.44 s` (`8.04 s` + `7.40 s` render) |
| Tab 2 fine-tune (`+25 / +50 / +75`) | — | `5.90 / 7.33 / 8.56 s` |

> [!IMPORTANT]
> Figure 5's "Standard NBA review ~135 s" bar and its ×-faster labels use an **unsourced** estimate from the project brief. Public reporting puts typical NBA Replay Center reviews closer to **30–45 s**. Quote the measured latencies above, not the multipliers. Whether the co-pilot actually shortens official reviews would need a user study.

![Latency breakdown](reworked-AI-Ref/docs/figures/fig5_var_latency_speedup.png)

---

## 6. Project Layout, Dataset CSVs, Hardware & Quickstart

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
│   │   ├── tubes/                            # 675 16-frame RGB + 16-D pose .pt tubes (527 plays: 450 base + 75 reviewer pool + Studio saves)
│   │   ├── test/                             # 10 instant demo clips (+ 60-play game-disjoint test_onball.csv)
│   │   └── annotated/                        # Rendered single Ball-Box VAR videos & test_rulings.json
│   ├── docs/                                 # SLIDESHOW_AND_PAPER_DATA.md, 300-DPI figures/fig1..5.png & math guides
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
| [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) | **`60` balanced plays** (`20` per class across `29` isolated NBA games; `10` demo clips in `data/test/`) | Multi-season Replay Archive + L2M (`0%` `game_id` overlap with training/tuning) | Strictly game-disjoint held-out benchmark evaluated via `python -m ai_ref predict --full-test` (or `--test-dir` for the 10-clip quick demo pack). |

### Auto-Detected Hardware Profiles

[`ai_ref/profiles.py`](reworked-AI-Ref/ai_ref/profiles.py) automatically adapts batch sizes, scan frame rates, TTA, and crop resolutions to your machine:

| Setting | Cloud Training (`colab-t4`, `~12.7 GB` RAM / `15 GB` T4) | Local Laptop (`local-lite`, Apple Silicon `MPS` / `CPU`) |
| :--- | :--- | :--- |
| **Dataset Scale** | `1,850` balanced NBA clips (`3,200+` on High-RAM GPUs) | `60–1,230+` clips locally (or run pre-trained `.pt` directly) |
| **Tracking & Inference** | `Basketball-YOLO11s` + `YOLOv11s-Pose`, `224×224` + Flip TTA | `Basketball-YOLO11s` + `YOLOv11n-Pose`, resolution-matched eval + MPS Flip TTA |
| **Training Mode** | Unfreezes `Swin3D-S` Stages 3–4 + top heads (`24` epochs) | Cached-backbone fast fine-tuning (`~6–9 s` measured for `600–670` tubes on MPS) |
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
python -m ai_ref predict --test-dir                             # Quick-benchmark 10 demo clips in data/test/ + render H.264 HUD MP4s
python -m ai_ref predict --full-test --no-render                # Evaluate full 60-play game-disjoint held-out test_onball.csv benchmark
python -m ai_ref scrape --max-clips 300                         # Refresh live NBA Replay + L2M manifests & clips
python -m ai_ref preprocess                                     # Extract single Ball-Box + 16-D pose tubes
python -m ai_ref train --epochs 14                              # Train or warm-start fine-tune AI Referee Co-Pilot
python -m unittest discover -s tests -p "test_*.py" -v          # Run full unit & live Tornado HTTP test suite
```

> [!TIP]
> **Train Full-Scale Weights in the Cloud & Explore Full Paper Data:** Open [`reworked-AI-Ref/AI_Referee_Colab_T4.ipynb`](reworked-AI-Ref/AI_Referee_Colab_T4.ipynb) in Google Colab (**Runtime → T4 GPU → Run all**), then drop the downloaded `best_ai_ref.pt` into `reworked-AI-Ref/weights/`. For copy-paste paper tables, LaTeX equations, 12-slide presentation bullets, and 300-DPI charts, see **[`docs/SLIDESHOW_AND_PAPER_DATA.md`](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md)** alongside [`docs/ARCHITECTURE.md`](reworked-AI-Ref/docs/ARCHITECTURE.md), [`docs/DATA_PIPELINE.md`](reworked-AI-Ref/docs/DATA_PIPELINE.md), [`docs/ON_BALL_RULES.md`](reworked-AI-Ref/docs/ON_BALL_RULES.md), and [`docs/COLAB_AND_LOCAL_GUIDE.md`](reworked-AI-Ref/docs/COLAB_AND_LOCAL_GUIDE.md).

---

## 7. Data Sources, Officiating Workflows, Pretrained Weights & References

### Official NBA Data, Officiating Rulebooks & Broadcast Replay Systems
1. **NBA Official Replay Center (Secaucus, NJ) & Archive** (multi-angle broadcast review clips, Coach's Challenge rulings & synchronized replay desk workflow): [official.nba.com/replay](https://official.nba.com/replay/) · [official.nba.com/archive](https://official.nba.com/archive/)
2. **NBA Last Two Minute (L2M) Officiating Reports** (`CC`, `CNC`, `INC`, `IC` play-by-play officiating audits & `stats.nba.com` / `videos.nba.com` CDN clips through `2026-27`): [official.nba.com/2026-27-nba-officiating-last-two-minute-reports](https://official.nba.com/2026-27-nba-officiating-last-two-minute-reports/)
3. **NBA Official Rulebook — Rule 12B (Personal & On-Ball Fouls, Legal Guarding Position, Block/Charge & Verticality Principle) & NBA Video Rulebook**: [official.nba.com/rule-no-12-fouls-and-penalties](https://official.nba.com/rule-no-12-fouls-and-penalties/) · [videorulebook.nba.com](https://videorulebook.nba.com/)
4. **Sony Hawk-Eye Innovations — Synchronized Multi-Angle Replay & Optical Officiating Systems** (workflow inspiration for the 5-angle `CAM 01..05` VARS matrix, SMPTE jog/shuttle transport & multi-track contact/whistle oscilloscope UI): [hawkeyeinnovations.com/sports/basketball](https://www.hawkeyeinnovations.com/sports/basketball)

### Pretrained Detection, Pose & 3D Video Checkpoints
5. **Basketball-YOLO11s Fine-Tuned Broadcast Detectors** — `boris-gans/basketball-yolo11s-detect` ([huggingface.co/boris-gans/basketball-yolo11s-detect](https://huggingface.co/boris-gans/basketball-yolo11s-detect)) & `Adit-jain/Basketball-yolo11s` ([huggingface.co/Adit-jain/Basketball-yolo11s](https://huggingface.co/Adit-jain/Basketball-yolo11s)) for ball, rim, referee suppression, and semantic player-action cues (`in-possession`, `jump-shot`, `layup-dunk`, `shot-block`).
6. **Ultralytics `YOLOv11` & `YOLOv11n-Pose` / `YOLOv11s-Pose`** — Real-time object detection & 17-keypoint confidence-gated human pose estimation: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
7. **Torchvision `Swin3D-S` & `R(2+1)D-18` (`KINETICS400_V1`)** — Kinetics-400 pretrained 3D spatiotemporal video backbones: [pytorch.org/vision/stable/models.html](https://pytorch.org/vision/stable/models.html#video-classification)

### Key Academic Foundations
8. **VARS & X-VARS (`SoccerNet-MVFoul` Multi-View Video Assistant Referee)** — Held et al., *CVPRW 2023*: [arXiv:2304.04617](https://arxiv.org/abs/2304.04617) · Held et al., *CVPRW 2024*: [arXiv:2404.06332](https://arxiv.org/abs/2404.06332)
9. **Video Swin Transformer (`Swin3D`)** — Liu et al., *CVPR 2022*: [arXiv:2106.13230](https://arxiv.org/abs/2106.13230) & **R(2+1)D Spatiotemporal Convolutions** — Tran et al., *CVPR 2018*: [arXiv:1711.11248](https://arxiv.org/abs/1711.11248)
10. **Gated Attention Multiple-Instance Learning** — Ilse, Tomczak, & Welling, *ICML 2018*: [arXiv:1802.04712](https://arxiv.org/abs/1802.04712)
11. **ByteTrack Multi-Object Tracking & RTS Forward-Backward Kalman Smoothing** — Zhang et al., *ECCV 2022*: [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) · Rauch, Tung, & Striebel, *AIAA Journal 1965*: [doi:10.2514/3.3166](https://doi.org/10.2514/3.3166)
12. **SpaceJam Basketball Pose Action Recognition** — Francia et al., *2022*: [github.com/simonefrancia/SpaceJam](https://github.com/simonefrancia/SpaceJam)
13. **`L2-SP` Starting-Point Regularization, Focal Loss, Class-Balanced Loss & Temperature Calibration** — Xuhong, Grandvalet, & Davoine (*ICML 2018*, [arXiv:1802.01483](https://arxiv.org/abs/1802.01483)) · Lin et al. (*ICCV 2017*, [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)) · Cui et al. (*CVPR 2019*, [arXiv:1901.05555](https://arxiv.org/abs/1901.05555)) · Guo et al. (*ICML 2017*, [arXiv:1706.04599](https://arxiv.org/abs/1706.04599))
