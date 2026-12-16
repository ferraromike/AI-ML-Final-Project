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
> **Core Co-Pilot Idea:** During a Coach's Challenge or replay review, officials scrub several broadcast angles to find first contact. **NBA VAR Co-Pilot** automates that search alongside human officials (never replacing referees): in **`6.81 s`** mean decision time on full-HD clips on a laptop (`7.64 s` decision / `15.07 s` end-to-end with a standardized `960×540` H.264 HUD video across all `25` HD clips in `data/test/`), it adapts a single `ball_box` per camera shot, proposes a calibrated NBA Rule 12 call, and cues the video to a proposed impact-onset whistle frame. Officials can inspect **36 HD human-titled recommended test clips** (`17×1080p + 19×720p`) out of the box, pin foul/clean frames in **`Play Review`**, and run cached warm-start fine-tuning in **`Fine-Tune Model`** in **`8.4–10.4 s`**.
>
> **Pure-HD Single-Shot Validation-Selected Benchmark (`N = 90` Game-Disjoint Held-Out Plays across `59` Isolated NBA Games):** All `613` legacy `320×180` SD Replay clips were upgraded to native `1280×720` HD (`0` non-HD videos remaining anywhere), eliminating both HUD distortion and an SD-vs-HD spatial-resolution shortcut between Replay and L2M clips. Under strict `Val-120`-only selection (`Base-600` reached **`60.00%` `Val-120` acc**, installing `base_dual_vars_0human` before `Test-90` was loaded), the installed model reaches **`37.78%` 3-class accuracy (`34/90`, `+8.89 pp` vs. Legacy `28.89%`, CI `28.5–48.1%`, `Macro-F1 = 0.3650` vs. `0.2074`)** and **`46.67%` (`14/30`, `+20.00 pp` vs. Legacy `26.67%`, `Macro-F1 = 0.4587`)** on the **Virgin `New-30` cohort**; adding `+75` simulated reviewer plays reaches **`41.11%` (`37/90`, `Macro-F1 = 0.4086`; `45.83%` vs. `25.00%` Legacy on the `24`-clip `data/test/` pack)**, though on pure-HD footage at `N = 90` paired McNemar tests remain directional (`p = 0.2430` `+0` vs. Legacy; `p = 0.1352` `+75` vs. Legacy). See **[Section 5](#5-experimental-benchmarks--limitations)** and **[`SLIDESHOW_AND_PAPER_DATA.md`](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md)**.

> [!IMPORTANT]
> **One Clean Ball Box on Screen:** Output videos draw **only one smooth bounding box (`ball_box`) locked onto the basketball**—never cluttering the broadcast with 10 player boxes—while Offense/Defense tracking and 2D pose mechanics run under the hood.

---

## System at a Glance (Simplified Overview of Everything)

If you want the whole project explained simply in one place, here is how every piece fits together:

1. **Official NBA Data Pipeline (`Stage 1` — `ai_ref/scrapers/`):**
   - Scrapes real NBA broadcast review clips and official rulings from two public sources through the **`2026-27` season**: the **NBA Replay Center Archive** (`6,195` seed + live delta) and **NBA Last Two Minute (L2M) Officiating Reports** (`2,517` seed + live delta).
   - Filters out off-ball fouls, moving screens, loose-ball rebounds, and technicals across a **100%-HD video corpus** (`613/613` `320×180` SD Replay clips upgraded to native `1280×720` HD; `0` non-HD clips remaining): **`8,744` verified non-test plays** (`+121` live-scraped) in [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) plus a **strictly game-disjoint `90`-play (`30:30:30`) pure-HD held-out test benchmark** across **`59` isolated NBA games** in [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) (`25` HD MP4s in [`data/test/`](reworked-AI-Ref/data/test/) = `12×1080p + 13×720p`) with zero `game_id` overlap.
2. **Ball Tracking & Body Mechanics (`Stage 2` — `ai_ref/tracking/`):**
   - **`Basketball-YOLO11s`** finds the basketball, player actions (`in-possession`, `jump-shot`, `layup-dunk`, `shot-block`), and referees (ignoring referees so sideline officials never trigger false contact).
   - An **RTS Kalman Smoother with Per-Camera-Shot Adaptive Box Sizing** keeps a single square **`ball_box`** (`[0.24..0.56]` of frame height per shot across wide court angles vs. baseline zooms) smoothly locked onto the basketball onto a standardized **`960×540` proportional HUD**, while **ByteTrack** maintains persistent **Offense (Ball-Carrier)** and **Defense (Primary Defender)** identities.
   - **`YOLOv11-Pose`** extracts 17 body joints inside the cropped ball window and turns them into **16 simple physical measurements per frame** (defender set vs. sliding, hand-on-ball vs. wrist slap, vertical jump vs. lean-in, off-arm push-off, landing space).
3. **Dual-Stream Neural Referee (`Stage 3` — `ai_ref/models/` & `ai_ref/inference/`):**
   - For each 16-frame contact window (or replay angle), a **`Swin3D-S` 3D Video Transformer** reads pixel-level visual contact (`768-D`) while a **3-Phase Temporal Role & Whistle Encoder** reads the 16-D body-mechanics timeline (`192-D`, explicitly contrasting **`Pre-Contact [0..5]` → `Impact [5..11]` → `Post-Contact [11..16]`** under **NBA Rule 12B**) and scores impact-onset whistle frames.
   - **Soft-Clamped VARS Multi-View Attention** combines multiple angles/windows without one-hot view collapse, automatically weighting clear, unobstructed impact views while anchoring primary whistles to live Shot-0 broadcast action rather than post-cut replay tails.
   - **Coherent Shared Whistle Calibration (Default `0.65`):** Converts raw neural scores into coherent `P(Foul)` (`Defensive + Offensive`) and 3-class probabilities (`No Foul`, `Defensive Foul`, `Offensive Foul`) identically across Python and the browser UI—eliminating any visual bar paradox when a split foul is called.
4. **Simplified, Uncluttered `NBA VAR Co-Pilot` Web App (`Stage 4` — `app.py` & `ai_ref/ui/web_app.py`):**
   - Clean, video-first dark VAR console inspired by the **NBA Official Replay Center (Secaucus, NJ)** and **Sony Hawk-Eye multi-angle workflows**, built on an **Async Python Tornado backend** paired with a **zero-build Vanilla HTML5 + CSS3 + ES6 JavaScript + HTML5 `<canvas>` SPA** (plus an optional **Gradio** fallback).
   - **Tab 1 (`Play Review`)** offers **36 human-titled recommended held-out test clips** with `All | No Foul | Def Foul | Off Foul` filter pills and 1-click/double-click analysis, a clean verdict card (`Confirmed / Call Stands / Close Call`), primary **`Whistle Sensitivity`** slider (`< 0.5 ms` live recalibration) with progressive-disclosure **`Advanced Controls ▾`**, frame-stepping transport + **`Jump to Whistle`** (`? Keys` hotkey popover), slim **`Angle 1..5`** camera pills, and a single interactive **`<canvas>` Contact & Whistle Timeline**.
   - **Tab 2 (`Fine-Tune Model`)** caches 3D video embeddings once so analysts can warm-start fine-tune the co-pilot across `842–939` clean HD NBA tubes + saved frame overrides (`L2-SP` + Gaussian KL whistle loss) in **`8.4–10.4 s` on a laptop** and hot-reload updated weights into Tab 1.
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
- **Fast Local Retraining Workflow (`8.4–10.4 s`):** When a replay official overrides a borderline call or refines a whistle timestamp in **Tab 1**, saving that correction (`user_`-prefixed `2.5×` active-learning priority + Gaussian KL whistle target $\sigma = 0.85$) and running **Tab 2** cached warm-start fine-tuning (`L2-SP` anchored) completes in `8.39–10.38 s` across `842–939` pure-HD tubes on a laptop (see Section 5 for single-shot evaluation).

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
        SRC["NBA Replay Archive + L2M Reports -> 8,744 Training + 90 Held-Out Test Plays"]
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
| **1. Data Curation** | `official.nba.com` archives & L2M reports | Scrapes & filters verified Rule 12 plays through Dec 2026 (`+121` live-scraped), interleaving Replay + L2M clips across all 3 classes while isolating `90` test plays. | [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) (`8,744` plays), [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) (`90` plays), & `.mp4` clips. |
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
  - **Possession Bridging, RTS Kalman Smoother & Per-Shot Adaptive Box Sizing:** Bridges brief ball occlusions using the active ball-handler's upper torso, applies a **Forward-Backward Rauch-Tung-Striebel (RTS) Kalman Smoother**, and adapts `ball_box` side per camera shot (`clip(1.75 * shot_bh * scale, 0.24 * min_dim, 0.56 * min_dim)`) so multi-angle Replay clips cutting between wide court views and tight baseline zooms never render oversized boxes, while output HUD videos standardize to a crisp **`960×540`** `16:9` canvas (`186×78` proportional scorebug).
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
| `/api/samples` & `/api/fetch_demo_clip` | `GET` / `POST` | Returns **36 human-titled recommended held-out test clips** (`All / No Foul / Def Foul / Off Foul`, zero training tubes) or fetches a demo clip. |
| `/api/evaluate` & `/api/eval_progress` | `POST` / `GET` | Runs full tracking + `Swin3D-S` + VARS inference + H.264 HUD rendering asynchronously with real-time progress. |
| `/api/add_sample` | `POST` | Saves deterministic BLAKE2b-keyed `.pt` training tubes using user-pinned `foul_frame_idx` & `no_foul_frame_idx` in `< 1 s`. |
| `/api/build_base_dataset` & `/api/base_dataset_status` | `POST` / `GET` | Expands a class-balanced real NBA base tuning dataset from `onball_plays.csv` in a background worker thread. |
| `/api/tune` & `/api/tune_status` | `POST` / `GET` | Launches `frozen_cached` or `partial_finetune` training, streams per-epoch Loss/F1/Confusion Matrix telemetry, and hot-reloads weights. |
| `/samples/*`, `/uploads/*`, `/annotated/*` | `GET` | HTTP byte-range `<video>` streaming handlers enabling frame-accurate browser seeking and slow-motion replay. |

### What You Can Do in the Simplified 2-Tab `NBA VAR Co-Pilot` Console

- **Clean Top Bar (`NBA VAR Co-Pilot`):**
  - Minimalist dark VAR interface with **2 clean tabs** (**`Play Review`** and **`Fine-Tune Model`**) and **3 quiet status pills** (`MPS Ready`, active checkpoint `best_ai_ref.pt`, and corpus tube count) with zero broadcast-jargon clutter.
- **Tab 1 — `Play Review` (Spacious, Video-First Replay Desk):**
  - **36 HD-Only Human-Titled Recommended Test Clips + Class Filters:** Browse **36 strictly held-out HD NBA test clips** (`>= 960×540`: `17×1080p + 19×720p`; `12 No Foul`, `12 Def Foul`, `11 Off Foul`, `1 Demo`; `25` HD clips pre-populated in `data/test/`) with uniform `16:9` (`object-fit: contain`) framing, readable matchup/action titles (e.g., *Maxey vs Giddey Shot*, *Wizards @ Knicks (Q4)*, *Caruso vs Doncic Charge*), filter pills (**`All` | `No Foul` | `Def Foul` | `Off Foul`**), 1-click preview, and double-click immediate **`Analyze Play`** (plus drag-and-drop `Upload Video`).
  - **Progressive Disclosure Controls (`< 0.5 ms` Live Recalibration):** Only **`Whistle Sensitivity`** (`Strict ↔ Sensitive`, default `0.65`) is shown by default; **`Advanced Controls ▾`** (`<details>`, closed by default) neatly houses `Charge ↔ Block Bias`, `Temperature`, `Trim Start/End`, `Model Checkpoint`, `Compute Profile`, `Ball Detector`, `Ball-Box Scale`, `HUD Speed`, and overlay toggles while preserving 100% of functionality.
  - **Clean Verdict Card, Transport & Single `<canvas>` Timeline:** Shows the clear call (`Defensive Foul` / `Offensive Foul` / `No Foul`), confidence badge (`Confirmed` / `Call Stands` / `Close Call`), `XX% Foul Prob`, `Whistle @ X.XXs`, 3 coherent Rule 12 bars, view-mode pills (`VAR Video` | `Side-by-Side` | `Original`), frame-stepping transport (`-5f / -1f / ▶ Play / +1f / +5f`, `0.25x / 0.5x / 1x`, **`Jump to Whistle`**, `? Keys` hotkey popover for `Space`, `←/→`, `Shift+←/→`, `W`, `F`, `C`), slim clickable **`Angle 1..5`** pills, a single interactive **`<canvas>` Contact & Whistle Timeline**, compact **`Correct Call`** (`Mark Foul [F]` / `Mark Clean [C]` + `Save to Dataset`), and a collapsed `Session History & Technical JSON ▾` drawer.
- **Tab 2 — `Fine-Tune Model` (`8.4–10.4 s` Cached Warm-Start Updates):**
  - **Dataset Summary & HD-Default Expander:** Displays clean pure-HD corpus counts (`939` tubes across `675` non-test plays pre-installed in `data/tubes/`) and expands balanced real `1280×720` HD NBA clips (`replay_quality="hd"`) from `onball_plays.csv` in the background.
  - **1-Click Training + `Advanced Training Options ▾`:** Simple `Epochs`, `Save Name`, and **`Train Model`** workflow (with `Backbone`, `Mode`, `LR`, `Gamma`, `Dropout` tucked inside `Advanced Training Options ▾`), fine-tuning on cached `Swin3D-S` embeddings with `L2-SP` + Gaussian KL whistle loss in **`8.39–10.38 s`** on Apple Silicon MPS and hot-reloading into Tab 1.

---

## 5. Experimental Benchmarks & Limitations

> **Full tables, equations, 12-slide presentation blueprint, and figure captions:** [`reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md`](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md). All numbers below come from the pure-HD single-shot `final_benchmark_results.json` & `hd_resolution_audit.json` (`protocol = "single_shot_validation_selected_zero_test_peeking"`).

### 5.1 100%-HD Resolution Upgrade & Strictly Game-Disjoint Split (`446` NBA Games, `0%` Overlap)

Auditing all `1,365` local MP4s revealed `613` `320×180` SD Replay Center clips alongside `752` HD clips. All **`613/613` (`100%`) SD files were upgraded to native `1280×720` HD** from the NBA CDN (`0` non-HD clips left anywhere: `data/raw/` = `657×1080p + 683×720p`; `data/test/` = `12×1080p + 13×720p`; Web UI Recommended = `17×1080p + 19×720p`), purging stale SD embeddings and re-extracting all `380` affected plays with per-shot adaptive `ball_box` sizing. This fixed HUD/box scaling AND eliminated an **SD-vs-HD spatial-blur shortcut** between Replay and L2M sources:

| Partition (`100%` `>= 720p` HD) | Isolated Games | Plays | Clean HD `.pt` Tubes | `No` / `Def` / `Off` | Source Breakdown (`L2M : Replay`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure-HD Base Corpus (`Base-600`)** | `353` | `600` | **`842`** | `200 / 200 / 200` | `No` `147:53` *(17.7× more Replay)* · `Def` `101:99` · `Off` `17:183` |
| **Simulated Reviewer Pool (`HITL-75`)** | `34` | `75` | **`97`** | `25 / 25 / 25` | Pre-labeled disjoint plays (`user_` `2.5×` weight + pinned whistle KL) |
| **Held-Out Test ([`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv))** | **`59`** | **`90`** | `450` eval windows | **`30 / 30 / 30`** | `54 L2M : 36 Replay` (`No` `22:8` · `Def` `15:15` · `Off` `17:13`) |

![Colab Cell 4 — Full Manifest (8,744 Plays) & Downloaded Pure-HD Split (1,340 Clips)](reworked-AI-Ref/docs/figures/colab_cell4_dataset_split.png)
*`AI_Referee_Colab_T4.ipynb` Cell 4 output: Full `onball_plays.csv` manifest (`8,744` verified non-test plays: `3,596` `no_foul`, `4,542` `defensive_foul`, `606` `offensive_foul`) and downloaded pure-HD `data/raw/` corpus (`1,340` `720p`/`1080p` clips: `679` / `380` / `281`).*

![Colab Cell 5 — 8-Frame Stabilized 1:1 Ball-Box Action-Tube Crop (224x224, f=0..f=14)](reworked-AI-Ref/docs/figures/colab_cell5_ball_box_tube.png)
*`AI_Referee_Colab_T4.ipynb` Cell 5 output: `224×224` stabilized `1:1` `ball_box` action-tube crop (`l2m_0022600021_2151_02`, `defensive_foul`, `f=0..f=14`) tracking the dribble drive, paint gather, defender body-contact foul at the rim, and shot release.*

### 5.2 Pure-HD Single-Shot Headline Results (`N = 90` & Virgin `New-30`)

On pure-HD tubes, `Base-600` jumped to **`60.00%` `Val-120` accuracy (`0.5905` Macro-F1)**, edging `+25/+50/+75` (`57.50% / 57.50% / 56.67%`) on `Val-120`; honoring zero-peeking selection, `base_dual_vars_0human` was installed as `best_ai_ref.pt`:

| Metric | Legacy Pre-Fix (`N = 90`) | **Installed Prod Base `+0` (`N = 90`)** | Sim. Reviewer `+75` (`N = 90`) | **Virgin `New-30` (`+0` Base / `+75` Reviewer)** |
| :--- | :---: | :---: | :---: | :---: |
| **`Val-120` Selection Acc / Macro-F1** | — | **`60.00%` / `0.5905`** *(selected)* | `56.67%` / `0.5534` | Locked before loading `Test-90` |
| **3-Class Rule 12 Accuracy** | `28.89%` (`26/90`) | **`37.78%` (`34/90`)** | **`41.11%` (`37/90`)** | **`46.67%` (`14/30`)** / **`46.67%` (`14/30`)** *(vs `26.67%` Legacy)* |
| **95% Wilson Confidence Interval** | `20.54–38.96%` | **`28.46–48.10%`** | **`31.51–51.44%`** | **`30.23–63.86%`** *(Legacy `14.18–44.45%`)* |
| **Exact Paired McNemar Tests** | — | vs. Legacy: `p = 0.2430` (`22:14`) | vs. Legacy: `p = 0.1352` (`28:17`) | `+75` vs. `+0`: `p = 0.5488` (`7:4`) |
| **3-Class Macro-F1** | `0.2074` | **`0.3650`** (`+0.1576`) | **`0.4086`** (`+0.2012`) | **`0.4587`** / **`0.4663`** *(vs `0.1992` Legacy)* |
| **Per-Class F1 (`No` / `Def` / `Off`)** | `0.065` / `0.130` / `0.427` | `0.261` / `0.364` / **`0.471`** | **`0.385` / `0.448`** / `0.393` | Balanced 3-class recovery vs. `81%` Off collapse |
| **Binary Foul Acc / OvR Macro AUC** | `67.78%` / `0.4889` | `62.22%` / **`0.5357`** | `64.44%` / **`0.5461`** | **`70.00%`** (`+0`) / `66.67%` (`+75`) |
| **Mean Win Conf / ECE / Brier** | `0.441` / `0.1628` / `0.7019` | **`0.570` / `0.1923` / `0.7583`** | `0.570` / `0.2311` / `0.7469` | `24`-clip `data/test/` acc: `45.83%` (`+75`) vs `25.00%` Legacy |
| **Full-HD Decision + Whistle Cue (`MPS`)** | `7.31 s` *(10.81s unopt.)* | **`6.81 s`** (`Test-90`) | **`6.81 s`** (`Test-90`) | **`7.64 s`** decision / **`15.07 s`** w/ `960×540` HUD (`25` clips) |

![Colab Cell 7 — Training & Validation Focal Loss, Macro-F1 / Accuracy Convergence, and Best Val-120 3x3 Confusion Matrix](reworked-AI-Ref/docs/figures/colab_cell7_training_convergence.png)
*`AI_Referee_Colab_T4.ipynb` Cell 7 output (from installed `weights/best_ai_ref.pt` across `18` epochs on `480` train / `120` `Val-120` plays): Class-Balanced Focal Loss, Validation Macro-F1 / Balanced Accuracy / Accuracy convergence (best epoch `11`: `60.00%` `Val-120` Acc, `0.5905` Macro-F1), and Best Validation `3×3` Confusion Matrix `[[20, 9, 11], [9, 19, 12], [2, 5, 33]]`.*

### 5.3 Simulated Reviewer-Pool Progression (`N = 90` Pure-HD)

| Stage (`Base-600` `842` Tubes + Disjoint Pool) | Tune Time (`MPS`) | `Val-120` Acc / F1 | `Test-90` 3-Class Acc | `Test-90` Macro-F1 | Binary Acc / AUC | Virgin `New-30` Acc | 24-Clip `data/test/` Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Base (`+0`, Installed Prod)** | — | **`60.00%` / `0.5905`** | **`37.78%`** | **`0.3650`** | `62.22%` / `0.5389` | **`46.67%`** | `29.17%` |
| **Sim. Reviewer (`+25` Plays)** | `8.39 s` | `57.50%` / `0.5677` | **`41.11%`** | `0.4072` | **`65.56%` / `0.5539`** | `43.33%` | **`45.83%`** |
| **Sim. Reviewer (`+50` Plays)** | `8.83 s` | `57.50%` / `0.5753` | `40.00%` | `0.3880` | `63.33%` / `0.5367` | `43.33%` | `41.67%` |
| **Sim. Reviewer (`+75` Plays)** | `10.38 s` | `56.67%` / `0.5534` | **`41.11%`** | **`0.4086`** | `64.44%` / `0.5406` | **`46.67%`** | **`45.83%`** |

### 5.4 Modality & Multi-View Architectural Ablations (`N = 90` Pure-HD)

| Architectural Variant (`N = 90`) | 3-Class Acc (95% CI) | Macro-F1 | OvR Macro AUC | Binary Foul Acc / AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1. 16-D Pose Kinematics Only** | `36.67%` (`27.5–47.0%`) | `0.3359` | `0.5126` | `68.89%` / `0.5528` |
| **2. `Swin3D-S` Visual (Single-View)** | `30.00%` (`21.5–40.1%`) | `0.2393` | `0.4478` | `66.67%` / `0.4506` |
| **3. Dual-Stream (Single-View, No VARS)** | `31.11%` (`22.5–41.3%`) | `0.2846` | `0.4606` | `56.67%` / `0.4250` |
| **4. Dual-Stream + VARS (`+0` Clean Base)** | **`37.78%` (`28.5–48.1%`)** | **`0.3650`** | **`0.5357`** | `62.22%` / `0.5389` |
| **5. Dual-Stream + VARS (`+75` Reviewer)** | **`41.11%` (`31.5–51.4%`)** | **`0.4086`** | **`0.5461`** | `64.44%` / `0.5406` |

### 5.5 Whistle Self-Consistency, Multi-Shot HUD Verification & Full-HD MPS Latency

- **Whistle Self-Consistency vs. Tracker Contact Peak (`N = 90`):** No human whistle timestamps exist in NBA metadata. Measured against `BallCentricTracker`'s impact peak, offset drops from `2.222 s` MAE (`40.00% ≤ ±0.5 s`, Legacy) to **`0.070 s` MAE / `0.050 s` median (`98.89% ≤ ±0.5 s`, `100.0% ≤ ±1.0 s`)**. Qualitative whistle & multi-shot visual checks confirmed `0022600196_2132_05.mp4` moved from `15.62 s` (replay tail) → **`9.34 s`** (live Shot 0) and `rep_0022600085_55754` adapted its `ball_box` cleanly across wide (`269 px`), zoom (`341 px`), and second wide (`281 px`) angles on a crisp `960×540` HUD.
- **Full-HD Stage Latency (Apple Silicon MPS):** `4.85 s` (`Basketball-YOLO11s` + per-shot RTS Kalman on `720p`/`1080p` HD) + `1.47 s` (`16-D YOLOv11n-Pose` crop) + `0.49 s` (`Swin3D-S` + VARS + Flip TTA) = **`6.81 s` (`6.813 s`) decision + whistle cue** on `Test-90`; **`15.07 s` (`15.073 s`) end-to-end** (`7.64 s` decision + `7.44 s` `960×540` H.264 HUD render) across all `25` full-HD clips in `data/test/`. (Additional held-out test-set charts live in [`reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md`](reworked-AI-Ref/docs/SLIDESHOW_AND_PAPER_DATA.md).)

### 5.6 Limitations & Threats to Validity

> [!WARNING]
> 1. **Statistical Power After Removing the SD/HD Shortcut (`N = 90`):** Upgrading `613` `320×180` Replay clips to `1280×720` HD removed a spatial-blur shortcut between Replay and L2M clips. On pure-HD footage, gains over Legacy (`+8.89 pp` at `+0`, `p = 0.2430`; `+12.22 pp` at `+75`, `p = 0.1352`; `+20.00 pp` on Virgin `New-30`) and `+75` over `+0` (`p = 0.5488`) are directional and do not reach $p < 0.05$ at `N = 90`.
> 2. **`Orig-60` Design History vs. Virgin `New-30`:** Round 3 selected checkpoints strictly on `Val-120` with zero test peeking (`46.67%` on untouched `New-30`), though `Orig-60` (`33.33%` at `+0`, `38.33%` at `+75`) had prior module-design exposure.
> 3. **Self-Referenced Whistle Metric & Simulated Reviewers:** `0.070 s` MAE measures self-consistency with the tracker's own contact peak (no human whistle ground truth exists), and the `+25/+50/+75` pool uses pre-labeled disjoint plays rather than live officiating sessions.
> 4. **Residual `Offensive Foul` Camera Skew & Fig. 5 Baseline:** Replay `no_foul` rose `17.7×` (`3 → 53`) and `defensive_foul` is `101:99`, while `offensive_foul` remains `183:17` Replay-heavy (IPW-mitigated). Fig. 5's `~135 s` manual review bar is an unsourced project-brief estimate (`~30–45 s` in public NBA Replay Center reporting; Fig. 5's `14.2 s` bar sums `6.81 s + 7.44 s`).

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
│   │   │   ├── onball_plays.csv              # 8,744 unified non-test training plays (+121 live-scraped)
│   │   │   ├── replay_onball.csv             # 6,195 pre-seeded NBA Replay Center Archive on-ball plays
│   │   │   ├── l2m_onball.csv                # 2,517 pre-seeded NBA Last Two Minute (L2M) on-ball plays
│   │   │   └── test_onball.csv               # N=90 balanced game-disjoint held-out benchmark (59 games)
│   │   ├── raw/                              # 1,340 pure-HD training MP4s (657x1080p + 683x720p; 0 SD clips)
│   │   ├── tubes/                            # 939 clean HD 16-frame RGB + 16-D pose .pt tubes (675 plays: 600 base + 75 reviewer)
│   │   ├── test/                             # 25 pure-HD held-out demo MP4s (12x1080p + 13x720p; 36 HD clips in Web UI)
│   │   └── annotated/                        # Standardized 960x540 single Ball-Box VAR videos & test_rulings.json
│   ├── docs/                                 # SLIDESHOW_AND_PAPER_DATA.md, 300-DPI Colab & paper figures & math guides
│   ├── tests/test_pipeline_smoke.py          # Automated unit & live Tornado HTTP integration tests
│   └── weights/                              # Basketball-YOLO11s, YOLOv11-Pose & AI Referee .pt weights
└── discord-bot/                              # Optional team engineering Discord bot ("Fred")
```

### Curated Official NBA Metadata Manifests (`reworked-AI-Ref/data/metadata/`)

| Manifest CSV | Verified Rows | Coverage | Purpose |
| :--- | :--- | :--- | :--- |
| [`replay_onball.csv`](reworked-AI-Ref/data/metadata/replay_onball.csv) | **`6,195`** | `2019-20` through `2026-27` (`352` in `2026-27`) | Official NBA Replay Center multi-angle video reviews filtered to Rule 12 on-ball calls. |
| [`l2m_onball.csv`](reworked-AI-Ref/data/metadata/l2m_onball.csv) | **`2,517`** | Multi-season through Dec 2026 (`1,125` in `2026-27`) | Official NBA Last Two Minute (`CC`, `CNC`, `INC`, `IC`) play-by-play audits with resolved `videos.nba.com` `.mp4` URLs. |
| [`onball_plays.csv`](reworked-AI-Ref/data/metadata/onball_plays.csv) | **`8,744`** | `4,542` Def · `3,596` No Foul · `606` Off (`1,527` in `2026-27`; `+121` net new live-scraped) | Unified training manifest chronologically sorted & interleaved across **both classes and Replay/L2M sources** (strictly excluding all `90` test plays). |
| [`test_onball.csv`](reworked-AI-Ref/data/metadata/test_onball.csv) | **`90` balanced plays** (`30` per class across **`59` isolated NBA games**; `25` MP4s in `data/test/`, `36` in Web UI) | `54` L2M + `36` Replay Archive (`0%` `game_id` overlap with all `387` non-test games) | Strictly game-disjoint held-out benchmark evaluated via `python -m ai_ref predict --full-test` (or `--test-dir` for the 25-clip `data/test/` pack). |

### Auto-Detected Hardware Profiles

[`ai_ref/profiles.py`](reworked-AI-Ref/ai_ref/profiles.py) automatically adapts batch sizes, scan frame rates, TTA, and crop resolutions to your machine:

| Setting | Cloud Training (`colab-t4`, `~12.7 GB` RAM / `15 GB` T4) | Local Laptop (`local-lite`, Apple Silicon `MPS` / `CPU`) |
| :--- | :--- | :--- |
| **Dataset Scale** | `1,850` balanced NBA clips (`3,200+` on High-RAM GPUs) | `60–1,230+` clips locally (or run pre-trained `.pt` directly) |
| **Tracking & Inference** | `Basketball-YOLO11s` + `YOLOv11s-Pose`, `224×224` + Flip TTA | `Basketball-YOLO11s` + `YOLOv11n-Pose`, resolution-matched eval + MPS Flip TTA |
| **Training Mode** | Unfreezes `Swin3D-S` Stages 3–4 + top heads (`24` epochs) | Cached-backbone fast fine-tuning (`8.39–10.38 s` measured for `842–939` HD tubes on MPS) |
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
python -m ai_ref predict --test-dir                             # Batch-evaluate 25 held-out clips in data/test/ + render 540p H.264 HUD MP4s
python -m ai_ref predict --full-test --no-render                # Evaluate full 90-play game-disjoint held-out test_onball.csv benchmark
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
