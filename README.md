# AI Basketball Referee: Single Ball-Box Spatiotemporal & Multi-View Foul Detection System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/main/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

An end-to-end Computer Vision, Skeletal Pose Biomechanics, and Multi-View Video Assistant Referee (VAR) system engineered to **detect, localize in time, and classify strictly on-ball NBA basketball fouls**:
- **`0: no_foul`** — Legal On-Ball Guarding, Clean Verticality Contest, or Incidental Contact
- **`1: defensive_foul`** — Illegal On-Ball Defensive Contact (Reach-In, Blocking Foul, Shooting / Arm-Slap Foul, Landing-Zone Undercut)
- **`2: offensive_foul`** — Illegal Ball-Handler Contact (Player-Control Charge, Off-Arm Push-Off / Hook)

Designed from the ground up to train at full scale on **Standard Normal-RAM (`~12.7 GB` CPU RAM / `15.0 GB` GPU VRAM) Google Colab T4 instances** and run interactively—including frame-accurate whistle fine-tuning—on **local laptops (`macOS Apple Silicon MPS / Intel`, `Windows`, `Linux`)** through a zero-build Broadcast VAR Web Studio.

---

## Table of Contents
1. [High-Level System Overview & How All Subsystems Connect](#1-high-level-system-overview--how-all-subsystems-connect)
2. [Detailed Breakdown of Every Model — What It Does & How It Was Implemented](#2-detailed-breakdown-of-every-model--what-it-does--how-it-was-implemented)
   - [2.1 Basketball-YOLO11s — Domain-Specific Court, Ball & Semantic Action Detector](#21-basketball-yolo11s--domain-specific-court-ball--semantic-action-detector)
   - [2.2 RTS Kalman Smoother, Possession Occlusion Bridge & Unclipped ByteTrack Role MOT](#22-rts-kalman-smoother-possession-occlusion-bridge--unclipped-bytetrack-role-mot)
   - [2.3 YOLOv11-Pose — Confidence-Gated 2-Player Skeletal Contact Mechanics (16-D)](#23-yolov11-pose--confidence-gated-2-player-skeletal-contact-mechanics-16-d)
   - [2.4 3D Spatiotemporal Video Backbones — Swin3D-S (49.8M) & R(2+1)D-18 (31.5M)](#24-3d-spatiotemporal-video-backbones--swin3d-s-498m--r21d-18-315m)
   - [2.5 OffenseDefenseRoleEncoder (192-D) & Learned Temporal Whistle-Frame Localizer](#25-offensedefenseroleencoder-192-d--learned-temporal-whistle-frame-localizer)
   - [2.6 ViewAttentionAggregator (VARS Multi-View Pooling) & Calibrated RefereeDecisionHead](#26-viewattentionaggregator-vars-multi-view-pooling--calibrated-refereedecisionhead)
   - [2.7 Training Objective: Focal Loss + Whistle Frame Gaussian KL + L2-SP Fine-Tuning](#27-training-objective-focal-loss--whistle-frame-gaussian-kl--l2-sp-fine-tuning)
3. [Web Application Framework & Broadcast VAR Studio Architecture](#3-web-application-framework--broadcast-var-studio-architecture)
   - [3.1 Server Stack & Request Lifecycle](#31-server-stack--request-lifecycle)
   - [3.2 REST API & Media Streaming Endpoints](#32-rest-api--media-streaming-endpoints)
   - [3.3 Frontend Interactive Capabilities & Frame-by-Frame Whistle Fine-Tuning](#33-frontend-interactive-capabilities--frame-by-frame-whistle-fine-tuning)
   - [3.4 Multi-Tier Caching & Broadcast VAR HUD Video Renderer](#34-multi-tier-caching--broadcast-var-hud-video-renderer)
4. [Repository Structure, Hardware Profiles & Quickstart](#4-repository-structure-hardware-profiles--quickstart)
5. [Sources, Datasets, Pretrained Weights & Academic Bibliography](#5-sources-datasets-pretrained-weights--academic-bibliography)

---

## 1. High-Level System Overview & How All Subsystems Connect

Broadcast basketball footage contains 10 players, 3 officials, bench personnel, court advertisements, rapid camera pans, and multi-angle replay cuts. Feeding full-court `1280×720` video directly into a 3D video classifier causes severe spatial dilution (the contested ball-handler region occupies `< 8%` of pixels) and allows background jersey/arena correlations to dominate.

Our architecture solves this via a **4-Stage Ball-Centric Multi-View Pipeline** connected directly to an **Active-Learning Web Studio**:

```mermaid
flowchart TD
    subgraph S1["Stage 1: Official NBA Data Acquisition & Curation (ai_ref/scrapers/)"]
        NBA_REP["NBA Replay Center Archive<br/>(official.nba.com/archive, 2019–2026)"]
        NBA_L2M["NBA Last Two Minute Reports<br/>(CC / CNC / INC / IC Play Rulings)"]
        SEED["Pre-Seeded Manifest: onball_plays.csv<br/>(8,033 Verified On-Ball Plays / 7,944 CDN URLs)"]
        GATE["Two-Gate Rule 12 On-Ball Filter<br/>Excludes Off-Ball / Loose-Ball / Technicals"]
        RAW["data/raw/{no_foul,defensive_foul,offensive_foul}/*.mp4<br/>+ Strictly Isolated data/test/*.mp4"]
        NBA_REP --> GATE
        NBA_L2M --> GATE
        SEED --> GATE
        GATE --> RAW
    end

    subgraph S2["Stage 2: Single Ball-Box Tracking & Pose Tube Extraction (ai_ref/tracking/ & ai_ref/data/)"]
        BYOLO["Model 1: Basketball-YOLO11s (19.2 MB)<br/>10-Class Ball, Possession, Shot, Block & Referee Detection"]
        KAL["Model 2: Forward-Backward RTS Kalman Smoother<br/>+ Possession Occlusion Bridge + Unclipped ByteTrack MOT"]
        POSE["Model 3: Confidence-Gated YOLOv11-Pose<br/>1:1 Ball-Box Crop + Bipartite Offense/Defense 16-D Kinematics"]
        TUBES["data/tubes/*.pt + tubes_manifest.json<br/>RGB Action Tube (3, 16, S, S) + Kinematics (16, 16)<br/>+ Whistle Frame Supervision Index"]
        RAW --> BYOLO --> KAL --> POSE --> TUBES
    end

    subgraph S3["Stage 3: Multi-View Spatiotemporal Neural Referee (ai_ref/models/ & ai_ref/training/)"]
        BAG["OnBallPlayBagDataset (Group-Stratified by base_play_id)<br/>Packs V Multi-Angle / Multi-Window Views + view_mask"]
        SWIN["Model 4: Pretrained Swin3D-S (768-D) / R(2+1)D-18 (512-D)<br/>Masked View Execution x[view_mask]"]
        ROLE["Model 5: OffenseDefenseRoleEncoder (192-D)<br/>Velocity Δr_t + 1D Conv + Sinusoidal Pos + 4-Head Self-Attn<br/>+ Per-Frame Whistle Localizer (B, V, 16)"]
        VARS["Model 6a: ViewAttentionAggregator (960-D)<br/>VARS Gated Multi-View MIL Attention Pooling"]
        HEAD["Model 6b: RefereeDecisionHead + Temperature T*<br/>Focal Loss + Whistle Gaussian KL + L2-SP Anchor"]
        CKPT["weights/best_ai_ref.pt (FP32 Full Precision)<br/>weights/best_ai_ref_local_lite.pt (FP16 Compact)"]
        TUBES --> BAG
        BAG --> SWIN
        BAG --> ROLE
        SWIN --> VARS
        ROLE --> VARS
        VARS --> HEAD --> CKPT
    end

    subgraph S4["Stage 4: Inference Engine & 2-Tab Broadcast VAR Web Studio (ai_ref/inference/ & ai_ref/ui/)"]
        ENG["AIRefereeEngine (evaluate_video)<br/>Multi-Peak Window Evaluation + Learned Whistle Frame Selection<br/>+ Single Ball-Box H.264 VAR Scorebug Renderer"]
        TAB1["Web Studio Tab 1: Live VAR Play Review<br/>HTTP 206 Streaming • <1ms Client Recalibration • Timeline Canvas<br/>Frame-by-Frame Slider to Pin Foul & No-Foul Frames"]
        TAB2["Web Studio Tab 2: Model Studio & Fine-Tuner<br/>Real NBA Base Dataset Builder • Fast Cached-Backbone & Partial 3D Tuning<br/>Live Loss/F1/Confusion Matrix • Hot-Reload into Tab 1"]
        CKPT --> ENG --> TAB1
        TAB1 -- "POST /api/add_sample<br/>(foul_frame_idx & no_foul_frame_idx)" --> TUBES
        TAB2 -- "POST /api/build_base_dataset" --> RAW
        TAB2 -- "POST /api/tune (Warm-Start + L2-SP)" --> BAG
    end
```

### End-to-End Data & Tensor Contract Across Subsystems

| Pipeline Boundary | Producer Module | Consumer Module | Artifact / Tensor Representation | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **1. Metadata Manifest** | `ai_ref/scrapers/unified_builder.py` | `ai_ref/data/preprocess.py` | `data/metadata/onball_plays.csv` (`8,033` rows) | Direct NBA CDN MP4 URLs, game IDs, official Rule 12 on-ball class IDs (`0`, `1`, `2`), and play metadata. |
| **2. Court & Ball Trajectory** | `BallCentricTracker` (`ball_tracker.py`) | `preprocess.py` & `AIRefereeEngine` | `VideoTrackingResult` + `List[FrameTrack]` | Per-frame smoothed `ball_xy`, square `ball_box` `(x1,y1,x2,y2)`, shot boundaries, contact scores, and `16-D` kinematics. |
| **3. Action-Tube `.pt` Sample** | `preprocess_onball_videos` & `add_labeled_clip_for_tuning` | `OnBallPlayBagDataset` (`dataset.py`) | `rgb_tube`: `uint8 (3, 16, S, S)`<br/>`role_kinematics`: `float32 (16, 16)`<br/>`whistle_target_idx`: `int ∈ [-1..15]` | Compact `1:1` ball-centered visual action crop, confidence-gated 2-player contact telemetry, and exact whistle supervision frame. |
| **4. Multi-View Play Bag** | `OnBallPlayBagDataset` (`dataset.py`) | `train_ai_referee` (`trainer.py`) | `bag_x`: `(B, V, 3, 16, S, S)` (or `(B, V, 768)`)<br/>`bag_rk`: `(B, V, 16, 16)`<br/>`view_mask`: `bool (B, V)` | Groups multi-angle replay cuts (`_ang0`, `_ang1`) or shift-equivariant user windows of one play into a leakage-proof bag. |
| **5. Neural Referee Outputs** | `BallCentricR2Plus1DReferee` (`r2plus1d_referee.py`) | `trainer.py` & `AIRefereeEngine` (`referee.py`) | `logits`: `(B, 3)`<br/>`view_weights`: `(B, V)`<br/>`per_view_logits`: `(B, V, 3)`<br/>`frame_logits`: `(B, V, 16)` | Play-level 3-class decision logits, VARS view importance weights, per-window foul probabilities, and frame-accurate whistle timing logits. |
| **6. VAR Ruling & Broadcast Video** | `AIRefereeEngine` (`referee.py`) | Tornado Web Studio (`web_app.py`) | `RefereeRuling` JSON + H.264 `+faststart` MP4 | Annotated video with **only one smooth Ball Box**, compact top-left scorebug, whistle pulse, and `<1ms` recalibratable view logits. |

---

## 2. Detailed Breakdown of Every Model — What It Does & How It Was Implemented

All neural and state-estimation components live inside `reworked-AI-Ref/ai_ref/` and work together so each model specializes in a distinct physical layer of basketball officiating.

### 2.1 `Basketball-YOLO11s` — Domain-Specific Court, Ball & Semantic Action Detector
- **Implementation**: [`reworked-AI-Ref/ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py) and [`reworked-AI-Ref/ai_ref/data/preprocess.py`](reworked-AI-Ref/ai_ref/data/preprocess.py)
- **Weights**: `boris-gans/basketball-yolo11s-detect` (`weights/basketball_yolo11s.pt`, `19.2 MB`, 9.4M parameters), with automatic offline fallback to Ultralytics `yolo11n.pt` (COCO classes `0: person`, `32: sports ball`).
- **What It Does**:
  Standard COCO object detectors (`sports ball`) frequently lose the basketball during fast dribbles, chest-height drives, and hand-check scrums because the ball blurs or merges into a player's torso. `Basketball-YOLO11s` detects **10 basketball-specific semantic classes**:
  `ball`, `rim`, `referee`, `player`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `player-dribble`, and `number`.
- **How It Was Implemented**:
  1. **Single Visual Bounding Box Policy**: Visually, the system renders **ONLY ONE square bounding box (`ball_box`) centered on the basketball**—never drawing cluttered boxes around all 10 players on the floor. All player/action/referee detections are used purely internally for occlusion bridging and Offense/Defense role assignment.
  2. **Explicit Referee Suppression**: Any person box overlapping a detected `referee` box with $\text{IoU} \ge 0.35$ is stripped out immediately so an NBA official stepping near the sideline never triggers a false two-body collision score.
  3. **Direct GPU `AutoBackend` Super-Batching**: During dataset preprocessing (`preprocess.py`), frames are streamed directly as pinned `uint8 -> FP16` tensors into Ultralytics `AutoBackend` + `non_max_suppression` in **256-frame GPU super-batches** at `768px` (bypassing single-threaded CPU `LetterBox` and Python `Results` object allocation).

---

### 2.2 RTS Kalman Smoother, Possession Occlusion Bridge & Unclipped ByteTrack Role MOT
- **Implementation**: [`reworked-AI-Ref/ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py)
- **What It Does**:
  Transforms noisy per-frame detections into (a) a jitter-free, shot-cut-aware `ball_box` trajectory that stays locked onto the ball even during 10–15 frame body occlusions, (b) stable **Ball-Carrier (Offense)** and **Primary Contester (Defense)** tracklets whose identities do not swap mid-collision, and (c) non-maximum-suppressed candidate temporal windows spanning every distinct contact event in a clip.
- **How It Was Implemented**:
  1. **GPU 3D-Histogram Shot-Cut Segmentation**: Multi-angle NBA Replay Center videos stitch 2–4 broadcast camera angles into one MP4. We compute 3D $8\times 8\times 8$ RGB color histograms on GPU and flag camera cuts where Bhattacharyya/L1 histogram divergence spikes, ensuring Kalman smoothing and velocity differentiation reset cleanly at every shot boundary.
  2. **Possession & Action Occlusion Bridging**: When direct `ball` confidence drops during a wrap-up foul, the tracker infers a virtual ball anchor at the upper-chest / wrist region `(cx, y1 + 0.34 * h)` of the active `player-in-possession`, `player-layup-dunk`, or `player-jump-shot` box (down-weighted confidence `0.42`) before running smoothing.
  3. **Forward Kalman Filter + Backward Rauch-Tung-Striebel (RTS) Smoother**: Models ball kinematics within each camera shot using a 4-D constant-velocity state $\mathbf{x}_t = [x_t, y_t, \dot{x}_t, \dot{y}_t]^\top$:
     $$\hat{\mathbf{x}}_{t|T} = \hat{\mathbf{x}}_{t|t} + \mathbf{C}_t \left(\hat{\mathbf{x}}_{t+1|T} - \hat{\mathbf{x}}_{t+1|t}\right), \quad \mathbf{C}_t = \mathbf{P}_{t|t}\mathbf{F}^\top \mathbf{P}_{t+1|t}^{-1}$$
     Surrounding the smoothed ball center $(x_t, y_t)$, the tracker locks a dynamic square `ball_box` of side $S_{\text{box}} = \text{clip}(\text{median\_player\_height} \times 1.38 \times \text{scale}, 140\text{px}, 0.72 H_{\text{vid}})$.
  4. **2-Stage Unclipped ByteTrack Role MOT with Hysteresis**: Full-body unclipped player detections are associated across frames via a 2-stage high/low-confidence IoU + centroid velocity tracker (`_RoleTracklet`). Offense (`carrier`) vs. Defense (`contester`) assignment combines proximity to the ball, semantic possession/shot/block tags, and a **`0.35` role-persistence hysteresis bonus** so identities never flip when the defender's chest collides with the ball-handler.
  5. **Multi-Peak NMS Window Selection (`select_window_centers`)**: Instead of only inspecting the single global overlap peak (which can get fooled by a late rebound scrum after an earlier reach-in foul), `select_window_centers` runs non-maximum-suppressed local contact peak detection (`min_sep = max(10, round(0.48 * fps))`) across all camera shots so every distinct contact episode is evaluated by the 3D neural referee.

---

### 2.3 `YOLOv11-Pose` — Confidence-Gated 2-Player Skeletal Contact Mechanics (`16-D`)
- **Implementation**: [`reworked-AI-Ref/ai_ref/tracking/ball_tracker.py`](reworked-AI-Ref/ai_ref/tracking/ball_tracker.py) (`_compute_pose_contact_features`)
- **Weights**: Ultralytics `yolo11s-pose.pt` on `colab-t4` (`512`-crop FP16 GPU batches) and `yolo11n-pose.pt` on `local-lite`.
- **What It Does**:
  Extracts 17-keypoint 2D human pose skeletons exclusively inside the `1:1` cropped `ball_box` frames (`16` frames per window) and distills them—together with ByteTrack role trajectories—into a scale-invariant **`16-D` Biomechanical Contact Sequence** $\mathbf{R} \in \mathbb{R}^{16 \times 16}$ aligned to NBA Rule 12 criteria (reach-in wrist slaps, clean ball blocks, legal verticality vs. torso lean, charge vs. block momentum, off-arm push-offs, and landing-zone intrusion).
- **How It Was Implemented**:
  - **Strict Keypoint Confidence Gating (`conf >= 0.30`)**: Tight `ball_box` crops frequently cut off players' ankles or knees. Standard pose pipelines hallucinate low-confidence joints near the crop border; we strictly zero-mask any joint with `conf < 0.30` and fall back to smooth bounding-box kinematics whenever a limb is unobservable.
  - **Bipartite Skeleton-to-Role Matching**: Detected skeletons inside the crop are matched to the unclipped ByteTrack **Ball-Carrier (Offense)** and **Primary Contester (Defense)** via bounding-box IoU + upper-torso centroid proximity, preserving strict asymmetric `[Offense, Defense]` feature ordering.

| Dim | Feature Name | Mathematical / Physical Definition | Officiating Signal Captured |
| :---: | :--- | :--- | :--- |
| `0` | `norm_bodies_in_box` | $\min(1.0, N_{\text{bodies}} / 4.0)$ | Congestion inside the `ball_box` contest zone |
| `1` | `ball_visibility` | YOLO / bridged ball confidence $\in [0, 1]$ | Distinguishes clean visible ball from body/arm wrap-up |
| `2` | `role_bbox_iou` | $\text{IoU}(\text{Box}_{\text{off}}, \text{Box}_{\text{def}})$ | Full-body spatial overlap between carrier and defender |
| `3` | `norm_center_proximity` | $1 - \text{clip}(\|\mathbf{c}_{\text{off}} - \mathbf{c}_{\text{def}}\|_2 / S_{\text{box}}, 0, 1)$ | Torso-to-torso closeness normalized by `ball_box` width |
| `4` | `carrier_speed` | $\|\mathbf{v}_{\text{off}}\|_2 / S_{\text{box}}$ | Offensive ball-handler linear momentum |
| `5` | `contester_speed` | $\|\mathbf{v}_{\text{def}}\|_2 / S_{\text{box}}$ | On-ball defender lateral/closing speed |
| `6` | `closing_speed` | $-\frac{d}{dt}\|\mathbf{c}_{\text{off}} - \mathbf{c}_{\text{def}}\|_2 / S_{\text{box}}$ | Rate of collision convergence |
| `7` | `contester_stationary` | $\exp(-3.2 \cdot \text{contester\_speed})$ | Legal established guarding position indicator (Charge vs. Block) |
| `8` | `carrier_into_contester` | $\max(0, \cos\angle(\mathbf{v}_{\text{off}}, \mathbf{c}_{\text{def}} - \mathbf{c}_{\text{off}}))$ | Whether ball-handler drives directly through defender's chest |
| `9` | `lateral_contest_ratio` | $\|\mathbf{v}_{\text{def}, x}\| / (\|\mathbf{v}_{\text{def}}\|_2 + \epsilon)$ | Defender sliding laterally into path (Blocking Foul cue) |
| `10` | `def_wrist_to_off_arm` | $1 - \min_{w \in \text{def}, a \in \text{off}} \| \mathbf{p}_w - \mathbf{p}_a \|_2 / (0.45 S_{\text{box}})$ | **Reach-In / Shooting Foul**: defender wrist slapping offensive wrist/elbow/shoulder |
| `11` | `def_wrist_to_ball` | $1 - \min_{w \in \text{def}} \| \mathbf{p}_w - \mathbf{p}_{\text{ball}} \|_2 / (0.40 S_{\text{box}})$ | **Clean Block / Strip (`no_foul`)**: defender hand contacting the basketball cleanly |
| `12` | `torso_cylinder_invasion` | Overlap of hip-to-shoulder torso capsules | NBA Rule 12 Principle of Verticality cylinder breach |
| `13` | `def_verticality_cosine` | $\cos\angle(\mathbf{p}_{\text{shoulder}} - \mathbf{p}_{\text{hip}}, \hat{\mathbf{y}}_{\text{up}})$ | `1.0` = straight vertical contest (`no_foul`); low = forward lean into shooter (`defensive_foul`) |
| `14` | `off_arm_pushoff_ext` | Non-ball offensive elbow/wrist extension toward defender chest | **Offensive Push-Off / Ward-Off (`offensive_foul`)** |
| `15` | `landing_zone_intrusion` | Defender ankle/hip horizontal intrusion beneath airborne shooter | **Landing-Space Shooting Foul (`defensive_foul`)** |

---

### 2.4 3D Spatiotemporal Video Backbones — `Swin3D-S` (`49.8M`) & `R(2+1)D-18` (`31.5M`)
- **Implementation**: [`reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`_build_video_backbone`, `BallCentricR2Plus1DReferee`)
- **Weights**: Torchvision Kinetics-400 `Swin3D_S_Weights.KINETICS400_V1` (default flagship) and `R2Plus1D_18_Weights.KINETICS400_V1` (supported alternative).
- **What They Do**:
  Process 16-frame RGB action tubes `(3, 16, S, S)` cropped strictly around the `ball_box` to extract high-level `768-D` (`Swin3D-S`) or `512-D` (`R(2+1)D-18`) 3D spatiotemporal visual representations capturing arm entanglement, jersey tug, body displacement, and post-contact recoil that 2D skeletons alone cannot see.
- **How They Were Implemented**:
  1. **Cross-Resolution Checkpoint Portability (`224×224` Cloud ↔ `112×112` Laptop)**: Because 3D Video Swin Transformers compute relative 3D window attention inside local `(2, 7, 7)` token windows and global-average-pool the final stage into `768-D`, **a `best_ai_ref.pt` checkpoint trained at `224×224` on a Colab T4 GPU loads and evaluates natively at `112×112` on a local CPU/MPS laptop** with zero weight reshaping.
  2. **VRAM-Saving Masked View Execution**: In multi-view batches `(B, V, 3, 16, S, S)` where single-angle plays are padded alongside 2-angle Replay Center plays, `_encode_flat_views_with_frames` gathers only valid views (`valid_idx = torch.nonzero(valid_flat_mask)`) before invoking `self.backbone(...)`, cutting redundant 3D Transformer FLOPs and T4 VRAM by `~30%`.
  3. **Three Configurable Fine-Tuning Scopes (`configure_trainable_layers`)**:
     - `frozen_cached`: Precomputes `768-D` backbone embeddings to `data/tubes/backbone_embeddings_cache.pt` once and trains the kinematic encoder, VARS attention, and decision head in **3–6 seconds locally** on 500+ real NBA tubes.
     - `partial_finetune` *(Colab T4 Default)*: Unfreezes the top 6 shifted-window blocks of **Stage 3** (`14×14` spatial resolution where fine wrist/forearm motion lives) plus all of **Stage 4** (`7×7` high-level interaction semantics) and final `LayerNorm` using differential learning rates (`0.15 × lr` on 3D backbone, `1.0 × lr` on top modules).
     - `full_finetune`: Unfreezes all 49.8M parameters end-to-end.

---

### 2.5 `OffenseDefenseRoleEncoder` (`192-D`) & Learned Temporal Whistle-Frame Localizer
- **Implementation**: [`reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) (`OffenseDefenseRoleEncoder`)
- **What It Does**:
  Serves a dual purpose:
  1. Encodes the `16 × 16` Offense/Defense role & skeletal contact sequence into an **order-aware `192-D` biomechanical embedding** (distinguishing *"defender arrived at $t=3$ BEFORE offensive collision at $t=9$"* [Charge] from *"defender slid in at $t=9$ simultaneous with collision"* [Block]).
  2. Outputs **per-frame temporal whistle logits `frame_logits ∈ R^(B × V × 16)`** via `forward_with_frame_scores`, allowing the model to learn from user frame-slider annotations **when** the foul occurred—not just **which** foul occurred.
- **How It Was Implemented**:
  1. **Explicit Temporal Velocity Augmentation**: Computes first-order frame differences $\Delta \mathbf{r}_t = \mathbf{r}_t - \mathbf{r}_{t-1}$ and concatenates $[\mathbf{r}_t \| \Delta \mathbf{r}_t] \in \mathbb{R}^{32}$ at every timestep $t \in \{0,\dots,15\}$.
  2. **Local + Global Temporal Sequence Stack**:
     - `Linear(32 -> 192) -> LayerNorm -> GELU`
     - Residual `DepthwiseSeparableConv1d(192, kernel_size=3, padding=1)` for local 3-frame collision impulse modeling
     - Fixed **Sinusoidal Positional Encoding** $\text{PE}_{(t, 2i)} = \sin(t / 10000^{2i/192})$ so frame order is strictly preserved
     - Pre-Norm **4-Head Temporal Self-Attention Transformer Block** (`nn.MultiheadAttention(192, num_heads=4)`) + Feed-Forward MLP
  3. **Shared Whistle-Attention Pooling (`self.frame_attn_pool: Linear(192 -> 1)`)**:
     Produces raw frame scores $s_{b,v,t} \in \mathbb{R}$ (`frame_logits`), pools the `192-D` vector via $\sum_{t=0}^{15} \text{softmax}(s_{b,v})_t \mathbf{h}_{b,v,t}$, and exposes `s_{b,v,t}` directly to both the temporal whistle loss during training and whistle-timestamp localization during inference—while remaining **100% `state_dict`-compatible** with every trained checkpoint.

---

### 2.6 `ViewAttentionAggregator` (VARS Multi-View Pooling) & Calibrated `RefereeDecisionHead`
- **Implementation**: [`reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py`](reworked-AI-Ref/ai_ref/models/r2plus1d_referee.py) & [`reworked-AI-Ref/ai_ref/inference/referee.py`](reworked-AI-Ref/ai_ref/inference/referee.py)
- **What They Do**:
  Fuse visual (`768-D`) and kinematic (`192-D`) representations into `960-D` per-view vectors $\mathbf{z}_{b,v} \in \mathbb{R}^{960}$, dynamically weight multiple camera angles or multi-peak temporal windows via **VARS Gated Attention**, classify the play into calibrated 3-class probabilities, and pinpoint the exact `whistle_frame_idx`.
- **How They Were Implemented**:
  1. **VARS Gated Multi-View MIL Attention (`ViewAttentionAggregator`)**:
     Inspired by *VARS: Video Assistant Referee System* (Held et al., CVPRW 2023) and *Ilse et al. Gated MIL Attention* (ICML 2018), each view $\tilde{\mathbf{z}}_v = \text{LayerNorm}(\mathbf{z}_v)$ is scored via a learned gating mechanism:
     $$e_v = \mathbf{w}^\top \Big( \tanh(\mathbf{U}\tilde{\mathbf{z}}_v) \odot \sigma(\mathbf{V}\tilde{\mathbf{z}}_v) \Big), \qquad \alpha_v = \frac{\mathbb{I}[v \text{ valid}] \exp(e_v)}{\sum_{k} \mathbb{I}[k \text{ valid}] \exp(e_k)}, \qquad \mathbf{z}_{\text{play}} = \sum_{v=1}^{V} \alpha_v \mathbf{z}_v$$
     Views where players' bodies occlude the contact automatically receive lower $\alpha_v$, while clear sideline/baseline angles receive higher $\alpha_v$.
  2. **`RefereeDecisionHead` & Vectorized Temperature Calibration**:
     A 2-layer regularized MLP (`LayerNorm(960) -> Dropout(0.35) -> Linear(960, 384) -> GELU -> LayerNorm(384) -> Dropout(0.23) -> Linear(384, 3)`) produces raw logits $\boldsymbol{\ell}$. At the end of training, `calibrate_temperature` (`trainer.py`) optimizes scalar temperature $T^* \in [0.65, 2.15]$ minimizing class-weighted Negative Log-Likelihood on the held-out validation set and stores $T^*$ inside the model's `temperature` buffer:
     $$\mathbf{p} = \text{softmax}\!\left(\frac{\boldsymbol{\ell}}{T^*}\right)$$
  3. **Joint Neural-Kinematic Whistle Frame Localization (`evaluate_video` in `referee.py`)**:
     When `AIRefereeEngine` predicts a foul (`pred_id ∈ {1, 2}`), it evaluates per-window foul probability $P_v(\text{pred\_id})$ from `per_view_logits`, VARS view attention $\alpha_v$, and normalized physical contact prior $c_v$ to select the decisive window $v^*$:
     $$v^* = \arg\max_{v} \Big[ \big(0.72 P_v(\text{pred\_id}) + 0.28 P_v(\text{foul})\big)(0.50 + 0.50 \hat{\alpha}_v)(0.35 + 0.65 \hat{c}_v) \Big]$$
     Inside window $v^*$, it combines normalized learned frame whistle probability $\hat{\pi}_{v^*, t} = \text{softmax}(\text{frame\_logits}_{v^*})_t$ (`0.68` weight) with normalized per-frame contact intensity (`0.32` weight) to lock onto the exact `whistle_frame_idx`—eliminating late whistles on post-play rebound scrums!

---

### 2.7 Training Objective: Focal Loss + Whistle Frame Gaussian KL + `L2-SP` Fine-Tuning
- **Implementation**: [`reworked-AI-Ref/ai_ref/training/losses.py`](reworked-AI-Ref/ai_ref/training/losses.py) & [`reworked-AI-Ref/ai_ref/training/trainer.py`](reworked-AI-Ref/ai_ref/training/trainer.py)
- **Full Composite Loss**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Focal}}(\boldsymbol{\ell}, y; w_{\text{sample}}) + 0.28\,\mathcal{L}_{\text{WhistleKL}}(\mathbf{S}_{\text{frame}}, t^*, w_{\text{whistle}}) + \frac{\lambda_{\text{L2-SP}}}{2} \|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2$$
  1. **Damped Class-Balanced Multi-Class Focal Loss ($\mathcal{L}_{\text{Focal}}$)**: Uses damped inverse-frequency class weights $w_c \propto (N / (3 N_c))^{0.60}$ clipped to $[0.60, 2.20]$ (paired with standard `shuffle=True` play bags—avoiding duplicate `WeightedRandomSampler` minority collapse), label smoothing $\epsilon = 0.05$, focal exponent $\gamma = 1.5$, and **`2.5×` sample weighting** on user-annotated active-learning clips (`user_*`).
  2. **Temporal Whistle Frame Soft Gaussian KL Loss ($\mathcal{L}_{\text{WhistleKL}}$)**:
     - On foul views (`t^* ∈ [0..15]`), constructs a soft Gaussian target distribution $q_t \propto \exp(-(t - t^*)^2 / (2\sigma^2))$ ($\sigma = 1.05$ for user-pinned whistle frames with `2.5×` weight; $\sigma = 1.50$ for base heuristic priors) and minimizes $\text{KL}(q \,\|\, \text{softmax}(\mathbf{s}_{b,v}))$.
     - On non-foul / hard-negative views (`t^* = -1`), applies a gentle uniform-distribution KL penalty $0.10\,\text{KL}(\mathcal{U}_{16} \,\|\, \text{softmax}(\mathbf{s}_{b,v}))$ so legal contact windows flatten false whistle spikes.
  3. **`L2-SP` Knowledge-Preserving Warm-Start Anchor**: When fine-tuning from a trained checkpoint (`init_from_checkpoint`), trainable weights $\boldsymbol{\theta}$ are gently anchored toward their pretrained values $\boldsymbol{\theta}_0$ ($\lambda_{\text{L2-SP}} = \min(4\times 10^{-4}, 250 / N_{\text{trainable}})$) alongside a balanced multi-hundred-play real NBA base dataset in `data/tubes/`, preventing catastrophic forgetting when teaching new clips.

---

## 3. Web Application Framework & Broadcast VAR Studio Architecture

### 3.1 Server Stack & Request Lifecycle
- **Entrypoint**: [`reworked-AI-Ref/app.py`](file:///Users/mdf/ClassNotes/AI%20ML/Final-Project/AI-ML-Final-Project/reworked-AI-Ref/app.py) → [`reworked-AI-Ref/ai_ref/ui/web_app.py`](file:///Users/mdf/ClassNotes/AI%20ML/Final-Project/AI-ML-Final-Project/reworked-AI-Ref/ai_ref/ui/web_app.py)
- **Framework Choice**:
  - **Backend**: **Async Python `tornado.web.Application` + `tornado.httpserver.HTTPServer`** (`512 MB` max upload buffer) offloading heavy PyTorch/OpenCV inference, dataset expansion, and model fine-tuning onto non-blocking `asyncio.run_in_executor` / background worker threads so HTTP status, progress polling, and video byte-range streaming never stall.
  - **Frontend**: **Zero-build Vanilla ES6 JavaScript, CSS3 Custom-Property Broadcast Dark UI, and High-DPI (`devicePixelRatio`-scaled) HTML5 `<canvas>` telemetry charts** embedded directly in `web_app.py` (`_LOCAL_STUDIO_HTML`). Zero Node/Webpack build steps, zero external CDN dependencies (100% offline-capable), and immune to Gradio/HuggingFace library version mismatches.
  - **Colab & Gradio Compatibility**: Automatically detects Google Colab / Jupyter kernels (`is_running_in_colab()`), starts the Tornado server on a background daemon thread, and embeds the live Studio via `google.colab.kernel.proxyPort` + `serve_kernel_port_as_iframe` without blocking subsequent notebook cells. An optional 2-Tab **Gradio `Blocks` interface** (`build_gradio_interface`) is also built in and accessible via `python app.py --gradio` or `--share`.

```mermaid
sequenceDiagram
    participant User as Referee / User Browser
    participant UI as Vanilla ES6 + High-DPI Canvas UI
    participant Tornado as Async Tornado Server (web_app.py)
    participant Engine as AIRefereeEngine & Tracker
    participant Trainer as Background Dataset & Fine-Tune Workers

    User->>UI: Select Quick-Load Sample or Drop MP4 Clip
    UI->>Tornado: GET /samples/<key> (HTTP 206 Byte-Range Preview)
    User->>UI: Click "Review Play with AI Referee"
    UI->>Tornado: POST /api/evaluate (multipart FormData + job_id)
    loop Every 320 ms while running
        UI->>Tornado: GET /api/eval_progress?job_id=...
        Tornado-->>UI: {progress: 0.42, message: "Extracting 16-D Pose..."}
    end
    Tornado->>Engine: run_in_executor(engine.evaluate_video)
    Engine-->>Tornado: RefereeRuling JSON + H.264 VAR HUD MP4
    Tornado-->>UI: {ruling, video_url, raw_view_logits, clip_id}
    User->>UI: Drag Sensitivity / Charge-Block / Temp Sliders
    Note over UI: Instant Client-Side Softmax Recalibration (< 0.5 ms, 0 HTTP calls)
    User->>UI: Scrub Frame-by-Frame Slider -> Pin Foul Frame & No-Foul Frame
    UI->>Tornado: POST /api/add_sample (clip_id, class_id, foul_frame_idx, no_foul_frame_idx)
    Tornado->>Engine: Reuse cached VideoTrackingResult (< 1s) -> Save shift-equivariant + hard-neg .pt tubes
    User->>UI: Tab 2 -> Expand NBA Base Dataset / Run Model Fine-Tuning
    UI->>Tornado: POST /api/tune (Warm-Start + L2-SP + Whistle KL)
    Tornado->>Trainer: Spawn background training thread -> Save weights/tuned_ai_ref.pt
    Trainer-->>UI: Poll /api/tune_status -> Live Loss/F1 Curves + 3x3 Confusion Matrix + Hot-Reload Tab 1
```

---

### 3.2 REST API & Media Streaming Endpoints

| Method & Route | Handler Class | Request Payload | Response / Behavior |
| :--- | :--- | :--- | :--- |
| `GET /` | `IndexHandler` | — | Serves the single-page 2-Tab Broadcast VAR Studio HTML/CSS/JS application. |
| `GET /api/status` | `StatusHandler` | — | Returns active hardware profile (`colab-t4` / `local-lite`), GPU/MPS device label, available `.pt` checkpoints with validation F1/accuracy metadata, `data/tubes/` breakdown (`real_base_tubes`, `user_tubes`, per-class counts), and sample clips. |
| `GET /api/samples` | `SamplesListHandler` | — | Lists discovered MP4 clips across featured demos, `data/test/`, and `data/raw/`. |
| `POST /api/fetch_demo_clip` | `FetchDemoClipHandler` | — | Downloads a verified official NBA clip into `data/test/` if none exist locally. |
| `POST /api/evaluate` | `EvaluateHandler` | `FormData` (`video` or `clip_id` or `sample_key`, `checkpoint`, `profile`, `detector`, `start_sec`, `end_sec`, `sensitivity`, `charge_block_bias`, `temperature`, `ball_box_scale`, `playback_speed`, overlay toggles) | Executes or reuses cached tracking + `Swin3D-S` VARS inference, encodes the browser-ready H.264 HUD MP4, and returns `RefereeRuling` JSON + `clip_id`. |
| `GET /api/eval_progress` | `EvalProgressHandler` | `?job_id=<id>` | Non-blocking stage progress (`0.0 -> 1.0`), live status text, and elapsed wall-clock time. |
| `POST /api/add_sample` | `AddSampleHandler` | `FormData` (`clip_id` / `sample_key` / `video`, `class_id`, `foul_frame_idx`, `no_foul_frame_idx`, `start_sec`, `end_sec`, `ball_box_scale`) | Extracts shift-equivariant whistle-supervised `.pt` tubes around `foul_frame_idx` and hard-negative `no_foul` tubes around `no_foul_frame_idx` using cached tracking in `< 1s`. |
| `POST /api/build_base_dataset` | `BuildBaseDatasetHandler` | JSON `{target_clips, replay_quality}` | Background worker populating `data/tubes/` with 240–600+ class-balanced real NBA clips from `onball_plays.csv` + `data/raw/` and purging legacy `synth_*` placeholders. |
| `GET /api/base_dataset_status` | `BaseDatasetStatusHandler` | — | Live progress & tube counts for the background base-dataset builder. |
| `POST /api/seed_demo` | `SeedDemoHandler` | — | Offline fallback generator creating 24 synthetic 3-class demo tubes when completely offline with zero raw videos. |
| `POST /api/tune` | `TuneHandler` | JSON `{init_mode, backbone_arch, backbone_mode, epochs, lr, focal_gamma, dropout, save_name}` | Launches background model fine-tuning (`train_ai_referee`), calibrates temperature $T^*$, saves `weights/<save_name>.pt`, and invalidates engine cache for instant Tab 1 hot-reload. |
| `GET /api/tune_status` | `TuneStatusHandler` | — | Streams per-epoch `train_loss`, `val_loss`, `val_acc`, `val_balanced_acc`, `val_macro_f1`, and `3×3` `confusion_matrix`. |
| `GET /samples/<key>`<br/>`GET /uploads/<file>`<br/>`GET /annotated/<file>` | `SampleVideoHandler` / `StaticFileHandler` | HTTP `Range: bytes=...` | RFC 7233 `206 Partial Content` byte-range MP4 streaming required by Chrome, Safari, and Firefox for frame-accurate `<video>` seeking. |

---

### 3.3 Frontend Interactive Capabilities & Frame-by-Frame Whistle Fine-Tuning

1. **Frame-by-Frame Whistle & No-Foul Scrubber (`#frameScrubberBar` & Card 4)**:
   - Sometimes a base model predicts the right foul class (`Defensive Foul`) on a clip, yet blows the whistle on a later rebound tangle rather than the earlier reach-in slap.
   - Directly beneath the video player, an integer **Frame-by-Frame Slider (`#frameSlider`)** and `-5f / -1f / +1f / +5f` stepping controls seek either the raw preview video or the slowed-down (`0.5×`) / trimmed annotated HUD video while mapping 1-to-1 back to the exact **source video frame index**:
     $$f_{\text{source}} = \text{round}\!\big(f_{\text{start}} + t_{\text{player}} \cdot \text{FPS}_{\text{source}} \cdot v_{\text{export}}\big)$$
   - Clicking **`🔴 Mark Foul Here`** pins `foul_frame_idx` (drawn as a rose marker on the timeline canvas); clicking **`🟢 Mark No-Foul Here`** pins `no_foul_frame_idx` (drawn as an emerald marker).
   - **Smart Mistimed-Whistle Negative Assist**: If the user marks a foul frame $\ge 10$ frames away from the AI's previous whistle (`|foul_frame_idx - whistle_frame_idx| >= 10`), the UI automatically offers a pre-checked toggle to **mark the AI's old mistimed whistle frame as a hard-negative `0: no_foul` window**.
   - On save (`add_labeled_clip_for_tuning` in `preprocess.py`), foul clips generate up to **3 shift-equivariant positive windows** (`[f*, f* - Δ, f* + Δ]`) with exact `whistle_target_idx ∈ [0..15]` (`whistle_target_idx` shifts inversely as the window center shifts!) plus the explicit `0: no_foul` hard-negative window at `no_foul_frame_idx`.
2. **Instant `< 0.5 ms` Client-Side Decision Recalibration**:
   - The server returns `raw_view_logits` and `calibrated_temperature` inside `RefereeRuling`. Dragging **Whistle Sensitivity**, **Charge ↔ Block Balance**, or **Temperature Override** recomputes 3-class softmax probabilities, hero call banner colors, and confidence meters **purely in client-side JavaScript in `< 0.5 ms`**, showing a one-click *Re-Render HUD Video (Cached)* button only if the user wants a new MP4 file baked with those settings.
3. **Synchronized Dual-Video Replay & Interactive High-DPI Timeline**:
   - Switch seamlessly between **AI Referee HUD**, **Side-by-Side Sync** (locking `outVideo` and `srcVideo` play/pause/seek across trim offsets and `0.5×` slow-motion export speeds), and **Original Source**.
   - Click or drag anywhere on `#timelineCanvas` to scrub across **In-Box Contact** (cyan area), **Neural Whistle Likelihood** (violet curve), **Offense Speed** (amber curve), **Shot-Cut Boundaries**, **AI Whistle**, and **User Foul/No-Foul Pins**.

---

### 3.4 Multi-Tier Caching & Broadcast VAR HUD Video Renderer
- **Tier 1 — Content-Addressed Upload Cache (`_UPLOAD_CACHE`)**: Uploaded MP4s are hashed via 96-bit `BLAKE2b` into `clip_id` tokens so re-evaluating, re-rendering slow-mo HUDs, or saving clips to `data/tubes/` never re-uploads video bytes over HTTP.
- **Tier 2 — Engine Trajectory & Logit Cache (`AIRefereeEngine._clip_cache`)**: Caches `(VideoTrackingResult, extracted_windows, raw_logits, per_view_logits, frame_whistle_probs, view_weights)` keyed by `(path, size, mtime_ns, start_sec, end_sec, ball_box_scale)` so HUD overlay tweaks and active-learning tube extraction skip YOLO + Swin3D re-execution completely.
- **Tier 3 — Persistent Backbone Embedding Cache (`backbone_embeddings_cache.pt`)**: Stores `768-D` `Swin3D-S` embeddings keyed by `play_id@backbone_arch@tube_size`, making Tab 2 fine-tuning across **500+ real NBA tubes complete in ~3–6 seconds** on a laptop.
- **Broadcast VAR HUD Renderer (`render_annotated_video` in `referee.py`)**:
  - Uses precomputed 256-entry SIMD lookup tables (`cv2.LUT` at `0.76×` luminance) to gently dim the court outside the bright `ball_box` + circular ball spotlight, draws an 18-frame velocity-scaled gold ball trajectory trail, renders a compact non-intrusive **`252×108` top-left corner VAR scorebug**, pulses an expanding bracket around `ball_box` at `whistle_frame_idx`, and pipes raw BGR frames directly into single-pass H.264 (`avc1` on macOS / `ffmpeg libx264 -movflags +faststart` pipe everywhere else).

---

## 4. Repository Structure, Hardware Profiles & Quickstart

```text
AI-ML-Final-Project/
├── README.md                                     # Complete system, model, web framework & sources reference
├── reworked-AI-Ref/                              # PRIMARY FLAGSHIP PIPELINE (AI Referee Studio v2)
│   ├── AI_Referee_Colab_T4.ipynb                 # Normal-RAM Colab T4 full-scale 22-epoch training notebook
│   ├── app.py                                    # Web Studio launcher (Tornado VAR Studio + optional --gradio)
│   ├── requirements.txt                          # Cross-platform Python dependencies
│   ├── ai_ref/
│   │   ├── constants.py                          # Class maps, normalization stats, directory & checkpoint paths
│   │   ├── profiles.py                           # Auto-detected HardwareProfiles (colab-t4 vs local-lite)
│   │   ├── cli.py                                # Unified `python -m ai_ref {profile,scrape,preprocess,train,predict,ui}`
│   │   ├── scrapers/                             # Official NBA Replay Center + L2M scrapers & Rule 12 filter
│   │   ├── tracking/ball_tracker.py              # Basketball-YOLO11s + RTS Kalman + ByteTrack Role MOT + Pose 16-D
│   │   ├── data/                                 # GPU AutoBackend super-batch preprocessor & VARS PlayBag dataset
│   │   ├── models/r2plus1d_referee.py            # Swin3D-S / R(2+1)D-18 + RoleEncoder + Whistle Localizer + VARS Head
│   │   ├── training/                             # Focal + Whistle Gaussian KL + L2-SP Trainer & Temperature Scaler
│   │   ├── inference/referee.py                  # AIRefereeEngine, neural whistle selector & H.264 VAR HUD renderer
│   │   └── ui/web_app.py                         # Async Tornado Web Studio, REST API & Vanilla ES6/Canvas frontend
│   ├── scripts/                                  # Standalone CLI wrappers (01_scrape .. 04_predict)
│   ├── docs/                                     # Supplemental math, Rule 12, data pipeline & Colab guides
│   ├── tests/test_pipeline_smoke.py              # Automated unit, whistle-supervision & live HTTP integration suite
│   ├── weights/                                  # basketball_yolo11s.pt, best_ai_ref.pt, best_ai_ref_local_lite.pt
│   └── data/
│       ├── metadata/onball_plays.csv             # 8,033 verified Official NBA on-ball plays
│       ├── raw/                                  # 3-class MP4 clips ({no_foul,defensive_foul,offensive_foul}/)
│       ├── tubes/                                # Preprocessed (3,16,S,S) RGB + (16,16) Pose/Role .pt action tubes
│       ├── test/                                 # Strictly isolated held-out evaluation clips (zero train leakage)
│       └── annotated/                            # Rendered single Ball-Box Broadcast VAR HUD MP4s
└── discord-bot/                                  # Team engineering assistant bot ("Fred")
```

### Auto-Detected Hardware Profiles (`ai_ref/profiles.py`)

| Parameter | `colab-t4` (Normal-RAM `12.7 GB` / `15 GB` T4 VRAM) | `colab-t4` (High-RAM `>= 20 GB` GPU) | `local-lite` (`macOS MPS` / `CPU` Laptop) |
| :--- | :--- | :--- | :--- |
| **Ball Detector & Pose** | `Basketball-YOLO11s` (`768px`) + `YOLOv11s-Pose` | `Basketball-YOLO11s` (`960px`) + `YOLOv11s-Pose` | `Basketball-YOLO11s` (`640px`) + `YOLOv11n-Pose` |
| **GPU Super-Batch** | `256` YOLO frames / `512` Pose crops (FP16) | `320` YOLO frames / `640` Pose crops | `8` YOLO frames / `32` Pose crops |
| **Action-Tube Resolution** | `16` frames × `224×224` (`0.12s` stride) | `16` frames × `224×224` (`0.12s` stride) | `16` frames × `112×112` (loads `224px` `.pt` natively!) |
| **Training Mode & Epochs** | `partial_finetune` (Stage 3 tail + Stage 4), `22` epochs, no early stop | `partial_finetune`, `22` epochs, `batch_size=12` | `frozen_cached` (`backbone_embeddings_cache.pt`, ~3–6s) |
| **Inference Windows** | `5` NMS-spaced contact windows + horizontal flip TTA | `5` NMS-spaced contact windows + TTA | `4` windows (GPU/MPS) or `3` windows (CPU) |

### Quickstart Commands

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r reworked-AI-Ref/requirements.txt

# 2. Launch the 2-Tab Broadcast VAR Web Studio (http://127.0.0.1:7860)
python reworked-AI-Ref/app.py

# 3. Optional CLI Workflow (run from reworked-AI-Ref/)
cd reworked-AI-Ref
python -m ai_ref profile
python -m ai_ref scrape --seed-only --max-clips 360
python -m ai_ref preprocess
python -m ai_ref train --epochs 22
python -m ai_ref predict --test-dir

# 4. Run the automated end-to-end test suite
python -m unittest tests/test_pipeline_smoke.py -v
```

To train full-precision `224×224` `Swin3D-S` weights on `1,850+` balanced Official NBA clips in the cloud, open **[`reworked-AI-Ref/AI_Referee_Colab_T4.ipynb`](reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)** in Google Colab (**Runtime → T4 GPU → Run all**), download `best_ai_ref.pt`, and place it in `reworked-AI-Ref/weights/`.

---

## 5. Sources, Datasets, Pretrained Weights & Academic Bibliography

### 5.1 Official NBA Data & Officiating Rule Sources
1. **NBA Official Replay Center Video Archive** — Multi-angle broadcast & Secaucus Replay Center officiating review videos and rulings across the 2019–20 through 2025–26 NBA seasons: https://official.nba.com/archive/
2. **NBA Official Last Two Minute (L2M) Reports** — Play-by-play officiating audits (`CC`: Correct Call, `CNC`: Correct Non-Call, `INC`: Incorrect Non-Call, `IC`: Incorrect Call) linked to NBA Video Events CDN MP4 streams (`videos.nba.com` / `stats.nba.com`): https://official.nba.com/2025-26-nba-officiating-last-two-minute-reports/
3. **NBA Official Rulebook — Rule 12 (Fouls and Penalties) & Comments on the Rules (Section II: Basic Principles — Block/Charge & Verticality)** — Legal guarding position, cylinder verticality, hand-on-ball exception, off-arm extension, and airborne shooter landing space: https://official.nba.com/rule-no-12-fouls-and-penalties/

### 5.2 Pretrained Model Weights & Open-Source Checkpoints
4. **Basketball-YOLO11s (`boris-gans/basketball-yolo11s-detect`)** — Domain-finetuned YOLOv11s detector trained on basketball broadcast imagery for 10 semantic classes (`ball`, `rim`, `referee`, `player`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `player-dribble`, `number`), hosted on Hugging Face: https://huggingface.co/boris-gans/basketball-yolo11s-detect
5. **Ultralytics YOLOv11 Detection & Pose Estimation (`yolo11n.pt`, `yolo11s-pose.pt`, `yolo11n-pose.pt`)** — Jocher, G., Qiu, J., & Chaurasia, A. (2024). *Ultralytics YOLO11* (COCO 17-keypoint human pose estimation & object detection): https://github.com/ultralytics/ultralytics
6. **Torchvision Video Swin Transformer (`Swin3D_S_Weights.KINETICS400_V1`) & `R(2+1)D-18` (`R2Plus1D_18_Weights.KINETICS400_V1`)** — PyTorch `torchvision.models.video` pretrained 3D action recognition weights trained on Kinetics-400: https://pytorch.org/vision/stable/models.html#video-classification

### 5.3 Academic Literature & Algorithmic Foundations
7. **VARS / SoccerNet-MVFoul (Multi-View Video Assistant Referee)** — Held, J., Cioppa, A., Giancola, S., Hamdi, A., Ghanem, B., & Van Droogenbroeck, M. (2023). *"VARS: Video Assistant Referee System for Automated Soccer Decision Making from Multiple Views."* IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), pp. 5085–5096. https://arxiv.org/abs/2304.04617
8. **X-VARS (Explainable Multi-View Foul Recognition)** — Held, J., Itani, H., Cioppa, A., Giancola, S., Ghanem, B., & Van Droogenbroeck, M. (2024). *"X-VARS: Introducing Explainability in Football Refereeing with Multi-Modal Large Language Models."* IEEE/CVF CVPRW. https://arxiv.org/abs/2404.06332
9. **Video Swin Transformer (`Swin3D`)** — Liu, Z., Ning, J., Cao, Y., Wei, Y., Zhang, Z., Lin, S., & Hu, H. (2022). *"Video Swin Transformer."* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3202–3211. https://arxiv.org/abs/2106.13230
10. **R(2+1)D Factorized 3D Convolutions** — Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. (2018). *"A Closer Look at Spatiotemporal Convolutions for Action Recognition."* IEEE/CVF CVPR, pp. 6450–6459. https://arxiv.org/abs/1711.11248
11. **Gated Attention Multiple-Instance Learning (MIL Pooling)** — Ilse, M., Tomczak, J., & Welling, M. (2018). *"Attention-based Deep Multiple Instance Learning."* International Conference on Machine Learning (ICML), PMLR 80:2127–2136. https://arxiv.org/abs/1802.04712
12. **ByteTrack Multi-Object Tracking** — Zhang, Y., Sun, P., Jiang, Y., Yu, D., Weng, F., Yuan, Z., Luo, P., Liu, W., & Wang, X. (2022). *"ByteTrack: Multi-Object Tracking by Associating Every Detection Box."* European Conference on Computer Vision (ECCV), pp. 1–21. https://arxiv.org/abs/2110.06864
13. **Rauch-Tung-Striebel (RTS) Forward-Backward Kalman Smoother** — Rauch, H. E., Tung, F., & Striebel, C. T. (1965). *"Maximum Likelihood Estimates of Linear Dynamic Systems."* AIAA Journal, 3(8), 1445–1450. https://doi.org/10.2514/3.3166
14. **SpaceJam (Pose-Based Basketball Action Recognition)** — Francia, S., Calderara, S., Lanzi, D., & Simoni, A. (2022). *"Classificazione di Azioni Cestistiche Mediante Tecniche di Pose Estimation e Deep Learning (SpaceJam Basketball Dataset)."* University of Modena and Reggio Emilia / GitHub Benchmark: https://github.com/simonefrancia/SpaceJam
15. **Focal Loss** — Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *"Focal Loss for Dense Object Detection."* IEEE International Conference on Computer Vision (ICCV), pp. 2980–2988. https://arxiv.org/abs/1708.02002
16. **Class-Balanced Loss via Effective Sample Number** — Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). *"Class-Balanced Loss Based on Effective Number of Samples."* IEEE/CVF CVPR, pp. 9268–9277. https://arxiv.org/abs/1901.05555
17. **Neural Network Temperature Scaling Calibration** — Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *"On Calibration of Modern Neural Networks."* International Conference on Machine Learning (ICML), PMLR 70:1321–1330. https://arxiv.org/abs/1706.04599
18. **`L2-SP` Knowledge-Preserving Fine-Tuning Regularization** — Li, X., Grandvalet, Y., & Davoine, F. (2018). *"Explicit Inductive Bias for Transfer Learning with Convolutional Networks."* International Conference on Machine Learning (ICML), PMLR 80:2825–2834. https://arxiv.org/abs/1802.01483
19. **Kinetics-400 Human Action Dataset** — Kay, W., Carreira, J., Simonyan, K., Zhang, B., Hillier, C., Vijayanarasimhan, S., Viola, F., Green, T., Back, T., Natsev, P., Suleyman, M., & Zisserman, A. (2017). *"The Kinetics Human Action Video Dataset."* https://arxiv.org/abs/1705.06950

### 5.4 Core Software Frameworks
- **PyTorch & Torchvision** (Paszke et al., NeurIPS 2019) — Deep learning tensors, `Swin3D-S`/`R(2+1)D-18`, AMP mixed precision, and MPS/CUDA acceleration: https://pytorch.org/
- **Tornado Web Server** — Asynchronous Python HTTP server & RFC 7233 byte-range media streaming powering the Broadcast VAR Web Studio: https://www.tornadoweb.org/
- **OpenCV (`opencv-python-headless`) & FFmpeg (`libx264`)** — Video decoding, SIMD `cv2.LUT` spotlight rendering, 3D color histograms, and browser-native H.264 `+faststart` encoding: https://opencv.org/ & https://ffmpeg.org/
- **Scikit-Learn & NumPy** — Validation Macro-F1, Balanced Accuracy, confusion matrices, and vectorized kinematics: https://scikit-learn.org/ & https://numpy.org/
- **Requests & BeautifulSoup4** — Concurrent NBA CDN downloader and `official.nba.com` HTML/JSON archive scrapers.
