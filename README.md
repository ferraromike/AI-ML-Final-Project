# AI Basketball Referee: Single Ball-Box Spatiotemporal & Multi-View Foul Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ferraromike/AI-ML-Final-Project/blob/rework/reworked-AI-Ref/AI_Referee_Colab_T4.ipynb)

A cross-platform Computer Vision, Pose Estimation, and Multi-View Video Assistant Referee (VAR) system engineered to **detect and classify on-ball NBA basketball fouls** (`0: No Foul`, `1: Defensive Foul`, `2: Offensive Foul`) seamlessly on **Standard Normal-RAM (`~12.7 GB`) Google Colab T4 GPUs** and **local laptops (`macOS Apple Silicon MPS / Intel`, `Windows`, `Linux`)**.

> **Primary Flagship Pipeline**: All production code, tests, web studio UI, and Colab T4 notebooks live in **[`reworked-AI-Ref/`](reworked-AI-Ref/README.md)**. Earlier single-source research prototypes (`NBA-Foul-Classifier-WIP/` and `NBA-Replay-Foul-Classifier/`) are preserved in the repository for reference.

---

## 1. Flagship Architecture (`reworked-AI-Ref/`)

```mermaid
flowchart LR
    A["NBA Broadcast / Replay MP4"] --> B["Basketball-YOLO11s + RTS Kalman<br/>Single Clean Ball-Box Lock"]
    B --> C["Unclipped ByteTrack Role MOT<br/>+ Confidence-Gated YOLOv11-Pose"]
    C --> D["Swin3D-S (768-D) +<br/>Order-Aware 16-D Role Encoder (192-D)"]
    D --> E["VARS Multi-View Attention Pooling<br/>-> Calibrated 3-Class Referee Ruling"]
    E --> F["Single Ball-Box Broadcast HUD MP4<br/>& 2-Tab AI Referee Studio (app.py)"]
```

### Core Models & What Each One Does
1. **`Basketball-YOLO11s` (`boris-gans/basketball-yolo11s-detect`, `19.2 MB`) — Ball Lock & Semantic Role Cues**:
   - Renders **ONLY ONE smooth square bounding box around the basketball (`ball_box`)** on annotated videos — zero cluttered off-ball player boxes.
   - Internally uses semantic classes (`ball_vis_*`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `referee`, `rim`), **RTS Constant-Velocity Kalman smoothing**, **possession occlusion bridging** (when arms wrap around the ball), **explicit referee suppression**, and **ByteTrack-style unclipped player tracklets with hysteresis** so Offense and Defense velocities & identities never flip mid-contest.
2. **`YOLOv11-Pose` (`yolo11s-pose.pt` / `yolo11n-pose.pt`) — Confidence-Gated 2-Player Contact Mechanics**:
   - Evaluates the `1:1` cropped `ball_box` sequence with strict **`keypoints.conf >= 0.30` gating** (preventing out-of-crop ankle/hip hallucinations) and bipartite role alignment to measure wrist-to-arm slap distance, wrist-to-ball clean-block distance, cylinder invasion, verticality cosine, off-arm push-off extension, and landing-zone intrusion.
3. **`OffenseDefenseRoleEncoder` (`192-D`) — Order-Aware Temporal Kinematics**:
   - Combines `16-D` role/pose features with explicit frame-to-frame velocity ($\Delta \mathbf{r}_t$), depthwise-separable 1D temporal convolution, sinusoidal positional encoding, 4-head temporal self-attention, and contact-aware frame attention pooling.
4. **`Swin3D-S` (`49.8M`, Kinetics-400) + `ViewAttentionAggregator` (`960-D` VARS Fusion)**:
   - Extracts `768-D` shifted-window 3D Transformer features (`224x224` on Colab T4, `112x112` on `local-lite` using the **exact same `.pt` checkpoint**) while executing the 3D backbone only on unmasked views (`x[view_mask]`).
   - Pools multiple camera angles or temporal windows per play via **VARS Gated Multi-View Attention** into a temperature-calibrated 3-class `RefereeDecisionHead`.

---

## 2. Grounding in Similar Tools & Research Literature

| Related System / Benchmark | Key Mechanism | How `reworked-AI-Ref` Applies It |
| :--- | :--- | :--- |
| **VARS & SoccerNet-MVFoul** *(Held et al., CVPRW)* | Multi-view soccer Video Assistant Referee with **Attention View Aggregation** over replay angles. | Play-grouped training (`OnBallPlayBagDataset`) + **VARS Gated Multi-View Attention** (`ViewAttentionAggregator`) so occluded replay angles are down-weighted automatically, paired with single-stage damped Class-Balanced Focal Loss. |
| **HoopsRadar / BasketVision / Basketball-SORT** | Fine-tuned basketball YOLO + **Kalman filter & ByteTrack** low-confidence tracking + possession state. | RTS Kalman smoother + possession/shot occlusion bridge + unclipped 2-stage ByteTrack player association under the hood, while keeping visual output strictly a single clean Ball Box. |
| **SpaceJam & POGARS** *(Basketball & Group Pose Action)* | Confidence-filtered 2D joint trajectories + temporal convs / positional encodings. | Strict `conf >= 0.30` joint gating inside `ball_box` crops + temporal velocity ($\Delta \mathbf{r}_t$), 1D temporal conv, and sinusoidal positional encoding. |

---

## 3. Engineered for Normal-RAM (`~12.7 GB`) Google Colab T4 + High-Throughput `15 GB` VRAM

Free-tier Google Colab T4 instances provide **`~12.7 GB` system CPU RAM**, **2 vCPUs**, and **`15.0 GB` dedicated T4 GPU VRAM**. `reworked-AI-Ref/ai_ref/profiles.py` decouples Host CPU RAM from GPU VRAM so the GPU runs full throttle without crashing host RAM:
- **Direct GPU `AutoBackend` Super-Batching (`7–11 GB / 15 GB` VRAM)**: Runs **`256`-frame `768px` FP16 `Basketball-YOLO11s`** and **`512`-crop `224px` FP16 `YOLOv11s-Pose`** direct GPU `AutoBackend` + `NMS` super-batches (bypassing single-threaded CPU `LetterBox` & `Results` overhead), GPU 3D-histogram shot cuts, and GPU zero-reopen `224x224` bilinear tube cropping.
- **Double-Buffered Normal-RAM (`12.7 GB`) Streaming + Overnight Auto-Resume**: Overlaps background CPU H.264 decoding with GPU execution across 8-clip double-buffered chunks (`< 6.0 GB` host RAM), deletes converted raw MP4s per chunk, and atomically checkpoints `.pt` tubes to Google Drive every `200` clips so overnight disconnects lose zero progress.
- **Stage-Boundary GPU Cleanup + `batch_size=8` VARS Training**: Unloads YOLO/Pose models before Stage 3 and trains `Swin3D-S` + VARS Multi-View (`batch_size=8` play bags × `accum_steps=2`, `22` epochs, `~9–11 GB` T4 VRAM) while skipping padded views (`x[view_mask]`).
- **8,033-Play Pre-Seeded Manifest**: Ships `reworked-AI-Ref/data/metadata/onball_plays.csv` (**`8,033` verified on-ball plays, `7,944` unique direct NBA CDN URLs**: `4,477` Defensive Fouls, `2,943` No Fouls, `617` Offensive Fouls) plus live current-season delta scraping.

---

## 4. Repository Structure

```text
AI-ML-Final-Project/
├── README.md                                  # Project overview, research comparison & quickstart
├── reworked-AI-Ref/                           # PRIMARY FLAGSHIP PIPELINE (AI Referee Studio v2.0)
│   ├── AI_Referee_Colab_T4.ipynb              # Normal-RAM Colab T4 end-to-end training & demo notebook
│   ├── app.py                                 # 2-Tab Web Studio (Live Play Review + Browser Fine-Tuner)
│   ├── requirements.txt                       # Cross-platform Python dependencies
│   ├── ai_ref/                                # Modular package (profiles, scrapers, tracking, models, training, inference, ui)
│   ├── scripts/                               # 4-stage CLI entrypoints (scrape, preprocess, train, predict)
│   ├── docs/                                  # Detailed math, Colab/Local guide, data pipeline & NBA Rule 12 docs
│   ├── tests/test_pipeline_smoke.py           # 10 end-to-end unit & live web server integration tests
│   ├── weights/                               # basketball_yolo11s.pt, best_ai_ref.pt, best_ai_ref_local_lite.pt
│   └── data/
│       ├── metadata/onball_plays.csv          # 8,033 pre-seeded verified on-ball plays (Replay + L2M)
│       ├── raw/                               # Downloaded 3-class MP4 clips ({no_foul,defensive_foul,offensive_foul}/)
│       ├── tubes/                             # Preprocessed (3,16,S,S) RGB + (16,16) Role/Pose .pt tubes
│       ├── test/                              # Strictly isolated held-out test clips (zero train leakage)
│       └── annotated/                         # Exported single Ball-Box HUD MP4s & test_rulings.json
├── NBA-Foul-Classifier-WIP/                   # Legacy Prototype 1: L2M binary R(2+1)D-18 pipeline (reference)
├── NBA-Replay-Foul-Classifier/                # Legacy Prototype 2: Replay Archive multi-head pipeline (reference)
└── discord-bot/                               # Team engineering assistant ("Fred")
```

---

## 5. Quickstart (Colab T4 & Local Laptop)

### Option A: Local Setup & 2-Tab Web Studio (`macOS` / `Windows` / `Linux`)
```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r reworked-AI-Ref/requirements.txt

# Launch the interactive 2-Tab AI Referee Studio in your browser (http://127.0.0.1:7860)
python reworked-AI-Ref/app.py
```

### Option B: Command-Line Pipeline (`ai-ref` CLI)
```bash
cd reworked-AI-Ref

# 1. Inspect auto-detected hardware profile (colab-t4 vs local-lite)
python -m ai_ref profile

# 2. Download a balanced set of clips from pre-seeded onball_plays.csv (add --no-seed for fresh web crawl)
python -m ai_ref scrape --seed-only --max-clips 60

# 3. Extract single Ball-Box tubes + confidence-gated 16-D Role/Pose kinematics
python -m ai_ref preprocess

# 4. Train Swin3D-S + Order-Aware Role Encoder + VARS Multi-View Aggregator
python -m ai_ref train --epochs 12

# 5. Evaluate held-out test clips in data/test/ and export annotated MP4s to data/annotated/
python -m ai_ref predict --test-dir

# 6. Run the automated 10-test verification suite
python -m unittest tests/test_pipeline_smoke.py -v
```

### Option C: Full-Scale Training on Google Colab (Normal-RAM T4)
Open [`reworked-AI-Ref/AI_Referee_Colab_T4.ipynb`](reworked-AI-Ref/AI_Referee_Colab_T4.ipynb) in Google Colab (**Runtime -> T4 GPU -> Run all**), then download `best_ai_ref_local_lite.pt` into `reworked-AI-Ref/weights/` to use your cloud-trained weights locally at `112x112`!
