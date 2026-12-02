# Normal-RAM Google Colab T4 & Local-Lite Workflow Guide

## 1. Training on Standard Free Google Colab T4 (`~12.7 GB` RAM / `15 GB` VRAM)

`reworked-AI-Ref` is specifically engineered so **standard free-tier Google Colab T4 runtimes (`~12.7 GB` system RAM, 2 CPU cores, `15.0 GB` T4 VRAM)** never run out of host RAM or GPU VRAM:

1. Open `reworked-AI-Ref/AI_Referee_Colab_T4.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU** (no High-RAM subscription required; High-RAM L4/A100 runtimes are also auto-detected and scaled up automatically).
3. *(Recommended)* Leave `MOUNT_GOOGLE_DRIVE = True` in **Cell 1** so preprocessed tubes cache to `/content/drive/MyDrive/AI-Referee/cache/onball_tubes_cache.tar` (~5s reload on future sessions) and checkpoints mirror to `/content/drive/MyDrive/AI-Referee/weights/`.
4. Click **Runtime -> Run all**:
   - **Stage 1 (`8,033`-Play Manifest + Live Delta Scrape)**: Ships `data/metadata/onball_plays.csv` (`8,033` verified plays, `7,944` unique direct NBA CDN URLs across all 8 Replay Archive seasons + multi-season L2M reports, including `617` Offensive Fouls), checks the latest current-season games, and downloads **`1,850` 1:1:1 class-balanced clips** on Normal-RAM T4 (`3,200` on High-RAM).
   - **Stage 2 (High-VRAM GPU Super-Batcher + Normal-RAM Streaming)**: Streams one 8-clip CPU chunk at a time (`< 6.2 GB` host RAM) into **`224`-frame `960px` FP16 `Basketball-YOLO11s` super-batches (`~7.5–9.5 GB` T4 VRAM)**, GPU 3D-histogram shot cuts, GPU zero-reopen `224x224` bilinear tube cropping, and **`384`-crop `320px` FP16 `YOLOv11s-Pose` super-batches (`~4.5–6.0 GB` T4 VRAM)** (`~3,100+` multi-angle `.pt` tubes total), freeing raw MP4s per chunk and releasing detector VRAM before Stage 3.
   - **Stage 3 (VARS Multi-View `Swin3D-S` Training)**: Trains play-grouped multi-view bags across all `~3,100+` tubes (`batch_size=8` plays × `accum_steps=2`, `22` epochs, `~9–11 GB` T4 VRAM with automatic CUDA OOM micro-batch splitting).
   - **Dual Checkpoint Export**:
     - `weights/best_ai_ref.pt` (FP32 master checkpoint)
     - `weights/best_ai_ref_local_lite.pt` (~50% smaller FP16-stored portable checkpoint)

---

## 2. Running Locally on Any Laptop (`local-lite`)

The **exact same `Swin3D-S` `.pt` checkpoint** trained at `224x224` on Colab runs natively at `112x112` on macOS (Apple Silicon M1–M4 `MPS` or Intel), Windows, and Linux CPU:

### Step 1: Place Your Checkpoint (Optional — Pre-Trained Weights Auto-Detected)
Copy `best_ai_ref_local_lite.pt` (or `best_ai_ref.pt`) into:
```text
reworked-AI-Ref/weights/best_ai_ref_local_lite.pt
```

### Step 2: Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r reworked-AI-Ref/requirements.txt
```

### Step 3: Launch the 2-Tab Web Studio or Run CLI Inference
On laptops without a cloud CUDA GPU, `--profile auto` selects `local-lite` (`640px @ 6 Hz` scan, `(3, 16, 112, 112)` VARS 2-window evaluation, plus dynamic `INT8` head quantization on CPU):

```bash
# Launch interactive 2-Tab AI Referee Studio Web App at http://127.0.0.1:7860
python reworked-AI-Ref/app.py

# Single-clip CLI evaluation + annotated single Ball-Box MP4 export
python reworked-AI-Ref/scripts/4_run_referee_inference.py --video reworked-AI-Ref/data/test/celticsfoul.mp4

# Batch evaluate all held-out clips in reworked-AI-Ref/data/test/
python reworked-AI-Ref/scripts/4_run_referee_inference.py --test-dir
```

---

## 3. Fast Local Model Fine-Tuning (Without a Dedicated GPU)

You can also fine-tune the Order-Aware Role/Pose Encoder + VARS Multi-View Aggregator + Decision Head locally in seconds (via **Tab 2** of `app.py` or CLI):
```bash
python reworked-AI-Ref/scripts/3_train_ai_referee.py --profile local-lite --epochs 12
```
In `local-lite` (`frozen_cached`) mode, `trainer.py` caches `Swin3D-S` (`768-D`) visual embeddings once to `data/tubes/backbone_embeddings_cache.pt` and trains the temporal kinematic attention + VARS multi-view head in seconds using `< 650 MB` RAM.
