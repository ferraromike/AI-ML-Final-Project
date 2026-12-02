# Normal-RAM Google Colab T4 & Local-Lite Workflow Guide

## 1. Training on Standard Free Google Colab T4 (`~12.7 GB` RAM / `15 GB` VRAM)

`reworked-AI-Ref` is specifically engineered so **standard free-tier Google Colab T4 runtimes (`~12.7 GB` system RAM, 2 CPU cores, `15.0 GB` T4 VRAM)** never run out of host RAM or GPU VRAM:

1. Open `reworked-AI-Ref/AI_Referee_Colab_T4.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU** (no High-RAM subscription required; High-RAM L4/A100 runtimes are also auto-detected and scaled up automatically).
3. *(Recommended)* Leave `MOUNT_GOOGLE_DRIVE = True` in **Cell 1** so preprocessed tubes cache to `/content/drive/MyDrive/AI-Referee/cache/onball_tubes_cache.tar` (~5s reload on future sessions) and checkpoints mirror to `/content/drive/MyDrive/AI-Referee/weights/`.
4. Click **Runtime -> Run all**:
   - **Stage 1 (Instant Pre-Seeded Manifest)**: Uses `data/metadata/onball_plays.csv` (`1,051` verified on-ball plays, `610` direct HD NBA CDN URLs) immediately and downloads balanced clips in parallel. Set `RUN_LIVE_WEB_SCRAPE = True` in Cell 3 whenever you want to crawl brand-new NBA games.
   - **Stage 2 (Normal-RAM Bounded Extraction)**: Decodes 4 clips per bounded chunk (`832px @ 10 Hz`, `< 1.1 GB` RAM), streams `Basketball-YOLO11s` (`batch=48`) and confidence-gated `YOLOv11-Pose` (`batch=64`) without retaining Ultralytics `Results` images, crops exact full-res `224x224` tubes, and calls `tracker.release_memory()` + `torch.cuda.empty_cache()` before Stage 3.
   - **Stage 3 (VARS Multi-View `Swin3D-S` Training)**: Trains play-grouped multi-view bags (`batch_size=4` plays × `accum_steps=4` = effective batch `16`, `< 7.0 GB` T4 VRAM) with FP16 AMP and masked view execution (`x[view_mask]`).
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
