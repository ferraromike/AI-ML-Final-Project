# Normal-RAM Google Colab T4 & Local-Lite Workflow Guide

## 1. Training on Standard Free Google Colab T4 (`~12.7 GB` RAM / `15 GB` VRAM)

`reworked-AI-Ref` is specifically engineered so **standard free-tier Google Colab T4 runtimes (`~12.7 GB` system RAM, 2 CPU cores, `15.0 GB` T4 VRAM)** never run out of host RAM or GPU VRAM:

1. Open `reworked-AI-Ref/AI_Referee_Colab_T4.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU** (no High-RAM subscription required; High-RAM L4/A100 runtimes are also auto-detected and scaled up automatically).
3. *(Optional)* `MOUNT_GOOGLE_DRIVE = False` by default in **Cell 1** so **Runtime -> Run all** executes 100% unattended from Cell 1 to Cell 10 with zero OAuth popup stalls! If you click Colab's sidebar **Mount Drive** button (or set `MOUNT_GOOGLE_DRIVE = True`), preprocessed tubes automatically stage via `/tmp` and stream-copy to `/content/drive/MyDrive/AI-Referee/cache/onball_tubes_v3_fullscale.tar` while checkpoints mirror to `/content/drive/MyDrive/AI-Referee/weights/`.
4. Click **Runtime -> Run all**:
   - **Stage 1 (`8,710`-Play Manifest + Live Delta Scrape)**: Ships `data/metadata/onball_plays.csv` (`8,710` verified plays across all 8 Replay Archive seasons + multi-season L2M reports through Dec 2026, including `629` Offensive Fouls and `1,468` `2026-27` plays), interleaving newest Replay Archive & L2M clips across all 3 classes and downloading **`1,850` 1:1:1 class-balanced clips** on Normal-RAM T4 (`3,200` on High-RAM).
   - **Stage 2 (Direct GPU `AutoBackend` Super-Batcher + Overnight Auto-Resume)**: Overlaps double-buffered 8-clip CPU decoding (`< 6.0 GB` host RAM) with **`256`-frame `768px` FP16 `Basketball-YOLO11s`** and **`512`-crop `224px` FP16 `YOLOv11s-Pose`** direct GPU `AutoBackend` + `NMS` super-batches (`~7–10 GB` T4 VRAM, bypassing single-threaded CPU `LetterBox` overhead), atomically checkpointing `.pt` tubes to Google Drive every `200` clips so disconnects never lose progress.
   - **Stage 3 (VARS Multi-View `Swin3D-S` Training)**: Trains play-grouped multi-view bags across all `~3,100+` tubes (`batch_size=8` plays × `accum_steps=2`, `22` epochs, `~9–11 GB` T4 VRAM), mirroring every new best epoch directly to Google Drive.
   - **Dual Checkpoint Export**:
     - `weights/best_ai_ref.pt` (FP32 master checkpoint)
     - `weights/best_ai_ref_local_lite.pt` (~50% smaller FP16-stored portable checkpoint)

### Keeping Laptop + Colab Awake Overnight (macOS)
1. Plug in your MacBook charger and run macOS's built-in sleep inhibitor in a Terminal tab:
   ```bash
   caffeinate -dims
   ```
   *(Prevents display sleep `-d`, idle sleep `-i`, disk sleep `-m`, and system sleep `-s` until you press `Ctrl+C`.)*
2. In Chrome (`chrome://settings/performance`), add `colab.research.google.com` under **"Always keep these sites active"** so Chrome's Memory Saver never freezes the background tab.
3. Keep `MOUNT_GOOGLE_DRIVE = True` in Cell 1: if Colab's runtime ever resets overnight, re-running **Runtime -> Run all** automatically restores all checkpointed tubes from `/content/drive/MyDrive/AI-Referee/cache/onball_tubes_v3_fullscale.tar` in ~5 seconds and resumes from the exact remaining clips!

---

## 2. Running Locally on Any Laptop (`local-lite`)

The **exact same `Swin3D-S` `.pt` checkpoint** trained at `224x224` on Colab runs natively at `112x112` on macOS (Apple Silicon M1–M4 `MPS` or Intel), Windows, and Linux CPU:

### Step 1: Place Your Checkpoint (Optional — Pre-Trained Weights Auto-Detected)
Copy `best_ai_ref.pt` (preferred full-precision FP32 primary checkpoint, or `best_ai_ref_local_lite.pt`) into:
```text
reworked-AI-Ref/weights/best_ai_ref.pt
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

For a **100% local unattended overnight run on Apple Silicon (`MPS`) or local GPU** without a browser:
```bash
caffeinate -dims bash -c '
  ./venv/bin/python reworked-AI-Ref/scripts/1_scrape_onball_data.py --seed-only --max-clips 1850 --replay-quality sd &&
  ./venv/bin/python reworked-AI-Ref/scripts/2_preprocess_ball_tubes.py --profile local-lite &&
  ./venv/bin/python reworked-AI-Ref/scripts/3_train_ai_referee.py --profile local-lite --backbone-mode partial_finetune --epochs 20
' > overnight_run.log 2>&1 &
```
