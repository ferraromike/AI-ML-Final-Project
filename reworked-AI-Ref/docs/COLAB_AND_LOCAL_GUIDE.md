# Google Colab T4 & Local-Lite Workflow Guide

## 1. Training at Full Scale on Google Colab T4 GPU

1. Upload `reworked-AI-Ref/AI_Referee_Colab_T4.ipynb` to [Google Colab](https://colab.research.google.com/) (or open directly from your GitHub `rework` branch).
2. In the top menu, select **Runtime -> Change runtime type -> Hardware accelerator: T4 GPU**.
3. *(Optional)* In **Cell 1**, set `MOUNT_GOOGLE_DRIVE = True` so trained checkpoints automatically back up to `/content/drive/MyDrive/AI-Referee/weights/`.
4. Run all cells:
   - **Profile Auto-Detection**: Automatically activates `colab-t4` (`FP16` mixed precision, `yolo11s.pt` @ `960px`, `12 Hz` scan, `(3, 16, 224, 224)` tubes, differential-LR fine-tuning of `R(2+1)D-18` `layer2..layer4` + head).
   - **Dual Checkpoint Export**: Saves both:
     - `weights/best_ai_ref.pt` (~127 MB FP32)
     - `weights/best_ai_ref_local_lite.pt` (~63 MB FP16-compressed storage)

---

## 2. Running Locally on Any Device (`local-lite`)

To use your Colab-trained model on **any laptop or future device** (macOS Apple Silicon M1–M4, Intel Mac, Windows laptop, or CPU-only Linux):

### Step 1: Copy the Portable Checkpoint
Download `best_ai_ref_local_lite.pt` from Colab (or Google Drive) and place it inside:
```text
reworked-AI-Ref/weights/best_ai_ref_local_lite.pt
```

### Step 2: Install Dependencies
```bash
cd reworked-AI-Ref
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Run Local Inference or Web App
When executed on a laptop without a T4-class CUDA GPU, `--profile auto` automatically selects `local-lite`:
- Uses lightweight `yolo11n.pt` (`640px`, `5 Hz` scan + Kalman interpolation across all video frames).
- Evaluates `R(2+1)D-18` on `(3, 16, 112, 112)` crops (~4x less compute & RAM than `224x224`) + dynamic `INT8` linear quantization on CPU.

```bash
# CLI single-clip evaluation + annotated MP4 export
python scripts/4_run_referee_inference.py --video path/to/clip.mp4

# Batch evaluate all clips in data/test/
python scripts/4_run_referee_inference.py --test-dir

# Launch interactive browser drag-and-drop UI at http://127.0.0.1:7860
python app.py
```

---

## 3. Lightweight Local Training (Without a GPU)

Even if you want to test training or fine-tune the classification head locally without Colab:
```bash
python scripts/3_train_ai_referee.py --profile local-lite --epochs 10
```
In `local-lite` mode, `trainer.py` freezes the pretrained `R(2+1)D-18` backbone, extracts and caches `512-D` embeddings once to `data/tubes/r2plus1d_embeddings_cache.pt`, and trains the 3-class `RefereeDecisionHead` in seconds using < 600 MB RAM.
