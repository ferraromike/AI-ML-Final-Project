# Model Weights & Checkpoints (`weights/`)

Binary weights in this folder are gitignored to keep the repository lightweight.

## Files Managed Automatically

1. **`yolo11s.pt` (`colab-t4` default)**:
   - Ultralytics YOLOv11 Small detector used on Google Colab T4 GPUs at `960px` to detect the basketball (`sports ball`, class `32`) and active court players (`person`, class `0`).
2. **`yolo11n.pt` (`local-lite` default)**:
   - Ultralytics YOLOv11 Nano detector (~5.6 MB) used on local laptops (`CPU`, Apple Silicon `MPS`, or entry GPUs) at `640px`.
3. **`best_ai_ref.pt`**:
   - Primary trained `BallCentricR2Plus1DReferee` checkpoint containing full `FP32` weights, calibrated softmax `temperature`, and validation metrics.
4. **`best_ai_ref_local_lite.pt`**:
   - Compact `FP16`-stored portable checkpoint (~50% smaller file size) exported automatically alongside `best_ai_ref.pt` at the end of training. Copy this single file from Colab / Google Drive into your local `reworked-AI-Ref/weights/` folder to run local CLI or Web App inference on any device.
