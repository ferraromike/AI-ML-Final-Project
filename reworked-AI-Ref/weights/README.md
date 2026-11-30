# Model Weights & Checkpoints (`weights/`)

Binary weights in this folder are gitignored to keep the repository lightweight.

## Automatically Managed Detectors & Checkpoints

1. **`basketball_yolo11s.pt` (`19.2 MB` — Primary Ball & Game-State Detector)**:
   - Downloaded automatically on first run from `boris-gans/basketball-yolo11s-detect`.
   - Fine-tuned on basketball broadcasts (`ball_vis_full`, `ball_vis_partial`, `ball_vis_visible`, `ball-in-basket`, `player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block`, `player`, `referee`, `rim`).
2. **`yolo11s-pose.pt` / `yolo11n-pose.pt` (2-Player Contact Pose Estimators)**:
   - Used on the 16 ball-centered crops to compute skeletal wrist-to-arm, verticality, and collision features.
3. **`yolo11n.pt` (`5.6 MB` — Optional Ultra-Lite Fallback Detector)**:
   - Selectable via `--detector yolo11n` or the Web App's **Ball Detector** dropdown.
4. **`best_ai_ref.pt` & `best_ai_ref_local_lite.pt` (`Swin3D-S` + `16-D` Role/Pose Checkpoints)**:
   - Exported by Stage 3 training on Colab (`best_ai_ref_local_lite.pt` uses `FP16` tensor storage for ~50% smaller file downloads while running identically on any local CPU/MPS/GPU).
5. **`tuned_ai_ref.pt` (Custom User-Tuned Checkpoints)**:
   - Saved directly from **Tab 2 (`Fine-Tune / Train Model`)** of `app.py` and hot-selectable in **Tab 1**.
