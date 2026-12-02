# Dataset Directory Layout (`data/`)

## Subdirectories

- **`metadata/`**:
  - `onball_plays.csv`: Pre-seeded & deduplicated master manifest (`1,051` verified on-ball plays across Replay Archive + L2M Reports; `610` direct HD NBA CDN URLs ready for instant Colab download).
  - `replay_onball.csv`: Filtered on-ball Coach's Challenge plays from the NBA Official Replay Archive.
  - `l2m_onball.csv`: Filtered on-ball foul plays from NBA Last Two Minute (L2M) reports.
- **`raw/{no_foul,defensive_foul,offensive_foul}/`**:
  - Downloaded broadcast and Replay Center `.mp4` clips organized by their 3-class ground-truth label (gitignored).
- **`tubes/`**:
  - Stabilized 1:1 ball-box `(3, 16, H, W)` `uint8` RGB + `(16, 16)` Role/Pose `.pt` tensors produced by `scripts/2_preprocess_ball_tubes.py`, plus `tubes_manifest.json` and `backbone_embeddings_cache.pt` when running `frozen_cached` training (gitignored).
- **`test/`**:
  - Strictly isolated held-out evaluation clips. Any video file stem present in `data/test/` is automatically excluded from metadata seeding, Stage 2 preprocessing, and Stage 3 training splits to guarantee zero data leakage.
- **`annotated/`**:
  - Rendered single Ball-Box Referee HUD `.mp4` videos and `test_rulings.json` summaries produced by `AIRefereeEngine` (gitignored).
