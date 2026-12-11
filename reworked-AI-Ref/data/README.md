# Dataset Directory Layout (`data/`)

## Subdirectories

- **`metadata/`**:
  - `onball_plays.csv`: Pre-seeded, chronologically ordered & multi-source interleaved master manifest (`8,710` verified on-ball plays across 8 NBA Replay Archive seasons + multi-season L2M Reports through Dec 2026, including `629` Offensive Fouls and `1,468` `2026-27` plays).
  - `replay_onball.csv`: Filtered on-ball Coach's Challenge plays (`6,195` training plays) from the NBA Official Replay Archive (`2019-20`..`2026-27`).
  - `l2m_onball.csv`: Filtered on-ball foul plays (`2,517` training plays with resolved CDN `.mp4` streams) from NBA Last Two Minute (L2M) reports.
  - `test_onball.csv`: Official NBA ground-truth rulings for held-out `data/test/` clips (spanning recent `2026-27` Replay Archive and L2M plays across all 3 classes).
- **`raw/{no_foul,defensive_foul,offensive_foul}/`**:
  - Downloaded broadcast and Replay Center `.mp4` clips organized by their 3-class ground-truth label (gitignored).
- **`tubes/`**:
  - Stabilized 1:1 ball-box `(3, 16, H, W)` `uint8` RGB + `(16, 16)` Role/Pose `.pt` tensors produced by `scripts/2_preprocess_ball_tubes.py`, plus `tubes_manifest.json` and `backbone_embeddings_cache.pt` when running `frozen_cached` training (gitignored).
- **`test/`**:
  - Strictly isolated held-out evaluation clips. Any video file stem present in `data/test/` is automatically excluded from metadata seeding, Stage 2 preprocessing, and Stage 3 training splits to guarantee zero data leakage.
- **`annotated/`**:
  - Rendered single Ball-Box Referee HUD `.mp4` videos and `test_rulings.json` summaries produced by `AIRefereeEngine` (gitignored).
