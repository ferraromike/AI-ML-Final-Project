# Dataset Directory Layout (`data/`)

All datasets inside `reworked-AI-Ref/data/` are built **completely from scratch** by the unified scrapers (`scripts/1_scrape_onball_data.py`) without copying legacy CSVs.

## Subdirectories

- **`metadata/`**:
  - `l2m_onball.csv`: Filtered on-ball foul plays scraped from NBA Last Two Minute (L2M) reports.
  - `replay_onball.csv`: Filtered on-ball foul challenges scraped from the NBA Official Replay Archive.
  - `onball_plays.csv`: Deduplicated master training manifest combining both sources.
- **`raw/{no_foul,defensive_foul,offensive_foul}/`**:
  - Downloaded broadcast and Replay Center `.mp4` clips organized by their 3-class ground-truth label.
- **`tubes/`**:
  - Stabilized ball-centered `(3, 16, H, W)` `uint8` PyTorch `.pt` action tubes produced by `scripts/2_preprocess_ball_tubes.py`, plus `r2plus1d_embeddings_cache.pt` when running `local-lite` cached training.
- **`test/`**:
  - Strictly isolated evaluation clips. Any video file stem present in `data/test/` is automatically excluded from training tube discovery to guarantee zero data leakage.
- **`annotated/`**:
  - Rendered broadcast HUD `.mp4` videos and `test_rulings.json` summaries produced by `AIRefereeEngine`.
