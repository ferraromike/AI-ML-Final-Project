# Isolated Test Clips (`data/test/`)

Contains strictly isolated held-out evaluation clips (including recent `2026-27` Replay Archive and L2M plays across `no_foul`, `defensive_foul`, and `offensive_foul` documented in `../metadata/test_onball.csv`). Drop any `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` basketball clips here for held-out evaluation:

```bash
python scripts/4_run_referee_inference.py --test-dir
```

All filenames in `data/test/` and play IDs in `data/metadata/test_onball.csv` are strictly excluded from `onball_plays.csv`, Stage 2 preprocessing, and Stage 3 training splits.
