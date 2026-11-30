# Isolated Test Clips (`data/test/`)

Drop any `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` basketball clips here for held-out evaluation:

```bash
python scripts/4_run_referee_inference.py --test-dir
```

All filenames in `data/test/` are strictly excluded from Stage 2 preprocessing and Stage 3 training splits.
