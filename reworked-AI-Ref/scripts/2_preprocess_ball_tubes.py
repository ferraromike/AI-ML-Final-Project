#!/usr/bin/env python3
"""Stage 2 CLI: Follow the Ball with YOLO & Extract Stabilized On-Ball Action Tubes."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_ref.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["preprocess", *sys.argv[1:]]))
