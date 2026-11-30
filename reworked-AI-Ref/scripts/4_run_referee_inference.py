#!/usr/bin/env python3
"""Stage 4 CLI: Run AI Referee Video Inference & Render Ball-Following HUD MP4."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_ref.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["predict", *sys.argv[1:]]))
