#!/usr/bin/env python3
"""Stage 3 CLI: Train Pretrained R(2+1)D-18 3-Class AI Referee (Colab T4 & Local-Lite)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_ref.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
