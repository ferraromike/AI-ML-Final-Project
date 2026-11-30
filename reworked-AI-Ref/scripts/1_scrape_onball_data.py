#!/usr/bin/env python3
"""Stage 1 CLI: Scrape NBA Replay Archive & Last Two Minute (L2M) Reports for On-Ball Fouls."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_ref.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["scrape", *sys.argv[1:]]))
