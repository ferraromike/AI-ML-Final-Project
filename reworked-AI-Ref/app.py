#!/usr/bin/env python3
"""One-command launcher for the AI Referee Local / Colab Web App."""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from ai_ref.ui.web_app import launch_web_app  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the AI Referee Web Interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 for LAN access).")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--gradio", action="store_true", help="Use the Gradio Blocks UI instead of the Broadcast Studio UI.")
    parser.add_argument("--checkpoint", default=None, help="Optional custom .pt checkpoint path.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open a browser tab.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    launch_web_app(
        host=args.host,
        port=args.port,
        share=True if args.share else None,
        checkpoint_path=args.checkpoint,
        open_browser=not args.no_browser,
        prefer_gradio=bool(args.gradio),
    )


if __name__ == "__main__":
    main()
