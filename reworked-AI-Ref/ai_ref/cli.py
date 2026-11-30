"""Unified Command-Line Interface (`ai-ref` / `python -m ai_ref`)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Sequence

from ai_ref.constants import DEFAULT_CHECKPOINT_PATH, LOCAL_LITE_CHECKPOINT_PATH, TEST_DIR, TUBES_DIR, UNIFIED_METADATA_CSV
from ai_ref.data.preprocess import generate_synthetic_demo_tubes, preprocess_onball_videos
from ai_ref.inference.referee import AIRefereeEngine, evaluate_test_directory
from ai_ref.profiles import configure_runtime_environment, get_hardware_profile
from ai_ref.scrapers.unified_builder import build_unified_onball_dataset
from ai_ref.training.trainer import train_ai_referee
from ai_ref.ui.web_app import launch_web_app


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-ref",
        description="Ball-Centric On-Ball AI Referee (YOLO + Pretrained R(2+1)D-18) for Colab T4 & Local-Lite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 0. Inspect active hardware profile
    p_prof = sub.add_parser("profile", help="Inspect detected hardware profile (colab-t4 vs local-lite).")
    p_prof.add_argument("--profile", default="auto", choices=["auto", "colab-t4", "local-lite"])
    p_prof.add_argument("--device", default="auto")

    # 1. Scrape fresh Replay Archive + L2M on-ball datasets
    p_scrape = sub.add_parser("scrape", help="Scrape NBA Replay Archive & L2M Reports strictly for on-ball fouls.")
    p_scrape.add_argument("--l2m-games", type=int, default=20, help="Max L2M game reports to inspect.")
    p_scrape.add_argument("--l2m-archive", action="store_true", help="Include historical L2M archive seasons.")
    p_scrape.add_argument(
        "--replay-seasons",
        nargs="+",
        default=["2026-27", "2025-26"],
        help="Replay Archive seasons to query.",
    )
    p_scrape.add_argument("--replay-max-inspect", type=int, default=250, help="Max replay items to inspect.")
    p_scrape.add_argument("--replay-quality", choices=["hd", "sd"], default="hd", help="Replay MP4 quality.")
    p_scrape.add_argument("--max-clips", type=int, default=120, help="Max MP4 clips to download (0 = all).")
    p_scrape.add_argument("--metadata-only", action="store_true", help="Scrape CSV metadata without downloading MP4s.")
    p_scrape.add_argument("--workers", type=int, default=6, help="Concurrent HTTP workers.")

    # 2. Preprocess ball-centered action tubes
    p_prep = sub.add_parser("preprocess", help="Follow the ball with YOLO & extract ball-centered RGB tubes.")
    p_prep.add_argument("--profile", default="auto", choices=["auto", "colab-t4", "local-lite"])
    p_prep.add_argument("--device", default="auto")
    p_prep.add_argument("--max-clips", type=int, default=0, help="Max clips to process (0 = all).")
    p_prep.add_argument("--overwrite", action="store_true", help="Re-extract existing .pt tubes.")
    p_prep.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Generate synthetic 3-class ball-interaction tubes for offline smoke testing.",
    )
    p_prep.add_argument("--synthetic-per-class", type=int, default=12)

    # 3. Train pretrained R(2+1)D-18 3-class referee
    p_train = sub.add_parser("train", help="Train pretrained R(2+1)D-18 on ball-centered action tubes.")
    p_train.add_argument("--profile", default="auto", choices=["auto", "colab-t4", "local-lite"])
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--accum-steps", type=int, default=None)
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument(
        "--backbone-mode",
        choices=["full_finetune", "partial_finetune", "frozen_cached"],
        default=None,
    )
    p_train.add_argument("--no-pretrained", action="store_true", help="Skip downloading Kinetics-400 weights.")
    p_train.add_argument("--max-samples", type=int, default=0)
    p_train.add_argument("--drive-export-dir", default=None, help="Optional Google Drive folder to mirror checkpoints.")

    # 4. Run inference & render annotated Referee HUD video
    p_pred = sub.add_parser("predict", help="Evaluate video clip(s) and render ball-tracking Referee HUD MP4.")
    p_pred.add_argument("--video", default=None, help="Path to a single basketball video clip.")
    p_pred.add_argument("--test-dir", action="store_true", help="Batch-evaluate all clips inside data/test/.")
    p_pred.add_argument("--profile", default="auto", choices=["auto", "colab-t4", "local-lite"])
    p_pred.add_argument("--device", default="auto")
    p_pred.add_argument("--checkpoint", default=None, help="Custom .pt checkpoint path.")
    p_pred.add_argument("--output", default=None, help="Custom output annotated MP4 path.")
    p_pred.add_argument("--no-render", action="store_true", help="Return JSON ruling only without rendering MP4.")
    p_pred.add_argument("--sensitivity", type=float, default=0.50, help="Whistle sensitivity in [0.25, 0.75].")

    # 5. Launch Web App
    p_ui = sub.add_parser("ui", help="Launch local/Colab interactive Web App.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true")
    p_ui.add_argument("--checkpoint", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        prof = get_hardware_profile(args.profile, device_override=args.device)
        print(json.dumps(prof.to_dict(), indent=2))
        return 0

    if args.command == "scrape":
        summary = build_unified_onball_dataset(
            l2m_max_games=args.l2m_games,
            l2m_include_archive=args.l2m_archive,
            replay_seasons=args.replay_seasons,
            replay_max_inspect=args.replay_max_inspect,
            replay_quality=args.replay_quality,
            max_download_clips=args.max_clips,
            download_videos=not args.metadata_only,
            workers=args.workers,
            output_csv=UNIFIED_METADATA_CSV,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "preprocess":
        prof = get_hardware_profile(args.profile, device_override=args.device)
        configure_runtime_environment(prof)
        if args.synthetic_demo:
            cnt = generate_synthetic_demo_tubes(
                num_samples_per_class=args.synthetic_per_class,
                tube_frames=prof.tube_frames,
                tube_size=prof.tube_size,
                output_dir=TUBES_DIR,
            )
            print(json.dumps({"synthetic_created": cnt, "tube_size": prof.tube_size}, indent=2))
            return 0
        summary = preprocess_onball_videos(
            profile=prof,
            max_clips=args.max_clips,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "train":
        prof = get_hardware_profile(args.profile, device_override=args.device)
        configure_runtime_environment(prof)
        drv = Path(args.drive_export_dir) if args.drive_export_dir else None
        result = train_ai_referee(
            profile=prof,
            checkpoint_path=DEFAULT_CHECKPOINT_PATH,
            local_lite_path=LOCAL_LITE_CHECKPOINT_PATH,
            drive_export_dir=drv,
            epochs=args.epochs,
            batch_size=args.batch_size,
            accum_steps=args.accum_steps,
            learning_rate=args.lr,
            backbone_mode=args.backbone_mode,
            pretrained=not args.no_pretrained,
            max_samples=args.max_samples,
        )
        print(
            json.dumps(
                {
                    "checkpoint_path": result["checkpoint_path"],
                    "local_lite_checkpoint_path": result["local_lite_checkpoint_path"],
                    "elapsed_sec": result["elapsed_sec"],
                    "temperature": result["temperature"],
                    "best_metrics": result["best_metrics"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        prof = get_hardware_profile(args.profile, device_override=args.device)
        configure_runtime_environment(prof)
        ckpt = Path(args.checkpoint) if args.checkpoint else None
        if args.test_dir:
            batch_out = evaluate_test_directory(
                profile=prof,
                test_dir=TEST_DIR,
                checkpoint_path=ckpt,
                foul_sensitivity=args.sensitivity,
            )
            print(json.dumps(batch_out, indent=2))
            return 0
        if not args.video:
            parser.error("Provide --video <clip.mp4> or --test-dir.")
        engine = AIRefereeEngine(profile=prof, checkpoint_path=ckpt)
        ruling = engine.evaluate_video(
            video_path=args.video,
            render_annotated=not args.no_render,
            output_video_path=args.output,
            foul_sensitivity=args.sensitivity,
        )
        print(json.dumps(ruling.to_dict(), indent=2))
        return 0

    if args.command == "ui":
        launch_web_app(
            host=args.host,
            port=args.port,
            share=True if args.share else None,
            checkpoint_path=args.checkpoint,
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
