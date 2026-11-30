"""Scrapers and strict on-ball foul filtering for NBA Replay Archive and L2M Reports."""

from ai_ref.scrapers.l2m_scraper import scrape_l2m_onball_metadata
from ai_ref.scrapers.onball_filter import (
    OnBallClassification,
    classify_l2m_onball_play,
    classify_replay_onball_play,
)
from ai_ref.scrapers.replay_scraper import scrape_replay_onball_metadata
from ai_ref.scrapers.unified_builder import (
    build_unified_onball_dataset,
    download_dataset_videos,
    load_metadata_csv,
)

__all__ = [
    "OnBallClassification",
    "classify_l2m_onball_play",
    "classify_replay_onball_play",
    "scrape_l2m_onball_metadata",
    "scrape_replay_onball_metadata",
    "build_unified_onball_dataset",
    "download_dataset_videos",
    "load_metadata_csv",
]
