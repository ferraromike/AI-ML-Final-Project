# Unified On-Ball Data Pipeline (`Pre-Seeded Manifest` + `Replay Archive` + `L2M Reports`)

## 1. Instant Startup + Two Official NBA Ground-Truth Sources

`reworked-AI-Ref` combines an **out-of-the-box pre-seeded manifest** (`data/metadata/onball_plays.csv`, `8,710` verified on-ball plays through Dec 2026) with live scrapers for two complementary NBA officiating portals and an isolated held-out benchmark (`data/metadata/test_onball.csv`):

| Source | Module | Endpoints / Files | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Pre-Seeded On-Ball Manifest** | `ai_ref/scrapers/unified_builder.py` | `data/metadata/onball_plays.csv` (`6,195` Replay CDN URLs + `2,517` L2M CDN URLs -> `8,710` deduplicated plays; `1,468` `2026-27` plays) | Eliminates multi-minute WordPress HTML scraping on Google Colab; interleaves newest `2026-27` Replay & L2M plays across all 3 classes in `< 0.1s` with strict `data/test/` + `test_onball.csv` exclusion. |
| **NBA Official Replay Archive** | `ai_ref/scrapers/replay_scraper.py` | `official.nba.com/wp-json/api/v1/query_replay_feed` + Bulk WordPress RSS `/archive/feed/` + Replay CDN (`1280x720` w/ SD fallback) | Multi-angle HD Coach's Challenge clips with definitive Replay Center rulings (`STANDS`, `OVERTURNED TO NO FOUL`, `OVERTURNED TO OFFENSIVE FOUL`). Primary source of verified **Offensive Fouls** and multi-view VARS bags. |
| **NBA Last Two Minute (L2M) Reports** | `ai_ref/scrapers/l2m_scraper.py` | `official.nba.com/l2m/json/{game_id}.json` (UTF-8 BOM-safe) + HTML fallback + Referee Clips CDN | Play-by-play late-game officiating audits grading every contested drive/shot as `CC`, `INC`, `CNC`, or `IC`. Rich source of **Correct Non-Calls (`CNC`)** and **Uncalled Fouls (`INC`)**. |

---

## 2. Strict Two-Gate On-Ball Filtering (`ai_ref/scrapers/onball_filter.py`)

Every play (both pre-seeded and newly scraped) passes through `classify_l2m_onball_play` or `classify_replay_onball_play`:

1. **Non-Foul Rejection**: Drops Goaltending/Basket Interference, Traveling, 3-Seconds, Delay of Game, Technicals, Flagrants, and Out-of-Bounds challenges that do not assess an on-ball foul.
2. **Off-Ball & Loose-Ball Rejection**: Regex rules inspect `call_type` and verbatim `comment` / `ruling_text` to reject:
   - `loose ball` / `during the rebound` / `boxing out` / `over-the-back`
   - `away from play` / `off-ball` / `off the ball` / `cutter`
   - `illegal screen` / `moving screen` / `sets a screen` (so off-ball offensive screens never pollute on-ball `offensive_foul` charges!)
3. **3-Class Ground-Truth Mapping**:
   - **`0` (`no_foul`)**: L2M `CNC` + `IC`; Replay `Overturned to No Foul` / `Marginal Contact` / `Legal Guarding` / `Clean Block`.
   - **`1` (`defensive_foul`)**: L2M `CC` + `INC` on Shooting or on-ball Defensive Personal fouls; Replay `Defensive/Shooting Foul Stands` or `Overturned to Defensive/Shooting Foul`.
   - **`2` (`offensive_foul`)**: L2M `CC` + `INC` on on-ball Offensive / Charge / Player-Control fouls; Replay `Offensive Foul Stands` or `Overturned to Offensive/Charging Foul`.

---

## 3. Unified CSV Schema & Multi-View Play Grouping

Both scrapers normalize into an identical 18-column schema (`UNIFIED_METADATA_COLUMNS`) in `data/metadata/onball_plays.csv`.
- **Round-Robin Balanced Downloads**: When `--max-clips` is set, `download_dataset_videos()` interleaves classes `0`, `1`, and `2` round-robin so training subsets remain balanced.
- **VARS Multi-Angle Play Bagging**: Stage 2 extracts up to 2 distinct camera angles per Replay clip (`rep_<id>_ang0.pt`, `rep_<id>_ang1.pt`), and Stage 3 (`OnBallPlayBagDataset` + `stratified_train_val_split`) groups angles by `base_play_id` so multiple angles of the same NBA play are pooled together by `ViewAttentionAggregator` and **never straddle train and validation**.
