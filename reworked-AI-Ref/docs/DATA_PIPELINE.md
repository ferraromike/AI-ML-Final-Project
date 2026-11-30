# Unified On-Ball Data Pipeline (`Replay Archive` + `L2M Reports`)

## 1. Two Complementary Official NBA Ground-Truth Sources

`reworked-AI-Ref` builds its dataset **completely from scratch** using two official NBA officiating portals:

| Source | Module | Endpoints Queried | Why It Matters |
| :--- | :--- | :--- | :--- |
| **NBA Official Replay Archive** | `ai_ref/scrapers/replay_scraper.py` | `official.nba.com/wp-json/api/v1/query_replay_feed` + Bulk WordPress RSS `/archive/feed/?s=Challenge+of+Called+Foul` + Replay CDN | Multi-angle HD (`1280x720`) Coach's Challenge clips with definitive Replay Center verdicts (`STANDS`, `OVERTURNED TO NO FOUL`, `OVERTURNED TO OFFENSIVE FOUL`). Rich source of verified **Offensive Fouls** and overturned phantom calls. |
| **NBA Last Two Minute (L2M) Reports** | `ai_ref/scrapers/l2m_scraper.py` | `official.nba.com/l2m/json/{game_id}.json` (UTF-8 BOM-safe) + HTML fallback + Referee Clips CDN | Play-by-play late-game officiating audits grading every contested drive/shot as `CC`, `INC`, `CNC`, or `IC`. Rich source of **Correct Non-Calls (`CNC`)** and **Uncalled Fouls (`INC`)**. |

---

## 2. Strict On-Ball Filtering (`ai_ref/scrapers/onball_filter.py`)

Every candidate entry from both sources passes through `classify_l2m_onball_play` or `classify_replay_onball_play` before any video is downloaded:

1. **Non-Foul Rejection**: Drops Goaltending/Basket Interference, Traveling, 3-Seconds, Delay of Game, Technicals, Flagrants, and Out-of-Bounds challenges that do not assess an on-ball foul.
2. **Off-Ball & Loose-Ball Rejection**: Regex rules inspect `call_type` and verbatim `comment` / `ruling_text` to reject:
   - `loose ball` / `during the rebound` / `boxing out` / `over-the-back`
   - `away from play` / `off-ball` / `off the ball`
   - `illegal screen` / `moving screen` / `sets the screen` (crucial so off-ball offensive screens never pollute on-ball `offensive_foul` charges!)
3. **3-Class Ground-Truth Mapping**:
   - **`0` (`no_foul`)**: L2M `CNC` + `IC`; Replay `Overturned to No Foul` / `Marginal Contact` / `Legal Guarding` / `Clean Block`.
   - **`1` (`defensive_foul`)**: L2M `CC` + `INC` on Shooting or on-ball Defensive Personal fouls; Replay `Defensive/Shooting Foul Stands` or `Overturned to Defensive/Shooting Foul`.
   - **`2` (`offensive_foul`)**: L2M `CC` + `INC` on on-ball Offensive / Charge / Player-Control fouls; Replay `Offensive Foul Stands` or `Overturned to Offensive/Charging Foul`.

---

## 3. Unified CSV Schema (`data/metadata/onball_plays.csv`)

Both scrapers normalize into an identical 18-column schema (`UNIFIED_METADATA_COLUMNS`):

- `play_id`: Unique source-prefixed identifier (`rep_<game_id>_<ops_id>` or `l2m_<game_id>_<event>_<idx>`)
- `source`: `"replay_archive"` or `"l2m"`
- `game_id`, `season`, `game_date`, `period`, `clock`
- `player_committing`, `player_disadvantaged`
- `raw_call_type`, `review_decision`, `onball_reason`
- `class_id` (`0`, `1`, `2`), `class_name` (`no_foul`, `defensive_foul`, `offensive_foul`)
- `mp4_url`, `video_path`, `source_url`, `description`

When `--max-clips` is specified, `download_dataset_videos()` interleaves downloads round-robin across classes `0`, `1`, and `2` so small development subsets remain class-balanced.
