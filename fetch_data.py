from pathlib import Path
import nflreadpy as nfl
from nflreadpy.config import update_config


update_config(cache_mode="filesystem", cache_dir=Path("./nfl_cache"))

seasons = list(range(2018, 2027))

# Core play by play and weekly team totals
pbp = nfl.load_pbp(seasons).to_pandas()
team_weekly = nfl.load_team_stats(seasons, summary_level="week").to_pandas()

# Game context (rest, weather, home/away, starting QBs)
schedules = nfl.load_schedules(seasons).to_pandas()

# Pass rush, pressure, and QB vulnerability metrics
pfr_def = nfl.load_pfr_advstats(seasons, stat_type="def", summary_level="week").to_pandas()
pfr_pass = nfl.load_pfr_advstats(seasons, stat_type="pass", summary_level="week").to_pandas()
ngs_pass = nfl.load_nextgen_stats(seasons, stat_type="passing").to_pandas()

# Roster continuity
snaps = nfl.load_snap_counts(seasons).to_pandas()
injuries = nfl.load_injuries(list(range(2018, 2025))).to_pandas()

datasets = {
    "pbp": pbp,
    "team_weekly": team_weekly,
    "schedules": schedules,
    "pfr_def": pfr_def,
    "pfr_pass": pfr_pass,
    "ngs_pass": ngs_pass,
    "snaps": snaps,
    "injuries": injuries,
}

team_weekly.to_csv("team_weekly.csv", index=False)

for name, df in datasets.items():
    print(f"{name:12s} -> {df.shape[0]:,} rows, {df.shape[1]} columns")