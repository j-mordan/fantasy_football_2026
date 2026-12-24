from pathlib import Path
import nflreadpy as nfl
from nflreadpy.config import update_config
import pandas as pd

def fetch_clean_data():
    #fetching data from nflreadpy and saving to csv files
    update_config(cache_mode="filesystem", cache_dir=Path("./nfl_cache"))
    seasons = list(range(2018, 2027))

    # Core play by play and weekly team totals
    #pbp = nfl.load_pbp(seasons).to_pandas()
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
        #"pbp": pbp,
        "team_weekly": team_weekly,
        "schedules": schedules,
        "pfr_def": pfr_def,
        "pfr_pass": pfr_pass,
        "ngs_pass": ngs_pass,
        "snaps": snaps,
        "injuries": injuries,
    }

    #team_weekly.to_csv("team_weekly.csv", index=False)

    for name, df in datasets.items():
        print(f"{name:12s} -> {df.shape[0]:,} rows, {df.shape[1]} columns")

    #filtering data
    # 1. Keep Regular Season games only (fantasy football excludes playoffs) and remove week 18/week 17 for 2021 and before
    #pbp_reg = pbp[pbp["season_type"] == "REG"].copy()
    team_reg = team_weekly[
        (team_weekly["season_type"] == "REG") &
        (
            ((team_weekly["season"] >= 2021) & (team_weekly["week"] < 18)) |
            ((team_weekly["season"] < 2021) & (team_weekly["week"] < 17))
        )
    ].copy()
    sched_reg = schedules[schedules["game_type"] == "REG"].copy()

    #team_reg.to_csv("team_reg.csv", index=False)

    # 1. Sort chronologically
    df = team_reg.sort_values(["season", "team", "week"]).copy()

    # Net offensive yards
    df["total_yards"] = (
        df["passing_yards"].fillna(0)
        + df["rushing_yards"].fillna(0)
        - df["sack_yards_lost"].fillna(0).abs()
    )

    # Points scored against the opposing D/ST (offense + special teams TDs; excludes def_tds & safeties)
    df["off_st_points"] = (
        6 * (
            df["passing_tds"].fillna(0)
            + df["rushing_tds"].fillna(0)
            + df["special_teams_tds"].fillna(0)
        )
        + 3 * df["fg_made"].fillna(0)
        + 1 * df["pat_made"].fillna(0)
        + 2 * (df["passing_2pt_conversions"].fillna(0) + df["rushing_2pt_conversions"].fillna(0))
    )

    # 2. Grab every numeric column except metadata/IDs
    exclude = {"season", "week"}
    stat_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c not in exclude
    ]

    # 3. Compute strictly pre-game averages
    grouped = df.groupby(["season", "team"])[stat_cols]

    szn_avg = (
        grouped.transform(lambda s: s.shift(1).expanding().mean())
        .add_prefix("pre_")
        .add_suffix("_szn")
    )

    l3_avg = (
        grouped.transform(lambda s: s.shift(1).rolling(window=3, min_periods=1).mean())
        .add_prefix("pre_")
        .add_suffix("_l3")
    )

    df = pd.concat([df, szn_avg, l3_avg], axis=1)

    # 4. Self-merge: bring over opponent's pre-game averages + actual yards & D/ST points allowed
    pre_cols = [c for c in df.columns if c.startswith("pre_")]

    opp_pre = df[["season", "week", "team", "total_yards", "off_st_points"] + pre_cols].rename(
        columns={
            "team": "opponent_team",
            "total_yards": "yards_allowed",
            "off_st_points": "points_allowed",
            **{c: f"opp_{c}" for c in pre_cols},
        }
    )

    model_df = df.merge(opp_pre, on=["season", "week", "opponent_team"], how="left")

    #remove columns that have blank entries
    '''
    remove_cols = [
        "fg_pct", "fg_long", "fg_made_list", "fg_missed_list", "fg_blocked_list", "pat_pct"
    ]

    model_df_cleaned = model_df.drop(columns=remove_cols)
    '''

    #remove rows from games 1-3 which do not have enough relevant data to calculate averages
    model_df_cleaned = model_df[model_df["week"] > 3].copy()

    #remove columns in the result that are not relevant to fantasy points or feature columns

    feature_cols = [c for c in model_df.columns if c.startswith(("pre_", "opp_pre_"))]

    id_cols = ["season", "week", "team", "opponent_team"]

    relevant_cols = [
        "special_teams_tds", "def_sacks", "def_interceptions", "def_tds", "fumble_recovery_opp", "def_safeties", "def_punt_blocks", "def_pat_blocks", "def_fg_blocks", "points_allowed", "yards_allowed"
    ] + feature_cols + id_cols

    model_df_cleaned = model_df_cleaned[relevant_cols]

    # See which columns still have missing values
    na_cols = model_df_cleaned.isna().sum()
    print(na_cols[na_cols > 0])

    # Drop any column that still has missing values (if training in PyTorch / sklearn)
    model_df_cleaned = model_df_cleaned.dropna(axis=1)

    model_df_cleaned.head(10)

    model_df_cleaned.to_csv("model_df_cleaned.csv", index=False)

    return model_df_cleaned