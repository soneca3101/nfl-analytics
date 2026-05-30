"""
preprocessing.py
================
Data cleaning and preprocessing for the NFL analytics pipeline.

Responsibilities:
- Filter and validate raw PBP data.
- Clean schedules into a game-level modelling frame.
- Standardise team abbreviations across nflverse datasets.
- Compute game-level aggregates (team EPA, turnovers, etc.).
- Persist processed files to data/processed/.

Author: <your-name>
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Team abbreviation normalisation map
# (nflverse uses several variants across datasets)
# --------------------------------------------------------------------------- #
ABBREV_MAP: Dict[str, str] = {
    "STL": "LA",   "SD": "LAC",  "OAK": "LV",
    "ARZ": "ARI",  "BLT": "BAL", "CLV": "CLE",
    "HST": "HOU",
}


def normalise_team(series: pd.Series) -> pd.Series:
    """Replace legacy team abbreviations with current canonical values."""
    return series.replace(ABBREV_MAP)


# --------------------------------------------------------------------------- #
# PBP cleaning
# --------------------------------------------------------------------------- #

PLAY_TYPE_KEEP = ["pass", "run", "punt", "field_goal", "kickoff", "no_play"]

REQUIRED_PBP_COLS = [
    "game_id", "season", "week", "posteam", "defteam",
    "play_type", "yards_gained", "epa", "wpa",
    "pass_attempt", "rush_attempt", "sack", "interception",
    "fumble_lost", "touchdown", "field_goal_result",
    "yardline_100", "down", "ydstogo",
    "home_team", "away_team", "home_score", "away_score",
    "game_seconds_remaining", "score_differential",
    "qb_dropback", "air_yards", "yards_after_catch",
    "complete_pass", "incomplete_pass",
    "first_down_rush", "first_down_pass",
    "third_down_converted", "third_down_failed",
    "red_zone_play",  # derived below if missing
]


def clean_pbp(pbp_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw play-by-play data.

    Steps
    -----
    1. Keep only scrimmage + special teams plays.
    2. Drop rows where posteam is null (e.g. kickoff penalty replays).
    3. Normalise team abbreviations.
    4. Derive red_zone_play if not present.
    5. Cast key numeric columns.
    6. Drop duplicated play IDs.

    Returns
    -------
    pd.DataFrame  — cleaned PBP subset.
    """
    logger.info("Cleaning PBP data (%d rows) …", len(pbp_raw))

    df = pbp_raw.copy()

    # 1. Keep meaningful play types
    df = df[df["play_type"].isin(PLAY_TYPE_KEEP)].copy()

    # 2. Drop rows with no possession team
    df = df.dropna(subset=["posteam", "defteam"])

    # 3. Normalise team abbrevs
    for col in ["posteam", "defteam", "home_team", "away_team"]:
        if col in df.columns:
            df[col] = normalise_team(df[col])

    # 4. Derive red_zone_play
    if "red_zone_play" not in df.columns:
        df["red_zone_play"] = (df["yardline_100"] <= 20).astype(int)
    else:
        df["red_zone_play"] = df["red_zone_play"].fillna(0).astype(int)

    # 5. Numeric casts
    numeric_cols = [
        "epa", "wpa", "yards_gained", "air_yards",
        "yards_after_catch", "score_differential",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6. Drop duplicated play_id rows
    if "play_id" in df.columns:
        df = df.drop_duplicates(subset=["play_id", "game_id"])

    # 7. Keep only columns that exist in this dataset
    cols_to_keep = [c for c in REQUIRED_PBP_COLS if c in df.columns]
    df = df[cols_to_keep]

    logger.info("PBP cleaned: %d rows retained.", len(df))
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Schedule / game-level frame
# --------------------------------------------------------------------------- #

def clean_schedules(schedules_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich the game-level schedules dataframe.

    Adds
    ----
    - home_win (binary target)
    - total_points
    - point_differential (home − away)
    - result_label ('home_win' | 'away_win' | 'tie')
    - Normalised team abbreviations

    Returns
    -------
    pd.DataFrame  — one row per completed regular-season game.
    """
    logger.info("Cleaning schedules (%d rows) …", len(schedules_raw))

    df = schedules_raw.copy()

    # Normalise team columns
    for col in ["home_team", "away_team"]:
        if col in df.columns:
            df[col] = normalise_team(df[col])

    # Keep only regular season + playoffs with known results
    df = df.dropna(subset=["home_score", "away_score"]).copy()

    # Derived columns
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["total_points"] = df["home_score"] + df["away_score"]
    df["point_differential"] = df["home_score"] - df["away_score"]
    df["home_win"] = (df["point_differential"] > 0).astype(int)
    df["result_label"] = np.select(
        [df["point_differential"] > 0, df["point_differential"] < 0],
        ["home_win", "away_win"],
        default="tie",
    )

    # Playoff flag
    if "game_type" in df.columns:
        df["is_playoff"] = df["game_type"].isin(["WC", "DIV", "CON", "SB"]).astype(int)
    else:
        df["is_playoff"] = 0

    logger.info("Schedules cleaned: %d games retained.", len(df))
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Game-level EPA aggregation from PBP
# --------------------------------------------------------------------------- #

def build_game_team_epa(pbp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate play-level EPA to game × team level.

    Returns a long dataframe with columns:
        game_id, season, week, team, role (offense/defense),
        epa_total, epa_per_play, n_plays,
        turnovers, touchdowns,
        third_down_rate, red_zone_td_rate
    """
    logger.info("Building game-team EPA aggregates …")

    df = pbp_clean[pbp_clean["play_type"].isin(["pass", "run"])].copy()

    def _agg(grp):
        return pd.Series({
            "epa_total": grp["epa"].sum(),
            "epa_per_play": grp["epa"].mean(),
            "n_plays": len(grp),
            "turnovers": (grp.get("interception", 0) + grp.get("fumble_lost", 0)).sum(),
            "touchdowns": grp.get("touchdown", pd.Series(0)).sum(),
            "third_down_conv": grp.get("third_down_converted", pd.Series(0)).sum(),
            "third_down_att": (
                grp.get("third_down_converted", pd.Series(0)) +
                grp.get("third_down_failed", pd.Series(0))
            ).sum(),
            "red_zone_plays": grp.get("red_zone_play", pd.Series(0)).sum(),
        })

    agg = df.groupby(["game_id", "season", "week", "posteam"]).apply(_agg).reset_index()
    agg.rename(columns={"posteam": "team"}, inplace=True)
    agg["third_down_rate"] = np.where(
        agg["third_down_att"] > 0,
        agg["third_down_conv"] / agg["third_down_att"],
        np.nan,
    )

    logger.info("EPA aggregation complete: %d rows.", len(agg))
    return agg


# --------------------------------------------------------------------------- #
# Master processed game frame
# --------------------------------------------------------------------------- #

def build_game_frame(
    schedules_clean: pd.DataFrame,
    game_epa: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join schedules with home/away EPA into a single wide game-level
    modelling frame (one row per game).

    This is the primary input for feature engineering and ML.
    """
    logger.info("Building master game frame …")

    # Pivot EPA to home/away
    home_epa = game_epa.rename(columns=lambda c: f"home_{c}" if c != "game_id" else c)
    away_epa = game_epa.rename(columns=lambda c: f"away_{c}" if c != "game_id" else c)

    # Join home-side EPA
    sched = schedules_clean.copy()
    sched = sched.merge(
        home_epa[["game_id", "home_team", "home_epa_total", "home_epa_per_play",
                  "home_turnovers", "home_touchdowns", "home_third_down_rate"]],
        on=["game_id", "home_team"],
        how="left",
    )
    # Join away-side EPA
    sched = sched.merge(
        away_epa[["game_id", "away_team", "away_epa_total", "away_epa_per_play",
                  "away_turnovers", "away_touchdowns", "away_third_down_rate"]],
        on=["game_id", "away_team"],
        how="left",
    )

    sched["turnover_diff"] = sched["away_turnovers"] - sched["home_turnovers"]
    sched["epa_diff"] = sched["home_epa_total"] - sched["away_epa_total"]

    path = PROCESSED_DIR / "game_frame.parquet"
    sched.to_parquet(path, index=False)
    logger.info("Game frame saved → %s (%d rows).", path, len(sched))
    return sched


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Persist any processed dataframe to data/processed/ as Parquet."""
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    logger.info("Saved processed '%s' → %s", name, path)
    return path