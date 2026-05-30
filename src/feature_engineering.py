"""
feature_engineering.py
=======================
Advanced NFL feature engineering for the modelling pipeline.

Features computed
-----------------
- Rolling team EPA (offense / defense), last N games
- Elo ratings (game-by-game update)
- Turnover differential (rolling)
- Home-field advantage indicator
- Rest days differential
- Strength of schedule (opponent rolling Elo)
- Red zone efficiency
- Third-down conversion rates
- Momentum score (last 3-game win streak weighted)
- Season-normalised win percentage
- QB efficiency proxy (EPA/dropback from PBP)

Author: <your-name>
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import zscore

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
ELO_K: float = 20.0        # Elo K-factor
ELO_HFA: float = 48.0      # Home-field advantage in Elo points
ELO_INIT: float = 1500.0   # Starting Elo for all teams
ELO_REVERT: float = 0.75   # Season-to-season reversion to mean

ROLLING_WINDOWS = [3, 5, 8]   # game-rolling windows


# --------------------------------------------------------------------------- #
# Elo ratings
# --------------------------------------------------------------------------- #

def _elo_expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def compute_elo(game_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Compute pre-game Elo ratings for every game.

    Parameters
    ----------
    game_frame : pd.DataFrame
        Must contain: game_id, season, week, home_team, away_team, home_win.
        Sorted by (season, week, game_id).

    Returns
    -------
    pd.DataFrame
        Original frame with added columns:
        home_elo_pre, away_elo_pre, home_elo_post, away_elo_post, elo_diff
    """
    logger.info("Computing Elo ratings …")

    df = game_frame.sort_values(["season", "week", "game_id"]).copy()
    elos: Dict[str, float] = {}
    prev_season: Optional[int] = None

    home_elo_pre, away_elo_pre = [], []

    for _, row in df.iterrows():
        season = row["season"]

        # Season reversion at the start of each new season
        if season != prev_season:
            elos = {
                team: ELO_INIT + ELO_REVERT * (rating - ELO_INIT)
                for team, rating in elos.items()
            }
            prev_season = season

        ht, at = row["home_team"], row["away_team"]
        r_h = elos.get(ht, ELO_INIT)
        r_a = elos.get(at, ELO_INIT)

        home_elo_pre.append(r_h)
        away_elo_pre.append(r_a)

        # Only update if game result is known
        if pd.notna(row.get("home_win")):
            exp_h = _elo_expected(r_h + ELO_HFA, r_a)
            result_h = float(row["home_win"])
            delta = ELO_K * (result_h - exp_h)
            elos[ht] = r_h + delta
            elos[at] = r_a - delta

    df["home_elo_pre"] = home_elo_pre
    df["away_elo_pre"] = away_elo_pre
    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"] + ELO_HFA

    logger.info("Elo ratings computed.")
    return df


# --------------------------------------------------------------------------- #
# Rolling team features
# --------------------------------------------------------------------------- #

def _build_team_game_index(game_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Produce a long dataframe: one row per (game, team), labelled home/away.
    Used as the basis for rolling computations.
    """
    home = game_frame[["game_id", "season", "week",
                        "home_team", "home_win",
                        "home_epa_per_play", "home_turnovers",
                        "home_third_down_rate", "home_score",
                        "away_epa_per_play",   # this team's defense faced
                        ]].copy()
    home.columns = ["game_id", "season", "week", "team",
                    "win", "off_epa_per_play", "turnovers",
                    "third_down_rate", "score", "def_epa_allowed"]

    away = game_frame[["game_id", "season", "week",
                        "away_team",
                        "home_win",            # away_win = 1 - home_win
                        "away_epa_per_play", "away_turnovers",
                        "away_third_down_rate", "away_score",
                        "home_epa_per_play",
                        ]].copy()
    away["home_win"] = 1 - away["home_win"]
    away.columns = ["game_id", "season", "week", "team",
                    "win", "off_epa_per_play", "turnovers",
                    "third_down_rate", "score", "def_epa_allowed"]

    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["team", "season", "week", "game_id"])


def _rolling_team_stats(long: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Compute rolling mean (shifted by 1 so no data leakage) per team.
    Returns a dataframe with team × game_id as index.
    """
    cols = ["off_epa_per_play", "turnovers", "third_down_rate",
            "score", "win", "def_epa_allowed"]

    out = []
    for team, grp in long.groupby("team"):
        grp = grp.sort_values(["season", "week"]).copy()
        for col in cols:
            rolled = (
                grp[col]
                .shift(1)                    # no leakage
                .rolling(window, min_periods=1)
                .mean()
            )
            grp[f"roll{window}_{col}"] = rolled
        out.append(grp[["game_id", "team"] + [f"roll{window}_{col}" for col in cols]])

    return pd.concat(out, ignore_index=True)


def add_rolling_features(game_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling EPA, win rate, turnover, and scoring features to game_frame.

    Creates home_ and away_ prefixed columns for each rolling statistic
    at each window in ROLLING_WINDOWS.
    """
    logger.info("Adding rolling team features …")

    long = _build_team_game_index(game_frame)
    df = game_frame.copy()

    for window in ROLLING_WINDOWS:
        rolled = _rolling_team_stats(long, window)

        roll_cols = [c for c in rolled.columns if c.startswith(f"roll{window}_")]

        home_rolled = rolled.rename(columns={c: f"home_{c}" for c in roll_cols})
        away_rolled = rolled.rename(columns={c: f"away_{c}" for c in roll_cols})

        df = df.merge(
            home_rolled[["game_id", "team"] + [f"home_{c}" for c in roll_cols]].rename(
                columns={"team": "home_team"}
            ),
            on=["game_id", "home_team"], how="left",
        )
        df = df.merge(
            away_rolled[["game_id", "team"] + [f"away_{c}" for c in roll_cols]].rename(
                columns={"team": "away_team"}
            ),
            on=["game_id", "away_team"], how="left",
        )

    logger.info("Rolling features added: %d columns total.", df.shape[1])
    return df


# --------------------------------------------------------------------------- #
# Rest-days differential
# --------------------------------------------------------------------------- #

def add_rest_days(game_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Add rest_days_home, rest_days_away, rest_diff = home − away.
    Requires a 'gameday' or 'game_date' column (date type).
    """
    logger.info("Computing rest-day features …")

    df = game_frame.copy()
    date_col = next((c for c in ["gameday", "game_date", "date"] if c in df.columns), None)

    if date_col is None:
        logger.warning("No date column found — skipping rest-day features.")
        return df

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(["season", date_col])

    for role in ["home_team", "away_team"]:
        label = role.split("_")[0]           # "home" / "away"
        prev_dates = {}
        rest_vals = []
        for _, row in df.iterrows():
            team = row[role]
            gd = row[date_col]
            prev = prev_dates.get(team)
            rest = (gd - prev).days if prev is not None else 7
            rest_vals.append(rest)
            prev_dates[team] = gd
        df[f"rest_days_{label}"] = rest_vals

    df["rest_diff"] = df["rest_days_home"] - df["rest_days_away"]
    return df


# --------------------------------------------------------------------------- #
# Quarterback EPA
# --------------------------------------------------------------------------- #

def compute_qb_epa(pbp_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-quarterback EPA per dropback (season × week).

    Returns
    -------
    pd.DataFrame  columns: season, week, passer_player_name, team,
                           qb_epa_per_db, qb_dropbacks, qb_cpoe (if available)
    """
    logger.info("Computing QB EPA metrics …")

    cols_needed = ["game_id", "season", "week", "posteam",
                   "passer_player_name", "qb_dropback", "epa"]

    available = [c for c in cols_needed if c in pbp_clean.columns]
    df = pbp_clean[available].copy()
    df = df[df["qb_dropback"] == 1].dropna(subset=["passer_player_name"])

    agg = df.groupby(
        ["season", "week", "passer_player_name", "posteam"], as_index=False
    ).agg(
        qb_epa_per_db=("epa", "mean"),
        qb_dropbacks=("epa", "count"),
    )
    agg.rename(columns={"posteam": "team"}, inplace=True)

    if "cpoe" in pbp_clean.columns:
        cpoe = (
            pbp_clean[pbp_clean["qb_dropback"] == 1]
            .dropna(subset=["passer_player_name", "cpoe"])
            .groupby(["season", "week", "passer_player_name"], as_index=False)
            ["cpoe"].mean()
            .rename(columns={"cpoe": "qb_cpoe"})
        )
        agg = agg.merge(cpoe, on=["season", "week", "passer_player_name"], how="left")

    logger.info("QB EPA computed: %d rows.", len(agg))
    return agg


# --------------------------------------------------------------------------- #
# Momentum score
# --------------------------------------------------------------------------- #

def add_momentum(game_frame: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """
    Add a weighted momentum score for each team (recent wins weighted
    exponentially, most recent game = highest weight).

    momentum_home, momentum_away added to game_frame.
    """
    logger.info("Computing momentum scores (window=%d) …", window)

    weights = np.array([2 ** i for i in range(window)])
    weights = weights / weights.sum()           # normalise

    long = _build_team_game_index(game_frame)
    mom: Dict[str, float] = {}

    for team, grp in long.groupby("team"):
        grp = grp.sort_values(["season", "week"])
        recent_wins = grp["win"].fillna(0).values
        rolling_mom = []
        for i in range(len(recent_wins)):
            window_vals = recent_wins[max(0, i - window):i]
            if len(window_vals) == 0:
                rolling_mom.append(0.5)
            else:
                w = weights[-len(window_vals):]
                rolling_mom.append(float(np.dot(window_vals, w / w.sum())))
        grp = grp.copy()
        grp["momentum"] = rolling_mom
        grp["momentum"] = grp["momentum"].shift(1).fillna(0.5)
        for _, r in grp.iterrows():
            mom[(r["game_id"], team)] = r["momentum"]

    df = game_frame.copy()
    df["momentum_home"] = df.apply(
        lambda r: mom.get((r["game_id"], r["home_team"]), 0.5), axis=1
    )
    df["momentum_away"] = df.apply(
        lambda r: mom.get((r["game_id"], r["away_team"]), 0.5), axis=1
    )
    df["momentum_diff"] = df["momentum_home"] - df["momentum_away"]
    return df


# --------------------------------------------------------------------------- #
# Master feature builder
# --------------------------------------------------------------------------- #

FEATURE_COLS = [
    # Elo
    "elo_diff",
    # Rolling offense EPA (home/away, all windows)
    *[f"home_roll{w}_off_epa_per_play" for w in ROLLING_WINDOWS],
    *[f"away_roll{w}_off_epa_per_play" for w in ROLLING_WINDOWS],
    # Rolling defense EPA allowed
    *[f"home_roll{w}_def_epa_allowed" for w in ROLLING_WINDOWS],
    *[f"away_roll{w}_def_epa_allowed" for w in ROLLING_WINDOWS],
    # Rolling win rate
    *[f"home_roll{w}_win" for w in ROLLING_WINDOWS],
    *[f"away_roll{w}_win" for w in ROLLING_WINDOWS],
    # Turnover rolling
    *[f"home_roll{w}_turnovers" for w in ROLLING_WINDOWS],
    *[f"away_roll{w}_turnovers" for w in ROLLING_WINDOWS],
    # Momentum
    "momentum_diff",
    # Rest
    "rest_diff",
    # Home-field (always home=1)
    "home_field",
]

TARGET_OUTCOME = "home_win"
TARGET_SCORE_H = "home_score"
TARGET_SCORE_A = "away_score"


def build_model_features(game_frame: pd.DataFrame) -> pd.DataFrame:
    """
    End-to-end feature pipeline: runs Elo, rolling, momentum, rest.
    Returns a modelling-ready dataframe.
    """
    logger.info("Building full feature set …")

    df = compute_elo(game_frame)
    df = add_rolling_features(df)
    df = add_momentum(df)
    df = add_rest_days(df)

    df["home_field"] = 1  # always 1 in the home-team centric frame

    logger.info("Feature build complete. Shape: %s", df.shape)
    return df