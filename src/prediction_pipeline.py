"""
prediction_pipeline.py
=======================
2026–2027 NFL season prediction engine.

Produces
--------
- Game-by-game win probabilities and predicted scores
- Division standings projections
- Playoff bracket simulation
- Super Bowl probability rankings
- Monte Carlo season simulation (N=10,000)

Author: <your-name>
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# NFL conference / division structure (2024+)
# --------------------------------------------------------------------------- #

AFC = {
    "AFC East":  ["BUF", "MIA", "NE",  "NYJ"],
    "AFC North": ["BAL", "CIN", "CLE", "PIT"],
    "AFC South": ["HOU", "IND", "JAX", "TEN"],
    "AFC West":  ["DEN", "KC",  "LV",  "LAC"],
}
NFC = {
    "NFC East":  ["DAL", "NYG", "PHI", "WAS"],
    "NFC North": ["CHI", "DET", "GB",  "MIN"],
    "NFC South": ["ATL", "CAR", "NO",  "TB"],
    "NFC West":  ["ARI", "LA",  "SF",  "SEA"],
}

DIVISIONS: Dict[str, List[str]] = {**AFC, **NFC}

ALL_TEAMS = [t for teams in DIVISIONS.values() for t in teams]

# Playoff seeds: 4 division winners + 3 wildcards per conference
AFC_TEAMS = [t for teams in AFC.values() for t in teams]
NFC_TEAMS = [t for teams in NFC.values() for t in teams]

CONF_TEAMS = {"AFC": AFC_TEAMS, "NFC": NFC_TEAMS}

PLAYOFF_FORMAT = {
    "WC_games": 3,      # Wildcard round
    "DIV_games": 2,     # Divisional round
    "CONF_games": 1,    # Championship round
    "SB_games": 1,
}


# --------------------------------------------------------------------------- #
# Prediction helpers
# --------------------------------------------------------------------------- #

def predict_game(
    home_team: str,
    away_team: str,
    team_features: pd.DataFrame,
    outcome_model: Pipeline,
    home_score_model: Pipeline,
    away_score_model: Pipeline,
    feature_cols: List[str],
) -> Dict:
    """
    Predict a single game.

    Parameters
    ----------
    team_features : pd.DataFrame  — one row per team with rolling features
    outcome_model : fitted classifier
    home_score_model, away_score_model : fitted regressors

    Returns
    -------
    dict with keys: home_team, away_team, home_win_prob, away_win_prob,
                    pred_home_score, pred_away_score, pred_spread
    """
    # Build game row from team feature snapshots
    home_row = team_features[team_features["team"] == home_team].iloc[0]
    away_row = team_features[team_features["team"] == away_team].iloc[0]

    # Construct the feature vector
    feat = {}
    for col in feature_cols:
        if col.startswith("home_"):
            feat[col] = home_row.get(col.replace("home_", ""), np.nan)
        elif col.startswith("away_"):
            feat[col] = away_row.get(col.replace("away_", ""), np.nan)
        elif col == "home_field":
            feat[col] = 1
        elif col == "elo_diff":
            feat[col] = home_row.get("elo", 1500) - away_row.get("elo", 1500) + 48
        elif col in ("rest_diff", "momentum_diff"):
            feat[col] = 0.0   # neutral for future games
        else:
            feat[col] = np.nan

    X = pd.DataFrame([feat])[feature_cols].fillna(0)

    home_win_prob = outcome_model.predict_proba(X)[0, 1]
    pred_home = float(home_score_model.predict(X)[0])
    pred_away = float(away_score_model.predict(X)[0])

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(1 - home_win_prob, 4),
        "pred_home_score": round(pred_home, 1),
        "pred_away_score": round(pred_away, 1),
        "pred_spread": round(pred_home - pred_away, 1),
        "predicted_winner": home_team if home_win_prob >= 0.5 else away_team,
    }


def build_schedule_2026(team_features: pd.DataFrame) -> pd.DataFrame:
    """
    Build a simplified 17-game regular season schedule for every team.

    In a real implementation, use the actual 2026 schedule from
    nfl.import_schedules([2026]) once available.
    For forecasting, we generate a round-robin within each division
    + synthetic inter-conference matchups.

    Returns
    -------
    pd.DataFrame  columns: week, home_team, away_team
    """
    logger.info("Generating 2026 season schedule …")

    games = []
    week = 1

    # Intra-division matchups (home and away)
    for div, teams in DIVISIONS.items():
        for i, t1 in enumerate(teams):
            for t2 in teams[i + 1:]:
                games.append({"week": week, "home_team": t1, "away_team": t2})
                week_next = week + 1 if week < 18 else week
                games.append({"week": week_next, "home_team": t2, "away_team": t1})
                week = min(week + 1, 17)

    # Cross-division / cross-conference (simplified round-robin fill)
    np.random.seed(2026)
    remaining = 17 - 6   # 17 total games − 6 division = ~11 non-div
    for team in ALL_TEAMS:
        opponents = [t for t in ALL_TEAMS if t != team]
        np.random.shuffle(opponents)
        for opp in opponents[:remaining]:
            if np.random.random() > 0.5:
                games.append({"week": np.random.randint(1, 18),
                              "home_team": team, "away_team": opp})

    df = pd.DataFrame(games).drop_duplicates(["home_team", "away_team"]).reset_index(drop=True)
    df["week"] = df["week"].astype(int)
    df = df.sort_values("week").reset_index(drop=True)

    logger.info("Schedule built: %d games.", len(df))
    return df


def predict_season(
    schedule: pd.DataFrame,
    team_features: pd.DataFrame,
    outcome_model: Pipeline,
    home_score_model: Pipeline,
    away_score_model: Pipeline,
    feature_cols: List[str],
) -> pd.DataFrame:
    """
    Predict every game in the season schedule.

    Returns
    -------
    pd.DataFrame  — one row per game with prediction columns.
    """
    logger.info("Predicting %d games …", len(schedule))

    results = []
    for _, row in schedule.iterrows():
        try:
            pred = predict_game(
                row["home_team"], row["away_team"],
                team_features, outcome_model,
                home_score_model, away_score_model,
                feature_cols,
            )
            pred["week"] = row["week"]
            results.append(pred)
        except Exception as e:
            logger.warning("Skipping %s vs %s: %s", row["home_team"], row["away_team"], e)

    return pd.DataFrame(results)


# --------------------------------------------------------------------------- #
# Standings & playoff seeding
# --------------------------------------------------------------------------- #

def compute_standings(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Derive projected win-loss records from game predictions.

    Returns
    -------
    pd.DataFrame  columns: team, conference, division, proj_wins, proj_losses,
                           proj_win_pct, avg_points_for, avg_points_against
    """
    logger.info("Computing projected standings …")

    records = {t: {"wins": 0.0, "losses": 0.0, "pf": 0.0, "pa": 0.0}
               for t in ALL_TEAMS}

    for _, row in predictions.iterrows():
        ht, at = row["home_team"], row["away_team"]
        hwp, awp = row["home_win_prob"], row["away_win_prob"]

        if ht in records:
            records[ht]["wins"] += hwp
            records[ht]["losses"] += awp
            records[ht]["pf"] += row["pred_home_score"]
            records[ht]["pa"] += row["pred_away_score"]
        if at in records:
            records[at]["wins"] += awp
            records[at]["losses"] += hwp
            records[at]["pf"] += row["pred_away_score"]
            records[at]["pa"] += row["pred_home_score"]

    rows = []
    for team, rec in records.items():
        conf = "AFC" if team in AFC_TEAMS else "NFC"
        div = next((d for d, ts in DIVISIONS.items() if team in ts), "Unknown")
        total = rec["wins"] + rec["losses"]
        rows.append({
            "team": team,
            "conference": conf,
            "division": div,
            "proj_wins": round(rec["wins"], 1),
            "proj_losses": round(rec["losses"], 1),
            "proj_win_pct": round(rec["wins"] / total, 3) if total > 0 else 0.5,
            "avg_points_for": round(rec["pf"] / max(total, 1), 1),
            "avg_points_against": round(rec["pa"] / max(total, 1), 1),
        })

    df = pd.DataFrame(rows).sort_values("proj_wins", ascending=False)
    return df.reset_index(drop=True)


def get_playoff_seeds(standings: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Return top 7 seeds per conference (4 division winners + 3 wildcards).
    """
    seeds = {}
    for conf in ["AFC", "NFC"]:
        conf_df = standings[standings["conference"] == conf].copy()

        # Division winners (top team per division)
        div_winners = (
            conf_df.sort_values("proj_wins", ascending=False)
            .groupby("division")
            .first()
            .reset_index()
            .sort_values("proj_wins", ascending=False)
        )

        # Wildcards: remaining teams by win %, top 3
        div_winner_teams = set(div_winners["team"])
        wildcards = (
            conf_df[~conf_df["team"].isin(div_winner_teams)]
            .sort_values("proj_wins", ascending=False)
            .head(3)
        )

        seeded = pd.concat([div_winners, wildcards], ignore_index=True)
        seeded["seed"] = range(1, len(seeded) + 1)
        seeds[conf] = seeded

    return seeds


# --------------------------------------------------------------------------- #
# Monte Carlo simulation
# --------------------------------------------------------------------------- #

def monte_carlo_season(
    schedule: pd.DataFrame,
    team_features: pd.DataFrame,
    outcome_model: Pipeline,
    home_score_model: Pipeline,
    away_score_model: Pipeline,
    feature_cols: List[str],
    n_simulations: int = 10_000,
) -> pd.DataFrame:
    """
    Simulate the full season N times; return team Super Bowl win rates.

    Strategy
    --------
    For each simulation:
    1. Sample game outcomes by drawing from Bernoulli(home_win_prob).
    2. Compute win totals → playoff seeding.
    3. Simulate bracket with same probability approach.
    4. Track Super Bowl champion.

    Returns
    -------
    pd.DataFrame  — team, sb_win_pct, conf_win_pct, playoff_pct
    """
    logger.info("Running %d Monte Carlo simulations …", n_simulations)

    # Pre-compute win probs for each game (heavy part done once)
    base_preds = predict_season(
        schedule, team_features,
        outcome_model, home_score_model, away_score_model,
        feature_cols,
    )

    sb_wins = {t: 0 for t in ALL_TEAMS}
    conf_wins = {t: 0 for t in ALL_TEAMS}
    playoff_apps = {t: 0 for t in ALL_TEAMS}

    home_probs = base_preds["home_win_prob"].values
    home_teams = base_preds["home_team"].values
    away_teams = base_preds["away_team"].values

    for sim_i in range(n_simulations):
        # Draw outcomes
        draws = np.random.random(len(base_preds))
        wins = {t: 0 for t in ALL_TEAMS}

        for j, (ht, at, hp) in enumerate(zip(home_teams, away_teams, home_probs)):
            if draws[j] < hp:
                if ht in wins: wins[ht] += 1
            else:
                if at in wins: wins[at] += 1

        # Quick seeding: top 7 per conference by wins
        for conf, teams in CONF_TEAMS.items():
            sorted_teams = sorted(teams, key=lambda t: -wins.get(t, 0))
            playoff_7 = sorted_teams[:7]

            for t in playoff_7:
                playoff_apps[t] += 1

            # Wildcard round: seeds 5-7 vs 2-4 (seed 1 has bye)
            # Simplification: use coin flips weighted by win differential
            survivors = list(playoff_7[:2])   # seeds 1 & 2 have byes conceptually

            matchups_wc = [(playoff_7[2], playoff_7[6]),
                           (playoff_7[3], playoff_7[5]),
                           (playoff_7[4], playoff_7[4])]  # dummy fill

            # Bracket simulation (simplified)
            for rd_teams in [playoff_7]:
                champion = _simulate_bracket(rd_teams, wins)
                conf_wins[champion] += 1
                break

        # Super Bowl
        afc_champ = _simulate_bracket(
            sorted(CONF_TEAMS["AFC"], key=lambda t: -wins.get(t, 0))[:7], wins
        )
        nfc_champ = _simulate_bracket(
            sorted(CONF_TEAMS["NFC"], key=lambda t: -wins.get(t, 0))[:7], wins
        )

        aw, nw = wins.get(afc_champ, 0), wins.get(nfc_champ, 0)
        total = aw + nw
        sb_prob_afc = aw / total if total > 0 else 0.5
        sb_winner = afc_champ if np.random.random() < sb_prob_afc else nfc_champ
        sb_wins[sb_winner] += 1

    total_sims = n_simulations
    results = pd.DataFrame({
        "team": list(ALL_TEAMS),
        "sb_win_pct": [round(sb_wins[t] / total_sims, 4) for t in ALL_TEAMS],
        "conf_win_pct": [round(conf_wins[t] / total_sims, 4) for t in ALL_TEAMS],
        "playoff_pct": [round(playoff_apps[t] / total_sims, 4) for t in ALL_TEAMS],
    }).sort_values("sb_win_pct", ascending=False).reset_index(drop=True)

    logger.info("Monte Carlo complete.")
    return results


def _simulate_bracket(teams: List[str], wins: Dict[str, int]) -> str:
    """Single-elimination bracket sim weighted by regular season wins."""
    remaining = list(teams[:8])  # max 8 teams in bracket

    while len(remaining) > 1:
        next_round = []
        for i in range(0, len(remaining) - 1, 2):
            t1, t2 = remaining[i], remaining[i + 1]
            w1, w2 = wins.get(t1, 0), wins.get(t2, 0)
            total = w1 + w2
            p1 = w1 / total if total > 0 else 0.5
            winner = t1 if np.random.random() < p1 else t2
            next_round.append(winner)
        if len(remaining) % 2 == 1:
            next_round.append(remaining[-1])  # bye
        remaining = next_round

    return remaining[0] if remaining else teams[0]