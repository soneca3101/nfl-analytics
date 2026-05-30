"""
data_loader.py
==============
NFL data ingestion layer using nfl_data_py.

Responsibilities:
- Download play-by-play, schedules, team stats, player stats,
  weekly stats, rosters, and advanced metrics from nflverse.
- Cache raw data locally as Parquet for fast re-loads.
- Expose a clean, typed interface to the rest of the pipeline.

Author: <your-name>
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

import nfl_data_py as nfl
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Seasons to pull by default (adjust as needed)
DEFAULT_SEASONS: List[int] = list(range(2016, 2025))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _cache_path(name: str) -> Path:
    """Return a standardised Parquet cache path."""
    return RAW_DIR / f"{name}.parquet"


def _load_or_fetch(name: str, fetch_fn, force_refresh: bool = False) -> pd.DataFrame:
    """
    Load DataFrame from local Parquet cache; if absent (or forced),
    call *fetch_fn*, persist to disk, and return the result.
    """
    path = _cache_path(name)
    if path.exists() and not force_refresh:
        logger.info("Loading '%s' from cache: %s", name, path)
        return pd.read_parquet(path)

    logger.info("Fetching '%s' from nflverse …", name)
    df = fetch_fn()
    df.to_parquet(path, index=False)
    logger.info("Saved '%s' → %s (%d rows)", name, path, len(df))
    return df


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def load_pbp(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load play-by-play data for the given seasons.

    Parameters
    ----------
    seasons : list[int]
        NFL seasons (year of Super Bowl).
    force_refresh : bool
        Ignore cache and re-download.

    Returns
    -------
    pd.DataFrame
        Raw PBP dataframe (~400+ columns).
    """
    key = f"pbp_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_pbp_data(seasons, downcast=True),
        force_refresh=force_refresh,
    )


def load_schedules(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load game schedule / results for given seasons."""
    key = f"schedules_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_schedules(seasons),
        force_refresh=force_refresh,
    )


def load_weekly_stats(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load weekly player stats (offense) for given seasons."""
    key = f"weekly_stats_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_weekly_data(seasons),
        force_refresh=force_refresh,
    )


def load_seasonal_stats(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load seasonal cumulative player stats."""
    key = f"seasonal_stats_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_seasonal_data(seasons),
        force_refresh=force_refresh,
    )


def load_rosters(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load weekly roster data (positions, draft info, etc.)."""
    key = f"rosters_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_weekly_rosters(seasons),
        force_refresh=force_refresh,
    )


def load_team_descriptions(force_refresh: bool = False) -> pd.DataFrame:
    """Load static team metadata (abbreviations, names, colours)."""
    return _load_or_fetch(
        "team_descriptions",
        lambda: nfl.import_team_desc(),
        force_refresh=force_refresh,
    )


def load_ngs_passing(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load Next Gen Stats — passing (air yards, aggressiveness, etc.)."""
    key = f"ngs_passing_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_ngs_data("passing", seasons),
        force_refresh=force_refresh,
    )


def load_ngs_rushing(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load Next Gen Stats — rushing."""
    key = f"ngs_rushing_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_ngs_data("rushing", seasons),
        force_refresh=force_refresh,
    )


def load_ngs_receiving(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load Next Gen Stats — receiving (separation, yards after catch)."""
    key = f"ngs_receiving_{'_'.join(map(str, seasons))}"
    return _load_or_fetch(
        key,
        lambda: nfl.import_ngs_data("receiving", seasons),
        force_refresh=force_refresh,
    )


def load_all(
    seasons: List[int] = DEFAULT_SEASONS,
    force_refresh: bool = False,
) -> dict:
    """
    Convenience loader: returns a dict with all primary datasets.

    Usage
    -----
    >>> data = load_all(seasons=[2021, 2022, 2023])
    >>> pbp = data["pbp"]
    >>> schedules = data["schedules"]
    """
    logger.info("Loading all NFL datasets for seasons %s …", seasons)
    return {
        "pbp": load_pbp(seasons, force_refresh),
        "schedules": load_schedules(seasons, force_refresh),
        "weekly_stats": load_weekly_stats(seasons, force_refresh),
        "seasonal_stats": load_seasonal_stats(seasons, force_refresh),
        "rosters": load_rosters(seasons, force_refresh),
        "team_desc": load_team_descriptions(force_refresh),
        "ngs_passing": load_ngs_passing(seasons, force_refresh),
        "ngs_rushing": load_ngs_rushing(seasons, force_refresh),
        "ngs_receiving": load_ngs_receiving(seasons, force_refresh),
    }


if __name__ == "__main__":
    # Quick smoke-test
    schedules = load_schedules(seasons=[2023, 2024])
    print(schedules.shape)
    print(schedules.head(3))