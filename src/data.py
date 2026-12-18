"""Cached read-only loaders for the processed tables (shared by all roles).

Every loader returns the same DataFrame object on repeated calls: do not modify it in place,
take a `.copy()` first.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.config import INTERIM, LIVE_SEASON, PROCESSED

REPLACEMENT_BPM = -2.0  # invariant 7: BPM of a player out of the league


class PlayerNotFound(KeyError):
    """Raised by every interface function when (player_id, season) has no data."""


@lru_cache(maxsize=None)
def player_seasons() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "player_seasons.parquet")


@lru_cache(maxsize=None)
def players() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "players.parquet")


@lru_cache(maxsize=None)
def contracts() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "contracts.parquet")


@lru_cache(maxsize=None)
def draft_combine() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "draft_combine.parquet")


@lru_cache(maxsize=None)
def bref_season() -> pd.DataFrame:
    """Basketball-Reference season totals 2000-01 onwards, keyed by bref_id (for P1 analogs)."""
    return pd.read_parquet(INTERIM / "bref_season.parquet")


@lru_cache(maxsize=None)
def bref_players() -> pd.DataFrame:
    """B-Ref player bio and draft info for all players ever, keyed by bref_id."""
    return pd.read_parquet(INTERIM / "bref_players.parquet")


@lru_cache(maxsize=None)
def bref_to_player_id() -> pd.DataFrame:
    return pd.read_parquet(INTERIM / "bref_to_player_id.parquet")


@lru_cache(maxsize=None)
def _cap_map() -> dict[int, float]:
    cap = pd.read_parquet(PROCESSED / "salary_cap.parquet")
    return dict(zip(cap["season"].astype(int), cap["cap"].astype(float)))


def cap(season: int) -> float:
    """Salary cap of a season in dollars."""
    return _cap_map()[int(season)]


def cap_now() -> float:
    """Cap of the live season: fair salaries in $ are quoted at this cap."""
    return cap(LIVE_SEASON)


def row(player_id: int, season: int) -> pd.Series:
    """The player_seasons row of (player_id, season), or PlayerNotFound."""
    ps = player_seasons()
    hit = ps[(ps["player_id"] == player_id) & (ps["season"] == season)]
    if hit.empty:
        raise PlayerNotFound((player_id, season))
    return hit.iloc[0]
