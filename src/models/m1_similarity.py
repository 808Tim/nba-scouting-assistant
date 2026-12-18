"""M1: play-style archetypes and similar players (T4.1). Owner: role A.

STUB (step 0): the signatures and return formats are fixed (see team/A_players.md);
the bodies are placeholders on real data so roles B and C can work now:
- archetype = the 5 classic positions (the M1 baseline);
- similar = cosine kNN on standardised per-100 box + shot-zone frequencies;
- career_space = standardised B-Ref per-100 box/advanced columns.
Replace the bodies with the real model (PCA + KMeans/Ward, kNN in PCA space); keep the signatures.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data

IS_STUB = True

_POSITIONS = {"G": (0, "Guard"), "G-F": (1, "Wing"), "F-G": (1, "Wing"), "F": (2, "Forward"),
              "F-C": (3, "Big forward"), "C-F": (4, "Center"), "C": (4, "Center")}

STYLE_COLS = ["p100_pts", "p100_reb", "p100_ast", "p100_stl", "p100_blk", "p100_tov",
              "p100_fg3_a", "p100_fta", "p100_oreb",
              "sz_ra_freq", "sz_paint_nonra_freq", "sz_mid_freq", "sz_c3_freq", "sz_ab3_freq"]

CAREER_COLS = ["pts_per_100_poss", "trb_per_100_poss", "ast_per_100_poss", "stl_per_100_poss",
               "blk_per_100_poss", "tov_per_100_poss", "x3pa_per_100_poss", "fta_per_100_poss",
               "orb_percent", "usg_percent", "ts_percent", "x3p_ar"]


def train() -> str:
    """Fit, save via registry, return the version. STUB: nothing to fit."""
    return "stub"


def archetype(player_id: int, season: int) -> dict:
    """{"archetype_id": int, "archetype": str}."""
    pos = data.row(player_id, season)["position"]
    aid, name = _POSITIONS.get(pos, (2, "Forward"))
    return {"archetype_id": aid, "archetype": name}


@lru_cache(maxsize=None)
def _style_matrix() -> tuple[pd.DataFrame, np.ndarray]:
    ps = data.player_seasons()
    cols = [c for c in STYLE_COLS if c in ps.columns]
    keep = ps[["player_id", "season", "position", "age_feb1", "salary_pct_cap", "min"] + cols].copy()
    x = keep[cols].astype(float)
    x = x.fillna(x.median())
    z = ((x - x.mean()) / x.std(ddof=0)).to_numpy()
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    return keep.reset_index(drop=True), z


def similar(player_id: int, season: int, k: int = 10, filters: dict | None = None,
            metric: str = "cosine") -> list[dict]:
    """Top-k similar player-seasons: [{"player_id", "season", "sim"}], the player himself excluded.

    filters (any subset): {"season": int, "max_salary_share": float, "age_max": int, "position": str}.
    Filters are applied before ranking. metric: "cosine" (default) or "euclidean".
    """
    meta, z = _style_matrix()
    me = np.flatnonzero((meta["player_id"] == player_id) & (meta["season"] == season))
    if len(me) == 0:
        raise data.PlayerNotFound((player_id, season))
    q = z[me[0]]
    ok = (meta["player_id"] != player_id) & (meta["min"] >= 250)
    f = filters or {}
    if "season" in f:
        ok &= meta["season"] == f["season"]
    if "max_salary_share" in f:
        ok &= meta["salary_pct_cap"] <= f["max_salary_share"]
    if "age_max" in f:
        ok &= meta["age_feb1"] <= f["age_max"]
    if "position" in f:
        ok &= meta["position"].fillna("").str.contains(f["position"], regex=False)
    idx = np.flatnonzero(ok.to_numpy())
    if metric == "euclidean":
        sim = 1.0 / (1.0 + np.linalg.norm(z[idx] - q, axis=1))
    else:
        sim = z[idx] @ q
    top = idx[np.argsort(-sim)[:k]]
    top_sim = np.sort(sim)[::-1][:k]
    return [{"player_id": int(meta.at[i, "player_id"]), "season": int(meta.at[i, "season"]), "sim": float(s)}
            for i, s in zip(top, top_sim)]


@lru_cache(maxsize=None)
def _career_scaler() -> tuple[pd.Series, pd.Series]:
    b = data.bref_season()
    x = b.loc[b["mp"] >= 250, CAREER_COLS].astype(float)
    return x.mean(), x.std(ddof=0)


def career_space(rows: pd.DataFrame) -> np.ndarray:
    """Embedding of B-Ref season rows (columns as in data/interim/bref_season.parquet,
    or with the `br_` prefix as in player_seasons). Works for seasons from 2000-01. For P1."""
    rows = rows.rename(columns=lambda c: c[3:] if c.startswith("br_") else c)
    mean, std = _career_scaler()
    x = rows[CAREER_COLS].astype(float).fillna(mean)
    return ((x - mean) / std).to_numpy()
