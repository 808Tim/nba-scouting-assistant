"""M4: value index (T4.5). Owner: role B.

VI = (y_hat_t2 + 2.0) * min_pct / s_hat; age > 25: current BPM replaces the forecast;
rescaled so the league median of the season = 1.0 (methodology formula 4). The live
season's M3 salary-share predictions use the last completed season's rows, treating
live players as next off-season inputs so partial-season totals do not depress shares.
Completed seasons use a 250-minute floor. The live floor is max(100, 250 * max league
games played / 82). The league median = 1.0 holds for eligible players (at or above
the floor); lower-minute players remain in the table with finite VI values. When the
eligible cohort's raw VI median is non-positive, the season is degenerate and M4 returns
VI=1 for every included player so the eligible-player median invariant still holds.

M4 combines the M2 projection with M3's estimated salary share. Missing model inputs are
handled at replacement level / zero playing time so eligible rows always receive a finite VI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON
from src.models import m2_potential, m3_salary

IS_STUB = False
MIN_MINUTES = 250
LIVE_MIN_MINUTES = 100
SCHEDULE_GAMES = 82
AGE_FORECAST_MAX = 25


def _minutes_floor(season: int, ps: pd.DataFrame) -> float:
    """Use 250 minutes completed, prorated to games played in the live season."""
    if int(season) != LIVE_SEASON:
        return float(MIN_MINUTES)
    live = ps[ps["season"] == season]
    games = pd.to_numeric(live.get("gp", pd.Series(dtype=float)), errors="coerce").max()
    fraction_played = float(np.clip(games / SCHEDULE_GAMES, 0.0, 1.0)) if pd.notna(games) else 0.0
    return max(float(LIVE_MIN_MINUTES), MIN_MINUTES * fraction_played)


def value_table(season: int) -> pd.DataFrame:
    """Return a finite, median-normalized VI for eligible players in a season."""
    ps = data.player_seasons()
    floor = _minutes_floor(season, ps)
    rows = ps[(ps["season"] == season) & (ps["min"] >= floor)].copy()
    if int(season) == LIVE_SEASON:  # live season: minutes so far, keep everyone who played
        rows = ps[(ps["season"] == season) & (ps["min"] > 0)].copy()
    if rows.empty:
        return pd.DataFrame({"player_id": pd.Series(dtype="int64"), "vi": pd.Series(dtype="float64")})

    m2 = m2_potential.predict_frame(rows)
    live_season = int(season) == LIVE_SEASON
    if live_season:
        completed_rows = ps[ps["season"] == season - 1]
        if not completed_rows.empty:
            completed_m3 = m3_salary.predict_frame(completed_rows)
            share_by_player = dict(zip(completed_m3["player_id"], completed_m3["share_hat"]))
            share = rows["player_id"].map(share_by_player).to_numpy(float)
            completed_shares = pd.to_numeric(completed_m3["share_hat"], errors="coerce").to_numpy(float)
            fallback_share = (float(np.nanmedian(completed_shares[np.isfinite(completed_shares)]))
                              if np.isfinite(completed_shares).any() else 0.01)
            share = np.where(np.isfinite(share), share, fallback_share)
        else:
            share = np.full(len(rows), 0.01, dtype=float)
    else:
        m3 = m3_salary.predict_frame(rows)
        share = pd.to_numeric(m3["share_hat"], errors="coerce").to_numpy(float)
    current = pd.to_numeric(rows["br_bpm"], errors="coerce").fillna(data.REPLACEMENT_BPM).to_numpy(float)
    forecast = pd.to_numeric(m2["bpm_t2"], errors="coerce").fillna(data.REPLACEMENT_BPM).to_numpy(float)
    age = pd.to_numeric(rows["age_feb1"], errors="coerce").to_numpy(float)
    y = np.where(age > AGE_FORECAST_MAX, current, forecast)

    # Share clipping protects division from malformed model outputs. Missing minutes
    # contribute zero playing-time value; the live season keeps the same rate-based formula.
    share = np.where(np.isfinite(share), np.clip(share, 0.001, None), np.nan)
    fallback_share = float(np.nanmedian(share)) if np.isfinite(share).any() else 0.01
    share = np.where(np.isfinite(share), share, max(fallback_share, 0.001))
    min_pct = pd.to_numeric(rows["min_pct"], errors="coerce").to_numpy(float)
    min_pct = np.where(np.isfinite(min_pct), np.clip(min_pct, 0.0, 1.0), 0.0)

    raw = (y - data.REPLACEMENT_BPM) * min_pct / share
    raw = np.where(np.isfinite(raw), raw, 0.0)
    reference = raw[pd.to_numeric(rows["min"], errors="coerce").fillna(0).to_numpy(float) >= floor]
    median = float(np.median(reference)) if reference.size else 0.0
    if median > 1e-12:
        vi = raw / median
    else:
        # Keep the league median at one even for a degenerate non-positive season.
        vi = np.ones_like(raw)
    vi = np.where(np.isfinite(vi), vi, 0.0)
    return pd.DataFrame({"player_id": rows["player_id"].to_numpy(), "vi": vi})


def value_index(player_id: int, season: int) -> float:
    """VI of one player in `season`; PlayerNotFound if he is not in that season's table."""
    t = value_table(season)
    hit = t.loc[t["player_id"] == player_id, "vi"]
    if hit.empty:
        raise data.PlayerNotFound((player_id, season))
    return float(hit.iloc[0])
