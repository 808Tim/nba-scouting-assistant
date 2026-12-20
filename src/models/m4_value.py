"""M4: value index (T4.5). Owner: role B.

VI = (y_hat_t2 + 2.0) * min_pct / s_hat; age > 25: current BPM replaces the forecast;
rescaled so the league median of the season = 1.0 (methodology formula 4).

M4 combines the M2 projection with M3's estimated salary share. Missing model inputs are
handled at replacement level / zero playing time so eligible rows always receive a finite VI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src.models import m2_potential, m3_salary

IS_STUB = False
MIN_MINUTES = 250
AGE_FORECAST_MAX = 25


def value_table(season: int) -> pd.DataFrame:
    """Return a finite, median-normalized VI for eligible players in a season."""
    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & (ps["min"] >= MIN_MINUTES)].copy()
    if season == max(ps["season"]):  # live season: minutes so far, keep everyone who played
        rows = ps[(ps["season"] == season) & (ps["min"] > 0)].copy()
    if rows.empty:
        return pd.DataFrame({"player_id": pd.Series(dtype="int64"), "vi": pd.Series(dtype="float64")})

    m2 = m2_potential.predict_frame(rows)
    m3 = m3_salary.predict_frame(rows)
    current = pd.to_numeric(rows["br_bpm"], errors="coerce").fillna(data.REPLACEMENT_BPM).to_numpy(float)
    forecast = pd.to_numeric(m2["bpm_t2"], errors="coerce").fillna(data.REPLACEMENT_BPM).to_numpy(float)
    age = pd.to_numeric(rows["age_feb1"], errors="coerce").to_numpy(float)
    y = np.where(age > AGE_FORECAST_MAX, current, forecast)

    # Share clipping protects division from malformed model outputs. Missing minutes
    # contribute zero playing-time value; the live season keeps the same rate-based formula.
    share = pd.to_numeric(m3["share_hat"], errors="coerce").to_numpy(float)
    share = np.where(np.isfinite(share), np.clip(share, 0.001, None), np.nan)
    fallback_share = float(np.nanmedian(share)) if np.isfinite(share).any() else 0.01
    share = np.where(np.isfinite(share), share, max(fallback_share, 0.001))
    min_pct = pd.to_numeric(rows["min_pct"], errors="coerce").to_numpy(float)
    min_pct = np.where(np.isfinite(min_pct), np.clip(min_pct, 0.0, 1.0), 0.0)

    raw = (y - data.REPLACEMENT_BPM) * min_pct / share
    raw = np.where(np.isfinite(raw), raw, 0.0)
    median = float(np.median(raw))
    if median > 1e-12:
        vi = raw / median
    else:
        # Degenerate seasons can have a non-positive median surplus above replacement.
        # Scale by the positive-value median when available; an all-zero table has VI=1.
        positive = raw[raw > 1e-12]
        vi = raw / float(np.median(positive)) if positive.size else np.ones_like(raw)
    vi = np.where(np.isfinite(vi), vi, 0.0)
    return pd.DataFrame({"player_id": rows["player_id"].to_numpy(), "vi": vi})


def value_index(player_id: int, season: int) -> float:
    """VI of one player in `season`; PlayerNotFound if he is not in that season's table."""
    t = value_table(season)
    hit = t.loc[t["player_id"] == player_id, "vi"]
    if hit.empty:
        raise data.PlayerNotFound((player_id, season))
    return float(hit.iloc[0])
