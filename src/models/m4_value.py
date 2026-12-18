"""M4: value index (T4.5). Owner: role B.

VI = (y_hat_t2 + 2.0) * min_pct / s_hat; age > 25: current BPM replaces the forecast;
rescaled so the league median of the season = 1.0 (methodology formula 4).

Step 0: this is already the formula, built on the M2 and M3 interfaces, so it keeps working
when roles A and B replace those stubs. Role B: check edge cases (tiny s_hat, negative values,
live season with few minutes) and the AC (sensible top-20 / bottom-20, no NaN for eligible players).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src.models import m2_potential, m3_salary

IS_STUB = True
MIN_MINUTES = 250
AGE_FORECAST_MAX = 25


def value_table(season: int) -> pd.DataFrame:
    """player_id, vi for all players with >= 250 minutes in `season` (league median = 1.0)."""
    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & (ps["min"] >= MIN_MINUTES)]
    if season == max(ps["season"]):  # live season: minutes so far, keep everyone who played
        rows = ps[(ps["season"] == season) & (ps["min"] > 0)]
    m2 = m2_potential.predict_frame(rows)
    m3 = m3_salary.predict_frame(rows)
    current = rows["br_bpm"].astype(float).fillna(data.REPLACEMENT_BPM).to_numpy()
    y = np.where(rows["age_feb1"].to_numpy() > AGE_FORECAST_MAX, current, m2["bpm_t2"].to_numpy())
    raw = (y + 2.0) * rows["min_pct"].to_numpy() / m3["share_hat"].to_numpy()
    vi = raw / np.nanmedian(raw)
    return pd.DataFrame({"player_id": rows["player_id"].to_numpy(), "vi": vi})


def value_index(player_id: int, season: int) -> float:
    """VI of one player in `season`; PlayerNotFound if he is not in that season's table."""
    t = value_table(season)
    hit = t.loc[t["player_id"] == player_id, "vi"]
    if hit.empty:
        raise data.PlayerNotFound((player_id, season))
    return float(hit.iloc[0])
