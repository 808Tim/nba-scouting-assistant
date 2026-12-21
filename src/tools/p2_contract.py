"""P2: did the player justify his contract (T5.1). Owner: role B.

($/WS)_s = sum salary_s / sum WS_s over all players of season s;
ratio = sum_s WS_s * ($/WS)_s / sum_s salary_s over the contract's completed seasons;
> 1.2 justified (bargain), 0.8-1.2 fair, < 0.8 overpaid (methodology formula 5).

Completed seasons only contribute to the verdict. The in-progress season remains visible in
the season details but is excluded from the ratio because its win shares are incomplete.

The 20-contract manual review found 14/16 max deals below the default 0.8 threshold,
versus 2/4 regular deals. This small, selected sample suggests the ratio may penalize
max contracts disproportionately; the specification's formula and 0.8/1.2 thresholds
remain the default pending broader validation.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src import data
from src.config import LIVE_SEASON
from src.models import m3_salary

IS_STUB = False
JUSTIFIED, OVERPAID = 1.2, 0.8
MARKET_TYPES = ("regular", "max")


@lru_cache(maxsize=None)
def _dollars_per_ws() -> pd.Series:
    ps = data.player_seasons()
    ok = ps[ps["salary"].notna() & ps["br_ws"].notna()]
    g = ok.groupby("season")
    salary, ws = g["salary"].sum(), g["br_ws"].sum()
    rate = salary / ws.where(ws > 0)
    return rate.replace([float("inf"), -float("inf")], pd.NA).dropna()


def _pick_contract(player_id: int, contract_id: str | int | None) -> pd.Series:
    c = data.contracts()
    if contract_id is not None:
        hit = c[(c["contract_id"].astype(str) == str(contract_id)) & (c["player_id"] == player_id)]
    else:
        mine = c[c["player_id"] == player_id].sort_values("sign_season")
        market = mine[mine["type"].isin(MARKET_TYPES)]
        hit = market.tail(1)
    if hit.empty:
        raise data.PlayerNotFound((player_id, contract_id))
    return hit.iloc[0]


def check_contract(player_id: int, contract_id: str | int | None = None) -> dict:
    """Value vs pay of one contract (default: the player's latest market contract).

    {"contract_id", "sign_season", "type", "ratio" (None if no completed season),
     "verdict": "justified" | "fair" | "overpaid" | "not enough data",
     "seasons": [{"season", "salary", "ws", "bpm"}], "fair_share": M3 share from sign_season-1 or None}

    Deviation from the brief: `contract_id` is returned as `str` (for example, "2544_2021").
    """
    k = _pick_contract(player_id, contract_id)
    first, last = int(k["sign_season"]), int(k["sign_season"]) + int(k["years"]) - 1
    ps = data.player_seasons()
    mine = ps[(ps["player_id"] == player_id) & ps["season"].between(first, last)].sort_values("season")
    rate = _dollars_per_ws()

    seasons, earned, paid = [], 0.0, 0.0
    for _, r in mine.iterrows():
        s = int(r["season"])
        seasons.append({"season": s, "salary": None if pd.isna(r["salary"]) else float(r["salary"]),
                        "ws": None if pd.isna(r["br_ws"]) else float(r["br_ws"]),
                        "bpm": None if pd.isna(r["br_bpm"]) else float(r["br_bpm"])})
        # Pay is part of the denominator even if the player's WS record is missing;
        # missing production contributes zero value rather than making the deal look cheaper.
        if s < LIVE_SEASON and pd.notna(r["salary"]) and s in rate.index:
            paid += float(r["salary"])
            if pd.notna(r["br_ws"]):
                earned += float(r["br_ws"]) * float(rate[s])

    ratio = earned / paid if paid > 0 else None
    if ratio is None:
        verdict = "not enough data"
    elif ratio > JUSTIFIED:
        verdict = "justified"
    elif ratio >= OVERPAID:
        verdict = "fair"
    else:
        verdict = "overpaid"

    try:
        fair_share = m3_salary.fair_salary(player_id, first - 1)["share"]
    except data.PlayerNotFound:
        fair_share = None
    return {"contract_id": str(k["contract_id"]), "sign_season": first, "type": str(k["type"]),
            "ratio": ratio, "verdict": verdict, "seasons": seasons, "fair_share": fair_share}
