"""P2: did the player justify his contract (T5.1). Owner: role B.

($/WS)_s = sum salary_s / sum WS_s over all players of season s;
ratio = sum_s WS_s * ($/WS)_s / sum_s salary_s over the contract's completed seasons;
> 1.2 justified (bargain), 0.8-1.2 fair, < 0.8 overpaid (methodology formula 5).

Completed seasons only contribute to the verdict. The in-progress season remains visible in
the season details but is excluded from the ratio because its win shares are incomplete.

The returned `ratio` is always the specification's league-wide $/WS ratio. The returned
`verdict` uses a salary-tier-adjusted ratio: 2014-2020 market-contract quintiles define
the tiers, while the separate 2021-2025 holdout beat the salary-rank baseline and did not
mark most max deals overpaid. See `reports/p2_salary_rank_review_summary.md`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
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


def _salary_tier_edges(contracts: pd.DataFrame | None = None) -> tuple[float, ...]:
    """Fit four salary-share quintile cut points from 2014-2020 market contracts only."""
    contracts = data.contracts() if contracts is None else contracts
    train = contracts[
        contracts["type"].isin(MARKET_TYPES)
        & contracts["sign_season"].between(2014, 2020)
        & contracts["share"].notna()
    ]
    shares = pd.to_numeric(train["share"], errors="coerce").dropna().to_numpy(float)
    if not len(shares):
        raise ValueError("salary tiers need market contracts signed in 2014-2020")
    return tuple(float(value) for value in np.quantile(shares, [0.2, 0.4, 0.6, 0.8]))


@lru_cache(maxsize=1)
def _fitted_salary_tier_edges() -> tuple[float, ...]:
    """Cached production tier cut points, fitted only on 2014-2020 contracts."""
    return _salary_tier_edges()


def _tier_for_share(share: float, tier_edges: tuple[float, ...]) -> int | None:
    """Map contract share to a quintile fitted on the training contract cohort."""
    try:
        value = float(share)
    except (TypeError, ValueError):
        return None
    if not pd.notna(value):
        return None
    return int(np.searchsorted(tier_edges, value, side="right"))


def _tier_dollars_per_ws(tier_edges: tuple[float, ...]) -> dict[tuple[int, int], float]:
    """Seasonal salary/WS rates by fitted salary tier; exclude the live season."""
    ps = data.player_seasons()
    eligible = ps[
        ps["season"].lt(LIVE_SEASON)
        & ps["salary"].notna()
        & ps["br_ws"].notna()
        & ps["salary_pct_cap"].notna()
    ].copy()
    eligible["salary_tier"] = pd.to_numeric(eligible["salary_pct_cap"], errors="coerce").map(
        lambda share: _tier_for_share(share, tier_edges))
    eligible = eligible.dropna(subset=["salary_tier"])
    totals = eligible.groupby(["season", "salary_tier"])[["salary", "br_ws"]].sum()
    rates = totals["salary"] / totals["br_ws"].where(totals["br_ws"] > 0)
    return {(int(season), int(tier)): float(rate) for (season, tier), rate in rates.dropna().items()}


@lru_cache(maxsize=4)
def _cached_tier_dollars_per_ws(tier_edges: tuple[float, ...]) -> dict[tuple[int, int], float]:
    """Cache seasonal tier rates for product calls using the fitted cut points."""
    return _tier_dollars_per_ws(tier_edges)


def _verdict_for_ratio(ratio: float | None) -> str:
    """Apply the spec's unchanged 0.8 / 1.2 thresholds to a value ratio."""
    if ratio is None or not np.isfinite(ratio):
        return "not enough data"
    if ratio > JUSTIFIED:
        return "justified"
    if ratio >= OVERPAID:
        return "fair"
    return "overpaid"


def _spec_ratio(player_id: int, contract: pd.Series, rates: pd.Series | None = None) -> float | None:
    """Spec formula ratio without the unrelated M3 fair-share prediction."""
    first, last = int(contract["sign_season"]), int(contract["sign_season"]) + int(contract["years"]) - 1
    mine = data.player_seasons()
    mine = mine[(mine["player_id"] == player_id) & mine["season"].between(first, last)]
    rates = _dollars_per_ws() if rates is None else rates
    earned = paid = 0.0
    for _, row in mine.iterrows():
        season = int(row["season"])
        if season >= LIVE_SEASON or pd.isna(row["salary"]) or season not in rates.index:
            continue
        paid += float(row["salary"])
        if pd.notna(row["br_ws"]):
            earned += float(row["br_ws"]) * float(rates.loc[season])
    return earned / paid if paid > 0 else None


def _tier_adjusted_ratio(player_id: int, contract_id: str | int,
                         tier_edges: tuple[float, ...] | None = None,
                         tier_rates: dict[tuple[int, int], float] | None = None) -> float | None:
    """Apply the same ratio formula using same-salary-tier $/WS rates per season."""
    contract = _pick_contract(player_id, contract_id)
    tier_edges = _fitted_salary_tier_edges() if tier_edges is None else tier_edges
    tier = _tier_for_share(contract["share"], tier_edges)
    if tier is None:
        return None
    tier_rates = _cached_tier_dollars_per_ws(tier_edges) if tier_rates is None else tier_rates
    first, last = int(contract["sign_season"]), int(contract["sign_season"]) + int(contract["years"]) - 1
    mine = data.player_seasons()
    mine = mine[(mine["player_id"] == player_id) & mine["season"].between(first, last)]
    earned = paid = 0.0
    for _, row in mine.iterrows():
        season = int(row["season"])
        rate = tier_rates.get((season, tier))
        if season >= LIVE_SEASON or rate is None or pd.isna(row["salary"]):
            continue
        paid += float(row["salary"])
        if pd.notna(row["br_ws"]):
            earned += float(row["br_ws"]) * float(rate)
    return earned / paid if paid > 0 else None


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
    tier_ratio = _tier_adjusted_ratio(player_id, str(k["contract_id"]))
    verdict = _verdict_for_ratio(tier_ratio)

    try:
        fair_share = m3_salary.fair_salary(player_id, first - 1)["share"]
    except data.PlayerNotFound:
        fair_share = None
    return {"contract_id": str(k["contract_id"]), "sign_season": first, "type": str(k["type"]),
            "ratio": ratio, "verdict": verdict, "seasons": seasons, "fair_share": fair_share}
