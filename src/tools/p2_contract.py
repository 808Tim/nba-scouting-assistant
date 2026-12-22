"""P2: did the player justify his contract (T5.1). Owner: role B.

($/WS)_s = sum salary_s / sum WS_s over all players of season s;
ratio = sum_s WS_s * ($/WS)_s / sum_s salary_s over the contract's completed seasons;
> 1.2 justified (bargain), 0.8-1.2 fair, < 0.8 overpaid (methodology formula 5).

Completed seasons only contribute to the verdict. The in-progress season remains visible in
the season details but is excluded from the ratio because its win shares are incomplete.

The returned `ratio` and `verdict` both use the specification's league-wide $/WS ratio
and 0.8 / 1.2 thresholds. A salary-tier-adjusted ratio remains available only as an
internal evaluation helper; the earlier tier-based holdout target was circular and is not
used to select the product default. See `reports/p2_salary_rank_review_summary.md`.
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


def _forward_contract_verdict(share: float | None, next_share: float | None) -> str | None:
    """Label a contract by its next market deal's share, independent of salary tiers."""
    if share is None or next_share is None:
        return None
    try:
        share, next_share = float(share), float(next_share)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(share) or not np.isfinite(next_share) or share <= 0:
        return None
    if next_share >= 1.2 * share:
        return "justified"
    if next_share < 0.8 * share:
        return "overpaid"
    return "fair"


def _forward_contract_labels(contracts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return 2021-2025 market contracts with next-deal-share labels.

    The next market contract must be signed in the contract's final season or the
    following season. It is selected chronologically, and the label compares its
    share of cap with the current contract's share using fixed 0.8 / 1.2 cutoffs.
    """
    contracts = data.contracts() if contracts is None else contracts
    market = contracts[
        contracts["type"].isin(MARKET_TYPES)
        & contracts["sign_season"].between(2021, 2025)
        & contracts["share"].notna()
    ].copy()
    all_market = contracts[contracts["type"].isin(MARKET_TYPES)].copy()
    output = []
    for deal in market.itertuples(index=False):
        end_season = int(deal.sign_season) + int(deal.years) - 1
        candidates = all_market[
            all_market["player_id"].eq(deal.player_id)
            & all_market["contract_id"].astype(str).ne(str(deal.contract_id))
            & all_market["sign_season"].between(end_season, end_season + 1)
            & all_market["share"].notna()
        ].sort_values(["sign_season", "contract_id"])
        if candidates.empty:
            continue
        next_deal = candidates.iloc[0]
        label = _forward_contract_verdict(deal.share, next_deal["share"])
        if label is None:
            continue
        output.append({
            "player": str(deal.name), "player_id": int(deal.player_id),
            "contract_id": str(deal.contract_id), "sign_season": int(deal.sign_season),
            "type": str(deal.type), "years": int(deal.years),
            "share": float(deal.share), "end_season": end_season,
            "next_contract_id": str(next_deal["contract_id"]),
            "next_sign_season": int(next_deal["sign_season"]),
            "next_share": float(next_deal["share"]), "forward_verdict": label,
        })
    return pd.DataFrame(output)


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


def _salary_rank_baseline(player_id: int, contract: pd.Series,
                          seasons: pd.DataFrame | None = None) -> tuple[str, float | None]:
    """Compare contract-season WS and salary ranks, using the existing +/-0.20 rule."""
    ps = data.player_seasons() if seasons is None else seasons
    ranked = ps[ps["salary"].notna() & ps["br_ws"].notna()].copy()
    ranked["salary_rank"] = ranked.groupby("season")["salary"].rank(pct=True)
    ranked["ws_rank"] = ranked.groupby("season")["br_ws"].rank(pct=True)
    first = int(contract["sign_season"])
    last = first + int(contract["years"]) - 1
    mine = ranked[(ranked["player_id"] == player_id)
                  & ranked["season"].between(first, last)
                  & ranked["season"].lt(LIVE_SEASON)]
    gaps = (mine["ws_rank"] - mine["salary_rank"]).to_numpy(float)
    gap = float(np.mean(gaps)) if gaps.size else None
    if gap is None:
        return "not enough data", None
    label = "justified" if gap >= 0.20 else ("overpaid" if gap <= -0.20 else "fair")
    return label, gap


def _evaluate_forward_contracts(contracts: pd.DataFrame | None = None,
                                seasons: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score all three P2 methods on the common forward-label contract set."""
    contracts = data.contracts() if contracts is None else contracts
    seasons = data.player_seasons() if seasons is None else seasons
    labels = _forward_contract_labels(contracts)
    if labels.empty:
        return labels
    tier_edges = _salary_tier_edges(contracts)
    tier_rates = _tier_dollars_per_ws(tier_edges)
    spec_rates = _dollars_per_ws()
    rows = []
    for deal in labels.itertuples(index=False):
        contract = contracts[
            contracts["contract_id"].astype(str).eq(deal.contract_id)
            & contracts["player_id"].eq(deal.player_id)
        ].iloc[0]
        spec_ratio = _spec_ratio(deal.player_id, contract, spec_rates)
        tier_ratio = _tier_adjusted_ratio(deal.player_id, deal.contract_id,
                                          tier_edges, tier_rates)
        salary_rank_verdict, salary_rank_gap = _salary_rank_baseline(
            deal.player_id, contract, seasons)
        rows.append({
            **deal._asdict(), "spec_ratio": spec_ratio,
            "spec_verdict": _verdict_for_ratio(spec_ratio),
            "tier_adjusted_ratio": tier_ratio,
            "tier_adjusted_verdict": _verdict_for_ratio(tier_ratio),
            "salary_rank_gap_ws_minus_pay": salary_rank_gap,
            "salary_rank_verdict": salary_rank_verdict,
        })
    result = pd.DataFrame(rows)
    return result[
        result[["spec_ratio", "tier_adjusted_ratio", "salary_rank_gap_ws_minus_pay"]]
        .notna().all(axis=1)
        & result[["spec_verdict", "tier_adjusted_verdict", "salary_rank_verdict"]]
        .ne("not enough data").all(axis=1)
    ].reset_index(drop=True)


def _forward_evaluation_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Summarize common-set hit rates and the most-common-label baseline."""
    if scored.empty:
        return pd.DataFrame(columns=["method", "scored_contracts", "hit_rate"])
    majority_label = str(scored["forward_verdict"].mode().iloc[0])
    rows = [{"method": f"majority baseline ({majority_label})",
             "scored_contracts": len(scored),
             "hit_rate": float(scored["forward_verdict"].eq(majority_label).mean())}]
    for method, column in [
        ("spec P2", "spec_verdict"),
        ("tier-adjusted P2", "tier_adjusted_verdict"),
        ("salary-rank baseline", "salary_rank_verdict"),
    ]:
        rows.append({"method": method, "scored_contracts": len(scored),
                     "hit_rate": float(scored[column].eq(scored["forward_verdict"]).mean())})
    return pd.DataFrame(rows)


def check_contract(player_id: int, contract_id: str | int | None = None) -> dict:
    """Value vs pay of one contract (default: the player's latest market contract).

    `ratio` is the spec league-wide $/WS ratio; `verdict` applies the spec thresholds
    to that same ratio. Tier-adjusted values are evaluation-only and are not returned.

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
    verdict = _verdict_for_ratio(ratio)

    try:
        fair_share = m3_salary.fair_salary(player_id, first - 1)["share"]
    except data.PlayerNotFound:
        fair_share = None
    return {"contract_id": str(k["contract_id"]), "sign_season": first, "type": str(k["type"]),
            "ratio": ratio, "verdict": verdict, "seasons": seasons, "fair_share": fair_share}
