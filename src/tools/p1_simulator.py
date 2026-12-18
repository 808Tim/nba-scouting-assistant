"""P1: rookie career simulator (T5.2, methodology Algorithm 1). Owner: role B.

STUB (step 0): signature and return format are fixed (see team/B_money.md). The body is a
simplified Algorithm 1 so role C can call it now:
- analogs: drafted 2000..(live-5), |age diff| <= 1, |pick diff| <= 5, then the 25 nearest in
  m1_similarity.career_space on the rookie season (if the rookie has one), else by pick diff;
- years 1-5: analog BPM (out of the league / < 250 min -> -2.0), minutes, salary share;
- NO M2 shift yet (y_hat_r - y_hat_a = 0), fair salary path = analog median share * cap_now,
  value per $ = median analog VI per year relative to the league median VI.
Role B: add the M2 shift, the M3 fair path, the M4 value per $, and the 2015-2020 backtest.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON
from src.models import m1_similarity

IS_STUB = True
N_ANALOGS = 25
AGE_TOL, PICK_TOL = 1, 5
YEARS = 5
REPL_SHARE_MAX = 0.30
FULL_SEASON_MIN = 82 * 48


@lru_cache(maxsize=None)
def _pool() -> pd.DataFrame:
    """Drafted players with 5 complete seasons available, one row per player."""
    bp = data.bref_players()
    p = bp[bp["draft_pick"].notna() & bp["draft_year"].between(2000, LIVE_SEASON - YEARS)].copy()
    p["draft_age"] = p["draft_year"] - p["birth_year"]
    return p[["bref_id", "draft_year", "draft_pick", "draft_age"]].reset_index(drop=True)


@lru_cache(maxsize=None)
def _salary_share() -> dict[tuple[str, int], float]:
    m = data.bref_to_player_id()
    ps = data.player_seasons()[["player_id", "season", "salary_pct_cap"]].dropna()
    ps = ps.merge(m[["bref_id", "player_id"]], on="player_id")
    return {(b, int(s)): float(v) for b, s, v in zip(ps["bref_id"], ps["season"], ps["salary_pct_cap"])}


@lru_cache(maxsize=None)
def _league_vi_median() -> float:
    ps = data.player_seasons()
    e = ps[ps["train_eligible"] & ps["salary_pct_cap"].notna()]
    raw = (e["br_bpm"].fillna(data.REPLACEMENT_BPM) + 2.0) * e["min_pct"] / e["salary_pct_cap"]
    return float(np.nanmedian(raw))


def _rookie(player_id: int | None, profile: dict | None) -> tuple[int, float, pd.DataFrame | None]:
    """(draft_pick, age at draft, rookie-season B-Ref row or None)."""
    if player_id is not None:
        p = data.players()
        hit = p[p["player_id"] == player_id]
        if hit.empty or pd.isna(hit.iloc[0]["draft_pick"]):
            raise data.PlayerNotFound((player_id, "draft"))
        r = hit.iloc[0]
        age = float(r["draft_year"] - r["birth_year"]) if pd.notna(r["birth_year"]) else 20.0
        b = data.bref_season()
        first = b[(b["bref_id"] == r["bref_id"]) & (b["season"] == r["draft_year"])]
        return int(r["draft_pick"]), age, (first if not first.empty else None)
    if not profile or "draft_pick" not in profile:
        raise ValueError("give player_id or a profile with at least draft_pick (and age)")
    return int(profile["draft_pick"]), float(profile.get("age", 20.0)), None


def simulate(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Bad / typical / best career paths for years 1-5 and a TAKE / DON'T TAKE verdict.

    {"years": [{"year", "bpm_p10", "bpm_p50", "bpm_p90", "min_p50", "salary_share_p50", "fair_usd"}],
     "value_per_dollar": float, "share_below_repl_y3": float,
     "verdict": "TAKE" | "DON'T TAKE", "analogs": [{"bref_id", "draft_year"}]}
    profile (no player_id): {"draft_pick", "age", ...}.
    """
    pick, age, rookie_row = _rookie(player_id, profile)
    pool = _pool()
    cand = pool[((pool["draft_age"] - age).abs() <= AGE_TOL) & ((pool["draft_pick"] - pick).abs() <= PICK_TOL)]
    b = data.bref_season()
    if rookie_row is not None and len(cand) > N_ANALOGS:
        firsts = cand.merge(b, left_on=["bref_id", "draft_year"], right_on=["bref_id", "season"], how="inner")
        d = np.linalg.norm(m1_similarity.career_space(firsts) - m1_similarity.career_space(rookie_row)[0], axis=1)
        cand = firsts.assign(_d=d).nsmallest(N_ANALOGS, "_d")[["bref_id", "draft_year"]]
    else:
        cand = cand.assign(_d=(cand["draft_pick"] - pick).abs()).nsmallest(N_ANALOGS, "_d")[["bref_id", "draft_year"]]
    if cand.empty:
        raise data.PlayerNotFound((player_id, "no analogs"))

    seasons = b.set_index(["bref_id", "season"])[["bpm", "mp"]]
    share = _salary_share()
    bpm = np.full((len(cand), YEARS), data.REPLACEMENT_BPM)
    mins = np.zeros((len(cand), YEARS))
    sal = np.full((len(cand), YEARS), np.nan)
    for i, (bid, dy) in enumerate(zip(cand["bref_id"], cand["draft_year"])):
        for k in range(YEARS):
            key = (bid, int(dy) + k)
            if key in seasons.index:
                bp, mp = seasons.loc[key]
                mins[i, k] = mp
                if mp >= 250 and pd.notna(bp):
                    bpm[i, k] = bp
            sal[i, k] = share.get(key, np.nan)

    years, vpd = [], []
    for k in range(YEARS):
        p10, p50, p90 = np.percentile(bpm[:, k], [10, 50, 90])
        s50 = float(np.nanmedian(sal[:, k])) if np.isfinite(sal[:, k]).any() else float("nan")
        m50 = float(np.median(mins[:, k]))
        years.append({"year": k + 1, "bpm_p10": float(p10), "bpm_p50": float(p50), "bpm_p90": float(p90),
                      "min_p50": m50, "salary_share_p50": s50, "fair_usd": s50 * data.cap_now()})
        if np.isfinite(s50) and s50 > 0:
            vpd.append((p50 + 2.0) * (m50 / FULL_SEASON_MIN) / s50 / _league_vi_median())
    value_per_dollar = float(np.mean(vpd)) if vpd else float("nan")
    below = float(np.mean(bpm[:, 2] <= data.REPLACEMENT_BPM))
    verdict = "TAKE" if value_per_dollar >= 1.0 and below < REPL_SHARE_MAX else "DON'T TAKE"
    return {"years": years, "value_per_dollar": value_per_dollar, "share_below_repl_y3": below,
            "verdict": verdict,
            "analogs": [{"bref_id": str(a), "draft_year": int(y)} for a, y in zip(cand["bref_id"], cand["draft_year"])]}
