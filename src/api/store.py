"""Read access to players and model outputs for the API (T7.2).

Day 1: calls the model/tool interfaces directly (they are step 0 stubs until roles A and B
replace them). Day 5: fast paths (search, similar, potential, salary) move to
artifacts/predictions.sqlite written by the pipeline; the method signatures here stay.

All methods return plain JSON-ready dicts/lists (NaN -> None) and raise data.PlayerNotFound.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from unidecode import unidecode

from src import data
from src.config import LIVE_SEASON, season_str
from src.models import m1_similarity, m2_potential, m3_salary, m4_value
from src.tools import explain, p1_simulator, p2_contract

MODULES = {"m1": m1_similarity, "m2": m2_potential, "m3": m3_salary, "m4": m4_value,
           "shap": explain, "p1": p1_simulator, "p2": p2_contract}


def jsonable(x):
    """Recursively turn numpy / pandas values into JSON-safe Python (NaN -> None)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(x) or math.isinf(x) else float(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.date().isoformat()
    if x is pd.NA or x is pd.NaT:
        return None
    return x


def _norm(s: str) -> str:
    return unidecode(str(s)).lower().replace(".", "").replace("'", "").strip()


@lru_cache(maxsize=None)
def _name_index() -> tuple[list[str], list[int]]:
    p = data.players()
    return [_norm(n) for n in p["name"]], p["player_id"].astype(int).tolist()


def season_of(player_id: int, season: int | None = None) -> int:
    """Requested season, else the live season if the player has it, else his latest season."""
    ps = data.player_seasons()
    mine = ps.loc[ps["player_id"] == player_id, "season"]
    if mine.empty:
        raise data.PlayerNotFound(player_id)
    if season is not None:
        if season not in set(mine):
            raise data.PlayerNotFound((player_id, season))
        return int(season)
    return LIVE_SEASON if LIVE_SEASON in set(mine) else int(mine.max())


def _card(r: pd.Series) -> dict:
    """Compact player-season summary used across endpoints."""
    gp = r["gp"] or np.nan
    return {
        "player_id": int(r["player_id"]), "name": r["player_name"], "season": int(r["season"]),
        "season_str": season_str(int(r["season"])), "team": r["team_abbreviation"],
        "team_id": r["team_id"], "position": r["position"],  # traded players: the last team
        "age": r["age_feb1"], "gp": r["gp"], "mpg": r["mpg"], "ppg": r["pts"] / gp, "rpg": r["reb"] / gp,
        "apg": r["ast"] / gp, "bpm": r["br_bpm"], "ws": r["br_ws"], "salary": r["salary"],
        "salary_share": r["salary_pct_cap"],
    }


# ---------------------------------------------------------------- lookups

def find_players(q: str, limit: int = 8) -> list[dict]:
    """Fuzzy name search over all players (for autocomplete and the NL parser)."""
    names, ids = _name_index()
    hits = process.extract(_norm(q), names, scorer=fuzz.WRatio, limit=limit)
    p = data.players().set_index("player_id")
    out = []
    for _, score, i in hits:
        pid = ids[i]
        r = p.loc[pid]
        out.append({"player_id": pid, "name": r["name"], "position": r["position"],
                    "last_season": r["last_season"], "score": score})
    return jsonable(out)


def player(player_id: int, season: int | None = None) -> dict:
    """Profile: bio + the chosen season card + career seasons."""
    s = season_of(player_id, season)
    p = data.players()
    bio = p[p["player_id"] == player_id].iloc[0]
    ps = data.player_seasons()
    career = ps[ps["player_id"] == player_id].sort_values("season")
    return jsonable({
        "player_id": player_id, "name": bio["name"], "position": bio["position"],
        "birth_date": bio["birth_date"], "height_in": bio["height_in"], "weight_lb": bio["weight_lb"],
        "wingspan_in": bio["wingspan_in"], "draft_year": bio["draft_year"], "draft_pick": bio["draft_pick"],
        "college": bio["college"], "country": bio["country"],
        "current": _card(data.row(player_id, s)),
        "career": [_card(r) for _, r in career.iterrows()],
    })


# ---------------------------------------------------------------- model outputs

def search(position: str | None = None, age_min: float | None = None, age_max: float | None = None,
           salary_min: float | None = None, salary_max: float | None = None, archetype: str | None = None,
           sort: str = "value", limit: int = 10, season: int | None = None) -> dict:
    """Ranked shortlist of the season (default: live) with value index and model outputs.
    Salaries in USD. sort: value | potential | bpm | salary | fair_gap."""
    season = season or LIVE_SEASON
    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & (ps["min"] > 0)].copy()
    vi = m4_value.value_table(season).set_index("player_id")["vi"]
    rows["vi"] = rows["player_id"].map(vi)
    m2 = m2_potential.predict_frame(rows).set_index("player_id")
    m3 = m3_salary.predict_frame(rows).set_index("player_id")
    rows["bpm_t2"] = rows["player_id"].map(m2["bpm_t2"])
    rows["p_starter"] = rows["player_id"].map(m2["p_starter"])
    rows["fair_usd"] = rows["player_id"].map(m3["share_hat"]) * data.cap_now()
    rows["actual_usd"] = rows["salary_pct_cap"] * data.cap_now()
    rows["gap_usd"] = rows["actual_usd"] - rows["fair_usd"]

    if position:
        rows = rows[rows["position"].fillna("").str.contains(position.upper(), regex=False)]
    if age_min is not None:
        rows = rows[rows["age_feb1"] >= age_min]
    if age_max is not None:
        rows = rows[rows["age_feb1"] <= age_max]
    if salary_min is not None:
        rows = rows[rows["salary"] >= salary_min]
    if salary_max is not None:
        rows = rows[rows["salary"] <= salary_max]
    if archetype:
        arch = {pid: m1_similarity.archetype(pid, season)["archetype"] for pid in rows["player_id"]}
        rows = rows[rows["player_id"].map(arch).str.lower().str.contains(archetype.lower(), regex=False)]

    key, asc = {"value": ("vi", False), "potential": ("bpm_t2", False), "bpm": ("br_bpm", False),
                "salary": ("salary", True), "fair_gap": ("gap_usd", True)}[sort]
    rows = rows.sort_values(key, ascending=asc, na_position="last").head(limit)
    out = []
    for _, r in rows.iterrows():
        c = _card(r)
        c.update(vi=r["vi"], bpm_t2=r["bpm_t2"], p_starter=r["p_starter"], fair_usd=r["fair_usd"],
                 actual_usd=r["actual_usd"], gap_usd=r["gap_usd"],
                 archetype=m1_similarity.archetype(int(r["player_id"]), season)["archetype"])
        out.append(c)
    return jsonable({"season": season, "season_str": season_str(season), "sort": sort, "count": len(out), "players": out})


def similar(player_id: int, k: int = 5, season: int | None = None, cheaper: bool = False,
            same_season: bool = True) -> dict:
    s = season_of(player_id, season)
    me = data.row(player_id, s)
    filters = {"season": s} if same_season else {}
    if cheaper and pd.notna(me["salary_pct_cap"]):
        filters["max_salary_share"] = float(me["salary_pct_cap"])
    hits = m1_similarity.similar(player_id, s, k=k, filters=filters)
    items = []
    for h in hits:
        c = _card(data.row(h["player_id"], h["season"]))
        c.update(sim=h["sim"], archetype=m1_similarity.archetype(h["player_id"], h["season"])["archetype"])
        items.append(c)
    return jsonable({"player": _card(me), "archetype": m1_similarity.archetype(player_id, s), "similar": items})


def potential(player_id: int, season: int | None = None) -> dict:
    s = season_of(player_id, season)
    return jsonable({"player": _card(data.row(player_id, s)), **m2_potential.potential(player_id, s),
                     "drivers": explain.top_drivers(player_id, s, "m2a"),
                     "drivers_starter": explain.top_drivers(player_id, s, "m2b")})


def salary(player_id: int, season: int | None = None) -> dict:
    s = season_of(player_id, season)
    return jsonable({"player": _card(data.row(player_id, s)), **m3_salary.fair_salary(player_id, s),
                     "cap_now": data.cap_now(), "drivers": explain.top_drivers(player_id, s, "m3")})


def simulate(player_id: int | None = None, draft_pick: int | None = None, age: float | None = None) -> dict:
    if player_id is not None:
        res = p1_simulator.simulate(player_id=player_id)
    else:
        res = p1_simulator.simulate(profile={"draft_pick": draft_pick, "age": age if age is not None else 20.0})
    bp = data.bref_players().set_index("bref_id")["name_bref"]
    for a in res["analogs"]:
        a["name"] = bp.get(a["bref_id"])
    return jsonable(res)


def contract(player_id: int, contract_id: str | None = None) -> dict:
    res = p2_contract.check_contract(player_id, contract_id)
    c = data.contracts()
    res["contracts"] = c[c["player_id"] == player_id].sort_values("sign_season")[
        ["contract_id", "sign_season", "years", "first_year_salary", "total_value", "type"]].to_dict("records")
    return jsonable(res)


def health() -> dict:
    ps = data.player_seasons()
    return {"status": "ok", "live_season": season_str(LIVE_SEASON), "data_seasons": [
        season_str(int(ps["season"].min())), season_str(int(ps["season"].max()))],
        "models": {k: {"stub": bool(getattr(m, "IS_STUB", False))} for k, m in MODULES.items()}}
