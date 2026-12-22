"""Read access to players and model outputs for the API (T7.2).

Fast paths (search, similar, potential, salary) read artifacts/predictions.sqlite, written by
`python -m src.pipeline`, for the season it was built for. Any other season, a player missing from
the table, or no file at all: the model/tool interfaces are called directly, as before. simulate and
contract are always computed on request through role B's tools. The method signatures stay.

All methods return plain JSON-ready dicts/lists (NaN -> None) and raise data.PlayerNotFound.
"""
from __future__ import annotations

import json
import math
import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from unidecode import unidecode

from src import data, pipeline
from src.config import LIVE_SEASON, season_str
from src.models import m1_similarity, m2_potential, m3_salary, m4_value
from src.tools import career_forecast, explain, p1_simulator, p2_contract

MODULES = {"m1": m1_similarity, "m2": m2_potential, "m3": m3_salary, "m4": m4_value,
           "shap": explain, "p1": p1_simulator, "p2": p2_contract}


# ---------------------------------------------------------------- precomputed predictions

@lru_cache(maxsize=1)
def _db() -> tuple[pd.DataFrame, dict] | None:
    """(predictions indexed by player_id, meta) from artifacts/predictions.sqlite, or None without the file.

    Opened read-only and read once (one season, a few hundred rows); restart the API after a pipeline run."""
    path = pipeline.DB_PATH
    if not path.exists():
        return None
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        pred = pd.read_sql_query("SELECT * FROM predictions", con)
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    finally:
        con.close()
    for col in ("similar_json", "drivers_m2_json", "drivers_m3_json"):
        pred[col] = pred[col].map(json.loads)
    return pred.set_index("player_id"), meta


def _pre(player_id: int, season: int) -> pd.Series | None:
    """The precomputed row of this player-season, None if it is not in the table (then compute live)."""
    db = _db()
    if db is None or int(db[1]["season"]) != season or player_id not in db[0].index:
        return None
    return db[0].loc[player_id]


def _season_table(season: int) -> pd.DataFrame | None:
    db = _db()
    return db[0] if db is not None and int(db[1]["season"]) == season else None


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
    rows["actual_usd"] = rows["salary_pct_cap"] * data.cap_now()
    pre = _season_table(season)
    if pre is not None:
        for col in ("vi", "bpm_t2", "p_starter", "fair_usd", "archetype"):
            rows[col] = rows["player_id"].map(pre[col])
    else:
        vi = m4_value.value_table(season).set_index("player_id")["vi"]
        rows["vi"] = rows["player_id"].map(vi)
        m2 = m2_potential.predict_frame(rows).set_index("player_id")
        m3 = m3_salary.predict_frame(rows).set_index("player_id")
        rows["bpm_t2"] = rows["player_id"].map(m2["bpm_t2"])
        rows["p_starter"] = rows["player_id"].map(m2["p_starter"])
        rows["fair_usd"] = rows["player_id"].map(m3["share_hat"]) * data.cap_now()
        rows["archetype"] = [m1_similarity.archetype(int(pid), season)["archetype"] for pid in rows["player_id"]]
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
        rows = rows[rows["archetype"].fillna("").str.lower().str.contains(archetype.lower(), regex=False)]

    key, asc = {"value": ("vi", False), "potential": ("bpm_t2", False), "bpm": ("br_bpm", False),
                "salary": ("salary", True), "fair_gap": ("gap_usd", True)}[sort]
    rows = rows.sort_values(key, ascending=asc, na_position="last").head(limit)
    out = []
    for _, r in rows.iterrows():
        c = _card(r)
        c.update(vi=r["vi"], bpm_t2=r["bpm_t2"], p_starter=r["p_starter"], fair_usd=r["fair_usd"],
                 actual_usd=r["actual_usd"], gap_usd=r["gap_usd"], archetype=r["archetype"])
        out.append(c)
    return jsonable({"season": season, "season_str": season_str(season), "sort": sort, "count": len(out), "players": out})


def similar(player_id: int, k: int = 5, season: int | None = None, cheaper: bool = False,
            same_season: bool = True) -> dict:
    s = season_of(player_id, season)
    me = data.row(player_id, s)
    cheaper = cheaper and pd.notna(me["salary_pct_cap"])
    pre = _pre(player_id, s)
    if pre is not None and same_season and k <= pipeline.SIMILAR_K and pd.notna(pre["archetype_id"]):
        hits = pre["similar_json"]["cheaper" if cheaper else "all"][:k]
        arch = {"archetype_id": int(pre["archetype_id"]), "archetype": pre["archetype"]}
    else:
        filters = {"season": s} if same_season else {}
        if cheaper:
            filters["max_salary_share"] = float(me["salary_pct_cap"])
        hits = m1_similarity.similar(player_id, s, k=k, filters=filters)
        arch = m1_similarity.archetype(player_id, s)
    table = _season_table(s)
    items = []
    for h in hits:
        c = _card(data.row(h["player_id"], h["season"]))
        known = table is not None and h["season"] == s and h["player_id"] in table.index
        c.update(sim=h["sim"], archetype=table.at[h["player_id"], "archetype"] if known
                 else m1_similarity.archetype(h["player_id"], h["season"])["archetype"])
        items.append(c)
    return jsonable({"player": _card(me), "archetype": arch, "similar": items})


def potential(player_id: int, season: int | None = None) -> dict:
    s = season_of(player_id, season)
    pre = _pre(player_id, s)
    if pre is not None and pd.notna(pre["bpm_t2"]):
        out = {"bpm_t2": pre["bpm_t2"], "p_starter": pre["p_starter"],
               "drivers": pre["drivers_m2_json"]["m2a"], "drivers_starter": pre["drivers_m2_json"]["m2b"]}
    else:
        out = {**m2_potential.potential(player_id, s), "drivers": explain.top_drivers(player_id, s, "m2a"),
               "drivers_starter": explain.top_drivers(player_id, s, "m2b")}
    return jsonable({"player": _card(data.row(player_id, s)), **out})


def salary(player_id: int, season: int | None = None) -> dict:
    s = season_of(player_id, season)
    row = data.row(player_id, s)
    pre = _pre(player_id, s)
    if pre is not None and pd.notna(pre["fair_share"]):
        # the pipeline stored m3_salary.fair_salary's numbers: both amounts at today's cap, gap = actual - fair
        actual = None if pd.isna(row["salary_pct_cap"]) else float(row["salary_pct_cap"]) * data.cap_now()
        out = {"share": pre["fair_share"], "usd": pre["fair_usd"], "actual": actual,
               "gap": None if pd.isna(pre["gap"]) else pre["gap"], "drivers": pre["drivers_m3_json"]}
    else:
        out = {**m3_salary.fair_salary(player_id, s), "drivers": explain.top_drivers(player_id, s, "m3")}
    return jsonable({"player": _card(row), **out, "cap_now": data.cap_now()})


def simulate(player_id: int | None = None, draft_pick: int | None = None, age: float | None = None) -> dict:
    if player_id is not None:
        res = p1_simulator.simulate(player_id=player_id)
    else:
        res = p1_simulator.simulate(profile={"draft_pick": draft_pick, "age": age if age is not None else 20.0})
    names = _peer_names()
    for a in res["analogs"]:
        a["name"] = names.get(a["bref_id"])
    return jsonable(res)


@lru_cache(maxsize=1)
def _peer_names() -> dict[str, str]:
    """bref_id -> name, plus `nba_<person id>` -> name for draftees who never played (no B-Ref page)."""
    names = data.bref_players().set_index("bref_id")["name_bref"].dropna().to_dict()
    d = career_forecast.draft_list()
    never = d[d["bref_id"].isna() & d["person_id"].notna()]
    names.update({f"nba_{int(pid)}": n for pid, n in zip(never["person_id"], never["name"])})
    return names


def forecast(player_id: int) -> dict:
    """Next five seasons of a current player from career analogs (career_forecast, role A)."""
    res = career_forecast.forecast(player_id)
    p = data.players()
    hit = p.loc[p["player_id"] == player_id, "name"]
    res["name"] = hit.iloc[0] if len(hit) else None
    return jsonable(res)


def pick(pick: int) -> dict:
    """What players drafted within 5 picks of `pick` did by year 3 (no verdict)."""
    res = career_forecast.pick_expectations(pick)
    share = res.get("salary_share_y4_5")
    res["salary_usd_y4_5"] = None if share is None else [v * data.cap_now() for v in share]  # at today's cap
    return jsonable(res)


def contract(player_id: int, contract_id: str | None = None) -> dict:
    res = p2_contract.check_contract(player_id, contract_id)
    c = data.contracts()
    res["contracts"] = c[c["player_id"] == player_id].sort_values("sign_season")[
        ["contract_id", "sign_season", "years", "first_year_salary", "total_value", "type"]].to_dict("records")
    return jsonable(res)


def health() -> dict:
    ps = data.player_seasons()
    db = _db()
    return {"status": "ok", "live_season": season_str(LIVE_SEASON), "data_seasons": [
        season_str(int(ps["season"].min())), season_str(int(ps["season"].max()))],
        "models": {k: {"stub": bool(getattr(m, "IS_STUB", False))} for k, m in MODULES.items()},
        "predictions": None if db is None else {
            "season": season_str(int(db[1]["season"])), "built_at": db[1].get("built_at"),
            "players": int(db[1].get("players", 0)), "model_versions": json.loads(db[1].get("model_versions", "{}"))}}
