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


REGULAR_MIN_MPG = 15      # defense/offense rankings: regular players only, small samples make BPM noisy
REGULAR_MIN_GP_SHARE = 0.3  # ... and at least 30% of the most games anyone has played this season
STRONG_Z = 0.5            # specialty: a side is a strength at 0.5 SD above the rotation players' mean
TWO_WAY_RATIO = 0.4       # ... both sides strong and the weaker at least 40% of the stronger: two-way


@lru_cache(maxsize=None)
def _bpm_norms(season: int) -> tuple[float, float, float, float]:
    """Mean and SD of OBPM and DBPM among the season's rotation players (15+ minutes a game)."""
    ps = data.player_seasons()
    r = ps[(ps["season"] == season) & (ps["mpg"] >= REGULAR_MIN_MPG)]
    return (float(r["br_obpm"].mean()), float(r["br_obpm"].std()),
            float(r["br_dbpm"].mean()), float(r["br_dbpm"].std()))


def specialty(obpm: float | None, dbpm: float | None, season: int = LIVE_SEASON) -> str | None:
    """What a player is good at, against the league that season: 'offense', 'defense', 'two-way'
    (both strong, neither far behind the other), or None when neither side stands out. OBPM and DBPM are compared as
    z-scores, since OBPM spreads about twice as wide as DBPM."""
    if obpm is None or dbpm is None or pd.isna(obpm) or pd.isna(dbpm):
        return None
    mo, so, md, sd = _bpm_norms(season)
    zo, zd = (obpm - mo) / so, (dbpm - md) / sd
    if zo >= STRONG_Z and zd >= STRONG_Z and min(zo, zd) >= TWO_WAY_RATIO * max(zo, zd):
        return "two-way"
    if zd >= STRONG_Z and zd > zo:
        return "defense"
    if zo >= STRONG_Z and zo > zd:
        return "offense"
    return None


def _card(r: pd.Series) -> dict:
    """Compact player-season summary used across endpoints, with the defensive numbers and the specialty."""
    gp = r["gp"] or np.nan
    defl, cont = r.get("hustle_deflections"), r.get("hustle_contested_shots")
    return {
        "player_id": int(r["player_id"]), "name": r["player_name"], "season": int(r["season"]),
        "season_str": season_str(int(r["season"])), "team": r["team_abbreviation"],
        "team_id": r["team_id"], "position": r["position"],  # traded players: the last team
        "age": r["age_feb1"], "gp": r["gp"], "mpg": r["mpg"], "ppg": r["pts"] / gp, "rpg": r["reb"] / gp,
        "apg": r["ast"] / gp, "bpm": r["br_bpm"], "ws": r["br_ws"], "salary": r["salary"],
        "salary_share": r["salary_pct_cap"],
        "obpm": r.get("br_obpm"), "dbpm": r.get("br_dbpm"), "spg": r["stl"] / gp, "bpg": r["blk"] / gp,
        "deflections_pg": None if pd.isna(defl) else defl / gp, "contests_pg": None if pd.isna(cont) else cont / gp,
        "specialty": specialty(r.get("br_obpm"), r.get("br_dbpm"), int(r["season"])),
        # specialty profile: shooting / creation for attackers, activity / rates for defenders
        "ts_pct": _nz(r.get("br_ts_percent")), "usg_pct": _nz(r.get("br_usg_percent")),
        "fg3_pct": _nz(r.get("br_x3p_percent")), "fg3a_pg": r["fg3_a"] / gp, "ast_pct": _nz(r.get("br_ast_percent")),
        "tov_pg": r["tov"] / gp, "stl_pct": _nz(r.get("br_stl_percent")), "blk_pct": _nz(r.get("br_blk_percent")),
        "drb_pct": _nz(r.get("br_drb_percent")),
    }


def _nz(v):
    return None if v is None or pd.isna(v) else float(v)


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
    Salaries in USD. sort: value | potential | bpm | salary | fair_gap | defense (DBPM) | offense (OBPM);
    defense and offense rank regular players only."""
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

    if sort in ("defense", "offense"):
        rows = rows[(rows["mpg"] >= REGULAR_MIN_MPG) & (rows["gp"] >= REGULAR_MIN_GP_SHARE * rows["gp"].max())]
    key, asc = {"value": ("vi", False), "potential": ("bpm_t2", False), "bpm": ("br_bpm", False),
                "salary": ("salary", True), "fair_gap": ("gap_usd", True), "defense": ("br_dbpm", False), "offense": ("br_obpm", False)}[sort]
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


# ---------------------------------------------------------------- forecasts

FAIR_K = 25  # live-season players compared to price one season of forecast production


@lru_cache(maxsize=1)
def _fair_ref() -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Live-season regulars: (BPM, minutes per game) scaled to unit SD, the SDs, and M3's fair share."""
    t = _season_table(LIVE_SEASON)
    if t is None:
        return None
    ps = data.player_seasons()
    r = ps[ps["season"] == LIVE_SEASON].set_index("player_id")[["br_bpm", "mpg", "gp"]].join(t["fair_share"], how="inner")
    r = r.dropna()
    r = r[(r["mpg"] >= 10) & (r["gp"] >= REGULAR_MIN_GP_SHARE * r["gp"].max())]
    x = r[["br_bpm", "mpg"]].to_numpy(float)
    sd = x.std(axis=0)
    return x / sd, sd, r["fair_share"].to_numpy(float)


def fair_share_for(bpm: float, mpg: float) -> float | None:
    """What M3 pays this season for production like (BPM, minutes): the median fair share of cap of
    the FAIR_K live-season regulars closest in BPM and minutes."""
    ref = _fair_ref()
    if ref is None or bpm is None or mpg is None:
        return None
    x, sd, y = ref
    d = ((x - np.array([bpm, mpg]) / sd) ** 2).sum(axis=1)
    return float(np.median(y[np.argsort(d)[:FAIR_K]]))


def forecast(player_id: int) -> dict:
    """Next five seasons of a current player from career analogs (career_forecast, role A).

    Salary per season (here, not in role A's tool, which holds the current fair salary flat): his
    current M3 fair share, moved by how much more or less M3 pays for that year's forecast BPM and
    minutes than for his current ones (fair_share_for), at today's cap; P10/P50/P90 from the BPM and
    minutes triples. Flag "salary_from_production" replaces "salary_flat"."""
    res = career_forecast.forecast(player_id)
    p = data.players()
    hit = p.loc[p["player_id"] == player_id, "name"]
    res["name"] = hit.iloc[0] if len(hit) else None
    # specialty of his latest season (as on his page): decides which stats the forecast shows
    res["specialty"] = _card(data.row(player_id, season_of(player_id)))["specialty"]
    cur, share0 = res["current"], res["current"].get("salary_share")
    g0 = fair_share_for(cur.get("bpm"), cur.get("mpg"))
    if share0 is not None and g0 is not None and res["years"]:
        floor = float(_fair_ref()[2].min())
        cap = data.cap_now()
        for y in res["years"]:
            if not y.get("bpm") or not y.get("mpg"):
                continue
            qs = sorted(max(floor, share0 + fair_share_for(b, m) - g0) for b, m in zip(y["bpm"], y["mpg"]))
            y["salary_share"] = qs
            y["salary_usd"] = [q * cap for q in qs]
        res["flags"] = ["salary_from_production" if f == "salary_flat" else f for f in res["flags"]]
    return jsonable(res)


PICK_STATS = {"mpg": "mpg", "pts": "pts_pg", "reb": "reb_pg", "ast": "ast_pg", "stl": "stl_pg", "blk": "blk_pg"}


def pick_years(pick: int) -> list[dict]:
    """Years 1-5 of players drafted within 5 picks of `pick` (role A's peers and rules, per year).

    Year h = season draft_year + h - 1, over the drafts whose year h is completed. Never-played picks
    and players out of the league count as busts: BPM -2.0, salary 0. p_in_league / p_rotation /
    p_starter as in pick_expectations. bpm_rule: P10/P50/P90 over everyone (role A's rule);
    bpm: over those with 250+ minutes that season ("if he plays a regular role", as in the career
    forecast). Box stats: P10/P50/P90 over those who played that season ("if he plays"). Salary: share of that season's cap, everyone (0 if no NBA
    salary), drafts with cap data only, then at today's cap."""
    cf = career_forecast
    last = LIVE_SEASON - 1
    d = cf.draft_list()
    peers = d[(d["pick"] - pick).abs() <= cf.PICK_WINDOW]
    bref = data.bref_season()
    stats = cf._season_stats(bref).set_index(["bref_id", "season"])
    games = cf._season_games(bref)
    sal = cf._salary_table()
    caps = data._cap_map()
    cap = data.cap_now()
    pct3 = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])] if len(v) else None  # noqa: E731
    years = []
    for h in range(1, cf.HORIZON + 1):
        c = peers[peers["draft_year"] + h - 1 <= last]
        if c.empty:
            break
        season = c["draft_year"] + h - 1
        row = stats.reindex(pd.MultiIndex.from_arrays([c["bref_id"], season]))
        g = row["g"].fillna(0).to_numpy()
        inl = g >= 1
        full = 41 * season.map(games).fillna(cf.FULL_SEASON_GAMES).to_numpy() / cf.FULL_SEASON_GAMES
        y = {"year": h, "n_peers": int(len(c)), "cohorts": [int(c["draft_year"].min()), int(c["draft_year"].max())],
             "p_in_league": float(inl.mean()),
             "p_rotation": float(((g >= full) & (row["mpg"].fillna(0).to_numpy() >= cf.ROTATION_MPG)).mean()),
             "p_starter": float(((g >= full) & (row["gs"].fillna(0).to_numpy() >= 0.5 * g)).mean()),
             "bpm_rule": pct3(np.where(inl, row["bpm_rule"].to_numpy(float), cf.REPLACEMENT_BPM))}
        regular = inl & (row["mp"].fillna(0).to_numpy() >= cf.MIN_MP_BPM)
        y["n_regular"] = int(regular.sum())
        b = row["bpm"].to_numpy(float)[regular]
        y["bpm"] = pct3(b[~np.isnan(b)])
        for name, col in PICK_STATS.items():
            v = row[col].to_numpy(float)[inl]
            y[name] = pct3(v[~np.isnan(v)])
        has_cap = season.isin(caps.keys()).to_numpy()
        dollars = sal.reindex(pd.MultiIndex.from_arrays([c["bref_id"], season])).fillna(0).to_numpy()
        shares = dollars[has_cap] / season[has_cap].map(caps).to_numpy(float)
        y["n_salary_peers"] = int(has_cap.sum())
        y["salary_share"] = pct3(shares)
        y["salary_usd"] = None if y["salary_share"] is None else [v * cap for v in y["salary_share"]]
        years.append(y)
    return years


def pick(pick: int) -> dict:
    """What players drafted within 5 picks of `pick` did by year 3 (no verdict), and year by year."""
    res = career_forecast.pick_expectations(pick)
    share = res.get("salary_share_y4_5")
    res["salary_usd_y4_5"] = None if share is None else [v * data.cap_now() for v in share]  # at today's cap
    res["years"] = pick_years(int(pick))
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
