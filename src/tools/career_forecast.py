"""Career forecast: B-Ref trajectory table (step 1) and analog forecast (step 2). Owner: role A.

One row per (bref_id, season s), seasons 2000 onwards. For h = 1..5 the columns `<stat>_h<h>`
hold what the same player did in season s+h:

- `in_league_h`: 1 if he has a B-Ref row with at least 1 game in s+h, else 0;
- g, gs, mp, mpg, pts/reb/ast/stl/blk per game, bpm, obpm, dbpm, vorp, ws, age: NaN if no row;
- `bpm_rule_h` = bpm if mp >= 250, else -2.0 (replacement level); -2.0 if no row.

A future season is truth only once it is completed: s+h <= LIVE_SEASON - 1. For later seasons
every future column, `in_league` included, is NaN ("unknown", not "left the league").
The live season is never used as a future truth.

`trajectories(as_of)` is the analog pool: base seasons whose full 5-year future is known at the
end of season `as_of` (s + 5 <= as_of). It rebuilds the table from seasons <= as_of only, so it
cannot see anything after as_of.

`pick_expectations(pick, as_of)` (step 4) gives year-3 outcomes of every player drafted within 5 picks.

`forecast(player_id, as_of)` (step 2) finds past players who looked like him at the same age and
moves his current numbers along their next 5 years, see the docstring of `forecast`.

Run: python -m src.tools.career_forecast  -> data/processed/career_trajectories.parquet
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data
from src.config import INTERIM, LIVE_SEASON, PROCESSED, RAW

HORIZON = 5
LAST_KNOWN = LIVE_SEASON - 1  # last completed season, the latest usable future truth
MIN_MP_BPM = 250
REPLACEMENT_BPM = data.REPLACEMENT_BPM
OUT_PATH = PROCESSED / "career_trajectories.parquet"

FUTURE_STATS = ["g", "gs", "mp", "mpg", "pts_pg", "reb_pg", "ast_pg", "stl_pg", "blk_pg",
                "bpm", "obpm", "dbpm", "vorp", "ws", "age"]
FUTURE_COLS = ["in_league", *FUTURE_STATS, "bpm_rule"]


def _season_stats(bref: pd.DataFrame) -> pd.DataFrame:
    """Per-season values used both as base columns and as futures."""
    s = bref[bref["g"] >= 1]
    g = s["g"].astype(float)
    out = pd.DataFrame({
        "bref_id": s["bref_id"], "season": s["season"].astype(int),
        "g": g, "gs": s["gs"], "mp": s["mp"], "mpg": s["mp"] / g,
        "pts_pg": s["pts"] / g, "reb_pg": s["trb"] / g, "ast_pg": s["ast"] / g,
        "stl_pg": s["stl"] / g, "blk_pg": s["blk"] / g,
        "bpm": s["bpm"], "obpm": s["obpm"], "dbpm": s["dbpm"], "vorp": s["vorp"],
        "ws": s["ws"], "age": s["age"],
    })
    out["bpm_rule"] = np.where(out["mp"] >= MIN_MP_BPM, out["bpm"], REPLACEMENT_BPM)
    return out.reset_index(drop=True)


def build(bref: pd.DataFrame, last_known: int = LAST_KNOWN) -> pd.DataFrame:
    """Trajectory table from B-Ref season rows; futures after `last_known` are NaN."""
    if last_known > LAST_KNOWN:
        raise ValueError(f"last_known={last_known} is after the last completed season {LAST_KNOWN}")
    stats = _season_stats(bref)
    if stats.duplicated(["bref_id", "season"]).any():
        raise ValueError("bref_season must have one row per (bref_id, season)")

    names = bref.drop_duplicates("bref_id").set_index("bref_id")["name_bref"]
    base = stats.copy()
    base.insert(1, "name", base["bref_id"].map(names))
    ids = data.bref_to_player_id().set_index("bref_id")["player_id"]
    base.insert(1, "player_id", base["bref_id"].map(ids).astype("Int64"))

    truth = stats[stats["season"] <= last_known].set_index(["bref_id", "season"])
    for h in range(1, HORIZON + 1):
        target = base["season"] + h
        key = pd.MultiIndex.from_arrays([base["bref_id"], target])
        fut = truth.reindex(key)
        present = fut["g"].notna().to_numpy()
        known = (target <= last_known).to_numpy()
        cols = {"in_league": np.where(known, present.astype(float), np.nan)}
        for c in FUTURE_STATS:
            cols[c] = fut[c].to_numpy()
        cols["bpm_rule"] = np.where(known, np.where(present, fut["bpm_rule"], REPLACEMENT_BPM), np.nan)
        for c in FUTURE_COLS:
            base[f"{c}_h{h}"] = cols[c]
    base["last_known"] = last_known
    return base.sort_values(["season", "bref_id"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def _built(as_of: int) -> pd.DataFrame:
    bref = data.bref_season()
    return build(bref[bref["season"] <= as_of], last_known=as_of)


def trajectories(as_of: int) -> pd.DataFrame:
    """Analog pool at the end of season `as_of`: base seasons with s + 5 <= as_of.

    Built from seasons <= as_of only, so no value from a later season can appear.
    """
    if as_of > LAST_KNOWN:
        raise ValueError(f"as_of={as_of}: futures are known only up to {LAST_KNOWN}")
    t = _built(as_of)
    return t[t["season"] + HORIZON <= as_of].reset_index(drop=True).copy()


# ---------------------------------------------------------------- step 2: analogs and forecast

# Frozen in step 3 after tuning on the dev as-of years 2008-2010 (reports/career_forecast_backtest.md): the best
# of 162 grid points (k=50, weights 0.5/2/2, blended analog base) beat these defaults by 0.008 MAE, 95% CI by player
# [-0.005, 0.021], within noise, so the defaults are kept.
K_ANALOGS = 30
DEFAULT_WEIGHTS = {"style": 1.0, "bpm": 1.0, "minutes": 1.0}  # block weights; each block has total weight 1
ANALOG_BLEND = False  # analog base: its season s alone (False) or s-1 and s blended like the player (True)

MIN_ANALOGS = 15
MIN_SURVIVORS = 5
AGE_WINDOW, AGE_WINDOW_WIDE = 1, 2
MAX_AGE = 40  # age on Feb 1; no forecast for seasons beyond it
FULL_SEASON_GAMES = 82
QUANTILES = (0.1, 0.5, 0.9)
BLOCKS = ("style", "bpm", "minutes")
DEFENSIVE_ARCHETYPES = {"Rim-running big", "Traditional big", "3-and-D wing", "Energy wing"}
# output name -> trajectory column. Shown triples are conditional on a regular role in that season
# (>= 250 minutes): "if he plays a regular role".
SHOWN = {"bpm": "bpm", "mpg": "mpg", "pts": "pts_pg", "reb": "reb_pg", "ast": "ast_pg",
         "dbpm": "dbpm", "blk": "blk_pg", "stl": "stl_pg"}
TOTALS = ["g", "gs", "mp", "vorp", "ws"]  # scaled to an 82-game pace in the live season
RATES = ["mpg", "pts_pg", "reb_pg", "ast_pg", "stl_pg", "blk_pg", "bpm", "obpm", "dbpm"]


def _career_cols() -> list[str]:
    from src.models import m1_similarity as m1
    return list(m1.CAREER_COLS)


def _profile_cols() -> list[str]:
    return RATES + TOTALS + ["min_share"] + _career_cols()


@lru_cache(maxsize=None)
def _style_space(as_of: int):
    """Scaler + PCA over m1.CAREER_COLS fitted on B-Ref seasons <= as_of (>= 250 min).

    Reuses M1's served career space when M1 fitted it on seasons <= as_of; otherwise refits the
    same pipeline (median impute, standardize, PCA 90%) on seasons <= as_of only."""
    from src.models import m1_similarity as m1
    if as_of >= 2018:  # M1's career space ends in 2018-19 by design; check the served version
        try:
            model = m1._model()
            if model["fit_seasons"][1] <= as_of:
                return model["career"]
        except Exception:  # no M1 artifact: refit below
            pass
    bref = data.bref_season()
    rows = bref[(bref["season"] <= as_of) & (bref["mp"] >= MIN_MP_BPM)]
    return m1._preprocessor().fit(rows[_career_cols()].astype(float))


def _season_games(bref: pd.DataFrame) -> pd.Series:
    """Games of a full team season, per season (82, 66 in 2011-12, 72-74 in the COVID seasons)."""
    g = bref[~bref["traded"]].groupby("season")["g"].max()
    if LIVE_SEASON in g.index:
        g[LIVE_SEASON] = FULL_SEASON_GAMES  # live totals are scaled to a full season first
    return g


def _live_factor(bref_live: pd.DataFrame) -> pd.Series:
    """82 / games the team has played so far, per bref_id (as M2): the most games of any one-team player
    of the team; a traded player gets the season median. Never below 1."""
    one = bref_live[~bref_live["traded"]]
    team_games = one.groupby("team")["g"].max()
    games = bref_live["team"].map(team_games).where(~bref_live["traded"], team_games.median())
    return (FULL_SEASON_GAMES / games).clip(lower=1).set_axis(bref_live["bref_id"])


def _season_frame(bref: pd.DataFrame) -> pd.DataFrame:
    """One profile row per played season: rates, totals and minutes share (live season scaled to 82
    games), style columns, and the blend weight = minutes actually played."""
    st = _season_stats(bref)
    style = bref.loc[bref["g"] >= 1, ["bref_id", "season", *_career_cols()]]
    st = st.merge(style, on=["bref_id", "season"], how="left")
    st["weight"] = st["mp"]
    live = (st["season"] == LIVE_SEASON).to_numpy()
    if live.any():
        f = st.loc[live, "bref_id"].map(_live_factor(bref[bref["season"] == LIVE_SEASON])).fillna(1.0)
        st.loc[live, TOTALS] = st.loc[live, TOTALS].mul(f.to_numpy(), axis=0)
    st["min_share"] = st["mp"] / (st["season"].map(_season_games(bref)) * 48)
    return st.set_index(["bref_id", "season"])


def base_profiles(bref: pd.DataFrame, keys: pd.DataFrame, blend: bool = True) -> pd.DataFrame:
    """Profile of each (bref_id, season) key from `bref` (pass only seasons the caller may see).

    blend=True: seasons s-1 and s, averaged with weights = minutes played (a missing value or season
    is skipped); blend=False: season s alone. `age` is the age in season s, NaN if no usable row."""
    st = _season_frame(bref)
    cols = _profile_cols()
    keys = keys[["bref_id", "season"]].reset_index(drop=True)
    num = np.zeros((len(keys), len(cols)))
    den = np.zeros_like(num)
    age = np.full(len(keys), np.nan)
    mp = np.zeros(len(keys))
    for lag in ((1, 0) if blend else (0,)):  # lag 0 last: its age wins
        part = st.reindex(pd.MultiIndex.from_arrays([keys["bref_id"], keys["season"] - lag]))
        w = part["weight"].to_numpy(float)
        present = ~np.isnan(w)
        w = np.where(present, np.maximum(np.nan_to_num(w), 1e-9), 0.0)
        v = part[cols].to_numpy(float)
        ok = ~np.isnan(v)
        num += np.where(ok, v * w[:, None], 0.0)
        den += np.where(ok, w[:, None], 0.0)
        age = np.where(present, part["age"].to_numpy(float) + lag, age)
        mp += np.where(present, np.nan_to_num(part["weight"].to_numpy(float)), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame(np.where(den > 0, num / den, np.nan), columns=cols)
    out.insert(0, "bref_id", keys["bref_id"].to_numpy())
    out.insert(1, "season", keys["season"].to_numpy())
    out["age"] = age
    out["mp_actual"] = mp
    return out


@lru_cache(maxsize=None)
def _engine(as_of: int, blend: bool = ANALOG_BLEND) -> dict:
    """Analog pool at as_of: trajectories(<= LAST_KNOWN) base seasons with >= 250 minutes, their base
    profiles (single season or blend), standardized distance blocks and futures as arrays."""
    known = min(as_of, LAST_KNOWN)
    bref = data.bref_season()
    bref = bref[bref["season"] <= known]
    pool = trajectories(known)
    pool = pool[pool["mp"] >= MIN_MP_BPM].reset_index(drop=True)
    base = base_profiles(bref, pool, blend=blend)
    space = _style_space(as_of)
    raw = {"style": space.transform(base[_career_cols()]), "bpm": base[["bpm"]].to_numpy(float),
           "minutes": base[["min_share"]].to_numpy(float)}
    mean = {b: np.nanmean(v, axis=0) for b, v in raw.items()}
    std = {b: np.nanstd(v, axis=0) for b, v in raw.items()}
    z = {b: np.nan_to_num((v - mean[b]) / std[b]) for b, v in raw.items()}
    hs = range(1, HORIZON + 1)
    fut = {c: pool[[f"{c}_h{h}" for h in hs]].to_numpy(float)
           for c in ["in_league", "mp", "bpm_rule", *SHOWN.values()]}
    delta = {c: fut[c] - base[c].to_numpy(float)[:, None] for c in SHOWN.values()}
    codes, uniq = pd.factorize(pool["bref_id"])
    return {"rows": pool[["bref_id", "name", "season", "age"]], "age": pool["age"].to_numpy(float),
            "code": codes, "code_of": {b: i for i, b in enumerate(uniq)}, "space": space, "z": z,
            "mean": mean, "std": std, "fut": fut, "delta": delta}


def block_d2(eng: dict, prof: pd.DataFrame) -> dict[str, np.ndarray]:
    """Mean squared standardized difference per block, players x pool."""
    x = {"style": eng["space"].transform(prof[_career_cols()]), "bpm": prof[["bpm"]].to_numpy(float),
         "minutes": prof[["min_share"]].to_numpy(float)}
    out = {}
    for b in BLOCKS:
        xb = np.nan_to_num((x[b] - eng["mean"][b]) / eng["std"][b])
        zb = eng["z"][b]
        d2 = (xb ** 2).sum(1)[:, None] + (zb ** 2).sum(1)[None, :] - 2 * xb @ zb.T
        out[b] = np.maximum(d2, 0.0) / zb.shape[1]
    return out


def distances(d2: dict[str, np.ndarray], weights: dict | None = None) -> np.ndarray:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    return np.sqrt(sum(weights[b] * d2[b] for b in BLOCKS))


def select(eng: dict, d: np.ndarray, age: float, bref_id: str | None, k: int) -> tuple[np.ndarray, np.ndarray, list]:
    """k nearest pool rows for one player (distances d over the pool): the player excluded, |age diff| <= 1
    (<= 2 and flag "few_analogs" if fewer than 15 players), one season per analog player."""
    own = eng["code_of"].get(bref_id, -1)
    other = eng["code"] != own
    flags = []
    for window in (AGE_WINDOW, AGE_WINDOW_WIDE):
        ok = other & (np.abs(eng["age"] - age) <= window)
        if len(np.unique(eng["code"][ok])) >= MIN_ANALOGS:
            break
    if window > AGE_WINDOW:
        flags.append("few_analogs")
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(d[idx], kind="stable")]
    _, first = np.unique(eng["code"][order], return_index=True)
    top = order[np.sort(first)][:k]
    return top, 1.0 / (1.0 + d[top]), flags


def _wquantile(v: np.ndarray, w: np.ndarray, qs=QUANTILES) -> list[float]:
    o = np.argsort(v)
    v, w = v[o], w[o]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(x) for x in np.interp(qs, cdf, v)]


def aggregate(eng: dict, prof: pd.Series, idx: np.ndarray, w: np.ndarray,
              shown: tuple[str, ...] = tuple(SHOWN)) -> tuple[list[dict], list[str]]:
    """Years 1..5 from the analogs idx with weights w; stops at the age cap.

    p_in_league = weighted share of analogs in the league at s+h. bpm_rule (unconditional) = player's BPM
    + analog's BPM change if the analog played >= 250 min at s+h, else -2.0. Shown triples: player's value
    + change, over the analogs with >= 250 min at s+h only (flag "few_survivors" if fewer than 5)."""
    fut, delta = eng["fut"], eng["delta"]
    years, flags = [], []
    for h in range(1, HORIZON + 1):
        age = float(prof["age"]) + h
        if age > MAX_AGE:
            flags.append("age_cap")
            break
        j = h - 1
        inl = fut["in_league"][idx, j] == 1
        surv = inl & (fut["mp"][idx, j] >= MIN_MP_BPM)
        if surv.sum() < MIN_SURVIVORS and "few_survivors" not in flags:
            flags.append("few_survivors")
        year = {"year": h, "age": age, "p_in_league": float(w[inl].sum() / w.sum()),
                "n_survivors": int(surv.sum())}
        for name in shown:
            col = SHOWN[name]
            v = float(prof[col]) + delta[col][idx, j][surv]
            ok = ~np.isnan(v)
            if not ok.any():
                year[name] = None
                continue
            q = _wquantile(v[ok], w[surv][ok])
            if name == "mpg":
                q = [min(max(x, 0.0), 48.0) for x in q]
            elif name not in ("bpm", "dbpm"):
                q = [max(x, 0.0) for x in q]
            year[name] = q
        moved = float(prof["bpm"]) + delta["bpm"][idx, j]
        rule = np.where(surv & ~np.isnan(moved), moved, REPLACEMENT_BPM)
        year["bpm_rule"] = _wquantile(rule, w)
        years.append(year)
    return years, flags


@lru_cache(maxsize=None)
def _bref_id(player_id: int) -> str:
    m = data.bref_to_player_id()
    hit = m.loc[m["player_id"] == player_id, "bref_id"]
    if hit.empty:
        raise data.PlayerNotFound(player_id)
    return str(hit.iloc[0])


def player_base(player_id: int, as_of: int = LIVE_SEASON) -> dict:
    """The player's current profile: seasons as_of-1 and as_of blended by minutes actually played; a
    live-season row first gets its totals (g, gs, mp, vorp, ws) scaled to an 82-game pace."""
    bid = _bref_id(player_id)
    bref = data.bref_season()
    bref = bref[bref["season"] <= as_of]
    prof = base_profiles(bref, pd.DataFrame({"bref_id": [bid], "season": [as_of]}), blend=True).iloc[0]
    if np.isnan(prof["age"]):
        raise data.PlayerNotFound((player_id, as_of))
    rows = bref[(bref["bref_id"] == bid) & (bref["season"] >= as_of - 1) & (bref["g"] >= 1)].sort_values("season")
    w = rows["mp"].to_numpy(float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    live = None
    if LIVE_SEASON in rows["season"].to_numpy():
        live = float(_live_factor(bref[bref["season"] == LIVE_SEASON]).get(bid, 1.0))
    return {"profile": prof, "bref_id": bid, "name": str(rows["name_bref"].iloc[-1]),
            "seasons": [int(s) for s in rows["season"]], "weights": [round(float(x), 3) for x in w],
            "live_factor": live}


@lru_cache(maxsize=None)
def _archetypes() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "features.parquet", columns=["player_id", "season", "archetype"])


def _role(player_id: int, as_of: int, prof: pd.Series) -> tuple[str, str | None]:
    name = None
    try:
        feats = _archetypes()
        hit = feats[(feats["player_id"] == player_id) & (feats["season"] <= as_of)].dropna(subset=["archetype"])
        if not hit.empty:
            from src.models import m1_similarity as m1
            name = m1.archetype_names().get(int(hit.sort_values("season")["archetype"].iloc[-1]))
    except Exception:  # no features / no M1 artifact: the DBPM-OBPM rule alone
        name = None
    defensive = name in DEFENSIVE_ARCHETYPES or (prof["dbpm"] - prof["obpm"] >= 1)
    return ("defensive" if defensive else "offensive"), name


@lru_cache(maxsize=4096)
def _salary(player_id: int, as_of: int) -> float | None:
    from src.models import m3_salary
    ps = data.player_seasons()
    seasons = ps.loc[(ps["player_id"] == player_id) & (ps["season"] <= as_of), "season"]
    if seasons.empty:
        return None
    try:
        return float(m3_salary.fair_salary(player_id, int(seasons.max()))["share"])
    except Exception:
        return None


def forecast(player_id: int, as_of: int = LIVE_SEASON, k: int = K_ANALOGS, weights: dict | None = None,
             analog_blend: bool = ANALOG_BLEND) -> dict:
    """5-year career forecast from analogs.

    - Player: seasons as_of-1 and as_of blended by minutes (live season scaled to 82 games first).
    - Analogs: trajectories(<= as_of) base seasons with >= 250 min, the player excluded, |age diff| <= 1
      (<= 2 and flag "few_analogs" if fewer than 15 players); Euclidean distance over the standardized
      [style PCA, BPM, minutes share] blocks with block weights `weights`; the k nearest, one season per
      player, weight 1/(1+d).
    - Year h: p_in_league = weighted share of analogs in the league at s+h. Stat triples = the player's
      value + each analog's change from its base to s+h, weighted P10/P50/P90 over analogs with >= 250 min
      at s+h: they mean "if he plays a regular role (250+ minutes)" (flag "few_survivors" if < 5 such
      analogs). `bpm_rule` is unconditional: out of the league or < 250 min counts as -2.0.
    - Years past age 40 are not forecast (flag "age_cap"). Salary is M3's fair share of the player's latest
      season, flat for 5 years (flag "salary_flat").
    """
    base = player_base(player_id, as_of)
    prof = base["profile"]
    flags: list[str] = []
    if base["live_factor"] is not None:
        flags.append("live_season_scaled")
    if prof["mp_actual"] < MIN_MP_BPM:
        flags.append("low_minutes")
    role, arch = _role(player_id, as_of, prof)
    share = _salary(player_id, as_of)
    usd = None if share is None else share * data.cap_now()
    flags.append("salary_flat" if share is not None else "no_salary")
    current = {"seasons": base["seasons"], "weights": base["weights"], "live_factor": base["live_factor"],
               "age": float(prof["age"]), "archetype": arch, "g": float(prof["g"]), "mp": float(prof["mp"]),
               "min_share": float(prof["min_share"]), "obpm": float(prof["obpm"]),
               **{name: float(prof[col]) for name, col in SHOWN.items()},
               "salary_share": share, "salary_usd": usd}
    out = {"player_id": int(player_id), "as_of": int(as_of), "age_now": float(prof["age"]), "role": role,
           "current": current, "years": [], "analogs": [], "flags": flags}
    if prof["age"] + 1 > MAX_AGE:
        flags.append("age_cap")
        return out

    eng = _engine(as_of, analog_blend)
    d = distances(block_d2(eng, prof.to_frame().T.infer_objects()), weights)[0]
    idx, w, more = select(eng, d, float(prof["age"]), base["bref_id"], k)
    years, more2 = aggregate(eng, prof, idx, w)
    flags.extend(more + more2)
    for y in years:
        y["season"] = int(as_of + y["year"])
        y["salary_share"] = None if share is None else [share] * 3
        y["salary_usd"] = None if usd is None else [usd] * 3
    out["years"] = years
    rows = eng["rows"].iloc[idx]
    out["analogs"] = [{"bref_id": r.bref_id, "name": r.name, "season": int(r.season), "age": float(r.age),
                       "sim": float(s)} for r, s in zip(rows.itertuples(), w)]
    return out


# ---------------------------------------------------------------- step 4: draft pick expectations

PICK_WINDOW = 5
FIRST_DRAFT = 2000
MIN_PEERS = 30
ROTATION_MPG = 15
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _surname(name) -> str:
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    words = [w for w in re.sub(r"[^a-z ]", " ", s).split() if w not in SUFFIXES]
    return words[-1] if words else ""


@lru_cache(maxsize=None)
def draft_list() -> pd.DataFrame:
    """Every pick of every NBA draft since 2000 (NBA draft history), played in the NBA or not.

    bref_id: by the NBA id map; else the B-Ref draftee with the same year and pick and the same surname;
    else the same year, same surname, pick within 2 (the two sources number a few 2001-02 picks
    differently). No bref_id = never played an NBA game (counted as a bust). `played` looks at every
    season: use it for the data report only, never inside an as-of computation."""
    d = pd.read_parquet(RAW / "nba_api" / "draft_history.parquet")
    d = d[d["DRAFT_TYPE"] == "Draft"].assign(draft_year=lambda x: x["SEASON"].astype(int))
    d = d[d["draft_year"] >= FIRST_DRAFT].rename(columns={"OVERALL_PICK": "pick", "PERSON_ID": "person_id",
                                                           "PLAYER_NAME": "name"})
    d = d[["draft_year", "pick", "person_id", "name"]].reset_index(drop=True)
    ids = data.bref_to_player_id().set_index("player_id")["bref_id"]
    d["bref_id"] = d["person_id"].map(ids)

    bp = data.bref_players().dropna(subset=["draft_year", "draft_pick"])
    bp = bp[bp["draft_year"] >= FIRST_DRAFT].astype({"draft_year": int, "draft_pick": int})
    bp = bp.assign(surname=bp["name_bref"].map(_surname))
    d["surname"] = d["name"].map(_surname)
    for max_gap in (0, 2):
        free = bp[~bp["bref_id"].isin(set(d["bref_id"].dropna()))]
        for i in d.index[d["bref_id"].isna()]:
            r = d.loc[i]
            hit = free[(free["draft_year"] == r["draft_year"]) & (free["surname"] == r["surname"])
                       & ((free["draft_pick"] - r["pick"]).abs() <= max_gap)]
            if len(hit) == 1:
                d.at[i, "bref_id"] = hit["bref_id"].iat[0]
                free = free.drop(hit.index)
    played = set(data.bref_season().loc[lambda b: b["g"] >= 1, "bref_id"])
    d["played"] = d["bref_id"].isin(played)
    return d.drop(columns="surname")


@lru_cache(maxsize=None)
def _salary_table() -> pd.DataFrame:
    """Salary per (bref_id, season); the same salary listed by two sources is kept once."""
    s = pd.read_parquet(INTERIM / "salary_season_matched.parquet").dropna(subset=["bref_id"])
    return s.groupby(["bref_id", "season"])["salary"].max()


def _draft_outcomes(peers: pd.DataFrame) -> pd.DataFrame:
    """Year-3 (season draft_year + 2) outcomes and year-4/5 salary shares of draftees; no row = bust."""
    bref = data.bref_season()
    stats = _season_stats(bref).set_index(["bref_id", "season"])
    games = _season_games(bref)
    y3 = peers["draft_year"] + 2
    row = stats.reindex(pd.MultiIndex.from_arrays([peers["bref_id"], y3]))
    g = row["g"].fillna(0).to_numpy()
    full = 41 * y3.map(games).fillna(FULL_SEASON_GAMES).to_numpy() / FULL_SEASON_GAMES
    out = peers.copy()
    out["in_league_y3"] = g >= 1
    out["rotation"] = (g >= full) & (row["mpg"].fillna(0).to_numpy() >= ROTATION_MPG)
    out["starter"] = (g >= full) & (row["gs"].fillna(0).to_numpy() >= 0.5 * g)
    out["bpm_y3"] = np.where(g >= 1, row["bpm_rule"].to_numpy(), REPLACEMENT_BPM)
    sal = _salary_table()
    caps = data._cap_map()
    for k in (4, 5):
        season = peers["draft_year"] + k - 1
        dollars = sal.reindex(pd.MultiIndex.from_arrays([peers["bref_id"], season])).fillna(0).to_numpy()
        out[f"share_y{k}"] = dollars / season.map(caps).to_numpy(float)
    return out


def pick_expectations(pick: int, as_of: int = LIVE_SEASON) -> dict:
    """What players drafted near `pick` did in year 3, from every draft since 2000.

    Peers: all picks within +-5 of `pick` in the NBA draft list, players who never played included
    (bust: not in the league, BPM -2.0, salary 0). Only cohorts whose year 3 (season draft_year + 2) is
    completed before as_of: draft_year + 2 <= min(as_of, LIVE_SEASON) - 1.
    - p_in_league_y3: >= 1 game in year 3; p_rotation: >= 41 games (scaled to shortened seasons) and
      >= 15 minutes per game; p_starter: >= 41 games (scaled) and gs >= 0.5 * games.
    - bpm_y3: P10/P50/P90 of BPM in year 3, -2.0 if under 250 minutes or out of the league.
    - salary_share_y4_5: P10/P50/P90 of the mean salary / cap of years 4 and 5 (0 if no salary), for
      cohorts with both seasons completed and cap data (seasons from 2013-14); null if none.
    """
    if isinstance(pick, bool) or int(pick) != pick or not 1 <= pick <= 60:
        raise ValueError(f"pick must be an integer in 1..60, got {pick!r}")
    pick = int(pick)
    last = min(int(as_of), LIVE_SEASON) - 1
    d = draft_list()
    peers = d[((d["pick"] - pick).abs() <= PICK_WINDOW) & (d["draft_year"] + 2 <= last)].reset_index(drop=True)
    flags: list[str] = []
    if peers.empty:
        raise data.PlayerNotFound((pick, as_of, "no completed draft cohorts"))
    o = _draft_outcomes(peers)
    if len(o) < MIN_PEERS:
        flags.append("few_peers")
    first_cap = min(data._cap_map())
    sal = o[(o["draft_year"] + 3 >= first_cap) & (o["draft_year"] + 4 <= last)]
    share = None
    if sal.empty:
        flags.append("no_salary_cohorts")
    else:
        if len(sal) < MIN_PEERS:
            flags.append("few_salary_peers")
        mean = (sal["share_y4"] + sal["share_y5"]) / 2
        share = [float(x) for x in np.percentile(mean, [10, 50, 90])]
    bref = data.bref_season()
    played_by_last = set(bref.loc[(bref["season"] <= last) & (bref["g"] >= 1), "bref_id"])
    return {"pick": pick, "as_of": int(as_of), "n_peers": int(len(o)),
            "n_never_played": int((~o["bref_id"].isin(played_by_last)).sum()),
            "cohorts": [int(o["draft_year"].min()), int(o["draft_year"].max())],
            "p_in_league_y3": float(o["in_league_y3"].mean()), "p_rotation": float(o["rotation"].mean()),
            "p_starter": float(o["starter"].mean()),
            "bpm_y3": [float(x) for x in np.percentile(o["bpm_y3"], [10, 50, 90])],
            "salary_share_y4_5": share, "n_salary_peers": int(len(sal)),
            "salary_cohorts": None if sal.empty else [int(sal["draft_year"].min()), int(sal["draft_year"].max())],
            "flags": flags}


def clear_caches() -> None:
    for f in (_built, _style_space, _engine, _bref_id, _salary, _archetypes, draft_list, _salary_table):
        getattr(f, "cache_clear", lambda: None)()  # a test may have replaced one with a plain function


def main() -> None:
    table = build(data.bref_season())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT_PATH, index=False)
    print(f"{len(table)} rows, {table['bref_id'].nunique()} players, "
          f"seasons {table['season'].min()}-{table['season'].max()} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
