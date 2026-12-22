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

`forecast(player_id, as_of)` (step 2) finds past players who looked like him at the same age and
moves his current numbers along their next 5 years, see the docstring of `forecast`.

Run: python -m src.tools.career_forecast  -> data/processed/career_trajectories.parquet
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON, PROCESSED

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

K_ANALOGS = 30
MIN_ANALOGS = 15
AGE_WINDOW, AGE_WINDOW_WIDE = 1, 2
MAX_AGE = 40  # age on Feb 1; no forecast for seasons beyond it
FULL_SEASON_GAMES = 82
QUANTILES = (0.1, 0.5, 0.9)
# block weights of the distance; each block has total weight 1, whatever its number of columns
DEFAULT_WEIGHTS = {"style": 1.0, "bpm": 1.0, "minutes": 1.0}
DEFENSIVE_ARCHETYPES = {"Rim-running big", "Traditional big", "3-and-D wing", "Energy wing"}
# output name -> trajectory column; the forecast is conditional on playing in that season
SHOWN = {"bpm": "bpm", "mpg": "mpg", "pts": "pts_pg", "reb": "reb_pg", "ast": "ast_pg",
         "dbpm": "dbpm", "blk": "blk_pg", "stl": "stl_pg"}
TOTALS = ["g", "gs", "mp", "vorp", "ws"]  # scaled to an 82-game pace in the live season
RATES = ["mpg", "pts_pg", "reb_pg", "ast_pg", "stl_pg", "blk_pg", "bpm", "obpm", "dbpm"]


def _career_cols() -> list[str]:
    from src.models import m1_similarity as m1
    return list(m1.CAREER_COLS)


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


@lru_cache(maxsize=None)
def _pool(as_of: int) -> dict:
    """Analog pool at as_of: trajectories(<= LAST_KNOWN) with >= 250 base minutes, and its distance matrix."""
    known = min(as_of, LAST_KNOWN)
    bref = data.bref_season()
    bref = bref[bref["season"] <= known]
    pool = trajectories(known)
    pool = pool[pool["mp"] >= MIN_MP_BPM].reset_index(drop=True)
    style_rows = bref.set_index(["bref_id", "season"]).loc[list(zip(pool["bref_id"], pool["season"])),
                                                           _career_cols()]
    space = _style_space(as_of)
    style = space.transform(style_rows.astype(float).reset_index(drop=True))
    pool["min_share"] = pool["mp"] / (pool["season"].map(_season_games(bref)) * 48)
    raw = {"style": style, "bpm": pool[["bpm"]].to_numpy(float), "minutes": pool[["min_share"]].to_numpy(float)}
    mean = {b: np.nanmean(v, axis=0) for b, v in raw.items()}
    std = {b: np.nanstd(v, axis=0) for b, v in raw.items()}
    z = {b: np.nan_to_num((v - mean[b]) / std[b]) for b, v in raw.items()}
    return {"rows": pool, "z": z, "mean": mean, "std": std, "space": space}


def _live_factor(bref_live: pd.DataFrame) -> pd.Series:
    """82 / games the team has played so far, per bref_id (as M2): the most games of any one-team player
    of the team; a traded player gets the season median. Never below 1."""
    one = bref_live[~bref_live["traded"]]
    team_games = one.groupby("team")["g"].max()
    games = bref_live["team"].map(team_games).where(~bref_live["traded"], team_games.median())
    return (FULL_SEASON_GAMES / games).clip(lower=1).set_axis(bref_live["bref_id"])


@lru_cache(maxsize=None)
def _bref_id(player_id: int) -> str:
    m = data.bref_to_player_id()
    hit = m.loc[m["player_id"] == player_id, "bref_id"]
    if hit.empty:
        raise data.PlayerNotFound(player_id)
    return str(hit.iloc[0])


def player_base(player_id: int, as_of: int = LIVE_SEASON) -> dict:
    """The player's current profile: his seasons as_of-1 and as_of, blended by minutes played.

    A live-season row first gets its totals (g, gs, mp, vorp, ws) scaled to an 82-game pace; the blend
    weights are the ACTUAL minutes of each season, so a partial live season counts for what was played."""
    bid = _bref_id(player_id)
    bref = data.bref_season()
    rows = bref[(bref["bref_id"] == bid) & (bref["season"] <= as_of) & (bref["season"] >= as_of - 1)
                & (bref["g"] >= 1)].sort_values("season")
    if rows.empty:
        raise data.PlayerNotFound((player_id, as_of))
    stats = _season_stats(rows).set_index("season")
    cols = _career_cols()
    style = rows.set_index("season")[cols].astype(float)
    games = _season_games(bref[bref["season"] <= as_of])
    w = stats["mp"].to_numpy(float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    if LIVE_SEASON in stats.index:
        f = float(_live_factor(bref[bref["season"] == LIVE_SEASON]).get(bid, 1.0))
        stats.loc[LIVE_SEASON, TOTALS] = stats.loc[LIVE_SEASON, TOTALS] * f
    else:
        f = None
    share = stats["mp"] / (stats.index.map(games).to_numpy(float) * 48)

    def blend(v):
        v = np.asarray(v, float)
        ok = ~np.isnan(v)
        return float(np.average(v[ok], weights=w[ok])) if ok.any() and w[ok].sum() > 0 else float("nan")

    last = int(stats.index.max())
    cur = {c: blend(stats[c]) for c in RATES + TOTALS}
    cur.update(bref_id=bid, name=str(rows["name_bref"].iloc[-1]), seasons=[int(s) for s in stats.index],
               weights=[round(float(x), 3) for x in w], live_factor=f,
               age=float(stats.loc[last, "age"]) + (as_of - last), min_share=blend(share),
               style=np.array([blend(style[c]) for c in cols]), mp_actual=float(rows["mp"].sum()))
    return cur


def _wquantile(v: np.ndarray, w: np.ndarray, qs=QUANTILES) -> list[float]:
    o = np.argsort(v)
    v, w = v[o], w[o]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return [float(np.interp(q, cdf, v)) for q in qs]


@lru_cache(maxsize=None)
def _archetypes() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "features.parquet", columns=["player_id", "season", "archetype"])


def _role(player_id: int, as_of: int, cur: dict) -> tuple[str, str | None]:
    name = None
    try:
        feats = _archetypes()
        hit = feats[(feats["player_id"] == player_id) & (feats["season"] <= as_of)].dropna(subset=["archetype"])
        if not hit.empty:
            from src.models import m1_similarity as m1
            name = m1.archetype_names().get(int(hit.sort_values("season")["archetype"].iloc[-1]))
    except Exception:  # no features / no M1 artifact: the DBPM-OBPM rule alone
        name = None
    defensive = name in DEFENSIVE_ARCHETYPES or (cur["dbpm"] - cur["obpm"] >= 1)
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


def find_analogs(cur: dict, as_of: int, k: int = K_ANALOGS, weights: dict | None = None,
                 exclude: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """k nearest pool rows (one season per analog player), age filter applied before ranking."""
    p = _pool(as_of)
    rows, z = p["rows"], p["z"]
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    flags = []
    x = {"style": p["space"].transform(pd.DataFrame([cur["style"]], columns=_career_cols())),
         "bpm": np.array([[cur["bpm"]]]), "minutes": np.array([[cur["min_share"]]])}
    d2 = np.zeros(len(rows))
    for b, zb in z.items():
        xb = np.nan_to_num((x[b] - p["mean"][b]) / p["std"][b])
        d2 += weights[b] * ((zb - xb) ** 2).sum(axis=1) / zb.shape[1]
    d = np.sqrt(d2)
    other = (rows["bref_id"] != exclude).to_numpy()
    for window in (AGE_WINDOW, AGE_WINDOW_WIDE):
        ok = other & ((rows["age"] - cur["age"]).abs() <= window).to_numpy()
        if rows.loc[ok, "bref_id"].nunique() >= MIN_ANALOGS:
            break
    if window > AGE_WINDOW:
        flags.append("few_analogs")
    cand = rows[ok].assign(dist=d[ok]).sort_values("dist")
    cand = cand.drop_duplicates("bref_id").head(k)  # the closest season of each analog player
    return cand.assign(w=1 / (1 + cand["dist"])), flags


def forecast(player_id: int, as_of: int = LIVE_SEASON, k: int = K_ANALOGS,
             weights: dict | None = None) -> dict:
    """5-year career forecast from analogs.

    - Player: seasons as_of-1 and as_of blended by minutes (live season scaled to 82 games first).
    - Analogs: trajectories(<= as_of) base seasons with >= 250 min, the player excluded, |age diff| <= 1
      (<= 2 and flag "few_analogs" if fewer than 15 players); Euclidean distance over the standardized
      [style PCA, BPM, minutes share] blocks, each block weight 1; the k nearest, one season per player,
      weight 1/(1+d).
    - Year h: p_in_league = weighted share of analogs in the league at s+h. Stats = the player's current
      value + each in-league analog's change from its base season to s+h; weighted P10/P50/P90, so they are
      conditional on playing. `bpm_rule` is unconditional: out of the league or < 250 min counts as -2.0.
    - Years past age 40 are not forecast (flag "age_cap"). Salary is M3's fair share of the player's latest
      season, flat for 5 years (flag "salary_flat").
    """
    cur = player_base(player_id, as_of)
    flags: list[str] = []
    if as_of == LIVE_SEASON and LIVE_SEASON in cur["seasons"]:
        flags.append("live_season_scaled")
    if cur["mp_actual"] < MIN_MP_BPM:
        flags.append("low_minutes")
    role, arch = _role(player_id, as_of, cur)
    share = _salary(player_id, as_of)
    usd = None if share is None else share * data.cap_now()
    flags.append("salary_flat" if share is not None else "no_salary")
    current = {"seasons": cur["seasons"], "weights": cur["weights"], "live_factor": cur["live_factor"],
               "age": cur["age"], "archetype": arch, "g": cur["g"], "mp": cur["mp"],
               "min_share": cur["min_share"], "obpm": cur["obpm"],
               **{name: cur[col] for name, col in SHOWN.items()},
               "salary_share": share, "salary_usd": usd}
    out = {"player_id": int(player_id), "as_of": int(as_of), "age_now": cur["age"], "role": role,
           "current": current, "years": [], "analogs": [], "flags": flags}
    if cur["age"] + 1 > MAX_AGE:
        flags.append("age_cap")
        return out

    an, more = find_analogs(cur, as_of, k=k, weights=weights, exclude=cur["bref_id"])
    flags.extend(more)
    w = an["w"].to_numpy()
    for h in range(1, HORIZON + 1):
        age = cur["age"] + h
        if age > MAX_AGE:
            flags.append("age_cap")
            break
        inl = an[f"in_league_h{h}"].to_numpy() == 1
        year = {"year": h, "season": int(as_of + h), "age": age,
                "p_in_league": float(w[inl].sum() / w.sum())}
        for name, col in SHOWN.items():
            if not inl.any():
                year[name] = None
                continue
            v = cur[col] + (an[f"{col}_h{h}"] - an[col]).to_numpy()[inl]
            ok = ~np.isnan(v)
            q = _wquantile(v[ok], w[inl][ok]) if ok.any() else None
            if q is not None and name != "bpm" and name != "dbpm":
                q = [min(max(x, 0.0), 48.0) if name == "mpg" else max(x, 0.0) for x in q]
            year[name] = q
        played = inl & (an[f"mp_h{h}"].to_numpy() >= MIN_MP_BPM)
        rule = np.where(played, cur["bpm"] + (an[f"bpm_h{h}"] - an["bpm"]).to_numpy(), REPLACEMENT_BPM)
        year["bpm_rule"] = _wquantile(rule, w)
        year["salary_share"] = None if share is None else [share] * 3
        year["salary_usd"] = None if usd is None else [usd] * 3
        out["years"].append(year)
    out["analogs"] = [{"bref_id": r.bref_id, "name": r.name, "season": int(r.season), "age": float(r.age),
                       "sim": float(r.w)} for r in an.itertuples()]
    return out


def clear_caches() -> None:
    for f in (_built, _style_space, _pool, _bref_id, _salary, _archetypes):
        f.cache_clear()


def main() -> None:
    table = build(data.bref_season())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT_PATH, index=False)
    print(f"{len(table)} rows, {table['bref_id'].nunique()} players, "
          f"seasons {table['season'].min()}-{table['season'].max()} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
