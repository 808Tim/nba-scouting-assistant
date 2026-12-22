"""Career forecast, step 1: B-Ref trajectory table. Owner: role A.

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


def main() -> None:
    table = build(data.bref_season())
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT_PATH, index=False)
    print(f"{len(table)} rows, {table['bref_id'].nunique()} players, "
          f"seasons {table['season'].min()}-{table['season'].max()} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
