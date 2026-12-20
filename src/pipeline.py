"""Offline trainer: train -> explain -> save (T7.1). Owner: role C (orchestration only).

    python -m src.pipeline               # train M1, M2, M3 (their own train()), then write predictions.sqlite
    python -m src.pipeline --skip-train  # only rebuild predictions.sqlite from the models already in artifacts/

This module never fits or tunes a model itself: it calls the train() of roles A and B and then
reads their public interfaces in batch. Data collection and the dataset build stay with role A
(`python -m src.build_dataset`), so they are not part of this run.

artifacts/predictions.sqlite (schema owned by role C, read by src/api/store.py), live season only:
- players(player_id, name, position, team, age, salary, salary_pct_cap, mpg, bpm)
- predictions(player_id, season, archetype_id, archetype, similar_json, bpm_t2, p_starter,
  fair_share, fair_usd, gap, vi, drivers_m2_json, drivers_m3_json, model_versions_json)
- meta(key, value): season, build time, row counts.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import data
from src.config import ARTIFACTS, LIVE_SEASON

log = logging.getLogger("pipeline")

DB_PATH = ARTIFACTS / "predictions.sqlite"
SIMILAR_K = 10  # neighbours stored per player; the API serves k <= SIMILAR_K from the table
MODEL_NAMES = ("m1", "m2a", "m2b", "m3")

SCHEMA = """
CREATE TABLE players (
    player_id INTEGER PRIMARY KEY, name TEXT, position TEXT, team TEXT, age REAL,
    salary REAL, salary_pct_cap REAL, mpg REAL, bpm REAL
);
CREATE TABLE predictions (
    player_id INTEGER NOT NULL, season INTEGER NOT NULL,
    archetype_id INTEGER, archetype TEXT, similar_json TEXT,
    bpm_t2 REAL, p_starter REAL, fair_share REAL, fair_usd REAL, gap REAL, vi REAL,
    drivers_m2_json TEXT, drivers_m3_json TEXT, model_versions_json TEXT,
    PRIMARY KEY (player_id, season)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _num(x) -> float | None:
    """Float or None (NaN, inf and missing all become NULL in SQLite)."""
    if x is None or x is pd.NA:
        return None
    x = float(x)
    return None if math.isnan(x) or math.isinf(x) else x


def _json(obj) -> str:
    return json.dumps(obj, default=_num, allow_nan=False)


def train_all() -> dict[str, str]:
    """Run each role's own train(), in dependency order; returns {artifact: version}."""
    from src.models import m1_similarity, m2_potential, m3_salary

    versions: dict[str, str] = {}
    for label, fn in (("m1", m1_similarity.train), ("m2", m2_potential.train), ("m3", m3_salary.train)):
        t0 = time.perf_counter()
        log.info("training %s ...", label)
        out = fn()
        # m2.train() returns "m2a:<version> m2b:<version>", the others a single version
        if ":" in out:
            versions.update(dict(part.split(":", 1) for part in out.split()))
        else:
            versions[label] = out
        log.info("%s done in %.0f s: %s", label, time.perf_counter() - t0, out)
    return versions


def served_versions() -> dict[str, str | None]:
    """The version each model serves now (LATEST in the registry), None if it was never trained."""
    from src.models import registry

    return {name: registry.latest_version(name) for name in MODEL_NAMES}


def _safe(fn, *args, default=None, what: str = ""):
    """One player's failure (no row for a model, a missing feature) must not stop the build."""
    try:
        return fn(*args)
    except (data.PlayerNotFound, KeyError, ValueError) as e:
        log.debug("%s failed for %s: %r", what, args, e)
        return default


def build_predictions(season: int = LIVE_SEASON, db_path: Path = DB_PATH) -> dict:
    """Read every model through its public interface (batch where it has one) and write the SQLite file.

    Writes to a temporary file first and swaps it in at the end, so a running API never reads a half-built table."""
    from src.models import m1_similarity, m2_potential, m3_salary, m4_value
    from src.tools import explain

    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & (ps["min"] > 0)].copy()
    if rows.empty:
        raise ValueError(f"no player-seasons with minutes in {season}")
    log.info("season %s: %d players", season, len(rows))

    m2 = m2_potential.predict_frame(rows).set_index("player_id")
    m3 = m3_salary.predict_frame(rows).set_index("player_id")
    vi = m4_value.value_table(season).set_index("player_id")["vi"]
    cap_now = data.cap_now()
    versions = _json(served_versions())

    players, preds = [], []
    t0 = time.perf_counter()
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        pid = int(r["player_id"])
        arch = _safe(m1_similarity.archetype, pid, season, default={}, what="archetype")
        sim_all = _safe(m1_similarity.similar, pid, season, SIMILAR_K, {"season": season}, default=[], what="similar")
        sim_cheap = []
        if pd.notna(r["salary_pct_cap"]):
            sim_cheap = _safe(m1_similarity.similar, pid, season, SIMILAR_K,
                              {"season": season, "max_salary_share": float(r["salary_pct_cap"])},
                              default=[], what="similar cheaper")
        drivers_m2 = {"m2a": _safe(explain.top_drivers, pid, season, "m2a", default=[], what="m2a drivers"),
                      "m2b": _safe(explain.top_drivers, pid, season, "m2b", default=[], what="m2b drivers")}
        drivers_m3 = _safe(explain.top_drivers, pid, season, "m3", default=[], what="m3 drivers")

        # same arithmetic as m3_salary.fair_salary: both amounts at today's cap, gap = actual - fair
        share = _num(m3["share_hat"].get(pid))
        fair_usd = None if share is None else share * cap_now
        actual = _num(r["salary_pct_cap"])
        gap = None if fair_usd is None or actual is None else actual * cap_now - fair_usd

        players.append((pid, r["player_name"], r["position"], r["team_abbreviation"], _num(r["age_feb1"]),
                        _num(r["salary"]), actual, _num(r["mpg"]), _num(r["br_bpm"])))
        preds.append((pid, season, arch.get("archetype_id"), arch.get("archetype"),
                      _json({"all": sim_all, "cheaper": sim_cheap}),
                      _num(m2["bpm_t2"].get(pid)), _num(m2["p_starter"].get(pid)), share, fair_usd, gap,
                      _num(vi.get(pid)), _json(drivers_m2), _json(drivers_m3), versions))
        if i % 100 == 0:
            log.info("  %d/%d players (%.0f s)", i, len(rows), time.perf_counter() - t0)

    tmp = db_path.with_suffix(".sqlite.tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO players VALUES (?,?,?,?,?,?,?,?,?)", players)
        con.executemany("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", preds)
        meta = {"season": str(season), "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "players": str(len(players)), "cap_now": str(cap_now), "model_versions": versions}
        con.executemany("INSERT INTO meta VALUES (?,?)", meta.items())
        con.commit()
    finally:
        con.close()
    tmp.replace(db_path)
    log.info("wrote %s: %d players in %.0f s", db_path, len(players), time.perf_counter() - t0)
    return {"db": str(db_path), "season": season, "players": len(players), "model_versions": json.loads(versions)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--skip-train", action="store_true", help="use the models already saved in artifacts/")
    ap.add_argument("--season", type=int, default=LIVE_SEASON, help="season to precompute (start year)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")

    if not args.skip_train:
        train_all()
    missing = [n for n, v in served_versions().items() if v is None]
    if missing:
        raise SystemExit(f"no trained version of {missing}: run without --skip-train first")
    print(json.dumps(build_predictions(args.season), indent=2))


if __name__ == "__main__":
    main()
