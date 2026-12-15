"""SQLite-cached, rate-limited fetch for nba_api endpoints (T1.1).

Every response is stored as raw JSON keyed by endpoint name + params, so a rerun
reads from the cache and makes no network calls.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import RAW

log = logging.getLogger(__name__)

CACHE_PATH = RAW / "nba_api" / "cache.sqlite"

# None = nba_api's built-in STATS_HEADERS. Tested 2026-12-15: hand-written browser headers
# (User-Agent/Referer/Origin) make stats.nba.com hang until ReadTimeout; the defaults answer in ~2 s.
HEADERS: dict | None = None

# network fetches made by this process (used to check that a rerun is cache-only)
stats = {"network": 0, "cache": 0}

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_conn_path: Path | None = None


def _db(path: Path | None = None) -> sqlite3.Connection:
    global _conn, _conn_path
    path = Path(path or CACHE_PATH)
    if _conn is None or _conn_path != path:
        path.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(path, check_same_thread=False)
        _conn.execute(
            "CREATE TABLE IF NOT EXISTS resp ("
            "key TEXT PRIMARY KEY, endpoint TEXT, params TEXT, fetched_at TEXT, body TEXT)"
        )
        _conn_path = path
    return _conn


def make_key(endpoint: str, params: dict) -> str:
    raw = endpoint + json.dumps(params, sort_keys=True, default=str)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def get_cached(endpoint: str, params: dict, cache_path: Path | None = None) -> dict | None:
    row = _db(cache_path).execute(
        "SELECT body FROM resp WHERE key = ?", (make_key(endpoint, params),)
    ).fetchone()
    return json.loads(row[0]) if row else None


def fetch(
    endpoint_cls,
    retries: int = 5,
    pause: tuple[float, float] = (1.5, 3.0),
    cache_path: Path | None = None,
    timeout: int = 60,
    **params,
) -> dict:
    """Return the endpoint's JSON dict, from cache if present, else from the network."""
    name = endpoint_cls.__name__
    key = make_key(name, params)
    db = _db(cache_path)
    with _lock:
        row = db.execute("SELECT body FROM resp WHERE key = ?", (key,)).fetchone()
    if row:
        stats["cache"] += 1
        return json.loads(row[0])

    for attempt in range(retries):
        time.sleep(random.uniform(*pause))
        try:
            body = endpoint_cls(**params, headers=HEADERS, timeout=timeout).get_dict()
            break
        except Exception as e:  # network errors, timeouts, JSON errors
            wait = 10 * 2**attempt
            log.warning("%s %s failed (%s: %s); retry in %ss", name, params, type(e).__name__, e, wait)
            if attempt == retries - 1:
                raise
            time.sleep(wait)

    with _lock:
        db.execute(
            "INSERT OR REPLACE INTO resp VALUES (?, ?, ?, ?, ?)",
            (key, name, json.dumps(params, sort_keys=True, default=str),
             datetime.now(timezone.utc).isoformat(), json.dumps(body)),
        )
        db.commit()
    stats["network"] += 1
    return body


def result_sets(body: dict) -> list[dict]:
    """Normalise the 'resultSets' (list or dict) / 'resultSet' shapes to a list."""
    rs = body.get("resultSets", body.get("resultSet"))
    if isinstance(rs, dict):
        rs = [rs]
    return rs or []


def to_df(body: dict, idx: int | str = 0) -> pd.DataFrame:
    """Result set `idx` (position or name) as a DataFrame. Multi-level headers are left
    to the caller: rowSet width may exceed the last header level (see shot_zones)."""
    sets = result_sets(body)
    if isinstance(idx, str):
        rs = next(s for s in sets if s.get("name") == idx)
    else:
        rs = sets[idx]
    headers = rs["headers"]
    if headers and isinstance(headers[0], dict):  # multi-level header: last level = columns
        headers = headers[-1]["columnNames"]
    return pd.DataFrame(rs["rowSet"], columns=headers)
