"""League-wide season tables, draft, combine and player info from stats.nba.com (T1.2-T1.4).

Raw output: data/raw/nba_api/<table>/<season>.parquet with source column names + SEASON.
All requests go through http_cache.fetch, so reruns are offline.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd
from nba_api.stats import endpoints as E
from nba_api.stats.static import teams as static_teams

from src.collect.http_cache import fetch, result_sets, to_df
from src.config import RAW, SEASONS, season_str

log = logging.getLogger(__name__)

OUT = RAW / "nba_api"

PT_MEASURES = [
    "Drives", "CatchShoot", "PullUpShot", "Possessions", "Passing",
    "SpeedDistance", "Rebounding", "PostTouch", "PaintTouch", "ElbowTouch",
]

# zone names in the shot_zones multi-level header -> short codes
ZONE_CODES = {
    "Restricted Area": "RA",
    "In The Paint (Non-RA)": "PAINT_NONRA",
    "Mid-Range": "MID",
    "Left Corner 3": "LC3",
    "Right Corner 3": "RC3",
    "Above the Break 3": "AB3",
    "Backcourt": "BACKCOURT",
    "Corner 3": "C3",
}


@dataclass
class TableSpec:
    name: str
    endpoint: type
    params: dict = field(default_factory=dict)
    first_season: int | None = None   # None = collect.nba_api_from
    per_team: bool = False            # one call per team (on/off)
    result: int | str = 0             # result set index or name


def table_specs() -> list[TableSpec]:
    rs = "Regular Season"
    specs = [
        TableSpec("base_totals", E.LeagueDashPlayerStats,
                  dict(measure_type_detailed_defense="Base", per_mode_detailed="Totals", season_type_all_star=rs)),
        TableSpec("base_per100", E.LeagueDashPlayerStats,
                  dict(measure_type_detailed_defense="Base", per_mode_detailed="Per100Possessions", season_type_all_star=rs)),
        TableSpec("advanced", E.LeagueDashPlayerStats,
                  dict(measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", season_type_all_star=rs)),
        TableSpec("misc", E.LeagueDashPlayerStats,
                  dict(measure_type_detailed_defense="Misc", per_mode_detailed="Totals", season_type_all_star=rs)),
        TableSpec("scoring", E.LeagueDashPlayerStats,
                  dict(measure_type_detailed_defense="Scoring", per_mode_detailed="Totals", season_type_all_star=rs)),
        TableSpec("shot_zones", E.LeagueDashPlayerShotLocations,
                  dict(distance_range="By Zone", per_mode_detailed="Totals", season_type_all_star=rs)),
    ]
    specs += [
        TableSpec(f"pt_{m.lower()}", E.LeagueDashPtStats,
                  dict(player_or_team="Player", per_mode_simple="PerGame", pt_measure_type=m, season_type_all_star=rs),
                  first_season=SEASONS["collect"]["tracking_from"])
        for m in PT_MEASURES
    ]
    specs += [
        TableSpec("hustle", E.LeagueHustleStatsPlayer,
                  dict(per_mode_time="Totals", season_type_all_star=rs),
                  first_season=SEASONS["collect"]["hustle_from"]),
        TableSpec("bio", E.LeagueDashPlayerBioStats, dict(per_mode_simple="Totals", season_type_all_star=rs)),
        TableSpec("on_off", E.TeamPlayerOnOffSummary,
                  dict(measure_type_detailed_defense="Base", per_mode_detailed="Totals", season_type_all_star=rs),
                  per_team=True),
    ]
    return specs


def parse_shot_zones(body: dict) -> pd.DataFrame:
    """Flatten the two-level shot-location header to <ZONE>_<STAT> columns."""
    rs = result_sets(body)[0]
    top, low = rs["headers"][0], rs["headers"][1]
    skip = top.get("columnsToSkip", 0)
    span = top.get("columnSpan", 1)
    lows = low["columnNames"]
    cols = list(lows[:skip])
    for i, zone in enumerate(top["columnNames"]):
        code = ZONE_CODES.get(zone, zone.upper().replace(" ", "_"))
        for stat in lows[skip + i * span: skip + (i + 1) * span]:
            cols.append(f"{code}_{stat}")
    width = len(rs["rowSet"][0]) if rs["rowSet"] else len(cols)
    if len(cols) != width:
        raise ValueError(f"shot_zones header has {len(cols)} columns, rows have {width}")
    return pd.DataFrame(rs["rowSet"], columns=cols)


def parse_on_off(body: dict, team_id: int) -> pd.DataFrame:
    """On-court and off-court summaries for one team -> one row per player."""
    sets = {s["name"]: s for s in result_sets(body)}
    frames = {}
    for name, s in sets.items():
        if "On" in name or "Off" in name:
            frames[name] = pd.DataFrame(s["rowSet"], columns=s["headers"])
    on = next(v for k, v in frames.items() if "OnCourt" in k or k.endswith("On"))
    off = next(v for k, v in frames.items() if "OffCourt" in k or k.endswith("Off"))
    keep = ["VS_PLAYER_ID", "MIN", "NET_RATING", "OFF_RATING", "DEF_RATING"]
    on = on[[c for c in keep if c in on.columns]].add_prefix("ON_").rename(columns={"ON_VS_PLAYER_ID": "PLAYER_ID"})
    off = off[[c for c in keep if c in off.columns]].add_prefix("OFF_").rename(columns={"OFF_VS_PLAYER_ID": "PLAYER_ID"})
    df = on.merge(off, on="PLAYER_ID", how="outer")
    df.insert(1, "TEAM_ID", team_id)
    return df


def fetch_table(spec: TableSpec, year: int) -> pd.DataFrame:
    season = season_str(year)
    if spec.per_team:
        parts = []
        for t in static_teams.get_teams():
            body = fetch(spec.endpoint, team_id=t["id"], season=season, **spec.params)
            parts.append(parse_on_off(body, t["id"]))
        df = pd.concat(parts, ignore_index=True)
    else:
        body = fetch(spec.endpoint, season=season, **spec.params)
        df = parse_shot_zones(body) if spec.name == "shot_zones" else to_df(body, spec.result)
    df["SEASON"] = season
    return df


def collect_season(year: int, only: list[str] | None = None, overwrite: bool = False) -> dict[str, int]:
    """Fetch every table for one season; skip tables whose parquet exists. Returns row counts."""
    counts = {}
    for spec in table_specs():
        if only and spec.name not in only:
            continue
        first = spec.first_season if spec.first_season is not None else SEASONS["collect"]["nba_api_from"]
        if year < first:
            continue
        path = OUT / spec.name / f"{season_str(year)}.parquet"
        if path.exists() and not overwrite:
            counts[spec.name] = -1  # already on disk
            continue
        df = fetch_table(spec, year)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        counts[spec.name] = len(df)
        log.info("%s %s: %d rows", spec.name, season_str(year), len(df))
    return counts


# ---------------------------------------------------------------- one-off tables (T1.3, T1.4)

def collect_player_index() -> int:
    """All players ever (PlayerIndex, historical) -> player_index.parquet."""
    path = OUT / "player_index.parquet"
    if path.exists():
        return -1
    df = to_df(fetch(E.PlayerIndex, league_id="00", historical_nullable="1"))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("player_index: %d rows", len(df))
    return len(df)


def collect_draft() -> int:
    path = OUT / "draft_history.parquet"
    if path.exists():
        return -1
    df = to_df(fetch(E.DraftHistory, league_id="00"))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("draft_history: %d rows", len(df))
    return len(df)


def collect_combine(first: int | None = None, last: int | None = None) -> dict[str, int]:
    first = first or SEASONS["collect"]["combine_from"]
    last = last or SEASONS["collect"]["nba_api_to"]
    counts = {}
    for name, ep in [("combine_anthro", E.DraftCombinePlayerAnthro), ("combine_drills", E.DraftCombineDrillResults)]:
        for y in range(first, last + 1):
            path = OUT / name / f"{y}.parquet"
            if path.exists():
                continue
            df = to_df(fetch(ep, league_id="00", season_year=str(y)))
            if df.empty:
                log.warning("%s %d: empty", name, y)
            df["YEAR"] = y
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            counts[f"{name}_{y}"] = len(df)
    return counts


def player_ids_for_info() -> list[int]:
    """Every PLAYER_ID in any base_totals file + every drafted player since bref_from."""
    ids: set[int] = set()
    for f in (OUT / "base_totals").glob("*.parquet"):
        ids |= set(pd.read_parquet(f, columns=["PLAYER_ID"])["PLAYER_ID"].astype(int))
    draft = OUT / "draft_history.parquet"
    if draft.exists():
        d = pd.read_parquet(draft)
        d = d[d["SEASON"].astype(int) >= SEASONS["collect"]["bref_from"]]
        ids |= set(d["PERSON_ID"].astype(int))
    return sorted(i for i in ids if i > 0)


def collect_player_info(limit: int | None = None) -> int:
    """CommonPlayerInfo per player (slow: ~2,500 requests). Resumable through the cache;
    the parquet is rewritten from the cache at the end."""
    from tqdm import tqdm

    ids = player_ids_for_info()[:limit]
    rows = []
    for pid in tqdm(ids, desc="player_info", mininterval=30):
        body = fetch(E.CommonPlayerInfo, player_id=pid)
        df = to_df(body, "CommonPlayerInfo")
        if not df.empty:
            rows.append(df.iloc[0])
    out = pd.DataFrame(rows).reset_index(drop=True)
    out.to_parquet(OUT / "player_info.parquet", index=False)
    log.info("player_info: %d rows (%d ids)", len(out), len(ids))
    return len(out)


def collect_team_games(year: int, overwrite: bool = False) -> int:
    """Team games played (GP) per team for one season -> team_games/<season>.parquet.

    Taken from the 'Overall' result set of TeamPlayerOnOffSummary (same requests as the on_off table,
    so normally served from the cache). Kept as a parquet so the build does not need cache.sqlite."""
    path = OUT / "team_games" / f"{season_str(year)}.parquet"
    if path.exists() and not overwrite:
        return -1
    spec = next(s for s in table_specs() if s.name == "on_off")
    rows = []
    for t in static_teams.get_teams():
        body = fetch(spec.endpoint, team_id=t["id"], season=season_str(year), **spec.params)
        overall = next(r for r in result_sets(body) if r["name"].startswith("Overall"))
        if overall["rowSet"]:
            row = dict(zip(overall["headers"], overall["rowSet"][0]))
            rows.append({"TEAM_ID": t["id"], "TEAM_ABBREVIATION": t["abbreviation"], "GP": row["GP"],
                         "W": row["W"], "L": row["L"], "SEASON": season_str(year)})
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("team_games %s: %d teams", season_str(year), len(df))
    return len(df)
