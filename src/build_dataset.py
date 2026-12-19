"""Join all sources into the processed tables (T2.1).

    python -m src.build_dataset

Outputs in data/processed/ (the five tables of the methodology, Figure 2):
- player_seasons.parquet  one row per (player_id, season); NBA Stats is the spine (2013-14 ..),
                          then Basketball-Reference, salary, cap, birth date. Wide: model features are
                          selected later in src/features.py.
- players.parquet         one row per player_id (NBA players active since 1999).
- contracts.parquet       written by src.collect.salaries.build_contracts (not touched here).
- salary_cap.parquet      season, season_str, cap.
- draft_combine.parquet   one row per player in the draft history (2000+) or the combine.
Also reports/data_log.csv: per season, rows in and rows passing each rule.

Column prefixes in player_seasons: none = NBA totals (base_totals); p100_ per 100 possessions;
adv_ advanced; misc_; scr_ scoring; sz_ shot zones; pt_<measure>_ tracking (per game);
hustle_ (totals, 2016-17+); bio_; onoff_; br_ Basketball-Reference.
No imputation here: missing values stay missing (imputation happens in features.py).
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from src.config import INTERIM, LIVE_SEASON, MIN_MINUTES_TRAIN, PROCESSED, RAW, REPORTS, SEASONS, season_int

log = logging.getLogger(__name__)

NBA = RAW / "nba_api"
# training seasons (PLAN D3): first collected season .. the season before the live one (inference only)
TRAIN_FROM: int = int(SEASONS["collect"]["nba_api_from"])
TRAIN_TO: int = int(LIVE_SEASON) - 1

BASE_KEEP = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_COUNT", "AGE", "GP", "W", "L",
             "MIN", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT", "OREB", "DREB",
             "REB", "AST", "TOV", "STL", "BLK", "BLKA", "PF", "PFD", "PTS", "PLUS_MINUS", "DD2", "TD3"]
P100_KEEP = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK",
             "BLKA", "PF", "PFD", "PTS", "PLUS_MINUS"]
# columns repeated across tables, never taken from a non-base table
SHARED = set(BASE_KEEP) | {"SEASON", "NICKNAME", "W_PCT", "PLAYER_LAST_TEAM_ID", "PLAYER_LAST_TEAM_ABBREVIATION",
                           "PLAYER_POSITION", "TEAM_NAME", "G", "CFID", "CFPARAMS"}
DROP_PATTERNS = [r"_RANK$", r"FANTASY", r"^sp_work_", r"^BACKCOURT_"]

TABLE_PREFIX = {
    "advanced": "adv_", "misc": "misc_", "scoring": "scr_", "shot_zones": "sz_", "hustle": "hustle_",
    "pt_drives": "pt_drives_", "pt_catchshoot": "pt_cs_", "pt_pullupshot": "pt_pu_",
    "pt_possessions": "pt_poss_", "pt_passing": "pt_pass_", "pt_speeddistance": "pt_speed_",
    "pt_rebounding": "pt_reb_", "pt_posttouch": "pt_post_", "pt_painttouch": "pt_paint_",
    "pt_elbowtouch": "pt_elbow_",
}
BIO_KEEP = ["PLAYER_HEIGHT_INCHES", "PLAYER_WEIGHT", "COLLEGE", "COUNTRY", "DRAFT_YEAR", "DRAFT_ROUND", "DRAFT_NUMBER"]


def snake(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"_+", "_", s).lower()


def _load(table: str) -> pd.DataFrame:
    files = sorted((NBA / table).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _drop_junk(cols) -> list[str]:
    return [c for c in cols if not any(re.search(p, c) for p in DROP_PATTERNS)]


def _season_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["season"] = df["SEASON"].map(season_int)
    df["player_id"] = df["PLAYER_ID"].astype(int)
    return df


# ---------------------------------------------------------------- nba_api part

def nba_season_table() -> pd.DataFrame:
    base = _season_key(_load("base_totals"))
    out = base[["player_id", "season"] + BASE_KEEP].drop(columns="PLAYER_ID")
    out.columns = ["player_id", "season"] + [snake(c) for c in BASE_KEEP[1:]]

    p100 = _season_key(_load("base_per100"))
    p100 = p100[["player_id", "season"] + P100_KEEP]
    p100.columns = ["player_id", "season"] + ["p100_" + snake(c) for c in P100_KEEP]
    out = out.merge(p100, on=["player_id", "season"], how="left")

    seen: set[str] = set()  # each source column name taken once (TOUCHES is in 4 tracking tables)
    for table, prefix in TABLE_PREFIX.items():
        df = _season_key(_load(table))
        cols = [c for c in _drop_junk(df.columns) if c not in SHARED and c not in ("season", "player_id")]
        cols = [c for c in cols if c not in seen]
        seen.update(cols)
        part = df[["player_id", "season"] + cols].rename(columns={c: prefix + snake(c) for c in cols})
        out = out.merge(part, on=["player_id", "season"], how="left")

    bio = _season_key(_load("bio"))[["player_id", "season"] + BIO_KEEP]
    bio.columns = ["player_id", "season"] + ["bio_" + snake(c).replace("player_", "") for c in BIO_KEEP]
    out = out.merge(bio, on=["player_id", "season"], how="left")
    return out.merge(on_off_table(), on=["player_id", "season"], how="left")


def on_off_table() -> pd.DataFrame:
    """Per player-season, minutes-weighted over the teams he played for."""
    oo = _season_key(_load("on_off"))
    oo = oo[oo["ON_MIN"].fillna(0) + oo["OFF_MIN"].fillna(0) > 0]

    def wavg(g: pd.DataFrame, val: str, w: str) -> float:
        m = g[val].notna() & (g[w] > 0)
        return np.average(g.loc[m, val], weights=g.loc[m, w]) if m.any() else np.nan

    rows = []
    for (pid, season), g in oo.groupby(["player_id", "season"]):
        on, off = wavg(g, "ON_NET_RATING", "ON_MIN"), wavg(g, "OFF_NET_RATING", "OFF_MIN")
        rows.append({"player_id": pid, "season": season, "onoff_on_min": g["ON_MIN"].sum(),
                     "onoff_on_net": on, "onoff_off_net": off, "onoff_net_diff": on - off})
    return pd.DataFrame(rows)


def team_games_table() -> pd.DataFrame:
    """Team games played per season (written by src.collect.nba_stats.collect_team_games)."""
    tg = _load("team_games")
    return pd.DataFrame({"season": tg["SEASON"].map(season_int), "team_id": tg["TEAM_ID"].astype(int),
                         "team_games": tg["GP"].astype(int)})


# ---------------------------------------------------------------- other sources

def _cap() -> pd.DataFrame:
    cap = pd.read_csv(RAW / "manual" / "salary_cap.csv")
    return pd.DataFrame({"season": cap["season"].map(season_int), "season_str": cap["season"],
                         "cap": cap["cap"]})


def bref_part() -> pd.DataFrame:
    bs = pd.read_parquet(INTERIM / "bref_season.parquet")
    bmap = pd.read_parquet(INTERIM / "bref_to_player_id.parquet")[["bref_id", "player_id"]]
    bs = bs.merge(bmap, on="bref_id", how="inner")
    drop = {"lg", "player", "season_end", "name_bref"}
    cols = [c for c in bs.columns if c not in drop | {"player_id", "season", "bref_id"}]
    bs = bs[["player_id", "season", "bref_id"] + cols]
    return bs.rename(columns={c: "br_" + c for c in cols})


def players_table() -> pd.DataFrame:
    pi = pd.read_parquet(NBA / "player_index.parquet")
    nba = pd.DataFrame({
        "player_id": pi["PERSON_ID"].astype(int),
        "name": (pi["PLAYER_FIRST_NAME"].fillna("") + " " + pi["PLAYER_LAST_NAME"].fillna("")).str.strip(),
        "position": pi["POSITION"].replace("", np.nan),
        "first_season": pd.to_numeric(pi["FROM_YEAR"], errors="coerce"),
        "last_season": pd.to_numeric(pi["TO_YEAR"], errors="coerce"),
        "draft_year": pd.to_numeric(pi["DRAFT_YEAR"], errors="coerce"),
        "draft_round": pd.to_numeric(pi["DRAFT_ROUND"], errors="coerce"),
        "draft_pick": pd.to_numeric(pi["DRAFT_NUMBER"], errors="coerce"),
        "country": pi["COUNTRY"],
        "college": pi["COLLEGE"],
    })
    nba = nba[nba["last_season"] >= 1999]
    bmap = pd.read_parquet(INTERIM / "bref_to_player_id.parquet")[["bref_id", "player_id"]]
    bp = pd.read_parquet(INTERIM / "bref_players.parquet")[
        ["bref_id", "birth_date", "birth_year", "height_in", "weight_lb", "pos", "hof"]]
    nba = nba.merge(bmap, on="player_id", how="left").merge(bp, on="bref_id", how="left")

    anthro = pd.concat([pd.read_parquet(f) for f in sorted((NBA / "combine_anthro").glob("*.parquet"))])
    anthro = anthro.dropna(subset=["PLAYER_ID"]).sort_values("YEAR").drop_duplicates("PLAYER_ID", keep="last")
    anthro = pd.DataFrame({"player_id": anthro["PLAYER_ID"].astype(int),
                           "wingspan_in": pd.to_numeric(anthro["WINGSPAN"], errors="coerce"),
                           "standing_reach_in": pd.to_numeric(anthro["STANDING_REACH"], errors="coerce")})
    nba = nba.merge(anthro, on="player_id", how="left")
    nba["birth_date"] = pd.to_datetime(nba["birth_date"])
    return nba.rename(columns={"pos": "position_bref"})


def draft_combine_table() -> pd.DataFrame:
    dh = pd.read_parquet(NBA / "draft_history.parquet")
    dh = dh[pd.to_numeric(dh["SEASON"]) >= 2000]
    draft = pd.DataFrame({
        "player_id": dh["PERSON_ID"].astype(int), "name": dh["PLAYER_NAME"],
        "draft_year": pd.to_numeric(dh["SEASON"]), "draft_round": dh["ROUND_NUMBER"],
        "draft_pick": dh["OVERALL_PICK"], "draft_team": dh["TEAM_ABBREVIATION"],
        "organization": dh["ORGANIZATION"], "organization_type": dh["ORGANIZATION_TYPE"],
    })
    parts = []
    for kind in ("combine_anthro", "combine_drills"):
        df = pd.concat([pd.read_parquet(f) for f in sorted((NBA / kind).glob("*.parquet"))])
        df = df.dropna(subset=["PLAYER_ID"]).sort_values("YEAR").drop_duplicates("PLAYER_ID", keep="last")
        drop = {"TEMP_PLAYER_ID", "FIRST_NAME", "LAST_NAME", "PLAYER_NAME", "POSITION"}
        drop |= {c for c in df.columns if c.endswith("_FT_IN")}
        df = df[[c for c in df.columns if c not in drop]]
        df.columns = [snake(c) for c in df.columns]
        df = df.rename(columns={"year": f"{kind.split('_')[1]}_year"})
        df["player_id"] = df["player_id"].astype(int)
        parts.append(df)
    combine = parts[0].merge(parts[1], on="player_id", how="outer")
    out = draft.merge(combine, on="player_id", how="outer")
    for c in out.columns:
        if c not in ("name", "draft_team", "organization", "organization_type"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ---------------------------------------------------------------- player_seasons

def player_seasons() -> tuple[pd.DataFrame, pd.DataFrame]:
    ps = nba_season_table()
    n0 = ps.groupby("season").size().rename("nba_rows")

    ps = ps.merge(bref_part(), on=["player_id", "season"], how="left")

    sal = pd.read_parquet(INTERIM / "salary_season_matched.parquet")
    sal = sal.dropna(subset=["player_id"]).assign(player_id=lambda d: d["player_id"].astype(int))
    sal = sal[["player_id", "season", "salary", "source"]].rename(columns={"source": "salary_source"})
    ps = ps.merge(sal, on=["player_id", "season"], how="left")
    ps = ps.merge(_cap(), on="season", how="left")
    ps["salary_pct_cap"] = ps["salary"] / ps["cap"]

    players = players_table()[["player_id", "birth_date", "first_season", "position", "draft_year", "draft_pick"]]
    ps = ps.merge(players, on="player_id", how="left")
    feb1 = pd.to_datetime((ps["season"] + 1).astype(str) + "-02-01")
    ps["age_feb1"] = (feb1 - ps["birth_date"]).dt.days / 365.25
    ps["years_in_league"] = ps["season"] - ps["first_season"]

    # games: team games from the team record; traded players get the league median
    team_games = team_games_table()
    season_games = team_games.groupby("season")["team_games"].median().rename("season_games")
    ps = ps.merge(team_games, on=["season", "team_id"], how="left").merge(season_games, on="season", how="left")
    traded = ps["team_count"].fillna(1) > 1
    ps["team_games"] = ps["team_games"].astype(float)
    ps.loc[traded | ps["team_games"].isna(), "team_games"] = ps.loc[traded | ps["team_games"].isna(), "season_games"]
    ps["min_pct"] = ps["min"] / (ps["team_games"] * 48)
    ps["games_missed"] = (ps["team_games"] - ps["gp"]).clip(lower=0)
    ps["mpg"] = ps["min"] / ps["gp"]

    # shot profile: zone frequency (share of FGA) and accuracy
    zones = ["ra", "paint_nonra", "mid", "lc3", "rc3", "ab3"]
    fga = ps[[f"sz_{z}_fga" for z in zones]].sum(axis=1)
    for z in zones:
        ps[f"sz_{z}_freq"] = ps[f"sz_{z}_fga"] / fga.replace(0, np.nan)
    ps["sz_c3_freq"] = ps["sz_lc3_freq"] + ps["sz_rc3_freq"]

    # live-season rows stay in the table (search, live predictions) but are never trainable
    ps["train_eligible"] = (ps["min"] >= MIN_MINUTES_TRAIN) & ps["season"].between(TRAIN_FROM, TRAIN_TO)
    ps = ps.sort_values(["season", "player_id"]).reset_index(drop=True)

    log_df = pd.DataFrame({
        "nba_rows": n0,
        "train_eligible": ps.groupby("season")["train_eligible"].sum(),
        "with_bref": ps.groupby("season")["bref_id"].count(),
        "with_salary": ps.groupby("season")["salary"].count(),
        "with_birth_date": ps.groupby("season")["birth_date"].count(),
        "with_tracking": ps.groupby("season")["pt_drives_drives"].count(),
        "with_hustle": ps.groupby("season")["hustle_deflections"].count(),
        "eligible_with_bref": ps[ps["train_eligible"]].groupby("season")["bref_id"].count(),
        "eligible_with_salary": ps[ps["train_eligible"]].groupby("season")["salary"].count(),
    }).fillna(0).astype(int)
    return ps, log_df


def checks(ps: pd.DataFrame) -> dict:
    full = ps[ps["season"].between(2013, 2025)]
    elig = full[full["train_eligible"]]
    both = elig.dropna(subset=["p100_pts", "br_pts_per_100_poss"])
    league_min = full.groupby("season")["min"].sum()
    games = full.groupby("season")["season_games"].first()
    return {
        "unique_key": not ps.duplicated(["player_id", "season"]).any(),
        "train_eligible_2013_2025": int(elig.shape[0]),
        "corr_p100_pts_nba_vs_bref": round(both["p100_pts"].corr(both["br_pts_per_100_poss"]), 4),
        "league_minutes_ratio_vs_5x48xGx30": (league_min / (5 * 48 * games * 30)).round(3).to_dict(),
    }


def build() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    ps, log_df = player_seasons()
    ps.to_parquet(PROCESSED / "player_seasons.parquet", index=False)
    log_df.to_csv(REPORTS / "data_log.csv")
    players_table().to_parquet(PROCESSED / "players.parquet", index=False)
    _cap().to_parquet(PROCESSED / "salary_cap.parquet", index=False)
    draft_combine_table().to_parquet(PROCESSED / "draft_combine.parquet", index=False)
    res = checks(ps)
    log.info("player_seasons: %d rows x %d cols; %s", len(ps), ps.shape[1], res)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import json
    print(json.dumps(build(), indent=1, default=str))
