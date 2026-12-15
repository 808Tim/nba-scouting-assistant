"""Map Basketball-Reference ids and salary names to the NBA player_id (T1.10).

NBA side: player_index (all players ever) -> name, first/last season, draft year/pick.
B-Ref side: bref_players (name, birth date, first/last season, draft).
Rules, in order (each B-Ref id and each player_id used at most once):
  0. manual overrides  data/raw/manual/name_overrides.csv (source, source_key, player_id)
  1. exact normalised name + first season within +-1 (closest if namesakes);
     or name unique on both sides and first season within +-3
  2. exact normalised name + same draft year and pick
  3. fuzzy name (token_sort_ratio >= 92) + first season within +-1 (+ same draft year when both drafted)
Salary rows are matched to B-Ref player-seasons of the same season by name, then mapped through 1-3.
Unmatched rows go to reports/unmatched.csv.
"""
from __future__ import annotations

import logging
import re

import pandas as pd
from rapidfuzz import fuzz, process
from unidecode import unidecode

from src.config import INTERIM, RAW, REPORTS

log = logging.getLogger(__name__)

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
OVERRIDES = RAW / "manual" / "name_overrides.csv"


ALIASES = RAW / "manual" / "name_aliases.csv"   # alias,canonical (name changes, nicknames)
_aliases: dict[str, str] | None = None


def _alias_map() -> dict[str, str]:
    global _aliases
    if _aliases is None:
        _aliases = {}
        if ALIASES.exists():
            a = pd.read_csv(ALIASES)
            _aliases = {_basic_norm(x): _basic_norm(y) for x, y in zip(a["alias"], a["canonical"])}
    return _aliases


def _basic_norm(name: str) -> str:
    s = unidecode(str(name)).lower().replace("*", "")
    s = re.sub(r"[.'`]", "", s)          # J.R. -> jr, O'Neal -> oneal
    s = re.sub(r"[\-,]", " ", s)         # Waller-Prince -> waller prince
    parts = s.split()
    while len(parts) > 2 and parts[-1] in SUFFIXES:  # drop trailing Jr/II/III, keep "JR Smith"
        parts.pop()
    return " ".join(parts)


def normalize(name: str) -> str:
    n = _basic_norm(name)
    return _alias_map().get(n, n)


def _overrides(source: str) -> dict[str, int]:
    if not OVERRIDES.exists():
        return {}
    o = pd.read_csv(OVERRIDES)
    o = o[o["source"] == source]
    return dict(zip(o["source_key"].astype(str), o["player_id"].astype(int)))


def nba_players() -> pd.DataFrame:
    pi = pd.read_parquet(RAW / "nba_api" / "player_index.parquet")
    df = pd.DataFrame({
        "player_id": pi["PERSON_ID"].astype(int),
        "name": (pi["PLAYER_FIRST_NAME"].fillna("") + " " + pi["PLAYER_LAST_NAME"].fillna("")).str.strip(),
        "first_season": pd.to_numeric(pi["FROM_YEAR"], errors="coerce"),
        "last_season": pd.to_numeric(pi["TO_YEAR"], errors="coerce"),
        "draft_year": pd.to_numeric(pi["DRAFT_YEAR"], errors="coerce"),
        "draft_pick": pd.to_numeric(pi["DRAFT_NUMBER"], errors="coerce"),
    })
    df["name_norm"] = df["name"].map(normalize)
    return df


def bref_players() -> pd.DataFrame:
    b = pd.read_parquet(INTERIM / "bref_players.parquet")
    b = b.assign(
        first_season=b["first_season_end"] - 1,
        last_season=b["last_season_end"] - 1,
        name_norm=b["name_bref"].map(normalize),
    )
    return b


def match_bref(min_last_season: int = 1999) -> pd.DataFrame:
    """One row per matched (bref_id, player_id) with the rule used."""
    nba = nba_players()
    nba = nba[nba["last_season"] >= min_last_season]
    br = bref_players()
    br = br[br["last_season"] >= min_last_season]

    pairs: list[dict] = []
    used_b: set[str] = set()
    used_n: set[int] = set()

    def take(bid, pid, rule):
        pairs.append({"bref_id": bid, "player_id": int(pid), "rule": rule})
        used_b.add(bid)
        used_n.add(int(pid))

    for bid, pid in _overrides("bref").items():
        take(bid, pid, "override")

    by_name = nba.groupby("name_norm")
    # rules 1-2: exact name
    for row in br.itertuples():
        if row.bref_id in used_b or row.name_norm not in by_name.groups:
            continue
        cand = by_name.get_group(row.name_norm)
        cand = cand[~cand["player_id"].isin(used_n)]
        gap = (cand["first_season"] - row.first_season).abs()
        c1 = cand[gap <= 1]
        if len(c1) > 1:  # namesakes (two Chris Wrights): closest first season if unique
            c1 = c1[gap[c1.index] == gap[c1.index].min()]
        if len(c1) == 1:
            take(row.bref_id, c1["player_id"].iloc[0], "exact_name_first_season")
            continue
        if len(cand) == 1 and (br["name_norm"] == row.name_norm).sum() == 1 and gap.iloc[0] <= 3:
            # name unique on both sides; sources disagree on the first season (signed vs debuted)
            take(row.bref_id, cand["player_id"].iloc[0], "exact_name_unique")
            continue
        if pd.notna(row.draft_year):
            c2 = cand[(cand["draft_year"] == row.draft_year) & (cand["draft_pick"] == row.draft_pick)]
            if len(c2) == 1:
                take(row.bref_id, c2["player_id"].iloc[0], "exact_name_draft")

    # rule 3: fuzzy name within career-start window
    rest_n = nba[~nba["player_id"].isin(used_n)]
    for row in br[~br["bref_id"].isin(used_b)].itertuples():
        cand = rest_n[(rest_n["first_season"] - row.first_season).abs() <= 1]
        cand = cand[~cand["player_id"].isin(used_n)]
        if pd.notna(row.draft_year):
            cand = cand[cand["draft_year"].isna() | (cand["draft_year"] == row.draft_year)]
        if cand.empty:
            continue
        hits = process.extract(row.name_norm, cand["name_norm"].tolist(), scorer=fuzz.token_sort_ratio,
                               score_cutoff=92, limit=2)
        if len(hits) == 1 or (len(hits) == 2 and hits[0][1] > hits[1][1]):
            take(row.bref_id, cand["player_id"].iloc[hits[0][2]], f"fuzzy_{int(hits[0][1])}")

    return pd.DataFrame(pairs)


def match_salaries(bref_map: pd.DataFrame) -> pd.DataFrame:
    """salary_season rows -> bref_id (same-season name match) -> player_id."""
    sal = pd.read_parquet(INTERIM / "salary_season.parquet")
    bs = pd.read_parquet(INTERIM / "bref_season.parquet", columns=["bref_id", "season", "name_bref"])
    bs["name_norm"] = bs["name_bref"].map(normalize)
    br_all = bref_players()[["bref_id", "name_norm", "first_season", "last_season"]]
    overrides = _overrides("salary")

    sal["name_norm"] = sal["player_name_raw"].map(normalize)
    out_bref = sal["bref_id"].astype("object").copy()
    rule = pd.Series(np.where(out_bref.notna(), "given", None), index=sal.index, dtype="object")
    by_season = {s: g for s, g in bs.groupby("season")}
    for i, row in sal.iterrows():
        if pd.notna(out_bref[i]):
            continue
        key = f"{row.player_name_raw}|{row.season}"
        if key in overrides or row.player_name_raw in overrides:
            continue  # mapped to player_id directly below
        g = by_season.get(row.season)
        if g is not None:
            exact = g[g["name_norm"] == row.name_norm]
            if len(exact) == 1:
                out_bref[i], rule[i] = exact["bref_id"].iloc[0], "season_exact"
                continue
            # fuzzy only among players with the same last name and first initial (Zoran != Goran Dragic)
            toks = row.name_norm.split()
            gg = g[g["name_norm"].str.split().map(lambda t: t[-1] == toks[-1] and t[0][:1] == toks[0][:1])]                 if toks else g.iloc[0:0]
            hits = process.extract(row.name_norm, gg["name_norm"].tolist(), scorer=fuzz.token_sort_ratio,
                                   score_cutoff=90, limit=2)
            g = gg
            if len(hits) == 1 or (len(hits) == 2 and hits[0][1] > hits[1][1]):
                out_bref[i], rule[i] = g["bref_id"].iloc[hits[0][2]], f"season_fuzzy_{int(hits[0][1])}"
                continue
        # player with a salary but no B-Ref row that season (injured all year, waived): career window
        cand = br_all[(br_all["name_norm"] == row.name_norm)
                      & br_all["first_season"].le(row.season + 3) & br_all["last_season"].ge(row.season - 2)]
        if len(cand) == 1:
            out_bref[i], rule[i] = cand["bref_id"].iloc[0], "career_exact"

    sal["bref_id"] = out_bref
    sal["match_rule"] = rule
    sal = sal.merge(bref_map[["bref_id", "player_id"]], on="bref_id", how="left")
    for key, pid in overrides.items():
        name, _, season = key.partition("|")
        m = (sal["player_name_raw"] == name) & ((sal["season"].astype(str) == season) if season else True)
        sal.loc[m, ["player_id", "match_rule"]] = [pid, "override"]
    # one salary row per (player_id, season): prefer given/exact/override over fuzzy, then larger salary
    pref = sal["match_rule"].fillna("").str.contains("fuzzy").astype(int)
    sal = sal.assign(_p=pref).sort_values(["_p", "salary"], ascending=[True, False])
    dup = sal["player_id"].notna() & sal.duplicated(["player_id", "season"])
    if dup.any():
        log.info("salary matching: %d duplicate (player_id, season) rows unmapped", int(dup.sum()))
    sal.loc[dup, ["player_id", "match_rule"]] = [pd.NA, "duplicate"]
    return sal.drop(columns=["name_norm", "_p"]).sort_index()


def build() -> dict:
    REPORTS.mkdir(exist_ok=True)
    bmap = match_bref()
    assert not bmap["bref_id"].duplicated().any() and not bmap["player_id"].duplicated().any()
    bmap.to_parquet(INTERIM / "bref_to_player_id.parquet", index=False)
    sal = match_salaries(bmap)
    sal.to_parquet(INTERIM / "salary_season_matched.parquet", index=False)

    # report coverage on what matters: B-Ref seasons 2013+ with >= 250 minutes
    bs = pd.read_parquet(INTERIM / "bref_season.parquet", columns=["bref_id", "season", "mp", "name_bref"])
    bs = bs.merge(bmap, on="bref_id", how="left")
    key = bs[(bs["season"] >= 2013) & (bs["mp"] >= 250)]
    sal13 = sal[sal["season"].between(2013, 2025)]
    stats = {
        "bref_ids_matched": len(bmap),
        "bref_rules": bmap["rule"].str.replace(r"_\d+$", "", regex=True).value_counts().to_dict(),
        "bref_season_2013plus_mp250_matched": round(key["player_id"].notna().mean(), 4),
        "salary_2013_2025_matched": round(sal13["player_id"].notna().mean(), 4),
    }
    unmatched = pd.concat([
        key[key["player_id"].isna()].assign(source="bref")[["source", "bref_id", "name_bref", "season"]]
            .rename(columns={"name_bref": "name"}),
        sal13[sal13["player_id"].isna()].assign(source="salary")[["source", "player_name_raw", "season", "salary"]]
            .rename(columns={"player_name_raw": "name"}),
    ], ignore_index=True)
    unmatched.to_csv(REPORTS / "unmatched.csv", index=False)
    log.info("id matching: %s; unmatched rows -> reports/unmatched.csv (%d)", stats, len(unmatched))
    return stats


import numpy as np  # noqa: E402  (used in match_salaries)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(build())
