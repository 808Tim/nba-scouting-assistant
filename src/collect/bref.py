"""Basketball-Reference: Kaggle export `sumitrodatta/nba-aba-baa-stats` (T1.6).

    kaggle datasets download -d sumitrodatta/nba-aba-baa-stats -p data/raw/bref --unzip

Outputs (keys are B-Ref ids; mapping to NBA player_id happens in id_matching):
- data/interim/bref_season.parquet: one row per (bref_id, season), season = start year.
  Traded players keep only the multi-team total row (2TM..5TM / TOT).
- data/interim/bref_players.parquet: one row per bref_id (birth date, height, weight, career span).
"""
from __future__ import annotations

import logging

import pandas as pd

from src.config import INTERIM, RAW, SEASONS

log = logging.getLogger(__name__)

SRC = RAW / "bref"
TOTAL_TEAMS = {"TOT", "2TM", "3TM", "4TM", "5TM", "6TM"}
KEY = ["season", "player_id", "team"]


def _read(name: str) -> pd.DataFrame:
    path = SRC / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the kaggle download (see module docstring)")
    df = pd.read_csv(path)
    if "lg" in df.columns:
        df = df[df["lg"] == "NBA"]
    return df


def keep_season_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Drop per-team rows of traded players, keep their total row."""
    traded = df.loc[df["team"].isin(TOTAL_TEAMS), ["season", "player_id"]].drop_duplicates()
    traded["_traded"] = True
    df = df.merge(traded, on=["season", "player_id"], how="left")
    keep = df["_traded"].isna() | df["team"].isin(TOTAL_TEAMS)
    return df[keep].drop(columns="_traded")


def season_table(first: int | None = None) -> pd.DataFrame:
    first = first if first is not None else SEASONS["collect"]["bref_from"]
    adv = _read("Advanced.csv")
    tot = _read("Player Totals.csv")
    p100 = _read("Per 100 Poss.csv")

    tot_cols = [c for c in tot.columns if c not in adv.columns or c in KEY]
    df = adv.merge(tot[tot_cols], on=KEY, how="left")
    p100_cols = KEY + [c for c in p100.columns if c.endswith("_per_100_poss") or c in ("o_rtg", "d_rtg")]
    df = df.merge(p100[p100_cols], on=KEY, how="left")
    info = _read("Player Season Info.csv")[KEY + ["experience"]]
    df = df.merge(info, on=KEY, how="left")

    df = df[df["season"] - 1 >= first]
    df = keep_season_totals(df)
    df["traded"] = df["team"].isin(TOTAL_TEAMS)

    # awards of that season
    allstar = _read("All-Star Selections.csv")[["season", "player_id"]].drop_duplicates()
    allstar["all_star"] = 1
    teams = _read("End of Season Teams.csv")
    teams = teams.assign(col=teams["type"].str.lower().str.replace(r"[^a-z]+", "_", regex=True).str.strip("_"))
    teams = teams.pivot_table(index=["season", "player_id"], columns="col", values="number_tm",
                              aggfunc="min").add_prefix("team_").reset_index()
    shares = _read("Player Award Shares.csv")
    shares = shares.assign(award=shares["award"].str.lower().str.replace(r"[^a-z]+", "_", regex=True))
    shares = shares.pivot_table(index=["season", "player_id"], columns="award", values="share",
                                aggfunc="max").add_prefix("share_").reset_index()
    for extra in (allstar, teams, shares):
        df = df.merge(extra, on=["season", "player_id"], how="left")
    df["all_star"] = df["all_star"].fillna(0).astype(int)

    df = df.rename(columns={"player_id": "bref_id", "player": "name_bref"})
    df["season_end"] = df["season"]
    df["season"] = df["season"] - 1  # B-Ref labels seasons by end year; we use start year
    return df.reset_index(drop=True)


def players_table() -> pd.DataFrame:
    car = pd.read_csv(SRC / "Player Career Info.csv")
    car = car.rename(columns={"player_id": "bref_id", "player": "name_bref", "ht_in_in": "height_in",
                              "wt": "weight_lb", "from": "first_season_end", "to": "last_season_end"})
    car["birth_date"] = pd.to_datetime(car["birth_date"], errors="coerce")
    car["birth_year"] = car["birth_date"].dt.year
    draft = _read("Draft Pick History.csv").rename(columns={"player_id": "bref_id"})
    draft = draft.sort_values("season").drop_duplicates("bref_id")
    draft = draft[["bref_id", "season", "overall_pick", "round"]].rename(
        columns={"season": "draft_year", "overall_pick": "draft_pick", "round": "draft_round"})
    return car.merge(draft, on="bref_id", how="left")


def build() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    seasons = season_table()
    dup = seasons.duplicated(["bref_id", "season"]).sum()
    if dup:
        raise ValueError(f"bref_season has {dup} duplicate (bref_id, season) rows")
    seasons.to_parquet(INTERIM / "bref_season.parquet", index=False)
    players = players_table()
    players.to_parquet(INTERIM / "bref_players.parquet", index=False)
    log.info("bref_season: %d rows, seasons %d-%d; bref_players: %d",
             len(seasons), seasons["season"].min(), seasons["season"].max(), len(players))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build()
