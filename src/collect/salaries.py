"""Salaries per season (T1.8) and contracts (T1.9).

Sources (all Kaggle; see README for licenses). Checked 2026-12-15 against known salaries
(Curry, LeBron) and the official cap:

| seasons (start year) | source                                   | note |
|----------------------|------------------------------------------|------|
| 2013..2016           | deocheng `player_salaries_historical`    | detailed_csv rows only; label = end year |
| 2017                 | koki25ando `NBA_season1718_salary.csv`   | deocheng's 2018 label is wrong (copies 2018-19) |
| 2018..2025           | jacksonparker04 `Unique_Player_Seasons`  | deocheng/ratin21 hold inflation-adjusted values for 2020-21..2023-24 |
| 2026 (live)          | deocheng `player_contracts` snapshot      | partial: contracts known in June 2026 |

Download:
    kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_salaries_historical.csv -p data/raw/salaries/deocheng
    kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_contracts.csv -p data/raw/salaries/deocheng
    kaggle datasets download -d koki25ando/salary -p data/raw/salaries/koki25ando --unzip
    kaggle datasets download -d jacksonparker04/nba-player-stats-and-salaries-2018-2026 -p data/raw/salaries/jacksonparker04 --unzip
"""
from __future__ import annotations

import logging

import pandas as pd

from src.config import INTERIM, RAW

log = logging.getLogger(__name__)

SRC = RAW / "salaries"
COLS = ["player_name_raw", "season", "team", "salary", "source", "bref_id"]
# seasons where deocheng equals jacksonparker04 for 100% (2018, 2019) / 90% (2024) of shared rows;
# 2020-2023 deocheng values are mostly inflation-adjusted (x1.22, 1.16, 1.06, 1.03) and are not used
FILL_SEASONS = (2018, 2019, 2024)


def _deocheng_raw() -> pd.DataFrame:
    h = pd.read_csv(SRC / "deocheng/csv/public.player_salaries_historical.csv")
    h = h[h["source"] == "detailed_csv"].copy()
    h["season"] = h["season"] - 1  # end year -> start year
    return h


def _deocheng_fill() -> pd.DataFrame:
    """deocheng rows for FILL_SEASONS (values identical to jacksonparker04 there), used only for
    player-seasons jacksonparker04 lacks: it lists only players who played (Bey, injured 2024-25)."""
    h = _deocheng_raw()
    h = h[h["season"].isin(FILL_SEASONS)]
    return pd.DataFrame({
        "player_name_raw": h["player_name"], "season": h["season"], "team": h["team_abbr"],
        "salary": h["salary"], "source": "deocheng_fill", "bref_id": pd.NA,
    })


def _deocheng_hist() -> pd.DataFrame:
    h = pd.read_csv(SRC / "deocheng/csv/public.player_salaries_historical.csv")
    # 'simple_csv' rows have inconsistent season labels (e.g. Durant's rookie salary appears twice);
    # only 'detailed_csv' rows are used (label = end year, checked against Curry/LeBron/Kobe).
    h = h[h["source"] == "detailed_csv"].copy()
    h["season"] = h["season"] - 1  # end year -> start year
    h = h[h["season"].between(2000, 2016)]
    return pd.DataFrame({
        "player_name_raw": h["player_name"], "season": h["season"], "team": h["team_abbr"],
        "salary": h["salary"], "source": "deocheng_hist", "bref_id": pd.NA,
    })


def _koki_1718() -> pd.DataFrame:
    k = pd.read_csv(SRC / "koki25ando/NBA_season1718_salary.csv")
    return pd.DataFrame({
        "player_name_raw": k["Player"], "season": 2017, "team": k["Tm"],
        "salary": k["season17_18"], "source": "koki25ando", "bref_id": pd.NA,
    })


def _jackson() -> pd.DataFrame:
    j = pd.read_excel(SRC / "jacksonparker04/NBA_Player_Stats_And_Salaries_Final-v2.xlsx",
                      sheet_name="Unique_Player_Seasons")
    return pd.DataFrame({
        "player_name_raw": j["Player"], "season": j["Season"].str[:4].astype(int), "team": j["Team"],
        "salary": j["Salary"], "source": "jacksonparker04", "bref_id": pd.NA,
    })


def _contracts_snapshot_2026() -> pd.DataFrame:
    c = pd.read_csv(SRC / "deocheng/csv/public.player_contracts.csv")
    c = c[c["salary_2026_27"].notna()]
    return pd.DataFrame({
        "player_name_raw": c["player_name"], "season": 2026, "team": c["team_abbr"],
        "salary": c["salary_2026_27"], "source": "deocheng_contracts_2026", "bref_id": c["player_id"],
    })


def salary_season() -> pd.DataFrame:
    main = pd.concat([_deocheng_hist(), _koki_1718(), _jackson(), _contracts_snapshot_2026()], ignore_index=True)
    fill = _deocheng_fill()
    have = set(zip(main["player_name_raw"].str.strip(), main["season"]))
    fill = fill[[(n.strip(), y) not in have for n, y in zip(fill["player_name_raw"], fill["season"])]]
    log.info("salary_season: %d gap-fill rows from deocheng for seasons %s", len(fill), FILL_SEASONS)
    df = pd.concat([main, fill], ignore_index=True)
    df = df[df["salary"].notna() & (df["salary"] > 0)]
    df["salary"] = df["salary"].astype("int64")
    df["player_name_raw"] = df["player_name_raw"].astype(str).str.strip()
    # duplicates: same player listed for several teams in one season -> keep the largest salary
    n = len(df)
    df = (df.sort_values("salary", ascending=False)
            .drop_duplicates(["player_name_raw", "season"]).sort_values(["season", "player_name_raw"]))
    log.info("salary_season: dropped %d duplicate player-season rows", n - len(df))
    return df[COLS].reset_index(drop=True)


def build() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    df = salary_season()
    df.to_parquet(INTERIM / "salary_season.parquet", index=False)
    log.info("salary_season: %d rows, seasons %d-%d", len(df), df["season"].min(), df["season"].max())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build()


# ---------------------------------------------------------------- contracts (T1.9)

# year-over-year change inside one contract: raises <= 8% of year 1; declines of 8% of year 1 reach
# -9.5% vs the previous year by year 4 (Hardaway Jr. 2021-25), hence 0.89
SAME_CONTRACT_BAND = (0.89, 1.085)
MAX_SHARE = 0.25
MAX_YEARS = 5
VET_MIN_SHARE = 0.026                # veteran minimum is ~2.35-2.5% of cap
VET_MIN_EXPERIENCE = 7
MIN_SHARE_ANY = 0.02                 # <= 2% of cap: minimum-level deal at any experience (Bradley 2022)


def _cap() -> pd.Series:
    cap = pd.read_csv(RAW / "manual" / "salary_cap.csv")
    return cap.assign(season=cap["season"].str[:4].astype(int)).set_index("season")["cap"]


def minimum_thresholds(sal: pd.DataFrame) -> pd.Series:
    """Per season: 1.05 x the largest experience-specific minimum seen in the data.

    League-minimum salaries show up as identical amounts repeated across players with the same
    experience; the mode (count >= 3) of salaries below 3.5% of cap per (season, experience) is taken
    as that minimum. Veterans' cap hits are capped at the 2-year minimum, which this also covers."""
    cap = _cap()
    low = sal[sal["salary"] < 0.035 * sal["season"].map(cap)]
    modes = (low.groupby(["season", "experience", "salary"]).size().rename("n").reset_index()
                .sort_values("n", ascending=False).drop_duplicates(["season", "experience"]))
    modes = modes[modes["n"] >= 3]
    return 1.05 * modes.groupby("season")["salary"].max()


def build_contracts() -> pd.DataFrame:
    """Infer contracts from each player's salary series (no signing-date source exists for 2013-2025).

    A new contract starts in season t if the player had no salary in t-1, or the salary changed
    outside SAME_CONTRACT_BAND. `forced_split` marks contracts created only by the 5-year cap on
    length (low confidence: Brogdon 2024 is wrong, Curry 2022 is right); `after_gap` marks contracts that
    start after a season without salary (true signing may be earlier: Bey 2024 shows as 2025). M3 may drop both. The first four seasons of a first-round pick are one rookie-scale
    contract. Output: data/processed/contracts.parquet, reports/contracts_review.csv (40 random rows).
    """
    from src.config import PROCESSED, REPORTS

    sal = pd.read_parquet(INTERIM / "salary_season_matched.parquet")
    sal = sal[sal["player_id"].notna()].copy()
    sal["player_id"] = sal["player_id"].astype(int)
    exp = pd.read_parquet(INTERIM / "bref_season.parquet", columns=["bref_id", "season", "experience"])
    sal = sal.merge(exp, on=["bref_id", "season"], how="left")
    bp = pd.read_parquet(INTERIM / "bref_players.parquet", columns=["bref_id", "draft_year", "draft_round"])
    sal = sal.merge(bp, on="bref_id", how="left")
    cap = _cap()
    sal["share"] = sal["salary"] / sal["season"].map(cap)
    min_thr = minimum_thresholds(sal)

    sal = sal.sort_values(["player_id", "season"]).reset_index(drop=True)
    rookie = (sal["draft_round"] == 1) & sal["season"].between(sal["draft_year"], sal["draft_year"] + 3)
    prev_season = sal.groupby("player_id")["season"].shift()
    prev_salary = sal.groupby("player_id")["salary"].shift()
    prev_rookie = rookie.groupby(sal["player_id"]).shift().fillna(False).astype(bool)
    sal["after_gap"] = prev_season.notna() & (sal["season"] - prev_season > 1)
    ratio = sal["salary"] / prev_salary
    new = prev_season.isna() | (sal["season"] - prev_season > 1) | ~ratio.between(*SAME_CONTRACT_BAND)
    new = new | (rookie != prev_rookie)        # rookie scale begins / ends
    new = new & ~(rookie & prev_rookie)        # no breaks inside the rookie scale
    # contracts last at most MAX_YEARS: back-to-back extensions with steady raises look like one segment
    seg = new.groupby(sal["player_id"]).cumsum()
    pos = sal.groupby([sal["player_id"], seg]).cumcount()
    forced = (pos > 0) & (pos % MAX_YEARS == 0) & ~new
    new = new | forced
    sal["forced_split"] = forced
    sal["contract_no"] = new.groupby(sal["player_id"]).cumsum()

    last_data_season = int(sal["season"].max())
    g = sal.groupby(["player_id", "contract_no"])
    c = g.agg(
        sign_season=("season", "first"), last_season=("season", "last"), years=("season", "size"),
        first_year_salary=("salary", "first"), total_value=("salary", "sum"),
        share=("share", "first"), experience=("experience", "first"), rookie=("season", lambda s: rookie[s.index].all()),
        name=("player_name_raw", "first"), team=("team", "first"), source=("source", "first"),
        forced_split=("forced_split", "first"), after_gap=("after_gap", "first"),
    ).reset_index()
    c["ongoing"] = c["last_season"] >= last_data_season - 1  # censored: may continue beyond the data
    thr = c["sign_season"].map(min_thr)
    is_min = (c["first_year_salary"] <= thr) | (c["share"] <= MIN_SHARE_ANY) | (
        (c["experience"] >= VET_MIN_EXPERIENCE) & (c["share"] <= VET_MIN_SHARE))
    c["type"] = "regular"
    c.loc[c["share"] >= MAX_SHARE, "type"] = "max"
    c.loc[is_min, "type"] = "minimum"
    c.loc[c["rookie"], "type"] = "rookie_scale"
    c["source"] = "inferred:" + c["source"]
    c["contract_id"] = c["player_id"].astype(str) + "_" + c["sign_season"].astype(str)
    c = c[["contract_id", "player_id", "name", "team", "sign_season", "years", "first_year_salary",
           "total_value", "share", "experience", "type", "ongoing", "forced_split", "after_gap", "source"]]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    c.to_parquet(PROCESSED / "contracts.parquet", index=False)
    review_path = REPORTS / "contracts_review.csv"
    if not review_path.exists():  # never overwrite a review in progress
        review = c[c["type"].isin(["regular", "max"]) & c["sign_season"].between(2014, 2025)]
        review.sample(40, random_state=0).sort_values("sign_season").assign(
            verdict_ok="", comment="").to_csv(review_path, index=False)
    log.info("contracts: %d total; by type %s", len(c), c["type"].value_counts().to_dict())
    return c
