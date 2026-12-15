import pandas as pd
import pytest

from src.config import PROCESSED

PS = PROCESSED / "player_seasons.parquet"
pytestmark = pytest.mark.skipif(not PS.exists(), reason="run python -m src.build_dataset first")


def test_one_row_per_player_season():
    ps = pd.read_parquet(PS, columns=["player_id", "season"])
    assert not ps.duplicated().any()


def test_sources_agree_on_scoring():
    ps = pd.read_parquet(PS, columns=["train_eligible", "p100_pts", "br_pts_per_100_poss"])
    e = ps[ps["train_eligible"]].dropna()
    assert e["p100_pts"].corr(e["br_pts_per_100_poss"]) > 0.98


def test_shares_in_range():
    ps = pd.read_parquet(PS, columns=["min_pct", "sz_ra_freq", "salary_pct_cap"])
    assert ps["min_pct"].dropna().between(0, 1).all()
    assert ps["sz_ra_freq"].dropna().between(0, 1).all()
    # up to 0.6: old contracts exceed the 35% max (Kobe Bryant 2013-14: 52% of cap)
    assert ps["salary_pct_cap"].dropna().between(0, 0.6).all()
