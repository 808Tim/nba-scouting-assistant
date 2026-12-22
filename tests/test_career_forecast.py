import numpy as np
import pandas as pd
import pytest

from src import data
from src.config import LIVE_SEASON
from src.tools import career_forecast as cf


@pytest.fixture(scope="module")
def table():
    return cf.build(data.bref_season())


def _row(table, bref_id, season):
    r = table[(table["bref_id"] == bref_id) & (table["season"] == season)]
    assert len(r) == 1
    return r.iloc[0]


def test_unique_key(table):
    assert not table.duplicated(["bref_id", "season"]).any()
    assert len(table) == (data.bref_season()["g"] >= 1).sum()


def test_retired_player(table):
    # Tim Duncan: last season 2015-16
    r = _row(table, "duncati01", 2013)
    assert r["in_league_h1"] == 1 and r["bpm_rule_h1"] == pytest.approx(5.1)
    assert r["in_league_h2"] == 1 and r["bpm_rule_h2"] == pytest.approx(3.0)
    for h in (3, 4, 5):
        assert r[f"in_league_h{h}"] == 0
        assert r[f"bpm_rule_h{h}"] == cf.REPLACEMENT_BPM
        assert np.isnan(r[f"bpm_h{h}"]) and np.isnan(r[f"g_h{h}"])


def test_gap_year(table):
    # Kevin Durant: missed all of 2019-20, back in 2020-21
    r = _row(table, "duranke01", 2017)
    assert r["in_league_h1"] == 1 and r["bpm_rule_h1"] == pytest.approx(5.5)
    assert r["in_league_h2"] == 0 and r["bpm_rule_h2"] == cf.REPLACEMENT_BPM
    assert np.isnan(r["mp_h2"])
    assert r["in_league_h3"] == 1 and r["bpm_rule_h3"] == pytest.approx(7.2)
    assert r["age_h3"] == 32 and r["mpg_h3"] == pytest.approx(1157 / 35)


def test_low_minutes_rule(table):
    # Shaun Livingston: missed 2007-08, then 231 min in 2008-09 (< 250 -> -2.0)
    r = _row(table, "livinsh01", 2006)
    assert r["in_league_h1"] == 0 and r["bpm_rule_h1"] == cf.REPLACEMENT_BPM
    assert r["in_league_h2"] == 1 and r["mp_h2"] == 231
    assert r["bpm_h2"] == pytest.approx(-2.5) and r["bpm_rule_h2"] == cf.REPLACEMENT_BPM


def test_active_player_future_unknown(table):
    # LeBron James: active; 2026 (live) is never truth
    r = _row(table, "jamesle01", 2022)
    assert [r[f"in_league_h{h}"] for h in (1, 2, 3)] == [1, 1, 1]
    assert r["bpm_rule_h3"] == pytest.approx(3.5)
    for h in (4, 5):
        assert np.isnan(r[f"in_league_h{h}"]) and np.isnan(r[f"bpm_rule_h{h}"])
    r = _row(table, "jamesle01", 2025)
    assert all(np.isnan(r[f"{c}_h{h}"]) for c in cf.FUTURE_COLS for h in range(1, 6))


def test_no_live_season_as_truth(table):
    assert cf.LAST_KNOWN == LIVE_SEASON - 1
    for h in range(1, cf.HORIZON + 1):
        late = table["season"] + h > cf.LAST_KNOWN
        assert late.any()
        assert table.loc[late, [f"{c}_h{h}" for c in cf.FUTURE_COLS]].isna().all().all()
        early = ~late
        assert table.loc[early, f"in_league_h{h}"].isin([0, 1]).all()
        assert table.loc[early, f"bpm_rule_h{h}"].notna().mean() > 0.999
    with pytest.raises(ValueError):
        cf.trajectories(LIVE_SEASON)


def test_pool_as_of_2016_sees_nothing_later(table, monkeypatch):
    pool = cf.trajectories(2016)
    assert pool["season"].max() == 2011
    assert pool["season"].min() == 2000

    # poison every season after 2016: any leak would show up as these values
    bref = data.bref_season().copy()
    late = bref["season"] > 2016
    bref.loc[late, ["bpm", "mp", "pts", "age"]] = -12345.0
    cf._built.cache_clear()
    monkeypatch.setattr(cf.data, "bref_season", lambda: bref)
    poisoned = cf.trajectories(2016)
    cf._built.cache_clear()
    pd.testing.assert_frame_equal(pool, poisoned)
    future = [f"{c}_h{h}" for c in cf.FUTURE_COLS for h in range(1, 6)]
    assert not (poisoned[future] == -12345.0).any().any()

    # same rows as the full table restricted to s + 5 <= 2016
    full = table[table["season"] <= 2011].drop(columns="last_known").reset_index(drop=True)
    pd.testing.assert_frame_equal(pool.drop(columns="last_known"), full)
