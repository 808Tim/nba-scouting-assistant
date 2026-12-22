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


# ---------------------------------------------------------------- step 2: forecast

LEBRON, DURANT, SEXTON, WEMBY = 2544, 201142, 1629012, 1641705
YEAR_KEYS = {"year", "season", "age", "p_in_league", "bpm", "mpg", "pts", "reb", "ast", "dbpm", "blk", "stl",
             "salary_share", "salary_usd"}
TRIPLES = ["bpm", "mpg", "pts", "reb", "ast", "dbpm", "blk", "stl", "salary_share", "salary_usd"]


@pytest.fixture(scope="module")
def typical():
    return cf.forecast(SEXTON)


def test_forecast_format(typical):
    f = typical
    assert {"player_id", "as_of", "age_now", "role", "current", "years", "analogs", "flags"} <= set(f)
    assert f["player_id"] == SEXTON and f["as_of"] == LIVE_SEASON
    assert f["role"] in {"offensive", "defensive"}
    for key in ("bpm", "pts", "reb", "ast", "dbpm", "blk", "stl", "mpg"):
        assert np.isfinite(f["current"][key])
    assert [y["year"] for y in f["years"]] == [1, 2, 3, 4, 5]
    for y in f["years"]:
        assert YEAR_KEYS <= set(y)
        assert y["season"] == LIVE_SEASON + y["year"]
        for key in TRIPLES:
            assert len(y[key]) == 3
    assert len(f["analogs"]) == cf.K_ANALOGS
    assert set(f["analogs"][0]) == {"bref_id", "name", "season", "age", "sim"}
    sims = [a["sim"] for a in f["analogs"]]
    assert sims == sorted(sims, reverse=True)
    assert "salary_flat" in f["flags"]


def test_quantiles_ordered_and_probabilities(typical):
    for y in typical["years"]:
        for key in TRIPLES + ["bpm_rule"]:
            p10, p50, p90 = y[key]
            assert p10 <= p50 <= p90
        assert 0 <= y["p_in_league"] <= 1
    p = [y["p_in_league"] for y in typical["years"]]
    assert all(b <= a + 1e-12 for a, b in zip(p, p[1:]))


def test_player_is_never_his_own_analog():
    for pid in (SEXTON, WEMBY, DURANT):
        f = cf.forecast(pid)
        own = cf._bref_id(pid)
        assert own not in {a["bref_id"] for a in f["analogs"]}
        assert len({a["bref_id"] for a in f["analogs"]}) == len(f["analogs"])  # one season per analog


def test_unknown_player():
    with pytest.raises(data.PlayerNotFound):
        cf.forecast(-1)


def test_forecast_2016_sees_nothing_later(monkeypatch):
    cf.clear_caches()
    f = cf.forecast(DURANT, as_of=2016)
    assert f["current"]["seasons"] == [2015, 2016]
    assert max(a["season"] for a in f["analogs"]) <= 2011
    assert [y["season"] for y in f["years"]] == list(range(2017, 2022))

    bref = data.bref_season().copy()
    bref.loc[bref["season"] > 2016, CF_POISON_COLS] = -12345.0
    cf.clear_caches()
    monkeypatch.setattr(cf.data, "bref_season", lambda: bref)
    try:
        poisoned = cf.forecast(DURANT, as_of=2016)
    finally:
        cf.clear_caches()
    assert poisoned == f


CF_POISON_COLS = ["bpm", "obpm", "dbpm", "mp", "pts", "trb", "ast", "stl", "blk", "age",
                  "pts_per_100_poss", "usg_percent", "ts_percent"]


def test_age_cap_lebron():
    f = cf.forecast(LEBRON)  # 42 in 2026-27
    assert f["age_now"] > 40 and f["years"] == [] and f["analogs"] == []
    assert "age_cap" in f["flags"] and np.isfinite(f["current"]["bpm"])
    f = cf.forecast(LEBRON, as_of=2022)  # 38 in 2022-23: forecast for 39 and 40 only
    assert [y["age"] for y in f["years"]] == [39, 40]
    assert "age_cap" in f["flags"]


# ---------------------------------------------------------------- step 3: backtest

from src.tools import career_backtest as bt  # noqa: E402


def test_split_dev_truth_known_before_final():
    assert max(bt.DEV_YEARS) + cf.HORIZON <= min(bt.FINAL_YEARS)
    assert max(bt.FINAL_YEARS) + cf.HORIZON <= cf.LAST_KNOWN


def test_shown_triples_need_regular_role():
    f = cf.forecast(201950)  # Jrue Holiday, 36: few analogs still play 250+ min at 40
    last = f["years"][-1]
    assert last["n_survivors"] < cf.MIN_SURVIVORS and "few_survivors" in f["flags"]
    assert all(y["n_survivors"] <= cf.K_ANALOGS for y in f["years"])


def test_backtest_and_baselines_see_nothing_after_as_of(monkeypatch):
    as_of = 2010
    keys = bt.players(as_of).iloc[::12].reset_index(drop=True)  # a spread of ~30 players
    cf.clear_caches()
    clean = bt.predict(as_of, keys=keys)
    assert {"a_bpm_rule", "b_bpm_rule", "c_age", "c_agemin", "a_pts", "b_pts"} <= set(clean.columns)

    bref = data.bref_season().copy()
    bref.loc[bref["season"] > as_of, CF_POISON_COLS + ["g", "gs"]] = -12345.0
    monkeypatch.setattr(cf.data, "bref_season", lambda: bref)
    cf.clear_caches()
    try:
        poisoned = bt.predict(as_of, keys=keys)
    finally:
        cf.clear_caches()
    pd.testing.assert_frame_equal(clean, poisoned)


# ---------------------------------------------------------------- step 4: pick expectations

PICK_KEYS = {"pick", "n_peers", "p_in_league_y3", "p_rotation", "p_starter", "bpm_y3", "salary_share_y4_5", "flags"}


def test_pick_format_and_errors():
    r = cf.pick_expectations(10)
    assert PICK_KEYS <= set(r)
    for key in ("p_in_league_y3", "p_rotation", "p_starter"):
        assert 0 <= r[key] <= 1
    for key in ("bpm_y3", "salary_share_y4_5"):
        assert len(r[key]) == 3 and r[key][0] <= r[key][1] <= r[key][2]
    assert r["p_starter"] <= r["p_in_league_y3"] and r["p_rotation"] <= r["p_in_league_y3"]
    for bad in (0, 61, -3, 2.5, True):
        with pytest.raises(ValueError):
            cf.pick_expectations(bad)


def test_pick_counts_never_played_draftees():
    d = cf.draft_list()
    assert len(d[d["draft_year"] == 2015]) == 60  # full draft, not only players with B-Ref rows
    r = cf.pick_expectations(50)
    window = d[((d["pick"] - 50).abs() <= 5) & (d["draft_year"] + 2 <= LIVE_SEASON - 1)]
    assert r["n_peers"] == len(window) and r["n_never_played"] > 0
    # every never-played draftee counts as out of the league in year 3
    assert r["p_in_league_y3"] <= (r["n_peers"] - r["n_never_played"]) / r["n_peers"] + 1e-12
    bp = data.bref_players().dropna(subset=["draft_year"])
    assert bp.loc[bp["draft_year"] >= 2000, "bref_id"].isin(set(d["bref_id"].dropna())).all()


def test_pick_no_future_cohorts(monkeypatch):
    r = cf.pick_expectations(10, as_of=2016)
    assert r["cohorts"][1] == 2013  # year 3 = 2015-16, the last season completed before the 2016 draft
    assert r["salary_cohorts"] == [2010, 2011]  # years 4-5 <= 2015-16, cap data from 2013-14

    bref = data.bref_season().copy()
    bref.loc[bref["season"] > 2015, ["g", "gs", "mp", "bpm"]] = -12345.0
    sal = cf._salary_table().copy()
    sal[sal.index.get_level_values("season") > 2015] = 1e12
    cf.clear_caches()
    monkeypatch.setattr(cf.data, "bref_season", lambda: bref)
    monkeypatch.setattr(cf, "_salary_table", lambda: sal)
    try:
        poisoned = cf.pick_expectations(10, as_of=2016)
    finally:
        cf.clear_caches()
    assert poisoned == r


def test_pick_1_beats_pick_50():
    top, late = cf.pick_expectations(1), cf.pick_expectations(50)
    for key in ("p_in_league_y3", "p_rotation", "p_starter"):
        assert top[key] > late[key] + 0.3
    assert top["bpm_y3"][1] > late["bpm_y3"][1] and top["bpm_y3"][2] > late["bpm_y3"][2]
    assert top["salary_share_y4_5"][1] > late["salary_share_y4_5"][1]
    assert top["n_never_played"] == 0 and late["n_never_played"] > 50
