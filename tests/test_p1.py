import numpy as np
import pandas as pd

from src.tools import p1_simulator


def test_slot_interval_uses_only_complete_prior_cohorts_and_nearby_picks():
    history = pd.DataFrame({
        "draft_year": [2008, 2010, 2011, 2009],
        "draft_pick": [10, 20, 15, 21],
        "year3_bpm": [0.0, 10.0, 100.0, 200.0],
    })

    assert p1_simulator._slot_interval(15, 2015, history) == (1.0, 9.0)


def test_slot_interval_is_unavailable_without_prior_peers():
    history = pd.DataFrame({
        "draft_year": [2011],
        "draft_pick": [15],
        "year3_bpm": [5.0],
    })

    assert p1_simulator._slot_interval(15, 2015, history) is None


def test_conformal_widening_factor_uses_only_held_out_scores_and_never_shrinks():
    factor = p1_simulator.conformal_widening_factor(
        [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 1.0, 4.0], coverage=0.8
    )

    assert factor == 3.0


def test_conformal_widening_factor_requires_enough_calibration_rows():
    import pytest

    with pytest.raises(ValueError, match="too few calibration rows"):
        p1_simulator.conformal_widening_factor([0.0], [2.0], [1.0], coverage=0.8)


def test_simulate_p1_applies_calibrated_widening_to_every_horizon(monkeypatch):
    raw = {"years": [{"year": year, "bpm_p10": -1.0, "bpm_p50": 0.5, "bpm_p90": 2.0}
                      for year in range(1, 6)]}
    monkeypatch.setattr(p1_simulator, "_simulate_raw", lambda player_id=None, profile=None: raw.copy())
    monkeypatch.setattr(p1_simulator, "calibrate_intervals", lambda as_of_year=None: {year: 1.5 for year in range(1, 6)})

    result = p1_simulator.simulate_p1(profile={"draft_pick": 12, "as_of_year": 2020})

    assert len(result["years"]) == 5
    for year in result["years"]:
        assert year["bpm_p90"] - year["bpm_p10"] >= 3.0
        assert year["bpm_p50"] == 0.5


def test_calibration_factor_uses_only_cohorts_with_known_prior_outcomes(monkeypatch):
    import numpy as np

    rows = pd.DataFrame([
        {"draft_year": cohort, "year": year, "p10": float(cohort),
         "p90": float(cohort + 2), "actual": float(cohort + 1)}
        for cohort in range(2011, 2018) for year in range(1, 6)
    ])
    seen = []

    def capture(p10, p90, actual, coverage=0.80):
        cohorts = np.asarray(p10, dtype=float)
        seen.append(int(cohorts.max()) if len(cohorts) else None)
        return 1.0

    monkeypatch.setattr(p1_simulator, "_calibration_rows", lambda: rows)
    monkeypatch.setattr(p1_simulator, "conformal_widening_factor", capture)
    p1_simulator._cached_calibration_factors.cache_clear()
    try:
        factors = p1_simulator.calibrate_intervals(2016)
    finally:
        p1_simulator._cached_calibration_factors.cache_clear()

    assert list(factors) == [1, 2, 3, 4, 5]
    assert seen == [2015, 2014, 2013, 2012, 2011]
    assert all(cohort is None or cohort < 2016 for cohort in seen)


def _analog_pool(years, picks=None):
    picks = picks or [3] * len(years)
    return pd.DataFrame({
        "bref_id": [f"id-{year}-{i}" for i, year in enumerate(years)],
        "draft_year": years,
        "draft_pick": picks,
        "draft_age": [19.5] * len(years),
        "height_in": [78.0] * len(years),
        "weight_lb": [210.0] * len(years),
        "wingspan_in": [82.0] * len(years),
        "position": ["G"] * len(years),
    })


def test_time_machine_analog_selection_excludes_cohorts_after_as_of_minus_five():
    pool = _analog_pool([2009, 2010, 2011, 2012, 2013])

    selected = p1_simulator._select_analogs(pool, 3, 19.5, {}, last_known_draft=2011)

    assert set(selected["draft_year"]) == {2009, 2010, 2011}


def test_profile_without_physical_fields_still_selects_analogs():
    pool = _analog_pool([2010, 2011, 2012], picks=[2, 3, 4])

    selected = p1_simulator._select_analogs(pool, 3, 19.5, {}, last_known_draft=2012)

    assert len(selected) == 3
    assert np.isfinite(selected["_distance"]).all()


def test_non_played_season_stays_at_replacement_despite_shift():
    assert p1_simulator._shift_played_bpm(-0.5, 100, 5.0) == p1_simulator.data.REPLACEMENT_BPM
    assert p1_simulator._shift_played_bpm(-0.5, 300, 5.0) == 4.5


def test_slot_history_keeps_no_year_three_row_as_replacement(monkeypatch):
    draft = pd.DataFrame({
        "draft_year": [2010, 2010, 2010], "pick": [3, 4, 5], "person_id": [11, 12, 13],
        "name": ["a", "b", "c"], "bref_id": ["recorded-low-minutes", "no-year-three-row", None],
        "played": [True, True, False],
    })
    seasons = pd.DataFrame({
        "bref_id": ["recorded-low-minutes", "no-year-three-row"],
        "season": [2012, 2011], "bpm": [5.0, 9.0], "mp": [100.0, 500.0],
    })
    monkeypatch.setattr(p1_simulator.career_forecast, "draft_list", lambda: draft)
    monkeypatch.setattr(p1_simulator.data, "bref_season", lambda: seasons)
    p1_simulator._slot_history.cache_clear()

    try:
        history = p1_simulator._slot_history().set_index("bref_id")
    finally:
        p1_simulator._slot_history.cache_clear()

    assert set(history.index) == {"recorded-low-minutes", "no-year-three-row", "nba_13"}
    assert history.loc["recorded-low-minutes", "year3_row_exists"]
    assert history.loc["recorded-low-minutes", "year3_bpm"] == p1_simulator.data.REPLACEMENT_BPM
    for bust in ("no-year-three-row", "nba_13"):  # no year-3 row, or never played in the NBA at all
        assert not history.loc[bust, "year3_row_exists"]
        assert history.loc[bust, "year3_bpm"] == p1_simulator.data.REPLACEMENT_BPM
        assert history.loc[bust, "year3_minutes"] == 0.0


def test_slot_peers_include_all_known_year_three_draftees_only(monkeypatch):
    history = pd.DataFrame({
        "bref_id": ["old", "bust", "last-known", "not-played-yet", "unknown", "wrong-pick"],
        "draft_year": [2010, 2011, 2013, 2014, 2015, 2012],
        "draft_pick": [3, 8, 3, 3, 3, 9],
        "year3_bpm": [0.0, -2.0, 2.0, 1.0, -2.0, 3.0],
        "year3_row_exists": [True, False, True, True, False, True],
        "year3_minutes": [300.0, 0.0, 400.0, 500.0, 0.0, 300.0],
    })
    monkeypatch.setattr(p1_simulator, "_slot_history", lambda: history)
    monkeypatch.setattr(p1_simulator.data, "bref_season", lambda: pd.DataFrame({"season": [2000, 2016]}))

    peers = p1_simulator._slot_peers(3, as_of_year=2016)

    # draft day 2016: the 2016-17 season is not played yet, so year 3 must be <= 2015-16
    assert set(peers.bref_id) == {"old", "bust", "last-known"}
    assert "not-played-yet" not in set(peers.bref_id)  # 2014 draft: year 3 = 2016-17
    assert "unknown" not in set(peers.bref_id)
    assert "wrong-pick" not in set(peers.bref_id)
    assert (peers.draft_year + 2 <= 2015).all()


def test_simulate_serves_five_year_slot_baseline_with_existing_schema(monkeypatch):
    peers = pd.DataFrame({
        "bref_id": ["a", "b"], "draft_year": [2010, 2011], "draft_pick": [3, 4],
        "year3_row_exists": [True, False], "year3_bpm": [2.0, -2.0],
        "year3_minutes": [300.0, 0.0],
    })
    season_rows = []
    for bid, draft, values in [("a", 2010, [(2.0, 300.0)] * 5),
                               ("b", 2011, [(20.0, 500.0)] * 5)]:
        for year, (bpm, minutes) in enumerate(values):
            season_rows.append({"bref_id": bid, "season": draft + year,
                                "bpm": bpm, "mp": minutes})
    bref = pd.DataFrame(season_rows)
    monkeypatch.setattr(p1_simulator, "_rookie", lambda player_id, profile: (3, 19.5, None, None))
    monkeypatch.setattr(p1_simulator, "_slot_peers", lambda pick, as_of_year: peers)
    monkeypatch.setattr(p1_simulator.data, "bref_season", lambda: bref)
    monkeypatch.setattr(p1_simulator, "_salary_share", lambda: {
        ("a", 2010 + year): 0.10 for year in range(5)
    } | {("b", 2011 + year): 0.20 for year in range(5)})
    monkeypatch.setattr(p1_simulator, "_fair_share_map", lambda keys: {key: 0.15 for key in keys})
    monkeypatch.setattr(p1_simulator, "_value_map", lambda seasons: {})
    monkeypatch.setattr(p1_simulator, "_league_vi_median", lambda through=None: 1.0)
    monkeypatch.setattr(p1_simulator.data, "bref_to_player_id", lambda: pd.DataFrame({
        "bref_id": ["a", "b"], "player_id": [1, 2],
    }))
    monkeypatch.setattr(p1_simulator.data, "cap_now", lambda: 100.0)

    result = p1_simulator.simulate(profile={"draft_pick": 3, "age": 19.5, "as_of_year": 2016})

    assert set(result) == {"years", "value_per_dollar", "share_below_repl_y3", "verdict", "analogs"}
    assert isinstance(result["value_per_dollar"], float)
    assert isinstance(result["share_below_repl_y3"], float)
    assert result["verdict"] in {"TAKE", "DON'T TAKE"}
    assert result["analogs"] == [{"bref_id": "a", "draft_year": 2010},
                                  {"bref_id": "b", "draft_year": 2011}]
    assert len(result["years"]) == 5
    for year in result["years"]:
        assert set(year) == {"year", "bpm_p10", "bpm_p50", "bpm_p90", "min_p50",
                             "salary_share_p50", "fair_usd"}
        assert year["bpm_p10"] <= year["bpm_p50"] <= year["bpm_p90"]
        assert year["bpm_p50"] == 0.0  # no-year-three player is replacement across all five years
        assert year["min_p50"] == 150.0  # no-year-three player contributes zero minutes
        assert np.isclose(year["fair_usd"], 15.0)
    assert result["share_below_repl_y3"] == 0.5


def test_simulate_p1_still_runs(monkeypatch):
    result = {"years": [{"year": year, "bpm_p10": -1.0, "bpm_p50": 0.0,
                         "bpm_p90": 1.0} for year in range(1, 6)],
              "value_per_dollar": 1.0, "share_below_repl_y3": 0.1,
              "verdict": "TAKE", "analogs": []}
    monkeypatch.setattr(p1_simulator, "_simulate_raw", lambda player_id=None, profile=None: result.copy())
    monkeypatch.setattr(p1_simulator, "calibrate_intervals", lambda as_of_year=None: {y: 1.0 for y in range(1, 6)})

    assert p1_simulator.simulate_p1(profile={"draft_pick": 3, "age": 19.5})["verdict"] == "TAKE"


def test_slot_history_counts_draftees_who_never_played():
    history = p1_simulator._slot_history()
    cohort = history[history["draft_year"].between(2015, 2020)]
    assert len(cohort) == 360  # every pick of six drafts, not only players with B-Ref rows
    never = cohort[cohort["bref_id"].str.startswith(p1_simulator.NEVER_PLAYED_PREFIX)]
    assert len(never) == 31
    assert (~never["year3_row_exists"]).all() and (never["year3_bpm"] == p1_simulator.data.REPLACEMENT_BPM).all()
    assert (never["year3_minutes"] == 0).all()
    assert history["bref_id"].is_unique


def test_simulate_analogs_are_valid_for_the_api():
    result = p1_simulator.simulate(profile={"draft_pick": 50, "age": 21.0})
    ids = [a["bref_id"] for a in result["analogs"]]
    assert any(i.startswith(p1_simulator.NEVER_PLAYED_PREFIX) for i in ids)
    assert len(ids) == len(set(ids))
    for a in result["analogs"]:
        assert set(a) == {"bref_id", "draft_year"}
        assert isinstance(a["bref_id"], str) and a["bref_id"] and isinstance(a["draft_year"], int)
    assert result["verdict"] in ("TAKE", "DON'T TAKE")


def _clear_p1_caches():
    for f in (p1_simulator._slot_history, p1_simulator._salary_share, p1_simulator._league_vi_median,
              p1_simulator._m4_season_values, p1_simulator.career_forecast.draft_list):
        f.cache_clear()


def test_simulate_does_not_see_the_as_of_season_or_later(monkeypatch):
    """Poison the future: on draft day of as_of the as_of season is not played yet, so overwriting every
    season >= as_of (B-Ref and player_seasons) must not change simulate()."""
    as_of = 2018
    profile = {"draft_pick": 12, "age": 20.0, "as_of_year": as_of}
    _clear_p1_caches()
    clean = p1_simulator.simulate(profile=profile)

    bref = p1_simulator.data.bref_season().copy()
    late = bref["season"] >= as_of
    for col in ("g", "gs", "mp", "bpm", "obpm", "dbpm", "ws", "vorp", "pts"):
        bref.loc[late, col] = -12345
    ps = p1_simulator.data.player_seasons().copy()
    late_ps = ps["season"] >= as_of
    for col in ps.columns:
        if col not in ("player_id", "season") and pd.api.types.is_float_dtype(ps[col]):
            ps.loc[late_ps, col] = -12345.0
    monkeypatch.setattr(p1_simulator.data, "bref_season", lambda: bref)
    monkeypatch.setattr(p1_simulator.data, "player_seasons", lambda: ps)
    _clear_p1_caches()
    try:
        poisoned = p1_simulator.simulate(profile=profile)
    finally:
        monkeypatch.undo()
        _clear_p1_caches()
    assert poisoned == clean
    assert max(a["draft_year"] for a in clean["analogs"]) + 2 <= as_of - 1
