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


def test_simulate_applies_calibrated_widening_to_every_horizon(monkeypatch):
    raw = {"years": [{"year": year, "bpm_p10": -1.0, "bpm_p50": 0.5, "bpm_p90": 2.0}
                      for year in range(1, 6)]}
    monkeypatch.setattr(p1_simulator, "_simulate_raw", lambda player_id=None, profile=None: raw.copy())
    monkeypatch.setattr(p1_simulator, "calibrate_intervals", lambda as_of_year=None: {year: 1.5 for year in range(1, 6)})

    result = p1_simulator.simulate(profile={"draft_pick": 12, "as_of_year": 2020})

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
