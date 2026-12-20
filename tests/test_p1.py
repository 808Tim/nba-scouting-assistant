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
