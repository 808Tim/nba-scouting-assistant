import numpy as np
import pandas as pd

from src.models import m3_salary


def test_m3_random_search_is_seeded_and_respects_search_ranges():
    first = m3_salary._candidate_specs(seed=123, draws=15)
    second = m3_salary._candidate_specs(seed=123, draws=15)

    assert first == second
    assert {name for name, _ in first} >= {"ridge", "random_forest"}
    for name in {name for name, _ in first}:
        params = [p for family, p in first if family == name]
        assert len(params) == 15
    for name, params in first:
        if name == "ridge":
            assert 1e-3 <= params["alpha"] <= 1e3
        elif name == "random_forest":
            assert 300 <= params["n_estimators"] <= 800
            assert 4 <= params["max_depth"] <= 16
            assert 5 <= params["min_samples_leaf"] <= 50
            assert 0.3 <= params["max_features"] <= 1.0
        else:
            assert 0.01 <= params["learning_rate"] <= 0.1
            assert 15 <= params.get("num_leaves", params.get("max_leaves")) <= 63
            assert 3 <= params["max_depth"] <= 8
            assert 10 <= params.get("min_child_samples", params.get("min_child_weight")) <= 100
            assert 0.6 <= params["subsample"] <= 1.0
            assert 0.6 <= params["colsample_bytree"] <= 1.0


def test_m3_cold_start_drops_all_missing_t2_and_delta_features():
    frame = pd.DataFrame({feature: [np.nan, np.nan] for feature in m3_salary.FEATURES})
    frame["t1_ppg"] = [10.0, 12.0]

    active = m3_salary._active_features(frame)

    assert "t1_ppg" in active
    assert not any(feature.startswith(("t2_", "delta_")) for feature in active)
