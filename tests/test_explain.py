"""SHAP drivers of M2 (T4.4): additivity, stability over seeds, output format, live-season scaling."""
import math

import numpy as np
import pandas as pd
import pytest

from src import data
from src import features as F
from src.config import LIVE_SEASON
from src.models import m2_potential as m2
from src.tools import explain

pytestmark = pytest.mark.skipif(not F.OUT.exists(), reason="run python -m src.features first")

M2 = ("m2a", "m2b")


@pytest.fixture(scope="module")
def rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    return m2._split_rows()


@pytest.fixture(scope="module")
def live() -> pd.DataFrame:
    f = pd.read_parquet(F.OUT)
    return m2.serving_rows(f[f["season"] == LIVE_SEASON])


@pytest.mark.parametrize("model", M2)
def test_additivity(rows, live, model):
    """phi_0 + sum(phi) = the explained output, on all validation rows and all live rows, also after grouping."""
    pipe = m2._load(model)["model"]
    for x in (rows[1], live):
        assert len(x) >= 50
        phi, base = explain.contributions(pipe, x)
        out = explain.model_output(pipe, x)
        assert list(phi.columns) == F.FEATURES
        np.testing.assert_allclose(base + phi.sum(axis=1), out, rtol=0, atol=1e-6)
        np.testing.assert_allclose(base + explain.by_group(phi).sum(axis=1), out, rtol=0, atol=1e-6)


def test_explained_output_is_the_served_model(rows):
    """m2a: the prediction itself. m2b: the uncalibrated probability; the calibrator turns it into p_starter."""
    va = rows[1]
    out = m2.predict_frame(va)
    a, b = m2._load("m2a"), m2._load("m2b")
    np.testing.assert_allclose(explain.model_output(a["model"], va), out["bpm_t2"], atol=1e-6)
    p = explain.model_output(b["model"], va)
    assert b["name"] == "RandomForest" and 0 <= p.min() and p.max() <= 1
    np.testing.assert_allclose(b["calibrator"].predict(p), out["p_starter"], atol=1e-6)


@pytest.mark.parametrize("model", M2)
def test_top5_groups_stable_over_seeds(rows, model):
    """Refits with the tuned parameters and seeds 0, 1, 2 pass the stability criterion explain.is_stable."""
    s = m2._load(model)
    imp = explain.seed_importance(s["name"], s["params"], *rows, model)
    assert len(imp) == 3 and explain.is_stable(imp), imp


def test_stability_accepts_near_ties_only():
    a = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "e": 1.00, "f": 0.95})
    swapped = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "e": 0.90, "f": 1.00})
    moved = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "e": 0.50, "f": 1.00})
    assert explain.is_stable([a, swapped]) and not explain.is_stable([a, swapped], tie=0)
    assert not explain.is_stable([a, moved])


M3_SEASON = 2024  # awards of 2025 are not in the data yet


@pytest.fixture(scope="module")
def m3_x() -> pd.DataFrame:
    ps = data.player_seasons()
    ids = ps.loc[(ps["season"] == M3_SEASON) & ps["train_eligible"], "player_id"]
    return explain.m3_rows(ids.tolist(), M3_SEASON)


def test_m3_is_a_real_tree_model():
    from src.models import m3_salary
    assert not m3_salary.IS_STUB and explain.m3_model()["model_name"] in explain.M3_TREES


def test_m3_additivity(m3_x):
    """phi_0 + sum(phi) = M3 share before clipping, on every player with >= 250 minutes, also after grouping.

    Tolerance explain.M3_ADDITIVITY_TOL (1e-5), not the 1e-6 of M2: XGBoost computes in single precision, the error
    is 2.5e-7 on this Mac and may be larger with another summation order (other OS or build)."""
    tol = explain.M3_ADDITIVITY_TOL
    assert len(m3_x) >= 50
    phi, base = explain.m3_contributions(m3_x)
    out = explain.m3_output(m3_x)
    np.testing.assert_allclose(base + phi.sum(axis=1), out, rtol=0, atol=tol)
    np.testing.assert_allclose(base + explain.m3_by_group(phi).sum(axis=1), out, rtol=0, atol=tol)
    pid = int(m3_x.index[0])
    d = explain.top_drivers(pid, M3_SEASON, "m3", n=len(explain.M3_GROUPS))
    assert base + sum(g["phi"] for g in d) == pytest.approx(out[0], abs=tol)


def test_m3_groups_cover_every_input():
    from src.models import m3_salary
    groups = {c: explain.m3_group(c) for c in m3_salary.FEATURES}
    assert set(groups.values()) == set(explain.M3_GROUPS) and set(explain.M3_GROUPS) - set(F.FEATURE_GROUPS) == {"scoring_volume"}
    assert sorted(c for c, g in groups.items() if g == "scoring_volume") == ["t1_ppg", "t2_ppg"]
    assert all(explain.m3_group(c) == "change" for c in m3_salary.FEATURES if c.startswith("delta_"))
    assert explain.m3_group("missingindicator_t2_br_bpm") == "impact"


def test_m3_top5_groups_stable_over_seeds(m3_x):
    imp = explain.m3_seed_importance(m3_x)
    assert len(imp) == 3 and explain.is_stable(imp), imp


@pytest.mark.parametrize("model", explain.MODELS)
def test_output_format(live, model):
    ids = [(int(p), LIVE_SEASON) for p in live["player_id"].sample(10, random_state=0)] + [(203999, 2020)]
    for pid, season in ids:
        d = explain.top_drivers(pid, season, model)
        assert len(d) == 3 and all(set(x) == {"group", "value", "phi"} for x in d)
        assert all(isinstance(x["group"], str) and type(x["value"]) is float and type(x["phi"]) is float for x in d)
        assert all(math.isfinite(x["value"]) and math.isfinite(x["phi"]) for x in d)
        size = [abs(x["phi"]) for x in d]
        assert size == sorted(size, reverse=True)
    for bad in [(-1, LIVE_SEASON), (203999, 2013)]:
        with pytest.raises(data.PlayerNotFound):
            explain.top_drivers(*bad, model)
    with pytest.raises(ValueError):
        explain.top_drivers(203999, 2020, "m9")


def test_groups_cover_all_features():
    assert set(explain.GROUPS) == set(F.FEATURE_GROUPS)
    assert all(feature in F.FEATURE_GROUPS[g] for g, (_, feature, _, _) in explain.GROUPS.items())


@pytest.mark.parametrize("model", M2)
def test_all_drivers_sum_to_the_live_prediction(live, model):
    """top_drivers explains the scaled live row, the one predict_frame uses."""
    x = live.sort_values("min").tail(1)
    pipe = m2._load(model)["model"]
    d = explain.top_drivers(int(x["player_id"].iloc[0]), LIVE_SEASON, model, n=len(explain.GROUPS))
    base = explain.contributions(pipe, x)[1]
    assert base + sum(g["phi"] for g in d) == pytest.approx(explain.model_output(pipe, x)[0], abs=1e-6)


def test_m3_rows_loads_m3_before_its_features(monkeypatch):
    """Regression: on a first run (no M3 artifact) feature_matrix returned the PPG fallback columns because
    M3 was trained only after it. No real training here: both calls are replaced and their order recorded."""
    calls = []
    monkeypatch.setattr(explain, "m3_model", lambda: calls.append("m3_model") or {})

    def fake_feature_matrix(ids, season):
        calls.append("feature_matrix")
        return pd.DataFrame({"x": [1.0] * len(ids)}, index=ids)

    monkeypatch.setattr(explain.m3_salary, "feature_matrix", fake_feature_matrix)
    out = explain.m3_rows([7, 3], 2024)
    assert calls == ["m3_model", "feature_matrix"]
    assert list(out.index) == [7, 3]
