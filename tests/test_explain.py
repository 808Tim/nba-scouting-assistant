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


def _stable_up_to_ties(importances: list[pd.Series], k: int = 5, tie: float = 0.25) -> bool:
    """importances: one Series per seed, sorted with the largest first."""
    lead = {g for s in importances for g in s.index[:k]}
    return all(s[g] >= (1 - tie) * s.iloc[k - 1] for s in importances for g in lead)


@pytest.mark.parametrize("model", M2)
def test_top5_groups_stable_over_seeds(rows, model):
    """Refits with the tuned parameters and seeds 0, 1, 2 have the same five leading groups, up to near ties.

    Places 5 and 6 of M2a are almost equal and can swap on another platform. A group that leads for one seed must
    therefore reach at least 75% of the fifth importance for every other seed."""
    s = m2._load(model)
    tr, va = rows
    imp = [explain.global_importance(m2.fit(s["name"], s["params"] | {"random_state": seed}, tr, model), va)
           for seed in (0, 1, 2)]
    assert _stable_up_to_ties(imp), imp


def test_near_tie_rule():
    a = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "e": 1.00, "f": 0.95})
    swapped = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "f": 1.00, "e": 0.90})
    moved = pd.Series({"a": 9.0, "b": 8.0, "c": 7.0, "d": 6.0, "f": 1.00, "e": 0.50})
    assert _stable_up_to_ties([a, swapped]) and not _stable_up_to_ties([a, moved])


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
