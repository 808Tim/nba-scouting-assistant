"""Leakage tests (T3.4): the features of row (player, t) must not depend on any season after t.

One documented exception (PLAN 0.3): `archetype` comes from M1 clusters fitted on the whole m2 train range
(2013-2018) without target information. It has its own test; every other feature gets the strict one.
"""
import numpy as np
import pandas as pd
import pytest

from src import data
from src import features as F
from src.config import PROCESSED, SEASONS
from src.models import m1_similarity as m1

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists() or not F.OUT.exists(),
                                reason="run python -m src.features first")

N_ROWS, SEED = 200, 42
TRAIN_END = int(SEASONS["splits"]["m2"]["train"][1])
STRICT = [f for f in F.FEATURES if f != "archetype"]


@pytest.fixture(scope="module")
def stored() -> pd.DataFrame:
    return pd.read_parquet(F.OUT)


def _truncated(t: int) -> pd.DataFrame:
    """player_seasons as it looked at the end of season t: later seasons physically removed."""
    ps = data.player_seasons()
    ps = ps[ps["season"] <= t].reset_index(drop=True)
    assert ps["season"].max() == t
    return ps


def test_features_rebuilt_from_past_only(stored):
    sample = stored.sample(N_ROWS, random_state=SEED)
    diffs = []
    for t, rows in sample.groupby("season"):  # rows of one season share the same truncated table
        rebuilt = F.make_features(_truncated(int(t)), data.players(), with_archetype=False).set_index(F.KEY)
        want = rows.set_index(F.KEY)[STRICT]
        got = rebuilt.loc[want.index, STRICT]
        equal = np.isclose(got, want, rtol=0, atol=1e-9, equal_nan=True)
        diffs += [(*want.index[i], STRICT[j], want.iat[i, j], got.iat[i, j]) for i, j in np.argwhere(~equal)]
    assert not diffs, f"{len(diffs)} values depend on the future (player, season, feature, stored, rebuilt): {diffs[:10]}"


def test_archetype_follows_documented_rule(stored):
    """Archetype = served M1 clusters applied to the row's own features; M1 is fitted on train seasons only."""
    assert len(STRICT) == len(F.FEATURES) - 1
    served = m1._model()
    assert served["fit_seasons"] == SEASONS["splits"]["m2"]["train"]
    assert (stored["archetype"] == m1.assign(stored)).all()
    # removing every season after the train range from all inputs gives the same clusters
    base = F.make_features(_truncated(TRAIN_END), data.players(), with_archetype=False)
    bref = data.bref_season()
    refit = m1.add_clusters(m1.fit_model(base, bref[bref["season"] <= TRAIN_END]), served["k"])
    np.testing.assert_allclose(refit["kmeans"].cluster_centers_, served["kmeans"].cluster_centers_, atol=1e-6)
    assert refit["names"] == served["names"]
    np.testing.assert_allclose(refit["career"]["pca"].components_, served["career"]["pca"].components_, atol=1e-9)
    # no target, flag or other future column goes into the style space
    assert set(m1.STYLE_COLS) <= set(STRICT)


def test_imputation_medians_ignore_seasons_after_train():
    full, cut = data.player_seasons(), _truncated(TRAIN_END)
    med_full = F.tracking_medians(F.raw_features(full, data.players()), full)
    med_cut = F.tracking_medians(F.raw_features(cut, data.players()), cut)
    pd.testing.assert_frame_equal(med_full, med_cut, check_exact=True)


def test_features_exclude_future_columns(stored):
    future = {"bpm_t2", "bpm_t2_raw", "starter_t2", "target_status"}
    assert future <= set(stored.columns)
    # every column whose value changes when the future is removed must stay out of FEATURES
    t = TRAIN_END
    rebuilt = F.make_features(_truncated(t), data.players()).set_index(F.KEY).sort_index()
    same = stored[stored["season"] <= t].set_index(F.KEY).sort_index()
    future |= {c for c in same.columns if not same[c].equals(rebuilt[c].astype(same[c].dtype))}
    assert not future & set(F.FEATURES)
    assert not [c for c in F.FEATURES if "_t1" in c or "_t2" in c or "target" in c]
    assert not F.feature_table()["source"].str.contains(r"t\+\d", regex=True).any()
