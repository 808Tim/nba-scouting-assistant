"""M2: data selection, no future information, saved models against the baselines, serving rules."""
import time

import numpy as np
import pandas as pd
import pytest

from src import data
from src import features as F
from src.config import SEASONS
from src.models import m2_potential as m2
from src.models import registry
from src.splits import masks

pytestmark = pytest.mark.skipif(not F.OUT.exists(), reason="run python -m src.features first")


@pytest.fixture(scope="module")
def rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = m2.load_rows()
    m = masks(df, "m2")
    return df[m["train"]].reset_index(drop=True), df[m["val"]].reset_index(drop=True)


def test_rows(rows):
    df = pd.concat(rows)
    assert df["season"].max() == SEASONS["splits"]["m2"]["val"][1] < SEASONS["splits"]["m2"]["test"][0]
    assert df["train_eligible"].all() and df["bpm_t2"].notna().all() and np.floor(df["age"]).max() == 25


def test_comparables_use_known_targets_of_the_same_age(rows):
    tr, va = rows
    model = m2.fit("Comparables", {"k": 15}, tr)
    for (_, r), i in zip(va.iterrows(), model.neighbours(va)):
        assert (tr["season"].iloc[i] + 2 <= r["season"]).all() and 0 < len(i) <= 15
        assert (m2.age_years(tr.iloc[i]) == m2.age_years(r.to_frame().T.astype({"age": float})).iloc[0]).all()


@pytest.mark.parametrize("name,params", [("Ridge", {"alpha": 10.0}), ("DecisionTree", {"max_depth": 4})])
def test_models_read_features_only(rows, name, params):
    """Wrong values in every non-feature column must not change a prediction; archetype enters as 0/1 columns."""
    tr, va = rows
    model = m2.fit(name, params, tr)
    other = va.copy()
    other[[c for c in F.TARGETS + ["min"]]] = 1e6
    np.testing.assert_allclose(model.predict(va), model.predict(other), rtol=0, atol=1e-6)
    names = model["inputs"].get_feature_names_out()
    assert "archetype" not in names and sum(n.startswith("archetype_") for n in names) == m2.N_ARCHETYPES


def test_archetype_ids_match_m1(rows):
    from src.models import m1_similarity as m1
    assert list(m1.archetype_names()) == list(range(m2.N_ARCHETYPES))


def test_baselines(rows):
    tr, va = rows
    base = m2.baselines(tr, va)
    r = va.iloc[0]
    assert base["Same BPM"][0] == pytest.approx((r["bpm"] * r["min"] + data.REPLACEMENT_BPM * 250) / (r["min"] + 250))
    same_age = tr[np.floor(tr["age"]) == np.floor(r["age"])]
    assert base["Age curve"][0] == pytest.approx(same_age["bpm_t2"].mean())


def test_calibration_and_threshold(rows):
    """The calibrator is fitted on train rows only and is monotone; the threshold is the best F1 of the rule p >= t."""
    tr, va = rows
    iso = m2.calibrator("LogisticRegression", {"alpha": 100.0}, tr)
    p = iso.predict(np.linspace(0, 1, 50))
    assert (np.diff(p) >= 0).all() and 0 <= p.min() and p.max() <= 1
    cv_seasons = {s for _, f in m2.cv_folds(tr) for s in f["season"]}
    assert max(cv_seasons) <= SEASONS["splits"]["m2"]["train"][1]
    y, q = np.array([0, 0, 1, 0, 1, 1]), np.array([.1, .2, .3, .4, .6, .6])
    f1 = {t: 2 * (y[q >= t].sum()) / ((q >= t).sum() + y.sum()) for t in np.unique(q)}
    assert f1[m2.best_threshold(y, q)] == max(f1.values())


def test_logistic_penalty_in_old_and_new_sklearn(monkeypatch):
    """alpha is passed on if LogisticRegression has it (scikit-learn >= 1.10), otherwise C = 1 / alpha."""
    class New:
        def __init__(self, *, alpha=1.0, C="deprecated", max_iter=100, random_state=None):
            self.got = {"alpha": alpha, "C": C, "random_state": random_state}

    class Old:
        def __init__(self, *, C=1.0, max_iter=100, random_state=None):
            self.got = {"C": C, "random_state": random_state}

    def built():
        return m2.make_model("LogisticRegression", {"alpha": 250.0}, m2.NAME_B)["model"]

    real = built().get_params()  # the installed version
    assert real["alpha"] == 250 if "alpha" in real else real["C"] == pytest.approx(1 / 250)
    monkeypatch.setattr(m2, "LogisticRegression", New)
    assert built().got == {"alpha": 250.0, "C": "deprecated", "random_state": m2.SEED}
    monkeypatch.setattr(m2, "LogisticRegression", Old)
    assert built().got == {"C": pytest.approx(1 / 250), "random_state": m2.SEED}


def test_class_weights_balance_the_classes(rows):
    tr, _ = rows
    w, y = m2.weights(tr, m2.NAME_B), tr["starter_t2"] == 1
    assert w.mean() == pytest.approx(1)
    ratio = (w[y] / tr["min"][y]).mean() / (w[~y] / tr["min"][~y]).mean()
    assert ratio == pytest.approx((~y).sum() / y.sum())


def test_saved_model_a(rows):
    _, va = rows
    saved, metrics = m2._load(m2.NAME_A), registry.metrics(m2.NAME_A)
    assert saved["features"] == F.FEATURES and saved["shrink_minutes"] == 250 and metrics["age_rule"] == "floor(age) <= 25"
    got = m2.scores(va, saved["model"].predict(va[saved["features"] + ["season"]]))
    assert got["mae"] == pytest.approx(metrics["mae"])
    assert all(got["mae"] < metrics["validation"][b]["mae"] for b in ("Same BPM", "Age curve"))
    assert saved["name"] == "RandomForest" and metrics["selection_rule"] == m2.RULE_A


def test_saved_model_b(rows):
    _, va = rows
    b, metrics = m2._load(m2.NAME_B), registry.metrics(m2.NAME_B)
    raw = m2.score(b["model"], va[b["features"]], m2.NAME_B)
    got = m2.starter_scores(va, raw, b["calibrator"].predict(raw))
    for k in ("pr_auc", "f1", "brier", "threshold"):
        assert got[k] == pytest.approx(metrics[k])
    for other in ("Minutes", "Majority class"):
        for k in ("roc_auc", "pr_auc"):
            assert got[k] > metrics["validation"][other][k]
        # F1 depends on a few players around the threshold: it moves by 0.02 between training runs
        assert got["f1_other_season"] > metrics["validation"][other]["f1_other_season"] - 0.02
        assert got["brier"] < metrics["validation"][other]["brier"]
    # the lead over minutes is borderline for the forest: the flag must say whether the interval excludes zero
    assert metrics["beats_baselines"] == (metrics["gain_over"]["Minutes"]["low"] > 0)
    assert metrics["selection_rule"] == m2.RULE_B


def test_predict_frame_rules():
    f = pd.read_parquet(F.OUT)
    f = f[f["season"].isin([2020, f["season"].max()])].sample(frac=1, random_state=0)
    out = m2.predict_frame(f[F.KEY])
    assert list(out.columns) == ["player_id", "season", "bpm_t2", "p_starter"]
    assert (out[F.KEY].to_numpy() == f[F.KEY].to_numpy()).all()  # same order
    assert np.isfinite(out[["bpm_t2", "p_starter"]]).all().all() and out["p_starter"].between(0, 1).all()
    old = (np.floor(f["age"]) > 25).to_numpy()
    want = F.shrink_bpm(f["bpm"], f["min"]).fillna(data.REPLACEMENT_BPM).to_numpy()
    np.testing.assert_allclose(out["bpm_t2"][old], want[old], atol=1e-6)
    np.testing.assert_allclose(out["bpm_t2"][~old], m2._load(m2.NAME_A)["model"].predict(m2.serving_rows(f)[~old]), atol=1e-6)
    r = f.iloc[0]
    assert m2.potential(int(r["player_id"]), int(r["season"])) == pytest.approx(out.iloc[0][["bpm_t2", "p_starter"]].to_dict())


def test_predict_frame_unknown_and_empty():
    ok = pd.read_parquet(F.OUT, columns=F.KEY).head(2)
    with pytest.raises(data.PlayerNotFound):
        m2.predict_frame(pd.concat([ok, pd.DataFrame({"player_id": [-1], "season": [2024]})]))
    assert m2.predict_frame(ok.head(0)).empty


def test_save_compares_only_on_the_same_rows(rows, tmp_path, monkeypatch):
    """A worse model replaces the served one only if the validation rows or the selection rule changed."""
    _, va = rows
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)

    def save(metrics, rows):
        time.sleep(0.02)  # versions are timestamps, and some Windows clocks tick only every 16 ms
        return m2._save(m2.NAME_A, {}, metrics, "", rows, "mae")

    v1 = save({"mae": 1.0}, va)
    save({"mae": 2.0}, va)
    assert registry.latest_version(m2.NAME_A) == v1
    v3 = save({"mae": 2.0}, va.iloc[1:])
    assert registry.latest_version(m2.NAME_A) == v3
    v4 = save({"mae": 3.0, "selection_rule": "new"}, va.iloc[1:])
    assert registry.latest_version(m2.NAME_A) == v4


def test_m2a_is_always_the_forest(tmp_path, monkeypatch):
    """Even a forest that loses the comparison is served; the metrics of the other models are saved next to it."""
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)
    params = {"Ridge": {"alpha": 1000.0}, "DecisionTree": {"max_depth": 4},
              "RandomForest": {"n_estimators": 2, "max_depth": 1}, "LightGBM": {"n_estimators": 30, "learning_rate": 0.1},
              "Comparables": {"k": 15}}
    monkeypatch.setattr(m2, "tune", lambda *_: {n: {"params": p, "cv_mae": 0.0} for n, p in params.items()})
    m2.train_m2a()
    metrics = registry.metrics(m2.NAME_A)
    assert metrics["lowest_mae"] != "RandomForest"
    assert registry.load(m2.NAME_A)["name"] == metrics["model"] == "RandomForest"
    assert set(metrics["validation"]) == {*params, "Same BPM", "Age curve"}


def test_m2b_is_always_the_forest(tmp_path, monkeypatch):
    """Even a forest that loses the comparison is served; the metrics of the other models are saved next to it."""
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)
    params = {"LogisticRegression": {"alpha": 300.0}, "RandomForest": {"n_estimators": 2, "max_depth": 1},
              "LightGBM": {"n_estimators": 30, "learning_rate": 0.1}}
    monkeypatch.setattr(m2, "tune", lambda *_: {n: {"params": p, "cv_pr_auc": 0.0} for n, p in params.items()})
    m2.train_m2b()
    metrics = registry.metrics(m2.NAME_B)
    assert metrics["highest_pr_auc"] != "RandomForest"
    assert registry.load(m2.NAME_B)["name"] == metrics["model"] == "RandomForest"
    assert set(metrics["validation"]) == {*params, "Minutes", "Majority class"}


def test_live_scaling():
    """Only the four season totals of live rows change; the result fits an 82-game season."""
    f = pd.read_parquet(F.OUT)
    x = m2.live_totals_to_full_season(f)
    totals = sum(m2.SEASON_TOTALS.values(), [])
    live = f["season"] == m2.LIVE_SEASON
    pd.testing.assert_frame_equal(x[~live], f[~live])
    pd.testing.assert_frame_equal(x.drop(columns=totals), f.drop(columns=totals))
    a, b = f[live], x[live]
    np.testing.assert_allclose(b["gp"] + b["games_missed"], 82)
    assert (b["gs"].dropna() <= b["gp"][b["gs"].notna()] + 1e-6).all() and (b["gp"] >= a["gp"]).all()
    assert (b["vorp"].isna() == a["vorp"].isna()).all() and (b["vorp"].abs() >= a["vorp"].abs())[a["vorp"].notna()].all()


def test_season_totals_list_is_complete():
    """The count-like groups hold only these totals and rates; a new feature there must be sorted into one of them."""
    totals = set(sum(m2.SEASON_TOTALS.values(), []))
    assert totals <= set(F.FEATURES)
    plain = {f for g in ("impact", "availability") for f in F.FEATURE_GROUPS[g]} - totals
    assert plain == {"bpm", "obpm", "dbpm", "ws_48", "on_net_rating", "on_off_diff", "mpg", "min_pct"}  # all rates
