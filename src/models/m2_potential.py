"""M2: BPM in t+2 and P(starter in t+2) for young players (T4.3). Owner: role A.

    python -m src.models.m2_potential     # tune, compare and save M2a and M2b, print the validation tables

M2a: regression of `bpm_t2`, the BPM two seasons ahead shrunk toward replacement level (src.features).
M2b: probability of `starter_t2`: at least half of his games started and at least half of the season played
in t+2. It covers players who start already, so it means "is a starter in two seasons".

Rows of both: train_eligible, known target, at most 25 completed years on 1 February: floor(age) <= 25.
Sample weights = minutes in season t (M2b: times balanced class weights). Models are tuned with
expanding-window CV inside the train seasons (2013-2018) and compared on validation (2019-2020).
`load_rows` drops the test seasons (2021-2023) before anything is computed: they are for T8.1 only.
Saved as artifacts "m2a" and "m2b". Both are always random forests: the choice was made once on validation, see RULE_A
and RULE_B. The other models are still trained for the comparison tables.
Training uses fixed seeds, fixed row order and one thread per fit. Other platforms can still differ slightly, because
NumPy, scikit-learn and LightGBM do not promise identical results across operating systems.

M2b probabilities are calibrated. Who sees what:
- train rows: the model; its out-of-fold CV scores on 2017-2018 fit the isotonic calibrator;
- validation rows: the choice of the model and of the F1 threshold, after calibration is fixed.

Serving (`potential`, `predict_frame`): any (player_id, season) of features.parquet, the live season included.
- floor(age) <= 25 (or age unknown): bpm_t2 = M2a prediction;
- older: bpm_t2 = features.shrink_bpm(current BPM, current minutes), the rule M4 uses for them;
  an unknown current BPM counts as replacement level (-2.0);
- p_starter = calibrated M2b probability at every age. M2b is trained on young players only: for older
  players it is an extrapolation and too high on average (validation: see the model card).
Both models were trained on players with >= 250 minutes in a complete season. The season totals among
the features (SEASON_TOTALS) cover only the games so far in the live season, so `live_totals_to_full_season`
scales them to a full season before prediction. This step CANNOT BE VALIDATED: the data has no mid-season
snapshots of past seasons. It assumes that a player keeps his pace of games, starts and VORP.

Artifacts are not in git. If none exists, the first call trains them (a minute or two).
LightGBM needs the OpenMP runtime on macOS: `brew install libomp`.
"""
from __future__ import annotations

import inspect
import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from src import data
from src import features as F
from src.config import LIVE_SEASON
from src.models import registry
from src.splits import KNOWN_LAG, expanding_cv, masks

log = logging.getLogger(__name__)

IS_STUB = False
NAME_A, NAME_B = "m2a", "m2b"
SEED = 42
MAX_AGE = 25  # completed years
TARGETS = {NAME_A: "bpm_t2", NAME_B: "starter_t2"}
TARGET = TARGETS[NAME_A]
FULL_SEASON_GAMES = 82
# All FEATURES that grow with the number of games played. The rest are rates, shares, ratings or facts about the
# player; awards are decided after the season and stay 0 in the live season.
SEASON_TOTALS = {"nba": ["gp", "games_missed"], "bref": ["gs", "vorp"]}
AGE_RULE = f"floor(age) <= {MAX_AGE}"
MODEL_A = MODEL_B = "RandomForest"
RULE_A = (f"fixed to {MODEL_A}; chosen once on validation and not selected again at training: it had the lowest MAE with a "
          "small, borderline lead over LightGBM, its SHAP groups are stable over seeds and M2b uses the same model type")
RULE_B = (f"fixed to {MODEL_B}; chosen once on validation and not selected again at training: its PR-AUC is within noise of "
          "LightGBM, its SHAP groups are more stable over seeds and its explanations are in probability points")
LIVE_NOTE = """- Live season: gp, games_missed, gs and vorp are scaled to an 82-game pace before prediction
  (`live_totals_to_full_season`). This CANNOT BE VALIDATED: there are no mid-season snapshots of past seasons.
"""
N_COMPARABLES = 15
N_JOBS = 6
MAX_TREES, PATIENCE = 2000, 100  # LightGBM early stopping
N_ARCHETYPES = 9
NUMERIC = [f for f in F.FEATURES if f != "archetype"]


# ---------------------------------------------------------------- data

def is_young(df: pd.DataFrame) -> pd.Series:
    """Covered by M2a: at most 25 completed years; an unknown age (a few new players) counts as young."""
    return ~(np.floor(df["age"]) > MAX_AGE)


def load_rows() -> pd.DataFrame:
    """Train and validation rows of M2 (the test seasons are dropped here)."""
    df = pd.read_parquet(F.OUT).sort_values(["season", "player_id"], ignore_index=True)  # bootstraps depend on the order
    m = masks(df, "m2")
    ok = df["train_eligible"] & df[TARGET].notna() & is_young(df)
    return df[ok & (m["train"] | m["val"])].reset_index(drop=True)


def weights(df: pd.DataFrame, task: str = NAME_A) -> np.ndarray:
    """Minutes in season t; for M2b times balanced class weights. Scaled to mean 1."""
    w = df["min"].to_numpy(float)
    if task == NAME_B:
        y = df[TARGETS[NAME_B]].to_numpy()
        w = w * np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    return w / w.mean()


def age_years(df: pd.DataFrame) -> pd.Series:
    """Age in completed years, 19 (and younger) to 25."""
    return np.floor(df["age"]).clip(19, MAX_AGE).astype(int)


# ---------------------------------------------------------------- models (input: frame with FEATURES, season)

def _one_hot() -> tuple:
    return "archetype", OneHotEncoder(categories=[np.arange(N_ARCHETYPES, dtype=float)], sparse_output=False,
                                      handle_unknown="ignore"), ["archetype"]


def scaled_inputs() -> ColumnTransformer:
    """Median imputation + scaling, one-hot archetype. Part of the model, so it is fitted on its train rows only."""
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer([("num", num, NUMERIC), _one_hot()], verbose_feature_names_out=False)


def tree_inputs() -> ColumnTransformer:
    """One-hot archetype; missing values stay missing (sklearn trees split on them)."""
    return ColumnTransformer([("num", "passthrough", NUMERIC), _one_hot()], verbose_feature_names_out=False)


def lgbm_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """FEATURES with archetype as a pandas category, which LightGBM splits as a category."""
    return df[F.FEATURES].assign(archetype=pd.Categorical(df["archetype"].astype(int), range(N_ARCHETYPES)))


class Comparables(RegressorMixin, BaseEstimator):
    """Mean target of the k nearest past players of the same age (completed years).

    Past = the target was already known at the end of the predicted row's season t: feature season + 2 <= t.
    Distance: Euclidean over the scaled features. If nobody of that age is known yet, any age is used."""

    def __init__(self, k: int = N_COMPARABLES):
        self.k = k

    def fit(self, df: pd.DataFrame, y) -> "Comparables":
        self.pre_ = scaled_inputs().fit(df)
        self.z_, self.y_ = self.pre_.transform(df), np.asarray(y, float)
        self.season_, self.age_ = df["season"].to_numpy(), age_years(df).to_numpy()
        return self

    def neighbours(self, df: pd.DataFrame) -> list[np.ndarray]:
        """Positions (in the fitted rows) of the comparables of each row."""
        out = []
        for z, t, a in zip(self.pre_.transform(df), df["season"], age_years(df)):
            past = self.season_ + KNOWN_LAG["m2"] <= t
            pool = np.flatnonzero(past & (self.age_ == a))
            pool = pool if len(pool) else np.flatnonzero(past)
            if not len(pool):
                raise ValueError(f"no player with a known target before season {t}")
            out.append(pool[np.argsort(np.linalg.norm(self.z_[pool] - z, axis=1), kind="stable")[:self.k]])
        return out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([self.y_[i].mean() for i in self.neighbours(df)])


def _logistic(alpha: float, **params) -> LogisticRegression:
    """LogisticRegression with penalty alpha. scikit-learn < 1.10 has no alpha, there the same model is C = 1 / alpha."""
    new = "alpha" in inspect.signature(LogisticRegression).parameters
    return LogisticRegression(max_iter=10_000, **({"alpha": alpha} if new else {"C": 1 / alpha}), **params)


def make_model(name: str, params: dict, task: str = NAME_A):
    """Unfitted model. RandomForest and LightGBM are regressors for M2a and classifiers for M2b.
    The seed is SEED unless params hold a random_state."""
    reg = task == NAME_A
    seed = {} if "random_state" in params else {"random_state": SEED}
    if name in ("Ridge", "LogisticRegression"):
        linear = (Ridge if reg else _logistic)(**seed, **params)
        return Pipeline([("inputs", scaled_inputs()), ("model", linear)])
    if name == "Minutes":  # M2b baseline
        return Pipeline([("inputs", ColumnTransformer([("num", StandardScaler(), ["min"])])),
                         ("model", LogisticRegression(**seed))])
    if name == "DecisionTree":
        return Pipeline([("inputs", tree_inputs()), ("model", DecisionTreeRegressor(**seed, **params))])
    if name == "RandomForest":
        forest = RandomForestRegressor if reg else RandomForestClassifier
        return Pipeline([("inputs", tree_inputs()), ("model", forest(n_jobs=1, **seed, **params))])
    if name == "LightGBM":
        import lightgbm as lgb  # here, so that the module can be imported without the OpenMP runtime

        boosting = lgb.LGBMRegressor if reg else lgb.LGBMClassifier
        model = boosting(objective="l2" if reg else "binary", subsample_freq=1, n_jobs=1, deterministic=True,
                         force_col_wise=True, verbose=-1, **seed, **params)
        return Pipeline([("inputs", FunctionTransformer(lgbm_inputs)), ("model", model)])
    if name == "Comparables":
        return Comparables(**params)
    raise ValueError(name)


def fit(name: str, params: dict, df: pd.DataFrame, task: str = NAME_A):
    model, y = make_model(name, params, task), df[TARGETS[task]]
    return model.fit(df, y) if name == "Comparables" else model.fit(df, y, model__sample_weight=weights(df, task))


def score(model, df: pd.DataFrame, task: str = NAME_A) -> np.ndarray:
    """Prediction of M2a, or uncalibrated P(starter) of M2b."""
    return model.predict(df) if task == NAME_A else model.predict_proba(df)[:, 1]


# ---------------------------------------------------------------- tuning (train seasons only)

def search_space(task: str = NAME_A) -> dict[str, list[dict]]:
    """Candidates per model: grids for the one- and two-parameter models, seeded random search for the others.
    Ranges: A_players.md (doc Table 5). It gives none for a single tree, which uses the forest's ranges.
    LogisticRegression: alpha = 1 / C, the same range (see _logistic)."""
    rng = np.random.default_rng(SEED)

    def ints(lo, hi):
        return int(rng.integers(lo, hi + 1))

    forest = [{"n_estimators": ints(300, 800), "max_depth": ints(4, 16), "min_samples_leaf": ints(5, 50),
               "max_features": round(rng.uniform(0.3, 1.0), 2)} for _ in range(60)]
    boosting = [{"learning_rate": round(float(np.exp(rng.uniform(np.log(0.01), np.log(0.1)))), 4),
                 "num_leaves": ints(15, 63), "min_child_samples": ints(10, 100),
                 "subsample": round(rng.uniform(0.6, 1.0), 2),
                 "colsample_bytree": round(rng.uniform(0.6, 1.0), 2)} for _ in range(60)]
    if task == NAME_B:
        return {"LogisticRegression": [{"alpha": float(a)} for a in np.logspace(-3, 3, 25)],
                "RandomForest": forest, "LightGBM": boosting}
    return {"Ridge": [{"alpha": float(a)} for a in np.logspace(-3, 3, 25)],
            "DecisionTree": [{"max_depth": d, "min_samples_leaf": m} for d in (4, 5, 6, 8, 12, 16)
                             for m in (5, 10, 15, 20, 30, 40, 50)],
            "RandomForest": forest, "LightGBM": boosting, "Comparables": [{"k": N_COMPARABLES}]}


def cv_folds(train_rows: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    return [(train_rows.iloc[a], train_rows.iloc[b]) for a, b in expanding_cv(train_rows, "m2")]


def _early_stopping(params: dict, folds: list, task: str) -> int:
    """Number of trees: mean best iteration over the folds (M2a: MAE; M2b: weighted log loss)."""
    import lightgbm as lgb

    y, best = TARGETS[task], []
    for tr, va in folds:
        model = make_model("LightGBM", params | {"n_estimators": MAX_TREES}, task)[-1]
        model.fit(lgbm_inputs(tr), tr[y], sample_weight=weights(tr, task), eval_X=lgbm_inputs(va), eval_y=va[y],
                  eval_sample_weight=None if task == NAME_A else [weights(va, task)],
                  eval_metric="l1" if task == NAME_A else "binary_logloss",
                  callbacks=[lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False)])
        best.append(model.best_iteration_)
    return max(1, round(float(np.mean(best))))


def _cv(name: str, params: dict, folds: list, task: str) -> dict:
    """CV score: pooled MAE (M2a) or mean PR-AUC of the folds (M2b: scores of two models are not comparable)."""
    if name == "LightGBM":
        params = params | {"n_estimators": _early_stopping(params, folds, task)}
    pred = [(va[TARGETS[task]], score(fit(name, params, tr, task), va, task)) for tr, va in folds]
    if task == NAME_A:
        cv = np.mean(np.concatenate([np.abs(p - y) for y, p in pred]))
    else:
        cv = np.mean([average_precision_score(y, p) for y, p in pred])
    return {"model": name, "params": params, "cv": float(cv)}


def tune(train_rows: pd.DataFrame, task: str = NAME_A) -> dict[str, dict]:
    """Best candidate per model: {name: {"params", "cv_mae" or "cv_pr_auc", "candidates"}}."""
    folds, space = cv_folds(train_rows), search_space(task)
    # max_nbytes=None: no memory-mapped temp files, which Windows cannot delete while a worker has them open
    res = Parallel(n_jobs=N_JOBS, max_nbytes=None)(delayed(_cv)(n, p, folds, task) for n, ps in space.items() for p in ps)
    key, pick = ("cv_mae", min) if task == NAME_A else ("cv_pr_auc", max)
    out = {}
    for name in space:
        mine = [r for r in res if r["model"] == name]
        best = pick(mine, key=lambda r: r["cv"])
        out[name] = {"params": best["params"], key: best["cv"], "candidates": len(mine)}
        log.info("%s %s: %s %.4f, %s", task, name, key, best["cv"], best["params"])
    return out


# ---------------------------------------------------------------- baselines and evaluation

def baselines(train_rows: pd.DataFrame, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Baseline predictions for df, on the shrunk scale of the target."""
    curve = train_rows.groupby(age_years(train_rows))[TARGET].mean()
    return {"Same BPM": F.shrink_bpm(df["bpm"], df["min"]).to_numpy(),
            "Age curve": age_years(df).map(curve).to_numpy()}


def scores(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Unweighted errors; *_no_returned leaves out players absent in t+2 who came back later."""
    err, keep = pred - df[TARGET].to_numpy(), (df["target_status"] != "absent_returned").to_numpy()
    raw = np.abs(pred - df["bpm_t2_raw"].to_numpy())
    return {"mae": np.abs(err).mean(), "rmse": np.sqrt((err ** 2).mean()), "mae_raw": raw.mean(),
            "mae_no_returned": np.abs(err[keep]).mean(), "rmse_no_returned": np.sqrt((err[keep] ** 2).mean()),
            "mae_raw_no_returned": raw[keep].mean()}


def mae_gain(df: pd.DataFrame, pred: np.ndarray, other: np.ndarray, n: int = 5000) -> dict:
    """MAE(other) - MAE(pred) with a 95% bootstrap interval; players are resampled (some have two seasons)."""
    y = df[TARGET].to_numpy()
    gain = pd.Series(np.abs(other - y) - np.abs(pred - y)).groupby(df["player_id"].to_numpy()).agg(["sum", "size"])
    i = np.random.default_rng(SEED).integers(0, len(gain), (n, len(gain)))
    boot = gain["sum"].to_numpy()[i].sum(1) / gain["size"].to_numpy()[i].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"gain": float(gain["sum"].sum() / len(df)), "low": float(lo), "high": float(hi)}


def calibrator(name: str, params: dict, train_rows: pd.DataFrame) -> IsotonicRegression:
    """Isotonic map from M2b score to probability, fitted on out-of-fold scores of the train seasons.

    Every score comes from a model that did not see the row; validation rows are not used. Unweighted: the
    probability refers to players, not to minutes or to balanced classes."""
    folds = cv_folds(train_rows)
    oof = np.concatenate([score(fit(name, params, tr, NAME_B), va, NAME_B) for tr, va in folds])
    y = np.concatenate([va[TARGETS[NAME_B]] for _, va in folds])
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, y)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold t with the best F1 of the rule p >= t."""
    precision, recall, t = precision_recall_curve(y, p)
    return float(t[np.argmax((2 * precision * recall / np.maximum(precision + recall, 1e-12))[:-1])])


def starter_scores(df: pd.DataFrame, raw: np.ndarray, p: np.ndarray) -> dict:
    """M2b metrics. Ranking (ROC, PR) on the model score, Brier and F1 on the calibrated probability.

    f1 is optimistic, its threshold was chosen on the same rows. f1_other_season: the threshold for each season
    is chosen on the other one."""
    y, season = df[TARGETS[NAME_B]].to_numpy(), df["season"].to_numpy()
    t = best_threshold(y, p)
    other = np.zeros(len(y))
    for s in np.unique(season):
        other[season == s] = p[season == s] >= best_threshold(y[season != s], p[season != s])
    return {"roc_auc": roc_auc_score(y, raw), "pr_auc": average_precision_score(y, raw), "threshold": t,
            "f1": f1_score(y, p >= t), "f1_other_season": f1_score(y, other), "brier": brier_score_loss(y, p),
            "brier_uncalibrated": brier_score_loss(y, raw), "pr_auc_calibrated": average_precision_score(y, p)}


def pr_gain(df: pd.DataFrame, raw: np.ndarray, other: np.ndarray, n: int = 2000) -> dict:
    """PR-AUC(raw) - PR-AUC(other) with a 95% bootstrap interval; players are resampled."""
    y = df[TARGETS[NAME_B]].to_numpy()
    rows = list(df.groupby("player_id").indices.values())
    rng, boot = np.random.default_rng(SEED), []
    for _ in range(n):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        boot.append(average_precision_score(y[i], raw[i]) - average_precision_score(y[i], other[i]))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"gain": float(average_precision_score(y, raw) - average_precision_score(y, other)),
            "low": float(lo), "high": float(hi)}


# ---------------------------------------------------------------- training

def _split_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_rows()
    m = masks(df, "m2")
    return df[m["train"]].reset_index(drop=True), df[m["val"]].reset_index(drop=True)


def _save(name: str, served: dict, metrics: dict, card: str, va: pd.DataFrame, key: str) -> str:
    """registry.save. The old version is kept if it is better, but only when both were validated on the same rows
    and targets and chosen by the same rule; otherwise the metric alone does not decide and the new one is served."""
    check = pd.util.hash_pandas_object(va[F.KEY + [TARGETS[name]]], index=False).sum()
    metrics["validation_rows"] = f"{len(va)}-{check:x}"
    old = registry.metrics(name) if registry.latest_version(name) else {}
    same = all(old.get(k) == metrics.get(k) for k in ("validation_rows", "selection_rule"))
    version = registry.save(name, served, metrics, card, compare=key if same else None, lower_is_better=key == "mae")
    _load.cache_clear()
    return version


@threadpool_limits.wrap(limits=1)  # sums over threads change the last digits with the number of cores
def train_m2a() -> str:
    """Tune all candidates, compare them on validation, save MODEL_A via registry; return the version."""
    from src.tools import explain  # explain imports this module

    tr, va = _split_rows()
    tuned = tune(tr)
    models = {n: fit(n, t["params"], tr) for n, t in tuned.items()}
    pred = {n: model.predict(va) for n, model in models.items()}
    base = baselines(tr, va)
    table = {n: scores(va, p) for n, p in (pred | base).items()}
    best, top = MODEL_A, min(models, key=lambda n: table[n]["mae"])
    beats = all(table[best]["mae"] < table[b]["mae"] for b in base)
    if not beats:
        log.warning("M2a does NOT beat both baselines on validation MAE")
    gain = {n: mae_gain(va, pred[best], p) for n, p in (pred | base).items() if n != best}

    metrics = {**table[best], "model": best, "params": tuned[best]["params"], "beats_baselines": beats,
               "selection_rule": RULE_A, "lowest_mae": top,
               "n_train": len(tr), "n_val": len(va), "shrink_minutes": F.SHRINK_MINUTES, "age_rule": AGE_RULE,
               "gain_over": gain, "validation": table, "tuning": tuned}
    rival = min((n for n in models if n != best), key=lambda n: table[n]["mae"])
    g = gain[rival]
    card = f"""# M2a: BPM in season t+2 for young players

- Model: {best}, {tuned[best]["params"]}; compared with {", ".join(n for n in models if n != best)}.
- Choice: {RULE_A}.
  In this training run the best other model is {rival}, MAE {table[rival]["mae"]:.3f} against {table[best]["mae"]:.3f} for {best}; lead of
  {best} {g["gain"]:.3f}, 95% interval {g["low"]:.4f} to {g["high"]:.4f}{"" if g["high"] >= 0 else ": significantly worse, review the choice"}.
{explain.STABILITY_NOTE}- Target: `bpm_t2`, BPM in t+2 shrunk toward replacement level by minutes in t+2:
  (BPM * min + ({data.REPLACEMENT_BPM}) * K) / (min + K), K = {F.SHRINK_MINUTES}. Absent in t+2 = {data.REPLACEMENT_BPM}.
  Predictions are on this shrunk scale: apply `features.shrink_bpm` to a current BPM before comparing.
- Valid for players with {AGE_RULE} (completed years on 1 February) and at least 250 minutes in season t.
- Older players do not go through this model: `predict_frame` returns features.shrink_bpm(current BPM, current
  minutes) for them, the rule M4 uses.
{LIVE_NOTE}- Fitted on {len(tr)} player-seasons {tr["season"].min()}-{tr["season"].max()}; squared error, weights = minutes in t.
- Inputs: the {len(F.FEATURES)} columns of `features.FEATURES`; the preprocessing is part of the saved model.
  `archetype` holds M1 cluster ids: after a refit of M1 that changes the clusters, retrain M2a.
- Validation {va["season"].min()}-{va["season"].max()} ({len(va)} rows): MAE {table[best]["mae"]:.3f}, RMSE {table[best]["rmse"]:.3f};
  {"; ".join(f"baseline {b}: MAE {table[b]['mae']:.3f}" for b in base)}.
  Beats both baselines: {"yes" if beats else "NO"}. Test seasons (2021-2023) were not used.
"""
    served = {"model": models[best], "name": best, "params": tuned[best]["params"], "features": list(F.FEATURES),
              "target": TARGET, "shrink_minutes": F.SHRINK_MINUTES, "max_age": MAX_AGE}
    return _save(NAME_A, served, metrics, card, va, "mae")


@threadpool_limits.wrap(limits=1)
def train_m2b() -> str:
    """Tune and calibrate all candidates, compare them on validation, save MODEL_B via registry; return the version."""
    from src.tools import explain  # explain imports this module

    tr, va = _split_rows()
    y = TARGETS[NAME_B]
    tuned = tune(tr, NAME_B)
    params = {n: t["params"] for n, t in tuned.items()} | {"Minutes": {}}
    models = {n: fit(n, p, tr, NAME_B) for n, p in params.items()}
    calib = {n: calibrator(n, p, tr) for n, p in params.items()}
    raw = {n: score(m, va, NAME_B) for n, m in models.items()}
    prob = {n: calib[n].predict(raw[n]) for n in models}
    table = {n: starter_scores(va, raw[n], prob[n]) for n in models}
    share, flat = float(tr[y].mean()), np.full(len(va), tr[y].mean())
    table["Majority class"] = {"roc_auc": 0.5, "pr_auc": float(va[y].mean()), "f1": 0.0, "f1_other_season": 0.0,
                               "brier": brier_score_loss(va[y], flat), "pr_auc_calibrated": float(va[y].mean())}
    top = max(tuned, key=lambda n: table[n]["pr_auc"])
    best = MODEL_B
    gain = {n: pr_gain(va, raw[best], raw[n]) for n in models if n != best}
    beats = gain["Minutes"]["low"] > 0
    if not beats:
        log.warning("M2b: the 95% interval of the PR-AUC gain over the minutes baseline includes zero")

    metrics = {**table[best], "model": best, "params": params[best], "beats_baselines": beats, "selection_rule": RULE_B,
               "highest_pr_auc": top, "n_train": len(tr), "n_val": len(va), "starter_share_train": share, "starter_share_val": float(va[y].mean()),
               "age_rule": AGE_RULE, "gain_over": gain, "validation": table, "tuning": tuned}
    old = pd.read_parquet(F.OUT)
    old = old[masks(old, "m2")["val"] & old["train_eligible"] & old[y].notna() & ~is_young(old)]
    p_old = calib[best].predict(score(models[best], old, NAME_B))
    metrics["older_players_val"] = {"n": len(old), "mean_p": float(p_old.mean()), "starter_share": float(old[y].mean()),
                                    "pr_auc": average_precision_score(old[y], p_old)}
    b, base = table[best], table["Minutes"]
    diff = "" if best == top else (
        f"\n  In this training run the highest PR-AUC is {top} {table[top]['pr_auc']:.3f} against {b['pr_auc']:.3f} for "
        f"{best}; difference {-gain[top]['gain']:.3f}, 95% interval {-gain[top]['high']:.3f} to {-gain[top]['low']:.3f}: "
        f"{'within noise' if gain[top]['high'] >= 0 else 'NOT within noise, review the choice'}.")
    card = f"""# M2b: probability of being a starter in season t+2

- Model: {best}, {params[best]}; compared with {", ".join(n for n in tuned if n != best)}.
- Choice: {RULE_B}.{diff}
- Explanations (`src/tools/explain.py`): SHAP of the model score before calibration, in probability points.
{explain.STABILITY_NOTE}- Target: `starter_t2` = at least half of his games started and at least half of the season's games played in t+2;
  0 if he is out of the league. Share of starters: train {share:.1%}, validation {va[y].mean():.1%}. It includes
  players who already start in season t.
- Valid for players with {AGE_RULE} (completed years on 1 February) and at least 250 minutes in season t. For
  older players `predict_frame` also returns this model's probability: an extrapolation beyond the train ages. On the
  {len(old)} older validation rows it is too high: mean probability {p_old.mean():.2f}, real share {old[y].mean():.2f}.
{LIVE_NOTE}- Fitted on {len(tr)} player-seasons {tr["season"].min()}-{tr["season"].max()}; weights = minutes in t x balanced class weights.
- Calibration: isotonic, fitted on out-of-fold CV scores of the train seasons; no validation row is used for it.
  Threshold {b["threshold"]:.3f} on the calibrated probability: best F1 on validation.
- Inputs: the {len(F.FEATURES)} columns of `features.FEATURES`; the preprocessing is part of the saved model.
  `archetype` holds M1 cluster ids: after a refit of M1 that changes the clusters, retrain M2b.
- Validation {va["season"].min()}-{va["season"].max()} ({len(va)} rows): PR-AUC {b["pr_auc"]:.3f} (minutes only {base["pr_auc"]:.3f}, majority
  class {va[y].mean():.3f}), ROC-AUC {b["roc_auc"]:.3f}, F1 {b["f1"]:.3f} ({b["f1_other_season"]:.3f} with the threshold from the other season),
  Brier {b["brier"]:.3f}. PR-AUC gain over minutes only: {gain["Minutes"]["gain"]:.3f}, 95% interval {gain["Minutes"]["low"]:.3f} to {gain["Minutes"]["high"]:.3f}
  ({"the interval excludes zero" if beats else "better, but the interval touches zero: borderline"}). Test seasons (2021-2023) were not used.
"""
    served = {"model": models[best], "calibrator": calib[best], "threshold": b["threshold"], "name": best,
              "params": params[best], "features": list(F.FEATURES), "target": y, "max_age": MAX_AGE}
    return _save(NAME_B, served, metrics, card, va, "pr_auc")


# ---------------------------------------------------------------- interface

def train() -> str:
    """Fit M2a and M2b, save both via registry, return their versions as "m2a:<version> m2b:<version>"."""
    return f"{NAME_A}:{train_m2a()} {NAME_B}:{train_m2b()}"


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    """The served artifact; trains it if none is saved."""
    if registry.latest_version(name) is None:
        log.warning("no saved %s version: training one now", name)
        {NAME_A: train_m2a, NAME_B: train_m2b}[name]()
    return registry.load(name)


@lru_cache(maxsize=None)
def _features() -> pd.DataFrame:
    return pd.read_parquet(F.OUT).set_index(F.KEY, drop=False).rename_axis([None, None])


def live_totals_to_full_season(x: pd.DataFrame) -> pd.DataFrame:
    """Scale the SEASON_TOTALS of live-season rows to an 82-game pace; all other rows and features stay as they are.

    Factor = 82 / games the player's team has played so far, per source: the B-Ref tables are older than the
    NBA ones in the live season. For B-Ref the games so far are the most games of any one-team player of the team;
    a traded player gets the season median, as in player_seasons. A full season gives factor 1.
    Not validated: there are no mid-season snapshots of past seasons to test it on."""
    live = (x["season"] == LIVE_SEASON).to_numpy()
    if not live.any():
        return x
    ps = data.player_seasons()
    ps = ps[ps["season"] == LIVE_SEASON].set_index("player_id")
    one = ps[ps["team_count"] == 1]
    bref_games = one.groupby("team_id")["br_g"].max()
    games = {"nba": ps["team_games"],
             "bref": ps["team_id"].map(bref_games).where(ps["team_count"] == 1, bref_games.median())}
    out = x.copy()
    ids = x.loc[live, "player_id"]
    for source, cols in SEASON_TOTALS.items():
        factor = (FULL_SEASON_GAMES / ids.map(games[source])).clip(lower=1)
        for c in cols:
            out.loc[live, c] = x.loc[live, c] * factor
    out.loc[live, "gs"] = out.loc[live, ["gs", "gp"]].min(axis=1, skipna=False)  # the two sources differ by a few games
    return out


def serving_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of features.parquet for the (player_id, season) of df, in the same order, live totals scaled.
    data.PlayerNotFound if one is missing. Also the input of the SHAP explanations."""
    keys = pd.MultiIndex.from_frame(df[F.KEY].astype("int64"))
    at = _features().index.get_indexer(keys)
    if (at < 0).any():
        raise data.PlayerNotFound(tuple(int(k) for k in keys[int(np.argmax(at < 0))]))
    return live_totals_to_full_season(_features().iloc[at].reset_index(drop=True))


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Batch prediction for rows with player_id and season -> player_id, season, bpm_t2, p_starter (same order).

    Features are looked up in features.parquet; data.PlayerNotFound if a (player_id, season) is not there.
    bpm_t2 is on the shrunk scale: M2a for floor(age) <= 25 (or unknown age); for older players
    shrink_bpm(current BPM, current minutes), as in M4, -2.0 if BPM is unknown. p_starter is the calibrated M2b
    probability at every age; for older players it extrapolates.
    Live season: season totals (gp, gs, games_missed, vorp) are scaled to 82 games first, see
    `live_totals_to_full_season`; this cannot be validated. The current BPM of older players is shrunk with the
    minutes really played."""
    x = serving_rows(df)
    out = x[F.KEY].copy()
    out["bpm_t2"] = F.shrink_bpm(x["bpm"], x["min"]).fillna(data.REPLACEMENT_BPM).astype(float)
    out["p_starter"] = 0.0
    if len(x):
        young, b = is_young(x).to_numpy(), _load(NAME_B)
        if young.any():
            out.loc[young, "bpm_t2"] = _load(NAME_A)["model"].predict(x[young])
        out["p_starter"] = b["calibrator"].predict(score(b["model"], x, NAME_B))
    return out


def potential(player_id: int, season: int) -> dict:
    """{"bpm_t2": float, "p_starter": float} for the player's season `season`; rules as in predict_frame."""
    out = predict_frame(pd.DataFrame({"player_id": [player_id], "season": [season]})).iloc[0]
    return {"bpm_t2": float(out["bpm_t2"]), "p_starter": float(out["p_starter"])}


if __name__ == "__main__":
    from src.models import m2_potential as m2  # pickled classes must belong to the module, not to __main__

    logging.basicConfig(level=logging.INFO)
    versions = dict(v.split(":") for v in m2.train().split())
    for artifact, v in versions.items():
        res = registry.metrics(artifact, v)
        print("\n", artifact, v, res["model"], res["params"], "beats the baselines:", res["beats_baselines"])
        print(pd.DataFrame(res["validation"]).T.round(3).to_string())
        print(pd.DataFrame(res["gain_over"]).T.round(3).to_string())
