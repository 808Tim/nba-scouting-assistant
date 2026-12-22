"""M3: estimate first-year market-contract salary as a share of the cap (T4.2)."""
from __future__ import annotations

import logging
import inspect
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src import data
from src.config import PROCESSED, SEASONS
from src.models import registry
from src.splits import expanding_cv

IS_STUB = False
SHARE_CLIP = (0.001, 0.55)
logger = logging.getLogger(__name__)

# Each contract is represented only by information available before it was signed.
BASE_FEATURES = [
    "age_feb1", "years_in_league", "gp", "games_missed", "mpg", "min_pct",
    "ppg", "p100_pts", "p100_reb", "p100_ast", "p100_fg3_a", "p100_fta",
    "adv_ts_pct", "adv_usg_pct", "adv_ast_pct", "adv_reb_pct", "adv_tm_tov_pct",
    "br_bpm", "br_obpm", "br_dbpm", "br_ws_48", "br_vorp", "br_all_star",
    "br_team_all_nba", "br_team_all_defense", "br_share_nba_mvp", "br_share_nba_roy",
]
ARCHETYPE_IDS = tuple(range(9))
ARCHETYPE_FEATURES = [f"archetype_{i}" for i in ARCHETYPE_IDS]
FEATURES = [f"t1_{c}" for c in BASE_FEATURES] + [f"t2_{c}" for c in BASE_FEATURES] + [
    f"delta_{c}" for c in ("age_feb1", "years_in_league", "gp", "games_missed", "mpg", "min_pct",
                            "ppg", "p100_pts", "adv_ts_pct", "adv_usg_pct", "br_bpm", "br_ws_48")
] + ARCHETYPE_FEATURES


@lru_cache(maxsize=1)
def _archetype_table() -> pd.DataFrame:
    """M1 assignments from A's feature table, keyed by player-season."""
    path = PROCESSED / "features.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["player_id", "season", "archetype"])
    return pd.read_parquet(path, columns=["player_id", "season", "archetype"])[
        ["player_id", "season", "archetype"]].drop_duplicates(["player_id", "season"])


def _season_features(ps: pd.DataFrame) -> pd.DataFrame:
    d = ps.copy()
    if "archetype" not in d:
        d = d.merge(_archetype_table(), on=["player_id", "season"], how="left")
    gp = d["gp"].astype(float).replace(0, np.nan)
    d["ppg"] = d["pts"].astype(float) / gp
    # B-Ref stores All-NBA/All-Defense team placement as ordinal strings.
    # Convert 1st/2nd/3rd team to a small award-strength numeric input.
    for col in ("br_team_all_nba", "br_team_all_defense"):
        if col in d:
            d[col] = d[col].map({"1st": 3.0, "2nd": 2.0, "3rd": 1.0}).fillna(0.0)
    for col in BASE_FEATURES:
        if col not in d:
            d[col] = np.nan
    if "archetype" not in d:
        d["archetype"] = np.nan
    return d[["player_id", "season"] + BASE_FEATURES + ["archetype"]]


def _contract_frame(include_flagged: bool = True) -> pd.DataFrame:
    """One row per usable market contract, with t-1/t-2 features and target share."""
    contracts = data.contracts().copy()
    contracts = contracts[contracts["type"].isin(["regular", "max"]) & contracts["share"].notna()]
    # Contracts before the split history do not have both required pre-signing seasons.
    lo = int(SEASONS["splits"]["m3"]["train"][0])
    hi = int(SEASONS["splits"]["m3"]["test"][1])
    contracts = contracts[contracts["sign_season"].between(lo, hi)]
    if not include_flagged:
        contracts = contracts[~contracts["forced_split"].astype(bool) & ~contracts["after_gap"].astype(bool)]
    sf = _season_features(data.player_seasons())
    t1 = sf.rename(columns={"season": "sign_season"} | {c: f"t1_{c}" for c in BASE_FEATURES})
    t1["sign_season"] += 1
    t2 = sf[["player_id", "season"] + BASE_FEATURES].rename(
        columns={"season": "sign_season"} | {c: f"t2_{c}" for c in BASE_FEATURES})
    t2["sign_season"] += 2
    out = contracts.merge(t1, on=["player_id", "sign_season"], how="left")
    out = out.merge(t2, on=["player_id", "sign_season"], how="left")
    for archetype_id in ARCHETYPE_IDS:
        out[f"archetype_{archetype_id}"] = (out["archetype"] == archetype_id).astype(float)
    for c in ("age_feb1", "years_in_league", "gp", "games_missed", "mpg", "min_pct",
              "ppg", "p100_pts", "adv_ts_pct", "adv_usg_pct", "br_bpm", "br_ws_48"):
        out[f"delta_{c}"] = out[f"t1_{c}"] - out[f"t2_{c}"]
    out = out.dropna(subset=["t1_ppg", "share"])
    return out


def _model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build the exact named model matrix from a player's latest and prior seasons."""
    d = _season_features(df)
    ps = _season_features(data.player_seasons())
    prior = ps[["player_id", "season"] + BASE_FEATURES].rename(columns={"season": "_prior_season"})
    prior["season"] = prior["_prior_season"] + 1
    prior = prior.drop(columns="_prior_season")
    prior = prior.rename(columns={c: f"prior_{c}" for c in BASE_FEATURES})
    d = d.merge(prior, on=["player_id", "season"], how="left")
    # pandas merge resets the row index; preserve alignment with the input batch.
    d.index = df.index
    x = pd.DataFrame(index=df.index)
    for c in BASE_FEATURES:
        x[f"t1_{c}"] = d[c]
        x[f"t2_{c}"] = d[f"prior_{c}"]
    for c in ("age_feb1", "years_in_league", "gp", "games_missed", "mpg", "min_pct",
              "ppg", "p100_pts", "adv_ts_pct", "adv_usg_pct", "br_bpm", "br_ws_48"):
        x[f"delta_{c}"] = d[c] - d[f"prior_{c}"]
    for archetype_id in ARCHETYPE_IDS:
        x[f"archetype_{archetype_id}"] = (d["archetype"] == archetype_id).astype(float)
    return x[FEATURES]


def _candidate_specs(seed: int = 3234, draws: int = 15) -> list[tuple[str, dict]]:
    """Seeded random search with `draws` settings per available model family."""
    rng = np.random.default_rng(seed)
    specs = [("ridge", {"alpha": float(10 ** rng.uniform(-3, 3))}) for _ in range(draws)]
    specs += [("random_forest", {
        "n_estimators": int(rng.integers(300, 801)),
        "max_depth": int(rng.integers(4, 17)),
        "min_samples_leaf": int(rng.integers(5, 51)),
        "max_features": float(rng.uniform(0.3, 1.0)),
    }) for _ in range(draws)]
    try:
        import lightgbm  # noqa: F401
        specs += [("lightgbm", {
            "n_estimators": 800,
            "learning_rate": float(10 ** rng.uniform(-2, -1)),
            "num_leaves": int(rng.integers(15, 64)),
            "max_depth": int(rng.integers(3, 9)),
            "min_child_samples": int(rng.integers(10, 101)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.6, 1.0)),
        }) for _ in range(draws)]
    except ImportError:
        pass
    try:
        import xgboost  # noqa: F401
        specs += [("xgboost", {
            "n_estimators": 800,
            "learning_rate": float(10 ** rng.uniform(-2, -1)),
            "max_leaves": int(rng.integers(15, 64)),
            "max_depth": int(rng.integers(3, 9)),
            "min_child_weight": int(rng.integers(10, 101)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.6, 1.0)),
            "grow_policy": "lossguide",
            "tree_method": "hist",
        }) for _ in range(draws)]
    except ImportError:
        pass
    return specs


def _active_features(frame: pd.DataFrame) -> list[str]:
    """Drop unavailable columns, including the cold-start t2/delta block."""
    features = list(FEATURES)
    t2_features = [col for col in features if col.startswith("t2_")]
    if frame[t2_features].isna().all().all():
        features = [col for col in features if not col.startswith("t2_") and not col.startswith("delta_")]
    return [col for col in features if frame[col].notna().any()]


def _make_estimator(name: str, params: dict, seed: int = 3234, early_stopping: bool = False) -> object:
    params = dict(params)
    if name == "ridge":
        return Ridge(**params)
    if name == "random_forest":
        return RandomForestRegressor(**params, random_state=seed, n_jobs=1)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params, reg_lambda=5.0, verbosity=-1, random_state=seed,
                             n_jobs=1, subsample_freq=1)
    if name == "xgboost":
        from xgboost import XGBRegressor
        options = {**params, "reg_lambda": 5.0, "objective": "reg:squarederror",
                   "eval_metric": "mae", "n_jobs": 1, "random_state": seed, "verbosity": 0}
        if early_stopping:
            options["early_stopping_rounds"] = 30
        return XGBRegressor(**options)
    raise ValueError(f"unknown M3 estimator: {name}")


def _make_model(name: str, params: dict, seed: int = 3234) -> object:
    prep = SimpleImputer(strategy="median", add_indicator=True)
    estimator = _make_estimator(name, params, seed)
    if name == "ridge":
        return make_pipeline(prep, StandardScaler(), estimator)
    return make_pipeline(prep, estimator)


def _baseline() -> object:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10.0))


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def _cv_fold_predict(name: str, params: dict, fit: pd.DataFrame, holdout: pd.DataFrame,
                     seed: int = 3234) -> tuple[np.ndarray, int | None]:
    """Use a time-ordered inner stop season for boosting, then refit the outer fold."""
    features = _active_features(fit)
    effective = dict(params)
    best_iteration = None
    if name in {"lightgbm", "xgboost"}:
        seasons = np.sort(fit["sign_season"].astype(int).unique())
        if len(seasons) >= 3:
            inner_season = int(seasons[-1])
            inner_train = fit[fit["sign_season"] < inner_season]
            inner_val = fit[fit["sign_season"] == inner_season]
            inner_features = _active_features(inner_train)
            if not inner_train.empty and not inner_val.empty and inner_features:
                imputer = SimpleImputer(strategy="median", add_indicator=True)
                x_fit = imputer.fit_transform(inner_train[inner_features])
                x_val = imputer.transform(inner_val[inner_features])
                estimator = _make_estimator(name, params, seed, early_stopping=True)
                if name == "lightgbm":
                    from lightgbm import early_stopping
                    y_inner_val = inner_val["share"].to_numpy(float)
                    fit_kwargs = {"eval_metric": "l1", "callbacks": [early_stopping(30, verbose=False)]}
                    if "eval_X" in inspect.signature(estimator.fit).parameters:
                        fit_kwargs.update(eval_X=x_val, eval_y=y_inner_val)
                    else:
                        fit_kwargs["eval_set"] = [(x_val, y_inner_val)]
                    estimator.fit(x_fit, inner_train["share"].to_numpy(float), **fit_kwargs)
                    best_iteration = int(estimator.best_iteration_ or params["n_estimators"])
                else:
                    estimator.fit(x_fit, inner_train["share"].to_numpy(float),
                                  eval_set=[(x_val, inner_val["share"].to_numpy(float))], verbose=False)
                    best_iteration = int(getattr(estimator, "best_iteration", params["n_estimators"] - 1)) + 1
        if best_iteration is None:
            best_iteration = int(params["n_estimators"])
        effective["n_estimators"] = max(1, best_iteration)
    model = _make_model(name, effective, seed)
    model.fit(fit[features], fit["share"].to_numpy(float))
    return np.clip(model.predict(holdout[features]), *SHARE_CLIP), best_iteration


def train() -> str:
    """Seeded train-only search, same-row validation policy choice, then final refit."""
    started = time.perf_counter()
    frame = _contract_frame(include_flagged=True)
    train_lo, train_hi = map(int, SEASONS["splits"]["m3"]["train"])
    val_lo, val_hi = map(int, SEASONS["splits"]["m3"]["val"])
    # Keep validation for selection, and remove test seasons from the training procedure entirely.
    frame = frame[frame["sign_season"].between(train_lo, val_hi)]
    train_df = frame[frame["sign_season"].between(train_lo, train_hi)]
    val_df = frame[frame["sign_season"].between(val_lo, val_hi)]
    if train_df.empty or val_df.empty:
        raise ValueError("M3 needs non-empty train and validation contract rows")

    clean_train = train_df[~train_df["forced_split"].astype(bool) & ~train_df["after_gap"].astype(bool)]
    policies = [(True, train_df)]
    if len(clean_train) >= 100:
        policies.append((False, clean_train))
    specs = _candidate_specs(seed=3234, draws=15)
    families = list(dict.fromkeys(name for name, _ in specs))
    cv_report = []
    family_winners: dict[tuple[bool, str], dict] = {}

    # The same 15 sampled settings per family are evaluated under both flag policies.
    for keep_flags, policy_df in policies:
        folds = list(expanding_cv(policy_df, "m3"))
        if not folds:
            raise ValueError("M3 expanding CV produced no folds; check the m3 train season range")
        for name in families:
            family_specs = [(family, params) for family, params in specs if family == name]
            best = None
            for _, params in family_specs:
                fold_mae, fold_iterations = [], []
                for fit_idx, holdout_idx in folds:
                    fit, holdout = policy_df.iloc[fit_idx], policy_df.iloc[holdout_idx]
                    pred, iterations = _cv_fold_predict(name, params, fit, holdout)
                    fold_mae.append(float(mean_absolute_error(holdout["share"], pred)))
                    if iterations is not None:
                        fold_iterations.append(int(iterations))
                mean_mae = float(np.mean(fold_mae))
                row = {"keep_flags": keep_flags, "model": name, "params": params,
                       "mean_mae": mean_mae, "fold_mae": fold_mae,
                       "best_iterations": fold_iterations}
                cv_report.append(row)
                if best is None or mean_mae < best["mean_mae"]:
                    best = {"params": params, "mean_mae": mean_mae,
                            "best_iterations": fold_iterations}
            family_winners[(keep_flags, name)] = best

    baseline_all = _baseline().fit(train_df[["t1_ppg"]], train_df["share"].to_numpy(float))
    baseline_all_metrics = _metrics(val_df["share"].to_numpy(float),
                                    np.clip(baseline_all.predict(val_df[["t1_ppg"]]), *SHARE_CLIP))
    baseline_by_policy = {}
    candidates = []
    for keep_flags, policy_train in policies:
        baseline = _baseline().fit(policy_train[["t1_ppg"]], policy_train["share"].to_numpy(float))
        baseline_by_policy[keep_flags] = _metrics(
            val_df["share"].to_numpy(float), np.clip(baseline.predict(val_df[["t1_ppg"]]), *SHARE_CLIP))
        features = _active_features(policy_train)
        for name in families:
            winner = family_winners[(keep_flags, name)]
            params = dict(winner["params"])
            effective_params = dict(params)
            if name in {"lightgbm", "xgboost"} and winner["best_iterations"]:
                effective_params["n_estimators"] = max(1, int(np.median(winner["best_iterations"])))
            model = _make_model(name, effective_params)
            model.fit(policy_train[features], policy_train["share"].to_numpy(float))
            prediction = np.clip(model.predict(val_df[features]), *SHARE_CLIP)
            score = _metrics(val_df["share"].to_numpy(float), prediction)
            score.update({"cv_mae": winner["mean_mae"], "keep_flags": keep_flags,
                          "params": effective_params, "features": features})
            candidates.append({"model": name, "params": effective_params, "score": score,
                               "keep_flags": keep_flags, "fit_df": policy_train,
                               "prediction": prediction, "cv": winner})

    trees = [candidate for candidate in candidates if candidate["model"] != "ridge"]
    best = min(trees, key=lambda candidate: candidate["score"]["mae"])
    baseline_selected = baseline_by_policy[best["keep_flags"]]
    if best["score"]["mae"] >= baseline_selected["mae"]:
        raise ValueError(f"No tree model beats the PPG baseline on the common validation rows: "
                         f"{best['score']} vs {baseline_selected}")

    selected_val = val_df if best["keep_flags"] else val_df[
        ~val_df["forced_split"].astype(bool) & ~val_df["after_gap"].astype(bool)]
    final_fit = pd.concat([best["fit_df"], selected_val], ignore_index=True)
    final_features = _active_features(final_fit)
    final_model = _make_model(best["model"], best["params"])
    final_model.fit(final_fit[final_features], final_fit["share"].to_numpy(float))

    all_scores = {}
    for candidate in candidates:
        key = f"{candidate['model']}_{'with' if candidate['keep_flags'] else 'without'}_flags"
        all_scores[key] = {k: v for k, v in candidate["score"].items()
                           if k in {"mae", "r2", "cv_mae", "keep_flags", "params", "features"}}
    runtime = float(time.perf_counter() - started)
    metrics = {"model": best["model"], "flags": "kept" if best["keep_flags"] else "dropped",
               "validation_mae": best["score"]["mae"], "validation_r2": best["score"]["r2"],
               "baseline_validation_mae": baseline_selected["mae"],
               "baseline_validation_r2": baseline_selected["r2"],
               "baseline_validation_all_rows": baseline_all_metrics,
               "baseline_validation_selected_policy": baseline_selected,
               "candidate_validation": all_scores, "train_rows": int(len(best["fit_df"])),
               "validation_rows": int(len(val_df)), "features": final_features,
               "selected_params": best["params"], "search_draws_per_family": 15,
               "expanding_cv_candidates": cv_report, "train_runtime_seconds": runtime,
               "validation_actual": val_df["share"].astype(float).tolist(),
               "validation_prediction": np.asarray(best["prediction"], dtype=float).tolist()}
    flags_label = "kept" if best["keep_flags"] else "dropped"
    cold_start = not any(col.startswith("t2_") for col in final_features)
    card = ("# M3 salary model\n\n"
            f"Selected `{best['model']}` ({best['params']}); flag policy: {flags_label}. "
            f"Both flag policies were scored on the same {len(val_df)} validation rows.\n\n"
            f"Validation MAE/R2: {best['score']['mae']:.5f} / {best['score']['r2']:.5f}; "
            f"PPG baseline under selected policy: {baseline_selected['mae']:.5f} / {baseline_selected['r2']:.5f}. "
            f"All-flags PPG baseline: {baseline_all_metrics['mae']:.5f} / {baseline_all_metrics['r2']:.5f}.\n\n"
            "Search used 15 seeded random draws per family and expanding-window folds in training seasons only. "
            "LightGBM/XGBoost early stopping used the latest season of each training fold as an inner time-ordered holdout. "
            f"Training runtime: {runtime:.1f} seconds.\n\n"
            f"Cold-start feature fallback used: {'yes' if cold_start else 'no'}. "
            "Features use only seasons before contract signing. M3 test seasons were excluded from every choice.\n")
    payload = {"estimator": final_model, "features": final_features, "model_name": best["model"]}
    version = registry.save("m3", payload, metrics, card, compare="validation_mae")
    _loaded.cache_clear()
    return version


@lru_cache(maxsize=1)
def _loaded() -> dict:
    try:
        return registry.load("m3")
    except FileNotFoundError:
        # A usable baseline before train() is run; training replaces it with M3.
        logger.warning("M3 artifact is missing; using the PPG salary baseline until the M3 model is trained.")
        training = _contract_frame().loc[
            lambda d: d["sign_season"].between(*map(int, SEASONS["splits"]["m3"]["train"]))
        ]
        return {"estimator": _baseline().fit(training[["t1_ppg"]], training["share"].to_numpy(float)),
            "features": ["t1_ppg"], "model_name": "ppg_baseline"}


def feature_matrix(player_ids: list[int], season: int) -> pd.DataFrame:
    """Return model input columns, indexed by player_id, for SHAP explanations."""
    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & ps["player_id"].isin(player_ids)].copy()
    if rows.empty:
        return pd.DataFrame(index=pd.Index([], name="player_id"), columns=_loaded()["features"], dtype=float)
    x = _model_frame(rows)
    x.index = rows["player_id"].to_numpy()
    x.index.name = "player_id"
    return x[_loaded()["features"]]


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Batch salary-share predictions for player-seasons rows."""
    payload = _loaded()
    x = _model_frame(df)
    share = np.clip(payload["estimator"].predict(x[payload["features"]]), *SHARE_CLIP)
    return pd.DataFrame({"player_id": df["player_id"].to_numpy(), "season": df["season"].to_numpy(),
                         "share_hat": share}, index=df.index)


def fair_salary(player_id: int, season: int) -> dict:
    """Fair salary from the player's season `season`, quoted at today's cap."""
    r = data.row(player_id, season)
    share = float(predict_frame(r.to_frame().T)["share_hat"].iloc[0])
    usd = share * data.cap_now()
    actual = None if pd.isna(r["salary_pct_cap"]) else float(r["salary_pct_cap"]) * data.cap_now()
    return {"share": share, "usd": usd, "actual": actual, "gap": None if actual is None else actual - usd}


def final_test(version: str = "latest", n_boot: int = 2000, seed: int = 0) -> dict:
    """Final evaluation of the registered M3, as it is, on market contracts signed in the test seasons.

    Run once for the final report; nothing is refitted except the PPG baseline, which is fitted on the
    same train + validation contracts (same flag policy) as the final M3 fit. MAE in % of cap; the 95%
    interval of the MAE gain resamples players, because a player can sign more than one test contract."""
    v = registry.latest_version("m3") if version == "latest" else version
    payload, meta = registry.load("m3", v), registry.metrics("m3", v)
    frame = _contract_frame(include_flagged=True)
    train_lo = int(SEASONS["splits"]["m3"]["train"][0])
    val_hi = int(SEASONS["splits"]["m3"]["val"][1])
    test_lo, test_hi = map(int, SEASONS["splits"]["m3"]["test"])
    fit = frame[frame["sign_season"].between(train_lo, val_hi)]
    if meta["flags"] != "kept":
        fit = fit[~fit["forced_split"].astype(bool) & ~fit["after_gap"].astype(bool)]
    test = frame[frame["sign_season"].between(test_lo, test_hi)].reset_index(drop=True)
    y = test["share"].to_numpy(float)
    model = np.clip(payload["estimator"].predict(test[payload["features"]]), *SHARE_CLIP)
    baseline = np.clip(_baseline().fit(fit[["t1_ppg"]], fit["share"].to_numpy(float)).predict(test[["t1_ppg"]]),
                       *SHARE_CLIP)
    err_m, err_b = np.abs(model - y), np.abs(baseline - y)

    codes, players = pd.factorize(test["player_id"])
    sums = np.bincount(codes, weights=err_b - err_m, minlength=len(players))
    counts = np.bincount(codes, minlength=len(players)).astype(float)
    draws = np.random.default_rng(seed).multinomial(len(players), np.full(len(players), 1 / len(players)),
                                                    size=n_boot)
    boot = (draws @ sums) / (draws @ counts)

    by_type = {}
    for kind, g in test.groupby("type"):
        idx = g.index.to_numpy()
        by_type[kind] = {"n": int(len(idx)), "mae_model_pct": float(100 * err_m[idx].mean()),
                         "mae_baseline_pct": float(100 * err_b[idx].mean())}
    return {"version": v, "model": payload["model_name"], "flags": meta["flags"],
            "test_seasons": [test_lo, test_hi], "n_contracts": int(len(test)), "n_players": int(len(players)),
            "baseline_fit_rows": int(len(fit)),
            "mae_model_pct": float(100 * err_m.mean()), "mae_baseline_pct": float(100 * err_b.mean()),
            "r2_model": float(r2_score(y, model)), "r2_baseline": float(r2_score(y, baseline)),
            "gain_pct": float(100 * (err_b - err_m).mean()),
            "gain_ci_pct": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
            "validation_mae_pct": float(100 * meta["validation_mae"]),
            "validation_baseline_mae_pct": float(100 * meta["baseline_validation_mae"]),
            "validation_r2": float(meta["validation_r2"]), "by_type": by_type}
