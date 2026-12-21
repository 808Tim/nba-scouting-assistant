"""M3: estimate first-year market-contract salary as a share of the cap (T4.2)."""
from __future__ import annotations

import logging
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


def _candidate_specs() -> list[tuple[str, dict]]:
    """Compact search across the assignment's model families and regularization ranges."""
    specs = [("ridge", {"alpha": a}) for a in (0.1, 10.0, 1000.0)]
    specs += [("random_forest", p) for p in (
        {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 30, "max_features": 0.7},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 15, "max_features": 0.7},
        {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 5, "max_features": 0.9},
    )]
    try:
        import lightgbm  # noqa: F401
        specs += [("lightgbm", p) for p in (
            {"n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 20},
            {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 31, "max_depth": 6, "min_child_samples": 40},
        )]
    except ImportError:
        pass
    try:
        import xgboost  # noqa: F401
        specs += [("xgboost", p) for p in (
            {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 15},
            {"n_estimators": 250, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 30},
        )]
    except ImportError:
        pass
    return specs


def _make_model(name: str, params: dict, seed: int = 3234) -> object:
    prep = SimpleImputer(strategy="median", add_indicator=True)
    if name == "ridge":
        return make_pipeline(prep, StandardScaler(), Ridge(**params))
    if name == "random_forest":
        return make_pipeline(prep, RandomForestRegressor(**params, random_state=seed, n_jobs=1))
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return make_pipeline(prep, LGBMRegressor(**params, reg_lambda=5.0, verbosity=-1, random_state=seed))
    if name == "xgboost":
        from xgboost import XGBRegressor
        return make_pipeline(prep, XGBRegressor(**params, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5.0, objective="reg:squarederror", n_jobs=1, random_state=seed))
    raise ValueError(f"unknown M3 estimator: {name}")


def _baseline() -> object:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10.0))


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def train() -> str:
    """Tune by expanding CV, select by validation, then save a versioned M3 artifact."""
    frame = _contract_frame(include_flagged=True)
    masks = {part: frame["sign_season"].between(*map(int, SEASONS["splits"]["m3"][part]))
             for part in ("train", "val", "test")}
    train_df, val_df = frame[masks["train"]], frame[masks["val"]]
    if train_df.empty or val_df.empty:
        raise ValueError("M3 needs non-empty train and validation contract rows")
    baseline = _baseline().fit(train_df[["t1_ppg"]], train_df["share"].to_numpy(float))
    baseline_all = _metrics(val_df["share"].to_numpy(float), baseline.predict(val_df[["t1_ppg"]]))

    # Check the assignment's flag policy on validation only. Keep flags when they
    # improve validation error; final test rows are never used for this decision.
    policies = [(True, train_df)]
    clean_train = train_df[~train_df["forced_split"].astype(bool) & ~train_df["after_gap"].astype(bool)]
    if len(clean_train) >= 100:
        policies.append((False, clean_train))
    specs = _candidate_specs()
    cv_scores: dict[tuple[bool, str, str], tuple[float, dict]] = {}
    cv_report = []
    for keep_flags, policy_df in policies:
        folds = list(expanding_cv(policy_df, "m3"))
        if not folds:
            raise ValueError("M3 expanding CV produced no folds; check the m3 train season range")
        for name, params in specs:
            fold_mae = []
            for fit_idx, val_idx in folds:
                fit, holdout = policy_df.iloc[fit_idx], policy_df.iloc[val_idx]
                model = _make_model(name, params)
                model.fit(fit[FEATURES], fit["share"].to_numpy(float))
                pred = np.clip(model.predict(holdout[FEATURES]), *SHARE_CLIP)
                fold_mae.append(float(mean_absolute_error(holdout["share"], pred)))
            mean_mae = float(np.mean(fold_mae))
            key = (keep_flags, name, repr(sorted(params.items())))
            cv_scores[key] = (mean_mae, params)
            cv_report.append({"keep_flags": keep_flags, "model": name, "params": params,
                              "mean_mae": mean_mae, "fold_mae": fold_mae})

    best = None
    all_scores: dict[str, dict] = {}
    for keep_flags, fit_df in policies:
        eval_df = val_df if keep_flags else val_df[
            ~val_df["forced_split"].astype(bool) & ~val_df["after_gap"].astype(bool)]
        if eval_df.empty:
            continue
        for name, params in specs:
            cv_mae = cv_scores[(keep_flags, name, repr(sorted(params.items())))][0]
            family = [v[0] for k, v in cv_scores.items() if k[0] == keep_flags and k[1] == name]
            if cv_mae > min(family):
                continue
            estimator = _make_model(name, params)
            estimator.fit(fit_df[FEATURES], fit_df["share"].to_numpy(float))
            pred = np.clip(estimator.predict(eval_df[FEATURES]), *SHARE_CLIP)
            score = _metrics(eval_df["share"].to_numpy(float), pred)
            score["cv_mae"] = cv_mae
            key = f"{name}_{'with' if keep_flags else 'without'}_flags"
            all_scores[key] = score
            if name != "ridge" and (best is None or score["mae"] < best["score"]["mae"]):
                best = {"name": name, "params": params, "keep_flags": keep_flags,
                        "score": score, "eval_rows": len(eval_df), "eval_df": eval_df,
                        "validation_pred": pred}
    if best is None:
        raise RuntimeError("No tree model available for M3")
    eval_df = best["eval_df"]
    baseline_train = train_df if best["keep_flags"] else clean_train
    baseline = _baseline().fit(baseline_train[["t1_ppg"]], baseline_train["share"].to_numpy(float))
    baseline_eval = _metrics(eval_df["share"].to_numpy(float), baseline.predict(eval_df[["t1_ppg"]]))
    if best["score"]["mae"] >= baseline_eval["mae"]:
        raise ValueError(f"No tree candidate beats the PPG baseline on validation: {best['score']} vs {baseline_eval}")

    final_train = train_df if best["keep_flags"] else clean_train
    final_model = _make_model(best["name"], best["params"])
    # Refit on train + validation after all model/policy choices are fixed.
    fit_df = pd.concat([final_train, val_df if best["keep_flags"] else val_df[
        ~val_df["forced_split"].astype(bool) & ~val_df["after_gap"].astype(bool)]], ignore_index=True)
    final_model.fit(fit_df[FEATURES], fit_df["share"].to_numpy(float))
    metrics = {"model": best["name"], "flags": "kept" if best["keep_flags"] else "dropped",
               "validation_mae": best["score"]["mae"], "validation_r2": best["score"]["r2"],
               "baseline_validation_mae": baseline_eval["mae"], "baseline_validation_r2": baseline_eval["r2"],
               "baseline_validation_all_rows": baseline_all,
               "candidate_validation": all_scores, "train_rows": int(len(final_train)),
               "validation_rows": int(best["eval_rows"]), "features": FEATURES,
               "selected_params": best["params"], "expanding_cv_candidates": cv_report,
               "validation_actual": eval_df["share"].astype(float).tolist(),
               "validation_prediction": np.asarray(best["validation_pred"], dtype=float).tolist()}
    card = ("# M3 salary model\n\n"
            f"Selected `{best['name']}` ({best['params']}) with flags {'kept' if best['keep_flags'] else 'excluded'} by validation MAE.\n\n"
            f"Validation MAE: {best['score']['mae']:.5f} cap share; PPG Ridge baseline: {baseline_eval['mae']:.5f}.\n"
            "Features use the two seasons before contract signing. The test split is reserved for final evaluation.\n")
    payload = {"estimator": final_model, "features": FEATURES, "model_name": best["name"]}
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
