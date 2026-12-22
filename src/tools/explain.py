"""TreeSHAP drivers of the M2 and M3 predictions (T4.4). Owner: role A.

What is explained (phi_0 + sum of phi = this output, exactly):
- m2a: the M2a forest, in BPM points two seasons ahead (shrunk scale of bpm_t2). For players older than 25
  `m2_potential.potential` returns their shrunk current BPM instead of M2a, so for them the drivers describe what
  the forest would predict, not the served number.
- m2b: the starter probability of the M2b forest BEFORE isotonic calibration, in probability points (0.10 = 10
  percentage points). Calibration is a step function of the whole score, so it cannot be split into additive parts.
  Signs and order of the drivers carry over to p_starter (calibration never decreases it), sizes only roughly:
  phi_0 + sum of phi is the uncalibrated score, which balanced class weights make too high for most players.
  "Raises" and "lowers" are relative to phi_0, the weighted average of the train rows (about 0.63, because starters
  play more minutes and the classes are balanced), so most drivers of an ordinary player are negative.
- m3: role B's registered tree model (`m3_salary`), share of the salary cap BEFORE m3_salary clips it to
  SHARE_CLIP, in share points (0.01 = 1% of the cap). Inputs: `m3_salary.feature_matrix`, i.e. the given season
  (t1), the one before (t2) and their difference (delta). Its groups are M3_GROUPS: the groups of FEATURE_GROUPS
  that M3 also has, plus "points per game" (ppg, an M3-only input). See M3_GROUP_OF_BASE.

Features are summed into the groups of features.FEATURE_GROUPS; the one-hot archetype columns go into "context".
A group is shown under a readable name with one representative value of the player, see GROUPS.
Rows come from `m2_potential.serving_rows`: live-season totals are scaled exactly as in the predictions.
"""
from __future__ import annotations

import logging
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src import data
from src.config import SEASONS
from src import features as F
from src.models import m2_potential as m2
from src.models import m3_salary, registry

log = logging.getLogger(__name__)

IS_STUB = False
MODELS = ("m2a", "m2b", "m3")

TOP_GROUPS = 5  # groups that must stay at the top when the seed changes
TIE_TOLERANCE = 0.25  # reason: see is_stable
# for the model cards of M2a and M2b
STABILITY_NOTE = f"""- SHAP stability (`explain.is_stable`): a feature group in the top {TOP_GROUPS} for one seed must reach at least
  {1 - TIE_TOLERANCE:.0%} of the importance at place {TOP_GROUPS} for every other seed (tie tolerance {TIE_TOLERANCE:.0%}). Reason for the tolerance:
  almost equal groups swap places between seeds, platforms and library builds. {TIE_TOLERANCE:.0%} was the smallest value tried at
  which M2a and M2b passed for all 220 sets of three out of 12 seeds; LightGBM for M2b failed in about 85% of them.
"""

# FEATURE_GROUPS key -> (name shown to users, representative feature, factor, meaning of "value")
GROUPS: dict[str, tuple[str, str, float, str]] = {
    "identity": ("age and body", "age", 1, "age on 1 February, years"),
    "box_per100": ("box score", "p100_pts", 1, "points per 100 possessions"),
    "efficiency_usage": ("efficiency and usage", "usg_pct", 1, "usage, % of team plays"),
    "shot_profile": ("shot profile", "rim_freq", 100, "shots at the rim, % of his shots"),
    "tracking": ("ball and movement", "trk_touches_p36", 1, "touches per 36 minutes"),
    "impact": ("overall impact", "bpm", 1, "BPM this season"),
    "availability": ("playing time", "mpg", 1, "minutes per game"),
    "change": ("change from last season", "d_bpm", 1, "BPM minus last season's BPM"),
    "context": ("team, style, awards", "team_net_rating", 1, "net rating of his team"),
}


# ---------------------------------------------------------------- SHAP values

@lru_cache(maxsize=8)
def _explainer(pipe: Pipeline) -> shap.TreeExplainer:
    return shap.TreeExplainer(pipe["model"])


def model_output(pipe: Pipeline, x: pd.DataFrame) -> np.ndarray:
    """The explained quantity: the regression output (M2a) or the uncalibrated probability (M2b forest).
    For a LightGBM classifier, which is only a comparison model of M2b, it is the raw output in log-odds."""
    if not hasattr(pipe["model"], "predict_proba"):
        return pipe.predict(x)
    if isinstance(pipe["model"], RandomForestClassifier):
        return pipe.predict_proba(x)[:, 1]
    return np.ravel(pipe["model"].predict_proba(pipe["inputs"].transform(x), raw_score=True))


def contributions(pipe: Pipeline, x: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """(phi per row and column of FEATURES, phi_0) of a fitted M2 pipeline; archetype = sum of its one-hot columns."""
    inputs = pipe["inputs"].transform(x)
    names = inputs.columns if isinstance(inputs, pd.DataFrame) else pipe["inputs"].get_feature_names_out()
    explainer = _explainer(pipe)
    with warnings.catch_warnings():  # a notice about the return type of binary LightGBM models
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        values = explainer.shap_values(inputs)
    if np.ndim(values) == 3:  # forest classifier: one layer per class, the last one is "starter"
        values = values[:, :, -1]
    phi = pd.DataFrame(values, columns=names, index=x.index)
    hot = [c for c in phi if c.startswith("archetype_")]
    if hot:
        phi = phi.drop(columns=hot).assign(archetype=phi[hot].sum(axis=1))
    return phi[F.FEATURES], float(np.ravel(explainer.expected_value)[-1])


def by_group(phi: pd.DataFrame) -> pd.DataFrame:
    """Sum of phi over the features of each group; columns = FEATURE_GROUPS keys."""
    return pd.DataFrame({g: phi[cols].sum(axis=1) for g, cols in F.FEATURE_GROUPS.items()})


def global_importance(pipe: Pipeline, x: pd.DataFrame) -> pd.Series:
    """Mean |phi| per group over the rows of x, largest first."""
    return by_group(contributions(pipe, x)[0]).abs().mean().sort_values(ascending=False, kind="stable")


def seed_importance(name: str, params: dict, train_rows: pd.DataFrame, x: pd.DataFrame, task: str,
                    seeds: tuple[int, ...] = (0, 1, 2)) -> list[pd.Series]:
    """global_importance on x for one refit of the model per random seed."""
    return [global_importance(m2.fit(name, params | {"random_state": s}, train_rows, task), x) for s in seeds]


def is_stable(importances: list[pd.Series], k: int = TOP_GROUPS, tie: float = TIE_TOLERANCE) -> bool:
    """The stability criterion of the project: the same k groups lead for every seed, up to near ties.

    importances: one global_importance per seed. A group that is in the top k for one seed must reach at least
    (1 - tie) times the k-th largest importance for every other seed. The order inside the top k may differ.

    Why a tolerance: places 5 and 6 of M2a are almost equal, so they swap between seeds, platforms and library
    builds although the explanation stays the same. Why 25%: with 12 seeds (all 220 sets of three) on validation it
    was the smallest tolerance tried (steps of 5 points) at which both forests always pass. LightGBM for M2b still
    failed in about 85% of the sets, so the criterion keeps telling models apart. tie=0 is the strict version: M2a
    passed it in 75% of the sets."""
    lead = {g for s in importances for g in s.nlargest(k).index}
    return all(s[g] >= (1 - tie) * s.nlargest(k).iloc[-1] for s in importances for g in lead)


def group_value(row: pd.Series, group: str) -> float:
    """Representative value of a group; 0.0 if unknown (d_bpm without a previous season): the API needs a number."""
    _, feature, factor, _ = GROUPS[group]
    return 0.0 if pd.isna(row[feature]) else float(row[feature] * factor)


# ---------------------------------------------------------------- m3 (role B's salary model)

# M3 columns are <layer>_<base>: t1_ = the season before signing (the explained season), t2_ = the one before,
# delta_ = t1 - t2. t1_ and t2_ of a base column go into that column's group; every delta_ goes into "change".
# The imputer's missing-value indicators go into the group of their column.
M3_GROUP_OF_BASE: dict[str, str] = {
    "age_feb1": "identity", "years_in_league": "identity",
    "p100_pts": "box_per100", "p100_ast": "box_per100", "p100_fg3_a": "box_per100", "p100_fta": "box_per100",
    "p100_reb": "box_per100",  # features.py has oreb and dreb; reb is their sum
    "adv_ts_pct": "efficiency_usage", "adv_usg_pct": "efficiency_usage", "adv_ast_pct": "efficiency_usage",
    "adv_reb_pct": "efficiency_usage", "adv_tm_tov_pct": "efficiency_usage",  # NBA versions of the B-Ref rates
    "br_bpm": "impact", "br_obpm": "impact", "br_dbpm": "impact", "br_ws_48": "impact", "br_vorp": "impact",
    "gp": "availability", "games_missed": "availability", "mpg": "availability", "min_pct": "availability",
    "br_all_star": "context", "br_team_all_nba": "context", "br_team_all_defense": "context",
    "br_share_nba_mvp": "context", "br_share_nba_roy": "context",
    "ppg": "scoring_volume",  # M3 only: points per game, the input of the PPG baseline; no FEATURE_GROUPS match
}
# group -> (name shown, representative M3 column, factor, meaning of "value"); the extra group is M3 only
M3_GROUPS: dict[str, tuple[str, str, float, str]] = {
    "identity": (GROUPS["identity"][0], "t1_age_feb1", 1, "age on 1 February, years"),
    "box_per100": (GROUPS["box_per100"][0], "t1_p100_pts", 1, "points per 100 possessions"),
    "efficiency_usage": (GROUPS["efficiency_usage"][0], "t1_adv_usg_pct", 100, "usage, % of team plays"),
    "impact": (GROUPS["impact"][0], "t1_br_bpm", 1, "BPM this season"),
    "availability": (GROUPS["availability"][0], "t1_mpg", 1, "minutes per game"),
    "change": (GROUPS["change"][0], "delta_br_bpm", 1, "BPM minus last season's BPM"),
    "context": ("style and awards", "t1_br_all_star", 1, "All-Star this season (1 = yes)"),
    "scoring_volume": ("points per game", "t1_ppg", 1, "points per game"),
}
M3_TREES = ("random_forest", "lightgbm", "xgboost")
# phi_0 + sum of phi = M3 output within this tolerance; M2 keeps 1e-6. XGBoost stores thresholds and leaf values
# and computes predictions in single precision (about 7 digits): on 2024-25 rows (outputs around 0.1) the error is
# 2.5e-7 here, close to 1e-6, and the summation order can differ on other machines. 1e-5 is 0.001% of the cap.
M3_ADDITIVITY_TOL = 1e-5


def m3_group(column: str) -> str:
    """M3_GROUPS key of an M3 input column (or of its missing-value indicator)."""
    c = column.removeprefix("missingindicator_")
    if c.startswith("delta_"):
        return "change"
    if c.startswith("archetype_"):
        return "context"
    return M3_GROUP_OF_BASE[c.split("_", 1)[1]]


def m3_model() -> dict:
    """The registered M3 payload; trains M3 if none is saved. RuntimeError if it is not a tree model."""
    if registry.latest_version("m3") is None:
        log.warning("no saved m3 version: training one now")
        m3_salary.train()
    payload = m3_salary._loaded()
    if payload["model_name"] not in M3_TREES:
        raise RuntimeError(f"M3 is a {payload['model_name']}, TreeSHAP needs one of {M3_TREES}")
    return payload


def m3_rows(player_ids, season: int) -> pd.DataFrame:
    """M3 inputs of the players' season `season` (m3_salary.feature_matrix), in the order of player_ids.

    M3 is loaded (trained if no artifact exists) first: before M3 is trained, feature_matrix returns the
    PPG fallback columns, which the tree model cannot use ("feature names should match")."""
    m3_model()
    x = m3_salary.feature_matrix(list(player_ids), season)
    return x.loc[[p for p in player_ids if p in x.index]]


def m3_output(x: pd.DataFrame) -> np.ndarray:
    """The explained quantity: the M3 share of the cap before m3_salary clips it to SHARE_CLIP."""
    return np.asarray(m3_model()["estimator"].predict(x), dtype=float)


def m3_contributions(x: pd.DataFrame, estimator=None) -> tuple[pd.DataFrame, float]:
    """(phi per row and M3 input column, phi_0), in share of the cap; indicators added to their column."""
    est = estimator if estimator is not None else m3_model()["estimator"]
    prep, tree = est[:-1], est[-1]
    explainer = shap.TreeExplainer(tree)
    values = np.asarray(explainer.shap_values(prep.transform(x)), dtype=float)
    # read phi_0 only after shap_values: for XGBoost a fresh explainer reports a slightly different expected_value
    base = float(np.ravel(explainer.expected_value)[0])
    phi = pd.DataFrame(values, columns=prep.get_feature_names_out(), index=x.index)
    phi = phi.T.groupby(lambda c: c.removeprefix("missingindicator_")).sum().T
    return phi[list(x.columns)], base


def m3_by_group(phi: pd.DataFrame) -> pd.DataFrame:
    """Sum of phi over the columns of each M3 group; columns = M3_GROUPS keys."""
    return phi.T.groupby(m3_group).sum().T[list(M3_GROUPS)]


def m3_importance(x: pd.DataFrame, estimator=None) -> pd.Series:
    """Mean |phi| per M3 group over the rows of x, largest first."""
    return m3_by_group(m3_contributions(x, estimator)[0]).abs().mean().sort_values(ascending=False, kind="stable")


def m3_seed_importance(x: pd.DataFrame, seeds: tuple[int, ...] = (0, 1, 2)) -> list[pd.Series]:
    """m3_importance for one refit per random seed, on the rows the served M3 was fitted on.

    Those rows follow m3_salary.train: market contracts of the train and validation seasons, train rows first,
    flagged contracts dropped if the metrics say so. Uses private helpers of role B's module."""
    from sklearn.base import clone

    payload, info = m3_model(), registry.metrics("m3")
    frame = m3_salary._contract_frame(include_flagged=True)
    (lo, hi), (vlo, vhi) = (map(int, SEASONS["splits"]["m3"][p]) for p in ("train", "val"))
    if info["flags"] == "dropped":
        frame = frame[~frame["forced_split"].astype(bool) & ~frame["after_gap"].astype(bool)]
    fit = pd.concat([frame[frame["sign_season"].between(lo, hi)], frame[frame["sign_season"].between(vlo, vhi)]])
    step = payload["estimator"].steps[-1][0]
    out = []
    for s in seeds:
        est = clone(payload["estimator"]).set_params(**{f"{step}__random_state": s})
        est.fit(fit[payload["features"]], fit["share"].to_numpy(float))
        out.append(m3_importance(x, est))
    return out


def m3_value(row: pd.Series, group: str) -> float:
    """Representative value of an M3 group; 0.0 if unknown."""
    _, column, factor, _ = M3_GROUPS[group]
    return 0.0 if pd.isna(row[column]) else float(row[column] * factor)


# ---------------------------------------------------------------- interface

def top_drivers(player_id: int, season: int, model: str, n: int = 3) -> list[dict]:
    """Top-n feature groups by |phi|, largest first: [{"group": str, "value": float, "phi": float}].

    model in {"m2a", "m2b", "m3"}. group: readable name, value: the player's representative value (both in GROUPS).
    phi: BPM points for m2a, probability (0-1) before calibration for m2b, share of the cap before clipping for m3
    (groups and values in M3_GROUPS). data.PlayerNotFound if the player has no such season."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if model == "m3":
        data.row(player_id, season)  # PlayerNotFound
        x = m3_rows([player_id], season)
        phi = m3_by_group(m3_contributions(x)[0]).iloc[0]
        out = [{"group": M3_GROUPS[g][0], "value": m3_value(x.iloc[0], g), "phi": float(v)} for g, v in phi.items()]
    else:
        x = m2.serving_rows(pd.DataFrame({"player_id": [player_id], "season": [season]}))
        phi = by_group(contributions(m2._load(model)["model"], x)[0]).iloc[0]
        out = [{"group": GROUPS[g][0], "value": group_value(x.iloc[0], g), "phi": float(v)} for g, v in phi.items()]
    return sorted(out, key=lambda d: -abs(d["phi"]))[:n]
