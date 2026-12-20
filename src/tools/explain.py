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
- m3: STILL A PLACEHOLDER (z-score times a fixed weight, as in step 0) until role B registers a tree model.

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
from src import features as F
from src.models import m2_potential as m2
from src.models import m3_salary

log = logging.getLogger(__name__)

IS_STUB = False  # m2a and m2b are real; the m3 branch follows m3_salary.IS_STUB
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


# ---------------------------------------------------------------- m3 placeholder

_M3_GROUPS = {"scoring": "p100_pts", "efficiency": "adv_ts_pct", "playmaking": "p100_ast", "rebounding": "p100_reb",
              "defense": "br_dbpm", "shot profile": "sz_ab3_freq", "age": "age_feb1", "minutes": "mpg",
              "availability": "games_missed"}  # group -> player_seasons column
_M3_WEIGHT = 0.012  # share of cap per standard deviation
_M3_SIGN = {"age": -1.0, "availability": -1.0}


@lru_cache(maxsize=None)
def _m3_stats() -> tuple[pd.Series, pd.Series]:
    ps = data.player_seasons()
    x = ps.loc[ps["train_eligible"], [c for c in _M3_GROUPS.values() if c in ps.columns]].astype(float)
    return x.mean(), x.std(ddof=0)


def _m3_placeholder(player_id: int, season: int) -> list[dict]:
    if not m3_salary.IS_STUB:
        log.warning("m3 is a real model now, but its drivers are still the placeholder: connect it in explain.py")
    r = data.row(player_id, season)
    mean, std = _m3_stats()
    out = []
    for group, col in _M3_GROUPS.items():
        if col not in mean.index or pd.isna(r.get(col)):
            continue
        z = (float(r[col]) - mean[col]) / (std[col] or 1.0)
        out.append({"group": group, "value": float(r[col]), "phi": float(z * _M3_WEIGHT * _M3_SIGN.get(group, 1.0))})
    return out


# ---------------------------------------------------------------- interface

def top_drivers(player_id: int, season: int, model: str, n: int = 3) -> list[dict]:
    """Top-n feature groups by |phi|, largest first: [{"group": str, "value": float, "phi": float}].

    model in {"m2a", "m2b", "m3"}. group: readable name, value: the player's representative value (both in GROUPS).
    phi: BPM points for m2a, probability (0-1) before calibration for m2b, share of cap for m3 (placeholder).
    data.PlayerNotFound if the player has no such season."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if model == "m3":
        out = _m3_placeholder(player_id, season)
    else:
        x = m2.serving_rows(pd.DataFrame({"player_id": [player_id], "season": [season]}))
        phi = by_group(contributions(m2._load(model)["model"], x)[0]).iloc[0]
        out = [{"group": GROUPS[g][0], "value": group_value(x.iloc[0], g), "phi": float(v)} for g, v in phi.items()]
    return sorted(out, key=lambda d: -abs(d["phi"]))[:n]
