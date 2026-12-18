"""M3: fair first-year salary as share of cap (T4.2). Owner: role B.

STUB (step 0): signatures and return formats are fixed (see team/B_money.md). The body is the
M3 baseline idea (salary share ~ points per game, least squares on player-seasons with a salary),
so roles A and C can work now. Replace with the real model trained on new contracts with
features from sign_season-1 and -2; keep the signatures. The final model must be a tree model
(role A computes SHAP on it) and `feature_matrix` must return exactly its input columns.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data

IS_STUB = True
FEATURES = ["ppg"]
SHARE_CLIP = (0.01, 0.35)


def _features(df: pd.DataFrame) -> pd.DataFrame:
    gp = df["gp"].astype(float).replace(0, np.nan)
    return pd.DataFrame({"ppg": (df["pts"].astype(float) / gp).fillna(0.0)}, index=df.index)


@lru_cache(maxsize=None)
def _coef() -> np.ndarray:
    ps = data.player_seasons()
    fit = ps[ps["train_eligible"] & ps["salary_pct_cap"].notna()]
    x = _features(fit)["ppg"].to_numpy()
    return np.polyfit(x, fit["salary_pct_cap"].to_numpy(), 1)


def train() -> str:
    """Fit, save via registry, return the version. STUB: nothing to save."""
    return "stub"


def feature_matrix(player_ids: list[int], season: int) -> pd.DataFrame:
    """Model inputs for these players' season `season` (index = player_id). For SHAP (role A)."""
    ps = data.player_seasons()
    rows = ps[(ps["season"] == season) & ps["player_id"].isin(player_ids)]
    return _features(rows).set_axis(rows["player_id"].to_numpy())


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Batch prediction for player_seasons-like rows -> player_id, season, share_hat."""
    share = np.polyval(_coef(), _features(df)["ppg"].to_numpy()).clip(*SHARE_CLIP)
    return pd.DataFrame({"player_id": df["player_id"].to_numpy(), "season": df["season"].to_numpy(),
                         "share_hat": share})


def fair_salary(player_id: int, season: int) -> dict:
    """Fair salary from the player's season `season`, quoted at today's cap.

    {"share": fair share of cap, "usd": share * cap_now,
     "actual": actual salary as share-of-cap * cap_now (None if unknown), "gap": actual - usd (None if unknown)}
    """
    r = data.row(player_id, season)
    share = float(predict_frame(r.to_frame().T)["share_hat"].iloc[0])
    usd = share * data.cap_now()
    actual = None if pd.isna(r["salary_pct_cap"]) else float(r["salary_pct_cap"]) * data.cap_now()
    return {"share": share, "usd": usd, "actual": actual, "gap": None if actual is None else actual - usd}
