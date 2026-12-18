"""TreeSHAP top drivers for M2 and M3 (T4.4). Owner: role A.

STUB (step 0): signature and return format are fixed (see team/A_players.md). The body is a
placeholder: "phi" = the player's z-score in a representative feature of each group, times a
fixed weight per model, so the drivers look plausible and are reproducible.
Replace with shap.TreeExplainer on the registered M2/M3 tree models; keep the signature.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src import data

IS_STUB = True
MODELS = ("m2a", "m2b", "m3")

# group -> representative player_seasons column
GROUPS = {
    "scoring": "p100_pts",
    "efficiency": "adv_ts_pct",
    "playmaking": "p100_ast",
    "rebounding": "p100_reb",
    "defense": "br_dbpm",
    "shot profile": "sz_ab3_freq",
    "age": "age_feb1",
    "minutes": "mpg",
    "availability": "games_missed",
}
_WEIGHT = {"m2a": 0.8, "m2b": 0.06, "m3": 0.012}  # BPM points, probability, share of cap
_SIGN = {"age": -1.0, "availability": -1.0}


@lru_cache(maxsize=None)
def _stats() -> tuple[pd.Series, pd.Series]:
    ps = data.player_seasons()
    cols = [c for c in GROUPS.values() if c in ps.columns]
    x = ps.loc[ps["train_eligible"], cols].astype(float)
    return x.mean(), x.std(ddof=0)


def top_drivers(player_id: int, season: int, model: str, n: int = 3) -> list[dict]:
    """Top-n feature groups by |phi|: [{"group": str, "value": float, "phi": float}].

    model in {"m2a", "m2b", "m3"}; "value" is the player's raw value of the group's main feature,
    "phi" is in the model's output units (BPM points, probability, share of cap).
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    r = data.row(player_id, season)
    mean, std = _stats()
    out = []
    for group, col in GROUPS.items():
        if col not in mean.index or pd.isna(r.get(col)):
            continue
        z = (float(r[col]) - mean[col]) / (std[col] or 1.0)
        out.append({"group": group, "value": float(r[col]),
                    "phi": float(z * _WEIGHT[model] * _SIGN.get(group, 1.0))})
    out.sort(key=lambda d: -abs(d["phi"]))
    return out[:n]
