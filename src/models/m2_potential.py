"""M2: BPM in t+2 and P(starter in t+2) for players aged <= 25 (T4.3). Owner: role A.

STUB (step 0): signatures and return formats are fixed (see team/A_players.md); bodies are
placeholders on real data:
- bpm_t2 = current BPM (the "same as this season" baseline), missing -> -2.0;
- p_starter = share of games started this season, clipped to [0.02, 0.98].
Replace with the real M2a/M2b models; keep the signatures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data

IS_STUB = True


def train() -> str:
    """Fit M2a and M2b, save via registry, return the version. STUB: nothing to fit."""
    return "stub"


def predict_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Batch prediction for player_seasons-like rows -> player_id, season, bpm_t2, p_starter."""
    bpm = df["br_bpm"].astype(float).fillna(data.REPLACEMENT_BPM)
    gs_share = (df["br_gs"].astype(float) / df["gp"].astype(float).replace(0, np.nan)).fillna(0.0)
    return pd.DataFrame({
        "player_id": df["player_id"].to_numpy(),
        "season": df["season"].to_numpy(),
        "bpm_t2": bpm.to_numpy(),
        "p_starter": gs_share.clip(0.02, 0.98).to_numpy(),
    })


def potential(player_id: int, season: int) -> dict:
    """{"bpm_t2": float, "p_starter": float} for the player's season `season`."""
    r = data.row(player_id, season).to_frame().T
    out = predict_frame(r).iloc[0]
    return {"bpm_t2": float(out["bpm_t2"]), "p_starter": float(out["p_starter"])}
