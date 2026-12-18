"""Time-based splits and expanding-window CV (T3.3). Owner: role A.

Ranges come from config/seasons.yaml (methodology Figure 3):
- task "m2": rows keyed by feature season t (column `season`); the target is t+2.
- task "m3": rows keyed by contract signing season (column `sign_season`).

Inside train, `expanding_cv` only trains on rows whose target is known when the validation
season s is predicted (end of season s):
- m2: target of feature season t is BPM in t+2, known at the end of t+2, so t + 2 <= s;
- m3: a contract's target is known at signing, so only contracts signed before s: sign_season + 1 <= s.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from src.config import SEASONS

KEY = {"m2": "season", "m3": "sign_season"}
KNOWN_LAG = {"m2": 2, "m3": 1}  # row with key k is trainable for validation season s if k + lag <= s


def _range(task: str, part: str) -> tuple[int, int]:
    lo, hi = SEASONS["splits"][task][part]
    return int(lo), int(hi)


def masks(df: pd.DataFrame, task: str) -> dict[str, pd.Series]:
    """Boolean masks train/val/test over df rows for task 'm2' or 'm3'."""
    col = df[KEY[task]]
    return {part: col.between(*_range(task, part)) for part in ("train", "val", "test")}


def expanding_cv(df: pd.DataFrame, task: str, min_train_seasons: int = 3) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Folds (train_idx, val_idx) of positional indices inside the train range.

    Fold for validation season s: train = rows with key + KNOWN_LAG <= s (target known by then),
    val = rows with key == s. Starts once at least `min_train_seasons` seasons are in train.
    """
    key = df[KEY[task]].to_numpy()
    lo, hi = _range(task, "train")
    lag = KNOWN_LAG[task]
    for s in range(lo, hi + 1):
        train = np.flatnonzero((key >= lo) & (key + lag <= s))
        if len(np.unique(key[train])) < min_train_seasons:
            continue
        val = np.flatnonzero(key == s)
        if len(val):
            yield train, val
