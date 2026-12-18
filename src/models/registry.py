"""Save and load versioned model artifacts in artifacts/.

Layout: artifacts/<name>/<version>/{model.joblib, metrics.json, card.md}, plus
artifacts/<name>/LATEST (text file with the served version).

A new version is always written, but LATEST moves to it only if it beats the current
LATEST on `compare` (methodology: a model replaces the previous one only if it is better
on validation). Without `compare`, LATEST always moves.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from src.config import ARTIFACTS


def _dir(name: str, root: Path | None) -> Path:
    return (root or ARTIFACTS) / name


def latest_version(name: str, root: Path | None = None) -> str | None:
    f = _dir(name, root) / "LATEST"
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def metrics(name: str, version: str = "latest", root: Path | None = None) -> dict:
    v = latest_version(name, root) if version == "latest" else version
    if v is None:
        raise FileNotFoundError(f"no artifact for {name!r}")
    return json.loads((_dir(name, root) / v / "metrics.json").read_text(encoding="utf-8"))


def save(name: str, obj: Any, metrics_: dict, card: str, *, compare: str | None = None,
         lower_is_better: bool = True, root: Path | None = None) -> str:
    """Write a new version; move LATEST if it is better on metrics_[compare]. Returns the version."""
    base = _dir(name, root)
    version = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = base / version
    out.mkdir(parents=True)
    joblib.dump(obj, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics_, indent=2, default=float), encoding="utf-8")
    (out / "card.md").write_text(card, encoding="utf-8")

    current = latest_version(name, root)
    promote = current is None or compare is None
    if not promote:
        old = metrics(name, current, root).get(compare)
        new = metrics_[compare]
        promote = old is None or (new < old if lower_is_better else new > old)
    if promote:
        (base / "LATEST").write_text(version, encoding="utf-8")
    return version


def load(name: str, version: str = "latest", root: Path | None = None) -> Any:
    v = latest_version(name, root) if version == "latest" else version
    if v is None:
        raise FileNotFoundError(f"no artifact for {name!r}: run its train() first")
    return joblib.load(_dir(name, root) / v / "model.joblib")
