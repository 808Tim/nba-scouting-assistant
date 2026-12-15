"""Project paths, season config and season-key helpers."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

with open(CONFIG_DIR / "seasons.yaml", encoding="utf-8") as f:
    SEASONS: dict = yaml.safe_load(f)

LIVE_SEASON: int = SEASONS["live_season"]
MIN_MINUTES_TRAIN: int = SEASONS["min_minutes_train"]


def season_str(year: int) -> str:
    """2023 -> '2023-24'."""
    return f"{year}-{(year + 1) % 100:02d}"


def season_int(season: str) -> int:
    """'2023-24' -> 2023."""
    start, end = season.split("-")
    year = int(start)
    if len(end) != 2 or (year + 1) % 100 != int(end):
        raise ValueError(f"not a season string: {season!r}")
    return year


def season_range(start: int, end: int) -> list[int]:
    """Inclusive range of season keys."""
    return list(range(start, end + 1))
