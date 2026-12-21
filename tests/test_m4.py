import numpy as np
import pandas as pd
import pytest

from src import data
from src.config import LIVE_SEASON
from src.models import m4_value


def _seasons():
    return pd.DataFrame([
        {'player_id': 1, 'season': 2025, 'min': 500.0, 'min_pct': 0.2, 'br_bpm': 1.0, 'age_feb1': 22.0},
        {'player_id': 2, 'season': 2025, 'min': 800.0, 'min_pct': 0.3, 'br_bpm': 2.0, 'age_feb1': 23.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'min': 600.0, 'min_pct': 0.2, 'br_bpm': 1.0, 'age_feb1': 22.0},
        {'player_id': 2, 'season': LIVE_SEASON, 'min': 300.0, 'min_pct': 0.3, 'br_bpm': 2.0, 'age_feb1': 23.0},
        {'player_id': 3, 'season': LIVE_SEASON, 'min': 10.0, 'min_pct': 0.01, 'br_bpm': -1.0, 'age_feb1': 24.0},
    ])


def test_value_table_is_finite_and_normalizes_each_season_median(monkeypatch):
    seasons = _seasons()
    monkeypatch.setattr(m4_value.data, 'player_seasons', lambda: seasons)
    monkeypatch.setattr(m4_value.m2_potential, 'predict_frame', lambda rows: pd.DataFrame({
        'bpm_t2': [2.0] * len(rows),
    }))
    monkeypatch.setattr(m4_value.m3_salary, 'predict_frame', lambda rows: pd.DataFrame({
        'share_hat': [0.1] * len(rows),
    }))

    table = m4_value.value_table(2025)

    assert len(table) == 2
    assert np.isfinite(table['vi']).all()
    assert table['vi'].median() == pytest.approx(1.0)


def test_live_m4_uses_last_completed_season_for_m3_and_keeps_low_minutes_finite(monkeypatch):
    seasons = _seasons()
    m3_input_seasons = []
    monkeypatch.setattr(m4_value.data, 'player_seasons', lambda: seasons)
    monkeypatch.setattr(m4_value.m2_potential, 'predict_frame', lambda rows: pd.DataFrame({
        'bpm_t2': [2.0, 4.0, 6.0],
    }))

    def predict_m3(rows):
        m3_input_seasons.extend(rows['season'].astype(int).tolist())
        return pd.DataFrame({'player_id': rows['player_id'], 'share_hat': [0.1, 0.2]})

    monkeypatch.setattr(m4_value.m3_salary, 'predict_frame', predict_m3)

    table = m4_value.value_table(LIVE_SEASON)

    assert set(m3_input_seasons) == {LIVE_SEASON - 1}
    assert len(table) == 3  # the 10-minute player is retained
    assert np.isfinite(table['vi']).all()
    assert table.loc[table.player_id.isin([1, 2]), 'vi'].median() == pytest.approx(1.0)


def test_live_table_without_250_minute_cohort_stays_finite_and_median_one(monkeypatch):
    seasons = _seasons()
    seasons.loc[seasons.season.eq(LIVE_SEASON), 'min'] = [10.0, 20.0, 30.0]
    monkeypatch.setattr(m4_value.data, 'player_seasons', lambda: seasons)
    monkeypatch.setattr(m4_value.m2_potential, 'predict_frame', lambda rows: pd.DataFrame({
        'bpm_t2': [2.0] * len(rows),
    }))
    monkeypatch.setattr(m4_value.m3_salary, 'predict_frame', lambda rows: pd.DataFrame({
        'player_id': rows['player_id'], 'share_hat': [0.1] * len(rows),
    }))

    table = m4_value.value_table(LIVE_SEASON)

    assert np.isfinite(table['vi']).all()
    assert table['vi'].median() == pytest.approx(1.0)
