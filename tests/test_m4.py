import numpy as np
import pandas as pd
import pytest

from src import data
from src.config import LIVE_SEASON
from src.models import m4_value


def _seasons():
    return pd.DataFrame([
        {'player_id': 1, 'season': 2025, 'min': 500.0, 'gp': 82, 'min_pct': 0.2, 'br_bpm': 1.0, 'age_feb1': 22.0},
        {'player_id': 2, 'season': 2025, 'min': 800.0, 'gp': 82, 'min_pct': 0.3, 'br_bpm': 2.0, 'age_feb1': 23.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'min': 600.0, 'gp': 25, 'min_pct': 0.2, 'br_bpm': 1.0, 'age_feb1': 22.0},
        {'player_id': 2, 'season': LIVE_SEASON, 'min': 300.0, 'gp': 27, 'min_pct': 0.3, 'br_bpm': 2.0, 'age_feb1': 23.0},
        {'player_id': 3, 'season': LIVE_SEASON, 'min': 10.0, 'gp': 10, 'min_pct': 0.01, 'br_bpm': -1.0, 'age_feb1': 24.0},
    ])


def test_value_table_is_finite_and_normalizes_each_season_median(monkeypatch):
    """The league median = 1.0 holds for eligible players (at or above the floor)."""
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
    """The league median = 1.0 holds for eligible players (at or above the floor)."""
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
    floor = m4_value._minutes_floor(LIVE_SEASON, seasons)
    eligible_ids = seasons.loc[seasons.season.eq(LIVE_SEASON) & seasons['min'].ge(floor), 'player_id']
    assert floor == 100.0
    assert table.loc[table.player_id.isin(eligible_ids), 'vi'].median() == pytest.approx(1.0)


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


def test_minutes_floor_is_prorated_for_live_season_with_100_minimum():
    seasons = pd.DataFrame([
        {'season': LIVE_SEASON, 'gp': 27},
        {'season': LIVE_SEASON, 'gp': 50},
        {'season': 2025, 'gp': 82},
    ])

    assert m4_value._minutes_floor(LIVE_SEASON, seasons.iloc[:1]) == 100.0
    assert m4_value._minutes_floor(LIVE_SEASON, seasons.iloc[1:2]) == pytest.approx(250 * 50 / 82)
    assert m4_value._minutes_floor(2025, seasons) == 250.0
