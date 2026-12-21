import pandas as pd
import pytest

from src.config import LIVE_SEASON
from src.tools import p2_contract


def _fixture(monkeypatch, rates, seasons):
    contracts = pd.DataFrame([{
        'player_id': 1, 'contract_id': '1_2024', 'sign_season': 2024,
        'years': 3, 'type': 'regular',
    }])
    monkeypatch.setattr(p2_contract.data, 'contracts', lambda: contracts)
    monkeypatch.setattr(p2_contract.data, 'player_seasons', lambda: seasons)
    monkeypatch.setattr(p2_contract, '_dollars_per_ws', lambda: pd.Series(rates))
    monkeypatch.setattr(p2_contract.m3_salary, 'fair_salary', lambda *args: {'share': 0.1})


def test_ratio_formula_on_hand_made_example(monkeypatch):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 2.0, 'br_bpm': 1.0},
        {'player_id': 1, 'season': 2025, 'salary': 200.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 99.0, 'br_bpm': 5.0},
    ])
    _fixture(monkeypatch, {2024: 10.0, 2025: 20.0, LIVE_SEASON: 1000.0}, seasons)

    result = p2_contract.check_contract(1, '1_2024')

    # (2 WS * $10/WS + 1 WS * $20/WS) / ($100 + $200) = 0.2.
    assert result['ratio'] == pytest.approx(40.0 / 300.0)
    assert result['verdict'] == 'overpaid'


@pytest.mark.parametrize(('rate', 'verdict'), [
    (79.0, 'overpaid'), (80.0, 'fair'), (120.0, 'fair'), (121.0, 'justified'),
])
def test_p2_thresholds_at_08_and_12(monkeypatch, rate, verdict):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
    ])
    _fixture(monkeypatch, {2024: rate}, seasons)

    result = p2_contract.check_contract(1, '1_2024')

    assert result['verdict'] == verdict
    assert result['ratio'] == pytest.approx(rate / 100.0)


def test_live_season_is_listed_but_excluded_from_contract_ratio(monkeypatch):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': 2025, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 100.0, 'br_bpm': 10.0},
    ])
    _fixture(monkeypatch, {2024: 100.0, 2025: 100.0, LIVE_SEASON: 10000.0}, seasons)

    result = p2_contract.check_contract(1, '1_2024')

    assert result['ratio'] == pytest.approx(1.0)
    assert result['verdict'] == 'fair'
    assert any(season['season'] == LIVE_SEASON for season in result['seasons'])
