import numpy as np
import pandas as pd
import pytest

from src.config import LIVE_SEASON
from src.tools import p2_contract


def _fixture(monkeypatch, rates, seasons):
    contracts = pd.DataFrame([{
        'player_id': 1, 'contract_id': '1_2024', 'sign_season': 2024,
        'years': 3, 'type': 'regular', 'share': 0.25,
    }])
    monkeypatch.setattr(p2_contract.data, 'contracts', lambda: contracts)
    monkeypatch.setattr(p2_contract.data, 'player_seasons', lambda: seasons)
    monkeypatch.setattr(p2_contract, '_dollars_per_ws', lambda: pd.Series(rates))
    monkeypatch.setattr(p2_contract, '_tier_adjusted_ratio', lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(p2_contract.m3_salary, 'fair_salary', lambda *args: {'share': 0.1})


def test_spec_ratio_formula_on_hand_made_example(monkeypatch):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 2.0, 'br_bpm': 1.0},
        {'player_id': 1, 'season': 2025, 'salary': 200.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 99.0, 'br_bpm': 5.0},
    ])
    _fixture(monkeypatch, {2024: 10.0, 2025: 20.0, LIVE_SEASON: 1000.0}, seasons)

    result = p2_contract.check_contract(1, '1_2024')

    # (2 WS * $10/WS + 1 WS * $20/WS) / ($100 + $200) = 40/300.
    assert result['ratio'] == pytest.approx(40.0 / 300.0)
    assert result['verdict'] == 'overpaid'
    assert result['verdict'] == p2_contract._verdict_for_ratio(result['ratio'])


@pytest.mark.parametrize(('rate', 'verdict'), [
    (79.0, 'overpaid'), (80.0, 'fair'), (120.0, 'fair'), (121.0, 'justified'),
])
def test_spec_verdict_keeps_08_and_12_thresholds(monkeypatch, rate, verdict):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
    ])
    _fixture(monkeypatch, {2024: rate}, seasons)
    monkeypatch.setattr(p2_contract, '_tier_adjusted_ratio', lambda *args, **kwargs: rate / 100.0)

    result = p2_contract.check_contract(1, '1_2024')

    assert result['verdict'] == verdict
    assert result['ratio'] == pytest.approx(rate / 100.0)
    assert result['verdict'] == p2_contract._verdict_for_ratio(result['ratio'])


def test_live_season_is_listed_but_excluded_from_spec_ratio(monkeypatch):
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': 2025, 'salary': 100.0, 'br_ws': 1.0, 'br_bpm': 0.0},
        {'player_id': 1, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 100.0, 'br_bpm': 10.0},
    ])
    _fixture(monkeypatch, {2024: 100.0, 2025: 100.0, LIVE_SEASON: 10000.0}, seasons)

    result = p2_contract.check_contract(1, '1_2024')

    assert result['ratio'] == pytest.approx(1.0)
    assert result['verdict'] == 'fair'
    assert result['verdict'] == p2_contract._verdict_for_ratio(result['ratio'])
    assert any(season['season'] == LIVE_SEASON for season in result['seasons'])


def test_tier_edges_use_only_2014_2020_contracts():
    train = pd.DataFrame({
        'sign_season': list(range(2014, 2021)),
        'type': ['regular'] * 7,
        'share': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    })
    later = pd.DataFrame({
        'sign_season': [2021, 2025], 'type': ['max', 'max'], 'share': [0.95, 100.0],
    })

    edges = p2_contract._salary_tier_edges(pd.concat([train, later], ignore_index=True))

    assert edges == pytest.approx(tuple(np.quantile(train.share, [0.2, 0.4, 0.6, 0.8])))


def test_tier_ratio_uses_same_tier_and_never_live_season(monkeypatch):
    contracts = pd.DataFrame([{
        'player_id': 1, 'contract_id': '1_2024', 'sign_season': 2024,
        'years': 3, 'type': 'regular', 'share': 0.25,
    }])
    seasons = pd.DataFrame([
        {'player_id': 1, 'season': 2024, 'salary': 100.0, 'br_ws': 2.0, 'salary_pct_cap': 0.25},
        {'player_id': 2, 'season': 2024, 'salary': 300.0, 'br_ws': 3.0, 'salary_pct_cap': 0.25},
        {'player_id': 3, 'season': 2024, 'salary': 5000.0, 'br_ws': 1.0, 'salary_pct_cap': 0.05},
        {'player_id': 1, 'season': 2025, 'salary': 100.0, 'br_ws': 1.0, 'salary_pct_cap': 0.25},
        {'player_id': 2, 'season': 2025, 'salary': 100.0, 'br_ws': 1.0, 'salary_pct_cap': 0.25},
        {'player_id': 1, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 500.0, 'salary_pct_cap': 0.25},
        {'player_id': 2, 'season': LIVE_SEASON, 'salary': 100.0, 'br_ws': 500.0, 'salary_pct_cap': 0.25},
    ])
    monkeypatch.setattr(p2_contract.data, 'contracts', lambda: contracts)
    monkeypatch.setattr(p2_contract.data, 'player_seasons', lambda: seasons)
    edges = (0.1, 0.2, 0.3, 0.4)

    rates = p2_contract._tier_dollars_per_ws(edges)
    ratio = p2_contract._tier_adjusted_ratio(1, '1_2024', edges, rates)

    assert rates[(2024, 2)] == pytest.approx(80.0)  # high salary/WS lower tier excluded
    assert rates[(2025, 2)] == pytest.approx(100.0)
    assert all(season < LIVE_SEASON for season, _ in rates)
    assert ratio == pytest.approx((2 * 80.0 + 100.0) / 200.0)


def test_forward_contract_label_uses_next_market_deal_share_not_salary_tier():
    contracts = pd.DataFrame([
        {'player_id': 1, 'name': 'Example Player', 'contract_id': '1_2021',
         'sign_season': 2021, 'years': 2, 'type': 'regular', 'share': 0.10},
        {'player_id': 1, 'name': 'Example Player', 'contract_id': '1_2023',
         'sign_season': 2023, 'years': 1, 'type': 'max', 'share': 0.12},
        {'player_id': 2, 'name': 'Second Player', 'contract_id': '2_2021',
         'sign_season': 2021, 'years': 1, 'type': 'regular', 'share': 0.20},
        {'player_id': 2, 'name': 'Second Player', 'contract_id': '2_2022',
         'sign_season': 2022, 'years': 1, 'type': 'regular', 'share': 0.15},
        {'player_id': 3, 'name': 'No Next Deal', 'contract_id': '3_2021',
         'sign_season': 2021, 'years': 2, 'type': 'regular', 'share': 0.10},
    ])

    labels = p2_contract._forward_contract_labels(contracts)
    first = labels.set_index('contract_id').loc['1_2021']
    second = labels.set_index('contract_id').loc['2_2021']

    assert first['next_contract_id'] == '1_2023'
    assert first['next_share'] == pytest.approx(0.12)
    assert first['forward_verdict'] == 'justified'  # exactly 1.2x
    assert second['forward_verdict'] == 'overpaid'  # below 0.8x
    assert set(labels.contract_id) == {'1_2021', '2_2021'}
