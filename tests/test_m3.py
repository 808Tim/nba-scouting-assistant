from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import m3_salary


def test_contract_features_are_only_the_two_seasons_before_signing(monkeypatch):
    contracts = pd.DataFrame([{
        'player_id': 11, 'contract_id': '11_2020', 'sign_season': 2020, 'type': 'regular',
        'share': 0.2, 'forced_split': False, 'after_gap': False,
        'rookie_scale': True, 'minimum': False,
    }])
    seasons = pd.DataFrame([
        {'player_id': 11, 'season': 2018, 'gp': 10, 'pts': 120},
        {'player_id': 11, 'season': 2019, 'gp': 10, 'pts': 180},
        {'player_id': 11, 'season': 2020, 'gp': 10, 'pts': 300},
    ])
    monkeypatch.setattr(m3_salary.data, 'contracts', lambda: contracts)
    monkeypatch.setattr(m3_salary.data, 'player_seasons', lambda: seasons)

    frame = m3_salary._contract_frame()

    assert frame.loc[0, 't1_ppg'] == 18.0  # signing year - 1
    assert frame.loc[0, 't2_ppg'] == 12.0  # signing year - 2
    assert frame.loc[0, 'delta_ppg'] == 6.0
    assert not {'rookie_scale', 'minimum'} & set(m3_salary.FEATURES)


def test_fair_salary_uses_ppg_fallback_without_m3_artifact(monkeypatch):
    training = pd.DataFrame({'sign_season': [2019, 2020], 't1_ppg': [10.0, 20.0], 'share': [0.1, 0.2]})
    monkeypatch.setattr(m3_salary.registry, 'load', lambda _: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(m3_salary, '_contract_frame', lambda: training)
    monkeypatch.setattr(m3_salary, '_model_frame', lambda df: pd.DataFrame({'t1_ppg': [15.0]}, index=df.index))
    monkeypatch.setattr(m3_salary.data, 'row', lambda player_id, season: pd.Series({
        'player_id': player_id, 'season': season, 'salary_pct_cap': 0.12,
    }))
    monkeypatch.setattr(m3_salary.data, 'cap_now', lambda: 100.0)
    m3_salary._loaded.cache_clear()
    try:
        result = m3_salary.fair_salary(11, 2025)
    finally:
        m3_salary._loaded.cache_clear()

    assert 0.001 <= result['share'] <= 0.55
    assert result['usd'] == result['share'] * 100.0
    assert result['actual'] == 12.0
    assert np.isfinite(result['gap'])
