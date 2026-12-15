import pytest

from src import config as c


def test_season_str():
    assert c.season_str(2023) == "2023-24"
    assert c.season_str(1999) == "1999-00"
    assert c.season_str(2009) == "2009-10"


def test_season_int_roundtrip():
    for y in range(1999, 2030):
        assert c.season_int(c.season_str(y)) == y


def test_season_int_rejects_bad():
    with pytest.raises(ValueError):
        c.season_int("2023-25")


def test_yaml_loaded():
    assert c.LIVE_SEASON == 2026
    assert c.SEASONS["splits"]["m2"]["train"] == [2013, 2018]
