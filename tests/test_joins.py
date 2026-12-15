import pandas as pd
import pytest

from src.config import INTERIM
from src.id_matching import normalize

MAP = INTERIM / "bref_to_player_id.parquet"


@pytest.mark.parametrize("a,b", [
    ("J.R. Smith", "JR Smith"), ("A.J. Green", "AJ Green"), ("Nikola Jokić", "Nikola Jokic"),
    ("Kelly Oubre Jr.", "Kelly Oubre"), ("Enes Kanter", "Enes Freedom"),
])
def test_normalize_equal(a, b):
    assert normalize(a) == normalize(b)


@pytest.mark.skipif(not MAP.exists(), reason="run python -m src.id_matching first")
def test_mapping_one_to_one():
    m = pd.read_parquet(MAP)
    assert not m["bref_id"].duplicated().any()
    assert not m["player_id"].duplicated().any()
