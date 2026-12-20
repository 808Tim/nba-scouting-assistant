"""M1 behaviour beyond the interface contract (tests/test_interfaces.py)."""
import json

import numpy as np
import pytest

from src import data
from src.config import PROCESSED
from src.models import m1_similarity as m1
from src.models import registry

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(),
                                reason="run python -m src.build_dataset first")

JOKIC, GOBERT, CURRY = 203999, 203497, 201939


def test_every_row_has_an_archetype():
    ps = data.player_seasons()
    meta = m1._style_table()[0]
    assert len(meta) == len(ps) and (meta["player_id"].to_numpy() == ps["player_id"].to_numpy()).all()
    short = ps[(ps["min"] < 250) & (ps["season"] == ps["season"].max())].iloc[0]
    assert m1.archetype(int(short["player_id"]), int(short["season"]))["archetype"] in m1.archetype_names().values()
    assert len(set(m1.archetype_names().values())) == m1._model()["k"]


def test_known_styles():
    assert m1.archetype(GOBERT, 2018)["archetype"] == "Rim-running big"
    assert m1.archetype(CURRY, 2018)["archetype"] == "Primary scoring creator"


def test_unknown_player_or_season():
    for args in [(-1, 2018), (JOKIC, 2013)]:
        with pytest.raises(data.PlayerNotFound):
            m1.archetype(*args)
        with pytest.raises(data.PlayerNotFound):
            m1.similar(*args)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_filters_before_ranking(metric):
    """The filtered top k equals the full ranking with the filter applied to it, not a cut of the top k."""
    f = {"season": 2024, "max_salary_share": 0.1, "age_max": 27, "position": "C"}
    got = m1.similar(JOKIC, 2024, k=7, filters=f, metric=metric)
    ps = data.player_seasons().set_index(["player_id", "season"])
    ok = ps[(ps["salary_pct_cap"] <= 0.1) & (ps["age_feb1"] <= 27) & ps["position"].fillna("").str.contains("C")]
    ranking = m1.similar(JOKIC, 2024, k=10**6, metric=metric)
    want = [r for r in ranking if r["season"] == 2024 and (r["player_id"], 2024) in ok.index][:7]
    assert len(got) == 7 and [(r["player_id"], r["season"]) for r in got] == [(r["player_id"], r["season"]) for r in want]
    assert [r["sim"] for r in got] == pytest.approx([r["sim"] for r in want])
    assert all(r["player_id"] != JOKIC for r in ranking)
    assert len(ranking) == (ps.index.get_level_values(0) != JOKIC).sum()


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        m1.similar(JOKIC, 2024, metric="manhattan")
    with pytest.raises(ValueError):
        m1.similar(JOKIC, 2024, filters={"postion": "C"})


def test_career_space_all_seasons_and_both_column_styles():
    b = data.bref_season()
    z = m1.career_space(b)
    assert b["season"].min() == 2000 and z.shape[0] == len(b) and np.isfinite(z).all()
    ps = data.player_seasons()
    row = ps[(ps["player_id"] == JOKIC) & (ps["season"] == 2021)]
    same = b[(b["bref_id"] == row["bref_id"].iloc[0]) & (b["season"] == 2021)]
    np.testing.assert_allclose(m1.career_space(row), m1.career_space(same), atol=1e-6)


def test_archetypes_json_and_beats_positions():
    m1._model()
    f = registry.ARTIFACTS / m1.NAME / registry.latest_version(m1.NAME) / "archetypes.json"
    assert {int(i): v["name"] for i, v in json.loads(f.read_text(encoding="utf-8")).items()} == m1.archetype_names()
    m = registry.metrics(m1.NAME)
    for part in ("train", "val"):
        assert m[part]["silhouette_m1"] > m[part]["silhouette_positions"]
        assert m[part]["neighbours"]["m1"] > m[part]["neighbours"]["positions"]
