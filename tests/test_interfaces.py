"""Contract tests for the shared interfaces (step 0).

They check signatures and return formats only, so they must pass for the stubs and for the
real models alike. A role may change an interface only together with this file and the briefs
in team/, after agreeing in the team chat.
"""
import math

import numpy as np
import pandas as pd
import pytest

from src import data
from src.config import LIVE_SEASON, PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(),
                                reason="run python -m src.build_dataset first")

SEASON = 2024


@pytest.fixture(scope="module")
def pid() -> int:
    """A regular starter with a salary and a market contract in SEASON."""
    ps = data.player_seasons()
    c = data.contracts()
    market = set(c.loc[c["type"].isin(["regular", "max"]), "player_id"])
    r = ps[(ps["season"] == SEASON) & ps["salary"].notna() & ps["player_id"].isin(market)]
    return int(r.sort_values("min", ascending=False).iloc[0]["player_id"])


def _num(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def test_m1(pid):
    from src.models import m1_similarity as m1
    a = m1.archetype(pid, SEASON)
    assert set(a) == {"archetype_id", "archetype"} and isinstance(a["archetype_id"], int)
    sims = m1.similar(pid, SEASON, k=5, filters={"season": SEASON})
    assert len(sims) == 5 and all(set(s) == {"player_id", "season", "sim"} for s in sims)
    assert all(s["player_id"] != pid and s["season"] == SEASON for s in sims)
    assert [s["sim"] for s in sims] == sorted((s["sim"] for s in sims), reverse=True)
    rows = data.bref_season().head(3)
    emb = m1.career_space(rows)
    assert isinstance(emb, np.ndarray) and emb.shape[0] == 3 and np.isfinite(emb).all()


def test_m2(pid):
    from src.models import m2_potential as m2
    p = m2.potential(pid, SEASON)
    assert set(p) == {"bpm_t2", "p_starter"} and _num(p["bpm_t2"]) and 0 <= p["p_starter"] <= 1
    f = m2.predict_frame(data.player_seasons().head(10))
    assert list(f.columns) == ["player_id", "season", "bpm_t2", "p_starter"] and len(f) == 10


def test_explain(pid):
    from src.tools import explain
    for model in ("m2a", "m2b", "m3"):
        d = explain.top_drivers(pid, SEASON, model, n=3)
        assert len(d) == 3 and all(set(x) == {"group", "value", "phi"} for x in d)
        assert [abs(x["phi"]) for x in d] == sorted((abs(x["phi"]) for x in d), reverse=True)


def test_m3(pid):
    from src.models import m3_salary as m3
    f = m3.fair_salary(pid, SEASON)
    assert set(f) == {"share", "usd", "actual", "gap"} and 0 < f["share"] < 0.6
    assert f["usd"] == pytest.approx(f["share"] * data.cap_now())
    assert f["gap"] == pytest.approx(f["actual"] - f["usd"])
    p = m3.predict_frame(data.player_seasons().head(10))
    assert list(p.columns) == ["player_id", "season", "share_hat"]
    assert isinstance(m3.feature_matrix([pid], SEASON), pd.DataFrame)


def test_m4(pid):
    from src.models import m4_value as m4
    t = m4.value_table(SEASON)
    assert list(t.columns) == ["player_id", "vi"] and t["vi"].notna().all()
    assert t["vi"].median() == pytest.approx(1.0)
    assert _num(m4.value_index(pid, SEASON))


def test_p2(pid):
    from src.tools import p2_contract as p2
    r = p2.check_contract(pid)
    assert {"contract_id", "sign_season", "type", "ratio", "verdict", "seasons", "fair_share"} <= set(r)
    assert r["verdict"] in {"justified", "fair", "overpaid", "not enough data"}
    assert all({"season", "salary", "ws", "bpm"} <= set(s) for s in r["seasons"])


def test_p1():
    from src.tools import p1_simulator as p1
    r = p1.simulate(profile={"draft_pick": 10, "age": 20})
    assert [y["year"] for y in r["years"]] == [1, 2, 3, 4, 5]
    assert all(y["bpm_p10"] <= y["bpm_p50"] <= y["bpm_p90"] for y in r["years"])
    assert r["verdict"] in {"TAKE", "DON'T TAKE"} and 0 <= r["share_below_repl_y3"] <= 1
    assert r["analogs"]
    draft_rows = p1._slot_history().set_index("bref_id")  # full draft list, never-played draftees included
    for analog in r["analogs"]:
        peer = draft_rows.loc[analog["bref_id"]]
        assert abs(float(peer["draft_pick"]) - 10) <= 5
        assert int(peer["draft_year"]) + 2 <= LIVE_SEASON - 1


def test_not_found():
    from src.models import m2_potential as m2
    with pytest.raises(data.PlayerNotFound):
        m2.potential(-1, SEASON)


def test_registry(tmp_path):
    from src.models import registry
    v1 = registry.save("demo", {"w": 1}, {"mae": 2.0}, "card", compare="mae", root=tmp_path)
    v2 = registry.save("demo", {"w": 2}, {"mae": 3.0}, "card", compare="mae", root=tmp_path)  # worse
    assert registry.latest_version("demo", tmp_path) == v1 != v2
    assert registry.load("demo", root=tmp_path) == {"w": 1}
    registry.save("demo", {"w": 3}, {"mae": 1.0}, "card", compare="mae", root=tmp_path)  # better
    assert registry.load("demo", root=tmp_path) == {"w": 3}


def test_splits():
    from src import splits
    df = pd.DataFrame({"season": range(2013, 2026)})
    m = splits.masks(df, "m2")
    assert not (m["train"] & m["val"]).any() and not (m["val"] & m["test"]).any()
    for tr, va in splits.expanding_cv(df, "m2"):
        s = df["season"].iloc[va].unique()
        assert len(s) == 1 and (df["season"].iloc[tr] + 2 <= s[0]).all()
