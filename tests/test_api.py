"""API tests (T7.5): one TestClient call per endpoint, on the step 0 stubs (no LLM, no network)."""
import pytest
from fastapi.testclient import TestClient

from src import data
from src.api.main import app
from src.config import LIVE_SEASON, PROCESSED

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(),
                                reason="run python -m src.build_dataset first")

client = TestClient(app)


@pytest.fixture(scope="module")
def pid() -> int:
    """A live-season starter with a salary and a market contract."""
    ps = data.player_seasons()
    c = data.contracts()
    market = set(c.loc[c["type"].isin(["regular", "max"]), "player_id"])
    r = ps[(ps["season"] == LIVE_SEASON) & ps["salary"].notna() & ps["player_id"].isin(market)]
    return int(r.sort_values("min", ascending=False).iloc[0]["player_id"])


def test_health():
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["live_season"] == "2026-27" and "m2" in r["models"]


def test_find_players():
    r = client.get("/players", params={"q": "jokic"}).json()
    assert r[0]["name"] == "Nikola Jokić"


def test_player(pid):
    r = client.get(f"/players/{pid}").json()
    assert r["current"]["season"] == LIVE_SEASON and len(r["career"]) >= 1


def test_search_filters_and_sort():
    r = client.get("/search", params={"position": "G", "age_max": 25, "sort": "value", "limit": 5}).json()
    assert r["count"] == 5
    assert all("G" in p["position"] and p["age"] <= 25 for p in r["players"])
    vis = [p["vi"] for p in r["players"]]
    assert vis == sorted(vis, reverse=True)


def test_similar(pid):
    r = client.get(f"/similar/{pid}", params={"k": 3}).json()
    assert len(r["similar"]) == 3 and "archetype" in r["archetype"]


def test_potential(pid):
    r = client.get(f"/potential/{pid}").json()
    assert {"bpm_t2", "p_starter", "drivers"} <= set(r) and len(r["drivers"]) == 3


def test_salary(pid):
    r = client.get(f"/salary/{pid}").json()
    assert r["usd"] == pytest.approx(r["share"] * r["cap_now"])


def test_simulate_profile():
    r = client.get("/simulate", params={"draft_pick": 5, "age": 19.5}).json()
    assert len(r["years"]) == 5 and r["verdict"] in ("TAKE", "DON'T TAKE") and r["analogs"][0]["name"]


def test_contract(pid):
    r = client.get(f"/contract/{pid}").json()
    assert r["verdict"] in ("justified", "fair", "overpaid", "not enough data") and r["contracts"]


def test_unknown_player_is_404():
    assert client.get("/potential/1").status_code == 404


@pytest.fixture
def offline(monkeypatch):
    """/ask with the offline keyword parser + template writer (no LLM key, no network)."""
    from src.api import main
    from src.nl.ask import Assistant, offline_client
    monkeypatch.setattr(main, "_assistant", Assistant(offline_client()))
    monkeypatch.setattr(main, "_ask_calls", main.defaultdict(main.deque))
    return main


def test_ask_answer(offline):
    r = client.post("/ask", json={"question": "Is Jokic overpaid?", "session_id": "t"}).json()
    assert r["type"] == "answer" and r["intent"] == "salary" and r["verified"] and r["facts"]


def test_ask_clarification(offline):
    r = client.post("/ask", json={"question": "Is Zzyzx Qwerty overpaid?"}).json()
    assert r["type"] in ("answer", "clarification")


def test_ask_rate_limit(offline, monkeypatch):
    monkeypatch.setattr(offline, "ASK_PER_MINUTE", 2)
    codes = [client.post("/ask", json={"question": "best guards"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_search_returns_the_whole_season_for_the_players_table():
    r = client.get("/search", params={"limit": 600})
    assert r.status_code == 200
    assert r.json()["count"] > 50
    assert client.get("/search", params={"limit": 601}).status_code == 422
