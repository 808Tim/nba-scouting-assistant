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


@pytest.mark.parametrize("sort, key", [("defense", "dbpm"), ("offense", "obpm")])
def test_search_defense_offense_sort(sort, key):
    ps = client.get("/search", params={"sort": sort, "limit": 10}).json()["players"]
    assert len(ps) == 10 and all(p["mpg"] >= 15 for p in ps)
    v = [p[key] for p in ps]
    assert v == sorted(v, reverse=True)
    assert all(p["specialty"] in ("offense", "defense", "two-way", None) for p in ps)


def test_specialty():
    from src.api.store import specialty
    assert specialty(5.9, 2.4) == "two-way"     # Jokic: both sides strong and close
    assert specialty(12.4, 1.4) == "offense"    # Curry: decent defence, but the attack is far ahead
    assert specialty(7.7, 7.8) == "two-way"     # Conley: DBPM spreads less, so +7.8 is far rarer, still two-way
    assert specialty(-1.9, 2.1) == "defense"    # Gobert
    assert specialty(-3.0, -1.0) is None        # nothing stands out
    assert specialty(None, 1.0) is None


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


def test_simulate_names_never_played_peers():
    """Late picks include draftees who never played (ids 'nba_<person id>'): they still get a name."""
    r = client.get("/simulate", params={"draft_pick": 50}).json()
    never = [a for a in r["analogs"] if str(a["bref_id"]).startswith("nba_")]
    assert never and all(a["name"] for a in never)


def test_forecast(pid):
    r = client.get(f"/forecast/{pid}").json()
    assert r["name"] and r["role"] in ("offensive", "defensive")
    assert [y["year"] for y in r["years"]] == [1, 2, 3, 4, 5]
    assert all(0 <= y["p_in_league"] <= 1 and y["bpm"][0] <= y["bpm"][1] <= y["bpm"][2] for y in r["years"])
    assert all(y["age"] <= 40 for y in r["years"])
    # salary per season from the forecast play, not held flat
    usd = [y["salary_usd"] for y in r["years"]]
    assert all(u[0] <= u[1] <= u[2] for u in usd) and "salary_flat" not in r["flags"]
    assert len({round(u[1]) for u in usd}) > 1 or "salary_from_production" in r["flags"]


def test_forecast_stops_at_age_40():
    p = data.players()
    lebron = int(p.loc[p["name"] == "LeBron James", "player_id"].iloc[0])  # 42 in 2026-27
    r = client.get(f"/forecast/{lebron}").json()
    assert r["years"] == [] and "age_cap" in r["flags"]


def test_pick():
    r = client.get("/pick/20").json()
    assert all(0 <= r[k] <= r["p_in_league_y3"] <= 1 for k in ("p_rotation", "p_starter")) and r["n_peers"] > 30
    assert client.get("/pick/0").status_code == 422 and client.get("/pick/61").status_code == 422
    ys = r["years"]
    assert [y["year"] for y in ys] == [1, 2, 3, 4, 5]
    assert abs(ys[2]["p_in_league"] - r["p_in_league_y3"]) < 1e-9  # year 3 matches role A's numbers
    assert all(y["bpm"][0] <= y["bpm"][1] <= y["bpm"][2] and y["salary_usd"][1] > 0 for y in ys)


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


@pytest.fixture
def fake_db(tmp_path, monkeypatch, pid):
    """A one-player predictions.sqlite with made-up numbers: the fast paths must serve exactly these."""
    import json
    import sqlite3

    from src import pipeline
    from src.api import store

    path = tmp_path / "predictions.sqlite"
    con = sqlite3.connect(path)
    con.executescript(pipeline.SCHEMA)
    other = int(data.player_seasons().query("season == @LIVE_SEASON and player_id != @pid").iloc[0]["player_id"])
    hits = [{"player_id": other, "season": LIVE_SEASON, "sim": 0.97}]
    drivers = [{"group": "Scoring", "value": 1.0, "phi": 0.5}]
    con.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (pid, LIVE_SEASON, 3, "Test archetype", json.dumps({"all": hits, "cheaper": []}),
                 4.25, 0.75, 0.2, 0.2 * data.cap_now(), 1_000_000.0, 7.5,
                 json.dumps({"m2a": drivers, "m2b": drivers}), json.dumps(drivers), json.dumps({"m1": "v1"})))
    con.executemany("INSERT INTO meta VALUES (?,?)", [("season", str(LIVE_SEASON)), ("built_at", "now"),
                                                     ("players", "1"), ("model_versions", '{"m1": "v1"}')])
    con.commit()
    con.close()
    monkeypatch.setattr(pipeline, "DB_PATH", path)
    store._db.cache_clear()
    yield store
    store._db.cache_clear()


def test_fast_paths_read_predictions_db(fake_db, pid):
    assert client.get("/health").json()["predictions"]["players"] == 1
    pot = client.get(f"/potential/{pid}").json()
    assert pot["bpm_t2"] == 4.25 and pot["p_starter"] == 0.75 and pot["drivers"][0]["group"] == "Scoring"
    sal = client.get(f"/salary/{pid}").json()
    assert sal["share"] == 0.2 and sal["gap"] == 1_000_000.0 and sal["drivers"][0]["phi"] == 0.5
    sim = client.get(f"/similar/{pid}", params={"k": 1}).json()
    assert sim["archetype"]["archetype"] == "Test archetype" and sim["similar"][0]["sim"] == 0.97
    found = [p for p in client.get("/search", params={"limit": 600}).json()["players"] if p["player_id"] == pid]
    assert found and found[0]["vi"] == 7.5 and found[0]["archetype"] == "Test archetype"
