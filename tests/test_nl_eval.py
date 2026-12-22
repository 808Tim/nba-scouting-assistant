"""NL evaluation set and scorer (T6.7). Offline: labels are checked against the schema and the data;
the keyword baseline is scored on the parse step only (no tools, no LLM)."""
import pytest

from src.config import LIVE_SEASON, PROCESSED
from src.nl import baseline
from src.nl.evaluate import load_questions, normalise, score
from src.nl.schema import Query

QUESTIONS = load_questions()


def test_fifty_questions_cover_every_intent():
    assert len(QUESTIONS) == 50
    assert len({q["id"] for q in QUESTIONS}) == 50
    intents = {q["expected"].get("intent") for q in QUESTIONS if not q["expected"].get("refuse")}
    assert intents == {"search", "similar", "potential", "salary", "simulate", "contract", "explain"}


@pytest.mark.parametrize("item", [q for q in QUESTIONS if not q["expected"].get("refuse")], ids=lambda q: str(q["id"]))
def test_labels_are_valid_queries(item):
    Query.model_validate(item["expected"])


@pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(), reason="run python -m src.build_dataset first")
def test_labelled_players_exist():
    from src import data
    names = set(data.players()["name"])
    missing = [q["expected"]["player"] for q in QUESTIONS if q["expected"].get("player") not in (None, *names)]
    assert not missing


def test_defaults_compare_equal():
    assert normalise({"intent": "search", "rank_by": "value", "season": LIVE_SEASON, "cheaper_than": False}) \
        == {"intent": "search"}
    assert normalise({"intent": "search", "salary_max_musd": 15.0}) == {"intent": "search", "salary_max_musd": 15}
    assert normalise({"intent": "search", "archetype": "3 and D Wings"}) == normalise({"intent": "search",
                                                                                       "archetype": "3-and-D wing"})


def test_score_counts_wrong_and_extra_slots():
    exp = {"intent": "search", "position": "G", "age_max": 24}
    s = score({"intent": "search", "position": "G", "age_max": 25, "limit": 5}, exp)
    assert not s["exact"] and s["intent_ok"]
    assert (s["slots_total"], s["slots_right"], s["wrong_slots"], s["extra_slots"]) == (2, 1, "age_max", "limit")
    assert score(None, exp)["slots_right"] == 0
    assert score({**exp, "rank_by": "value"}, exp)["exact"]


@pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(), reason="run python -m src.build_dataset first")
def test_keyword_baseline_parse_step():
    """The baseline is the floor the LLM parser must beat; it must at least get most intents right."""
    answerable = [q for q in QUESTIONS if not q["expected"].get("refuse")]
    scores = [score(baseline.parse_dict(q["question"]), q["expected"]) for q in answerable]
    assert sum(s["intent_ok"] for s in scores) / len(scores) >= 0.8
    assert not baseline.on_topic("What's the weather in Chicago tomorrow?")
