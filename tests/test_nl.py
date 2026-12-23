"""NL layer tests (T6.3-T6.5): keyword baseline, parser retry/clarification, writer verification loop,
and the full offline path per intent. No network: mock clients only."""
import pytest

from src.config import PROCESSED
from src.nl import baseline, parser, writer
from src.nl.ask import Assistant, offline_client
from src.nl.llm import LLMError, MockClient
from src.nl.schema import Clarification, Fact, Facts, Intent, Query

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists(),
                                reason="run python -m src.build_dataset first")


# ---------------------------------------------------------------- baseline

@pytest.mark.parametrize("question, expected", [
    ("Who are the most undervalued guards under 25 earning less than $15M?",
     {"intent": "search", "position": "G", "age_max": 24, "salary_max_musd": 15.0, "rank_by": "fair_gap"}),
    ("Find 5 players similar to Jalen Brunson but cheaper",
     {"intent": "similar", "player": "Jalen Brunson", "k": 5, "cheaper_than": True}),
    ("Will Amen Thompson become a starter?", {"intent": "potential", "player": "Amen Thompson"}),
    ("Is Jokic overpaid?", {"intent": "salary", "player": "Nikola Jokić"}),
    ("Should we take a 19-year-old with the 3rd pick?", {"intent": "simulate", "draft_pick": 3, "rookie_age": 19.0}),
    ("Was Tobias Harris worth his contract?", {"intent": "contract", "player": "Tobias Harris"}),
    ("Why is Wembanyama's salary prediction so high?",
     {"intent": "explain", "player": "Victor Wembanyama", "model": "salary"}),
])
def test_baseline_parses(question, expected):
    assert baseline.parse_dict(question) == expected
    Query.model_validate(expected)


# ---------------------------------------------------------------- parser

def test_parser_retries_once_with_error():
    replies = iter([{"intent": "salary"}, {"intent": "salary", "player": "Jalen Brunson"}])
    client = MockClient(parse_fn=lambda t: next(replies))
    p = parser.parse("Is Brunson overpaid?", client)
    assert isinstance(p, parser.Parsed) and p.attempts == 2 and p.player_name == "Jalen Brunson"
    assert "needs: player" in client.calls[1][1]  # the error text went back to the model


def test_parser_gives_clarification_after_two_failures():
    p = parser.parse("???", MockClient(parse_fn=lambda t: {"intent": "nonsense"}))
    assert isinstance(p, Clarification) and p.error


def test_parser_unknown_player_asks_back():
    p = parser.parse("Is Zzyzx Qwerty overpaid?", MockClient(parse_fn=lambda t: {"intent": "salary", "player": "Zzyzx Qwerty"}))
    assert isinstance(p, Clarification) and "couldn't find" in p.message


def test_parser_uses_keywords_when_all_models_fail():
    def down(_):
        raise LLMError("all models failed: a: 503")
    p = parser.parse("Is Jokic overpaid?", MockClient(parse_fn=down))
    assert isinstance(p, parser.Parsed) and p.source == "keywords" and p.player_name == "Nikola Jokić"


def test_parser_drops_null_strings():
    p = parser.parse("best guards", MockClient(parse_fn=lambda t: {"intent": "search", "position": "G", "player": "null"}))
    assert isinstance(p, parser.Parsed) and p.query.player is None


def test_parser_sends_context_for_follow_ups():
    client = MockClient(parse_fn=lambda t: {"intent": "search", "position": "G"})
    parser.parse("and only cheaper ones?", client, context=Query(intent=Intent.search, position="G", age_max=24))
    assert "Previous query" in client.calls[0][1] and '"age_max": 24' in client.calls[0][1]


# ---------------------------------------------------------------- writer

@pytest.fixture
def facts() -> Facts:
    return Facts(intent=Intent.salary, understood=["task: salary", "player: Jalen Brunson"], players=["Jalen Brunson"],
                 rows=[Fact(key="Jalen Brunson.fair_usd", label="fair salary", value=12_400_000, unit="usd",
                            display="$12.4M", player="Jalen Brunson")])


def test_writer_retries_until_verified(facts):
    replies = iter(["Jalen Brunson should earn $15.0M.", "Jalen Brunson should earn $12.4M."])
    client = MockClient(write_fn=lambda p: next(replies))
    a = writer.write("Is Brunson overpaid?", facts, client)
    assert a.verified and a.attempts == 2 and a.text.startswith("Understood: task: salary")
    assert "$15.0M" in client.calls[1][1]  # feedback names the wrong number


def test_writer_cleans_after_three_failures(facts):
    client = MockClient(write_fn=lambda p: "Jalen Brunson should earn $12.4M. He averaged 41.2 points.")
    a = writer.write("q", facts, client)
    assert not a.verified and a.attempts == 3 and a.warning
    assert "$12.4M" in a.text and "41.2" not in a.text and a.removed == ["He averaged 41.2 points."]


def test_writer_falls_back_to_template(facts):
    def boom(_):
        raise LLMError("quota exceeded")
    a = writer.write("q", facts, MockClient(write_fn=boom))
    assert a.source == "template" and "unavailable" in a.warning


# ---------------------------------------------------------------- end to end (offline)

@pytest.mark.parametrize("question, intent", [
    ("best young guards under 25", "search"),
    ("players similar to Jalen Brunson", "similar"),
    ("Will Amen Thompson become a starter?", "potential"),
    ("Is Jokic overpaid?", "salary"),
    ("Should we take a 19-year-old with the 3rd pick?", "simulate"),
    ("Was Tobias Harris worth his contract?", "contract"),
    ("Why is Wembanyama's potential so high?", "explain"),
])
def test_offline_answer_per_intent(question, intent):
    r = Assistant(offline_client()).ask(question)
    assert r["type"] == "answer" and r["intent"] == intent and r["verified"]
    assert r["answer"].startswith("Understood:") and r["facts"]


@pytest.mark.parametrize("written, name", [
    ("3-and-D", "3-and-D wing"), ("playmaking", "Playmaking guard"), ("stretch bigs", "Stretch big"),
    ("strech big", "Stretch big"), ("big", "big"),  # several bigs: kept, the search filter matches all
])
def test_archetype_canonical(written, name):
    assert parser.canonical_archetype(written) == name


def test_contract_of_a_given_season():
    """'his 2020 extension': the contract is picked by signing season (ids are strings like '1627732_2020')."""
    a = Assistant(MockClient(parse_fn=lambda t: {"intent": "contract", "player": "Ben Simmons", "contract_season": 2020}))
    r = a.ask("Did Ben Simmons live up to his 2020 extension?")
    assert r["type"] == "answer", r.get("message")
    assert any(f["label"] == "contract signed" and f["value"] == 2020 for f in r["facts"])


def test_simulate_player_is_a_career_forecast():
    r = Assistant(offline_client()).ask("Career scenarios for Rudy Gobert")
    assert r["type"] == "answer" and r["intent"] == "simulate" and r["verified"]
    labels = {f["label"] for f in r["facts"]}
    assert "year 1 chance to still play in the NBA" in labels
    assert "year 1 blocks per game, typical" in labels  # a defensive big: defensive stats, not points
    assert "year 1 points per game, typical" not in labels
    assert "year 1 fair salary for the forecast play, typical (at today's cap)" in labels


@pytest.mark.parametrize("q", ["What is Jalen Williams's fair salary in the next 5 years?",
                               "How much will Jalen Williams earn over the coming seasons?",
                               "Jalen Williams salary in 3 years", "Jalen Williams long-term outlook"])
def test_baseline_future_questions_are_simulate(q):
    assert baseline.parse_dict(q)["intent"] == "simulate"


def test_baseline_two_years_stays_potential():
    assert baseline.parse_dict("Jalen Williams in the next two years")["intent"] == "potential"
    assert baseline.parse_dict("Is Jalen Williams overpaid?")["intent"] == "salary"


def test_future_salary_answers_per_year():
    r = Assistant(offline_client()).ask("What is Shai Gilgeous-Alexander's fair salary in the next 5 years?")
    assert r["type"] == "answer" and r["intent"] == "simulate" and r["verified"], r.get("message")
    labels = {f["label"] for f in r["facts"]}
    assert all(f"year {y} fair salary for the forecast play, typical (at today's cap)" in labels for y in range(1, 6))
    assert "fair salary" in r["answer"]


def test_parser_prompt_sends_future_salary_to_simulate():
    assert "also when it asks about his salary" in parser.SYSTEM  # the LLM read "next 5 years" as salary (now)


def test_forecast_follows_specialty():
    r = Assistant(offline_client()).ask("Career forecast for Nikola Jokic")  # two-way: both sides each year
    labels = {f["label"] for f in r["facts"]}
    assert r["verified"] and "year 1 points per game, typical" in labels and "year 1 defensive BPM, typical" in labels


def test_forecast_years_without_stats():
    # Bogdanovic, 34: in years 4-5 too few comparable players kept a regular role, so no stats there
    r = Assistant(offline_client()).ask("Career forecast for Bogdan Bogdanovic")
    assert r["type"] == "answer" and r["verified"], r.get("message")
    assert "too few comparable players" in r["answer"]


def test_simulate_past_age_40():
    r = Assistant(offline_client()).ask("Simulate LeBron James's next five years")
    assert r["type"] == "answer" and r["verified"] and "age 40" in r["answer"]
    assert not any(f["label"].startswith("year 1") for f in r["facts"])


def test_simulate_pick_has_no_verdict():
    r = Assistant(offline_client()).ask("What should we expect from the 20th pick?")
    assert r["type"] == "answer" and r["verified"] and "verdict" not in {f["label"] for f in r["facts"]}
    labels = {f["label"] for f in r["facts"]}
    assert "chance to be a starter in year 3" in labels
    assert "year 5 salary, typical (at today's cap)" in labels and "year 1 chance to play in the NBA" in labels


def test_baseline_defense():
    assert baseline.parse_dict("I need a defensive player under 25")["rank_by"] == "defense"
    assert baseline.parse_dict("best rim protector")["rank_by"] == "defense"
    assert baseline.parse_dict("best scorers under 25")["rank_by"] == "offense"
    assert baseline.parse_dict("top offensive players")["rank_by"] == "offense"


def test_defensive_search_answer():
    r = Assistant(offline_client()).ask("I need a defensive player under 25")
    assert r["type"] == "answer" and r["verified"]
    labels = {f["label"] for f in r["facts"]}
    assert any("defensive BPM" in l for l in labels) and any("blocks" in l for l in labels)
    assert not any("points per game" in l for l in labels)


def test_offensive_search_answer():
    r = Assistant(offline_client()).ask("Who are the best scorers under 25?")
    assert r["type"] == "answer" and r["verified"]
    labels = {f["label"] for f in r["facts"]}
    assert any("offensive BPM" in l for l in labels) and any("points per game" in l for l in labels)
    assert not any("blocks" in l for l in labels)


def test_session_context_kept():
    a = Assistant(offline_client())
    a.ask("best guards under 25", session_id="s")
    assert a._context("s").position == "G"
    assert a._context("other") is None


def test_baseline_finds_name_before_punctuation():
    from src.nl import baseline
    assert baseline.find_player("What is the potential of Victor Wembanyama?") == "Victor Wembanyama"
    assert baseline.find_player("Is Wembanyama, the rookie, good?") == "Victor Wembanyama"


def test_baseline_possessive_and_group_questions():
    from src.nl import baseline
    assert baseline.find_player("Is Jaren Jackson Jr.'s contract justified?") == "Jaren Jackson Jr."
    q = baseline.parse_dict("Which forwards under 23 have the highest potential?")
    assert q["intent"] == "search" and q["rank_by"] == "potential" and q["position"] == "F"
    q = baseline.parse_dict("Most underpaid guards this season")
    assert q["intent"] == "search" and q["rank_by"] == "fair_gap"
    assert baseline.parse_dict("What is Chet Holmgren's potential?")["intent"] == "potential"


@pytest.mark.parametrize("question", ["write a quick sort algorithm", "what is the capital of France?", "hello"])
def test_off_topic_is_declined(question):
    r = Assistant(offline_client()).ask(question)
    assert r["type"] == "clarification" and "NBA players" in r["message"]


@pytest.mark.parametrize("question", ["Is Jokic overpaid?", "who is the best value right now", "under 25 and less than $10M"])
def test_on_topic_passes(question):
    assert baseline.on_topic(question)


def test_off_topic_declined_inside_a_session():
    a = Assistant(offline_client())
    a.ask("Should we draft the #18 pick at age 20?", session_id="s")
    r = a.ask("write a quick sorting algorithm", session_id="s")
    assert r["type"] == "clarification" and "NBA players" in r["message"]


@pytest.mark.parametrize("question", ["and what about his salary?", "only the younger ones", "what if he goes later"])
def test_follow_up_detected(question):
    assert baseline.follow_up(question)

