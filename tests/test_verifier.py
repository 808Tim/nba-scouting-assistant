"""Verifier tests (T6.6): wrong numbers are caught, correct answers pass, money formats agree,
unknown player names are flagged, and cleaning drops only the bad sentences."""
import pytest

from src.nl import verifier
from src.nl.schema import Fact, Facts, Intent

KNOWN = frozenset({"Jalen Brunson", "Mikal Bridges", "Josh Hart", "LeBron James"})


@pytest.fixture
def facts() -> Facts:
    return Facts(
        intent=Intent.salary,
        understood=["task: salary", "player: Jalen Brunson"],
        players=["Jalen Brunson"],
        rows=[
            Fact(key="fair_usd", label="fair salary", value=12_400_000, unit="usd", display="$12.4M", player="Jalen Brunson"),
            Fact(key="actual_usd", label="actual salary", value=34_944_001, unit="usd", display="$34.9M", player="Jalen Brunson"),
            Fact(key="share", label="fair share of cap", value=0.0752, unit="share", display="7.5%", player="Jalen Brunson"),
            Fact(key="bpm", label="BPM", value=5.3, unit="bpm", display="5.3", player="Jalen Brunson"),
            Fact(key="season", label="season", value=2026, unit="season", display="2026-27"),
            Fact(key="p_starter", label="P(starter)", value=0.83, unit="prob", display="83%"),
        ],
    )


def test_correct_answer_passes(facts):
    text = ("Jalen Brunson's fair salary is $12.4M, versus an actual salary of $34.9M in 2026-27. "
            "That is 7.5% of the cap. His BPM is 5.3 and his chance to start is 83%.")
    r = verifier.check(text, facts, known_players=KNOWN)
    assert r.ok, r.problems


@pytest.mark.parametrize("money", ["$12.4M", "$12,400,000", "12.4 million", "$12.4 million", "12,400,000"])
def test_money_formats_match(facts, money):
    assert verifier.check(f"Fair salary: {money}.", facts).ok


def test_injected_wrong_number_detected(facts):
    r = verifier.check("Jalen Brunson's fair salary is $15.1M and his BPM is 5.3.", facts, known_players=KNOWN)
    assert not r.ok and r.unmatched == ["$15.1M"]


def test_tolerance_is_one_percent(facts):
    assert verifier.check("BPM 5.33.", facts).ok        # 0.6% off
    assert not verifier.check("BPM 5.4.", facts).ok     # 1.9% off


def test_unknown_player_flagged(facts):
    r = verifier.check("Jalen Brunson is worth more than Josh Hart.", facts, known_players=KNOWN)
    assert not r.ok and r.unknown_players == ["Josh Hart"]


def test_name_inside_allowed_name_not_flagged():
    """'Jaren Jackson' (the father) is a different player, but 'Jaren Jackson Jr.' contains his name."""
    f = Facts(intent=Intent.contract, understood=[], players=["Jaren Jackson Jr."])
    known = frozenset({"Jaren Jackson", "Jaren Jackson Jr."})
    assert verifier.check("Jaren Jackson Jr. signed a max contract.", f, known_players=known).ok
    r = verifier.check("Jaren Jackson Jr. is better than Jaren Jackson was.", f, known_players=known)
    assert r.unknown_players == ["Jaren Jackson"]


def test_archetype_name_is_not_a_number(facts):
    assert verifier.check("Jalen Brunson is not a 3-and-D wing; his BPM is 5.3.", facts, known_players=KNOWN).ok


def test_year_like_count_matches_its_fact(facts):
    f = facts.model_copy(update={"rows": [*facts.rows, Fact(key="min", label="minutes", value=1999, unit="num",
                                                            display="1999")]})
    assert verifier.check("He projects to 1999 minutes.", f, known_players=KNOWN).ok
    assert not verifier.check("He projects to 2001 minutes.", f, known_players=KNOWN).ok


def test_question_numbers_and_terms_allowed(facts):
    text = "1. Jalen Brunson takes many 3-point shots; he is among the top 5 guards under 25."
    assert verifier.check(text, facts, question="top 5 guards under 25", known_players=KNOWN).ok


def test_points_not_mistaken_for_term(facts):
    assert not verifier.check("He averaged 41.2 points and 12 3-pointers.", facts).ok
    assert verifier.check("He takes many 3-point shots and 2 point attempts.", facts).ok


def test_share_as_plain_or_percent(facts):
    assert verifier.check("He would earn 7.5 percent of the cap.", facts).ok
    assert verifier.check("A chance of 83% to start.", facts).ok


def test_wrong_season_detected(facts):
    assert not verifier.check("In 2019-20 he earned $12.4M.", facts).ok


def test_clean_drops_only_bad_sentences(facts):
    text = "His fair salary is $12.4M. He scored 41 points per game. His BPM is 5.3."
    cleaned, removed = verifier.clean(text, facts)
    assert removed == ["He scored 41 points per game."]
    assert "$12.4M" in cleaned and "5.3" in cleaned and verifier.check(cleaned, facts).ok


def test_extract_kinds():
    kinds = [(m.kind, m.value) for m in verifier.extract("$2.5M, 30%, 1.2, 2023-24, -1.5 and 3 million")]
    assert kinds == [("usd", 2.5e6), ("pct", 30.0), ("num", 1.2), ("season", 2023.0), ("num", -1.5), ("usd", 3e6)]
