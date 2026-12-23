"""Question -> structured query (T6.3, Algorithm 2 steps 1-2).

1. The LLM fills `schema.Query` (JSON); pydantic validates it.
2. On failure: one retry with the error text; then a `Clarification` for the user.
3. The player name is resolved to a `player_id` by fuzzy match on players.parquet; an unknown
   or ambiguous name also becomes a clarification ("did you mean ...?").

Follow-up questions ("and who of them is cheaper?") get the previous query as context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import ValidationError
from rapidfuzz import fuzz, process

from src.api import store
from src.config import LIVE_SEASON
from src.models.m1_similarity import PROTOTYPES
from src.nl import baseline
from src.nl.llm import LLMClient, LLMError
from src.nl.schema import Clarification, Query

MIN_NAME_SCORE = 85
ARCHETYPES = list(PROTOTYPES)  # M1 archetype names; search filters on them

SYSTEM = f"""You convert questions about NBA players into one JSON object (a query). You never answer the question.
Current season: {LIVE_SEASON}-{(LIVE_SEASON + 1) % 100:02d} (season = start year {LIVE_SEASON}).
Intents:
- search: find/rank players by filters (position, age, salary, archetype). "best", "undervalued", "cheap young guards".
- similar: players with a similar playing style to one player ("like X", "replacement for X", "cheaper version of X").
- potential: how good a player will be in two seasons, will he become a starter.
- salary: what a player should be paid NOW (this season), is he overpaid/underpaid.
- simulate: a player's next five seasons (career forecast: will he still play, his stats, his salary), or what to
  expect from a draft pick ("is the 20th pick worth it", "should we take a 19-year-old at 3"); needs player or draft_pick.
  Any question about a player's seasons beyond the next two ("next 5 years", "in 3 seasons", "rest of his career",
  "long term", "how will he age") is simulate, also when it asks about his salary or a single stat.
- contract: did a player justify his contract (past/current deal).
- explain: why the model predicts something for a player (model: potential or salary).
Rules: position is G, F or C (guard, forward, center; "big" = C, "wing" = F). Salaries in millions of USD
("$15M" -> 15); salary bounds are the amounts as written ("more than $30M" -> salary_min_musd 30,
"between $5M and $20M" -> 5 and 20). "under 25" (age) -> age_max 24; "over 30" -> age_min 31.
archetype is one of: {", ".join(ARCHETYPES)} (copy the name exactly; "stretch bigs" -> "Stretch big"). rank_by for search: value (default),
potential, bpm, salary (cheapest first), fair_gap (most underpaid first), defense (best defenders first:
"defensive player", "stopper", "rim protector", "lockdown defender"), offense (best attackers first:
"offensive player", "scorer", "shooter", "playmaker"). Copy player names as written.
Unknown or unmentioned fields are null. Output JSON only.
Examples:
Q: Who are the most undervalued guards under 25 earning less than $15M?
{{"intent":"search","position":"G","age_max":24,"salary_max_musd":15,"rank_by":"fair_gap"}}
Q: Find me 5 players similar to Jalen Brunson but cheaper
{{"intent":"similar","player":"Jalen Brunson","k":5,"cheaper_than":true}}
Q: Will Amen Thompson become a starter?
{{"intent":"potential","player":"Amen Thompson"}}
Q: Should we take a 19-year-old with the 3rd pick?
{{"intent":"simulate","draft_pick":3,"rookie_age":19}}
Q: What will Jalen Williams be paid over the next 5 years?
{{"intent":"simulate","player":"Jalen Williams"}}
Q: Was Tobias Harris worth his 2019 contract?
{{"intent":"contract","player":"Tobias Harris","contract_season":2019}}
Q: Why is Wembanyama's fair salary so high?
{{"intent":"explain","player":"Wembanyama","model":"salary"}}"""


@dataclass
class Parsed:
    query: Query
    player_id: int | None = None
    player_name: str | None = None
    attempts: int = 1
    source: str = "llm"  # llm | keywords (all LLMs unavailable)


def _clean(d: dict) -> dict:
    """Drop nulls, empty strings and the string "null" that small models sometimes emit."""
    return {k: v for k, v in d.items() if v not in (None, "", "null", "None", "N/A")}


def _prompt(question: str, context: Query | None) -> str:
    if context is None:
        return question
    prev = json.dumps(context.model_dump(mode="json", exclude_none=True))
    return (f"Previous query (for follow-up questions; reuse its filters/player if the new question refers to them):\n"
            f"{prev}\nNew question: {question}")


def resolve_player(name: str) -> tuple[int, str] | Clarification:
    """Fuzzy-match a name to (player_id, canonical name); prefer recent players on ties."""
    hits = store.find_players(name, limit=5)
    good = [h for h in hits if h["score"] >= MIN_NAME_SCORE]
    if not good:
        options = ", ".join(h["name"] for h in hits[:3])
        return Clarification(message=f"I couldn't find a player called '{name}'. Did you mean: {options}?")
    best = max(good, key=lambda h: (round(h["score"]), h["last_season"] or 0))
    return best["player_id"], best["name"]


def parse(question: str, client: LLMClient, context: Query | None = None) -> Parsed | Clarification:
    prompt = _prompt(question, context)
    error = None
    source = "llm"
    for attempt in (1, 2):
        try:
            text = prompt if error is None else (
                f"{prompt}\n\nYour previous JSON was invalid: {error}\nReturn a corrected JSON object.")
            q = Query.model_validate(_clean(client.parse(text, Query, SYSTEM)))
            break
        except LLMError as e:
            error = str(e).splitlines()[0]
            if error.startswith("all models failed"):
                q = _keyword_fallback(question)  # provider down: the keyword parser keeps the service usable
                if q is None:
                    break
                source = "keywords"
                break
        except (ValidationError, ValueError) as e:
            error = _short(e)
    else:
        q = None
    if q is None:
        return Clarification(
            message=("I couldn't understand the question. Try naming a player (e.g. 'Is Jalen Brunson overpaid?') "
                     "or filters (e.g. 'best guards under 25 earning less than $15M')."),
            error=error)

    if q.archetype:
        q = q.model_copy(update={"archetype": canonical_archetype(q.archetype)})
    if q.player is None:
        return Parsed(q, attempts=attempt, source=source)
    res = resolve_player(q.player)
    if isinstance(res, Clarification):
        return res
    pid, name = res
    return Parsed(q.model_copy(update={"player": name}), pid, name, attempt, source)


def canonical_archetype(name: str) -> str:
    """Map what the model wrote ("3-and-D", "playmaking", "stretch bigs", "strech big") to an M1 archetype name."""
    low = name.lower().strip()
    hits = [a for a in ARCHETYPES if low in a.lower() or a.lower() in low]
    if hits:  # several ("big", "scorer"): keep the word, the search filter matches all of them
        return hits[0] if len(hits) == 1 else name
    best = process.extractOne(low, [a.lower() for a in ARCHETYPES], scorer=fuzz.ratio)  # typos only
    return ARCHETYPES[best[2]] if best and best[1] >= 80 else name


def _keyword_fallback(question: str) -> Query | None:
    try:
        return Query.model_validate(baseline.parse_dict(question))
    except (ValidationError, ValueError):
        return None


def _short(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'query'}: {x['msg']}" for x in e.errors())
    return str(e)

