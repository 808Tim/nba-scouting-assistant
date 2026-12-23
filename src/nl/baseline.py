"""Keyword parser: the NL baseline (T6.7) and the offline parser of the mock client.

Rules only, no LLM. Returns a dict for `schema.Query` (the same shape the LLM must produce),
so it can be swapped in anywhere the LLM parse is used.
"""
from __future__ import annotations

import re
from functools import lru_cache

from unidecode import unidecode

from src import data
from src.config import LIVE_SEASON

_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10}
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20}

INTENT_RULES = [  # first match wins, order matters
    ("explain", r"\bwhy\b|\bexplain|\breason|\bdrivers?\b|what (?:drives|makes)"),
    ("simulate", r"\bdraft|\bprospect|\brookie|\bsimulat|\bpick\b|\bshould (?:we|i) (?:take|pick|draft)"
                 r"|\bcareer\b|\bforecast|\bscenarios?\b|\blong[- ]term\b|\bhow will he age"
                 r"|(?:next|coming|following) (?:(?:three|four|five|six|seven|eight|nine|ten|few|several|[3-9]|10) )?(?:years|seasons)"
                 r"|in (?:three|four|five|[3-9]|10) (?:years|seasons)|(?:years|seasons) (?:3|three) to"),
    ("contract", r"\bcontract|\bjustif|\bdeal\b|\bworth (?:the|his) (?:money|deal)|\bextension"),
    ("similar", r"\bsimilar|\blike\b|\bcomparable|\bcomps?\b|\breplacement for|\balternatives? to"),
    ("salary", r"\bfair (?:salary|pay|price)|\bworth\b|\boverpaid|\bunderpaid|\bdeserve|\bhow much should|\bsalary of\b|\bpaid\b"),
    ("potential", r"\bpotential|\bfuture|\bwill (?:he|they)|\bbecome|\bdevelop|\bnext (?:two|2) (?:years|seasons)|\bstarter|\bceiling|\bgrow"),
]


def _norm(s: str) -> str:
    s = unidecode(s).lower().replace(".", "").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()  # "?", ",", "-" split words


@lru_cache(maxsize=None)
def _names() -> tuple[dict[str, str], dict[str, str]]:
    """normalized full name -> name, and unique last name -> name (recent players only)."""
    p = data.players()
    full = {_norm(n): n for n in p["name"]}
    recent = p[p["last_season"] >= LIVE_SEASON - 3]
    last: dict[str, list[str]] = {}
    for n in recent["name"]:
        last.setdefault(_norm(n).split()[-1], []).append(n)
    unique_last = {k: v[0] for k, v in last.items() if len(v) == 1 and len(k) > 3}
    return full, unique_last


def find_player(question: str) -> str | None:
    """Longest full player name in the question, else a unique recent last name."""
    q = f" {_norm(re.sub(r"['’]s\b", '', question))} "  # "Jr.'s" -> "Jr", not "Jrs"
    full, last = _names()
    hits = [n for k, n in full.items() if f" {k} " in q]
    if hits:
        return max(hits, key=len)
    for k, n in last.items():
        if f" {k} " in q or f" {k}s " in q:
            return n
    return None


def _num(s: str) -> float:
    return float(_WORDNUM.get(s, s) if s in _WORDNUM else s.replace(",", ""))


def parse_dict(question: str) -> dict:
    q = question.lower()
    intent = next((name for name, rx in INTENT_RULES if re.search(rx, q)), "search")
    out: dict = {"intent": intent}

    player = find_player(question)
    if player and intent != "search":
        out["player"] = player
    elif player and intent == "search":
        out["intent"] = intent = "potential"  # "tell me about X" with no other cue
        out["player"] = player
    elif not player and intent in ("potential", "salary") and re.search(
            r"\bguards?\b|\bforwards?\b|\bcent(?:er|re)s?\b|\bplayers\b|\bwho\b|\bwhich\b|\bmost\b|\bbest\b", q):
        # "which forwards have the highest potential", "most underpaid guards": a ranked list, not one player
        out["intent"] = intent = "search"

    if re.search(r"\bguards?\b|\bpoint guards?\b|\bshooting guards?\b|\bpg\b|\bsg\b", q):
        out["position"] = "G"
    elif re.search(r"\bcent(?:er|re)s?\b|\bbigs?\b|\bbig men\b", q):
        out["position"] = "C"
    elif re.search(r"\bforwards?\b|\bwings?\b", q):
        out["position"] = "F"

    if m := re.search(r"(?:under|younger than|below|less than) (\d{2})(?: years)?(?! ?(?:m|million|k)\b)", q):
        if not re.search(rf"(?:under|younger than|below|less than) {m.group(1)} ?(?:m\b|million|\$)", q):
            out["age_max"] = int(m.group(1)) - 1
    if m := re.search(r"(\d{2}) (?:or|and) (?:younger|under)", q):
        out["age_max"] = int(m.group(1))
    if m := re.search(r"(?:over|older than|above) (\d{2})(?! ?(?:m|million|k)\b)", q):
        if not re.search(rf"(?:over|older than|above) {m.group(1)} ?(?:m\b|million|\$)", q):
            out["age_min"] = int(m.group(1)) + 1

    money = r"\$? ?(\d+(?:\.\d+)?) ?(?:m\b|mm\b|million|mil\b)"
    if m := re.search(rf"(?:under|less than|below|cheaper than|at most|up to|max(?:imum)?) {money}", q):
        out["salary_max_musd"] = float(m.group(1))
    if m := re.search(rf"(?:over|more than|above|at least) {money}", q):
        out["salary_min_musd"] = float(m.group(1))

    if m := re.search(r"\btop (\d+|" + "|".join(_WORDNUM) + r")\b", q):
        n = int(_num(m.group(1)))
        out["k" if intent == "similar" else "limit"] = min(n, 20 if intent == "similar" else 25)
    elif m := re.search(r"\b(\d+|" + "|".join(_WORDNUM) + r") (?:players|guards|forwards|centers|names|similar|options)", q):
        n = int(_num(m.group(1)))
        out["k" if intent == "similar" else "limit"] = min(n, 20 if intent == "similar" else 25)

    if intent == "search":
        if re.search(r"defen[cs]|defender|stopper|rim protect|lockdown|perimeter d\b|\bdbpm\b", q):
            out["rank_by"] = "defense"
        elif re.search(r"offen[cs]|scorer|scoring|bucket|shooter|playmak|\bobpm\b", q):
            out["rank_by"] = "offense"
        elif re.search(r"undervalued|underpaid|bargain|best value for|cheap.*good", q):
            out["rank_by"] = "fair_gap"
        elif re.search(r"potential|upside|prospects?|young talent|future", q):
            out["rank_by"] = "potential"
        elif re.search(r"cheapest|lowest paid", q):
            out["rank_by"] = "salary"
        elif re.search(r"\bbpm\b|best players|most impact", q):
            out["rank_by"] = "bpm"
    if intent == "similar" and re.search(r"cheaper|less expensive|for less|lower salary|budget", q):
        out["cheaper_than"] = True

    if intent == "simulate":
        if m := re.search(r"(?:pick|#|no\.?|number) ?(\d{1,2})\b|(\d{1,2})(?:st|nd|rd|th) (?:overall )?pick", q):
            out["draft_pick"] = int(m.group(1) or m.group(2))
        elif m := re.search(r"\b(" + "|".join(_ORDINALS) + r") (?:overall )?pick", q):
            out["draft_pick"] = _ORDINALS[m.group(1)]
        if m := re.search(r"(\d{2}(?:\.\d)?)[- ]year[- ]old|\bage (\d{2}(?:\.\d)?)|aged (\d{2}(?:\.\d)?)", q):
            out["rookie_age"] = float(next(g for g in m.groups() if g))
        if "player" not in out and "draft_pick" not in out:
            out["draft_pick"] = 10  # a generic lottery prospect

    if intent == "explain":
        out["model"] = "salary" if re.search(r"salary|paid|worth|contract|money", q) else "potential"

    if m := re.search(r"\b(20\d{2})[-/](\d{2})\b", q):
        key = "contract_season" if intent == "contract" else "season"
        out[key] = int(m.group(1))
    return out


# Words that only make sense in a question about basketball players, teams, pay or the draft.
_DOMAIN = re.compile(
    r"\b(?:nba|basketball|players?|guards?|forwards?|cent(?:er|re)s?|wings?|bigs?|rookies?|prospects?|draft\w*|picks?"
    r"|teams?|rosters?|season|stats?|bpm|points?|rebounds?|assists?|minutes|ppg|rpg|apg|per game|starters?|bench"
    r"|salar\w*|paid|pay|contracts?|cap|money|cheap\w*|bargains?|overpaid|underpaid|value|worth"
    r"|potential|upside|scout\w*|similar|comps?|career|lakers|celtics|warriors|knicks|bulls|heat|spurs|nets|bucks"
    r"|suns|mavericks|mavs|nuggets|thunder|clippers|kings|rockets|grizzlies|pelicans|jazz|timberwolves|wolves"
    r"|blazers|trail blazers|hornets|hawks|magic|pistons|pacers|cavaliers|cavs|raptors|wizards|76ers|sixers)\b")


def on_topic(question: str) -> bool:
    """Is this a question the scout can answer? A player name, a basketball word or a filter
    (age, salary) is enough. Off-topic text would otherwise fall through to the default ranked list."""
    if find_player(question) or _DOMAIN.search(question.lower()):
        return True
    return any(k != "intent" for k in parse_dict(question))


_FOLLOW_UP = re.compile(
    r"^(?:and|or|but|also|only|just|same|now|then|instead|what about|how about|what if)\b"
    r"|\b(?:he|him|his|they|them|their|that one|those|these|instead|same|younger|older|cheaper|more|fewer|less)\b")


def follow_up(question: str) -> bool:
    """Does this read as a follow-up to the previous question ("and under 25?", "what about his salary")?"""
    return bool(_FOLLOW_UP.search(question.lower().strip()))

