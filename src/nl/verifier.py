"""Numeric fact-check of generated answers (T6.6, methodology Algorithm 2 steps 5-9).

`check(text, facts)` extracts every number, $ amount, percentage, season and player name from
the answer and requires each to match the facts table F (numbers within 1%). `clean()` drops the
sentences that hold unmatched items. The writer calls `check` after each attempt (up to 3) and
`clean` after the last failed one, returning the cleaned answer with a warning.

Allowed without a fact: numbers that appear in the user's question or in the "understood"
filters (e.g. "top 5", "under 25"), and list markers ("1." at the start of a line).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from unidecode import unidecode

from src.nl.schema import Fact, Facts

TOLERANCE = 0.01

_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mm": 1e6, "mil": 1e6, "million": 1e6,
         "b": 1e9, "bn": 1e9, "billion": 1e9}

# order matters: seasons first, then money, percents, plain numbers
_SEASON = re.compile(r"\b((?:19|20)\d{2})[-/–]((?:19|20)?\d{2})\b")
_MONEY = re.compile(
    r"(?P<sign>[-+−])?\$\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?P<mult>thousand|million|billion|mm|mil|bn|[kmb])?\b",
    re.IGNORECASE)
_NUM = re.compile(
    r"(?<![\w.])(?P<sign>[-+−])?(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<pct>%|percent\b)|\s?(?P<mult>thousand|million|billion|mm|mil|bn|[kmb])\b)?",
    re.IGNORECASE)
_LIST_MARKER = re.compile(r"^\s*\d+[.)](?=\s)", re.MULTILINE)
# basketball terms that contain digits but are not facts
_TERMS = re.compile(r"(?<![\d.,])\b(?:[23]|three|two)[- ]?(?:point(?:er)?s?|pt|pa)\b|(?<![\d.,])\b[23]PA\b|\bt\s?[+-]\s?\d\b|\btop[- ]\d+\b|\b3[- ]and[- ]d\b",
                    re.IGNORECASE)


@dataclass
class Mention:
    text: str
    kind: str          # usd, pct, num, season
    value: float
    start: int
    end: int


@dataclass
class Result:
    ok: bool
    mentions: list[Mention] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)       # numbers that match no fact
    unknown_players: list[str] = field(default_factory=list)  # known NBA names not in F

    @property
    def problems(self) -> list[str]:
        return self.unmatched + [f"player not in facts: {p}" for p in self.unknown_players]


def _to_float(num: str, sign: str | None) -> float:
    v = float(num.replace(",", ""))
    return -v if sign in ("-", "−") else v


def extract(text: str) -> list[Mention]:
    """All numeric mentions in text, without overlaps."""
    out: list[Mention] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    for m in list(_LIST_MARKER.finditer(text)) + list(_TERMS.finditer(text)):
        taken.append(m.span())
    for m in _SEASON.finditer(text):
        out.append(Mention(m.group(0), "season", float(m.group(1)), m.start(), m.end()))
        taken.append(m.span())
    for m in _MONEY.finditer(text):
        if not free(*m.span()):
            continue
        v = _to_float(m.group("num"), m.group("sign")) * _MULT.get((m.group("mult") or "").lower(), 1.0)
        out.append(Mention(m.group(0), "usd", v, m.start(), m.end()))
        taken.append(m.span())
    for m in _NUM.finditer(text):
        if not free(*m.span()):
            continue
        v = _to_float(m.group("num"), m.group("sign"))
        if m.group("pct"):
            kind = "pct"
        elif m.group("mult"):
            kind, v = "usd", v * _MULT[m.group("mult").lower()]
        else:
            kind = "num"
        out.append(Mention(m.group(0).strip(), kind, v, m.start(), m.end()))
        taken.append(m.span())
    out.sort(key=lambda x: x.start)
    return out


def _close(a: float, b: float) -> bool:
    if b == 0:
        return abs(a) < 1e-9
    return abs(a - b) <= TOLERANCE * abs(b)


def _targets(f: Fact, kind: str) -> list[float]:
    """Values of fact f comparable with a mention of this kind."""
    if not isinstance(f.value, (int, float)):
        return []
    v = float(f.value)
    if kind == "usd":
        return [v] if f.unit == "usd" else []
    if kind == "pct":
        if f.unit in ("share", "prob"):
            return [v * 100]
        return [v] if f.unit in ("pct", "num", "bpm") else []
    if kind == "season":
        return [v] if f.unit == "season" else []
    # plain number: any numeric fact; shares/probs also as percent; usd also in millions
    t = [v]
    if f.unit in ("share", "prob"):
        t.append(v * 100)
    if f.unit == "usd":
        t += [v / 1e6, v / 1e3]
    return t


def _name_norm(s: str) -> str:
    return unidecode(s).lower()


def _is_year(m: Mention) -> bool:
    return m.kind == "num" and m.text.isdigit() and 1990 <= m.value <= 2040


def _allowed_numbers(facts: Facts, question: str) -> list[float]:
    vals = []
    for s in [question, *facts.understood, *(f.label for f in facts.rows)]:
        for m in extract(s):
            vals.append(m.value)
            if m.kind == "usd":
                vals.append(m.value / 1e6)
    return vals


def check(text: str, facts: Facts, question: str = "", known_players: set[str] | frozenset[str] = frozenset()) -> Result:
    """Verify every number and player name in `text` against `facts`."""
    mentions = extract(text)
    allowed = _allowed_numbers(facts, question)
    unmatched = []
    for m in mentions:
        if m.kind == "season" or _is_year(m):
            # seasons and years must match exactly, 1% would accept 2019 for 2026
            # a year-like number may still be a count ("1999 minutes"): then it must equal a fact exactly
            ok = (any(f.unit == "season" and f.value == m.value for f in facts.rows) or m.value in allowed
                  or any(f.unit in ("num", "bpm", "pct") and f.value == m.value for f in facts.rows))
        else:
            ok = any(_close(m.value, t) for f in facts.rows for t in _targets(f, m.kind)) or any(
                _close(m.value, a) for a in allowed)
        if not ok:
            unmatched.append(m.text)

    allowed_names = {_name_norm(n) for n in facts.players}
    lower = _name_norm(text)
    # cut the allowed names out first: "Jaren Jackson Jr." must not count as a mention of "Jaren Jackson"
    for n in sorted(allowed_names, key=len, reverse=True):
        lower = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", " ", lower)
    unknown = sorted(n for n in known_players
                     if _name_norm(n) not in allowed_names and re.search(rf"\b{re.escape(_name_norm(n))}\b", lower))
    return Result(ok=not unmatched and not unknown, mentions=mentions, unmatched=unmatched, unknown_players=unknown)


def sentences(text: str) -> list[str]:
    """Split into sentences and list items; decimals like 12.4 do not split."""
    out = []
    for line in text.splitlines():
        out += [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$*•-])", line) if p.strip()]
    return out


def clean(text: str, facts: Facts, question: str = "", known_players: set[str] | frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """Drop every sentence that fails `check`. Returns (cleaned text, removed sentences)."""
    kept, removed = [], []
    for s in sentences(text):
        (kept if check(s, facts, question, known_players).ok else removed).append(s)
    return "\n".join(kept), removed
