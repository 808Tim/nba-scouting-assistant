"""Answer writer from facts and SHAP only (T6.5) + the verification loop (Algorithm 2 steps 5-9).

The answer starts with the understood filters (added by code, not by the LLM), then the LLM
text written from q, F and the SHAP drivers only. Each attempt is verified; up to 3 attempts,
each retry tells the LLM which numbers/names were wrong. If all fail, unmatched sentences are
removed and the answer carries a warning. If the LLM is unavailable (quota, network), a
deterministic template answer is built from F so the user still gets verified facts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from src import data
from src.nl import verifier
from src.nl.llm import LLMClient, LLMError
from src.nl.schema import Facts

MAX_ATTEMPTS = 3
MAX_FACT_LINES = 120

SYSTEM = """You are an NBA scouting assistant writing a short answer for a front-office scout.
Use ONLY the FACTS below. Every number you write must be copied exactly as shown in FACTS
(same rounding and format, e.g. "$12.4M", "7.5%", "1.8"). Do not compute, convert or round numbers yourself.
Mention only players listed in FACTS. Do not repeat the question or the understood filters.
Write natural sentences: never copy the "|" separators or labels like "rank:"; pick the 2-4 most relevant facts per player.
Explain causes ONLY if a DRIVERS section is given: then say in words which factors push the prediction
up or down, without their numbers. If there is no DRIVERS section, do not explain why.
Style: 2-5 sentences, or a numbered list for several players in the given order. Plain text, no markdown.
If the facts contain a verdict, state it in the first sentence. No disclaimers (the app shows them)."""


@dataclass
class Answer:
    text: str
    verified: bool
    attempts: int
    warning: str | None = None
    problems: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    source: str = "llm"  # llm | template


@lru_cache(maxsize=None)
def known_players() -> frozenset[str]:
    """All player names in the data, to flag names the answer must not mention."""
    return frozenset(data.players()["name"])


def facts_block(facts: Facts) -> str:
    """FACTS / DRIVERS section of the prompt, one line per fact."""
    lines = []
    for f in facts.rows[:MAX_FACT_LINES]:
        who = f"{f.player} | " if f.player else ""
        if f.key.startswith("driver:"):
            continue  # drivers are given in the DRIVERS block in words
        lines.append(f"- {who}{f.label}: {f.display}")
    out = "FACTS:\n" + "\n".join(lines)
    if facts.drivers:
        d = []
        for player, ds in facts.drivers.items():
            parts = [f"{x['group']} ({'raises' if x['phi'] > 0 else 'lowers'})" for x in ds]
            d.append(f"- {player}: " + ", ".join(parts))
        out += "\nDRIVERS (strongest first):\n" + "\n".join(d)
    return out


def template_answer(facts: Facts) -> str:
    """Deterministic answer from F (no LLM): a compact template per intent."""
    by = {f.key: f.display for f in facts.rows}

    def g(key: str, default: str = "n/a") -> str:
        return by.get(key, default)

    intent = facts.intent.value
    lines: list[str] = []
    if intent == "search":
        names = [f.player for f in facts.rows if f.key.endswith(".rank")]
        lines.append(f"Found {g('count')} players." if names else "No players match these filters.")
        for n in names:
            d = ""
            if n + ".obpm" in by:
                d += f"offensive BPM {g(n + '.obpm')}, "
            if n + ".ppg" in by:
                d += f"{g(n + '.ppg')} points and {g(n + '.apg')} assists per game, "
            if n + ".dbpm" in by:
                d += f"defensive BPM {g(n + '.dbpm')}, {g(n + '.spg')} steals and {g(n + '.bpg')} blocks per game, "
            lines.append(f"{g(n + '.rank')}. {n} ({g(n + '.team')}, age {g(n + '.age')}): {d}value index {g(n + '.vi')}, "
                         f"predicted BPM in two seasons {g(n + '.bpm_t2')}, fair salary {g(n + '.fair_usd')}, "
                         f"salary {g(n + '.salary')}.")
    elif intent == "similar":
        ref = facts.players[0]
        lines.append(f"{ref} plays as: {g(ref + '.archetype')}. Most similar players:")
        for n in facts.players[1:]:
            lines.append(f"- {n} ({g(n + '.team')}): similarity {g(n + '.sim')}, salary {g(n + '.salary')}.")
    elif intent in ("potential", "explain") and (facts.players and facts.players[0] + ".bpm_t2" in by):
        n = facts.players[0]
        lines.append(f"{n}: predicted BPM in two seasons {g(n + '.bpm_t2')} (this season {g(n + '.bpm')}); "
                     f"chance to be a starter in two seasons {g(n + '.p_starter')}.")
    elif intent in ("salary", "explain"):
        n = facts.players[0]
        lines.append(f"{n}: fair salary {g(n + '.fair_usd')} ({g(n + '.fair_share')} of the cap) vs actual "
                     f"{g(n + '.actual_usd')}; difference {g(n + '.gap_usd')}, so he is {g(n + '.pay_verdict')}.")
    elif intent == "simulate" and "draft_pick" in by:
        lines.append(f"Players drafted near pick {g('draft_pick')} ({g('n_peers')} picks, drafts {g('first_draft')} "
                     f"to {g('last_draft')}), in year 3: {g('p_in_league_y3')} still in the NBA, {g('p_rotation')} "
                     f"rotation players, {g('p_starter')} starters.")
        lines.append(f"Year 3 BPM: {g('bpm_y3_p50')} typical, {g('bpm_y3_p10')} (bad) to {g('bpm_y3_p90')} (best).")
        if "salary_y4_5_p50" in by:
            lines.append(f"Typical salary in years 4-5: {g('salary_y4_5_p50')} (best case {g('salary_y4_5_p90')}).")
        for y in range(1, 6):
            k = f"p{y}"
            if k + ".p_in_league" not in by:
                break
            pts = f", {g(k + '.pts')} points if he plays" if k + ".pts" in by else ""
            pay = f", salary {g(k + '.salary')}" if k + ".salary" in by else ""
            bpm = f", BPM {g(k + '.bpm_p50')} if he plays a regular role" if k + ".bpm_p50" in by else ""
            lines.append(f"Year {y}: {g(k + '.p_in_league')} in the NBA, {g(k + '.p_starter')} starters"
                         f"{bpm}{pts}{pay}.")
    elif intent == "simulate":
        n = facts.players[0]
        role_keys = [k.rsplit(".", 1)[1] for k in by if k.startswith("y1.")
                     and k.rsplit(".", 1)[1] not in ("season", "age", "p_in_league", "bpm_p10", "bpm_p50", "bpm_p90", "mpg", "salary")]
        lines.append(f"{n}, age {g(n + '.age')}, {g(n + '.archetype')} ({g(n + '.specialty') if n + '.specialty' in by else g(n + '.role')} {'specialty' if n + '.specialty' in by else 'role'}): BPM now {g(n + '.now.bpm')}, "
                     f"fair salary now {g(n + '.fair_usd')}.")
        for y in range(1, 6):
            k = f"y{y}"
            if k + ".season" not in by:
                break
            if k + ".no_stats" in by:
                lines.append(f"{g(k + '.season')} (age {g(k + '.age')}): {g(k + '.p_in_league')} chance to play; "
                             f"no stats: {g(k + '.no_stats')}.")
                continue
            stats = ", ".join(f"{key} {g(f'{k}.{key}')}" for key in role_keys if f"{k}.{key}" in by)
            lines.append(f"{g(k + '.season')} (age {g(k + '.age')}): {g(k + '.p_in_league')} chance to play, "
                         f"BPM {g(k + '.bpm_p50')} ({g(k + '.bpm_p10')} to {g(k + '.bpm_p90')}), "
                         f"{g(k + '.mpg')} minutes, {stats}"
                         + (f", fair salary {g(k + '.salary')}." if k + ".salary" in by else "."))
    elif intent == "contract":
        n = facts.players[0]
        lines.append(f"{n}, {g(n + '.contract_type')} contract signed in {g(n + '.sign_season')}: value / pay ratio "
                     f"{g(n + '.ratio')}, verdict: {g(n + '.verdict')}.")
    lines += [f"Note: {f.display}." for f in facts.rows if f.key.startswith("note.")]
    for player, ds in facts.drivers.items():
        lines.append(f"Main factors for {player}: " + ", ".join(
            f"{x['group']} ({'up' if x['phi'] > 0 else 'down'})" for x in ds) + ".")
    return "\n".join(lines)


def _prefix(facts: Facts) -> str:
    return "Understood: " + "; ".join(facts.understood) + "."


def write(question: str, facts: Facts, client: LLMClient) -> Answer:
    known = known_players()
    prompt = f"QUESTION: {question}\n\n{facts_block(facts)}"
    feedback = ""
    text, check = "", None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = client.write(prompt + feedback, SYSTEM).strip()
        except LLMError as e:
            body = template_answer(facts)
            return Answer(f"{_prefix(facts)}\n{body}", verified=verifier.check(body, facts, question, known).ok,
                          attempts=attempt, warning=f"The language model is unavailable ({str(e)[:80]}); showing the facts directly.",
                          source="template")
        check = verifier.check(text, facts, question, known)
        if check.ok:
            return Answer(f"{_prefix(facts)}\n{text}", verified=True, attempts=attempt)
        feedback = ("\n\nYour previous answer contained items that are not in FACTS: "
                    + "; ".join(check.problems) + ". Rewrite it using only FACTS, copying numbers exactly.")

    cleaned, removed = verifier.clean(text, facts, question, known)
    if not cleaned.strip():
        cleaned = template_answer(facts)
    return Answer(f"{_prefix(facts)}\n{cleaned}", verified=False, attempts=MAX_ATTEMPTS,
                  warning="Some statements could not be verified against the data and were removed.",
                  problems=check.problems if check else [], removed=removed)
