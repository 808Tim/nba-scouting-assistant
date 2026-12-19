"""The full question -> answer path (methodology Algorithm 2): parse -> tools -> SHAP -> write -> verify.

`Assistant.ask(question, session_id)` returns one JSON-ready dict for the API and the UI:
type "answer" (text, verification status, facts table, drivers, tables) or "clarification".
A session keeps the last parsed query for 30 minutes so follow-ups can refer to it.
"""
from __future__ import annotations

import time
from collections import OrderedDict

from src import data
from src.api.store import jsonable
from src.nl import parser, tools, writer
from src.nl.baseline import follow_up, on_topic, parse_dict
from src.nl.llm import LLMClient, MockClient, get_client, log_call
from src.nl.schema import Clarification, Query

SESSION_TTL = 30 * 60
OFF_TOPIC = ("I can only answer questions about NBA players: their stats, potential, fair salary, contracts "
             "and draft picks. Try 'Is Jalen Brunson overpaid?' or 'best guards under 25 earning less than $15M'.")
MAX_SESSIONS = 1000


class Assistant:
    def __init__(self, client: LLMClient):
        self.client = client
        self.sessions: OrderedDict[str, tuple[Query, float]] = OrderedDict()

    def _context(self, session_id: str | None) -> Query | None:
        if not session_id or session_id not in self.sessions:
            return None
        q, ts = self.sessions[session_id]
        return q if time.time() - ts < SESSION_TTL else None

    def _remember(self, session_id: str | None, q: Query) -> None:
        if not session_id:
            return
        self.sessions[session_id] = (q, time.time())
        self.sessions.move_to_end(session_id)
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)

    def ask(self, question: str, session_id: str | None = None) -> dict:
        t0 = time.monotonic()
        # Checked before the LLM. In a live session a short follow-up ("and his salary?") may lean on
        # the previous question, but unrelated text must not inherit its context.
        if not on_topic(question) and not (self._context(session_id) and follow_up(question)):
            log_call({"kind": "off_topic", "question": question})
            return {"type": "clarification", "question": question, "message": OFF_TOPIC, "model": self.client.name}
        parsed = parser.parse(question, self.client, self._context(session_id))
        if isinstance(parsed, Clarification):
            log_call({"kind": "clarification", "question": question, "message": parsed.message, "error": parsed.error})
            return {"type": "clarification", "question": question, "message": parsed.message, "model": self.client.name}

        try:
            facts = tools.run(parsed)
        except data.PlayerNotFound:
            msg = f"I have no data for {parsed.player_name or 'that player'} for the requested season."
            return {"type": "clarification", "question": question, "message": msg, "model": self.client.name}

        answer = writer.write(question, facts, self.client)
        self._remember(session_id, parsed.query)
        if not answer.verified:
            log_call({"kind": "verifier_failure", "question": question, "problems": answer.problems,
                      "removed": answer.removed, "attempts": answer.attempts})
        return jsonable({
            "type": "answer",
            "question": question,
            "intent": parsed.query.intent.value,
            "query": parsed.query.model_dump(mode="json", exclude_none=True),
            "understood": facts.understood,
            "player_id": parsed.player_id,
            "player": parsed.player_name,
            "answer": answer.text,
            "verified": answer.verified,
            "warning": answer.warning,
            "attempts": {"parse": parsed.attempts, "write": answer.attempts},
            "source": {"parse": parsed.source, "write": answer.source},
            "facts": [f.model_dump(exclude={"key"}) for f in facts.rows if not f.key.startswith("driver:")],
            "drivers": facts.drivers,
            "tables": facts.tables,
            "model": self.client.name,
            "seconds": round(time.monotonic() - t0, 2),
        })


def _question_only(prompt: str) -> str:
    """The keyword parser must see only the user's question, not the follow-up context or retry text."""
    q = prompt.rsplit("New question:", 1)[-1]
    return q.split("\n\nYour previous JSON was invalid", 1)[0].strip()


def offline_client() -> MockClient:
    """Keyword parser + template writer: works without an API key (and is the NL baseline)."""
    return MockClient(parse_fn=lambda prompt: parse_dict(_question_only(prompt)))


def default_assistant() -> Assistant:
    """Assistant with the client from .env; falls back to the offline client if it cannot start."""
    try:
        client = get_client()
        if isinstance(client, MockClient) and client.parse_fn is None:
            client = offline_client()
    except Exception as e:  # missing key, SDK problem: keep the service up
        log_call({"kind": "client_init_failed", "error": repr(e)})
        client = offline_client()
    return Assistant(client)
