"""LLM client tests (T6.2), offline: the google-genai client is replaced by a fake."""
import json
from types import SimpleNamespace

import pytest

from src.nl import llm
from src.nl.schema import Query


def test_extract_json_variants():
    assert llm.extract_json('{"intent": "search"}') == {"intent": "search"}
    assert llm.extract_json('Sure!\n```json\n{"intent": "salary", "player": "X"}\n```') == {"intent": "salary", "player": "X"}
    assert llm.extract_json('Here: {"a": {"b": 1}} done') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        llm.extract_json("no json here")


def test_compact_schema_has_no_titles():
    s = llm.compact_schema(Query)
    assert '"title"' not in s and '"intent"' in s and len(s) < 4000


def test_cache_roundtrip(tmp_path):
    c = llm.Cache(tmp_path / "c.sqlite")
    assert c.get("k") is None
    c.put("k", "reply")
    assert c.get("k") == "reply"


def test_mock_client():
    m = llm.MockClient(parse_fn=lambda t: {"intent": "search"}, write_fn=lambda p: p.upper())
    assert m.parse("q", Query, "sys") == {"intent": "search"}
    assert m.write("a = 1", "sys") == "A = 1"
    with pytest.raises(llm.LLMError):
        llm.MockClient().write("x", "sys")
    assert [k for k, _ in m.calls] == ["parse", "write"]


def test_get_client_mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert llm.get_client().name == "mock"


class _FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


@pytest.fixture
def fake_genai(monkeypatch):
    from google import genai
    holder = {}

    class FakeClient:
        def __init__(self, api_key, http_options=None):
            self.models = holder["models"]

    monkeypatch.setattr(genai, "Client", FakeClient)
    return holder


def test_gemma_parse_puts_schema_in_prompt_and_caches(tmp_path, fake_genai):
    fake_genai["models"] = _FakeModels(['```json\n{"intent": "potential", "player": "Victor Wembanyama"}\n```'])
    c = llm.GeminiClient(models="gemma-4-31b-it", api_key="test", cache_path=tmp_path / "c.sqlite", log_dir=tmp_path / "logs")
    out = c.parse("How good will Wemby be?", Query, "You parse NBA questions.")
    assert out == {"intent": "potential", "player": "Victor Wembanyama"}
    sent = fake_genai["models"].calls[0]
    assert "You parse NBA questions." in sent.contents and '"intent"' in sent.contents
    assert sent.config.system_instruction is None
    # second identical call is served from the cache: no new request
    assert c.parse("How good will Wemby be?", Query, "You parse NBA questions.") == out
    assert len(fake_genai["models"].calls) == 1
    lines = (tmp_path / "logs").glob("*.jsonl")
    records = [json.loads(line) for f in lines for line in f.read_text(encoding="utf-8").splitlines()]
    assert [r["cached"] for r in records] == [False, True]


def test_gemini_parse_uses_native_schema(tmp_path, fake_genai):
    fake_genai["models"] = _FakeModels(['{"intent": "search"}'])
    c = llm.GeminiClient(models="gemini-3.5-flash-lite", api_key="test", cache_path=None, log_dir=tmp_path)
    assert c.parse("best young guards", Query, "sys") == {"intent": "search"}
    cfg = fake_genai["models"].calls[0].config
    assert cfg.system_instruction == "sys" and cfg.response_mime_type == "application/json"


def test_invalid_json_raises(tmp_path, fake_genai):
    fake_genai["models"] = _FakeModels(["I cannot answer that."])
    c = llm.GeminiClient(models="gemma-4-31b-it", api_key="test", cache_path=None, log_dir=tmp_path)
    with pytest.raises(llm.LLMError):
        c.parse("?", Query, "sys")


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm.GeminiClient(api_key=None)


def test_fallback_to_next_model_on_error(tmp_path, fake_genai):
    fake_genai["models"] = _FakeModels([RuntimeError("503 UNAVAILABLE high demand"), '{"intent": "search"}'])
    c = llm.GeminiClient(models="gemma-4-26b-a4b-it,gemini-3.5-flash-lite", api_key="test", cache_path=None, log_dir=tmp_path)
    assert c.parse("best guards", Query, "sys") == {"intent": "search"}
    assert [x.model for x in fake_genai["models"].calls] == ["gemma-4-26b-a4b-it", "gemini-3.5-flash-lite"]
    assert c.name == "gemini:gemini-3.5-flash-lite"


def test_all_models_failed(tmp_path, fake_genai):
    fake_genai["models"] = _FakeModels([RuntimeError("503"), RuntimeError("429")])
    c = llm.GeminiClient(models="a,b", api_key="test", cache_path=None, log_dir=tmp_path)
    with pytest.raises(llm.LLMError, match="all models failed"):
        c.write("x", "sys")
