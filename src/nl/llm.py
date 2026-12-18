"""Thin LLM client interface (T6.2).

Two operations only, so the provider can change without touching the rest of the NL layer:
- `parse(text, schema, system)` -> dict that should validate against the pydantic `schema`;
- `write(prompt, system)` -> str.

Providers (env `LLM_PROVIDER`):
- `gemini`: Gemini API via `google-genai`; `LLM_MODEL` is a comma-separated fallback chain
  (default: Gemini 3.5 Flash-Lite -> 3.1 Flash-Lite -> Gemma 4 26B; on the free tier Gemma
  mostly answers 503 / times out, measured 2026-12-18).
  Gemini models get native JSON-schema output and a system instruction; Gemma models get the
  schema and the system text inside the prompt and the JSON is extracted from the reply.
- `mock`: offline, deterministic; used by all tests.

Every real call goes through a response cache (`artifacts/nl_cache.sqlite`) and a per-minute
rate limiter (free tier: 30 RPM / 16K TPM for Gemma 4), and is logged to `artifacts/nl_logs/`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from src.config import ARTIFACTS, ROOT

log = logging.getLogger(__name__)

DEFAULT_MODELS = "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it"
LOG_DIR = ARTIFACTS / "nl_logs"
CACHE_PATH = ARTIFACTS / "nl_cache.sqlite"


class LLMError(RuntimeError):
    """The provider failed (quota, network, invalid reply) after retries."""


class LLMClient(Protocol):
    name: str

    def parse(self, text: str, schema: type[BaseModel], system: str) -> dict: ...

    def write(self, prompt: str, system: str) -> str: ...


# ---------------------------------------------------------------- helpers

def extract_json(reply: str) -> dict:
    """First JSON object in a model reply (tolerates ```json fences and text around it)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", reply, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = reply.find("{")
        if start < 0:
            raise ValueError("no JSON object in the reply")
        depth = 0
        for i, ch in enumerate(reply[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                candidate = reply[start:i + 1]
                break
    if candidate is None:
        raise ValueError("unterminated JSON object in the reply")
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("the reply JSON is not an object")
    return obj


def compact_schema(schema: type[BaseModel]) -> str:
    """Short JSON schema text for prompts (no titles), to save tokens."""
    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    return json.dumps(strip(schema.model_json_schema()), separators=(",", ":"))


class RateLimiter:
    """Sliding one-minute window: blocks until a request fits under `rpm`."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= 60:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    return
                time.sleep(60 - (now - self.calls[0]) + 0.05)


class Cache:
    """sqlite key -> reply text."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT, created TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, reply: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?, ?)",
                            (key, reply, datetime.now(timezone.utc).isoformat()))
            self.db.commit()


def log_call(record: dict, log_dir: Path = LOG_DIR) -> None:
    """Append one JSON line per call (prompts, replies, errors) to artifacts/nl_logs/<date>.jsonl."""
    log_dir.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with open(log_dir / f"{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------- Gemini / Gemma

class GeminiClient:
    """Gemini API client (serves both Gemini and Gemma models) with a model fallback chain.

    Free-tier models often answer 503 "high demand" or 429: on any error or timeout the next model
    in `models` is tried at once (no sleeping), so one busy model costs about a second, not minutes.
    The cache is shared by all models (the same prompt gets the same reply whichever model wrote it).
    """

    def __init__(self, models: str | list[str] = DEFAULT_MODELS, api_key: str | None = None, rpm: int = 25,
                 cache_path: Path | None = CACHE_PATH, log_dir: Path = LOG_DIR, timeout_s: float = 20.0,
                 temperature: float = 0.0):
        from google import genai  # imported lazily so tests and the mock need no SDK setup
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
        self.models = [m.strip() for m in models.split(",") if m.strip()] if isinstance(models, str) else list(models)
        if not self.models:
            raise LLMError("no LLM model configured")
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.limiters = {m: RateLimiter(rpm) for m in self.models}
        self.cache = Cache(cache_path) if cache_path else None
        self.log_dir = log_dir
        self.temperature = temperature
        self.last_model: str | None = None

    @property
    def name(self) -> str:
        return f"gemini:{self.last_model or self.models[0]}"

    @staticmethod
    def native(model: str) -> bool:
        """Gemini models take a system instruction and a JSON schema; Gemma models take neither."""
        return not model.startswith("gemma")

    def _call(self, model: str, prompt: str, system: str, schema: type[BaseModel] | None) -> str:
        from google.genai import types

        if self.native(model):
            config = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature)
            if schema is not None:
                config.response_mime_type = "application/json"
                config.response_json_schema = schema.model_json_schema()
            contents = prompt
        else:
            config = types.GenerateContentConfig(temperature=self.temperature)
            if schema is not None:
                prompt = (f"JSON schema:\n{compact_schema(schema)}\n\nQuestion:\n{prompt}\n\n"
                          "Reply with one JSON object that follows the schema, and nothing else.")
            contents = f"{system}\n\n{prompt}"
        resp = self.client.models.generate_content(model=model, contents=contents, config=config)
        return resp.text or ""

    def _generate(self, kind: str, prompt: str, system: str, schema: type[BaseModel] | None) -> str:
        key = hashlib.sha256(json.dumps([kind, system, prompt, schema.__name__ if schema else None]).encode()).hexdigest()
        if self.cache and (hit := self.cache.get(key)) is not None:
            log_call({"kind": kind, "cached": True, "prompt": prompt, "reply": hit}, self.log_dir)
            return hit

        errors = []
        for model in self.models:
            self.limiters[model].wait()
            t0 = time.monotonic()
            try:
                reply = self._call(model, prompt, system, schema)
            except Exception as e:  # 503 high demand, 429 quota, timeouts, 404 unknown model
                errors.append(f"{model}: {str(e)[:120]}")
                log_call({"model": model, "kind": kind, "error": repr(e)[:500],
                          "seconds": round(time.monotonic() - t0, 2)}, self.log_dir)
                continue
            self.last_model = model
            log_call({"model": model, "kind": kind, "cached": False, "seconds": round(time.monotonic() - t0, 2),
                      "system": system, "prompt": prompt, "reply": reply}, self.log_dir)
            if self.cache and reply.strip():
                self.cache.put(key, reply)
            return reply
        raise LLMError("all models failed: " + " | ".join(errors))

    def parse(self, text: str, schema: type[BaseModel], system: str) -> dict:
        reply = self._generate("parse", text, system, schema)
        try:
            return extract_json(reply)
        except (ValueError, json.JSONDecodeError) as e:
            raise LLMError(f"invalid JSON from {self.name}: {e}; reply: {reply[:200]!r}") from e

    def write(self, prompt: str, system: str) -> str:
        return self._generate("write", prompt, system, None).strip()


# ---------------------------------------------------------------- mock

class MockClient:
    """Offline client for tests and for running without a key.

    `parse_fn(text) -> dict` and `write_fn(prompt) -> str` define the behaviour; by default parse
    raises and write raises, so the writer uses its template answer (see nl.ask.offline_client).
    """

    name = "mock"

    def __init__(self, parse_fn: Callable[[str], dict] | None = None, write_fn: Callable[[str], str] | None = None):
        self.parse_fn = parse_fn
        self.write_fn = write_fn
        self.calls: list[tuple[str, str]] = []

    def parse(self, text: str, schema: type[BaseModel], system: str) -> dict:
        self.calls.append(("parse", text))
        if self.parse_fn is None:
            raise LLMError("mock client has no parse_fn")
        return self.parse_fn(text)

    def write(self, prompt: str, system: str) -> str:
        self.calls.append(("write", prompt))
        if self.write_fn is None:
            raise LLMError("mock client has no write_fn")  # the writer falls back to its template
        return self.write_fn(prompt)


# ---------------------------------------------------------------- factory

def _load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def get_client(provider: str | None = None, **kwargs) -> LLMClient:
    """Client from env: LLM_PROVIDER (gemini | mock), LLM_MODEL (comma-separated fallback chain), GEMINI_API_KEY."""
    _load_env()
    provider = (provider or os.environ.get("LLM_PROVIDER") or "mock").lower()
    if provider == "gemini":
        return GeminiClient(models=os.environ.get("LLM_MODEL") or DEFAULT_MODELS, **kwargs)
    if provider == "mock":
        return MockClient(**kwargs)
    raise ValueError(f"unknown LLM_PROVIDER {provider!r}")
