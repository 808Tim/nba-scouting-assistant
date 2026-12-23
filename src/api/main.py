"""FastAPI app and endpoints (T7.2).

Run: venv/Scripts/python -m uvicorn src.api.main:app --reload   (docs at /docs)

Env:
- CORS_ORIGINS: comma-separated allowed origins for the web frontend (default: local Vite dev servers).
- LLM_PROVIDER / LLM_MODEL / GEMINI_API_KEY: see .env.example (without a key /ask uses the offline
  keyword parser and template answers).
- ASK_PER_MINUTE_PER_IP: /ask rate limit per client IP (default 8).
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src import data
from src.api import store

app = FastAPI(
    title="NBA Scouting Assistant API",
    version="0.1.0",
    description="Ask questions about NBA players in plain English, or call the model endpoints directly.",
)

_origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.exception_handler(data.PlayerNotFound)
async def _not_found(_: Request, exc: data.PlayerNotFound):
    return JSONResponse(status_code=404, content={"detail": f"not found: {exc.args[0] if exc.args else ''}"})


@app.exception_handler(ValueError)
async def _bad_value(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------------------------------------------------------- service

@app.get("/health", tags=["service"])
def health() -> dict:
    """Status, data seasons and which models are still stubs."""
    return store.health()


# ---------------------------------------------------------------- players

@app.get("/players", tags=["players"])
def find_players(q: str = Query(..., min_length=2, description="Part of a player name"),
                 limit: int = Query(8, ge=1, le=25)) -> list[dict]:
    """Fuzzy player-name search (autocomplete)."""
    return store.find_players(q, limit)


@app.get("/players/{player_id}", tags=["players"])
def player(player_id: int, season: int | None = None) -> dict:
    """Bio, the chosen season (default: live or latest) and the career by season."""
    return store.player(player_id, season)


# ---------------------------------------------------------------- models

@app.get("/search", tags=["models"])
def search(position: Literal["G", "F", "C"] | None = None,
           age_min: float | None = Query(None, ge=17, le=45), age_max: float | None = Query(None, ge=17, le=45),
           salary_min: float | None = Query(None, ge=0, description="USD"),
           salary_max: float | None = Query(None, ge=0, description="USD"),
           archetype: str | None = None,
           sort: Literal["value", "potential", "bpm", "salary", "fair_gap", "defense", "offense"] = "value",
           limit: int = Query(10, ge=1, le=600), season: int | None = None) -> dict:
    """Ranked shortlist with value index (M4), potential (M2) and fair salary (M3).
    sort=defense / offense ranks by defensive / offensive box plus-minus among regular players
    (15+ minutes, 30%+ of games)."""
    return store.search(position, age_min, age_max, salary_min, salary_max, archetype, sort, limit, season)


@app.get("/similar/{player_id}", tags=["models"])
def similar(player_id: int, k: int = Query(5, ge=1, le=20), season: int | None = None,
            cheaper: bool = False, same_season: bool = True) -> dict:
    """Top-k players with a similar style (M1) and the player's archetype."""
    return store.similar(player_id, k, season, cheaper, same_season)


@app.get("/potential/{player_id}", tags=["models"])
def potential(player_id: int, season: int | None = None) -> dict:
    """BPM in two seasons, P(starter) and top-3 SHAP drivers (M2)."""
    return store.potential(player_id, season)


@app.get("/salary/{player_id}", tags=["models"])
def salary(player_id: int, season: int | None = None) -> dict:
    """Fair salary (share of cap and $ at today's cap), gap to actual, top-3 drivers (M3)."""
    return store.salary(player_id, season)


@app.get("/simulate", tags=["models"])
def simulate_profile(draft_pick: int = Query(..., ge=1, le=60), age: float = Query(20.0, ge=17, le=30)) -> dict:
    """Career scenarios for a draft prospect profile (P1)."""
    return store.simulate(draft_pick=draft_pick, age=age)


@app.get("/simulate/{player_id}", tags=["models"])
def simulate_player(player_id: int) -> dict:
    """Career scenarios for a drafted player, from his draft slot and rookie season (P1)."""
    return store.simulate(player_id=player_id)


@app.get("/forecast/{player_id}", tags=["models"])
def forecast(player_id: int) -> dict:
    """Next five seasons of a current player: chance to stay in the league, BPM, minutes, role stats,
    fair salary held flat; nothing past age 40 (career forecast)."""
    return store.forecast(player_id)


@app.get("/pick/{pick}", tags=["models"])
def pick(pick: int = Path(..., ge=1, le=60)) -> dict:
    """What players drafted within 5 picks of `pick` did by year 3: in the league, rotation, starter, BPM, salary."""
    return store.pick(pick)


@app.get("/contract/{player_id}", tags=["models"])
def contract(player_id: int, contract_id: str | None = None) -> dict:
    """Value vs pay of a contract (default: latest market contract) and verdict (P2)."""
    return store.contract(player_id, contract_id)


# ---------------------------------------------------------------- natural language

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    session_id: str | None = Field(None, description="Keeps short context between questions")


ASK_PER_MINUTE = int(os.environ.get("ASK_PER_MINUTE_PER_IP", "8"))
_ask_calls: dict[str, deque[float]] = defaultdict(deque)
_assistant = None


def assistant():
    """Created on first use, so the API starts even without an LLM key (offline fallback)."""
    global _assistant
    if _assistant is None:
        from src.nl.ask import default_assistant
        _assistant = default_assistant()
    return _assistant


def _rate_limit(ip: str) -> None:
    """Protects the free LLM quota on the public demo: N questions per minute per IP."""
    now = time.monotonic()
    calls = _ask_calls[ip]
    while calls and now - calls[0] > 60:
        calls.popleft()
    if len(calls) >= ASK_PER_MINUTE:
        raise HTTPException(status_code=429, detail=f"Too many questions: max {ASK_PER_MINUTE} per minute.")
    calls.append(now)


@app.post("/ask", tags=["nl"])
def ask(req: AskRequest, request: Request) -> dict:
    """Question in English -> answer, facts table, SHAP reasons, verification status.

    type "answer": answer text (starts with the understood filters), verified flag, warning,
    facts table, drivers per player, tables for the UI. type "clarification": a message asking
    the user to rephrase or pick a player.
    """
    _rate_limit(request.client.host if request.client else "unknown")
    return assistant().ask(req.question, req.session_id)
