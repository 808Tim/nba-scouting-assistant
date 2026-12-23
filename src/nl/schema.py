"""Pydantic intents and slots (T6.1), and the facts table F passed from tools to the writer.

The LLM fills a flat `Query` (one object, all slots optional) because small models handle a
flat schema much better than nested unions. `Query.check()` then enforces the slots each intent
needs; its error text is sent back to the LLM on the single retry (Algorithm 2, step 2).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Intent(str, Enum):
    search = "search"        # find players by filters, ranked (default: value index)
    similar = "similar"      # players with a similar style to X
    potential = "potential"  # BPM in two seasons, chance to become a starter
    salary = "salary"        # fair salary of X vs actual
    simulate = "simulate"    # rookie / draft prospect career scenarios, TAKE / DON'T TAKE
    contract = "contract"    # did X justify his contract
    explain = "explain"      # why the model predicts what it does for X


Position = Literal["G", "F", "C"]
RankBy = Literal["value", "potential", "bpm", "salary", "fair_gap", "defense", "offense"]
ExplainModel = Literal["potential", "salary"]

REQUIRED: dict[Intent, tuple[str, ...]] = {
    Intent.search: (),
    Intent.similar: ("player",),
    Intent.potential: ("player",),
    Intent.salary: ("player",),
    Intent.simulate: (),          # player or draft_pick, checked below
    Intent.contract: ("player",),
    Intent.explain: ("player",),
}


class Query(BaseModel):
    """Structured form of one user question. Units: ages in years, salaries in millions of USD."""

    intent: Intent
    player: str | None = Field(None, description="Player name as written by the user")
    season: int | None = Field(None, description="Season start year, e.g. 2023 for 2023-24; null = current season")
    # search
    position: Position | None = Field(None, description="G guard, F forward, C center")
    age_min: int | None = Field(None, ge=18, le=45)
    age_max: int | None = Field(None, ge=18, le=45)
    salary_min_musd: float | None = Field(None, ge=0, description="Minimum salary, millions of USD")
    salary_max_musd: float | None = Field(None, ge=0, description="Maximum salary, millions of USD")
    archetype: str | None = Field(None, description="Play-style archetype name, e.g. 'stretch big'")
    rank_by: RankBy | None = Field(None, description="value (default), potential, bpm, salary, fair_gap, defense, offense")
    limit: int | None = Field(None, ge=1, le=25, description="How many players to return")
    # similar
    k: int | None = Field(None, ge=1, le=20, description="How many similar players")
    cheaper_than: bool | None = Field(None, description="Only players paid less than the reference player")
    # simulate
    draft_pick: int | None = Field(None, ge=1, le=60)
    rookie_age: float | None = Field(None, ge=17, le=30, description="Age of the prospect at the draft")
    # contract
    contract_season: int | None = Field(None, description="Signing season start year of the contract")
    # explain
    model: ExplainModel | None = Field(None, description="Which prediction to explain: potential or salary")

    @model_validator(mode="after")
    def check(self) -> "Query":
        missing = [s for s in REQUIRED[self.intent] if getattr(self, s) in (None, "")]
        if self.intent is Intent.simulate and self.player is None and self.draft_pick is None:
            missing.append("player or draft_pick")
        if missing:
            raise ValueError(f"intent '{self.intent.value}' needs: {', '.join(missing)}")
        if self.age_min is not None and self.age_max is not None and self.age_min > self.age_max:
            raise ValueError("age_min is greater than age_max")
        if (self.salary_min_musd is not None and self.salary_max_musd is not None
                and self.salary_min_musd > self.salary_max_musd):
            raise ValueError("salary_min_musd is greater than salary_max_musd")
        return self

    def understood(self) -> list[str]:
        """Human-readable list of the filters that were understood (the answer starts with it)."""
        names = {"G": "guards", "F": "forwards", "C": "centers"}
        out = [f"task: {self.intent.value}"]
        if self.player:
            out.append(f"player: {self.player}")
        if self.season is not None:
            out.append(f"season: {self.season}-{(self.season + 1) % 100:02d}")
        if self.position:
            out.append(f"position: {names[self.position]}")
        if self.age_min is not None or self.age_max is not None:
            out.append(f"age: {self.age_min or 'any'} to {self.age_max or 'any'}")
        if self.salary_min_musd is not None or self.salary_max_musd is not None:
            lo = f"${self.salary_min_musd:g}M" if self.salary_min_musd is not None else "any"
            hi = f"${self.salary_max_musd:g}M" if self.salary_max_musd is not None else "any"
            out.append(f"salary: {lo} to {hi}")
        if self.archetype:
            out.append(f"archetype: {self.archetype}")
        if self.rank_by:
            out.append(f"ranked by: {self.rank_by}")
        if self.k or self.limit:
            out.append(f"count: {self.k or self.limit}")
        if self.cheaper_than:
            out.append("only cheaper players")
        if self.draft_pick is not None:
            out.append(f"draft pick: {self.draft_pick}")
        if self.rookie_age is not None:
            out.append(f"age at draft: {self.rookie_age:g}")
        if self.contract_season is not None:
            out.append(f"contract signed: {self.contract_season}")
        if self.model:
            out.append(f"explain: {self.model}")
        return out


class Clarification(BaseModel):
    """Returned instead of a Query when the question could not be parsed after the retry."""

    message: str
    error: str | None = None


Unit = Literal["usd", "share", "prob", "pct", "bpm", "num", "season", "text"]


class Fact(BaseModel):
    """One row of the facts table F. `display` is what the writer may quote; `value` is exact.

    Units: usd = dollars; share = fraction of cap (0.25 -> shown as 25%); prob = probability
    (0.4 -> 40%); pct = already in percent; bpm / num = plain numbers; season = start year;
    text = a non-numeric fact (archetype, verdict).
    """

    key: str
    label: str
    value: float | str
    unit: Unit
    display: str
    player_id: int | None = None
    player: str | None = None


class Facts(BaseModel):
    """Facts table F + top SHAP drivers per player, the only input of the writer besides q."""

    intent: Intent
    understood: list[str]
    rows: list[Fact] = []
    players: list[str] = []                       # player names the answer may mention
    drivers: dict[str, list[dict]] = {}          # player name -> [{"group", "value", "phi"}]
    tables: dict[str, list[dict]] = {}           # extra structured data for the UI (not quoted)
