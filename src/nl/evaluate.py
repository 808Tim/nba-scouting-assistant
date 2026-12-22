"""NL evaluation (T6.7): 50 hand-labelled questions, the keyword baseline vs LLM parsers.

    python -m src.nl.evaluate                                # keywords + Gemini 3.5 Flash-Lite
    python -m src.nl.evaluate --systems gemma-4-26b-a4b-it   # one more system, others kept
    python -m src.nl.evaluate --systems keywords             # offline only

Each question in `tests/data/nl_questions.jsonl` has the query a correct parse must produce
(`expected`, a `schema.Query` dict with the canonical player name) or `{"refuse": true}` for
questions the assistant must turn down (off topic, unknown player).

Every question goes through the full path (`Assistant.ask`: parse -> tools -> writer -> verifier),
so one run gives all metrics of the methodology document:
- parsed: share of answerable questions that got a query (not a clarification);
- intent accuracy, slot exact match (the whole query equal to the label), slot accuracy;
- fact-check pass: share of answers whose every number passed the verifier;
- refusals handled: off-topic and unknown-player questions turned down;
- answer relevance 1-5: manual, filled in `reports/nl_eval_relevance.csv`.

LLM systems use one model each (no fallback chain) and their own cache in `artifacts/nl_eval/`,
so a rerun costs no quota and the models' replies never mix. A busy model (503/429) is retried
with a pause; if it still fails, the parser falls back to the keyword parser and the row is marked
`fallback`: that counts as a failure of the model, not as its parse. Each system has a time
budget (`--budget-min`): a model that stays unavailable is stopped there, and the summary shows
how many questions it got through. Results are saved after every system.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from src.config import ARTIFACTS, LIVE_SEASON, REPORTS, ROOT

QUESTIONS = ROOT / "tests" / "data" / "nl_questions.jsonl"
CACHE_DIR = ARTIFACTS / "nl_eval"
RESULTS = REPORTS / "nl_eval_results.csv"
SUMMARY = REPORTS / "nl_eval_summary.csv"
RELEVANCE = REPORTS / "nl_eval_relevance.csv"
SYSTEMS = ("keywords", "gemini-3.5-flash-lite")
OPTIONAL = ("gemma-4-26b-a4b-it",)  # on the free tier mostly 503 / 504 (2026-12-21: 5 of 48 parses in 2.5 h)
SLOTS = ("player", "season", "position", "age_min", "age_max", "salary_min_musd", "salary_max_musd", "archetype",
         "rank_by", "limit", "k", "cheaper_than", "draft_pick", "rookie_age", "contract_season", "model")


# ---------------------------------------------------------------- labels and scoring

def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _archetype(s: str) -> str:
    s = re.sub(r"[^a-z0-9]", "", re.sub(r"\band\b", "", s.lower()))
    return s[:-1] if s.endswith("s") else s


def normalise(query: dict | None) -> dict:
    """The parts of a query that change the answer, in one canonical form.

    Defaults are dropped so that equivalent queries compare equal: rank_by "value" is the search
    default, the live season is the default season, cheaper_than false is the same as absent.
    """
    if not query:
        return {}
    out = {}
    for k, v in query.items():
        if k != "intent" and k not in SLOTS or v in (None, "", False):
            continue
        if k == "season" and v == LIVE_SEASON:
            continue
        if k == "rank_by" and v == "value":
            continue
        if k == "archetype":
            v = _archetype(v)
        if isinstance(v, float):
            v = round(v, 3)
            v = int(v) if v.is_integer() else v
        out[k] = v
    return out


def score(predicted: dict | None, expected: dict) -> dict:
    """Compare one parsed query with its label (both raw `Query` dicts)."""
    p, e = normalise(predicted), normalise(expected)
    slots = [k for k in e if k != "intent"]
    right = [k for k in slots if p.get(k) == e[k]]
    extra = sorted(k for k in p if k not in e)
    return {
        "intent_ok": p.get("intent") == e.get("intent"),
        "exact": p == e,
        "slots_total": len(slots),
        "slots_right": len(right),
        "wrong_slots": ",".join(sorted(set(slots) - set(right))),
        "extra_slots": ",".join(extra),
    }


# ---------------------------------------------------------------- systems

def _patient(client, tries: int = 4, pause_s: float = 20.0):
    """Retry a busy free-tier model a few times before the parser falls back to keywords."""
    from src.nl.llm import LLMError

    generate = client._generate

    def wrapped(*args, **kwargs):
        for i in range(tries):
            try:
                return generate(*args, **kwargs)
            except LLMError:
                if i == tries - 1:
                    raise
                time.sleep(pause_s)

    client._generate = wrapped
    return client


def make_assistant(system: str):
    from src.nl.ask import Assistant, offline_client
    from src.nl.llm import GeminiClient, _load_env

    if system == "keywords":
        return Assistant(offline_client())
    _load_env()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gemma = system.startswith("gemma")
    client = GeminiClient(models=[system], cache_path=CACHE_DIR / f"{system}.sqlite", rpm=10,
                          timeout_s=90.0 if gemma else 30.0)
    return Assistant(_patient(client))


def run(system: str, questions: list[dict] | None = None, budget_min: float = 45.0, log=print) -> pd.DataFrame:
    questions = questions or load_questions()
    assistant = make_assistant(system)
    deadline = time.monotonic() + budget_min * 60
    rows = []
    for item in questions:
        if time.monotonic() > deadline:
            log(f"{system}: time budget of {budget_min:g} min used up after {len(rows)} questions")
            break
        t0 = time.monotonic()
        try:
            res = assistant.ask(item["question"])
        except Exception as e:  # a tool crash is a result too, not a reason to stop the run
            res = {"type": "error", "message": repr(e)[:300]}
        row = {"system": system, "id": item["id"], "question": item["question"], "type": res["type"],
               "seconds": round(time.monotonic() - t0, 2)}
        exp = item["expected"]
        if exp.get("refuse"):
            row.update(category="refuse", refused_ok=res["type"] != "answer")
        else:
            row["category"] = exp["intent"]
            pred = res.get("query") if res["type"] == "answer" else None
            row.update(score(pred, exp))
            row["parsed"] = pred is not None
        if res["type"] == "answer":
            row.update(parse_source=res["source"]["parse"], write_source=res["source"]["write"],
                       verified=res["verified"], parse_attempts=res["attempts"]["parse"],
                       write_attempts=res["attempts"]["write"], query=json.dumps(res["query"]),
                       answer=res["answer"], model=res.get("model"))
        else:
            row.update(answer=res.get("message"))
        rows.append(row)
        log(f"{system} #{item['id']:>2} {row['type']:<13} {'exact' if row.get('exact') else '':5} {row['seconds']:>5}s")
    df = pd.DataFrame(rows)
    llm = system != "keywords"
    # a keyword fallback inside an LLM system means the model did not parse the question
    src = df["parse_source"] if "parse_source" in df else pd.Series("", index=df.index)
    df["fallback"] = llm & (src == "keywords")
    if llm:
        for col in ("parsed", "exact", "intent_ok"):
            df.loc[df["fallback"], col] = False
        df.loc[df["fallback"], "slots_right"] = 0
    return df


def _b(s: pd.Series) -> pd.Series:
    """Boolean column as read back from CSV (True/False/NaN) -> bool."""
    return s.map(lambda v: str(v) == "True" if not isinstance(v, bool) else v)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per system: the metrics of the methodology document plus latency."""
    df = df.copy()
    for col in ("parsed", "intent_ok", "exact", "verified", "refused_ok", "fallback"):
        if col in df:
            df[col] = _b(df[col])
    out = []
    for system, g in df.groupby("system", sort=False):
        a = g[g["category"] != "refuse"]
        if a.empty:
            continue
        answered = g[g["type"] == "answer"]
        out.append({
            "system": system,
            "questions": len(g),
            "parsed_%": 100 * a["parsed"].mean(),
            "intent_acc_%": 100 * a["intent_ok"].mean(),
            "slot_exact_%": 100 * a["exact"].mean(),
            "slot_acc_%": 100 * a["slots_right"].sum() / max(a["slots_total"].sum(), 1),
            "fact_check_pass_%": 100 * answered["verified"].mean() if len(answered) else float("nan"),
            "refusals_ok": f"{int(g['refused_ok'].sum())}/{int((g['category'] == 'refuse').sum())}",
            "llm_fallbacks": int(g["fallback"].sum()),
            "median_s": g["seconds"].median(),
        })
    return pd.DataFrame(out).round(1)


def by_intent(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["category"] != "refuse"].assign(exact=lambda d: _b(d["exact"]))
    return (a.groupby(["category", "system"], sort=False)["exact"].mean().mul(100).round(0)
            .unstack("system").reindex(columns=list(dict.fromkeys(a["system"]))))


def _relevance_sheet(df: pd.DataFrame) -> None:
    """Answers to grade 1-5 by hand; grades already entered are kept on a rerun."""
    sheet = df[df["type"] == "answer"][["system", "id", "question", "answer"]].copy()
    sheet["relevance"] = pd.NA
    if RELEVANCE.exists():
        old = pd.read_csv(RELEVANCE)[["system", "id", "relevance"]].dropna()
        sheet = sheet.drop(columns="relevance").merge(old, on=["system", "id"], how="left")
    sheet.to_csv(RELEVANCE, index=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--systems", default=",".join(SYSTEMS), help=f"comma-separated; optional: {', '.join(OPTIONAL)}")
    ap.add_argument("--budget-min", type=float, default=45.0, help="time budget per system, minutes")
    args = ap.parse_args(argv)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    REPORTS.mkdir(exist_ok=True)
    df = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["system"])
    for system in systems:  # saved after each system, so a stuck model never loses the others
        new = run(system, budget_min=args.budget_min)
        order = list(dict.fromkeys([*df["system"], system]))
        df = pd.concat([df[df["system"] != system], new], ignore_index=True)
        df = df.sort_values("system", key=lambda c: c.map(order.index), kind="stable").reset_index(drop=True)
        df.to_csv(RESULTS, index=False)
    summary = summarise(df)
    summary.to_csv(SUMMARY, index=False)
    _relevance_sheet(df)
    print(summary.to_string(index=False))
    print(by_intent(df).to_string())


if __name__ == "__main__":
    main()
