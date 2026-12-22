"""Deterministic tools per intent -> facts F (T6.4, Algorithm 2 steps 3-4).

Each tool calls the API store (which calls the models), rounds every number to its display
precision, and returns `Facts`: the rows the writer may quote, the player names it may mention,
the top-3 SHAP drivers per player, and full tables for the UI.
Values are stored already rounded, so quoting `display` always passes the verifier.
"""
from __future__ import annotations

from src import data
from src.api import store
from src.nl.parser import Parsed
from src.nl.schema import Fact, Facts, Intent

DEFAULT_LIMIT = 5
DEFAULT_K = 5


# ---------------------------------------------------------------- formatting

def money(v: float | None) -> tuple[float, str] | None:
    """$ rounded to 0.1M (or 1K below $1M)."""
    if v is None:
        return None
    if abs(v) >= 1e6:
        r = round(v / 1e5) * 1e5
        return r, f"{'-' if r < 0 else ''}${abs(r) / 1e6:.1f}M"
    r = round(v / 1e3) * 1e3
    return r, f"{'-' if r < 0 else ''}${abs(r) / 1e3:.0f}K"


def pct(v: float | None, digits: int = 1) -> tuple[float, str] | None:
    """Share/probability rounded to `digits` decimals of a percent."""
    if v is None:
        return None
    r = round(v * 100, digits) / 100
    return r, f"{r * 100:.{digits}f}%"


def num(v: float | None, digits: int = 1) -> tuple[float, str] | None:
    if v is None:
        return None
    r = round(float(v), digits)
    return r, f"{r:.{digits}f}"


class _Builder:
    def __init__(self, parsed: Parsed):
        self.facts = Facts(intent=parsed.query.intent, understood=parsed.query.understood())

    def add(self, key: str, label: str, fmt: tuple[float, str] | None, unit: str,
            player: str | None = None, player_id: int | None = None) -> None:
        if fmt is None:
            return
        value, display = fmt
        self.facts.rows.append(Fact(key=key, label=label, value=value, unit=unit, display=display,
                                    player=player, player_id=player_id))

    def text(self, key: str, label: str, value: str | None, player: str | None = None) -> None:
        if value:
            self.facts.rows.append(Fact(key=key, label=label, value=value, unit="text", display=value, player=player))

    def name(self, n: str | None) -> None:
        if n and n not in self.facts.players:
            self.facts.players.append(n)

    def drivers(self, player: str, drivers: list[dict], tag: str) -> None:
        rounded = []
        for d in drivers:
            phi = num(d["phi"], 2 if tag != "salary" else 3)
            val = num(d["value"], 1)
            rounded.append({"group": d["group"], "value": val[0], "phi": phi[0]})
            self.add(f"driver:{player}:{tag}:{d['group']}:value", f"{d['group']} (feature value)", val, "num", player)
            self.add(f"driver:{player}:{tag}:{d['group']}:phi",
                     f"{d['group']} effect on {'salary share' if tag == 'salary' else 'prediction'}", phi, "num", player)
        self.facts.drivers[player] = rounded

    def card(self, c: dict, prefix: str = "") -> None:
        """Season card facts of one player."""
        n = c["name"]
        self.name(n)
        self.add(f"{n}.season", "season", (c["season"], c["season_str"]), "season", n, c["player_id"])
        self.text(f"{n}.team", "team", c.get("team"), n)
        a = c.get("age")  # whole years, as ages are usually given (23.9 -> 23)
        self.add(f"{n}.age", "age", None if a is None else (float(int(a)), str(int(a))), "num", n)
        self.add(f"{n}.ppg", "points per game this season", num(c.get("ppg"), 1), "num", n)
        self.add(f"{n}.mpg", "minutes per game this season", num(c.get("mpg"), 1), "num", n)
        self.add(f"{n}.bpm", "BPM this season", num(c.get("bpm"), 1), "bpm", n)
        self.add(f"{n}.salary", "salary this season", money(c.get("salary")), "usd", n)


# ---------------------------------------------------------------- tools

def _search(p: Parsed, b: _Builder) -> None:
    q = p.query
    res = store.search(position=q.position, age_min=q.age_min, age_max=q.age_max,
                       salary_min=q.salary_min_musd * 1e6 if q.salary_min_musd is not None else None,
                       salary_max=q.salary_max_musd * 1e6 if q.salary_max_musd is not None else None,
                       archetype=q.archetype, sort=q.rank_by or "value", limit=q.limit or DEFAULT_LIMIT,
                       season=q.season)
    b.add("count", "players found", (res["count"], str(res["count"])), "num")
    for rank, c in enumerate(res["players"], 1):
        n = c["name"]
        b.card(c)
        b.add(f"{n}.rank", "rank", (rank, str(rank)), "num", n)
        b.add(f"{n}.vi", "value index (league median = 1.0)", num(c["vi"], 2), "num", n)
        b.add(f"{n}.bpm_t2", "predicted BPM in two seasons", num(c["bpm_t2"], 1), "bpm", n)
        b.add(f"{n}.p_starter", "chance to be a starter in two seasons", pct(c["p_starter"], 0), "prob", n)
        b.add(f"{n}.fair_usd", "fair salary (today's cap)", money(c["fair_usd"]), "usd", n)
        b.add(f"{n}.gap_usd", "actual minus fair salary", money(c["gap_usd"]), "usd", n)
        b.text(f"{n}.archetype", "archetype", c.get("archetype"), n)
    b.facts.tables["players"] = res["players"]


def _similar(p: Parsed, b: _Builder) -> None:
    q = p.query
    res = store.similar(p.player_id, k=q.k or DEFAULT_K, season=q.season, cheaper=bool(q.cheaper_than))
    me = res["player"]
    b.card(me)
    b.text(f"{me['name']}.archetype", "archetype", res["archetype"]["archetype"], me["name"])
    for c in res["similar"]:
        b.card(c)
        b.add(f"{c['name']}.sim", "style similarity (0-1)", num(c["sim"], 2), "num", c["name"])
        b.text(f"{c['name']}.archetype", "archetype", c.get("archetype"), c["name"])
    b.facts.tables["similar"] = res["similar"]
    b.facts.tables["reference"] = [me]


def _potential(p: Parsed, b: _Builder) -> None:
    res = store.potential(p.player_id, p.query.season)
    n = p.player_name
    b.card(res["player"])
    b.add(f"{n}.bpm_t2", "predicted BPM in two seasons", num(res["bpm_t2"], 1), "bpm", n)
    b.add(f"{n}.p_starter", "chance to be a starter in two seasons", pct(res["p_starter"], 0), "prob", n)
    b.drivers(n, res["drivers"], "potential")
    b.facts.tables["potential"] = [res]


def _salary(p: Parsed, b: _Builder) -> None:
    res = store.salary(p.player_id, p.query.season)
    n = p.player_name
    b.card(res["player"])
    b.add(f"{n}.fair_share", "fair salary, share of cap", pct(res["share"], 1), "share", n)
    b.add(f"{n}.fair_usd", "fair salary (today's cap)", money(res["usd"]), "usd", n)
    b.add(f"{n}.actual_usd", "actual salary (today's cap)", money(res["actual"]), "usd", n)
    b.add(f"{n}.gap_usd", "actual minus fair salary", money(res["gap"]), "usd", n)
    b.add("cap_now", "salary cap 2026-27", money(res["cap_now"]), "usd")
    if res["gap"] is not None:
        verdict = "overpaid" if res["gap"] > 0.1 * res["usd"] else "underpaid" if res["gap"] < -0.1 * res["usd"] else "fairly paid"
        b.text(f"{n}.pay_verdict", "pay vs fair salary", verdict, n)
    b.drivers(n, res["drivers"], "salary")
    b.facts.tables["salary"] = [res]


def _simulate(p: Parsed, b: _Builder) -> None:
    q = p.query
    if p.player_id is not None:
        res = store.simulate(player_id=p.player_id)
        b.name(p.player_name)
    else:
        res = store.simulate(draft_pick=q.draft_pick, age=q.rookie_age)
        b.add("draft_pick", "draft pick", (q.draft_pick, str(q.draft_pick)), "num")
        if q.rookie_age is not None:
            b.add("rookie_age", "age at draft", num(q.rookie_age, 1), "num")
    for y in res["years"]:
        k = f"year{y['year']}"
        b.add(f"{k}.year", "career year", (y["year"], str(y["year"])), "num")
        b.add(f"{k}.bpm_p10", f"year {y['year']} BPM, bad scenario (P10)", num(y["bpm_p10"], 1), "bpm")
        b.add(f"{k}.bpm_p50", f"year {y['year']} BPM, typical (P50)", num(y["bpm_p50"], 1), "bpm")
        b.add(f"{k}.bpm_p90", f"year {y['year']} BPM, best scenario (P90)", num(y["bpm_p90"], 1), "bpm")
        b.add(f"{k}.min_p50", f"year {y['year']} minutes, typical", num(y["min_p50"], 0), "num")
        b.add(f"{k}.fair_usd", f"year {y['year']} fair salary", money(y["fair_usd"]), "usd")
    b.add("value_per_dollar", "typical value per dollar (1.0 = league median)", num(res["value_per_dollar"], 2), "num")
    b.add("share_below_repl_y3", "share of analogs below replacement in year 3", pct(res["share_below_repl_y3"], 0), "share")
    b.add("n_analogs", "number of analogs", (len(res["analogs"]), str(len(res["analogs"]))), "num")
    b.text("verdict", "verdict", res["verdict"])
    for a in res["analogs"][:5]:
        b.name(a.get("name"))
        b.add(f"{a.get('name')}.draft_year", "analog draft year", (a["draft_year"], str(a["draft_year"])), "num", a.get("name"))
    b.facts.tables["years"] = res["years"]
    b.facts.tables["analogs"] = res["analogs"]


def _contract(p: Parsed, b: _Builder) -> None:
    q = p.query
    cid = None
    if q.contract_season is not None:
        c = data.contracts()
        hit = c[(c["player_id"] == p.player_id) & (c["sign_season"] == q.contract_season)]
        # contract ids are strings like "1627732_2020"; int() would read the "_" as a digit separator
        cid = str(hit.iloc[0]["contract_id"]) if not hit.empty else None
    res = store.contract(p.player_id, cid)
    n = p.player_name
    b.name(n)
    b.add(f"{n}.sign_season", "contract signed", (res["sign_season"], f"{res['sign_season']}-{(res['sign_season'] + 1) % 100:02d}"), "season", n)
    b.text(f"{n}.contract_type", "contract type", res["type"], n)
    # P2 (2026-12-22): the ratio is league-wide $ per win share; the verdict compares the deal with
    # contracts of the same salary tier, so the ratio alone does not decide the verdict
    b.add(f"{n}.ratio", "value / pay ratio (league-wide $ per win share; 1 = paid exactly for production)",
          num(res["ratio"], 2), "num", n)
    b.text(f"{n}.verdict", "verdict (vs contracts of the same salary tier)", res["verdict"], n)
    b.add(f"{n}.fair_share", "fair salary at signing, share of cap", pct(res["fair_share"], 1), "share", n)
    for s in res["seasons"]:
        k = f"{n}.{s['season']}"
        b.add(f"{k}.season", "season", (s["season"], f"{s['season']}-{(s['season'] + 1) % 100:02d}"), "season", n)
        b.add(f"{k}.salary", f"salary {s['season']}", money(s["salary"]), "usd", n)
        b.add(f"{k}.ws", f"win shares {s['season']}", num(s["ws"], 1), "num", n)
        b.add(f"{k}.bpm", f"BPM {s['season']}", num(s["bpm"], 1), "bpm", n)
    b.facts.tables["seasons"] = res["seasons"]
    b.facts.tables["contracts"] = res["contracts"]


def _explain(p: Parsed, b: _Builder) -> None:
    if p.query.model == "salary":
        _salary(p, b)
    else:
        _potential(p, b)


TOOLS = {Intent.search: _search, Intent.similar: _similar, Intent.potential: _potential, Intent.salary: _salary,
         Intent.simulate: _simulate, Intent.contract: _contract, Intent.explain: _explain}


def run(parsed: Parsed) -> Facts:
    """Facts F for a parsed question. Raises data.PlayerNotFound when the data has no such row."""
    b = _Builder(parsed)
    TOOLS[parsed.query.intent](parsed, b)
    return b.facts
