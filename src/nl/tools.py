"""Deterministic tools per intent -> facts F (T6.4, Algorithm 2 steps 3-4).

Each tool calls the API store (which calls the models), rounds every number to its display
precision, and returns `Facts`: the rows the writer may quote, the player names it may mention,
the top-3 SHAP drivers per player, and full tables for the UI.
Values are stored already rounded, so quoting `display` always passes the verifier.
"""
from __future__ import annotations

from src import data
from src.api import store
from src.tools import career_forecast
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
    r = round(float(v), digits) + 0.0  # + 0.0 turns -0.0 into 0.0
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

    def card(self, c: dict, prefix: str = "", focus: str | None = None) -> None:
        """Season card facts of one player. The stats follow his specialty: a defender is described by
        his defense, not by his points; a two-way player by both. `focus` ('defense' / 'offense', from a
        ranking) overrides it."""
        n = c["name"]
        self.name(n)
        self.add(f"{n}.season", "season", (c["season"], c["season_str"]), "season", n, c["player_id"])
        self.text(f"{n}.team", "team", c.get("team"), n)
        a = c.get("age")  # whole years, as ages are usually given (23.9 -> 23)
        self.add(f"{n}.age", "age", None if a is None else (float(int(a)), str(int(a))), "num", n)
        spec = c.get("specialty")
        if spec:
            self.text(f"{n}.specialty", "specialty", spec, n)
        show = focus or spec or "offense"  # no standout side: the usual box score
        if show in ("offense", "two-way"):
            self.add(f"{n}.ppg", "points per game this season", num(c.get("ppg"), 1), "num", n)
            self.add(f"{n}.apg", "assists per game this season", num(c.get("apg"), 1), "num", n)
            self.add(f"{n}.ts_pct", "true shooting this season", pct(c.get("ts_pct"), 1), "share", n)
        if show == "offense":
            usg = c.get("usg_pct")
            self.add(f"{n}.obpm", "offensive BPM this season", num(c.get("obpm"), 1), "bpm", n)
            self.add(f"{n}.usg_pct", "usage rate this season (share of team plays he finishes)",
                     None if usg is None else pct(usg / 100, 1), "share", n)
            self.add(f"{n}.fg3_pct", "three-point percentage this season", pct(c.get("fg3_pct"), 1), "share", n)
        if show in ("defense", "two-way"):
            self.add(f"{n}.dbpm", "defensive BPM this season", num(c.get("dbpm"), 1), "bpm", n)
            self.add(f"{n}.spg", "steals per game this season", num(c.get("spg"), 1), "num", n)
            self.add(f"{n}.bpg", "blocks per game this season", num(c.get("bpg"), 1), "num", n)
            self.add(f"{n}.deflections", "deflections per game this season", num(c.get("deflections_pg"), 1), "num", n)
        if show == "defense":
            self.add(f"{n}.contests", "contested shots per game this season", num(c.get("contests_pg"), 1), "num", n)
        self.add(f"{n}.rpg", "rebounds per game this season", num(c.get("rpg"), 1), "num", n)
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
        b.card(c, focus=q.rank_by if q.rank_by in ("defense", "offense") else None)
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


# role stats shown for each year of a career forecast, by the player's role (career_forecast._role)
ROLE_STATS = {
    "offensive": [("pts", "points per game"), ("reb", "rebounds per game"), ("ast", "assists per game")],
    "defensive": [("dbpm", "defensive BPM"), ("blk", "blocks per game"), ("stl", "steals per game"),
                  ("reb", "rebounds per game")],
}
# ... or, when the player has a specialty on his page, by that (two-way: both sides)
SPECIALTY_STATS = {
    "offense": ROLE_STATS["offensive"],
    "defense": ROLE_STATS["defensive"],
    "two-way": [("pts", "points per game"), ("ast", "assists per game"), ("reb", "rebounds per game"),
                ("dbpm", "defensive BPM"), ("stl", "steals per game"), ("blk", "blocks per game")],
}


def forecast_stats(res: dict) -> list[tuple[str, str]]:
    return SPECIALTY_STATS.get(res.get("specialty")) or ROLE_STATS[res["role"]]


FLAG_NOTES = {
    "age_cap": "no forecast past age 40: very few players stay in the league that long",
    "few_analogs": "few comparable players at his age, so the range is wide",
    "few_survivors": "in some years fewer than 5 comparable players still had a regular role",
    "low_minutes": "he has played few minutes, so his current numbers are noisy",
}


def season_fmt(s: int) -> tuple[int, str]:
    return s, f"{s}-{(s + 1) % 100:02d}"


def _simulate(p: Parsed, b: _Builder) -> None:
    """A player: his next five seasons (career forecast). A draft pick: what picks near it became."""
    if p.player_id is not None:
        _forecast(p, b)
    else:
        _pick(p, b)


def _forecast(p: Parsed, b: _Builder) -> None:
    res = store.forecast(p.player_id)
    n, cur, role = p.player_name, res["current"], res["role"]
    b.name(n)
    b.add(f"{n}.age", "current age", num(res["age_now"], 0), "num", n)
    b.text(f"{n}.archetype", "archetype", cur.get("archetype"), n)
    stats = forecast_stats(res)
    if res.get("specialty"):
        b.text(f"{n}.specialty", "specialty (decides which stats are shown)", res["specialty"], n)
    else:
        b.text(f"{n}.role", "role (decides which stats are shown)", role, n)
    b.add(f"{n}.now.bpm", "current BPM", num(cur["bpm"], 1), "bpm", n)
    b.add(f"{n}.now.mpg", "current minutes per game", num(cur["mpg"], 1), "num", n)
    for key, label in stats:
        b.add(f"{n}.now.{key}", f"current {label}", num(cur[key], 1), "num", n)
    b.add(f"{n}.fair_usd", "current fair salary", money(cur.get("salary_usd")), "usd", n)
    for f in res["flags"]:
        if f in FLAG_NOTES:
            b.text(f"note.{f}", "note", FLAG_NOTES[f])
    if "age_cap" in res["flags"]:  # the note quotes this age: the verifier needs it as a number
        cap = career_forecast.MAX_AGE
        b.add("max_age", "oldest age the forecast covers", (float(cap), str(cap)), "num")
    for y in res["years"]:
        k = f"y{y['year']}"
        b.add(f"{k}.season", f"year {y['year']} season", season_fmt(y["season"]), "season")
        b.add(f"{k}.age", f"year {y['year']} age", num(y["age"], 0), "num")
        b.add(f"{k}.p_in_league", f"year {y['year']} chance to still play in the NBA", pct(y["p_in_league"], 0), "prob")
        if not y.get("bpm"):  # too few comparable players still had a regular role: no stats that year
            b.text(f"{k}.no_stats", f"year {y['year']} stats", "too few comparable players still played a regular role")
            continue
        lo, mid, hi = y["bpm"]
        b.add(f"{k}.bpm_p10", f"year {y['year']} BPM, bad scenario (P10)", num(lo, 1), "bpm")
        b.add(f"{k}.bpm_p50", f"year {y['year']} BPM, typical (P50)", num(mid, 1), "bpm")
        b.add(f"{k}.bpm_p90", f"year {y['year']} BPM, best scenario (P90)", num(hi, 1), "bpm")
        b.add(f"{k}.mpg", f"year {y['year']} minutes per game, typical", num(y["mpg"][1], 1) if y.get("mpg") else None, "num")
        for key, label in stats:
            b.add(f"{k}.{key}", f"year {y['year']} {label}, typical", num(y[key][1], 1) if y.get(key) else None, "num")
        if y.get("salary_usd"):
            b.add(f"{k}.salary", f"year {y['year']} fair salary for the forecast play, typical (at today's cap)",
                  money(y["salary_usd"][1]), "usd")
    for a in res["analogs"][:5]:
        b.name(a["name"])
        b.add(f"{a['name']}.analog_season", "comparable season", season_fmt(a["season"]), "season", a["name"])
    b.facts.tables["forecast"] = [res]


def _pick(p: Parsed, b: _Builder) -> None:
    q = p.query
    res = store.pick(q.draft_pick)
    b.add("draft_pick", "draft pick", (q.draft_pick, str(q.draft_pick)), "num")
    if q.rookie_age is not None:
        b.text("note.age", "note", "the expectations depend on the pick only, not on the age")
    b.add("n_peers", "players drafted within 5 picks of it", (res["n_peers"], str(res["n_peers"])), "num")
    lo, hi = res["cohorts"]
    b.add("first_draft", "first draft used", (lo, str(lo)), "season")
    b.add("last_draft", "last draft used", (hi, str(hi)), "season")
    b.add("p_in_league_y3", "chance to still play in the NBA in year 3", pct(res["p_in_league_y3"], 0), "prob")
    b.add("p_rotation", "chance to be a rotation player in year 3 (41+ games, 15+ minutes)", pct(res["p_rotation"], 0), "prob")
    b.add("p_starter", "chance to be a starter in year 3", pct(res["p_starter"], 0), "prob")
    lo, mid, hi = res["bpm_y3"]
    b.add("bpm_y3_p10", "year 3 BPM, bad scenario (P10)", num(lo, 1), "bpm")
    b.add("bpm_y3_p50", "year 3 BPM, typical (P50)", num(mid, 1), "bpm")
    b.add("bpm_y3_p90", "year 3 BPM, best scenario (P90)", num(hi, 1), "bpm")
    if res.get("salary_share_y4_5"):
        cap = data.cap_now()
        lo, mid, hi = res["salary_share_y4_5"]
        b.add("salary_y4_5_p50", "typical salary in years 4-5 (at today's cap)", money(mid * cap), "usd")
        b.add("salary_y4_5_p90", "best-case salary in years 4-5 (P90, at today's cap)", money(hi * cap), "usd")
    for y in res.get("years", []):
        k = f"p{y['year']}"
        b.add(f"{k}.p_in_league", f"year {y['year']} chance to play in the NBA", pct(y["p_in_league"], 0), "prob")
        b.add(f"{k}.p_starter", f"year {y['year']} chance to be a starter", pct(y["p_starter"], 0), "prob")
        if y.get("bpm"):
            b.add(f"{k}.bpm_p50", f"year {y['year']} BPM if he plays 250+ minutes, typical", num(y["bpm"][1], 1), "bpm")
        if y.get("pts"):
            b.add(f"{k}.pts", f"year {y['year']} points per game if he plays, typical", num(y["pts"][1], 1), "num")
        if y.get("salary_usd"):
            b.add(f"{k}.salary", f"year {y['year']} salary, typical (at today's cap)", money(y["salary_usd"][1]), "usd")
    if "few_peers" in res["flags"]:
        b.text("note.few_peers", "note", "few comparable picks, so the numbers are rough")
    b.facts.tables["pick"] = [res]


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
    # P2: verdict = the spec thresholds on this ratio (B withdrew the salary-tier verdict on 2026-12-22)
    b.add(f"{n}.ratio", "value / pay ratio (league-wide $ per win share; >1.2 justified, <0.8 overpaid)",
          num(res["ratio"], 2), "num", n)
    b.text(f"{n}.verdict", "verdict", res["verdict"], n)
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
