"""P1: draft-slot baseline product with retained P1 historical analog experiment.

The product-facing ``simulate`` serves the historical draft-slot baseline. Peers are
every pick within five slots of the full NBA draft list (``career_forecast.draft_list``),
including draftees who never played an NBA game (id ``nba_<NBA person id>``, scored as
replacement BPM with 0 minutes), whose year-three season was completed before draft
day: the as-of season itself is not yet played, so the last usable season is
``as_of - 1``. ``simulate_p1`` retains the draft-day analog model for
evaluation. P1 cannot use M1's career-space similarity for draft prospects because M1 needs
rookie-season outcomes. Instead, both player and profile requests rank analogs
only by draft-day age, pick, height, weight, wingspan, and position. A profile
has no rookie M2 forecast, so its analog BPM shift is zero. Analogs without a
season forecast also receive zero shift. P1 remains available for research but is
not the product default because it did not beat the slot baseline consistently.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON
from src.models import m2_potential, m3_salary, m4_value
from src.tools import career_forecast

IS_STUB = False
N_ANALOGS = 25
AGE_TOL, PICK_TOL = 1, 5
YEARS = 5
REPL_SHARE_MAX = 0.30
FULL_SEASON_MIN = 82 * 48


@lru_cache(maxsize=None)
def _draft_input_table() -> pd.DataFrame:
    """B-Ref draft records enriched with available pre-draft bio/combine inputs."""
    bref = data.bref_players().copy()
    player_cols = data.players()[["bref_id", "player_id", "position", "position_bref", "height_in",
                                  "weight_lb", "wingspan_in"]].drop_duplicates("bref_id").rename(columns={
                                      "position": "position_player", "position_bref": "position_bref_player",
                                      "height_in": "height_in_player", "weight_lb": "weight_lb_player"})
    combine = data.draft_combine()[["player_id", "draft_year", "height_w_shoes", "height_wo_shoes",
                                    "weight", "wingspan"]].dropna(subset=["player_id"])
    combine = (combine.sort_values("draft_year", na_position="last")
               .drop_duplicates("player_id", keep="first")
               .drop(columns="draft_year"))
    out = bref.merge(player_cols, on="bref_id", how="left", suffixes=("_bref", "_player"))
    out = out.merge(combine, on="player_id", how="left")
    out["draft_age"] = pd.to_numeric(out["draft_year"], errors="coerce") - pd.to_numeric(
        out["birth_year"], errors="coerce")
    out["height_in"] = (pd.to_numeric(out["height_w_shoes"], errors="coerce")
                        .combine_first(pd.to_numeric(out["height_wo_shoes"], errors="coerce"))
                        .combine_first(pd.to_numeric(out["height_in_player"], errors="coerce"))
                        .combine_first(pd.to_numeric(out["height_in"], errors="coerce")))
    out["weight_lb"] = (pd.to_numeric(out["weight"], errors="coerce")
                        .combine_first(pd.to_numeric(out["weight_lb_player"], errors="coerce"))
                        .combine_first(pd.to_numeric(out["weight_lb"], errors="coerce")))
    out["wingspan_in"] = (pd.to_numeric(out["wingspan"], errors="coerce")
                          .combine_first(pd.to_numeric(out["wingspan_in"], errors="coerce")))
    out["position"] = (out["position_player"].fillna("").replace("", np.nan)
                       .combine_first(out["position_bref_player"].fillna("").replace("", np.nan))
                       .combine_first(out["pos"].fillna("").replace("", np.nan)))
    return out[["bref_id", "draft_year", "draft_pick", "draft_age", "height_in", "weight_lb",
                "wingspan_in", "position", "player_id"]].drop_duplicates("bref_id")


@lru_cache(maxsize=None)
def _pool() -> pd.DataFrame:
    """Players drafted 2000 through LIVE_SEASON-5 with a full five-year window."""
    p = _draft_input_table()
    p = p[p["draft_pick"].notna() & p["draft_year"].between(2000, LIVE_SEASON - YEARS)]
    return p.dropna(subset=["draft_age", "draft_pick"])[
        ["bref_id", "draft_year", "draft_pick", "draft_age", "height_in", "weight_lb",
         "wingspan_in", "position", "player_id"]].reset_index(drop=True)


def _profile_from_inputs(pick: int, age: float, inputs: dict | None = None) -> dict:
    """Normalize optional draft-day inputs; unavailable physical fields stay missing."""
    inputs = inputs or {}
    position = next((inputs[key] for key in ("position", "position_bref", "pos")
                     if inputs.get(key) is not None and pd.notna(inputs.get(key)) and str(inputs.get(key)).strip()), None)
    return {"draft_pick": pick, "draft_age": age,
            "height_in": inputs.get("height_in"), "weight_lb": inputs.get("weight_lb"),
            "wingspan_in": inputs.get("wingspan_in"),
            "position": position}


def _select_analogs(pool: pd.DataFrame, pick: int, age: float, inputs: dict | None,
                    last_known_draft: int) -> pd.DataFrame:
    """Select the nearest draft-day profiles after the required age/pick filter."""
    candidates = pool[
        pool["draft_year"].le(int(last_known_draft))
        & ((pool["draft_age"] - float(age)).abs() <= AGE_TOL)
        & ((pool["draft_pick"] - int(pick)).abs() <= PICK_TOL)
    ].copy()
    if candidates.empty:
        return candidates
    target = _profile_from_inputs(int(pick), float(age), inputs)
    # Distance weights: age 1.0, pick 1.0, height 0.75, weight 0.5,
    # wingspan 0.75, position 0.5. Numeric differences are standardized by
    # the donor-pool standard deviation; missing dimensions are omitted per pair.
    numeric_weights = {"draft_age": 1.0, "draft_pick": 1.0, "height_in": 0.75,
                       "weight_lb": 0.5, "wingspan_in": 0.75}
    squared = np.zeros(len(candidates), dtype=float)
    total_weight = np.zeros(len(candidates), dtype=float)
    for col, weight in numeric_weights.items():
        target_value = pd.to_numeric(pd.Series([target[col]]), errors="coerce").iloc[0]
        values = pd.to_numeric(candidates[col], errors="coerce").to_numpy(float)
        if not np.isfinite(target_value):
            continue
        valid = np.isfinite(values)
        scale = float(pd.to_numeric(pool[col], errors="coerce").std(ddof=0))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        squared[valid] += weight * ((values[valid] - float(target_value)) / scale) ** 2
        total_weight[valid] += weight
    position = target["position"]
    if pd.notna(position) and str(position).strip():
        valid = candidates["position"].notna().to_numpy()
        mismatch = candidates["position"].fillna("").astype(str).str.upper().to_numpy() != str(position).upper()
        squared[valid] += 0.5 * mismatch[valid].astype(float)
        total_weight[valid] += 0.5
    candidates["_distance"] = np.sqrt(squared / np.maximum(total_weight, 1e-12))
    return candidates.sort_values(["_distance", "draft_year", "bref_id"],
                                  ascending=[True, False, True], kind="mergesort").head(N_ANALOGS).copy()


def _shift_played_bpm(bpm: float, minutes: float, shift: float) -> float:
    """Shift played analog outcomes only; absent/low-minute years stay at replacement."""
    try:
        bpm, minutes, shift = float(bpm), float(minutes), float(shift)
    except (TypeError, ValueError):
        return float(data.REPLACEMENT_BPM)
    if not np.isfinite(minutes) or minutes < 250 or not np.isfinite(bpm):
        return float(data.REPLACEMENT_BPM)
    return float(bpm + shift)


def _replacement_adjusted_bpm(bpm, minutes, row_exists: bool = True) -> float:
    """Use replacement BPM for a missing season row or a season under 250 minutes."""
    if not row_exists or pd.isna(minutes) or pd.isna(bpm):
        return float(data.REPLACEMENT_BPM)
    try:
        bpm, minutes = float(bpm), float(minutes)
    except (TypeError, ValueError):
        return float(data.REPLACEMENT_BPM)
    if not np.isfinite(minutes) or minutes < 250 or not np.isfinite(bpm):
        return float(data.REPLACEMENT_BPM)
    return bpm


NEVER_PLAYED_PREFIX = "nba_"  # peer id of a draftee with no NBA game: "nba_<NBA person id>"


@lru_cache(maxsize=1)
def _slot_history() -> pd.DataFrame:
    """Every NBA draft pick since 2000 with year-three BPM when recorded, plus row-presence status.

    Built from the full NBA draft list (career_forecast.draft_list(), which also matches picks to B-Ref ids),
    so draftees who never played in the NBA are included. They have no B-Ref id: their peer id is
    "nba_<NBA person id>" (stable, unique, never a B-Ref id) and, having no year-three row, they count as
    replacement BPM with zero minutes in every year. Pick numbers are the NBA's official ones."""
    draft = career_forecast.draft_list()
    peer_id = draft["bref_id"].where(draft["bref_id"].notna(),
                                     NEVER_PLAYED_PREFIX + draft["person_id"].astype(str))
    players = pd.DataFrame({"bref_id": peer_id.astype(str), "draft_year": draft["draft_year"].astype(int),
                            "draft_pick": draft["pick"].astype(int)}).drop_duplicates("bref_id")
    seasons = data.bref_season().drop_duplicates(["bref_id", "season"])
    year3 = seasons[["bref_id", "season", "bpm", "mp"]].copy()
    year3["draft_year"] = pd.to_numeric(year3["season"], errors="coerce") - 2
    year3["year3_row_exists"] = True
    history = players.merge(year3[["bref_id", "draft_year", "bpm", "mp", "year3_row_exists"]],
                            on=["bref_id", "draft_year"], how="left")
    history["year3_row_exists"] = history["year3_row_exists"].fillna(False).astype(bool)
    history["year3_bpm"] = [
        _replacement_adjusted_bpm(bpm, mp, row_exists)
        for bpm, mp, row_exists in zip(history["bpm"], history["mp"], history["year3_row_exists"])
    ]
    history["year3_minutes"] = np.where(
        history["year3_row_exists"], pd.to_numeric(history["mp"], errors="coerce").fillna(0), 0.0)
    return history[["bref_id", "draft_year", "draft_pick", "year3_bpm",
                    "year3_row_exists", "year3_minutes"]]


def _slot_interval(pick: int, as_of: int, history: pd.DataFrame) -> tuple[float, float] | None:
    """Historical draft-slot interval using only cohorts with five completed seasons by `as_of`."""
    percentiles = _slot_percentiles(pick, as_of, history)
    return None if percentiles is None else (percentiles[0], percentiles[2])


def _slot_percentiles(pick: int, as_of: int, history: pd.DataFrame) -> tuple[float, float, float] | None:
    """Return P10/P50/P90 for nearby slots using complete prior cohorts."""
    last_known_draft = min(LIVE_SEASON - YEARS, as_of - YEARS)
    peers = history[
        history["draft_year"].le(last_known_draft)
        & (history["draft_pick"] - pick).abs().le(PICK_TOL)
    ]
    if "year3_row_exists" in peers:
        peers = peers[peers["year3_row_exists"]]
    if peers.empty:
        return None
    low, median, high = np.percentile(peers["year3_bpm"].to_numpy(float), [10, 50, 90])
    return float(low), float(median), float(high)


def conformal_widening_factor(p10, p90, actual, coverage: float = 0.80) -> float:
    """Finite-sample split-conformal scale for symmetric intervals around their midpoint.

    Inputs are held-out earlier-cohort interval bounds and outcomes. The normalized
    nonconformity score is distance outside the interval divided by its half-width.
    Returns at least 1.0. Raises when there are too few valid calibration cases for
    the requested finite-sample quantile; callers should then report uncalibrated.
    """
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    lo, hi, y = np.broadcast_arrays(np.asarray(p10, float), np.asarray(p90, float), np.asarray(actual, float))
    valid = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y) & (hi > lo)
    if not valid.any():
        raise ValueError("no valid conformal calibration rows")
    half = (hi[valid] - lo[valid]) / 2
    center = (hi[valid] + lo[valid]) / 2
    scores = np.maximum(np.abs(y[valid] - center) - half, 0.0) / half
    rank = int(np.ceil((len(scores) + 1) * coverage))
    if rank > len(scores):
        raise ValueError("too few calibration rows for finite-sample conformal quantile")
    q = float(np.sort(scores)[rank - 1])
    return max(1.0, 1.0 + q)


@lru_cache(maxsize=1)
def _calibration_rows() -> pd.DataFrame:
    """Raw analog intervals and outcomes for historical draft cohorts.

    The interval for each cohort uses the same draft-input selection as P1.
    These are profile forecasts, so there is no target M2 forecast and no shift.
    Outcomes are replacement BPM when a player did not reach 250 minutes.
    """
    donors = _pool()
    targets = _draft_input_table().dropna(subset=["bref_id", "draft_year", "draft_pick", "draft_age"]).copy()
    targets["draft_year"] = targets["draft_year"].astype(int)
    targets["draft_pick"] = targets["draft_pick"].astype(int)
    targets = targets[
        targets["draft_year"].between(2000, LIVE_SEASON - 1)
        & targets["draft_pick"].between(1, 60)
    ].drop_duplicates("bref_id")

    season = data.bref_season().drop_duplicates(["bref_id", "season"]).set_index(["bref_id", "season"])

    records = []
    for target in targets.itertuples(index=False):
        cohort, pick, age, bid = int(target.draft_year), int(target.draft_pick), float(target.draft_age), str(target.bref_id)
        cand = _select_analogs(donors, pick, age, target._asdict(), min(LIVE_SEASON - YEARS, cohort - YEARS))
        if cand.empty:
            continue
        matrix = np.full((len(cand), YEARS), data.REPLACEMENT_BPM, dtype=float)
        for i, row in enumerate(cand.itertuples()):
            analog_id, analog_year = str(row.bref_id), int(row.draft_year)
            for k in range(YEARS):
                key = (analog_id, analog_year + k)
                if key in season.index:
                    outcome = season.loc[key]
                    if isinstance(outcome, pd.DataFrame):
                        outcome = outcome.iloc[0]
                    if pd.notna(outcome["mp"]) and float(outcome["mp"]) >= 250 and pd.notna(outcome["bpm"]):
                        matrix[i, k] = float(outcome["bpm"])
        for k in range(YEARS):
            key = (bid, cohort + k)
            actual = data.REPLACEMENT_BPM
            if key in season.index:
                outcome = season.loc[key]
                if isinstance(outcome, pd.DataFrame):
                    outcome = outcome.iloc[0]
                if pd.notna(outcome["mp"]) and float(outcome["mp"]) >= 250 and pd.notna(outcome["bpm"]):
                    actual = float(outcome["bpm"])
            low, high = np.percentile(matrix[:, k], [10, 90])
            records.append({"draft_year": cohort, "year": k + 1, "p10": float(low),
                            "p90": float(high), "actual": float(actual)})
    return pd.DataFrame(records, columns=["draft_year", "year", "p10", "p90", "actual"])


def _eligible_calibration_rows(rows: pd.DataFrame, as_of_year: int, year: int) -> pd.DataFrame:
    """Keep only horizon outcomes known at the requested date, from earlier cohorts."""
    return rows[(rows["year"] == int(year))
                & (rows["draft_year"] < int(as_of_year))
                & (rows["draft_year"] + rows["year"] <= int(as_of_year))]


@lru_cache(maxsize=32)
def _cached_calibration_factors(as_of_year: int) -> tuple[float, ...]:
    rows = _calibration_rows()
    factors = []
    for year in range(1, YEARS + 1):
        eligible = _eligible_calibration_rows(rows, as_of_year, year)
        try:
            factor = conformal_widening_factor(eligible["p10"], eligible["p90"], eligible["actual"], coverage=0.80)
        except ValueError:
            factor = 1.0
        factors.append(float(factor))
    return tuple(factors)


def calibrate_intervals(as_of_year: int | None = None) -> dict[int, float]:
    """Return cached conformal widening factors for horizons 1 through 5.

    Each horizon is fitted only from cohorts whose corresponding outcome was
    available by `as_of_year`; no cohort from that year or later is used.
    """
    as_of = int(LIVE_SEASON if as_of_year is None else as_of_year)
    return {year: factor for year, factor in enumerate(_cached_calibration_factors(as_of), start=1)}


@lru_cache(maxsize=1)
def _salary_share() -> dict[tuple[str, int], float]:
    mapping = data.bref_to_player_id()[["bref_id", "player_id"]]
    ps = data.player_seasons()[["player_id", "season", "salary_pct_cap"]].dropna(subset=["salary_pct_cap"])
    ps = ps.merge(mapping, on="player_id", how="inner")
    return {(str(b), int(s)): float(v) for b, s, v in
            zip(ps["bref_id"], ps["season"], ps["salary_pct_cap"])}


def _completed_through(as_of_year: int) -> int:
    """Last season completed on draft day of as_of_year (the as_of season itself is not played yet)."""
    return min(int(as_of_year) - 1, LIVE_SEASON - 1)


@lru_cache(maxsize=32)
def _league_vi_median(through: int = LIVE_SEASON - 1) -> float:
    """Pre-M3-era fallback normalizer, using the project value formula on actual salaries of the
    completed seasons up to `through` only."""
    ps = data.player_seasons().drop(columns=["bref_id"], errors="ignore")
    e = ps[ps["train_eligible"] & ps["salary_pct_cap"].notna() & (ps["season"] <= int(through))]
    raw = (e["br_bpm"].fillna(data.REPLACEMENT_BPM) - data.REPLACEMENT_BPM) * e["min_pct"] / e["salary_pct_cap"]
    value = float(np.nanmedian(raw))
    return value if np.isfinite(value) and abs(value) > 1e-12 else 1.0


def _rookie(player_id: int | None, profile: dict | None) -> tuple[int, float, pd.DataFrame | None, str | None]:
    """Return draft pick/age and optional rookie-season B-Ref row and ID."""
    if player_id is not None:
        p = data.players()
        hit = p[p["player_id"] == player_id]
        if hit.empty or pd.isna(hit.iloc[0]["draft_pick"]):
            raise data.PlayerNotFound((player_id, "draft"))
        r = hit.iloc[0]
        age = float(r["draft_year"] - r["birth_year"]) if pd.notna(r["birth_year"]) else 20.0
        bid = None if pd.isna(r.get("bref_id")) else str(r["bref_id"])
        b = data.bref_season()
        first = b[(b["bref_id"] == bid) & (b["season"] == r["draft_year"])] if bid else b.iloc[0:0]
        return int(r["draft_pick"]), age, (first if not first.empty else None), bid
    if not profile or "draft_pick" not in profile:
        raise ValueError("give player_id or a profile with at least draft_pick (and age)")
    return int(profile["draft_pick"]), float(profile.get("age", 20.0)), None, None


def _mapped_rows(keys: list[tuple[str, int]]) -> pd.DataFrame:
    """Player-season rows for B-Ref ID/year pairs with NBA player ID matches."""
    if not keys:
        return data.player_seasons().iloc[0:0].assign(bref_id=pd.Series(dtype=str))
    wanted = pd.DataFrame(keys, columns=["bref_id", "season"]).drop_duplicates()
    mapping = data.bref_to_player_id()[["bref_id", "player_id"]].drop_duplicates()
    ps = data.player_seasons().drop(columns=["bref_id"], errors="ignore")
    return wanted.merge(mapping, on="bref_id", how="inner").merge(ps, on=["player_id", "season"], how="inner")


def _forecast_map(keys: list[tuple[str, int]]) -> dict[tuple[str, int], float]:
    rows = _mapped_rows(keys)
    if rows.empty:
        return {}
    pred = m2_potential.predict_frame(rows)
    return {(str(b), int(s)): float(v) for b, s, v in zip(rows["bref_id"], rows["season"], pred["bpm_t2"])}


def _fair_share_map(keys: list[tuple[str, int]]) -> dict[tuple[str, int], float]:
    rows = _mapped_rows(keys)
    if rows.empty:
        return {}
    pred = m3_salary.predict_frame(rows)
    return {(str(b), int(s)): float(v) for b, s, v in zip(rows["bref_id"], rows["season"], pred["share_hat"])}


def _value_map(seasons: set[int]) -> dict[tuple[int, int], float]:
    values: dict[tuple[int, int], float] = {}
    for season in sorted(s for s in seasons if s >= int(data.player_seasons()["season"].min())):
        values.update(_m4_season_values(season))
    return values


@lru_cache(maxsize=32)
def _m4_season_values(season: int) -> dict[tuple[int, int], float]:
    table = m4_value.value_table(season)
    return {(int(pid), season): float(vi) for pid, vi in zip(table["player_id"], table["vi"])
            if np.isfinite(vi)}


def _simulate_raw(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Estimate five rookie seasons from 25 historical analogs and issue a TAKE verdict.

    `profile` is draft-day data: draft_pick, age, and any available combine attributes.
    Both input paths use the same draft-day analog selector. Only a known player
    forecast can shift played analog seasons; profile and forecast-missing analogs
    use zero shift.
    """
    pick, age, rookie_row, rookie_bid = _rookie(player_id, profile)
    pool = _pool()
    # Time-machine calls can pass as_of_year. Only analogs with five seasons
    # completed by that draft date are eligible, so later careers cannot leak in.
    as_of = int(profile.get("as_of_year", LIVE_SEASON)) if profile else LIVE_SEASON
    last_known_draft = min(LIVE_SEASON - YEARS, as_of - YEARS)
    inputs = dict(profile or {})
    if player_id is not None:
        hit = _draft_input_table().loc[lambda frame: frame["player_id"] == player_id]
        if hit.empty:
            hit = data.players().loc[lambda frame: frame["player_id"] == player_id]
        if not hit.empty:
            from_profile = {key: value for key, value in inputs.items()
                            if key in {"height_in", "weight_lb", "wingspan_in", "position", "position_bref", "pos"}
                            and value is not None and pd.notna(value)}
            inputs = {**hit.iloc[0].to_dict(), **from_profile}
    cand = _select_analogs(pool, pick, age, inputs, last_known_draft)

    bref = data.bref_season()
    cand = cand.reset_index(drop=True)
    if cand.empty:
        raise data.PlayerNotFound((player_id if player_id is not None else profile, "no analogs"))

    b = bref.set_index(["bref_id", "season"])[["bpm", "mp"]]
    share_actual = _salary_share()
    keys = [(str(bid), int(dy) + y) for bid, dy in zip(cand["bref_id"], cand["draft_year"])
            for y in range(YEARS)]
    analog_forecast = _forecast_map([(str(bid), int(dy)) for bid, dy in zip(cand["bref_id"], cand["draft_year"])])
    fair_share = _fair_share_map(keys)
    id_map = data.bref_to_player_id().drop_duplicates("bref_id").set_index("bref_id")["player_id"].to_dict()

    target_forecast = None
    if player_id is not None and rookie_row is not None and rookie_bid is not None:
        key = (rookie_bid, int(rookie_row.iloc[0]["season"]))
        target_forecast = _forecast_map([key]).get(key)

    n = len(cand)
    bpm = np.full((n, YEARS), data.REPLACEMENT_BPM, dtype=float)
    shifted_bpm = np.full_like(bpm, data.REPLACEMENT_BPM)
    minutes = np.zeros((n, YEARS), dtype=float)
    actual_share = np.full((n, YEARS), np.nan, dtype=float)
    fair_shares = np.full((n, YEARS), np.nan, dtype=float)
    analog_vi = np.full((n, YEARS), np.nan, dtype=float)
    for i, (bid, dy) in enumerate(zip(cand["bref_id"], cand["draft_year"])):
        bid, dy = str(bid), int(dy)
        a_forecast = analog_forecast.get((bid, dy))
        has_forecasts = (target_forecast is not None and a_forecast is not None
                         and np.isfinite(target_forecast) and np.isfinite(a_forecast))
        shift = float(target_forecast - a_forecast) if has_forecasts else 0.0
        for k in range(YEARS):
            s = dy + k
            key = (bid, s)
            if key in b.index:
                bp, mp = b.loc[key]
                if np.isscalar(mp) and pd.notna(mp):
                    minutes[i, k] = max(float(mp), 0.0)
                if minutes[i, k] >= 250 and pd.notna(bp):
                    bpm[i, k] = float(bp)
            shifted_bpm[i, k] = _shift_played_bpm(bpm[i, k], minutes[i, k], shift)
            actual_share[i, k] = share_actual.get(key, np.nan)
            fair_shares[i, k] = fair_share.get(key, actual_share[i, k])

    years = []
    vi_table = _value_map({int(dy) + k for dy in cand["draft_year"] for k in range(YEARS)})
    # Current M4 tables supply comparable value for mapped NBA seasons. Older seasons
    # use the same production/share formula, normalized to the league's historical median.
    for k in range(YEARS):
        p10, p50, p90 = np.percentile(shifted_bpm[:, k], [10, 50, 90])
        market_share = actual_share[:, k]
        fair_share_k = fair_shares[:, k]
        if not np.isfinite(fair_share_k).any():
            global_share = float(np.nanmedian(list(share_actual.values()))) if share_actual else 0.03
            fair_share_k = np.full(n, global_share if np.isfinite(global_share) else 0.03)
        else:
            fallback = float(np.nanmedian(fair_share_k))
            fair_share_k = np.where(np.isfinite(fair_share_k), fair_share_k, fallback)
        fair_share_k = np.clip(fair_share_k, 0.001, 0.55)
        if not np.isfinite(market_share).any():
            market_median = float(np.nanmedian(fair_share_k))
        else:
            market_median = float(np.nanmedian(market_share))
        fair_median = float(np.nanmedian(fair_share_k))
        m50 = float(np.median(minutes[:, k]))
        years.append({"year": k + 1, "bpm_p10": float(p10), "bpm_p50": float(p50), "bpm_p90": float(p90),
                      "min_p50": m50, "salary_share_p50": market_median,
                      "fair_usd": fair_median * data.cap_now()})

        raw_proxy = (shifted_bpm[:, k] - data.REPLACEMENT_BPM) * (minutes[:, k] / FULL_SEASON_MIN) / fair_share_k
        proxy = raw_proxy / _league_vi_median(_completed_through(as_of))
        for i, (bid, dy) in enumerate(zip(cand["bref_id"], cand["draft_year"])):
            player = id_map.get(bid)
            value = vi_table.get((int(player), int(dy) + k)) if player is not None else None
            if value is not None and np.isfinite(value):
                proxy[i] = value
        if np.isfinite(proxy).any():
            # Median normalized M4 value per season is the analog cohort's value/$.
            years[-1]["_value_per_dollar"] = float(np.nanmedian(proxy))

    vpd_values = [y.pop("_value_per_dollar") for y in years if "_value_per_dollar" in y]
    value_per_dollar = float(np.mean(vpd_values)) if vpd_values else 0.0
    below = float(np.mean(shifted_bpm[:, 2] <= data.REPLACEMENT_BPM))
    verdict = "TAKE" if value_per_dollar >= 1.0 and below < REPL_SHARE_MAX else "DON'T TAKE"
    return {"years": years, "value_per_dollar": value_per_dollar, "share_below_repl_y3": below,
            "verdict": verdict,
            "analogs": [{"bref_id": str(bid), "draft_year": int(dy)}
                        for bid, dy in zip(cand["bref_id"], cand["draft_year"])]}


def simulate_p1(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Run the retained 25-analog P1 forecast with date-safe interval calibration."""
    result = _simulate_raw(player_id=player_id, profile=profile)
    as_of = int(profile.get("as_of_year", LIVE_SEASON)) if profile else LIVE_SEASON
    factors = calibrate_intervals(as_of)
    for year in result["years"]:
        factor = factors[int(year["year"])]
        if factor > 1.0:
            center = (float(year["bpm_p10"]) + float(year["bpm_p90"])) / 2
            half = (float(year["bpm_p90"]) - float(year["bpm_p10"])) / 2 * factor
            year["bpm_p10"] = center - half
            year["bpm_p90"] = center + half
    return result


def _slot_peers(pick: int, as_of_year: int) -> pd.DataFrame:
    """Return every nearby draft record with a year-three outcome known as of the date.

    On draft day (June of as_of_year) the as_of season has not been played: the last completed season is
    as_of_year - 1."""
    history = _slot_history()
    completed_through = _completed_through(as_of_year)
    first_covered_year = int(pd.to_numeric(data.bref_season()["season"], errors="coerce").min())
    peers = history[
        history["draft_year"].le(int(as_of_year))
        & (history["draft_year"] + 2).between(first_covered_year, completed_through)
        & (history["draft_pick"] - int(pick)).abs().le(PICK_TOL)
    ][["bref_id", "draft_year", "draft_pick", "year3_bpm",
       "year3_row_exists", "year3_minutes"]].drop_duplicates("bref_id")
    return peers.sort_values(["draft_pick", "draft_year", "bref_id"],
                             ascending=[True, False, True]).reset_index(drop=True)


def _slot_peers_rows_only(pick: int, as_of_year: int) -> pd.DataFrame:
    """Reproduce the old row-only, five-completed-year peer selection for comparison."""
    last_known_draft = min(LIVE_SEASON - YEARS, int(as_of_year) - YEARS)
    history = _slot_history()
    return history[
        history["year3_row_exists"]
        & history["draft_year"].le(last_known_draft)
        & (history["draft_pick"] - int(pick)).abs().le(PICK_TOL)
    ][["bref_id", "draft_year", "draft_pick", "year3_bpm",
       "year3_row_exists", "year3_minutes"]].sort_values(
           ["draft_pick", "draft_year", "bref_id"], ascending=[True, False, True]
       ).reset_index(drop=True)


def _simulate_slot_baseline(player_id: int | None = None, profile: dict | None = None,
                            peers: pd.DataFrame | None = None) -> dict:
    """Build a slot-peer result; absent year-three players are replacement in every year."""
    pick, _, _, _ = _rookie(player_id, profile)
    as_of = int(profile.get("as_of_year", LIVE_SEASON)) if profile else LIVE_SEASON
    peers = _slot_peers(pick, as_of) if peers is None else peers.copy()
    if peers.empty:
        raise data.PlayerNotFound((player_id if player_id is not None else profile,
                                   "no completed slot peers"))

    peer_ids = peers["bref_id"].astype(str).tolist()
    peer_years = peers["draft_year"].astype(int).tolist()
    n = len(peers)
    bpm = np.full((n, YEARS), data.REPLACEMENT_BPM, dtype=float)
    minutes = np.zeros((n, YEARS), dtype=float)
    market_shares = np.full((n, YEARS), np.nan, dtype=float)
    fair_shares = np.full((n, YEARS), np.nan, dtype=float)
    bref = data.bref_season().drop_duplicates(["bref_id", "season"]).set_index(["bref_id", "season"])
    actual_share = _salary_share()
    year3_row_exists = (peers["year3_row_exists"].fillna(False).to_numpy(bool)
                        if "year3_row_exists" in peers else np.ones(n, dtype=bool))
    known_outcomes = np.ones((n, YEARS), dtype=bool)
    completed_through = _completed_through(as_of)
    keys = [(bid, draft + year) for i, (bid, draft) in enumerate(zip(peer_ids, peer_years))
            if year3_row_exists[i] for year in range(YEARS) if draft + year <= completed_through]
    fair_share = _fair_share_map(keys)
    id_map = data.bref_to_player_id().drop_duplicates("bref_id").set_index("bref_id")["player_id"].to_dict()

    for i, (bid, draft) in enumerate(zip(peer_ids, peer_years)):
        if not year3_row_exists[i]:
            # No year-three row means this draft record is a bust for all five horizons.
            continue
        for year in range(YEARS):
            season = draft + year
            if season > completed_through:
                known_outcomes[i, year] = False
                continue
            key = (bid, season)
            if key in bref.index:
                row = bref.loc[key]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                mp = float(row["mp"]) if pd.notna(row["mp"]) else 0.0
                minutes[i, year] = max(mp, 0.0)
                bpm[i, year] = _replacement_adjusted_bpm(row["bpm"], mp, row_exists=True)
            market_shares[i, year] = actual_share.get(key, np.nan)
            fair_shares[i, year] = fair_share.get(key, market_shares[i, year])

    completed_seasons = {
        draft + year for i, draft in enumerate(peer_years) if year3_row_exists[i]
        for year in range(YEARS) if draft + year <= completed_through
    }
    value_map = _value_map(completed_seasons)
    years = []
    vpd_values = []
    league_median = _league_vi_median(completed_through)
    for year in range(YEARS):
        eligible = known_outcomes[:, year]
        if not eligible.any():
            eligible = np.ones(n, dtype=bool)
        horizon_bpm = bpm[eligible, year]
        p10, p50, p90 = np.percentile(horizon_bpm, [10, 50, 90])
        fair_row = fair_shares[eligible, year]
        if not np.isfinite(fair_row).any():
            all_fair = fair_shares[eligible]
            fallback = float(np.nanmedian(all_fair)) if np.isfinite(all_fair).any() else 0.03
            fair_row = np.full(int(eligible.sum()), fallback)
        else:
            fallback = float(np.nanmedian(fair_row))
            fair_row = np.where(np.isfinite(fair_row), fair_row, fallback)
        fair_row = np.clip(fair_row, 0.001, 0.55)
        share_row = market_shares[eligible, year]
        salary_share_p50 = (float(np.nanmedian(share_row)) if np.isfinite(share_row).any()
                            else float(np.median(fair_row)))
        fair_usd = float(np.median(fair_row) * data.cap_now())
        min_p50 = float(np.median(minutes[eligible, year]))
        years.append({"year": year + 1, "bpm_p10": float(p10), "bpm_p50": float(p50),
                      "bpm_p90": float(p90), "min_p50": min_p50,
                      "salary_share_p50": salary_share_p50, "fair_usd": fair_usd})

        raw_proxy = ((horizon_bpm - data.REPLACEMENT_BPM)
                     * (minutes[eligible, year] / FULL_SEASON_MIN) / fair_row)
        proxy = raw_proxy / league_median
        for out_i, i in enumerate(np.flatnonzero(eligible)):
            if not year3_row_exists[i]:
                continue
            bid, draft = peer_ids[i], peer_years[i]
            player = id_map.get(bid)
            vi = value_map.get((int(player), draft + year)) if player is not None else None
            if vi is not None and np.isfinite(vi):
                proxy[out_i] = vi
        if np.isfinite(proxy).any():
            vpd_values.append(float(np.nanmedian(proxy)))

    value_per_dollar = float(np.mean(vpd_values)) if vpd_values else 0.0
    share_below = float(np.mean(bpm[:, 2] <= data.REPLACEMENT_BPM))
    verdict = "TAKE" if value_per_dollar >= 1.0 and share_below < REPL_SHARE_MAX else "DON'T TAKE"
    return {"years": years, "value_per_dollar": value_per_dollar,
            "share_below_repl_y3": share_below, "verdict": verdict,
            "analogs": [{"bref_id": bid, "draft_year": draft}
                        for bid, draft in zip(peer_ids, peer_years)]}


def _simulate_slot_rows_only(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Old row-only five-year slot version, retained to quantify survivorship bias."""
    pick, _, _, _ = _rookie(player_id, profile)
    as_of = int(profile.get("as_of_year", LIVE_SEASON)) if profile else LIVE_SEASON
    return _simulate_slot_baseline(player_id, profile, _slot_peers_rows_only(pick, as_of))


def simulate(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Return the draft-slot baseline product forecast with the established schema."""
    return _simulate_slot_baseline(player_id=player_id, profile=profile)
