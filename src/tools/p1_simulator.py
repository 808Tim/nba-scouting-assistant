"""P1: historical analog rookie-career simulator (T5.2, methodology Algorithm 1)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON
from src.models import m1_similarity, m2_potential, m3_salary, m4_value

IS_STUB = False
N_ANALOGS = 25
AGE_TOL, PICK_TOL = 1, 5
YEARS = 5
REPL_SHARE_MAX = 0.30
FULL_SEASON_MIN = 82 * 48


@lru_cache(maxsize=None)
def _pool() -> pd.DataFrame:
    """Players drafted 2000 through LIVE_SEASON-5 with a full five-year window."""
    bp = data.bref_players()
    p = bp[bp["draft_pick"].notna() & bp["draft_year"].between(2000, LIVE_SEASON - YEARS)].copy()
    p["draft_age"] = p["draft_year"] - p["birth_year"]
    return p.dropna(subset=["draft_age", "draft_pick"])[
        ["bref_id", "draft_year", "draft_pick", "draft_age"]].drop_duplicates("bref_id").reset_index(drop=True)


@lru_cache(maxsize=1)
def _slot_history() -> pd.DataFrame:
    """Year-three BPM outcomes for historical draft slots, with low-minute seasons replaced."""
    players = data.bref_players().dropna(subset=["draft_year", "draft_pick"])
    history = players[["bref_id", "draft_year", "draft_pick"]].merge(
        data.bref_season()[["bref_id", "season", "bpm", "mp"]], on="bref_id", how="inner")
    history = history[history["season"] == history["draft_year"] + 2].copy()
    usable = history["mp"].fillna(0).ge(250) & history["bpm"].notna()
    history["year3_bpm"] = np.where(usable, history["bpm"], data.REPLACEMENT_BPM)
    return history[["draft_year", "draft_pick", "year3_bpm"]]


def _slot_interval(pick: int, as_of: int, history: pd.DataFrame) -> tuple[float, float] | None:
    """Historical draft-slot interval using only cohorts with five completed seasons by `as_of`."""
    last_known_draft = min(LIVE_SEASON - YEARS, as_of - YEARS)
    peers = history[
        history["draft_year"].le(last_known_draft)
        & (history["draft_pick"] - pick).abs().le(PICK_TOL)
    ]
    if peers.empty:
        return None
    low, high = np.percentile(peers["year3_bpm"].to_numpy(float), [10, 90])
    return float(low), float(high)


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

    The interval for each cohort is made from the same age/pick analog selection
    used by P1. The M2 forecast shift is applied from the analog forecasts, and
    outcomes are replacement BPM when a player did not reach 250 minutes.
    """
    donors = _pool()
    targets = data.bref_players().dropna(subset=["bref_id", "draft_year", "draft_pick", "birth_year"]).copy()
    targets["draft_year"] = targets["draft_year"].astype(int)
    targets["draft_pick"] = targets["draft_pick"].astype(int)
    targets["draft_age"] = targets["draft_year"] - targets["birth_year"].astype(float)
    targets = targets[
        targets["draft_year"].between(2000, LIVE_SEASON - 1)
        & targets["draft_pick"].between(1, 60)
    ].drop_duplicates("bref_id")

    forecast_keys = [(str(row.bref_id), int(row.draft_year)) for row in donors.itertuples()]
    forecasts = _forecast_map(forecast_keys)
    season = data.bref_season().drop_duplicates(["bref_id", "season"]).set_index(["bref_id", "season"])

    records = []
    for target in targets.itertuples(index=False):
        cohort, pick, age, bid = int(target.draft_year), int(target.draft_pick), float(target.draft_age), str(target.bref_id)
        cand = donors[
            donors["draft_year"].le(min(LIVE_SEASON - YEARS, cohort - YEARS))
            & ((donors["draft_age"] - age).abs() <= AGE_TOL)
            & ((donors["draft_pick"] - pick).abs() <= PICK_TOL)
        ].copy()
        if cand.empty:
            continue
        cand = cand.assign(_pick_diff=(cand["draft_pick"] - pick).abs(),
                           _age_diff=(cand["draft_age"] - age).abs()).sort_values(
                               ["_pick_diff", "_age_diff", "draft_year"]).head(N_ANALOGS)
        analog_forecast = [forecasts.get((str(row.bref_id), int(row.draft_year))) for row in cand.itertuples()]
        known_forecasts = [value for value in analog_forecast if value is not None and np.isfinite(value)]
        target_forecast = float(np.median(known_forecasts)) if known_forecasts else None
        matrix = np.full((len(cand), YEARS), data.REPLACEMENT_BPM, dtype=float)
        for i, row in enumerate(cand.itertuples()):
            analog_id, analog_year = str(row.bref_id), int(row.draft_year)
            forecast = forecasts.get((analog_id, analog_year))
            shift = target_forecast - forecast if target_forecast is not None and forecast is not None else 0.0
            for k in range(YEARS):
                key = (analog_id, analog_year + k)
                if key in season.index:
                    outcome = season.loc[key]
                    if isinstance(outcome, pd.DataFrame):
                        outcome = outcome.iloc[0]
                    if pd.notna(outcome["mp"]) and float(outcome["mp"]) >= 250 and pd.notna(outcome["bpm"]):
                        matrix[i, k] = float(outcome["bpm"])
                matrix[i, k] += shift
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


@lru_cache(maxsize=1)
def _league_vi_median() -> float:
    """Pre-M3-era fallback normalizer, using the project value formula on actual salaries."""
    ps = data.player_seasons().drop(columns=["bref_id"], errors="ignore")
    e = ps[ps["train_eligible"] & ps["salary_pct_cap"].notna()]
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
    A real player_id can use that player's rookie season for M1/M2 matching.
    """
    pick, age, rookie_row, rookie_bid = _rookie(player_id, profile)
    pool = _pool()
    # Time-machine calls can pass as_of_year. Only analogs with five seasons
    # completed by that draft date are eligible, so later careers cannot leak in.
    as_of = int(profile.get("as_of_year", LIVE_SEASON)) if profile else LIVE_SEASON
    last_known_draft = min(LIVE_SEASON - YEARS, as_of - YEARS)
    pool = pool[pool["draft_year"] <= last_known_draft]
    cand = pool[((pool["draft_age"] - age).abs() <= AGE_TOL) &
                ((pool["draft_pick"] - pick).abs() <= PICK_TOL)].copy()
    if rookie_bid is not None:
        cand = cand[cand["bref_id"].astype(str) != rookie_bid]

    bref = data.bref_season()
    if rookie_row is not None and len(cand) > N_ANALOGS:
        firsts = cand.merge(bref, left_on=["bref_id", "draft_year"], right_on=["bref_id", "season"], how="inner")
        target_space = m1_similarity.career_space(rookie_row)
        if len(firsts) and target_space.size:
            dist = np.linalg.norm(m1_similarity.career_space(firsts) - target_space[0], axis=1)
            cand = firsts.assign(_distance=dist).nsmallest(N_ANALOGS, "_distance")[
                ["bref_id", "draft_year", "draft_pick", "draft_age"]]
    if len(cand) > N_ANALOGS:
        cand = cand.assign(_pick_diff=(cand["draft_pick"] - pick).abs(),
                           _age_diff=(cand["draft_age"] - age).abs()).sort_values(
                               ["_pick_diff", "_age_diff", "draft_year"]).head(N_ANALOGS)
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
    if target_forecast is None and analog_forecast:
        # A draft-day profile has no NBA season row for M2 yet. Center the M2
        # corrections on the comparable cohort's median forecast in that case.
        target_forecast = float(np.median(list(analog_forecast.values())))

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
        shift = (target_forecast - a_forecast) if target_forecast is not None and a_forecast is not None else 0.0
        for k in range(YEARS):
            s = dy + k
            key = (bid, s)
            if key in b.index:
                bp, mp = b.loc[key]
                if np.isscalar(mp) and pd.notna(mp):
                    minutes[i, k] = max(float(mp), 0.0)
                if minutes[i, k] >= 250 and pd.notna(bp):
                    bpm[i, k] = float(bp)
            shifted_bpm[i, k] = bpm[i, k] + shift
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
        proxy = raw_proxy / _league_vi_median()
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


def simulate(player_id: int | None = None, profile: dict | None = None) -> dict:
    """Estimate five rookie seasons, applying date-safe interval calibration."""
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
