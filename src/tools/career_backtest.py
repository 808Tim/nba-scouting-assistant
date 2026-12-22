"""Career forecast, step 3: backtest of `career_forecast` on past as-of years. Owner: role A.

Split (by time only, chosen so tuning cannot look ahead):
- dev as-of years 2008-2010: truth up to 2015, used to tune k, the block weights and the analog base;
- final as-of years 2015-2020: truth up to 2025, run once with the frozen constants.
Every dev outcome (<= 2015) is known by the first final as-of year (2015), and no dev truth season is a
final input season it should not be: the dev and final as-of years do not overlap.

Backtest players: every B-Ref player with >= 250 minutes in season as_of. Inputs are B-Ref seasons
<= as_of only (player profile, pool, style space, baselines); the truth comes from the full trajectory
table and is joined only for scoring. Salary is not scored: M3 was trained on contracts of 2014-2020.

Baselines (same player profile, same pool, no data after as_of):
- (a) aging: current value + mean change from s to s+h of pool rows with |age diff| <= 1; for bpm_rule the
  change is taken on bpm_rule, so the -2.0 rule is applied in the same way; for the other stats only pool
  rows with >= 250 min at s+h count (like the truth they are scored on);
- (a-median), diagnostic added after the first final run: (a) with the median change instead of the mean, since
  the -2.0 rule puts a point mass in the truth that a median can hit and a mean cannot;
- (d), diagnostic added after the final run: -2.0 if the share of pool rows (|age diff| <= 1, same minutes
  group) still playing 250+ minutes at s+h is below 50%, else the current BPM + the aging change among those
  who played 250+ minutes (`d_bpm_rule`); `d_alt_bpm_rule` uses the bpm_rule change of (a) instead;
- (b) persistence: current value unchanged;
- (c) p_in_league: survival rate of pool rows with |age diff| <= 1, and the same within the player's
  minutes-share group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import data
from src.config import ARTIFACTS
from src.tools import career_forecast as cf

DEV_YEARS = [2008, 2009, 2010]
FINAL_YEARS = [2015, 2016, 2017, 2018, 2019, 2020]
K_GRID = [20, 30, 50]
WEIGHT_GRID = [{"style": s, "bpm": b, "minutes": m} for s in (0.5, 1.0, 2.0) for b in (0.5, 1.0, 2.0)
               for m in (0.5, 1.0, 2.0)]
BLEND_GRID = [False, True]
MIN_BINS = [0.0, 0.2, 0.4, np.inf]  # minutes share groups for baseline (c)
MIN_GROUP_ROWS = 20
STATS = list(cf.SHOWN)  # bpm (conditional), mpg, pts, ... scored on >= 250 min at as_of+h
N_BOOT = 2000
SEED = 0
H = range(1, cf.HORIZON + 1)
FINAL_ROWS = ARTIFACTS / "career_backtest" / "final_rows.parquet"


# ---------------------------------------------------------------- inputs (seasons <= as_of only)

def players(as_of: int, bref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Backtest players: >= 250 minutes in season as_of."""
    bref = data.bref_season() if bref is None else bref
    rows = bref[(bref["season"] == as_of) & (bref["mp"] >= cf.MIN_MP_BPM)]
    return rows[["bref_id", "season"]].sort_values("bref_id").reset_index(drop=True)


def profiles(as_of: int, keys: pd.DataFrame | None = None) -> pd.DataFrame:
    bref = data.bref_season()
    bref = bref[bref["season"] <= as_of]
    keys = players(as_of, bref) if keys is None else keys
    return cf.base_profiles(bref, keys, blend=True)


def neighbours(as_of: int, prof: pd.DataFrame, weights: dict, blend: bool, k: int) -> list[tuple]:
    """(idx, w, flags) per player, k nearest analogs."""
    eng = cf._engine(as_of, blend)
    d = cf.distances(cf.block_d2(eng, prof), weights)
    return [cf.select(eng, d[i], float(prof["age"].iat[i]), prof["bref_id"].iat[i], k) for i in range(len(prof))]


def predict(as_of: int, k: int = cf.K_ANALOGS, weights: dict | None = None, blend: bool = cf.ANALOG_BLEND,
            keys: pd.DataFrame | None = None, shown: tuple = tuple(cf.SHOWN)) -> pd.DataFrame:
    """Long table (player, h) of forecasts and baselines for one as-of year; no truth columns."""
    prof = profiles(as_of, keys)
    eng = cf._engine(as_of, blend)
    rows = []
    for i, (idx, w, flags) in enumerate(neighbours(as_of, prof, weights or cf.DEFAULT_WEIGHTS, blend, k)):
        p = prof.iloc[i]
        years, more = cf.aggregate(eng, p, idx, w, shown=shown)
        for y in years:
            r = {"bref_id": p["bref_id"], "as_of": as_of, "h": y["year"], "age": y["age"],
                 "p_in": y["p_in_league"], "n_survivors": y["n_survivors"], "flags": ",".join(flags + more)}
            for name in ("bpm_rule", *shown):
                q = y[name] or [np.nan] * 3
                for lab, v in zip(("p10", "p50", "p90"), q):
                    r[f"{name}_{lab}"] = v
            rows.append(r)
    out = pd.DataFrame(rows)
    return out.merge(baselines(as_of, prof), on=["bref_id", "h"], how="left")


def baselines(as_of: int, prof: pd.DataFrame) -> pd.DataFrame:
    """Baselines (a), (b), (c) per (player, h) from the same pool trajectories(<= as_of)."""
    pool = cf.trajectories(min(as_of, cf.LAST_KNOWN))
    pool = pool[pool["mp"] >= cf.MIN_MP_BPM]
    bref = data.bref_season()
    games = cf._season_games(bref[bref["season"] <= as_of])
    pool = pool.assign(min_share=pool["mp"] / (pool["season"].map(games) * 48))
    pool_group = np.digitize(pool["min_share"], MIN_BINS[1:-1])
    rows = []
    cache: dict[tuple, dict] = {}
    for p in prof.itertuples(index=False):
        group = int(np.digitize(p.min_share, MIN_BINS[1:-1]))
        key = (p.age, group)
        if key not in cache:
            near = (pool["age"] - p.age).abs().to_numpy() <= cf.AGE_WINDOW
            same = near & (pool_group == group)
            c = {}
            for h in H:
                sub = pool[near]
                c[("rule", h)] = (sub[f"bpm_rule_h{h}"] - sub["bpm"]).mean()
                c[("rule_med", h)] = (sub[f"bpm_rule_h{h}"] - sub["bpm"]).median()  # diagnostic, added post hoc
                reg = sub[sub[f"mp_h{h}"] >= cf.MIN_MP_BPM]
                for s in STATS:
                    col = cf.SHOWN[s]
                    c[(s, h)] = (reg[f"{col}_h{h}"] - reg[col]).mean()
                c[("age", h)] = sub[f"in_league_h{h}"].mean()
                c[("agemin", h)] = (pool.loc[same, f"in_league_h{h}"].mean() if same.sum() >= MIN_GROUP_ROWS
                                    else c[("age", h)])
                # diagnostic (d), added after the final run: share still playing 250+ min at s+h, age x minutes
                regular = pool[f"mp_h{h}"] >= cf.MIN_MP_BPM
                c[("reg_agemin", h)] = (regular[same].mean() if same.sum() >= MIN_GROUP_ROWS
                                        else regular[near].mean())
            cache[key] = c
        c = cache[key]
        for h in H:
            r = {"bref_id": p.bref_id, "h": h, "a_bpm_rule": p.bpm + c[("rule", h)], "b_bpm_rule": p.bpm,
                 "a_med_bpm_rule": p.bpm + c[("rule_med", h)],
                 "c_age": c[("age", h)], "c_agemin": c[("agemin", h)], "c_reg_agemin": c[("reg_agemin", h)]}
            out_d = c[("reg_agemin", h)] < 0.5
            r["d_bpm_rule"] = cf.REPLACEMENT_BPM if out_d else p.bpm + c[("bpm", h)]
            r["d_alt_bpm_rule"] = cf.REPLACEMENT_BPM if out_d else p.bpm + c[("rule", h)]
            for s in STATS:
                cur = getattr(p, cf.SHOWN[s])
                r[f"a_{s}"] = cur + c[(s, h)]
                r[f"b_{s}"] = cur
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- truth and scoring

def attach_truth(pred: pd.DataFrame) -> pd.DataFrame:
    """Join what really happened (full trajectory table, truth up to LIVE_SEASON - 1)."""
    t = cf.build(data.bref_season())
    long = []
    for h in H:
        part = t[["bref_id", "season"]].rename(columns={"season": "as_of"}).assign(h=h)
        part["y_in"] = t[f"in_league_h{h}"].to_numpy()
        part["y_mp"] = t[f"mp_h{h}"].to_numpy()
        part["y_bpm_rule"] = t[f"bpm_rule_h{h}"].to_numpy()
        for s in STATS:
            part[f"y_{s}"] = t[f"{cf.SHOWN[s]}_h{h}"].to_numpy()
        long.append(part)
    out = pred.merge(pd.concat(long), on=["bref_id", "as_of", "h"], how="left")
    assert out["y_in"].notna().all(), "truth must be known for every scored row"
    return out


def _cover(df: pd.DataFrame, name: str, y: str) -> pd.Series:
    return (df[f"{name}_p10"] <= df[y]) & (df[y] <= df[f"{name}_p90"])


def rule_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["y_bpm_rule"].notna()]
    rows = []
    for h, g in df.groupby("h"):
        y = g["y_bpm_rule"]
        rows.append({"h": h, "n": len(g), "mae_model": (g["bpm_rule_p50"] - y).abs().mean(),
                     "mae_aging": (g["a_bpm_rule"] - y).abs().mean(),
                     "mae_persist": (g["b_bpm_rule"] - y).abs().mean(),
                     "mae_aging_median": (g["a_med_bpm_rule"] - y).abs().mean(),
                     "coverage": _cover(g, "bpm_rule", "y_bpm_rule").mean(),
                     "width": (g["bpm_rule_p90"] - g["bpm_rule_p10"]).mean()})
    return pd.DataFrame(rows).set_index("h")


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    """Stats scored only on player-seasons with >= 250 min at as_of+h and a forecast triple."""
    rows = []
    for s in STATS:
        sub = df[(df["y_mp"] >= cf.MIN_MP_BPM) & df[f"{s}_p50"].notna() & df[f"y_{s}"].notna()]
        for h, g in sub.groupby("h"):
            y = g[f"y_{s}"]
            rows.append({"stat": s, "h": h, "n": len(g), "mae_model": (g[f"{s}_p50"] - y).abs().mean(),
                         "mae_aging": (g[f"a_{s}"] - y).abs().mean(),
                         "mae_persist": (g[f"b_{s}"] - y).abs().mean(),
                         "coverage": _cover(g, s, f"y_{s}").mean()})
    return pd.DataFrame(rows).set_index(["stat", "h"])


def brier_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in df.groupby("h"):
        y = g["y_in"]
        rows.append({"h": h, "n": len(g), "base_rate": y.mean(), "brier_model": ((g["p_in"] - y) ** 2).mean(),
                     "brier_age": ((g["c_age"] - y) ** 2).mean(),
                     "brier_age_min": ((g["c_agemin"] - y) ** 2).mean()})
    return pd.DataFrame(rows).set_index("h")


def calibration_table(df: pd.DataFrame, col: str = "p_in", bins=(0, .3, .5, .6, .7, .8, .9, .95, 1.0001)) -> pd.DataFrame:
    b = pd.cut(df[col], bins, right=False)
    return df.groupby(b, observed=True).agg(n=("y_in", "size"), mean_p=(col, "mean"),
                                            observed=("y_in", "mean")).round(3)


def bootstrap_gain(df: pd.DataFrame, err_model: pd.Series, err_base: pd.Series, n: int = N_BOOT,
                   seed: int = SEED) -> pd.DataFrame:
    """Gain = base error - model error, per h and as the mean over h; 95% interval from resampling
    players (bref_id) with replacement, since one player appears in several as-of years."""
    codes, uniq = pd.factorize(df["bref_id"])
    hs = sorted(df["h"].unique())
    diff = (err_base - err_model).to_numpy()
    sums = np.zeros((len(uniq), len(hs)))
    cnts = np.zeros_like(sums)
    for j, h in enumerate(hs):
        m = (df["h"] == h).to_numpy()
        np.add.at(sums[:, j], codes[m], diff[m])
        np.add.at(cnts[:, j], codes[m], 1)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)
    per_h = (draws @ sums) / (draws @ cnts)
    point = sums.sum(0) / cnts.sum(0)
    rows = [{"h": h, "gain": point[j], "lo": np.percentile(per_h[:, j], 2.5),
             "hi": np.percentile(per_h[:, j], 97.5)} for j, h in enumerate(hs)]
    mean = per_h.mean(1)
    rows.append({"h": "mean", "gain": point.mean(), "lo": np.percentile(mean, 2.5), "hi": np.percentile(mean, 97.5)})
    return pd.DataFrame(rows).set_index("h")


def run(years: list[int], **kw) -> pd.DataFrame:
    return attach_truth(pd.concat([predict(y, **kw) for y in years], ignore_index=True))


def d_check(df: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic baseline (d) vs the model on bpm_rule MAE per h, gains with 95% CIs by player."""
    r = df[df["y_bpm_rule"].notna()]
    err = (r["bpm_rule_p50"] - r["y_bpm_rule"]).abs()
    t = r.assign(e_m=err, e_a=(r["a_bpm_rule"] - r["y_bpm_rule"]).abs(),
                 e_d=(r["d_bpm_rule"] - r["y_bpm_rule"]).abs(), e_d2=(r["d_alt_bpm_rule"] - r["y_bpm_rule"]).abs(),
                 d_out=r["d_bpm_rule"] == cf.REPLACEMENT_BPM)
    out = t.groupby("h").agg(mae_model=("e_m", "mean"), mae_aging=("e_a", "mean"), mae_d=("e_d", "mean"),
                             mae_d_alt=("e_d2", "mean"), d_share_minus2=("d_out", "mean"))
    out.loc["mean"] = out.mean()
    out.index = out.index.astype(object)
    g_d = bootstrap_gain(r, err, t["e_d"]).add_prefix("gain_d_")
    g_d2 = bootstrap_gain(r, err, t["e_d2"]).add_prefix("gain_d_alt_")
    g_a = bootstrap_gain(r, err, t["e_a"])["gain"].rename("gain_a")
    out = out.join(g_d).join(g_d2).join(g_a)
    out["remaining_vs_d"] = out["gain_d_gain"] / out["gain_a"]
    return out


def final_rows(path=FINAL_ROWS) -> pd.DataFrame:
    """The final backtest rows, always recomputed from the frozen constants (a few seconds) and saved to
    artifacts/ (not in git), so a clean clone without the file works the same."""
    df = run(FINAL_YEARS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def median_check(df: pd.DataFrame) -> pd.DataFrame:
    """bpm_rule MAE of the model vs the aging baseline (a) with the mean and with the median change, and the
    share of the gain over (a) that remains against the median version (95% CIs by player)."""
    r = df[df["y_bpm_rule"].notna()]
    err = (r["bpm_rule_p50"] - r["y_bpm_rule"]).abs()
    g_mean = bootstrap_gain(r, err, (r["a_bpm_rule"] - r["y_bpm_rule"]).abs())
    g_med = bootstrap_gain(r, err, (r["a_med_bpm_rule"] - r["y_bpm_rule"]).abs())
    t = rule_table(df)[["mae_model", "mae_aging", "mae_aging_median"]]
    t.loc["mean"] = t.mean()
    t.index = t.index.astype(object)
    out = t.join(g_mean.add_prefix("gain_mean_")).join(g_med.add_prefix("gain_median_"))
    out["remaining"] = out["gain_median_gain"] / out["gain_mean_gain"]
    return out


# ---------------------------------------------------------------- tuning on dev only

def tune(years: list[int] = DEV_YEARS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean over h of the bpm_rule MAE on the dev years for every grid point, and the per-row
    absolute errors of every config (for the noise check). Only bpm_rule is aggregated."""
    if max(years) + cf.HORIZON > FINAL_YEARS[0]:
        raise ValueError("dev truth must be known by the first final as-of year")
    truth = attach_truth(pd.concat([predict(y, shown=()) for y in years], ignore_index=True))
    key = truth[["bref_id", "as_of", "h", "y_bpm_rule"]]
    results, errors = [], {}
    for blend in BLEND_GRID:
        for weights in WEIGHT_GRID:
            for y in years:
                prof = profiles(y)
                eng = cf._engine(y, blend)
                d = cf.distances(cf.block_d2(eng, prof), weights)
                for i in range(len(prof)):
                    idx, w, _ = cf.select(eng, d[i], float(prof["age"].iat[i]), prof["bref_id"].iat[i], max(K_GRID))
                    p = prof.iloc[i]
                    for k in K_GRID:
                        years_out, _ = cf.aggregate(eng, p, idx[:k], w[:k], shown=())
                        for yy in years_out:
                            errors.setdefault((blend, tuple(weights.values()), k), []).append(
                                (p["bref_id"], y, yy["year"], yy["bpm_rule"][1]))
    for cfg, rows in errors.items():
        e = pd.DataFrame(rows, columns=["bref_id", "as_of", "h", "p50"]).merge(key, on=["bref_id", "as_of", "h"])
        e = e[e["y_bpm_rule"].notna()]
        e["err"] = (e["p50"] - e["y_bpm_rule"]).abs()
        errors[cfg] = e
        blend, wv, k = cfg
        results.append({"blend": blend, "w_style": wv[0], "w_bpm": wv[1], "w_minutes": wv[2], "k": k,
                        "mae_mean_h": e.groupby("h")["err"].mean().mean()})
    return pd.DataFrame(results).sort_values("mae_mean_h").reset_index(drop=True), errors


def default_key() -> tuple:
    return (False, (1.0, 1.0, 1.0), 30)


def noise_check(errors: dict, best: tuple, default: tuple = None) -> pd.DataFrame:
    """Bootstrap-by-player interval of (default MAE - best MAE) on dev; gain within noise if lo <= 0."""
    default = default or default_key()
    a, b = errors[default], errors[best]
    m = a.merge(b, on=["bref_id", "as_of", "h"], suffixes=("_def", "_best"))
    return bootstrap_gain(m, m["err_best"], m["err_def"])


# ---------------------------------------------------------------- showcase and figures

def showcase_players(as_of: int = 2016, ages=(22, 27, 32), min_mp: int = 1500) -> pd.DataFrame:
    """Fixed rule: at each age, the player with the most minutes in season as_of (>= 1500 min)."""
    b = data.bref_season()
    b = b[(b["season"] == as_of) & (b["mp"] >= min_mp)]
    pick = [b[b["age"] == a].sort_values(["mp", "bref_id"], ascending=[False, True]).head(1) for a in ages]
    return pd.concat(pick)[["bref_id", "name_bref", "age", "mp", "bpm"]].reset_index(drop=True)


INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
C_MODEL, C_AGING, C_PERSIST = "#257de0", "#f47230", "#00b894"


def _axes(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def fig_mae(rule: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, c, lab in (("mae_model", C_MODEL, "analog forecast (P50)"), ("mae_aging", C_AGING, "(a) aging curve"),
                        ("mae_persist", C_PERSIST, "(b) unchanged")):
        ax.plot(rule.index, rule[col], color=c, lw=2, marker="o", ms=6)
        ax.annotate(lab, (rule.index[-1], rule[col].iat[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xticks(list(rule.index))
    ax.set_xlabel("years ahead (h)", color=INK2)
    ax.set_xlim(0.8, 6.3)
    _axes(ax, "MAE of bpm_rule")
    ax.set_title("BPM (-2.0 rule) error by horizon, final as-of years 2015-2020", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def fig_coverage(rule: pd.DataFrame, stats: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(0.75, 0.85, color="#f0f0f0", zorder=0)
    ax.text(1, 0.855, "target 75-85%", color=INK2, fontsize=8)
    cov = stats["coverage"].unstack("stat").mean(axis=1)
    for s, c, lab in ((rule["coverage"], C_MODEL, "bpm_rule"), (cov, C_AGING, "box stats (mean of 7)")):
        ax.plot(s.index, s, color=c, lw=2, marker="o", ms=6)
        ax.annotate(lab, (s.index[-1], s.iat[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)
    ax.set_xticks(list(rule.index))
    ax.set_xlim(0.8, 6.6)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("years ahead (h)", color=INK2)
    _axes(ax, "share inside P10-P90")
    ax.set_title("P10-P90 coverage by horizon, final as-of years", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def fig_calibration(df: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    for col, c, lab in (("p_in", C_MODEL, "analog forecast"), ("c_agemin", C_AGING, "(c) age x minutes")):
        t = calibration_table(df, col)
        ax.plot(t["mean_p"], t["observed"], color=c, lw=2, marker="o", ms=6, label=lab)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("predicted P(in league)", color=INK2)
    _axes(ax, "observed share in league")
    ax.set_title("Survival calibration, all h, final years", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def fig_showcase(df: pd.DataFrame, picks: pd.DataFrame, path):
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    axes = np.atleast_1d(plt.subplots(1, len(picks), figsize=(4 * len(picks), 4.2), sharey=True)[1])
    fig = axes[0].figure
    for ax, p in zip(axes, picks.itertuples()):
        g = df[(df["bref_id"] == p.bref_id) & (df["as_of"] == 2016)].sort_values("h")
        x = 2016 + g["h"]
        ax.fill_between(x, g["bpm_rule_p10"], g["bpm_rule_p90"], color=C_MODEL, alpha=0.18, lw=0,
                        label="forecast P10-P90")
        ax.plot(x, g["bpm_rule_p50"], color=C_MODEL, lw=2, label="forecast P50")
        ax.plot(x, g["y_bpm_rule"], color=INK, lw=0, marker="o", ms=7, label="actual")
        ax.plot([2016], [p.bpm], color=INK2, marker="s", ms=7, lw=0, label="2016-17 (input)")
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for xi, pi in zip(x, g["p_in"]):
            ax.text(xi, 0.03, f"P(in) {pi:.0%}", transform=tr, ha="center", fontsize=7, color=INK2)
        ax.set_title(f"{p.name_bref}, {int(p.age)} in 2016-17", color=INK, fontsize=10, loc="left")
        ax.set_xticks(range(2016, 2022))
        ax.set_xticklabels([f"{y % 100:02d}-{(y + 1) % 100:02d}" for y in range(2016, 2022)], fontsize=8)
        _axes(ax, "BPM (-2.0 rule)" if ax is axes[0] else "")
    axes[0].set_ylim(-4.5, 13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("2016 showcase: forecast made after 2016-17 vs what happened in 2017-18..2021-22",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    return fig
