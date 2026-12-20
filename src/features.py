"""Feature groups and targets (T3.1-T3.2). Owner: role A.

    python -m src.features        # builds data/processed/features.parquet and prints the report

One row per (player_id, season) of player_seasons: all rows are kept, including < 250 minutes and the
live season. Filter with `train_eligible` before training. Feed models only `FEATURES` (or the lists in
`FEATURE_GROUPS`, also used by SHAP): the file holds id, flag and target columns as well (`META`, `TARGETS`).

Targets (feature season t, target season t+2)
---------------------------------------------
- bpm_t2_raw = BPM in t+2 as published. bpm_t2, the value to train on, shrinks it toward replacement level:
  bpm_t2 = (bpm_t2_raw * min_t2 + REPLACEMENT_BPM * K) / (min_t2 + K), min_t2 = minutes in t+2 and
  K = SHRINK_MINUTES = 250, because BPM over a few minutes is mostly noise (raw range -31 to +30).
- "Left the league" = the player has no row in player_seasons for t+2, i.e. he played no NBA game in
  that season. Then bpm_t2 = bpm_t2_raw = data.REPLACEMENT_BPM (-2.0) and starter_t2 = 0.
- A player who misses the whole season t+2 but returns later (injury, a year abroad: Klay Thompson 2019-20)
  is treated the same way: he gave his team nothing in t+2, and this is all that is known at the end of
  t+2. Dropping him instead would need information from t+3 and later, which the most recent seasons do not
  have yet. `target_status` marks these rows "absent_returned" (all other leavers: "absent"), so a model can
  test the sensitivity to this choice. The mark itself comes from the future: never use it as a feature.
- A player who misses only t+1 but plays in t+2 gets his real t+2 values ("observed").
- t+2 later than the last complete season (live season - 1): all targets are NaN, status "not_observed_yet".
- If the t+2 row exists but has no B-Ref match, the targets are NaN, status "no_bref" (no such row now).
- starter_t2 = 1 if gs >= 0.5 * gp and gp >= 41 * season_games / 82 in t+2 (36 games in 2019-20, 2020-21).

Change from t-1
---------------
Deltas compare t with exactly t-1. Without a row in t-1 they are NaN: first season, the season after a gap
(the last season before the gap is not used: the change would span several years), and all of 2013-14, where
the data starts. They are not imputed.

Missing values
--------------
- Tracking (trk_): median of the player's position in that season (br_pos), plus `<feature>_missing`.
  Medians are fit on train_eligible rows of the m2 train range only, and for a row of season t only on the
  seasons <= t of that range: otherwise a 2013-14 row would contain information from up to 2018-19.
  A missing position uses the overall median.
- Awards: empty = no award = 0. The B-Ref source has no award votes or teams for 2025-26 yet, and the live
  season has no awards at all: there the 0 means "unknown", see the flag `awards_complete`.
- Undrafted: draft_pick = 61 (after the last pick) and undrafted = 1.
- Archetype: cluster id from M1 (names: m1_similarity.archetype_names()). It is a label, not a quantity: treat it
  as categorical. M1 is fitted on 2013-14 .. 2018-19 without any target, so ids of rows before 2018-19 come from
  clusters that also saw later train seasons (a deliberate exception to the rule above: one fixed
  set of archetypes serves all seasons, and no target information is used).
- Everything else stays NaN (wingspan without a combine measurement, accuracy with zero attempts, deltas):
  impute inside the model pipeline where the model needs it.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import data
from src.config import LIVE_SEASON, PROCESSED
from src.splits import masks

log = logging.getLogger(__name__)

OUT = PROCESSED / "features.parquet"
KEY = ["player_id", "season"]
LAST_COMPLETE_SEASON: int = LIVE_SEASON - 1
HORIZON = 2
UNDRAFTED_PICK = 61
SHRINK_MINUTES = 250  # K: weight of replacement level in bpm_t2, in minutes

ZONES = {"rim": "ra", "short_mid": "paint_nonra", "long_mid": "mid", "corner3": "c3", "above_break3": "ab3"}

# group -> {feature: source column(s) in player_seasons}
SOURCES: dict[str, dict[str, str]] = {
    "identity": {
        "age": "age_feb1",
        "height_in": "bio_height_inches",
        "weight_lb": "bio_weight",
        "wingspan_in": "players.wingspan_in",
        "wingspan_minus_height": "players.wingspan_in - bio_height_inches",
        "draft_pick": "draft_pick (61 if undrafted)",
        "undrafted": "draft_pick is missing",
        "years_in_league": "years_in_league",
    },
    "box_per100": {f"p100_{c}": f"p100_{c}" for c in
                   ["pts", "fga", "fg3_m", "fg3_a", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf"]},
    "efficiency_usage": {
        "ts_pct": "br_ts_percent",
        "efg_pct": "br_e_fg_percent",
        "ft_rate": "br_f_tr",
        "fg3a_rate": "br_x3p_ar",
        "ft_pct": "br_ft_percent",
        "fg3_pct": "br_x3p_percent",
        "usg_pct": "br_usg_percent",
        "ast_pct": "br_ast_percent",
        "reb_pct": "br_trb_percent",
        "tov_pct": "br_tov_percent",
    },
    "shot_profile": {
        **{f"{z}_freq": f"sz_{s}_fga / sum of the 5 zones" for z, s in ZONES.items()},
        **{f"{z}_fg_pct": f"sz_{s}_fg_pct (NaN if 0 attempts)" for z, s in ZONES.items()},
    },
    "tracking": {
        "trk_drives_p36": "pt_drives_drives * 36 / mpg",
        "trk_touches_p36": "pt_poss_touches * 36 / mpg",
        "trk_sec_per_touch": "pt_poss_avg_sec_per_touch",
        "trk_distance_p36": "pt_speed_dist_feet / 5280 * 36 / mpg",
        "trk_catch_shoot_share": "pt_cs_catch_shoot_fga / (fga / gp)",
        "trk_pull_up_share": "pt_pu_pull_up_fga / (fga / gp)",
        "trk_catch_shoot_fg3_pct": "pt_cs_catch_shoot_fg3_pct",
        "trk_pull_up_fg3_pct": "pt_pu_pull_up_fg3_pct",
    },
    "impact": {
        "bpm": "br_bpm", "obpm": "br_obpm", "dbpm": "br_dbpm", "vorp": "br_vorp", "ws_48": "br_ws_48",
        "on_net_rating": "onoff_on_net", "on_off_diff": "onoff_net_diff",
    },
    "availability": {
        "gp": "gp", "gs": "br_gs", "mpg": "mpg", "min_pct": "min_pct", "games_missed": "games_missed",
    },
    "change": {},  # filled below
    "context": {
        "team_net_rating": "team median of on/off: onoff_on_net, onoff_off_net, onoff_on_min, team_games",
        "archetype": "M1 cluster id (m1_similarity.assign)",
        "all_star": "br_all_star",
        "all_nba": "br_team_all_nba (1st=3, 2nd=2, 3rd=1)",
        "all_defense": "br_team_all_defense (1st=2, 2nd=1)",
        "all_rookie": "br_team_all_rookie (1st=2, 2nd=1)",
        "mvp_share": "br_share_nba_mvp",
        "dpoy_share": "br_share_nba_dpoy",
        "roy_share": "br_share_nba_roy",
        "smoy_share": "br_share_nba_smoy",
        "mip_share": "br_share_nba_mip",
    },
}
# rates only, not season totals: they stay comparable in shortened seasons and in the running live season
DELTA_OF = ["mpg", "min_pct", "usg_pct", "ts_pct", "efg_pct", "fg3a_rate", "ast_pct", "reb_pct", "tov_pct",
            "bpm", "obpm", "dbpm"]
SOURCES["change"] = {f"d_{c}": f"{c}(t) - {c}(t-1)" for c in DELTA_OF}

TRACKING: list[str] = list(SOURCES["tracking"])
SOURCES["tracking"] |= {f"{c}_missing": f"1 if {c} was imputed" for c in TRACKING}

FEATURE_GROUPS: dict[str, list[str]] = {g: list(cols) for g, cols in SOURCES.items()}
FEATURES: list[str] = [f for cols in FEATURE_GROUPS.values() for f in cols]
TARGETS = ["bpm_t2", "starter_t2", "bpm_t2_raw"]
META = KEY + ["player_name", "min", "train_eligible", "awards_complete", "target_status"]

_AWARD_TEAMS = {"all_nba": ("br_team_all_nba", {"1st": 3, "2nd": 2, "3rd": 1}),
                "all_defense": ("br_team_all_defense", {"1st": 2, "2nd": 1}),
                "all_rookie": ("br_team_all_rookie", {"1st": 2, "2nd": 1})}


def shrink_bpm(bpm, minutes, k: float = SHRINK_MINUTES):
    """BPM shrunk toward replacement level by minutes played: the scale of the bpm_t2 target.

    (bpm * minutes + REPLACEMENT_BPM * k) / (minutes + k), for numbers, arrays or Series; missing BPM stays NaN.
    Use it on current BPM before comparing or mixing it with bpm_t2 predictions (M2a baseline, M4)."""
    return (bpm * minutes + data.REPLACEMENT_BPM * k) / (minutes + k)


def feature_table() -> pd.DataFrame:
    """Feature name -> source column -> group."""
    return pd.DataFrame([(f, src, g) for g, cols in SOURCES.items() for f, src in cols.items()],
                        columns=["feature", "source", "group"])


def _team_net_rating(ps: pd.DataFrame) -> pd.Series:
    """Season net rating of the player's (last) team, from its players' on/off splits.

    On-court and off-court minutes together are the whole team season, so each one-team player gives an
    estimate of the team rating; the median over the team removes rounding noise. Players traded in the
    season are left out of the estimate and receive the rating of their last team.
    """
    one = ps[ps["team_count"] == 1]
    on = (one["onoff_on_min"] / (one["team_games"] * 48)).clip(0, 1)
    est = on * one["onoff_on_net"] + (1 - on) * one["onoff_off_net"]
    team = est.groupby([one["season"], one["team_id"]]).median()
    return pd.Series(team.reindex(pd.MultiIndex.from_frame(ps[["season", "team_id"]])).to_numpy(), index=ps.index)


def raw_features(ps: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """All features before tracking imputation. A row uses seasons t and t-1 only. Index as in `ps`."""
    out = pd.DataFrame(index=ps.index)

    out["age"] = ps["age_feb1"]
    out["height_in"] = ps["bio_height_inches"]
    out["weight_lb"] = pd.to_numeric(ps["bio_weight"], errors="coerce")
    out["wingspan_in"] = ps["player_id"].map(players.set_index("player_id")["wingspan_in"])
    out["wingspan_minus_height"] = out["wingspan_in"] - out["height_in"]
    out["draft_pick"] = ps["draft_pick"].fillna(UNDRAFTED_PICK)
    out["undrafted"] = ps["draft_pick"].isna().astype(int)
    out["years_in_league"] = ps["years_in_league"]

    for group in ("box_per100", "efficiency_usage", "impact", "availability"):  # plain copies
        for feat, src in SOURCES[group].items():
            out[feat] = ps[src]

    # a zone absent from the source table means zero attempts there
    att = pd.DataFrame({z: ps[f"sz_{s}_fga"] for z, s in ZONES.items()}).fillna(0)
    total = att.sum(axis=1).replace(0, np.nan)
    for z, s in ZONES.items():
        out[f"{z}_freq"] = att[z] / total
        out[f"{z}_fg_pct"] = ps[f"sz_{s}_fg_pct"].where(att[z] > 0)

    per36 = 36 / ps["mpg"].replace(0, np.nan)
    fga_pg = (ps["fga"] / ps["gp"]).replace(0, np.nan)
    out["trk_drives_p36"] = ps["pt_drives_drives"] * per36
    out["trk_touches_p36"] = ps["pt_poss_touches"] * per36
    out["trk_sec_per_touch"] = ps["pt_poss_avg_sec_per_touch"]
    out["trk_distance_p36"] = ps["pt_speed_dist_feet"] / 5280 * per36
    # tracking attempts are rounded to 0.1 per game, so a share can come out slightly above 1
    out["trk_catch_shoot_share"] = (ps["pt_cs_catch_shoot_fga"] / fga_pg).clip(upper=1)
    out["trk_pull_up_share"] = (ps["pt_pu_pull_up_fga"] / fga_pg).clip(upper=1)
    out["trk_catch_shoot_fg3_pct"] = ps["pt_cs_catch_shoot_fg3_pct"]
    out["trk_pull_up_fg3_pct"] = ps["pt_pu_pull_up_fg3_pct"]

    out["team_net_rating"] = _team_net_rating(ps)
    out["archetype"] = np.nan
    out["all_star"] = ps["br_all_star"].fillna(0)
    for feat, (src, score) in _AWARD_TEAMS.items():
        out[feat] = ps[src].map(score).fillna(0)
    for a in ("mvp", "dpoy", "roy", "smoy", "mip"):
        out[f"{a}_share"] = ps[f"br_share_nba_{a}"].fillna(0)

    cur = pd.concat([ps[KEY], out[DELTA_OF]], axis=1)
    prev = cur.assign(season=cur["season"] + 1)
    prev = ps[KEY].merge(prev, on=KEY, how="left", validate="one_to_one")
    for c in DELTA_OF:
        out[f"d_{c}"] = out[c] - prev[c].to_numpy()
    return out


def tracking_medians(raw: pd.DataFrame, ps: pd.DataFrame, as_of: int = LIVE_SEASON) -> pd.DataFrame:
    """Medians by position (row "ALL": overall), fit on the trainable rows of the m2 train range.

    Only seasons <= `as_of` are used; from the end of the train range on, the medians no longer change."""
    fit = masks(ps, "m2")["train"] & ps["train_eligible"] & (ps["season"] <= as_of)
    med = raw.loc[fit, TRACKING].groupby(ps.loc[fit, "br_pos"]).median()
    med.loc["ALL"] = raw.loc[fit, TRACKING].median()
    return med


def impute_tracking(raw: pd.DataFrame, ps: pd.DataFrame) -> pd.DataFrame:
    """Fill tracking gaps of each season t with the medians known at the end of t; add the indicators."""
    out = raw.copy()
    for c in TRACKING:
        out[f"{c}_missing"] = out[c].isna().astype(int)
    for t, rows in ps.groupby("season"):
        med = tracking_medians(raw, ps, as_of=int(t))
        pos = rows["br_pos"].where(rows["br_pos"].isin(med.index), "ALL")
        for c in TRACKING:
            out.loc[rows.index, c] = out.loc[rows.index, c].fillna(pos.map(med[c]))
    return out


def targets(ps: pd.DataFrame) -> pd.DataFrame:
    """bpm_t2, starter_t2, bpm_t2_raw, target_status (rules in the module docstring). Index as in `ps`."""
    fut = ps[KEY + ["br_bpm", "br_gs", "gp", "min", "season_games"]].copy()
    fut["season"] -= HORIZON
    m = ps[KEY].merge(fut, on=KEY, how="left", validate="one_to_one", indicator=True)

    known = m["season"] + HORIZON <= LAST_COMPLETE_SEASON
    present = m["_merge"] == "both"
    no_bref = present & (m["br_bpm"].isna() | m["br_gs"].isna())
    returned = m["player_id"].map(ps.groupby("player_id")["season"].max()) > m["season"] + HORIZON
    starter = (m["br_gs"] >= 0.5 * m["gp"]) & (m["gp"] >= 41 * m["season_games"] / 82)

    status = np.select([~known, no_bref, present, returned],
                       ["not_observed_yet", "no_bref", "observed", "absent_returned"], default="absent")
    has_target = known & ~no_bref
    repl = data.REPLACEMENT_BPM
    raw = m["br_bpm"].where(present, repl).where(has_target)
    shrunk = shrink_bpm(raw, m["min"])
    return pd.DataFrame({"bpm_t2": shrunk.where(present, raw).to_numpy(),
                         "starter_t2": starter.astype(float).where(has_target).to_numpy(),
                         "bpm_t2_raw": raw.to_numpy(), "target_status": status}, index=ps.index)


def make_features(ps: pd.DataFrame, players: pd.DataFrame, with_archetype: bool = True) -> pd.DataFrame:
    """Full table META + FEATURES + TARGETS, one row per row of `ps`.

    with_archetype=False leaves the archetype NaN: M1 itself is fitted on that table."""
    ps = ps.reset_index(drop=True)
    raw = raw_features(ps, players)
    feats = impute_tracking(raw, ps)
    if with_archetype:
        from src.models import m1_similarity  # M1 imports this module

        feats["archetype"] = m1_similarity.assign(feats)
    voted = ps.groupby("season")["br_share_nba_mvp"].transform("count") > 0
    out = pd.concat([ps[KEY + ["player_name", "min", "train_eligible"]], feats[FEATURES].astype(float),
                     targets(ps)], axis=1)
    out["awards_complete"] = voted
    return out[META + FEATURES + TARGETS]


def report(df: pd.DataFrame) -> str:
    miss = df[FEATURES].isna()
    elig = df["train_eligible"]
    groups = pd.DataFrame({g: {"features": len(c), "missing_all": miss[c].to_numpy().mean(),
                               "missing_eligible": miss.loc[elig, c].to_numpy().mean()}
                           for g, c in FEATURE_GROUPS.items()}).T
    groups["features"] = groups["features"].astype(int)
    cols = pd.DataFrame({"missing_all": miss.mean(), "missing_eligible": miss[elig].mean()})
    known = df["bpm_t2"].notna()
    seasons = pd.DataFrame({
        "rows": df.groupby("season").size(),
        "known_target": known.groupby(df["season"]).sum(),
        "known_eligible": (known & elig).groupby(df["season"]).sum(),
        "absent": (df["target_status"] == "absent").groupby(df["season"]).sum(),
        "absent_returned": (df["target_status"] == "absent_returned").groupby(df["season"]).sum(),
        "starter_rate_eligible": df[elig].groupby("season")["starter_t2"].mean(),
    })
    bpm = df.loc[elig & known, ["bpm_t2_raw", "bpm_t2", "target_status"]]
    q = [.01, .05, .25, .5, .75, .95, .99]
    played = bpm[bpm["target_status"] == "observed"].drop(columns="target_status").describe(percentiles=q)
    every = bpm.drop(columns="target_status").describe(percentiles=q)
    dist = pd.concat({"played in t+2": played, "with absent": every}, axis=1)
    return "\n\n".join([
        feature_table().to_string(index=False),
        f"{len(df)} rows, {len(FEATURES)} features\n" + groups.round(3).to_string(),
        "Features with missing values:\n" + cols[cols["missing_all"] > 0].round(3).to_string(),
        "Targets per feature season:\n" + seasons.round(3).to_string(),
        "BPM target, train_eligible rows:\n" + dist.round(2).to_string()])


def build() -> pd.DataFrame:
    df = make_features(data.player_seasons(), data.players())
    df.to_parquet(OUT, index=False)
    log.info("%s: %d rows x %d cols", OUT.name, *df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(report(build()))
