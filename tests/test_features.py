import numpy as np
import pandas as pd
import pytest

from src import data
from src import features as F
from src.config import PROCESSED
from src.models import m1_similarity as m1
from src.splits import masks

pytestmark = pytest.mark.skipif(not (PROCESSED / "player_seasons.parquet").exists() or not F.OUT.exists(),
                                reason="run python -m src.features first")

# Archetype ids in the committed features.parquet. M1 is trained on each machine: another platform can end in a
# slightly different KMeans solution, or number the same clusters differently, so compare names and allow a few
# players on a border to move (with other random seeds about 96-97% agreed).
COMMITTED_NAMES = ["Playmaking guard", "Primary scoring creator", "Perimeter scorer", "3-and-D wing", "Energy wing",
                   "Scoring big", "Stretch big", "Traditional big", "Rim-running big"]
MIN_AGREEMENT = 0.93

JOKIC, KLAY, DIRK, BRUNSON, HALIBURTON = 203999, 202691, 1717, 1628973, 1630169


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_parquet(F.OUT)


@pytest.fixture(scope="module")
def ps() -> pd.DataFrame:
    return data.player_seasons()


def archetype_agreement(stored: pd.DataFrame, ids) -> float:
    """Share of rows whose archetype name is the same in the committed file and for ids of the local M1."""
    committed = np.array(COMMITTED_NAMES)[stored["archetype"].astype(int)]
    local = np.array(list(m1.archetype_names().values()))[np.asarray(ids).astype(int)]
    return float((committed == local).mean())


def _row(df, pid, season):
    hit = df[(df["player_id"] == pid) & (df["season"] == season)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_key_unique_and_all_rows_kept(df, ps):
    assert not df.duplicated(F.KEY).any()
    both = df[F.KEY + ["train_eligible"]].merge(ps[F.KEY + ["train_eligible"]], on=F.KEY, suffixes=("", "_ps"))
    assert len(both) == len(df) == len(ps)
    assert (both["train_eligible"] == both["train_eligible_ps"]).all()


def test_file_is_up_to_date(df, ps):
    """The committed parquet equals a fresh build from player_seasons."""
    fresh = F.make_features(ps, data.players())
    assert list(fresh.columns) == list(df.columns)
    pd.testing.assert_frame_equal(df.drop(columns="archetype"), fresh.drop(columns="archetype"), check_dtype=False,
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    assert archetype_agreement(df, fresh["archetype"]) >= MIN_AGREEMENT


# BPM and minutes in t+2 read by hand from player_seasons; None: no row in t+2, or not finished yet
@pytest.mark.parametrize("pid, season, raw, min_t2, starter, status", [
    (JOKIC, 2021, 13.2, 2736.533333, 1, "observed"),     # 2023-24: 79 of 79 games started
    (JOKIC, 2023, 14.2, 2264.855, 1, "observed"),        # 2025-26, the last complete season
    (JOKIC, 2024, np.nan, None, np.nan, "not_observed_yet"),  # 2026-27 is running, though a live row exists
    (BRUNSON, 2018, 0.9, 1697.208333, 0, "observed"),    # 2020-21: 12 starts in 68 games
    (DIRK, 2016, -3.9, 795.14, 0, "observed"),           # 2018-19: 20 starts in 51 games
    (DIRK, 2017, -2.0, None, 0, "absent"),               # retired after 2018-19
    (KLAY, 2017, -2.0, None, 0, "absent_returned"),      # injured 2019-20 and 2020-21
    (KLAY, 2018, -2.0, None, 0, "absent_returned"),
    (KLAY, 2021, -0.4, 2284.168333, 1, "observed"),
])
def test_targets_hand_checked(df, pid, season, raw, min_t2, starter, status):
    r = _row(df, pid, season)
    assert r["target_status"] == status
    shrunk = raw if min_t2 is None else (raw * min_t2 - 2.0 * 250) / (min_t2 + 250)
    np.testing.assert_allclose([r["bpm_t2_raw"], r["bpm_t2"], r["starter_t2"]], [raw, shrunk, starter], atol=1e-6)


def test_bpm_target_shrunk_toward_replacement(df):
    d = df[df["bpm_t2"].notna()]
    absent = d["target_status"].str.startswith("absent")
    assert (d.loc[absent, ["bpm_t2", "bpm_t2_raw"]] == data.REPLACEMENT_BPM).all().all()
    to_raw, to_new = d["bpm_t2_raw"] + 2.0, d["bpm_t2"] + 2.0
    assert (to_new.abs() <= to_raw.abs() + 1e-6).all() and (to_raw * to_new >= -1e-6).all()


def test_shrink_bpm():
    assert F.shrink_bpm(8.0, 250) == pytest.approx(3.0)
    assert F.shrink_bpm(30.0, 0) == pytest.approx(data.REPLACEMENT_BPM)
    assert F.shrink_bpm(4.0, 1000, k=0) == pytest.approx(4.0)
    assert np.isnan(F.shrink_bpm(pd.Series([np.nan]), pd.Series([500.0]))).all()


def test_starter_threshold_scales_with_season_length():
    """36 games are enough in a 72-game season, 41 are needed in an 82-game season."""
    def one(target_season, games, gp, gs):
        t = pd.DataFrame({"player_id": 1, "season": [target_season - 2, target_season], "br_bpm": 0.0,
                          "br_gs": float(gs), "gp": gp, "min": 1000.0, "season_games": games})
        return F.targets(t)["starter_t2"].iloc[0]
    assert one(2020, 72.0, 36, 18) == 1
    assert one(2020, 72.0, 35, 35) == 0
    assert one(2022, 82.0, 40, 40) == 0
    assert one(2022, 82.0, 41, 20) == 0


def test_target_nan_only_where_documented(df):
    nan = df[F.TARGETS].isna()
    assert (nan["bpm_t2"] == nan["starter_t2"]).all()
    assert nan["bpm_t2"].equals(df["target_status"].isin(["not_observed_yet", "no_bref"]))
    assert ((df["season"] > F.LAST_COMPLETE_SEASON - 2) == (df["target_status"] == "not_observed_yet")).all()
    assert set(df["starter_t2"].dropna().unique()) == {0, 1}


def test_feature_groups(df):
    assert len(F.FEATURES) == len(set(F.FEATURES))
    assert list(df.columns) == F.META + F.FEATURES + F.TARGETS
    assert not set(F.FEATURES) & set(F.META + F.TARGETS)


def test_no_hustle(df):
    assert not [c for c in df.columns if "hustle" in c]
    assert not F.feature_table()["source"].str.contains("hustle").any()


def test_change_is_nan_without_previous_season(df):
    keys = set(zip(df["player_id"], df["season"]))
    has_prev = np.array([(p, s - 1) in keys for p, s in zip(df["player_id"], df["season"])])
    d = [c for c in F.FEATURES if c.startswith("d_") and c != "dbpm"]
    assert df.loc[~has_prev, d].isna().all().all()
    assert df.loc[has_prev, "d_mpg"].notna().all()
    assert np.isnan(_row(df, HALIBURTON, 2026)["d_bpm"])  # missed 2025-26
    assert _row(df, JOKIC, 2021)["d_bpm"] == pytest.approx(13.7 - 12.1)


def test_tracking_imputed_from_train_medians_only(df, ps):
    assert df[F.TRACKING].notna().all().all()
    raw = F.raw_features(ps, data.players())
    med = F.tracking_medians(raw, ps)
    outside = ~masks(ps, "m2")["train"] | ~ps["train_eligible"]
    shifted = raw.copy()
    shifted.loc[outside, F.TRACKING] += 100
    pd.testing.assert_frame_equal(med, F.tracking_medians(shifted, ps))
    for c in F.TRACKING:
        assert (df[f"{c}_missing"].to_numpy() == raw[c].isna().to_numpy()).all()
    r = df[(df["trk_pull_up_fg3_pct_missing"] == 1)].iloc[0]
    pos = ps.set_index(F.KEY).loc[(r["player_id"], r["season"]), "br_pos"]
    med = F.tracking_medians(raw, ps, as_of=int(r["season"]))
    assert r["trk_pull_up_fg3_pct"] == pytest.approx(med.loc[pos, "trk_pull_up_fg3_pct"])


def test_awards_and_archetype_filled(df):
    awards = ["all_star", "all_nba", "all_defense", "all_rookie"] + [c for c in F.FEATURES if c.endswith("_share")
                                                                      and not c.startswith("trk_")]
    assert len(awards) == 9 and df[awards].notna().all().all()
    assert _row(df, JOKIC, 2021)["all_nba"] == 3
    assert df["archetype"].isin(range(len(m1.archetype_names()))).all()
    assert set(df.loc[~df["awards_complete"], "season"]) == {2025, 2026}
