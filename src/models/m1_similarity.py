"""M1: play-style archetypes and similar players (T4.1). Owner: role A.

    python -m src.models.m1_similarity     # fit, save a new version, print metrics

Style space: per-100 box, shot profile, tracking (without the `_missing` flags) and size from
src.features -> median imputation -> StandardScaler -> PCA (90% of variance). Size uses the wingspan
minus height difference, so a missing wingspan is imputed relative to the player's own height.
Archetypes are KMeans clusters in that space; `similar` ranks neighbours in the same space.

Everything is fitted on train_eligible rows of the m2 train range (2013-14 .. 2018-19) and then applied to
all rows, so players with < 250 minutes and the live season are searchable too. Profiles built on a few
minutes are noisy: so are their neighbours.

`career_space` is a separate, smaller space for P1: B-Ref box/advanced columns only (no tracking), fitted
on B-Ref seasons 2000-01 .. 2018-19, usable for any season from 2000-01.

Artifacts are not in git. If no version exists, the first call trains one; the fit is seeded.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import data
from src import features as F
from src.models import registry
from src.splits import masks

log = logging.getLogger(__name__)

IS_STUB = False
NAME = "m1"
SEED = 42
N_INIT = 20
PCA_VARIANCE = 0.90
K_RANGE = range(6, 15)
N_NEIGHBOURS = 10
MIN_CAREER_MINUTES = 250

STYLE_COLS: list[str] = (F.FEATURE_GROUPS["box_per100"] + F.FEATURE_GROUPS["shot_profile"] + F.TRACKING
                         + ["height_in", "weight_lb", "wingspan_minus_height"])

CAREER_COLS = ["pts_per_100_poss", "trb_per_100_poss", "ast_per_100_poss", "stl_per_100_poss",
               "blk_per_100_poss", "tov_per_100_poss", "x3pa_per_100_poss", "fta_per_100_poss",
               "orb_percent", "usg_percent", "ts_percent", "x3p_ar"]

# Name -> expected sign and strength of the standardised centroid. Each cluster gets the best matching
# name (one-to-one), so names stay attached to the right cluster if a refit reorders the clusters.
PROTOTYPES: dict[str, dict[str, float]] = {
    "Primary scoring creator": {"p100_pts": 1.7, "p100_fta": 1.3, "p100_ast": 1.5, "trk_drives_p36": 1.7,
                                "trk_pull_up_share": 1.4},
    "Playmaking guard": {"p100_pts": -0.4, "p100_ast": 1.4, "trk_sec_per_touch": 1.6, "trk_drives_p36": 1.2,
                         "height_in": -1.2},
    "Perimeter scorer": {"p100_pts": 0.3, "p100_fg3_a": 0.7, "trk_pull_up_share": 0.7, "rim_freq": -0.7,
                         "height_in": -0.5, "p100_oreb": -0.7},
    "3-and-D wing": {"p100_fga": -0.6, "corner3_freq": 1.5, "above_break3_freq": 1.0,
                     "trk_catch_shoot_share": 1.4, "p100_tov": -0.9},
    "Energy wing": {"p100_fga": -0.7, "p100_stl": 0.5, "rim_freq": 0.5, "corner3_freq": 0.5,
                    "long_mid_fg_pct": -0.7, "trk_distance_p36": 0.5},
    "Stretch big": {"p100_fg3_a": 0.6, "trk_catch_shoot_share": 1.1, "height_in": 0.9, "p100_dreb": 0.6,
                    "trk_sec_per_touch": -0.8},
    "Scoring big": {"p100_pts": 1.1, "p100_fta": 1.0, "p100_dreb": 1.2, "height_in": 0.9,
                    "trk_touches_p36": 0.5},
    "Traditional big": {"above_break3_fg_pct": -1.8, "trk_catch_shoot_fg3_pct": -1.9, "long_mid_freq": 0.8,
                        "p100_oreb": 1.2, "height_in": 1.0},
    "Rim-running big": {"rim_freq": 1.8, "p100_oreb": 1.8, "p100_blk": 1.5, "long_mid_freq": -0.9,
                        "p100_fg3_a": -1.4},
}


# ---------------------------------------------------------------- fitting (pure functions)

def _preprocessor() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("pca", PCA(PCA_VARIANCE, random_state=SEED))])


def _kmeans(z: np.ndarray, k: int, seed: int = SEED) -> KMeans:
    return KMeans(k, n_init=N_INIT, random_state=seed).fit(z)


def scan_k(z: np.ndarray, z_val: np.ndarray) -> pd.DataFrame:
    """Inertia and silhouette per k, KMeans against Ward."""
    rows = []
    for k in K_RANGE:
        km = _kmeans(z, k)
        ward = AgglomerativeClustering(k, linkage="ward").fit_predict(z)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(z, km.labels_),
                     "silhouette_val": silhouette_score(z_val, km.predict(z_val)),
                     "silhouette_ward": silhouette_score(z, ward),
                     "ari_kmeans_ward": adjusted_rand_score(km.labels_, ward)})
    return pd.DataFrame(rows).set_index("k")


def choose_k(scan: pd.DataFrame) -> tuple[int, int]:
    """(elbow, chosen k). Elbow: largest distance below the straight line from the first to the last inertia.
    Silhouette alone always prefers the smallest k here, so it only decides between the elbow and k +- 1."""
    inertia = scan["inertia"]
    line = np.interp(scan.index, [scan.index[0], scan.index[-1]], [inertia.iloc[0], inertia.iloc[-1]])
    elbow = int((line - inertia).idxmax())
    return elbow, int(scan.loc[elbow - 1: elbow + 1, "silhouette"].idxmax())


def _names(centroids: pd.DataFrame) -> list[str]:
    """One distinct name per centroid (rows; standardised style columns)."""
    fit = np.array([[(centroids[list(p)] - pd.Series(p)).pow(2).mean(axis=1).iloc[i] for p in PROTOTYPES.values()]
                    for i in range(len(centroids))])
    names = [""] * len(centroids)
    for i, j in zip(*linear_sum_assignment(fit)):
        names[i] = list(PROTOTYPES)[j]
    for i in [i for i, n in enumerate(names) if not n]:  # more clusters than prototypes
        base = list(PROTOTYPES)[int(fit[i].argmin())]
        names[i] = f"{base} {sum(n.startswith(base) for n in names) + 1}"
    return names


def fit_model(feats: pd.DataFrame, bref: pd.DataFrame) -> dict:
    """Fit both spaces and the clusters. Uses only the m2 train range of `feats` and B-Ref up to its end."""
    feats = feats.sort_values(["season", "player_id"], ignore_index=True)  # KMeans starts depend on the row order
    m = masks(feats, "m2")
    train = feats[m["train"] & feats["train_eligible"]]
    val = feats[m["val"] & feats["train_eligible"]]
    last = int(train["season"].max())

    pre = _preprocessor()
    z = pre.fit_transform(train[STYLE_COLS])
    scan = scan_k(z, pre.transform(val[STYLE_COLS])) if len(val) else None
    career_rows = bref[(bref["season"] <= last) & (bref["mp"] >= MIN_CAREER_MINUTES)]
    career = _preprocessor().fit(career_rows[CAREER_COLS].astype(float))
    return {"pre": pre, "career": career, "scan": scan, "z": z, "train": train,
            "fit_seasons": [int(train["season"].min()), last]}


def add_clusters(model: dict, k: int) -> dict:
    """KMeans with ids ordered from the smallest to the tallest archetype, plus names."""
    km = _kmeans(model["z"], k)
    scaled = pd.DataFrame(model["pre"][:2].transform(model["train"][STYLE_COLS]), columns=STYLE_COLS)
    centroids = scaled.groupby(km.labels_).mean()
    order = centroids["height_in"].sort_values().index.to_numpy()
    km.cluster_centers_ = km.cluster_centers_[order]
    km.labels_ = np.argsort(order)[km.labels_].astype(km.labels_.dtype)
    centroids = centroids.loc[order].reset_index(drop=True)
    return model | {"kmeans": km, "centroids": centroids, "names": _names(centroids), "k": k}


# ---------------------------------------------------------------- evaluation

def _top(z: np.ndarray, k: int = N_NEIGHBOURS) -> np.ndarray:
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    return np.argsort(-sim, axis=1, kind="stable")[:, :k]


def neighbour_stability(feats: pd.DataFrame, z: np.ndarray, pos: pd.Series, seasons: list[int]) -> dict:
    """Share of a player's top-10 neighbours in season t that are again in his top 10 in t+1.

    Pool for each pair (t, t+1): players trainable in both seasons. Baseline: neighbours = players of the
    same classic position; they are all tied, so the value is the expected overlap of random top 10s among them.
    """
    m1, base, chance = [], [], []
    for t in seasons:
        both = feats[feats["train_eligible"] & feats["season"].isin([t, t + 1])]
        idx = [both[both["season"] == s].reset_index().set_index("player_id")["index"] for s in (t, t + 1)]
        common = idx[0].index.intersection(idx[1].index)
        rows = [i.loc[common].to_numpy() for i in idx]
        tops = [_top(z[r]) for r in rows]
        m1 += [len(set(a) & set(b)) / N_NEIGHBOURS for a, b in zip(*tops)]
        n = len(common)
        chance += [N_NEIGHBOURS / (n - 1)] * n
        p = [pos.loc[r].to_numpy() for r in rows]
        for i in range(n):
            same = [np.flatnonzero((q == q[i]) & (np.arange(n) != i)) for q in p]
            prob = [min(1, N_NEIGHBOURS / max(len(s), 1)) for s in same]
            base.append(len(np.intersect1d(*same)) * prob[0] * prob[1] / N_NEIGHBOURS)
    return {"m1": float(np.mean(m1)), "positions": float(np.mean(base)), "random": float(np.mean(chance)),
            "player_pairs": len(m1)}


def evaluate(model: dict, feats: pd.DataFrame, pos: pd.Series) -> dict:
    """M1 against the 5 classic positions (B-Ref position of the season), on train and validation seasons.
    Test seasons (2021+) are not touched."""
    z = model["pre"].transform(feats[STYLE_COLS])
    labels = model["kmeans"].predict(z)
    m = masks(feats, "m2")
    out = {}
    for part in ("train", "val"):
        rows = np.flatnonzero(m[part] & feats["train_eligible"] & pos.notna())
        lo, hi = (int(f(feats["season"].iloc[rows])) for f in (min, max))
        out[part] = {"silhouette_m1": silhouette_score(z[rows], labels[rows]),
                     "silhouette_positions": silhouette_score(z[rows], pos.iloc[rows]),
                     "neighbours": neighbour_stability(feats, z, pos, list(range(lo, hi)))}
    k5 = _kmeans(model["z"], 5)  # silhouette falls with k: the like-for-like opponent of 5 positions
    out["silhouette_kmeans_k5_train"] = silhouette_score(model["z"], k5.labels_)
    out["seed_stability_ari"] = float(np.mean([adjusted_rand_score(
        model["kmeans"].labels_, _kmeans(model["z"], model["k"], s).labels_) for s in range(1, 6)]))
    return out


# ---------------------------------------------------------------- training and serving

@lru_cache(maxsize=None)
def base_features() -> pd.DataFrame:
    """Feature table of all rows without the archetype column (row order of player_seasons)."""
    return F.make_features(data.player_seasons(), data.players(), with_archetype=False)


@threadpool_limits.wrap(limits=1)  # sums over threads change the last digits with the number of cores
def train() -> str:
    """Fit, save via registry, return the version."""
    feats = base_features()
    model = fit_model(feats, data.bref_season())
    elbow, k = choose_k(model["scan"])
    model = add_clusters(model, k)
    pos = data.player_seasons()["br_pos"].reset_index(drop=True)
    metrics = {"k": k, "k_elbow": elbow, "pca_components": int(model["pre"]["pca"].n_components_),
               "n_fit": len(model["z"]), "fit_seasons": model["fit_seasons"], **evaluate(model, feats, pos),
               "k_scan": model["scan"].reset_index().to_dict("records")}
    info = {str(i): {"name": n, "n_fit": int((model["kmeans"].labels_ == i).sum()),
                     "high": c.nlargest(5).round(2).to_dict(), "low": c.nsmallest(5).round(2).to_dict()}
            for (i, c), n in zip(model["centroids"].iterrows(), model["names"])}
    card = (f"# M1: play-style archetypes\n\nKMeans, k = {k} (elbow {elbow}), on {metrics['pca_components']} PCA "
            f"components of {len(STYLE_COLS)} style features; fitted on {len(model['z'])} player-seasons "
            f"{model['fit_seasons'][0]}-{model['fit_seasons'][1]} with at least 250 minutes.\n\n"
            + "\n".join(f"- {i}: {v['name']} ({v['n_fit']} player-seasons)" for i, v in info.items())
            + "\n\nClusters overlap (low silhouette): treat an archetype as a label for a region of a continuum.\n")
    served = {key: model[key] for key in ("pre", "career", "kmeans", "centroids", "names", "k", "fit_seasons")}
    # no `compare`: silhouettes of different feature sets are not comparable, the last trained version is served
    version = registry.save(NAME, served, metrics, card)
    (registry.ARTIFACTS / NAME / version / "archetypes.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    _model.cache_clear()
    _style_table.cache_clear()
    return version


@lru_cache(maxsize=None)
def _model() -> dict:
    if registry.latest_version(NAME) is None:
        log.warning("no saved M1 version: training one now")
        train()
    return registry.load(NAME)


def archetype_names() -> dict[int, str]:
    return dict(enumerate(_model()["names"]))


def assign(feats: pd.DataFrame) -> np.ndarray:
    """Archetype id of every row of a feature table (needs the STYLE_COLS only)."""
    m = _model()
    return m["kmeans"].predict(m["pre"].transform(feats[STYLE_COLS]))


@lru_cache(maxsize=None)
def _style_table() -> tuple[pd.DataFrame, np.ndarray, dict[tuple[int, int], int]]:
    """(meta with archetype_id, style coordinates, (player_id, season) -> row number) for all rows."""
    ps = data.player_seasons()
    meta = ps[["player_id", "season", "player_name", "position", "age_feb1", "salary_pct_cap", "min",
               "train_eligible"]].reset_index(drop=True)
    feats = base_features()
    z = _model()["pre"].transform(feats[STYLE_COLS])
    meta["archetype_id"] = assign(feats)
    return meta, z, {key: i for i, key in enumerate(zip(meta["player_id"], meta["season"]))}


def _row(player_id: int, season: int) -> int:
    i = _style_table()[2].get((player_id, season))
    if i is None:
        raise data.PlayerNotFound((player_id, season))
    return i


def archetype(player_id: int, season: int) -> dict:
    """{"archetype_id": int, "archetype": str}."""
    aid = int(_style_table()[0]["archetype_id"].iat[_row(player_id, season)])
    return {"archetype_id": aid, "archetype": _model()["names"][aid]}


def similar(player_id: int, season: int, k: int = 10, filters: dict | None = None,
            metric: str = "cosine") -> list[dict]:
    """Top-k similar player-seasons: [{"player_id", "season", "sim"}], the player himself excluded.

    filters (any subset): {"season": int, "max_salary_share": float, "age_max": int, "position": str}.
    Filters are applied before ranking; a row with an unknown salary or age fails that filter.
    Without a season filter the same neighbour can appear in several seasons.
    metric: "cosine" (default) or "euclidean" (sim = 1 / (1 + distance)).
    """
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"unknown metric {metric!r}")
    meta, z, _ = _style_table()
    q = z[_row(player_id, season)]
    f = dict(filters or {})
    ok = meta["player_id"] != player_id
    if "season" in f:
        ok &= meta["season"] == f.pop("season")
    if "max_salary_share" in f:
        ok &= meta["salary_pct_cap"] <= f.pop("max_salary_share")
    if "age_max" in f:
        ok &= meta["age_feb1"] <= f.pop("age_max")
    if "position" in f:
        ok &= meta["position"].fillna("").str.contains(f.pop("position"), regex=False)
    if f:
        raise ValueError(f"unknown filters: {sorted(f)}")
    if metric == "euclidean":
        sim = 1 / (1 + np.linalg.norm(z - q, axis=1))
    else:
        sim = z @ q / (np.linalg.norm(z, axis=1) * np.linalg.norm(q) + 1e-12)
    idx = np.flatnonzero(ok.to_numpy())
    top = idx[np.argsort(-sim[idx], kind="stable")[:k]]
    return [{"player_id": int(meta["player_id"].iat[i]), "season": int(meta["season"].iat[i]),
             "sim": float(sim[i])} for i in top]


def typical_players(n: int = 3, min_minutes: int = 1500) -> pd.DataFrame:
    """The n different regulars closest to each archetype centre, within the fit seasons."""
    m = _model()
    meta, z, _ = _style_table()
    rows = []
    pool = meta[meta["train_eligible"] & meta["season"].between(*m["fit_seasons"]) & (meta["min"] >= min_minutes)]
    dist = m["kmeans"].transform(z[pool.index])
    for i, name in enumerate(m["names"]):
        mine = pool.assign(dist=dist[:, i])[pool["archetype_id"] == i]
        near = mine.sort_values("dist").drop_duplicates("player_id").head(n)
        rows += [{"archetype_id": i, "archetype": name, "player": r.player_name, "season": r.season}
                 for r in near.itertuples()]
    return pd.DataFrame(rows)


def career_space(rows: pd.DataFrame) -> np.ndarray:
    """Embedding of B-Ref season rows (columns as in data/interim/bref_season.parquet,
    or with the `br_` prefix as in player_seasons). Works for seasons from 2000-01. For P1."""
    x = pd.DataFrame({c: rows[c if c in rows.columns else f"br_{c}"] for c in CAREER_COLS}).astype(float)
    return _model()["career"].transform(x)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    v = train()
    print(v, json.dumps(registry.metrics(NAME, v), indent=1), sep="\n")
