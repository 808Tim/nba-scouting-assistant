# Role A: "Players" (features, M1, M2, SHAP)

Project: NBA Scouting Assistant (CSCI3234, Part II). One file per role: A (this one), B "Money", C "Product".
The split follows Table 9 of the methodology document, with one change: M2 and SHAP move from member 2 to member 1. This way member 2 does not wait for the feature table, and the workload is more even.

## Your scope

| Task | What to do | Output |
|---|---|---|
| T2.2 EDA | distributions, missingness heatmap, salary share vs BPM, BPM age curves | `notebooks/01_eda.ipynb` (runs top to bottom) |
| T3.1 Features | ~80 features from doc Table 4 (list below) | `src/features.py` → `data/processed/features.parquet` |
| T3.2 Targets | `bpm_t2`, `starter_t2` (definitions below) | columns in `features.parquet` |
| T3.3 Splits | masks from `config/seasons.yaml` + expanding-window CV generator inside train | `src/splits.py` |
| T3.4 Leakage | recompute features of random rows from data ≤ t only and assert equality | `tests/test_leakage.py` |
| T4.1 M1 | play-style archetypes + similar-player search | `src/models/m1_similarity.py`, `notebooks/02_m1.ipynb` |
| T4.3 M2 | M2a: regression of BPM in t+2; M2b: classification "becomes a starter" | `src/models/m2_potential.py`, `notebooks/04_m2.ipynb` |
| T4.4 SHAP | shared explanation module for M2 and M3 (M3 is trained by B) | `src/tools/explain.py`, `notebooks/05_shap.ipynb`, `reports/figures/` |

Order: T3.3 → T3.1/T3.2 → M1 (in parallel with T3) → T3.4 → M2 → SHAP; EDA at any time.
As soon as `features.parquet` is ready, post in the chat: B will plug it into M3, but does not wait for it.

## Specifications (from the methodology document)

**Features (T3.1), doc Table 4, about 80:**
- identity and physical (8): age, height, weight, wingspan, draft pick, years in league;
- per-100 box (12);
- efficiency and usage (10): TS%, eFG%, FT rate, 3PA rate, USG%, AST%, REB%, TOV%;
- shot profile (10): frequency and accuracy at the rim, short mid, long mid, corner 3, above-the-break 3;
- tracking (8): drives, touches, catch-and-shoot share, pull-up share, distance;
- impact (7): BPM, OBPM, DBPM, VORP, WS/48, on/off net rating;
- availability (5): games, GS, MPG, games missed;
- change from t-1 (12): delta minutes, usage, BPM, TS%, etc.;
- context (8): team net rating, archetype from M1, awards.

Fill missing tracking values with the position median. Once M1 exists, switch to the archetype median (a recorded deviation from the document).

**Targets (T3.2):**
- `bpm_t2` = BPM in season t+2; if the player left the league, -2.0 (replacement level, guards against survivorship bias).
- `starter_t2` = 1 if in t+2 `gs >= 0.5 * gp` and `gp >= 41 * season_games / 82`; else 0, including leaving the league.

**M1:**
- style subspace = per-100 box, shot profile, tracking, size;
- StandardScaler → PCA (90% variance) → KMeans, k in 6–14 (elbow + silhouette), compared with Ward;
- kNN: cosine by default, Euclidean as an option; filters are applied before ranking;
- clusters get readable names → `artifacts/m1/<v>/archetypes.json`;
- baseline: 5 classic positions. Metrics: silhouette; share of the same top-10 neighbours from t to t+1;
- P1 (role B) needs a second space built on box/advanced only, without tracking: it must work on B-Ref seasons from 2000 (`data/interim/bref_season.parquet`), see `career_space` below.

**M2a:** `f(x_t) ~ BPM_{t+2}`, squared error, minutes-based sample weights.
- Models: Ridge, DecisionTree, RF, LightGBM, historical comparables (mean BPM t+2 of the 15 nearest past players of the same age).
- Baselines: "same BPM as this season" and the average age curve. Metrics: MAE, RMSE. AC: beat both baselines on validation.

**M2b:** LogReg, RF, LightGBM.
- Class weights (about 1 young player in 5 becomes a starter); threshold by F1 on validation; isotonic calibration.
- Baselines: majority class and logistic regression on minutes. Metrics: ROC-AUC, PR-AUC, F1, calibration curve.

**SHAP:** TreeExplainer on the chosen M2 and M3 tree models.
- Group correlated features (e.g. all shot zones into one group); top-3 by |phi| per player; global importance plots.
- AC: `phi_0 + sum(phi) == prediction` within 1e-6; top-5 global features stable across 3 seeds.

**Hyperparameters** (doc Table 5), tuned with expanding-window CV on training seasons only:
- Ridge/LogReg: alpha or C in [1e-3, 1e3] (log scale);
- RF: 300–800 trees, depth 4–16, min leaf 5–50, max features 0.3–1.0;
- LightGBM: lr 0.01–0.1, leaves 15–63, min child 10–100, subsample/colsample 0.6–1.0, early stopping;
- KMeans: 20 inits; PCA 80–95%; kNN: k 10–40.

**Test seasons are used once**, only in the final evaluation (T8.1).

## Interfaces you provide (B and C code against them)

Signatures and return formats are fixed. Change them only after agreeing in the team chat.

```python
# src/models/m1_similarity.py
def train() -> str                                   # fits, saves via registry, returns the version
def archetype(player_id: int, season: int) -> dict   # {"archetype_id": int, "archetype": str}
def similar(player_id: int, season: int, k: int = 10,
            filters: dict | None = None, metric: str = "cosine") -> list[dict]
    # [{"player_id": int, "season": int, "sim": float}], the player himself excluded, sorted by sim desc
def career_space(rows: pd.DataFrame) -> np.ndarray   # for P1: embedding from B-Ref box/advanced (seasons from 2000)

# src/models/m2_potential.py
def train() -> str
def potential(player_id: int, season: int) -> dict   # {"bpm_t2": float, "p_starter": float}
def predict_frame(df: pd.DataFrame) -> pd.DataFrame  # player_id, season, bpm_t2, p_starter (batch, for M4/P1/pipeline)

# src/tools/explain.py
def top_drivers(player_id: int, season: int, model: str, n: int = 3) -> list[dict]
    # model in {"m2a", "m2b", "m3"}; [{"group": str, "value": float, "phi": float}], sorted by |phi| desc

# src/splits.py
def masks(df, task: str) -> dict[str, pd.Series]     # task in {"m2", "m3"}; keys train/val/test
def expanding_cv(df, task: str, min_train_seasons: int = 3)  # yields (train_idx, val_idx)
```

`filters` in `similar`: `{"max_salary_share": float, "age_max": int, "position": str, "season": int}` (any subset of keys).

## Common to all three roles

**Data (ready, in git):**
- `data/processed/player_seasons.parquet`: 7,440 rows × 395 columns, seasons 2013-14..2026-27.
  - Key `(player_id, season)`, where `season` = start year of the season (2023 = "2023-24").
  - Prefixes: none (NBA totals), `p100_`, `adv_`, `misc_`, `scr_`, `sz_`, `pt_<measure>_`, `hustle_` (from 2016), `bio_`, `onoff_`, `br_` (Basketball-Reference: `br_bpm`, `br_ws`, `br_vorp`, awards...).
  - Derived columns: `salary`, `salary_pct_cap`, `age_feb1`, `years_in_league`, `min_pct`, `games_missed`, `mpg`, `train_eligible` (≥ 250 minutes, 2013–2025).
- `players.parquet` (2,756: height, weight, wingspan, draft, birth date).
- `contracts.parquet` (4,588; types `regular`/`max` = market, `rookie_scale`, `minimum`; flags `forced_split`, `after_gap`).
- `salary_cap.parquet`, `draft_combine.parquet`.
- `data/interim/bref_season.parquet`: B-Ref from 2000 (for P1).
- Splits: `config/seasons.yaml`.
  - m2: train 2013–18, val 2019–20, test 2021–23;
  - m3: train 2014–20, val 2021–22, test 2023–25;
  - P1 backtest: drafts 2015–20.
- Season 2026-27 is used for live predictions only, never for training.

**Invariants:**
1. No leakage: features of row (player, t) use only seasons ≤ t; for contracts, only seasons before signing.
2. Splits are by time only, never random.
3. Salary is modelled as share of the cap of the same season.
4. Player-seasons with < 250 minutes are excluded from training but kept for search.
5. Every component must beat its baseline to enter the product.

**Step 0 (already in `main`):**
- Every interface exists as a stub (`IS_STUB = True` at the top of the module) returning plausible values computed from real data.
- `src/data.py`: cached loaders (`data.player_seasons()`, `data.contracts()`, `data.cap(season)`, `data.cap_now()`, `data.row(pid, season)`), the exception `data.PlayerNotFound` (raised by every interface when the player is missing), `data.REPLACEMENT_BPM = -2.0`.
- `src/models/registry.py`, `src/splits.py` (working code, not stubs).
- `tests/test_interfaces.py`: checks signatures and return formats only; must pass on the stubs and on the real models alike.
- You replace the function bodies in your files with the real models, keep the signatures, and set `IS_STUB = False`.

**Artifacts:** `src/models/registry.py`: `save(name, obj, metrics: dict, card: str, compare=None, lower_is_better=True) -> version`, `load(name, version="latest")`, `metrics(name)`. Writes to `artifacts/<name>/<version>/` (`model.joblib`, `metrics.json`, `card.md`). With `compare="mae"` (or another metric key), the new version replaces the served one only if it is better on validation. `artifacts/` is not in git: trained models are reproduced with `train()`.

**Environment:** see README (Python 3.14, `venv`, `pip install -r requirements.txt`, `pip install -e .`). Run from the project root: `venv\Scripts\python -m src.<module>`. Tests: `pytest`.

**Git:**
- Branches `a/<task>`, `b/<task>`, `c/<task>`; merge into `main` via PR; run `pytest` before opening a PR.
- Only the owner edits owned files. Shared files (`requirements.txt`, `config/seasons.yaml`, `PLAN.md`, `README.md`) change in small separate PRs, append-only.
- Only A rebuilds `data/processed/` (features). Everyone else only reads it.
- Notebooks only import from `src/`; logic needed twice moves into `src/`.

**Timeline (weeks from start, per doc Table 9):**

| Weeks | A | B | C |
|---|---|---|---|
| 1–2 | T3 + M1 | M3 + P2 | schema, verifier, LLM client, API on stubs |
| 3–4 | M2 + SHAP + EDA | M4 + P1 | parser, writer, tools, chat page |
| 4–5 | integration help | P1 backtest | Docker, NL evaluation, pipeline |
| 5–6 | all: T7.1 pipeline, T8.1 final evaluation on test, README, demo | | |
