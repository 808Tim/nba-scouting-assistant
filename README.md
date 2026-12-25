# NBA Scouting Assistant

Ask questions about NBA players in plain English and get answers backed by machine-learning models:
who plays like whom, how good a young player will be in two seasons, what a fair salary is, whether a
contract paid off, and what a draft pick usually turns into.

CSCI3234 Machine Learning, final project (KBTU, 2026).

| Team member | Role | Owns |
|---|---|---|
| Arseniy Kanshin | A: player models | features, M1, M2a, M2b, SHAP explanations, career forecast |
| Nursultan Kenzhegaliyev | B: money models | M3 salary model, M4 value index, P1 draft simulator, P2 contract check |
| Timur Ivanov | C: data and product | data collection and cleaning, natural-language layer, FastAPI service, web app, Docker, deployment |

**Live demo:** https://nba-scouting.pages.dev · **API docs:** `/docs` on the API server

---

## What it does

Examples of questions the assistant answers:

- *"Who plays like Jalen Brunson but costs less?"*: similar players and archetype (M1).
- *"How good will Cooper Flagg be in two seasons?"*: BPM forecast and chance to become a starter (M2a, M2b).
- *"Is Bradley Beal overpaid?"*: fair salary from his production, with the reasons (M3, SHAP).
- *"Did LeBron's 2021 contract pay off?"*: value delivered against salary paid (P2).
- *"What can we expect from pick 14?"*: years 1–5 of players drafted near that pick (P1, career forecast).

| Component | Question | Method |
|---|---|---|
| **M1** Similarity | Who plays like him? | Standardized style features → KMeans, 9 archetypes + nearest neighbours |
| **M2a** Potential | His BPM in two seasons? | Random Forest regression, target shrunk toward replacement level |
| **M2b** Starter | Will he become a starter? | Random Forest classifier |
| **M3** Fair salary | What should he earn? | XGBoost on the two seasons before signing, as a share of the salary cap |
| **M4** Value index | Value per dollar | Formula: production above replacement per share of cap, league median = 1 |
| **SHAP** | Why does the model say so? | TreeSHAP, drivers grouped into readable categories |
| **Career forecast** | Next five seasons? | 30 nearest career analogs, P10 / P50 / P90 bands |
| **P1** Draft simulator | What does a pick turn into? | Outcomes of everyone drafted within 5 picks, including those who never played |
| **P2** Contract check | Did the contract pay off? | League $ per win share × his win shares ÷ salary paid |
| **NL layer** | Plain-English questions | Gemini parser → tools → template writer → number verifier |

## Results

All results come from **time-based splits** (train on earlier seasons, test on later ones). Each test set
was evaluated **once**, with frozen models. Intervals are 95% bootstrap intervals that resample players.

| Component | Metric (test) | Model | Baseline | Beats baseline? |
|---|---|---|---|---|
| M1 | same top-10 neighbours a season later | **28.0%** | 10.6% (positions) | yes |
| M2a | MAE, BPM points | **1.227** | 1.554 (same BPM as now) | yes, gain 0.26 – 0.40 |
| M2b | PR-AUC | 0.757 | 0.725 (minutes played) | not proven, gain −0.01 – 0.07 |
| M3 | MAE, % of cap (contracts 2023–25) | **3.14** | 3.80 (points-per-game model) | yes, gain 0.33 – 0.97 |
| Career forecast | mean BPM error, 765 players | **1.13** | 1.31 (aging curve + dropout rule) | yes, gain 0.14 – 0.21 |
| P1 verdict | hit rate, 360 draftees 2015–20 | 69.2% | 68.9% (always "don't take") | no, so the verdict is not shown |
| P2 verdict | forward-contract label, 130 contracts | 45.4% | 45.4% (salary rank) | no, ties |
| NL parser | exact slot match, 50 questions | **91.7%** | 66.7% (keyword parser) | yes; 100% of numbers verified |

What did not work is reported as clearly as what did. Full tables, figures and limitations are in
[`reports/final_metrics_A.md`](reports/final_metrics_A.md), [`reports/final_metrics_B.md`](reports/final_metrics_B.md),
[`reports/career_forecast_backtest.md`](reports/career_forecast_backtest.md) and
[`reports/nl_eval_summary.csv`](reports/nl_eval_summary.csv).

## Architecture

```mermaid
flowchart LR
    subgraph Data["Data (role C), features (role A)"]
        S1[NBA Stats API] --> B[build_dataset]
        S2[Basketball-Reference<br/>Kaggle] --> B
        S3[Salaries & contracts<br/>Kaggle] --> B
        B --> P[(data/processed<br/>player_seasons, contracts,<br/>features, trajectories)]
    end

    subgraph Train["Offline trainer: python -m src.pipeline"]
        P --> M1[M1 similarity]
        P --> M2[M2a / M2b potential]
        P --> M3[M3 fair salary]
        M1 & M2 & M3 --> X[SHAP drivers]
        M1 & M2 & M3 & X --> DB[(artifacts/<br/>models + predictions.sqlite)]
    end

    subgraph Serve["API: FastAPI (role C)"]
        DB --> ST[store]
        P --> T[Tools: M4, P1, P2,<br/>career forecast]
        T --> ST
        ST --> E[REST endpoints]
        Q[/ask: question/] --> PA[Gemini parser] --> TL[tool calls] --> W[writer] --> V[number verifier]
        TL --> ST
    end

    E --> WEB[React web app]
    V --> WEB
```

The models are trained offline once per season. The API reads the saved models and a precomputed
`predictions.sqlite`, so answers are fast and every number on the site comes from a model output. The
LLM only parses questions and never invents numbers: the verifier checks every number in an answer
against the tool outputs.

## Repository layout

```
config/seasons.yaml      season ranges and train / validation / test splits
data/processed/          final tables used by every model (in git)
data/interim/, raw/      intermediate and raw tables (Kaggle downloads are not redistributed)
src/collect/             data collection (NBA Stats API, Basketball-Reference)
src/build_dataset.py     raw → processed tables
src/features.py          feature engineering (91 features)
src/models/              M1, M2, M3, M4 and the model registry
src/tools/               SHAP explanations, career forecast, P1 simulator, P2 contract check
src/nl/                  parser, tools, writer, verifier, NL evaluation
src/api/                 FastAPI app and data store
src/pipeline.py          offline trainer: train all models, write predictions.sqlite
web/                     React + TypeScript + Vite web app
notebooks/               EDA, model development and final evaluations (01–09)
reports/                 final metrics, backtests, evaluation tables, figures
tests/                   pytest suite
deploy/                  public deployment guide (Render + Cloudflare Pages)
```

## Getting started

Requirements: Python 3.11+, Node.js 20+ for the web app, about 2 GB of free disk space.

### 1. Install

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
brew install libomp          # macOS only: needed by XGBoost and LightGBM
```

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pip install -e .
```

### 2. Set up the LLM key (optional)

```bash
cp .env.example .env         # then put your GEMINI_API_KEY into .env
```

Without a key, set `LLM_PROVIDER=mock`. The assistant then uses the offline keyword parser and template
answers, and every other feature works the same. Never commit `.env`.

### 3. Train the models

The processed data is already in git, so you can train right after cloning. Trained models are not in
git (`artifacts/` is ignored).

```bash
python -m src.pipeline       # trains M1, M2a, M2b, M3 and writes artifacts/predictions.sqlite
```

This takes a few minutes. Run it before the first start of the API: without a trained M3, salaries fall
back to a simple points-per-game model.

### 4. Run the API and the web app

```bash
uvicorn src.api.main:app --reload      # API on http://localhost:8000, docs at /docs
```

In a second terminal:

```bash
cd web
npm install
npm run dev                            # site on http://localhost:5173, /api is proxied to :8000
```

### Run with Docker

```bash
docker compose --profile train run --rm trainer   # once: trains the models into ./artifacts
docker compose up                                 # site on http://localhost:8080, API on :8000/docs
```

The public deployment (API on Render, site on Cloudflare Pages) is described in
[`deploy/README.md`](deploy/README.md).

### Run the tests

```bash
pytest
```

The suite covers data leakage checks, model interfaces, the API, the NL layer and the tools. Some API
tests expect the trained models and `predictions.sqlite` from step 3.

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | service status, model versions |
| `GET /players?q=` | player search by name |
| `GET /players/{id}` | player card: stats, archetype, forecasts, fair salary |
| `GET /search` | filter by position, age, salary, archetype; sort by value, potential, BPM… |
| `GET /similar/{id}` | most similar players (M1), optionally only cheaper ones |
| `GET /potential/{id}` | BPM in two seasons and chance to start (M2) with SHAP drivers |
| `GET /salary/{id}` | fair salary (M3), gap to actual salary, value index (M4), SHAP drivers |
| `GET /forecast/{id}` | next five seasons from career analogs, P10 / P50 / P90 |
| `GET /simulate?draft_pick=` | outcomes of players drafted near a pick (P1) |
| `GET /pick/{pick}` | what a pick usually becomes: league, rotation, starter odds |
| `GET /contract/{id}` | did the contract pay off (P2) |
| `POST /ask` | plain-English question → answer with the numbers it is based on |

## Data and evaluation

- **Data:** about 7,400 player-seasons from 2013–14 to 2026–27 (the live season), 91 features, plus
  contracts, salary cap history, draft history from 2000 and the draft combine.
- **Splits by time, never at random:**
  M2 trains on 2013–18, validates on 2019–20 and tests on 2021–23.
  M3 trains on contracts signed 2014–20, validates on 2021–22 and tests on 2023–25.
  P1 and the career forecast are backtested "as of" past dates (2015–20), using only what was known then.
- **Leakage tests** check that no feature uses information from after the prediction date
  (`tests/test_leakage.py`, the "poison the future" tests in `tests/test_p1.py`).
- Every model is compared with a simple baseline. Test sets were used once, after all choices were made.

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda` | exploratory data analysis |
| `02_m1` | archetypes and similarity |
| `03_m3` | salary model, final test |
| `04_m2` | potential models |
| `05_shap` | explanations for M2 and M3 |
| `06_p1_p2` | draft simulator and contract check backtests |
| `07_nl_eval` | natural-language layer evaluation |
| `08_final_eval_A` | final test of M1, M2a, M2b |
| `09_career_forecast` | career forecast and its backtest |

## Limitations

- M2b (starter probability) does not clearly beat the minutes baseline.
- The P1 and P2 verdicts do not beat simple baselines, so the site shows ranges of outcomes, not a
  yes / no call.
- Career forecast intervals are too narrow from year 3 on, and stars are under-forecast. Its salary
  path is not validated.
- M3 errors on max contracts are about twice as large, because CBA max tiers are not modelled.
- The 20 hand-checked P2 contracts were labelled with AI help and reviewed by one team member.
- Basketball statistics describe on-court production only: injuries, character and team fit are not in
  the data.

## Data sources and licenses

| Source | Used for | License / terms |
|---|---|---|
| NBA Stats (stats.nba.com) via `nba_api` | box score, tracking, hustle stats 2013–2026, draft history, combine | NBA.com terms of use; public statistics |
| Kaggle `sumitrodatta/nba-aba-baa-stats` | Basketball-Reference stats (BPM, win shares) from 2000 | see the Kaggle page |
| Kaggle `deocheng/nba-data-1946-2026` | salaries 2013–14 to 2016–17, contracts, 2026–27 snapshot | Apache-2.0 |
| Kaggle `koki25ando/salary` | salaries 2017–18 | see the Kaggle page |
| Kaggle `jacksonparker04/nba-player-stats-and-salaries-2018-2026` | salaries 2018–19 to 2025–26 | CC0-1.0 |
| basketball-reference.com (entered by hand) | salary cap history | public |

To rebuild the dataset from raw data (needs a Kaggle API token, `kaggle auth login`):

```bash
kaggle datasets download -d sumitrodatta/nba-aba-baa-stats -p data/raw/bref --unzip
kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_salaries_historical.csv -p data/raw/salaries/deocheng
kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_contracts.csv -p data/raw/salaries/deocheng
kaggle datasets download -d koki25ando/salary -p data/raw/salaries/koki25ando --unzip
kaggle datasets download -d jacksonparker04/nba-player-stats-and-salaries-2018-2026 -p data/raw/salaries/jacksonparker04 --unzip
python -m src.collect.run_all     # NBA tables already in git are skipped: no network needed
python -m src.build_dataset
```

The two `deocheng` files arrive as zip archives in `data/raw/salaries/deocheng/`. Unzip them into
`data/raw/salaries/deocheng/csv/`.

## License

Code is released under the MIT License (see [`LICENSE`](LICENSE)). Data in `data/` is derived from the
third-party sources above and remains subject to their terms.
