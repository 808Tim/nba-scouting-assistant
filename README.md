# NBA Scouting Assistant

CSCI3234 Machine Learning, final project. Team: Timur Ivanov, Arseniy Kanshin, Nursultan Kenzhegaliyev.

## Setup (Windows, PowerShell)

```
venv\Scripts\python -m pip install --upgrade pip
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pip install -e .
venv\Scripts\python -m pytest
```

### Build model artifacts

Model artifacts are stored in `artifacts/`, which is intentionally not tracked in git. Build them in this order:

```python
from src.models import m1_similarity, m2_potential, m3_salary

m1_similarity.train()
m2_potential.train()
m3_salary.train()
```

M2 also trains automatically on first use when its artifacts are missing; this can take several minutes. Running the steps above builds dependencies explicitly and avoids that surprise during first model use.

## Data

The repository contains the processed tables, so models can be built right after cloning:

| Folder | In git | Content |
|--------|--------|---------|
| `data/processed/` | yes | `player_seasons`, `players`, `contracts`, `salary_cap`, `draft_combine` |
| `data/interim/` | yes | cleaned per-source tables, ID map |
| `data/raw/nba_api/**/*.parquet` | yes | NBA Stats tables 2013-14..2026-27 (30 min to download) |
| `data/raw/manual/` | yes | salary cap, name aliases (entered by hand) |
| `data/raw/nba_api/cache.sqlite` | no | raw HTTP cache |
| `data/raw/bref/`, `data/raw/salaries/` | no | Kaggle datasets, not redistributed |

To rebuild everything from raw data (Kaggle API token required, `kaggle auth login`):

```
venv\Scripts\kaggle datasets download -d sumitrodatta/nba-aba-baa-stats -p data/raw/bref --unzip
venv\Scripts\kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_salaries_historical.csv -p data/raw/salaries/deocheng
venv\Scripts\kaggle datasets download -d deocheng/nba-data-1946-2026 -f csv/public.player_contracts.csv -p data/raw/salaries/deocheng
venv\Scripts\kaggle datasets download -d koki25ando/salary -p data/raw/salaries/koki25ando --unzip
venv\Scripts\kaggle datasets download -d jacksonparker04/nba-player-stats-and-salaries-2018-2026 -p data/raw/salaries/jacksonparker04 --unzip
venv\Scripts\python -m src.collect.run_all      # NBA tables already in git are skipped: no network
venv\Scripts\python -m src.build_dataset
```

The two deocheng files arrive as zip archives in `data/raw/salaries/deocheng/`; unzip them into `data/raw/salaries/deocheng/csv/`.

## Data sources

| Source | Access | License / terms |
|--------|--------|-----------------|
| NBA Stats (stats.nba.com) | `nba_api` | NBA.com terms of use; public statistics |
| Basketball-Reference | Kaggle `sumitrodatta/nba-aba-baa-stats` | to be filled in at T1.6 |
| Salaries | to be chosen at T1.8 | to be filled in |
| Salary cap history | basketball-reference.com, entered by hand | public |

### Salary datasets (Kaggle)

| Dataset | Used for | License |
|---------|----------|---------|
| `deocheng/nba-data-1946-2026` (player_salaries_historical, player_contracts) | salaries 2013-14..2016-17; 2026-27 snapshot | Apache-2.0 |
| `koki25ando/salary` | salaries 2017-18 | see Kaggle page |
| `jacksonparker04/nba-player-stats-and-salaries-2018-2026` | salaries 2018-19..2025-26 | CC0-1.0 |
| `sumitrodatta/nba-aba-baa-stats` | Basketball-Reference stats | see Kaggle page |

## License

Code is released under the MIT License (see `LICENSE`). Data in `data/` is derived from third-party sources
(NBA.com, Basketball-Reference, the Kaggle datasets listed above) and remains subject to their terms.
