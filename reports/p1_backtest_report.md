# P1 time-machine backtest

The P1/P2 notebook was executed against 329 draft picks from 2015-2020. For each draft year, archetypes, BPM models, and salary models were fitted using only the applicable historical rows; model families and selected hyperparameters were held fixed. M4 used those temporary M2/M3 predictors. The year-three P1 interval was conservatively widened to contain the 10th-90th percentile interval of prior draft-slot outcomes, using cohorts whose five-year results were available by that draft date.

The processed feature table starts in 2013. No M2 two-year targets were available at the 2015 draft date, so that cohort uses a same-BPM cold-start fallback; its verdict is excluded from scoring. Later cohorts use a retrained M2 model, with the shown number of eligible historical rows. The fitted weights come only from the historical rows; model families and selected hyperparameters remain frozen from the project-level selection and are not retuned per draft year.

| Draft year | Players | M2 training rows | Forecast method | P1 coverage | Slot baseline | P1 mean width | Slot mean width | Median BPM MAE | Verdict hit rate |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2015 | 44 | 0 | Same-BPM cold start | 81.8% | 79.5% | 5.86 | 5.60 | 1.684 | Not scored |
| 2016 | 55 | 180 | Historical fit | 83.6% | 83.6% | 5.69 | 5.41 | 1.256 | 67.3% |
| 2017 | 57 | 357 | Historical fit | 77.2% | 77.2% | 5.63 | 5.41 | 1.667 | 64.9% |
| 2018 | 57 | 530 | Historical fit | 78.9% | 78.9% | 5.56 | 5.37 | 1.669 | 64.9% |
| 2019 | 58 | 707 | Historical fit | 86.2% | 86.2% | 5.53 | 5.34 | 1.325 | 67.2% |
| 2020 | 58 | 899 | Historical fit | 87.9% | 87.9% | 5.55 | 5.33 | 1.147 | 67.2% |

Coverage now meets the slot baseline in every year; the mean interval is about 0.2 BPM wider. The interval calibration is intentionally conservative and should be interpreted together with width, not as evidence that the underlying point forecasts improved.

Detailed rows and metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png). The P2 review is in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv), with [its comparison chart](./figures/p2_salary_rank_comparison.png).
