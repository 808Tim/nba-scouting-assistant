# P1 time machine backtest

The P1/P2 notebook was executed against 329 draft picks from 2015-2020. At each draft date, M1, M2, and M3 use rows available by that date; model families and hyperparameters remain fixed. P1 receives draft pick, age, and draft year. Year-three outcomes treat seasons with fewer than 250 minutes as replacement BPM.

## Product interval calibration

The product simulator now applies a cached conformal-style widening factor to each of the five year-specific BPM intervals. For horizon k, only calibration cohorts C with C < as-of-year and C+k <= as-of-year are included. This uses the date when each horizon's outcome becomes known rather than requiring a complete five-year career. Calibration factors are fitted from prior cohort outcomes and never include the requested as-of draft year or later.

The notebook calls `simulate()` for predictions and reads factors from `calibrate_intervals()` for reporting; it does not widen intervals itself. `simulate()` uses all completed cohorts available for the requested as-of year, including in the live product.

## Backtest comparison

| Draft year | Players | P1 coverage | Slot coverage | P1 mean width | Slot mean width | P1 median abs. BPM error | Slot median abs. BPM error | P1 verdict hit | Slot verdict hit | Year-3 factor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 44 | 77.3% | 79.5% | 6.37 | 5.60 | 1.30 | 1.43 | Not scored | 43.2% | 1.421 |
| 2016 | 55 | 85.5% | 83.6% | 5.46 | 5.41 | 0.60 | 0.60 | 67.3% | 69.1% | 1.368 |
| 2017 | 57 | 75.4% | 77.2% | 5.17 | 5.41 | 1.10 | 0.90 | 64.9% | 64.9% | 1.271 |
| 2018 | 57 | 75.4% | 78.9% | 4.90 | 5.37 | 1.00 | 1.05 | 64.9% | 68.4% | 1.297 |
| 2019 | 58 | 86.2% | 86.2% | 4.75 | 5.34 | 1.05 | 0.83 | 67.2% | 62.1% | 1.256 |
| 2020 | 58 | 82.8% | 87.9% | 5.09 | 5.33 | 0.50 | 0.70 | 67.2% | 69.0% | 1.287 |

P1's calibrated coverage is above the slot baseline in 2016, ties in 2019, and is lower in 2015, 2017, 2018, and 2020. P1's mean interval width is higher in 2015 and 2016, and lower in 2017-2020. Median absolute BPM error is lower for P1 in 2015 and 2018-2020, ties in 2016, and is worse in 2017. Verdict hit rate is better than the slot baseline in 2019 only, ties in 2017, and is lower in 2016, 2018, and 2020; the 2015 P1 verdict is not scored because its cold-start M2 model has no eligible training rows.

Detailed rows and metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png). The P2 review is in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv), with [its comparison chart](./figures/p2_salary_rank_comparison.png).
