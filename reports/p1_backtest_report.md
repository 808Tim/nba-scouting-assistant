# P1 time machine backtest

The P1/P2 notebook was executed against 329 draft picks from 2015-2020. At each draft date, M1, M2, and M3 use only rows available by that date; model families and hyperparameters remain fixed. P1 receives draft pick, age, and draft year. Year-three outcomes treat seasons with fewer than 250 minutes as replacement BPM.

## Interval calibration and comparison

P1's year-three interval is no longer expanded to contain the draft-slot baseline. Instead, a symmetric conformal-style multiplier is fitted to P1 interval misses from earlier cohorts whose five-year outcomes were complete by the evaluation date. For draft year Y, only calibration cohorts from years <= Y-5 are eligible. The available point-in-time feature history starts in 2013, so the first calibration cohorts are 2014 and 2015. This leaves 2015-2018 without eligible calibration rows; their multiplier remains 1.0. The 2019 multiplier uses 2014 (54 valid calibration rows) and the 2020 multiplier uses 2014-2015 (98 rows). These multipliers were not selected using 2015-2020 outcomes. Slot intervals and slot verdicts are separate baselines and are never used to fit the multiplier.

| Draft year | Players | P1 coverage | Slot coverage | P1 mean width | Slot mean width | P1 median abs. BPM error | Slot median abs. BPM error | P1 verdict hit | Slot verdict hit | Factor (calibration cohorts) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2015 | 44 | 70.5% | 79.5% | 4.48 | 5.60 | 1.30 | 1.43 | Not scored | 43.2% | 1.000 (none) |
| 2016 | 55 | 78.2% | 83.6% | 3.99 | 5.41 | 0.60 | 0.60 | 67.3% | 69.1% | 1.000 (none) |
| 2017 | 57 | 68.4% | 77.2% | 4.07 | 5.41 | 1.10 | 0.90 | 64.9% | 64.9% | 1.000 (none) |
| 2018 | 57 | 64.9% | 78.9% | 3.78 | 5.37 | 1.00 | 1.05 | 64.9% | 68.4% | 1.000 (none) |
| 2019 | 58 | 79.3% | 86.2% | 3.78 | 5.34 | 1.05 | 0.83 | 67.2% | 62.1% | 1.000 (2014) |
| 2020 | 58 | 79.3% | 87.9% | 4.24 | 5.33 | 0.50 | 0.70 | 67.2% | 69.0% | 1.073 (2014, 2015) |

Coverage and verdict hit rate are player-level proportions. Width is the mean P10-P90 span in BPM. Median absolute BPM error is the median absolute difference between actual year-three BPM and the forecast median. Slot verdict is TAKE when the historical peers' average-career value per dollar is at least 1 and their year-three below-replacement share is under 30%. P1 verdict hit rate is unavailable for 2015 because the cold-start M2 model has no eligible training rows; that cohort is excluded from P1 verdict scoring.

P1 interval width is lower than the slot baseline in all six years, but coverage is also lower in all six years. The narrower intervals therefore trade away coverage and do not meet the 80% target consistently. Median absolute BPM error is lower for P1 in 2015 and 2018-2020, ties in 2016, and is worse in 2017. Verdict hit rate is better than the slot baseline in 2019 only, ties in 2017, and is lower in 2016, 2018, and 2020; 2015 P1 verdict is unscored. The P1 forecast therefore has not established an overall win over the slot baseline. No choices were tuned against these evaluation cohorts to force a pass.

The 2015 model has no known two-year BPM target at draft time and uses the documented same-BPM cold-start fallback. Later model fits use the shown eligible historical rows. Detailed rows and metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png). The P2 review is in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv), with [its comparison chart](./figures/p2_salary_rank_comparison.png).
