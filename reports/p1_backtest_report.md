# P1 time machine backtest

The P1/P2 notebook was executed against 329 draft picks from 2015-2020. At each draft date, M1, M2, and M3 use rows available by that date; model families and hyperparameters remain fixed. P1 uses the same draft-day analog selector for player and profile inputs: age, pick, and available height, weight, wingspan, and position. Numeric inputs are standardized over the donor pool with weights age 1.0, pick 1.0, height 0.75, weight 0.5, wingspan 0.75, and position mismatch 0.5. Ties prefer the most recent draft year. M1 career-space similarity is not used because it requires rookie-season outcomes. Year-three outcomes treat seasons with fewer than 250 minutes as replacement BPM.

## Product interval calibration

The product simulator now applies a cached conformal-style widening factor to each of the five year-specific BPM intervals. For horizon k, only calibration cohorts C with C < as-of-year and C+k <= as-of-year are included. This uses the date when each horizon's outcome becomes known rather than requiring a complete five-year career. Calibration factors are fitted from prior cohort outcomes and never include the requested as-of draft year or later.

The notebook calls `simulate()` for predictions and reads factors from `calibrate_intervals()` for reporting; it does not widen intervals itself. `simulate()` uses all completed cohorts available for the requested as-of year, including in the live product. A profile has no rookie M2 forecast, so it applies zero shift to every analog. A player-season analog without an M2 forecast also gets zero shift. The shift applies only when the analog played at least 250 minutes; other seasons remain exactly at replacement BPM.

## Backtest comparison

| Draft year | Players | P1 coverage | Slot coverage | P1 mean width | Slot mean width | P1 median abs. BPM error | Slot median abs. BPM error | P1 verdict hit | Slot verdict hit | Year-3 factor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 44 | 79.5% | 79.5% | 6.16 | 5.60 | 1.45 | 1.43 | Not scored | 43.2% | 1.370 |
| 2016 | 55 | 81.8% | 83.6% | 5.04 | 5.41 | 0.60 | 0.60 | 67.3% | 69.1% | 1.331 |
| 2017 | 57 | 70.2% | 77.2% | 5.17 | 5.41 | 0.80 | 0.90 | 61.4% | 64.9% | 1.287 |
| 2018 | 57 | 77.2% | 78.9% | 4.99 | 5.37 | 1.20 | 1.05 | 63.2% | 68.4% | 1.302 |
| 2019 | 58 | 86.2% | 86.2% | 4.94 | 5.34 | 1.15 | 0.83 | 65.5% | 62.1% | 1.297 |
| 2020 | 58 | 87.9% | 87.9% | 4.92 | 5.33 | 0.80 | 0.70 | 69.0% | 69.0% | 1.310

P1's calibrated coverage ties the slot baseline in 2015, 2019, and 2020, and is lower in 2016-2018. P1's mean interval width is higher in 2015 and lower in 2016-2020. Median absolute BPM error is lower for P1 in 2017, ties in 2016, and is higher in 2015 and 2018-2020. Verdict hit rate is higher in 2019, ties in 2020, and is lower in 2016-2018; the 2015 P1 verdict is not scored because its cold-start M2 model has no eligible training rows.

## Does P1 beat its baselines?

No. P1 loses to the slot baseline on year-three coverage in 2016 (81.8% vs 83.6%), 2017 (70.2% vs 77.2%), and 2018 (77.2% vs 78.9%). It ties in 2015, 2019, and 2020. P1's verdict hit rate also trails the slot baseline in 2016 (67.3% vs 69.1%), 2017 (61.4% vs 64.9%), and 2018 (63.2% vs 68.4%); it leads in 2019 (65.5% vs 62.1%) and ties in 2020 (69.0%). The P1 verdict is unscored in 2015.

P1 TAKE precision by year is unavailable in 2015 (no TAKE calls), then 20.0%, 16.7%, 100.0%, 0.0%, and 50.0% in 2016-2020. The slot baseline TAKE precision is 37.5%, 37.5%, 75.0%, 12.5%, and 50.0% in 2016-2020; in 2015 it is 37.5%. The actual TAKE base rates are 52.3%, 27.3%, 31.6%, 38.6%, 27.6%, and 31.0% for 2015-2020. P1 loses on precision in 2016, 2017, and 2019, wins in 2018, and ties in 2020. The always-DON'T-TAKE baseline hit rates are 47.7%, 72.7%, 68.4%, 61.4%, 72.4%, and 69.0% for 2015-2020.

Given these results, the product may need to show the slot baseline instead of P1's verdict and intervals until P1 performs more consistently.

Detailed rows and metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png). The P2 review is in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv), with [its comparison chart](./figures/p2_salary_rank_comparison.png) and [manual-review summary](./p2_salary_rank_review_summary.md).
