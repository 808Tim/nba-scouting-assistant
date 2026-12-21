# M4 live-season review

The live season is 2026-27. M4 still includes live players with any positive minutes in its output, but it now estimates each player's M3 salary share from their last completed-season row. Players without a prior-season M3 prediction receive the median completed-season predicted share. This treats their live record as the next off-season input and avoids using partial live-season counting totals to estimate salary share.

Completed seasons use a 250-minute normalization floor. For the live season, M4 estimates the season fraction as max league games played / 82 and uses `max(100, 250 * fraction)` minutes. The current live data has a maximum of 27 games, so its floor is `max(100, 250 * 27/82) = 100` minutes. Players below the applicable floor remain in the table with finite VI values, but they do not influence the normalization reference. The league median = 1.0 holds for eligible players (at or above the floor).

| Live table | Players | VI minimum | VI maximum | Median of all returned VI | Median among eligible players (at or above floor) |
|---|---:|---:|---:|---:|---:|
| Before (fixed 250-minute live floor) | 498 | -3.797 | 7.205 | 0.282 | 1.000 |
| After (prorated live floor: 100 minutes) | 498 | -5.496 | 10.427 | 0.408 | 1.000 |

With the fixed 250-minute floor, the all-player median was 0.282 because many returned players were below the normalization floor. With the prorated floor, 376 of 498 returned players are eligible and their median VI is 1.0; the all-player median is 0.408 because the remaining below-floor players stay in the output. All returned VI values are finite.

## Role B methodology deviations and implementation notes

- **P1 analogs:** P1 cannot use M1's career-space similarity for prospects because M1 uses rookie-season outcomes. P1 instead uses standardized draft-day age, pick, and available physical inputs with weights documented in `src/tools/p1_simulator.py` and `reports/p1_backtest_report.md`.
- **P1 intervals:** P1 applies cached conformal-style widening factors fitted on cohorts with the horizon outcome known by the as-of date. The calibration rule and cohort limits are recorded in `reports/p1_backtest_report.md`.
- **P1 2015 cold start:** no eligible M2 training targets were available, so the notebook uses a same-BPM fallback and leaves that year's P1 verdict hit rate unscored. See the P1 backtest report.
- **M3 search and fallback:** M3 uses seeded random search with 15 draws per family and training-season expanding CV; the selected settings and search policy are recorded in the M3 model card. When a cold-start draft date has no t-2 contract features, M3 omits the t2/delta feature block. If the M3 artifact is missing, predictions use a PPG ridge baseline until M3 is trained.
- **M4 live season:** live M3 salary-share inputs come from the last completed season, and the normalization floor is prorated by max league games / 82, with a 100-minute lower bound. The eligible-player median is 1.0; below-floor rows stay in output with finite VI values. A non-positive reference median yields VI=1 for the season to preserve the eligible-player median invariant.
- **P2 return and missing production:** `check_contract` returns `contract_id` as a string (for example, `2544_2021`). Salary remains in the spec ratio denominator when a completed season's WS is missing, treating missing production as zero value; the live season is excluded from the ratio. The default verdict uses a tier-adjusted $/WS rate fitted with 2014-2020 contract tiers after its 2021-2025 objective-label holdout beat the salary-rank baseline; the unchanged spec ratio remains visible in `ratio`.

The P2 manual-label columns are AI-generated first-draft suggestions; the project owner must review them before submission. See `reports/p2_salary_rank_review_summary.md`.
