# M4 live-season review

The live season is 2026-27. M4 still includes live players with any positive minutes in its output, but it now estimates each player's M3 salary share from their last completed-season row. Players without a prior-season M3 prediction receive the median completed-season predicted share. This treats their live record as the next off-season input and avoids using partial live-season counting totals to estimate salary share.

Completed seasons use a 250-minute normalization floor. For the live season, M4 estimates the season fraction as max league games played / 82 and uses `max(100, 250 * fraction)` minutes. The current live data has a maximum of 27 games, so its floor is `max(100, 250 * 27/82) = 100` minutes. Players below the applicable floor remain in the table with finite VI values, but they do not influence the normalization reference. The league median = 1.0 holds for eligible players (at or above the floor).

| Live table | Players | VI minimum | VI maximum | Median of all returned VI | Median among eligible players (at or above floor) |
|---|---:|---:|---:|---:|---:|
| Before (fixed 250-minute live floor) | 498 | -3.797 | 7.205 | 0.282 | 1.000 |
| After (prorated live floor: 100 minutes) | 498 | -5.496 | 10.427 | 0.408 | 1.000 |

With the fixed 250-minute floor, the all-player median was 0.282 because many returned players were below the normalization floor. With the prorated floor, 376 of 498 returned players are eligible and their median VI is 1.0; the all-player median is 0.408 because the remaining below-floor players stay in the output. All returned VI values are finite.

## Role B methodology deviations and implementation notes

- **P1 product = draft-slot baseline:** `simulate()` serves the historical draft-slot baseline: every pick within ±5 slots. Peers come from the full NBA draft list, so draftees who never played in the NBA count as replacement level (-2.0 BPM, 0 minutes, id `nba_<NBA person id>`). Only seasons completed before draft day are used: `as_of - 1` is the last one. The verdict does not beat "always DON'T TAKE" in the 2015-2020 backtest (69.2% against 68.9%, 95% interval of the gain -0.8 to +1.7 points). See `reports/p1_backtest_report.md`.
- **P1 analog model (`simulate_p1`, research only):** it cannot use M1's career-space similarity for prospects, because M1 needs rookie-season outcomes. Instead it uses standardized draft-day age, pick and physical inputs, plus conformal-style widening fitted on cohorts whose outcome was known by the as-of date. Its verdict is worse than always DON'T TAKE (-3.5 points, 95% interval -6.7 to -0.7). Its donors still exclude never-played draftees, and it needs an age at draft, which is unknown for those players.
- **P1 2015 cold start:** no M2 training targets were available, so the analog model uses a same-BPM fallback, and its 2015 verdict hit rate is not scored.
- **M3 search and fallback:** M3 uses seeded random search with 15 draws per family and training-season expanding CV; the selected settings and search policy are recorded in the M3 model card. When a cold-start draft date has no t-2 contract features, M3 omits the t2/delta feature block. If the M3 artifact is missing, predictions use a PPG ridge baseline until M3 is trained.
- **M4 live season:** live M3 salary-share inputs come from the last completed season, and the normalization floor is prorated by max league games / 82, with a 100-minute lower bound. The eligible-player median is 1.0; below-floor rows stay in output with finite VI values. A non-positive reference median yields VI=1 for the season to preserve the eligible-player median invariant.
- **P2 return and missing production:** `check_contract` returns `contract_id` as a string (for example, `2544_2021`). Salary remains in the spec ratio denominator when a completed season's WS is missing, treating missing production as zero value; the live season is excluded from the ratio. The served `verdict` is the spec verdict: the 0.8 / 1.2 thresholds applied to the spec `ratio`. The tier-adjusted $/WS rate is only an internal evaluation helper. It was withdrawn as the default because the earlier tier holdout was circular, and on the independent forward-contract label it scored 56/130, against 59/130 for both the spec verdict and the salary-rank baseline.

The P2 manual-label columns are AI-generated first-draft suggestions; the project owner must review them before submission. See `reports/p2_salary_rank_review_summary.md`.
