# M4 live-season review

The live season is 2026-27. M4 still includes live players with any positive minutes in its output, but it now estimates each player's M3 salary share from their last completed-season row. Players without a prior-season M3 prediction receive the median completed-season predicted share. This treats their live record as the next off-season input and avoids using partial live-season counting totals to estimate salary share.

M4 scales values using the median raw VI among players with at least 250 minutes. Players below that floor remain in the table with finite VI values, but they do not influence the normalization reference.

| Live table | Players | VI minimum | VI maximum | Median of all returned VI | Median in 250+ minute reference group |
|---|---:|---:|---:|---:|---:|
| Before | 498 | -17.017 | 18.294 | 1.000 | 3.296 |
| After | 498 | -3.797 | 7.205 | 0.282 | 1.000 |

Before the fix, the all-player median was 1.0 only because very low-minute rows were included in the normalization median; the 250+ minute cohort's VI median was 3.296. After the fix, the 250+ minute cohort is normalized to 1.0. The all-player median is 0.282 because the output still retains many players below the normalization floor. All returned VI values are finite.

## Role B methodology deviations and implementation notes

- **P1 analogs:** P1 cannot use M1's career-space similarity for prospects because M1 uses rookie-season outcomes. P1 instead uses standardized draft-day age, pick, and available physical inputs with weights documented in `src/tools/p1_simulator.py` and `reports/p1_backtest_report.md`.
- **P1 intervals:** P1 applies cached conformal-style widening factors fitted on cohorts with the horizon outcome known by the as-of date. The calibration rule and cohort limits are recorded in `reports/p1_backtest_report.md`.
- **P1 2015 cold start:** no eligible M2 training targets were available, so the notebook uses a same-BPM fallback and leaves that year's P1 verdict hit rate unscored. See the P1 backtest report.
- **M3 search and fallback:** M3 uses seeded random search with 15 draws per family and training-season expanding CV; the selected settings and search policy are recorded in the M3 model card. When a cold-start draft date has no t-2 contract features, M3 omits the t2/delta feature block. If the M3 artifact is missing, predictions use a PPG ridge baseline until M3 is trained.
- **M4 live season:** live M3 salary-share inputs come from the last completed season, and the league normalization median uses the 250-minute floor. Low-minute rows stay in output with finite VI values. A non-positive reference median yields VI=1 for the season to preserve the median invariant.
- **P2 return and missing production:** `check_contract` returns `contract_id` as a string (for example, `2544_2021`). Salary remains in the spec ratio denominator when a completed season's WS is missing, treating missing production as zero value; the live season is excluded from the ratio. The default verdict uses a tier-adjusted $/WS rate fitted with 2014-2020 contract tiers after its 2021-2025 objective-label holdout beat the salary-rank baseline; the unchanged spec ratio remains visible in `ratio`.

The P2 manual-review labels are subjective and not ground truth; see `reports/p2_salary_rank_review_summary.md`.
