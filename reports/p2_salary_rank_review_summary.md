# P2 contract review

The 20 `manual_verdict` and `manual_reason` entries in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv) are AI-generated first-draft suggestions, not a completed human review or ground truth. The project owner must review and edit these labels before submission. A short rationale is included for each contract. The notebook reads the labels from the CSV and recomputes the hit rates after edits; the figures below still use the current draft labels.

Against the current AI-generated draft labels, the **spec ratio verdict** matched 9 of 20 contracts (45.0%). The salary-rank baseline matched 12 of 20 (60.0%). This is a small, hand-selected set of well-known deals, so these hit rates are descriptive rather than a general performance estimate. Since the time-split evaluation below favored tier-adjusted verdicts, `check_contract` now keeps the spec ratio in `ratio` and returns the tier-adjusted verdict in `verdict`; `p2_default_verdict` in the CSV records that product result.

## Max-contract ratio check

The 16 max contracts had a mean spec P2 ratio of 0.481 and median of 0.513; 14/16 (87.5%) fell below the 0.8 overpaid cutoff. The four regular contracts had a mean of 0.841 and median of 0.875; 2/4 (50.0%) fell below 0.8. These selected manual examples motivated the holdout test below. The spec formula and 0.8/1.2 thresholds remain visible and unchanged.

## Does P2 beat its baseline?

Yes, on the time-split holdout. Salary-share quintile edges were fitted using market contracts signed from 2014 through 2020 only. The frozen edges were 0.0437, 0.0761, 0.1149, and 0.1910 of cap. Evaluation used contracts signed from 2021 through 2025; 438 contracts had an objective label and valid predictions from all three methods.

Objective labels use each player's average WS per completed contract season. Within the player's salary tier, at or above the holdout peer median is `justified`, below 80% of that median is `overpaid`, and the middle band is `fair`. The manual 20-player review was not used for this evaluation. All three methods were compared on the same 438 contracts:

| Method | Objective-label hit rate | Max contracts overpaid |
|---|---:|---:|
| Spec P2 ratio | 61.0% (267/438) | 79.1% (53/67) |
| Tier-adjusted P2 | **72.4% (317/438)** | **32.8% (22/67)** |
| Salary-rank baseline | 45.0% (197/438) | 29.9% (20/67) |

Tier-adjusted P2 beats the salary-rank baseline and does not label most max contracts overpaid, so it is now the default `verdict`. The return schema is unchanged: `ratio` remains the original specification ratio, while `verdict` uses the same 0.8/1.2 thresholds on the tier-adjusted ratio. Per-contract holdout results are in [p2_tier_holdout.csv](./p2_tier_holdout.csv), and aggregate metrics are in [p2_tier_holdout_summary.csv](./p2_tier_holdout_summary.csv).

## Deviation from brief

The default verdict uses season- and salary-tier-specific $/WS rates, with quintile boundaries fitted on 2014-2020 contracts. The spec ratio remains in the existing `ratio` field. `check_contract` returns `contract_id` as a string, for example `2544_2021`.
