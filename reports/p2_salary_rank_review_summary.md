# P2 contract review

The 20 `manual_verdict` and `manual_reason` entries in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv) are AI-generated first-draft suggestions, not a completed human review or ground truth. The project owner must review and edit these labels before submission. The notebook reads the labels from the CSV and recomputes the manual-review hit rates after edits; the figures below still use the current draft labels.

Against the current AI-generated draft labels (9 fair, 7 overpaid, 4 justified), the **spec ratio verdict**, which is also the served default verdict, matched **10 of 20** contracts (50.0%). The **salary-rank baseline** matched **15 of 20** (75.0%). Always predicting `fair` would match 9 of 20 (45.0%). These counts were recomputed from the CSV in December 2026. The set is small and hand-picked, so it only describes these examples. It was not used to choose the product default.

## Max-contract ratio check

The 16 max contracts had a mean spec P2 ratio of 0.481 and median of 0.513; 14/16 (87.5%) fell below the 0.8 overpaid cutoff. The four regular contracts had a mean of 0.841 and median of 0.875; 2/4 (50.0%) fell below 0.8. These selected examples motivated evaluation of the tier helper; they do not determine the default.

## Independent forward-looking evaluation

The label is based only on the next regular or max market contract: its `share` is compared with the current contract's `share`. A next deal signed in the current contract's final season or the following season is eligible. A next share at least 1.2 times the current share is `justified`; below 0.8 times is `overpaid`; otherwise it is `fair`. Labels do not use salary tiers, league $/WS, or the 20 draft manual labels. Tier quintile cut points are still fitted only on 2014-2020 market contracts.

There were **130 contracts scored**, all in the 2021-2025 sign-season range and with valid predictions from all three methods. All methods and the majority-label reference use this same set. The most common forward label was `fair` (56/130).

| Method | Hit rate | Correct / scored |
|---|---:|---:|
| Spec P2 ratio verdict | 45.4% | 59 / 130 |
| Tier-adjusted P2 verdict | 43.1% | 56 / 130 |
| Salary-rank baseline | 45.4% | 59 / 130 |
| Always predict `fair` (majority baseline) | 43.1% | 56 / 130 |

**P2 does not beat its baseline on this evaluation.** Tier-adjusted P2 ties the majority baseline and scores below both spec P2 and the salary-rank baseline. The spec verdict ties the salary-rank baseline; neither beats the other here. Therefore `check_contract` uses the spec verdict by default. The tier-adjusted calculation remains an internal evaluation helper.

The earlier 438-contract holdout was circular: its target compared each player's WS with the median WS inside that player's salary tier, while the tier-adjusted predictor also used within-tier rates. Its reported 72.4% tier-adjusted hit rate was therefore not independent evidence that the tier method generalizes. Treat the previous tier-holdout results as superseded; the notebook now generates the forward evaluation from source helpers. Row-level results are in [p2_forward_evaluation.csv](./p2_forward_evaluation.csv), with summary metrics in [p2_forward_evaluation_summary.csv](./p2_forward_evaluation_summary.csv).

## Meaning of `ratio` and `verdict` for Role C

`check_contract` keeps the same return keys. `ratio` is the spec league-wide $/WS ratio; `verdict` applies the 0.8 / 1.2 spec thresholds to that same ratio, so the two are consistent. The tier-adjusted ratio is internal only and is not the product verdict.

## Deviation from methodology doc

The P2 output returns to the methodology's spec formula and thresholds for both `ratio` and `verdict`. This update adds a separate forward-contract evaluation target for model comparison; it does not replace the methodology formula. The previous tier-adjusted default is withdrawn because it did not beat the salary-rank baseline or spec P2 on the independent forward label. `check_contract` continues to return `contract_id` as `str` (for example, `2544_2021`).
