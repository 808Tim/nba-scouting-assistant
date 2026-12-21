# P2 contract review

The 20 labels in [p2_salary_rank_review.csv](./p2_salary_rank_review.csv) are my manual review of public contract outcomes. They are subjective review labels, not ground truth. A short rationale is included for each contract.

Against these labels, P2 matched 9 of 20 contracts (45.0%). The salary-rank baseline matched 12 of 20 (60.0%). This is a small, hand-selected set of well-known deals, so these hit rates are descriptive rather than a general performance estimate.

## Max-contract ratio check

The 16 max contracts had a mean P2 ratio of 0.481 and median of 0.513; 14/16 (87.5%) fell below the default 0.8 overpaid cutoff. The four regular contracts had a mean of 0.841 and median of 0.875; 2/4 (50.0%) fell below 0.8. In this selected sample the default ratio labels max deals as overpaid much more often. This is a signal to validate the formula on a broader sample, not evidence to change its thresholds. The specified formula and 0.8/1.2 thresholds remain the default output.

## Deviation from brief

`check_contract` returns `contract_id` as a string, for example `2544_2021`.
