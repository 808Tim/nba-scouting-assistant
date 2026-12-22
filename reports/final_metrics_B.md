# Final metrics, part B: M3, M4, P1, P2

Each result below was produced once with a frozen component; nothing was tuned after the test. The splits are by time only. Intervals are 95% bootstrap intervals that resample players (M3) or draftees (P1).

## Summary

| Component | Main metric | Test | Baseline, test | Beats the baseline? |
|---|---|---|---|---|
| M3 salary share | MAE, % of cap (contracts 2023-2025) | **3.14** | 3.80 (PPG ridge) | **yes**, gain 0.66 points, interval 0.33 to 0.97 |
| M4 value index | league median among eligible players | 1.000 | – (formula, no fit) | n/a: the invariant holds |
| P1 served slot verdict | hit rate, 2015-2020 drafts (360) | 69.2% | 68.9% (always DON'T TAKE) | **no**, +0.3 points, interval -0.8 to +1.7 |
| P1 analog model (research) | hit rate, 2016-2020 with age known (285) | 65.3% | 68.8% (always DON'T TAKE) | **no, worse**, -3.5 points, interval -6.7 to -0.7 |
| P2 contract verdict | forward-contract label, 130 contracts | 45.4% | 45.4% (salary rank), 43.1% (always fair) | **no**: ties salary rank |

## M3: salary share at signing

The registered model was evaluated as is (version `20261222-183354-315490`, xgboost, flagged contracts kept), with no retraining. The split is train 2014-2020, validation 2021-2022, test 2023-2025 (sign years). The baseline is the PPG ridge fitted on the same 745 train and validation contracts with the same flag policy. Code: `m3_salary.final_test()`. Output: `reports/m3_final_test.json`. Tables are in the last section of `notebooks/03_m3.ipynb`.

| 255 contracts, 217 players | M3 | PPG baseline |
|---|---:|---:|
| MAE, % of cap | **3.14** | 3.80 |
| R² | **0.808** | 0.718 |
| MAE on validation (for reference) | 3.23 | 3.86 |
| R² on validation | 0.802 | – |

The MAE gain over the baseline is 0.66 points of cap, with a 95% interval of 0.33 to 0.97, so M3 beats the baseline on the test years. Test error is close to validation error (3.14 against 3.23), so there is no sign that the model selection overfit the validation years.

| Contract type | n | M3 MAE | Baseline MAE |
|---|---:|---:|---:|
| Regular | 218 | 2.78 | 3.40 |
| Max | 37 | 5.24 | 6.16 |

M3 does best on regular contracts. Max contracts have about twice the error: their share is set by CBA rules (25/30/35% of cap by service years), which the features do not model.

## M4: value index

M4 is a formula, not a fitted model: value per dollar is normalized so that the league median is 1.0. Completed seasons use a 250-minute eligibility floor. The live 2026-27 season uses `max(100, 250 × max games / 82)`, which is 100 minutes now. Its M3 input is the last completed season.
- **Live table:** 498 players, 376 eligible, eligible median 1.000. All VI values are finite.
- **If the reference median is not positive,** VI is set to 1 for that season, so the invariant still holds.

Details: `reports/m4_live_season_review.md`.

## P1: draft-pick simulator

The served `simulate()` is the draft-slot baseline: picks within ±5 slots, an outcome path for years 1-5, and the verdict TAKE when value per dollar ≥ 1 and less than 30% of peers are below replacement in year 3. In December 2026 two bugs were fixed, without tuning:
1. **Look-ahead:** the as-of season was treated as played on draft day.
2. **Survivorship:** draftees who never played in the NBA were missing from the peers and from the backtest (31 of 360 in 2015-2020).

| Served `simulate()`, 2015-2020 drafts | Before the fixes | After |
|---|---:|---:|
| Draftees scored | 329 | 360 |
| Year-3 P10-P90 coverage (target 80%) | 78.1% | 77.2% |
| Mean interval width, BPM | 4.49 | 3.65 |
| Median absolute error of P50, BPM | 0.90 | 0.60 |
| Verdict hit rate | 66.3% | 69.2% |
| Always DON'T TAKE | 66.0% | 68.9% |
| TAKE calls | 7 | 5 (3 correct) |

**The verdict does not beat always saying DON'T TAKE.** It almost never says TAKE. The year-3 BPM bands are the useful output: coverage is close to 80% (71.7% to 83.3% by draft year). On the 329 draftees of the old run, the fixed forecast covers 75.1%, so about 3 points of the old coverage came from the look-ahead.

The retained analog model `simulate_p1()` is worse than always DON'T TAKE: 65.3% against 68.8% on 285 draftees, a gain of -3.5 points with interval -6.7 to -0.7. It stays a research tool. Full tables: `reports/p1_backtest_report.md`.

## P2: contract check

The served `verdict` applies the spec 0.8 / 1.2 thresholds to the spec league-wide $/WS `ratio`.

| Forward-contract label, 130 contracts signed 2021-2025 | Hit rate |
|---|---:|
| Spec P2 verdict (served) | 45.4% (59) |
| Salary-rank baseline | 45.4% (59) |
| Tier-adjusted P2 (internal helper) | 43.1% (56) |
| Always `fair` | 43.1% (56) |

**What the table shows:**
- P2 ties the salary-rank baseline and is 2.3 points above always `fair`, which is 3 contracts. That is not a meaningful gain.
- The earlier tier-adjusted default (72.4% on the old holdout) was withdrawn, because that holdout was circular.
- **Manual review of 20 hand-picked contracts:** the spec verdict matches 10/20 (50%) and the salary-rank baseline matches 15/20 (75%). The labels were drafted with AI and reviewed by a team member, who kept all 20. The set is small and hand-picked, so this result only describes these examples.

Details: `reports/p2_salary_rank_review_summary.md`.

## Limitations and deviations

**P1**
- **Survivorship in `simulate_p1`:** its calibration donors and analogs still come from B-Ref career records, which do not have the draftees who never played. It also needs the age at draft, which is unknown for those 31 draftees. The served `simulate()` does not have this problem.
- **Artifacts for past dates:** a historical `as_of` in the served `simulate()` uses the registered M3 and M4 artifacts, trained on contracts up to 2022. The backtest notebook replaces M2 and M3 with point-in-time refits for each draft year; M4 is a formula.
- **2015 cold start:** the analog model has no M2 targets, so its 2015 verdict hit rate is not scored.
- **Peers without a year-3 row:** such a draftee counts as replacement level in all five years. This is a design choice. About 35% of peers fall in this group.
- **Display names for never-played peers:** these peers have ids like `nba_<NBA person id>`. The API looks names up only in `bref_players`, so their name is `null`, and the page shows the id. The fix is in Role C's `src/api/store.py`.

**M3**
- **Max contracts:** their error is about twice that of regular contracts, because the CBA max tiers are not features.

**P2**
- **Weak verdict:** no method clearly beats the majority label on the forward label.
- **Manual labels:** small hand-picked set, labels drafted with AI and reviewed by one team member.

**Notebooks**
- Running `notebooks/03_m3.ipynb` from the top retrains M3 (cell 5). The final-test section only reads the saved JSON, and checks that the registered version has not changed.
