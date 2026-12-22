# Final metrics, part A: M1, M2a, M2b, SHAP (M2 and M3)

Test seasons: 2021-22 to 2023-24 (feature seasons 2021-2023; targets two seasons later). They were evaluated once, with frozen models. The models were trained on 2013-2018; model type, settings and thresholds were chosen on 2013-2020. Validation = 2019-2020.

Code and all tables: `notebooks/08_final_eval_A.ipynb`. Intervals are 95% bootstrap intervals with players resampled.

## Summary

| Component | Main metric | Test | Best baseline, test | Beats the baseline on test? |
|---|---|---|---|---|
| M1 | same top-10 neighbours a season later | 28.0% | 10.6% (positions) | yes |
| M2a | MAE, BPM points | 1.227 | 1.554 (same BPM) | yes, interval of the gain 0.257 to 0.398 |
| M2b | PR-AUC | 0.757 | 0.725 (minutes) | **not proven**, interval of the gain -0.008 to 0.074 |
| SHAP of M2 | additivity error, stability | 6e-14, stable | required 1e-6 | passes both checks |
| SHAP of M3 (2024-25 players, not test) | additivity error, stability | 2.5e-7, stable with tolerance | required 1e-5 | passes both checks |

## M1: archetypes and similar players

1,273 test player-seasons with at least 250 minutes (validation: 823).

| Metric | M1, val | M1, test | Positions, val | Positions, test | Random, test |
|---|---|---|---|---|---|
| Silhouette | 0.106 | **0.100** | 0.025 | 0.012 | – |
| Same top-10 neighbours a season later | 30.2% | **28.0%** | 11.0% | 10.6% | 2.9% |

M1 beats the five positions on both metrics on the test seasons too. Silhouette: 0.100 against 0.012. Same top-10 neighbours a season later: 28.0% against 10.6% for positions and 2.9% by chance, and both pairs of test seasons agree (28.0% and 27.9%). Both M1 values are slightly below validation (0.106 and 30.2%), so the style space, fitted on 2013-2018, ages slowly. What does not work well: the silhouette stays low, so archetypes overlap and are labels for regions, not separate groups, and this metric favours M1 by design. The mix of styles has also moved: traditional bigs are only 1.5% of test rows (7.4% in train), while 3-and-D wings are 22.9% (15.1% in train), so nine archetypes from 2013-2018 describe today's league less evenly.

*Figure: `final_m1_vs_positions.png`*

## M2a: BPM in two seasons

656 test rows (validation: 417), players up to 25 years old.

| Model | MAE, val | MAE, test | RMSE, val | RMSE, test | MAE vs published BPM, val | MAE vs published BPM, test |
|---|---|---|---|---|---|---|
| **Random Forest** | 1.110 | **1.227** | 1.479 | **1.657** | 1.604 | **1.835** |
| Baseline: same BPM | 1.452 | 1.554 | 1.872 | 1.957 | 1.895 | 2.054 |
| Baseline: age curve | 1.696 | 1.749 | 2.319 | 2.263 | 2.183 | 2.364 |

MAE and RMSE use the shrunk target `bpm_t2`; "published BPM" is `bpm_t2_raw`.

| Gain in MAE (95% interval) | Validation | Test |
|---|---|---|
| over same BPM, shrunk target | 0.343 (0.253 to 0.437) | **0.328 (0.257 to 0.398)** |
| over same BPM, published BPM | 0.291 (0.194 to 0.388) | **0.219 (0.145 to 0.294)** |
| over age curve, shrunk target | 0.586 (0.436 to 0.750) | **0.523 (0.403 to 0.662)** |
| over age curve, published BPM | 0.579 (0.422 to 0.757) | **0.529 (0.405 to 0.676)** |

M2a clearly beats both baselines on test. MAE is 1.227, 21% below "same BPM" (1.554; gain 0.328, 95% interval 0.257 to 0.398) and 30% below the age curve (1.749; gain 0.523, interval 0.403 to 0.662). It is better than "same BPM" in each of the three seasons. The error is higher than on validation (1.110), but the "same BPM" baseline also got worse (1.452 to 1.554), so the gain is almost the same (0.343 on validation). Not everything held: R2 falls from 0.60 to 0.46 and RMSE rises from 1.479 to 1.657. Against published BPM, without shrinkage, the gain is smaller: 1.835 against 2.054, 11% (gain 0.219, interval 0.145 to 0.294), so part of the advantage on the main metric belongs to the shrunk scale. The model still does not find breakouts or collapses: players who end above +4 are underpredicted by 2.2 BPM points on average, and those below -2 are overpredicted by 1.5.

*Figure: `final_m2a_test.png`*

## M2b: starter in two seasons

Same rows. Share of real starters: validation 36.2%, test 35.4%.

| Model | Seasons | ROC-AUC | PR-AUC | F1* | Brier |
|---|---|---|---|---|---|
| **Random Forest** | validation | 0.845 | 0.767 | 0.699 | 0.155 |
| | **test** | **0.848** | **0.757** | **0.696** | **0.153** |
| Baseline: minutes only | validation | 0.798 | 0.710 | 0.667 | 0.178 |
| | test | 0.812 | 0.725 | 0.670 | 0.162 |
| Baseline: majority class | validation | 0.500 | 0.362 | 0.000 | 0.231 |
| | test | 0.500 | 0.354 | 0.000 | 0.229 |

*\* Threshold chosen on validation (0.333 for both models) and only applied on test. The validation F1 is therefore optimistic; with the threshold from the other season it is 0.671 for the forest and 0.657 for minutes.*

| PR-AUC gain over minutes | Gain | 95% interval |
|---|---|---|
| Validation | 0.057 | -0.000 to 0.110 |
| **Test** | **0.032** | **-0.008 to 0.074** |

Calibration on test (groups of similar size):

| Mean predicted probability | 0.10 | 0.15 | 0.21 | 0.25 | 0.51 | 0.65 | 0.73 | 0.92 |
|---|---|---|---|---|---|---|---|---|
| Real share of starters | 0.03 | 0.17 | 0.10 | 0.30 | 0.50 | 0.56 | 0.60 | 0.90 |

M2b ranks players well, but its advantage over minutes alone is not proven. On test ROC-AUC is 0.848 and PR-AUC 0.757, close to validation (0.845 and 0.767). The minutes baseline reaches PR-AUC 0.725, so the gain is 0.032 with a 95% interval from -0.008 to 0.074, which includes zero; on validation it was 0.057 (interval -0.000 to 0.110). ROC-AUC (0.848 against 0.812), F1 with the validation threshold (0.696 against 0.670) and Brier (0.153 against 0.162) also favour the model, but we computed no intervals for them. Calibration holds roughly: it lowers the Brier score from 0.161 to 0.153, and the mean probability is 0.39 against a real share of 0.35, but players with about 0.65-0.73 become starters in only 56-60% of cases. Outside the model's rows the probability is far too high, as on validation: 0.44 against 0.30 for players over 25, and 0.17 against 0.02 for young players with under 250 minutes. Among young players who do not start yet, the model is ahead of minutes on test (PR-AUC 0.422 against 0.369) but was behind on validation (0.434 against 0.457), so this remains open.

*Figure: `final_m2b_test.png`*

## SHAP

| Check on test | M2a | M2b |
|---|---|---|
| Largest additivity error, 656 M2 rows | 6.0e-14 | 1.8e-15 |
| Largest additivity error, all 1,716 player-seasons | 6.0e-14 | 1.9e-15 |
| Stable over seeds 0, 1, 2 (`is_stable`) | yes | yes |
| Most important group | overall impact | playing time |

The explanations hold on test. The parts add up to the model output on all 656 M2 rows and on all 1,716 player-seasons of the test seasons (largest error 6e-14, required 1e-6). Both models pass the stability criterion, even without its 25% tolerance: the same five groups lead for seeds 0, 1 and 2. The importances are almost the same as on validation: M2a depends on overall impact (1.22 BPM points on average; the next group has 0.13), M2b on playing time (20 percentage points) and then overall impact (9). One change: for M2b the fifth place goes to "team, style, awards" on test and to "shot profile" on validation; the two are almost equal. What SHAP does not give: causes. It also explains M2b before calibration, not the served probability.

*Figure: `final_shap_groups.png`*

### M3

| Check, 442 players of 2024-25 | M3 |
|---|---|
| Largest additivity error | 2.5e-7 (allowed 1e-5) |
| Stable over seeds 0, 1, 2 (`is_stable`) | yes; strict version (no tolerance): no |
| Most important groups (mean \|phi\|, % of the cap) | playing time 3.1, points per game 1.9, overall impact 1.4 |

M3, role B's salary model (XGBoost), is explained with the same method in `notebooks/05_shap.ipynb`, on the 442 players with at least 250 minutes in 2024-25. This is not a test-season evaluation: M3 has its own splits by contract year (role B), and 2024-25 is the latest season whose awards are in the data. M3 prices mainly playing time (3.1% of the cap on average), points per game (1.9%, a group that only M3 has) and overall impact (1.4%); every other group adds less than 0.4%. The parts add up to the output within 2.5e-7 (allowed 1e-5 for M3: XGBoost computes in single precision). M3 passes the stability criterion only thanks to its 25% tolerance: the first three groups are the same for every seed, but places 4 to 6 swap. Example: Bradley Beal's minutes and points raise his fair salary, his BPM of -1.1 lowers it, and the result, 13.5% of the cap, is far below his actual 35.7%. The figures are `shap_05_m3_groups.png` and `shap_06_m3_examples.png`.
