# Players: data, features, M1, M2 and SHAP of M2 and M3 (draft)

*Unless marked as test, model results are on the validation seasons (2019-20 and 2020-21). The test seasons (2021-22 to 2023-24) were evaluated once, at the end, with frozen models; all details are in `final_metrics_A.md`. A season is named by its start year: 2019 means 2019-20.*

## 1. Data and collection

We use three kinds of public sources:

- **NBA Stats** (through `nba_api`): season totals, per-100-possession stats, shot zones, player tracking and on/off ratings, from 2013-14;
- **Basketball-Reference** (a Kaggle dataset): advanced stats such as Box Plus/Minus (BPM), and awards, from 2000-01;
- **Salaries** (Kaggle datasets) and the salary cap (entered by hand).

The main table has one row per player and season: **7,440 rows** from 2013-14 to 2026-27. A row can be used for training (`train_eligible`) if the player played **at least 250 minutes** in a complete season (2013-14 to 2025-26). This leaves **5,399 rows**. The other rows are kept for player search, and the current season (498 rows) is used only for live forecasts.

We split the data by time, never at random: train 2013-2018, validation 2019-2020, test 2021-2023.

Players improve by about 1 BPM point per year at ages 19-21, change little from 23 to 26 and decline after 27. M2 therefore focuses on young players, who still change the most.

*Figures: `eda_01_distributions.png`, `eda_02_missingness.png`, `eda_04_bpm_age_curves.png`*

## 2. Preprocessing and feature engineering

We built **91 features** in nine groups:

| Group | Features | Examples |
|---|---|---|
| Identity and body | 8 | age, height, wingspan, draft pick |
| Box score per 100 possessions | 12 | points, rebounds, assists |
| Efficiency and usage | 10 | true shooting, usage |
| Shot profile | 10 | share and accuracy of five shot zones |
| Tracking | 16 | drives, touches, pull-up share (8 values + 8 "missing" flags) |
| Impact | 7 | BPM, VORP, on/off rating |
| Availability | 5 | games, starts, minutes per game |
| Change from last season | 12 | change in BPM, minutes, usage |
| Context | 11 | team rating, M1 archetype, awards |

**Missing values.** Missing tracking values get the median of the player's position, plus a flag. A missing award means no award, so it becomes 0. Undrafted players get pick 61 and a flag. Hustle stats are left out, because they do not exist before 2016-17. Other gaps are filled inside the linear models; tree models use them as they are.

**Leakage test.** A feature of season *t* must not use later seasons. An automatic test takes 200 random rows, deletes all later seasons, rebuilds the features and compares them. It **found a real leak**: the tracking medians came from all training seasons, so a 2013-14 row already contained information from later years. Now each row uses only medians known at the end of its own season. The fix changed 590 values in 479 rows. One exception remains and is documented: the M1 archetype comes from clusters fitted on all training seasons, without any target.

## 3. Targets

Both targets look two seasons ahead (*t+2*).

- **`bpm_t2`**: BPM in *t+2*. BPM over a few minutes is mostly noise, so we pull it toward replacement level (-2.0):
  `bpm_t2 = (BPM × minutes − 2.0 × K) / (minutes + K)`, with **K = 250** minutes.
- **`starter_t2`**: 1 if the player starts at least half of his games and plays at least half of the season in *t+2*, otherwise 0.

A player with no NBA game in *t+2* gets **-2.0** and 0. Without these players the models would only see those who succeeded (survivorship bias).

## 4. M1: play styles and similar players

**Method.** We describe style with 33 features (box score, shots, tracking, size). We scale them, reduce them to 15 components with PCA (90% of the variance) and group 2,411 training player-seasons with KMeans. The elbow method gives **k = 9**; the silhouette of k = 8 is practically equal. KMeans was better than Ward clustering at every k. Similar players are the nearest neighbours by cosine similarity in the same space.

**The nine archetypes** are: playmaking guard, primary scoring creator, perimeter scorer, 3-and-D wing, energy wing, scoring big, stretch big, traditional big and rim-running big.

**Comparison with the five classic positions:**

| Metric | M1 | Positions | Random | M1, test | Positions, test |
|---|---|---|---|---|---|
| Silhouette | 0.106 | 0.025 | – | **0.100** | 0.012 |
| Same top-10 neighbours one season later | 30.2% | 11.0% | 3.0% | **28.0%** | 10.6% |

M1 wins on both metrics, on validation and on test; the second is the fairer one, because the silhouette favours M1 by design. All silhouettes are low: styles overlap, and an archetype is not a separate group.

**League trend.** From 2013-14 to 2025-26, 3-and-D wings grow from 13% to 21% of players, while traditional bigs almost disappear (13% to 2%).

*Figures: `m1_01_choose_k.png`, `m1_02_pca_archetypes.png`, `m1_03_pca_by_archetype.png`, `final_m1_vs_positions.png`*

## 5. M2: the future of young players

M2 covers players up to 25 years old: 1,094 training rows and 417 validation rows and 656 test rows. Seasons with more minutes get more weight. All models are tuned with expanding-window cross-validation inside the training seasons.

### M2a: BPM in two seasons

| Model | MAE | RMSE | MAE, test |
|---|---|---|---|
| **Random Forest (chosen)** | **1.110** | **1.479** | **1.227** |
| LightGBM | 1.133 | 1.494 | |
| Ridge | 1.181 | 1.546 | |
| Decision tree | 1.227 | 1.631 | |
| 15 most comparable past players | 1.325 | 1.835 | |
| Baseline: same BPM as now | 1.452 | 1.872 | 1.554 |
| Baseline: average for the age | 1.696 | 2.319 | 1.749 |

The Random Forest has the lowest error: 24% below "same BPM" and 35% below the age curve. However, a straight line on current BPM alone already gives 60% of the gain over "same BPM" (MAE 1.246). The model is also careful: it underestimates players who end above +4 by 2.3 points on average, so it does not find breakouts.

**Test.** The error rises to 1.227, but the "same BPM" baseline also gets worse (1.554), so the model is still 21% better (gain 0.328, 95% interval 0.257 to 0.398) and 30% better than the age curve. RMSE is 1.657, against 1.957 for "same BPM". Measured against published BPM, without our shrinkage, the gain is smaller: 11% (1.835 against 2.054).

*Figures: `m2_01_predicted_vs_actual.png`, `m2_02_error_by_age.png`, `m2_03_feature_importance.png`, `final_m2a_test.png`*

### M2b: starter in two seasons

In validation, 36.2% of the young players are starters two seasons later. Among those who do not start yet, it is 21.4%.

| Model | ROC-AUC | PR-AUC | F1* | Brier | PR-AUC, test |
|---|---|---|---|---|---|
| **Random Forest (chosen)** | **0.845** | **0.767** | **0.671** | **0.155** | **0.757** |
| LightGBM | 0.846 | 0.774 | 0.677 | 0.149 | |
| Logistic regression | 0.834 | 0.751 | 0.669 | 0.158 | |
| Baseline: minutes only | 0.798 | 0.710 | 0.657 | 0.178 | 0.725 |
| Baseline: majority class | 0.500 | 0.362 | 0.000 | 0.231 | 0.354 |

*\* The threshold for each validation season was chosen on the other one, which is more honest than choosing it on the same rows.*

**Model choice.** We chose the Random Forest once, on validation, and then fixed it. LightGBM leads by only 0.007 in PR-AUC (interval -0.013 to 0.028), which is within noise, while the forest has more stable SHAP explanations, and they are in probability points.

**Validation.** The gain over the minutes baseline is 0.057, with an interval from -0.000 to 0.110. It is likely but **borderline**. Isotonic calibration, fitted only on training seasons, turns the scores into probabilities and lowers the Brier score from 0.160 to 0.155.

**Test.** The model ranks as well as before (ROC-AUC 0.848, PR-AUC 0.757, F1 0.696 with the validation threshold, Brier 0.153). But minutes alone reach 0.725, so the gain is only 0.032, with an interval from -0.008 to 0.074. It includes zero: **we cannot show that M2b ranks players better than minutes alone**. Its calibrated probabilities remain useful (Brier 0.153 against 0.162 for minutes).

*Figures: `m2_04_roc_pr.png`, `m2_05_calibration.png`, `final_m2b_test.png`*

## 6. SHAP: why the model says so

SHAP splits a forecast into a starting value plus one contribution per feature. We add them up within the nine feature groups, so a scout sees reasons like "playing time" and not 91 numbers. M2b is explained before calibration, because calibrated probabilities cannot be split into parts.

- **Additivity.** The parts add up to the model output on all 417 validation rows (largest error below 1e-13, required 1e-6), on all 656 test rows and on all 1,716 player-seasons of the test seasons.
- **Stability.** With three random seeds, both models keep the same five most important groups, on validation and on test.
- **M2a** depends almost only on overall impact (1.26 BPM points on average; the next group has 0.13).
- **M2b** depends on playing time (20 percentage points), then overall impact (9).
- **M3** (role B's salary model, XGBoost) is explained the same way, in shares of the salary cap, on 442 players of 2024-25. It depends on playing time (3.1% of the cap on average), points per game (1.9%) and overall impact (1.4%). The parts add up within 2.5e-7 (allowed 1e-5, because XGBoost computes in single precision). The first three groups are the same for every seed; places 4 to 6 swap, so M3 passes the stability rule only with its 25% tolerance.

**Examples from the live season (2026-27):**

- **Cooper Flagg** (forecast BPM +6.7): mainly his high current impact, plus a small bonus for scoring and for being only 20.
- **Victor Wembanyama** (+6.2): his current BPM of 16.2 explains nearly the whole forecast.
- **Scoot Henderson** (-1.7): his current BPM of -5.9 pulls both forecasts down.
- **Bradley Beal** (M3, 2024-25): his minutes and points raise his fair salary, his BPM of -1.1 lowers it. Fair: 13.5% of the cap; actual: 35.7%.

*Figures: `shap_01_global_groups.png`, `shap_02_beeswarm_m2a.png`, `shap_03_beeswarm_m2b.png`, `shap_04_examples.png`, `final_shap_groups.png`, `shap_05_m3_groups.png`, `shap_06_m3_examples.png`*

## 7. Career forecast: the next five years

**Method.** For a current player we find past players who looked like him at the same age, then follow what they did next. The player's last two seasons are averaged, weighted by minutes. Candidates are B-Ref seasons from 2000 with at least 250 minutes, within one year of his age, whose next five years are already known. From these we take the 30 nearest in three equally weighted parts: style (the box-score space of M1), BPM, and share of team minutes. Each analog's change over the next 1-5 years is added to the player's current numbers. This gives a P10/P50/P90 band per year and the chance that he is still in the league. A season out of the league or under 250 minutes counts as BPM -2.0. The forecast stops at age 40. Salary is M3's fair share of the cap, kept flat. For draft picks, `pick_expectations` gives the year-3 outcomes of every player drafted within 5 picks since 2000, including the ones who never played an NBA game.

**Split.** We backtested on past "as-of" years. Inputs were seasons up to that year only, and a test overwrites all later seasons to prove it. We tuned on as-of years 2008-2010 (truth up to 2015) and evaluated once on 2015-2020 (truth up to 2025): 2,436 player-years. The best of 162 tuning settings was within noise of the defaults (interval -0.005 to 0.021), so the defaults were kept.

**Results (2015-2020).**
- **BPM with the -2.0 rule:** error 1.26 to 1.00 over years 1-5, against 1.44 to 1.66 for the average aging curve. The gain is 0.18 to 0.66 per year, and every interval is above zero. Most of this gain is the -2.0 point mass, see below.
- **Bands:** the P10-P90 band covers 81-84% of real outcomes (target 75-85%).
- **Survival:** the forecast beats the survival rate by age on every horizon (Brier 0.179 against 0.232 in year 5) and the age x minutes rate from year 2 on.

**The honest finding.** The gain comes from predicting *who drops out or loses his role*. When the player keeps a regular role (250+ minutes), the forecast **ties the aging curve**: for BPM the gain is 0.01, with an interval from -0.02 to 0.05, and points, rebounds and assists are no better.

Most of the headline gain is captured by a simple rule. After the final run we added a diagnostic baseline: predict -2.0 when fewer than half of the same age and minutes group still play 250+ minutes, otherwise use the aging curve. This rule removes about 60% of the gain. Against it, the forecast still wins by 0.15-0.21 per year (mean 0.17, interval 0.14-0.21): a real but modest advantage, not the 0.18-0.66 that the plain aging curve suggests.

**Limitations.**
- The bands for points, rebounds and assists are too narrow (69-76% coverage in later years).
- Stars are under-forecast: coverage is 69% for players with BPM 5 or more. The 2016 examples (Giannis, Harden, LeBron) all ended up above the median.
- The analog careers are from 2000-2015, an older league.
- Salary was not tested, because M3 was trained on 2014-2020.
- Seasons abroad count as out of the league.

**Deviations from the methodology.**
- The methodology's analog method (Algorithm 1) is for rookies. Here it is used for every player, with age within one year and no pick filter.
- The analogs come from a box-score-only space (the tracking data starts in 2013) with 30 analogs instead of 25.
- There is no M2 shift, and salary is flat instead of an M3 path.
- The draft-pick numbers use the full NBA draft list. Role B's P1 peer list contains only players with B-Ref rows, so it misses the ones who never played; at pick 50, 77 of 264 peers never played.

*Figures: `career_mae_by_horizon.png`, `career_coverage_by_horizon.png`, `career_survival_calibration.png`, `career_showcase_2016.png`. Details: `career_forecast_backtest.md`.*

## 8. Limitations

- **Validation results were slightly optimistic**, because we also used these seasons to choose the models. On test, the M2a error is higher (MAE 1.227 against 1.110, R² 0.46 against 0.60), although its gain over "same BPM" is almost the same (0.328 against 0.343).
- **M2b is not proven better than minutes.** Its PR-AUC gain fell from 0.057 to 0.032 on test, and both intervals include zero.
- **M1 ages slowly.** Its neighbours are a little less stable on test (28.0% against 30.2%), and traditional bigs are now only 1.5% of players: the archetypes were fitted on 2013-2018.
- **Little data for tuning.** The target is known only two seasons later, so there are only two cross-validation folds.
- **M2b is weaker for some players.** For those who do not start yet, results are mixed: behind minutes on validation (PR-AUC 0.434 against 0.457), ahead on test (0.422 against 0.369). For players over 25 it is too high (test: 44% predicted, 30% real), and also for young players under 250 minutes (17% predicted, 2% real).
- **Live season.** Games, starts and VORP are scaled to 82 games. We cannot validate this, because we have no mid-season data from past years.
- **Little defensive data.** "3-and-D" describes the shots a player takes, not how well he defends.
- **SHAP explains the model**, not the real causes of a player's development.

---

# Slides for my part (6)

**1. Data: 14 seasons of NBA players**
- 7,440 player-seasons from NBA Stats and Basketball-Reference, plus salaries
- 5,399 usable for training (at least 250 minutes)
- Split by time: train 2013-18, validation 2019-20, test 2021-23
- *Figure: `eda_04_bpm_age_curves.png`*

**2. Features without looking into the future**
- 91 features in nine groups
- The automatic leakage test found a real leak, and we fixed it
- Targets two seasons ahead; players who left get -2.0
- *Figure: `eda_02_missingness.png`*

**3. M1: nine play styles instead of five positions**
- PCA + KMeans, k = 9
- 30% of the closest neighbours stay the same a year later (positions: 11%); on test 28%
- 3-and-D wings grow, traditional bigs almost disappear
- *Figure: `m1_02_pca_archetypes.png`*

**4. M2a: how good will he be in two seasons?**
- Random Forest: error 1.110, 24% lower than "same BPM as now"
- Careful model: it does not find breakouts
- Test: error 1.227, 21% lower than "same BPM"; the gain is confirmed
- *Figure: `final_m2a_test.png`*

**5. M2b: will he be a starter?**
- PR-AUC 0.767, against 0.710 for minutes only: likely better, but borderline
- Random Forest chosen over LightGBM: equal within noise, more stable explanations
- Test: PR-AUC 0.757 against 0.725; the interval of the gain includes zero, so it is not proven
- *Figure: `final_m2b_test.png`*

**6. SHAP: every forecast comes with reasons**
- BPM forecast: current impact; starter forecast: playing time; fair salary (M3): playing time, points per game, impact
- Same top-5 groups for three random seeds (near ties may swap)
- Examples: Flagg, Wembanyama, Henderson; Beal's fair salary 13.5% of the cap against 35.7% actual
- *Figure: `shap_04_examples.png`*
