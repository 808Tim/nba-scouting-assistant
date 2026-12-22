# Career forecast: backtest (step 3)

Code: `src/tools/career_forecast.py` (forecast), `src/tools/career_backtest.py` (backtest, baselines, metrics, figures).
Notebook: `notebooks/09_career_forecast.ipynb` (runs top to bottom; all numbers below come from it).
Figures: `reports/figures/career_*.png`. Dev grid: `reports/career_tuning_dev.csv`.

## Setup

**Change to the plan's split, to avoid look-ahead in tuning.** The as-of years are split by time:

| Part | As-of years | Truth seasons | Analog pool (base seasons) | Players x years |
|---|---|---|---|---|
| dev (tuning) | 2008-2010 | up to 2015-16 | 2000-2003 .. 2000-2005 | 1,130 |
| final (run once) | 2015-2020 | up to 2025-26 | 2000-2010 .. 2000-2015 | 2,436 (765 players) |

Every dev outcome is known by the end of 2015-16, the first final as-of year, so the tuning did not use any season the final evaluation forecasts.

**Backtest players.** Every B-Ref player with at least 250 minutes in season `as_of`, forecast for h = 1..5. The age-40 cap applies, which removes 150 player-horizons. Inputs are B-Ref seasons up to `as_of` only: the player profile, the analog pool `trajectories(as_of)`, the style space and the baselines. The truth comes from the full trajectory table and is joined only for scoring. Tests check this by overwriting every season after `as_of` with impossible values: the forecasts and baselines stay identical.

**Salary is not evaluated.** M3 was trained on contracts of 2014-2020, which overlap the final as-of years, so its fair salary would leak.

**Fix before the backtest.** The displayed stat triples (bpm, mpg, pts, reb, ast, dbpm, blk, stl) now use only analogs with at least 250 minutes in s+h. They mean "if he plays a regular role (250+ minutes)". The flag `few_survivors` is added when fewer than 5 such analogs remain; this applied to 13-14% of final player-horizons. `bpm_rule` and `p_in_league` are unchanged.

**Baselines.** They use the same player profile and the same pool, with no data after `as_of`.
- (a) **Aging:** the current value plus the mean change from s to s+h over pool rows within 1 year of the player's age. For bpm_rule the change is taken on bpm_rule, so the -2.0 rule counts the same way. For box stats only pool rows with 250+ minutes at s+h count.
- (b) **Persistence:** the current value unchanged.
- (c) **Survival:** the survival rate by age (±1 year). A stronger version also groups by minutes share (<0.2, 0.2-0.4, >0.4 of team minutes).

Intervals are 95% bootstrap intervals over 2,000 draws. Each draw resamples players, not rows, because one player appears in up to 6 as-of years.

## Tuning (dev only)

The objective was the mean over h of the MAE of the bpm_rule P50. The grid had 162 points:
- k in {20, 30, 50};
- weights for the style, BPM and minutes blocks, each in {0.5, 1, 2};
- the analog base: a single season, or the same two-season blend as the player.

| | k | weights (style/bpm/min) | analog base | dev MAE |
|---|---|---|---|---|
| best | 50 | 0.5 / 2 / 2 | blend | 1.191 |
| default | 30 | 1 / 1 / 1 | single | 1.199 |

The best point beats the default by 0.008. The bootstrap interval by player is [-0.005, 0.021], which includes 0. The gain is within noise, so **the defaults are frozen**: k = 30, equal block weights, single-season analog base. The same holds for each grid dimension: k = 50 is slightly better everywhere, but by less than 0.01. The final years were then run once. Nothing in the model changed after that run. Diagnostic baselines (marked below) were added afterwards; a one-off check confirmed that the model columns were identical before and after.

## Results on the final as-of years 2015-2020

### BPM with the -2.0 rule

| h | n | MAE model | MAE (a) aging | MAE (b) unchanged | gain vs (a) [95% CI] | P10-P90 coverage | mean width |
|---|---|---|---|---|---|---|---|
| 1 | 2429 | **1.26** | 1.44 | 1.50 | 0.18 [0.14, 0.22] | 81.4% | 4.3 |
| 2 | 2421 | **1.21** | 1.52 | 1.66 | 0.32 [0.27, 0.37] | 81.4% | 4.2 |
| 3 | 2413 | **1.13** | 1.60 | 1.78 | 0.46 [0.40, 0.53] | 82.8% | 4.0 |
| 4 | 2403 | **1.06** | 1.63 | 1.86 | 0.56 [0.49, 0.64] | 83.6% | 3.8 |
| 5 | 2379 | **1.00** | 1.66 | 1.91 | 0.66 [0.57, 0.75] | 84.4% | 3.4 |

**Against the median version of baseline (a)** (diagnostic, added after the first final run). The truth has a point mass at -2.0; a median can sit on such a mass and a mean cannot. So (a) was recomputed with the median change from s to s+h instead of the mean:

| h | MAE model | MAE (a) mean | MAE (a) median | gain vs (a) mean [95% CI] | gain vs (a) median [95% CI] | share of gain remaining |
|---|---|---|---|---|---|---|
| 1 | 1.260 | 1.436 | 1.436 | 0.176 [0.136, 0.216] | 0.177 [0.136, 0.216] | 100% |
| 2 | 1.206 | 1.524 | 1.519 | 0.318 [0.268, 0.366] | 0.313 [0.263, 0.361] | 98% |
| 3 | 1.134 | 1.598 | 1.591 | 0.464 [0.402, 0.526] | 0.457 [0.395, 0.517] | 98% |
| 4 | 1.060 | 1.625 | 1.616 | 0.564 [0.488, 0.639] | 0.556 [0.481, 0.631] | 98% |
| 5 | 0.999 | 1.658 | 1.656 | 0.660 [0.572, 0.747] | 0.657 [0.570, 0.744] | 100% |
| mean | 1.132 | 1.568 | 1.563 | 0.437 [0.380, 0.492] | 0.432 [0.376, 0.487] | 99% |

Switching (a) from mean to median changes its MAE by less than 0.01, and 98-100% of the gain remains on every horizon. **Caveat:** this does not fully test the point-mass explanation. Even the median version gives every player of the same age the same shift, so it still cannot put an individual player on -2.0. What the analogs add is a *player-specific* chance of dropping out or falling below 250 minutes. Baseline (d) below isolates it.

**Against baseline (d): survival threshold + aging** (diagnostic, added after the final run; the model was not changed). (d) predicts -2.0 when fewer than 50% of pool rows of the same age (±1) and minutes group still played 250+ minutes at s+h. Otherwise it predicts the current BPM plus the aging change among those who did. It uses the same pool and no data after `as_of`. The variant (d-alt) uses the bpm_rule change of (a) instead.

| h | MAE model | MAE (a) | MAE (d) | MAE (d-alt) | (d) predicts -2.0 | gain vs (d) [95% CI] | gain vs (d-alt) [95% CI] | share of gain over (a) remaining |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.260 | 1.436 | 1.405 | 1.410 | 2% | 0.145 [0.107, 0.183] | 0.151 [0.110, 0.190] | 82% |
| 2 | 1.206 | 1.524 | 1.356 | 1.370 | 17% | 0.150 [0.109, 0.191] | 0.165 [0.120, 0.208] | 47% |
| 3 | 1.134 | 1.598 | 1.322 | 1.351 | 23% | 0.188 [0.142, 0.232] | 0.217 [0.168, 0.266] | 41% |
| 4 | 1.060 | 1.625 | 1.267 | 1.302 | 30% | 0.207 [0.156, 0.256] | 0.242 [0.186, 0.298] | 37% |
| 5 | 0.999 | 1.658 | 1.177 | 1.195 | 45% | 0.179 [0.127, 0.234] | 0.196 [0.140, 0.255] | 27% |
| mean | 1.132 | 1.568 | 1.306 | 1.326 | 23% | 0.174 [0.138, 0.208] | 0.194 [0.156, 0.233] | 40% |

**The gain shrinks a lot but does not disappear.**
- **What (d) explains:** a simple rule that knows which age x minutes groups usually end at -2.0 removes about 60% of the gain over (a), and about 73% at h=5. Most of the headline gain is the -2.0 point mass, captured at group level, not anything specific to the player.
- **What remains:** the model still beats (d) on every horizon by 0.15-0.21 BPM, and every interval excludes zero.
- **Where the rest comes from:** not a better in/out call. Measured as "P50 = -2.0" against "truth = -2.0", the model is right 78% / 72% / 74% of the time at h = 1 / 3 / 5, and (d) 82% / 72% / 70%. The likely source is that a weighted median over 30 analogs can land between -2.0 and his current level for borderline players, where a hard 50% threshold must choose one side. This explanation is a reading of the numbers, not a tested result.
- **What the gain is not:** for players who keep a regular role the model still only ties the aging curve.

The analog P50 beats the better baseline, aging (a), on every horizon, and every interval excludes 0. The model's error *falls* with h while the baselines' error rises, and the reason matters.
- With the -2.0 rule, the truth has a point mass: 20% of player-horizons at h=1 and 55% at h=5 are exactly -2.0.
- The analogs know, player by player, who is likely to drop out or fall below 250 minutes. When that is more likely than not, the P50 sits exactly on -2.0. A mean-based aging change can never land on -2.0.
- A median version of (a) does not close the gap (next table).

So the gain is real, but it comes from **predicting who drops out or loses his role, not from forecasting BPM better for those who play** (see the conditional BPM row below). The P50 also lands on -2.0 more often than the truth does (69% vs 55% at h=5). MAE rewards that, but it means the P50 alone is a pessimistic summary for fringe players. Coverage is 81-84% on every horizon, inside the 75-85% target, with bands of about 3.4-4.3 BPM.

### Box stats, conditional on playing 250+ minutes at as_of + h

MAE of the P50, then coverage of P10-P90. Shown for h = 1 / 3 / 5; all h are in the notebook.

| stat | MAE model | MAE (a) | MAE (b) | coverage |
|---|---|---|---|---|
| bpm | 1.43 / 1.65 / 1.82 | 1.41 / 1.68 / 1.83 | 1.48 / 1.91 / 2.18 | 79 / 77 / 76% |
| mpg | 3.92 / 5.13 / 5.71 | 3.91 / 5.17 / 5.74 | 4.14 / 5.71 / 6.33 | 85 / 80 / 77% |
| pts | 2.47 / 3.55 / 4.13 | 2.43 / 3.43 / 4.02 | 2.62 / 3.94 / 4.69 | 76 / 73 / 73% |
| reb | 0.91 / 1.19 / 1.32 | 0.90 / 1.20 / 1.37 | 0.94 / 1.28 / 1.48 | 74 / 74 / 74% |
| ast | 0.63 / 0.88 / 1.05 | 0.63 / 0.88 / 1.03 | 0.66 / 0.95 / 1.11 | 75 / 72 / 69% |
| dbpm | 0.64 / 0.75 / 0.80 | 0.64 / 0.76 / 0.78 | 0.64 / 0.77 / 0.79 | 80 / 81 / 78% |
| blk | 0.145 / 0.178 / 0.189 | 0.148 / 0.190 / 0.219 | 0.148 / 0.186 / 0.212 | 77 / 77 / 77% |
| stl | 0.188 / 0.223 / 0.240 | 0.191 / 0.232 / 0.251 | 0.197 / 0.255 / 0.278 | 80 / 78 / 78% |

For players who keep a regular role, the analogs are **about as good as the aging curve and not better**.
- Every stat beats persistence (b) from h=2 on, except DBPM at h=5 (0.80 vs 0.79).
- Against aging (a), blocks and steals are slightly better, points slightly worse (by about 0.1), and the rest are tied.
- For conditional BPM the gain over (a) is 0.01, with interval [-0.02, 0.05]: no evidence either way.

The bands are slightly too narrow. Coverage is 69-85%, below 75% for points, rebounds and assists at longer horizons. The likely reason is that 30 weighted analogs understate the spread of career paths for scorers and playmakers.

### Survival (p_in_league)

| h | base rate | Brier model | Brier (c) age | Brier (c) age x minutes | gain vs age [95% CI] | gain vs age x minutes [95% CI] |
|---|---|---|---|---|---|---|
| 1 | 0.89 | **0.085** | 0.093 | 0.085 | 0.008 [0.005, 0.011] | 0.000 [-0.002, 0.002] |
| 2 | 0.78 | **0.134** | 0.162 | 0.140 | 0.028 [0.023, 0.033] | 0.006 [0.003, 0.011] |
| 3 | 0.68 | **0.160** | 0.202 | 0.171 | 0.041 [0.034, 0.048] | 0.011 [0.005, 0.016] |
| 4 | 0.58 | **0.173** | 0.225 | 0.190 | 0.053 [0.044, 0.061] | 0.017 [0.010, 0.024] |
| 5 | 0.50 | **0.179** | 0.232 | 0.197 | 0.052 [0.043, 0.062] | 0.018 [0.010, 0.025] |

Calibration, all h pooled:

| predicted | n | mean predicted | observed |
|---|---|---|---|
| < 0.3 | 1008 | 0.17 | 0.14 |
| 0.3-0.5 | 1318 | 0.41 | 0.33 |
| 0.5-0.6 | 897 | 0.55 | 0.45 |
| 0.6-0.7 | 1113 | 0.65 | 0.60 |
| 0.7-0.8 | 1514 | 0.75 | 0.70 |
| 0.8-0.9 | 2039 | 0.85 | 0.82 |
| 0.9-0.95 | 1673 | 0.92 | 0.92 |
| >= 0.95 | 2483 | 0.98 | 0.96 |

The survival forecast is the strongest part.
- It beats the age baseline on every horizon by a clear margin.
- It also beats the stronger age x minutes baseline from h=2 on; at h=1 they tie.
- It is slightly optimistic in the middle of the range: predicted 0.41, observed 0.33. The age x minutes baseline has the same tilt.
- Likely cause: in 2015-2020 the league turned over its fringe players faster than in the 2000s careers that make up the pool. Isotonic recalibration on dev years could fix it. It was not done, to keep this step to the agreed tuning.

### Bias by current level (diagnostic)

| current BPM | n | mean (actual - P50) | coverage |
|---|---|---|---|
| < -2 | 3484 | +0.12 | 86% |
| -2..0 | 4332 | +0.26 | 84% |
| 0..2 | 2667 | +0.52 | 81% |
| 2..5 | 1163 | +0.26 | 80% |
| >= 5 | 399 | +0.38 | **69%** |

The P50 is low on average at every level, which matches the P50's lean towards -2.0. For the best players (current BPM >= 5), coverage drops to 69%. Their analogs regress towards the mean faster than real stars did in 2016-2025.

### 2016 showcase

Players were chosen by a rule fixed before looking at any forecast: in 2016-17, at ages 22, 27 and 32, the player with the most minutes (at least 1,500). The rule picked Giannis Antetokounmpo, James Harden and LeBron James (`career_showcase_2016.png`). The rule favours stars, so this is a hard case and not a typical one.
- **Giannis:** the P50 stays flat around 5 BPM. His real BPM was 9-11.5 from 2018-19 on, above the P90 in 3 of 5 years.
- **Harden:** above the band in years 2-3, then inside it as he declined.
- **LeBron:** at or just above the P90 every year. The forecast expected the usual decline at 33-37, which did not happen.

All three had P(in league) of 82-100%, and all three stayed in the league. This is the bias by level above, shown on real cases: the forecast is useful for the *range* of typical careers and too conservative for outliers.

## Success criteria from the plan

| Criterion | Result | Pass? |
|---|---|---|
| bpm_rule MAE below baseline (a) on at least 3 of 5 horizons | 5 of 5, every 95% interval excludes 0 | **PASS** |
| P10-P90 coverage 75-85% (bpm_rule) | 81.4-84.4% on every h | **PASS** |
| P10-P90 coverage 75-85% (box stats, extra check) | 68.9-85.2%; pts, reb and ast fall below 75% at h >= 3 | **FAIL** |
| Brier better than the age baseline | better on every h, mean gain 0.036 [0.031, 0.042] | **PASS** |

## Limitations

- **Where the BPM gain comes from.** The bpm_rule gain comes from survival and role prediction. For players who keep a regular role, the analogs only tie the aging curve. The P50 sits on -2.0 more often than reality, so the website should show the band and P(in league), not the P50 alone.
- **Stars and outliers.** The forecast is too conservative for them (coverage 69% for current BPM >= 5), and the bands for counting stats are about 5 points too narrow.
- **Era shift.** The pool covers base seasons 2000-2015 and is scored on 2016-2025. Scoring rose and the league turned over fringe players faster, which may explain the optimistic middle of the survival curve and the narrow points bands.
- **Dev pool size.** The dev pool is small (base seasons 2000-2003 to 2000-2005, 1,400-2,200 rows) compared with the final pool (4,000-6,000 rows). A tuning choice on dev may not carry over. Since the gains were within noise, only the defaults were used.
- **Leaving the league.** "Out of the league" means no NBA B-Ref row, so seasons abroad and full-season injuries count as -2.0. This follows the project rule.
- **Salary** was not evaluated (M3 leakage, see above). The live forecast keeps it flat (flag `salary_flat`).
- **Diagnostics added after the final run.** The median aging baseline, the conditional BPM row and the bias by level were added after the first final run, to explain the results. They change no model output: before the notebook was written, a one-off check confirmed that the model columns of a rerun were identical to the first final run.
