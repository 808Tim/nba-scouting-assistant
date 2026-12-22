# P1 time-machine backtest

The backtest covers **all 360 picks of the 2015-2020 drafts**, including the 31 draftees who never played an NBA game. For each draft year the notebook (`notebooks/06_p1_p2.ipynb`) fits its point-in-time M1, M2 and M3 overrides. It then calls the served `simulate()` with only the pick and the draft date, and the retained analog model `simulate_p1()`. The actual year-3 outcome is replacement BPM (-2.0) when the player has no year-3 B-Ref row, fewer than 250 minutes, or no BPM. A draftee who never played gets -2.0, no contract, and actual verdict DON'T TAKE. Peers and actuals use the same replacement helper (`_replacement_adjusted_bpm`).

## Two bugs fixed (December 2026)

1. **Look-ahead.** `_slot_peers` and `_simulate_slot_baseline` treated the `as_of` season as already played: `completed_through = min(as_of, LIVE_SEASON - 1)`. On draft day (June of `as_of`) that season has not started. For example, `as_of = 2016` used the 2014 draft class, whose year 3 is 2016-17. Both now use `completed_through = min(as_of - 1, LIVE_SEASON - 1)`.
   - The league value normalizer `_league_vi_median()` also used every season up to 2025 for any date. It is now limited to seasons up to `completed_through`.
   - The notebook used to patch this normalizer by hand for the backtest. That patch is removed, because the module now applies the cutoff itself.
   - A test overwrites every B-Ref and `player_seasons` season from `as_of` onwards and checks that `simulate()` returns the same output.
2. **Survivorship.** `_slot_history` was built from B-Ref career records, which contain only players who appeared in the NBA. So draftees who never played were missing from the peers: 31 of the 360 picks in 2015-2020. The old backtest also scored only the 329 who played.
   - The history now starts from the full NBA draft list (`data/raw/nba_api/draft_history.parquet`), matched to B-Ref by `career_forecast.draft_list()`, the same matching that `pick_expectations` uses.
   - A draftee who never played has the peer id `nba_<NBA person id>`. He counts as -2.0 BPM and 0 minutes in every year.
   - Pick numbers are now the NBA's official ones. The first cohort is the 2000 draft, because B-Ref seasons start in 2000-01. B-Ref has no year 1 or 2 for the 1998-99 drafts.

**Checked and unchanged:**
- **`_eligible_calibration_rows`** is correct. Horizon `year` of cohort `d` is season `d + year - 1`, so the condition `d + year <= as_of` already means "completed before the draft".
- **`_calibration_rows`** is correct. Donors are drafted by `cohort - 5`, so their five seasons end by `cohort - 1`.
- **The rows-only comparator `_slot_peers_rows_only`** selects drafts by `as_of - 5` (correct). It feeds `_simulate_slot_baseline`, so the cutoff fix applies to it too.
- **`simulate_p1()`** analog selection uses drafts by `as_of - 5` (correct). Its value normalizer now has the same cutoff. Its backtest numbers are identical before and after, because the notebook already applied that cutoff by hand.

**Not fixed (out of scope, recorded as limitations):**
- `simulate_p1()` donors and calibration targets still come from B-Ref career records, so they exclude never-played draftees.
- `simulate_p1()` needs the age at draft, which is unknown for those 31 draftees (the draft list and combine data have no birth date). It is therefore scored on the 285 draftees from 2016-2020 with a known age. 2015 is a cold start with no M2 training targets, as before.

## Results, old vs new

"Old" is the previous run: 329 draftees, look-ahead cutoff, peers without never-played draftees. "New" is this run: 360 draftees, both fixes. Nothing was tuned.

| Served `simulate()`, all draft years pooled | Old | New |
|---|---:|---:|
| Draftees scored | 329 | 360 |
| Actual TAKE rate | 34.0% | 31.1% |
| Year-3 P10-P90 coverage (target 80%) | 78.1% | 77.2% |
| Mean interval width (BPM) | 4.49 | 3.65 |
| Median absolute error of P50 (BPM) | 0.90 | 0.60 |
| Peers per forecast | 171.7 | 161.5 |
| Verdict hit rate | 66.3% | 69.2% |
| Always DON'T TAKE hit rate | 66.0% | 68.9% |
| TAKE calls (precision) | 7 | 5 (60%) |

**Does the verdict beat "always DON'T TAKE"? No.** On all 360 draftees the served verdict is right 69.2% of the time, against 68.9% for always saying DON'T TAKE. The gain is +0.3 points, with a 95% interval of -0.8 to +1.7 points (bootstrap over draftees). The verdict says TAKE only 5 times in 360 draftees, so it is almost always DON'T TAKE. The old run showed the same result (66.3% against 66.0%).

| Pooled, new run | Draftees | Verdict hit | Always DON'T TAKE | Gain (95% CI), points | TAKE calls (precision) | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Served slot `simulate()` | 360 | 69.2% | 68.9% | +0.3 (-0.8, +1.7) | 5 (60%) | 77.2% |
| Rows-only comparator | 360 | 68.1% | 68.9% | -0.8 (-2.5, +0.8) | 9 (33%) | 82.8% |
| Analog `simulate_p1()`, age known | 285 | 65.3% | 68.8% | **-3.5 (-6.7, -0.7)** | 20 (25%) | 80.5% |
| Served slot, same 285 draftees | 285 | 69.1% | 68.8% | +0.4 (-1.1, +1.8) | 5 (60%) | 76.1% |

**What the table shows:**
- The retained analog model is **worse** than always DON'T TAKE, and its interval excludes zero. Most of its 20 TAKE calls are wrong.
- The served slot forecast keeps its bands near the 80% target: 77.2% overall, but below target in 2017 and 2018 (71.7% and 73.3%).
- On the same 329 draftees as the old run, the fixed forecast covers 75.1% (old: 78.1%). About 3 points of the old coverage came from the look-ahead.
- The bands are narrower (3.65 against 4.49 BPM). The extra never-played peers and the extra peers without a year-3 row put more mass at exactly -2.0.

| Draft year | Draftees | Never played | Coverage (80% target) | Width | Median abs. error | Peers, avg. | Peers without y3 row | Verdict hit | Always DON'T TAKE | TAKE calls | Rows-only coverage | P1 analog coverage (n) | P1 analog verdict hit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 60 | 16 | 76.7% | 3.62 | 0.60 | 135.3 | 35.0% | 61.7% | 61.7% | 0 | 83.3% | 79.5% (44) | n/a |
| 2016 | 60 | 5 | 80.0% | 3.63 | 0.47 | 145.8 | 35.0% | 76.7% | 75.0% | 1 | 85.0% | 81.8% (55) | 67.3% |
| 2017 | 60 | 3 | 71.7% | 3.62 | 0.75 | 156.3 | 34.9% | 68.3% | 70.0% | 1 | 76.7% | 70.2% (57) | 61.4% |
| 2018 | 60 | 3 | 73.3% | 3.65 | 0.60 | 166.8 | 34.6% | 65.0% | 63.3% | 1 | 78.3% | 77.2% (57) | 63.2% |
| 2019 | 60 | 2 | 78.3% | 3.64 | 0.50 | 177.3 | 34.6% | 71.7% | 73.3% | 1 | 85.0% | 86.2% (58) | 65.5% |
| 2020 | 60 | 2 | 83.3% | 3.72 | 0.47 | 187.8 | 33.9% | 71.7% | 70.0% | 1 | 88.3% | 87.9% (58) | 69.0% |

| Draft year | Old: draftees | Old: coverage | New: coverage | Old: verdict hit | New: verdict hit | Old: always DON'T TAKE | New: always DON'T TAKE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 44 | 72.7% | 76.7% | 50.0% | 61.7% | 47.7% | 61.7% |
| 2016 | 55 | 80.0% | 80.0% | 72.7% | 76.7% | 72.7% | 75.0% |
| 2017 | 57 | 73.7% | 71.7% | 66.7% | 68.3% | 68.4% | 70.0% |
| 2018 | 57 | 75.4% | 73.3% | 63.2% | 65.0% | 61.4% | 63.3% |
| 2019 | 58 | 81.0% | 78.3% | 70.7% | 71.7% | 72.4% | 73.3% |
| 2020 | 58 | 84.5% | 83.3% | 70.7% | 71.7% | 69.0% | 70.0% |

The 2015 class had the most draftees who never played (16 of 60). Adding them raised the always DON'T TAKE rate in 2015 from 47.7% to 61.7%.

## Pick 3, age 19.5, as of 2026-27: old vs new

| Output | Old served | New served | New rows-only comparator |
|---|---:|---:|---:|
| Peers | 208 | 192 | 170 |
| Year-3 BPM P10 / P50 / P90 | -3.13 / -0.20 / 3.90 | -3.19 / -0.30 / 3.79 | -3.30 / -0.20 / 3.91 |
| Value per dollar | 0.957 | 0.959 | 1.031 |
| Share below replacement, year 3 | 26.0% | 27.1% | 24.7% |
| Verdict | DON'T TAKE | DON'T TAKE | TAKE |

For the live season the cutoff was already right (2025-26 was the last completed season either way). This profile changed because the 1998-99 drafts are no longer peers and the pick numbers are now the NBA's.

## Limitations

- **Verdict:** it does not beat always DON'T TAKE. Show the BPM bands and the share below replacement; treat TAKE / DON'T TAKE as a weak signal.
- **Coverage** is below 80% in 2017 and 2018. No widening factor was fitted on these cohorts.
- **Rule for draftees with no year-3 row:** a draftee with no year-3 B-Ref row counts as -2.0 in all five years, even if he played in years 1-2 or 4-5. This is the existing design, unchanged here.
- **Model artifacts for past dates:** for a historical `as_of`, the served `simulate()` still uses the registered M3 and M4 artifacts, which were trained on contracts up to 2022. The backtest notebook replaces M2 and M3 with point-in-time refits for each draft year.

Files:
- Per-draftee results: [p1_backtest_players.csv](./p1_backtest_players.csv).
- Per-year metrics: [p1_backtest_summary.csv](./p1_backtest_summary.csv).
- Pooled comparison: [p1_backtest_pooled.csv](./p1_backtest_pooled.csv).
- Charts: [year-3 coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png).

## Note for Role C

`simulate()` keeps its signature and output schema, including `verdict`. `analogs` still lists `{"bref_id": str, "draft_year": int}`, but a peer who never played in the NBA now has the id `nba_<NBA person id>`.
- `src/api/store.py` looks names up in `bref_players`, which does not have these draftees, so their `name` is `null`.
- The Simulator page then shows the raw id, and the NL tools add facts named `None.draft_year` when such a peer is among the first five.
- Suggested fix in `store.py`: take the name from `career_forecast.draft_list()` (columns `person_id`, `name`) when the id starts with `nba_`.
