# P1 time-machine backtest

The time-machine backtest covers 329 players drafted in 2015-2020. At each draft date, the notebook installs M1/M2/M3 models using information available then and calls both simulator functions. `simulate()` is the product path; `simulate_p1()` retains the original calibrated P1 analog model as a recorded comparison. Outcomes with fewer than 250 minutes, or no season row, count as replacement BPM.

## Product decision

P1 failed the baseline rule: it did not beat its baselines consistently. Its year-three coverage was lower than the served slot baseline in 2016-2018 and tied in the other three years. Its intervals were narrower in 2016-2020 but had no coverage advantage. Its median absolute year-three error was worse in four of six years, and its verdict hit rate was lower than the served slot baseline in four of the five years where P1's verdict was scored. The product therefore serves the draft-slot baseline from `simulate()`; P1 remains available through `simulate_p1()` for comparison. The `simulate()` signature and output keys are unchanged.

| Draft year | Served coverage (80% target) | Served width | Served median abs. BPM error | Served verdict hit | Served TAKE calls | Served TAKE precision | P1 coverage | P1 width | P1 median abs. BPM error | P1 verdict hit | P1 TAKE calls | P1 TAKE precision | Always DON'T TAKE hit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 79.5% | 5.60 | 1.43 | 47.7% | 0 | n/a | 79.5% | 6.16 | 1.45 | n/a | 0 | n/a | 47.7% |
| 2016 | 83.6% | 5.41 | 0.60 | 72.7% | 2 | 50.0% | 81.8% | 5.04 | 0.60 | 67.3% | 5 | 20.0% | 72.7% |
| 2017 | 77.2% | 5.41 | 0.90 | 68.4% | 0 | n/a | 70.2% | 5.17 | 0.80 | 61.4% | 6 | 16.7% | 68.4% |
| 2018 | 78.9% | 5.37 | 1.05 | 68.4% | 1 | 100.0% | 77.2% | 4.99 | 1.20 | 63.2% | 1 | 100.0% | 61.4% |
| 2019 | 86.2% | 5.34 | 0.83 | 70.7% | 1 | 0.0% | 86.2% | 4.94 | 1.15 | 65.5% | 4 | 0.0% | 72.4% |
| 2020 | 87.9% | 5.33 | 0.70 | 69.0% | 2 | 50.0% | 87.9% | 4.92 | 0.80 | 69.0% | 4 | 50.0% | 69.0% |

Served coverage is below the 80% target in three of six years, not most years, so no conformal widening factor was added. The served baseline's mean verdict hit rate over all six years is 65.3%; always DON'T TAKE is also 65.3% (difference under 0.01 percentage points). Differences under about 2 percentage points on this sample are noise. Always DON'T TAKE ties the served verdict in 2015-2017 and 2020, wins in 2019, and loses in 2018. TAKE precision is uneven, including 0% in 2019, so the product should show the intervals and users should treat the unchanged binary verdict as uncertain.

## Why the old slot table disagreed

The backtest slot interval used `_slot_history` through `_slot_percentiles`: players within five picks with a recorded year-three B-Ref season, at the same cohort cutoff `min(LIVE_SEASON - 5, as_of_year - 5)`. Seasons under 250 minutes, or year-three BPM missing on an existing season row, were set to replacement BPM. Players with no year-three season row were absent from this peer table.

The first served implementation instead selected all draft records from 2000 onward. That omitted 1998-1999 cohorts that do have year-three observations in the project data, and included players with no year-three season row as replacement outcomes. The date cutoff was the same, but the peer population differed. This changed the 2017 coverage from 77.2% to 71.9% and the 2018 coverage from 78.9% to 71.9%, with narrower intervals.

`simulate()` now selects peers directly from `_slot_history` using the same pick range and cohort cutoff as `_slot_percentiles`. Its year-three P10/P50/P90 and coverage therefore use the same peer definition and replacement treatment as the old slot baseline. For other years, absent season rows and seasons below 250 minutes count as replacement BPM. The 2015-2020 coverage values above now match the former slot coverage values exactly.

## Served output and value calculation

For each year, the served result reports BPM P10/P50/P90, median minutes, median observed salary share, and M3-derived fair USD. Value per dollar uses the same M4-style VI measure as P1. The `analogs` list contains the slot peers with their `bref_id` and `draft_year`, rather than P1's 25 draft-day analogs.

At as-of 2026, the former product path (`simulate_p1`) for pick 3 / age 19.5 used 25 analogs and returned year-three BPM P10/P50/P90 of **-4.78 / 0.10 / 5.64**, median minutes **1,946**, salary share **6.82%**, fair USD **$23.71M**, value per dollar **1.442**, share below replacement **24.0%**, and verdict **TAKE**.

The served `simulate()` path uses **186** slot peers and returns year-three BPM P10/P50/P90 of **-3.30 / -0.20 / 3.95**, median minutes **2,105.5**, salary share **5.54%**, fair USD **$19.97M**, value per dollar **1.024**, share below replacement **23.7%**, and verdict **TAKE**. The schema is unchanged; the peer set and resulting values differ.

The notebook calls `simulate()` and `simulate_p1()` for predictions and does not copy peer selection, intervals, or valuation logic. Per-player results and aggregate metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png).

## Note for Role C

`/simulate` now receives the slot-baseline output from `simulate()`; the endpoint contract and output schema are unchanged. The `analogs` array now lists peers from the historical slot table (including `bref_id` and `draft_year`), not P1's 25 nearest draft-day analogs. Please verify API and Simulator page tests against that changed meaning.
