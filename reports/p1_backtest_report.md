# P1 time-machine backtest

The backtest covers 329 players drafted in 2015-2020. At each draft date, the notebook fits its point-in-time model overrides and calls `simulate_p1()` and the served `simulate()`. A missing year-three B-Ref row is replacement BPM, as are seasons with fewer than 250 minutes or missing BPM. The exact shared rule is [src/tools/p1_simulator.py:139](../src/tools/p1_simulator.py#L139): `if not row_exists or pd.isna(minutes) or pd.isna(bpm):`; it returns `data.REPLACEMENT_BPM` (-2.0). The notebook's `actual_rookie_outcome()` calls this same helper, so actuals and peers use the same replacement treatment.

## Product decision

`simulate()` serves the full draft-slot peer set. It includes every draft record within five picks whose year-three season was observable by the as-of date. A peer without a year-three season row counts as replacement BPM with zero minutes for every horizon. This removes survivorship bias from the old rows-only peer set. The P1 analog algorithm remains available via `simulate_p1()` for the recorded comparison. `simulate()` keeps its signature and output schema unchanged.

The served 80% interval coverage is below target in three of six draft years (2015, 2017, 2018) and above target in 2020. Mean absolute distance from 80% is 3.94 percentage points for the full-draft version and 3.68 points for the rows-only comparator. So the new version is slightly farther from the target on this sample. The rows-only version is not eligible as the product choice, however, because it drops no-row draftees while actuals count them as replacement. The full-draft result is retained to make the forecast and evaluation population consistent. No widening factor was tuned against these backtest cohorts.

| Draft year | Actuals | Full-draft coverage (80% target) | Full width | Full median abs. error | Peers, avg. | No year-3 row share | Share below replacement, y3 | Full verdict hit | TAKE calls (precision) | Rows-only coverage | Rows-only width | Rows-only median abs. error | Rows-only peers, avg. | Rows-only share below repl., y3 | Rows-only verdict hit | Always DON'T TAKE hit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 44 | 72.7% | 4.97 | 1.20 | 158.3 | 20.1% | 52.5% | 50.0% | 1 (100.0%) | 79.5% | 5.60 | 1.42 | 104.0 | 43.8% | 47.7% | 47.7% |
| 2016 | 55 | 80.0% | 4.44 | 0.60 | 155.9 | 25.9% | 58.0% | 72.7% | 2 (50.0%) | 83.6% | 5.41 | 0.60 | 98.4 | 45.6% | 72.7% | 72.7% |
| 2017 | 57 | 73.7% | 4.44 | 0.90 | 165.1 | 25.6% | 57.6% | 66.7% | 1 (0.0%) | 77.2% | 5.41 | 0.90 | 105.8 | 45.7% | 68.4% | 68.4% |
| 2018 | 57 | 75.4% | 4.35 | 0.60 | 171.4 | 26.5% | 58.7% | 63.2% | 1 (100.0%) | 78.9% | 5.37 | 1.05 | 110.9 | 45.8% | 63.2% | 61.4% |
| 2019 | 58 | 81.0% | 4.43 | 0.75 | 184.1 | 25.8% | 58.7% | 70.7% | 1 (0.0%) | 86.2% | 5.34 | 0.82 | 119.0 | 46.2% | 70.7% | 72.4% |
| 2020 | 58 | 84.5% | 4.42 | 0.60 | 191.6 | 26.0% | 58.9% | 70.7% | 1 (100.0%) | 87.9% | 5.33 | 0.70 | 125.3 | 46.2% | 69.0% | 69.0% |

Mean verdict hit rates are 65.7% for full-draft peers, 65.3% for rows-only, and 65.3% for always DON'T TAKE. The full-draft advantage over always DON'T TAKE is 0.4 percentage points; differences under about 2 points on this sample are noise. Coverage remains under target in half of the years and the served TAKE count is small, so intervals should be shown and the binary verdict treated as uncertain.

## Cause of the earlier mismatch

The old `_slot_history` path used an inner join to year-three season rows, so players with no such row disappeared from the peers. The old backtest actuals already counted no-row players as replacement BPM. That made the peer pool survivorship-biased and gave peers and actuals different missing-row treatment. The new history starts from draft records and left-joins year-three observations; it filters cohorts only when the year-three season is not yet observable by the as-of date. Players with no year-three row are retained and contribute replacement BPM and zero minutes in all five years. The rows-only columns in the CSV are retained only as a diagnostic comparison.

## Pick 3 / age 19.5 example (as of 2026)

| Output | Rows-only before | Full-draft served after |
|---|---:|---:|
| Peer count | 186 | 208 |
| Year-3 BPM P10 / P50 / P90 | -3.30 / -0.20 / 3.95 | -3.13 / -0.20 / 3.90 |
| Value per dollar | 1.024 | 0.957 |
| Share below replacement, year 3 | 23.7% | 26.0% |
| Verdict | TAKE | DON'T TAKE |

The prior P1 analog path (`simulate_p1`) used 25 analogs for this profile; the served output now uses slot peers and produces the row above.

The notebook calls `simulate()` and `simulate_p1()` and does not copy peer selection, interval, or valuation logic. Per-player results and metrics are in [p1_backtest_players.csv](./p1_backtest_players.csv) and [p1_backtest_summary.csv](./p1_backtest_summary.csv). Charts: [year-three coverage](./figures/p1_year3_coverage.png) and [interval width](./figures/p1_year3_interval_width.png).

## Note for Role C

`/simulate` now receives the slot-baseline values from `simulate()`; its signature and output schema are unchanged. The `analogs` array lists nearby slot peers with `bref_id` and `draft_year`. Please verify API and Simulator page tests against this changed peer meaning.
