# B notes for Role C

- `simulate()` serves the draft-slot baseline; its signature and output schema are unchanged.
- `analogs` are slot peers, not the 25 nearest P1 analogs.
- Some never-played peers have ids like `nba_<id>` and no name in `bref_players`.
- Those names are `null` in the API; `src/api/store.py` needs to look them up elsewhere.
- P1's served verdict hit rate is 69.2%, versus 68.9% for always DON'T TAKE.
- The gain is only 0.3 points, with an interval from -0.8 to +1.7 points.
- Year-three BPM intervals are the more useful product output.
- Consider showing the intervals and marking the verdict uncertain or hiding it.
- The final UI choice belongs to the project owner.
- `check_contract`'s `ratio` is the league-wide $/WS ratio.
- Its `verdict` applies the spec 0.8 / 1.2 thresholds to that ratio.
- P2 ties the salary-rank baseline on the independent forward-contract label (45.4%).
