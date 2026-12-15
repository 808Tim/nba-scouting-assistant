"""Collection CLI (T1.5).

    python -m src.collect.run_all --from 2013 --to 2026 [--only nba|bref|salaries] [--with-player-info]

Order: season tables -> player index -> draft -> combine -> B-Ref -> salaries -> ID matching -> contracts
-> (optional) player info. Then writes reports/data_report.md.
"""
from __future__ import annotations

import argparse
import logging
import time

from src.collect import http_cache, nba_stats
from src.config import REPORTS, SEASONS, season_str

log = logging.getLogger("collect")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="first", type=int, default=SEASONS["collect"]["nba_api_from"])
    ap.add_argument("--to", dest="last", type=int, default=SEASONS["collect"]["nba_api_to"])
    ap.add_argument("--only", choices=["nba", "bref", "salaries"])
    ap.add_argument("--tables", nargs="*", help="subset of season tables, e.g. base_totals shot_zones")
    ap.add_argument("--with-player-info", action="store_true",
                    help="CommonPlayerInfo per player (~2,300 requests, ~2 h); birth dates come from B-Ref instead")
    ap.add_argument("--skip-player-info", action="store_true", help=argparse.SUPPRESS)  # old flag, now default
    args = ap.parse_args(argv)

    REPORTS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(REPORTS / "collect.log", encoding="utf-8")],
    )
    t0 = time.time()

    if args.only in (None, "nba"):
        for y in range(args.first, args.last + 1):
            counts = nba_stats.collect_season(y, only=args.tables)
            new = {k: v for k, v in counts.items() if v >= 0}
            log.info("season %s done: %d new tables %s", season_str(y), len(new), new)
            nba_stats.collect_team_games(y)
        nba_stats.collect_player_index()
        nba_stats.collect_draft()
        nba_stats.collect_combine()

    if args.only in (None, "bref"):
        try:
            from src.collect import bref
            bref.build()
        except (ImportError, AttributeError, NotImplementedError) as e:
            log.warning("bref step skipped: %s", e)

    if args.only in (None, "salaries"):
        try:
            from src.collect import salaries
            salaries.build()
        except (ImportError, AttributeError, NotImplementedError) as e:
            log.warning("salaries step skipped: %s", e)

    if args.only in (None, "salaries"):
        from src import id_matching
        from src.collect import salaries
        id_matching.build()
        salaries.build_contracts()

    if args.only in (None, "nba") and args.with_player_info:
        nba_stats.collect_player_info()

    from src.collect import report
    report.write()
    log.info("finished in %.0f s; network fetches %d, cache hits %d",
             time.time() - t0, http_cache.stats["network"], http_cache.stats["cache"])


if __name__ == "__main__":
    main()
