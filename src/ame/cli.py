"""Command line: `ame <job>`. Cloud Run Jobs call the same commands."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone

from . import PAPER_ONLY, pipeline
from .config import get_settings
from .reports import daily
from .storage.base import get_storage


def backfill_results(days: int) -> int:
    """Load past final scores from ESPN (results only, never odds or forecasts)."""
    from .collectors import espn

    st = get_storage()
    n = 0
    today = datetime.now(timezone.utc).date()
    for d in range(days, 0, -1):
        g, _ = espn.fetch_scoreboard(today - timedelta(days=d))
        n += st.append("games", g)
    return n


def main(argv: list[str] | None = None) -> int:
    assert PAPER_ONLY
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="ame", description="AME paper-only NBA spread model")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create tables")
    sub.add_parser("collect", help="collect schedule, markets, injuries, news")
    sub.add_parser("news", help="run the Claude news agent on today's games")
    sub.add_parser("predict", help="run V1+V2, score every line, store forecasts")
    sub.add_parser("settle", help="grade finished games, compute CLV")
    sub.add_parser("learn", help="refit V2 and check the promotion gate")
    sub.add_parser("report", help="print the Primary Report (markdown)")
    sy = sub.add_parser("sync", help="push ledger rows to Google Sheets")
    sy.add_argument("--date", help="audit date YYYY-MM-DD (default yesterday)")
    bf = sub.add_parser("backfill-results", help="load past final scores (results only)")
    bf.add_argument("--days", type=int, default=60)
    sub.add_parser("cycle", help="collect + news + predict + report (one scheduled run)")
    sub.add_parser("nightly", help="settle + learn + sync")
    a = p.parse_args(argv)
    s = get_settings()

    if a.cmd == "init":
        get_storage(s).init()
        out = {"ok": True}
    elif a.cmd == "collect":
        out = pipeline.collect(s=s)
    elif a.cmd == "news":
        out = {"signals": pipeline.news(s=s)}
    elif a.cmd == "predict":
        out = pipeline.predict(s=s)
    elif a.cmd == "settle":
        out = {"settled": pipeline.settle(s=s)}
    elif a.cmd == "learn":
        out = pipeline.learn(s=s)
    elif a.cmd == "report":
        print(daily.primary_report(s=s))
        return 0
    elif a.cmd == "sync":
        out = daily.sync_sheets(s=s, day=date.fromisoformat(a.date) if a.date else None, nightly=True)
    elif a.cmd == "backfill-results":
        out = {"games": backfill_results(a.days)}
    elif a.cmd == "cycle":
        st = get_storage(s)
        out = {"collect": pipeline.collect(st, s)}
        try:
            out["news"] = pipeline.news(st, s)
        except Exception as e:  # news is optional: never block forecasts
            logging.exception("news agent failed")
            out["news_error"] = str(e)
        out["predict"] = pipeline.predict(st, s)
        out["sync"] = daily.sync_sheets(st, s)
    elif a.cmd == "nightly":
        st = get_storage(s)
        out = {"settled": pipeline.settle(st, s), "learn": pipeline.learn(st, s), "sync": daily.sync_sheets(st, s, nightly=True)}
    else:
        p.error("unknown command")
    print(json.dumps(out, default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
