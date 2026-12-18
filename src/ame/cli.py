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


def backfill_results(days: int, sport: str = "nba", seasons: str | None = None, s=None) -> int:
    """Load past final scores from ESPN (results only, never odds or forecasts).
    NFL: `seasons` like "2016-2026" loads whole seasons week by week (regular season + playoffs)."""
    from .collectors import espn

    st = get_storage(s)
    n = 0
    if seasons:
        a, _, b = seasons.partition("-")
        for year in range(int(a), int(b or a) + 1):
            for seasontype, weeks in ((2, range(1, 19)), (3, range(1, 6))):
                for week in weeks:
                    try:
                        g = [x for x in espn.fetch_season_week(year, seasontype, week, sport) if x["home_score"] is not None]
                    except Exception as e:  # a missing week (e.g. future playoff round) is fine
                        logging.warning("backfill %s %s/%s/%s failed: %s", sport, year, seasontype, week, e)
                        continue
                    n += st.append("games", g)
        return n
    today = datetime.now(timezone.utc).date()
    for d in range(days, 0, -1):
        g, _ = espn.fetch_scoreboard(today - timedelta(days=d), sport)
        n += st.append("games", g)
    return n


def backfill_weather(s=None, st=None) -> int:
    """Archive weather for every final game that has no weather row yet (NFL)."""
    from .collectors import weather as wx

    st = st or get_storage(s)
    finals = [g for g in pipeline.latest_games(st, sport=s.sport) if g.get("home_score") is not None]
    have = set(pipeline.latest_weather(st, [g["game_id"] for g in finals]))
    todo = [g for g in finals if g["game_id"] not in have]
    return st.append("weather", wx.weather_rows(todo, archive=True)) if todo else 0


def main(argv: list[str] | None = None) -> int:
    assert PAPER_ONLY
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="ame", description="AME paper-only NBA/NFL spread model")
    p.add_argument("--sport", choices=["nba", "nfl"], default=None, help="default: AME_SPORT or nba")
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
    bf.add_argument("--seasons", help='whole seasons, e.g. "2016-2026" (NFL)')
    sub.add_parser("audit-rebuild", help="recompute every past Daily Audit row for this sport")
    sub.add_parser("backfill-weather", help="archive weather for past games with none (NFL)")
    sub.add_parser("cycle", help="collect + news + predict + report (one scheduled run)")
    sub.add_parser("nightly", help="settle + learn + sync")
    a = p.parse_args(argv)
    s = get_settings(sport=a.sport)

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
        out = {"games": backfill_results(a.days, s.sport, a.seasons, s)}
    elif a.cmd == "audit-rebuild":
        out = {"audit_rows": daily.rebuild_audit(s=s)}
    elif a.cmd == "backfill-weather":
        out = {"weather_rows": backfill_weather(s)}
    elif a.cmd == "cycle":
        st = get_storage(s)
        out = {"collect": pipeline.collect(st, s)}
        try:
            out["news"] = pipeline.news(st, s)
        except Exception as e:  # news is optional: never block forecasts
            logging.exception("news agent failed")
            out["news_error"] = str(e)
        out["predict"] = pipeline.predict(st, s)
        out["sync"] = daily.sync_sheets(st, s, run_id=out["predict"]["run_id"] if out["predict"]["forecasts"] else "")
    elif a.cmd == "nightly":
        st = get_storage(s)
        t0 = datetime.now(timezone.utc)
        out = {"results": pipeline.refresh_results(st, s), "settled": pipeline.settle(st, s)}
        if s.get("model.weather", False):
            try:
                out["weather_rows"] = backfill_weather(s, st)
            except Exception as e:  # weather is optional: never block learning
                logging.exception("weather backfill failed")
                out["weather_error"] = str(e)
        out.update(learn=pipeline.learn(st, s), sync=daily.sync_sheets(st, s, nightly=True, runs_since=t0))
    else:
        p.error("unknown command")
    print(json.dumps(out, default=str, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
