"""Reports and ledger sync: Primary Report (markdown), Daily Audit, sheet sync."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone

from ..config import Settings, get_settings
from ..evaluation.metrics import final_picks, final_picks_sql, summarize
from ..selection.engine import gauge_label
from ..storage.base import Storage, get_storage

log = logging.getLogger(__name__)


def _feat(r: dict) -> dict:
    f = r.get("features")
    return json.loads(f) if isinstance(f, str) else (f or {})


def latest_run_forecasts(st: Storage, sport: str = "nba") -> list[dict]:
    run = st.query(f"""SELECT run_id FROM {st.table('forecasts')} WHERE game_id LIKE '{sport}-%'
                       ORDER BY created_at DESC LIMIT 1""")
    if not run:
        return []
    return st.query(f"SELECT * FROM {st.table('forecasts')} WHERE run_id = $rid", {"rid": run[0]["run_id"]})


def primary_report(st: Storage | None = None, s: Settings | None = None) -> str:
    s = s or get_settings()
    st = st or get_storage(s)
    rows = latest_run_forecasts(st, s.sport)
    if not rows:
        return "# AME Primary Report\n\nNo forecasts yet. Run `ame collect` then `ame predict`.\n"
    pol = s.get("primary_policy", "balanced")
    created = rows[0]["created_at"]
    priced = [r for r in rows if r.get("price") is not None]
    lines = [f"# AME Primary Report: {s.sport.upper()} spreads", f"_Run {rows[0]['run_id']} at {created} UTC. Paper only._", ""]
    for model in ("v1", "v2"):
        q = [r for r in priced if r["model_version"].startswith(model) and pol in (r["qualified_policies"] or "")]
        best: dict[str, dict] = {}
        for r in q:
            if r["game_id"] not in best or r["edge_lo"] > best[r["game_id"]]["edge_lo"]:
                best[r["game_id"]] = r
        title = "V1 External Consensus (champion until V2 passes the gate)" if model == "v1" else "V2 AME Challenger (shadow)"
        lines += [f"## {title}", ""]
        if not best:
            lines += ["**NO BET.** No qualified edge under the balanced policy.", ""]
            continue
        lines += ["| Matchup | Side | Line | Price | P(cover) | Break-even | Edge | 90% low | Gauge |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(best.values(), key=lambda r: -r["edge_lo"]):
            f = _feat(r)
            line = r["home_line"] if r["side"] == "home" else -r["home_line"]
            lines.append(f"| {f.get('matchup')} | {r['side']} | {line:+.1f} | {r['price']:.3f} | {r['p_cover']:.3f} | "
                         f"{r['p_break_even']:.3f} | {100*r['edge']:+.1f} pp | {100*r['edge_lo']:+.1f} pp | "
                         f"{gauge_label(r['aggressiveness'])} ({r['aggressiveness']:.0f}) |")
        lines.append("")
    ref = [r for r in rows if r["filter_fails"] == "reference" and r["model_version"].startswith("v2")]
    if ref:
        lines += ["## All games: V2 vs market", "", "| Matchup | Market margin | V2 margin | Diff | Rating gap | Rest | News |",
                  "|---|---|---|---|---|---|---|"]
        for r in ref:
            f = _feat(r)
            lines.append(f"| {f.get('matchup')} | {r['mean_margin_market']:+.1f} | {r['mean_margin']:+.1f} | "
                         f"{r['mean_margin'] - r['mean_margin_market']:+.2f} | {f.get('rating_gap', 0):+.1f} | "
                         f"{f.get('rest_diff', 0):+.0f} | {f.get('news_net', 0):+.1f} |")
    return "\n".join(lines) + "\n"


def daily_audit(st: Storage, s: Settings, day: date) -> list[dict]:
    """Closed-loop audit: picks made for games on `day`, graded, per policy and model."""
    ids = [g["game_id"] for g in st.query(f"""SELECT DISTINCT game_id FROM {st.table('games')}
                                                 WHERE game_date = '{day.isoformat()}' AND game_id LIKE '{s.sport}-%'""")]
    rows = []
    if ids:
        inlist = ",".join(f"'{g}'" for g in ids)
        rows = st.query(final_picks_sql(st.table("forecasts"), st.table("settlements"), f"game_id IN ({inlist})"))
    out = []
    for pol in s.get("policies", {}):
        for model in ("v1", "v2"):
            # One pick per game: the last run before tip-off, its best qualified line.
            m = summarize(final_picks(rows, pol, model))
            out.append({"date": day.isoformat(), "policy": pol if model == "v1" else f"{pol}-v2",
                        "picks": m["n"], "graded": m["graded"], "wins": m["wins"], "hit_rate": m["hit_rate"],
                        "units": m["units"], "roi": m["roi"], "clv_mean": m["clv_mean"],
                        "clv_beat_rate": m["clv_beat_rate"], "max_drawdown": m["max_drawdown"], "notes": "",
                        "sport": s.sport})
    return out


def rebuild_audit(st: Storage | None = None, s: Settings | None = None) -> int:
    """Recompute the Daily Audit for every past day of this sport and replace its rows."""
    s = s or get_settings()
    st = st or get_storage(s)
    if not s.sheet_id:
        return 0
    from ..ledger.sheets import SheetsLedger

    first = st.query(f"""SELECT MIN(g.game_date) d FROM {st.table('forecasts')} f
                         JOIN {st.table('games')} g ON g.game_id = f.game_id WHERE f.game_id LIKE '{s.sport}-%'""")
    if not first or not first[0]["d"]:
        return 0
    d = first[0]["d"] if isinstance(first[0]["d"], date) else date.fromisoformat(str(first[0]["d"])[:10])
    last = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    rows = []
    while d <= last:
        rows += daily_audit(st, s, d)
        d += timedelta(days=1)
    return SheetsLedger(s.sheet_id).replace_sport_rows("Daily Audit", s.sport, rows)


def sync_sheets(st: Storage | None = None, s: Settings | None = None, day: date | None = None,
                nightly: bool = False, run_id: str | None = None, runs_since: datetime | None = None) -> dict:
    """Each cycle: push the latest run's qualified picks. Nightly: also yesterday's audit,
    the last 24h of news signals and model runs (so nothing is written twice)."""
    s = s or get_settings()
    st = st or get_storage(s)
    if not s.sheet_id:
        return {"skipped": "AME_SHEET_ID not set"}
    from ..ledger.sheets import SheetsLedger

    led = SheetsLedger(s.sheet_id)
    led.ensure_tabs()
    # Each cycle pushes only the run it just made. If that run made no forecasts (no open
    # games), nothing is pushed, so an older run is never written twice.
    if run_id is not None or nightly:
        fc = [] if run_id is None else st.query(f"SELECT * FROM {st.table('forecasts')} WHERE run_id = $rid", {"rid": run_id})
    else:
        fc = latest_run_forecasts(st, s.sport)
    fc = [r for r in fc if r.get("price") is not None and r.get("qualified_policies")]
    # Polymarket lists many alternate lines per game. The Sheet gets only the best line per
    # game and model (largest edge); BigQuery keeps every line.
    best: dict[tuple, dict] = {}
    for r in fc:
        k = (r["game_id"], r["model_version"])
        if k not in best or (r.get("edge") or 0) > (best[k].get("edge") or 0):
            best[k] = r
    fc = list(best.values())
    for r in fc:
        r["sport"] = s.sport
        r["matchup"] = _feat(r).get("matchup")
        r["start_time"] = _feat(r).get("start_time")  # dashboard hides games that have started
        r["gauge"] = gauge_label(r["aggressiveness"] or 0)
    n_fc = led.append("Forecast History", fc)
    if not nightly:
        return {"forecasts": n_fc}
    day = day or (datetime.now(timezone.utc) - timedelta(days=1)).date()
    # Replace that day's rows, so a rerun (or a rebuild earlier that day) never leaves duplicates.
    n_audit = led.replace_sport_rows("Daily Audit", s.sport, daily_audit(st, s, day), day=day.isoformat())
    since = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
    news = st.query(f"""SELECT * FROM {st.table('news_signals')} WHERE collected_at >= '{since}'
                        AND game_id LIKE '{s.sport}-%'""")
    n_news = led.append("News Signals", news)
    # A nightly job passes its own start time, so a second run the same day does not copy runs again.
    runs = st.query(f"""SELECT * FROM {st.table('learning_runs')} WHERE created_at >= '{runs_since.isoformat() if runs_since else since}'
                        AND COALESCE(sport, 'nba') = '{s.sport}'""")
    n_runs = led.append("Model Change Log", runs)
    return {"forecasts": n_fc, "audit": n_audit, "news": n_news, "runs": n_runs}
