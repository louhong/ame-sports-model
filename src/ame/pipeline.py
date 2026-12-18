"""Jobs that the scheduler runs. Each job is idempotent-ish and append-only."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from .collectors import espn, odds_api, polymarket, weather as wx
from .config import Settings, get_settings
from .evaluation.metrics import final_picks, final_picks_sql, promotion_gate, summarize
from .features.ratings import _dt, fit_ratings, predict_margin
from .features.schedule import rest_features
from .ledger.hashing import content_hash
from .models.ame import FEATURES, V2Model, ame_version, build_features, v1_predict
from .models.consensus import line_movement, market_consensus
from .models.pricing import NFL_KEY_PRIOR, KeyNumberMargin, cover_prob, fit_key_weights
from .models.weather import PRIOR as WX_PRIOR, fit_weather_totals, sd_scale
from .news.agent import news_net_impact, run_news_agent
from .selection.engine import evaluate_side, gauge_label, rank
from .storage.base import Storage, get_storage

log = logging.getLogger(__name__)
UTC = timezone.utc


def _now() -> datetime:
    return datetime.now(UTC)


def _pt_today(s: Settings) -> date:
    return datetime.now(ZoneInfo(s.get("timezone", "America/Los_Angeles"))).date()


def _sport_sql(sport: str) -> str:
    """Rows written before NFL support have no sport: they are NBA."""
    return f"COALESCE(sport, 'nba') = '{sport}'"


def _gid_sql(sport: str, col: str = "game_id") -> str:
    return f"{col} LIKE '{sport}-%'"


# ---------------------------------------------------------------- reads
def latest_games(st: Storage, since: date | None = None, sport: str | None = None) -> list[dict]:
    conds = []
    if since:
        conds.append(f"game_date >= '{since.isoformat()}'")
    if sport:
        conds.append(_sport_sql(sport))
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    rows = st.query(f"""
        SELECT * FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY game_id ORDER BY collected_at DESC) rn
          FROM {st.table('games')} {where}) t WHERE rn = 1""")
    for r in rows:
        r.pop("rn", None)
        if r.get("start_time") is not None:
            r["start_time"] = _dt(r["start_time"])
    return rows


def snapshots_for(st: Storage, game_ids: list[str]) -> dict[str, list[dict]]:
    if not game_ids:
        return {}
    ids = ",".join(f"'{g}'" for g in game_ids)
    out: dict[str, list[dict]] = {g: [] for g in game_ids}
    for r in st.query(f"SELECT * FROM {st.table('market_snapshots')} WHERE game_id IN ({ids})"):
        r["collected_at"] = _dt(r["collected_at"])
        if r.get("source_updated_at") is not None:
            r["source_updated_at"] = _dt(r["source_updated_at"])
        out.setdefault(r["game_id"], []).append(r)
    return out


def latest_news_signals(st: Storage, game_ids: list[str]) -> dict[str, list[dict]]:
    if not game_ids:
        return {}
    ids = ",".join(f"'{g}'" for g in game_ids)
    rows = st.query(f"""
        SELECT * FROM {st.table('news_signals')} s WHERE game_id IN ({ids}) AND collected_at = (
          SELECT MAX(collected_at) FROM {st.table('news_signals')} s2 WHERE s2.game_id = s.game_id)""")
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["game_id"], []).append(r)
    return out


def load_v2(st: Storage, s: Settings) -> V2Model:
    prior = V2Model.from_priors(s)
    rows = st.query(f"""SELECT * FROM {st.table('learning_runs')}
                        WHERE model_version LIKE 'v2-%' AND {_sport_sql(s.sport)}
                        ORDER BY created_at DESC LIMIT 1""")
    if not rows:
        return prior
    p = json.loads(rows[0]["params"]) if isinstance(rows[0]["params"], str) else rows[0]["params"]
    return V2Model(np.array(p["coef"]), np.array(p["cov"]), p["resid_sd"], rows[0]["n_games"], rows[0]["model_version"])


def champion(st: Storage, sport: str = "nba") -> str:
    rows = st.query(f"""SELECT model_version FROM {st.table('learning_runs')}
                        WHERE promoted AND {_sport_sql(sport)} ORDER BY created_at DESC LIMIT 1""")
    return "v2" if rows else "v1"


def margin_model(st: Storage, s: Settings) -> "float | KeyNumberMargin":
    """The final-margin model for this sport: a plain normal sd (NBA), or a key-number
    model (NFL) with weights from the latest `margin-keys` learning run."""
    sd = float(s.get("model.margin_sd", 12.5))
    if not s.get("model.key_numbers", False):
        return sd
    rows = st.query(f"""SELECT params FROM {st.table('learning_runs')}
                        WHERE model_version = 'margin-keys' AND {_sport_sql(s.sport)}
                        ORDER BY created_at DESC LIMIT 1""")
    weights = None
    if rows:
        p = json.loads(rows[0]["params"]) if isinstance(rows[0]["params"], str) else rows[0]["params"]
        weights = {int(k): float(v) for k, v in p.get("weights", {}).items()}
    return KeyNumberMargin(sd, weights or NFL_KEY_PRIOR)


def latest_weather(st: Storage, game_ids: list[str]) -> dict[str, dict]:
    """Newest weather row per game (an archive row, written later, replaces the forecast)."""
    if not game_ids:
        return {}
    ids = ",".join(f"'{g}'" for g in game_ids)
    rows = st.query(f"""SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY game_id ORDER BY collected_at DESC) rn
                        FROM {st.table('weather')} WHERE game_id IN ({ids})) t WHERE rn = 1""")
    return {r["game_id"]: r for r in rows}


def weather_params(st: Storage, s: Settings) -> dict | None:
    """Latest `weather-total` fit for this sport, or None (the prior is used)."""
    rows = st.query(f"""SELECT params FROM {st.table('learning_runs')}
                        WHERE model_version = 'weather-total' AND {_sport_sql(s.sport)}
                        ORDER BY created_at DESC LIMIT 1""")
    if not rows:
        return None
    p = rows[0]["params"]
    return json.loads(p) if isinstance(p, str) else p


def game_margin_model(base, terms: dict[str, float], params: dict | None):
    """The margin model for one game: the sport's model with its sd narrowed for bad weather."""
    k = sd_scale(params, terms)
    if k >= 0.9999:
        return base, k
    if isinstance(base, KeyNumberMargin):
        return KeyNumberMargin(base.sd * k, base.weights), k
    return float(base) * k, k


def _should_pull_odds(s: Settings, games: list[dict], now: datetime) -> tuple[bool, str]:
    """Credit saver (NFL): pull only near kickoff, or on the morning run of a game day."""
    near = s.get("odds_api.near_kickoff_minutes")
    if near is None:
        return True, "always"
    tz = ZoneInfo(s.get("timezone", "America/Los_Angeles"))
    starts = [g["start_time"] for g in games if g.get("start_time") and g["start_time"] > now]
    if any((t - now).total_seconds() <= float(near) * 60 for t in starts):
        return True, "kickoff soon"
    local = now.astimezone(tz)
    if local.hour < int(s.get("odds_api.morning_before_hour", 9)) and any(
            t.astimezone(tz).date() == local.date() for t in starts):
        return True, "game-day morning"
    return False, "no game soon"


# ---------------------------------------------------------------- jobs
def collect(st: Storage | None = None, s: Settings | None = None, days_ahead: int = 1) -> dict:
    """Market + schedule + injuries + news collection. Each source fails independently."""
    s = s or get_settings()
    st = st or get_storage(s)
    stats: dict[str, object] = {}
    today = _pt_today(s)
    sport = s.sport
    games: list[dict] = []
    for d in range(-1, days_ahead + 1):
        try:
            g, snaps = espn.fetch_scoreboard(today + timedelta(days=d), sport)
            games += g
            stats["espn_odds"] = int(stats.get("espn_odds", 0)) + st.append("market_snapshots", snaps)
        except Exception as e:
            log.exception("espn scoreboard failed: %s", e)
            stats["espn_error"] = str(e)
    stats["games"] = st.append("games", games)
    upcoming = [g for g in games if g["status"] not in ("STATUS_FINAL",)]
    pull, why = _should_pull_odds(s, upcoming, _now())
    if s.odds_api_key and not pull:
        stats["odds_api"] = f"skipped ({why})"
    elif s.odds_api_key:
        try:
            rows, usage = odds_api.fetch_odds(s.odds_api_key, upcoming, sport=sport)
            stats["odds_api"] = st.append("market_snapshots", rows)
            stats["odds_api_credits"] = usage
        except Exception as e:
            log.exception("odds api failed: %s", e)
            stats["odds_api_error"] = str(e)
    else:
        stats["odds_api"] = "skipped (no ODDS_API_KEY)"
    try:
        sid = polymarket.series_id(sport)
        if sid:
            events = polymarket.fetch_events(sid)
            stats["polymarket"] = st.append("market_snapshots",
                                            polymarket.parse_spread_markets(events, upcoming, sport=sport))
    except Exception as e:
        log.exception("polymarket failed: %s", e)
        stats["polymarket_error"] = str(e)
    if s.get("model.weather", False):
        try:
            soon = [g for g in upcoming if g.get("start_time") and g["start_time"] > _now()]
            stats["weather"] = st.append("weather", wx.weather_rows(soon))
        except Exception as e:
            log.exception("weather failed: %s", e)
            stats["weather_error"] = str(e)
    for name, fn, table in (("injuries", lambda: espn.fetch_injuries(sport), "injuries"),
                            ("news", lambda: espn.fetch_news(sport=sport), "news_items")):
        try:
            stats[name] = st.append(table, fn())
        except Exception as e:
            log.exception("%s failed: %s", name, e)
            stats[f"{name}_error"] = str(e)
    return stats


def news(st: Storage | None = None, s: Settings | None = None, client=None) -> int:
    s = s or get_settings()
    st = st or get_storage(s)
    now = _now()
    games = [g for g in latest_games(st, _pt_today(s) - timedelta(days=1), s.sport)
             if g["status"] != "STATUS_FINAL" and g.get("start_time")
             and now - timedelta(hours=1) <= g["start_time"] <= now + timedelta(hours=30)]
    if not games:
        return 0
    snaps = snapshots_for(st, [g["game_id"] for g in games])
    mm = margin_model(st, s)
    lines = {}
    for g in games:
        c = market_consensus(snaps.get(g["game_id"], []), mm)
        if c:
            lines[g["game_id"]] = {"home_line": c.home_line, "source": c.source,
                                   "move_since_open": line_movement(snaps.get(g["game_id"], []))}
    since = (_now() - timedelta(hours=36)).isoformat()
    sp = _sport_sql(s.sport)
    injuries = st.query(f"""SELECT * FROM {st.table('injuries')} WHERE {sp} AND collected_at = (
                            SELECT MAX(collected_at) FROM {st.table('injuries')} WHERE {sp})""")
    items = st.query(f"""SELECT DISTINCT news_id, headline, description, published_at, teams
                         FROM {st.table('news_items')} WHERE {sp} AND published_at >= '{since}'""")
    rows = run_news_agent(games, injuries, items, lines, client=client, sport=s.sport)
    return st.append("news_signals", rows)


def predict(st: Storage | None = None, s: Settings | None = None, now: datetime | None = None) -> dict:
    """Run V1 + V2 on every open game, score every Polymarket line, store all forecasts."""
    s = s or get_settings()
    st = st or get_storage(s)
    now = now or _now()
    sd = margin_model(st, s)
    run_id = uuid.uuid4().hex[:12]
    all_games = latest_games(st, _pt_today(s) - timedelta(days=200), s.sport)
    open_games = [g for g in all_games if g["status"] != "STATUS_FINAL" and g.get("start_time") and g["start_time"] > now]
    finals = [g for g in all_games if g.get("home_score") is not None]
    ratings, hca = fit_ratings(finals, as_of=now, hca_prior=float(s.get("model.home_court_pts", 2.0)),
                               half_life_days=float(s.get("model.rating_half_life_days", 45.0)))
    v2 = load_v2(st, s)
    snaps = snapshots_for(st, [g["game_id"] for g in open_games])
    sigs = latest_news_signals(st, [g["game_id"] for g in open_games])
    use_wx = bool(s.get("model.weather", False))
    wxs = latest_weather(st, [g["game_id"] for g in open_games]) if use_wx else {}
    wxp = weather_params(st, s) if use_wx else None
    sport_sd = sd
    prev = st.query(f"""SELECT content_hash FROM {st.table('forecasts')} WHERE {_gid_sql(s.sport)}
                        ORDER BY created_at DESC LIMIT 1""")
    prev_hash = prev[0]["content_hash"] if prev else ""
    out_rows, cands_by_model = [], {"v1": [], "v2": []}

    for g in open_games:
        gs = [x for x in snaps.get(g["game_id"], []) if x["collected_at"] <= now]
        terms = wx.weather_terms(wxs.get(g["game_id"]))
        sd, wx_scale = game_margin_model(sport_sd, terms, wxp) if use_wx else (sport_sd, 1.0)
        cons = market_consensus(gs, sd)
        if cons is None:
            continue
        mu_rating = predict_margin(ratings, hca, g["home_team"], g["away_team"], bool(g.get("neutral_site"))) if ratings else None
        feats = build_features(cons.mean_margin, mu_rating, rest_features(all_games, g["home_team"], g["away_team"], g["start_time"]),
                               news_net_impact(sigs.get(g["game_id"], []), g["home_team"], g["away_team"]),
                               line_movement(gs))
        completeness = (1.0 if cons.sharp else 0.7) * (1.0 if ratings else 0.8)
        preds = {"v1": v1_predict(cons.mean_margin), "v2": v2.predict(cons.mean_margin, feats)}
        pm_latest: dict[str, dict] = {}
        for x in sorted((x for x in gs if x["source"] == "polymarket"), key=lambda x: x["collected_at"]):
            pm_latest[x["market_ref"]] = x
        for key, pred in preds.items():
            # Reference forecast at the consensus line (no price) for calibration tracking.
            quotes = [(cons.home_line, "home", None, 0.0, cons.collected_at)]
            for q in pm_latest.values():
                quotes += [(q["home_line"], "home", q["home_ask"], q["home_ask_depth_usd"] or 0.0, q["collected_at"]),
                           (q["home_line"], "away", q["away_ask"], q["away_ask_depth_usd"] or 0.0, q["collected_at"])]
            for line, side, price, depth, qt in quotes:
                c = evaluate_side(pred, g["game_id"], line, side, price, depth, qt, s, sd, s.polymarket_fee_bps,
                                  now, completeness)
                p_ref = cover_prob(pred.mean_margin, line, sd, side)
                row = {
                    "forecast_id": uuid.uuid4().hex[:16], "run_id": run_id, "game_id": g["game_id"],
                    "model_version": pred.model_version, "market": "spread", "side": side, "home_line": line,
                    "mean_margin": pred.mean_margin, "mean_margin_market": pred.mean_margin_market,
                    "p_cover": c.p_cover if c else p_ref, "p_cover_lo": c.p_lo if c else None,
                    "p_cover_hi": c.p_hi if c else None, "price": price, "p_break_even": c.p_be if c else None,
                    "edge": c.edge if c else None, "edge_lo": c.edge_lo if c else None,
                    "aggressiveness": c.aggressiveness if c else None,
                    "qualified_policies": ",".join(c.qualified) if c else "",
                    "filter_fails": ",".join(c.fails) if c else "reference",
                    "features": {**feats, **({"weather": {**terms, "sd_scale": round(wx_scale, 4),
                                                          "indoor": bool((wxs.get(g["game_id"]) or {}).get("indoor"))}}
                                             if use_wx else {}),
                                 "consensus_source": cons.source, "matchup": f"{g['away_team']}@{g['home_team']}",
                                 "start_time": g["start_time"].isoformat()},
                    "created_at": now,
                }
                row["content_hash"] = content_hash(row, prev_hash)
                prev_hash = row["content_hash"]
                out_rows.append(row)
                if c:
                    cands_by_model[key].append(c)
    st.append("forecasts", out_rows)
    pol = s.get("primary_policy", "balanced")
    champ = champion(st, s.sport)
    picks = rank(cands_by_model[champ], pol)
    shadow = {p: len(rank(cands_by_model["v2"], p)) for p in s.get("policies", {})}
    return {"sport": s.sport, "run_id": run_id, "games": len(open_games), "forecasts": len(out_rows), "champion": champ,
            "picks": [{"game_id": c.game_id, "side": c.side, "home_line": c.home_line, "price": c.price,
                       "edge": round(c.edge, 4), "gauge": gauge_label(c.aggressiveness)} for c in picks],
            "v2_shadow_counts": shadow}


def refresh_results(st: Storage | None = None, s: Settings | None = None) -> int:
    """Final scores for yesterday and today (ESPN, free). The nightly job runs this before
    grading, so late games (after the last cycle) are graded the same night."""
    s = s or get_settings()
    st = st or get_storage(s)
    n = 0
    for d in (-2, -1, 0):
        try:
            g, _ = espn.fetch_scoreboard(_pt_today(s) + timedelta(days=d), s.sport)
            n += st.append("games", g)
        except Exception as e:
            log.exception("results refresh failed: %s", e)
    return n


def settle(st: Storage | None = None, s: Settings | None = None) -> int:
    """Grade every priced forecast whose game is final. Also computes CLV vs the closing sharp line."""
    s = s or get_settings()
    st = st or get_storage(s)
    sd = margin_model(st, s)
    games = {g["game_id"]: g for g in latest_games(st, sport=s.sport) if g.get("home_score") is not None}
    done = {r["forecast_id"] for r in st.query(f"SELECT forecast_id FROM {st.table('settlements')} WHERE {_gid_sql(s.sport)}")}
    fc = [r for r in st.query(f"SELECT * FROM {st.table('forecasts')} WHERE price IS NOT NULL AND {_gid_sql(s.sport)}")
          if r["game_id"] in games and r["forecast_id"] not in done]
    snaps = snapshots_for(st, sorted({r["game_id"] for r in fc}))
    rows = []
    now = _now()
    for r in fc:
        g = games[r["game_id"]]
        margin = g["home_score"] - g["away_score"]
        x = margin + r["home_line"] if r["side"] == "home" else -(margin + r["home_line"])
        result = "push" if x == 0 else "win" if x > 0 else "loss"
        cost = r["p_break_even"] or r["price"]
        pnl = (1 - cost) / cost if result == "win" else (-1.0 if result == "loss" else 0.0)
        pre = [x for x in snaps.get(r["game_id"], []) if x["collected_at"] <= g["start_time"]]
        close = market_consensus(pre, sd)
        cp = cover_prob(close.mean_margin, r["home_line"], sd, r["side"]) if close else None
        rows.append({"forecast_id": r["forecast_id"], "game_id": r["game_id"], "result": result,
                     "pnl_per_unit": pnl, "closing_home_line": close.home_line if close else None,
                     "closing_p_cover": cp, "clv_pts": None if not close else
                     ((close.home_line - r["home_line"]) if r["side"] == "away" else (r["home_line"] - close.home_line)),
                     "clv_prob": (cp - cost) if cp is not None else None, "settled_at": now})
    return st.append("settlements", rows)


def learn(st: Storage | None = None, s: Settings | None = None) -> dict:
    """Refit V2 on settled games (forward-only), evaluate the promotion gate, log the run."""
    s = s or get_settings()
    st = st or get_storage(s)
    games = {g["game_id"]: g for g in latest_games(st, sport=s.sport) if g.get("home_score") is not None}
    if s.get("model.key_numbers", False):
        _learn_key_numbers(st, s, games)
    if s.get("model.weather", False):
        _learn_weather(st, s, games)
    # Last pre-game V2 reference forecast per game = the training row.
    rows = st.query(f"""
      SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY game_id ORDER BY created_at DESC) rn
                     FROM {st.table('forecasts')} WHERE model_version LIKE 'v2-%' AND filter_fails = 'reference'
                     AND {_gid_sql(s.sport)}) t
      WHERE rn = 1""")
    X, y, order = [], [], []
    for r in rows:
        g = games.get(r["game_id"])
        if not g:
            continue
        f = json.loads(r["features"]) if isinstance(r["features"], str) else r["features"]
        X.append([float(f.get(k, 0.0)) for k in FEATURES])
        y.append((g["home_score"] - g["away_score"]) - r["mean_margin_market"])
        order.append(_dt(r["created_at"]))
    prior = V2Model.from_priors(s)
    n = len(y)
    min_n = int(s.get("model.min_games_to_fit", 150))
    run = {"run_id": uuid.uuid4().hex[:12], "n_games": n, "created_at": _now(), "promoted": False, "sport": s.sport}
    if n < min_n:
        run.update(model_version=ame_version(0), params=_params(prior), metrics={"note": f"{n}/{min_n} games"},
                   notes="not enough settled games; priors kept")
        st.append("learning_runs", [run])
        return run
    # Refit only when another `learn_every_games` block of graded games is in; else keep the last fit.
    step = max(1, int(s.get("model.learn_every_games", 25)))
    major = max(step, int(s.get("model.major_version_games", 100)))
    last = st.query(f"""SELECT * FROM {st.table('learning_runs')} WHERE model_version LIKE 'v2-%' AND notes = 'refit'
                        AND {_sport_sql(s.sport)} ORDER BY created_at DESC LIMIT 1""")
    if last and int(last[0]["n_games"]) // step == n // step:
        nxt = (n // step + 1) * step
        run.update(model_version=last[0]["model_version"], params=last[0]["params"],
                   metrics={"note": f"{n} graded games; next refit at {nxt}"},
                   notes=f"kept {last[0]['model_version']} ({n} graded games; next refit at {nxt})")
        st.append("learning_runs", [run])
        return run
    idx = np.argsort(order)
    Xa, ya = np.array(X)[idx], np.array(y)[idx]
    cut = int(0.7 * n)
    m_tr = V2Model.fit(Xa[:cut], ya[:cut], prior, float(s.get("model.ridge_alpha", 25.0)))
    oos_v1 = float(np.mean(ya[cut:] ** 2))
    oos_v2 = float(np.mean((ya[cut:] - Xa[cut:] @ m_tr.coef) ** 2))
    model = V2Model.fit(Xa, ya, prior, float(s.get("model.ridge_alpha", 25.0)))
    model.version = ame_version(n, step, major)
    pol = s.get("primary_policy", "balanced")
    rows_fp = [r for r in st.query(final_picks_sql(st.table("forecasts"), st.table("settlements"), _gid_sql(s.sport)))
               if r.get("result")]
    picks = final_picks(rows_fp, pol, "v1") + final_picks(rows_fp, pol, "v2")
    gate = promotion_gate([p for p in picks if p["model_version"].startswith("v2")],
                          [p for p in picks if p["model_version"].startswith("v1")], s)
    run.update(model_version=model.version, params=_params(model), promoted=gate["promote"],
               metrics={"oos_mse_v1": oos_v1, "oos_mse_v2": oos_v2, "gate": gate,
                        "v2_summary": summarize([p for p in picks if p["model_version"].startswith("v2")])},
               notes="refit")
    st.append("learning_runs", [run])
    return run


def _learn_key_numbers(st: Storage, s: Settings, games: dict[str, dict]) -> dict:
    """Refit the key-number weights from every final score we have (backfilled seasons too)."""
    margins = [int(g["home_score"]) - int(g["away_score"]) for g in games.values()]
    weights = fit_key_weights(margins, NFL_KEY_PRIOR, float(s.get("model.key_prior_strength", 300)))
    top = sorted(weights.items(), key=lambda kv: -kv[1])[:5]
    run = {"run_id": uuid.uuid4().hex[:12], "model_version": "margin-keys", "n_games": len(margins),
           "params": {"weights": weights, "sd": float(s.get("model.margin_sd", 13.5))},
           "metrics": {"top_weights": top}, "promoted": False, "created_at": _now(), "sport": s.sport,
           "notes": "key-number weights refit from final scores: " + ", ".join(f"{k}:{w:.2f}" for k, w in top)}
    st.append("learning_runs", [run])
    return run


def _learn_weather(st: Storage, s: Settings, games: dict[str, dict]) -> dict:
    """Refit how weather lowers total points, from every final outdoor game with weather."""
    w = latest_weather(st, list(games))
    rows = []
    for gid, r in w.items():
        if r.get("indoor") or r.get("wind_mph") is None:
            continue
        g = games[gid]
        rows.append({**wx.weather_terms(r), "total": int(g["home_score"]) + int(g["away_score"]),
                     "margin": int(g["home_score"]) - int(g["away_score"])})
    fit = fit_weather_totals(rows, WX_PRIOR, float(s.get("model.weather_prior_strength", 200)))
    from .models.weather import BAD_DROP, RATIO_PRIOR_GAMES, expected_total
    bad = [r["margin"] for r in rows if fit["base"] - expected_total(fit, r) >= BAD_DROP]
    calm = [r["margin"] for r in rows if fit["base"] - expected_total(fit, r) < 0.5]
    sd_bad = float(np.std(bad)) if len(bad) > 1 else None
    sd_calm = float(np.std(calm)) if len(calm) > 1 else None
    ratio = (sd_bad / sd_calm) if sd_bad and sd_calm else 1.0
    ratio_shrunk = 1 + (ratio - 1) * len(bad) / (len(bad) + RATIO_PRIOR_GAMES)
    fit["apply_sd"] = bool(ratio_shrunk < 1.0)
    metrics = {"n_outdoor": len(rows), "n_bad_weather": len(bad), "margin_sd_bad": sd_bad,
               "margin_sd_calm": sd_calm, "sd_ratio_shrunk": ratio_shrunk, "apply_sd": fit["apply_sd"],
               "sd_scale_20mph": sd_scale(fit, {"wind_over10": 10.0})}
    c = fit["coef"]
    run = {"run_id": uuid.uuid4().hex[:12], "model_version": "weather-total", "n_games": len(rows),
           "params": fit, "metrics": metrics, "promoted": False, "created_at": _now(), "sport": s.sport,
           "notes": (f"weather refit ({fit['note']}): calm total {fit['base']:.1f}; per mph wind over 10 "
                     f"{c['wind_over10']:+.2f}, rain {c['precip_mm']:+.2f}/mm, snow {c['snow_cm']:+.2f}/cm, "
                     f"cold {c['cold_under32']:+.2f}/deg; margins in bad weather sd {sd_bad or 0:.1f} vs calm {sd_calm or 0:.1f} "
                     f"-> narrowing {'ON' if fit['apply_sd'] else 'OFF'}; 20 mph wind -> margin sd x{metrics['sd_scale_20mph']:.2f}")}
    st.append("learning_runs", [run])
    return run


def _params(m: V2Model) -> dict:
    return {"coef": m.coef.tolist(), "cov": m.cov.tolist(), "resid_sd": m.resid_sd, "features": FEATURES}
