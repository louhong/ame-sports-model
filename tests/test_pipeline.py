"""End-to-end on synthetic data: collect rows -> predict -> settle -> learn -> report."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from ame import pipeline
from ame.config import Settings
from ame.ledger.hashing import verify_chain
from ame.news.agent import NewsReport, PlayerSignal, run_news_agent
from ame.reports.daily import daily_audit, primary_report
from ame.storage.duckdb_store import DuckDBStorage

import yaml
from pathlib import Path

CFG = yaml.safe_load((Path(__file__).parents[1] / "config" / "settings.yaml").read_text())
UTC = timezone.utc


def settings(**kw):
    raw = {**CFG}
    raw["model"] = {**CFG["model"], "min_games_to_fit": 40}
    return Settings(raw=raw, storage="duckdb", duckdb_path=":memory:", **kw)


def seed(st, now):
    rng = np.random.default_rng(1)
    teams = ["LAL", "BOS", "DEN", "MIA", "NYK", "GSW"]
    games = []
    # 80 past games with results
    for i in range(80):
        h, a = rng.choice(teams, 2, replace=False)
        t = now - timedelta(days=80 - i, hours=1)
        hs = int(110 + rng.normal(3, 12)); as_ = 110
        games.append({"game_id": f"nba-p{i}", "sport": "nba", "season": 2027, "game_date": t.date(),
                      "start_time": t, "home_team": h, "away_team": a, "status": "STATUS_FINAL",
                      "home_score": hs, "away_score": as_, "neutral_site": False, "collected_at": t})
    # today's game
    t = now + timedelta(hours=3)
    games.append({"game_id": "nba-today", "sport": "nba", "season": 2027, "game_date": t.date(), "start_time": t,
                  "home_team": "LAL", "away_team": "BOS", "status": "STATUS_SCHEDULED", "home_score": None,
                  "away_score": None, "neutral_site": False, "collected_at": now - timedelta(minutes=5)})
    st.append("games", games)
    snap = lambda **k: {"snapshot_id": k.pop("sid"), "game_id": "nba-today", "market": "spread",
                        "home_price": None, "away_price": None, "home_prob_novig": None, "home_ask": None,
                        "away_ask": None, "home_ask_depth_usd": None, "away_ask_depth_usd": None,
                        "market_ref": None, "source_updated_at": None, **k}
    st.append("market_snapshots", [
        snap(sid="a", source="odds_api", book="pinnacle", home_line=-3.0, home_prob_novig=0.5,
             collected_at=now - timedelta(hours=5)),
        snap(sid="b", source="odds_api", book="pinnacle", home_line=-4.0, home_prob_novig=0.5,
             collected_at=now - timedelta(minutes=10)),
        # Polymarket offers Lakers -2.5 at 0.50: worth ~0.55 if the true line is -4.
        snap(sid="c", source="polymarket", book="polymarket", home_line=-2.5, home_ask=0.50, away_ask=0.52,
             home_ask_depth_usd=3000.0, away_ask_depth_usd=3000.0, market_ref="pm1",
             collected_at=now - timedelta(minutes=5)),
    ])
    return games


class FakeClient:
    def __init__(self):
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self.parse))

    def parse(self, **kw):
        assert kw["model"] and kw["output_format"] is NewsReport
        rep = NewsReport(signals=[PlayerSignal(game_id="nba-today", team="BOS", player="Star", status="out",
                                               impact_pts=-3.0, confidence=0.9, priced_in=False,
                                               rationale="ruled out", source_ids=["inj-0"])], notes="")
        return SimpleNamespace(stop_reason="end_turn", parsed_output=rep, model="claude-opus-5-5")


def test_end_to_end():
    now = datetime.now(UTC).replace(microsecond=0)
    s = settings()
    st = DuckDBStorage(":memory:")
    seed(st, now)
    games = [g for g in pipeline.latest_games(st) if g["game_id"] == "nba-today"]
    sig = run_news_agent(games, [], [], {}, client=FakeClient())
    assert sig and sig[0]["impact_pts"] == -3.0
    st.append("news_signals", sig)

    out = pipeline.predict(st, s, now=now)
    assert out["forecasts"] > 0
    assert out["champion"] == "v1"
    assert any(p["side"] == "home" for p in out["picks"]), out
    fc = st.query("SELECT * FROM forecasts ORDER BY created_at, forecast_id")
    v2_ref = [r for r in fc if r["model_version"].startswith("v2") and r["filter_fails"] == "reference"][0]
    assert v2_ref["mean_margin"] > v2_ref["mean_margin_market"]  # BOS star out -> LAL margin up
    # Hash chain intact in insertion order.
    ordered = st.query("SELECT * FROM forecasts")
    assert verify_chain(ordered) is None

    # Finish the game: LAL wins by 6 -> LAL -2.5 covers.
    g = dict(games[0]); g.update(status="STATUS_FINAL", home_score=116, away_score=110, collected_at=now + timedelta(hours=6))
    st.append("games", [g])
    n = pipeline.settle(st, s)
    assert n > 0
    res = st.query("SELECT * FROM settlements")
    home = [r for r in res if r["result"] == "win"]
    assert home and home[0]["clv_prob"] > 0

    run = pipeline.learn(st, s)
    assert run["model_version"] == "v2-ame-1.0"   # 1 game < 25: priors kept

    audit = daily_audit(st, s, games[0]["game_date"])
    bal = [a for a in audit if a["policy"] == "balanced"][0]
    assert bal["picks"] == 1 and bal["wins"] == 1

    rep = primary_report(st, s)
    assert "BOS@LAL" in rep and "Paper only" in rep


def test_v2_fit_shrinks_to_prior():
    from ame.models.ame import V2Model

    s = settings()
    prior = V2Model.from_priors(s)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = X @ np.array([0.3, 0.0, 0.0, 0.8, 0.0]) + rng.normal(0, 12, 400)
    m = V2Model.fit(X, y, prior, alpha=25)
    assert m.n_games == 400 and m.coef.shape == (5,)
    assert np.all(np.isfinite(m.cov))


def test_learn_refit_path():
    now = datetime.now(UTC).replace(microsecond=0)
    s = settings()
    s.raw["model"]["min_games_to_fit"] = 1
    st = DuckDBStorage(":memory:")
    games = seed(st, now)
    pipeline.predict(st, s, now=now)
    g = dict(games[-1]); g.update(status="STATUS_FINAL", home_score=100, away_score=110, collected_at=now + timedelta(hours=6))
    st.append("games", [g])
    pipeline.settle(st, s)
    run = pipeline.learn(st, s)
    assert run["model_version"].startswith("v2-ame-")
    assert run["promoted"] is False and "gate" in run["metrics"]
    assert pipeline.load_v2(st, s).version == run["model_version"]


def test_final_picks_use_only_last_run_per_game():
    from ame.evaluation.metrics import final_picks, final_picks_sql
    from ame.storage.duckdb_store import DuckDBStorage
    from datetime import datetime, timedelta, timezone
    st = DuckDBStorage(":memory:")
    t0 = datetime(2026, 12, 16, 22, 0, tzinfo=timezone.utc)
    def fc(fid, gid, t, side, edge, pol, price=0.6):
        return {"forecast_id": fid, "run_id": str(t), "game_id": gid, "model_version": "v1-consensus", "market": "spread",
                "side": side, "home_line": 1.5, "price": price, "edge": edge, "qualified_policies": pol,
                "filter_fails": "", "created_at": t}
    st.append("forecasts", [
        fc("a1", "nba-1", t0, "home", 0.05, "balanced,aggressive"),             # early run: MIN
        fc("a2", "nba-1", t0 + timedelta(hours=2), "away", 0.04, "balanced"),  # last run flips: LAL
        fc("b1", "nba-2", t0, "home", 0.05, "balanced"),                        # early pick ...
        fc("b2", "nba-2", t0 + timedelta(hours=2), "home", None, "", None),     # ... last run: no bet
    ])
    st.append("settlements", [{"forecast_id": "a1", "game_id": "nba-1", "result": "loss", "pnl_per_unit": -1.0},
                              {"forecast_id": "a2", "game_id": "nba-1", "result": "win", "pnl_per_unit": 0.6}])
    rows = st.query(final_picks_sql("forecasts", "settlements", "game_id LIKE 'nba-%'"))
    picks = final_picks(rows, "balanced", "v1")
    assert [(p["forecast_id"], p["result"]) for p in picks] == [("a2", "win")]


def test_ame_version_numbers():
    from ame.models.ame import ame_version
    assert [ame_version(n) for n in (0, 24, 25, 50, 75, 99, 100, 125, 200)] == [
        "v2-ame-1.0", "v2-ame-1.0", "v2-ame-1.1", "v2-ame-1.2", "v2-ame-1.3", "v2-ame-1.3", "v2-ame-2.0", "v2-ame-2.1", "v2-ame-3.0"]
