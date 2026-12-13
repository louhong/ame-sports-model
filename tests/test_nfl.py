"""NFL support: team names, key-number margin model, sport isolation, credit saver."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from ame import pipeline
from ame.collectors.teams import to_abbr
from ame.config import Settings, for_sport
from ame.models.pricing import NFL_KEY_PRIOR, KeyNumberMargin, cover_prob, fit_key_weights, implied_mean_margin
from ame.storage.duckdb_store import DuckDBStorage

CFG = yaml.safe_load((Path(__file__).parents[1] / "config" / "settings.yaml").read_text())
UTC = timezone.utc


def nfl_settings():
    raw = for_sport(CFG, "nfl")
    return Settings(raw=raw, storage="duckdb", duckdb_path=":memory:")


def test_nfl_team_names():
    assert to_abbr("Kansas City Chiefs", "nfl") == "KC"
    assert to_abbr("Chiefs", "nfl") == "KC"
    assert to_abbr("WAS", "nfl") == "WSH"
    assert to_abbr("Los Angeles Rams", "nfl") == "LAR"
    assert to_abbr("Los Angeles Chargers", "nfl") == "LAC"
    assert to_abbr("49ers", "nfl") == "SF"
    # Same code, other league: NBA lookups are unchanged.
    assert to_abbr("NO", "nba") == "NOP" and to_abbr("NO", "nfl") == "NO"


def test_sport_settings_merge():
    s = nfl_settings()
    assert s.sport == "nfl" and s.get("model.margin_sd") == 13.5 and s.get("model.key_numbers") is True
    assert s.get("policies.balanced") == 0.03            # shared value kept
    assert for_sport(CFG, "nba")["model"]["margin_sd"] == 12.5


def test_key_numbers_change_the_half_point_through_3():
    m = KeyNumberMargin(13.5)
    mu = implied_mean_margin(-3.0, 0.5, m)              # pick'em price at -3
    assert abs(cover_prob(mu, -3.0, m) - 0.5) < 1e-3
    p25, p35 = cover_prob(mu, -2.5, m), cover_prob(mu, -3.5, m)
    plain25, plain35 = cover_prob(-(-3.0), -2.5, 13.5), cover_prob(3.0, -3.5, 13.5)
    # Buying the hook through 3 is worth much more than in a smooth model.
    assert (p25 - p35) > 2 * (plain25 - plain35)
    assert abs(cover_prob(mu, -2.5, m, "home") + cover_prob(mu, -2.5, m, "away") - 1) < 1e-9


def test_fit_key_weights_finds_spike_at_3():
    rng = np.random.default_rng(0)
    m = np.round(rng.normal(2, 13.5, 5000)).astype(int)
    m[:600] = 3                                           # extra 3-point games
    w = fit_key_weights(list(m), {k: 1.0 for k in range(41)}, prior_strength=50)
    assert w[3] > 1.5 and w[3] == max(w.values())


def seed_both(st, now):
    rows = []
    for i in range(40):
        t = now - timedelta(days=7 * (40 - i))
        rows.append({"game_id": f"nfl-p{i}", "sport": "nfl", "season": 2026, "game_date": t.date(), "start_time": t,
                     "home_team": ["KC", "BUF"][i % 2], "away_team": ["BUF", "KC"][i % 2], "status": "STATUS_FINAL",
                     "home_score": 24 + (3 if i % 3 else 7), "away_score": 24, "neutral_site": False, "collected_at": t})
    t = now + timedelta(hours=3)
    rows.append({"game_id": "nfl-sun", "sport": "nfl", "season": 2026, "game_date": t.date(), "start_time": t,
                 "home_team": "KC", "away_team": "BUF", "status": "STATUS_SCHEDULED", "home_score": None,
                 "away_score": None, "neutral_site": False, "collected_at": now})
    rows.append({"game_id": "nba-tonight", "sport": "nba", "season": 2027, "game_date": t.date(), "start_time": t,
                 "home_team": "LAL", "away_team": "BOS", "status": "STATUS_SCHEDULED", "home_score": None,
                 "away_score": None, "neutral_site": False, "collected_at": now})
    st.append("games", rows)
    base = {"market": "spread", "home_price": None, "away_price": None, "home_ask": None, "away_ask": None,
            "home_ask_depth_usd": None, "away_ask_depth_usd": None, "market_ref": None, "source_updated_at": None}
    st.append("market_snapshots", [
        {**base, "snapshot_id": "n1", "game_id": "nfl-sun", "source": "odds_api", "book": "pinnacle",
         "home_line": -3.0, "home_prob_novig": 0.5, "collected_at": now - timedelta(minutes=10)},
        # Polymarket KC -2.5 at 0.50: worth ~0.53 when the sharp line is a pick'em -3.
        {**base, "snapshot_id": "n2", "game_id": "nfl-sun", "source": "polymarket", "book": "polymarket",
         "home_line": -2.5, "home_prob_novig": None, "home_ask": 0.50, "away_ask": 0.52, "home_ask_depth_usd": 5000.0,
         "away_ask_depth_usd": 5000.0, "market_ref": "pm-nfl", "collected_at": now - timedelta(minutes=5)},
        {**base, "snapshot_id": "b1", "game_id": "nba-tonight", "source": "odds_api", "book": "pinnacle",
         "home_line": -4.0, "home_prob_novig": 0.5, "collected_at": now - timedelta(minutes=10)},
    ])


def test_nfl_pipeline_is_isolated_and_uses_key_numbers():
    now = datetime.now(UTC).replace(microsecond=0)
    st = DuckDBStorage(":memory:")
    seed_both(st, now)
    s = nfl_settings()
    out = pipeline.predict(st, s, now=now)
    assert out["sport"] == "nfl" and out["games"] == 1
    fc = st.query("SELECT * FROM forecasts")
    assert fc and all(r["game_id"].startswith("nfl-") for r in fc)
    kc = [p for p in out["picks"] if p["side"] == "home" and p["home_line"] == -2.5]
    assert kc and kc[0]["edge"] > 0.02, out

    run = pipeline.learn(st, s)
    keys = st.query("SELECT * FROM learning_runs WHERE model_version = 'margin-keys'")
    assert keys and keys[0]["sport"] == "nfl" and keys[0]["n_games"] == 40
    assert run["sport"] == "nfl"
    assert isinstance(pipeline.margin_model(st, s), KeyNumberMargin)
    # NBA side sees none of it.
    from ame.config import get_settings
    nba = get_settings(sport="nba")
    assert pipeline.margin_model(st, nba) == 12.5
    assert pipeline.load_v2(st, nba).version == "v2-ame-prior"
    assert [g["game_id"] for g in pipeline.latest_games(st, sport="nba")] == ["nba-tonight"]


def test_nfl_odds_credit_saver():
    s = nfl_settings()
    tz_now = datetime(2026, 12, 13, 20, 0, tzinfo=UTC)          # 12:00 PT Sunday
    game = lambda mins: {"start_time": tz_now + timedelta(minutes=mins)}  # noqa: E731
    assert pipeline._should_pull_odds(s, [game(30)], tz_now)[0]          # kickoff in 30 min
    assert not pipeline._should_pull_odds(s, [game(300)], tz_now)[0]     # 5 h away, not morning
    morning = datetime(2026, 12, 13, 15, 0, tzinfo=UTC)                  # 07:00 PT
    assert pipeline._should_pull_odds(s, [{"start_time": morning + timedelta(hours=3)}], morning)[0]
    assert not pipeline._should_pull_odds(s, [{"start_time": morning + timedelta(days=3)}], morning)[0]
    from ame.config import get_settings
    assert pipeline._should_pull_odds(get_settings(sport="nba"), [], tz_now)[0]   # NBA: always


def test_tail_weights_keep_prior():
    rng = np.random.default_rng(1)
    m = list(np.round(rng.normal(2, 13.5, 3000)).astype(int)) + [31] * 40
    w = fit_key_weights(m, NFL_KEY_PRIOR)
    assert w[31] == 1.0 and w[28] == NFL_KEY_PRIOR[28]


def test_nfl_rejects_far_alternate_lines():
    from ame.models.ame import Prediction
    from ame.selection.engine import evaluate_side
    s = nfl_settings()
    now = datetime.now(UTC)
    pred = Prediction("v1-consensus", 3.0, 0.6, 3.0)          # market: home -3
    near = evaluate_side(pred, "g", -2.5, "home", 0.50, 5000, now, s, KeyNumberMargin(13.5), 0, now=now)
    far = evaluate_side(pred, "g", 7.5, "away", 0.20, 5000, now, s, KeyNumberMargin(13.5), 0, now=now)
    assert not any(f.startswith("alt_line") for f in near.fails)
    assert any(f.startswith("alt_line") for f in far.fails) and not far.qualified
