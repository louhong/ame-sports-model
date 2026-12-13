from datetime import datetime, timezone

from ame.collectors.espn import parse_injuries, parse_news, parse_scoreboard
from ame.collectors.odds_api import parse_odds
from ame.collectors.polymarket import parse_spread_markets
from ame.collectors.teams import to_abbr

T0 = datetime(2026, 12, 13, 3, 0, tzinfo=timezone.utc)

SCOREBOARD = {"season": {"year": 2027}, "events": [{
    "id": "401", "date": "2026-12-13T03:00Z",
    "status": {"type": {"name": "STATUS_SCHEDULED", "completed": False}},
    "competitions": [{"neutralSite": False,
        "competitors": [{"homeAway": "home", "team": {"abbreviation": "LAL"}, "score": "0"},
                        {"homeAway": "away", "team": {"abbreviation": "BOS"}, "score": "0"}],
        "odds": [{"provider": {"name": "ESPN BET"}, "spread": -3.5}]}]}]}


def test_team_names():
    assert to_abbr("Los Angeles Lakers") == "LAL"
    assert to_abbr("Lakers") == "LAL"
    assert to_abbr("GS") == "GSW"
    assert to_abbr("LA Clippers") == "LAC"
    assert to_abbr("Portland Trail Blazers") == "POR"


def test_scoreboard():
    games, snaps = parse_scoreboard(SCOREBOARD, T0)
    assert games[0]["game_id"] == "nba-401" and games[0]["home_team"] == "LAL"
    assert games[0]["home_score"] is None
    assert snaps[0]["home_line"] == -3.5 and snaps[0]["source"] == "espn"


def test_odds_api_and_polymarket():
    games, _ = parse_scoreboard(SCOREBOARD, T0)
    odds = [{"id": "x", "commence_time": "2026-12-13T03:05:00Z", "home_team": "Los Angeles Lakers",
             "away_team": "Boston Celtics", "bookmakers": [{"key": "pinnacle", "last_update": "2026-12-13T02:00:00Z",
             "markets": [{"key": "spreads", "outcomes": [
                 {"name": "Los Angeles Lakers", "price": 1.95, "point": -4.0},
                 {"name": "Boston Celtics", "price": 1.95, "point": 4.0}]}]}]}]
    rows = parse_odds(odds, games, T0)
    assert rows[0]["home_line"] == -4.0 and abs(rows[0]["home_prob_novig"] - 0.5) < 1e-9

    events = [{"startTime": "2026-12-13T03:00:00Z", "markets": [{
        "id": 9, "sportsMarketType": "spreads", "line": 4.5, "question": "Spread: Celtics (+4.5)",
        "outcomes": '["Celtics", "Lakers"]', "clobTokenIds": '["t_bos", "t_lal"]',
        "gameStartTime": "2026-12-13 03:00:00+00"}]}]
    depth = {"t_lal": (0.47, 900.0), "t_bos": (0.55, 1200.0)}
    pm = parse_spread_markets(events, games, depth_fn=lambda t: depth[t], collected_at=T0)
    assert len(pm) == 1
    r = pm[0]
    assert r["home_line"] == -4.5          # Celtics +4.5 -> Lakers -4.5
    assert r["home_ask"] == 0.47 and r["away_ask"] == 0.55


def test_injuries_and_news():
    inj = {"injuries": [{"displayName": "Boston Celtics", "injuries": [{
        "status": "Out", "date": "2026-12-12T18:00Z", "shortComment": "ankle",
        "athlete": {"displayName": "Player A", "team": {"abbreviation": "BOS"}}}]}]}
    r = parse_injuries(inj, T0)[0]
    assert r["team"] == "BOS" and r["status"] == "Out"
    news = {"articles": [{"id": 5, "headline": "X out", "published": "2026-12-12T20:00:00Z",
                          "categories": [{"type": "team", "description": "Boston Celtics"}],
                          "links": {"web": {"href": "https://e"}}}]}
    assert parse_news(news, T0)[0]["teams"] == "BOS"


def test_game_date_is_pacific():
    games, _ = parse_scoreboard(SCOREBOARD, T0)   # 03:00 UTC Dec 13 = 7 PM PT Dec 12
    assert str(games[0]["game_date"]) == "2026-12-12"


def test_config_found_and_has_policies():
    from ame.config import get_settings
    get_settings.cache_clear()
    s = get_settings()
    assert s.get("policies", {}).get("balanced") == 0.03
