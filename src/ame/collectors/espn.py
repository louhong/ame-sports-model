"""ESPN public site API (free, no key): schedule/results, free consensus odds, injuries, news.

These endpoints are unofficial. They are stable in practice but can change without notice,
so every parser here is defensive and the data-completeness filter catches gaps.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .http import get_json
from .teams import to_abbr

ROOT = "https://site.api.espn.com/apis/site/v2/sports"
PATHS = {"nba": "basketball/nba", "nfl": "football/nfl"}
BASE = f"{ROOT}/{PATHS['nba']}"  # kept for older callers


def base(sport: str = "nba") -> str:
    return f"{ROOT}/{PATHS[sport]}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_scoreboard(data: dict[str, Any], collected_at: datetime | None = None,
                     sport: str = "nba") -> tuple[list[dict], list[dict]]:
    """Return (games, market_snapshots) from an ESPN scoreboard payload."""
    collected_at = collected_at or _now()
    games, snaps = [], []
    season = (data.get("season") or {}).get("year")
    for ev in data.get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        home, away = teams.get("home", {}), teams.get("away", {})
        h = to_abbr((home.get("team") or {}).get("abbreviation") or (home.get("team") or {}).get("displayName"), sport)
        a = to_abbr((away.get("team") or {}).get("abbreviation") or (away.get("team") or {}).get("displayName"), sport)
        start = _ts(ev.get("date"))
        status = ((ev.get("status") or {}).get("type") or {}).get("name", "")
        final = ((ev.get("status") or {}).get("type") or {}).get("completed", False)
        gid = f"{sport}-{ev.get('id')}"
        games.append({
            "game_id": gid, "sport": sport, "season": season,
            # Local (Pacific) date: a 7 PM PT tip-off is 03:00 UTC the next day.
            "game_date": start.astimezone(ZoneInfo("America/Los_Angeles")).date() if start else None, "start_time": start,
            "home_team": h, "away_team": a, "status": status,
            "home_score": int(home["score"]) if final and home.get("score") not in (None, "") else None,
            "away_score": int(away["score"]) if final and away.get("score") not in (None, "") else None,
            "neutral_site": bool(comp.get("neutralSite", False)), "collected_at": collected_at,
        })
        for odd in comp.get("odds") or []:
            spread = odd.get("spread")
            if spread is None:
                continue
            # ESPN 'spread' is the home line (negative = home favored) in current payloads.
            prov = (odd.get("provider") or {}).get("name", "espn")
            hp = ((odd.get("homeTeamOdds") or {}).get("spreadOdds"))
            ap = ((odd.get("awayTeamOdds") or {}).get("spreadOdds"))
            snaps.append({
                "snapshot_id": hashlib.sha1(f"{gid}|espn|{prov}|{collected_at.isoformat()}".encode()).hexdigest()[:16],
                "game_id": gid, "source": "espn", "book": prov, "market": "spread",
                "home_line": float(spread), "home_price": hp, "away_price": ap,
                "home_prob_novig": None, "home_ask": None, "away_ask": None,
                "home_ask_depth_usd": None, "away_ask_depth_usd": None, "market_ref": None,
                "source_updated_at": None, "collected_at": collected_at,
            })
    return games, snaps


def fetch_scoreboard(day: date, sport: str = "nba") -> tuple[list[dict], list[dict]]:
    data = get_json(f"{base(sport)}/scoreboard", {"dates": day.strftime("%Y%m%d"), "limit": 50})
    return parse_scoreboard(data, sport=sport)


def fetch_season_week(year: int, seasontype: int, week: int, sport: str = "nfl") -> list[dict]:
    """One NFL week of results (seasontype 2 = regular season, 3 = playoffs). Results only."""
    data = get_json(f"{base(sport)}/scoreboard", {"dates": year, "seasontype": seasontype, "week": week, "limit": 50})
    games, _ = parse_scoreboard(data, sport=sport)
    return games


def parse_injuries(data: dict[str, Any], collected_at: datetime | None = None, sport: str = "nba") -> list[dict]:
    collected_at = collected_at or _now()
    rows = []
    for team in data.get("injuries", []):
        for inj in team.get("injuries", []):
            ath = inj.get("athlete") or {}
            t = to_abbr((ath.get("team") or {}).get("abbreviation") or team.get("displayName"), sport)
            details = inj.get("details") or {}
            rows.append({
                "game_id": None, "team": t, "player": ath.get("displayName"),
                "status": inj.get("status"),
                "detail": inj.get("shortComment") or details.get("detail") or details.get("type"),
                "source": "espn", "source_updated_at": _ts(inj.get("date")), "collected_at": collected_at,
                "sport": sport,
            })
    return rows


def fetch_injuries(sport: str = "nba") -> list[dict]:
    return parse_injuries(get_json(f"{base(sport)}/injuries"), sport=sport)


def parse_news(data: dict[str, Any], collected_at: datetime | None = None, sport: str = "nba") -> list[dict]:
    collected_at = collected_at or _now()
    rows = []
    for art in data.get("articles", []):
        teams = []
        for c in art.get("categories", []) or []:
            if c.get("type") == "team":
                ab = to_abbr((c.get("team") or {}).get("description") or c.get("description"), sport)
                if ab:
                    teams.append(ab)
        url = ((art.get("links") or {}).get("web") or {}).get("href")
        nid = str(art.get("id") or hashlib.sha1((url or art.get("headline", "")).encode()).hexdigest()[:16])
        rows.append({
            "news_id": f"espn-{nid}", "headline": art.get("headline"), "description": art.get("description"),
            "url": url, "published_at": _ts(art.get("published")), "teams": ",".join(sorted(set(teams))),
            "source": "espn", "collected_at": collected_at, "sport": sport,
        })
    return rows


def fetch_news(limit: int = 50, sport: str = "nba") -> list[dict]:
    return parse_news(get_json(f"{base(sport)}/news", {"limit": limit}), sport=sport)
