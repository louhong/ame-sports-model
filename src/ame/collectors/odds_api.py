"""The Odds API (https://the-odds-api.com). Free tier: 500 credits / month.

Cost control: we pass `bookmakers=` (up to 10 books = 1 region = 1 credit per market),
and only the `spreads` market, so each pull costs 1 credit. 6 pulls/day ~= 186 credits/month.
Pinnacle is the sharp reference used for the no-vig control.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from ..models.pricing import decimal_to_prob, no_vig_two_way
from .matching import match_game
from .teams import to_abbr

log = logging.getLogger(__name__)
SPORT_KEYS = {"nba": "basketball_nba", "nfl": "americanfootball_nfl"}
URL = "https://api.the-odds-api.com/v4/sports/{key}/odds"
SHARP_BOOKS = ("pinnacle",)
DEFAULT_BOOKS = "pinnacle,draftkings,fanduel,betmgm,williamhill_us"


def _ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def parse_odds(data: list[dict[str, Any]], games: list[dict], collected_at: datetime | None = None,
               sport: str = "nba") -> list[dict]:
    collected_at = collected_at or datetime.now(timezone.utc)
    rows = []
    for ev in data:
        home, away = to_abbr(ev.get("home_team"), sport), to_abbr(ev.get("away_team"), sport)
        gid = match_game(games, home, away, _ts(ev.get("commence_time")))
        if gid is None:
            log.warning("odds-api: no game match for %s @ %s", away, home)
            continue
        game = next(g for g in games if g["game_id"] == gid)
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk.get("key") != "spreads":
                    continue
                outs = {to_abbr(o.get("name"), sport): o for o in mk.get("outcomes", [])}
                ho, ao = outs.get(game["home_team"]), outs.get(game["away_team"])
                if not ho or not ao or ho.get("point") is None:
                    continue
                ph, pa = decimal_to_prob(float(ho["price"])), decimal_to_prob(float(ao["price"]))
                nh, _ = no_vig_two_way(ph, pa)
                rows.append({
                    "snapshot_id": hashlib.sha1(f"{gid}|odds_api|{bk['key']}|{collected_at.isoformat()}".encode()).hexdigest()[:16],
                    "game_id": gid, "source": "odds_api", "book": bk.get("key"), "market": "spread",
                    "home_line": float(ho["point"]), "home_price": float(ho["price"]), "away_price": float(ao["price"]),
                    "home_prob_novig": nh, "home_ask": None, "away_ask": None,
                    "home_ask_depth_usd": None, "away_ask_depth_usd": None, "market_ref": ev.get("id"),
                    "source_updated_at": _ts(mk.get("last_update") or bk.get("last_update")),
                    "collected_at": collected_at,
                })
    return rows


def fetch_odds(api_key: str, games: list[dict], bookmakers: str = DEFAULT_BOOKS,
               sport: str = "nba") -> tuple[list[dict], dict]:
    params = {"apiKey": api_key, "markets": "spreads", "bookmakers": bookmakers,
              "oddsFormat": "decimal", "dateFormat": "iso"}
    r = httpx.get(URL.format(key=SPORT_KEYS[sport]), params=params, timeout=20)
    r.raise_for_status()
    usage = {"remaining": r.headers.get("x-requests-remaining"), "used": r.headers.get("x-requests-used"),
             "last": r.headers.get("x-requests-last")}
    log.info("odds-api credits: %s", usage)
    return parse_odds(r.json(), games, sport=sport), usage
