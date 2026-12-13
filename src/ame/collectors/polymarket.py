"""Polymarket public market data (no key): Gamma for discovery, CLOB for order books.

Paper only: AME reads prices. It never signs or places orders.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

from .http import get_json
from .matching import match_game
from .teams import to_abbr

log = logging.getLogger(__name__)
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"


def _maybe_json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
    except ValueError:
        return None


def series_id(sport: str = "nba") -> str | None:
    for s in get_json(f"{GAMMA}/sports"):
        if str(s.get("sport", "")).lower() == sport:
            return str(s.get("series"))
    return None


def nba_series_id() -> str | None:
    return series_id("nba")


def fetch_events(series_id: str, limit: int = 100) -> list[dict]:
    return get_json(f"{GAMMA}/events", {"series_id": series_id, "closed": "false", "limit": limit})


def book_depth(token_id: str, within: float = 0.02) -> tuple[float | None, float]:
    """Best ask and USD depth available within `within` of the best ask."""
    book = get_json(f"{CLOB}/book", {"token_id": token_id})
    asks = sorted(((float(a["price"]), float(a["size"])) for a in book.get("asks", [])), key=lambda x: x[0])
    if not asks:
        return None, 0.0
    best = asks[0][0]
    depth = sum(p * s for p, s in asks if p <= best + within + 1e-9)
    return best, depth


_LINE_RE = re.compile(r"([A-Za-z .'0-9]+?)\s*\(([+-]?\d+(?:\.\d+)?)\)")


def _line_team(market: dict, sport: str = "nba") -> tuple[str | None, float | None]:
    """Which team the `line` belongs to. Gamma's `line` refers to the team named in the
    question / groupItemTitle, e.g. 'Spread: Lakers (-5.5)'."""
    line = market.get("line")
    text = market.get("groupItemTitle") or market.get("question") or ""
    m = _LINE_RE.search(text)
    if m:
        return to_abbr(m.group(1), sport), float(m.group(2)) if line is None else float(line)
    outs = _maybe_json(market.get("outcomes")) or []
    return (to_abbr(outs[0], sport) if outs else None), (float(line) if line is not None else None)


def parse_spread_markets(events: list[dict], games: list[dict], depth_fn=book_depth,
                         collected_at: datetime | None = None, sport: str = "nba") -> list[dict]:
    collected_at = collected_at or datetime.now(timezone.utc)
    rows = []
    for ev in events:
        for mk in ev.get("markets", []) or []:
            if (mk.get("sportsMarketType") or "").lower() not in ("spreads", "spread"):
                continue
            if mk.get("closed") or mk.get("active") is False:
                continue
            outs = [to_abbr(o, sport) for o in (_maybe_json(mk.get("outcomes")) or [])]
            tokens = _maybe_json(mk.get("clobTokenIds")) or []
            if len(outs) != 2 or len(tokens) != 2 or None in outs:
                continue
            start = _ts(mk.get("gameStartTime") or ev.get("startTime") or ev.get("endDate"))
            gid = match_game(games, outs[0], outs[1], start)
            if gid is None:
                continue
            game = next(g for g in games if g["game_id"] == gid)
            team, line = _line_team(mk, sport)
            if team is None or line is None:
                continue
            home_line = line if team == game["home_team"] else -line
            idx_home = outs.index(game["home_team"]) if game["home_team"] in outs else None
            if idx_home is None:
                continue
            try:
                h_ask, h_depth = depth_fn(tokens[idx_home])
                a_ask, a_depth = depth_fn(tokens[1 - idx_home])
            except Exception as e:  # book fetch failed: keep the row, filters will reject it
                log.warning("polymarket book fetch failed for %s: %s", mk.get("id"), e)
                h_ask = a_ask = None
                h_depth = a_depth = 0.0
            rows.append({
                "snapshot_id": hashlib.sha1(f"{gid}|pm|{mk.get('id')}|{collected_at.isoformat()}".encode()).hexdigest()[:16],
                "game_id": gid, "source": "polymarket", "book": "polymarket", "market": "spread",
                "home_line": home_line, "home_price": None, "away_price": None, "home_prob_novig": None,
                "home_ask": h_ask, "away_ask": a_ask, "home_ask_depth_usd": h_depth, "away_ask_depth_usd": a_depth,
                "market_ref": str(mk.get("id")), "source_updated_at": _ts(mk.get("updatedAt")),
                "collected_at": collected_at,
            })
    return rows
