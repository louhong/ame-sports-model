"""Rest and scheduling features from the games table."""
from __future__ import annotations

from datetime import datetime

from .ratings import _dt


def rest_days(games: list[dict], team: str, start: datetime) -> int | None:
    """Days since the team's previous game (1 = back-to-back). None if no prior game."""
    prev = [_dt(g["start_time"]) for g in games
            if team in (g["home_team"], g["away_team"]) and g.get("start_time") and _dt(g["start_time"]) < start]
    if not prev:
        return None
    return (start.date() - max(prev).date()).days


def rest_features(games: list[dict], home: str, away: str, start: datetime) -> dict[str, float]:
    rh, ra = rest_days(games, home, start), rest_days(games, away, start)
    cap = lambda d: 3 if d is None else min(d, 3)  # noqa: E731
    return {
        "rest_home": float(cap(rh)), "rest_away": float(cap(ra)),
        "rest_diff": float(cap(rh) - cap(ra)),
        "b2b_diff": float((1 if ra == 1 else 0) - (1 if rh == 1 else 0)),  # + favours home
    }
