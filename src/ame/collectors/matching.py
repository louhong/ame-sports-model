from __future__ import annotations

from datetime import datetime, timedelta


def match_game(games: list[dict], home: str | None, away: str | None, start: datetime | None,
               window_hours: float = 14) -> str | None:
    """Find the game_id for (home, away, start). Swapped home/away is also accepted
    (some markets list teams in a different order); the caller handles line sign."""
    if not home or not away:
        return None
    best, best_dt = None, timedelta(hours=window_hours)
    for g in games:
        if {g["home_team"], g["away_team"]} != {home, away}:
            continue
        gs = g.get("start_time")
        if start is None or gs is None:
            return g["game_id"]
        if isinstance(gs, str):
            gs = datetime.fromisoformat(gs)
        dt = abs(gs - start)
        if dt <= best_dt:
            best, best_dt = g["game_id"], dt
    return best
