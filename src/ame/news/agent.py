"""News agent: Claude reads injury reports and NBA/NFL news, and returns structured signals.

The LLM never picks bets. It only turns text into numbers (who is out, how much it
matters, whether the market already moved). V2 then weights those numbers with a
learned, shrunk coefficient, so a bad LLM estimate cannot dominate the model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)
MODEL = os.environ.get("AME_NEWS_MODEL", "claude-opus-5-5")

SYSTEM = """You are the news desk of a paper-only {league} research model. You read injury reports
and news, and you output structured signals about player availability for today's games.

Rules:
- Only report facts that the provided sources support. Cite the source ids you used.
- impact_pts is the change in THAT TEAM's expected point margin versus a full-strength
  lineup, for this game only. {ranges} Returning players are positive.
- priced_in = true if the line moved toward the opponent after the news time, or the
  news is older than about 12 hours, or the player has been out for a long time
  (season-long absences are already in team ratings and the line).
- confidence: 0..1, how sure you are of the status (Questionable ~0.5, Out ~0.95).
- If nothing material is known for a team, return no signal for it. Do not guess."""

RANGES = {
    "nba": "Typical ranges: bench player 0 to -0.5; rotation starter -0.5 to -2; All-Star -2.5 to -5; "
           "MVP-level -5 to -7.",
    "nfl": "Typical ranges: most non-QB starters 0 to -1; elite WR/edge rusher/LT -1 to -2; starting QB "
           "replaced by a backup -3 to -7 (elite QB to weak backup is the high end). Several starters out on "
           "one unit (offensive line, secondary) add up. Also report weather only if a source names it.",
}


def system_prompt(sport: str = "nba") -> str:
    return SYSTEM.format(league=sport.upper(), ranges=RANGES[sport])


class PlayerSignal(BaseModel):
    game_id: str
    team: str = Field(description="team code exactly as in the games list")
    player: str
    status: Literal["out", "doubtful", "questionable", "probable", "available", "returning"]
    impact_pts: float
    confidence: float
    priced_in: bool
    rationale: str
    source_ids: list[str]


class NewsReport(BaseModel):
    signals: list[PlayerSignal]
    notes: str = Field(description="One or two sentences on anything else material (trades, rest days, coach news).")


def build_prompt(games: list[dict], injuries: list[dict], news: list[dict], lines: dict[str, dict]) -> str:
    def j(x):
        return json.dumps(x, default=str, indent=None)

    return (
        "Today's games (with current sharp line and line history):\n"
        + "\n".join(j({**{k: g[k] for k in ("game_id", "home_team", "away_team", "start_time")},
                        "line": lines.get(g["game_id"])}) for g in games)
        + "\n\nInjury report rows (source id = inj-<n>):\n"
        + "\n".join(j({"id": f"inj-{i}", **{k: r.get(k) for k in ("team", "player", "status", "detail", "source_updated_at")}})
                    for i, r in enumerate(injuries))
        + "\n\nNews items:\n"
        + "\n".join(j({"id": n["news_id"], "headline": n.get("headline"), "description": n.get("description"),
                       "published_at": n.get("published_at"), "teams": n.get("teams")}) for n in news)
        + "\n\nReturn signals only for teams playing today."
    )


def run_news_agent(games: list[dict], injuries: list[dict], news: list[dict], lines: dict[str, dict],
                   client=None, sport: str = "nba") -> list[dict]:
    if not games:
        return []
    teams = {g["home_team"] for g in games} | {g["away_team"] for g in games}
    injuries = [r for r in injuries if r.get("team") in teams]
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system_prompt(sport),
        messages=[{"role": "user", "content": build_prompt(games, injuries, news, lines)}],
        output_format=NewsReport,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        log.warning("news agent returned no parsed output (stop_reason=%s)", resp.stop_reason)
        return []
    now = datetime.now(timezone.utc)
    valid_games = {g["game_id"] for g in games}
    rows = []
    for s in resp.parsed_output.signals:
        if s.game_id not in valid_games or s.team not in teams:
            continue
        rows.append({
            "signal_id": hashlib.sha1(f"{s.game_id}|{s.team}|{s.player}|{now.isoformat()}".encode()).hexdigest()[:16],
            "game_id": s.game_id, "team": s.team, "player": s.player, "status": s.status,
            "impact_pts": max(min(s.impact_pts, 8.0), -8.0), "confidence": max(min(s.confidence, 1.0), 0.0),
            "priced_in": s.priced_in, "rationale": s.rationale[:500], "source_ids": ",".join(s.source_ids),
            "model": resp.model, "collected_at": now,
        })
    return rows


def news_net_impact(signals: list[dict], home: str, away: str) -> float:
    """Net effect on the home margin from signals the market has NOT priced in."""
    def team_sum(t):
        return sum(s["impact_pts"] * s["confidence"] for s in signals if s["team"] == t and not s["priced_in"])
    return team_sum(home) - team_sum(away)
