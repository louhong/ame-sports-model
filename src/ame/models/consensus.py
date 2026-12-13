"""Market consensus and the Sharp No-Vig Control.

Priority: Pinnacle no-vig > median of other books (no-vig) > ESPN free line.
The result is the market's implied mean home margin, used by V1 and as V2's anchor.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from .pricing import implied_mean_margin


@dataclass
class Consensus:
    mean_margin: float
    home_line: float
    source: str
    n_books: int
    sharp: bool
    collected_at: object = None


def latest_by_book(snaps: list[dict]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for s in sorted(snaps, key=lambda s: str(s["collected_at"])):
        out[(s["source"], s["book"])] = s
    return out


def market_consensus(snaps: list[dict], sd: float = 12.5) -> Consensus | None:
    """`snaps` = all spread snapshots for one game up to the as-of time."""
    latest = latest_by_book([s for s in snaps if s["source"] != "polymarket"])
    sharp = [s for (src, bk), s in latest.items() if bk in ("pinnacle",)]
    if sharp:
        s = sharp[0]
        p = s.get("home_prob_novig") or 0.5
        return Consensus(implied_mean_margin(s["home_line"], p, sd), s["home_line"], "pinnacle", 1, True,
                         s["collected_at"])
    books = [s for (src, bk), s in latest.items() if src == "odds_api"]
    if books:
        means = [implied_mean_margin(s["home_line"], s.get("home_prob_novig") or 0.5, sd) for s in books]
        return Consensus(statistics.median(means), statistics.median(s["home_line"] for s in books),
                         "books_median", len(books), False, max(s["collected_at"] for s in books))
    espn = [s for (src, bk), s in latest.items() if src == "espn"]
    if espn:
        s = espn[0]
        return Consensus(-s["home_line"], s["home_line"], "espn", 1, False, s["collected_at"])
    return None


def line_movement(snaps: list[dict], book: str = "pinnacle") -> float:
    """Change in the home line from first to latest snapshot (pts). Negative = moved toward home."""
    s = sorted([x for x in snaps if x["book"] == book], key=lambda x: str(x["collected_at"]))
    if len(s) < 2:
        return 0.0
    return float(s[-1]["home_line"] - s[0]["home_line"])
