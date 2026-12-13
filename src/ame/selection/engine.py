"""Box 4 of the design: Calibrate -> Break-even -> EV -> Filters -> Rank & Select.

Every candidate (game x line x side) gets a full record, qualified or not, so missed
opportunities and filter decisions can be audited later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ..models.ame import Prediction
from ..models.pricing import break_even, cover_prob, expected_value


@dataclass
class Candidate:
    game_id: str
    side: str                 # "home" | "away"
    home_line: float
    price: float              # best ask (0..1)
    depth_usd: float
    p_cover: float
    p_lo: float
    p_hi: float
    p_be: float
    edge: float
    edge_lo: float
    aggressiveness: float
    fails: list[str] = field(default_factory=list)
    qualified: list[str] = field(default_factory=list)
    data_completeness: float = 1.0


def evaluate_side(pred: Prediction, game_id: str, home_line: float, side: str, price: float | None,
                  depth_usd: float, quote_time: datetime | None, cfg, sd: float, fee_bps: float,
                  now: datetime | None = None, data_completeness: float = 1.0) -> Candidate | None:
    if price is None or not 0 < price < 1:
        return None
    now = now or datetime.now(timezone.utc)
    z = 1.645  # 90% interval
    p = cover_prob(pred.mean_margin, home_line, sd, side)
    lo_mu, hi_mu = pred.mean_margin - z * pred.se, pred.mean_margin + z * pred.se
    pa, pb = cover_prob(lo_mu, home_line, sd, side), cover_prob(hi_mu, home_line, sd, side)
    p_lo, p_hi = min(pa, pb), max(pa, pb)
    p_be = break_even(price, fee_bps)
    edge, edge_lo = expected_value(p, p_be), expected_value(p_lo, p_be)

    fails: list[str] = []
    sel = lambda k, d: cfg.get(f"selection.{k}", d)  # noqa: E731
    if quote_time is not None:
        age_min = (now - quote_time).total_seconds() / 60
        if age_min > sel("freshness_minutes", 20):
            fails.append(f"stale:{age_min:.0f}m")
    else:
        fails.append("stale:unknown")
    if depth_usd < sel("min_liquidity_usd", 500):
        fails.append(f"liquidity:${depth_usd:.0f}")
    if p_hi - p_lo > sel("max_ci_width", 0.20):
        fails.append(f"ci_width:{p_hi - p_lo:.2f}")
    if sel("require_ci_lower_gt_zero", True) and edge_lo <= 0:
        fails.append("ci_lower<=0")
    # Sanity guard: a very large edge against a liquid market is almost always a data error
    # (for example a spread line read with the wrong sign), not a real edge.
    if edge > sel("max_edge", 0.15):
        fails.append(f"suspect_edge:{edge:.2f}")
    # No long shots: a cheap price means a rare outcome, priced from the uncertain tail.
    min_price = sel("min_price", None)
    if min_price is not None and price < float(min_price):
        fails.append(f"longshot:{price:.2f}")
    # Alternate lines far from the market's line depend on the tail of the margin model,
    # which is the least certain part. A sport can limit how far from the market line to go.
    far = sel("max_line_distance", None)
    if far is not None and abs(home_line + pred.mean_margin_market) > float(far):
        fails.append(f"alt_line:{abs(home_line + pred.mean_margin_market):.1f}")
    if data_completeness < sel("min_data_completeness", 0.8):
        fails.append(f"completeness:{data_completeness:.2f}")

    qualified = []
    if not fails:
        for name, thr in sorted(cfg.get("policies", {}).items(), key=lambda kv: -kv[1]):
            if edge >= thr:
                qualified.append(name)

    disagreement = abs(pred.mean_margin - pred.mean_margin_market)
    agg = aggressiveness_score(edge, p_hi - p_lo, depth_usd, disagreement, price)
    return Candidate(game_id, side, home_line, price, depth_usd, p, p_lo, p_hi, p_be, edge, edge_lo,
                     agg, fails, qualified, data_completeness)


def aggressiveness_score(edge: float, ci_width: float, depth_usd: float, disagreement_pts: float,
                         price: float) -> float:
    """0 (very conservative) .. 100 (very aggressive). Higher when the pick relies on a large
    disagreement with the sharp market, a wide CI, thin liquidity, or a long-shot price."""
    parts = [
        0.35 * min(disagreement_pts / 4.0, 1.0),
        0.25 * min(ci_width / 0.20, 1.0),
        0.20 * (1 - min(depth_usd / 5000.0, 1.0)),
        0.10 * min(max(edge, 0) / 0.10, 1.0),
        0.10 * min(abs(price - 0.5) / 0.4, 1.0),
    ]
    return float(np.clip(100 * sum(parts), 0, 100))


def gauge_label(score: float) -> str:
    for hi, name in ((20, "Very Conservative"), (40, "Conservative"), (60, "Balanced"), (80, "Aggressive")):
        if score <= hi:
            return name
    return "Very Aggressive"


def rank(cands: list[Candidate], policy: str) -> list[Candidate]:
    """One pick per game (event-level). Rank by lower-bound edge, then edge."""
    q = [c for c in cands if policy in c.qualified]
    best: dict[str, Candidate] = {}
    for c in q:
        cur = best.get(c.game_id)
        if cur is None or (c.edge_lo, c.edge) > (cur.edge_lo, cur.edge):
            best[c.game_id] = c
    return sorted(best.values(), key=lambda c: (c.edge_lo, c.edge), reverse=True)
