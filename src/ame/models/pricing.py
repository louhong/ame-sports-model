"""Pricing math: no-vig, spread cover probability, break-even, expected value.

Sign convention (used everywhere in AME):
  margin  M = home_points - away_points
  home_line L (e.g. -5.5 means home is favored by 5.5)
  home covers  <=>  M + L > 0
"""
from __future__ import annotations

import math

from scipy.stats import norm


def american_to_prob(odds: float) -> float:
    """Implied probability (with vig) from American odds."""
    if odds >= 100:
        return 100.0 / (odds + 100.0)
    if odds <= -100:
        return -odds / (-odds + 100.0)
    raise ValueError(f"invalid American odds: {odds}")


def decimal_to_prob(dec: float) -> float:
    if dec <= 1.0:
        raise ValueError(f"invalid decimal odds: {dec}")
    return 1.0 / dec


def no_vig_two_way(p_a: float, p_b: float) -> tuple[float, float]:
    """Remove the vig from a two-way market (multiplicative / proportional method)."""
    s = p_a + p_b
    if s <= 0:
        raise ValueError("probabilities must be positive")
    return p_a / s, p_b / s


def implied_mean_margin(home_line: float, p_home_cover: float = 0.5, sd: float = 12.5) -> float:
    """Expected home margin implied by a spread line and its no-vig cover probability.

    If the no-vig price at line L is exactly 50/50, the mean margin is -L.
    If the home side is priced above 50%, the market expects a bit more than -L.
    """
    p = min(max(p_home_cover, 1e-6), 1 - 1e-6)
    return -home_line + sd * norm.ppf(p)


def cover_prob(mean_margin: float, home_line: float, sd: float = 12.5, side: str = "home") -> float:
    """P(side covers) for a normal margin model. Integer lines: push mass is removed and
    the remaining probability is renormalised (a push returns the stake)."""
    z_hi = (mean_margin + home_line) / sd
    if float(home_line).is_integer():
        p_push = norm.cdf((mean_margin + home_line + 0.5) / sd) - norm.cdf((mean_margin + home_line - 0.5) / sd)
        p_home = 1 - norm.cdf((-home_line + 0.5 - mean_margin) / sd)
        p_home = p_home / max(1 - p_push, 1e-9)
    else:
        p_home = float(norm.cdf(z_hi))
    return p_home if side == "home" else 1 - p_home


def break_even(price: float, fee_bps: float = 0.0) -> float:
    """Break-even win probability for a binary share bought at `price` (0..1) paying 1.

    A taker fee in basis points of notional is added to the cost.
    """
    if not 0 < price < 1:
        raise ValueError(f"price must be in (0,1): {price}")
    return min(price * (1 + fee_bps / 10_000.0), 0.9999)


def expected_value(p: float, p_be: float) -> float:
    """Edge in probability points: EV = p - p_BE (the diagram's definition).

    Return on cost is (p - p_BE) / p_BE.
    """
    return p - p_be


def roi_on_cost(p: float, p_be: float) -> float:
    return (p - p_be) / p_be


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))
