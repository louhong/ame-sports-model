"""Pricing math: no-vig, spread cover probability, break-even, expected value.

Sign convention (used everywhere in AME):
  margin  M = home_points - away_points
  home_line L (e.g. -5.5 means home is favored by 5.5)
  home covers  <=>  M + L > 0
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# Rough prior for NFL key numbers: how much more (or less) often a final margin of |m| points
# happens than a smooth curve predicts. Learned again from real results by `learn`.
NFL_KEY_PRIOR: dict[int, float] = {
    0: 0.15, 1: 0.85, 2: 0.75, 3: 2.3, 4: 1.15, 5: 0.8, 6: 1.25, 7: 1.75, 8: 1.05, 9: 0.7,
    10: 1.3, 11: 0.85, 12: 0.75, 13: 0.95, 14: 1.35, 15: 0.85, 16: 0.95, 17: 1.25, 18: 0.9,
    19: 0.7, 20: 0.95, 21: 1.2, 24: 1.1, 28: 1.1,
}


class KeyNumberMargin:
    """Discrete margin model for sports with key numbers (NFL).

    p(M = m | mu) is proportional to Normal(m; mu, sd) * w(|m|). The weights w put extra
    mass on common final margins (3, 7, 10, 14) and less on rare ones (0, 2, 5, 9).
    Pass an instance wherever a pricing function takes `sd`.
    """

    KS = np.arange(-80, 81)

    def __init__(self, sd: float, weights: dict[int, float] | None = None):
        self.sd = float(sd)
        self.weights = {int(k): float(v) for k, v in (weights or NFL_KEY_PRIOR).items()}
        self._w = np.array([self.weights.get(abs(int(k)), 1.0) for k in self.KS])

    def pmf(self, mu: float) -> np.ndarray:
        d = norm.pdf(self.KS, mu, self.sd) * self._w
        return d / d.sum()

    def p_home_cover(self, mu: float, home_line: float) -> float:
        p = self.pmf(mu)
        x = self.KS + home_line
        win, push = float(p[x > 1e-9].sum()), float(p[np.abs(x) <= 1e-9].sum())
        return win / max(1 - push, 1e-9)

    def implied_mean(self, home_line: float, p_home_cover: float) -> float:
        p = min(max(p_home_cover, 1e-4), 1 - 1e-4)
        f = lambda mu: self.p_home_cover(mu, home_line) - p  # noqa: E731
        lo, hi = -home_line - 40, -home_line + 40
        if f(lo) > 0 or f(hi) < 0:
            return -home_line + self.sd * norm.ppf(p)
        return float(brentq(f, lo, hi, xtol=1e-4))

    def __float__(self) -> float:
        return self.sd


def fit_key_weights(margins: list[int], prior: dict[int, float] | None = None, prior_strength: float = 300,
                    bandwidth: float = 3.0, max_k: int = 40, tail_k: int = 24) -> dict[int, float]:
    """Learn w(|m|) from final margins: observed frequency of |m| divided by a smoothed
    frequency, shrunk toward the prior with `prior_strength` games of weight."""
    prior = prior or NFL_KEY_PRIOR
    ks = np.arange(-80, 81)
    counts = np.zeros(len(ks))
    for m in margins:
        if -80 <= int(m) <= 80:
            counts[int(m) + 80] += 1
    counts = (counts + counts[::-1]) / 2  # pool +m and -m
    n = counts.sum()
    if n == 0:
        return dict(prior)
    emp = counts / n
    kern = norm.pdf(np.arange(-12, 13), 0, bandwidth)
    smooth = np.convolve(emp, kern / kern.sum(), mode="same") + 1e-9
    out = {}
    for k in range(0, max_k + 1):
        i = k + 80
        if k > tail_k:  # few games this far out: the ratio is noise, keep the prior
            out[k] = float(prior.get(k, 1.0))
            continue
        w = (counts[i] + prior_strength * smooth[i] * prior.get(k, 1.0)) / ((n + prior_strength) * smooth[i])
        out[k] = float(min(max(w, 0.05), 4.0))
    return out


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


def implied_mean_margin(home_line: float, p_home_cover: float = 0.5, sd: "float | KeyNumberMargin" = 12.5) -> float:
    """Expected home margin implied by a spread line and its no-vig cover probability.

    If the no-vig price at line L is exactly 50/50, the mean margin is -L.
    If the home side is priced above 50%, the market expects a bit more than -L.
    """
    if isinstance(sd, KeyNumberMargin):
        return sd.implied_mean(home_line, p_home_cover)
    p = min(max(p_home_cover, 1e-6), 1 - 1e-6)
    return -home_line + sd * norm.ppf(p)


def cover_prob(mean_margin: float, home_line: float, sd: "float | KeyNumberMargin" = 12.5, side: str = "home") -> float:
    """P(side covers) for a normal margin model, or for a KeyNumberMargin passed as `sd`.
    Integer lines: push mass is removed and the remaining probability is renormalised
    (a push returns the stake)."""
    if isinstance(sd, KeyNumberMargin):
        p_home = sd.p_home_cover(mean_margin, home_line)
        return p_home if side == "home" else 1 - p_home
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
