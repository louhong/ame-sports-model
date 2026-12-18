"""V1 (External Consensus baseline) and V2 (Market-Anchored Challenger, "AME").

Both models output a mean home margin and a standard error. The cover probability for any
line is then computed with the normal margin model in pricing.cover_prob.

V2 = market anchor + small, regularised adjustments:
    mu_v2 = mu_mkt + b1*(mu_rating - mu_mkt) + b2*rest_diff + b3*b2b_diff
                   + b4*news_net_impact + b5*line_move
Before `min_games_to_fit` settled games exist, b = priors from settings (shrunk toward 0,
i.e. toward the market). After that, b is fit by ridge regression on past residuals
(M - mu_mkt), event-grouped and forward-only, and shrunk toward the same priors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = ["rating_gap", "rest_diff", "b2b_diff", "news_net", "line_move"]


@dataclass
class Prediction:
    model_version: str
    mean_margin: float
    se: float
    mean_margin_market: float
    features: dict[str, float] = field(default_factory=dict)


def v1_predict(mu_mkt: float, consensus_se: float = 0.6) -> Prediction:
    return Prediction("v1-consensus", mu_mkt, consensus_se, mu_mkt)


@dataclass
class V2Model:
    coef: np.ndarray
    cov: np.ndarray
    resid_sd: float
    n_games: int
    version: str = "v2-ame-1.0"

    @classmethod
    def from_priors(cls, cfg) -> "V2Model":
        g = lambda k, d: float(cfg.get(f"model.{k}", d))  # noqa: E731
        coef = np.array([g("v2_rating_weight", 0.15), g("v2_rest_pts_per_day", 0.6), g("v2_b2b_pts", 1.5),
                         g("v2_news_weight", 0.5), 0.0])
        # Prior uncertainty: wide enough that the CI filter blocks big bets on priors alone.
        cov = np.diag([0.08, 0.3, 0.8, 0.25, 0.25]) ** 2
        return cls(coef, cov, g("margin_sd", 12.5), 0)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, prior: "V2Model", alpha: float = 25.0) -> "V2Model":
        """Ridge toward the prior coefficients. X: n x 5 features, y: n residuals (M - mu_mkt)."""
        n, k = X.shape
        A = X.T @ X + alpha * np.eye(k)
        coef = np.linalg.solve(A, X.T @ y + alpha * prior.coef)
        resid = y - X @ coef
        s2 = float(resid @ resid / max(n - k, 1))
        cov = s2 * np.linalg.inv(A)
        return cls(coef, cov, float(np.sqrt(s2)), n, version=f"v2-ame-fit{n}")

    def predict(self, mu_mkt: float, feats: dict[str, float]) -> Prediction:
        x = np.array([feats.get(f, 0.0) for f in FEATURES])
        adj = float(x @ self.coef)
        se = float(np.sqrt(max(x @ self.cov @ x, 0.0)) + 0.6)  # + market-anchor noise
        return Prediction(self.version, mu_mkt + adj, se, mu_mkt, dict(feats))


def ame_version(n_games: int, step: int = 25, major: int = 100) -> str:
    """AME (V2) version from graded games: +0.1 every `step` games, next whole version every
    `major` games. 0-24 -> 1.0 (priors), 25 -> 1.1, 50 -> 1.2, 75 -> 1.3, 100 -> 2.0, 125 -> 2.1."""
    n = max(0, int(n_games))
    return f"v2-ame-{1 + n // major}.{(n % major) // step}"


def build_features(mu_mkt: float, mu_rating: float | None, rest: dict[str, float],
                   news_net: float, line_move: float) -> dict[str, float]:
    return {
        "rating_gap": 0.0 if mu_rating is None else float(np.clip(mu_rating - mu_mkt, -10, 10)),
        "rest_diff": rest.get("rest_diff", 0.0),
        "b2b_diff": rest.get("b2b_diff", 0.0),
        "news_net": float(np.clip(news_net, -10, 10)),
        "line_move": float(np.clip(-line_move, -5, 5)),  # + = market moved toward home
    }
