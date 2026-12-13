"""Team strength: time-decayed least-squares margin ratings (ridge), from final scores only.

Margin_ij = HCA + r_home - r_away + noise.  Ratings sum to zero. Free to compute from
ESPN results, so it needs no paid data and no odds history.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np


def fit_ratings(results: list[dict], as_of: datetime | None = None, half_life_days: float = 45.0,
                ridge: float = 2.0, hca_prior: float = 2.0) -> tuple[dict[str, float], float]:
    """results: dicts with home_team, away_team, home_score, away_score, start_time.
    Only games that started before `as_of` are used (forward-only)."""
    as_of = as_of or datetime.now(timezone.utc)
    rows = [r for r in results if r.get("home_score") is not None and r.get("start_time") is not None
            and _dt(r["start_time"]) < as_of]
    teams = sorted({r["home_team"] for r in rows} | {r["away_team"] for r in rows})
    if len(rows) < 10 or not teams:
        return {t: 0.0 for t in teams}, hca_prior
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(rows), len(teams) + 1  # last column = home court
    X = np.zeros((n, k))
    y = np.zeros(n)
    w = np.zeros(n)
    for j, r in enumerate(rows):
        X[j, idx[r["home_team"]]] = 1
        X[j, idx[r["away_team"]]] = -1
        X[j, -1] = 0 if r.get("neutral_site") else 1
        y[j] = r["home_score"] - r["away_score"]
        age = (as_of - _dt(r["start_time"])).total_seconds() / 86400
        w[j] = 0.5 ** (age / half_life_days)
    W = np.diag(w)
    P = np.eye(k) * ridge
    P[-1, -1] = ridge * 5  # keep HCA near prior
    prior = np.zeros(k)
    prior[-1] = hca_prior
    beta = np.linalg.solve(X.T @ W @ X + P, X.T @ W @ y + P @ prior)
    ratings = beta[:-1] - beta[:-1].mean()
    return {t: float(ratings[idx[t]]) for t in teams}, float(beta[-1])


def predict_margin(ratings: dict[str, float], hca: float, home: str, away: str, neutral: bool = False) -> float:
    return ratings.get(home, 0.0) - ratings.get(away, 0.0) + (0.0 if neutral else hca)


def _dt(v) -> datetime:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
