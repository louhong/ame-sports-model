"""Weather effect on NFL scoring, and from that on the spread of final margins.

Bad weather (wind, rain, snow, cold) lowers total points. With fewer points the final margin
is closer to the expected margin, so the margin model gets a smaller standard deviation:

    sd_game = sd * sqrt(expected_total(weather) / expected_total(calm))

(If scoring is a sum of many small events, the spread of the margin grows with the square
root of the number of points.) The total-points model is a linear fit on past outdoor games,
shrunk toward a prior, refit each night. The scale never goes below MIN_SCALE.

The narrowing is used only while past games confirm it: final margins in bad-weather games
(expected total at least BAD_DROP points lower) must have a smaller spread than in calm games,
after shrinking that ratio toward 1 by its sample size. Otherwise sd_scale is 1.
"""
from __future__ import annotations

import math

import numpy as np

TERMS = ["wind_over10", "precip_mm", "snow_cm", "cold_under32"]
# Prior points of total per unit: per mph of wind above 10 mph, per mm/h of rain,
# per cm/h of snow, per degree F below 32. Mild on purpose: the data decides.
PRIOR = {"wind_over10": -0.30, "precip_mm": -1.5, "snow_cm": -1.0, "cold_under32": -0.10}
PRIOR_BASE = 44.0
MIN_SCALE = 0.80
BAD_DROP = 3.0
RATIO_PRIOR_GAMES = 200


def fit_weather_totals(rows: list[dict], prior: dict[str, float] | None = None, strength: float = 200.0) -> dict:
    """rows: outdoor games with weather terms and `total` (home + away points).
    Ridge toward the prior; `strength` is the prior's weight in games."""
    prior = prior or PRIOR
    b0 = np.array([prior[t] for t in TERMS])
    if len(rows) < 30:
        return {"base": PRIOR_BASE, "coef": dict(prior), "n": len(rows), "note": "prior (too few games)"}
    X = np.array([[float(r.get(t, 0.0)) for t in TERMS] for r in rows])
    y = np.array([float(r["total"]) for r in rows])
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    lam = np.diag(strength * np.maximum(Xc.var(0), 1e-6))
    b = np.linalg.solve(Xc.T @ Xc + lam, Xc.T @ yc + lam @ b0)
    b = np.minimum(b, 0.0)  # weather never raises scoring in this model
    base = float(ym - xm @ b)
    resid = y - base - X @ b
    return {"base": base, "coef": {t: float(v) for t, v in zip(TERMS, b)}, "n": len(rows),
            "resid_sd": float(resid.std()), "note": "fit"}


def expected_total(params: dict, terms: dict[str, float]) -> float:
    coef = params.get("coef") or PRIOR
    return float(params.get("base", PRIOR_BASE)) + sum(float(coef.get(t, 0.0)) * float(terms.get(t, 0.0)) for t in TERMS)


def sd_scale(params: dict | None, terms: dict[str, float]) -> float:
    params = params or {"base": PRIOR_BASE, "coef": PRIOR}
    if params.get("apply_sd") is False:  # past games did not show tighter margins in bad weather
        return 1.0
    base = float(params.get("base", PRIOR_BASE))
    if base <= 0:
        return 1.0
    ratio = expected_total(params, terms) / base
    return float(min(1.0, max(MIN_SCALE, math.sqrt(max(ratio, 0.0)))))
