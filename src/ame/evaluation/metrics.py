"""Evaluation & learning metrics: ROI, drawdown, CLV, promotion gate."""
from __future__ import annotations

import numpy as np


def max_drawdown(pnl: list[float]) -> float:
    if not pnl:
        return 0.0
    eq = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float(np.max(peak - eq))


def final_picks_sql(forecasts: str, settlements: str, where: str) -> str:
    """Priced, qualified rows from the LAST run that priced each game (per model family),
    joined to their settlement. A game whose last run has no qualified line has no pick."""
    return f"""
      WITH lr AS (SELECT game_id, SUBSTR(model_version, 1, 2) AS fam, MAX(created_at) AS t
                  FROM {forecasts} WHERE {where} GROUP BY game_id, SUBSTR(model_version, 1, 2))
      SELECT f.*, s.result, s.pnl_per_unit, s.clv_prob FROM {forecasts} f
      JOIN lr ON lr.game_id = f.game_id AND lr.fam = SUBSTR(f.model_version, 1, 2) AND lr.t = f.created_at
      LEFT JOIN {settlements} s ON s.forecast_id = f.forecast_id
      WHERE f.price IS NOT NULL AND f.qualified_policies <> ''"""


def final_picks(rows: list[dict], policy: str, model: str) -> list[dict]:
    """One pick per game: among last-run rows (from final_picks_sql) that pass `policy`,
    the line with the largest edge. This is the pick shown on the dashboard before tip-off."""
    best: dict[str, dict] = {}
    for r in rows:
        if not str(r["model_version"]).startswith(model):
            continue
        if policy not in [p.strip() for p in str(r.get("qualified_policies") or "").split(",")]:
            continue
        g = r["game_id"]
        if g not in best or (r.get("edge") or 0) > (best[g].get("edge") or 0):
            best[g] = r
    return list(best.values())


def summarize(rows: list[dict]) -> dict:
    """rows: settled picks with pnl_per_unit, result, clv_prob."""
    graded = [r for r in rows if r.get("result") in ("win", "loss")]
    n = len(graded)
    pnl = [float(r["pnl_per_unit"]) for r in rows if r.get("pnl_per_unit") is not None]
    clv = [float(r["clv_prob"]) for r in rows if r.get("clv_prob") is not None]
    wins = sum(1 for r in graded if r["result"] == "win")
    return {
        "n": len(rows), "graded": n, "wins": wins,
        "hit_rate": wins / n if n else None,
        "roi": float(np.sum(pnl) / len(pnl)) if pnl else None,
        "units": float(np.sum(pnl)) if pnl else 0.0,
        "max_drawdown": max_drawdown(pnl),
        "clv_mean": float(np.mean(clv)) if clv else None,
        "clv_beat_rate": float(np.mean([c > 0 for c in clv])) if clv else None,
    }


def bootstrap_diff_ci(a: list[float], b: list[float], iters: int = 4000, seed: int = 7,
                      level: float = 0.95) -> tuple[float, float, float]:
    """CI for mean(a) - mean(b) by independent bootstrap. Returns (diff, lo, hi)."""
    if not a or not b:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    A, B = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(A, len(A)).mean() - rng.choice(B, len(B)).mean() for _ in range(iters)]
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(A.mean() - B.mean()), float(lo), float(hi)


def promotion_gate(challenger: list[dict], champion: list[dict], cfg) -> dict:
    """Diagram rule: no promotion without >= 5 pp out-of-sample improvement,
    >= 100 distinct settled games, and a CI excluding zero. Metric = CLV (prob points),
    because CLV converges much faster than ROI."""
    g = lambda k, d: cfg.get(f"promotion_gate.{k}", d)  # noqa: E731
    games = {r["game_id"] for r in challenger if r.get("result") in ("win", "loss", "push")}
    a = [100 * float(r["clv_prob"]) for r in challenger if r.get("clv_prob") is not None]
    b = [100 * float(r["clv_prob"]) for r in champion if r.get("clv_prob") is not None]
    diff, lo, hi = bootstrap_diff_ci(a, b)
    ok_n = len(games) >= g("min_settled_games", 100)
    ok_imp = (diff == diff) and diff >= g("min_oos_improvement_pp", 5.0)
    ok_ci = (lo == lo) and (lo > 0 or not g("require_ci_excludes_zero", True))
    return {"settled_games": len(games), "diff_pp": diff, "ci": [lo, hi],
            "pass_n": ok_n, "pass_improvement": bool(ok_imp), "pass_ci": bool(ok_ci),
            "promote": bool(ok_n and ok_imp and ok_ci)}
