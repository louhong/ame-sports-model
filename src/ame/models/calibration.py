"""Calibration and scoring: Brier, log loss, reliability bins, isotonic re-mapping."""
from __future__ import annotations

import math

import numpy as np


def brier(p: list[float], y: list[int]) -> float:
    a, b = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((a - b) ** 2)) if len(a) else float("nan")


def log_loss(p: list[float], y: list[int]) -> float:
    if not p:
        return float("nan")
    a = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    b = np.asarray(y, float)
    return float(-np.mean(b * np.log(a) + (1 - b) * np.log(1 - a)))


def reliability(p: list[float], y: list[int], bins: int = 10) -> list[dict]:
    a, b = np.asarray(p, float), np.asarray(y, float)
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a >= lo) & (a < hi if hi < 1 else a <= hi)
        if m.any():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "pred": float(a[m].mean()),
                        "obs": float(b[m].mean())})
    return out


def isotonic_fit(p: list[float], y: list[int]) -> list[tuple[float, float]]:
    """Pool-adjacent-violators. Returns (x, y) knots for interpolation."""
    pairs = sorted(zip(p, y))
    blocks = [[x, float(t), 1] for x, t in pairs]  # [x_mean, y_sum, n]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] / blocks[i][2] > blocks[i + 1][1] / blocks[i + 1][2]:
            a, b = blocks[i], blocks.pop(i + 1)
            n = a[2] + b[2]
            blocks[i] = [(a[0] * a[2] + b[0] * b[2]) / n, a[1] + b[1], n]
            i = max(i - 1, 0)
        else:
            i += 1
    return [(b[0], b[1] / b[2]) for b in blocks]


def isotonic_apply(knots: list[tuple[float, float]], p: float) -> float:
    if not knots:
        return p
    xs, ys = zip(*knots)
    return float(np.interp(p, xs, ys))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    r = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)
