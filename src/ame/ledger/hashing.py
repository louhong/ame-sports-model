"""Tamper-evident ledger: each forecast row carries a hash of its content plus the
previous row's hash, so a pick cannot be edited after the fact without breaking the chain."""
from __future__ import annotations

import hashlib
import json

CORE = ("forecast_id", "game_id", "model_version", "side", "home_line", "p_cover", "price", "edge", "created_at")


def content_hash(row: dict, prev_hash: str = "") -> str:
    payload = json.dumps({k: row.get(k) for k in CORE}, default=str, sort_keys=True)
    return hashlib.sha256((prev_hash + payload).encode()).hexdigest()


def verify_chain(rows: list[dict]) -> int | None:
    """Return the index of the first broken row, or None if the chain is intact."""
    prev = ""
    for i, r in enumerate(rows):
        if content_hash(r, prev) != r.get("content_hash"):
            return i
        prev = r["content_hash"]
    return None
