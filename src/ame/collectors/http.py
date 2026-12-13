from __future__ import annotations

import time
from typing import Any

import httpx

UA = "ame-research/0.1 (paper-only sports model)"


def get_json(url: str, params: dict[str, Any] | None = None, retries: int = 3, timeout: float = 20.0) -> Any:
    last: Exception | None = None
    for i in range(retries):
        try:
            r = httpx.get(url, params=params, timeout=timeout, headers={"User-Agent": UA})
            if r.status_code == 429 or r.status_code >= 500:
                raise httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:  # ValueError: bad JSON
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"GET {url} failed after {retries} tries: {last}")
