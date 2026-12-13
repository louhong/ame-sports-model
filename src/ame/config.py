"""Settings loader. YAML for model settings, environment for secrets."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


SPORTS = ("nba", "nfl")


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def for_sport(raw: dict[str, Any], sport: str) -> dict[str, Any]:
    """Shared settings with the `sports.<sport>` block merged on top."""
    if sport not in SPORTS:
        raise ValueError(f"unknown sport {sport!r}; expected one of {SPORTS}")
    base = {k: v for k, v in raw.items() if k != "sports"}
    out = _merge(base, (raw.get("sports") or {}).get(sport) or {})
    out["sport"] = sport
    return out


@dataclass
class Settings:
    raw: dict[str, Any]
    storage: str = "duckdb"
    duckdb_path: str = "data/ame.duckdb"
    gcp_project: str | None = None
    bq_dataset: str = "ame"
    odds_api_key: str | None = None
    sheet_id: str | None = None
    polymarket_fee_bps: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    @property
    def sport(self) -> str:
        return str(self.raw.get("sport", "nba"))


@lru_cache(maxsize=4)
def get_settings(path: str | None = None, sport: str | None = None) -> Settings:
    _load_dotenv(ROOT / ".env")
    candidates = [path, os.environ.get("AME_CONFIG"), ROOT / "config" / "settings.yaml",
                  Path.cwd() / "config" / "settings.yaml", Path("/app/config/settings.yaml")]
    cfg_path = next((Path(c) for c in candidates if c and Path(c).exists()), None)
    if cfg_path is None:
        raise FileNotFoundError("config/settings.yaml not found; set AME_CONFIG")
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    sport = sport or os.environ.get("AME_SPORT") or raw.get("sport", "nba")
    return Settings(
        raw=for_sport(raw, sport),
        storage=os.environ.get("AME_STORAGE", "duckdb"),
        duckdb_path=os.environ.get("AME_DUCKDB_PATH", str(ROOT / "data" / "ame.duckdb")),
        gcp_project=os.environ.get("AME_GCP_PROJECT") or None,
        bq_dataset=os.environ.get("AME_BQ_DATASET", "ame"),
        odds_api_key=os.environ.get("ODDS_API_KEY") or None,
        sheet_id=os.environ.get("AME_SHEET_ID") or None,
        polymarket_fee_bps=float(os.environ.get("POLYMARKET_TAKER_FEE_BPS", "0") or 0),
    )
