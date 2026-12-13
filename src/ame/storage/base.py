"""Storage interface. DuckDB for local runs, BigQuery for production."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Any, Iterable

from .schema import TABLES


def _clean(table: str, row: dict[str, Any]) -> dict[str, Any]:
    cols = TABLES[table]
    out: dict[str, Any] = {}
    for c, t in cols.items():
        v = row.get(c)
        if t == "JSON" and v is not None and not isinstance(v, str):
            v = json.dumps(v, default=str, sort_keys=True)
        if isinstance(v, (datetime, date)) and t in ("TIMESTAMP", "DATE"):
            v = v.isoformat()
        out[c] = v
    unknown = set(row) - set(cols)
    if unknown:
        raise KeyError(f"unknown columns for {table}: {sorted(unknown)}")
    return out


class Storage(ABC):
    @abstractmethod
    def init(self) -> None: ...

    @abstractmethod
    def _insert(self, table: str, rows: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def table(self, name: str) -> str:
        """Fully qualified table name for use in SQL."""

    def append(self, table: str, rows: Iterable[dict[str, Any]]) -> int:
        clean = [_clean(table, r) for r in rows]
        if clean:
            self._insert(table, clean)
        return len(clean)


def get_storage(settings=None) -> Storage:
    from ..config import get_settings

    s = settings or get_settings()
    if s.storage == "bigquery":
        from .bigquery_store import BigQueryStorage

        if not s.gcp_project:
            raise RuntimeError("AME_GCP_PROJECT is required for BigQuery storage")
        return BigQueryStorage(s.gcp_project, s.bq_dataset)
    from .duckdb_store import DuckDBStorage

    return DuckDBStorage(s.duckdb_path)
