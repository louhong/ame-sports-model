from __future__ import annotations

import os
from typing import Any

import duckdb

from .base import Storage
from .schema import _DUCK, ADDED_COLUMNS, TABLES, duckdb_ddl


class DuckDBStorage(Storage):
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.con = duckdb.connect(path)
        self.init()

    def init(self) -> None:
        for t in TABLES:
            self.con.execute(duckdb_ddl(t))
        for t, c in ADDED_COLUMNS:
            self.con.execute(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS {c} {_DUCK[TABLES[t][c]]}")

    def table(self, name: str) -> str:
        return name

    def _insert(self, table: str, rows: list[dict[str, Any]]) -> None:
        cols = list(TABLES[table])
        ph = ", ".join(["?"] * len(cols))
        self.con.executemany(
            f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({ph})",
            [[r[c] for c in cols] for r in rows],
        )

    def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        cur = self.con.execute(sql, params or {})
        names = [d[0] for d in cur.description] if cur.description else []
        return [dict(zip(names, r)) for r in cur.fetchall()]
