from __future__ import annotations

from typing import Any

from .base import Storage
from .schema import _BQ, ADDED_COLUMNS, TABLES, bigquery_ddl


class BigQueryStorage(Storage):
    def __init__(self, project: str, dataset: str):
        from google.cloud import bigquery

        self.bq = bigquery
        self.client = bigquery.Client(project=project)
        self.project = project
        self.dataset = dataset

    def init(self) -> None:
        self.client.create_dataset(f"{self.project}.{self.dataset}", exists_ok=True)
        for t in TABLES:
            self.client.query(bigquery_ddl(f"{self.project}.{self.dataset}", t)).result()
        for t, c in ADDED_COLUMNS:
            self.client.query(f"ALTER TABLE `{self.project}.{self.dataset}.{t}` "
                              f"ADD COLUMN IF NOT EXISTS {c} {_BQ[TABLES[t][c]]}").result()

    def table(self, name: str) -> str:
        return f"`{self.project}.{self.dataset}.{name}`"

    def _insert(self, table: str, rows: list[dict[str, Any]]) -> None:
        # Load jobs (not streaming inserts): free, and rows are queryable at once.
        job_config = self.bq.LoadJobConfig(write_disposition="WRITE_APPEND")
        job = self.client.load_table_from_json(
            rows, f"{self.project}.{self.dataset}.{table}", job_config=job_config
        )
        job.result()

    def query(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        qp = []
        for k, v in (params or {}).items():
            typ = "FLOAT64" if isinstance(v, float) else "INT64" if isinstance(v, int) else "STRING"
            qp.append(self.bq.ScalarQueryParameter(k, typ, v))
        cfg = self.bq.QueryJobConfig(query_parameters=qp)
        # DuckDB uses $name; BigQuery uses @name. Write SQL with $name and convert here.
        sql = sql.replace("$", "@")
        return [dict(r.items()) for r in self.client.query(sql, job_config=cfg).result()]
