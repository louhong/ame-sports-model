"""Table schemas. Same column names in DuckDB (local) and BigQuery (prod).

All tables are append-only. Every row has `collected_at` (UTC) so the system is
forward-only and replayable: a model can be re-run "as of" any past time.
"""
from __future__ import annotations

# column name -> logical type (STRING, FLOAT, INT, BOOL, TIMESTAMP, DATE, JSON)
TABLES: dict[str, dict[str, str]] = {
    "games": {
        "game_id": "STRING", "sport": "STRING", "season": "INT", "game_date": "DATE",
        "start_time": "TIMESTAMP", "home_team": "STRING", "away_team": "STRING",
        "status": "STRING", "home_score": "INT", "away_score": "INT",
        "neutral_site": "BOOL", "collected_at": "TIMESTAMP",
    },
    "market_snapshots": {
        "snapshot_id": "STRING", "game_id": "STRING", "source": "STRING", "book": "STRING",
        "market": "STRING", "home_line": "FLOAT", "home_price": "FLOAT", "away_price": "FLOAT",
        "home_prob_novig": "FLOAT", "home_ask": "FLOAT", "away_ask": "FLOAT",
        "home_ask_depth_usd": "FLOAT", "away_ask_depth_usd": "FLOAT",
        "market_ref": "STRING", "source_updated_at": "TIMESTAMP", "collected_at": "TIMESTAMP",
    },
    "injuries": {
        "game_id": "STRING", "team": "STRING", "player": "STRING", "status": "STRING",
        "detail": "STRING", "source": "STRING", "source_updated_at": "TIMESTAMP",
        "collected_at": "TIMESTAMP", "sport": "STRING",
    },
    "news_items": {
        "news_id": "STRING", "headline": "STRING", "description": "STRING", "url": "STRING",
        "published_at": "TIMESTAMP", "teams": "STRING", "source": "STRING", "collected_at": "TIMESTAMP",
        "sport": "STRING",
    },
    "news_signals": {
        "signal_id": "STRING", "game_id": "STRING", "team": "STRING", "player": "STRING",
        "status": "STRING", "impact_pts": "FLOAT", "confidence": "FLOAT", "priced_in": "BOOL",
        "rationale": "STRING", "source_ids": "STRING", "model": "STRING", "collected_at": "TIMESTAMP",
    },
    "forecasts": {
        "forecast_id": "STRING", "run_id": "STRING", "game_id": "STRING", "model_version": "STRING",
        "market": "STRING", "side": "STRING", "home_line": "FLOAT", "mean_margin": "FLOAT",
        "mean_margin_market": "FLOAT", "p_cover": "FLOAT", "p_cover_lo": "FLOAT", "p_cover_hi": "FLOAT",
        "price": "FLOAT", "p_break_even": "FLOAT", "edge": "FLOAT", "edge_lo": "FLOAT",
        "aggressiveness": "FLOAT", "qualified_policies": "STRING", "filter_fails": "STRING",
        "features": "JSON", "content_hash": "STRING", "created_at": "TIMESTAMP",
    },
    "settlements": {
        "forecast_id": "STRING", "game_id": "STRING", "result": "STRING", "pnl_per_unit": "FLOAT",
        "closing_home_line": "FLOAT", "closing_p_cover": "FLOAT", "clv_pts": "FLOAT",
        "clv_prob": "FLOAT", "settled_at": "TIMESTAMP",
    },
    "weather": {
        "game_id": "STRING", "kickoff": "TIMESTAMP", "lat": "FLOAT", "lon": "FLOAT", "roof": "STRING",
        "indoor": "BOOL", "temp_f": "FLOAT", "wind_mph": "FLOAT", "precip_mm": "FLOAT", "snow_cm": "FLOAT",
        "source": "STRING", "collected_at": "TIMESTAMP",
    },
    "learning_runs": {
        "run_id": "STRING", "model_version": "STRING", "n_games": "INT", "params": "JSON",
        "metrics": "JSON", "promoted": "BOOL", "notes": "STRING", "created_at": "TIMESTAMP",
        "sport": "STRING",
    },
}

# Columns added after v0.1. `init` adds them to existing tables. Old rows have NULL = "nba".
ADDED_COLUMNS: list[tuple[str, str]] = [("injuries", "sport"), ("news_items", "sport"), ("learning_runs", "sport")]

_DUCK = {"STRING": "VARCHAR", "FLOAT": "DOUBLE", "INT": "BIGINT", "BOOL": "BOOLEAN",
         "TIMESTAMP": "TIMESTAMPTZ", "DATE": "DATE", "JSON": "VARCHAR"}
_BQ = {"STRING": "STRING", "FLOAT": "FLOAT64", "INT": "INT64", "BOOL": "BOOL",
       "TIMESTAMP": "TIMESTAMP", "DATE": "DATE", "JSON": "STRING"}  # JSON stored as text


def duckdb_ddl(table: str) -> str:
    cols = ", ".join(f"{c} {_DUCK[t]}" for c, t in TABLES[table].items())
    return f"CREATE TABLE IF NOT EXISTS {table} ({cols})"


def bigquery_ddl(dataset: str, table: str) -> str:
    cols = ",\n  ".join(f"{c} {_BQ[t]}" for c, t in TABLES[table].items())
    part = ""
    if "collected_at" in TABLES[table]:
        part = "\nPARTITION BY DATE(collected_at)"
    elif "created_at" in TABLES[table]:
        part = "\nPARTITION BY DATE(created_at)"
    return f"CREATE TABLE IF NOT EXISTS `{dataset}.{table}` (\n  {cols}\n){part};"
