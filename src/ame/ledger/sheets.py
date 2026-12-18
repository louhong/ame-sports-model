"""Google Sheets ledger (outside Google Cloud, human-readable). Uses a service account.
Share the sheet with the service account's email as Editor."""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

TABS: dict[str, list[str]] = {
    "Forecast History": ["created_at", "forecast_id", "game_id", "matchup", "model_version", "side", "home_line",
                         "price", "p_cover", "p_break_even", "edge", "edge_lo", "aggressiveness", "gauge",
                         "qualified_policies", "filter_fails", "content_hash", "sport", "start_time"],
    "Daily Audit": ["date", "policy", "picks", "graded", "wins", "hit_rate", "units", "roi", "clv_mean",
                    "clv_beat_rate", "max_drawdown", "notes", "sport"],
    "Model Change Log": ["created_at", "run_id", "model_version", "n_games", "promoted", "metrics", "notes", "sport"],
    "Source Performance": ["date", "source", "snapshots", "fresh_pct", "games_covered", "notes"],
    "News Signals": ["collected_at", "game_id", "team", "player", "status", "impact_pts", "confidence",
                     "priced_in", "rationale"],
}


class SheetsLedger:
    def __init__(self, sheet_id: str):
        import google.auth
        import gspread

        # Cloud Run: the job's service account (default credentials).
        # Local: GOOGLE_APPLICATION_CREDENTIALS pointing at a service-account JSON.
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/spreadsheets"])
        self.gc = gspread.authorize(creds)
        self.sh = self.gc.open_by_key(sheet_id)

    def ensure_tabs(self) -> None:
        have = {ws.title for ws in self.sh.worksheets()}
        for name, header in TABS.items():
            if name not in have:
                ws = self.sh.add_worksheet(name, rows=1000, cols=len(header))
                ws.append_row(header)

    def append(self, tab: str, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        header = TABS[tab]
        ws = self.sh.worksheet(tab)
        ws.append_rows([[_cell(r.get(c)) for c in header] for r in rows], value_input_option="RAW")
        return len(rows)


    def replace_sport_rows(self, tab: str, sport: str, rows: list[dict[str, Any]],
                           day: str | None = None) -> int:
        """Rewrite one sport's rows in a tab (other sports' rows are kept). Blank sport = nba.
        With day, only that sport's rows for that date are replaced."""
        header = TABS[tab]
        ws = self.sh.worksheet(tab)
        values = ws.get_all_values()
        si = header.index("sport")

        def mine(v: list[str]) -> bool:
            if ((v[si] if len(v) > si else "") or "nba") != sport:
                return False
            return day is None or (v[0] if v else "") == day

        keep = [v for v in values[1:] if not mine(v)]
        new = [[_cell(r.get(c)) for c in header] for r in rows]
        body = values[:1] + keep + new
        ws.clear()
        ws.update(values=body, range_name="A1", value_input_option="RAW")
        return len(new)


def _cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, (list, tuple)):
        return ",".join(map(str, v))
    return v if isinstance(v, (int, str)) else str(v)
