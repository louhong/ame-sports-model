"""NFL game weather from Open-Meteo (free, no key).

Forecasts come from the forecast API (up to 16 days ahead). History for the backfilled
seasons comes from the archive API. A game is "indoor" when the home stadium has a dome or
a retractable roof (those roofs are closed in bad weather), so it gets no weather effect.
Neutral-site games (London, Germany, ...) are skipped: the venue is not the home stadium.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .http import get_json

log = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = "temperature_2m,precipitation,snowfall,wind_speed_10m"
GAME_HOURS = 3  # average over kickoff hour + the next 2 hours

# Home stadium: (lat, lon, roof). roof: "open", "dome" or "retractable".
STADIUMS: dict[str, tuple[float, float, str]] = {
    "ARI": (33.5276, -112.2626, "retractable"), "ATL": (33.7554, -84.4008, "retractable"),
    "BAL": (39.2780, -76.6227, "open"), "BUF": (42.7738, -78.7870, "open"),
    "CAR": (35.2258, -80.8528, "open"), "CHI": (41.8623, -87.6167, "open"),
    "CIN": (39.0955, -84.5161, "open"), "CLE": (41.5061, -81.6995, "open"),
    "DAL": (32.7473, -97.0945, "retractable"), "DEN": (39.7439, -105.0201, "open"),
    "DET": (42.3400, -83.0456, "dome"), "GB": (44.5013, -88.0622, "open"),
    "HOU": (29.6847, -95.4107, "retractable"), "IND": (39.7601, -86.1639, "retractable"),
    "JAX": (30.3239, -81.6373, "open"), "KC": (39.0489, -94.4839, "open"),
    "LV": (36.0909, -115.1833, "dome"), "LAC": (33.9535, -118.3392, "dome"),
    "LAR": (33.9535, -118.3392, "dome"), "MIA": (25.9580, -80.2389, "open"),
    "MIN": (44.9735, -93.2575, "dome"), "NE": (42.0909, -71.2643, "open"),
    "NO": (29.9511, -90.0812, "dome"), "NYG": (40.8135, -74.0745, "open"),
    "NYJ": (40.8135, -74.0745, "open"), "PHI": (39.9008, -75.1675, "open"),
    "PIT": (40.4468, -80.0158, "open"), "SF": (37.4030, -121.9700, "open"),
    "SEA": (47.5952, -122.3316, "open"), "TB": (27.9759, -82.5033, "open"),
    "TEN": (36.1665, -86.7713, "open"), "WSH": (38.9077, -76.8645, "open"),
}
# Older home stadiums for the backfilled seasons: (team, first season, last season) -> stadium.
HISTORY: list[tuple[str, int, int, tuple[float, float, str]]] = [
    ("LV", 2016, 2019, (37.7516, -122.2005, "open")),     # Oakland Coliseum
    ("LAC", 2016, 2016, (32.7831, -117.1196, "open")),    # San Diego
    ("LAC", 2017, 2019, (33.8644, -118.2611, "open")),    # Carson
    ("LAR", 2016, 2019, (34.0141, -118.2879, "open")),    # LA Memorial Coliseum
    ("ATL", 2016, 2016, (33.7577, -84.4009, "dome")),     # Georgia Dome
]


def nfl_season(t: datetime) -> int:
    return t.year - 1 if t.month <= 6 else t.year


def stadium(team: str, season: int | None = None) -> tuple[float, float, str] | None:
    if season is not None:
        for t, a, b, st in HISTORY:
            if t == team and a <= season <= b:
                return st
    return STADIUMS.get(team)


def _hours_at(hourly: dict[str, list], start: datetime) -> dict[str, float] | None:
    """Average the game window (kickoff hour + next hours) from an Open-Meteo hourly block."""
    times = hourly.get("time") or []
    k0 = start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00")
    try:
        i = times.index(k0)
    except ValueError:
        return None
    sl = slice(i, i + GAME_HOURS)

    def avg(name: str) -> float | None:
        vals = [v for v in (hourly.get(name) or [])[sl] if v is not None]
        return sum(vals) / len(vals) if vals else None

    w, t = avg("wind_speed_10m"), avg("temperature_2m")
    if w is None or t is None:
        return None
    return {"wind_mph": w, "temp_f": t, "precip_mm": avg("precipitation") or 0.0, "snow_cm": avg("snowfall") or 0.0}


def _params(lat: float, lon: float, d0: date, d1: date) -> dict[str, Any]:
    return {"latitude": lat, "longitude": lon, "hourly": HOURLY, "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph", "precipitation_unit": "mm", "timezone": "UTC",
            "start_date": d0.isoformat(), "end_date": d1.isoformat()}


def weather_rows(games: list[dict], archive: bool = False, collected_at: datetime | None = None,
                 fetch=get_json) -> list[dict]:
    """One weather row per game. Indoor games get a row with indoor=True and no fetch.
    Outdoor games are grouped by stadium (and season for the archive) into one request each."""
    now = collected_at or datetime.now(timezone.utc)
    rows: list[dict] = []
    groups: dict[tuple, list[tuple[dict, tuple]]] = defaultdict(list)
    for g in games:
        t = g.get("start_time")
        if not t or g.get("neutral_site"):
            continue
        season = nfl_season(t) if archive else None
        st = stadium(g["home_team"], season)
        if st is None:
            continue
        base = {"game_id": g["game_id"], "kickoff": t, "lat": st[0], "lon": st[1], "roof": st[2],
                "source": "archive" if archive else "forecast", "collected_at": now}
        if st[2] != "open":
            rows.append({**base, "indoor": True, "temp_f": None, "wind_mph": None, "precip_mm": None, "snow_cm": None})
            continue
        groups[(st[0], st[1], season)].append((g, base))
    for (lat, lon, _), items in groups.items():
        d0 = min(g["start_time"] for g, _ in items).astimezone(timezone.utc).date()
        d1 = (max(g["start_time"] for g, _ in items) + timedelta(hours=GAME_HOURS + 1)).astimezone(timezone.utc).date()
        if archive and fetch is get_json:
            time.sleep(0.3)  # stay well under Open-Meteo's free rate limit
        try:
            data = fetch(ARCHIVE_URL if archive else FORECAST_URL, params=_params(lat, lon, d0, d1))
        except Exception as e:  # one stadium failing must not stop the others
            log.warning("open-meteo %s,%s failed: %s", lat, lon, e)
            continue
        hourly = (data or {}).get("hourly") or {}
        for g, base in items:
            w = _hours_at(hourly, g["start_time"])
            if w:
                rows.append({**base, "indoor": False, **w})
    return rows


def weather_terms(w: dict | None) -> dict[str, float]:
    """Model inputs. All 0 for indoor games, unknown venues and missing data."""
    if not w or w.get("indoor") or w.get("wind_mph") is None:
        return {"wind_over10": 0.0, "precip_mm": 0.0, "snow_cm": 0.0, "cold_under32": 0.0}
    return {"wind_over10": max(0.0, float(w["wind_mph"]) - 10.0),
            "precip_mm": max(0.0, float(w.get("precip_mm") or 0.0)),
            "snow_cm": max(0.0, float(w.get("snow_cm") or 0.0)),
            "cold_under32": max(0.0, 32.0 - float(w.get("temp_f") or 60.0))}
