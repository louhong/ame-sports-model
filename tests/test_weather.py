"""NFL weather: Open-Meteo parsing, indoor stadiums, fit, and the narrower margin spread."""
from datetime import datetime, timedelta, timezone

import numpy as np

from ame import pipeline
from ame.collectors import weather as wx
from ame.models.pricing import KeyNumberMargin, cover_prob
from ame.models.weather import PRIOR, fit_weather_totals, sd_scale
from ame.storage.duckdb_store import DuckDBStorage
from test_nfl import nfl_settings, seed_both

UTC = timezone.utc


def fake_fetch(wind):
    def f(url, params=None):
        d0 = datetime.fromisoformat(params["start_date"]).replace(tzinfo=UTC)
        hours = [(d0 + timedelta(hours=h)) for h in range(24 * 4)]
        return {"hourly": {"time": [h.strftime("%Y-%m-%dT%H:00") for h in hours],
                           "wind_speed_10m": [wind] * len(hours), "temperature_2m": [20.0] * len(hours),
                           "precipitation": [0.0] * len(hours), "snowfall": [0.0] * len(hours)}}
    return f


def test_weather_rows_indoor_outdoor_neutral_and_history():
    t = datetime(2026, 12, 13, 18, 0, tzinfo=UTC)
    games = [{"game_id": "a", "home_team": "GB", "start_time": t},
             {"game_id": "b", "home_team": "DET", "start_time": t},
             {"game_id": "c", "home_team": "KC", "start_time": t, "neutral_site": True}]
    rows = {r["game_id"]: r for r in wx.weather_rows(games, fetch=fake_fetch(22.0))}
    assert rows["a"]["indoor"] is False and rows["a"]["wind_mph"] == 22.0
    assert rows["b"]["indoor"] is True and "c" not in rows
    terms = wx.weather_terms(rows["a"])
    assert terms["wind_over10"] == 12.0 and terms["cold_under32"] == 12.0
    assert wx.weather_terms(rows["b"]) == {"wind_over10": 0.0, "precip_mm": 0.0, "snow_cm": 0.0, "cold_under32": 0.0}
    # Raiders in Oakland (2018) played outdoors; in Las Vegas (2026) under a roof.
    assert wx.stadium("LV", 2018)[2] == "open" and wx.stadium("LV", 2026)[2] == "dome"
    assert wx.nfl_season(datetime(2027, 1, 10, tzinfo=UTC)) == 2026


def test_fit_finds_wind_effect_and_scale_is_bounded():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(1500):
        w = max(0.0, rng.normal(3, 5))
        rows.append({"wind_over10": w, "precip_mm": 0.0, "snow_cm": 0.0, "cold_under32": 0.0,
                     "total": 45 - 0.6 * w + rng.normal(0, 13)})
    fit = fit_weather_totals(rows, PRIOR, 200)
    assert -0.8 < fit["coef"]["wind_over10"] < -0.4 and 43 < fit["base"] < 47
    assert sd_scale(fit, {"wind_over10": 0.0}) == 1.0
    assert 0.8 <= sd_scale(fit, {"wind_over10": 15.0}) < 0.95
    assert sd_scale(fit, {"wind_over10": 100.0}) == 0.8          # floor
    assert fit_weather_totals(rows[:10])["note"].startswith("prior")


def test_wind_narrows_margin_and_helps_the_underdog():
    calm = KeyNumberMargin(13.5)
    windy, k = pipeline.game_margin_model(calm, {"wind_over10": 15.0}, None)
    assert k < 1 and windy.sd < calm.sd
    # Market: home by 7. The away team at +10.5 covers more often when margins are tighter.
    mu = 7.0
    assert cover_prob(mu, -10.5, windy, "away") > cover_prob(mu, -10.5, calm, "away")

def test_predict_uses_weather_and_records_it():
    now = datetime.now(UTC).replace(microsecond=0)
    st = DuckDBStorage(":memory:")
    seed_both(st, now)
    st.append("weather", [{"game_id": "nfl-sun", "kickoff": now + timedelta(hours=3), "lat": 39.0, "lon": -94.5,
                           "roof": "open", "indoor": False, "temp_f": 25.0, "wind_mph": 25.0, "precip_mm": 0.0,
                           "snow_cm": 0.0, "source": "forecast", "collected_at": now}])
    s = nfl_settings()
    pipeline.predict(st, s, now=now)
    import json
    f = st.query("SELECT features FROM forecasts WHERE game_id = 'nfl-sun' LIMIT 1")[0]["features"]
    f = json.loads(f) if isinstance(f, str) else f
    assert f["weather"]["wind_over10"] == 15.0 and f["weather"]["sd_scale"] < 1.0
    run = pipeline._learn_weather(st, s, {g["game_id"]: g for g in pipeline.latest_games(st, sport="nfl")
                                          if g.get("home_score") is not None})
    assert run["model_version"] == "weather-total" and run["params"]["note"].startswith("prior")


def test_narrowing_off_when_margins_do_not_tighten():
    fit = {"base": 45.0, "coef": {"wind_over10": -0.6}, "apply_sd": False}
    assert sd_scale(fit, {"wind_over10": 15.0}) == 1.0
    fit["apply_sd"] = True
    assert sd_scale(fit, {"wind_over10": 15.0}) < 1.0
