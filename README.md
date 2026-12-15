# AME: Sports Prediction & Market Edge Model (NBA first)

AME finds and tests **fee-adjusted spread edges** in NBA games. It is **paper only**.
It reads prices. It never places a real-money order.

```
            ┌──────────── Google Cloud (Cloud Run Jobs + Scheduler, Pacific time) ────────────┐
 ESPN ──┐   │                                                                                │
 Odds API ─┼──► collect ──► BigQuery ──► news agent ──► predict (V1 + V2) ──► select ──► sync ─┼──► Google Sheets ledger
 Polymarket┘   (6+3/day)   (append-     (Claude:       (market anchor +     (filters,         │        │
            │               only)        injuries →     rating, rest,        policies,        │        ▼
            │                            points)        news, movement)      gauge)           │   Claude dashboard
            │   nightly: settle (results + CLV) ──► learn (refit V2, promotion gate) ──► sync │
            └────────────────────────────────────────────────────────────────────────────────┘
```

## How it works (short)

1. **Collect.** Get the schedule, scores, free ESPN lines, injuries and news (ESPN, free).
   Get sharp lines (Pinnacle) from The Odds API (free tier). Get Polymarket spread prices and
   order-book depth (free, public).
2. **News agent.** Claude reads the injury report and news. It returns, per player:
   status, point impact, confidence, and "already priced in" (yes/no). It does not pick bets.
3. **Model.**
   - **V1 (baseline):** the sharp no-vig market line.
   - **V2 (AME challenger):** the market line plus small, shrunk adjustments:
     team rating gap, rest, back-to-back, news impact, line movement.
4. **Price.** Cover probability uses a normal margin model (SD ≈ 12.5 pts).
   Edge = P(cover) − break-even price (with fees).
5. **Filter.** Quote is fresh (≤ 20 min), liquidity ≥ $500, CI not too wide, the 90% low
   edge > 0, data complete. One pick per game. No qualified edge → **NO BET**.
6. **Shadow policies.** Conservative (≥ 5 pp), Balanced (≥ 3 pp, primary), Aggressive (≥ 1 pp).
7. **Learn.** Each night: grade picks, compute closing line value (CLV), refit V2 on past
   games only. V2 replaces V1 only if it passes the gate: ≥ 100 settled games,
   ≥ 5 pp better CLV, and a 95% CI that excludes zero.

## Run locally

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[gcp,dev]"
cp .env.example .env          # add ODDS_API_KEY; ANTHROPIC_API_KEY or run `ant auth login`
ame init
ame backfill-results --days 60   # past final scores only (for team ratings)
ame cycle                        # collect + news + predict + sync
ame report                       # Primary Report (markdown)
ame nightly                      # settle + learn + sync
pytest -q
```

## Deploy to Google Cloud

```bash
PROJECT_ID=<your-project> REGION=us-west1 AME_SHEET_ID=<sheet id> ./deploy/setup_gcp.sh
printf '%s' "$ODDS_API_KEY"      | gcloud secrets versions add ODDS_API_KEY --data-file=-
printf '%s' "$ANTHROPIC_API_KEY" | gcloud secrets versions add ANTHROPIC_API_KEY --data-file=-
```

Then share the Google Sheet with `ame-runner@<project>.iam.gserviceaccount.com` as Editor.

## Cost (approximate)

| Item | Cost |
|---|---|
| ESPN, Polymarket public data | free |
| The Odds API free tier (1 credit per pull, ~270/month) | free |
| BigQuery, Cloud Run, Scheduler (low volume) | free tier, or a few $/month |
| Claude news agent (`claude-opus-5-5`, ~9 runs/day) | about $0.50–$1/day |

## Layout

```
src/ame/collectors   ESPN, The Odds API, Polymarket, team names, game matching
src/ame/storage      DuckDB (local) / BigQuery (prod), table schemas
src/ame/features     ratings (from scores), rest / back-to-back
src/ame/news         Claude news agent (structured output)
src/ame/models       pricing math, consensus + sharp control, V1/V2, calibration
src/ame/selection    filters, shadow policies, aggressiveness gauge, ranking
src/ame/evaluation   ROI, drawdown, CLV, promotion gate
src/ame/ledger       Google Sheets ledger, tamper-evident hash chain
src/ame/reports      Primary Report, Daily Audit, sheet sync
deploy/              GCP setup script, BigQuery DDL
```

## Known limits (v0.1)

- ESPN endpoints are unofficial. They can change without notice.
- Polymarket spread-market fields (`sportsMarketType`, `line`) are parsed defensively.
  Check the first live run's `market_snapshots` rows.
- Polymarket fees: set `POLYMARKET_TAKER_FEE_BPS` from the current fee schedule.
- Paper only. There is no order code, by design.

## NFL

AME runs NFL with the same code, tables, Sheet and dashboard. Select it with `--sport nfl`
(or `AME_SPORT=nfl`). Settings for NFL are in the `sports.nfl` block of `config/settings.yaml`.

```
ame --sport nfl backfill-results --seasons 2016-2026   # past final scores (for key numbers + ratings)
ame --sport nfl backfill-weather                       # archive weather for past games (Open-Meteo)
ame --sport nfl learn                                  # fit key-number and weather effects now
ame --sport nfl cycle                                  # one scheduled run
```

- **Key numbers.** NFL margins bunch at 3, 7, 10 and 14. The NFL margin model is a normal curve
  (sd 13.5) multiplied by a weight for each final margin. The weights start from a prior and are
  learned again from all final scores each night (`margin-keys` rows in the Model Change Log).
- **Odds API credits.** The NFL jobs run every day but pull The Odds API only on game days: on
  the morning run, or when a game kicks off within 45 minutes (about 40 to 60 credits a month).
- **Weather.** Each NFL cycle gets the Open-Meteo forecast (free, no key) for the kickoff hours
  at each outdoor stadium. Domes and retractable roofs count as indoor; neutral sites are skipped.
  Wind over 10 mph, rain, snow and cold lower total points, so the margin sd for that game is
  multiplied by sqrt(expected total / calm total), never below 0.80. The effect sizes are learned
  each night from past outdoor games with archive weather (`weather-total` rows in the Model
  Change Log). Weather is stored per forecast in `features.weather`.
- **Known limits.** Rest and back-to-back features are off for NFL (weekly games).
