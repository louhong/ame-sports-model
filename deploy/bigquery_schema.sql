-- Generated from src/ame/storage/schema.py. Replace PROJECT.ame.

CREATE TABLE IF NOT EXISTS `PROJECT.ame.games` (
  game_id STRING,
  sport STRING,
  season INT64,
  game_date DATE,
  start_time TIMESTAMP,
  home_team STRING,
  away_team STRING,
  status STRING,
  home_score INT64,
  away_score INT64,
  neutral_site BOOL,
  collected_at TIMESTAMP
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.market_snapshots` (
  snapshot_id STRING,
  game_id STRING,
  source STRING,
  book STRING,
  market STRING,
  home_line FLOAT64,
  home_price FLOAT64,
  away_price FLOAT64,
  home_prob_novig FLOAT64,
  home_ask FLOAT64,
  away_ask FLOAT64,
  home_ask_depth_usd FLOAT64,
  away_ask_depth_usd FLOAT64,
  market_ref STRING,
  source_updated_at TIMESTAMP,
  collected_at TIMESTAMP
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.injuries` (
  game_id STRING,
  team STRING,
  player STRING,
  status STRING,
  detail STRING,
  source STRING,
  source_updated_at TIMESTAMP,
  collected_at TIMESTAMP,
  sport STRING
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.news_items` (
  news_id STRING,
  headline STRING,
  description STRING,
  url STRING,
  published_at TIMESTAMP,
  teams STRING,
  source STRING,
  collected_at TIMESTAMP,
  sport STRING
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.news_signals` (
  signal_id STRING,
  game_id STRING,
  team STRING,
  player STRING,
  status STRING,
  impact_pts FLOAT64,
  confidence FLOAT64,
  priced_in BOOL,
  rationale STRING,
  source_ids STRING,
  model STRING,
  collected_at TIMESTAMP
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.forecasts` (
  forecast_id STRING,
  run_id STRING,
  game_id STRING,
  model_version STRING,
  market STRING,
  side STRING,
  home_line FLOAT64,
  mean_margin FLOAT64,
  mean_margin_market FLOAT64,
  p_cover FLOAT64,
  p_cover_lo FLOAT64,
  p_cover_hi FLOAT64,
  price FLOAT64,
  p_break_even FLOAT64,
  edge FLOAT64,
  edge_lo FLOAT64,
  aggressiveness FLOAT64,
  qualified_policies STRING,
  filter_fails STRING,
  features STRING,
  content_hash STRING,
  created_at TIMESTAMP
)
PARTITION BY DATE(created_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.settlements` (
  forecast_id STRING,
  game_id STRING,
  result STRING,
  pnl_per_unit FLOAT64,
  closing_home_line FLOAT64,
  closing_p_cover FLOAT64,
  clv_pts FLOAT64,
  clv_prob FLOAT64,
  settled_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.weather` (
  game_id STRING,
  kickoff TIMESTAMP,
  lat FLOAT64,
  lon FLOAT64,
  roof STRING,
  indoor BOOL,
  temp_f FLOAT64,
  wind_mph FLOAT64,
  precip_mm FLOAT64,
  snow_cm FLOAT64,
  source STRING,
  collected_at TIMESTAMP
)
PARTITION BY DATE(collected_at);

CREATE TABLE IF NOT EXISTS `PROJECT.ame.learning_runs` (
  run_id STRING,
  model_version STRING,
  n_games INT64,
  params STRING,
  metrics STRING,
  promoted BOOL,
  notes STRING,
  created_at TIMESTAMP,
  sport STRING
)
PARTITION BY DATE(created_at);
