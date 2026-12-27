# QuantPredict Engine — Skill Integration

QuantPredict Engine enables autonomous agents to evaluate predictive models, calibrate probability forecasts, assess market volatility, and backtest systematic trading strategies using fractional Kelly position sizing.

## Endpoints

### 1. Empirical Calibration
`POST /v1/calibrate`
```json
{
  "forecasts": [0.8, 0.65, 0.4, 0.1],
  "outcomes": [1, 1, 0, 0],
  "num_bins": 5
}
```
Returns Brier score, Brier skill score (vs climatology 0.25), ECE, and reliability diagram bins.

### 2. Event Backtester
`POST /v1/backtest`
```json
{
  "trades": [
    {"id": "pm_1", "model_prob": 0.75, "market_price": 0.52, "outcome": 1},
    {"id": "pm_2", "model_prob": 0.60, "market_price": 0.48, "outcome": 0}
  ],
  "initial_bankroll": 1000.0,
  "kelly_fraction": 0.25
}
```
Returns PnL, Win Rate, Max Drawdown, Sharpe Ratio, and step-by-step equity curve.

### 3. Live Volatility Signals
`GET /v1/volatility?symbol=BTCUSDT`
Fetches live OHLCV candles from Binance, computes Parkinson & Garman-Klass volatility, and outputs implied binary event distributions.
