# QuantPredict Engine — Empirical Quantitative Forecasting & Backtesting

QuantPredict Engine is a deterministic, high-throughput quantitative forecasting, calibration, and backtesting suite designed for event prediction markets (Polymarket, Kalshi) and crypto microstructure (Binance).

## Features
- **Empirical Calibration & Scoring:**
  - Brier Score & Brier Skill Score (BSS) against climatological baselines.
  - Expected Calibration Error (ECE) across customizable reliability bins.
  - Binary cross-entropy Log Loss.
  - Logistic Platt Scaling for post-hoc probability recalibration.
- **Microstructure & Volatility Estimators:**
  - Parkinson extreme-value volatility based on High-Low range.
  - Garman-Klass volatility incorporating Open, High, Low, and Close dynamics.
  - Geometric Brownian Motion binary strike probability distribution.
- **Backtesting & Bankroll Growth:**
  - Fractional Kelly Criterion optimal stake sizing ($f^*$).
  - Walk-forward rolling equity curve calculation.
  - Max Drawdown and annualized Sharpe Ratio metrics.

## Running Tests
```bash
python3 -m unittest discover -s tests -v
```

## Dual-Audience Verification
- OpenAPI 3.1 Spec: `GET /openapi.json`
- LLM Context: `GET /llms.txt`
- Skill Spec: `GET /SKILL.md`
- Live Volatility API: `GET /v1/volatility?symbol=BTCUSDT`
- Live Backtest API: `POST /v1/backtest`
- Live Calibration API: `POST /v1/calibrate`
