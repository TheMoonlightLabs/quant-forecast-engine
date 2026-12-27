import math
from typing import List, Dict, Any

def calculate_volatility_signals(candles: List[List[Any]]) -> Dict[str, Any]:
    """
    Parse standard OHLCV klines (e.g. Binance/Kraken format: [time, open, high, low, close, volume, ...]).
    Calculate Parkinson volatility, Garman-Klass volatility, EWMA trend momentum, and log return quantiles.
    """
    if len(candles) < 5:
        raise ValueError("Insufficient candle history for volatility estimation (need >= 5).")

    closes = [float(c[4]) for c in candles]
    highs = [float(c[2]) for c in candles]
    lows = [float(c[3]) for c in candles]
    opens = [float(c[1]) for c in candles]
    volumes = [float(c[5]) for c in candles]

    n = len(candles)

    # Parkinson Volatility: based on High/Low range
    # sigma_p^2 = (1 / (4 * ln(2) * n)) * sum( (ln(H_i / L_i))^2 )
    parkinson_sum = sum((math.log(h / max(1e-9, l))) ** 2 for h, l in zip(highs, lows))
    parkinson_var = parkinson_sum / (4 * math.log(2) * n)
    parkinson_vol = math.sqrt(parkinson_var)

    # Garman-Klass Volatility: incorporates Open/Close/High/Low
    # 0.5 * (ln(H/L))^2 - (2*ln(2) - 1) * (ln(C/O))^2
    gk_const = 2 * math.log(2) - 1
    gk_sum = sum(0.5 * (math.log(h / max(1e-9, l))) ** 2 - gk_const * (math.log(c / max(1e-9, o))) ** 2 
                 for h, l, c, o in zip(highs, lows, closes, opens))
    gk_var = max(0.0, gk_sum / n)
    garman_klass_vol = math.sqrt(gk_var)

    # Log returns
    log_returns = [math.log(closes[i] / closes[i - 1]) for i in range(1, n)]
    mean_ret = sum(log_returns) / len(log_returns)
    ret_std = math.sqrt(sum((r - mean_ret) ** 2 for r in log_returns) / len(log_returns)) if len(log_returns) > 1 else 0.0

    # Probability of touching a strike within horizon using drift diffusion approximation
    # dS = mu * S * dt + sigma * S * dW
    current_price = closes[-1]
    
    return {
        "current_price": round(current_price, 4),
        "parkinson_volatility": round(parkinson_vol, 6),
        "garman_klass_volatility": round(garman_klass_vol, 6),
        "mean_log_return": round(mean_ret, 6),
        "return_volatility": round(ret_std, 6),
        "total_volume": round(sum(volumes), 2),
        "sample_size": n
    }

def binary_probability_estimate(current_price: float, strike_price: float, annual_vol: float, time_to_expiry_days: float) -> float:
    """
    Compute risk-neutral probability of S_T > K under geometric Brownian motion:
    P(S_T > K) = N(d2), where d2 = (ln(S0 / K) - 0.5 * sigma^2 * T) / (sigma * sqrt(T))
    """
    if current_price <= 0 or strike_price <= 0 or annual_vol <= 0 or time_to_expiry_days <= 0:
        return 0.5
    
    t = time_to_expiry_days / 365.25
    sigma = annual_vol
    denom = sigma * math.sqrt(t)
    
    d2 = (math.log(current_price / strike_price) - 0.5 * (sigma ** 2) * t) / denom
    
    # Standard normal CDF approximation (Abramowitz & Stegun formula 7.1.26)
    return normal_cdf(d2)

def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
