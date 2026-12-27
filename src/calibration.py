import math
from typing import List, Dict, Any, Tuple

def brier_score(forecasts: List[float], outcomes: List[int]) -> float:
    """Calculate mean squared error between forecast probability [0, 1] and binary outcome (0 or 1)."""
    if not forecasts or not outcomes or len(forecasts) != len(outcomes):
        raise ValueError("Forecasts and outcomes must be non-empty and of equal length.")
    return sum((f - o) ** 2 for f, o in zip(forecasts, outcomes)) / len(forecasts)

def brier_skill_score(brier_model: float, brier_baseline: float) -> float:
    """Calculate BSS: 1 - (Brier_model / Brier_baseline). BSS > 0 means outperforming baseline."""
    if brier_baseline <= 0:
        return 0.0
    return 1.0 - (brier_model / brier_baseline)

def log_loss(forecasts: List[float], outcomes: List[int], eps: float = 1e-15) -> float:
    """Calculate binary cross-entropy log loss."""
    if not forecasts or not outcomes or len(forecasts) != len(outcomes):
        raise ValueError("Forecasts and outcomes must be non-empty and of equal length.")
    total = 0.0
    for f, o in zip(forecasts, outcomes):
        p = max(eps, min(1.0 - eps, f))
        total += -(o * math.log(p) + (1 - o) * math.log(1 - p))
    return total / len(forecasts)

def expected_calibration_error(forecasts: List[float], outcomes: List[int], num_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    """Calculate Expected Calibration Error (ECE) and per-bin stats."""
    if not forecasts or not outcomes or len(forecasts) != len(outcomes):
        raise ValueError("Forecasts and outcomes must be non-empty and of equal length.")
    
    bins = [[] for _ in range(num_bins)]
    for f, o in zip(forecasts, outcomes):
        bin_idx = min(int(f * num_bins), num_bins - 1)
        bins[bin_idx].append((f, o))
        
    n = len(forecasts)
    ece = 0.0
    bin_stats = []
    
    for i, b in enumerate(bins):
        if not b:
            bin_stats.append({
                "bin": i,
                "range": [round(i / num_bins, 2), round((i + 1) / num_bins, 2)],
                "count": 0,
                "confidence": 0.0,
                "accuracy": 0.0
            })
            continue
        avg_conf = sum(p for p, _ in b) / len(b)
        avg_acc = sum(o for _, o in b) / len(b)
        ece += (len(b) / n) * abs(avg_conf - avg_acc)
        bin_stats.append({
            "bin": i,
            "range": [round(i / num_bins, 2), round((i + 1) / num_bins, 2)],
            "count": len(b),
            "confidence": round(avg_conf, 4),
            "accuracy": round(avg_acc, 4)
        })
        
    return round(ece, 4), bin_stats

def platt_scaling_calibrate(logit: float, a: float = 1.0, b: float = 0.0) -> float:
    """Logistic calibration transformation: P(Y=1 | s) = 1 / (1 + exp(-(a*s + b)))."""
    val = a * logit + b
    # prevent overflow
    val = max(-50.0, min(50.0, val))
    return 1.0 / (1.0 + math.exp(-val))

def fractional_kelly(prob: float, market_price: float, fraction: float = 0.5) -> float:
    """
    Calculate optimal stake sizing using fractional Kelly Criterion on binary contracts.
    b: net odds received on wager (b = (1 - market_price) / market_price)
    f* = (p * (b + 1) - 1) / b = (p - market_price) / (1 - market_price)
    """
    if market_price <= 0.0 or market_price >= 1.0:
        return 0.0
    if prob <= market_price:
        return 0.0
    full_kelly = (prob - market_price) / (1.0 - market_price)
    return max(0.0, min(1.0, full_kelly * fraction))
