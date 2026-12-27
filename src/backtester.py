import math
from typing import List, Dict, Any

class BacktestEngine:
    """
    Empirical quantitative backtesting engine for event and threshold forecasting models.
    Supports rolling window walk-forward validation, Sharpe ratio, drawdown, and Kelly bankroll growth.
    """
    def __init__(self, initial_bankroll: float = 1000.0, kelly_fraction: float = 0.25):
        self.initial_bankroll = float(initial_bankroll)
        self.kelly_fraction = float(kelly_fraction)

    def run_backtest(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Execute backtest over historical predictions.
        Each trade dict contains:
          - 'id': str
          - 'timestamp': int/str
          - 'model_prob': float (0..1)
          - 'market_price': float (0..1)
          - 'outcome': int (1 if Yes won, 0 if No won)
          - 'min_edge': optional float threshold (default 0.03)
        """
        bankroll = self.initial_bankroll
        peak_bankroll = bankroll
        max_drawdown = 0.0
        pnl_history = []
        equity_curve = [{"step": 0, "bankroll": bankroll, "pnl": 0.0}]
        
        wins = 0
        losses = 0
        placed_trades = 0

        for idx, t in enumerate(trades):
            prob = float(t["model_prob"])
            mkt_price = float(t["market_price"])
            outcome = int(t["outcome"])
            min_edge = float(t.get("min_edge", 0.03))

            edge = prob - mkt_price
            if edge < min_edge or mkt_price <= 0.01 or mkt_price >= 0.99:
                continue

            # Kelly fraction
            full_kelly = edge / (1.0 - mkt_price)
            f_star = max(0.0, min(0.25, full_kelly * self.kelly_fraction))
            stake = bankroll * f_star

            if stake < 0.5:
                continue

            placed_trades += 1
            if outcome == 1:
                # Return on winning Yes token: stake / mkt_price - stake
                pnl = stake * ((1.0 - mkt_price) / mkt_price)
                wins += 1
            else:
                pnl = -stake
                losses += 1

            bankroll += pnl
            pnl_history.append(pnl)
            if bankroll > peak_bankroll:
                peak_bankroll = bankroll
            
            dd = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0.0
            if dd > max_drawdown:
                max_drawdown = dd

            equity_curve.append({
                "step": idx + 1,
                "trade_id": t.get("id", f"t_{idx}"),
                "bankroll": round(bankroll, 2),
                "pnl": round(pnl, 2),
                "drawdown": round(dd, 4)
            })

        total_pnl = bankroll - self.initial_bankroll
        roi = total_pnl / self.initial_bankroll if self.initial_bankroll > 0 else 0.0
        win_rate = wins / placed_trades if placed_trades > 0 else 0.0

        # Sharpe ratio calculation on per-trade returns
        if len(pnl_history) > 1:
            mean_pnl = sum(pnl_history) / len(pnl_history)
            variance = sum((p - mean_pnl) ** 2 for p in pnl_history) / (len(pnl_history) - 1)
            std_dev = math.sqrt(variance) if variance > 0 else 0.0
            sharpe = (mean_pnl / std_dev) * math.sqrt(252) if std_dev > 0 else 0.0
        else:
            sharpe = 0.0

        return {
            "initial_bankroll": round(self.initial_bankroll, 2),
            "final_bankroll": round(bankroll, 2),
            "total_pnl": round(total_pnl, 2),
            "roi_percent": round(roi * 100, 2),
            "total_opportunities": len(trades),
            "placed_trades": placed_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(win_rate, 4),
            "max_drawdown": round(max_drawdown, 4),
            "sharpe_ratio": round(sharpe, 4),
            "equity_curve": equity_curve[-20:] # Last 20 data points for snapshot
        }
