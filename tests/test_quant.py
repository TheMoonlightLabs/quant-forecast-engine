import unittest
import math
from src.calibration import (
    brier_score,
    brier_skill_score,
    log_loss,
    expected_calibration_error,
    platt_scaling_calibrate,
    fractional_kelly
)
from src.backtester import BacktestEngine
from src.signals import calculate_volatility_signals, binary_probability_estimate, normal_cdf

class TestQuantEngine(unittest.TestCase):

    def test_brier_score_perfect(self):
        forecasts = [1.0, 0.0, 1.0, 0.0]
        outcomes = [1, 0, 1, 0]
        self.assertAlmostEqual(brier_score(forecasts, outcomes), 0.0)

    def test_brier_score_worst(self):
        forecasts = [0.0, 1.0]
        outcomes = [1, 0]
        self.assertAlmostEqual(brier_score(forecasts, outcomes), 1.0)

    def test_brier_skill_score(self):
        bss = brier_skill_score(brier_model=0.15, brier_baseline=0.25)
        self.assertAlmostEqual(bss, 0.40)

    def test_log_loss_bounds(self):
        forecasts = [0.99, 0.01]
        outcomes = [1, 0]
        loss = log_loss(forecasts, outcomes)
        self.assertLess(loss, 0.05)

    def test_expected_calibration_error(self):
        forecasts = [0.1, 0.2, 0.8, 0.9]
        outcomes = [0, 0, 1, 1]
        ece, bins = expected_calibration_error(forecasts, outcomes, num_bins=5)
        self.assertIsInstance(ece, float)
        self.assertLess(ece, 0.25)
        self.assertEqual(len(bins), 5)

    def test_platt_scaling(self):
        # logit 0.0 with a=1, b=0 gives 0.5
        p = platt_scaling_calibrate(0.0, a=1.0, b=0.0)
        self.assertAlmostEqual(p, 0.5)
        p_high = platt_scaling_calibrate(2.0, a=1.0, b=0.0)
        self.assertGreater(p_high, 0.8)

    def test_fractional_kelly_sizing(self):
        # 60% probability, price 0.50 (even money)
        # full kelly = (0.6 - 0.5) / 0.5 = 0.2
        # quarter kelly = 0.05
        f = fractional_kelly(prob=0.60, market_price=0.50, fraction=0.25)
        self.assertAlmostEqual(f, 0.05)

        # No edge -> 0
        f_no_edge = fractional_kelly(prob=0.45, market_price=0.50, fraction=0.25)
        self.assertEqual(f_no_edge, 0.0)

    def test_backtest_execution(self):
        trades = [
            {"id": "t1", "model_prob": 0.70, "market_price": 0.50, "outcome": 1},
            {"id": "t2", "model_prob": 0.65, "market_price": 0.45, "outcome": 1},
            {"id": "t3", "model_prob": 0.75, "market_price": 0.55, "outcome": 0},
            {"id": "t4", "model_prob": 0.80, "market_price": 0.60, "outcome": 1},
        ]
        engine = BacktestEngine(initial_bankroll=1000.0, kelly_fraction=0.25)
        res = engine.run_backtest(trades)
        
        self.assertEqual(res["initial_bankroll"], 1000.0)
        self.assertEqual(res["placed_trades"], 4)
        self.assertEqual(res["wins"], 3)
        self.assertEqual(res["losses"], 1)
        self.assertEqual(res["win_rate"], 0.75)
        self.assertGreater(res["final_bankroll"], 1000.0)
        self.assertGreater(res["sharpe_ratio"], 0.0)

    def test_volatility_signals(self):
        candles = [
            [1000, 100.0, 105.0, 99.0, 104.0, 500],
            [2000, 104.0, 106.0, 103.0, 105.0, 600],
            [3000, 105.0, 108.0, 104.0, 107.0, 550],
            [4000, 107.0, 107.5, 105.0, 106.0, 480],
            [5000, 106.0, 109.0, 105.5, 108.5, 720]
        ]
        signals = calculate_volatility_signals(candles)
        self.assertEqual(signals["current_price"], 108.5)
        self.assertGreater(signals["parkinson_volatility"], 0.0)
        self.assertGreater(signals["garman_klass_volatility"], 0.0)

    def test_binary_probability_estimate(self):
        # At the money with 0 drift: probability should be ~50%
        p_atm = binary_probability_estimate(current_price=100.0, strike_price=100.0, annual_vol=0.5, time_to_expiry_days=30)
        self.assertAlmostEqual(p_atm, 0.47, delta=0.05)
        
        # In the money: price 150 vs strike 100
        p_itm = binary_probability_estimate(current_price=150.0, strike_price=100.0, annual_vol=0.5, time_to_expiry_days=30)
        self.assertGreater(p_itm, 0.90)

if __name__ == "__main__":
    unittest.main()
