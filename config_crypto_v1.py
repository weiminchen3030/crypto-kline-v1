"""Frozen configuration for Crypto v1 (isolated research artifact — NOT deployed)."""
from __future__ import annotations

STRATEGY_NAME = "crypto_v1"
STRATEGY_DESC = "ML(NoVol >= 52%) + Wait 20dH Breakout + Retest Hold + Option B Exit + 50% BTC Idle Park (>MA60)"

# Exclude symbols not tradable on Robinhood (keeps 18/18 live-ready universe)
EXCLUDED_NON_RH_SYMBOLS = ("MKR-USD", "VET-USD", "ZIL-USD")

# Model: Transfer / Stacking LightGBM without volatility features (atr_pct, risk_pct)
DROP_FEATURES = ("atr_pct", "risk_pct")
CRYPTO_EXTRA_FEATURES = (
    "ret_vs_btc_20d",
    "ret_vs_btc_60d",
    "btc_above_ma60",
    "btc_ret_20d",
    "dist_ma60",
    "vol_z20",
    "rv20",
    # risk_pct intentionally excluded in NoVol
)
INCLUDE_BASE_ML_B2 = True
ML_THRESHOLD = 0.52

LGB_PARAMS = {
    "n_estimators": 180,
    "learning_rate": 0.03,
    "max_depth": 3,
    "num_leaves": 7,
    "min_child_samples": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "verbose": -1,
}

# Entry rules: Watchlist -> Wait <= 20d for 20dH breakout -> Wait <= 15d for retest & hold
DONCHIAN_LOOKBACK = 20
BREAKOUT_WAIT_DAYS = 20
RETEST_WAIT_DAYS = 15
RETEST_TOL_UP = 0.025       # Low <= R * 1.025
RETEST_TOL_DN = 0.015       # Close >= R * 0.985
ABORT_BELOW_RES = 0.92      # Abort if Close < R * 0.92 (8% breakdown)

# Portfolio & idle cash management
MAX_SLOTS = 3
SLOT_WEIGHT = 1.0 / MAX_SLOTS
ROUND_TRIP_FEE = 0.0020     # 0.10% per side
BTC_IDLE_PARK_PCT = 0.50    # Set 0.0 for NoPark (pure cash) mode
BTC_PARK_MA_DAYS = 60

# Exit rules: exact US-stock Option B (close-only structural SL + trailing runner)
SL_MIN_RISK_PCT = 0.04
SL_MAX_RISK_PCT = 0.15
RUNNER_R = 1.5
TRAIL_ATR_MULT = 2.5
STAGNATION_DAYS = 40
MAX_RUNNER_DAYS = 60

# Verified 7Y Walk-Forward OOS benchmark (2020-2026, $5,000 start)
BENCHMARK_7Y_WF = {
    "btc50_park": {
        "trades": 89, "win_pct": 52.8, "pf": 2.78,
        "final_usd": 308533, "tot_pct": 6070.7,
        "cagr_pct": 80.5, "sharpe": 1.46, "max_dd_pct": -51.0, "calmar": 1.58,
    },
    "no_park": {
        "trades": 89, "win_pct": 52.8, "pf": 2.78,
        "final_usd": 80658, "tot_pct": 1513.2,
        "cagr_pct": 48.9, "sharpe": 1.13, "max_dd_pct": -43.7, "calmar": 1.12,
    },
}
