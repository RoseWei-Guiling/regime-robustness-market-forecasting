"""
Multi-window vol-targeting robustness check.

Extends the single-window backtest (src/backtest_vol_targeting.py) by
testing the same strategy across several independent, chronologically
sequential periods -- decided in advance by a fixed rule, not chosen after
seeing results.

Methodology: expanding-window walk-forward. For each test window, XGBoost
is retrained using ONLY data strictly before that window starts (no
leakage), then the strategy is backtested on that window using
non-overlapping 24h periods, exactly as in the single-window version.

Usage:
    python -m src.backtest_vol_targeting_multi
"""

import numpy as np
import pandas as pd

from src.train_volatility_full import build_full_dataset
from src.models.baseline import fit_xgboost_baseline
from src.features import get_feature_columns
from src.backtest_vol_targeting import (
    add_forward_return, compute_strategy_returns, compute_portfolio_metrics,
)

N_WINDOWS = 5
INITIAL_TRAIN_FRAC = 0.4


def main():
    df = build_full_dataset("BTCUSDT")
    df = add_forward_return(df)
    df = df.dropna(subset=["fwd_log_return_24h"]).reset_index(drop=True)
    feature_cols = get_feature_columns()

    n = len(df)
    initial_train_end = int(n * INITIAL_TRAIN_FRAC)
    remaining = n - initial_train_end
    window_size = remaining // N_WINDOWS

    print(f"Total rows: {n}, initial training history: {initial_train_end} rows")
    print(f"{N_WINDOWS} sequential test windows of ~{window_size} rows each\n")

    results = []
    for i in range(N_WINDOWS):
        window_start = initial_train_end + i * window_size
        window_end = window_start + window_size if i < N_WINDOWS - 1 else n

        train_df = df.iloc[:window_start]
        test_df = df.iloc[window_start:window_end]

        train_start_date = train_df["open_time"].min()
        train_end_date = train_df["open_time"].max()
        test_start_date = test_df["open_time"].min()
        test_end_date = test_df["open_time"].max()

        print(f"--- Window {i+1}/{N_WINDOWS} ---")
        print(f"Train: {train_start_date.date()} -> {train_end_date.date()} ({len(train_df)} rows)")
        print(f"Test:  {test_start_date.date()} -> {test_end_date.date()} ({len(test_df)} rows)")

        xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
        target_vol = np.exp(train_df["target_next_vol_24h"]).median()

        test_daily = test_df.iloc[::24].reset_index(drop=True)
        if len(test_daily) < 5:
            print("  [skip] too few non-overlapping periods in this window\n")
            continue

        vol_forecast = np.exp(xgb.predict(test_daily[feature_cols]))
        fwd_returns = test_daily["fwd_log_return_24h"].values

        strategy_returns, position_sizes = compute_strategy_returns(vol_forecast, target_vol, fwd_returns)
        buy_hold_returns = fwd_returns

        strategy_metrics = compute_portfolio_metrics(strategy_returns, "  Vol-targeting")
        buyhold_metrics = compute_portfolio_metrics(buy_hold_returns, "  Buy-and-hold")
        print()

        results.append({
            "window": i + 1,
            "test_start": test_start_date.date(),
            "test_end": test_end_date.date(),
            "n_periods": len(test_daily),
            "strategy_sharpe": strategy_metrics["sharpe"],
            "buyhold_sharpe": buyhold_metrics["sharpe"],
            "sharpe_improvement": strategy_metrics["sharpe"] - buyhold_metrics["sharpe"],
            "strategy_vol": strategy_metrics["realized_vol"],
            "buyhold_vol": buyhold_metrics["realized_vol"],
        })

    results_df = pd.DataFrame(results)
    pd.set_option("display.width", 160)
    print("=== Summary across all windows ===")
    print(results_df.to_string(index=False))

    n_improved = (results_df["sharpe_improvement"] > 0).sum()
    print(f"\nVol-targeting improved Sharpe in {n_improved}/{len(results_df)} windows")
    print(f"Average Sharpe improvement: {results_df['sharpe_improvement'].mean():+.3f}")
    print(f"Average realized-vol reduction: "
          f"{(results_df['buyhold_vol'] - results_df['strategy_vol']).mean():+.4f}")

    results_df.to_csv("results/vol_targeting_multi_window_backtest.csv", index=False)
    print("\nSaved to results/vol_targeting_multi_window_backtest.csv")


if __name__ == "__main__":
    main()
