"""
Volatility-targeting strategy backtest.

Converts the validated volatility forecast (XGBoost, full-dataset,
R^2=0.487) into an actual trading strategy: scale BTC position size
inversely to forecasted volatility, targeting constant realized portfolio
volatility (a standard, well-known vol-targeting approach -- no options
data required).

Methodological note: since the forecast horizon is 24h but data is hourly,
computing strategy returns on every row would create heavily overlapping,
autocorrelated windows -- a common backtesting error. This script
subsamples to non-overlapping 24h periods for the actual P&L calculation.

Usage:
    python -m src.backtest_vol_targeting
"""

import numpy as np
import pandas as pd

from src.train_volatility_full import build_full_dataset, fit_har_rv, HAR_FEATURES
from src.models.baseline import fit_xgboost_baseline
from src.features import get_feature_columns
from src.validation import walk_forward_split

MIN_LEVERAGE = 0.2
MAX_LEVERAGE = 3.0
PERIODS_PER_YEAR = 365


def add_forward_return(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fwd_log_return_24h"] = np.log(df["close"].shift(-24) / df["close"])
    return df


def compute_strategy_returns(vol_forecast: np.ndarray, target_vol: float,
                               fwd_returns: np.ndarray) -> np.ndarray:
    position_size = np.clip(target_vol / vol_forecast, MIN_LEVERAGE, MAX_LEVERAGE)
    return position_size * fwd_returns, position_size


def compute_portfolio_metrics(returns: np.ndarray, label: str) -> dict:
    mean_ret = returns.mean()
    std_ret = returns.std()
    sharpe = (mean_ret / std_ret) * np.sqrt(PERIODS_PER_YEAR) if std_ret > 0 else np.nan

    cumulative = np.cumsum(returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = cumulative - running_max
    max_drawdown = drawdown.min()

    print(f"{label}:")
    print(f"  Total log return: {cumulative[-1]:.4f}")
    print(f"  Annualized Sharpe: {sharpe:.3f}")
    print(f"  Realized volatility (period): {std_ret:.4f}")
    print(f"  Max drawdown (log-return terms): {max_drawdown:.4f}")

    return {
        "label": label,
        "total_log_return": cumulative[-1],
        "sharpe": sharpe,
        "realized_vol": std_ret,
        "max_drawdown": max_drawdown,
    }


def main():
    df = build_full_dataset("BTCUSDT")
    df = add_forward_return(df)
    df = df.dropna(subset=["fwd_log_return_24h"]).reset_index(drop=True)

    train_df, val_df, test_df = walk_forward_split(df, train_frac=0.7, val_frac=0.15)
    feature_cols = get_feature_columns()

    print("Training XGBoost volatility forecaster (same setup as full-dataset experiment)...")
    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])

    target_vol = np.exp(train_df["target_next_vol_24h"]).median()
    print(f"Target volatility (training median): {target_vol:.6f}")

    test_daily = test_df.iloc[::24].reset_index(drop=True)
    print(f"\nNon-overlapping test periods: {len(test_daily)} "
          f"(from {len(test_df)} raw hourly test rows)")

    vol_forecast_log = xgb.predict(test_daily[feature_cols])
    vol_forecast = np.exp(vol_forecast_log)
    fwd_returns = test_daily["fwd_log_return_24h"].values

    strategy_returns, position_sizes = compute_strategy_returns(vol_forecast, target_vol, fwd_returns)
    buy_hold_returns = fwd_returns

    print(f"\nPosition size stats: min={position_sizes.min():.2f} "
          f"max={position_sizes.max():.2f} mean={position_sizes.mean():.2f}")

    print("\n=== Portfolio comparison ===")
    strategy_metrics = compute_portfolio_metrics(strategy_returns, "Vol-targeting strategy")
    print()
    buyhold_metrics = compute_portfolio_metrics(buy_hold_returns, "Buy-and-hold BTC")

    results = pd.DataFrame([strategy_metrics, buyhold_metrics])
    results.to_csv("results/vol_targeting_backtest.csv", index=False)
    print("\nSaved to results/vol_targeting_backtest.csv")

    print("\n=== Verdict ===")
    if strategy_metrics["sharpe"] > buyhold_metrics["sharpe"]:
        print(f"Vol-targeting improved risk-adjusted return: Sharpe "
              f"{strategy_metrics['sharpe']:.3f} vs buy-and-hold {buyhold_metrics['sharpe']:.3f}")
    else:
        print(f"Vol-targeting did NOT improve Sharpe in this backtest: "
              f"{strategy_metrics['sharpe']:.3f} vs buy-and-hold {buyhold_metrics['sharpe']:.3f} "
              f"-- report honestly either way.")


if __name__ == "__main__":
    main()
