"""
Day 2: Regime definition.

Computes rolling realized volatility on BTCUSDT hourly data, plots it across
the full history, and surfaces candidate calm/stress windows based on
volatility percentiles. Inspect the plot and the printed candidates, then
lock in your final regime windows.

Usage:
    python -m src.regime_analysis
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


ROLLING_WINDOW_HOURS = 24 * 7  # 1-week rolling window for realized volatility
CALM_PERCENTILE = 0.25
STRESS_PERCENTILE = 0.85     # slightly less extreme than 90th, catches broader elevated periods
MIN_WINDOW_DAYS_STRESS = 10  # crypto vol spikes are short — don't demand 30 days
MIN_WINDOW_DAYS_CALM = 30    # calm periods can stay longer, keep this one

# Final regime windows, chosen from the candidates surfaced above.
# Calm: quietest sustained stretch in the series (pre-rally, mid-2023).
# Stress: sharp, unambiguous volatility spike, chronologically after the
# calm window so the experiment trains on the past and tests on the future.
CALM_WINDOW = ("2023-07-17", "2023-08-17")
STRESS_WINDOW = ("2025-03-01", "2025-03-17")


def load_processed(symbol: str, interval: str = "1h") -> pd.DataFrame:
    df = pd.read_csv(f"data/processed/{symbol}_{interval}.csv", parse_dates=["open_time"])
    return df.sort_values("open_time").reset_index(drop=True)


def compute_realized_vol(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["realized_vol"] = df["log_return"].rolling(ROLLING_WINDOW_HOURS).std()
    return df


def find_candidate_windows(df: pd.DataFrame) -> None:
    vol = df["realized_vol"].dropna()
    calm_thresh = vol.quantile(CALM_PERCENTILE)
    stress_thresh = vol.quantile(STRESS_PERCENTILE)

    print(f"\nRealized volatility (rolling {ROLLING_WINDOW_HOURS}h) percentiles:")
    print(f"  Calm threshold   (<{CALM_PERCENTILE:.0%}ile): {calm_thresh:.6f}")
    print(f"  Stress threshold (>{STRESS_PERCENTILE:.0%}ile): {stress_thresh:.6f}")

    df["regime_flag"] = "mid"
    df.loc[df["realized_vol"] < calm_thresh, "regime_flag"] = "calm"
    df.loc[df["realized_vol"] > stress_thresh, "regime_flag"] = "stress"

    min_days = {"calm": MIN_WINDOW_DAYS_CALM, "stress": MIN_WINDOW_DAYS_STRESS}

    for label in ["calm", "stress"]:
        subset = df[df["regime_flag"] == label]
        if subset.empty:
            continue
        subset = subset.copy()
        subset["gap"] = subset["open_time"].diff() > pd.Timedelta(hours=2)
        subset["group"] = subset["gap"].cumsum()
        print(f"\nTop contiguous '{label}' windows (>= {min_days[label]} days):")
        found = False
        for _, grp in subset.groupby("group"):
            span_days = (grp["open_time"].iloc[-1] - grp["open_time"].iloc[0]).days
            if span_days >= min_days[label]:
                found = True
                print(f"  {grp['open_time'].iloc[0].date()} -> {grp['open_time'].iloc[-1].date()}  ({span_days} days)")
        if not found:
            print(f"  (none found >= {min_days[label]} days)")

def plot_price_and_vol(df: pd.DataFrame, symbol: str, out_path: str = None):
    if out_path is None:
        out_path = f"results/{symbol}_vol_calm{int(CALM_PERCENTILE*100)}_stress{int(STRESS_PERCENTILE*100)}.png"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(df["open_time"], df["close"], color="steelblue", linewidth=0.8)
    ax1.set_ylabel(f"{symbol} close price")
    ax1.set_title(f"{symbol} price and rolling realized volatility")

    ax2.plot(df["open_time"], df["realized_vol"], color="firebrick", linewidth=0.8)
    ax2.set_ylabel(f"Realized vol ({ROLLING_WINDOW_HOURS}h rolling std of log returns)")
    ax2.set_xlabel("Date")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")

def main():
    df = load_processed("BTCUSDT")
    df = compute_realized_vol(df)
    find_candidate_windows(df)
    plot_price_and_vol(df, "BTCUSDT")


if __name__ == "__main__":
    main()
