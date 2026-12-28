"""
Phase 1: daily forecast logging.

Appends ONE row per day to a running log: the forecast made that day, the
trust-score reading, and (once 24h have passed) the realized outcome for
that day's forecast. This is the actual "day 1" of a live track record --
everything else (scheduling, dashboard) depends on this file existing and
growing daily.

Usage:
    python -m src.log_daily_forecast
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.trust_score import (
    build_full_dataset, fit_xgboost_baseline, get_feature_columns,
    walk_forward_split, compute_reference_distribution, compute_live_drift,
    compute_trust_score,
)

LOG_PATH = Path("data/forecast_log.csv")
LOG_COLUMNS = [
    "date", "forecast_made_at", "forecast_vol_24h", "trust_label",
    "trust_weighted_abs_z", "actual_vol_24h", "abs_error",
]


def load_log() -> pd.DataFrame:
    if LOG_PATH.exists():
        return pd.read_csv(LOG_PATH, parse_dates=["date", "forecast_made_at"])
    return pd.DataFrame(columns=LOG_COLUMNS)


def main():
    df = build_full_dataset("BTCUSDT", include_unlabeled=True)
    feature_cols = get_feature_columns()
    labeled_df = df.dropna(subset=["target_next_vol_24h"]).reset_index(drop=True)
    train_df, val_df, test_df = walk_forward_split(labeled_df, train_frac=0.7, val_frac=0.15)

    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
    importances = pd.Series(xgb.feature_importances_, index=feature_cols)
    reference = compute_reference_distribution(train_df, feature_cols)

    current_row = df.iloc[-1]
    forecast_vol = float(np.exp(xgb.predict(df[feature_cols].iloc[[-1]])[0]))

    drift_df = compute_live_drift(current_row, reference, feature_cols)
    result = compute_trust_score(drift_df, importances)

    log = load_log()

    updated = 0
    for idx, row in log[log["actual_vol_24h"].isna()].iterrows():
        forecast_time = row["forecast_made_at"]
        match = df[df["open_time"] == forecast_time]
        if not match.empty and pd.notna(match.iloc[0]["target_next_vol_24h"]):
            actual = float(np.exp(match.iloc[0]["target_next_vol_24h"]))
            log.at[idx, "actual_vol_24h"] = actual
            log.at[idx, "abs_error"] = abs(actual - row["forecast_vol_24h"])
            updated += 1
    if updated:
        print(f"Filled in {updated} realized outcome(s) for past forecasts")

    today_str = current_row["open_time"].strftime("%Y-%m-%d")
    if not log.empty and (log["date"].dt.strftime("%Y-%m-%d") == today_str).any():
        print(f"Already logged a forecast for {today_str}, skipping new entry")
    else:
        new_row = {
            "date": current_row["open_time"],
            "forecast_made_at": current_row["open_time"],
            "forecast_vol_24h": forecast_vol,
            "trust_label": result["label"],
            "trust_weighted_abs_z": result["weighted_abs_z"],
            "actual_vol_24h": np.nan,
            "abs_error": np.nan,
        }
        log = pd.concat([log, pd.DataFrame([new_row])], ignore_index=True)
        print(f"Logged new forecast for {today_str}: vol={forecast_vol:.4f}, trust={result['label']}")

    log = log.sort_values("date").reset_index(drop=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG_PATH, index=False)
    print(f"Log now has {len(log)} rows, saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
