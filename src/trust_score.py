"""
Forecast reliability / trust-score engine (research & analytics tool).

Framing note: this tool reports how statistically similar CURRENT market
conditions are to the data a model was trained on. It is a diagnostic
signal about the model's applicability, NOT a trading signal, price
prediction, or investment recommendation.

Methodology: extends the Day 8 diagnosis (src/diagnose_degradation.py)
from a one-off historical analysis into a live, repeatable check --
comparing the most recent feature values against the training
distribution, weighted by how much the model actually relies on each
feature (XGBoost feature importances).

Usage:
    python -m src.trust_score
"""

import numpy as np
import pandas as pd

from src.train_volatility_full import build_full_dataset
from src.models.baseline import fit_xgboost_baseline
from src.features import get_feature_columns
from src.validation import walk_forward_split

STRONG_THRESHOLD = 1.5
MODERATE_THRESHOLD = 3.0


def compute_reference_distribution(train_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": feature_cols,
        "train_mean": [train_df[c].mean() for c in feature_cols],
        "train_std": [train_df[c].std() for c in feature_cols],
    }).set_index("feature")


def compute_live_drift(current_row: pd.Series, reference: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    rows = []
    for col in feature_cols:
        current_val = current_row[col]
        mean = reference.loc[col, "train_mean"]
        std = reference.loc[col, "train_std"]
        z = (current_val - mean) / std if std > 0 else np.nan
        rows.append({"feature": col, "current_value": current_val, "train_mean": mean, "z_score": z})
    return pd.DataFrame(rows).set_index("feature")


def compute_trust_score(drift_df: pd.DataFrame, feature_importances: pd.Series) -> dict:
    drift_df = drift_df.copy()
    drift_df["importance"] = feature_importances
    drift_df["abs_z"] = drift_df["z_score"].abs()
    drift_df["risk_contribution"] = drift_df["importance"] * drift_df["abs_z"]

    weighted_abs_z = (drift_df["importance"] * drift_df["abs_z"]).sum() / drift_df["importance"].sum()

    if weighted_abs_z < STRONG_THRESHOLD:
        label = "STRONG"
        message = "Current market conditions statistically resemble the model's training data."
    elif weighted_abs_z < MODERATE_THRESHOLD:
        label = "MODERATE"
        message = "Some drift from training conditions detected -- treat forecasts with added caution."
    else:
        label = "WEAK"
        message = "Substantial drift from training conditions -- forecasts may be extrapolating outside validated territory."

    return {
        "weighted_abs_z": weighted_abs_z,
        "label": label,
        "message": message,
        "drift_detail": drift_df.sort_values("risk_contribution", ascending=False),
    }


def main():
    df = build_full_dataset("BTCUSDT", include_unlabeled=True)
    feature_cols = get_feature_columns()

    labeled_df = df.dropna(subset=["target_next_vol_24h"]).reset_index(drop=True)
    train_df, val_df, test_df = walk_forward_split(labeled_df, train_frac=0.7, val_frac=0.15)

    print("Training reference model (XGBoost, same setup as full-dataset volatility experiment)...")
    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
    importances = pd.Series(xgb.feature_importances_, index=feature_cols)

    reference = compute_reference_distribution(train_df, feature_cols)

    current_row = df.iloc[-1]
    print(f"\nEvaluating reliability as of: {current_row['open_time']}")

    drift_df = compute_live_drift(current_row, reference, feature_cols)
    result = compute_trust_score(drift_df, importances)

    print("\n=== Model Observation ===")
    print(f"Reliability: {result['label']}")
    print(f"Weighted average drift: {result['weighted_abs_z']:.2f} training-std")
    print(f"{result['message']}")

    print("\n=== Feature drift detail (sorted by risk contribution) ===")
    print(result["drift_detail"][["current_value", "train_mean", "z_score", "importance", "risk_contribution"]]
          .to_string())

    result["drift_detail"].to_csv("results/trust_score_latest.csv")
    print("\nSaved to results/trust_score_latest.csv")

    print("\n--- Framing reminder ---")
    print("This is a diagnostic signal about MODEL APPLICABILITY, not a price")
    print("prediction or trading recommendation. It reports statistical similarity")
    print("to training data only.")


if __name__ == "__main__":
    main()
