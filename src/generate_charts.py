"""
Generates one combined summary chart (volatility forecast large on the
left, R^2 comparison top-right, regime accuracy bottom-right).

Usage:
    python -m src.generate_charts
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train_volatility_full import build_full_dataset
from src.models.baseline import fit_xgboost_baseline
from src.features import get_feature_columns
from src.validation import walk_forward_split

RESULTS_DIR = "results"


def main():
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1], hspace=0.35, wspace=0.25)

    ax_vol = fig.add_subplot(gs[:, 0])
    ax_r2 = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, 1])

    # --- Left: Forecast vs actual (tall) ---
    df3 = build_full_dataset("BTCUSDT")
    feature_cols = get_feature_columns()
    train_df, val_df, test_df = walk_forward_split(df3, train_frac=0.7, val_frac=0.15)
    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
    preds = np.exp(xgb.predict(test_df[feature_cols]))
    actual = np.exp(test_df["target_next_vol_24h"])
    ax_vol.plot(test_df["open_time"], actual, label="Actual volatility", color="#656d76", linewidth=0.9)
    ax_vol.plot(test_df["open_time"], preds, label="XGBoost forecast", color="#0969da", linewidth=0.9, alpha=0.85)
    ax_vol.set_ylabel("24h realized volatility")
    ax_vol.set_title("XGBoost Volatility Forecast vs. Actual (held-out test period)")
    ax_vol.legend()

    # --- Top right: R^2 comparison ---
    df1 = pd.read_csv(f"{RESULTS_DIR}/volatility_full_dataset_results.csv").set_index("model")
    colors = ["#0969da" if v >= 0 else "#cf222e" for v in df1["r2"]]
    bars = ax_r2.bar(df1.index, df1["r2"], color=colors)
    ax_r2.axhline(0, color="black", linewidth=0.8)
    ax_r2.set_ylabel("Out-of-sample R²")
    ax_r2.set_title("R² by Model (full dataset)")
    for bar, val in zip(bars, df1["r2"]):
        ax_r2.annotate(f"{val:.3f}", (bar.get_x() + bar.get_width() / 2, val),
                        ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

    # --- Bottom right: Directional accuracy across regimes ---
    df2 = pd.read_csv(f"{RESULTS_DIR}/regime_experiment_results.csv")
    models = ["ridge", "xgb", "mlplob"]
    labels = [w.split(" -> ")[0] for w in df2["window"]]
    x = np.arange(len(df2))
    width = 0.25
    for i, model in enumerate(models):
        ax_acc.bar(x + (i - 1) * width, df2[f"{model}_diracc"] * 100, width, label=model.upper())
    ax_acc.axhline(50, color="black", linewidth=0.8, linestyle="--", label="Chance")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
    ax_acc.set_ylabel("Directional Accuracy (%)")
    ax_acc.set_title("Accuracy Across Regimes")
    ax_acc.legend(fontsize=8)

    plt.tight_layout()
    out = f"{RESULTS_DIR}/summary_charts.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
