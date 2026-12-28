"""
Generates one combined, polished summary chart (volatility forecast large
on the left, R^2 comparison top-right, regime accuracy bottom-right).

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

COLOR_ACTUAL = "#24292f"
COLOR_FORECAST = "#0969da"
COLOR_POSITIVE = "#0969da"
COLOR_NEGATIVE = "#cf222e"
COLOR_RIDGE = "#0969da"
COLOR_XGB = "#fb8500"
COLOR_MLPLOB = "#2da44e"
COLOR_GRID = "#e8ecef"
COLOR_TEXT = "#24292f"
COLOR_MUTED = "#57606a"


def style_axis(ax, title):
    ax.set_title(title, fontsize=13, fontweight="600", color=COLOR_TEXT, pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLOR_MUTED)
    ax.spines["bottom"].set_color(COLOR_MUTED)
    ax.tick_params(colors=COLOR_MUTED, labelsize=9)
    ax.yaxis.grid(True, color=COLOR_GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(COLOR_MUTED)
    ax.yaxis.label.set_color(COLOR_MUTED)


def main():
    plt.rcParams["font.family"] = "sans-serif"
    fig = plt.figure(figsize=(18, 11), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.9, 1], hspace=0.45, wspace=0.25,
                            left=0.06, right=0.97, top=0.93, bottom=0.08)

    ax_vol = fig.add_subplot(gs[:, 0])
    ax_r2 = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, 1])

    fig.suptitle("Regime Robustness in Market Forecasting — Summary",
                 fontsize=16, fontweight="700", color=COLOR_TEXT, x=0.06, ha="left", y=0.985)

    # --- Left: Forecast vs actual ---
    df3 = build_full_dataset("BTCUSDT")
    feature_cols = get_feature_columns()
    train_df, val_df, test_df = walk_forward_split(df3, train_frac=0.7, val_frac=0.15)
    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
    preds = np.exp(xgb.predict(test_df[feature_cols]))
    actual = np.exp(test_df["target_next_vol_24h"])

    ax_vol.fill_between(test_df["open_time"], actual, color=COLOR_ACTUAL, alpha=0.06, zorder=1)
    ax_vol.plot(test_df["open_time"], actual, label="Actual volatility",
                color=COLOR_ACTUAL, linewidth=1.1, alpha=0.75, zorder=2)
    ax_vol.plot(test_df["open_time"], preds, label="XGBoost forecast",
                color=COLOR_FORECAST, linewidth=1.3, zorder=3)
    ax_vol.set_ylabel("24h realized volatility")
    style_axis(ax_vol, "XGBoost Volatility Forecast vs. Actual (held-out test period)")
    legend = ax_vol.legend(frameon=False, fontsize=10, loc="upper right")
    for text in legend.get_texts():
        text.set_color(COLOR_MUTED)

    # --- Top right: R^2 comparison ---
    df1 = pd.read_csv(f"{RESULTS_DIR}/volatility_full_dataset_results.csv").set_index("model")
    colors = [COLOR_POSITIVE if v >= 0 else COLOR_NEGATIVE for v in df1["r2"]]
    bars = ax_r2.bar(df1.index, df1["r2"], color=colors, width=0.55, zorder=3,
                       edgecolor="white", linewidth=0.5)
    ax_r2.axhline(0, color=COLOR_MUTED, linewidth=1, zorder=2)
    ax_r2.set_ylabel("Out-of-sample R²")
    style_axis(ax_r2, "R² by Model (full dataset)")
    for bar, val in zip(bars, df1["r2"]):
        ax_r2.annotate(f"{val:.3f}", (bar.get_x() + bar.get_width() / 2, val),
                        ha="center", va="bottom" if val >= 0 else "top",
                        fontsize=10, fontweight="600", color=COLOR_TEXT,
                        xytext=(0, 4 if val >= 0 else -4), textcoords="offset points")

    # --- Bottom right: Directional accuracy across regimes ---
    df2 = pd.read_csv(f"{RESULTS_DIR}/regime_experiment_results.csv")
    model_colors = {"ridge": COLOR_RIDGE, "xgb": COLOR_XGB, "mlplob": COLOR_MLPLOB}
    labels = [w.split(" -> ")[0] for w in df2["window"]]
    x = np.arange(len(df2))
    width = 0.25
    for i, (model, color) in enumerate(model_colors.items()):
        ax_acc.bar(x + (i - 1) * width, df2[f"{model}_diracc"] * 100, width,
                   label=model.upper(), color=color, zorder=3, edgecolor="white", linewidth=0.4)
    ax_acc.axhline(50, color=COLOR_MUTED, linewidth=1, linestyle="--", zorder=2, label="Chance")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(labels, fontsize=8, rotation=25, ha="right", color=COLOR_MUTED)
    ax_acc.set_ylabel("Directional Accuracy (%)")
    style_axis(ax_acc, "Accuracy Across Regimes")
    legend2 = ax_acc.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    for text in legend2.get_texts():
        text.set_color(COLOR_MUTED)

    out = f"{RESULTS_DIR}/summary_charts.png"
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
