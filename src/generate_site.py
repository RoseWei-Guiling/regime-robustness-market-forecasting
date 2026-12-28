"""
Generates a static dashboard: live BTC price (via Binance WebSocket,
client-side, no backend needed), current volatility forecast, trust-score
reliability reading, and a genuine 30-day historical trust-score chart.

No frontend framework -- plain HTML/CSS/JS plus Chart.js via CDN. Served
for free via GitHub Pages.

Usage:
    python -m src.generate_site
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.trust_score import (
    build_full_dataset, fit_xgboost_baseline, get_feature_columns,
    walk_forward_split, compute_reference_distribution, compute_live_drift,
    compute_trust_score,
)

OUTPUT_PATH = Path("docs/index.html")
HISTORY_DAYS = 30

LABEL_COLORS = {"STRONG": "#1a7f37", "MODERATE": "#9a6700", "WEAK": "#cf222e"}


def compute_historical_scores(df, feature_cols, xgb, importances, reference, n_days: int):
    daily_df = df.iloc[::24].tail(n_days).reset_index(drop=True)
    history = []
    for _, row in daily_df.iterrows():
        drift_df = compute_live_drift(row, reference, feature_cols)
        result = compute_trust_score(drift_df, importances)
        history.append({
            "date": row["open_time"].strftime("%Y-%m-%d"),
            "weighted_abs_z": round(result["weighted_abs_z"], 3),
            "label": result["label"],
        })
    return history


def render_html(result: dict, current_row, forecast_vol: float, history: list, generated_at: str) -> str:
    color = LABEL_COLORS[result["label"]]
    drift_rows = "".join(
        f"<tr><td>{feat}</td><td>{row['current_value']:.4f}</td>"
        f"<td>{row['train_mean']:.4f}</td><td>{row['z_score']:+.2f}</td></tr>"
        for feat, row in result["drift_detail"].iterrows()
    )
    history_labels = json.dumps([h["date"] for h in history])
    history_values = json.dumps([h["weighted_abs_z"] for h in history])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>BTC Volatility Forecast &amp; Model Reliability</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          max-width: 860px; margin: 0 auto; padding: 32px 16px; color: #1f2328; background: #ffffff; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 4px; }}
  .meta {{ color: #656d76; font-size: 0.85rem; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .card {{ border: 1px solid #d0d7de; border-radius: 10px; padding: 18px 20px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: #656d76; }}
  .card .value {{ font-size: 1.6rem; font-weight: 600; }}
  .label {{ display: inline-block; padding: 3px 10px; border-radius: 6px; color: white; font-weight: 600; font-size: 0.85rem; background: {color}; }}
  .disclaimer {{ background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 8px; padding: 14px 18px; font-size: 0.88rem; margin: 24px 0; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 0.85rem; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #eaeef2; }}
  th {{ background: #f6f8fa; }}
  h2 {{ font-size: 1.05rem; margin-top: 32px; }}
  canvas {{ max-height: 220px; }}
  footer {{ margin-top: 40px; color: #656d76; font-size: 0.8rem; border-top: 1px solid #eaeef2; padding-top: 16px; }}
  .live-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #1a7f37; margin-right: 6px; }}
</style>
</head>
<body>
  <h1>BTC Volatility Forecast &amp; Model Reliability</h1>
  <p class="meta">Data as of {current_row['open_time']} &middot; Page generated {generated_at}</p>

  <div class="cards">
    <div class="card">
      <h3>BTC Price (live)</h3>
      <div class="value" id="livePrice">&mdash;</div>
      <div class="meta"><span class="live-dot" id="liveDot" style="display:none;"></span><span id="liveStatus">connecting&hellip;</span></div>
    </div>
    <div class="card">
      <h3>Next-24h Volatility Forecast</h3>
      <div class="value">{forecast_vol:.4f}</div>
    </div>
    <div class="card">
      <h3>Model Reliability</h3>
      <div class="value"><span class="label">{result['label']}</span></div>
    </div>
  </div>

  <p>{result['message']}</p>
  <p class="meta">Weighted average drift from training conditions: {result['weighted_abs_z']:.2f} standard deviations</p>

  <div class="disclaimer">
    <strong>What this is:</strong> a research tool reporting a statistical volatility
    forecast and how similar current BTC market conditions are to the data the
    underlying model was trained on. Live price is shown for context only.
    <strong>What this is not:</strong> a price prediction, trading signal, or
    investment recommendation. Nothing on this page is advice to buy, sell, or
    take any market action.
  </div>

  <h2>Reliability, last {HISTORY_DAYS} days</h2>
  <canvas id="historyChart"></canvas>

  <h2>Feature drift detail (today)</h2>
  <table>
    <tr><th>Feature</th><th>Current</th><th>Training avg</th><th>Std devs from training</th></tr>
    {drift_rows}
  </table>

  <footer>
    Methodology and full analysis: source repository on GitHub. This page is
    regenerated daily, refitting the same model setup on updated data; it does
    not adapt its message based on how the forecast turns out. Live price feed
    via Binance public WebSocket API, connected directly from your browser.
    Historical data: <a href="https://data.binance.vision">Binance Vision</a>,
    <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>,
    modified (derived features and forecasts). Not endorsed by Binance.
  </footer>

  <script>
    new Chart(document.getElementById('historyChart'), {{
      type: 'line',
      data: {{
        labels: {history_labels},
        datasets: [{{
          label: 'Drift from training (std devs)',
          data: {history_values},
          borderColor: '#0969da',
          backgroundColor: 'rgba(9,105,218,0.08)',
          fill: true,
          tension: 0.25,
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{ y: {{ beginAtZero: true }} }}
      }}
    }});

    // Live BTC price via Binance's public WebSocket -- connects directly
    // from the browser, no backend required. Updates on every trade tick.
    (function() {{
      const priceEl = document.getElementById('livePrice');
      const statusEl = document.getElementById('liveStatus');
      const dotEl = document.getElementById('liveDot');
      let lastPrice = null;

      function connect() {{
        const ws = new WebSocket('wss://stream.binance.com:9443/ws/btcusdt@trade');

        ws.onopen = () => {{
          statusEl.textContent = 'live';
          dotEl.style.display = 'inline-block';
        }};

        ws.onmessage = (event) => {{
          const data = JSON.parse(event.data);
          const price = parseFloat(data.p);
          priceEl.textContent = '$' + price.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
          if (lastPrice !== null) {{
            priceEl.style.color = price >= lastPrice ? '#1a7f37' : '#cf222e';
          }}
          lastPrice = price;
        }};

        ws.onerror = () => {{
          statusEl.textContent = 'connection error';
          dotEl.style.display = 'none';
        }};

        ws.onclose = () => {{
          statusEl.textContent = 'reconnecting\u2026';
          dotEl.style.display = 'none';
          setTimeout(connect, 3000);
        }};
      }}

      connect();
    }})();
  </script>
</body>
</html>
"""


def main():
    df = build_full_dataset("BTCUSDT", include_unlabeled=True)
    feature_cols = get_feature_columns()
    labeled_df = df.dropna(subset=["target_next_vol_24h"]).reset_index(drop=True)
    train_df, val_df, test_df = walk_forward_split(labeled_df, train_frac=0.7, val_frac=0.15)

    xgb = fit_xgboost_baseline(train_df[feature_cols], train_df["target_next_vol_24h"])
    importances = pd.Series(xgb.feature_importances_, index=feature_cols)
    reference = compute_reference_distribution(train_df, feature_cols)

    current_row = df.iloc[-1]
    forecast_vol = np.exp(xgb.predict(df[feature_cols].iloc[[-1]])[0])

    drift_df = compute_live_drift(current_row, reference, feature_cols)
    result = compute_trust_score(drift_df, importances)

    history = compute_historical_scores(df, feature_cols, xgb, importances, reference, HISTORY_DAYS)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    html = render_html(result, current_row, forecast_vol, history, generated_at)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
