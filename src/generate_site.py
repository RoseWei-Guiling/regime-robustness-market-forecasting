"""
Generates a static dashboard styled like an Economist data-journalism page:
serif headlines, a red kicker/rule, small-caps labels, sober grey/black
palette with red used only for emphasis. Live BTC price via Binance
WebSocket (client-side, no backend). Trust-score reliability reading and
a 30-day historical chart, reconstructed honestly from real past data.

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

# Economist-style palette: near-black text, warm grey rules, red used only
# for the kicker bar and the single most important number on the page.
RED = "#E3120B"
INK = "#1a1a1a"
GREY = "#6e6e6e"
LIGHT_GREY = "#d7d7d7"
PAPER = "#fbfbf9"

LABEL_COLORS = {"STRONG": "#0b6e4f", "MODERATE": "#b8860b", "WEAK": RED}


def compute_historical_scores(df, feature_cols, xgb, importances, reference, n_days: int):
    # Step back from the latest row so the last point matches today's score.
    daily_df = df.iloc[::-24].head(n_days).iloc[::-1].reset_index(drop=True)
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
        f"<tr><td>{feat.replace('_', ' ')}</td>"
        f"<td class='num'>{row['current_value']:.4f}</td>"
        f"<td class='num'>{row['train_mean']:.4f}</td>"
        f"<td class='num' style=\"color:{RED if abs(row['z_score']) > 1.5 else INK}\">{row['z_score']:+.2f}</td></tr>"
        for feat, row in result["drift_detail"].iterrows()
    )
    history_labels = json.dumps([h["date"] for h in history])
    history_values = json.dumps([h["weighted_abs_z"] for h in history])
    date_str = current_row["open_time"].strftime("%d %b %Y, %H:%M")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Bitcoin volatility | The regime-shift monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="A research tool forecasting BTC volatility with a live model-reliability indicator, built to test how machine-learning models degrade when market regimes shift.">
<meta property="og:title" content="Bitcoin volatility | The regime-shift monitor">
<meta property="og:description" content="Live volatility forecast, honest model-reliability tracking, and a regime-shift diagnosis.">
<meta property="og:type" content="website">
<meta name="twitter:card" content="summary">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,400;0,600;0,700;1,400&family=Source+Sans+3:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {{
    --red: {RED}; --ink: {INK}; --grey: {GREY}; --lgrey: {LIGHT_GREY}; --paper: {PAPER};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Source Serif 4", Georgia, serif;
    max-width: 780px; margin: 0 auto; padding: 0 20px 60px;
    color: var(--ink); background: var(--paper); line-height: 1.5;
  }}
  .kicker-bar {{ height: 6px; background: var(--red); margin: 0 -20px 0; }}
  header {{ padding: 22px 0 18px; border-bottom: 3px solid var(--ink); }}
  .kicker {{
    font-family: "Source Sans 3", sans-serif; font-weight: 700; font-size: 0.72rem;
    letter-spacing: 0.09em; text-transform: uppercase; color: var(--red); margin: 0 0 8px;
  }}
  h1 {{
    font-family: "Source Serif 4", Georgia, serif; font-weight: 700; font-style: normal;
    font-size: 2.15rem; line-height: 1.12; margin: 0 0 10px; letter-spacing: -0.01em;
  }}
  .dek {{
    font-family: "Source Sans 3", sans-serif; font-size: 1.02rem; color: var(--grey);
    font-weight: 400; margin: 0 0 14px; max-width: 640px;
  }}
  .byline {{
    font-family: "Source Sans 3", sans-serif; font-size: 0.78rem; color: var(--grey);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px;
  }}
  .rule {{ border: none; border-top: 1px solid var(--lgrey); margin: 34px 0; }}
  .rule-thick {{ border: none; border-top: 2px solid var(--ink); margin: 40px 0 0; }}

  .standfirst {{
    font-size: 1.32rem; line-height: 1.42; font-weight: 400; margin: 26px 0;
  }}
  .standfirst .drop {{
    font-family: "Source Sans 3", sans-serif; font-weight: 700; font-size: 0.62rem;
    letter-spacing: 0.08em; text-transform: uppercase; color: var(--red);
    display: block; margin-bottom: 6px;
  }}

  .stat-row {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0; margin: 30px 0; }}
  .stat {{ padding: 0 18px; border-left: 1px solid var(--lgrey); }}
  .stat:first-child {{ padding-left: 0; border-left: none; }}
  .stat-label {{
    font-family: "Source Sans 3", sans-serif; font-size: 0.68rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.07em; color: var(--grey); margin-bottom: 6px;
  }}
  .stat-value {{
    font-family: "Source Serif 4", Georgia, serif; font-size: 1.9rem; font-weight: 700;
    line-height: 1.05; color: var(--ink);
  }}
  .stat-value.accent {{ color: var(--red); }}
  .stat-sub {{
    font-family: "Source Sans 3", sans-serif; font-size: 0.76rem; color: var(--grey); margin-top: 4px;
  }}
  .pulse {{
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #0b6e4f; margin-right: 5px; position: relative; top: -1px;
  }}
  .reliability-pill {{
    display: inline-block; font-family: "Source Sans 3", sans-serif; font-weight: 700;
    font-size: 0.76rem; letter-spacing: 0.03em; color: white; background: {color};
    padding: 2px 10px; border-radius: 2px;
  }}

  h2 {{
    font-family: "Source Serif 4", Georgia, serif; font-weight: 700; font-size: 1.4rem;
    margin: 0 0 4px; border-bottom: 2px solid var(--ink); padding-bottom: 8px;
  }}
  .section-note {{
    font-family: "Source Sans 3", sans-serif; font-size: 0.82rem; color: var(--grey);
    margin: 8px 0 20px;
  }}

  .box {{
    background: #fff; border: 1px solid var(--lgrey); border-left: 4px solid var(--ink);
    padding: 18px 22px; margin: 24px 0; font-family: "Source Sans 3", sans-serif; font-size: 0.9rem;
  }}
  .box-title {{
    font-weight: 700; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
    margin-bottom: 8px; color: var(--ink);
  }}
  .box p {{ margin: 0 0 8px; color: #333; }}
  .box p:last-child {{ margin-bottom: 0; }}

  table {{
    border-collapse: collapse; width: 100%; margin: 8px 0 4px;
    font-family: "Source Sans 3", sans-serif; font-size: 0.85rem;
  }}
  th {{
    text-align: left; font-weight: 600; font-size: 0.68rem; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--grey); padding: 8px 10px; border-bottom: 2px solid var(--ink);
  }}
  td {{ padding: 7px 10px; border-bottom: 1px solid var(--lgrey); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:hover td {{ background: #f4f4f2; }}

  canvas {{ max-height: 230px; margin-top: 10px; }}

  footer {{
    margin-top: 50px; padding-top: 18px; border-top: 1px solid var(--lgrey);
    font-family: "Source Sans 3", sans-serif; font-size: 0.76rem; color: var(--grey); line-height: 1.6;
  }}
  a {{ color: var(--ink); }}

  @media (max-width: 640px) {{
    h1 {{ font-size: 1.6rem; }}
    .stat-row {{ grid-template-columns: 1fr; gap: 18px; }}
    .stat {{ border-left: none; padding-left: 0; border-top: 1px solid var(--lgrey); padding-top: 14px; }}
    .stat:first-child {{ border-top: none; padding-top: 0; }}
  }}
</style>
</head>
<body>
  <div class="kicker-bar"></div>
  <header>
    <p class="kicker">Market monitor &middot; Bitcoin</p>
    <h1>Volatility, and how much to trust the forecast</h1>
    <p class="dek">A live statistical read on Bitcoin's near-term volatility, paired with an honest indicator of whether current market conditions still resemble the ones the model was built on.</p>
    <div class="byline">
      <span>Data to {date_str} &middot; updated {generated_at}</span>
      <span>Research note, not investment advice</span>
    </div>
  </header>

  <div class="standfirst">
    <span class="drop">The headline number</span>
    Bitcoin's hourly realised volatility over the next 24 hours is forecast at
    <strong>{forecast_vol:.4f}</strong>, produced by a gradient-boosted model trained on three years
    of hourly market data. The model's reliability, judged only by how closely
    today's market resembles its training conditions, is rated
    <span class="reliability-pill">{result['label']}</span>.
  </div>

  <div class="stat-row">
    <div class="stat">
      <div class="stat-label">Bitcoin price</div>
      <div class="stat-value" id="livePrice">&mdash;</div>
      <div class="stat-sub"><span class="pulse" id="liveDot" style="display:none;"></span><span id="liveStatus">connecting&hellip;</span></div>
    </div>
    <div class="stat">
      <div class="stat-label">24h volatility forecast</div>
      <div class="stat-value accent">{forecast_vol:.4f}</div>
      <div class="stat-sub">hourly volatility over the next 24h, model output</div>
    </div>
    <div class="stat">
      <div class="stat-label">Model reliability</div>
      <div class="stat-value">{result['weighted_abs_z']:.2f}<span style="font-size:1rem;color:var(--grey);"> &sigma;</span></div>
      <div class="stat-sub">weighted drift from training conditions</div>
    </div>
  </div>

  <div class="box">
    <div class="box-title">What this is &mdash; and is not</div>
    <p>This page reports a statistical volatility forecast and a measure of how similar current
    market conditions are to the data the model was trained on. The live Bitcoin price is shown
    for context only.</p>
    <p><strong>This is not a price prediction, a trading signal, or investment advice.</strong>
    Nothing here suggests buying, selling, or taking any market action.</p>
  </div>

  <hr class="rule-thick">

  <h2>Reliability, day by day</h2>
  <p class="section-note">Weighted average distributional drift between live market data and the training reference, last {HISTORY_DAYS} days. Reconstructed from real historical data, not simulated.</p>
  <canvas id="historyChart"></canvas>

  <hr class="rule">

  <h2>What is driving today's reading</h2>
  <p class="section-note">Each feature's current value against its training-period average, in standard deviations. Rows are sorted by contribution to today's reliability score, which also weighs how much the model relies on each feature.</p>
  <table>
    <tr><th>Feature</th><th class="num">Current</th><th class="num">Training avg.</th><th class="num">Std devs from avg.</th></tr>
    {drift_rows}
  </table>

  <footer>
    Methodology, validation approach and full write-up: source repository on GitHub. This
    page is regenerated daily, refitting the same model setup on updated data; its
    wording does not adapt based on how the forecast subsequently performs. Live price feed
    via Binance's public WebSocket API, connected directly from your browser &mdash; no data
    passes through a server. Historical data:
    <a href="https://data.binance.vision">Binance Vision</a>,
    <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>,
    modified (derived features and forecasts). Not endorsed by Binance.
  </footer>

  <script>
    const gridColor = "{LIGHT_GREY}";
    const ctx = document.getElementById('historyChart');
    new Chart(ctx, {{
      type: 'line',
      data: {{
        labels: {history_labels},
        datasets: [{{
          label: 'Drift from training (σ)',
          data: {history_values},
          borderColor: "{RED}",
          backgroundColor: "rgba(227,18,11,0.06)",
          borderWidth: 2,
          pointRadius: 0,
          fill: true,
          tension: 0.15,
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
          y: {{ beginAtZero: true, grid: {{ color: gridColor }}, ticks: {{ font: {{ family: "'Source Sans 3', sans-serif" }} }} }},
          x: {{ grid: {{ display: false }}, ticks: {{ font: {{ family: "'Source Sans 3', sans-serif" }}, maxTicksLimit: 8 }} }}
        }}
      }}
    }});

    (function() {{
      const priceEl = document.getElementById('livePrice');
      const statusEl = document.getElementById('liveStatus');
      const dotEl = document.getElementById('liveDot');
      let lastPrice = null;

      function connect() {{
        const ws = new WebSocket('wss://data-stream.binance.vision/ws/btcusdt@trade');

        ws.onopen = () => {{
          statusEl.textContent = 'live';
          dotEl.style.display = 'inline-block';
        }};

        ws.onmessage = (event) => {{
          const data = JSON.parse(event.data);
          const price = parseFloat(data.p);
          priceEl.textContent = '$' + price.toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
          if (lastPrice !== null) {{
            priceEl.style.color = price >= lastPrice ? '#0b6e4f' : "{RED}";
          }}
          lastPrice = price;
        }};

        ws.onerror = () => {{
          statusEl.textContent = 'connection error';
          dotEl.style.display = 'none';
        }};

        ws.onclose = () => {{
          statusEl.textContent = 'reconnecting…';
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
