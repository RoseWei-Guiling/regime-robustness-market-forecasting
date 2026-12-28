"""
Fetch and cache OHLCV klines from Binance's public data archive
(https://data.binance.vision) for historical backfill, and from Binance's
live REST API (https://data-api.binance.vision) for recent/current data not yet
available in the monthly archive.

Downloads monthly kline zip files (or live API pages), extracts, MERGES
with any existing processed CSV (never overwrites), and saves a single
clean, deduplicated, chronologically sorted CSV per symbol.

Usage:
    # Historical backfill (monthly archive):
    python -m src.data_loader --symbol BTCUSDT --interval 1h --start 2023-01 --end 2026-08

    # Recent/live catch-up (REST API, works for the current in-progress month):
    python -m src.data_loader --symbol BTCUSDT --interval 1h --live
"""

import argparse
import io
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
# Market-data-only host: same klines as api.binance.com, which refuses some
# regions (including US-hosted CI runners).
LIVE_API_URL = "https://data-api.binance.vision/api/v3/klines"

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "num_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]

INTERVAL_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000,
    "4h": 14_400_000, "1d": 86_400_000,
}


def month_range(start: str, end: str):
    start_dt = datetime.strptime(start, "%Y-%m")
    end_dt = datetime.strptime(end, "%Y-%m")
    year, month = start_dt.year, start_dt.month
    while (year, month) <= (end_dt.year, end_dt.month):
        yield f"{year:04d}-{month:02d}"
        month += 1
        if month > 12:
            month = 1
            year += 1


def download_month(symbol: str, interval: str, year_month: str, raw_dir: Path):
    filename = f"{symbol}-{interval}-{year_month}.zip"
    url = f"{BASE_URL}/{symbol}/{interval}/{filename}"

    resp = requests.get(url, timeout=30)
    if resp.status_code == 404:
        print(f"  [skip] {year_month}: not available (status 404)")
        return None
    resp.raise_for_status()  # any other failure would leave a silent gap

    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / filename).write_bytes(resp.content)

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, header=None, names=KLINE_COLUMNS)

    sample = df["open_time"].iloc[0]
    if sample > 10**14:
        df["open_time"] = df["open_time"] // 1000
        df["close_time"] = df["close_time"] // 1000

    print(f"  [ok]   {year_month}: {len(df)} rows")
    return df


def fetch_recent_klines(symbol: str, interval: str, start_time_ms: int) -> pd.DataFrame:
    all_rows = []
    cursor = start_time_ms
    interval_ms = INTERVAL_MS[interval]

    while True:
        params = {"symbol": symbol, "interval": interval, "startTime": cursor, "limit": 1000}
        resp = requests.get(LIVE_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json()

        if not batch:
            break

        all_rows.extend(batch)
        last_open_time = batch[-1][0]
        cursor = last_open_time + interval_ms

        print(f"  [live] fetched {len(batch)} candles, up to "
              f"{datetime.fromtimestamp(last_open_time / 1000, tz=timezone.utc)}")

        if len(batch) < 1000:
            break
        time.sleep(0.2)

    if not all_rows:
        return pd.DataFrame(columns=KLINE_COLUMNS)

    df = pd.DataFrame(all_rows, columns=KLINE_COLUMNS)
    return drop_unclosed(df, int(time.time() * 1000))


def drop_unclosed(df: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    """Drop the in-progress candle, whose values are still changing."""
    return df[df["close_time"] < now_ms].reset_index(drop=True)


def merge_and_save(new_df: pd.DataFrame, out_file: Path) -> pd.DataFrame:
    new_df = new_df.copy()
    new_df["open_time"] = pd.to_datetime(new_df["open_time"], unit="ms")
    new_df["close_time"] = pd.to_datetime(new_df["close_time"], unit="ms")
    new_df = new_df[["open_time", "open", "high", "low", "close", "volume",
                      "close_time", "num_trades"]]

    if out_file.exists():
        existing = pd.read_csv(out_file, parse_dates=["open_time", "close_time"])
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    # Stable sort + keep="last": newly downloaded rows replace saved ones.
    combined = (combined.sort_values("open_time", kind="stable")
                .drop_duplicates(subset="open_time", keep="last")
                .reset_index(drop=True))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_file, index=False)
    print(f"Saved {len(combined)} total rows to {out_file} "
          f"({len(new_df)} new rows merged in)")
    return combined


def download_klines(symbol: str, interval: str, start_month: str, end_month: str,
                     raw_dir: str = "data/raw", processed_dir: str = "data/processed") -> pd.DataFrame:
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)

    print(f"Downloading {symbol} {interval} klines from {start_month} to {end_month}...")
    frames = []
    for ym in month_range(start_month, end_month):
        df = download_month(symbol, interval, ym, raw_path)
        if df is not None:
            frames.append(df)

    if not frames:
        raise RuntimeError(f"No data downloaded for {symbol} {interval} {start_month}..{end_month}")

    full = pd.concat(frames, ignore_index=True)
    out_file = processed_path / f"{symbol}_{interval}.csv"
    return merge_and_save(full, out_file)


def refresh_live(symbol: str, interval: str, processed_dir: str = "data/processed") -> pd.DataFrame:
    out_file = Path(processed_dir) / f"{symbol}_{interval}.csv"

    if out_file.exists():
        existing = pd.read_csv(out_file, parse_dates=["open_time"])
        last_time = existing["open_time"].max()
        # Re-fetch the last saved candle too, in case it was saved unfinished.
        start_ms = int(last_time.timestamp() * 1000)
        print(f"Existing data ends at {last_time}. Fetching live data since then...")
    else:
        raise FileNotFoundError(
            f"{out_file} does not exist -- run a historical backfill first "
            f"(--start/--end) before using --live."
        )

    live_df = fetch_recent_klines(symbol, interval, start_ms)
    if live_df.empty:
        print("No new candles available yet.")
        return existing

    return merge_and_save(live_df, out_file)


def main():
    parser = argparse.ArgumentParser(description="Download Binance klines to data/processed/")
    parser.add_argument("--symbol", required=True, help="e.g. BTCUSDT")
    parser.add_argument("--interval", default="1h", help="e.g. 1h, 1m, 1d")
    parser.add_argument("--start", help="YYYY-MM (historical backfill)")
    parser.add_argument("--end", help="YYYY-MM (historical backfill)")
    parser.add_argument("--live", action="store_true",
                         help="Fetch recent data via live API, catching up from the last saved candle")
    args = parser.parse_args()

    if args.live:
        refresh_live(args.symbol, args.interval)
    else:
        if not args.start or not args.end:
            parser.error("--start and --end are required unless --live is set")
        download_klines(args.symbol, args.interval, args.start, args.end)


if __name__ == "__main__":
    main()
