"""Tests for the pieces the unattended daily update relies on."""

import numpy as np
import pandas as pd

from src.data_loader import KLINE_COLUMNS, drop_unclosed, merge_and_save
from src.train_volatility_full import build_full_dataset

HOUR_MS = 3_600_000
T0 = 1_767_225_600_000  # 2026-01-01 00:00 UTC


def _candle(open_ms, close):
    return [open_ms, "1", "1", "1", close, "5", open_ms + HOUR_MS - 1, "0", 1, "0", "0", "0"]


def test_drop_unclosed_removes_only_in_progress_candle():
    df = pd.DataFrame([_candle(T0, "1"), _candle(T0 + HOUR_MS, "2")], columns=KLINE_COLUMNS)
    out = drop_unclosed(df, now_ms=T0 + HOUR_MS + 60_000)
    assert out["open_time"].tolist() == [T0]


def test_merge_replaces_saved_candle_with_newer_values(tmp_path):
    out_file = tmp_path / "x.csv"
    merge_and_save(pd.DataFrame([_candle(T0, "100")], columns=KLINE_COLUMNS), out_file)
    merge_and_save(pd.DataFrame([_candle(T0, "150")], columns=KLINE_COLUMNS), out_file)
    saved = pd.read_csv(out_file)
    assert saved["close"].tolist() == [150]


def test_unlabeled_rows_reach_latest_candle_only_when_requested(tmp_path, monkeypatch):
    n = 400
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=n, freq="h"),
        "open": close, "high": close, "low": close, "close": close,
        "volume": rng.uniform(1, 2, n),
    })
    (tmp_path / "data/processed").mkdir(parents=True)
    df.to_csv(tmp_path / "data/processed/BTCUSDT_1h.csv", index=False)
    monkeypatch.chdir(tmp_path)

    latest = df["open_time"].iloc[-1]
    assert build_full_dataset(include_unlabeled=True)["open_time"].iloc[-1] == latest
    assert build_full_dataset()["open_time"].iloc[-1] == latest - pd.Timedelta(hours=24)
