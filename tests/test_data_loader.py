import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from src.data_loader import load_mbo_trades
from src.signals import build_trade_bars


class TradeBarTests(unittest.TestCase):
    start = datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)

    def trades(self, rows):
        return pl.DataFrame({
            "ts_event": [self.start + timedelta(seconds=s) for s, _, _, _ in rows],
            "price": [p for _, p, _, _ in rows],
            "size": [v for _, _, v, _ in rows],
            "side": [side for _, _, _, side in rows],
        }, schema_overrides={"ts_event": pl.Datetime("ns", "UTC"),
                             "price": pl.Float64, "size": pl.UInt32, "side": pl.String})

    def test_loader_keeps_unknown_trades_and_orders_equal_timestamps(self):
        raw = self.trades([(1, 102, 20, "N"), (1, 101, 10, "B"), (1, 101, 10, "A")])
        raw = raw.with_columns(pl.Series("action", ["T", "T", "F"]),
                               pl.Series("sequence", [2, 1, 1]),
                               pl.lit(123).alias("instrument_id"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.parquet"
            raw.write_parquet(path)
            loaded = load_mbo_trades(path)
        self.assertEqual(loaded["price"].to_list(), [101, 102])
        self.assertEqual(loaded["side"].to_list(), ["B", "N"])
        self.assertEqual(loaded["size"].sum(), 30)
        self.assertEqual(loaded["ts_event"].dtype, pl.Datetime("ns", "UTC"))
        self.assertEqual(loaded["instrument_id"].to_list(), [123, 123])

    def test_second_grid_unknown_freshness_and_unobserved_prices(self):
        trades = self.trades([(-1, 999, 1, "B"), (1.5, 100, 10, "B"),
                              (3.25, 101, 20, "N"), (4.75, 99, 30, "A"),
                              (6, 999, 1, "B")])
        bars = build_trade_bars(trades, self.start, self.start + timedelta(seconds=6),
                                stale_after_seconds=1)
        self.assertEqual(bars.height, 6)
        leading, first, empty, unknown, sell, trailing = bars.to_dicts()
        self.assertIsNone(leading["last_trade_price"])
        self.assertIsNone(leading["seconds_since_last_trade"])
        self.assertTrue(leading["is_stale"])
        self.assertIsNone(first["log_return"])
        self.assertFalse(empty["has_trade"])
        self.assertEqual(empty["volume"], 0)
        for field in ("open", "high", "low", "close", "vwap", "classified_imbalance",
                      "classified_volume_coverage"):
            self.assertIsNone(empty[field])
        self.assertEqual(empty["last_trade_price"], 100)
        self.assertEqual(empty["log_return"], 0)
        self.assertEqual(empty["seconds_since_last_trade"], 1.5)
        self.assertTrue(empty["is_stale"])
        self.assertEqual(unknown["unknown_volume"], 20)
        self.assertEqual(unknown["classified_volume_coverage"], 0)
        self.assertIsNone(unknown["classified_imbalance"])
        self.assertEqual(unknown["seconds_since_last_trade"], .75)
        self.assertFalse(unknown["is_stale"])
        self.assertAlmostEqual(unknown["log_return"], math.log(101 / 100))
        self.assertEqual(sell["classified_imbalance"], -1)
        self.assertEqual(trailing["last_trade_price"], 99)
        self.assertEqual(bars["volume"].sum(), 60)

    def test_minute_grid_preserves_actual_ohlc_vwap_and_empty_minutes(self):
        trades = self.trades([(0.5, 100, 10, "B"), (30.5, 102, 20, "A"),
                              (150, 105, 30, "N")])
        bars = build_trade_bars(trades, self.start, self.start + timedelta(minutes=3), every="1m")
        first, empty, last = bars.to_dicts()
        self.assertEqual((first["open"], first["high"], first["low"], first["close"]),
                         (100, 102, 100, 102))
        self.assertAlmostEqual(first["vwap"], (100 * 10 + 102 * 20) / 30)
        self.assertAlmostEqual(first["classified_imbalance"], -1 / 3)
        self.assertEqual(first["active_seconds"], 2)
        self.assertAlmostEqual(first["activity_coverage"], 2 / 60)
        self.assertAlmostEqual(first["seconds_since_last_trade"], 29.5)
        self.assertIsNone(empty["high"])
        self.assertIsNone(empty["vwap"])
        self.assertEqual(empty["activity_coverage"], 0)
        self.assertAlmostEqual(empty["seconds_since_last_trade"], 89.5)
        self.assertEqual(last["last_trade_price"], 105)
        self.assertAlmostEqual(last["seconds_since_last_trade"], 30)
        self.assertNotIn("is_stale", bars.columns)
        flagged = build_trade_bars(trades, self.start, self.start + timedelta(minutes=3),
                                   every="1m", stale_after_seconds=30)
        self.assertEqual(flagged["is_stale"].to_list(), [False, True, False])

    def test_empty_session_never_seeds_from_previous_session(self):
        trades = self.trades([(1, 100, 10, "B")])
        next_start = self.start + timedelta(days=1)
        bars = build_trade_bars(trades, next_start, next_start + timedelta(minutes=2), every="1m")
        self.assertEqual(bars.height, 2)
        self.assertEqual(bars["volume"].sum(), 0)
        self.assertEqual(bars["last_trade_price"].null_count(), 2)
        self.assertEqual(bars["log_return"].null_count(), 2)
        empty = build_trade_bars(self.trades([]), self.start, self.start + timedelta(seconds=3))
        self.assertEqual(empty.height, 3)
        self.assertEqual(empty["last_trade_ts"].null_count(), 3)

    def test_explicit_early_close_and_boundary_trade(self):
        close = self.start.replace(hour=17, minute=0)
        bars = build_trade_bars(self.trades([(0, 100, 10, "B"), (12600, 999, 1, "N")]),
                                self.start, close, every="1m")
        self.assertEqual(bars.height, 210)
        self.assertEqual(bars["bar_end"][-1], close)
        self.assertEqual(bars["volume"].sum(), 10)

    def test_rejects_mixed_instruments_and_invalid_bounds(self):
        trades = self.trades([(1, 100, 10, "B"), (2, 101, 10, "A")])
        with self.assertRaisesRegex(ValueError, "one instrument"):
            build_trade_bars(trades.with_columns(pl.Series("instrument_id", [1, 2])),
                             self.start, self.start + timedelta(minutes=1))
        with self.assertRaisesRegex(ValueError, "separately"):
            build_trade_bars(trades, self.start, self.start + timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            build_trade_bars(trades, self.start.replace(tzinfo=None), self.start)
        with self.assertRaisesRegex(ValueError, "align"):
            build_trade_bars(trades, self.start, self.start + timedelta(seconds=5), every="1m")


if __name__ == "__main__":
    unittest.main()
