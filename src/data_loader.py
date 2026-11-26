from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from zoneinfo import ZoneInfo

import polars as pl


def _convert_single_file(dbn_file: Path) -> Path:
    # Reading existing Parquet files does not require the Databento SDK.
    import databento as db

    base_name = dbn_file.name.replace(".dbn.zst", "")
    parquet_file = dbn_file.parent / f"{base_name}.parquet"

    print(f"Converting {dbn_file.name} -> {parquet_file.name}...")
    store = db.DBNStore.from_file(dbn_file)
    store.to_parquet(parquet_file)
    return parquet_file


def get_or_convert_parquet_files(data_dir: str = "data", max_workers: int = 4) -> list[Path]:
    """
    Checks for missing .parquet files corresponding to available .dbn.zst files,
    converts missing ones in parallel, and returns all available .parquet files.
    """
    data_path = Path(data_dir)
    dbn_files = sorted(data_path.glob("*.mbo.dbn.zst"))

    # Identify which DBN files actually need conversion
    dbn_to_convert = []
    for dbn_file in dbn_files:
        base_name = dbn_file.name.replace(".dbn.zst", "")
        parquet_file = data_path / f"{base_name}.parquet"
        if not parquet_file.exists():
            dbn_to_convert.append(dbn_file)

    # Convert only the missing files
    if dbn_to_convert:
        print(f"Found {len(dbn_to_convert)} new DBN file(s) to convert (workers={max_workers})...")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(_convert_single_file, dbn_to_convert))
    else:
        if dbn_files:
            print("All DBN files already have matching Parquet files.")

    # Collect all existing and newly converted Parquet files
    parquet_files = sorted(data_path.glob("*.mbo.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No processed '*.mbo.parquet' or raw '*.mbo.dbn.zst' files found in '{data_dir}'"
        )

    print(f"Ready with {len(parquet_files)} total Parquet files.")
    return parquet_files


def load_mbo_trades(parquet_path: Path) -> pl.DataFrame:
    """
    Return individual executions, including unknown-side (N) trades, in UTC.

    Keep instrument identity and sequence for safe aggregation and ordering of
    simultaneous trades. Fills are excluded to avoid counting executions twice.
    Databento schema: https://databento.com/docs/schemas-and-data-formats/mbo#fields-mbo?historical=python&live=python&reference=python
    """
    q = (
        pl.scan_parquet(parquet_path)
        .filter(pl.col("action").is_in(["T"]))  # trades only (prevent double counting)
        .select([
            pl.col("ts_event").cast(pl.Datetime("ns", "UTC")),
            pl.col("instrument_id"),
            pl.col("sequence"),
            pl.col("side"),
            pl.col("price"),
            pl.col("size"),
        ])
        .sort(["ts_event", "sequence"], maintain_order=True)
    )
    return q.collect()


def build_trade_bars(
        trades: pl.DataFrame,
        session_start: datetime,
        session_end: datetime,
        every: str = "1s",
        stale_after_seconds: float | None = None,
) -> pl.DataFrame:
    """Build complete 1s or 1m bars for one instrument and one session.

    Bounds must be timezone-aware and aligned to the requested interval. Pass
    the actual scheduled session end (including early closes); it is exclusive.
    Bars are left-labelled and their values become available at `bar_end`.

    All trades, including N, contribute to observed OHLC, VWAP and volume.
    Empty bars have zero counts/volume and null observed OHLC/VWAP. Only the
    separate last_trade_price/last_trade_ts are forward-filled, within these
    bounds. log_return samples that reference price on the regular clock; a
    zero return can therefore mean no new trade, not an unchanged market value.

    Ages are measured at bar_end. is_stale is emitted only when an explicit
    threshold is supplied; an unavailable reference price is then also stale.
    No trade is inferred before the first observation, and no prior session or
    pre-session trade seeds the reference price. Ratios with zero denominators
    remain null. Activity coverage is occupied seconds / seconds in this bar.

    This helper assumes the input feed is complete over the supplied interval.
    Trade absence alone cannot distinguish inactivity from an outage or halt;
    callers must exclude/flag known invalid intervals separately. It does not
    reconstruct quotes or infer aggressor sides. Call before filtering bars by
    activity or feature availability so elapsed time remains intact.
    """
    if every not in ("1s", "1m"):
        raise ValueError("every must be '1s' or '1m'")
    seconds_per_bar = 1 if every == "1s" else 60
    for bound in (session_start, session_end):
        if bound.tzinfo is None or bound.utcoffset() is None:
            raise ValueError("Session bounds must be timezone-aware")
        if bound.microsecond or (every == "1m" and bound.second):
            raise ValueError("Session bounds must align to the bar interval")
    session_start = session_start.astimezone(timezone.utc)
    session_end = session_end.astimezone(timezone.utc)
    if session_end <= session_start:
        raise ValueError("session_end must be after session_start")
    ny = ZoneInfo("America/New_York")
    if session_start.astimezone(ny).date() != session_end.astimezone(ny).date():
        raise ValueError("Build each New York trading session separately")
    if stale_after_seconds is not None and (
            not isfinite(stale_after_seconds) or stale_after_seconds < 0):
        raise ValueError("stale_after_seconds must be finite and nonnegative")

    session = trades.with_columns(
        pl.col("ts_event").cast(pl.Datetime("ns", "UTC"))
    ).filter(
        (pl.col("ts_event") >= session_start)
        & (pl.col("ts_event") < session_end)
    )
    if "instrument_id" in session.columns and session["instrument_id"].n_unique() > 1:
        raise ValueError("Build bars for one instrument at a time")
    if session.filter(
        pl.col("price").is_null() | ~pl.col("price").is_finite()
        | (pl.col("price") <= 0) | pl.col("size").is_null() | ~pl.col("size").is_finite()
        | (pl.col("size") <= 0) | pl.col("side").is_null()
        | ~pl.col("side").is_in(["B", "A", "N"])
    ).height:
        raise ValueError("Trades require positive finite prices/sizes and B/A/N sides")
    order = ["ts_event", "sequence"] if "sequence" in session.columns else ["ts_event"]
    session = session.sort(order, maintain_order=True)

    observed = session.group_by_dynamic("ts_event", every=every, closed="left", label="left").agg([
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("size").cast(pl.UInt64).sum().alias("volume"),
        pl.len().alias("trade_count"),
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "B").sum().alias("buy_volume"),
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "A").sum().alias("sell_volume"),
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "N").sum().alias("unknown_volume"),
        ((pl.col("price") * pl.col("size")).sum() / pl.col("size").cast(pl.UInt64).sum()).alias("vwap"),
        pl.col("ts_event").last().alias("last_trade_ts"),
        pl.col("ts_event").dt.truncate("1s").n_unique().alias("active_seconds"),
    ])
    grid = pl.DataFrame({"ts_event": pl.datetime_range(
        session_start, session_end, interval=every, closed="left",
        time_unit="ns", time_zone="UTC", eager=True,
    )})
    zero_columns = ["volume", "trade_count", "buy_volume", "sell_volume", "unknown_volume", "active_seconds"]
    bars = grid.join(observed, on="ts_event", how="left").sort("ts_event").with_columns([
        pl.col(zero_columns).fill_null(0),
        (pl.col("ts_event") + pl.duration(seconds=seconds_per_bar)).alias("bar_end"),
        pl.col("close").forward_fill().alias("last_trade_price"),
        pl.col("last_trade_ts").forward_fill(),
    ]).with_columns([
        (pl.col("trade_count") > 0).alias("has_trade"),
        (pl.col("active_seconds") / seconds_per_bar).alias("activity_coverage"),
        ((pl.col("bar_end") - pl.col("last_trade_ts")).dt.total_nanoseconds() / 1e9).alias("seconds_since_last_trade"),
        (pl.col("last_trade_price") / pl.col("last_trade_price").shift(1)).log().alias("log_return"),
        pl.when(pl.col("volume") > 0)
        .then((pl.col("buy_volume") + pl.col("sell_volume")) / pl.col("volume"))
        .otherwise(None).alias("classified_volume_coverage"),
        pl.when((pl.col("buy_volume") + pl.col("sell_volume")) > 0)
        .then((pl.col("buy_volume").cast(pl.Float64) - pl.col("sell_volume"))
              / (pl.col("buy_volume") + pl.col("sell_volume")))
        .otherwise(None).alias("classified_imbalance"),
    ])
    if stale_after_seconds is not None:
        bars = bars.with_columns(
            # Compare elapsed nanoseconds to avoid rounding at the threshold.
            ((pl.col("bar_end") - pl.col("last_trade_ts")).dt.total_nanoseconds()
             > stale_after_seconds * 1e9)
            .fill_null(True).alias("is_stale")
        )
    return bars


def filter_regular_trading_hours(
        df: pl.DataFrame, time_col: str = "ts_event"
) -> pl.DataFrame:
    """Filters trades or bars strictly to US Regular Trading Hours (09:30:00 to 16:00:00 Eastern).

  Handles daylight saving transitions automatically.
  """
    # 1. Ensure UTC timezone awareness
    if df[time_col].dtype.time_zone is None:
        df = df.with_columns(
            pl.col(time_col).dt.replace_time_zone("UTC")
        )

    ts_ny = (
        pl.col(time_col)
        .dt.convert_time_zone("America/New_York")
    )

    # 2. Convert to US/Eastern and filter by time of day
    return (
        df.with_columns(ts_ny.alias("ts_ny"))
        .filter(
            (pl.col("ts_ny").dt.time() >= pl.time(9, 30))
            & (pl.col("ts_ny").dt.time() < pl.time(16, 0))
        )
        .drop("ts_ny")
    )
