from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

# Parquet-only workflows do not require the optional DBN conversion dependency.
try:
    import databento as db
except ModuleNotFoundError as exc:
    if exc.name != "databento":
        raise
    db = None

from src.trading_calendar import session_bounds


def _convert_single_file(dbn_file: Path) -> Path:
    if db is None:
        raise ModuleNotFoundError("DBN conversion requires databento")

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
    Databento schema: https://databento.com/docs/schemas-and-data-formats/mbo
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


def filter_regular_trading_hours(
        df: pl.DataFrame, time_col: str = "ts_event"
) -> pl.DataFrame:
    """Keep scheduled cash-equity sessions, including holidays and early closes."""
    # 1. Ensure UTC timezone awareness
    if df[time_col].dtype.time_zone is None:
        df = df.with_columns(
            pl.col(time_col).dt.replace_time_zone("UTC")
        )

    # Session intervals: preserve input columns and exclude the closing instant.
    dates = df.select(
        pl.col(time_col).dt.convert_time_zone("America/New_York").dt.date().unique()
    ).to_series().drop_nulls()
    within_session = pl.lit(False)

    for trade_date in dates:
        bounds = session_bounds(trade_date)
        if bounds is not None:
            opening, closing = bounds
            within_session |= (pl.col(time_col) >= opening) & (pl.col(time_col) < closing)

    return df.filter(within_session)
