from __future__ import annotations

import itertools
from datetime import datetime, timezone
from math import isfinite
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from src.trading_calendar import session_bounds


def build_trade_bars(
        trades: pl.DataFrame,  # Individual executions for one instrument, including side N.
        session_start: datetime,  # Timezone-aware session start; included in the bars.
        session_end: datetime,  # Timezone-aware session close; excluded from the bars.
        every: str = "1s",  # Bar width: one second (1s) or one minute (1m).
        stale_after_seconds: float | None = None,  # Maximum trade age; None omits the stale flag.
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

    # -------------------------------------------------------------------------
    # Session trades: restrict executions to the requested time interval.
    # -------------------------------------------------------------------------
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
    # Sequence orders trades that share a timestamp, preserving bar open/close.
    order = ["ts_event", "sequence"] if "sequence" in session.columns else ["ts_event"]
    session = session.sort(order, maintain_order=True)

    # -------------------------------------------------------------------------
    # Observed bars: aggregate actual executions, including unknown-side volume.
    # -------------------------------------------------------------------------
    observed = session.group_by_dynamic("ts_event", every=every, closed="left", label="left").agg([
        # Observed prices and total activity; no synthetic executions.
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("size").cast(pl.UInt64).sum().alias("volume"),
        pl.len().alias("trade_count"),

        # Keep B/A/N volumes separate; all three contribute to VWAP.
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "B").sum().alias("buy_volume"),
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "A").sum().alias("sell_volume"),
        pl.col("size").cast(pl.UInt64).filter(pl.col("side") == "N").sum().alias("unknown_volume"),
        ((pl.col("price") * pl.col("size")).sum() / pl.col("size").cast(pl.UInt64).sum()).alias("vwap"),
        pl.col("ts_event").last().alias("last_trade_ts"),
        pl.col("ts_event").dt.truncate("1s").n_unique().alias("active_seconds"),
    ])

    # -------------------------------------------------------------------------
    # Clock grid: include every interval, even when no trades occurred.
    # -------------------------------------------------------------------------
    grid = pl.DataFrame({"ts_event": pl.datetime_range(
        session_start, session_end, interval=every, closed="left",
        time_unit="ns", time_zone="UTC", eager=True,
    )})

    # -------------------------------------------------------------------------
    # Complete bars: fill activity with zero, but leave observed OHLC missing.
    # Only the separate last-trade price and timestamp carry forward.
    # -------------------------------------------------------------------------
    zero_columns = ["volume", "trade_count", "buy_volume", "sell_volume", "unknown_volume", "active_seconds"]
    bars = grid.join(observed, on="ts_event", how="left").sort("ts_event").with_columns([
        pl.col(zero_columns).fill_null(0),
        (pl.col("ts_event") + pl.duration(seconds=seconds_per_bar)).alias("bar_end"),
        pl.lit(session_end).cast(pl.Datetime("ns", "UTC")).alias("session_close"),
        pl.col("close").forward_fill().alias("last_trade_price"),
        pl.col("last_trade_ts").forward_fill(),
    ]).with_columns([
        # Measure activity and price age at bar end; returns use last-known prices.
        (pl.col("trade_count") > 0).alias("has_trade"),
        (pl.col("active_seconds") / seconds_per_bar).alias("activity_coverage"),
        ((pl.col("bar_end") - pl.col("last_trade_ts")).dt.total_nanoseconds() / 1e9).alias("seconds_since_last_trade"),
        (pl.col("last_trade_price") / pl.col("last_trade_price").shift(1)).log().alias("log_return"),

        # Coverage includes N in total volume; imbalance uses B/A volume only.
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


def build_second_bars(
        trades_df: pl.DataFrame,  # Individual executions for one trading date.
        session_start: datetime | None = None,  # Override session open; supply both bounds.
        session_end: datetime | None = None,  # Override session close, including early closes.
        stale_after_seconds: float | None = 10.0,  # Trade-age limit in seconds; None disables the age limit.
) -> pl.DataFrame:
    """Use the existing *_1s names on a complete session clock.

    With no explicit bounds, use the reviewed Nasdaq schedule on the input
    date, including early closes. Supply BOTH bounds for other intervals;
    never infer the closing time from the last trade (it may be stale).
    The 10s freshness cutoff is configurable, not an empirically tuned value.
    An empty input without bounds returns an empty frame.
    """
    if (session_start is None) != (session_end is None):
        raise ValueError("Supply both session_start and session_end")

    if session_start is None:
        if trades_df.is_empty():
            return pl.DataFrame()
        dates = trades_df.select(
            pl.col("ts_event").cast(pl.Datetime("ns", "UTC"))
            .dt.convert_time_zone("America/New_York").dt.date().unique()
        ).to_series()

        if len(dates) != 1:
            raise ValueError("Generate signals for one trading session at a time")
        bounds = session_bounds(dates[0])
        if bounds is None:
            return pl.DataFrame()
        session_start, session_end = bounds

    # -------------------------------------------------------------------------
    # Second bars: use the complete clock with the existing *_1s column names.
    # -------------------------------------------------------------------------
    sec_bars = build_trade_bars(
        trades_df, session_start, session_end, stale_after_seconds=stale_after_seconds,
    ).rename({
        "open": "open_1s", "high": "high_1s", "low": "low_1s", "close": "close_1s",
        "volume": "vol_1s", "buy_volume": "buy_vol_1s", "sell_volume": "sell_vol_1s",
        "unknown_volume": "unknown_vol_1s", "vwap": "vwap_1s", "log_return": "log_ret_1s",
    })

    if "is_stale" not in sec_bars.columns:
        # With no age limit, only an unavailable reference price is stale.
        sec_bars = sec_bars.with_columns(pl.col("last_trade_price").is_null().alias("is_stale"))

    # New York dates keep later rolling calculations within the trading session.
    return sec_bars.with_columns(
        pl.col("ts_event").dt.convert_time_zone("America/New_York").dt.date().alias("trade_date")
    )


def enrich_second_bars(
        sec_bars: pl.DataFrame,  # Complete one-second bars for a single session.
        coil_window: int = 30,  # Seconds of baseline volatility before the burst window.
        burst_window: int = 5,  # Latest seconds used to measure the subsequent price burst.
        min_volatility: float = 1e-8,  # Minimum 1s return std dev for valid normalization.
) -> pl.DataFrame:
    """Calculate micro features on one complete second clock, retaining gaps.

    Window parameters are clock seconds. Minimum volatility is a validity
    threshold, not a denominator added to manufacture a finite signal.
    """
    if coil_window < 2 or burst_window < 1:
        raise ValueError("coil_window must be >= 2 and burst_window >= 1")

    if not isfinite(min_volatility) or min_volatility <= 0:
        raise ValueError("min_volatility must be finite and positive")

    if sec_bars.is_empty():
        return sec_bars
    sec_bars = sec_bars.sort("ts_event")

    if sec_bars["trade_date"].n_unique() != 1:
        raise ValueError("Enrich one session at a time")

    if sec_bars.select((pl.col("ts_event").diff().dt.total_nanoseconds().drop_nulls() != 1_000_000_000).any()).item():
        raise ValueError("Second bars must have a complete, unique one-second clock")

    # -------------------------------------------------------------------------
    # Enriched seconds: add price validity, rolling baselines, bursts and flow.
    # Keep empty seconds so row windows still represent elapsed seconds.
    # -------------------------------------------------------------------------
    sec_bars_enriched = sec_bars.with_columns(
        # A return needs usable prices at both ends of its one-second interval.
        (~pl.col("is_stale") & pl.col("last_trade_price").is_not_null()).alias("price_valid")
    ).with_columns(
        (pl.col("price_valid") & pl.col("price_valid").shift(1).fill_null(False)
         & pl.col("log_ret_1s").is_not_null()).alias("return_valid")
    ).with_columns(
        pl.when(pl.col("return_valid")).then(pl.col("log_ret_1s")).otherwise(None).alias("_valid_ret_1s")
    ).with_columns([
        # Shift the calm baseline back by the burst length to exclude the burst.
        # The 30s/5s column suffixes describe defaults; tuning can vary the windows.
        pl.col("_valid_ret_1s").shift(burst_window)
        .rolling_std(coil_window, min_samples=max(2, coil_window // 2)).alias("vol_calm_30s"),
        pl.col("_valid_ret_1s").rolling_std(180, min_samples=30).alias("vol_macro_3m"),
        (pl.col("last_trade_price") / pl.col("last_trade_price").shift(burst_window) - 1).alias("burst_ret_5s"),
        pl.col("high_1s").shift(burst_window).rolling_max(coil_window, min_samples=1).alias("box_high_30s"),
        pl.col("low_1s").shift(burst_window).rolling_min(coil_window, min_samples=1).alias("box_low_30s"),

        # Recent signed flow and its total/classified volume denominators.
        (pl.col("buy_vol_1s").cast(pl.Float64).rolling_sum(burst_window)
         - pl.col("sell_vol_1s").rolling_sum(burst_window)).alias("delta_5s"),
        pl.col("vol_1s").rolling_sum(burst_window).alias("vol_total_5s"),
        (pl.col("buy_vol_1s") + pl.col("sell_vol_1s")).rolling_sum(burst_window).alias("classified_vol_5s"),

        # Coverage measures trading activity; validity checks reject stale bursts.
        pl.col("has_trade").cast(pl.Float64).rolling_mean(burst_window).alias("activity_coverage_5s"),
        pl.col("has_trade").cast(pl.Float64).shift(burst_window).rolling_mean(coil_window)
        .alias("activity_coverage_30s"),
        pl.col("has_trade").cast(pl.Float64).rolling_mean(180).alias("activity_coverage_3m"),
        pl.col("has_trade").cast(pl.UInt32).shift(burst_window).rolling_sum(coil_window).alias("_calm_active_seconds"),
        pl.col("price_valid").cast(pl.UInt32).rolling_min(burst_window + 1).alias("_burst_prices_valid"),
    ]).with_columns([
        # Require a usable volatility baseline and fresh prices across the burst.
        ((pl.col("vol_calm_30s") >= min_volatility)
         & (pl.col("_calm_active_seconds") >= 2)
         & (pl.col("_burst_prices_valid") == 1)).fill_null(False).alias("burst_valid"),
        (pl.col("box_high_30s") - pl.col("box_low_30s")).alias("_box_width"),
    ]).with_columns([
        # Undefined or inadequate denominators produce null, not extreme signals.
        pl.when(pl.col("burst_valid") & (pl.col("vol_macro_3m") >= min_volatility))
        .then(pl.col("vol_calm_30s") / pl.col("vol_macro_3m")).otherwise(None).alias("micro_compression_ratio"),
        pl.when(pl.col("burst_valid"))
        .then(pl.col("burst_ret_5s") / (pl.col("vol_calm_30s") * np.sqrt(burst_window)))
        .otherwise(None).alias("z_micro_burst"),
        pl.when(pl.col("price_valid") & (pl.col("_box_width") > 0))
        .then((pl.col("last_trade_price") - pl.col("box_high_30s")) / pl.col("_box_width"))
        .otherwise(None).alias("box_expansion_long"),
        pl.when(pl.col("price_valid") & (pl.col("_box_width") > 0))
        .then((pl.col("box_low_30s") - pl.col("last_trade_price")) / pl.col("_box_width"))
        .otherwise(None).alias("box_expansion_short"),
        pl.when(pl.col("classified_vol_5s") > 0)
        .then(pl.col("delta_5s") / pl.col("classified_vol_5s"))
        .otherwise(None).alias("flow_thrust_5s"),
        pl.when(pl.col("vol_total_5s") > 0)
        .then(pl.col("classified_vol_5s") / pl.col("vol_total_5s"))
        .otherwise(None).alias("classified_volume_coverage_5s"),
    ])
    return sec_bars_enriched.drop("_calm_active_seconds", "_burst_prices_valid", "_box_width")


def generate_micro_bars_and_signals(
        trades_df: pl.DataFrame,  # Individual executions used for both second and minute bars.
        session_start: datetime | None = None,  # Override session open; supply both bounds.
        session_end: datetime | None = None,  # Override session close, including early closes.
        stale_after_seconds: float | None = 10.0,  # Trade-age limit in seconds; None disables the age limit.
        min_volatility: float = 1e-8,  # Return-volatility floor; also scales the price std-dev floor.
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (minute features, enriched second bars) without dropping clock rows.

    Existing OHLC and feature names are retained. Trade OHLC stays unfilled;
    clock returns use last_trade_price. Warm-up, stale and undefined features
    remain null. Session bounds default to the reviewed exchange schedule.
    """
    # -------------------------------------------------------------------------
    # Second bars: construct the clock before applying rolling calculations.
    # -------------------------------------------------------------------------
    sec_bars = build_second_bars(trades_df, session_start, session_end, stale_after_seconds)

    if sec_bars.is_empty():
        return pl.DataFrame(), sec_bars

    # Enriched seconds carry the micro features used in each minute's summary.
    sec_bars_enriched = enrich_second_bars(sec_bars, min_volatility=min_volatility)

    # -------------------------------------------------------------------------
    # Minute bars: calculate observed OHLC/VWAP directly from actual trades.
    # -------------------------------------------------------------------------
    minute_bars = build_trade_bars(
        trades_df, sec_bars["ts_event"][0], sec_bars["bar_end"][-1],
        every="1m", stale_after_seconds=stale_after_seconds,
    ).rename({"buy_volume": "buy_vol", "sell_volume": "sell_vol",
              "unknown_volume": "unknown_vol", "log_return": "ret_1m"})

    if "is_stale" not in minute_bars.columns:
        minute_bars = minute_bars.with_columns(pl.col("last_trade_price").is_null().alias("is_stale"))

    # -------------------------------------------------------------------------
    # Minute summaries: collect within-minute volatility, bursts and final flow.
    # Extremes may occur at different seconds; they do not establish event order.
    # -------------------------------------------------------------------------
    min_bars_from_sec = sec_bars_enriched.group_by_dynamic("ts_event", every="1m").agg([
        # Coverage accompanies volatility so partial observations remain visible.
        pl.when(pl.col("_valid_ret_1s").count() > 0)
        .then(pl.col("_valid_ret_1s").pow(2).sum()).otherwise(None).alias("realized_variance"),
        pl.col("return_valid").cast(pl.Float64).mean().alias("valid_return_coverage"),
        pl.col("burst_valid").cast(pl.Float64).mean().alias("micro_burst_coverage"),

        # Summarize valid micro features without replacing unavailable values.
        pl.col("micro_compression_ratio").min().alias("min_intra_compression_ratio"),
        pl.col("z_micro_burst").max().alias("max_intra_z_burst_long"),
        pl.col("z_micro_burst").min().alias("min_intra_z_burst_short"),
        pl.col("box_expansion_long").max().alias("max_intra_box_expansion_long"),
        pl.col("box_expansion_short").max().alias("max_intra_box_expansion_short"),
        pl.col("flow_thrust_5s").last().alias("exit_flow_thrust_5s"),
        pl.col("classified_volume_coverage_5s").last().alias("exit_flow_classified_coverage_5s"),
    ])

    # -------------------------------------------------------------------------
    # Combined minutes: join trade bars with micro summaries and price validity.
    # -------------------------------------------------------------------------
    minute_bars = minute_bars.join(min_bars_from_sec, on="ts_event", how="left").sort("ts_event").with_columns([
        pl.col("ts_event").dt.convert_time_zone("America/New_York").dt.date().alias("trade_date"),
        pl.col("realized_variance").sqrt().alias("realized_vol_1m"),
        ((pl.col("high") / pl.col("low")).log().pow(2) / (4 * np.log(2))).sqrt().alias("parkinson_vol"),
        (pl.col("buy_vol").cast(pl.Float64) - pl.col("sell_vol")).alias("net_delta"),
        pl.when(~pl.col("is_stale")).then(pl.col("last_trade_price")).otherwise(None).alias("_fresh_price"),
        pl.when(~pl.col("is_stale") & ~pl.col("is_stale").shift(1).fill_null(True))
        .then(pl.col("ret_1m")).otherwise(None).alias("ret_1m"),
    ])

    # -------------------------------------------------------------------------
    # Processed minutes: add rolling context, research outcomes and entry flags.
    # Retain warm-up and session-end rows to preserve the complete minute clock.
    # -------------------------------------------------------------------------
    processed = minute_bars.with_columns([
        # Bar VWAP distance and three-minute volume history.
        ((pl.col("close") - pl.col("vwap")) / pl.col("vwap") * 10000).alias("dist_vwap_bps"),
        pl.col("buy_vol").rolling_sum(3).alias("roll_buy_3m"),
        pl.col("sell_vol").rolling_sum(3).alias("roll_sell_3m"),
        pl.col("unknown_vol").rolling_sum(3).alias("roll_unknown_3m"),
        pl.col("volume").rolling_sum(3).alias("roll_vol_3m"),

        # Future returns are research targets, never model inputs.
        (pl.col("_fresh_price").shift(-5) / pl.col("_fresh_price") - 1).alias("fwd_return_5m"),
        (pl.col("_fresh_price").shift(-15) / pl.col("_fresh_price") - 1).alias("fwd_return_15m"),

        # Session open and prior-price statistics use only observations available now.
        pl.when(pl.col("open").cum_count() == 1).then(pl.col("open"))
        .otherwise(None).forward_fill().alias("_session_open"),
        pl.col("_fresh_price").shift(1).rolling_std(20).alias("_prior_price_std"),
        pl.col("_fresh_price").shift(1).rolling_mean(20).alias("_prior_price_mean"),
        pl.col("has_trade").cast(pl.UInt32).rolling_sum(3).alias("active_minutes_3m"),
        pl.col("activity_coverage").rolling_mean(3).alias("activity_coverage_3m"),
    ]).with_columns([
        # Separate directional flow from how much volume has a known side.
        pl.when((pl.col("roll_buy_3m") + pl.col("roll_sell_3m")) > 0)
        .then((pl.col("roll_buy_3m").cast(pl.Float64) - pl.col("roll_sell_3m"))
              / (pl.col("roll_buy_3m") + pl.col("roll_sell_3m")))
        .otherwise(None).alias("persistent_delta_3m"),
        pl.when(pl.col("roll_vol_3m") > 0)
        .then((pl.col("roll_buy_3m") + pl.col("roll_sell_3m")) / pl.col("roll_vol_3m"))
        .otherwise(None).alias("classified_volume_coverage_3m"),

        # Price displacement and momentum; recent highs/lows exclude this minute.
        pl.when(pl.col("_prior_price_std") >= min_volatility * pl.col("_fresh_price"))
        .then((pl.col("_fresh_price") - pl.col("_prior_price_mean")) / pl.col("_prior_price_std"))
        .otherwise(None).alias("z_score_20m_prior"),
        ((pl.col("_fresh_price") - pl.col("_session_open")) / pl.col("_fresh_price") * 10000)
        .alias("session_drift_bps"),
        (pl.col("_fresh_price") / pl.col("_fresh_price").shift(3) - 1).alias("cum_ret_3m"),
        pl.when(pl.int_range(0, pl.len()) >= 15)
        .then((pl.col("_fresh_price") - pl.col("low").rolling_min(15, min_samples=1).shift(1))
              / pl.col("_fresh_price") * 10000)
        .otherwise(None).alias("dist_lowest_15m_bps"),
        pl.when(pl.int_range(0, pl.len()) >= 15)
        .then((pl.col("_fresh_price") - pl.col("high").rolling_max(15, min_samples=1).shift(1))
              / pl.col("_fresh_price") * 10000)
        .otherwise(None).alias("dist_highest_15m_bps"),

        # Entry eligibility requires an actual trade and a usable current return.
        (pl.col("has_trade") & ~pl.col("is_stale") & pl.col("ret_1m").is_finite())
        .fill_null(False).alias("signal_eligible"),
    ]).with_columns([
        # Existing breakout rules remain research filters, not proof of an edge.
        ((pl.col("persistent_delta_3m") > 0.4) & (pl.col("dist_vwap_bps") > 2)
         & (pl.col("close") > pl.col("open")) & pl.col("signal_eligible"))
        .fill_null(False).alias("confirmed_long_breakout"),
        ((pl.col("persistent_delta_3m") < -0.4) & (pl.col("dist_vwap_bps") < -2)
         & (pl.col("close") < pl.col("open")) & pl.col("signal_eligible"))
        .fill_null(False).alias("confirmed_short_breakout"),
    ]).drop("_fresh_price", "_session_open", "_prior_price_std", "_prior_price_mean")
    return processed, sec_bars_enriched.drop("_valid_ret_1s")


def sweep_micro_parameters(
        second_bars: pl.DataFrame,  # Complete second bars; may contain multiple trading dates.
        coil_range: list[int] | None = None,  # Baseline window lengths to compare, in seconds.
        burst_range: list[int] | None = None,  # Subsequent burst window lengths to compare, in seconds.
) -> pl.DataFrame:
    """ Sweeps W_coil and W_burst combinations on 1s bars and evaluates predictive power
        against forward 1m and 3m returns.
    """
    if second_bars.is_empty():
        return pl.DataFrame()

    if burst_range is None:
        burst_range = [3, 5, 8, 10, 15]

    if coil_range is None:
        coil_range = [15, 20, 30, 45, 60]

    # -------------------------------------------------------------------------
    # Session frames: isolate each trading day before calculating rolling windows.
    # -------------------------------------------------------------------------
    sessions = second_bars.sort("ts_event").partition_by("trade_date", maintain_order=True)
    results = []

    for w_coil, w_burst in itertools.product(coil_range, burst_range):
        evaluated = []

        for session in sessions:
            # Enriched session: recompute micro features for this window pair.
            enriched = enrich_second_bars(session, coil_window=w_coil, burst_window=w_burst)
            fresh = pl.when(pl.col("price_valid")).then(pl.col("last_trade_price")).otherwise(None)

            # Attach outcomes within this day; unavailable future prices stay null.
            evaluated.append(enriched.with_columns([
                (fresh.shift(-60) / fresh - 1).alias("fwd_ret_1m"),
                (fresh.shift(-180) / fresh - 1).alias("fwd_ret_3m"),
                pl.col("micro_compression_ratio").alias("compression_ratio"),
                pl.col("z_micro_burst").alias("z_burst"),
                pl.col("flow_thrust_5s").alias("flow_thrust"),
            ]))

        # ---------------------------------------------------------------------
        # Evaluation rows: combine sessions and retain only measurable outcomes.
        # Rolling calculations are already complete, so filtering is safe here.
        # ---------------------------------------------------------------------
        eval_df = pl.concat(evaluated).drop_nulls(["fwd_ret_1m", "fwd_ret_3m"])

        # Selected setups: low volatility ratio, positive flow and positive burst.
        coiled_breakouts = eval_df.filter(
            (pl.col("compression_ratio") <= 0.45)
            & (pl.col("flow_thrust") > 0.30)
            & (pl.col("z_burst") > 1.5)
        )

        if len(coiled_breakouts) < 30:
            continue

        fwd_1m_bps = coiled_breakouts["fwd_ret_1m"].to_numpy() * 10000.0
        fwd_3m_bps = coiled_breakouts["fwd_ret_3m"].to_numpy() * 10000.0

        results.append({
            "w_coil_sec": w_coil,
            "w_burst_sec": w_burst,
            "trigger_count": len(coiled_breakouts),
            "avg_fwd_1m_bps": float(np.mean(fwd_1m_bps)),
            "avg_fwd_3m_bps": float(np.mean(fwd_3m_bps)),
            "win_rate_3m_pct": float(np.mean(fwd_3m_bps > 0) * 100),
        })

    if not results:
        print("No parameter combinations met the minimum threshold of 30 triggers.")
        return pl.DataFrame()

    return pl.DataFrame(results).sort("avg_fwd_3m_bps", descending=True)
