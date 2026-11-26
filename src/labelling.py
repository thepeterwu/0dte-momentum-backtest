from datetime import timedelta

import polars as pl
import numpy as np


def first_touch_1s(
        sec_bars: pl.DataFrame,
        entry_minute_ts,
        final_minute_ts,
        entry_price: float,
        direction: str,
        target_bps: float = 7.0,
        stop_bps: float = 4.0,
):
    """Return (outcome, second timestamp, same-second tie).

    Uses ts_event/high_1s/low_1s columns. Minute timestamps label the left edge: exclude the signal minute and
    include the final minute. Outcomes are 'target', 'stop', or None. Ties resolve to 'stop'. Input must contain
    all trade seconds for the same instrument as the minute bars; seconds without trades need not be filled.
    """
    if direction not in ("long", "short"):
        raise ValueError("direction must be either 'long' or 'short'")
    if not all(x > 0 for x in (entry_price, target_bps, stop_bps)):
        raise ValueError("entry_price, target_bps and stop_bps must be positive")
    start = entry_minute_ts + timedelta(minutes=1)
    end = final_minute_ts + timedelta(minutes=1)
    window = sec_bars.filter(
        (pl.col("ts_event") >= start) & (pl.col("ts_event") < end)
    )
    if "has_trade" in window.columns:
        # Complete clock bars may contain empty seconds, not executions.
        window = window.filter(pl.col("has_trade"))
    # Duplicate timestamps cannot establish ordering either.
    window = window.group_by("ts_event").agg(
        pl.col("high_1s").max(), pl.col("low_1s").min()
    ).sort("ts_event")
    sign = 1 if direction == "long" else -1
    target_px = entry_price + sign * entry_price * target_bps / 10000.0
    stop_px = entry_price - sign * entry_price * stop_bps / 10000.0
    for ts, high, low in window.iter_rows():
        target_hit = high >= target_px if direction == "long" else low <= target_px
        stop_hit = low <= stop_px if direction == "long" else high >= stop_px
        if target_hit or stop_hit:
            return "stop" if stop_hit else "target", ts, target_hit and stop_hit
    return None, None, False


def label_momentum_episodes(
        df: pl.DataFrame,
        direction: str = "long",  # "long" or "short"
        k_baseline: int = 15,  # strictly lagged window of K bars
        z_thresh: float = 2.0,  # Z-score hurdle
        min_stop_bps: float = 4.0,  # Minimum stop floor in basis points
        target_profit_bps: float = 7.0,
        base_horizon: int = 15,
        min_horizon: int = 3,
        max_horizon: int = 25,
        cooldown_bars: int = 12,
        median_std: float = 0.0003,  # fixed baseline median std_dev ~ annualized vol of 9.5%
        sec_bars: pl.DataFrame = None,
) -> pl.DataFrame:
    """Label episodes, resolving dual-hit minutes with trade-derived 1s bars.

    Without sec_bars, dual-hit minutes conservatively stop out and are marked
    'missing_seconds'. Supplied seconds must reproduce each dual-hit minute's
    extrema, otherwise raise instead of guessing an order from incomplete data.
    target_mfe_bps remains a minute-OHLC estimate (including the exit minute).
    """
    if direction not in ["long", "short"]:
        raise ValueError("direction must be either 'long' or 'short'")
    if sec_bars is not None:
        if "has_trade" in sec_bars.columns:
            sec_bars = sec_bars.filter(pl.col("has_trade"))
        sec_bars = sec_bars.select("ts_event", "high_1s", "low_1s").sort("ts_event")
        timestamps = df["ts_event"].to_list()

    def resolve_dual_hit(s, entry_price):
        if sec_bars is None:
            return "stop", "missing_seconds"
        minute = timestamps[s]
        start = int(sec_bars["ts_event"].search_sorted(minute, side="left"))
        end = int(sec_bars["ts_event"].search_sorted(minute + timedelta(minutes=1), side="left"))
        seconds = sec_bars.slice(start, end - start)
        if (seconds.is_empty()
                or seconds["high_1s"].null_count() or seconds["low_1s"].null_count()
                or not np.isclose(seconds["high_1s"].max(), highs[s], rtol=0, atol=1e-9)
                or not np.isclose(seconds["low_1s"].min(), lows[s], rtol=0, atol=1e-9)):
            raise ValueError(f"1s bars do not reproduce dual-hit minute {minute}")
        # Earlier minutes touched neither barrier; only this minute needs resolving.
        outcome, _, tied = first_touch_1s(
            seconds, minute - timedelta(minutes=1), minute, entry_price,
            direction, target_profit_bps, min_stop_bps,
        )
        if outcome is None:
            raise ValueError(f"No 1s barrier touch found in dual-hit minute {minute}")
        return outcome, "same_second_stop" if tied else "resolved_1s"

    # Compute strictly lagged baselines within each day
    df = (
        df.with_columns([
            # Strictly lagged 1-minute return within session
            pl.col("ret_1m").shift(1).over("trade_date").alias("ret_1m_lagged"),
        ])
        .with_columns([
            # Mean return drift (identical for both methods)
            (
                pl.col("ret_1m_lagged")
                .rolling_mean(window_size=k_baseline, min_samples=1)
                .over("trade_date")
                .fill_null(0.0)
                .alias("mu_base")
            ),
            # Close-to-close volatility baseline
            (
                pl.col("ret_1m_lagged")
                .rolling_std(window_size=k_baseline, min_samples=2)
                .over("trade_date")
                .fill_null(0.0003)
                .alias("std_dev_base_c2c")
            ),
        ])
        .with_columns([
            (
                    (pl.col("ret_1m") - pl.col("mu_base"))
                    / (pl.col("std_dev_base_c2c") + 1e-6)
            ).alias("z_impulse_c2c"),
        ])
        .drop(["ret_1m_lagged"])
    )

    active_z = df["z_impulse_c2c"].to_numpy()
    active_std = df["std_dev_base_c2c"].to_numpy()
    active_impulse_col = "z_impulse_c2c"
    signal_eligible = (
        df["signal_eligible"].fill_null(False).to_numpy()
        if "signal_eligible" in df.columns else np.ones(len(df), dtype=bool)
    )
    box_exp_short = df["max_intra_box_expansion_short"].to_numpy()
    thrust_5s = df["exit_flow_thrust_5s"].to_numpy()
    dist_low_15m = df["dist_lowest_15m_bps"].to_numpy()

    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    trade_dates = df["trade_date"].to_numpy()
    n = len(df)

    labels = np.zeros(n, dtype=np.int32)
    mfe_bps = np.zeros(n, dtype=np.float64)
    realized_pnl_bps = np.zeros(n, dtype=np.float64)
    end_indices = np.full(n, -1, dtype=np.int32)
    is_candidate = np.zeros(n, dtype=bool)
    dual_hit_minute = np.zeros(n, dtype=bool)
    barrier_resolution = ["not_needed"] * n

    # Pre-calculate day boundary indices for hard session stops
    day_changed = trade_dates[1:] != trade_dates[:-1]
    day_end_indices = np.where(day_changed)[0]

    last_bar_of_day = np.zeros(n, dtype=np.int32)
    curr_end_ptr = 0
    for i in range(n):
        if (
                curr_end_ptr < len(day_end_indices)
                and i > day_end_indices[curr_end_ptr]
        ):
            curr_end_ptr += 1
        last_bar_of_day[i] = (
            day_end_indices[curr_end_ptr]
            if curr_end_ptr < len(day_end_indices)
            else n - 1
        )

    # Horizon at time t: H_t = base_horizon * (median_std / sigma_t)
    scaled_horizons = np.round(
        base_horizon * (median_std / (active_std + 1e-8))
    ).astype(np.int32)
    dynamic_horizons = np.clip(scaled_horizons, min_horizon, max_horizon)

    # Path-dependent evaluation
    t = k_baseline + 1
    while t < n - max_horizon:
        p_start = closes[t]
        if not signal_eligible[t] or not np.isfinite(p_start) or p_start <= 0.0:
            t += 1
            continue

        # Stop distance in price terms
        vol_stop = (min_stop_bps / 10000.0) * p_start
        profit_target = (target_profit_bps / 10000.0) * p_start

        # Hard boundary: Cannot exceed horizon OR the end of the current trading day
        intraday_limit = last_bar_of_day[t]
        current_horizon = int(dynamic_horizons[t])
        tau_max = min(t + current_horizon, intraday_limit)

        if (intraday_limit - t) < min_horizon:
            t += 1
            continue

        triggered = False

        if direction == "long" and active_z[t] >= z_thresh:
            is_candidate[t] = True
            # Peak starts at entry price, not entry candle's high
            peak = p_start
            tau_end = tau_max
            exit_price = closes[tau_max]  # Default exit if timed out

            for s in range(t + 1, tau_max + 1):
                if highs[s] > peak:
                    peak = highs[s]

                target_hit = highs[s] >= p_start + profit_target
                stop_hit = lows[s] <= p_start - vol_stop
                if target_hit and stop_hit:
                    dual_hit_minute[t] = True
                    outcome, barrier_resolution[t] = resolve_dual_hit(s, p_start)
                    tau_end = s
                    labels[t] = int(outcome == "target")
                    exit_price = p_start + profit_target if labels[t] else p_start - vol_stop
                    break

                # UPPER BARRIER: Take profit immediately on expansion target hit
                if target_hit:
                    tau_end = s
                    exit_price = p_start + profit_target
                    labels[t] = 1
                    break

                # LOWER BARRIER: Fixed stop loss
                if stop_hit:
                    tau_end = s
                    exit_price = p_start - vol_stop
                    labels[t] = 0
                    break

            realized_mfe = (peak - p_start) / p_start * 10000.0
            realized_pnl = (exit_price - p_start) / p_start * 10000.0
            mfe_bps[t] = realized_mfe
            realized_pnl_bps[t] = realized_pnl
            end_indices[t] = tau_end

            triggered = True
            t = min(max(tau_end + 1, t + cooldown_bars), intraday_limit + 1)

        elif direction == "short":
            is_short_impulse = active_z[t] <= -z_thresh
            # is_box_break = box_exp_short[t] > 0.50    # price below 30s consolidation
            # # Exclude bars where heavy selling (< -0.30) fails to breach/threaten 15m support (> 0 bps)
            # is_absorption_trap = (thrust_5s[t] < -0.30) and (dist_low_15m[t] > 0.0)

            if is_short_impulse:  # and is_box_break and (not is_absorption_trap):
                is_candidate[t] = True
                # Trough starts at entry price, not entry candle's low
                trough = p_start
                tau_end = tau_max
                exit_price = closes[tau_max]  # Default exit if timed out

                for s in range(t + 1, tau_max + 1):
                    if lows[s] < trough:
                        trough = lows[s]

                    target_hit = lows[s] <= p_start - profit_target
                    stop_hit = highs[s] >= p_start + vol_stop
                    if target_hit and stop_hit:
                        dual_hit_minute[t] = True
                        outcome, barrier_resolution[t] = resolve_dual_hit(s, p_start)
                        tau_end = s
                        labels[t] = int(outcome == "target")
                        exit_price = p_start - profit_target if labels[t] else p_start + vol_stop
                        break

                    # LOWER BARRIER: Take profit immediately on downward expansion hit
                    if target_hit:
                        tau_end = s
                        exit_price = p_start - profit_target
                        labels[t] = 1
                        break

                    # UPPER BARRIER: Fixed stop loss (bounce check)
                    if stop_hit:
                        tau_end = s
                        exit_price = p_start + vol_stop
                        labels[t] = 0
                        break

                realized_mfe = (p_start - trough) / p_start * 10000.0
                realized_pnl = (p_start - exit_price) / p_start * 10000.0
                mfe_bps[t] = realized_mfe
                realized_pnl_bps[t] = realized_pnl
                end_indices[t] = tau_end

                triggered = True
                t = min(max(tau_end + 1, t + cooldown_bars), intraday_limit + 1)

        if not triggered:
            t += 1

    # Alias active Z-score to 'z_impulse' for downstream compatibility
    return df.with_columns([
        pl.col(active_impulse_col).alias("z_impulse"),
        pl.Series("target_label", labels),
        pl.Series("target_mfe_bps", mfe_bps),
        pl.Series("target_end_idx", end_indices),
        pl.Series("is_candidate", is_candidate),
        pl.Series("target_dual_hit_minute", dual_hit_minute),
        pl.Series("target_barrier_resolution", barrier_resolution),
        pl.Series("dynamic_horizon", dynamic_horizons),
        pl.Series("target_hypothetical_return_bps", realized_pnl_bps),
        pl.lit(direction).alias("momentum_direction"),
    ])
