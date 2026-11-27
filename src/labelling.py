import json
import warnings
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import polars as pl

from src.trading_calendar import session_bounds


DEFAULT_WARNING_LOG = Path(__file__).resolve().parents[1] / "logs" / "label_warnings.jsonl"


def _write_outcome_warnings(records, warning_log):
    """Append auditable records and emit one summary per labelling call."""
    if not records:
        return

    run_id = uuid4().hex
    logged_at = datetime.now(timezone.utc).isoformat()
    destination = "file logging disabled"

    if warning_log is not None:
        path = Path(warning_log)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(
                        dict(record, run_id=run_id, logged_at=logged_at), allow_nan=False,
                    ) + "\n")
            destination = str(path.resolve())
        except OSError as exc:
            destination = f"could not write {path}: {exc}"

    counts = dict(Counter(record["reason"] for record in records))
    warnings.warn(
        f"Excluded {len(records)} unusable {records[0]['direction']} outcomes: "
        f"{counts}. Details: {destination}", RuntimeWarning, stacklevel=3,
    )


def usable_target_mask(df: pl.DataFrame) -> pl.Series:
    """One shared sample gate for training, evaluation and event plots."""
    return df.select(
        (pl.col("is_candidate") & pl.col("target_valid")
         & pl.col("target_label").is_in([0, 1])
         & pl.col("target_hypothetical_return_bps").is_finite()
         & pl.col("target_mfe_bps").is_finite()
         & (pl.col("target_end_idx") >= 0)).fill_null(False).alias("usable")
    ).to_series()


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
        base_horizon: int = 15,  # Minutes at the reference volatility.
        min_horizon: int = 3,  # Minimum remaining minutes required at entry.
        max_horizon: int = 25,  # Maximum forward holding window in minutes.
        cooldown_bars: int = 12,  # Minimum clock minutes between candidate entries.
        median_std: float = 0.0003,  # fixed baseline median std_dev ~ annualized vol of 9.5%
        sec_bars: pl.DataFrame = None,
        warning_log=DEFAULT_WARNING_LOG,  # Append JSONL evidence; None disables file logging.
) -> pl.DataFrame:
    """Label episodes, resolving dual-hit minutes with trade-derived 1s bars.

    Unusable candidates retain their rows, but all outcome fields become null.
    Only target_valid candidates may enter training or evaluation. Missing or
    inconsistent executions warn and continue; see docs/target_validity.md.
    Timeouts always have label 0, including positive hypothetical returns.
    target_mfe_bps remains a minute-OHLC estimate (including the exit minute).
    """
    if direction not in ["long", "short"]:
        raise ValueError("direction must be either 'long' or 'short'")
    if not (k_baseline >= 2 and 1 <= min_horizon <= max_horizon
            and base_horizon > 0 and cooldown_bars >= 1):
        raise ValueError("Invalid baseline, horizon or cooldown parameters")
    if not all(np.isfinite(x) and x > 0 for x in (z_thresh, min_stop_bps, target_profit_bps, median_std)):
        raise ValueError("Thresholds and reference volatility must be positive and finite")

    timestamps = df["ts_event"].to_list()
    if df["ts_event"].null_count() or not df["ts_event"].is_sorted() or len(set(timestamps)) != len(df):
        raise ValueError("Minute timestamps must be present, unique and sorted")
    minute_index = {ts: i for i, ts in enumerate(timestamps)}

    if sec_bars is not None:
        if "has_trade" in sec_bars.columns:
            sec_bars = sec_bars.filter(pl.col("has_trade"))
        sec_bars = sec_bars.select("ts_event", "high_1s", "low_1s").sort("ts_event")

    def resolve_dual_hit(s, entry_price):
        if sec_bars is None:
            return None, "missing_barrier_seconds", {"second_count": 0}
        minute = timestamps[s]
        start = int(sec_bars["ts_event"].search_sorted(minute, side="left"))
        end = int(sec_bars["ts_event"].search_sorted(minute + timedelta(minutes=1), side="left"))
        seconds = sec_bars.slice(start, end - start)
        invalid_seconds = seconds.filter(
            (~pl.col("high_1s").is_finite() | ~pl.col("low_1s").is_finite()
             | (pl.col("low_1s") <= 0) | (pl.col("high_1s") < pl.col("low_1s"))).fill_null(True)
        )
        evidence = {
            "second_count": seconds.height,
            "invalid_second_count": invalid_seconds.height,
            "second_high": price_or_none(seconds["high_1s"].max()),
            "second_low": price_or_none(seconds["low_1s"].min()),
        }
        if not invalid_seconds.is_empty():
            evidence["first_invalid_second"] = invalid_seconds["ts_event"][0].isoformat()
        if seconds.is_empty():
            return None, "missing_barrier_seconds", evidence
        if (invalid_seconds.height
                or not np.isclose(seconds["high_1s"].max(), highs[s], rtol=0, atol=1e-9)
                or not np.isclose(seconds["low_1s"].min(), lows[s], rtol=0, atol=1e-9)):
            return None, "inconsistent_barrier_seconds", evidence
        # Earlier minutes touched neither barrier; only this minute needs resolving.
        outcome, _, tied = first_touch_1s(
            seconds, minute - timedelta(minutes=1), minute, entry_price,
            direction, target_profit_bps, min_stop_bps,
        )
        if outcome is None:
            return None, "inconsistent_barrier_seconds", evidence
        return outcome, "same_second_stop" if tied else "resolved_1s", evidence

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
    signal_eligible = (
        df["signal_eligible"].fill_null(False).to_numpy()
        if "signal_eligible" in df.columns else np.ones(len(df), dtype=bool)
    )
    has_trade = (
        df["has_trade"].fill_null(True).to_numpy()
        if "has_trade" in df.columns else np.ones(len(df), dtype=bool)
    )
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)

    # Outcome arrays: unlabelled rows and unusable candidates remain null.
    labels = [None] * n
    mfe_bps = [None] * n
    hypothetical_returns = [None] * n
    end_indices = [None] * n
    dual_hit_minute = [None] * n
    barrier_resolution = [None] * n
    is_candidate = np.zeros(n, dtype=bool)
    target_valid = np.zeros(n, dtype=bool)
    invalid_reasons = [None] * n
    warning_records = []

    # Session metadata comes from bar generation, including explicit overrides.
    # External minute frames use the same reviewed exchange calendar.
    if "session_close" in df.columns:
        session_closes = df["session_close"].to_list()
    else:
        bounds_by_date = {day: session_bounds(day) for day in df["trade_date"].unique()}
        session_closes = [
            bounds_by_date[day][1] if bounds_by_date[day] else None
            for day in df["trade_date"]
        ]
    if any(close is None or ts >= close for ts, close in zip(timestamps, session_closes)):
        raise ValueError("Minute bars require a scheduled session close after their timestamps")

    # Horizon at entry depends only on the lagged volatility estimate.
    scaled_horizons = np.round(base_horizon * median_std / (active_std + 1e-8))
    dynamic_horizons = np.clip(
        np.nan_to_num(scaled_horizons, nan=base_horizon, posinf=max_horizon, neginf=min_horizon),
        min_horizon, max_horizon,
    ).astype(np.int32)

    def price_or_none(value):
        return float(value) if value is not None and np.isfinite(value) else None

    def valid_price(value):
        return value is not None and np.isfinite(value) and value > 0

    def invalidate(t, reason, problem_ts, problem_idx=None, extra=None):
        invalid_reasons[t] = reason
        evidence = {"entry_close": price_or_none(closes[t])}
        if problem_idx is not None:
            evidence.update(
                high=price_or_none(highs[problem_idx]),
                low=price_or_none(lows[problem_idx]),
                close=price_or_none(closes[problem_idx]),
                has_trade=bool(has_trade[problem_idx]),
            )
        evidence.update(extra or {})
        warning_records.append({
            "candidate_ts": timestamps[t].isoformat(), "direction": direction,
            "reason": reason, "problem_ts": problem_ts.isoformat(), "evidence": evidence,
        })

    # Walk the full clock. A missing row cannot shorten a holding horizon.
    sign = 1 if direction == "long" else -1
    next_entry = None
    for t in range(k_baseline + 1, n):
        entry_ts = timestamps[t]
        if next_entry is not None and entry_ts < next_entry:
            continue
        if not signal_eligible[t] or not np.isfinite(active_z[t]) or sign * active_z[t] < z_thresh:
            continue

        last_minute = session_closes[t] - timedelta(minutes=1)
        remaining = int((last_minute - entry_ts).total_seconds() // 60)
        if remaining < min_horizon:
            continue

        horizon = min(int(dynamic_horizons[t]), remaining)
        planned_end = entry_ts + timedelta(minutes=horizon)
        is_candidate[t] = True
        entry_price = closes[t]
        exit_price = None
        tau_end = None
        outcome = "timeout"
        resolution = "not_needed"
        dual_hit = False
        best_price = entry_price

        if not valid_price(entry_price):
            # Entry close is missing, non-finite or non-positive.
            invalidate(t, "invalid_entry_price", entry_ts, t)
        else:
            target_price = entry_price + sign * entry_price * target_profit_bps / 10000
            stop_price = entry_price - sign * entry_price * min_stop_bps / 10000

            for offset in range(1, horizon + 1):
                problem_ts = entry_ts + timedelta(minutes=offset)
                s = minute_index.get(problem_ts)
                if s is None:
                    # An absent clock row is different from a present no-trade bar.
                    invalidate(t, "missing_minute", problem_ts)
                    break

                if has_trade[s]:
                    if not (valid_price(highs[s]) and valid_price(lows[s]) and highs[s] >= lows[s]):
                        # A traded minute needs usable extrema to test both barriers.
                        invalidate(t, "invalid_path_prices", problem_ts, s)
                        break

                    best_price = max(best_price, highs[s]) if sign == 1 else min(best_price, lows[s])
                    target_hit = highs[s] >= target_price if sign == 1 else lows[s] <= target_price
                    stop_hit = lows[s] <= stop_price if sign == 1 else highs[s] >= stop_price

                    if target_hit and stop_hit:
                        dual_hit = True
                        outcome, resolution, evidence = resolve_dual_hit(s, entry_price)
                        if outcome is None:
                            invalidate(t, resolution, problem_ts, s, evidence)
                            break
                    elif target_hit or stop_hit:
                        outcome = "target" if target_hit else "stop"

                    if outcome in ("target", "stop"):
                        exit_price = target_price if outcome == "target" else stop_price
                        tau_end = s
                        break

                if offset == horizon:
                    # A stale reference price is not an observed timeout execution.
                    if not has_trade[s] or not valid_price(closes[s]):
                        invalidate(t, "invalid_timeout_price", problem_ts, s)
                    else:
                        exit_price = closes[s]
                        tau_end = s

        if invalid_reasons[t] is None:
            target_valid[t] = True
            labels[t] = int(outcome == "target")
            mfe_bps[t] = sign * (best_price - entry_price) / entry_price * 10000
            hypothetical_returns[t] = sign * (exit_price - entry_price) / entry_price * 10000
            end_indices[t] = tau_end
            dual_hit_minute[t] = dual_hit
            barrier_resolution[t] = resolution
            episode_end = timestamps[tau_end]
        else:
            # Unknown exits reserve the planned window; do not invent an early exit.
            episode_end = planned_end

        next_entry = min(
            max(episode_end + timedelta(minutes=1), entry_ts + timedelta(minutes=cooldown_bars)),
            session_closes[t],
        )

    _write_outcome_warnings(warning_records, warning_log)

    # Labelled frame: preserve every clock row and its original positional index.
    return df.with_columns([
        pl.col("z_impulse_c2c").alias("z_impulse"),
        pl.Series("target_label", labels, dtype=pl.Int32),
        pl.Series("target_mfe_bps", mfe_bps, dtype=pl.Float64),
        pl.Series("target_end_idx", end_indices, dtype=pl.Int32),
        pl.Series("is_candidate", is_candidate),
        pl.Series("target_dual_hit_minute", dual_hit_minute, dtype=pl.Boolean),
        pl.Series("target_barrier_resolution", barrier_resolution, dtype=pl.String),
        pl.Series("dynamic_horizon", dynamic_horizons),
        pl.Series("target_hypothetical_return_bps", hypothetical_returns, dtype=pl.Float64),
        pl.Series("target_valid", target_valid),
        pl.Series("target_invalid_reason", invalid_reasons, dtype=pl.String),
        pl.lit(direction).alias("momentum_direction"),
    ])
