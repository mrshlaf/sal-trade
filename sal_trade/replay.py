"""Causal candle replay for a single symbol under explicit execution assumptions.

This module never imports MT5 or the live engine. It cannot reproduce broker
queues, tick paths, nonlinear currency conversion, or portfolio correlation.
"""

from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import math
import time

import numpy as np
import pandas as pd

from sal_trade import retest, strategy
from sal_trade.ft_strategy import get_strategy_adapter
from sal_trade.trade_costs import estimate_trade_costs


TF_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
# Mirrors mt5_client.get_multi_timeframe_ohlcv (220 bars for 1h/4h/1d, else 120).
LIVE_TF_BARS = {"5m": 120, "15m": 120, "30m": 120, "1h": 220, "4h": 220, "1d": 220}
BASE_TF_LABELS = {1: "1m", 5: "5m", 15: "15m", 60: "1h", 240: "4h"}


@dataclass(frozen=True)
class ReplaySpec:
    symbol: str
    volume: float
    money_per_price_unit_per_lot: float
    spread_price: float
    point: float
    tick_size: float
    digits: int
    base_minutes: int = 1
    volume_min: float = .01
    volume_step: float = .01
    volume_max: float = 100
    stops_level_points: float = 0
    freeze_level_points: float = 0

    def validate(self):
        positive = (self.volume, self.money_per_price_unit_per_lot, self.point,
                    self.tick_size, self.volume_min, self.volume_step, self.volume_max)
        if not self.symbol or not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Explicit positive symbol, volume and linear monetary specifications required")
        if not all(math.isfinite(v) and v >= 0 for v in (self.spread_price, self.stops_level_points, self.freeze_level_points)):
            raise ValueError("Spread and stop-distance assumptions must be finite and nonnegative")
        if self.base_minutes not in BASE_TF_LABELS or not isinstance(self.digits, int) or not 0 <= self.digits <= 12:
            raise ValueError("Replay supports base_minutes in (1, 5, 15, 60, 240) and digits 0..12")
        if not self.volume_min <= self.volume <= self.volume_max:
            raise ValueError("Replay volume is outside explicit broker bounds")
        units = self.volume / self.volume_step
        if not math.isclose(units, round(units), abs_tol=1e-8):
            raise ValueError("Replay volume must already follow the explicit broker volume step")


def validate_candles(frame, base_minutes=1):
    required = {"date", "open", "high", "low", "close"}
    if not isinstance(frame, pd.DataFrame) or not required <= set(frame.columns):
        raise ValueError("Candle CSV requires date/open/high/low/close; trade snapshots cannot replay entry signals")
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], utc=True, errors="raise")
    if result.empty or result["date"].isna().any() or result["date"].duplicated().any():
        raise ValueError("Candles must contain unique valid timestamps")
    if not result["date"].is_monotonic_increasing:
        raise ValueError("Candles must be ordered chronologically")
    if not (result["date"].dt.floor(f"{base_minutes}min") == result["date"]).all():
        raise ValueError("Candle timestamps must be aligned UTC opening times")
    for key in ("open", "high", "low", "close"):
        result[key] = pd.to_numeric(result[key], errors="raise")
    values = result[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values <= 0).any()
            or (values[:, 1] < np.maximum(values[:, 0], values[:, 3])).any()
            or (values[:, 2] > np.minimum(values[:, 0], values[:, 3])).any()):
        raise ValueError("Candles contain invalid OHLC prices")
    return result.reset_index(drop=True)


def closed_timeframes(candles, cutoff, base_minutes=1, *, max_history=250):
    """Aggregate only complete bins whose closing timestamp is <= cutoff."""
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        raise ValueError("As-of cutoff must include a timezone")
    closed = candles[candles["date"] + pd.Timedelta(minutes=base_minutes) <= cutoff]
    indexed = closed.set_index("date")
    result = {}
    for name, minutes in TF_MINUTES.items():
        if minutes < base_minutes or minutes % base_minutes:
            continue
        bins = indexed.resample(f"{minutes}min", origin="start_day", label="left", closed="left")
        aggregated = bins.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        if "volume" in indexed:
            # Leave the volume unknown if even one recorded source bar lacks valid tick volume.
            volume = pd.to_numeric(indexed["volume"], errors="coerce")
            volume = volume.where(np.isfinite(volume) & (volume >= 0))
            volume_bins = volume.resample(f"{minutes}min", origin="start_day", label="left", closed="left")
            aggregated["volume"] = volume_bins.sum(min_count=1).where(volume_bins.count() == bins.size())
        count = bins["close"].count()
        # Accept any closed bin with >= 1 bar so tickless minutes and daily rollover breaks
        # do not discard 16%-20% of 4h/1h bars (matches MT5 live HTF bar availability).
        complete = (count > 0) & (aggregated.index + pd.Timedelta(minutes=minutes) <= cutoff)
        result[name] = aggregated[complete].dropna(subset=["open", "high", "low", "close"]).reset_index()
        if max_history is not None:
            result[name] = result[name].tail(max_history)
    return result


def _grid(price, spec, upward):
    from decimal import ROUND_HALF_EVEN
    units = Decimal(str(price)) / Decimal(str(spec.tick_size))
    nearest = units.to_integral_value(rounding=ROUND_HALF_EVEN)
    if abs(units - nearest) <= Decimal("1e-8"):
        units = nearest
    return float(units.to_integral_value(rounding=ROUND_CEILING if upward else ROUND_FLOOR)
                 * Decimal(str(spec.tick_size)))


def _profit(spec, side, entry, exit_price, volume=None):
    vol = spec.volume if volume is None else volume
    return (exit_price - entry) * (1 if side == "BUY" else -1) * vol * spec.money_per_price_unit_per_lot


def barrier_exit(position, row, spec):
    """Use pre-existing stops only; stop wins ties and gaps receive adverse fills."""
    sign = 1 if position["direction"] == "BUY" else -1
    spread = 0 if sign == 1 else spec.spread_price
    opened, high, low = (float(row[key]) + spread for key in ("open", "high", "low"))
    sl, tp = position["sl"], position["tp"]
    if (opened <= sl if sign == 1 else opened >= sl):
        return opened - sign * position["slippage_price"], "STOP_GAP"
    if (opened >= tp if sign == 1 else opened <= tp):
        return tp - sign * position["slippage_price"], "TARGET_GAP"
    stop_hit = low <= sl if sign == 1 else high >= sl
    target_hit = high >= tp if sign == 1 else low <= tp
    if stop_hit:
        return sl - sign * position["slippage_price"], "STOP_TIE" if target_hit else "STOP_LOSS"
    if target_hit:
        return tp - sign * position["slippage_price"], "TAKE_PROFIT"
    return None


def evaluate_predictions(predictions, candles, spec, horizon=48):
    """Evaluate prospective close-sampled barriers; incomplete horizons are censored."""
    if not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("Evaluation horizon must be a positive number of candles")
    evaluated = []
    censored = 0
    step = pd.Timedelta(minutes=spec.base_minutes)
    for prediction in predictions:
        future = candles.iloc[prediction["start_index"]:prediction["start_index"] + horizon]
        if len(future) < horizon or not (future["date"].diff().iloc[1:] == step).all():
            censored += 1
            continue
        side = prediction["direction"]
        observed = "unresolved"
        for price in future["close"].to_numpy(dtype=float):
            if side == "SELL":
                price += spec.spread_price
            if (price >= prediction["tp"] if side == "BUY" else price <= prediction["tp"]):
                observed = "target"
                break
            if (price <= prediction["sl"] if side == "BUY" else price >= prediction["sl"]):
                observed = "stop"
                break
        probabilities = np.array([prediction[key] for key in ("target_pct", "stop_pct", "unresolved_pct")]) / 100
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or probabilities.sum() <= 0):
            raise ValueError("Predictions must contain finite nonnegative probability mass")
        probabilities /= probabilities.sum()
        outcome = np.array([observed == key for key in ("target", "stop", "unresolved")], dtype=float)
        evaluated.append({"signal_time": prediction["signal_time"], "observed": observed,
                          "target_probability": float(probabilities[0]),
                          "brier_multiclass": float(np.square(probabilities - outcome).sum())})
    bins = []
    for lower in range(0, 100, 10):
        samples = [row for row in evaluated if lower / 100 <= row["target_probability"] < (lower + 10) / 100
                   or lower == 90 and row["target_probability"] == 1]
        if samples:
            bins.append({"lower_pct": lower, "upper_pct": lower + 10, "sample_count": len(samples),
                         "mean_predicted_target_pct": 100 * sum(r["target_probability"] for r in samples) / len(samples),
                         "observed_target_pct": 100 * sum(r["observed"] == "target" for r in samples) / len(samples)})
    return {"calibrated": False, "automatic_filter_enabled": False,
            "horizon_bars": horizon, "horizon_minutes": horizon * spec.base_minutes,
            "outcome_basis": "future_closing_side_candle_closes (bid BUY, bid+spread SELL); excludes intrabar wicks",
            "prediction_count": len(predictions), "evaluated_count": len(evaluated), "censored_count": censored,
            "brier_multiclass": sum(r["brier_multiclass"] for r in evaluated) / len(evaluated) if evaluated else None,
            "outcome_counts": {key: sum(r["observed"] == key for r in evaluated) for key in ("target", "stop", "unresolved")},
            "bins": bins, "observations": evaluated,
            "limitation": "Descriptive held-forward evaluation only; overlapping observations are dependent, no fitted calibration or profitability claim"}


def calibrate_observations(observations, horizon_minutes, *, min_train=100, min_holdout=50,
                           holdout_fraction=.25):
    """Fit binary target-event isotonic reliability on a purged past-only split.

    Stop and unresolved outcomes both mean that the target event did not occur.
    This does not fit their individual probabilities or activate a live filter.
    """
    if (not isinstance(min_train, int) or not isinstance(min_holdout, int)
            or min_train < 2 or min_holdout < 2
            or not math.isfinite(horizon_minutes) or horizon_minutes <= 0
            or not math.isfinite(holdout_fraction) or not 0 < holdout_fraction < 1):
        raise ValueError("Calibration requires positive horizon, sample minimums >=2 and a valid holdout fraction")
    result = {"available": False, "fitted_offline": False, "live_calibrated": False,
              "automatic_filter_enabled": False,
              "method": "binary_target_monotone_PAVA_step_mapping",
              "target_definition": "TP reached before SL within the close-sampled horizon; stop/unresolved are non-target",
              "horizon_minutes": horizon_minutes, "minimum_train": min_train,
              "minimum_holdout": min_holdout, "holdout_fraction": holdout_fraction,
              "observation_count": len(observations), "training_count": 0,
              "holdout_count": 0, "purged_count": 0, "mapping": [],
              "reason": "Insufficient observations for chronological training and holdout",
              "limitation": "Offline fit only; overlapping outcomes remain dependent, sample thresholds are safeguards rather than proof of validity"}
    rows = []
    for observation in observations:
        timestamp = pd.Timestamp(observation["signal_time"])
        probability = float(observation["target_probability"])
        if (timestamp.tzinfo is None or pd.isna(timestamp)
                or not math.isfinite(probability) or not 0 <= probability <= 1
                or observation["observed"] not in ("target", "stop", "unresolved")):
            raise ValueError("Calibration observations require valid timestamps, probabilities and observed outcomes")
        rows.append({"timestamp": timestamp.tz_convert("UTC"), "probability": probability,
                     "target": int(observation["observed"] == "target")})
    rows.sort(key=lambda row: row["timestamp"])
    if len({row["timestamp"] for row in rows}) != len(rows):
        raise ValueError("Calibration observations must have unique signal timestamps")
    if len(rows) < min_train + min_holdout:
        return result
    split = int(len(rows) * (1 - holdout_fraction))
    holdout = rows[split:]
    if not holdout:
        return result
    boundary = holdout[0]["timestamp"]
    duration = pd.Timedelta(minutes=horizon_minutes)
    train = [row for row in rows[:split] if row["timestamp"] + duration <= boundary]
    result.update(training_count=len(train), holdout_count=len(holdout),
                  purged_count=split - len(train), holdout_start=boundary.isoformat())
    if len(train) < min_train or len(holdout) < min_holdout:
        result["reason"] = "Insufficient samples after chronological split and full-horizon purge"
        return result
    result.update(training_target_count=sum(row["target"] for row in train),
                  training_non_target_count=sum(not row["target"] for row in train),
                  holdout_target_count=sum(row["target"] for row in holdout),
                  holdout_non_target_count=sum(not row["target"] for row in holdout))
    if not result["training_target_count"] or not result["training_non_target_count"]:
        result["reason"] = "Training outcomes contain only one class; no nondegenerate target calibration fitted"
        return result

    grouped = {}
    for row in train:
        group = grouped.setdefault(row["probability"], {"count": 0, "targets": 0})
        group["count"] += 1
        group["targets"] += row["target"]
    blocks = []
    for probability, group in sorted(grouped.items()):
        blocks.append({"raw_lower": probability, "raw_upper": probability, **group})
        while len(blocks) >= 2 and (blocks[-2]["targets"] / blocks[-2]["count"]
                                    > blocks[-1]["targets"] / blocks[-1]["count"]):
            right, left = blocks.pop(), blocks.pop()
            blocks.append({"raw_lower": left["raw_lower"], "raw_upper": right["raw_upper"],
                           "count": left["count"] + right["count"],
                           "targets": left["targets"] + right["targets"]})
    mapping = [{**block, "target_probability": block["targets"] / block["count"]} for block in blocks]
    cutpoints = [(left["raw_upper"] + right["raw_lower"]) / 2
                 for left, right in zip(mapping, mapping[1:])]

    def predict(probability):
        index = sum(probability > boundary for boundary in cutpoints)
        return mapping[index]["target_probability"]

    predictions = []
    for row in holdout:
        calibrated = predict(row["probability"])
        predictions.append({"signal_time": row["timestamp"].isoformat(), "observed_target": row["target"],
                            "raw_target_probability": row["probability"],
                            "calibrated_target_probability": calibrated,
                            "calibrated_non_target_probability": 1 - calibrated})
    raw_brier = sum((row["raw_target_probability"] - row["observed_target"]) ** 2 for row in predictions) / len(predictions)
    calibrated_brier = sum((row["calibrated_target_probability"] - row["observed_target"]) ** 2 for row in predictions) / len(predictions)
    result.update(available=True, fitted_offline=True, reason=None,
                  training_start=train[0]["timestamp"].isoformat(),
                  training_end=train[-1]["timestamp"].isoformat(),
                  latest_training_outcome_end=(train[-1]["timestamp"] + duration).isoformat(),
                  holdout_end=holdout[-1]["timestamp"].isoformat(),
                  mapping=mapping, mapping_cutpoints=cutpoints,
                  mapping_rule="Clamp to endpoint blocks; choose left block on cutpoint equality",
                  raw_binary_brier_holdout=raw_brier,
                  calibrated_binary_brier_holdout=calibrated_brier,
                  holdout_brier_improved=calibrated_brier < raw_brier,
                  holdout_predictions=predictions)
    return result


def _partial_close_fraction(spec, ratio, volume=None):
    """Fraction of volume closable at TP1 respecting broker lot rules, or 0."""
    vol = spec.volume if volume is None else volume
    step = Decimal(str(spec.volume_step))
    closed = float((Decimal(str(vol * ratio)) / step).to_integral_value(rounding=ROUND_FLOOR) * step)
    if closed < spec.volume_min or vol - closed < spec.volume_min - 1e-12:
        return 0.0
    return closed / vol


def _dynamic_replay_lot(spec, config, setup, equity, entry, sl, *, available_budget_usc=None):
    """Use the live lot rules with the replay's linear price model."""
    if not (config.get("dynamic_lot_sizing") or {}).get("enabled", False):
        return spec.volume

    from sal_trade.position_sizing import size_dynamic_volume
    from sal_trade.trade_costs import estimate_net_stop_loss

    def net_loss(volume):
        def calc_profit(side, symbol, lots, start, end):
            return _profit(spec, side, start, end, volume=lots)
        return estimate_net_stop_loss(
            config, spec.symbol, setup["direction"], volume, entry, sl, spec, calc_profit,
        )["risk_usc"]

    return size_dynamic_volume(config, setup, equity, spec, net_loss, available_budget_usc=available_budget_usc)


def replay(candles, spec, config, *, start=None, end=None, monte_carlo_replays=200,
           setup_cache=None):
    """Replay one position at a time with next-open entry and close-only stop updates.

    Opt-in live-parity features (only active when the key is present in config,
    so older configs/tests replay exactly as before):
    - partial_take_profit.enabled: TP1 partial close at trigger_r on candle close,
      remainder moved to a cost-covering BEP (live engine behaviour).
    - loss_cooldown_sec: no re-entry for this long after a losing close.

    setup_cache: optional dict shared across replays of the SAME candles and
    config (except confluence threshold and exit parameters). Signals are then
    evaluated once at threshold 0 and gated by score here, which is equivalent
    because the threshold is only used as a final pass/fail on the score.
    """
    spec.validate()
    quant_trend = str(config.get("strategy_mode", "")).lower() == "quant_trend"
    use_retest = quant_trend and retest.enabled(config)
    decision_tf = str(config.get("timeframe", "15m" if quant_trend else "1m")).lower()
    if quant_trend:
        if use_retest and spec.base_minutes not in (1, 5):
            raise ValueError("M5 retest requires 1m or 5m source candles")
        if decision_tf != "15m" or spec.base_minutes not in (1, 5, 15):
            raise ValueError("Quant Trend replay uses 1m, 5m or 15m source candles and a 15m decision timeframe")
    elif decision_tf != BASE_TF_LABELS[spec.base_minutes]:
        raise ValueError("Replay base_minutes must match the configured strategy timeframe")
    if not isinstance(monte_carlo_replays, int) or monte_carlo_replays <= 0:
        raise ValueError("Monte Carlo replay count must be a positive integer")
    candles = validate_candles(candles, spec.base_minutes)
    costs = estimate_trade_costs(config, spec.symbol, spec.volume)
    if not costs["configured"]:
        raise ValueError("Replay requires all explicit commission, swap and slippage cost assumptions")
    base_limit = float(config.get("max_daily_loss_usc", 100))
    per_trade_limit = float(config.get("max_loss_per_trade_usc", 25))
    min_rr = float(config.get("min_reward_risk", 1.25))
    # Same thresholds and defaults as risk_guardian.validate_order (live).
    min_price_rr = float(config.get("min_price_reward_risk", min_rr * 0.90))
    min_net_rr = float(config.get("min_net_reward_risk", min_rr))
    if not all(math.isfinite(v) and v > 0 for v in (base_limit, per_trade_limit, min_rr, min_price_rr, min_net_rr)):
        raise ValueError("Replay risk limits must be positive and finite")
    start = pd.Timestamp(start) if start is not None else candles["date"].iloc[0]
    end = pd.Timestamp(end) if end is not None else candles["date"].iloc[-1] + pd.Timedelta(minutes=spec.base_minutes)
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError("Replay start/end require timezone-aware ordered boundaries")
    slippage = costs["slippage_points"] * spec.point
    fixed_cost = costs["total_fixed_usc"]
    fixed_cost_per_lot = fixed_cost / spec.volume if spec.volume > 0 else 0.0
    sim_equity = float(config.get("budget", 1000.0) or 1000.0)
    strict_baseline = bool(config.get("strict_midnight_baseline", True))
    position = None
    trades, predictions, signals = [], [], []
    rejected = {}
    daily_realized, day_baseline, current_day, halted = 0.0, 0.0, None, False
    timezone = config.get("daily_timezone", "Asia/Jakarta")
    next_entry_time = candles["date"].iloc[0]
    complete_tfs = closed_timeframes(candles, end, spec.base_minutes, max_history=None)
    # Sorted close timestamps per timeframe: O(log n) "closed at or before" lookup
    # instead of filtering every frame on every candle.
    tf_close_ns = {tf: (frame["date"] + pd.Timedelta(minutes=TF_MINUTES[tf])).to_numpy(dtype="datetime64[ns]")
                   for tf, frame in complete_tfs.items()}
    last_signal_candle = None
    last_retest_slot = None
    partial_cfg = config.get("partial_take_profit", {}) if isinstance(config.get("partial_take_profit"), dict) else {}
    partial_enabled = bool(partial_cfg.get("enabled", False))
    partial_mode = str(partial_cfg.get("mode", "r_multiple") or "r_multiple").lower()
    partial_trigger = float(partial_cfg.get("trigger_r", 1.0))
    partial_trigger_pnl_pct = float(partial_cfg.get("trigger_pnl_pct", 15.0))
    partial_leverage = float(partial_cfg.get("leverage", 15.0))
    partial_ratio = float(partial_cfg.get("ratio", 0.35))
    partial_move_bep = bool(partial_cfg.get("move_sl_to_bep", True))
    loss_cooldown = pd.Timedelta(seconds=float(config.get("loss_cooldown_sec", 0) or 0))
    prot_cfg = config.get("protections") or {}
    prot_enabled = any((prot_cfg.get(k) or {}).get("enabled") for k in ("stoploss_guard", "symbol_performance"))
    evaluate_protections = None
    if prot_enabled:
        from sal_trade.protections import evaluate as evaluate_protections
    protection_results = []
    threshold = config.get("confluence_threshold_pct")
    threshold = float(threshold) if threshold is not None else None

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    def position_pnl(price):
        """Gross PnL of the open remainder plus already realized partial PnL."""
        return (_profit(spec, position["direction"], position["entry"], price, volume=position["volume"]) * position["remaining"]
                + position["partial_gross"])

    def _update_bar_excursion(row_obj):
        """Updates intrabar MFE/MAE from high/low before barrier exits clear position."""
        if not position or position["initial_risk"] <= 0:
            return
        side = position["direction"]
        spread = spec.spread_price if side == "SELL" else 0.0
        hi = float(row_obj["high"]) + spread
        lo = float(row_obj["low"]) + spread
        fav = (hi - position["entry"]) if side == "BUY" else (position["entry"] - lo)
        adv = (lo - position["entry"]) if side == "BUY" else (position["entry"] - hi)
        position["mfe_r"] = max(position["mfe_r"], fav / position["initial_risk"])
        position["mae_r"] = min(position["mae_r"], adv / position["initial_risk"])

    def finish(price, reason, when):
        nonlocal position, daily_realized, next_entry_time, sim_equity
        pos_fixed = position["fixed_cost"]
        gross = position_pnl(price)
        net = gross - pos_fixed
        sign = 1 if position["direction"] == "BUY" else -1
        exit_r = sign * (price - position["entry"]) / position["initial_risk"] if position["initial_risk"] > 0 else 0.0
        position["mfe_r"] = max(position["mfe_r"], exit_r)
        position["mae_r"] = min(position["mae_r"], exit_r)
        trades.append({"direction": position["direction"], "entry_time": position["entry_time"].isoformat(),
                       "exit_time": when.isoformat(), "entry": position["entry"], "exit": price,
                       "volume": position["volume"],
                       "initial_sl": position["initial_sl"], "final_sl": position["sl"], "tp": position["tp"],
                       "gross_pnl_usc": gross, "cost_reserve_charged_usc": pos_fixed,
                       "net_pnl_usc": net, "net_r": net / position["initial_net_risk"], "exit_reason": reason,
                       "symbol": spec.symbol, "setup_name": position.get("setup_name"),
                       "confluence_score_pct": position.get("confluence_score_pct"),
                       "rvol": position.get("rvol"), "adx": position.get("adx"),
                       "spread_atr": position.get("spread_atr"), "entry_hour_utc": position["entry_time"].hour,
                       "partial_tp_hit": position["remaining"] < 1.0,
                       "mfe_r": position["mfe_r"], "mae_r": position["mae_r"]})
        daily_realized += net
        sim_equity += net
        if prot_enabled:
            protection_results.append({"symbol": spec.symbol, "close_time": when.timestamp(), "net": net})
        next_entry_time = max(next_entry_time, when + (loss_cooldown if net < 0 else pd.Timedelta(0)))
        position = None

    def evaluate(i, history, matrix):
        if quant_trend:
            return strategy.evaluate_quant_trend_setup(
                spec.symbol, history, spread_price=spec.spread_price,
                digits=spec.digits, multi_tf_dfs=matrix, config=config,
                query_broker=False, run_ai_filter=False, as_of=candles["date"].iloc[i],
            )
        if setup_cache is None:
            return strategy.evaluate_market_setup(
                spec.symbol, history, spread_price=spec.spread_price,
                digits=spec.digits, df_htf=matrix.get("15m"), multi_tf_dfs=matrix,
                confluence_threshold_pct=threshold, config=config, query_broker=False, monte_carlo=False)
        if i not in setup_cache:
            setup_cache[i] = strategy.evaluate_market_setup(
                spec.symbol, history, spread_price=spec.spread_price,
                digits=spec.digits, df_htf=matrix.get("15m"), multi_tf_dfs=matrix,
                confluence_threshold_pct=0.0, config=config, query_broker=False, monte_carlo=False)
        cached = setup_cache[i]
        gate = threshold if threshold is not None else strategy.CONFLUENCE_THRESHOLD_PCT
        if cached.get("has_setup") and float(cached.get("confluence_score_pct") or 0.0) < gate:
            return {"has_setup": False, "reason": "confluence_below_threshold"}
        return cached

    # Rows outside [start, end) are skipped before touching any state, so
    # iterating only the window is exactly equivalent and much faster.
    dates = candles["date"]
    first_row = int(dates.searchsorted(start, side="left"))
    last_row = int(dates.searchsorted(end, side="left"))
    for i, row in candles.iloc[first_row:last_row + 1].iterrows():
        opened = row["date"]
        closed = opened + pd.Timedelta(minutes=spec.base_minutes)
        if opened < start or closed > end:
            continue
        day = opened.tz_convert(timezone).date()
        if day != current_day:
            current_day, daily_realized, halted = day, 0.0, False
            if strict_baseline and position:
                mark = float(row["open"]) + (spec.spread_price if position["direction"] == "SELL" else 0)
                day_baseline = position_pnl(mark) - position["fixed_cost"]
            else:
                day_baseline = 0.0

        position_at_open = position is not None
        if position:
            _update_bar_excursion(row)
            hit = barrier_exit(position, row, spec)
            if hit:
                finish(hit[0], hit[1], opened if "GAP" in hit[1] else closed)

        if not position_at_open and not position and opened >= next_entry_time and not halted:
            if evaluate_protections is not None and protection_results:
                prot_status = evaluate_protections(protection_results, config, opened.timestamp())
                if prot_status.get("global_pause") or spec.symbol in prot_status.get("paused_symbols", {}):
                    continue
            cutoff = np.datetime64(opened.tz_convert("UTC").tz_localize(None), "ns")
            if quant_trend:
                signal_end = int(np.searchsorted(tf_close_ns["15m"], cutoff, side="right"))
                history = complete_tfs["15m"].iloc[max(0, signal_end - 250):signal_end]
                if signal_end and (tf_close_ns["15m"][signal_end - 1] + np.timedelta64(15, "m") <= cutoff
                                   or tf_close_ns["15m"][signal_end - 1] == last_signal_candle):
                    history = history.iloc[:0]
                elif signal_end and use_retest:
                    slot = opened.floor("5min")
                    if last_retest_slot == slot:
                        history = history.iloc[:0]
                    last_retest_slot = slot
                elif signal_end:
                    last_signal_candle = tf_close_ns["15m"][signal_end - 1]
            else:
                history = candles.iloc[:i].tail(250)
            if len(history) >= 55:
                # Same bar counts the live engine requests from MT5.
                matrix = {}
                for tf, frame in complete_tfs.items():
                    stop = int(np.searchsorted(tf_close_ns[tf], cutoff, side="right"))
                    count = retest.HISTORY if use_retest and tf in retest.timeframes(config) else LIVE_TF_BARS[tf]
                    matrix[tf] = frame.iloc[max(0, stop - count):stop]
                # Same threshold/config as the live engine (it previously fell back
                # to the module default of 70% while live trades at config's 65%).
                setup = evaluate(i, history, matrix)
                if use_retest and setup.get("reason_code") not in ("WAIT_RETEST", "RETEST_DATA", "CANDLE_EXPIRED"):
                    last_signal_candle = tf_close_ns["15m"][signal_end - 1]
                if setup.get("has_setup"):
                    side = setup["direction"]
                    sign = 1 if side == "BUY" else -1
                    entry = float(row["open"]) + (spec.spread_price if side == "BUY" else 0)
                    if quant_trend and setup.get("entry_price") is not None:
                        signal_price = float(setup["entry_price"])
                        stop_dist = sign * (signal_price - setup["stop_price"])
                        target_dist = sign * (setup["target_price"] - signal_price)
                        if stop_dist > 0 and target_dist > 0:
                            drift_max = float(config.get("max_entry_drift_r", 0.35))
                            if drift_max > 0 and abs(entry - signal_price) / stop_dist > drift_max:
                                reject("price_drift")
                                continue
                            if config.get("reanchor_stops_on_fill", True):
                                setup = {**setup, "stop_price": entry - sign * stop_dist,
                                         "target_price": entry + sign * target_dist}
                    sl = _grid(setup["stop_price"], spec, upward=side == "BUY")
                    tp = _grid(setup["target_price"], spec, upward=side == "SELL")
                    signals.append({"time": opened.isoformat(), "direction": side,
                                    "signal_candle": history["date"].iloc[-1].isoformat(), "sl": sl, "tp": tp})
                    if use_retest:
                        signals[-1]["trigger_time"] = setup["trigger_time"]
                    if not (sl < entry < tp if side == "BUY" else tp < entry < sl):
                        reject("quote_crossed_stops")
                        continue
                    entry_budget = base_limit + daily_realized - day_baseline
                    trade_vol = _dynamic_replay_lot(spec, config, setup, sim_equity, entry, sl,
                                                    available_budget_usc=entry_budget)
                    if trade_vol <= 0:
                        code = (setup.get("lot_sizing") or {}).get("code")
                        reject("min_lot_over_max_risk" if code in (None, "MIN_LOT_OVER_RISK") else code.lower())
                        continue
                    pos_fixed = fixed_cost_per_lot * trade_vol
                    pos_unit = trade_vol * spec.money_per_price_unit_per_lot
                    stop_loss = -_profit(spec, side, entry, sl - sign * slippage, volume=trade_vol) + pos_fixed
                    reward = _profit(spec, side, entry, tp - sign * slippage, volume=trade_vol) - pos_fixed
                    closing_quote = float(row["open"]) + (spec.spread_price if side == "SELL" else 0)
                    distances = (sign * (closing_quote - sl), sign * (tp - closing_quote))
                    if min(distances) < spec.stops_level_points * spec.point or min(distances) <= 0:
                        reject("stops_level")
                    elif abs(tp - entry) / abs(entry - sl) + 1e-9 < min_price_rr:
                        reject("price_rr")
                    elif stop_loss <= 0 or reward / stop_loss + 1e-9 < min_net_rr:
                        reject("net_rr")
                    elif stop_loss > per_trade_limit or stop_loss > entry_budget:
                        reject("risk_budget")
                    else:
                        pos_partial_frac = _partial_close_fraction(spec, partial_ratio, volume=trade_vol) if partial_enabled else 0.0
                        position = {"direction": side, "entry": entry, "entry_time": opened,
                                    "volume": trade_vol, "unit": pos_unit, "fixed_cost": pos_fixed,
                                    "partial_fraction": pos_partial_frac,
                                    "sl": sl, "initial_sl": sl, "tp": tp, "best": entry,
                                    "initial_risk": abs(entry - sl), "initial_net_risk": stop_loss,
                                    "slippage_price": slippage, "remaining": 1.0, "partial_gross": 0.0,
                                    "tp1_done": not partial_enabled, "mfe_r": 0.0, "mae_r": 0.0,
                                    "setup_name": setup.get("setup_name"),
                                    "confluence_score_pct": setup.get("confluence_score_pct"),
                                    "rvol": setup.get("rvol"), "adx": setup.get("adx"),
                                    "spread_atr": (spec.spread_price / setup["atr"]) if setup.get("atr") else None}
                        next_entry_time = opened + pd.Timedelta(seconds=float(config.get("symbol_cooldown_sec", 180)))
                        mc = ({"available": False} if quant_trend else
                              strategy.simulate_monte_carlo(history, side, entry, sl, tp, replays=monte_carlo_replays))
                        if mc["available"]:
                            predictions.append({"signal_time": opened.isoformat(), "start_index": i,
                                                "direction": side, "sl": sl, "tp": tp,
                                                "target_pct": mc["target_prob_pct"], "stop_pct": mc["stop_prob_pct"],
                                                "unresolved_pct": mc["unresolved_pct"]})
                        _update_bar_excursion(row)
                        hit = barrier_exit(position, row, spec)
                        if hit:
                            finish(hit[0], hit[1], opened if "GAP" in hit[1] else closed)

        if position:
            side = position["direction"]
            sign = 1 if side == "BUY" else -1
            price = float(row["close"]) + (spec.spread_price if side == "SELL" else 0)
            floating = position_pnl(price) - position["fixed_cost"]
            close_r = sign * (price - position["entry"]) / position["initial_risk"]
            position["mfe_r"] = max(position["mfe_r"], close_r)
            position["mae_r"] = min(position["mae_r"], close_r)
            if daily_realized + floating - day_baseline <= -base_limit:
                finish(price - sign * slippage, "DAILY_LOSS_AT_CLOSE", closed)
                halted = True
                continue
            age_seconds = (closed - position["entry_time"]).total_seconds()
            history = candles.iloc[:i + 1].tail(250)
            strat_adapter = get_strategy_adapter(config)
            # The live strategy reads wall-clock time; translate only trade age,
            # leaving all indicator input causal and the live module unmodified.
            should_exit = False
            adapter_reason = strat_adapter.custom_exit(
                spec.symbol, side, position["entry"], price, close_r,
                position["entry_time"].to_pydatetime(), closed.to_pydatetime(), history
            )
            if adapter_reason:
                ok_ce, _ = strat_adapter.confirm_trade_exit(
                    spec.symbol, side, position["volume"], price, str(adapter_reason), closed.to_pydatetime()
                )
                if ok_ce:
                    finish(price - sign * slippage, str(adapter_reason), closed)
                    continue
            if config.get("custom_exit", {}).get("enabled", False):  # mirrors live engine
                should_exit, reason, _ = strategy.check_custom_exit(
                    spec.symbol, side, position["entry"], price, position["sl"],
                    time.time() - age_seconds, history, initial_risk=position["initial_risk"])
            if should_exit:
                ok_ce, _ = strat_adapter.confirm_trade_exit(
                    spec.symbol, side, position["volume"], price, str(reason), closed.to_pydatetime()
                )
                if ok_ce:
                    finish(price - sign * slippage, reason, closed)
                    continue
            roi_table = config.get("minimal_roi")
            if isinstance(roi_table, dict) and roi_table:
                roi_hit = strat_adapter.min_roi_reached(
                    close_r, closed.to_pydatetime(), position["entry_time"].to_pydatetime()
                )
                if roi_hit is not None:
                    ok_roi, _ = strat_adapter.confirm_trade_exit(
                        spec.symbol, side, position["volume"], price, f"ROI_{roi_hit}R", closed.to_pydatetime()
                    )
                    if ok_roi:
                        finish(price - sign * slippage, f"ROI_{roi_hit}R", closed)
                        continue
            trailing = config.get("trailing_stop", {})
            trail_mode = str(trailing.get("mode", "r_multiple") or "r_multiple").lower()
            if trail_mode == "chandelier_atr":
                bar_best = float(row["high"]) if side == "BUY" else (float(row["low"]) + spec.spread_price)
                position["best"] = max(position["best"], bar_best) if side == "BUY" else min(position["best"], bar_best)
            else:
                position["best"] = max(position["best"], price) if side == "BUY" else min(position["best"], price)
            # Entry spread is already paid in position["entry"]; BEP only needs fixed costs + exit slippage.
            bep_price = position["entry"] + sign * (position["fixed_cost"] / position["unit"] + slippage)
            freeze = spec.freeze_level_points * spec.point
            if partial_mode == "pnl_pct" and position["entry"] > 0:
                close_pnl_pct = ((price - position["entry"]) / position["entry"] * sign) * partial_leverage * 100.0
                tp1_triggered = close_pnl_pct >= partial_trigger_pnl_pct
            else:
                tp1_triggered = close_r >= partial_trigger
            if not position["tp1_done"] and tp1_triggered:
                # Live TP1: close part at market (close, adverse slippage), then BEP.
                position["tp1_done"] = True
                pos_pfrac = position["partial_fraction"]
                if pos_pfrac > 0:
                    exit_price = price - sign * slippage
                    position["partial_gross"] += _profit(spec, side, position["entry"], exit_price, volume=position["volume"]) * pos_pfrac
                    position["remaining"] -= pos_pfrac
                if partial_move_bep:
                    bep = _grid(bep_price, spec, upward=side == "BUY")
                    if (sign * (bep - position["sl"]) > 0
                            and sign * (price - bep) >= max(spec.tick_size, spec.stops_level_points * spec.point)
                            and (not freeze or min(abs(price - position["sl"]), abs(price - bep), abs(position["tp"] - price)) > freeze)):
                        position["sl"] = bep
            proposed = None
            if trailing.get("enabled", True):
                if trail_mode == "chandelier_atr":
                    atr_period = int(trailing.get("atr_period", 14))
                    if len(history) >= atr_period + 1:
                        cur_atr = float(strategy.calculate_atr(history, atr_period).iloc[-1])
                        proposed = strategy.calculate_chandelier_trailing_stop(
                            side, position["best"], position["sl"], cur_atr,
                            atr_mult=float(trailing.get("atr_mult", 3.5)),
                            digits=spec.digits, current_price=price)
                else:
                    proposed = strategy.calculate_trailing_stop_level(
                        side, position["entry"], position["best"], position["sl"], position["initial_risk"],
                        activation_r=float(trailing.get("activation_r", 1.0)),
                        trail_dist_r=float(trailing.get("trail_distance_r", 0.45)),
                        digits=spec.digits, current_price=price)
            bep_trig = float(config.get("bep_trigger_r", 0.75))
            if proposed is None and config.get("bep_enabled", True) and 0 < bep_trig < 90.0 and close_r >= bep_trig:
                proposed = bep_price
            if config.get("use_custom_stoploss", False):
                step_sl = strat_adapter.custom_stoploss(
                    side, position["entry"], position["best"], position["sl"], position["initial_risk"],
                    digits=spec.digits, current_price=price,
                )
                if step_sl is not None:
                    if proposed is None:
                        proposed = step_sl
                    else:
                        proposed = max(proposed, step_sl) if side == "BUY" else min(proposed, step_sl)
            if proposed is not None:
                proposed = _grid(proposed, spec, upward=side == "BUY")
                if (sign * (proposed - position["sl"]) > 0
                        and sign * (price - proposed) >= max(spec.tick_size, spec.stops_level_points * spec.point)
                        and (not freeze or min(abs(price - position["sl"]), abs(price - proposed), abs(position["tp"] - price)) > freeze)):
                    position["sl"] = proposed
        if daily_realized - day_baseline <= -base_limit:
            halted = True

    profit = sum(t["net_pnl_usc"] for t in trades)
    positive = sum(max(0, t["net_pnl_usc"]) for t in trades)
    negative = -sum(min(0, t["net_pnl_usc"]) for t in trades)
    equity, peak, drawdown = 0.0, 0.0, 0.0
    daily = {}
    for trade in trades:
        equity += trade["net_pnl_usc"]
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        day = str(pd.Timestamp(trade["exit_time"]).tz_convert(timezone).date())
        bucket = daily.setdefault(day, {"closed_trades": 0, "wins": 0, "net_closed_pnl_usc": 0.0})
        bucket["closed_trades"] += 1
        bucket["wins"] += trade["net_pnl_usc"] > 0
        bucket["net_closed_pnl_usc"] += trade["net_pnl_usc"]
    return {"model": "single_symbol_linear_bid_candle_replay_v1", "symbol": spec.symbol,
            "assumptions": {**asdict(spec), "cost_reserves": costs,
                            "daily_timezone": timezone, "max_daily_loss_usc": base_limit,
                            "max_loss_per_trade_usc": per_trade_limit, "min_reward_risk": min_rr,
                            "min_price_reward_risk": min_price_rr, "min_net_reward_risk": min_net_rr},
            "evaluation_window": {"start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
                                  "input_start": candles["date"].iloc[0].isoformat(),
                                  "input_end": (candles["date"].iloc[-1] + pd.Timedelta(minutes=spec.base_minutes)).isoformat()},
            "summary": {"closed_trades": len(trades), "net_pnl_usc": profit,
                        "win_rate_pct": 100 * sum(t["net_pnl_usc"] > 0 for t in trades) / len(trades) if trades else None,
                        "profit_factor": positive / negative if negative else None,
                        "mean_net_r": sum(t["net_r"] for t in trades) / len(trades) if trades else None,
                        "closed_trade_max_drawdown_usc": drawdown,
                        "open_positions_at_end": int(position is not None), "rejected": rejected},
            "daily_closed_trade_results": daily,
            "trades": trades, "signals": signals,
            "open_position": {k: v.isoformat() if isinstance(v, pd.Timestamp) else v for k, v in position.items()} if position else None,
            "monte_carlo_evaluation": evaluate_predictions(
                predictions, candles[candles["date"] + pd.Timedelta(minutes=spec.base_minutes) <= end], spec),
            "limitations": ["Not a replay of tick-level MT5 broker execution or full multi-symbol portfolio guards",
                            "Input OHLC is bid-side with explicit constant spread and linear account-currency conversion",
                            "Entry at next available candle open; intrabar ties choose SL, updates use closes only",
                            "Intrabar barrier exit timestamps use candle close as an observation bound; exact tick time and boundary-day attribution are unknown",
                            "Configured swap is charged once as an adverse hold reserve, not a historical rollover schedule",
                            "Daily baseline uses each day's first available opening quote; gaps/weekends may miss midnight and this model cannot certify a production midnight baseline",
                            "Daily loss is observed at candle closes and barrier events; gaps can exceed it",
                            "An open final position remains open and is excluded from closed-trade PnL",
                            "Monte Carlo evaluation is not fitted calibration or proof of future profitability"]}


def _h1_aligned_from_frame(h1_frame, direction: str, qt_cfg: dict) -> bool:
    if h1_frame is None or len(h1_frame) < 55 or direction not in ("BUY", "SELL"):
        return False
    fast_p = int(qt_cfg.get("ema_fast", 20))
    slow_p = int(qt_cfg.get("ema_slow", 50))
    atr_p = int(qt_cfg.get("atr_period", 14))
    min_ts = float(qt_cfg.get("min_trend_strength", 0.48))
    ef = float(strategy.calculate_ema(h1_frame["close"], fast_p).iloc[-1])
    es = float(strategy.calculate_ema(h1_frame["close"], slow_p).iloc[-1])
    atr_v = float(strategy.calculate_atr(h1_frame, atr_p).iloc[-1])
    if not (math.isfinite(ef) and math.isfinite(es) and math.isfinite(atr_v) and atr_v > 0):
        return False
    if abs(ef - es) / atr_v < min_ts:
        return False
    return (ef > es) if direction == "BUY" else (ef < es)


def replay_portfolio(
    symbol_frames: dict,
    specs: dict,
    config: dict,
    *,
    start=None,
    end=None,
    core_symbols=None,
    extra_symbols=None,
    h1_priority: bool = False,
    audusd_conditional: bool = False,
    tier_a_110: bool = False,
    cost_multiplier: float = 1.0,
    delay_bars: int = 0,
    ai_decisions: dict = None,
    tf_cache: dict = None,
    setup_cache: dict = None,
):
    """Causal shared-portfolio replay across multiple symbols with live exposure & risk rules.

    Never imports MT5 or sends orders. Supports stress testing (cost_multiplier, delay_bars),
    H1 priority ranking, conditional AUDUSDc capacity overflow, and P3 A-tier 1.10% sizing.
    """
    import copy
    from sal_trade.engine import effective_exposure_direction, get_symbol_cluster
    from sal_trade.position_sizing import size_dynamic_volume
    from sal_trade.protections import evaluate as evaluate_protections

    if not symbol_frames:
        raise ValueError("replay_portfolio requires at least one symbol dataframe")
    if cost_multiplier <= 0 or not math.isfinite(cost_multiplier):
        raise ValueError("cost_multiplier must be positive and finite")
    if not isinstance(delay_bars, int) or delay_bars < 0:
        raise ValueError("delay_bars must be a non-negative integer")

    cfg = copy.deepcopy(config)
    if tier_a_110:
        exp = cfg.setdefault("experiments", {})
        exp["tier_a_110_enabled"] = True
        exp.setdefault("tier_a_110_risk_pct", 1.10)
    qt_cfg = cfg.get("quant_trend") or {}
    core_list = list(core_symbols if core_symbols is not None else (cfg.get("watched_symbols") or list(symbol_frames)))
    core_set = set(core_list)
    extra_list = list(extra_symbols or [])
    extra_set = set(extra_list)
    ordered_symbols = [s for s in core_list + extra_list if s in symbol_frames and s in specs]
    if not ordered_symbols:
        raise ValueError("No matching symbol frames and specs provided")

    validated = {}
    complete_tfs = {}
    tf_close_ns = {}
    bar_index = {}
    pre_candidates = {}
    all_times = set()
    base_minutes = None
    costs_by_sym = {}

    qt_strat = strategy.QuantTrendStrategy(config=cfg) if hasattr(strategy, "QuantTrendStrategy") else None
    if qt_strat is None:
        from sal_trade.ft_strategy import QuantTrendStrategy as _QTS
        qt_strat = _QTS(config=cfg)
    min_ts_margin = float(qt_cfg.get("min_trend_strength", 0.48)) - 0.01
    min_rvol_margin = float(qt_cfg.get("min_volume_ratio", 1.0)) - 1e-6
    rsi_l_lo = float(qt_cfg.get("rsi_long_min", 45.0)) - 1.0
    rsi_l_hi = float(qt_cfg.get("rsi_long_max", 72.0)) + 1.0
    rsi_s_lo = float(qt_cfg.get("rsi_short_min", 28.0)) - 1.0
    rsi_s_hi = float(qt_cfg.get("rsi_short_max", 55.0)) + 1.0
    qt_sig_key = (
        qt_cfg.get("ema_fast", 20), qt_cfg.get("ema_slow", 50),
        qt_cfg.get("rsi_period", 14), qt_cfg.get("atr_period", 14),
        min_ts_margin, min_rvol_margin, rsi_l_lo, rsi_l_hi, rsi_s_lo, rsi_s_hi,
    )

    for sym in ordered_symbols:
        spec = specs[sym]
        spec.validate()
        if base_minutes is None:
            base_minutes = spec.base_minutes
        elif spec.base_minutes != base_minutes:
            raise ValueError("All symbols in replay_portfolio must share the same base_minutes")
        cached = tf_cache.get(sym) if tf_cache is not None else None
        if cached is not None:
            df, c_tfs, closes_map, b_idx, dates_list = cached
        else:
            df = validate_candles(symbol_frames[sym], spec.base_minutes)
            c_tfs = closed_timeframes(df, df["date"].iloc[-1] + pd.Timedelta(minutes=spec.base_minutes),
                                      spec.base_minutes, max_history=None)
            closes_map = {
                tf: (frame["date"] + pd.Timedelta(minutes=TF_MINUTES[tf])).to_numpy(dtype="datetime64[ns]")
                for tf, frame in c_tfs.items()
            }
            records = df.to_dict("records")
            dates_list = df["date"].tolist()
            b_idx = {ts: records[idx] for idx, ts in enumerate(dates_list)}
            if tf_cache is not None:
                tf_cache[sym] = (df, c_tfs, closes_map, b_idx, dates_list)
        cand_key = ("__prescreen__", sym, qt_sig_key)
        cand_set = tf_cache.get(cand_key) if tf_cache is not None else None
        if cand_set is None:
            m15_full = c_tfs.get("15m")
            if m15_full is not None and len(m15_full) >= 55:
                ind = qt_strat.populate_indicators(m15_full, {"pair": sym})
                ts_ok = ind["trend_strength"].fillna(0.0) >= min_ts_margin
                rvol_ok = ind["rvol"].fillna(-1.0) >= min_rvol_margin
                long_ok = (
                    (ind["ema_fast"] > ind["ema_slow"])
                    & (ind["close"] > ind["ema_fast"])
                    & (ind["rsi"] >= rsi_l_lo)
                    & (ind["rsi"] <= rsi_l_hi)
                )
                short_ok = (
                    (ind["ema_fast"] < ind["ema_slow"])
                    & (ind["close"] < ind["ema_fast"])
                    & (ind["rsi"] >= rsi_s_lo)
                    & (ind["rsi"] <= rsi_s_hi)
                )
                mask = (ts_ok & rvol_ok & (long_ok | short_ok)).to_numpy()
                cand_set = {int(i) for i in np.flatnonzero(mask)}
            else:
                cand_set = set()
            if tf_cache is not None:
                tf_cache[cand_key] = cand_set
        pre_candidates[sym] = cand_set
        validated[sym] = df
        complete_tfs[sym] = c_tfs
        tf_close_ns[sym] = closes_map
        bar_index[sym] = b_idx
        all_times.update(dates_list)
        sym_costs = estimate_trade_costs(cfg, sym, spec.volume)
        costs_by_sym[sym] = sym_costs

    timeline = sorted(all_times)
    t_start = pd.Timestamp(start) if start is not None else timeline[0]
    t_end = pd.Timestamp(end) if end is not None else timeline[-1] + pd.Timedelta(minutes=base_minutes)
    if t_start.tzinfo is None or t_end.tzinfo is None or t_end <= t_start:
        raise ValueError("replay_portfolio start/end require timezone-aware ordered boundaries")
    timeline = [t for t in timeline if t_start <= t and t + pd.Timedelta(minutes=base_minutes) <= t_end]

    tz_name = cfg.get("daily_timezone", "Asia/Jakarta")
    base_limit = float(cfg.get("max_daily_loss_usc", 60.6))
    max_open = int(cfg.get("max_open_trades", 4))
    max_same_dir = int(cfg.get("max_same_direction_positions", 2))
    max_per_cluster = int(cfg.get("max_positions_per_cluster", 1))
    symbol_cd = pd.Timedelta(seconds=float(cfg.get("symbol_cooldown_sec", 600) or 0))
    cluster_cd = pd.Timedelta(seconds=float(cfg.get("cluster_cooldown_sec", 180) or 0))
    loss_cd = pd.Timedelta(seconds=float(cfg.get("loss_cooldown_sec", 900) or 0))
    lock_cfg = cfg.get("daily_profit_lock") or {}
    lock_tiers = sorted(
        [(float(t["trigger_usc"]), float(t["lock_floor_usc"]))
         for t in (lock_cfg.get("tiers") or [])
         if isinstance(t, dict) and "trigger_usc" in t and "lock_floor_usc" in t],
        key=lambda p: p[0],
    ) if lock_cfg.get("enabled", False) else []
    min_price_rr = float(cfg.get("min_price_reward_risk", float(cfg.get("min_reward_risk", 1.25)) * 0.90))
    min_net_rr = float(cfg.get("min_net_reward_risk", 1.0))
    partial_cfg = cfg.get("partial_take_profit") or {}
    partial_enabled = bool(partial_cfg.get("enabled", True))
    partial_trigger_r = float(partial_cfg.get("trigger_r", 1.0))
    partial_ratio = float(partial_cfg.get("ratio", 0.5))
    partial_move_bep = bool(partial_cfg.get("move_sl_to_bep", True))
    trail_cfg = cfg.get("trailing_stop") or {}
    trail_enabled = bool(trail_cfg.get("enabled", True))
    trail_act_r = float(trail_cfg.get("activation_r", 0.8))
    trail_dist_r = float(trail_cfg.get("trail_distance_r", 0.45))
    ai_map = ai_decisions if isinstance(ai_decisions, dict) else {}

    sim_equity = float(cfg.get("budget", 846.65) or 846.65)
    positions = {}          # sym -> pos dict
    pending_delayed = {}    # sym -> (execute_at_ts, candidate dict)
    trades = []
    prot_results = []
    last_signal_candle = {}
    last_sym_entry = {}
    last_cluster_entry = {}
    last_loss_close = {}
    rejected = {}
    current_day = None
    daily_realized = 0.0
    daily_peak = 0.0
    profit_floor = None
    halted = False
    halt_type = None
    daily_loss_escalations = 0
    risk_breaches = 0
    duplicate_orders = 0
    active_hour_set = set()
    active_sym_hour_set = set()
    mtm_peak = 0.0
    mtm_max_dd = 0.0
    cum_realized = 0.0

    def reject(code):
        rejected[code] = rejected.get(code, 0) + 1

    def bar_spread(row, spec):
        raw = row.get("spread") if isinstance(row, dict) else (row["spread"] if "spread" in row.index else None)
        val = float(raw) if raw is not None and pd.notna(raw) else spec.spread_price
        return max(0.0, val) * cost_multiplier

    def pos_pnl_at(pos, price):
        spec = specs[pos["symbol"]]
        return (_profit(spec, pos["direction"], pos["entry"], price, volume=pos["volume"]) * pos["remaining"]
                + pos["partial_gross"])

    def close_pos(sym, price, reason, when):
        nonlocal daily_realized, cum_realized, sim_equity
        pos = positions.pop(sym)
        gross = pos_pnl_at(pos, price)
        net = gross - pos["fixed_cost"]
        sign = 1 if pos["direction"] == "BUY" else -1
        exit_r = sign * (price - pos["entry"]) / pos["initial_risk"] if pos["initial_risk"] > 0 else 0.0
        pos["mfe_r"] = max(pos["mfe_r"], exit_r)
        pos["mae_r"] = min(pos["mae_r"], exit_r)
        trades.append({
            "symbol": sym,
            "direction": pos["direction"],
            "entry_time": pos["entry_time"].isoformat(),
            "exit_time": when.isoformat(),
            "entry": pos["entry"],
            "exit": price,
            "volume": pos["volume"],
            "initial_sl": pos["initial_sl"],
            "final_sl": pos["sl"],
            "tp": pos["tp"],
            "gross_pnl_usc": round(gross, 4),
            "cost_reserve_charged_usc": round(pos["fixed_cost"], 4),
            "net_pnl_usc": round(net, 4),
            "net_r": round(net / pos["initial_net_risk"], 4) if pos["initial_net_risk"] > 0 else 0.0,
            "exit_reason": reason,
            "partial_tp_hit": pos["remaining"] < 1.0,
            "mfe_r": round(pos["mfe_r"], 4),
            "mae_r": round(pos["mae_r"], 4),
            "quality": pos.get("quality", ""),
            "ai_status": pos.get("ai_status", "AI_UNOBSERVED"),
            "weekday": pos["entry_time"].weekday() < 5,
            "hour_utc": pos["entry_time"].hour,
            "extra_symbol": sym in extra_set,
        })
        daily_realized += net
        cum_realized += net
        sim_equity += net
        prot_results.append({"symbol": sym, "close_time": when.timestamp(), "net": net})
        if net < 0:
            last_loss_close[sym] = when

    def try_enter(cand, opened, row):
        nonlocal risk_breaches, duplicate_orders
        sym = cand["symbol"]
        if sym in positions:
            duplicate_orders += 1
            reject("duplicate_symbol")
            return False
        if len(positions) >= max_open:
            reject("capacity_full")
            return False
        if audusd_conditional and sym == "AUDUSDc" and sym in extra_set:
            if len(positions) > 1 or any(s in extra_set for s in positions) or not cand.get("h1_aligned_strong"):
                reject("audusd_condition")
                return False
        cl = get_symbol_cluster(sym)
        if max_per_cluster > 0 and sum(get_symbol_cluster(s) == cl for s in positions) >= max_per_cluster:
            reject("cluster_full")
            return False
        side = cand["direction"]
        eff_dir = effective_exposure_direction(sym, side)
        if max_same_dir > 0 and sum(effective_exposure_direction(s, p["direction"]) == eff_dir for s, p in positions.items()) >= max_same_dir:
            reject("exposure_full")
            return False
        if sym in last_sym_entry and opened - last_sym_entry[sym] < symbol_cd:
            reject("symbol_cooldown")
            return False
        cl_key = f"{cl}_{eff_dir}"
        if cl_key in last_cluster_entry and opened - last_cluster_entry[cl_key] < cluster_cd:
            reject("cluster_cooldown")
            return False
        if sym in last_loss_close and opened - last_loss_close[sym] < loss_cd:
            reject("loss_cooldown")
            return False

        setup = cand["setup"]
        spec = specs[sym]
        spread = bar_spread(row, spec)
        sign = 1 if side == "BUY" else -1
        entry = float(row["open"]) + (spread if side == "BUY" else 0.0)
        sig_price = float(setup["entry_price"])
        stop_dist = sign * (sig_price - setup["stop_price"])
        target_dist = sign * (setup["target_price"] - sig_price)
        if stop_dist <= 0 or target_dist <= 0:
            reject("invalid_stops")
            return False
        drift_max = float(cfg.get("max_entry_drift_r", 0.35))
        if drift_max > 0 and abs(entry - sig_price) / stop_dist > drift_max:
            reject("price_drift")
            return False
        if cfg.get("reanchor_stops_on_fill", True):
            sl_raw = entry - sign * stop_dist
            tp_raw = entry + sign * target_dist
        else:
            sl_raw, tp_raw = setup["stop_price"], setup["target_price"]
        sl = _grid(sl_raw, spec, upward=side == "BUY")
        tp = _grid(tp_raw, spec, upward=side == "SELL")
        if not (sl < entry < tp if side == "BUY" else tp < entry < sl):
            reject("quote_crossed_stops")
            return False

        sc = costs_by_sym[sym]
        slip = sc["slippage_points"] * spec.point * cost_multiplier
        fixed_per_lot = sc["total_fixed_usc"] / spec.volume if spec.volume > 0 else 0.0
        reserved = sum(max(0.0, pos["initial_net_risk"]) for pos in positions.values())
        avail = max(0.0, base_limit + daily_realized - reserved)

        sizing_setup = dict(setup)
        ai_rec = cand.get("ai_decision")
        if ai_rec is not None:
            sizing_setup["quality"] = ai_rec.get("quality", "B")
            sizing_setup["ai_risk_pct"] = ai_rec.get("risk_pct")
        elif sizing_setup.get("ai_risk_pct") is None:
            sizing_setup["quality"] = sizing_setup.get("quality") or "B"
            sizing_setup["ai_risk_pct"] = min(float((cfg.get("dynamic_lot_sizing") or {}).get("grade_b_max_risk_pct", 1.0)),
                                              float((cfg.get("dynamic_lot_sizing") or {}).get("risk_pct", 1.5)))

        def net_loss(vol):
            return -_profit(spec, side, entry, sl - sign * slip, volume=vol) + fixed_per_lot * vol

        vol = size_dynamic_volume(cfg, sizing_setup, sim_equity, spec, net_loss, available_budget_usc=avail)
        if vol <= 0:
            code = (sizing_setup.get("lot_sizing") or {}).get("code") or "sizing_rejected"
            reject(code.lower())
            return False
        pos_fixed = fixed_per_lot * vol
        stop_loss = -_profit(spec, side, entry, sl - sign * slip, volume=vol) + pos_fixed
        reward = _profit(spec, side, entry, tp - sign * slip, volume=vol) - pos_fixed
        if abs(tp - entry) / abs(entry - sl) + 1e-9 < min_price_rr:
            reject("price_rr")
            return False
        if stop_loss <= 0 or reward / stop_loss + 1e-9 < min_net_rr:
            reject("net_rr")
            return False
        cap = (sizing_setup.get("lot_sizing") or {}).get("hard_cap_usc")
        if cap is not None and stop_loss > float(cap) + 1e-9:
            risk_breaches += 1
            reject("risk_breach")
            return False
        p_frac = _partial_close_fraction(spec, partial_ratio, volume=vol) if partial_enabled else 0.0
        positions[sym] = {
            "symbol": sym, "direction": side, "entry": entry, "entry_time": opened,
            "volume": vol, "unit": vol * spec.money_per_price_unit_per_lot,
            "fixed_cost": pos_fixed, "partial_fraction": p_frac,
            "sl": sl, "initial_sl": sl, "tp": tp, "best": entry,
            "initial_risk": abs(entry - sl), "initial_net_risk": stop_loss,
            "slippage_price": slip, "remaining": 1.0, "partial_gross": 0.0,
            "tp1_done": not partial_enabled, "mfe_r": 0.0, "mae_r": 0.0,
            "quality": sizing_setup.get("quality", ""),
            "ai_status": "AI_OBSERVED" if ai_rec is not None else "AI_UNOBSERVED",
        }
        last_sym_entry[sym] = opened
        last_cluster_entry[cl_key] = opened
        return True

    for opened in timeline:
        closed = opened + pd.Timedelta(minutes=base_minutes)
        day = opened.tz_convert(tz_name).date()
        if day != current_day:
            current_day = day
            daily_realized = 0.0
            daily_peak = 0.0
            profit_floor = None
            halted = False
            halt_type = None
            pending_delayed.clear()

        hour_bucket = opened.floor("1h")
        any_core_active = False
        rows_now = {}
        for sym in ordered_symbols:
            row = bar_index[sym].get(opened)
            if row is None:
                continue
            rows_now[sym] = row
            active_sym_hour_set.add((sym, hour_bucket))
            if sym in core_set:
                any_core_active = True
        if any_core_active:
            active_hour_set.add(hour_bucket)

        # 1. Manage barrier exits on open positions.
        for sym in list(positions.keys()):
            row = rows_now.get(sym)
            if row is None:
                continue
            pos = positions[sym]
            spec = specs[sym]
            spread = bar_spread(row, spec)
            side = pos["direction"]
            sign = 1 if side == "BUY" else -1
            hi = float(row["high"]) + (spread if side == "SELL" else 0.0)
            lo = float(row["low"]) + (spread if side == "SELL" else 0.0)
            fav = (hi - pos["entry"]) if sign > 0 else (pos["entry"] - lo)
            adv = (lo - pos["entry"]) if sign > 0 else (pos["entry"] - hi)
            if pos["initial_risk"] > 0:
                pos["mfe_r"] = max(pos["mfe_r"], fav / pos["initial_risk"])
                pos["mae_r"] = min(pos["mae_r"], adv / pos["initial_risk"])
            tmp_spec = ReplaySpec(**{**asdict(spec), "spread_price": spread})
            hit = barrier_exit(pos, row, tmp_spec)
            if hit:
                close_pos(sym, hit[0], hit[1], opened if "GAP" in hit[1] else closed)

        # 2. Execute delayed entries due at this bar.
        for sym in list(pending_delayed.keys()):
            due_ts, cand = pending_delayed[sym]
            if opened < due_ts:
                continue
            pending_delayed.pop(sym, None)
            row = rows_now.get(sym)
            if row is not None and not halted:
                try_enter(cand, opened, row)

        # 3. Collect and rank new closed-M15 candidates.
        if not halted and len(positions) < max_open:
            prot = evaluate_protections(prot_results, cfg, opened.timestamp()) if prot_results else {}
            if not prot.get("global_pause"):
                cutoff = np.datetime64(opened.tz_convert("UTC").tz_localize(None), "ns")
                candidates = []
                for order_idx, sym in enumerate(ordered_symbols):
                    if sym in positions or sym in pending_delayed or sym not in rows_now:
                        continue
                    if sym in (prot.get("paused_symbols") or {}):
                        continue
                    m15_closes = tf_close_ns[sym].get("15m")
                    if m15_closes is None or len(m15_closes) == 0:
                        continue
                    sig_end = int(np.searchsorted(m15_closes, cutoff, side="right"))
                    if not sig_end:
                        continue
                    bar_close = m15_closes[sig_end - 1]
                    if bar_close + np.timedelta64(15, "m") <= cutoff or last_signal_candle.get(sym) == bar_close:
                        continue
                    last_signal_candle[sym] = bar_close
                    if (sig_end - 1) not in pre_candidates[sym]:
                        continue
                    spec = specs[sym]
                    spread = bar_spread(rows_now[sym], spec)
                    cache_key = (sym, str(bar_close), round(spread, 10)) if setup_cache is not None else None
                    cached_eval = setup_cache.get(cache_key) if cache_key is not None else None
                    if cached_eval is not None:
                        setup, candle_iso, h1_ok = cached_eval
                        if not setup.get("has_setup"):
                            continue
                        setup = dict(setup)
                    else:
                        history = complete_tfs[sym]["15m"].iloc[max(0, sig_end - 250):sig_end]
                        if len(history) < 55:
                            continue
                        h1_frame = None
                        if "1h" in complete_tfs[sym]:
                            h1_end = int(np.searchsorted(tf_close_ns[sym]["1h"], cutoff, side="right"))
                            h1_frame = complete_tfs[sym]["1h"].iloc[max(0, h1_end - 220):h1_end]
                        matrix = {"1h": h1_frame} if h1_frame is not None else {}
                        setup = strategy.evaluate_quant_trend_setup(
                            sym, history, spread_price=spread, digits=spec.digits,
                            multi_tf_dfs=matrix, config=cfg, query_broker=False, run_ai_filter=False, as_of=opened,
                        )
                        candle_iso = str(history["date"].iloc[-1])
                        h1_ok = _h1_aligned_from_frame(h1_frame, setup["direction"], qt_cfg) if setup.get("has_setup") else False
                        if cache_key is not None:
                            setup_cache[cache_key] = (dict(setup), candle_iso, h1_ok)
                        if not setup.get("has_setup"):
                            continue
                    ai_dec = ai_map.get((sym, candle_iso))
                    if ai_dec is not None and not ai_dec.get("approved", False):
                        reject("ai_rejected")
                        continue
                    candidates.append({
                        "symbol": sym,
                        "order_idx": order_idx,
                        "is_extra": 0 if sym in core_set else 1,
                        "direction": setup["direction"],
                        "setup": setup,
                        "h1_aligned_strong": h1_ok,
                        "trend_strength": float(setup.get("trend_strength") or 0.0),
                        "ai_decision": ai_dec,
                    })
                if h1_priority:
                    candidates.sort(key=lambda c: (c["is_extra"], 0 if c["h1_aligned_strong"] else 1, -c["trend_strength"], c["order_idx"]))
                for cand in candidates:
                    if delay_bars > 0:
                        pending_delayed[cand["symbol"]] = (opened + pd.Timedelta(minutes=delay_bars * base_minutes), cand)
                    else:
                        try_enter(cand, opened, rows_now[cand["symbol"]])

        # 4. Update floating MTM, profit-lock, daily-loss escalation, TP1 & trailing.
        floating = 0.0
        for sym in list(positions.keys()):
            row = rows_now.get(sym)
            if row is None:
                continue
            pos = positions[sym]
            spec = specs[sym]
            spread = bar_spread(row, spec)
            side = pos["direction"]
            sign = 1 if side == "BUY" else -1
            price = float(row["close"]) + (spread if side == "SELL" else 0.0)
            floating += pos_pnl_at(pos, price) - pos["fixed_cost"]
            close_r = sign * (price - pos["entry"]) / pos["initial_risk"] if pos["initial_risk"] > 0 else 0.0
            pos["mfe_r"] = max(pos["mfe_r"], close_r)
            pos["mae_r"] = min(pos["mae_r"], close_r)
            pos["best"] = max(pos["best"], price) if sign > 0 else min(pos["best"], price)
            if partial_enabled and not pos["tp1_done"] and close_r >= partial_trigger_r:
                pos["tp1_done"] = True
                if pos["partial_fraction"] > 0:
                    exit_px = price - sign * pos["slippage_price"]
                    pos["partial_gross"] += _profit(spec, side, pos["entry"], exit_px, volume=pos["volume"]) * pos["partial_fraction"]
                    pos["remaining"] -= pos["partial_fraction"]
                if partial_move_bep:
                    bep = _grid(pos["entry"] + sign * (pos["fixed_cost"] / pos["unit"] + pos["slippage_price"]),
                                spec, upward=sign > 0)
                    if sign * (bep - pos["sl"]) > 0 and sign * (price - bep) >= spec.tick_size:
                        pos["sl"] = bep
            if trail_enabled and pos["initial_risk"] > 0:
                proposed = strategy.calculate_trailing_stop_level(
                    side, pos["entry"], pos["best"], pos["sl"], pos["initial_risk"],
                    activation_r=trail_act_r, trail_dist_r=trail_dist_r, digits=spec.digits, current_price=price,
                )
                if proposed is not None:
                    proposed = _grid(proposed, spec, upward=sign > 0)
                    if sign * (proposed - pos["sl"]) > 0 and sign * (price - proposed) >= spec.tick_size:
                        pos["sl"] = proposed

        mtm_equity = cum_realized + floating
        mtm_peak = max(mtm_peak, mtm_equity)
        mtm_max_dd = max(mtm_max_dd, mtm_peak - mtm_equity)

        day_pnl = daily_realized + floating
        daily_peak = max(daily_peak, day_pnl, 0.0)
        for trig, fl in lock_tiers:
            if daily_peak >= trig:
                profit_floor = fl if profit_floor is None else max(profit_floor, fl)
        if profit_floor is not None and day_pnl <= profit_floor and not halted:
            halted = True
            halt_type = "daily_profit_lock"
        # P0.1: Daily loss ALWAYS overrides daily_profit_lock and liquidates open positions.
        if day_pnl <= -base_limit:
            if halt_type == "daily_profit_lock":
                daily_loss_escalations += 1
            halted = True
            halt_type = "daily_loss"
            for sym in list(positions.keys()):
                row = rows_now.get(sym)
                if row is not None:
                    spec = specs[sym]
                    spread = bar_spread(row, spec)
                    sign = 1 if positions[sym]["direction"] == "BUY" else -1
                    price = float(row["close"]) + (spread if sign < 0 else 0.0)
                    close_pos(sym, price - sign * positions[sym]["slippage_price"], "DAILY_LOSS_ESCALATED", closed)

    # Summary metrics
    total_net = sum(t["net_pnl_usc"] for t in trades)
    gross_win = sum(t["net_pnl_usc"] for t in trades if t["net_pnl_usc"] > 0)
    gross_loss = -sum(t["net_pnl_usc"] for t in trades if t["net_pnl_usc"] < 0)
    eq = pk = close_dd = 0.0
    for t in sorted(trades, key=lambda x: (x["exit_time"], x["symbol"])):
        eq += t["net_pnl_usc"]
        pk = max(pk, eq)
        close_dd = max(close_dd, pk - eq)
    active_hours = len(active_hour_set)
    sym_hours = len(active_sym_hour_set)
    weekday_hours = sum(1 for h in active_hour_set if h.weekday() < 5)
    weekend_hours = active_hours - weekday_hours
    weekday_trades = sum(1 for t in trades if t["weekday"])
    weekend_trades = len(trades) - weekday_trades

    def _session_label(hour_utc: int) -> str:
        if 12 <= hour_utc < 16:
            return "LONDON_NY_OVERLAP"
        if 7 <= hour_utc < 12:
            return "LONDON"
        if 16 <= hour_utc < 21:
            return "NEW_YORK"
        if 0 <= hour_utc < 7:
            return "ASIAN"
        return "PACIFIC_TRANSITION"

    by_session = {}
    for t in trades:
        sess = _session_label(int(t["hour_utc"]))
        bucket = by_session.setdefault(sess, {"trades": 0, "wins": 0, "net_pnl_usc": 0.0})
        bucket["trades"] += 1
        bucket["wins"] += int(t["net_pnl_usc"] > 0)
        bucket["net_pnl_usc"] = round(bucket["net_pnl_usc"] + float(t["net_pnl_usc"]), 4)

    return {
        "model": "multi_symbol_portfolio_replay_v1",
        "summary": {
            "closed_trades": len(trades),
            "open_at_end": len(positions),
            "net_pnl_usc": round(total_net, 4),
            "win_rate_pct": round(100.0 * sum(t["net_pnl_usc"] > 0 for t in trades) / len(trades), 2) if trades else None,
            "profit_factor": round(gross_win / gross_loss, 4) if gross_loss > 0 else None,
            "mean_net_r": round(sum(t["net_r"] for t in trades) / len(trades), 4) if trades else None,
            "closed_trade_max_drawdown_usc": round(close_dd, 4),
            "mtm_max_drawdown_usc": round(mtm_max_dd, 4),
            "active_portfolio_hours": active_hours,
            "weekday_active_hours": weekday_hours,
            "weekend_active_hours": weekend_hours,
            "active_symbol_hours": sym_hours,
            "fills_per_100_active_hours": round(100.0 * len(trades) / active_hours, 2) if active_hours else 0.0,
            "fills_per_100_symbol_hours": round(100.0 * len(trades) / sym_hours, 2) if sym_hours else 0.0,
            "weekday_fills_per_100h": round(100.0 * weekday_trades / weekday_hours, 2) if weekday_hours else 0.0,
            "weekend_fills_per_100h": round(100.0 * weekend_trades / weekend_hours, 2) if weekend_hours else 0.0,
            "weekday_trades": weekday_trades,
            "weekend_trades": weekend_trades,
            "extra_symbol_trades": sum(1 for t in trades if t["extra_symbol"]),
            "by_session": by_session,
            "daily_loss_escalations": daily_loss_escalations,
            "risk_breaches": risk_breaches,
            "duplicate_orders": duplicate_orders,
            "ai_unobserved_trades": sum(1 for t in trades if t["ai_status"] == "AI_UNOBSERVED"),
            "cost_multiplier": cost_multiplier,
            "delay_bars": delay_bars,
            "rejected": rejected,
        },
        "trades": trades,
    }
