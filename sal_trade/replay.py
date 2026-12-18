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
