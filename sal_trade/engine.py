"""
engine.py - Autonomous Strategy Runner & Execution Orchestrator.
Executes 24/7 background candle scans, risk gating, auto order routing, and Telegram commands.
"""

import hashlib
import inspect
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sal_trade import retest
from sal_trade.mt5_client import (
    load_config, ensure_mt5_connected, get_ohlcv, get_multi_timeframe_ohlcv,
    get_current_quote, get_open_positions, get_account_summary,
    is_market_open, idr_rate, bot_magics, position_has_exit_deals,
    get_recent_loss_closes, symbol_entered_since
)
from sal_trade.strategy import (
    evaluate_market_setup, check_custom_exit, calculate_trailing_stop_level,
    calculate_chandelier_trailing_stop, calculate_atr
)
from sal_trade.ft_strategy import get_strategy_adapter
from sal_trade.risk_guardian import sync_risk_status, get_symbol_lot, load_risk_state, halt_new_entries
from sal_trade.broker import (
    execute_order, modify_position_bep, modify_position_sl, reconcile_pending_entries,
    close_position_by_ticket, partial_close_position, emergency_lockdown
)
from sal_trade.telegram_bot import (
    TelegramBot, format_executed_trade_card, handle_status_command,
    handle_positions_command, handle_audit_command, handle_callback_query, SEPARATOR,
    get_runner_environment, handle_matrix_command, handle_recap_command,
    handle_reset_risk_command, request_full_risk_reset, send_daily_report,
    handle_daily_profit_command
)
from sal_trade.telemetry_logger import (
    update_position_telemetry, record_closed_positions_telemetry,
    get_initial_risk_from_csv, get_position_tracking, register_execution, record_stop_change,
    log_signal_decision
)
from sal_trade.error_logger import (
    log_error, log_warning, setup_global_exception_handler,
    get_recent_errors, get_error_log_path
)
from sal_trade.runtime import MT5DataError
from sal_trade.protections import protection_status

LAST_ALERTED = {}
LAST_CLUSTER_ENTRY: Dict[str, float] = {}
LAST_SCANNED_BAR: Dict[str, str] = {}
LAST_RETEST_WAIT: Dict[str, Tuple[str, int]] = {}
LAST_AI_RETRY_BAR: Dict[str, str] = {}
LAST_ENTRY_DECISION: Dict[str, dict] = {}
LAST_CANDLE_DECISION: Dict[str, dict] = {}
ENTRY_RETRY: Dict[str, Tuple[str, dict]] = {}
POSITION_MEMORY: Dict[int, Dict[str, Any]] = {}
# Non-risk execution failures: symbol -> (timestamp, error, last_notified_ts)
LAST_FAILED: Dict[str, Tuple[float, str, float]] = {}
LOCKDOWN_NOTICE = {"ts": 0.0}
_POSITION_AI_REVIEW_TS: Dict[int, float] = {}

FAILED_ORDER_BACKOFF_SEC = 300
FAILED_ORDER_RENOTIFY_SEC = 1800
TRAILING_NOTIFY_MIN_SEC = 60
TP1_RETRY_SEC = 30
TP1_MAX_ATTEMPTS = 5
LOCKDOWN_RENOTIFY_SEC = 300
SL_RETRY_SEC = 20

PRE_TRIGGER_REASONS = {
    None, "No entry trigger fired", "Insufficient candle history", "Missing OHLC columns",
    "Invalid OHLC data", "Invalid spread", "ATR is zero or negative",
}
SHADOW_CHECK = {"ts": 0.0}


def signal_capture_enabled(cfg) -> bool:
    """Feature/shadow logging is on only when config.signal_logging.enabled is true."""
    return bool((cfg.get("signal_logging") or {}).get("enabled", False))


def capture_signal(symbol, df, multi_tf, quote, cfg, setup, decision, reason="", *,
                   lot=None, ticket=None, context=None):
    """Logs the feature vector + queues a shadow outcome for one triggered signal.
    Best-effort: never raises into the trading loop."""
    try:
        from sal_trade.strategy import populate_indicators, detect_entry_trigger, plan_stop_target
        from sal_trade.signal_features import RECORDER, extract_signal_features
        if df is None or len(df) < 61 or str(setup.get("reason", "")).startswith("Spread surge"):
            return
        df_ind = populate_indicators(df)
        last, prev = df_ind.iloc[-1], df_ind.iloc[-2]
        is_quant = (cfg or {}).get("strategy_mode") == "quant_trend"
        direction = setup.get("direction") or (setup.get("direction_candidate") if is_quant else None)
        setup_name = setup.get("setup_name") or (
            ("retest_m5" if setup.get("trigger_time") else "quant_trend_m15") if is_quant and direction else None
        )
        if not direction or not setup_name:
            if (cfg or {}).get("strategy_mode") in ("swing_donchian", "quant_trend"):
                return
            direction, setup_name = detect_entry_trigger(last, prev)
        if not direction:
            return
        close, atr = float(last["close"]), float(last["atr"])
        if setup.get("has_setup") and setup.get("stop_price"):
            entry = float(setup.get("entry_price", close))
            plan = {"entry_price": entry, "sl_distance": abs(entry - float(setup["stop_price"])), "stop_price": setup["stop_price"],
                    "target_price": setup["target_price"], "target_rr": setup.get("risk_reward_ratio")}
        else:
            plan = plan_stop_target(symbol, direction, setup_name, close, atr, quote["spread_price"],
                                    quote["digits"], df_htf=(multi_tf or {}).get("15m"), config=cfg,
                                    query_broker=False)
        features = extract_signal_features(symbol, direction, df_ind, multi_tf, quote["spread_price"], plan, setup)
        from sal_trade.strategy import get_market_session
        tf_minutes_map = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
        bar_minutes = tf_minutes_map.get(str((cfg or {}).get("timeframe", "1m")).lower(), 1)
        candle_time = df["date"].iloc[-1]
        if setup.get("trigger_time"):
            candle_time, bar_minutes = setup["trigger_time"], 5
        ai = setup.get("ai_filter") or {}
        usage = ai.get("usage") if isinstance(ai.get("usage"), dict) else {}
        qt_cfg = (cfg or {}).get("quant_trend") or {}
        cost_idr = ""
        if usage.get("cost_idr") is not None:
            cost_idr = usage.get("cost_idr")
        elif usage.get("cost_milli_idr") is not None:
            try:
                cost_idr = round(float(usage["cost_milli_idr"]) / 1000.0, 6)
            except (TypeError, ValueError):
                cost_idr = ""
        enriched_ctx = dict(context or {}, market_session=get_market_session())
        risk_cap = (setup.get("lot_sizing") or {}).get("hard_cap_usc", "")
        if risk_cap == "":
            try:
                from sal_trade.position_sizing import dynamic_risk_cap
                cap_val = dynamic_risk_cap(cfg or {}, (cfg or {}).get("dynamic_lot_sizing") or {})
                avail_val = enriched_ctx.get("available_budget_usc")
                if isinstance(avail_val, (int, float)) and np.isfinite(avail_val) and avail_val > 0:
                    cap_val = min(cap_val, float(avail_val))
                risk_cap = round(cap_val, 4)
            except Exception:
                risk_cap = ""
        enriched_ctx.update({
            "decision_id": setup.get("decision_id") or enriched_ctx.get("decision_id", ""),
            "ai_status": ai.get("status", ""),
            "ai_model": ai.get("model", "") or (((cfg or {}).get("ai_filter") or {}).get("openai") or {}).get("model", ""),
            "ai_prompt_version": ai.get("prompt_version", ""),
            "ai_confidence": ai.get("confidence_raw", ai.get("confidence", "")),
            "ai_quality": ai.get("quality", ""),
            "ai_reason": str(ai.get("reason") or "")[:160],
            "ai_total_tokens": usage.get("total_tokens", ""),
            "ai_cost_idr": cost_idr,
            "ai_risk_pct": ai.get("risk_pct", ""),
            "pre_ai_sl_atr": qt_cfg.get("sl_atr_mult", "") if is_quant else "",
            "pre_ai_tp_rr": qt_cfg.get("tp_rr", "") if is_quant else "",
            "post_ai_sl_atr": ai.get("sl_atr_mult", ""),
            "post_ai_tp_rr": ai.get("tp_rr", ""),
            "risk_cap_usc": risk_cap,
            "projected_risk_usc": setup.get("projected_risk_usc", ""),
            "actual_risk_usc": setup.get("actual_risk_usc", ""),
            "fill_time_utc": setup.get("fill_time_utc", ""),
            "signal_age_sec": setup.get("signal_age_sec", ""),
        })
        RECORDER.record(symbol=symbol, direction=direction, setup_name=setup_name,
                        candle_time=candle_time, decision=decision, reason=reason,
                        features=features, ticket=ticket, lot=lot, version=cfg.get("version", ""),
                        context=enriched_ctx,
                        bar_minutes=bar_minutes)
    except Exception as error:
        log_warning("engine.signal_capture", f"{symbol}: {type(error).__name__}: {error}")


def _bar_tf_seconds(tf: str, default: int = 3600) -> int:
    return {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}.get(str(tf).lower(), default)


def _is_bar_already_processed(symbol: str, df: pd.DataFrame, tf: str, now: float, magics, default_sec: int = 3600) -> Tuple[bool, str]:
    bar_stamp = str(df["date"].iloc[-1]) if "date" in df.columns and len(df) else ""
    if bar_stamp and LAST_SCANNED_BAR.get(symbol) == bar_stamp:
        return True, bar_stamp
    if bar_stamp and len(df):
        try:
            bar_ts = pd.Timestamp(df["date"].iloc[-1])
            bar_ts = bar_ts.tz_localize("UTC") if bar_ts.tzinfo is None else bar_ts.tz_convert("UTC")
            tf_sec = _bar_tf_seconds(tf, default_sec)
            bar_close_ts = bar_ts.timestamp() + tf_sec
            # Only query MT5 deals on real-time recent candles (avoids touching broker on synthetic historical tests)
            if abs(now - bar_close_ts) <= tf_sec + 600:
                if symbol_entered_since(symbol, bar_close_ts - 5.0, magics):
                    LAST_SCANNED_BAR[symbol] = bar_stamp
                    return True, bar_stamp
        except Exception:
            pass
    return False, bar_stamp


def _ai_filter_status_text(cfg: dict) -> str:
    ai_cfg = (cfg or {}).get("ai_filter") or {}
    oa = ai_cfg.get("openai") or {}
    gm = ai_cfg.get("gemini") or {}
    oa_on = bool(oa.get("enabled", False))
    oa_conf = float(oa.get("min_confidence", 75.0))
    gm_on = bool(gm.get("enabled", False))
    key_warn = ""
    if oa_on:
        try:
            from sal_trade.credentials import openai_settings
            if not openai_settings(cfg).get("api_key"):
                key_warn = " [KEY KOSONG!]"
        except Exception:
            pass
    oa_label = f"OpenAI {'ON' if oa_on else 'OFF'} (min confidence {oa_conf:.0f}%){key_warn}"
    gm_label = "Gemini ON" if gm_on else "Gemini disabled"
    return f"{oa_label}, {gm_label}"


def _evaluate_quant_trend_offline(symbol: str, df: pd.DataFrame, quote: dict, multi_tf: dict, cfg: dict) -> dict:
    offline_cfg = dict(cfg, ai_filter={"openai": {"enabled": False}, "gemini": {"enabled": False}})
    kwargs = {"spread_price": quote["spread_price"], "digits": quote["digits"], "multi_tf_dfs": multi_tf, "config": offline_cfg}
    if retest.enabled(cfg):
        kwargs["as_of"] = pd.Timestamp.now(tz="UTC")
    sig_params = inspect.signature(evaluate_market_setup).parameters
    if "run_ai_filter" in sig_params and sig_params["run_ai_filter"].kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    ):
        kwargs["run_ai_filter"] = False
    return evaluate_market_setup(symbol, df, **kwargs)


def _quant_trend_metrics(df: pd.DataFrame, setup: dict, cfg: dict) -> dict:
    from sal_trade.strategy import calculate_ema, calculate_rsi
    qt_cfg = (cfg or {}).get("quant_trend") or {}
    ema_fast_p = int(qt_cfg.get("ema_fast", 20))
    ema_slow_p = int(qt_cfg.get("ema_slow", 50))
    rsi_p = int(qt_cfg.get("rsi_period", 14))
    atr_p = int(qt_cfg.get("atr_period", 14))
    min_ts = float(qt_cfg.get("min_trend_strength", 0.5))

    setup_close = setup.get("m15_close", setup.get("close"))
    close_val = float(setup_close if setup_close is not None else df["close"].iloc[-1])
    raw_ef = setup.get("ema_fast") if setup.get("ema_fast") is not None else (setup.get("ema_20") if ema_fast_p == 20 else None)
    raw_es = setup.get("ema_slow") if setup.get("ema_slow") is not None else (setup.get("ema_50") if ema_slow_p == 50 else None)
    ema_fast_val = float(raw_ef if raw_ef is not None else calculate_ema(df["close"], ema_fast_p).iloc[-1])
    ema_slow_val = float(raw_es if raw_es is not None else calculate_ema(df["close"], ema_slow_p).iloc[-1])
    atr_val = float(setup.get("atr") if setup.get("atr") is not None else calculate_atr(df, atr_p).iloc[-1])
    rsi_val = float(setup.get("rsi") if setup.get("rsi") is not None else calculate_rsi(df["close"], rsi_p).iloc[-1])
    rvol = setup.get("rvol_raw", setup.get("volume_ratio", setup.get("rvol")))
    rvol_text = f"{rvol:.6f}x" if rvol is not None and np.isfinite(rvol) else "N/A"
    ts_val = float(setup.get("trend_strength") if setup.get("trend_strength") is not None else (abs(ema_fast_val - ema_slow_val) / atr_val if atr_val > 0 else 0.0))
    regime = str(setup.get("regime") or ("TRENDING" if ts_val >= min_ts else "SIDEWAYS"))
    return {
        "close": close_val,
        "ema_fast_p": ema_fast_p,
        "ema_slow_p": ema_slow_p,
        "ema_fast": ema_fast_val,
        "ema_slow": ema_slow_val,
        "atr": atr_val,
        "rsi": rsi_val,
        "rvol": rvol,
        "rvol_text": rvol_text,
        "trend_strength": ts_val,
        "regime": regime,
    }


def _score_quant_trend_candidate(setup: dict, qm: dict, cfg: dict) -> dict:
    """Computes transparent 0-100 overall technical entry score and gate breakdown."""
    qt_cfg = (cfg or {}).get("quant_trend") or {}
    min_ts = max(0.01, float(qt_cfg.get("min_trend_strength", 0.48)))
    min_vol = max(0.01, float(qt_cfg.get("min_volume_ratio", 1.0)))
    rsi_l_lo = float(qt_cfg.get("rsi_long_min", 45.0))
    rsi_l_hi = float(qt_cfg.get("rsi_long_max", 72.0))
    rsi_s_lo = float(qt_cfg.get("rsi_short_min", 28.0))
    rsi_s_hi = float(qt_cfg.get("rsi_short_max", 55.0))

    oa_cfg = ((cfg or {}).get("ai_filter") or {}).get("openai") or {}
    ai_enabled = bool(oa_cfg.get("enabled", False))
    ai_min_conf = float(oa_cfg.get("min_confidence", 72.0))

    close_v = float(qm.get("close") or 0.0)
    ema_f = float(qm.get("ema_fast") or 0.0)
    ema_s = float(qm.get("ema_slow") or 0.0)
    rsi_v = float(qm.get("rsi") or 50.0)
    ts_v = float(qm.get("trend_strength") or 0.0)
    rvol_raw = qm.get("rvol")
    rvol_ok = rvol_raw is not None and np.isfinite(rvol_raw) and float(rvol_raw) >= min_vol
    htf_bias = str(setup.get("htf_bias") or "UNAVAILABLE").upper()

    if setup.get("has_setup") and setup.get("direction") in ("BUY", "SELL"):
        side_hint = str(setup["direction"])
    elif setup.get("direction_candidate") in ("BUY", "SELL"):
        side_hint = str(setup["direction_candidate"])
    elif ema_f > ema_s:
        side_hint = "BUY"
    elif ema_f < ema_s:
        side_hint = "SELL"
    else:
        side_hint = "NETRAL"

    ts_ok = ts_v >= min_ts
    ema_ok = (side_hint == "BUY" and close_v > ema_f > ema_s) or (
        side_hint == "SELL" and close_v < ema_f < ema_s
    )
    if side_hint == "BUY":
        rsi_ok = rsi_l_lo <= rsi_v <= rsi_l_hi
        rsi_range = f"[{rsi_l_lo:g}..{rsi_l_hi:g}]"
        rsi_dist = max(0.0, rsi_l_lo - rsi_v, rsi_v - rsi_l_hi)
    elif side_hint == "SELL":
        rsi_ok = rsi_s_lo <= rsi_v <= rsi_s_hi
        rsi_range = f"[{rsi_s_lo:g}..{rsi_s_hi:g}]"
        rsi_dist = max(0.0, rsi_s_lo - rsi_v, rsi_v - rsi_s_hi)
    else:
        rsi_ok = False
        rsi_range = "[—]"
        rsi_dist = 20.0

    ts_pts = (
        20 + min(10, int(round(10.0 * max(0.0, ts_v - min_ts) / max(0.2, 1.0 - min_ts))))
        if ts_ok else int(round(19.0 * min(1.0, ts_v / min_ts)))
    )
    if rvol_raw is not None and np.isfinite(rvol_raw):
        rv = max(0.0, float(rvol_raw))
        rvol_pts = (
            18 + min(7, int(round(7.0 * max(0.0, rv - min_vol) / max(0.5, min_vol))))
            if rvol_ok else int(round(17.0 * min(1.0, rv / min_vol)))
        )
        rvol_short = f"{rv:.2f}x"
    else:
        rvol_pts = 0
        rvol_short = "N/A"
    ema_pts = 20 if ema_ok else (8 if ema_f != ema_s else 0)
    rsi_pts = 15 if rsi_ok else max(0, int(round(15.0 * max(0.0, 1.0 - rsi_dist / 15.0))))
    htf_aligned = (side_hint == "BUY" and htf_bias == "BULLISH") or (side_hint == "SELL" and htf_bias == "BEARISH")
    htf_pts = 10 if htf_aligned else (5 if htf_bias == "NEUTRAL" else 0)

    raw_total = min(100, ts_pts + rvol_pts + ema_pts + rsi_pts + htf_pts)
    tech_passed = bool(setup.get("has_setup"))
    overall_score = max(75, raw_total) if tech_passed else min(raw_total, 74)

    rvol_label = f"{rvol_short}/{min_vol:.2f}x {'✅' if rvol_ok else '❌'}"
    htf_check = f"HTF `{htf_bias}`"
    if retest.enabled(cfg):
        htf_check = "H4/M30 + retest M5 " + ("✅" if setup.get("trigger_time") else "⏳")
    checks_line = (
        f"TS `{ts_v:.2f}/{min_ts:.2f}` {'✅' if ts_ok else '❌'} · "
        f"RVOL `{rvol_label}` · "
        f"EMA {'✅' if ema_ok else '❌'} · "
        f"RSI `{rsi_v:.1f}` `{rsi_range}` {'✅' if rsi_ok else '❌'} · "
        f"{htf_check}"
    )
    return {
        "overall_score": overall_score,
        "min_entry_score": 75,
        "technical_passed": tech_passed,
        "side_hint": side_hint,
        "checks_line": checks_line,
        "ai_enabled": ai_enabled,
        "ai_min_conf": ai_min_conf,
        "htf_bias": htf_bias,
    }


def shadow_skipped_symbol(symbol, cfg, tf, decision, reason, context):
    """For symbols paused by cooldown/protection: if a full setup would have fired,
    log it as a skipped signal so the pause itself can be evaluated later."""
    try:
        if not is_market_open(symbol):
            return
        quote = get_current_quote(symbol)
        df = get_ohlcv(symbol, timeframe=tf, count=250, closed_only=True) if quote else None
        if df is None:
            return
        if cfg.get("strategy_mode") == "swing_donchian":
            multi_tf = get_multi_timeframe_ohlcv(symbol, timeframes=["1d"], closed_only=True)
            setup = evaluate_market_setup(
                symbol, df, spread_price=quote["spread_price"], digits=quote["digits"],
                multi_tf_dfs=multi_tf, config=cfg
            )
            if setup.get("has_setup"):
                capture_signal(symbol, df, multi_tf, quote, cfg, setup, decision, reason, context=context)
            return
        if cfg.get("strategy_mode") == "quant_trend":
            multi_tf = get_multi_timeframe_ohlcv(symbol, timeframes=retest.timeframes(cfg), closed_only=True)
            setup = _evaluate_quant_trend_offline(symbol, df, quote, multi_tf, cfg)
            if setup.get("has_setup"):
                capture_signal(symbol, df, multi_tf, quote, cfg, setup, decision, reason, context=context)
            return
        quick = evaluate_market_setup(
            symbol, df, spread_price=quote["spread_price"], digits=quote["digits"],
            config=cfg, query_broker=False, monte_carlo=False
        )
        if not quick.get("has_setup"):
            return
        multi_tf = get_multi_timeframe_ohlcv(symbol, closed_only=True)
        setup = evaluate_market_setup(symbol, df, spread_price=quote["spread_price"], digits=quote["digits"],
                                      df_htf=multi_tf.get("15m"), multi_tf_dfs=multi_tf,
                                      confluence_threshold_pct=float(cfg.get("confluence_threshold_pct", 65.0)),
                                      config=cfg)
        if setup.get("has_setup"):
            capture_signal(symbol, df, multi_tf, quote, cfg, setup, decision, reason, context=context)
    except Exception as error:
        log_warning("engine.shadow_skip", f"{symbol}: {type(error).__name__}")


def process_shadow_outcomes(cfg):
    """Resolves elapsed shadow trades (at most once a minute)."""
    if not signal_capture_enabled(cfg) or time.time() - SHADOW_CHECK["ts"] < 60:
        return 0
    SHADOW_CHECK["ts"] = time.time()
    from sal_trade.signal_features import RECORDER
    from sal_trade.mt5_client import get_closed_bars_range
    settings = cfg.get("signal_logging") or {}
    horizon = int(settings.get("horizon_minutes", 60))
    checkpoint = int(settings.get("checkpoint_minutes", 60))
    return RECORDER.process_due(get_closed_bars_range, horizon_min=horizon, checkpoint_min=min(checkpoint, horizon))


def get_symbol_cluster(sym: str) -> str:
    s = sym.upper()
    if "BTC" in s or "ETH" in s or "SOL" in s:
        return "CRYPTO"
    elif "XAU" in s or "XAG" in s:
        return "METALS"
    elif "OIL" in s:
        return "ENERGY"
    elif any(idx in s for idx in ("US30", "US500", "USTEC", "NAS100", "SPX")):
        return "INDICES"
    elif "JPY" in s:
        return "JPY_CROSS"
    elif any(m in s for m in ["EURUSD", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]):
        return "USD_MAJORS"
    return "OTHER"


def effective_exposure_direction(sym: str, direction: str) -> str:
    """Normalizes directional risk across USD-base pairs (USDCAD, USDJPY, USDCHF).

    BUY EURUSD (short USD) and SELL USDCAD (short USD) share the same USD risk direction,
    whereas BUY EURUSD and BUY USDCAD offset USD exposure.
    """
    side = str(direction or "BUY").upper()
    s = str(sym or "").upper()
    if s.startswith(("USDCAD", "USDJPY", "USDCHF")):
        return "SELL" if side == "BUY" else "BUY"
    return side


def _notify_partial_exit(bot: TelegramBot, ticket: int, result: dict) -> bool:
    if not result.get("partial_fill"):
        return False
    bot.send_message(
        f"⚠️ Posisi #{ticket} ditutup sebagian. Sisa {result['remaining_volume']:g} lot.",
        parse_mode=None,
    )
    return True


def manage_active_positions_and_exits(bot: TelegramBot):
    """
    1. Evaluates custom_exit() (Dynamic Trend Reversal exit & Stale timeout).
    2. Evaluates continuous dynamic trailing_stop (locks locked_r profit as price advances).
    3. Evaluates Auto-BEP fallback.
    """
    cfg = load_config()
    magics = bot_magics(cfg)
    try:
        risk = sync_risk_status()
    except (MT5DataError, OSError, ValueError, TypeError) as error:
        log_error("risk_status", error)
        # State/storage failures must not disable protection of existing trades.
        try:
            risk = load_risk_state()
        except (MT5DataError, OSError, ValueError, TypeError):
            risk = {"halted": False, "data_available": False}
    if risk.get("liquidation_required") or (risk.get("halted") and risk.get("halt_type") in ("daily_loss", "manual")):
        result = emergency_lockdown(manual=False)
        # Runs every 2s while halted; notify on closures, and on failures (e.g.
        # market closed) at most once per LOCKDOWN_RENOTIFY_SEC.
        now_ts = time.time()
        if result["closed_count"] or (result["errors"] and now_ts - LOCKDOWN_NOTICE["ts"] >= LOCKDOWN_RENOTIFY_SEC):
            LOCKDOWN_NOTICE["ts"] = now_ts
            bot.send_message(f"Lockdown: {result['closed_count']} posisi ditutup. Gagal: {result['errors']}")
    positions = get_open_positions(magics=magics)
    if not positions:
        record_closed_positions_telemetry([], bot=bot)
        POSITION_MEMORY.clear()
        return

    active_tickets = [p["ticket"] for p in positions]
    record_closed_positions_telemetry(active_tickets, bot=bot)

    # Clean up memory for closed tickets to prevent memory leakage
    for old_ticket in list(POSITION_MEMORY.keys()):
        if old_ticket not in active_tickets:
            POSITION_MEMORY.pop(old_ticket, None)

    tf = cfg.get("timeframe", "1m")
    trail_cfg = cfg.get("trailing_stop", {})
    trail_mode = str(trail_cfg.get("mode", "r_multiple") or "r_multiple").lower()
    activation_r = float(trail_cfg.get("activation_r", 0.70))
    trail_dist_r = float(trail_cfg.get("trail_distance_r", 0.40))
    chandelier_atr_period = int(trail_cfg.get("atr_period", 14))
    chandelier_atr_mult = float(trail_cfg.get("atr_mult", 3.5))
    custom_exit_enabled = bool(cfg.get("custom_exit", {}).get("enabled", False))
    strategy_adapter = get_strategy_adapter(cfg)
    now_dt = datetime.now(timezone.utc)

    for p in positions:
        try:
            ticket = p["ticket"]
            symbol = p["symbol"]
            direction = p["direction"]
            open_price = p["price_open"]
            cur_price = p["price_current"]
            sl = p["sl"]
            open_ts = p.get("open_time_ts", time.time())
            quote = get_current_quote(symbol)
            if quote and quote.get("digits") is not None:
                digits = int(quote["digits"])
            else:
                import MetaTrader5 as _mt5
                _sinfo = _mt5.symbol_info(symbol)
                if _sinfo and getattr(_sinfo, "digits", None) is not None:
                    digits = int(_sinfo.digits)
                else:
                    digits = 3 if "JPY" in symbol.upper() else (
                        5 if any(fx in symbol.upper() for fx in ("EURUSD", "GBPUSD", "AUDUSD", "USDCAD")) else 2
                    )

            # Candles are only needed every cycle when custom_exit is on; otherwise
            # they are fetched lazily when telemetry actually writes an RSI row.
            candle_cache: Dict[str, Any] = {}

            def candles(_symbol=symbol, _cache=candle_cache):
                if "df" not in _cache:
                    _cache["df"] = get_ohlcv(_symbol, timeframe=tf, count=250)
                return _cache["df"]

            def live_rsi(_candles=candles):
                frame = _candles()
                if frame is None or len(frame) < 30:
                    return None
                from sal_trade.strategy import populate_indicators
                return float(populate_indicators(frame)["rsi"].iloc[-1])

            df = candles() if custom_exit_enabled else None
            update_position_telemetry(p, rsi_provider=live_rsi)

            tracking = get_position_tracking(ticket)
            # Track immutable true initial risk and peak favorable price
            if ticket not in POSITION_MEMORY:
                csv_risk = tracking.get("initial_risk") or get_initial_risk_from_csv(ticket)
                if csv_risk is not None and csv_risk > 0:
                    init_risk = csv_risk
                else:
                    init_risk = 0.0
                POSITION_MEMORY[ticket] = {
                    "initial_risk": init_risk,
                    "best_price": open_price + (1 if direction == "BUY" else -1) * init_risk * tracking.get("mfe_r", 0.0),
                    "last_sl": sl,
                    # Survive restarts: TP1 already done if telemetry says so or the
                    # position already has a partial OUT deal at the broker.
                    "tp1_closed": bool(tracking.get("partial_tp_hit")) or position_has_exit_deals(
                        p.get("position_id", ticket)),
                }

            mem = POSITION_MEMORY[ticket]
            # Update best peak favorable price (required even for Chandelier fallback on recovered profit-locked trades)
            if direction == "BUY":
                mem["best_price"] = max(mem["best_price"], cur_price)
            else:
                mem["best_price"] = min(mem["best_price"], cur_price)

            initial_risk = mem["initial_risk"]
            has_r = initial_risk > 0
            can_chandelier = trail_cfg.get("enabled", True) and trail_mode == "chandelier_atr"
            partial_cfg = cfg.get("partial_take_profit", {})
            partial_mode = str(partial_cfg.get("mode", "r_multiple") or "r_multiple").lower()
            can_tp1_pnl = bool(partial_cfg.get("enabled", True) and partial_mode == "pnl_pct" and open_price > 0)
            if not has_r and not can_chandelier and not can_tp1_pnl:
                continue

            best_price = mem["best_price"]
            profit_dist = (cur_price - open_price) if direction == "BUY" else (open_price - cur_price)
            r_multiple = (profit_dist / initial_risk) if has_r else 0.0
            open_dt = datetime.fromtimestamp(float(open_ts), tz=timezone.utc)
            # 1. Check Freqtrade custom_exit() (adapter hook + optional legacy 1m exit)
            adapter_exit_reason = strategy_adapter.custom_exit(
                symbol, direction, open_price, cur_price, r_multiple, open_dt, now_dt, df
            ) if has_r else None
            if adapter_exit_reason:
                ok_exit, _ = strategy_adapter.confirm_trade_exit(
                    symbol, direction, float(p.get("volume", 0.0) or 0.0), float(cur_price), str(adapter_exit_reason), now_dt
                )
                if ok_exit:
                    close_ce = close_position_by_ticket(ticket, comment=f"CE-{adapter_exit_reason}"[:31])
                    if close_ce.get("success"):
                        if _notify_partial_exit(bot, ticket, close_ce):
                            continue
                        bot.send_message(
                            f"{SEPARATOR}\n"
                            f"⚡ *CUSTOM EXIT DIEKSEKUSI ({adapter_exit_reason})*\n"
                            f"• `{symbol}` ({direction}) profit `{r_multiple:+.2f}R` -> Ditutup di `{close_ce['price']}`.\n"
                            f"{SEPARATOR}",
                            reply_markup=bot.get_main_keyboard(),
                        )
                        continue
            custom_exit_cfg = cfg.get("custom_exit", {})
            if has_r and custom_exit_cfg.get("enabled", False) and df is not None:
                should_exit, exit_reason, r_ret = check_custom_exit(
                    symbol, direction, open_price, cur_price, sl, open_ts, df,
                    initial_risk=initial_risk
                )
                if should_exit:
                    ok_exit, _ = strategy_adapter.confirm_trade_exit(
                        symbol, direction, float(p.get("volume", 0.0) or 0.0), float(cur_price), str(exit_reason), now_dt
                    )
                    if not ok_exit:
                        should_exit = False
                if should_exit:
                    short_comment = f"CE-{exit_reason}"[:31]
                    close_res = close_position_by_ticket(ticket, comment=short_comment)
                    if close_res.get("success"):
                        if _notify_partial_exit(bot, ticket, close_res):
                            continue
                        if "stagnant_decay_45m" in exit_reason:
                            reason_label = "Cut-Loss Stagnan 45m (R <= -0.25R)"
                        elif "ema" in exit_reason:
                            reason_label = "Pembalikan Tren M1 (EMA Cross)"
                        elif "rsi" in exit_reason:
                            reason_label = "Kelemahan Momentum RSI"
                        elif "stagnant_decay" in exit_reason:
                            reason_label = "Cut-Loss Posisi Stagnan Negatif (>35m)"
                        else:
                            reason_label = "Posisi Stagnan >60m"

                        pnl_usc = p["profit"]
                        pnl_idr = int(pnl_usc * idr_rate(cfg))
                        pnl_sign = "+" if pnl_usc >= 0 else ""
                        r_sign = "+" if r_ret >= 0 else ""
                        info_text = (
                            "Kerugian dipotong lebih awal untuk menghemat modal."
                            if r_ret < 0
                            else "Posisi ditutup lebih awal untuk mengamankan profit sebelum berbalik arah."
                        )
                        exit_card = (
                            f"{SEPARATOR}\n"
                            f"⚡ *CUSTOM EXIT DIEKSEKUSI (FREQTRADE)*\n"
                            f"{SEPARATOR}\n"
                            f"• *Simbol*   : `{symbol}` ({direction})\n"
                            f"• *Alasan*   : *{reason_label}*\n"
                            f"• *PnL Live* : `{pnl_sign}{pnl_usc:.2f} USC` ({pnl_sign}Rp {pnl_idr:,} / {r_sign}{r_ret:.2f}R)\n"
                            f"• *Harga Exit*: `{close_res['price']}`\n"
                            f"• *Tiket*    : `#{ticket}`\n"
                            f"{SEPARATOR}\n"
                            f"ℹ️ {info_text}"
                        )
                        bot.send_message(exit_card, reply_markup=bot.get_main_keyboard())
                        continue

            # 1.2 Freqtrade minimal_roi via strategy adapter (time-decaying R target)
            roi_table = cfg.get("minimal_roi")
            if isinstance(roi_table, dict) and roi_table and has_r:
                elapsed_min = max(0.0, (time.time() - open_ts) / 60.0)
                roi_hit_r = strategy_adapter.min_roi_reached(r_multiple, now_dt, open_dt)
                if roi_hit_r is not None:
                    ok_roi_exit, _ = strategy_adapter.confirm_trade_exit(
                        symbol, direction, float(p.get("volume", 0.0) or 0.0), float(cur_price), f"ROI-{roi_hit_r:.1f}R", now_dt
                    )
                    if ok_roi_exit:
                        close_roi = close_position_by_ticket(ticket, comment=f"ROI-{roi_hit_r:.1f}R"[:31])
                        if close_roi.get("success"):
                            if _notify_partial_exit(bot, ticket, close_roi):
                                continue
                            bot.send_message(
                                f"{SEPARATOR}\n"
                                f"🎯 *MINIMAL ROI TERCAPAI ({roi_hit_r:.1f}R)*\n"
                                f"• `{symbol}` ({direction}) profit `+{r_multiple:.2f}R` setelah `{elapsed_min:.0f}m` -> Ditutup di `{close_roi['price']}`.\n"
                                f"{SEPARATOR}"
                            )
                            continue

            # 1.5 Multi-Stage Partial Take Profit (TP1 at e.g. +1.00R or +15% PnL, closing ratio and securing BEP)
            now_ts = time.time()
            if ((has_r or can_tp1_pnl) and partial_cfg.get("enabled", True) and not mem.get("tp1_closed")
                    and now_ts >= mem.get("tp1_retry_at", 0.0)):
                pnl_pct = None
                if partial_mode == "pnl_pct" and open_price > 0:
                    leverage = float(partial_cfg.get("leverage", 15.0))
                    trigger_pnl_pct = float(partial_cfg.get("trigger_pnl_pct", 15.0))
                    pnl_pct = ((cur_price - open_price) / open_price * (1.0 if direction == "BUY" else -1.0)) * leverage * 100.0
                    tp1_triggered = pnl_pct >= trigger_pnl_pct
                else:
                    tp1_r = float(partial_cfg.get("trigger_r", 1.00))
                    tp1_triggered = has_r and (r_multiple >= tp1_r)
                if tp1_triggered:
                    ratio = float(partial_cfg.get("ratio", 0.35))
                    res_partial = partial_close_position(ticket, ratio=ratio, comment="TP1-Partial")
                    is_mkt_closed = "market closed" in str(res_partial.get("error", "")).lower()
                    if not is_mkt_closed:
                        attempts = mem.get("tp1_attempts", 0) + 1
                        mem["tp1_attempts"] = attempts
                    else:
                        attempts = mem.get("tp1_attempts", 0)
                    # Mark TP1 done only on success, on a permanent failure (lot too
                    # small to split), or after TP1_MAX_ATTEMPTS transient failures
                    # (never abandon TP1 solely because the market is closed over weekend).
                    if (res_partial.get("success") or res_partial.get("permanent")
                            or (not is_mkt_closed and attempts >= TP1_MAX_ATTEMPTS)):
                        mem["tp1_closed"] = True
                    else:
                        mem["tp1_retry_at"] = now_ts + TP1_RETRY_SEC
                    if res_partial.get("success"):
                        closed_lot = res_partial["closed_volume"]
                        rem_lot = res_partial["remaining_volume"]
                        p["volume"] = rem_lot
                        try:
                            from sal_trade.telemetry_logger import record_partial_tp_hit
                            record_partial_tp_hit(ticket)
                        except Exception:
                            pass
                        bep_line = "Tetap (move_sl_to_bep nonaktif)"
                        if partial_cfg.get("move_sl_to_bep", True):
                            res_bep_tp1 = modify_position_bep(ticket)
                            if res_bep_tp1.get("success"):
                                sl = res_bep_tp1.get("new_sl", sl)
                                p["sl"] = sl
                                mem["last_sl"] = sl
                                mem.pop("tp1_bep_pending", None)
                                record_stop_change(ticket, sl)
                                bep_line = f"Digeser ke `{sl}` (estimasi BEP berbasis biaya)"
                            else:
                                mem["tp1_bep_pending"] = True
                                mem["bep_retry_at"] = now_ts + SL_RETRY_SEC
                                bep_line = f"Belum tergeser ({res_bep_tp1.get('error', 'pending')})"
                        closed_pct = 100 * closed_lot / (closed_lot + rem_lot)
                        closed_label = f"{closed_pct:.1f}".removesuffix(".0")
                        profit_live_str = (
                            f"`+{pnl_pct:.1f}%` (`+{r_multiple:.2f}R`)"
                            if pnl_pct is not None and has_r else
                            (f"`+{pnl_pct:.1f}%`" if pnl_pct is not None else f"`+{r_multiple:.2f}R`")
                        )
                        bot.send_message(
                            f"{SEPARATOR}\n"
                            f"🎉 *PARTIAL TAKE PROFIT 1 (TP1) TERCAPAI!*\n"
                            f"{SEPARATOR}\n"
                            f"• *Simbol*     : `{symbol}` ({direction})\n"
                            f"• *Profit Live*: {profit_live_str}\n"
                            f"• *Ditutup*    : `{closed_lot} Lot` ({closed_label}% volume awal)\n"
                            f"• *Sisa Volume*: `{rem_lot} Lot` (Runner Aktif)\n"
                            f"• *Stop Loss*  : {bep_line}\n"
                            f"• *Tiket*      : `#{ticket}`\n"
                            f"{SEPARATOR}\n"
                            f"ℹ️ Kas diamankan, sisa lot terus dirayapkan dengan Dynamic Trailing Stop!"
                        )
                        continue
                    elif mem.get("tp1_closed"):
                        # TP1 abandoned (e.g. min lot): still protect the trade at BEP.
                        if partial_cfg.get("move_sl_to_bep", True):
                            res_bep_ab = modify_position_bep(ticket)
                            if res_bep_ab.get("success"):
                                sl = res_bep_ab.get("new_sl", sl)
                                p["sl"] = sl
                                mem["last_sl"] = sl
                                mem.pop("tp1_bep_pending", None)
                                record_stop_change(ticket, sl)
                            else:
                                mem["tp1_bep_pending"] = True
                                mem["bep_retry_at"] = now_ts + SL_RETRY_SEC

            if (mem.get("tp1_bep_pending") and partial_cfg.get("move_sl_to_bep", True)
                    and now_ts >= mem.get("bep_retry_at", 0.0)):
                is_sl_behind_entry = (direction == "BUY" and sl < open_price) or (direction == "SELL" and (sl > open_price or sl == 0))
                if not is_sl_behind_entry:
                    mem.pop("tp1_bep_pending", None)
                else:
                    res_bep_retry = modify_position_bep(ticket)
                    if res_bep_retry.get("success"):
                        sl = res_bep_retry.get("new_sl", sl)
                        p["sl"] = sl
                        mem["last_sl"] = sl
                        mem.pop("tp1_bep_pending", None)
                        record_stop_change(ticket, sl)
                    else:
                        mem["bep_retry_at"] = now_ts + SL_RETRY_SEC

            # 2. Continuous Dynamic Trailing Stop + Freqtrade custom_stoploss ladder (strictly monotonic)
            proposed_sl = None
            if trail_cfg.get("enabled", True):
                if trail_mode == "chandelier_atr":
                    now_ts_tr = time.time()
                    # Refresh closed HTF candles at most every 60s per position to compute ATR
                    if now_ts_tr - mem.get("atr_checked_at", 0.0) >= 60.0 or mem.get("last_atr") is None:
                        mem["atr_checked_at"] = now_ts_tr
                        df_tr = get_ohlcv(symbol, timeframe=tf, count=60, closed_only=True)
                        if df_tr is not None and len(df_tr) >= chandelier_atr_period + 2:
                            atr_val = float(calculate_atr(df_tr, chandelier_atr_period).iloc[-1])
                            if np.isfinite(atr_val) and atr_val > 0:
                                mem["last_atr"] = atr_val
                    cur_atr = mem.get("last_atr")
                    if cur_atr is not None and cur_atr > 0:
                        proposed_sl = calculate_chandelier_trailing_stop(
                            direction, best_price, sl, cur_atr,
                            atr_mult=chandelier_atr_mult, digits=digits, current_price=cur_price,
                        )
                elif has_r:
                    proposed_sl = calculate_trailing_stop_level(
                        direction, open_price, best_price, sl, initial_risk,
                        activation_r=activation_r, trail_dist_r=trail_dist_r, digits=digits,
                        current_price=cur_price
                    )
            if has_r and cfg.get("use_custom_stoploss", False):
                step_sl = strategy_adapter.custom_stoploss(
                    direction, open_price, best_price, sl, initial_risk,
                    digits=digits, current_price=cur_price,
                )
                if step_sl is not None:
                    if proposed_sl is None:
                        proposed_sl = step_sl
                    else:
                        proposed_sl = max(proposed_sl, step_sl) if direction == "BUY" else min(proposed_sl, step_sl)
            if (proposed_sl is not None
                    and (trail_cfg.get("enabled", True) or cfg.get("use_custom_stoploss", False))
                    and time.time() >= mem.get("trail_retry_at", 0.0)):
                res_trail = modify_position_sl(ticket, proposed_sl)
                if not res_trail.get("success"):
                    # Broker rejected (bad stops / freeze / requote): do not hammer it
                    # every 2s with the same request; retry after SL_RETRY_SEC.
                    mem["trail_retry_at"] = time.time() + SL_RETRY_SEC
                if res_trail.get("success"):
                    actual_sl = res_trail["new_sl"]
                    moved = actual_sl != mem.get("last_sl")
                    mem["last_sl"] = actual_sl
                    if moved and not res_trail.get("already_set"):
                        record_stop_change(ticket, actual_sl)
                    profit_label = f"+{r_multiple:.2f}R" if has_r else f"{float(p.get('profit', 0.0) or 0.0):+.2f} USC"
                    if has_r:
                        locked_r = (actual_sl - open_price) / initial_risk if direction == "BUY" else (open_price - actual_sl) / initial_risk
                        locked_tag = f" (Mengunci +{locked_r:.2f}R harga)"
                    else:
                        locked_tag = " (Chandelier ATR Recovery)"
                    # The stop can step every 2s; notify at most once per
                    # TRAILING_NOTIFY_MIN_SEC per position to keep the queue free.
                    if moved and not res_trail.get("already_set") and time.time() - mem.get("trail_notified_at", 0.0) >= TRAILING_NOTIFY_MIN_SEC:
                        mem["trail_notified_at"] = time.time()
                        bot.send_message(
                            f"{SEPARATOR}\n"
                            f"🛡️ *TRAILING STOP DINAMIS DIRAYAPKAN (FREQTRADE)*\n"
                            f"{SEPARATOR}\n"
                            f"• *Simbol*     : `{symbol}` ({direction})\n"
                            f"• *Profit Live*: `{profit_label}`\n"
                            f"• *Stop Loss*  : Digeser ke `{actual_sl}`{locked_tag}\n"
                            f"• *Tiket*      : `#{ticket}`\n"
                            f"{SEPARATOR}"
                        )
                    continue
            # 3. Fallback Auto-BEP (disabled when bep_enabled is false or trigger >= 90)
            bep_trigger = float(cfg.get("bep_trigger_r", 0.70))
            if (has_r and cfg.get("bep_enabled", True) and 0 < bep_trigger < 90.0
                    and r_multiple >= bep_trigger and time.time() >= mem.get("bep_retry_at", 0.0)):
                is_sl_initial = (direction == "BUY" and sl < open_price) or (direction == "SELL" and (sl > open_price or sl == 0))
                if is_sl_initial:
                    res_bep = modify_position_bep(ticket)
                    if not res_bep.get("success"):
                        mem["bep_retry_at"] = time.time() + SL_RETRY_SEC
                    elif not res_bep.get("already_set"):
                        record_stop_change(ticket, res_bep["new_sl"])
                        bot.send_message(
                            f"{SEPARATOR}\n"
                            f"🛡️ *AUTO-BEP DI-AKTIFKAN!*\n"
                            f"Posisi #{ticket} ({symbol}) profit {r_multiple:.1f}R.\n"
                            f"Stop Loss berhasil digeser ke {res_bep['new_sl']} (estimasi BEP berbasis biaya; slippage tetap mungkin).\n"
                            f"{SEPARATOR}"
                        )
        except Exception as pos_err:
            log_error("engine.manage_positions", pos_err, extra={"ticket": p.get("ticket"), "symbol": p.get("symbol")})


def _h1_aligned_strong(multi_tf: Optional[dict], direction: str, cfg: dict) -> bool:
    """Checks closed 1h EMA20/50 alignment and trend_strength >= min_trend_strength."""
    if not isinstance(multi_tf, dict) or direction not in ("BUY", "SELL"):
        return False
    h1 = multi_tf.get("1h")
    if h1 is None or not isinstance(h1, pd.DataFrame) or len(h1) < 55:
        return False
    try:
        from sal_trade.strategy import calculate_ema
        qt_cfg = (cfg or {}).get("quant_trend") or {}
        fast_p = int(qt_cfg.get("ema_fast", 20))
        slow_p = int(qt_cfg.get("ema_slow", 50))
        atr_p = int(qt_cfg.get("atr_period", 14))
        min_ts = float(qt_cfg.get("min_trend_strength", 0.48))
        ef = float(calculate_ema(h1["close"], fast_p).iloc[-1])
        es = float(calculate_ema(h1["close"], slow_p).iloc[-1])
        atr_v = float(calculate_atr(h1, atr_p).iloc[-1])
        if not (np.isfinite(ef) and np.isfinite(es) and np.isfinite(atr_v) and atr_v > 0):
            return False
        ts = abs(ef - es) / atr_v
        if ts < min_ts:
            return False
        return (ef > es) if direction == "BUY" else (ef < es)
    except Exception:
        return False


def rank_candidates(candidates: List[Dict[str, Any]], config: dict) -> List[Dict[str, Any]]:
    """Orders simultaneous M15 candidates without forcing H1 as a hard filter.

    When experiments.h1_priority_ordering is false (live default), keeps exact config order.
    """
    exp_cfg = (config or {}).get("experiments") or {}
    if not exp_cfg.get("h1_priority_ordering", False):
        return list(candidates)
    core_set = set((config or {}).get("watched_symbols") or [])

    def sort_key(item):
        is_extra = 0 if item.get("symbol") in core_set else 1
        h1_ok = 0 if item.get("h1_aligned_strong") else 1
        ts = float(item.get("trend_strength") or 0.0)
        idx = int(item.get("order_idx") or 0)
        return (is_extra, h1_ok, -ts, idx)

    return sorted(candidates, key=sort_key)


def _record_entry_decision(cfg, symbol, setup, decision, reason, lot=None, ticket=None, *,
                           event_kind=None, cancel_reason="", attempt=None):
    tf = cfg.get("timeframe", "15m")
    candle = setup.get("time") or ""
    account = cfg.get("mt5", {})
    identity = "|".join(map(str, (account.get("expected_login"), account.get("expected_server"),
                                  account.get("magic"), symbol, tf, candle)))
    ai = setup.get("ai_filter") or {}
    usage = ai.get("usage") if isinstance(ai.get("usage"), dict) else {}
    decision_id = hashlib.sha256(identity.encode()).hexdigest()[:24] if candle else ""
    post_tech = {"SKIPPED_EXPOSURE", "SKIPPED_CLUSTER", "SKIPPED_LOT", "REJECTED_RISK",
                 "REJECTED_PREFLIGHT", "FAILED", "EXECUTED", "AUTO_DISABLED"}
    raw_code = str(setup.get("reason_code") or "").strip()
    if decision in post_tech and (not raw_code or raw_code == "SETUP_READY"):
        raw_code = decision
    if event_kind is None:
        if decision == "CANDLE_EXPIRED" and str(setup.get("stage") or "preflight").lower() == "preflight":
            event_kind = "feed_wait"
        elif decision == "CANDLE_EXPIRED":
            event_kind = "retest_expiry" if setup.get("trigger_time") else "order_expiry"
        elif decision in ("AI_PENDING", "AI_RETRY_PENDING"):
            event_kind = "ai_attempt"
        elif decision in ("ORDER_PENDING", "ORDER_RETRY_PENDING"):
            event_kind = "order_attempt"
        else:
            event_kind = "conclusion"
    is_final = event_kind == "conclusion" and decision not in ("AI_PENDING", "AI_RETRY_PENDING", "ORDER_RETRY_PENDING", "ORDER_PENDING")
    data_age_sec = setup.get("signal_age_sec", "")
    if data_age_sec == "" and candle:
        try:
            bar_ts = pd.to_datetime(candle, utc=True, errors="coerce")
            if pd.notna(bar_ts):
                data_age_sec = round(max(0.0, time.time() - (bar_ts.timestamp() + _bar_tf_seconds(tf, 900))), 1)
        except Exception:
            data_age_sec = ""
    row = dict(setup, symbol=symbol, time=candle, timeframe=tf, ticket=ticket,
               decision_id=decision_id,
               reason_code=raw_code,
               direction=setup.get("direction") or setup.get("direction_candidate", ""),
               ai_status=ai.get("status") or ("approved" if ai.get("enabled") and ai.get("approved")
                                               else "rejected" if ai.get("enabled") else "not_checked"),
               ai_confidence=ai.get("confidence_raw", ai.get("confidence", "")),
               ai_mode=ai.get("mode", ""),
               ai_model_approved=ai.get("model_approved", ""),
               ai_confidence_min=ai.get("confidence_min", ""),
               ai_latency_ms=ai.get("latency_ms", ""),
               ai_total_tokens=usage.get("total_tokens", ""),
               ai_cost_milli_idr=usage.get("cost_milli_idr", ""),
               event_kind=event_kind,
               attempt="" if attempt is None else attempt,
               data_age_sec=data_age_sec,
               strategy_version=cfg.get("version", ""),
               cancel_reason=cancel_reason,
               is_final="1" if is_final else "0")
    setup["decision_id"] = decision_id
    LAST_ENTRY_DECISION[symbol] = dict(row, decision=decision, reason=reason, observed_at=time.time())
    if candle:
        LAST_CANDLE_DECISION[symbol] = LAST_ENTRY_DECISION[symbol]
    log_signal_decision(row, decision, reason, lot=lot)


class _AIWorker:
    """Run provider I/O off the engine loop concurrently across symbols.

    Tracks notified completions so an unconsumed completed future cannot cause
    repeated 1s early-scan wake-ups, and prunes stale/cancelled futures explicitly.
    """

    def __init__(self, *, max_age_sec: float = 900.0):
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="entry-ai")
        self.futures: Dict[tuple, Any] = {}
        self.submitted_at: Dict[tuple, float] = {}
        self._wake_emitted: set = set()
        self.max_age_sec = float(max_age_sec)

    def has_completed_futures(self) -> bool:
        """Returns True at most once per newly completed future until consumed or pruned."""
        newly_done = [k for k, fut in self.futures.items() if fut.done() and k not in self._wake_emitted]
        if newly_done:
            self._wake_emitted.update(newly_done)
            return True
        return False

    def prune_obsolete(self, symbol: Optional[str] = None, *, keep_bar: Optional[str] = None,
                       now: Optional[float] = None, reason: str = "obsolete") -> List[tuple]:
        cur = float(now if now is not None else time.time())
        removed = []
        for k in list(self.futures.keys()):
            sym, bar_stamp, _, _ = k
            if symbol is not None and sym != symbol:
                continue
            age = cur - self.submitted_at.get(k, cur)
            expired = age > self.max_age_sec
            replaced = keep_bar is not None and bar_stamp != keep_bar
            if expired or replaced or (symbol is not None and keep_bar is None):
                self.futures.pop(k, None)
                self.submitted_at.pop(k, None)
                self._wake_emitted.discard(k)
                removed.append((k, reason if not expired else "expired"))
        return removed

    def evaluate(self, context, config):
        from sal_trade.ai_filter import evaluate_ai_filter
        key = (context.get("symbol"), context.get("time"), context.get("direction"), context.get("trigger_time"))
        pending = {"enabled": True, "approved": False, "status": "pending",
                   "reason": "Menunggu konfirmasi AI", "reason_code": "AI_PENDING"}
        existing = self.futures.get(key)
        if existing is not None:
            if not existing.done():
                return pending
            self.futures.pop(key, None)
            self.submitted_at.pop(key, None)
            self._wake_emitted.discard(key)
            return existing.result()
        # Prune older bar futures for the same symbol so memory stays bounded.
        stale = [k for k, fut in self.futures.items() if k[0] == key[0] and k != key and fut.done()]
        for k in stale:
            self.futures.pop(k, None)
            self.submitted_at.pop(k, None)
            self._wake_emitted.discard(k)
        self.futures[key] = self.pool.submit(evaluate_ai_filter, context, config)
        self.submitted_at[key] = time.time()
        return pending


def scan_markets_and_execute(bot: TelegramBot, *, ai_worker=None) -> List[Dict[str, Any]]:
    """
    Scans watched symbols for trade setups and executes in Full-Auto mode.
    """
    cfg = load_config()
    DEFAULT_SYMBOLS = [
        "BTCUSDc", "ETHUSDc", "XAUUSDc", "XAGUSDc", "USOILc",
        "GBPJPYc", "EURJPYc", "USDJPYc", "EURUSDc", "GBPUSDc",
        "AUDUSDc", "USDCADc"
    ]
    symbols = cfg.get("watched_symbols", DEFAULT_SYMBOLS)
    tf = cfg.get("timeframe", "1m")
    now = time.time()
    results = []

    strategy_mode = cfg.get("strategy_mode", "legacy")
    quant = strategy_mode == "quant_trend"
    use_retest = quant and retest.enabled(cfg)

    def observe(symbol, code, reason, *, stage="preflight", stamp=""):
        if quant:
            _record_entry_decision(cfg, symbol, {"time": stamp, "stage": stage, "reason_code": code},
                                   code, reason)

    def observe_all(code, reason):
        for symbol in symbols:
            observe(symbol, code, reason)

    if quant and cfg.get("auto_execution", True):
        try:
            pending = reconcile_pending_entries(now)
        except (ValueError, TypeError, AttributeError, KeyError, OSError, RuntimeError) as error:
            observe_all("ORDER_PENDING", f"Jurnal MT5 tidak tersedia: {type(error).__name__}")
            return results
        if pending:
            observe_all("ORDER_PENDING", f"Menunggu pencocokan MT5 untuk {', '.join(pending)}")
            return results

    if quant and ai_worker is not None:
        if not cfg.get("auto_execution", True):
            observe_all("AUTO_DISABLED", "Eksekusi otomatis dinonaktifkan")
            return results
        account = get_account_summary()
        if (not account.get("connected") or not account.get("trade_allowed")
                or not account.get("algo_trading") or account.get("free_margin", 0) < 10):
            observe_all("ACCOUNT_UNAVAILABLE", "Periksa koneksi, izin trading dan margin MT5")
            return results

    risk_state = sync_risk_status()
    if not risk_state.get("data_available", True) and not risk_state.get("halted"):
        if risk_state.get("daily_baseline_status") == "unavailable_overnight":
            from sal_trade.risk_guardian import reconcile_overnight_baseline
            if reconcile_overnight_baseline(cfg):
                risk_state = sync_risk_status()
                print("🌅 [AUTO-RECONCILE] Carried overnight positions baseline reconciled; trading active.")

    if risk_state.get("halted") or not risk_state.get("data_available", True):
        observe_all("BLOCKED_RISK", risk_state.get("halt_reason") or risk_state.get("data_error")
                    or "Data risiko belum tersedia")
        return results

    magics = bot_magics(cfg)
    try:
        open_positions = get_open_positions(magics=magics)
        open_symbols = {p["symbol"] for p in open_positions}
        direction_counts = {"BUY": 0, "SELL": 0}
        cluster_counts: Dict[str, int] = {}
        for position in open_positions:
            p_sym = position.get("symbol", "")
            eff_dir = effective_exposure_direction(p_sym, position.get("direction", "BUY"))
            direction_counts[eff_dir] = direction_counts.get(eff_dir, 0) + 1
            p_cl = get_symbol_cluster(p_sym)
            cluster_counts[p_cl] = cluster_counts.get(p_cl, 0) + 1
    except Exception:
        # Unknown exposure: do not open anything this cycle.
        log_warning("engine.scan_markets", "Open positions unavailable; scan skipped")
        observe_all("POSITIONS_UNAVAILABLE", "Posisi MT5 belum bisa dibaca")
        return results

    # Pause re-entry on a symbol after a losing close (replaces disabled probation).
    loss_cooldown = int(cfg.get("loss_cooldown_sec", 900))
    recent_losses = get_recent_loss_closes(magics, lookback_sec=max(loss_cooldown, 60)) if loss_cooldown > 0 else {}

    # Statistic protections (config.protections, off by default).
    protect = protection_status(cfg, magics, symbols)
    if protect["global_pause"]:
        observe_all("BLOCKED_PROTECTION", protect["global_pause"])
        if now - LOCKDOWN_NOTICE.get("guard_ts", 0.0) >= LOCKDOWN_RENOTIFY_SEC:
            LOCKDOWN_NOTICE["guard_ts"] = now
            print(f"Protection: {protect['global_pause']}")
            if protect.get("history_unavailable"):
                try:
                    bot.send_message(
                        f"⚠️ *PROTEKSI RIWAYAT MT5*: Entry baru ditahan ({protect.get('history_status', 'failed')}). "
                        f"Posisi terbuka tetap dikelola.\nAlasan: {protect['global_pause']}",
                        parse_mode=None,
                    )
                except Exception:
                    pass
        return results

    if quant and len(open_positions) >= int(cfg.get("max_open_trades", 4)):
        observe_all("CAPACITY_FULL", "Batas posisi aktif tercapai")
        return results
    if quant and risk_state.get("available_entry_budget_usc", 1) <= 0:
        observe_all("BLOCKED_RISK", "Anggaran entry setelah reservasi habis")
        return results

    capture = signal_capture_enabled(cfg)
    cluster_snapshot = ",".join(f"{k}:{v}" for k, v in sorted(cluster_counts.items()))
    base_context = {"open_positions": len(open_positions),
                    "available_budget_usc": risk_state.get("available_entry_budget_usc", ""),
                    "cluster_snapshot": cluster_snapshot}

    def capture_ctx(symbol):
        age = recent_losses.get(symbol)
        return dict(base_context, minutes_since_symbol_loss=round(age / 60, 1) if age is not None else "")

    def prune_worker(symbol, *, keep_bar=None, reason="obsolete"):
        if ai_worker is not None and hasattr(ai_worker, "prune_obsolete"):
            ai_worker.prune_obsolete(symbol, keep_bar=keep_bar, now=now, reason=reason)

    if ai_worker is not None and hasattr(ai_worker, "prune_obsolete"):
        ai_worker.prune_obsolete(now=now, reason="ttl_expired")

    exp_cfg = cfg.get("experiments") or {}
    core_symbols = list(symbols)
    scan_symbols = list(symbols)
    extra_symbols = set()
    if quant and exp_cfg.get("audusd_conditional_enabled", False) and "AUDUSDc" not in scan_symbols:
        scan_symbols.append("AUDUSDc")
        extra_symbols.add("AUDUSDc")
    if quant and exp_cfg.get("gbpjpy_secondary_enabled", False) and "GBPJPYc" not in scan_symbols:
        scan_symbols.append("GBPJPYc")
        extra_symbols.add("GBPJPYc")

    # Separate candidate collection/ranking when experimental priority ordering is enabled;
    # otherwise preserve exact sequential config order.
    ordered_scan = []
    if quant and (exp_cfg.get("h1_priority_ordering", False) or extra_symbols):
        prefetched = []
        for idx, s in enumerate(scan_symbols):
            if s in open_symbols:
                prune_worker(s, reason="position_open")
                observe(s, "POSITION_OPEN", "Posisi pada simbol ini masih terbuka")
                continue
            if s in extra_symbols:
                if s == "AUDUSDc" and len(open_positions) > 1:
                    observe(s, "SKIPPED_EXTRA_CAPACITY", "AUDUSDc hanya diizinkan saat posisi terbuka <= 1")
                    continue
                if any(p.get("symbol") in extra_symbols for p in open_positions):
                    observe(s, "SKIPPED_EXTRA_CAPACITY", "Sudah ada posisi simbol tambahan terbuka")
                    continue
            if not is_market_open(s):
                prune_worker(s, reason="market_unavailable")
                observe(s, "MARKET_UNAVAILABLE", "Pasar tidak tersedia atau tick tidak segar")
                continue
            quote = get_current_quote(s)
            df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True) if quote else None
            if not quote or df is None or (isinstance(df, pd.DataFrame) and df.empty):
                observe(s, "CANDLES_UNAVAILABLE" if quote else "QUOTE_UNAVAILABLE",
                        "Candle tertutup belum tersedia" if quote else "Kuotasi MT5 belum tersedia")
                continue
            mtf = get_multi_timeframe_ohlcv(s, timeframes=retest.timeframes(cfg), closed_only=True)
            off = _evaluate_quant_trend_offline(s, df, quote, mtf, cfg)
            dir_hint = off.get("direction") or off.get("direction_candidate") or ""
            h1_ok = _h1_aligned_strong(mtf, dir_hint, cfg)
            if s == "AUDUSDc" and s in extra_symbols and off.get("has_setup") and not h1_ok:
                observe(s, "SKIPPED_AUDUSD_H1", "AUDUSDc bersyarat memerlukan H1 searah dan kuat")
                continue
            prefetched.append({
                "symbol": s,
                "order_idx": idx,
                "quote": quote,
                "df": df,
                "multi_tf": mtf,
                "h1_aligned_strong": h1_ok,
                "trend_strength": float(off.get("trend_strength") or 0.0),
            })
        ordered_scan = rank_candidates(prefetched, cfg)
    else:
        ordered_scan = [{"symbol": s, "order_idx": idx} for idx, s in enumerate(scan_symbols)]

    for cand in ordered_scan:
        s = cand["symbol"]
        try:
            if s in open_symbols:
                prune_worker(s, reason="position_open")
                observe(s, "POSITION_OPEN", "Posisi pada simbol ini masih terbuka")
                continue
            if s in recent_losses and recent_losses[s] < loss_cooldown:
                prune_worker(s, reason="loss_cooldown")
                observe(s, "SKIPPED_LOSS_COOLDOWN", "Jeda setelah posisi rugi masih aktif")
                if capture:
                    shadow_skipped_symbol(s, cfg, tf, "SKIPPED_LOSS_COOLDOWN",
                                          f"{int(recent_losses[s] // 60)} min after loss", capture_ctx(s))
                continue
            if s in protect["paused_symbols"]:
                prune_worker(s, reason="protection_paused")
                observe(s, "SKIPPED_PROTECTION", protect["paused_symbols"][s])
                if capture:
                    shadow_skipped_symbol(s, cfg, tf, "SKIPPED_PROTECTION", protect["paused_symbols"][s], capture_ctx(s))
                continue
            failed = LAST_FAILED.get(s)
            if failed and now - failed[0] < FAILED_ORDER_BACKOFF_SEC:
                prune_worker(s, reason="broker_cooldown")
                observe(s, "BROKER_COOLDOWN", failed[1])
                continue
            cluster = get_symbol_cluster(s)
            cluster_cap = int(cfg.get("max_positions_per_cluster") or 0)
            if quant and cluster_cap > 0 and cluster_counts.get(cluster, 0) >= cluster_cap:
                prune_worker(s, reason="cluster_full")
                observe(s, "SKIPPED_CLUSTER", f"Batas posisi kelompok {cluster} tercapai")
                continue
            if "quote" in cand and "df" in cand:
                quote, df = cand["quote"], cand["df"]
            else:
                if not is_market_open(s):
                    prune_worker(s, reason="market_unavailable")
                    observe(s, "MARKET_UNAVAILABLE", "Pasar tidak tersedia atau tick tidak segar")
                    continue

                cooldown = int(cfg.get("symbol_cooldown_sec", 180))
                last_t = LAST_ALERTED.get(s, 0)
                if now - last_t < cooldown:
                    prune_worker(s, reason="symbol_cooldown")
                    observe(s, "SYMBOL_COOLDOWN", "Jeda entry simbol masih aktif")
                    continue

                quote = get_current_quote(s)
                if not quote:
                    observe(s, "QUOTE_UNAVAILABLE", "Kuotasi MT5 belum tersedia")
                    continue

                df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True)
                if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                    observe(s, "CANDLES_UNAVAILABLE", "Candle tertutup belum tersedia")
                    continue
            if "quote" in cand:
                cooldown = int(cfg.get("symbol_cooldown_sec", 180))
                last_t = LAST_ALERTED.get(s, 0)
                if now - last_t < cooldown:
                    prune_worker(s, reason="symbol_cooldown")
                    observe(s, "SYMBOL_COOLDOWN", "Jeda entry simbol masih aktif")
                    continue
            bar_stamp = str(df["date"].iloc[-1]) if "date" in df.columns and len(df) else ""
            if strategy_mode == "swing_donchian":
                already_done, bar_stamp = _is_bar_already_processed(s, df, tf, now, magics, default_sec=3600)
                if already_done:
                    continue
                multi_tf = cand.get("multi_tf") if "multi_tf" in cand else get_multi_timeframe_ohlcv(s, timeframes=["1d"], closed_only=True)
                setup = evaluate_market_setup(
                    s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                    multi_tf_dfs=multi_tf, config=cfg
                )
            elif quant:
                if ai_worker is not None or use_retest:
                    bar = pd.to_datetime(bar_stamp, utc=True, errors="coerce")
                    tf_seconds = _bar_tf_seconds(tf, 900)
                    if pd.isna(bar) or not bar.timestamp() + tf_seconds <= now < bar.timestamp() + 2 * tf_seconds:
                        prune_worker(s, keep_bar=bar_stamp, reason="candle_expired")
                        observe(s, "CANDLE_EXPIRED", "Candle tertutup terbaru belum tersedia", stamp=bar_stamp)
                        continue
                prune_worker(s, keep_bar=bar_stamp, reason="new_bar")
                slot = int(now // 300)
                if use_retest and LAST_RETEST_WAIT.get(s) == (bar_stamp, slot):
                    continue
                retry_key = f"{bar_stamp}|{slot}" if use_retest else bar_stamp
                if ENTRY_RETRY.get(s, (None,))[0] != retry_key:
                    ENTRY_RETRY.pop(s, None)
                already_done, bar_stamp = _is_bar_already_processed(s, df, tf, now, magics, default_sec=900)
                if already_done:
                    continue
                multi_tf = cand.get("multi_tf") if "multi_tf" in cand else get_multi_timeframe_ohlcv(s, timeframes=retest.timeframes(cfg), closed_only=True)
                retry = ENTRY_RETRY.get(s)
                options = {}
                if use_retest:
                    options["as_of"] = pd.Timestamp(now, unit="s", tz="UTC")
                if retry:
                    options["ai_evaluator"] = lambda context: retry[1]
                elif ai_worker is not None:
                    options["ai_evaluator"] = ai_worker.evaluate
                setup = evaluate_market_setup(
                    s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                    multi_tf_dfs=multi_tf, config=cfg, **options
                )
                setup.setdefault("time", bar_stamp)
                if exp_cfg.get("track_post_cooldown_freshness", True) and bar_stamp:
                    try:
                        b_ts = pd.to_datetime(bar_stamp, utc=True, errors="coerce")
                        if pd.notna(b_ts):
                            setup["signal_age_sec"] = round(max(0.0, now - (b_ts.timestamp() + _bar_tf_seconds(tf, 900))), 1)
                    except Exception:
                        pass
                sig_lbl = setup.get("direction", "none") if setup.get("has_setup") else "none"
                reg_lbl = setup.get("regime", "SIDEWAYS")
                print(f"[INFO] Price={setup.get('close', df['close'].iloc[-1])} Signal={sig_lbl} Regime={reg_lbl} Position={'YES' if s in open_symbols else 'NO'}")
                if reg_lbl == "SIDEWAYS":
                    print("[SKIP] Sideways market.")
            else:
                setup_quick = evaluate_market_setup(
                    s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                    config=cfg, query_broker=False, monte_carlo=False
                )
                if not setup_quick.get("has_setup"):
                    setup_quick["spread_price"] = quote["spread_price"]
                    results.append(setup_quick)
                    if capture and setup_quick.get("reason") not in PRE_TRIGGER_REASONS:
                        # Trigger fired but the quick check rejected it: log with full MTF context.
                        mtf_log = get_multi_timeframe_ohlcv(s, closed_only=True)
                        capture_signal(s, df, mtf_log, quote, cfg, setup_quick, "REJECTED_STRATEGY",
                                       setup_quick.get("reason"), context=capture_ctx(s))
                    continue

                multi_tf = get_multi_timeframe_ohlcv(s, closed_only=True)
                df_htf = multi_tf.get("15m")
                threshold = float(cfg.get("confluence_threshold_pct", 65.0))
                setup = evaluate_market_setup(
                    s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                    df_htf=df_htf, multi_tf_dfs=multi_tf,
                    confluence_threshold_pct=threshold,
                    config=cfg
                )
            setup["spread_price"] = quote["spread_price"]
            results.append(setup)
            ai_decision = setup.get("ai_filter") or {}
            ai_approved = (strategy_mode == "quant_trend" and ai_decision.get("enabled")
                           and ai_decision.get("approved"))
            retrying_ai = bool(bar_stamp and LAST_AI_RETRY_BAR.get(s) == bar_stamp)

            def decide(decision, reason="", lot=None, ticket=None):
                if quant:
                    _record_entry_decision(cfg, s, setup, decision, reason, lot, ticket)
                if capture:
                    capture_signal(s, df, multi_tf, quote, cfg, setup, decision, reason,
                                   lot=lot, ticket=ticket, context=capture_ctx(s))

            def notify_blocked(reason):
                if ai_approved:
                    direction = setup.get("direction") or setup.get("direction_candidate", "")
                    conf_val = ai_decision.get("confidence_raw", ai_decision.get("confidence"))
                    conf_note = f" ({float(conf_val):.1f}%)" if conf_val is not None else ""
                    bot.send_message(
                        f"⚠️ ENTRY TERTAHAN · {s} {direction}\n"
                        f"AI setuju{conf_note}.\n"
                        f"Alasan: {reason}",
                        parse_mode=None,
                    )

            if quant and bar_stamp:
                if use_retest and setup.get("reason_code") in ("WAIT_RETEST", "RETEST_DATA", "CANDLE_EXPIRED"):
                    code = setup["reason_code"]
                    # A waiting M5 is not a terminal M15 decision. Retry missing data
                    # on the next scan, but don't rescan a known non-trigger every 30s.
                    if code == "WAIT_RETEST":
                        LAST_RETEST_WAIT[s] = (bar_stamp, slot)
                    decide(code, setup.get("reason"))
                    continue
                if ai_decision.get("status") == "pending":
                    decide("AI_PENDING", ai_decision.get("reason"))
                    continue
                if ai_decision.get("retryable") and not retrying_ai:
                    LAST_AI_RETRY_BAR[s] = bar_stamp
                    decide("AI_RETRY_PENDING", setup.get("reason"))
                    bot.send_message(f"⚠️ {s}: Konfirmasi AI tertunda. Coba ulang pada scan berikutnya jika candle masih sama.")
                    continue
                LAST_SCANNED_BAR[s] = bar_stamp

            if not setup.get("has_setup"):
                reason = setup.get("reason") or "Syarat setup belum terpenuhi"
                decision = "REJECTED_STRATEGY"
                if quant:
                    stage = setup.get("stage")
                    if stage == "broker_preflight" or (stage is None and ai_approved and setup.get("direction_candidate")):
                        decision = "REJECTED_SPREAD"
                    elif stage == "ai" or (stage is None and setup.get("direction_candidate")):
                        decision = "REJECTED_AI"
                    else:
                        decision = "REJECTED_TECH"
                    if retrying_ai and decision == "REJECTED_AI":
                        bot.send_message(f"⚠️ {s}: Setup dilewati setelah pemeriksaan ulang.\nAlasan: {reason}",
                                         parse_mode=None)
                decide(decision, reason)
                notify_blocked(reason)
                continue

            def retry_order(reason):
                if not quant or not bar_stamp or not ai_approved or s in ENTRY_RETRY:
                    return False
                ENTRY_RETRY[s] = (retry_key, ai_decision)
                LAST_SCANNED_BAR.pop(s, None)
                decide("ORDER_RETRY_PENDING", reason)
                return True

            if setup.get("has_setup"):
                # Conditional extra-symbol capacity re-check (prevents opening after core fills in same scan).
                if quant and s in extra_symbols:
                    if s == "AUDUSDc" and len(open_symbols) > 1:
                        decide("SKIPPED_EXTRA_CAPACITY", "AUDUSDc hanya diizinkan saat posisi terbuka <= 1")
                        continue
                    if open_symbols & extra_symbols:
                        decide("SKIPPED_EXTRA_CAPACITY", "Sudah ada posisi simbol tambahan terbuka")
                        continue

                # Portfolio exposure cap with USD polarity awareness (USDCAD/USDJPY inverted).
                eff_dir = effective_exposure_direction(s, setup["direction"])
                same_cap = int(cfg.get("max_same_direction_positions") or 0)
                if same_cap > 0 and direction_counts.get(eff_dir, 0) >= same_cap:
                    reason = f"{direction_counts[eff_dir]} {eff_dir}-exposure positions open (cap {same_cap})"
                    if not quant:
                        log_signal_decision(setup, "SKIPPED_EXPOSURE", reason)
                    decide("SKIPPED_EXPOSURE", reason)
                    notify_blocked(reason)
                    continue

                # Strict per-cluster cap (v4.0.0: prevents JPY/USD/Crypto correlated SL waves)
                cluster = get_symbol_cluster(s)
                cluster_cap = int(cfg.get("max_positions_per_cluster") or 0)
                if cluster_cap > 0 and cluster_counts.get(cluster, 0) >= cluster_cap:
                    reason = f"{cluster_counts[cluster]} {cluster} positions open (cluster cap {cluster_cap})"
                    if not quant:
                        log_signal_decision(setup, "SKIPPED_CLUSTER", reason)
                    decide("SKIPPED_CLUSTER", reason)
                    notify_blocked(reason)
                    continue

                # Anti-cluster correlation guard: avoid doubling correlated directional risk
                cluster_key = f"{cluster}_{eff_dir}"
                last_cluster_t = LAST_CLUSTER_ENTRY.get(cluster_key, 0)
                cluster_cooldown = int(cfg.get("cluster_cooldown_sec", 60))
                if now - last_cluster_t < cluster_cooldown:
                    print(f"Skipping {s}: Anti-cluster correlation guard (same direction {cluster} opened <{cluster_cooldown}s ago)")
                    reason = f"Jeda cluster {cluster} ({eff_dir}, {cluster_cooldown} detik)"
                    if not quant:
                        log_signal_decision(setup, "SKIPPED_CLUSTER", reason)
                    decide("SKIPPED_CLUSTER", reason)
                    notify_blocked(reason)
                    continue

                # Optional P2 late-signal revalidation (disabled by default in live).
                if quant and exp_cfg.get("revalidate_late_signals", False):
                    sig_age = setup.get("signal_age_sec")
                    if isinstance(sig_age, (int, float)) and sig_age > 180.0:
                        fresh_quote = get_current_quote(s)
                        if not fresh_quote or not is_market_open(s):
                            setup.update(stage="preflight", reason_code="LATE_SIGNAL_MARKET_STALE")
                            decide("REJECTED_PREFLIGHT", f"Sinyal terlambat {sig_age:.0f}s dan kuotasi tidak segar")
                            notify_blocked(f"Sinyal terlambat {sig_age:.0f}s; kuotasi tidak segar")
                            continue
                        sig_entry = float(setup.get("entry_price") or 0.0)
                        sig_sl = float(setup.get("stop_price") or 0.0)
                        sl_dist = abs(sig_entry - sig_sl)
                        live_px = float(fresh_quote["ask"] if setup["direction"] == "BUY" else fresh_quote["bid"])
                        max_drift = float(cfg.get("max_entry_drift_r", 0.35))
                        max_spread_sl = float((cfg.get("quant_trend") or {}).get("max_spread_to_sl", 0.25))
                        live_spread = float(fresh_quote.get("spread_price") or 0.0)
                        ema_f_val = float(setup.get("ema_fast") or 0.0)
                        ema_broken = (
                            ema_f_val > 0
                            and ((setup["direction"] == "BUY" and live_px < ema_f_val)
                                 or (setup["direction"] == "SELL" and live_px > ema_f_val))
                        )
                        drift_bad = sl_dist > 0 and max_drift > 0 and abs(live_px - sig_entry) / sl_dist > max_drift
                        spread_bad = sl_dist > 0 and max_spread_sl > 0 and live_spread > max_spread_sl * sl_dist
                        if ema_broken or drift_bad or spread_bad:
                            why = ("harga menembus EMA cepat" if ema_broken else
                                   "drift melewati batas" if drift_bad else "spread melebar")
                            setup.update(stage="preflight", reason_code="LATE_SIGNAL_INVALIDATED")
                            decide("REJECTED_PREFLIGHT", f"Revalidasi sinyal terlambat ({sig_age:.0f}s) gagal: {why}")
                            notify_blocked(f"Revalidasi sinyal terlambat gagal: {why}")
                            continue

                sizing_options = {"available_budget_usc": risk_state.get("available_entry_budget_usc")} if quant else {}
                lot = get_symbol_lot(s, entry=setup.get("entry_price"), sl=setup.get("stop_price"),
                                     direction=setup.get("direction"), setup_info=setup, **sizing_options)
                if not lot or lot <= 0:
                    sizing = setup.get("lot_sizing", {})
                    reason = sizing.get("reason") or "Volume yang memenuhi batas risiko tidak tersedia"
                    code = sizing.get("code") or "SIZING_DATA_UNAVAILABLE"
                    setup.update(stage="sizing", reason_code=code)
                    if code == "SIZING_DATA_UNAVAILABLE" and retry_order(reason):
                        continue
                    if not quant:
                        log_signal_decision(setup, "SKIPPED_LOT", reason)
                    decide("SKIPPED_LOT", reason)
                    notify_blocked(reason)
                    continue
                # Full-Auto Execution
                if cfg.get("auto_execution", True):
                    if quant:
                        if not bar_stamp:
                            decide("REJECTED_TECH", "Waktu candle tidak tersedia")
                            continue
                        bar = pd.Timestamp(bar_stamp)
                        bar = bar.tz_localize("UTC") if bar.tzinfo is None else bar.tz_convert("UTC")
                        setup["entry_signal"] = dict(time=bar_stamp, timeframe=tf, direction=setup["direction"],
                                                     expires_at=bar.timestamp() + 2 * _bar_tf_seconds(tf, 900))
                        if use_retest:
                            trigger = pd.to_datetime(setup.get("trigger_time"), utc=True, errors="coerce")
                            if pd.isna(trigger) or not ai_approved or not trigger.timestamp() + 300 <= time.time() < trigger.timestamp() + 600:
                                decide("CANDLE_EXPIRED", "Retest M5 kedaluwarsa atau belum disetujui AI")
                                continue
                            setup["entry_signal"].update(trigger_time=str(trigger), expires_at=trigger.timestamp() + 600)
                    exec_res = execute_order(
                        setup["symbol"], setup["direction"], lot,
                        setup["stop_price"], setup["target_price"],
                        comment="FreqTrade-Auto", signal_price=setup["entry_price"],
                        setup_info=setup
                    )

                    setup.update(retcode=exec_res.get("retcode"), stage="broker",
                                 reason_code=exec_res.get("reason_code") or "")
                    if exec_res.get("pending"):
                        decide("ORDER_PENDING", exec_res.get("error"), lot=lot)
                        notify_blocked(exec_res.get("error"))
                        break
                    if exec_res.get("retryable_pre_send") and retry_order(exec_res.get("error")):
                        continue
                    if exec_res.get("success"):
                        LAST_ALERTED[s] = now
                        LAST_CLUSTER_ENTRY[cluster_key] = now
                        if bar_stamp:
                            LAST_SCANNED_BAR[s] = bar_stamp
                        LAST_FAILED.pop(s, None)
                        open_symbols.add(s)
                        direction_counts[eff_dir] = direction_counts.get(eff_dir, 0) + 1
                        cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
                        risk_info = exec_res["risk_info"]
                        lot = exec_res["volume"]
                        if (strategy_mode == "quant_trend" or setup.get("ai_filter")) and isinstance(risk_info, dict):
                            if (risk_info.get("balance") is None and risk_info.get("balance_usc") is None
                                    and exec_res.get("balance") is None):
                                try:
                                    acc_summary = get_account_summary()
                                    if isinstance(acc_summary, dict) and acc_summary.get("balance") is not None:
                                        risk_info["balance"] = acc_summary.get("balance")
                                except Exception:
                                    pass
                        try:
                            register_execution(exec_res, setup)
                        except Exception as telemetry_error:
                            log_error("engine.register_execution", telemetry_error,
                                      extra={"symbol": s, "ticket": exec_res.get("ticket")})
                        if not quant:
                            log_signal_decision(setup, "EXECUTED", f"ticket {exec_res.get('ticket')}", lot=lot)
                        setup.update(
                            projected_risk_usc=exec_res.get("projected_risk_usc", ""),
                            actual_risk_usc=(exec_res.get("fill_net_risk_usc")
                                             if exec_res.get("fill_net_risk_usc") is not None
                                             else exec_res.get("fill_risk_usc", "")),
                            risk_variance_usc=exec_res.get("risk_variance_usc", ""),
                            fill_time_utc=datetime.fromtimestamp(float(exec_res.get("time") or now), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        )
                        if exec_res.get("risk_limit_breached"):
                            breach_msg = (
                                f"Risiko aktual {s} ({setup['actual_risk_usc']} USC) melebihi batas "
                                f"{exec_res.get('risk_limit_usc')} USC pada tiket #{exec_res.get('ticket')}; "
                                "entry baru dihentikan (SL broker tetap aktif)."
                            )
                            halt_new_entries(breach_msg, halt_type="risk_breach")
                            bot.send_message(f"🚨 *PERINGATAN BATAS RISIKO PASCA-FILL*\n{breach_msg}", parse_mode=None)
                        decide("EXECUTED", f"ticket {exec_res.get('ticket')}", lot=lot, ticket=exec_res.get("ticket"))
                        card = format_executed_trade_card(setup, exec_res, risk_info, lot)
                        bot.send_message(card)
                        print(f"✅ Full-Auto Executed: {s} {setup['direction']} {lot} Lot (Ticket #{exec_res['ticket']})")
                        if exec_res.get("risk_limit_breached"):
                            break
                    elif exec_res.get("risk_rejected"):
                        print(f"Skipping {s}: {exec_res.get('error')}")
                        if not quant:
                            log_signal_decision(setup, "REJECTED_RISK", exec_res.get("error"), lot=lot)
                        decide("REJECTED_RISK", exec_res.get("error"), lot=lot)
                        notify_blocked(exec_res.get("error"))
                    elif quant and setup["reason_code"] in ("PRICE_DRIFT", "CANDLE_EXPIRED", "RETEST_REQUIRED"):
                        decide("REJECTED_PREFLIGHT", exec_res.get("error"), lot=lot)
                        notify_blocked(exec_res.get("error"))
                    else:
                        if not quant:
                            log_signal_decision(setup, "FAILED", exec_res.get("error"), lot=lot)
                        decide("FAILED", exec_res.get("error"), lot=lot)
                        # Back off this symbol and only re-notify a new or long-standing error.
                        error = str(exec_res.get("error"))
                        prev = LAST_FAILED.get(s)
                        notified = prev[2] if prev else 0.0
                        if not prev or prev[1] != error or now - notified >= FAILED_ORDER_RENOTIFY_SEC:
                            bot.send_message(f"❌ *Gagal Eksekusi {s}*: {error}\n"
                                             f"Simbol ini dijeda {FAILED_ORDER_BACKOFF_SEC // 60} menit.")
                            notified = now
                        LAST_FAILED[s] = (now, error, notified)
                elif quant:
                    decide("AUTO_DISABLED", "Eksekusi otomatis dinonaktifkan", lot=lot)
        except Exception as scan_err:
            observe(s, "SCAN_ERROR", f"Pemindaian gagal: {type(scan_err).__name__}")
            log_error("engine.scan_markets", scan_err, extra={"symbol": s})

    return results

def calculate_adx_value(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < period * 2 or not {"high", "low", "close"}.issubset(df.columns):
        return 20.0
    try:
        from sal_trade.strategy import calculate_adx
        return float(calculate_adx(df, period).iloc[-1])
    except Exception:
        return 20.0


def calculate_macd_hist_value(close_series: pd.Series) -> float:
    if close_series is None or len(close_series) < 26:
        return 0.0
    try:
        from sal_trade.strategy import calculate_macd
        _, _, hist = calculate_macd(close_series, 12, 26, 9)
        return float(hist.iloc[-1])
    except Exception:
        return 0.0


def get_ma_structure(c: float, ema9: float, ema21: float, ema50: float, ema200: float) -> str:
    if c >= ema9 >= ema21 >= ema50:
        return "🔥 Bull Stack (9 > 21 > 50)"
    elif c <= ema9 <= ema21 <= ema50:
        return "❄️ Bear Stack (9 < 21 < 50)"
    elif (ema9 >= ema21 and c >= ema50):
        return "📈 Uptrend Retest"
    elif (ema9 <= ema21 and c <= ema50):
        return "📉 Downtrend Retest"
    else:
        return "🔄 Konsolidasi / Transisi"


def get_tf_icons(multi_tf_res: dict, best_dir: str) -> str:
    breakdown = multi_tf_res.get("tf_breakdown", {})
    icons = []
    for tf_key in ("5m", "15m", "30m", "1h", "4h"):
        info = breakdown.get(tf_key, {})
        bias = info.get("bias", "NEUTRAL")
        if best_dir == "BUY":
            icon = "🟢" if bias == "BULLISH" else ("🔴" if bias == "BEARISH" else "🟡")
        else:
            icon = "🔴" if bias == "BEARISH" else ("🟢" if bias == "BULLISH" else "🟡")
        icons.append(f"{tf_key}:{icon}")
    return " · ".join(icons)


def handle_scan_command(bot: TelegramBot):
    """Executes market scan and sends rich per-commodity indicator status, threshold progress, and overall win rate telemetry."""
    cfg = load_config()
    symbols = cfg.get("watched_symbols", [])
    tf = cfg.get("timeframe", "1m")
    thresh = float(cfg.get("confluence_threshold_pct", 65.0))
    env_str = get_runner_environment()
    warning_hdr = ""
    if "LAPTOP" in env_str:
        warning_hdr = (
            f"⚠️ *PERINGATAN: RUNNING DI LAPTOP LOKAL (BUKAN VPS)!*\n"
            f"{SEPARATOR}\n"
        )

    # 1. Fetch Overall Performance & Win Rate Telemetry
    from sal_trade.mt5_client import get_today_deals_summary
    from sal_trade.strategy import populate_indicators, calculate_multi_tf_matrix
    summary = get_today_deals_summary(magics=bot_magics(cfg))
    rate = idr_rate(cfg)
    win_rate = summary.get("win_rate_pct", 0.0)
    total_trades = summary.get("total_trades", 0)
    wins = summary.get("wins", 0)
    losses = summary.get("losses", 0)
    pnl_val = summary.get("realized_pnl", 0.0)
    pf_val = summary.get("profit_factor")
    win_rate_str = f"{win_rate:.1f}%" if total_trades else "—"
    pf_str = f"{pf_val:.2f}" if pf_val is not None else ("∞" if summary.get("gross_profit", 0) > 0 else "—")
    win_icon = "⚖️" if not total_trades else ("🏆" if win_rate >= 55.0 else ("⚖️" if win_rate >= 40.0 else "⚠️"))

    scan_blocks = []
    active_signals_count = 0

    is_v4_swing = cfg.get("strategy_mode") == "swing_donchian"
    is_quant_trend = cfg.get("strategy_mode") == "quant_trend"
    sd_cfg = cfg.get("swing_donchian") or {}
    dc_period = int(sd_cfg.get("channel_period", 40))
    qt_cfg = cfg.get("quant_trend") or {}
    qt_ef = int(qt_cfg.get("ema_fast", 20))
    qt_es = int(qt_cfg.get("ema_slow", 50))
    ai_status_str = _ai_filter_status_text(cfg)

    for s in symbols:
        if not is_market_open(s):
            scan_blocks.append(f"• `{s:<8}` : 🔴 *Tutup* (Pasar Libur)")
            continue

        quote = get_current_quote(s)
        df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True)
        if not quote or df is None or (isinstance(df, pd.DataFrame) and df.empty):
            scan_blocks.append(f"• `{s:<8}` : ⚠️ *Data feed delay*")
            continue

        if is_v4_swing:
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=["1d"], closed_only=True)
            setup = evaluate_market_setup(
                s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                multi_tf_dfs=multi_tf, config=cfg
            )
            df_ind = populate_indicators(df)
            last = df_ind.iloc[-1]
            c = float(last["close"])
            atr_v = float(last["atr"])
            rsi = float(last["rsi"])
            adx_val = calculate_adx_value(df)
            d1_bias = setup.get("htf_bias", "NEUTRAL")
            dc_hi = setup.get("dc_high")
            dc_lo = setup.get("dc_low")
            d1_icon = "🟢" if d1_bias == "BULLISH" else ("🔴" if d1_bias == "BEARISH" else "🟡")
            dc_line = f"`Low {dc_lo}` .. `{c:.{quote['digits']}f}` .. `High {dc_hi}`" if (dc_hi is not None and dc_lo is not None) else f"`{c}`"
            if setup.get("has_setup"):
                active_signals_count += 1
                sig_dir = setup["direction"]
                arrow = "🔵" if sig_dir == "BUY" else "🟡"
                block = (
                    f"• `{s:<8}` {arrow} *SINYAL {sig_dir}* ({setup.get('setup_name')})\n"
                    f"  ├ 🌍 *Regime D1* : {d1_icon} `{d1_bias}` | *TF*: `{tf.upper()}`\n"
                    f"  ├ 📐 *Donchian-{dc_period}*: {dc_line}\n"
                    f"  └ 📊 *ATR / RSI* : `{atr_v:.{quote['digits']}f}` · RSI `{rsi:.1f}` · ADX `{adx_val:.1f}`"
                )
            else:
                reason = setup.get("reason", "Menunggu breakout")
                block = (
                    f"• `{s:<8}` 🟡 *WAIT* (D1: {d1_icon} `{d1_bias}`)\n"
                    f"  ├ 📐 *Donchian-{dc_period}*: {dc_line}\n"
                    f"  ├ 📊 *ATR / RSI* : `{atr_v:.{quote['digits']}f}` · RSI `{rsi:.1f}` · ADX `{adx_val:.1f}`\n"
                    f"  └ ℹ️ *Status*    : `{reason}`"
                )
            scan_blocks.append(block)
            continue

        if is_quant_trend:
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=retest.timeframes(cfg), closed_only=True)
            setup = _evaluate_quant_trend_offline(s, df, quote, multi_tf, cfg)
            qm = _quant_trend_metrics(df, setup, cfg)
            digits = int(quote.get("digits", 2) or 2)
            reg_icon = "🟢" if qm["regime"] == "TRENDING" else "🟡"
            if setup.get("has_setup"):
                active_signals_count += 1
                sig_dir = setup["direction"]
                arrow = "🔵" if sig_dir == "BUY" else "🟡"
                block = (
                    f"• `{s:<8}` {arrow} *SINYAL {sig_dir}* ({setup.get('setup_name', 'Quant Trend')})\n"
                    f"  ├ 🧭 *Regime*     : {reg_icon} `{qm['regime']}` · *Trend Strength*: `{qm['trend_strength']:.2f}` · *RVOL*: `{qm['rvol_text']}`\n"
                    f"  ├ 📈 *EMA {qm['ema_fast_p']}/{qm['ema_slow_p']}*  : `{qm['ema_fast']:.{digits}f}` / `{qm['ema_slow']:.{digits}f}` · *RSI*: `{qm['rsi']:.1f}` · *ATR*: `{qm['atr']:.{digits}f}`\n"
                    f"  └ 🤖 *AI Filter*  : `{ai_status_str}`"
                )
            else:
                reason = setup.get("reason", "Menunggu setup trend")
                block = (
                    f"• `{s:<8}` 🟡 *WAIT* ({reg_icon} `{qm['regime']}`)\n"
                    f"  ├ 🧭 *Trend/RVOL* : Trend Strength `{qm['trend_strength']:.2f}` · RVOL `{qm['rvol_text']}`\n"
                    f"  ├ 📈 *EMA {qm['ema_fast_p']}/{qm['ema_slow_p']}*  : `{qm['ema_fast']:.{digits}f}` / `{qm['ema_slow']:.{digits}f}` · *RSI*: `{qm['rsi']:.1f}` · *ATR*: `{qm['atr']:.{digits}f}`\n"
                    f"  └ 🤖 *AI / Status*: `{ai_status_str}` · `{reason}`"
                )
            scan_blocks.append(block)
            continue

        multi_tf = get_multi_timeframe_ohlcv(s, closed_only=True)
        df_htf = multi_tf.get("15m")
        setup = evaluate_market_setup(
            s, df, spread_price=quote["spread_price"], digits=quote["digits"],
            df_htf=df_htf, multi_tf_dfs=multi_tf,
            confluence_threshold_pct=thresh,
            config=cfg
        )

        # Extract live indicators on trigger TF
        df_ind = populate_indicators(df)
        last = df_ind.iloc[-1]
        c = float(last["close"])
        rsi = float(last["rsi"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])
        ema200 = float(last["ema_200"])
        rvol = float(last.get("rvol", 1.0) or 1.0)

        # Determine directional momentum
        res_buy = calculate_multi_tf_matrix(multi_tf, "BUY", threshold_pct=thresh)
        res_sell = calculate_multi_tf_matrix(multi_tf, "SELL", threshold_pct=thresh)
        s_buy = res_buy["confluence_score_pct"]
        s_sell = res_sell["confluence_score_pct"]
        best_score = max(s_buy, s_sell)
        best_dir = "BUY" if s_buy >= s_sell else "SELL"

        # Threshold progress badge
        if best_score >= thresh:
            thresh_badge = f"🔥 *LOLOS THRESHOLD* (`{best_score:.0f}%` ≥ {thresh:.0f}%)"
        else:
            gap = thresh - best_score
            thresh_badge = f"⏳ *Menuju Threshold* (`{best_score:.0f}%` / {thresh:.0f}%, kurang -{gap:.0f}%)"

        # RSI status description
        if rsi <= 30.0:
            rsi_desc = "Oversold <30 (Siap Pantul 🎯)"
        elif rsi >= 70.0:
            rsi_desc = "Overbought >70 (Jenuh Beli ⚠️)"
        elif 38.0 <= rsi <= 68.0:
            rsi_desc = "Ideal 38-68 (Ruang Sehat ✅)"
        else:
            rsi_desc = "Transisi"

        # ADX trend strength
        adx_val = calculate_adx_value(df)
        if adx_val >= 25.0:
            adx_desc = f"ADX `{adx_val:.1f}` (Tren Kuat 🔥)"
        elif adx_val >= 18.0:
            adx_desc = f"ADX `{adx_val:.1f}` (Tren Sedang ⚡)"
        else:
            adx_desc = f"ADX `{adx_val:.1f}` (Sideways 💤)"

        # MACD Histogram
        macd_hist = calculate_macd_hist_value(df["close"])
        macd_icon = "🟢" if macd_hist >= 0 else "🔴"
        macd_str = f"MACD `{macd_hist:+.3f}` {macd_icon}"

        # Moving average structure
        ma_desc = get_ma_structure(c, ema9, ema21, ema50, ema200)

        # Multi-TF icon string
        tf_icons = get_tf_icons(res_buy if best_dir == "BUY" else res_sell, best_dir)

        if setup.get("has_setup"):
            active_signals_count += 1
            sig_dir = setup["direction"]
            arrow = "🔵" if sig_dir == "BUY" else "🟡"
            block = (
                f"• `{s:<8}` {arrow} *SINYAL {sig_dir}* ({setup.get('setup_name')})\n"
                f"  ├ 🎯 *Keyakinan*: `{score_pct if (score_pct := setup.get('confluence_score_pct')) else best_score:.0f}%` | {thresh_badge}\n"
                f"  ├ ⏱️ *Tiap TF*  : {tf_icons}\n"
                f"  ├ 📊 *RSI M1*   : `{rsi:.1f}` ({rsi_desc})\n"
                f"  ├ 📈 *Struktur MA*: {ma_desc}\n"
                f"  └ 🌊 *Momentum*: {macd_str} · {adx_desc} · RVOL `{rvol:.2f}x`"
            )
        else:
            block = (
                f"• `{s:<8}` 🟡 *WAIT* ({best_dir} `{best_score:.0f}%`)\n"
                f"  ├ 🎯 *Status*   : {thresh_badge}\n"
                f"  ├ ⏱️ *Tiap TF*  : {tf_icons}\n"
                f"  ├ 📊 *RSI M1*   : `{rsi:.1f}` ({rsi_desc})\n"
                f"  ├ 📈 *Struktur MA*: {ma_desc}\n"
                f"  └ 🌊 *Momentum*: {macd_str} · {adx_desc} · RVOL `{rvol:.2f}x`"
            )
        scan_blocks.append(block)

    def summary_header(title):
        if is_quant_trend:
            gate_label = f"*Strategi*: `Quant Trend ({tf.upper()} EMA{qt_ef}/{qt_es})`"
        elif is_v4_swing:
            gate_label = f"*Strategi*: `Donchian-{dc_period} ({tf.upper()}/D1)`"
        else:
            gate_label = f"*Ambang Lolos*: `≥ {thresh:.0f}%` Confluence"
        signal_label = "Simbol dengan Setup Teknikal" if is_quant_trend else "Simbol Siap Eksekusi"
        return (
            f"{SEPARATOR}\n"
            + warning_hdr +
            f"🔍 *{title}*\n"
            f"{SEPARATOR}\n"
            f"🎯 *OVERALL TINGKAT KEMENANGAN SAAT INI*:\n"
            f"• *Win Rate Hari Ini* : {win_icon} *{win_rate_str}* ({wins}W / {losses}L dari {total_trades} Trade)\n"
            f"• *Realized PnL*      : `{'🟢' if pnl_val >= 0 else '🔴'} {pnl_val:+.2f} USC` (~Rp {int(pnl_val * rate):,})\n"
            f"• *Profit Factor*     : `{pf_str}` | {gate_label}\n"
            f"• *Sinyal Aktif*      : `{active_signals_count} / {len(symbols)} {signal_label}`\n"
            f"{SEPARATOR}\n"
        )

    auto_flag = bool(cfg.get("auto_execution", True))
    if is_quant_trend:
        confirmation = "H4/M30 · retest M5 · " if retest.enabled(cfg) else ""
        footer = (
            f"{SEPARATOR}\n"
            f"ℹ️ Mode: *{'🟢 FULL-AUTO AKTIF' if auto_flag else '⏸️ MONITOR ONLY (OFF)'}* · Scan tiap {int(cfg.get('scan_interval_sec', 30))}s "
            f"(Quant Trend {tf.upper()} EMA{qt_ef}/{qt_es} · {confirmation}{ai_status_str})."
        )
    elif is_v4_swing:
        sd_cfg = cfg.get("swing_donchian") or {}
        d1_f = int(sd_cfg.get("d1_fast_ema", 20))
        d1_s = int(sd_cfg.get("d1_slow_ema", 50))
        atr_m = float((cfg.get("trailing_stop") or {}).get("atr_mult", 3.5))
        footer = (
            f"{SEPARATOR}\n"
            f"ℹ️ Mode: *{'🟢 FULL-AUTO AKTIF' if auto_flag else '⏸️ MONITOR ONLY (OFF)'}* · Scan tiap {int(cfg.get('scan_interval_sec', 60))}s "
            f"(Donchian-{dc_period} {tf.upper()} searah D1 EMA{d1_f}/{d1_s} + Chandelier {atr_m:g}x ATR)."
        )
    else:
        footer = (
            f"{SEPARATOR}\n"
            f"ℹ️ Laporan ini hanya membaca pasar. Order dieksekusi oleh loop otomatis (tiap {int(cfg.get('scan_interval_sec', 30))} detik) "
            f"jika skor ≥ {thresh:.0f}% dan semua filter risiko lolos."
        )
    report_text = (
        summary_header("HASIL SCAN PASAR & TINGKAT KEMENANGAN")
        + "📊 *STATUS INDIKATOR & POSISI KOMODITAS*:\n"
        + "\n\n".join(scan_blocks) + "\n"
        + footer
    )
    if len(report_text) > 3800:
        half = len(scan_blocks) // 2
        msg1 = (
            summary_header("HASIL SCAN PASAR & TINGKAT KEMENANGAN (1/2)")
            + f"📊 *STATUS INDIKATOR (1-{half})*:\n"
            + "\n\n".join(scan_blocks[:half]) + "\n"
            + f"{SEPARATOR}"
        )
        msg2 = (
            f"{SEPARATOR}\n"
            f"📊 *STATUS INDIKATOR ({half+1}-{len(scan_blocks)}) (2/2)*:\n"
            f"{SEPARATOR}\n"
            + "\n\n".join(scan_blocks[half:]) + "\n"
            + footer
        )
        bot.send_message(msg1)
        bot.send_message(msg2, reply_markup=bot.get_main_keyboard())
    else:
        bot.send_message(report_text, reply_markup=bot.get_main_keyboard())
    # No order placement here: the daemon loop owns execution, so a manual
    # /scan cannot fire a duplicate entry or block trade management.


def handle_error_log_command(bot: TelegramBot):
    """Retrieves and presents recent system error logs, or uploads error.log file."""
    recent = get_recent_errors(limit=8)
    log_path = get_error_log_path()

    if not recent:
        card = (
            f"{SEPARATOR}\n"
            f"📋 *LOG ERROR SISTEM (FREQTRADE MT5)*\n"
            f"{SEPARATOR}\n"
            f"✅ *Status Bersih*: Tidak ada error atau crash yang tercatat di `error.log`.\n"
            f"• Log kosong hanya berarti belum ada error tercatat; bukan hasil pemeriksaan kesehatan.\n"
            f"{SEPARATOR}"
        )
        bot.send_message(card, reply_markup=bot.get_main_keyboard())
        return

    recent_text = "\n".join(f"• `{line[:95]}`" for line in recent[-6:])
    card = (
        f"{SEPARATOR}\n"
        f"⚠️ *CATATAN ERROR SISTEM TERBARU*\n"
        f"{SEPARATOR}\n"
        f"{recent_text}\n"
        f"{SEPARATOR}\n"
        f"📁 Mengirimkan dokumen `error.log` lengkap..."
    )
    bot.send_message(card, reply_markup=bot.get_main_keyboard())
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        bot.send_document(log_path, caption="📄 Berkas Catatan Error (error.log)")


def handle_check_buy_command(bot: TelegramBot):
    """Audits live trade execution readiness across risk, account, cooldowns, and active pairs."""
    cfg = load_config()
    acc = get_account_summary()
    risk = load_risk_state(persist=False)

    symbols = cfg.get("watched_symbols", ["BTCUSDc", "ETHUSDc"])
    tf = cfg.get("timeframe", "1m")
    thresh = float(cfg.get("confluence_threshold_pct", 65.0))
    max_trades = int(cfg.get("max_open_trades", 10))
    magics = bot_magics(cfg)

    open_pos = get_open_positions(magics=magics)
    open_symbols = {p["symbol"] for p in open_pos}
    cluster_counts: Dict[str, int] = {}
    for p in open_pos:
        cl = get_symbol_cluster(p.get("symbol", ""))
        cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
    cluster_cap = int(cfg.get("max_positions_per_cluster") or 0)
    auto_exec_on = bool(cfg.get("auto_execution", True))
    is_v4_swing = cfg.get("strategy_mode") == "swing_donchian"
    is_quant_trend = cfg.get("strategy_mode") == "quant_trend"
    sd_cfg = cfg.get("swing_donchian") or {}
    dc_period = int(sd_cfg.get("channel_period", 40))
    qt_cfg = cfg.get("quant_trend") or {}
    loss_cooldown = int(cfg.get("loss_cooldown_sec", 900))
    recent_losses = get_recent_loss_closes(magics, lookback_sec=max(loss_cooldown, 60)) if loss_cooldown > 0 else {}
    now = time.time()
    protect = protection_status(cfg, magics, symbols)

    # 1. Gate 1: Risk Guardian
    risk_halted = risk.get("halted", False)
    risk_data_ok = risk.get("data_available", False)
    rem_budget = float(risk.get("available_entry_budget_usc", 0.0) or 0.0)
    risk_icon = "🟢" if (risk_data_ok and not risk_halted) else "🔴"
    risk_desc = "Data risiko tersedia" if (risk_data_ok and not risk_halted) else f"TERKUNCI ({risk.get('halt_reason') or 'Data MT5 / Baseline belum siap'})"

    # 2. Gate 2: MT5 Account Health
    connected = acc.get("connected", False)
    trading_ok = acc.get("trade_allowed", True) and acc.get("algo_trading", True)
    free_margin = float(acc.get("free_margin", 0.0) or 0.0)
    acc_icon = "🟢" if (connected and trading_ok and free_margin >= 10.0) else "🔴"
    acc_desc = f"Terhubung (Margin Bebas {free_margin:.2f} USC)" if (connected and trading_ok) else "Masalah Otorisasi / Koneksi MT5"

    # 3. Gate 3: Capacity
    cap_icon = "🟢" if len(open_pos) < max_trades else "🔴"
    cap_desc = f"{len(open_pos)}/{max_trades} Posisi Aktif"
    same_cap = int(cfg.get("max_same_direction_positions") or 0)
    counts = {"BUY": 0, "SELL": 0}
    if same_cap > 0:
        for p in open_pos:
            eff_d = effective_exposure_direction(p.get("symbol", ""), p.get("direction", "BUY"))
            counts[eff_d] = counts.get(eff_d, 0) + 1
        cap_desc += f" · searah BUY {counts['BUY']}/{same_cap} SELL {counts['SELL']}/{same_cap}"
        if max(counts.values()) >= same_cap:
            cap_icon = "🔴"

    auto_icon = "🟢" if auto_exec_on else "🔴"
    auto_desc = "AKTIF (Auto BUY/SELL Jalan)" if auto_exec_on else "NONAKTIF (auto_execution: false)"
    if cluster_cap > 0:
        cap_desc += f" · maks {cluster_cap}/cluster"

    header_block = (
        f"{SEPARATOR}\n"
        f"🔎 *AUDIT KESIAPAN EKSEKUSI PASAR (REAL-TIME)*\n"
        f"{SEPARATOR}\n"
        f"🛡️ *PINTU GERBANG RISIKO & AKUN:*\n"
        f"• *Auto BUY/SELL* : {auto_icon} `{auto_desc}`\n"
        f"• *Risk Guardian* : {risk_icon} `{risk_desc}`\n"
        f"• *Akun MT5*       : {acc_icon} `{acc_desc}`\n"
        f"• *Kapasitas Posisi*: {cap_icon} `{cap_desc}`\n"
        f"• *Sisa Anggaran Entry*: `{rem_budget:.2f} USC`\n"
        + (f"• *Rem Global*     : 🔴 `{protect['global_pause']}`\n" if protect["global_pause"] else "") +
        f"{SEPARATOR}\n"
        f"🪙 *STATUS PASAR & SETUP TRADING SAAT INI:*\n"
    )

    pair_blocks = []
    # Prioritize open markets (both 24/7 crypto and weekday forex/commodities)
    open_markets = [s for s in symbols if is_market_open(s)]
    target_symbols = open_markets + [s for s in symbols if s not in open_markets]

    for s in target_symbols:
        market_open = is_market_open(s)
        if not market_open:
            pair_blocks.append(f"• `{s}`: 🔴 *Pasar Tutup* (Weekend/Holiday)")
            continue

        gate_blocker = None
        if s in open_symbols:
            gate_blocker = "Sudah Ada Posisi Terbuka (Menunggu TP/SL)"
        else:
            s_cl = get_symbol_cluster(s)
            if cluster_cap > 0 and cluster_counts.get(s_cl, 0) >= cluster_cap:
                gate_blocker = f"Cluster {s_cl} penuh ({cluster_counts[s_cl]}/{cluster_cap})"
            elif s in recent_losses and recent_losses[s] < loss_cooldown:
                left_min = max(1, int((loss_cooldown - recent_losses[s]) // 60))
                gate_blocker = f"Jeda setelah SL (~{left_min} menit lagi)"
            elif s in protect["paused_symbols"]:
                gate_blocker = f"Rapor simbol buruk: {protect['paused_symbols'][s]}"
            else:
                failed = LAST_FAILED.get(s)
                if failed and now - failed[0] < FAILED_ORDER_BACKOFF_SEC:
                    gate_blocker = f"Dijeda setelah order gagal: {failed[1][:60]}"

        if gate_blocker and not is_quant_trend:
            pair_blocks.append(f"• `{s}`: ⏸️ *{gate_blocker}*")
            continue

        quote = get_current_quote(s)
        df = get_ohlcv(s, timeframe=tf, count=250, closed_only=True)
        if not quote or df is None or (isinstance(df, pd.DataFrame) and df.empty):
            if gate_blocker:
                pair_blocks.append(f"• `{s}`: ⏸️ *{gate_blocker}*")
            else:
                pair_blocks.append(f"• `{s}`: ⚠️ *Feed Data MT5 Tertunda*")
            continue

        if is_v4_swing:
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=["1d"], closed_only=True)
            setup = evaluate_market_setup(
                s, df, spread_price=quote["spread_price"], digits=quote["digits"],
                multi_tf_dfs=multi_tf, config=cfg
            )
            c = float(df["close"].iloc[-1])
            d1_bias = setup.get("htf_bias", "NEUTRAL")
            dc_hi, dc_lo = setup.get("dc_high"), setup.get("dc_low")
            d1_icon = "🟢" if d1_bias == "BULLISH" else ("🔴" if d1_bias == "BEARISH" else "🟡")
            if setup.get("has_setup"):
                sig_dir = setup.get("direction")
                arrow = "🔵" if sig_dir == "BUY" else "🟡"
                pair_blocks.append(
                    f"• `{s}`: {arrow} *Kandidat teknikal {sig_dir}* 🚀\n"
                    f"  ├ *Setup*      : `{setup.get('setup_name')}`\n"
                    f"  ├ *Regime D1*  : {d1_icon} `{d1_bias}` | Close `{c}`\n"
                    f"  └ *SL / Trail* : `{setup.get('stop_price')}` (Chandelier {float((cfg.get('trailing_stop') or {}).get('atr_mult', 3.5)):g}x ATR)"
                )
            else:
                reason = setup.get("reason", "Menunggu breakout Donchian")
                pair_blocks.append(
                    f"• `{s}`: ⏳ *STANDBY*\n"
                    f"  ├ *Regime D1*  : {d1_icon} `{d1_bias}` | Close `{c}`\n"
                    f"  ├ *Donchian-{dc_period}*: `Low {dc_lo}` .. `High {dc_hi}`\n"
                    f"  └ *Keterangan* : `{reason}`"
                )
            continue

        if is_quant_trend:
            multi_tf = get_multi_timeframe_ohlcv(s, timeframes=retest.timeframes(cfg), closed_only=True)
            setup = _evaluate_quant_trend_offline(s, df, quote, multi_tf, cfg)
            qm = _quant_trend_metrics(df, setup, cfg)
            sc = _score_quant_trend_candidate(setup, qm, cfg)
            reg_icon = "🟢" if qm["regime"] == "TRENDING" else "🟡"
            if retest.enabled(cfg):
                # The legacy display score is not an entry gate.
                req_line = f"AI ≥ `{sc['ai_min_conf']:.0f}%`" if sc["ai_enabled"] else "AI nonaktif"
            else:
                score_val = sc["overall_score"]
                min_score = sc["min_entry_score"]
                score_icon = "🟢" if sc["technical_passed"] else ("🟡" if score_val >= 60 else "🔴")
                req_line = f"{score_icon} *Skor* `{score_val}/100` (Syarat ≥ `{min_score}`" + (f" + AI ≥ `{sc['ai_min_conf']:.0f}%`" if sc["ai_enabled"] else "") + ")"

            last_c = LAST_CANDLE_DECISION.get(s)
            last_e = LAST_ENTRY_DECISION.get(s)

            eff_blocker = gate_blocker
            if not eff_blocker and setup.get("has_setup") and same_cap > 0:
                cand_eff = effective_exposure_direction(s, setup.get("direction", "BUY"))
                if counts.get(cand_eff, 0) >= same_cap:
                    eff_blocker = f"Batas {same_cap} posisi searah {cand_eff} penuh ({counts[cand_eff]}/{same_cap})"
            if not eff_blocker and setup.get("has_setup") and len(open_pos) >= max_trades:
                eff_blocker = f"Slot posisi penuh ({len(open_pos)}/{max_trades})"
            if (not eff_blocker and setup.get("has_setup") and last_e
                    and last_e.get("time") == setup.get("time") and last_e.get("trigger_time") == setup.get("trigger_time")
                    and str(last_e.get("decision") or "").startswith("REJECTED_AI")):
                eff_blocker = str(last_e.get("reason") or "Ditolak AI Filter")

            last_e_meta = ""
            if last_e:
                age_sec = max(0, int(now - float(last_e.get("observed_at", now))))
                last_e_meta = f" · Scan {age_sec}s lalu"
            ai_badge = ""
            if (last_c and last_c.get("ai_status") and last_c["ai_status"] != "not_checked"
                    and (last_c.get("time"), last_c.get("trigger_time"))
                    == (setup.get("time"), setup.get("trigger_time"))):
                ai_badge = f" · AI `{_safe_tg_text(last_c['ai_status'])}`"
            rvol_short_txt = "N/A" if qm["rvol_text"] == "N/A" else f"{float(qm['rvol']):.2f}x"
            rvol_frag = f"RVOL `{rvol_short_txt}`"
            ts_str = f"TS `{qm['trend_strength']:.2f}/{float(qt_cfg.get('min_trend_strength', 0.48)):.2f}`"

            if setup.get("has_setup"):
                sig_dir = setup.get("direction")
                arrow = "🔵" if sig_dir == "BUY" else "🟡"
                safe_blocker = _safe_tg_text(eff_blocker) if eff_blocker else ""
                status_text = f"⏸️ `{safe_blocker}`" if safe_blocker else "🔎 `Lolos teknikal · cek AI dan risiko`"
                pair_blocks.append(
                    f"• `{s}` {arrow} *{sig_dir}* | {req_line}\n"
                    f"  ├ {sc['checks_line']}\n"
                    f"  └ {status_text}{ai_badge}{last_e_meta}"
                )
            else:
                reason = _safe_tg_text(setup.get("reason", "Menunggu setup Quant Trend"))
                side_label = sc["side_hint"]
                if eff_blocker:
                    reason = f"{_safe_tg_text(eff_blocker)} ({reason})"
                pair_blocks.append(
                    f"• `{s}` ⏳ *HOLD ({side_label})* | {req_line}\n"
                    f"  ├ {reg_icon} `{qm['regime']}` · {ts_str} · {rvol_frag}\n"
                    f"  ├ {sc['checks_line']}\n"
                    f"  └ ⏸️ `{reason}`{ai_badge}{last_e_meta}"
                )
            continue

        multi_tf = get_multi_timeframe_ohlcv(s, closed_only=True)
        setup = evaluate_market_setup(
            s, df, spread_price=quote["spread_price"], digits=quote["digits"],
            df_htf=multi_tf.get("15m"), multi_tf_dfs=multi_tf,
            confluence_threshold_pct=thresh, config=cfg
        )

        from sal_trade.strategy import populate_indicators, calculate_multi_tf_matrix
        df_ind = populate_indicators(df)
        last_bar = df_ind.iloc[-1]
        c = float(last_bar["close"])
        rsi = float(last_bar["rsi"])
        res_buy = calculate_multi_tf_matrix(multi_tf, "BUY", threshold_pct=thresh)
        res_sell = calculate_multi_tf_matrix(multi_tf, "SELL", threshold_pct=thresh)
        score_buy = res_buy["confluence_score_pct"]
        score_sell = res_sell["confluence_score_pct"]

        if setup.get("has_setup"):
            sig_dir = setup.get("direction")
            arrow = "🔵" if sig_dir == "BUY" else "🟡"
            score = score_buy if sig_dir == "BUY" else score_sell
            pair_blocks.append(
                f"• `{s}`: {arrow} *Kandidat teknikal {sig_dir}* 🚀\n"
                f"  ├ *Pola Setup* : `{setup.get('setup_name')}`\n"
                f"  ├ *Konfluensi* : `{score:.0f}%` (Lolos ≥ {thresh:.0f}%)\n"
                f"  ├ *Harga / RSI*: `{c}` | RSI `{rsi:.1f}`\n"
                f"  └ *Status*     : Menunggu detik konfirmasi candle berikutnya."
            )
        else:
            reason = setup.get("reason", "Menunggu formasi konfluensi pantulan")
            dom_dir = "🔵 Cenderung BUY" if score_buy > score_sell else ("🟡 Cenderung SELL" if score_sell > score_buy else "⚪ Netral")
            pair_blocks.append(
                f"• `{s}`: ⏳ *STANDBY*\n"
                f"  ├ *Harga / RSI*: `{c}` | RSI `{rsi:.1f}`\n"
                f"  ├ *Konfluensi* : BUY `{score_buy:.0f}%` | SELL `{score_sell:.0f}%` (Ambang ≥ {thresh:.0f}%)\n"
                f"  ├ *Arah Tren*  : {dom_dir}\n"
                f"  └ *Keterangan* : `{reason}`"
            )

    blockers = []
    if not auto_exec_on:
        blockers.append("Eksekusi otomatis nonaktif")
    if not risk_data_ok or risk_halted or rem_budget <= 0:
        blockers.append("Periksa data risiko dan sisa anggaran")
    if not connected or not trading_ok or free_margin < 10:
        blockers.append("Periksa izin trading dan margin MT5")
    if len(open_pos) >= max_trades:
        blockers.append("Kapasitas posisi penuh")
    if protect["global_pause"]:
        blockers.append("Rem global aktif")
    summary = " · ".join(blockers) if blockers else "Pemeriksaan teknikal selesai"
    footer = f"\n{SEPARATOR}\nℹ️ *{_safe_tg_text(summary)}.* Pratinjau lokal tanpa panggilan AI baru."
    part = header_block
    for block in [*pair_blocks, footer]:
        if len(part) + len(block) > 3600:
            bot.send_message(part, reply_markup=bot.get_main_keyboard())
            part = ""
        if len(block) > 3500:
            for start in range(0, len(block), 3500):
                bot.send_message(block[start:start + 3500], parse_mode=None)
        else:
            part += "\n" + block
    if part:
        bot.send_message(part, reply_markup=bot.get_main_keyboard())


def _safe_tg_text(value: Any) -> str:
    return str(value or "").replace("`", "'").replace("*", "").replace("_", " ").strip()


def _position_open_timestamp(position: Dict[str, Any]) -> Optional[float]:
    """Extracts UTC open epoch seconds from MT5 adapter (`open_time_ts`) or legacy fields."""
    for field in ("open_time_ts", "open_time"):
        raw = position.get(field)
        if raw is None or isinstance(raw, bool) or raw == "":
            continue
        try:
            opened = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(opened) and opened > 0:
            return opened
    raw_str = position.get("time_open")
    if isinstance(raw_str, str) and raw_str.strip():
        try:
            ts = pd.to_datetime(raw_str.strip().removesuffix(" UTC"), utc=True, errors="coerce")
            if pd.notna(ts):
                return float(ts.timestamp())
        except Exception:
            return None
    return None


def _position_open_minutes(position: Dict[str, Any], now_ts: float) -> float:
    opened = _position_open_timestamp(position)
    if opened is None:
        return 0.0
    return max(0.0, (float(now_ts) - opened) / 60.0)


_REVIEW_STATE_PATH = os.path.join(os.path.dirname(__file__), "position_review_state.json")


def _load_review_timestamps() -> None:
    try:
        if not os.path.exists(_REVIEW_STATE_PATH):
            return
        import json as _json
        with open(_REVIEW_STATE_PATH, encoding="utf-8") as handle:
            data = _json.load(handle)
        if isinstance(data, dict):
            for k, v in data.items():
                try:
                    _POSITION_AI_REVIEW_TS.setdefault(int(k), float(v))
                except (TypeError, ValueError):
                    continue
    except Exception:
        pass


def _save_review_timestamps() -> None:
    try:
        from sal_trade.runtime import atomic_json
        atomic_json(_REVIEW_STATE_PATH, {str(k): float(v) for k, v in _POSITION_AI_REVIEW_TS.items()})
    except Exception:
        pass


class _PositionReviewWorker:
    """Bounded async executor so periodic AI position reviews never stall risk/scan loops."""

    def __init__(self, *, max_workers: int = 2, max_inflight: int = 4):
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pos-review-ai")
        self.futures: Dict[int, tuple[Any, Dict[str, Any], float]] = {}
        self.max_inflight = int(max_inflight)

    def submit(self, position: Dict[str, Any], cfg: dict, now_val: float, reviewer=None) -> bool:
        ticket = int(position.get("ticket") or 0)
        if not ticket or ticket in self.futures or len(self.futures) >= self.max_inflight:
            return False
        snap = dict(position)
        fut = self.pool.submit(
            evaluate_open_position_with_ai, snap, cfg, now_ts=now_val, ai_reviewer=reviewer
        )
        self.futures[ticket] = (fut, snap, now_val)
        return True

    def pop_completed(self) -> List[tuple[int, Dict[str, Any], Optional[Dict[str, Any]], Optional[Exception]]]:
        done = []
        for ticket, (fut, snap, _ts) in list(self.futures.items()):
            if not fut.done():
                continue
            self.futures.pop(ticket, None)
            try:
                done.append((ticket, snap, fut.result(), None))
            except Exception as err:
                done.append((ticket, snap, None, err))
        return done

    def prune_closed(self, active_tickets: set) -> None:
        for ticket in list(self.futures.keys()):
            if ticket not in active_tickets:
                self.futures.pop(ticket, None)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


def _compute_position_r_and_risk(position: Dict[str, Any]) -> Tuple[float, float]:
    ticket = int(position.get("ticket") or 0)
    open_px = float(position.get("price_open") or 0.0)
    cur_px = float(position.get("price_current") or open_px)
    sl_px = float(position.get("sl") or 0.0)
    direction = str(position.get("direction") or "").upper()
    initial_risk = 0.0
    if ticket:
        tracking = get_position_tracking(ticket) or {}
        initial_risk = float(tracking.get("initial_risk") or 0.0)
        if initial_risk <= 0:
            csv_risk = get_initial_risk_from_csv(ticket)
            if csv_risk and csv_risk > 0:
                initial_risk = float(csv_risk)
    if initial_risk <= 0 and open_px > 0 and sl_px > 0:
        initial_risk = abs(open_px - sl_px)
    if initial_risk <= 0 or open_px <= 0:
        return 0.0, 0.0
    diff = (cur_px - open_px) if direction == "BUY" else (open_px - cur_px)
    return diff / initial_risk, initial_risk


def evaluate_open_position_with_ai(
    position: Dict[str, Any],
    cfg: dict,
    *,
    now_ts: Optional[float] = None,
    ai_reviewer=None,
) -> Dict[str, Any]:
    """Compares entry baseline features against fresh closed 15m/1h indicators and queries AI."""
    from sal_trade.ai_filter import evaluate_position_review
    from sal_trade.ft_strategy import QuantTrendStrategy
    from sal_trade.signal_features import get_entry_feature_by_ticket

    now_val = float(now_ts if now_ts is not None else time.time())
    ticket = int(position.get("ticket") or 0)
    symbol = str(position.get("symbol") or "")
    direction = str(position.get("direction") or "").upper()
    open_px = float(position.get("price_open") or 0.0)
    cur_px = float(position.get("price_current") or open_px)
    pnl_usc = float(position.get("profit") or 0.0) + float(position.get("swap") or 0.0)
    current_r, initial_risk = _compute_position_r_and_risk(position)
    open_min = _position_open_minutes(position, now_val)

    entry_row = get_entry_feature_by_ticket(ticket) if ticket else {}
    entry_snap = {
        "candle_time": entry_row.get("candle_time") or "",
        "rsi": entry_row.get("rsi") or "",
        "adx": entry_row.get("adx") or "",
        "rvol": entry_row.get("rvol") or "",
        "htf_bias": entry_row.get("htf_bias") or "",
        "setup_name": entry_row.get("setup_name") or "",
    } if entry_row else {}

    digits = 2
    current_snap: Dict[str, Any] = {
        "regime": "UNKNOWN",
        "trend_strength": None,
        "ema_fast": None,
        "ema_slow": None,
        "rsi": None,
        "adx": None,
        "rvol": None,
        "htf_bias": "UNAVAILABLE",
        "close": cur_px,
    }
    try:
        quote = get_current_quote(symbol)
        if isinstance(quote, dict) and quote.get("digits"):
            digits = int(quote["digits"])
    except Exception:
        pass

    tech_aligned = True
    try:
        mtf = get_multi_timeframe_ohlcv(symbol, timeframes=["15m", "1h", "5m"], closed_only=True)
        df_15m = mtf.get("15m") if isinstance(mtf, dict) else None
        if isinstance(df_15m, pd.DataFrame) and len(df_15m) >= 55:
            strat = QuantTrendStrategy(config=cfg)
            ind = strat.populate_indicators(df_15m, {"pair": symbol, "multi_tf_dfs": mtf})
            last = ind.iloc[-1]
            ema_f = float(last["ema_fast"])
            ema_s = float(last["ema_slow"])
            close_15m = float(last["close"])
            htf_bias = str(ind.attrs.get("htf_bias") or last.get("htf_bias") or "UNAVAILABLE")
            current_snap = {
                "regime": str(last.get("regime", "SIDEWAYS")),
                "trend_strength": round(float(last.get("trend_strength", 0.0)), 2),
                "ema_fast": round(ema_f, digits),
                "ema_slow": round(ema_s, digits),
                "rsi": round(float(last.get("rsi", 50.0)), 1),
                "adx": round(float(last.get("adx", 20.0)), 1),
                "rvol": round(float(last["rvol"]), 2) if pd.notna(last.get("rvol")) else None,
                "htf_bias": htf_bias,
                "close": round(close_15m, digits),
            }
            if direction == "BUY":
                tech_aligned = (ema_f > ema_s) and (close_15m >= ema_f or htf_bias == "BULLISH") and (htf_bias != "BEARISH")
            elif direction == "SELL":
                tech_aligned = (ema_f < ema_s) and (close_15m <= ema_f or htf_bias == "BEARISH") and (htf_bias != "BULLISH")
    except Exception:
        pass

    review_ctx = {
        "ticket": ticket,
        "symbol": symbol,
        "direction": direction,
        "open_minutes": round(open_min, 1),
        "entry_price": open_px,
        "current_price": cur_px,
        "sl": float(position.get("sl") or 0.0),
        "tp": float(position.get("tp") or 0.0),
        "pnl_usc": round(pnl_usc, 2),
        "current_r": round(current_r, 2),
        "technical_aligned": tech_aligned,
        "entry_baseline": entry_snap or "not_recorded",
        "current_indicators": current_snap,
    }
    reviewer = ai_reviewer or evaluate_position_review
    ai_res = reviewer(review_ctx, cfg)
    return {
        "ticket": ticket,
        "symbol": symbol,
        "direction": direction,
        "digits": digits,
        "pnl_usc": pnl_usc,
        "current_r": current_r,
        "initial_risk": initial_risk,
        "open_minutes": open_min,
        "technical_aligned": tech_aligned,
        "entry_baseline": entry_snap,
        "current_indicators": current_snap,
        "ai": ai_res,
    }


def format_ai_position_review_card(
    position: Dict[str, Any],
    review: Dict[str, Any],
    *,
    rate: float = 165.0,
    title_prefix: Optional[str] = None,
    auto_bep_note: Optional[str] = None,
) -> str:
    """Formats Telegram AI review card obeying green/red PnL and blue/yellow side colors."""
    ticket = int(review.get("ticket") or position.get("ticket") or 0)
    symbol = str(review.get("symbol") or position.get("symbol") or "")
    direction = str(review.get("direction") or position.get("direction") or "").upper()
    pnl_usc = float(review.get("pnl_usc", 0.0))
    current_r = float(review.get("current_r", 0.0))
    open_min = float(review.get("open_minutes", 0.0))
    pnl_icon = "🟢" if pnl_usc >= 0 else "🔴"
    dir_icon = "🔵" if direction == "BUY" else "🟡"
    pnl_idr = int(pnl_usc * rate)
    pnl_str = (
        f"{pnl_icon} +{pnl_usc:.2f} USC (+Rp {pnl_idr:,})"
        if pnl_usc >= 0 else
        f"{pnl_icon} {pnl_usc:.2f} USC (-Rp {abs(pnl_idr):,})"
    )

    ai = review.get("ai") or {}
    action = str(ai.get("action") or "HOLD").upper()
    aligned = bool(ai.get("aligned", review.get("technical_aligned", True)))
    conf = ai.get("confidence")
    conf_str = f"{float(conf):.0f}%" if conf is not None else "Offline"
    if action == "EXIT_NOW" or not aligned:
        verdict_badge = "🔴 *BERUBAH ARAH (EXIT NOW)*"
    elif action == "MOVE_BEP":
        verdict_badge = "🟡 *PERKETAT BEP (MOVE BEP)*"
    else:
        verdict_badge = "🟢 *SEARAH (HOLD)*"

    entry_b = review.get("entry_baseline") or {}
    if entry_b:
        entry_line = (
            f"RSI `{entry_b.get('rsi') or '-'}`, ADX `{entry_b.get('adx') or '-'}`, "
            f"RVOL `{entry_b.get('rvol') or '-'}`, HTF `{_safe_tg_text(entry_b.get('htf_bias') or '-')}`"
        )
    else:
        entry_line = "Baseline CSV tidak tercatat (trade lama/manual)"

    cur = review.get("current_indicators") or {}
    cur_rvol = f"{cur['rvol']:.2f}x" if cur.get("rvol") is not None else "-"
    cur_ts = f"{cur['trend_strength']:.2f}" if cur.get("trend_strength") is not None else "-"
    cur_line = (
        f"`{_safe_tg_text(cur.get('regime', 'UNKNOWN'))}` · TS `{cur_ts}` · "
        f"RSI `{cur.get('rsi') if cur.get('rsi') is not None else '-'}` · "
        f"ADX `{cur.get('adx') if cur.get('adx') is not None else '-'}` · "
        f"RVOL `{cur_rvol}` · HTF `{_safe_tg_text(cur.get('htf_bias', 'UNAVAILABLE'))}`"
    )
    changed_text = _safe_tg_text(ai.get("changed") or "-")
    reason_text = _safe_tg_text(ai.get("reason") or "-")
    header = title_prefix or f"🧠 *CEK POSISI AI #{ticket}*"
    extra = f"\n• *Aksi Auto*  : {_safe_tg_text(auto_bep_note)}" if auto_bep_note else ""

    return (
        f"{SEPARATOR}\n"
        f"{header}\n"
        f"{SEPARATOR}\n"
        f"• *Simbol*     : `{symbol}` ({dir_icon} {direction}) · `{position.get('volume', 0)} Lot`\n"
        f"• *Floating*   : *{pnl_str}* (`{current_r:+.2f}R` · `{int(open_min)}m`)\n"
        f"• *Saat Entry* : {entry_line}\n"
        f"• *Sekarang*   : {cur_line}\n"
        f"• *Perubahan*  : {changed_text}\n"
        f"• *Vonis AI*   : {verdict_badge} (`{conf_str}`) — {reason_text}{extra}\n"
        f"{SEPARATOR}"
    )


def handle_ai_positions_command(bot: TelegramBot, *, ai_reviewer=None):
    """On-demand Telegram handler: checks all open positions with AI against entry baseline."""
    cfg = load_config()
    try:
        positions = get_open_positions(magics=bot_magics(cfg))
    except MT5DataError as err:
        bot.send_message(
            f"⚠️ *MT5 belum terbaca untuk cek posisi AI*: `{_safe_tg_text(err)}`",
            reply_markup=bot.get_main_keyboard(),
        )
        return
    if not positions:
        bot.send_message(
            "ℹ️ *Tidak ada posisi terbuka saat ini untuk dievaluasi AI.*",
            reply_markup=bot.get_main_keyboard(),
        )
        return

    bot.send_message(
        f"🧠 *Mengevaluasi {len(positions)} posisi terbuka dengan AI (15m/1h vs saat entry)...*",
        reply_markup=bot.get_main_keyboard(),
    )
    rate = idr_rate()
    now_ts = time.time()
    for p in positions:
        review = evaluate_open_position_with_ai(p, cfg, now_ts=now_ts, ai_reviewer=ai_reviewer)
        _POSITION_AI_REVIEW_TS[int(p["ticket"])] = now_ts
        card = format_ai_position_review_card(
            p, review, rate=rate, title_prefix=f"🧠 *REVIEW AI MANUAL POSISI #{int(p['ticket'])}*"
        )
        markup = {
            "inline_keyboard": [
                [
                    {"text": "🛡️ Geser BEP", "callback_data": f"bep_{p['ticket']}"},
                    {"text": "❌ Tutup Posisi", "callback_data": f"close_{p['ticket']}"},
                ]
            ]
        }
        bot.send_message(card, reply_markup=markup)


def _apply_periodic_review_result(
    bot: TelegramBot,
    live_pos: Dict[str, Any],
    snapshot_pos: Dict[str, Any],
    review: Dict[str, Any],
    rev_cfg: dict,
    *,
    rate: float,
    now_val: float,
) -> bool:
    """Re-validates ticket/direction/age/SL against live MT5 state before alerting or moving BEP."""
    ai = review.get("ai") or {}
    if ai.get("status") != "ok":
        return False
    ticket = int(live_pos["ticket"])
    if (str(live_pos.get("symbol")) != str(snapshot_pos.get("symbol"))
            or str(live_pos.get("direction")).upper() != str(snapshot_pos.get("direction")).upper()):
        return False
    min_open_min = max(0.0, float(rev_cfg.get("min_open_minutes", 10)))
    if _position_open_minutes(live_pos, now_val) < min_open_min:
        return False

    alert_conf_min = float(rev_cfg.get("alert_confidence_min", 70.0))
    notify_aligned = bool(rev_cfg.get("notify_when_aligned", False))
    auto_move_bep = bool(rev_cfg.get("auto_move_bep", False))
    min_bep_r = float(rev_cfg.get("min_bep_profit_r", 0.4))
    auto_close = bool(rev_cfg.get("auto_close_on_reversal", False))

    action = str(ai.get("action") or "HOLD").upper()
    aligned = bool(ai.get("aligned", True))
    conf = float(ai.get("confidence") or 0.0)
    current_r, _ = _compute_position_r_and_risk(live_pos)
    review = dict(review, current_r=current_r, open_minutes=_position_open_minutes(live_pos, now_val))
    open_px = float(live_pos.get("price_open") or 0.0)
    cur_sl = float(live_pos.get("sl") or 0.0)
    direction = str(live_pos.get("direction") or "").upper()
    sl_already_better = bool(
        open_px > 0 and cur_sl > 0 and ((direction == "BUY" and cur_sl >= open_px) or (direction == "SELL" and cur_sl <= open_px))
    )

    auto_note = None
    wants_auto_close = bool(auto_close and action == "EXIT_NOW" and not aligned and conf >= alert_conf_min)
    wants_auto_bep = bool(
        auto_move_bep and action in ("MOVE_BEP", "EXIT_NOW")
        and conf >= alert_conf_min and current_r >= min_bep_r and not sl_already_better
    )
    if wants_auto_close or wants_auto_bep:
        snap_vol = snapshot_pos.get("volume")
        live_vol = live_pos.get("volume")
        volume_changed = (
            snap_vol is not None and live_vol is not None
            and abs(float(live_vol) - float(snap_vol)) > 1e-8
        )
        try:
            tick_fresh = bool(is_market_open(str(live_pos.get("symbol") or "")))
        except Exception:
            tick_fresh = False

        if volume_changed:
            auto_note = f"Aksi otomatis dilewati (volume berubah {snap_vol} -> {live_vol} lot)"
        elif not tick_fresh:
            auto_note = "Aksi otomatis dilewati (pasar tutup / tick tidak segar)"
        elif wants_auto_close:
            res_close = close_position_by_ticket(ticket, comment="AI-PosReview")
            if res_close.get("success"):
                auto_note = f"Posisi ditutup otomatis oleh Review AI Berkala di {res_close.get('price')}"
        elif wants_auto_bep:
            res_bep = modify_position_bep(ticket)
            if res_bep.get("success") and not res_bep.get("already_set"):
                auto_note = f"SL otomatis digeser ke BEP ({res_bep.get('new_sl')})"

    should_notify = (
        notify_aligned
        or bool(auto_note)
        or action == "MOVE_BEP"
        or action == "EXIT_NOW"
        or (not aligned and conf >= alert_conf_min)
    )
    if not should_notify:
        return False

    prefix = (
        f"🚨 *PERINGATAN REVIEW AI BERKALA #{ticket}*"
        if (action == "EXIT_NOW" or not aligned) else
        f"🔄 *REVIEW AI BERKALA #{ticket}*"
    )
    card = format_ai_position_review_card(
        live_pos, review, rate=rate, title_prefix=prefix, auto_bep_note=auto_note
    )
    markup = {
        "inline_keyboard": [
            [
                {"text": "🛡️ Geser BEP", "callback_data": f"bep_{ticket}"},
                {"text": "❌ Tutup Posisi", "callback_data": f"close_{ticket}"},
            ]
        ]
    }
    bot.send_message(card, reply_markup=markup)
    return True


def review_open_positions_with_ai(
    bot: TelegramBot,
    cfg: dict,
    *,
    now_ts: Optional[float] = None,
    ai_reviewer=None,
    review_worker: Optional[_PositionReviewWorker] = None,
    persist_state: bool = False,
) -> int:
    """Periodic background AI check for open trades; non-blocking when review_worker is supplied."""
    rev_cfg = (cfg or {}).get("ai_position_review") or {}
    if not rev_cfg.get("enabled", True):
        return 0
    if not (cfg.get("ai_filter") or {}).get("openai", {}).get("enabled", True):
        return 0

    try:
        positions = get_open_positions(magics=bot_magics(cfg))
    except MT5DataError:
        return 0

    now_val = float(now_ts if now_ts is not None else time.time())
    by_ticket = {int(p["ticket"]): p for p in positions}
    active_tickets = set(by_ticket.keys())
    removed = False
    for old_ticket in list(_POSITION_AI_REVIEW_TS.keys()):
        if old_ticket not in active_tickets:
            _POSITION_AI_REVIEW_TS.pop(old_ticket, None)
            removed = True
    if review_worker is not None:
        review_worker.prune_closed(active_tickets)
    if persist_state and removed:
        _save_review_timestamps()
    if not positions:
        return 0

    interval_sec = max(60.0, float(rev_cfg.get("interval_minutes", 30)) * 60.0)
    min_open_min = max(0.0, float(rev_cfg.get("min_open_minutes", 10)))
    rate = idr_rate()
    notified = 0

    if review_worker is not None:
        for ticket, snap, review, err in review_worker.pop_completed():
            live_pos = by_ticket.get(ticket)
            if err is not None or live_pos is None or review is None:
                continue
            if _apply_periodic_review_result(bot, live_pos, snap, review, rev_cfg, rate=rate, now_val=now_val):
                notified += 1
        for p in positions:
            ticket = int(p["ticket"])
            if _position_open_minutes(p, now_val) < min_open_min:
                continue
            last_checked = _POSITION_AI_REVIEW_TS.get(ticket, 0.0)
            if last_checked and (now_val - last_checked) < interval_sec:
                continue
            if review_worker.submit(p, cfg, now_val, reviewer=ai_reviewer):
                _POSITION_AI_REVIEW_TS[ticket] = now_val
                if persist_state:
                    _save_review_timestamps()
        return notified

    for p in positions:
        ticket = int(p["ticket"])
        if _position_open_minutes(p, now_val) < min_open_min:
            continue
        last_checked = _POSITION_AI_REVIEW_TS.get(ticket, 0.0)
        if last_checked and (now_val - last_checked) < interval_sec:
            continue
        _POSITION_AI_REVIEW_TS[ticket] = now_val
        if persist_state:
            _save_review_timestamps()
        review = evaluate_open_position_with_ai(p, cfg, now_ts=now_val, ai_reviewer=ai_reviewer)
        if _apply_periodic_review_result(bot, p, p, review, rev_cfg, rate=rate, now_val=now_val):
            notified += 1

    return notified


def _run_engine_daemon():
    """Main continuous daemon loop."""
    setup_global_exception_handler()
    cfg = load_config()
    tg_cfg = cfg.get("telegram", {})
    token = tg_cfg.get("bot_token")
    chat_id = tg_cfg.get("chat_id")

    bot = TelegramBot(token, chat_id, tg_cfg.get("owner_id"))
    bot.start_background_io()
    ensure_mt5_connected()
    acc = get_account_summary()
    sync_risk_status()

    print("🚀 Sal-Trade MT5 Engine Started (@saaaltrade_bot)")
    print(f"📊 Account: {acc.get('login')} ({acc.get('server')}) | Balance: {acc.get('balance')} USC")

    # Send Welcome / Online Notification to Telegram
    symbols_str = ", ".join(cfg.get("watched_symbols", []))
    max_loss = float(cfg.get("max_daily_loss_usc", 100.0))
    max_trades = int(cfg.get("max_open_trades", 10))
    rate = idr_rate(cfg)
    partial_cfg = cfg.get("partial_take_profit", {})
    trail_cfg = cfg.get("trailing_stop", {})
    dyn_cfg = cfg.get("dynamic_lot_sizing", {})
    version = cfg.get("version", "")
    if partial_cfg.get("enabled", True):
        if str(partial_cfg.get("mode", "r_multiple") or "r_multiple").lower() == "pnl_pct":
            tp1_trig_lbl = f"+{float(partial_cfg.get('trigger_pnl_pct', 15.0)):g}% PnL ({float(partial_cfg.get('leverage', 15.0)):g}x lev)"
        else:
            tp1_trig_lbl = f"+{float(partial_cfg.get('trigger_r', 0.8)):.2f}R"
        bep_lbl = " (SL ➔ BEP)" if partial_cfg.get("move_sl_to_bep", True) else ""
        stage_text = f"TP1 {int(round(float(partial_cfg.get('ratio', 0.5)) * 100))}% di {tp1_trig_lbl}{bep_lbl}"
    elif cfg.get("bep_enabled", True) and float(cfg.get("bep_trigger_r", 0.70)) < 90.0:
        stage_text = f"Auto-BEP di +{float(cfg.get('bep_trigger_r', 0.70)):.2f}R"
    else:
        stage_text = "Tanpa BEP Dini (Biarkan Trend Runner)"
    if trail_cfg.get("enabled", True):
        if str(trail_cfg.get("mode", "r_multiple")).lower() == "chandelier_atr":
            stage_text += f" + Chandelier {float(trail_cfg.get('atr_mult', 3.5)):.1f}x ATR"
        else:
            stage_text += f" + Runner Trailing {float(trail_cfg.get('trail_distance_r', 0.4)):.2f}R"
    if cfg.get("use_custom_stoploss", False):
        raw_steps = cfg.get("custom_stoploss_steps") or []
        step_lbl = "/".join(f"+{float(s[0]):g}R" for s in raw_steps if isinstance(s, (list, tuple)) and len(s) == 2)
        stage_text += f" + Freqtrade Custom SL ({step_lbl})" if step_lbl else " + Freqtrade Custom SL"
    if dyn_cfg.get("enabled", False):
        if dyn_cfg.get("risk_tiering_enabled", True):
            sizing_text = (f"Dynamic {float(dyn_cfg.get('tier3_risk_pct', 1.0)):.1f}% - "
                           f"{float(dyn_cfg.get('tier1_risk_pct', 1.8)):.1f}% equity")
        else:
            sizing_text = f"Fixed-Fractional {float(dyn_cfg.get('risk_pct', 1.5)):.1f}% equity (max {float(dyn_cfg.get('max_risk_usc', 14.6)):.1f} USC)"
    else:
        sizing_text = "Fixed lot per simbol"
    loss_cd_min = int(cfg.get("loss_cooldown_sec", 900)) // 60
    is_v4_swing = cfg.get("strategy_mode") == "swing_donchian"
    is_quant_trend = cfg.get("strategy_mode") == "quant_trend"
    sd_cfg = cfg.get("swing_donchian") or {}
    qt_cfg = cfg.get("quant_trend") or {}
    if is_quant_trend:
        strat_line = (
            f"Quant Trend ({cfg.get('timeframe', '15m').upper()} EMA{int(qt_cfg.get('ema_fast', 20))}/{int(qt_cfg.get('ema_slow', 50))}, "
            f"SL {float(qt_cfg.get('sl_atr_mult', 5.0)):g}x ATR, TP {float(qt_cfg.get('tp_rr', 3.0)):g}R)"
        )
        if retest.enabled(cfg):
            strat_line += " · H4/M30 searah · Retest M5 EMA 8/21/55"
    elif is_v4_swing:
        strat_line = f"Donchian-{int(sd_cfg.get('channel_period', 40))} Breakout ({cfg.get('timeframe', '1h').upper()}) + D1 EMA{int(sd_cfg.get('d1_fast_ema', 20))}/{int(sd_cfg.get('d1_slow_ema', 50))}"
    else:
        strat_line = "Top-Down Value Bounce (4H/1H Makro ➔ 30M/15M Nilai ➔ Pantulan Garis)"
    ai_line = f"• *AI Filter*   : `{_ai_filter_status_text(cfg)}`\n" if is_quant_trend else ""
    auto_mode_line = "🟢 *FULL-AUTO AKTIF*" if cfg.get("auto_execution", True) else "⏸️ *MONITOR ONLY (`auto_execution: false`)*"
    welcome_text = (
        f"{SEPARATOR}\n"
        f"🤖 *SAL-TRADE MT5 BRIDGE{' v' + version if version else ''} AKTIF*\n"
        f"{SEPARATOR}\n"
        f"• *Mode Eksekusi*: {auto_mode_line}\n"
        f"• *Akun Login*  : `{acc.get('login')}` ({acc.get('server')})\n"
        f"• *Saldo Modal* : `{float(acc.get('balance') or 0):.2f} USC` (~Rp {int(float(acc.get('balance') or 0)*rate):,})\n"
        f"• *Batas Rugi*  : `{max_loss:.2f} USC` (~Rp {int(max_loss*rate):,}) Dasar (+Profit Dinamis)\n"
        f"• *Strategi*    : *{strat_line}*\n"
        + ai_line +
        f"• *Multi-Stage* : {stage_text}\n"
        f"• *Kapasitas*   : `Maks {max_trades} Posisi` (Maks {int(cfg.get('max_positions_per_cluster', 0) or max_trades)}/Cluster)\n"
        f"• *Lot Sizing*  : *{sizing_text}*\n"
        + (f"• *Jeda SL*     : {loss_cd_min} menit per simbol setelah posisi rugi\n" if loss_cd_min > 0 else "") +
        f"• *Pair Dipantau*: `{symbols_str}`\n"
        f"{SEPARATOR}\n"
        f"Gunakan menu keyboard di bawah untuk kontrol dan telemetri."
    )
    bot.send_message(welcome_text, reply_markup=bot.get_main_keyboard())

    last_scan_time = 0.0
    last_bep_check = 0.0
    error_log_ts: Dict[str, float] = {}

    def report(context, error):
        # MT5 data errors repeat every cycle while the terminal is down; log them
        # at most every 20s per context. Everything else is logged immediately.
        now_ts = time.time()
        if isinstance(error, MT5DataError):
            if now_ts - error_log_ts.get(context, 0.0) < 20.0:
                return
            error_log_ts[context] = now_ts
        log_error(context, error)

    _load_review_timestamps()
    ai_worker = _AIWorker()
    review_worker = _PositionReviewWorker()
    while True:
        try:
            cfg = load_config()
            max_loss = float(cfg.get("max_daily_loss_usc", 100.0))
            try:
                get_strategy_adapter(cfg).bot_loop_start(datetime.now(timezone.utc))
            except Exception as hook_err:
                report("engine.bot_loop_start", hook_err)
            bot.ensure_background_io()
            # 1. Telegram updates. Each update is isolated so one failing command
            # cannot drop the rest of the batch (the poller already acked them).
            updates = bot.poll_updates()
            for u in updates.get("result", []) if updates.get("ok") else []:
                try:
                    if "message" in u:
                        m = u["message"]
                        if not bot.is_authorized(m):
                            continue
                        text = (m.get("text") or "").strip()
                        if text:
                            clean = normalize_command(text)
                            print(f"📩 Telegram Command: '{text}' -> [{clean}]")
                            dispatch_command(bot, clean, max_loss)
                    elif "callback_query" in u:
                        cq = u["callback_query"]
                        if bot.is_authorized(cq):
                            handle_callback_query(bot, cq)
                except Exception as cmd_err:
                    report("engine.telegram_command", cmd_err)

            # 2. Position management first (every 2s): protecting open trades
            # and flushing closed-trade telemetry before any daily report or scan.
            cur_time = time.time()
            if cur_time - last_bep_check >= 2:
                last_bep_check = cur_time
                try:
                    manage_active_positions_and_exits(bot)
                except Exception as manage_err:
                    report("engine.manage_positions", manage_err)

            # 2a. Shadow outcomes of logged signals (once a minute, best-effort).
            try:
                process_shadow_outcomes(cfg)
            except Exception as shadow_err:
                report("engine.shadow_outcomes", shadow_err)

            # 2b. Automatic end-of-day report (once per local day).
            if cur_time_report_due(cfg):
                try:
                    maybe_send_daily_report(bot, cfg)
                except Exception as report_err:
                    report("engine.daily_report", report_err)

            # 2c. Periodic AI in-trade position health review (non-blocking).
            try:
                review_open_positions_with_ai(
                    bot, cfg, now_ts=cur_time, review_worker=review_worker, persist_state=True
                )
            except Exception as ai_pos_err:
                report("engine.ai_position_review", ai_pos_err)

            # 3. Periodic market scan (default 30s) or prompt AI-result collection
            scan_interval = int(cfg.get("scan_interval_sec", 30))
            if cur_time - last_scan_time >= scan_interval or (
                ai_worker.has_completed_futures() and cur_time - last_scan_time >= 1.0
            ):
                last_scan_time = cur_time
                try:
                    scan_markets_and_execute(bot, ai_worker=ai_worker)
                except Exception as scan_err:
                    report("engine.scan_markets", scan_err)

            time.sleep(0.5)

        except KeyboardInterrupt:
            print("\nShutting down Sal-Trade MT5 Engine...")
            bot.stop_background_io()
            ai_worker.pool.shutdown(wait=False, cancel_futures=True)
            review_worker.shutdown()
            break
        except Exception as e:
            report("engine_daemon_loop", e)
            time.sleep(3)


_REPORT_CHECK = {"ts": 0.0}


def local_today(cfg):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo(cfg.get("daily_timezone", "Asia/Jakarta"))).date()


def cur_time_report_due(cfg) -> bool:
    """Cheap throttle: evaluate the daily-report schedule at most once a minute."""
    if not (cfg.get("daily_report") or {}).get("enabled", True):
        return False
    now = time.time()
    if now - _REPORT_CHECK["ts"] < 60:
        return False
    _REPORT_CHECK["ts"] = now
    return True


def maybe_send_daily_report(bot: TelegramBot, cfg) -> bool:
    """Sends yesterday's report once, after daily_report.hour local time."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    from sal_trade.telemetry_logger import load_report_state, save_report_state
    settings = cfg.get("daily_report") or {}
    local_now = datetime.now(ZoneInfo(cfg.get("daily_timezone", "Asia/Jakarta")))
    if local_now.hour < int(settings.get("hour", 0)):
        return False
    yesterday = (local_now.date() - timedelta(days=1)).isoformat()
    state = load_report_state()
    if state.get("last_report_date", "") >= yesterday:
        return False
    send_daily_report(bot, local_now.date() - timedelta(days=1), title="LAPORAN HARIAN",
                      attach=bool(settings.get("attach_files", True)))
    state["last_report_date"] = yesterday
    save_report_state(state)
    return True


def dispatch_command(bot: TelegramBot, clean: str, max_loss: float = 100.0):
    """Routes a normalized Telegram command to its handler."""
    if clean == "help":
        help_text = (
            f"📖 *PANDUAN PERINTAH SAL-TRADE MT5*\n\n"
            f"`/status`      : Cek saldo, equity & risiko dinamis (Batas dasar {max_loss:.0f} USC)\n"
            f"`/check`       : 🔍 Audit kenapa belum entry (Risk, MT5, jeda SL & Setup)\n"
            f"`/scan`        : Pindai indikator teknikal sekarang (tanpa membuka order)\n"
            f"`/matrix`      : Tampilkan Matriks Regime D1 & Donchian (atau Konfluensi Multi-TF)\n"
            f"`/recap`       : Rekapitulasi performa & profit factor hari ini\n"
            f"`/positions`   : Cek posisi terbuka & tombol BEP/Close\n"
            f"`/cek_ai`      : 🧠 Evaluasi AI posisi terbuka vs kondisi entry\n"
            f"`/daily_profit`: 💵 Catat & cek log profit harian (CSV)\n"
            f"`/audit`       : Unduh dan ringkas rekaman telemetri CSV\n"
            f"`/error`       : Cek log error & unduh error.log jika ada masalah\n"
            f"`/clear_error` : Bersihkan dan reset berkas error.log\n"
            f"`/stop`        : Kunci darurat (tutup semua posisi bot + kunci entry)\n"
            f"`/resume`      : Buka kunci; rugi harian tetap dihitung\n"
            f"`/reset`       : Reset penuh dengan konfirmasi; rugi hari ini dihapus dari perhitungan\n"
            f"`/report`      : Laporan hari ini (PnL, penyebab kalah) + file CSV\n\n"
            f"Bot berjalan dalam mode Full Otomatis 24/7."
        )
        bot.send_message(help_text, reply_markup=bot.get_main_keyboard())
    elif clean == "status":
        handle_status_command(bot)
    elif clean == "positions":
        handle_positions_command(bot)
    elif clean == "ai_positions":
        handle_ai_positions_command(bot)
    elif clean == "daily_profit":
        handle_daily_profit_command(bot)
    elif clean == "matrix":
        handle_matrix_command(bot)
    elif clean == "recap":
        handle_recap_command(bot)
    elif clean == "reset":
        request_full_risk_reset(bot)
    elif clean == "resume":
        handle_reset_risk_command(bot)
    elif clean == "scan":
        handle_scan_command(bot)
    elif clean == "check":
        handle_check_buy_command(bot)
    elif clean == "audit":
        handle_audit_command(bot)
    elif clean == "clear_error":
        from sal_trade.error_logger import clear_error_log
        clear_error_log()
        bot.send_message("🧹 *Berkas error.log berhasil dibersihkan dan di-reset ke status bersih!*", reply_markup=bot.get_main_keyboard())
    elif clean == "error":
        handle_error_log_command(bot)
    elif clean == "report":
        send_daily_report(bot, local_today(load_config()), title="LAPORAN HARI INI (SEMENTARA)")
    elif clean in ("stop", "close_all"):
        res = emergency_lockdown(manual=True)
        title = "🛑 *BOT DI-LOCKDOWN DARURAT!*" if clean == "stop" else "🚨 *HASIL TUTUP SEMUA POSISI BOT*"
        bot.send_message(
            f"{title}\n"
            f"• Posisi ditutup penuh: {res.get('closed_count', 0)}\n"
            f"• Kendala penutupan: {res.get('errors', [])}\n"
            f"Ketik `/resume` atau tekan [🟢 Buka Kunci] untuk mengaktifkan kembali.",
            reply_markup=bot.get_main_keyboard()
        )
    else:
        handle_status_command(bot)



def normalize_command(text):
    value = " ".join(text.casefold().strip().split())
    aliases = {
        "📊 status akun": "status", "🔍 scan pasar": "scan",
        "📋 posisi aktif": "positions", "🎯 matriks multi-tf": "matrix",
        "💰 rekap hari ini": "recap", "📈 audit csv": "audit",
        "🔄 reset risk": "reset", "⚠️ log error": "error",
        "🟢 buka kunci": "resume", "🛑 kunci darurat": "stop",
        "status akun": "status", "scan pasar": "scan", "posisi aktif": "positions",
        "matriks multi-tf": "matrix", "rekap hari ini": "recap",
        "audit csv": "audit", "reset risk": "reset", "log error": "error",
        "buka kunci": "resume", "kunci darurat": "stop",
        "start": "help", "posisi": "positions", "position": "positions",
        "matriks": "matrix", "rekap": "recap", "pnl": "recap",
        "csv": "audit", "log": "error", "buka": "resume", "darurat": "stop",
        "bersih_error": "clear_error", "reset_error": "clear_error",
        "hapus error": "clear_error",
        "tutup semua": "close_all", "tutup semua posisi": "close_all",
        "close all": "close_all", "closeall": "close_all", "liquidate": "close_all",
        "🔎 cek kenapa ga entry": "check", "cek kenapa ga entry": "check",
        "cek_kenapa": "check", "kenapa_ga_entry": "check", "audit_entry": "check",
        "kenapa ga entry": "check", "kenapa tidak entry": "check", "diagnosa": "check",
        "diagnosa entry": "check", "audit entry": "check",
        "🔎 cek sinyal buy": "check", "cek sinyal buy": "check",
        "cek sinyal": "check", "cek buy": "check", "check buy": "check",
        "check": "check", "cek": "check", "can buy": "check", "siap buy": "check",
        "beli": "check", "pembelian": "check", "cek pasar": "check", "sinyal": "check",
        "🧹 bersihkan log": "clear_error", "bersihkan log": "clear_error",
        "bersih log": "clear_error", "bersihkan error": "clear_error",
        "📑 laporan hari ini": "report", "laporan hari ini": "report", "laporan": "report",
        "report": "report", "daily": "report",
        "🧠 cek posisi ai": "ai_positions", "cek posisi ai": "ai_positions",
        "cek_ai": "ai_positions", "cek ai": "ai_positions",
        "ai_posisi": "ai_positions", "ai posisi": "ai_positions",
        "ai_positions": "ai_positions", "ai": "ai_positions",
        "💵 daily profit": "daily_profit", "daily profit": "daily_profit",
        "daily_profit": "daily_profit", "profit harian": "daily_profit",
        "profit": "daily_profit", "log profit": "daily_profit",
    }
    if value.startswith("/"):
        value = value[1:].split("@", 1)[0]
    value = aliases.get(value, value)
    valid = {"help", "status", "scan", "positions", "ai_positions", "daily_profit", "matrix", "recap", "audit",
             "reset", "error", "clear_error", "resume", "stop", "close_all", "check", "report"}
    return value if value in valid else "unknown"


def run_engine_daemon():
    from sal_trade.runtime import single_instance
    lock_path = os.path.join(os.path.dirname(__file__), "engine.lock")
    with single_instance(lock_path):
        _run_engine_daemon()


if __name__ == "__main__":
    run_engine_daemon()
