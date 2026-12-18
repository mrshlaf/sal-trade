"""
mt5_client.py - Direct MT5 Interface for Exness Cent Account.
Provides high-performance, native bar feeding, quote streaming, and account telemetry.
"""

import os
import json
import math
from datetime import date, datetime, time as datetime_time, timezone, timedelta
from typing import Optional, Dict, Any, List
from zoneinfo import ZoneInfo
import pandas as pd
import MetaTrader5 as mt5
from sal_trade.runtime import MT5DataError, day_window

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

import time

_LAST_CONNECT_ATTEMPT = 0.0
_LAST_AUTH_ERROR_LOG = 0.0
_RESOLVED_CACHE: Dict[str, str] = {}
_CONFIG_CACHE: Dict[str, Any] = {"key": None, "value": None}
DEFAULT_IDR_RATE = 165.0
BOT_EXTRA_MAGIC = 959595


def _mtime(path: str):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def load_config() -> dict:
    """Loads config.json + costs.local.json + secrets.json.

    The engine calls this dozens of times per 2s cycle, so the merged result is
    cached and only re-read when one of the source files (or the token env var)
    changes. A deep copy is returned so callers can mutate freely.
    """
    import copy
    from sal_trade.credentials import load_config_file
    folder = os.path.dirname(CONFIG_PATH)
    key = (CONFIG_PATH, _mtime(CONFIG_PATH),
           _mtime(os.path.join(folder, "costs.local.json")),
           _mtime(os.path.join(folder, "secrets.json")),
           (os.environ.get("SAL_TRADE_TELEGRAM_TOKEN") or os.environ.get("FREQTRADE_MT5_TELEGRAM_TOKEN", "")),
           os.environ.get("OPENAI_API_KEY", ""))
    if _CONFIG_CACHE["key"] != key or _CONFIG_CACHE["value"] is None:
        _CONFIG_CACHE["value"] = load_config_file(CONFIG_PATH)
        _CONFIG_CACHE["key"] = key
    return copy.deepcopy(_CONFIG_CACHE["value"])


def bot_magics(config: Optional[dict] = None) -> List[int]:
    """Magic numbers whose positions the bot owns and manages."""
    cfg = config if config is not None else load_config()
    return [cfg.get("mt5", {}).get("magic", 777888), BOT_EXTRA_MAGIC]


def idr_rate(config: Optional[dict] = None) -> float:
    """USC -> IDR display rate from telegram.rate_usd_to_idr (display only)."""
    try:
        cfg = config if config is not None else load_config()
        value = float(cfg.get("telegram", {}).get("rate_usd_to_idr", DEFAULT_IDR_RATE))
        return value if math.isfinite(value) and value > 0 else DEFAULT_IDR_RATE
    except Exception:
        return DEFAULT_IDR_RATE


def position_has_exit_deals(position_id: int) -> bool:
    """True when an open position already had a partial close (an OUT deal).

    Used to restore partial-TP state after a restart. Never raises.
    """
    try:
        deals = mt5.history_deals_get(position=position_id)
        return bool(deals) and any(
            d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY) for d in deals)
    except Exception:
        return False


def get_recent_loss_closes(magics: Optional[List[int]] = None, lookback_sec: int = 86400) -> Dict[str, float]:
    """Returns {symbol: seconds since the most recent net-losing position close} for bot positions.

    Aggregates all deals per position_id so winning TP1 positions whose runner exits
    at a tiny negative BEP scratch do NOT falsely trigger loss cooldown.
    Age is measured against the symbol's latest tick time so broker server-time
    offsets cancel out. Never raises; returns {} when history is unavailable.
    """
    try:
        now = datetime.now(timezone.utc)
        # Wide window on both sides: deal timestamps are broker server time.
        deals = mt5.history_deals_get(now - timedelta(seconds=lookback_sec + 86400),
                                      now + timedelta(days=1))
        if not deals:
            return {}
        close_entries = (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)
        pos_exits: Dict[int, list] = {}
        orphan_losses: Dict[str, int] = {}
        for deal in deals:
            if deal.entry not in close_entries:
                continue
            position_id = getattr(deal, "position_id", 0)
            if position_id:
                pos_exits.setdefault(position_id, []).append(deal)
            elif deal_net(deal) < -0.05 and (not magics or deal.magic in magics):
                orphan_losses[deal.symbol] = max(orphan_losses.get(deal.symbol, 0), int(deal.time))

        latest: Dict[str, int] = dict(orphan_losses)
        for position_id, exits in pos_exits.items():
            raw_hist = mt5.history_deals_get(position=position_id) or ()
            history = [d for d in raw_hist if getattr(d, "position_id", position_id) == position_id]
            if history:
                entries = [d for d in history if d.entry == mt5.DEAL_ENTRY_IN]
                owned = (not magics or any(d.magic in magics for d in entries)
                         or any(d.magic in magics for d in exits))
                if not owned:
                    continue
                all_exits = [d for d in history if d.entry in close_entries]
                if entries and sum(getattr(d, "volume", 0) for d in all_exits) + 1e-8 < sum(getattr(d, "volume", 0) for d in entries):
                    continue  # Position still partially open (e.g. only TP1 closed)
                total_net = sum(deal_net(d) for d in history)
                last_exit = max(all_exits or exits, key=lambda d: getattr(d, "time_msc", d.time * 1000))
            else:
                owned = not magics or any(d.magic in magics for d in exits)
                if not owned:
                    continue
                total_net = sum(deal_net(d) for d in exits)
                last_exit = max(exits, key=lambda d: getattr(d, "time_msc", d.time * 1000))
            if total_net < -0.05:
                latest[last_exit.symbol] = max(latest.get(last_exit.symbol, 0), int(last_exit.time))

        result = {}
        for symbol, closed_at in latest.items():
            tick = mt5.symbol_info_tick(symbol)
            server_now = int(tick.time) if tick and tick.time else int(time.time())
            age = max(0.0, float(server_now - closed_at))
            if age <= lookback_sec:
                result[symbol] = age
        return result
    except Exception:
        return {}


def ensure_mt5_connected() -> bool:
    """Ensures MT5 terminal is initialized and attached with reconnect rate-limiting."""
    global _LAST_CONNECT_ATTEMPT, _LAST_AUTH_ERROR_LOG
    terminal_info = mt5.terminal_info()
    if terminal_info is not None and terminal_info.connected:
        return True
    
    now = time.time()
    if now - _LAST_CONNECT_ATTEMPT < 2.0:
        return False
    _LAST_CONNECT_ATTEMPT = now

    config = load_config()
    mt5_cfg = config.get("mt5", {})
    login = mt5_cfg.get("expected_login")
    server = mt5_cfg.get("expected_server")
    path = mt5_cfg.get("path") or os.environ.get("SAL_TRADE_PATH") or os.environ.get("FREQTRADE_MT5_PATH")

    secret_path = os.path.join(os.path.dirname(CONFIG_PATH), "secrets.json")
    password = (os.environ.get("SAL_TRADE_PASSWORD") or os.environ.get("FREQTRADE_MT5_PASSWORD") or "").strip()
    if os.path.exists(secret_path):
        try:
            with open(secret_path, encoding="utf-8") as f:
                sec = json.load(f)
                if not password:
                    password = str(sec.get("mt5_password") or "").strip()
                if not path:
                    path = str(sec.get("mt5_path") or "").strip()
        except Exception:
            pass

    init_kwargs = {}
    if path:
        init_kwargs["path"] = path
    if login and password and server:
        try:
            init_kwargs["login"] = int(login)
            init_kwargs["password"] = password
            init_kwargs["server"] = str(server)
        except (ValueError, TypeError):
            pass

    initialized = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
    if not initialized:
        err = mt5.last_error()
        if now - _LAST_AUTH_ERROR_LOG > 15.0:
            _LAST_AUTH_ERROR_LOG = now
            print(f"❌ MT5 initialization failed: {err}")
            if err and err[0] == -6:
                print("💡 [PANDUAN SOLUSI MT5]:")
                print("   1. Pastikan aplikasi MetaTrader 5 di VPS SUDAH DIBUKA (jangan ditutup).")
                print(f"   2. Pastikan MT5 login ke akun: {login} (Server: {server}).")
                print("   3. Centang 'Save password' agar kredensial tersimpan permanen di MT5 terminal.")
                print("   4. Pastikan tombol 'Algo Trading' di MT5 berwarna HIJAU.")
                print("   (Opsional: Anda juga dapat menambahkan \"mt5_password\": \"...\" di sal_trade/secrets.json)")
        return False

    terminal_info = mt5.terminal_info()
    if terminal_info and not terminal_info.connected:
        if login and password and server:
            try:
                mt5.login(int(login), password=password, server=str(server))
                terminal_info = mt5.terminal_info()
            except Exception:
                pass

    return bool(terminal_info and terminal_info.connected)


def resolve_symbol(symbol: str) -> Optional[str]:
    """Resolves standard symbol to Exness Cent broker symbol with memory caching."""
    if symbol in _RESOLVED_CACHE:
        return _RESOLVED_CACHE[symbol]
    ensure_mt5_connected()
    candidates = [symbol, f"{symbol}c", f"{symbol}m", f"{symbol}.c", symbol.replace("c", "")]
    for cand in candidates:
        info = mt5.symbol_info(cand)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(cand, True)
            _RESOLVED_CACHE[symbol] = cand
            return cand
    return None


def get_current_quote(symbol: str) -> Optional[Dict[str, Any]]:
    """Retrieves live Bid/Ask quote and spread for a symbol."""
    ensure_mt5_connected()
    resolved = resolve_symbol(symbol)
    if not resolved:
        return None
    
    info = mt5.symbol_info(resolved)
    tick = mt5.symbol_info_tick(resolved)
    if not tick or not info:
        return None

    spread_points = info.spread
    point = info.point
    digits = info.digits
    spread_price = tick.ask - tick.bid

    return {
        "symbol": resolved,
        "bid": round(tick.bid, digits),
        "ask": round(tick.ask, digits),
        "last": round(tick.last or tick.bid, digits),
        "spread_points": spread_points,
        "spread_price": spread_price,
        "point": point,
        "digits": digits,
        "time": datetime.fromtimestamp(tick.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    }

def is_market_open(symbol: str, max_tick_age_sec: int = 180) -> bool:
    """
    Checks if the broker market for this symbol is currently actively open for full trading.
    Rejects DISABLED and CLOSEONLY trade modes and tolerates non-UTC broker server clocks
    via 24/7 crypto tick reference offset when needed.
    """
    ensure_mt5_connected()
    resolved = resolve_symbol(symbol)
    if not resolved:
        return False
    info = mt5.symbol_info(resolved)
    if not info:
        return False
    close_only = getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", 3)
    if info.trade_mode in (mt5.SYMBOL_TRADE_MODE_DISABLED, close_only):
        return False
    if not info.visible:
        mt5.symbol_select(resolved, True)
    tick = mt5.symbol_info_tick(resolved)
    if not tick or tick.time == 0:
        return False
    now_ts = datetime.now(timezone.utc).timestamp()
    if abs(now_ts - tick.time) <= max_tick_age_sec:
        return True
    # Support non-UTC broker servers (e.g. UTC+2/+3): derive server offset from a 24/7 crypto tick.
    if "BTC" not in resolved.upper():
        for ref_sym in ("BTCUSDc", "BTCUSD"):
            try:
                ref_tick = mt5.symbol_info_tick(ref_sym)
                if ref_tick and ref_tick.time:
                    offset = round((float(ref_tick.time) - now_ts) / 1800.0) * 1800.0
                    if offset != 0.0 and abs((now_ts + offset) - float(tick.time)) <= max_tick_age_sec:
                        return True
                    break
            except Exception:
                continue
    return False


def get_ohlcv(symbol: str, timeframe: str = "5m", count: int = 100, *, closed_only: bool = False) -> Optional[pd.DataFrame]:
    """
    Fetches OHLCV candle rates directly from MT5 as a Freqtrade-standard Pandas DataFrame.
    DataFrame columns: ['date', 'open', 'high', 'low', 'close', 'volume'].
    """
    ensure_mt5_connected()
    resolved = resolve_symbol(symbol)
    if not resolved:
        return None

    tf_map = {
        "1m": mt5.TIMEFRAME_M1,
        "5m": mt5.TIMEFRAME_M5,
        "15m": mt5.TIMEFRAME_M15,
        "30m": mt5.TIMEFRAME_M30,
        "1h": mt5.TIMEFRAME_H1,
        "4h": mt5.TIMEFRAME_H4,
        "1d": mt5.TIMEFRAME_D1,
    }
    mt5_tf = tf_map.get(timeframe.lower(), mt5.TIMEFRAME_M5)

    start_pos = 1 if closed_only else 0
    rates = mt5.copy_rates_from_pos(resolved, mt5_tf, start_pos, count)
    if rates is None or len(rates) == 0:
        err = mt5.last_error()
        if err and err[0] == -10005:
            time.sleep(0.15)
            rates = mt5.copy_rates_from_pos(resolved, mt5_tf, start_pos, count)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    df = df[["date", "open", "high", "low", "close", "volume"]]
    df = df.sort_values(by="date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return df


def get_closed_bars_range(symbol: str, start: datetime, end: datetime) -> Optional[pd.DataFrame]:
    """Closed 1m bid candles with open time in [start, end) as a UTC-dated frame.

    Used by shadow-outcome tracking. Returns None when MT5 has no data yet.
    """
    if not ensure_mt5_connected():
        return None
    resolved = resolve_symbol(symbol)
    if not resolved:
        return None
    rates = mt5.copy_rates_range(resolved, mt5.TIMEFRAME_M1, start, end)
    if rates is None or len(rates) == 0:
        return None
    frame = pd.DataFrame(rates)
    frame["date"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    end_ts = pd.Timestamp(end)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    frame = frame[frame["date"] < end_ts]
    return frame[["date", "open", "high", "low", "close"]].reset_index(drop=True) if len(frame) else None


def get_multi_timeframe_ohlcv(
    symbol: str,
    timeframes: Optional[List[str]] = None,
    *,
    closed_only: bool = False
) -> Dict[str, Optional[pd.DataFrame]]:
    """
    Fetches OHLCV candle rates across multiple timeframes for Multi-TF Matrix analysis.
    Default timeframes: ['5m', '15m', '30m', '1h', '4h'].
    """
    if timeframes is None:
        timeframes = ["5m", "15m", "30m", "1h", "4h"]
    from sal_trade import retest
    cfg = load_config()
    qt_cfg = cfg.get("quant_trend") or {}
    try:
        ema_slow = max(0, int(qt_cfg.get("ema_slow", 50)))
    except (TypeError, ValueError):
        ema_slow = 50
    result: Dict[str, Optional[pd.DataFrame]] = {}
    for tf in timeframes:
        base_count = 220 if tf in ["1h", "4h", "1d"] else 120
        if retest.enabled(cfg) and tf in retest.timeframes(cfg):
            base_count = retest.HISTORY
        count = max(base_count, ema_slow + 40)
        result[tf] = get_ohlcv(symbol, timeframe=tf, count=count, closed_only=closed_only)
    return result


def get_account_summary() -> Dict[str, Any]:
    """Retrieves account balance, equity, and margin telemetry."""
    ensure_mt5_connected()
    acc = mt5.account_info()
    if not acc:
        return {
            "connected": False,
            "error": "Cannot retrieve account info from MT5"
        }

    return {
        "connected": True,
        "login": acc.login,
        "server": acc.server,
        "currency": acc.currency,
        "balance": acc.balance,
        "equity": acc.equity,
        "margin": acc.margin,
        "free_margin": acc.margin_free,
        "margin_level": acc.margin_level,
        "trade_allowed": acc.trade_allowed,
        "algo_trading": acc.trade_expert
    }


def get_open_positions(magics: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """Returns currently open positions, optionally filtered by magic numbers."""
    if not ensure_mt5_connected():
        raise MT5DataError("MT5 disconnected while reading positions")
    config = load_config()
    expected = config.get("mt5", {})
    if expected.get("expected_login") is not None or expected.get("expected_server"):
        account = mt5.account_info()
        if not account:
            raise MT5DataError("MT5 account identity unavailable")
        for field in ("login", "server"):
            target = expected.get("expected_" + field)
            if target is not None and str(getattr(account, field, "")) != str(target):
                raise MT5DataError("MT5 account identity does not match configuration")
    raw_positions = mt5.positions_get()
    if raw_positions is None:
        err = mt5.last_error()
        if err and err[0] == -10005:
            time.sleep(0.15)
            raw_positions = mt5.positions_get()
    if raw_positions is None:
        raise MT5DataError("MT5 positions query failed")

    positions = []
    for pos in raw_positions:
        if magics and pos.magic not in magics:
            continue

        direction = "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL"
        positions.append({
            "ticket": pos.ticket,
            "position_id": getattr(pos, "identifier", pos.ticket),
            "symbol": pos.symbol,
            "direction": direction,
            "volume": pos.volume,
            "price_open": pos.price_open,
            "price_current": pos.price_current,
            "sl": pos.sl,
            "tp": pos.tp,
            "profit": round(pos.profit, 2),
            "swap": pos.swap,
            "magic": pos.magic,
            "comment": pos.comment,
            "open_time_ts": pos.time,
            "time_open": datetime.fromtimestamp(pos.time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        })
    return positions



def get_today_deals_profit(magics: Optional[List[int]] = None) -> float:
    deals = _today_trading_deals(magics)
    return round(sum(deal_net(d) for d in deals), 2)


def get_day_start_position_ids(magics=None, positions=None):
    """Find carried exposure, including positions already closed during this day.

    A flat current portfolio alone cannot establish a zero midnight baseline.
    MT5 does not expose historical accrued position swap, so callers must not
    invent an equity baseline for the returned carried positions.
    """
    start, _, _ = day_window(load_config())
    cutoff = start.timestamp()
    positions = get_open_positions(magics) if positions is None else positions
    carried = set()
    for position in positions:
        try:
            opened = float(position.get("open_time_ts"))
        except (TypeError, ValueError, OverflowError) as error:
            raise MT5DataError("Position open time unavailable for daily baseline") from error
        if not math.isfinite(opened):
            raise MT5DataError("Position open time unavailable for daily baseline")
        if opened < cutoff:
            carried.add(position.get("position_id", position["ticket"]))
    ids = {getattr(d, "position_id", 0) for d in _today_trading_deals(magics)}
    for position_id in ids:
        if not position_id:
            raise MT5DataError("Deal position identity unavailable for daily baseline")
        history = mt5.history_deals_get(position=position_id)
        if not history:
            raise MT5DataError("Position history unavailable for daily baseline")
        history = sorted(history, key=lambda deal: getattr(deal, "time_msc", deal.time * 1000))
        if history[0].entry != mt5.DEAL_ENTRY_IN:
            raise MT5DataError("Incomplete opening history for daily baseline")
        volume_at_start = 0.0
        for deal in history:
            if getattr(deal, "time", cutoff) >= cutoff:
                continue
            if deal.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
                try:
                    signed_volume = float(deal.volume) * (1 if deal.type == mt5.DEAL_TYPE_BUY else -1)
                except (TypeError, ValueError, OverflowError) as error:
                    raise MT5DataError("Invalid historical volume for daily baseline") from error
                if not math.isfinite(signed_volume):
                    raise MT5DataError("Invalid historical volume for daily baseline")
                volume_at_start += signed_volume
        if abs(volume_at_start) > 1e-8:
            carried.add(position_id)
    return sorted(carried)


def get_day_start_position_volumes(magics=None, positions=None):
    """Reconcile imported statement volumes against complete position histories."""
    cutoff = day_window(load_config())[0].timestamp()
    carried = get_day_start_position_ids(magics, positions)
    result = {}
    for identity in carried:
        history = mt5.history_deals_get(position=identity)
        if not history:
            raise MT5DataError("Full carried-position history unavailable for baseline volume")
        history = sorted(history, key=lambda deal: getattr(deal, "time_msc", deal.time * 1000))
        if history[0].entry != mt5.DEAL_ENTRY_IN:
            raise MT5DataError("Incomplete carried-position opening history")
        signed = []
        for deal in history:
            if deal.type not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
                continue
            try:
                stamp, volume = float(deal.time), float(deal.volume)
            except (TypeError, ValueError, OverflowError) as error:
                raise MT5DataError("Invalid carried-position history for baseline volume") from error
            if not math.isfinite(stamp) or not math.isfinite(volume) or volume <= 0:
                raise MT5DataError("Invalid carried-position history for baseline volume")
            if stamp < cutoff:
                signed.append(volume if deal.type == mt5.DEAL_TYPE_BUY else -volume)
        try:
            volume = abs(math.fsum(signed))
        except (OverflowError, ValueError) as error:
            raise MT5DataError("Invalid carried-position volume aggregate") from error
        if not math.isfinite(volume) or volume <= 1e-8:
            raise MT5DataError("Carried-position history does not establish midnight volume")
        result[identity] = volume
    return result


def deal_net(deal):
    return sum(float(getattr(deal, key, 0.0)) for key in ("profit", "swap", "commission", "fee"))


def _today_trading_deals(magics=None):
    config = load_config()
    start, end, _ = day_window(config)
    # +60s forward buffer prevents dropping freshly closed deals if broker clock leads local UTC.
    # Keep the buffer inside today's half-open window.
    local_start = start.astimezone(ZoneInfo(config.get("daily_timezone", "Asia/Jakarta")))
    boundary = (local_start + timedelta(days=1)).astimezone(timezone.utc)
    return _trading_deals(start, min(end + timedelta(seconds=60), boundary), magics,
                          exclude_at=boundary.timestamp())


def _trading_deals(start, end, magics=None, *, exclude_at):
    if not ensure_mt5_connected():
        raise MT5DataError("MT5 disconnected while reading deals")
    deals = mt5.history_deals_get(start, end)
    if deals is None:
        raise MT5DataError("MT5 history query failed")
    result = []
    ownership = {}
    for deal in deals:
        # The terminal can include the upper query endpoint.
        if getattr(deal, "time", 0) >= exclude_at:
            continue
        if getattr(deal, "type", mt5.DEAL_TYPE_BUY) not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
            continue
        owned = not magics or deal.magic in magics
        position_id = getattr(deal, "position_id", 0)
        if not owned and position_id:
            if position_id not in ownership:
                history = mt5.history_deals_get(position=position_id)
                if history is None:
                    raise MT5DataError("Cannot establish ownership of a deal")
                ownership[position_id] = any(
                    d.magic in magics and d.entry in (mt5.DEAL_ENTRY_IN, mt5.DEAL_ENTRY_INOUT)
                    for d in history)
            owned = ownership[position_id]
        if owned:
            result.append(deal)
    return result



def get_day_deals_summary(day: date, magics: Optional[List[int]] = None) -> Dict[str, Any]:
    """Summarize the broker's trading deals on a local calendar day."""
    zone = ZoneInfo(load_config().get("daily_timezone", "Asia/Jakarta"))
    if day == datetime.now(zone).date():
        return get_today_deals_summary(magics)
    start = datetime.combine(day, datetime_time.min, zone).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), datetime_time.min, zone).astimezone(timezone.utc)
    deals = _trading_deals(start, end, magics, exclude_at=end.timestamp())
    return _summarize_deals(deals, zone.key)


def get_today_deals_summary(magics: Optional[List[int]] = None) -> Dict[str, Any]:
    deals = _today_trading_deals(magics)
    return _summarize_deals(deals, load_config().get("daily_timezone", "Asia/Jakarta"))


def _deal_order(deal):
    return (getattr(deal, "time_msc", 0) or getattr(deal, "time", 0) * 1000, deal.ticket)


def _summarize_deals(deals, zone_name):
    close_entries = (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)
    reversal = getattr(mt5, "DEAL_ENTRY_INOUT", 2)
    positions = {}
    for deal in deals:
        pos_key = getattr(deal, "position_id", 0) or deal.ticket
        positions.setdefault(pos_key, set()).add((deal.ticket, deal.entry))
    closed_nets = []
    opened_positions = 0
    partial_closes = 0
    unclassified_positions = 0
    for ticket, period_deals in positions.items():
        history = mt5.history_deals_get(position=ticket)
        if history is None:
            raise MT5DataError(f"MT5 history unavailable for position {ticket}")
        if not history:
            raise MT5DataError(f"MT5 history empty for position {ticket}")
        trades = [d for d in sorted(history, key=_deal_order)
                  if d.entry in (mt5.DEAL_ENTRY_IN, *close_entries, reversal)
                  and getattr(d, "type", mt5.DEAL_TYPE_BUY) in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL)]
        entries = [d for d in trades if d.entry == mt5.DEAL_ENTRY_IN]
        in_period = [d for d in trades if (d.ticket, d.entry) in period_deals]
        if in_period:
            through = _deal_order(in_period[-1])
            trades = [d for d in trades if _deal_order(d) <= through]
        known = {(d.ticket, d.entry) for d in trades}
        if not entries or any(d.entry == reversal for d in trades) or not period_deals <= known:
            unclassified_positions += 1
            continue
        if (entries[0].ticket, mt5.DEAL_ENTRY_IN) in period_deals:
            opened_positions += 1
        remaining = 0.0
        for deal in trades:
            volume = float(getattr(deal, "volume", 0))
            if not math.isfinite(volume) or volume <= 0:
                raise MT5DataError(f"Invalid deal volume for position {ticket}")
            if deal.entry == mt5.DEAL_ENTRY_IN:
                remaining += volume
                continue
            remaining -= volume
            if remaining < -1e-8:
                raise MT5DataError(f"Unbalanced close volume for position {ticket}")
            if (deal.ticket, deal.entry) not in period_deals:
                continue
            if remaining > 1e-8:
                partial_closes += 1
            else:
                net = round(math.fsum(deal_net(d) for d in history
                                      if _deal_order(d) <= _deal_order(deal)), 2)
                closed_nets.append(0.0 if net == 0 else net)
    gross_profit = sum(p for p in closed_nets if p > 0)
    gross_loss = -sum(p for p in closed_nets if p < 0)
    total = len(closed_nets)
    wins = sum(p > 0 for p in closed_nets)
    return {
        "opened_positions": opened_positions,
        "partial_close_deals": partial_closes,
        "unclassified_positions": unclassified_positions,
        "total_trades": total, "wins": wins,
        "losses": sum(p < 0 for p in closed_nets),
        "breakeven": sum(p == 0 for p in closed_nets),
        "win_rate_pct": round(100 * wins / total, 1) if total else 0.0,
        "realized_pnl": round(math.fsum(deal_net(d) for d in deals), 2),
        "closed_trade_pnl": round(sum(closed_nets), 2),
        "gross_profit": round(gross_profit, 2), "gross_loss": round(gross_loss, 2),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss else None,
        "period_timezone": zone_name,
    }


def symbol_entered_since(symbol: str, since_ts: float, magics: Optional[List[int]] = None) -> bool:
    """Returns True if `symbol` already had an entry deal (DEAL_ENTRY_IN) at or after `since_ts`."""
    if not math.isfinite(since_ts) or since_ts <= 0:
        return False
    if not ensure_mt5_connected():
        return False
    resolved = resolve_symbol(symbol)
    start_dt = datetime.fromtimestamp(float(since_ts), tz=timezone.utc)
    end_dt = datetime.now(timezone.utc) + timedelta(minutes=5)
    try:
        deals = mt5.history_deals_get(start_dt, end_dt)
    except Exception:
        return False
    if not isinstance(deals, (list, tuple)) or not deals:
        return False
    entry_in = getattr(mt5, "DEAL_ENTRY_IN", 0)
    inout = getattr(mt5, "DEAL_ENTRY_INOUT", 2)
    magic_set = set(magics) if magics else None
    for deal in deals:
        if getattr(deal, "symbol", None) != resolved:
            continue
        if getattr(deal, "entry", None) not in (entry_in, inout):
            continue
        if magic_set is not None and getattr(deal, "magic", None) not in magic_set:
            continue
        try:
            deal_time = float(getattr(deal, "time", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if deal_time >= since_ts - 1.0:
            return True
    return False
