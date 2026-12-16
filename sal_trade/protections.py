"""protections.py - Statistic-based entry protections (inspired by freqtrade Protections).

Both protections are stateless: they are recomputed from closed-position history
in MT5, so they survive restarts and recover automatically. Both are disabled
unless enabled in config["protections"].

- symbol_performance (like freqtrade LowProfitPairs): if a symbol's last
  `lookback_trades` closed positions (at least `min_trades`) average below
  `min_expectancy_usc`, new entries on that symbol pause until `pause_hours`
  after its most recent close. After the pause one new trade is allowed; if the
  rolling average is still poor the pause starts again after that close.
- stoploss_guard (like freqtrade StoplossGuard): if `max_losses` losing closes
  happen across all symbols within `window_minutes`, all new entries pause until
  `pause_minutes` after the latest of those losses.

Existing positions are never touched; only new entries are blocked.
"""

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

try:
    import MetaTrader5 as mt5
except ImportError:  # offline tooling / tests on non-Windows
    mt5 = None

from sal_trade.mt5_client import deal_net

_CACHE: Dict[str, Any] = {"ts": 0.0, "key": None, "value": None}
CACHE_SECONDS = 60


def _server_now(symbols: List[str]) -> float:
    """Broker clock from the freshest tick; deal times use the same clock."""
    newest = 0
    for symbol in symbols:
        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick and tick.time:
                newest = max(newest, int(tick.time))
        except Exception:
            continue
    return float(newest) if newest else time.time()


def closed_position_results(magics: List[int], lookback_days: float, *, server_now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Fully closed bot positions in the lookback window, oldest first.

    Each item: symbol, close_time (broker epoch seconds), net (USC incl. costs).
    Fetches full position history for positions whose exit is in-window but entry
    predated the window, preventing silent dropping of overnight/swing trades.
    Never raises; returns [] when history is unavailable.
    """
    if mt5 is None:
        return []
    try:
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(days=lookback_days + 1), now + timedelta(days=1))
        if not deals:
            return []
        grouped: Dict[int, list] = {}
        for deal in deals:
            if deal.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL) and deal.position_id:
                grouped.setdefault(deal.position_id, []).append(deal)
        cutoff = (server_now if server_now is not None else now.timestamp()) - lookback_days * 86400.0
        results = []
        for pos_id, position_deals in grouped.items():
            exits = [d for d in position_deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
            if not exits:
                continue
            entries = [d for d in position_deals if d.entry == mt5.DEAL_ENTRY_IN]
            if not entries:
                # Overnight/swing trade opened prior to lookback window: fetch full position deals.
                full = mt5.history_deals_get(position=pos_id) or ()
                if full:
                    position_deals = list(full)
                    entries = [d for d in position_deals if d.entry == mt5.DEAL_ENTRY_IN]
                    exits = [d for d in position_deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
            if not entries or not exits or entries[0].magic not in magics:
                continue
            if sum(d.volume for d in exits) + 1e-9 < sum(d.volume for d in entries):
                continue  # still (partially) open
            last = max(exits, key=lambda d: float(getattr(d, "time_msc", None) or float(d.time) * 1000.0))
            close_time = float(last.time)
            if close_time < cutoff:
                continue
            net = sum(deal_net(d) for d in position_deals)
            if not math.isfinite(net):
                continue
            results.append({"symbol": last.symbol, "close_time": close_time, "net": net})
        return sorted(results, key=lambda r: r["close_time"])
    except Exception:
        return []


def _parse_since(raw: Any) -> Optional[float]:
    if not raw or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return float(raw)
    if isinstance(raw, str):
        try:
            ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            return ts.timestamp()
        except ValueError:
            return None
    return None


def evaluate(results: List[Dict[str, Any]], config: dict, now: float) -> Dict[str, Any]:
    """Pure function: protection decisions from closed results at broker time `now`."""
    cfg = (config or {}).get("protections") or {}
    status: Dict[str, Any] = {"global_pause": None, "global_until": None, "paused_symbols": {}}

    guard = cfg.get("stoploss_guard") or {}
    if guard.get("enabled"):
        since_ts = _parse_since(guard.get("since"))
        window = float(guard.get("window_minutes", 60)) * 60
        pause = float(guard.get("pause_minutes", 30)) * 60
        max_losses = int(guard.get("max_losses", 4))
        loss_deadband = float(guard.get("loss_deadband_usc", -0.05))
        if max_losses > 0 and window > 0 and pause > 0:
            losses = [
                r["close_time"] for r in results
                if math.isfinite(r["net"]) and r["net"] < loss_deadband
                and (since_ts is None or r["close_time"] >= since_ts)
            ]
            # Find the latest burst: max_losses losing closes within `window`.
            for i in range(len(losses) - max_losses, -1, -1):
                burst = losses[i:i + max_losses]
                if len(burst) == max_losses and burst[-1] - burst[0] <= window:
                    until = burst[-1] + pause
                    if now < until:
                        status["global_pause"] = (f"{max_losses} SL dalam {int(window // 60)} menit; "
                                                  f"entry dijeda sampai +{int((until - now) // 60) + 1} menit")
                        status["global_until"] = until
                    break

    perf = cfg.get("symbol_performance") or {}
    if perf.get("enabled"):
        since_ts = _parse_since(perf.get("since"))
        lookback = int(perf.get("lookback_trades", 40))
        min_trades = int(perf.get("min_trades", 20))
        floor = float(perf.get("min_expectancy_usc", 0.0))
        pause = float(perf.get("pause_hours", 24)) * 3600
        if lookback > 0 and min_trades > 0 and pause > 0:
            by_symbol: Dict[str, list] = {}
            for r in results:
                if math.isfinite(r["net"]) and (since_ts is None or r["close_time"] >= since_ts):
                    by_symbol.setdefault(r["symbol"], []).append(r)
            for symbol, items in by_symbol.items():
                recent = items[-lookback:]
                if len(recent) < min_trades:
                    continue
                mean = sum(r["net"] for r in recent) / len(recent)
                until = recent[-1]["close_time"] + pause
                if mean < floor and now < until:
                    status["paused_symbols"][symbol] = (
                        f"rata-rata {mean:+.2f} USC/trade dari {len(recent)} trade terakhir; "
                        f"jeda ~{int((until - now) // 3600) + 1} jam")
    return status


def protection_status(config: dict, magics: List[int], symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Cached (60s) live protection status for the engine. Never raises."""
    cfg = (config or {}).get("protections") or {}
    enabled = any(((cfg.get(k) or {}).get("enabled")) for k in ("stoploss_guard", "symbol_performance"))
    if not enabled or mt5 is None:
        return {"global_pause": None, "global_until": None, "paused_symbols": {}}
    sym_list = sorted(set(symbols or []))
    key = repr((sorted(magics), cfg, sym_list))
    if _CACHE["key"] == key and time.time() - _CACHE["ts"] < CACHE_SECONDS and _CACHE["value"] is not None:
        return _CACHE["value"]
    perf_days = float((cfg.get("symbol_performance") or {}).get("lookback_days", 14))
    guard_cfg = cfg.get("stoploss_guard") or {}
    guard_days = (float(guard_cfg.get("window_minutes", 60)) + float(guard_cfg.get("pause_minutes", 30))) / 1440.0
    now_srv = _server_now(sym_list)
    results = closed_position_results(magics, max(perf_days, guard_days, 1.0), server_now=now_srv)
    value = evaluate(results, config, now_srv)
    _CACHE.update(ts=time.time(), key=key, value=value)
    return value
