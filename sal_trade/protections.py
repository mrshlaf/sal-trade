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


def reset_cache() -> None:
    """Clears cached protection status (used by tests and explicit refreshes)."""
    _CACHE.update(ts=0.0, key=None, value=None)


def closed_position_results_with_status(
    magics: List[int],
    lookback_days: float,
    *,
    server_now: Optional[float] = None,
) -> Dict[str, Any]:
    """Reads closed bot positions while explicitly distinguishing empty vs failed/partial history."""
    observed_at = time.time()
    if mt5 is None:
        return {"status": "failed", "results": [], "error": "MT5 module unavailable", "observed_at": observed_at}
    try:
        now = datetime.now(timezone.utc)
        deals = mt5.history_deals_get(now - timedelta(days=lookback_days + 1), now + timedelta(days=1))
        if deals is None:
            return {"status": "failed", "results": [], "error": "MT5 history_deals_get returned None", "observed_at": observed_at}
        if not deals:
            return {"status": "empty_verified", "results": [], "error": None, "observed_at": observed_at}
        grouped: Dict[int, list] = {}
        for deal in deals:
            if deal.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL) and deal.position_id:
                grouped.setdefault(deal.position_id, []).append(deal)
        cutoff = (server_now if server_now is not None else now.timestamp()) - lookback_days * 86400.0
        results = []
        partial = False
        for pos_id, position_deals in grouped.items():
            exits = [d for d in position_deals if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY)]
            if not exits:
                continue
            entries = [d for d in position_deals if d.entry == mt5.DEAL_ENTRY_IN]
            if not entries:
                # Overnight/swing trade opened prior to lookback window: fetch full position deals.
                full = mt5.history_deals_get(position=pos_id)
                if full is None:
                    partial = True
                    continue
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
                partial = True
                continue
            results.append({"symbol": last.symbol, "close_time": close_time, "net": net})
        results.sort(key=lambda r: r["close_time"])
        if partial:
            return {
                "status": "partial",
                "results": results,
                "error": "Sebagian riwayat posisi lintas hari tidak lengkap",
                "observed_at": observed_at,
            }
        return {
            "status": "ok" if results else "empty_verified",
            "results": results,
            "error": None,
            "observed_at": observed_at,
        }
    except Exception as error:
        return {
            "status": "failed",
            "results": [],
            "error": f"{type(error).__name__}: {error}",
            "observed_at": observed_at,
        }


def closed_position_results(magics: List[int], lookback_days: float, *, server_now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Fully closed bot positions in the lookback window, oldest first.

    Backward-compatible list wrapper around closed_position_results_with_status().
    """
    return closed_position_results_with_status(magics, lookback_days, server_now=server_now)["results"]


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
    """Cached (60s) live protection status for the engine. Never raises.

    Distinguishes verified empty history from failed/partial/stale broker reads.
    When protections are enabled and history is unreliable, blocks new entries
    without touching existing open positions.
    """
    cfg = (config or {}).get("protections") or {}
    enabled = any(((cfg.get(k) or {}).get("enabled")) for k in ("stoploss_guard", "symbol_performance"))
    if not enabled:
        return {
            "global_pause": None,
            "global_until": None,
            "paused_symbols": {},
            "history_status": "disabled",
            "history_error": None,
            "data_reliable": True,
            "history_unavailable": False,
            "cached": False,
        }
    if mt5 is None:
        return {
            "global_pause": "Riwayat MT5 untuk proteksi tidak tersedia (failed); entry baru ditahan",
            "global_until": None,
            "paused_symbols": {},
            "history_status": "failed",
            "history_error": "MT5 module unavailable",
            "data_reliable": False,
            "history_unavailable": True,
            "cached": False,
        }
    sym_list = sorted(set(symbols or []))
    key = repr((sorted(magics), cfg, sym_list))
    now_wall = time.time()
    cache_age = now_wall - _CACHE["ts"]
    if _CACHE["key"] == key and cache_age < CACHE_SECONDS and _CACHE["value"] is not None:
        cached = dict(_CACHE["value"])
        cached["cached"] = True
        return cached
    perf_days = float((cfg.get("symbol_performance") or {}).get("lookback_days", 14))
    guard_cfg = cfg.get("stoploss_guard") or {}
    guard_days = (float(guard_cfg.get("window_minutes", 60)) + float(guard_cfg.get("pause_minutes", 30))) / 1440.0
    now_srv = _server_now(sym_list)
    fetch = closed_position_results_with_status(magics, max(perf_days, guard_days, 1.0), server_now=now_srv)
    status_name = fetch["status"]
    if status_name in ("ok", "empty_verified"):
        value = evaluate(fetch["results"], config, now_srv)
        value.update(
            history_status=status_name,
            history_error=None,
            data_reliable=True,
            history_unavailable=False,
            cached=False,
        )
        _CACHE.update(ts=now_wall, key=key, value=value)
        return dict(value)

    # Refresh failed or returned partial history. Do not treat stale cache as healthy.
    effective_status = "stale" if (_CACHE["key"] == key and _CACHE["value"] is not None) else status_name
    base_eval = evaluate(fetch["results"], config, now_srv) if status_name == "partial" else {
        "global_pause": None, "global_until": None, "paused_symbols": {},
    }
    if _CACHE["key"] == key and isinstance(_CACHE["value"], dict):
        # Preserve any active symbol pauses while refusing new entries globally.
        merged_symbols = dict(_CACHE["value"].get("paused_symbols") or {})
        merged_symbols.update(base_eval.get("paused_symbols") or {})
        base_eval["paused_symbols"] = merged_symbols
        if not base_eval.get("global_until"):
            base_eval["global_until"] = _CACHE["value"].get("global_until")
    reason = fetch.get("error") or effective_status
    base_eval.update(
        global_pause=base_eval.get("global_pause")
        or f"Riwayat MT5 untuk proteksi tidak dapat dipercaya ({effective_status}: {reason}); entry baru ditahan",
        history_status=effective_status,
        history_error=reason,
        data_reliable=False,
        history_unavailable=True,
        cached=False,
    )
    return base_eval
