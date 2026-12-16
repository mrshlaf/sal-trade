"""
probation.py - Loss-Streak Probation & Trade Reflection (TauricResearch/TradingAgents inspired).
Tracks consecutive losses per symbol and temporarily quarantines symbols caught in choppy market regimes.
"""

import json
import math
import os
import threading
import time
from typing import Dict, Any, Tuple, Optional

from sal_trade.runtime import atomic_json
from sal_trade.error_logger import log_warning

PROBATION_STATE_PATH = os.path.join(os.path.dirname(__file__), "probation_state.json")
_PROBATION_LOCK = threading.RLock()
_PROBATION_MEMORY: Dict[str, Dict[str, Any]] = {}
_LOADED = False


def load_probation_state() -> Dict[str, Dict[str, Any]]:
    """Loads symbol probation states from disk."""
    global _LOADED
    with _PROBATION_LOCK:
        if not _LOADED:
            if os.path.exists(PROBATION_STATE_PATH) and os.path.getsize(PROBATION_STATE_PATH) > 0:
                try:
                    with open(PROBATION_STATE_PATH, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, dict):
                            _PROBATION_MEMORY.update(data)
                except Exception as e:
                    log_warning("probation.load", f"Failed to load probation state: {e}")
            _LOADED = True
        return _PROBATION_MEMORY


def save_probation_state(state: Dict[str, Dict[str, Any]]):
    """Persists symbol probation states atomically to disk."""
    with _PROBATION_LOCK:
        try:
            atomic_json(PROBATION_STATE_PATH, state)
        except Exception as e:
            log_warning("probation.save", f"Failed to save probation state: {e}")


def check_symbol_probation(
    symbol: str,
    now: Optional[float] = None,
    config: Optional[dict] = None
) -> Tuple[bool, float, int]:
    """
    Checks if a symbol is currently under probation.
    Returns: (is_in_probation: bool, remaining_seconds: float, consecutive_losses: int)
    """
    from sal_trade.mt5_client import load_config
    cfg = config if config is not None else load_config()
    prob_cfg = cfg.get("symbol_probation", {})
    if not prob_cfg.get("enabled", False):
        return False, 0.0, 0

    now = time.time() if now is None else now
    with _PROBATION_LOCK:
        state = load_probation_state()
        rec = state.get(symbol)
        if not rec:
            return False, 0.0, 0

        last_loss = float(rec.get("last_loss_time", 0.0) or 0.0)
        prob_until = float(rec.get("probation_until", 0.0) or 0.0)
        if prob_until <= now and last_loss > 0 and (now - last_loss > 43200):
            rec["consecutive_losses"] = 0
            rec["probation_until"] = 0.0
            save_probation_state(state)
            return False, 0.0, 0

        streak = int(rec.get("consecutive_losses", 0) or 0)
        if prob_until <= 0:
            return False, 0.0, streak

        remaining = prob_until - now
        if remaining <= 0:
            # Probation expired; restore symbol to active scanning
            rec["probation_until"] = 0.0
            rec["consecutive_losses"] = 0
            save_probation_state(state)
            return False, 0.0, 0

        return True, round(remaining, 1), streak


def record_trade_result(
    symbol: str,
    profit_usc: float,
    reason: str = "",
    bot = None,
    now: Optional[float] = None,
    config: Optional[dict] = None
) -> Tuple[bool, Optional[str]]:
    """
    Records trade outcome for trade reflection and probation evaluation.
    If consecutive losses reach threshold, quarantines the symbol for configured duration.
    Returns: (entered_probation: bool, alert_message: Optional[str])
    """
    from sal_trade.mt5_client import load_config
    cfg = config or load_config()
    prob_cfg = cfg.get("symbol_probation", {})
    if not prob_cfg.get("enabled", False):
        return False, None

    if not math.isfinite(profit_usc):
        return False, None
    max_losses = int(prob_cfg.get("max_consecutive_losses", 2))
    duration_min = float(prob_cfg.get("probation_duration_minutes", 30))
    duration_sec = duration_min * 60.0
    now = time.time() if now is None else now

    with _PROBATION_LOCK:
        state = load_probation_state()
        rec = state.setdefault(symbol, {
            "consecutive_losses": 0,
            "probation_until": 0.0,
            "total_probations": 0,
            "last_loss_time": 0.0
        })

        if profit_usc < -0.05:
            # Trade closed in loss; decay stale streaks older than 12 hours outside probation
            last_loss = float(rec.get("last_loss_time", 0.0) or 0.0)
            if float(rec.get("probation_until", 0.0) or 0.0) <= now and last_loss > 0 and (now - last_loss > 43200):
                rec["consecutive_losses"] = 0
            rec["consecutive_losses"] = int(rec.get("consecutive_losses", 0)) + 1
            rec["last_loss_time"] = now
            streak = rec["consecutive_losses"]

            if streak >= max_losses:
                rec["probation_until"] = now + duration_sec
                rec["total_probations"] = int(rec.get("total_probations", 0)) + 1
                save_probation_state(state)

                msg = (
                    f"🛡️ *MEMORI PASCA-TRADE: KARANTINA SIMBOL AKTIF*\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• *Simbol*         : `{symbol}`\n"
                    f"• *Kerugian Beruntun*: `{streak}x Loss Berturut-turut`\n"
                    f"• *Durasi Karantina*: `{int(duration_min)} Menit`\n"
                    f"• *Alasan*: Pasar sedang mengalami *choppy / whipsaw regime*. "
                    f"Entri baru untuk `{symbol}` dijeda sementara guna melindungi modal. "
                    f"11 simbol lainnya tetap aktif beroperasi 24/7!\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                if bot and hasattr(bot, "send_message"):
                    try:
                        bot.send_message(msg)
                    except Exception as err:
                        log_warning("probation.alert", f"Telegram probation alert failed: {err}")
                return True, msg
            else:
                save_probation_state(state)
                return False, None

        elif profit_usc > 0.05:
            # Trade closed in profit: reset loss streak immediately
            rec["consecutive_losses"] = 0
            rec["probation_until"] = 0.0
            save_probation_state(state)
            return False, None

        # Breakeven trade (profit between -0.05 and +0.05): preserve current streak
        return False, None


def clear_symbol_probation(symbol: Optional[str] = None):
    """Lifts probation for a specific symbol or all symbols (used during manual risk reset)."""
    with _PROBATION_LOCK:
        state = load_probation_state()
        if symbol:
            if symbol in state:
                state[symbol]["consecutive_losses"] = 0
                state[symbol]["probation_until"] = 0.0
        else:
            for s, rec in state.items():
                rec["consecutive_losses"] = 0
                rec["probation_until"] = 0.0
        save_probation_state(state)


def get_active_probations_summary(now: Optional[float] = None) -> str:
    """Returns formatted summary of all currently quarantined symbols."""
    now = now or time.time()
    active = []
    with _PROBATION_LOCK:
        state = load_probation_state()
        for s, rec in state.items():
            prob_until = float(rec.get("probation_until", 0.0) or 0.0)
            if prob_until > now:
                rem_min = int((prob_until - now) / 60.0)
                active.append(f"`{s}` ({rem_min}m)")
    return ", ".join(active) if active else ""
