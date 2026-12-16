"""
error_logger.py - Production-Grade Centralized Error & Exception Logger.
Ensures zero-loss diagnostics across MT5 Bridge, Broker, Strategy, and Telegram layers.
Writes formatted tracebacks to persistent error.log and safely handles Windows cp1252 consoles.
"""

import os
import re
import sys
import time
import threading
import traceback
from datetime import datetime, timezone
from typing import Optional, List, Union, Dict, Any

# Root project directory for log storage (C:\Agent\freqtrade\error.log)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ERROR_LOG_PATH = os.path.join(PROJECT_ROOT, "error.log")
_LOG_LOCK = threading.Lock()
MAX_LOG_BYTES = 3 * 1024 * 1024  # 3 MB threshold
KEEP_LOG_LINES = 1000            # Keep latest 1,000 lines on rotation
_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{20,}")


def _redact_secrets(text: str) -> str:
    return _TOKEN_RE.sub("bot<REDACTED>", text) if text else text


def _rotate_log_unlocked() -> None:
    """Internal helper to atomically trim oversized log files while under _LOG_LOCK."""
    if os.path.exists(ERROR_LOG_PATH):
        try:
            if os.path.getsize(ERROR_LOG_PATH) > MAX_LOG_BYTES:
                with open(ERROR_LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                tmp_path = ERROR_LOG_PATH + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.writelines(lines[-KEEP_LOG_LINES:])
                os.replace(tmp_path, ERROR_LOG_PATH)
        except Exception:
            pass


def get_error_log_path() -> str:
    """Returns absolute path to error.log."""
    return ERROR_LOG_PATH


def format_log_entry(level: str, context: str, message: str, tb_str: str = "") -> str:
    """Formats standardized timestamped log entry with credential redaction."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    clean_msg = _redact_secrets(message)
    clean_tb = _redact_secrets(tb_str)
    header = f"[{now_utc}] [{level.upper()}] [{context}] {clean_msg}"
    if clean_tb:
        return f"{header}\n{clean_tb.strip()}\n"
    return f"{header}\n"


def log_error(
    context: str,
    err: Union[Exception, str],
    extra: Optional[Dict[str, Any]] = None,
    exc_info: Optional[Any] = None
) -> str:
    """
    Logs an error event with full traceback to error.log and stdout.
    Thread-safe and resilient against console encoding errors.
    """
    tb_str = ""
    if isinstance(err, Exception):
        msg = f"{type(err).__name__}: {str(err)}"
        if exc_info:
            tb_str = "".join(traceback.format_exception(*exc_info))
        elif sys.exc_info()[1] is err:
            tb_str = traceback.format_exc()
        elif err.__traceback__ is not None:
            tb_str = "".join(traceback.format_exception(type(err), err, err.__traceback__))
        else:
            tb_str = f"Exception: {repr(err)}\n"
    else:
        msg = str(err)
        if exc_info:
            tb_str = "".join(traceback.format_exception(*exc_info))

    if extra:
        extra_str = " | ".join(f"{k}={v}" for k, v in extra.items())
        msg = f"{msg} ({extra_str})"

    entry = format_log_entry("ERROR", context, msg, tb_str)

    # 1. Thread-safe write to error.log
    with _LOG_LOCK:
        try:
            _rotate_log_unlocked()
            with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(entry)
        except Exception as write_err:
            try:
                print(f"[ERROR_LOGGER_FAILURE] Failed to write error.log: {write_err}")
            except Exception:
                pass

    # 2. Resilient console output (safe against Windows cp1252 UnicodeEncodeError)
    console_msg = f"❌ [ERROR] [{context}] {msg}"
    try:
        print(console_msg)
    except UnicodeEncodeError:
        print(f"[ERROR] [{context}] {msg.encode('ascii', errors='replace').decode('ascii')}")

    return entry


def log_warning(context: str, msg: str, extra: Optional[Dict[str, Any]] = None) -> str:
    """Logs a warning to error.log and stdout."""
    if extra:
        extra_str = " | ".join(f"{k}={v}" for k, v in extra.items())
        msg = f"{msg} ({extra_str})"

    entry = format_log_entry("WARNING", context, msg)
    with _LOG_LOCK:
        try:
            _rotate_log_unlocked()
            with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(entry)
        except Exception:
            pass

    try:
        print(f"⚠️ [WARNING] [{context}] {msg}")
    except UnicodeEncodeError:
        print(f"[WARNING] [{context}] {msg.encode('ascii', errors='replace').decode('ascii')}")

    return entry


def log_info(context: str, msg: str) -> None:
    """Logs an informational diagnostic message to stdout."""
    try:
        print(f"ℹ️ [{context}] {msg}")
    except UnicodeEncodeError:
        print(f"[INFO] [{context}] {msg.encode('ascii', errors='replace').decode('ascii')}")


def get_recent_errors(limit: int = 10) -> List[str]:
    """
    Retrieves the last `limit` non-empty lines or error entries from error.log.
    Returns empty list if log does not exist.
    """
    if not os.path.exists(ERROR_LOG_PATH):
        return []

    with _LOG_LOCK:
        try:
            with open(ERROR_LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            return lines[-limit:]
        except Exception:
            return []


def clear_error_log() -> bool:
    """Clears error.log content (useful for maintenance or testing)."""
    with _LOG_LOCK:
        try:
            with open(ERROR_LOG_PATH, "w", encoding="utf-8") as f:
                f.write("")
            return True
        except Exception:
            return False


def setup_global_exception_handler() -> None:
    """
    Attaches global uncaught exception hook to sys.excepthook.
    Guarantees that ANY unhandled fatal exception in the engine process
    is preserved in error.log before terminal exit or auto-revive.
    Configures Windows stdout/stderr encoding to UTF-8 with replace fallback.
    """
    if sys.platform == "win32":
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            if hasattr(sys.stderr, "reconfigure"):
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    def unhandled_handler(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        log_error(
            context="UNCAUGHT_FATAL_EXCEPTION",
            err=exc_value,
            exc_info=(exc_type, exc_value, exc_traceback)
        )
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = unhandled_handler
