import json
import math
import os
from pathlib import Path


class TelegramConfigurationError(ValueError):
    pass


def _read_secrets(secret_path):
    if not secret_path.exists():
        return {}
    with secret_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return bool(value)


def _as_float(value, default, *, minimum=None):
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    if minimum is not None and parsed < minimum:
        return default
    return parsed


def load_config_file(path):
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    from sal_trade.cost_settings import load_local_costs
    config = load_local_costs(config, path)
    secret_path = path.with_name("secrets.json")
    telegram = config.setdefault("telegram", {})
    token = (os.environ.get("SAL_TRADE_TELEGRAM_TOKEN") or os.environ.get("FREQTRADE_MT5_TELEGRAM_TOKEN") or "").strip()
    if not token and secret_path.exists():
        token = str(_read_secrets(secret_path).get("telegram_bot_token", "") or "").strip()
    if token:
        telegram["bot_token"] = token

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not openai_key and secret_path.exists():
        try:
            openai_key = str(_read_secrets(secret_path).get("openai_api_key", "") or "").strip()
        except (OSError, ValueError, TypeError):
            openai_key = ""
    if openai_key:
        ai_filter = config.get("ai_filter")
        if not isinstance(ai_filter, dict):
            ai_filter = {}
            config["ai_filter"] = ai_filter
        openai_cfg = ai_filter.get("openai")
        if not isinstance(openai_cfg, dict):
            openai_cfg = {}
            ai_filter["openai"] = openai_cfg
        openai_cfg["api_key"] = openai_key

    return config


def _normalize_chat_completions_url(raw_url) -> str:
    url = str(raw_url or "https://api.openai.com/v1/chat/completions").strip()
    if not url:
        return "https://api.openai.com/v1/chat/completions"
    cleaned = url.rstrip("/")
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return url


def openai_settings(config) -> dict:
    """Normalizes ai_filter.openai settings with safe defaults."""
    ai_cfg = (config or {}).get("ai_filter")
    oa = ai_cfg.get("openai") if isinstance(ai_cfg, dict) else None
    if not isinstance(oa, dict):
        oa = {}

    min_risk_pct = _as_float(oa.get("min_risk_pct"), 0.5, minimum=0.0)
    max_risk_pct = max(min_risk_pct, _as_float(oa.get("max_risk_pct"), 2.0, minimum=0.0))
    min_sl_atr_mult = _as_float(oa.get("min_sl_atr_mult"), 1.5, minimum=0.0)
    max_sl_atr_mult = max(min_sl_atr_mult, _as_float(oa.get("max_sl_atr_mult"), 5.0, minimum=0.0))
    min_tp_rr = _as_float(oa.get("min_tp_rr"), 1.5, minimum=0.0)
    max_tp_rr = max(min_tp_rr, _as_float(oa.get("max_tp_rr"), 5.0, minimum=0.0))

    return {
        "enabled": _as_bool(oa.get("enabled"), False),
        "api_key": str(oa.get("api_key") or "").strip(),
        "model": str(oa.get("model") or "gpt-4o-mini").strip() or "gpt-4o-mini",
        "min_confidence": _as_float(oa.get("min_confidence"), 75.0, minimum=0.0),
        "timeout_sec": _as_float(oa.get("timeout_sec"), 20.0, minimum=0.1),
        "max_tokens": int(_as_float(oa.get("max_tokens"), 240, minimum=64)),
        "max_daily_calls": int(_as_float(oa.get("max_daily_calls"), 100, minimum=0)),
        "max_daily_cost_idr": _as_float(oa.get("max_daily_cost_idr"), 0.0, minimum=0.0),
        "macro_cache_ttl_sec": _as_float(oa.get("macro_cache_ttl_sec"), 0.0, minimum=0.0),
        "require_approval": _as_bool(oa.get("require_approval"), True),
        "allow_adaptive_sizing": _as_bool(oa.get("allow_adaptive_sizing"), True),
        "min_risk_pct": min_risk_pct,
        "max_risk_pct": max_risk_pct,
        "min_sl_atr_mult": min_sl_atr_mult,
        "max_sl_atr_mult": max_sl_atr_mult,
        "min_tp_rr": min_tp_rr,
        "max_tp_rr": max_tp_rr,
        "base_url": _normalize_chat_completions_url(oa.get("base_url")),
    }


def telegram_settings(config):
    settings = config.get("telegram", {})
    token = str(settings.get("bot_token") or "").strip()
    chat = str(settings.get("chat_id") or "").strip()
    owner = str(settings.get("owner_id") or chat).strip()
    if not token:
        raise TelegramConfigurationError(
            "Token Telegram belum tersedia pada mesin ini. Jalankan "
            "python scripts/configure_mt5_telegram.py untuk memasukkan token, atau "
            "python scripts/configure_mt5_telegram.py --migrate-from-git untuk migrasi instalasi lama.")
    if not chat.lstrip("-").isdigit() or not owner.isdigit():
        raise TelegramConfigurationError("telegram.chat_id dan telegram.owner_id harus berupa ID numerik yang valid.")
    return {"bot_token": token, "chat_id": chat, "owner_id": owner}
