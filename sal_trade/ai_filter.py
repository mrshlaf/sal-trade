"""ai_filter.py - Fail-closed OpenAI quantitative signal filter & adaptive sizer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

from sal_trade.credentials import openai_settings
from sal_trade.tls import create_tls_context
from sal_trade.runtime import atomic_json

_SYSTEM_PROMPT = (
    "Crypto/Commodity/FX 2-tier Bull-vs-Bear Risk Manager. Weigh bull vs bear cases across "
    "regime, trend_strength, fast/slow EMA, ADX, RSI, volume_ratio, supplied timeframes, and spread/ATR. "
    "For retest_m5, close is the M5 reaction price, m15_close is the setup price and the trends are H4/M30. "
    "Scale risk_pct strictly by conviction (Quality A: high, B: moderate, C: minimal). "
    "Reply strictly with one JSON object:\n"
    '{"approve":bool,"confidence":0-100,"quality":"A"|"B"|"C",'
    '"risk_pct":num,"sl_atr_mult":num,"tp_rr":num,"reason":concise_under_16_words}'
)

_M15_PROMPT = (
    "Review one closed-candle Quant Trend M15 setup in the given BUY or SELL direction. "
    "Use supplied data only: htf_regimes (5m, 1h), htf_bias, trend_strength, fast/slow EMA, ADX, RSI, "
    "volume_ratio, m15_candle (body, adverse/support wick, extension from fast EMA in ATR units), "
    "and spread_to_base_sl. Weigh the strongest reason to pass against the strongest reason to skip. "
    "Treat stretched extension from fast EMA, heavy adverse rejection wick, weak ADX/RVOL, opposing 1h bias, "
    "or costly spread as concrete risks. Reject when evidence is weak or conflicting. "
    "Grade A for strong multi-TF and momentum support, B for adequate support, C for rejection. "
    "Confidence is a setup assessment (0-100), never a win probability. "
    "Keep risk_pct within maximum_risk_pct. Keep base SL/TP unless metrics justify a change.\n"
    "Reply strictly with one JSON object:\n"
    '{"approve":bool,"confidence":0-100,"quality":"A"|"B"|"C",'
    '"risk_pct":num,"sl_atr_mult":num,"tp_rr":num,'
    '"reason":at_most_16_Indonesian_words_citing_deciding_metric}'
)

_RETEST_PROMPT = (
    "Review one closed-candle Quant Trend retest in the given BUY or SELL direction. "
    "H4 and M30 describe trend direction. M15 describes setup quality. "
    "M5 is the retest trigger, and close is its price. Evaluate the M5 body, wick depth and extension "
    "from EMA8 in M15 ATR units. Evaluate execution friction using spread_to_base_sl. "
    "Weigh the strongest reason to pass against the strongest reason to skip. "
    "Treat a stretched close, weak rejection, marginal relative volume or costly spread as risks. "
    "Reject when evidence is too weak. Grade A for clear support, B for adequate support, C for rejection. "
    "Confidence is a setup assessment, never a probability of winning. Use supplied data only. "
    "Keep risk_pct within maximum_risk_pct. Keep base SL/TP unless the supplied metrics justify a change. "
    "Return one JSON object with approve (boolean), confidence (0-100), quality (A/B/C), "
    "risk_pct, sl_atr_mult, tp_rr, and reason (at most 16 Indonesian words citing the deciding metric)."
)

_POSITION_REVIEW_PROMPT = (
    "Live MT5 In-Trade Position Reviewer. Compare ENTRY baseline vs CURRENT closed 15m & 1h indicators "
    "and active R-multiple. Judge whether the original thesis is still intact or broken/exhausted. "
    "Reply strictly with one JSON object:\n"
    '{"action":"HOLD"|"MOVE_BEP"|"EXIT_NOW","aligned":bool,"confidence":0-100,'
    '"changed":concise_Indonesian_under_12_words,"reason":concise_Indonesian_under_16_words}'
)

_M15_PROMPT_VERSION = "m15_v2"
_RETEST_PROMPT_VERSION = "retest_v2"
_LEGACY_PROMPT_VERSION = "legacy_v1"
_POSITION_REVIEW_PROMPT_VERSION = "pos_review_v1"

_BUDGET_LOCK = threading.Lock()
_DAILY_CALL_STATE: Dict[str, Any] = {
    "day": None, "count": 0, "cost_idr": 0.0, "total_tokens": 0, "buckets": {},
}
_MACRO_CACHE: Dict[tuple, tuple[float, Dict[str, Any]]] = {}
CALL_BUDGET_PATH = Path(__file__).with_name("ai_call_budget.json")


def reset_macro_cache() -> None:
    """Clears the 2-tier per-symbol macro AI decision cache."""
    with _BUDGET_LOCK:
        _MACRO_CACHE.clear()


def reset_daily_call_budget(*, clear_file: bool = False) -> None:
    """Resets in-memory daily AI API call counter (UTC day) and macro cache."""
    with _BUDGET_LOCK:
        _DAILY_CALL_STATE["day"] = None
        _DAILY_CALL_STATE["count"] = 0
        _DAILY_CALL_STATE["cost_idr"] = 0.0
        _DAILY_CALL_STATE["total_tokens"] = 0
        _DAILY_CALL_STATE["buckets"] = {}
        _MACRO_CACHE.clear()
        if clear_file and CALL_BUDGET_PATH.exists():
            CALL_BUDGET_PATH.unlink()


def _extract_cost_idr(usage: Dict[str, Any]) -> float:
    if not isinstance(usage, dict):
        return 0.0
    cost_idr = _finite_float(usage.get("cost_idr"), None)
    if cost_idr is not None and cost_idr >= 0:
        return round(float(cost_idr), 6)
    cost_milli = _finite_float(usage.get("cost_milli_idr"), None)
    if cost_milli is not None and cost_milli >= 0:
        return round(float(cost_milli) / 1000.0, 6)
    prompt_toks = _finite_float(usage.get("prompt_tokens"), 0.0) or 0.0
    comp_toks = _finite_float(usage.get("completion_tokens"), 0.0) or 0.0
    if prompt_toks > 0 or comp_toks > 0:
        return round(max(0.0, prompt_toks * 0.004 + comp_toks * 0.012), 6)
    total_toks = _finite_float(usage.get("total_tokens"), 0.0) or 0.0
    return round(max(0.0, total_toks * 0.006), 6)


def _read_budget_state(today: str, *, persist: bool = False) -> Dict[str, Any]:
    state = _DAILY_CALL_STATE
    if persist:
        try:
            with CALL_BUDGET_PATH.open(encoding="utf-8") as source:
                state = json.load(source)
        except FileNotFoundError:
            state = {}
    if state.get("day") != today:
        return {"day": today, "count": 0, "cost_idr": 0.0, "total_tokens": 0, "buckets": {}}
    count = state.get("count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("Invalid AI call counter")
    cost_val = _finite_float(state.get("cost_idr", 0.0), 0.0) or 0.0
    toks_val = int(_finite_float(state.get("total_tokens", 0.0), 0.0) or 0)
    raw_buckets = state.get("buckets")
    buckets: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_buckets, dict):
        for name, item in raw_buckets.items():
            if not isinstance(item, dict):
                continue
            b_cnt = int(_finite_float(item.get("count", 0), 0.0) or 0)
            b_cost = max(0.0, float(_finite_float(item.get("cost_idr", 0.0), 0.0) or 0.0))
            b_toks = int(_finite_float(item.get("total_tokens", 0), 0.0) or 0)
            buckets[str(name)] = {"count": max(0, b_cnt), "cost_idr": round(b_cost, 6), "total_tokens": max(0, b_toks)}
    return {
        "day": today,
        "count": count,
        "cost_idr": max(0.0, float(cost_val)),
        "total_tokens": max(0, toks_val),
        "buckets": buckets,
    }


def _consume_daily_call_slot(
    max_daily_calls: int,
    *,
    persist: bool = False,
    max_daily_cost_idr: float = 0.0,
    bucket: str = "entry",
    bucket_max_cost_idr: float = 0.0,
    bucket_max_calls: int = 0,
) -> bool:
    if max_daily_calls <= 0 and max_daily_cost_idr <= 0 and bucket_max_cost_idr <= 0 and bucket_max_calls <= 0:
        return True
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _BUDGET_LOCK:
        state = _read_budget_state(today, persist=persist)
        if max_daily_calls > 0 and state["count"] >= max_daily_calls:
            return False
        if max_daily_cost_idr > 0 and state["cost_idr"] >= max_daily_cost_idr:
            return False
        buckets = dict(state.get("buckets") or {})
        b_cur = dict(buckets.get(bucket) or {"count": 0, "cost_idr": 0.0, "total_tokens": 0})
        if bucket_max_calls > 0 and b_cur["count"] >= bucket_max_calls:
            return False
        if bucket_max_cost_idr > 0 and b_cur["cost_idr"] >= bucket_max_cost_idr:
            return False
        b_cur["count"] += 1
        buckets[bucket] = b_cur
        next_state = {
            "day": today,
            "count": state["count"] + 1,
            "cost_idr": round(state["cost_idr"], 6),
            "total_tokens": state["total_tokens"],
            "buckets": buckets,
        }
        if persist:
            atomic_json(CALL_BUDGET_PATH, next_state)
        else:
            _DAILY_CALL_STATE.update(next_state)
        return True


def _record_ai_usage(usage: Dict[str, Any], *, persist: bool = False, bucket: str = "entry") -> None:
    if not isinstance(usage, dict) or not usage:
        return
    cost_delta = _extract_cost_idr(usage)
    tok_delta = int(_finite_float(usage.get("total_tokens"), 0.0) or 0)
    if cost_delta <= 0 and tok_delta <= 0:
        return
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _BUDGET_LOCK:
        try:
            state = _read_budget_state(today, persist=persist)
        except (OSError, ValueError, AttributeError):
            return
        buckets = dict(state.get("buckets") or {})
        b_cur = dict(buckets.get(bucket) or {"count": 0, "cost_idr": 0.0, "total_tokens": 0})
        b_cur["cost_idr"] = round(b_cur["cost_idr"] + cost_delta, 4)
        b_cur["total_tokens"] = b_cur["total_tokens"] + max(0, tok_delta)
        buckets[bucket] = b_cur
        next_state = {
            "day": today,
            "count": state["count"],
            "cost_idr": round(state["cost_idr"] + cost_delta, 4),
            "total_tokens": state["total_tokens"] + max(0, tok_delta),
            "buckets": buckets,
        }
        if persist:
            try:
                atomic_json(CALL_BUDGET_PATH, next_state)
            except OSError:
                pass
        else:
            _DAILY_CALL_STATE.update(next_state)


def get_daily_ai_budget_status(config: Optional[dict] = None, *, persist: bool = True) -> Dict[str, Any]:
    """Returns today's AI call count and IDR cost spend vs configured caps (UTC day)."""
    settings = openai_settings(config or {})
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _BUDGET_LOCK:
        try:
            state = _read_budget_state(today, persist=persist)
        except (OSError, ValueError, AttributeError):
            state = {"day": today, "count": 0, "cost_idr": 0.0, "total_tokens": 0, "buckets": {}}
    max_cost = float(settings.get("max_daily_cost_idr", 0.0) or 0.0)
    spent = round(float(state.get("cost_idr", 0.0) or 0.0), 2)
    return {
        "day": today,
        "budget_day_utc": today,
        "count": int(state.get("count", 0) or 0),
        "max_daily_calls": int(settings.get("max_daily_calls", 0) or 0),
        "cost_idr": spent,
        "max_daily_cost_idr": max_cost,
        "remaining_cost_idr": round(max(0.0, max_cost - spent), 2) if max_cost > 0 else None,
        "total_tokens": int(state.get("total_tokens", 0) or 0),
        "buckets": dict(state.get("buckets") or {}),
    }


def _finite_float(value: Any, default: Optional[float]) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _clamp_or_default(value: Any, default: float, min_val: float, max_val: float) -> tuple[float, bool]:
    parsed = _finite_float(value, None)
    if parsed is None:
        return default, False
    lo = min(min_val, max_val)
    hi = max(min_val, max_val)
    return min(hi, max(lo, parsed)), True


def _redact_secret(text: str, api_key: str) -> str:
    if api_key and api_key in text:
        return text.replace(api_key, "[REDACTED]")
    return text


def _default_requester(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    ctx = create_tls_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        raw_bytes = resp.read()
    return json.loads(raw_bytes.decode("utf-8"))


def _extract_decision_json(response: Any) -> Dict[str, Any]:
    if isinstance(response, (bytes, bytearray)):
        response = response.decode("utf-8")
    if isinstance(response, str):
        response = json.loads(response)
    if not isinstance(response, dict):
        raise ValueError("OpenAI response is not a JSON object")

    if "choices" in response:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI response missing choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise ValueError("OpenAI choice entry invalid")
        message = first.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise ValueError("OpenAI choice missing message content")
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") in (None, "text", "output_text"):
                    txt = item.get("text") or item.get("content")
                    if isinstance(txt, str):
                        parts.append(txt)
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(parts)
        if isinstance(content, str):
            text = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
            if text.startswith("```"):
                lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
                text = "\n".join(lines).strip()
            if not text:
                finish = first.get("finish_reason")
                raise ValueError(f"OpenAI empty content (finish_reason={finish})")
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                start_idx = text.find("{")
                end_idx = text.rfind("}")
                if start_idx != -1 and end_idx > start_idx:
                    parsed = json.loads(text[start_idx : end_idx + 1])
                else:
                    raise
        elif isinstance(content, dict):
            parsed = content
        else:
            raise ValueError("OpenAI message content invalid")
        if not isinstance(parsed, dict):
            raise ValueError("OpenAI decision JSON must be an object")
        return parsed

    if "approve" in response:
        return response

    raise ValueError("OpenAI response missing choices/approve")


def _config_defaults(config: Optional[dict]) -> tuple[float, float, float]:
    cfg = config or {}
    dyn_cfg = cfg.get("dynamic_lot_sizing") if isinstance(cfg.get("dynamic_lot_sizing"), dict) else {}
    qt_cfg = cfg.get("quant_trend") if isinstance(cfg.get("quant_trend"), dict) else {}
    default_risk_pct = _finite_float(dyn_cfg.get("risk_pct"), 1.5) or 1.5
    default_sl_atr = _finite_float(qt_cfg.get("sl_atr_mult"), 2.0) or 2.0
    default_tp_rr = _finite_float(qt_cfg.get("tp_rr"), 2.0) or 2.0
    return float(default_risk_pct), float(default_sl_atr), float(default_tp_rr)


def evaluate_ai_filter(
    context: Dict[str, Any],
    config: Optional[dict] = None,
    *,
    requester: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Any]] = None,
) -> Dict[str, Any]:
    """Evaluates a trade candidate using OpenAI Chat Completions with fail-closed validation.

    Note: `ai_filter.gemini.enabled` is respected by never calling Gemini when False;
    Gemini is not active/supported in this build even if flagged True in config.
    """
    cfg = config or {}
    default_risk_pct, default_sl_atr, default_tp_rr = _config_defaults(cfg)

    ai_cfg = cfg.get("ai_filter") if isinstance(cfg.get("ai_filter"), dict) else {}
    gemini_cfg = ai_cfg.get("gemini") if isinstance(ai_cfg.get("gemini"), dict) else {}
    _gemini_enabled = bool(gemini_cfg.get("enabled", False))  # Gemini inactive in this build

    settings = openai_settings(cfg)
    if not settings["enabled"]:
        return {
            "enabled": False,
            "provider": "none",
            "mode": "disabled",
            "approved": True,
            "confidence": None,
            "confidence_raw": None,
            "quality": "A",
            "risk_pct": default_risk_pct,
            "sl_atr_mult": default_sl_atr,
            "tp_rr": default_tp_rr,
            "reason": "AI filter disabled",
            "status": "disabled",
            "adaptive_applied": False,
        }

    api_key = settings["api_key"]
    fail_closed_approved = not settings["require_approval"]

    if not api_key:
        return {
            "enabled": True,
            "provider": "openai",
            "mode": "live",
            "approved": fail_closed_approved,
            "confidence": None,
            "confidence_raw": None,
            "confidence_min": settings["min_confidence"],
            "quality": "C",
            "risk_pct": default_risk_pct,
            "sl_atr_mult": default_sl_atr,
            "tp_rr": default_tp_rr,
            "reason": "OpenAI API key missing",
            "status": "unavailable",
            "reason_code": "AI_KEY_MISSING",
            "adaptive_applied": False,
        }

    macro_ttl = float(settings.get("macro_cache_ttl_sec", 0.0) or 0.0)
    macro_key = None
    ctx = context or {}
    is_retest = bool(ctx.get("trigger_time"))
    is_m15_setup = ctx.get("setup_type") == "m15_quant_trend" or isinstance(ctx.get("m15_candle"), dict)
    # A previous candle's decision must never silently approve or reject a newer candle.
    if macro_ttl > 0 and not is_retest:
        macro_key = (
            str(settings["model"]),
            str(ctx.get("symbol") or ""),
            str(ctx.get("direction") or "").upper(),
            str(ctx.get("htf_bias") or "").upper(),
            str(ctx.get("time") or ""),
            str(ctx.get("setup_type") or ""),
        )
        with _BUDGET_LOCK:
            cached_item = _MACRO_CACHE.get(macro_key)
            if cached_item is not None and (time.monotonic() - cached_item[0]) < macro_ttl:
                cached_result = dict(cached_item[1])
                cached_result["mode"] = "live_cached"
                cached_result["cache_hit"] = True
                return cached_result

    try:
        has_slot = _consume_daily_call_slot(
            int(settings["max_daily_calls"]),
            persist=requester is None,
            max_daily_cost_idr=float(settings.get("max_daily_cost_idr", 0.0) or 0.0),
            bucket="entry",
        )
        budget_error = False
    except (OSError, ValueError, AttributeError):
        has_slot = False
        budget_error = True
    if not has_slot:
        max_cost = float(settings.get("max_daily_cost_idr", 0.0) or 0.0)
        return {
            "enabled": True,
            "provider": "openai",
            "mode": "live",
            "approved": fail_closed_approved,
            "confidence": None,
            "confidence_raw": None,
            "confidence_min": settings["min_confidence"],
            "quality": "C",
            "risk_pct": default_risk_pct,
            "sl_atr_mult": default_sl_atr,
            "tp_rr": default_tp_rr,
            "reason": ("AI call counter unavailable" if budget_error
                       else f"AI daily budget cap reached (max Rp {max_cost:.0f} / {settings['max_daily_calls']} calls)"
                       if max_cost > 0 else f"AI daily call cap reached ({settings['max_daily_calls']})"),
            "status": "unavailable",
            "reason_code": "AI_BUDGET_UNAVAILABLE" if budget_error else "AI_BUDGET_EXHAUSTED",
            "adaptive_applied": False,
        }

    url = settings["base_url"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    system_prompt = _RETEST_PROMPT if is_retest else (_M15_PROMPT if is_m15_setup else _SYSTEM_PROMPT)
    prompt_version = _RETEST_PROMPT_VERSION if is_retest else (_M15_PROMPT_VERSION if is_m15_setup else _LEGACY_PROMPT_VERSION)
    budget_day_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    payload = {
        "model": settings["model"],
        "temperature": 0.1,
        "max_tokens": int(settings["max_tokens"]),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(ctx, default=str, separators=(",", ":"))},
        ],
    }
    model_lower = str(settings["model"] or "").lower()
    if any(tag in model_lower for tag in ("glm", "deepseek", "qwen")):
        # Prevent thinking/reasoning models from exhausting max_tokens before emitting JSON.
        payload["thinking"] = {"type": "disabled"}

    call = requester or _default_requester
    started = time.monotonic()
    usage_meta: Dict[str, Any] = {}
    try:
        response = call(url, payload, headers, float(settings["timeout_sec"]))
        latency_ms = round((time.monotonic() - started) * 1000.0, 1)
        if isinstance(response, dict) and isinstance(response.get("usage"), dict):
            raw_usage = response["usage"]
            usage_meta = {
                k: raw_usage[k]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_idr", "cost_milli_idr")
                if isinstance(raw_usage.get(k), (int, float)) and not isinstance(raw_usage.get(k), bool)
            }
            _record_ai_usage(usage_meta, persist=requester is None, bucket="entry")
        raw = _extract_decision_json(response)

        confidence = _finite_float(raw.get("confidence"), None)
        if confidence is None or not 0.0 <= confidence <= 100.0:
            raise ValueError("OpenAI confidence must be in [0, 100]")
        approve_flag = raw.get("approve")
        if not isinstance(approve_flag, bool):
            raise ValueError("OpenAI approve field must be a JSON boolean")
        approved = approve_flag and confidence >= settings["min_confidence"]

        require_explicit_meta = is_retest or is_m15_setup
        quality_raw = str(raw.get("quality") or "").strip().upper()
        if approved and require_explicit_meta and quality_raw not in ("A", "B", "C"):
            raise ValueError("AI setup approval requires an explicit quality grade")
        quality = quality_raw if quality_raw in ("A", "B", "C") else ("B" if approved else "C")
        openai_raw_cfg = ai_cfg.get("openai") if isinstance(ai_cfg.get("openai"), dict) else {}
        reject_quality_c = bool(openai_raw_cfg.get("reject_quality_c", False))
        quality_rejected = False
        if reject_quality_c and approved and quality == "C":
            approved = False
            quality_rejected = True

        raw_reason = str(raw.get("reason") or "").strip()
        if approved and require_explicit_meta and not raw_reason:
            raise ValueError("AI setup approval requires a reason")
        if not raw_reason:
            raw_reason = "Approved by OpenAI filter" if approved else "Rejected by OpenAI filter"
        reason = _redact_secret(raw_reason, api_key)

        if settings["allow_adaptive_sizing"] and approved:
            dyn_cfg = cfg.get("dynamic_lot_sizing") if isinstance(cfg.get("dynamic_lot_sizing"), dict) else {}
            exp_cfg = cfg.get("experiments") if isinstance(cfg.get("experiments"), dict) else {}
            raw_risk = _finite_float(raw.get("risk_pct"), None)
            raw_sl = _finite_float(raw.get("sl_atr_mult"), None)
            raw_tp = _finite_float(raw.get("tp_rr"), None)
            if require_explicit_meta:
                if raw_risk is None or raw_risk <= 0 or raw_risk > 100.0:
                    raise ValueError("AI setup approval requires an explicit finite risk_pct in (0, 100]")
                if raw_sl is None or raw_sl <= 0:
                    raise ValueError("AI setup approval requires an explicit finite sl_atr_mult > 0")
                if raw_tp is None or raw_tp <= 0:
                    raise ValueError("AI setup approval requires an explicit finite tp_rr > 0")
            elif (raw.get("risk_pct") is not None and (raw_risk is None or raw_risk <= 0 or raw_risk > 100.0)):
                raise ValueError("OpenAI risk_pct must be a finite number in (0, 100]")

            quality_cap = settings["max_risk_pct"]
            if quality == "B":
                b_cap = _finite_float(dyn_cfg.get("grade_b_max_risk_pct"), 1.0)
                if b_cap is None or b_cap <= 0:
                    b_cap = 1.0
                quality_cap = min(quality_cap, b_cap)
            elif quality == "A" and exp_cfg.get("tier_a_110_enabled", False):
                exp_a_cap = _finite_float(exp_cfg.get("tier_a_110_risk_pct"), 1.10)
                if exp_a_cap is not None and exp_a_cap > 0:
                    quality_cap = min(quality_cap, exp_a_cap, 1.5)
            elif quality == "C":
                quality_cap = settings["min_risk_pct"]
            risk_pct, r_applied = _clamp_or_default(
                raw_risk, default_risk_pct, settings["min_risk_pct"], quality_cap
            )
            sl_atr_mult, s_applied = _clamp_or_default(
                raw_sl, default_sl_atr, settings["min_sl_atr_mult"], settings["max_sl_atr_mult"]
            )
            tp_rr, t_applied = _clamp_or_default(
                raw_tp, default_tp_rr, settings["min_tp_rr"], settings["max_tp_rr"]
            )
            adaptive_applied = bool(r_applied or s_applied or t_applied)
        else:
            risk_pct = default_risk_pct
            sl_atr_mult = default_sl_atr
            tp_rr = default_tp_rr
            adaptive_applied = False

        result = {
            "enabled": True,
            "provider": "openai",
            "model": settings["model"],
            "prompt_version": prompt_version,
            "budget_day_utc": budget_day_utc,
            "mode": "live",
            "approved": approved,
            "model_approved": approve_flag,
            "confidence_raw": confidence,
            "confidence_min": settings["min_confidence"],
            "confidence": confidence,
            "requested_risk_pct": _finite_float(raw.get("risk_pct"), None),
            "status": "approved" if approved else "rejected",
            "reason_code": (
                "AI_APPROVED" if approved else (
                    "AI_QUALITY_C_REJECTED" if quality_rejected else (
                        "AI_CONFIDENCE_LOW" if approve_flag else "AI_REJECTED"
                    )
                )
            ),
            "quality": quality,
            "risk_pct": round(float(risk_pct), 4),
            "sl_atr_mult": round(float(sl_atr_mult), 4),
            "tp_rr": round(float(tp_rr), 4),
            "reason": reason,
            "latency_ms": latency_ms,
            "usage": usage_meta,
            "adaptive_applied": adaptive_applied,
        }
        if macro_key is not None and macro_ttl > 0:
            with _BUDGET_LOCK:
                _MACRO_CACHE[macro_key] = (time.monotonic(), dict(result))
        return result
    except urllib.error.HTTPError as exc:
        retryable = exc.code in (408, 429) or 500 <= exc.code < 600
        err_msg = _redact_secret(f"HTTP {exc.code}: {exc.reason}", api_key)
    except Exception as exc:
        retryable = isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)) or (
            isinstance(exc, ValueError) and "finish_reason=length" in str(exc)
        )
        err_msg = _redact_secret(f"{type(exc).__name__}: {exc}", api_key)
    latency_ms = round((time.monotonic() - started) * 1000.0, 1)

    return {
        "enabled": True,
        "provider": "openai",
        "mode": "live",
        "approved": fail_closed_approved,
        "confidence": None,
        "confidence_raw": None,
        "confidence_min": settings["min_confidence"],
        "quality": "C",
        "risk_pct": default_risk_pct,
        "sl_atr_mult": default_sl_atr,
        "tp_rr": default_tp_rr,
        "reason": f"OpenAI error: {err_msg}",
        "status": "unavailable",
        "reason_code": "AI_PROVIDER_ERROR",
        "latency_ms": latency_ms,
        "adaptive_applied": False,
        "retryable": retryable and not fail_closed_approved,
    }


def evaluate_position_review(
    context: Dict[str, Any],
    config: Optional[dict] = None,
    *,
    requester: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Any]] = None,
) -> Dict[str, Any]:
    """Evaluates an already-open MT5 position against entry vs current indicators."""
    cfg = config or {}
    settings = openai_settings(cfg)
    tech_aligned = bool((context or {}).get("technical_aligned", True))
    fallback_changed = "AI tidak tersedia; memakai status teknikal lokal"
    if not settings["enabled"]:
        return {
            "enabled": False,
            "status": "disabled",
            "action": "HOLD",
            "aligned": tech_aligned,
            "confidence": None,
            "changed": fallback_changed,
            "reason": "AI filter nonaktif",
            "reason_code": "AI_DISABLED",
        }

    api_key = settings["api_key"]
    if not api_key:
        return {
            "enabled": True,
            "status": "unavailable",
            "action": "HOLD",
            "aligned": tech_aligned,
            "confidence": None,
            "changed": fallback_changed,
            "reason": "API key AI belum tersedia",
            "reason_code": "AI_KEY_MISSING",
        }

    rev_cfg = (cfg or {}).get("ai_position_review") or {}
    rev_max_cost = _finite_float(rev_cfg.get("max_daily_cost_idr"), 0.0) or 0.0
    rev_max_calls = int(_finite_float(rev_cfg.get("max_daily_calls"), 0.0) or 0)
    try:
        has_slot = _consume_daily_call_slot(
            int(settings["max_daily_calls"]),
            persist=requester is None,
            max_daily_cost_idr=float(settings.get("max_daily_cost_idr", 0.0) or 0.0),
            bucket="position_review",
            bucket_max_cost_idr=max(0.0, float(rev_max_cost)),
            bucket_max_calls=max(0, rev_max_calls),
        )
    except (OSError, ValueError, AttributeError):
        has_slot = False
    if not has_slot:
        max_cost = float(settings.get("max_daily_cost_idr", 0.0) or 0.0)
        return {
            "enabled": True,
            "status": "unavailable",
            "action": "HOLD",
            "aligned": tech_aligned,
            "confidence": None,
            "changed": fallback_changed,
            "reason": (f"Batas biaya AI harian Rp {max_cost:.0f} habis" if max_cost > 0
                       else f"Kuota AI harian ({settings['max_daily_calls']}) habis"),
            "reason_code": "AI_BUDGET_EXHAUSTED",
        }

    url = settings["base_url"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings["model"],
        "temperature": 0.1,
        "max_tokens": int(settings["max_tokens"]),
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _POSITION_REVIEW_PROMPT},
            {"role": "user", "content": json.dumps(context or {}, default=str, separators=(",", ":"))},
        ],
    }
    model_lower = str(settings["model"] or "").lower()
    if any(tag in model_lower for tag in ("glm", "deepseek", "qwen")):
        payload["thinking"] = {"type": "disabled"}

    call = requester or _default_requester
    started = time.monotonic()
    usage_meta: Dict[str, Any] = {}
    try:
        response = call(url, payload, headers, float(settings["timeout_sec"]))
        latency_ms = round((time.monotonic() - started) * 1000.0, 1)
        if isinstance(response, dict) and isinstance(response.get("usage"), dict):
            raw_usage = response["usage"]
            usage_meta = {
                k: raw_usage[k]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_idr", "cost_milli_idr")
                if isinstance(raw_usage.get(k), (int, float)) and not isinstance(raw_usage.get(k), bool)
            }
            _record_ai_usage(usage_meta, persist=requester is None, bucket="position_review")
        raw = _extract_decision_json(response)
        action_raw = str(raw.get("action") or "HOLD").strip().upper()
        if action_raw not in ("HOLD", "MOVE_BEP", "EXIT_NOW"):
            raise ValueError(f"Invalid position review action: {action_raw}")
        aligned_raw = raw.get("aligned")
        if not isinstance(aligned_raw, bool):
            raise ValueError("Position review aligned must be boolean")
        confidence = _finite_float(raw.get("confidence"), None)
        if confidence is None or not 0.0 <= confidence <= 100.0:
            raise ValueError("Position review confidence must be in [0, 100]")
        changed = _redact_secret(str(raw.get("changed") or "Struktur harga belum berubah signifikan").strip(), api_key)
        reason = _redact_secret(str(raw.get("reason") or f"Rekomendasi {action_raw}").strip(), api_key)
        return {
            "enabled": True,
            "status": "ok",
            "model": settings["model"],
            "prompt_version": _POSITION_REVIEW_PROMPT_VERSION,
            "budget_day_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "action": action_raw,
            "aligned": aligned_raw,
            "confidence": confidence,
            "changed": changed,
            "reason": reason,
            "reason_code": f"AI_POS_{action_raw}",
            "latency_ms": latency_ms,
            "usage": usage_meta,
        }
    except urllib.error.HTTPError as exc:
        err_msg = _redact_secret(f"HTTP {exc.code}: {exc.reason}", api_key)
    except Exception as exc:
        err_msg = _redact_secret(f"{type(exc).__name__}: {exc}", api_key)

    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    return {
        "enabled": True,
        "status": "unavailable",
        "action": "HOLD",
        "aligned": tech_aligned,
        "confidence": None,
        "changed": fallback_changed,
        "reason": f"OpenAI error: {err_msg}",
        "reason_code": "AI_PROVIDER_ERROR",
        "latency_ms": latency_ms,
    }
