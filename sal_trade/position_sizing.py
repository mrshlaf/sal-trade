"""Fixed-fractional position sizing shared by execution and replay."""

import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Optional, Tuple


def determine_risk_tier(setup_info: Optional[dict], dyn_cfg: dict) -> Tuple[float, str]:
    """
    Risk Committee Tier Allocator (inspired by TauricResearch/TradingAgents):
    Evaluates setup confluence, volatility friction, and institutional flow to allocate appropriate risk tier.
    - Tier 1 (Prime Alpha): Confluence >= 80% with verified volume expansion -> 1.8% risk
    - Tier 2 (Standard Alpha): Confluence 65% - 79% -> 1.4% risk
    - Tier 3 (Defensive Guard): High spread/ATR friction (> 1.0) or Confluence < 65% -> 1.0% risk
    """
    if not isinstance(setup_info, dict) or not dyn_cfg.get("risk_tiering_enabled", True):
        return float(dyn_cfg.get("risk_pct", 1.5)), "Standard"

    raw_score = setup_info.get("confluence_score_pct")
    score = float(raw_score) if raw_score is not None else 70.0
    vol_conf = setup_info.get("volume_confirmation", {})
    raw_rvol = vol_conf.get("rvol") if isinstance(vol_conf, dict) else None
    rvol = float(raw_rvol) if raw_rvol is not None else 1.0

    t1_score = float(dyn_cfg.get("tier1_min_confluence", 80.0))
    t1_risk = float(dyn_cfg.get("tier1_risk_pct", 1.8))
    t2_risk = float(dyn_cfg.get("tier2_risk_pct", 1.4))
    t3_risk = float(dyn_cfg.get("tier3_risk_pct", 1.0))
    min_conf = float(dyn_cfg.get("tier2_min_confluence", 65.0))
    min_rvol = float(dyn_cfg.get("tier1_min_rvol", 1.10))

    spread = float(setup_info.get("spread_price", 0.0) or 0.0)
    atr = float(setup_info.get("atr", 0.0) or 0.0)
    high_spread = (spread > 0 and (atr <= 0 or spread / atr > 1.0))

    if high_spread or score < min_conf:
        return t3_risk, "Tier-3 Defensive"
    elif score >= t1_score and rvol >= min_rvol:
        return t1_risk, "Tier-1 Prime Alpha"
    else:
        return t2_risk, "Tier-2 Standard Alpha"


def dynamic_risk_cap(config, dyn_cfg):
    nominal = config.get("max_loss_per_trade_usc")
    nominal = float(25.0 if nominal is None else nominal)
    dynamic = dyn_cfg.get("max_risk_usc")
    dynamic = float(nominal if dynamic is None else dynamic)
    if not all(math.isfinite(value) and value > 0 for value in (nominal, dynamic)):
        raise ValueError("Invalid per-trade risk limit")
    return min(nominal, dynamic)


def equity_risk_cap(dyn_cfg, equity, requested_pct=None):
    """Absolute cap for a strict profile, even below the nominal sizing floor."""
    equity = float(equity)
    ceiling = float(dyn_cfg.get("risk_pct"))
    pct = ceiling if requested_pct is None else float(requested_pct)
    if not all(math.isfinite(value) and value > 0 for value in (equity, ceiling, pct)):
        raise ValueError("Invalid equity or risk percentage")
    return equity * min(pct, ceiling) / 100


def _parse_positive_pct(raw) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val > 0 else None


def resolve_risk_cap_pct(config: dict, setup: Optional[dict]) -> Tuple[Optional[float], str]:
    """Shared risk-percentage resolver for live execution, shadow checks, and replay.

    Enforces grade caps without ever inflating a lower AI-requested risk_pct:
    - Grade B: capped at grade_b_max_risk_pct (default 1.0% when strict or configured).
    - Grade A: capped at min(ceiling, experiments.tier_a_110_risk_pct if enabled else grade_a_max_risk_pct).
    - Grade C: rejected when ai_filter.openai.reject_quality_c is true, else capped at min_risk_pct.
    """
    dyn_cfg = (config or {}).get("dynamic_lot_sizing") or {}
    ai_oa = ((config or {}).get("ai_filter") or {}).get("openai") or {}
    exp_cfg = (config or {}).get("experiments") or {}
    ceiling = float(dyn_cfg.get("risk_pct", 1.5))
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Invalid dynamic_lot_sizing.risk_pct")

    quality = str((setup or {}).get("quality") or "").strip().upper()
    strict_mode = bool(dyn_cfg.get("hard_risk_pct_cap", False))
    reject_c = bool(ai_oa.get("reject_quality_c", False))
    if quality == "C" and reject_c:
        return None, "QUALITY_C_REJECTED"

    setup_clean = ({k: v for k, v in setup.items() if k != "lot_sizing"} if isinstance(setup, dict) else None) or None
    # Base tier risk (used when AI did not supply an explicit risk_pct).
    risk_pct, risk_tier = determine_risk_tier(setup_clean, dyn_cfg)
    ai_risk = _parse_positive_pct(setup.get("ai_risk_pct")) if isinstance(setup, dict) else None
    raw_ai_risk = setup.get("ai_risk_pct") if isinstance(setup, dict) else None
    if raw_ai_risk is not None and ai_risk is None:
        return None, "INVALID_AI_RISK_PCT"

    if ai_risk is not None:
        risk_pct = max(min(0.1, ceiling), min(ai_risk, ceiling))
        if quality:
            risk_tier = f"Quality {quality} ({risk_pct:.2f}%)" if abs(risk_pct * 10 - round(risk_pct * 10)) > 1e-6 else f"Quality {quality} ({risk_pct:.1f}%)"

    # Grade-bound caps (never raise a lower requested value).
    if quality == "B":
        raw_b_cap = dyn_cfg.get("grade_b_max_risk_pct")
        if raw_b_cap is not None or strict_mode:
            b_cap = _parse_positive_pct(1.0 if raw_b_cap is None else raw_b_cap)
            if b_cap is None:
                raise ValueError("Invalid grade_b_max_risk_pct")
            risk_pct = min(risk_pct, b_cap, ceiling)
            if ai_risk is not None:
                risk_tier = f"Quality B ({risk_pct:.2f}%)" if abs(risk_pct * 10 - round(risk_pct * 10)) > 1e-6 else f"Quality B ({risk_pct:.1f}%)"
    elif quality == "A":
        raw_a_cap = dyn_cfg.get("grade_a_max_risk_pct")
        if exp_cfg.get("tier_a_110_enabled", False):
            exp_cap = _parse_positive_pct(exp_cfg.get("tier_a_110_risk_pct", 1.10))
            if exp_cap is None:
                raise ValueError("Invalid experiments.tier_a_110_risk_pct")
            # P3 selective A-tier cap: never exceeds global 1.5% and never raises a lower AI request.
            risk_pct = min(risk_pct, exp_cap, ceiling, 1.5)
        elif raw_a_cap is not None:
            a_cap = _parse_positive_pct(raw_a_cap)
            if a_cap is None:
                raise ValueError("Invalid grade_a_max_risk_pct")
            risk_pct = min(risk_pct, a_cap, ceiling)
        if ai_risk is not None:
            risk_tier = f"Quality A ({risk_pct:.2f}%)" if abs(risk_pct * 10 - round(risk_pct * 10)) > 1e-6 else f"Quality A ({risk_pct:.1f}%)"
    elif quality == "C":
        c_cap = _parse_positive_pct(ai_oa.get("min_risk_pct", 0.8)) or min(0.8, ceiling)
        risk_pct = min(risk_pct, c_cap, ceiling)
    elif strict_mode and ai_risk is None and setup and setup.get("ai_filter", {}).get("enabled"):
        # Fail closed when an enabled AI approval arrived without explicit risk_pct.
        return None, "MISSING_AI_RISK_PCT"

    return risk_pct, risk_tier


def compute_risk_limits(
    config: dict,
    setup: Optional[dict],
    equity: float,
    *,
    available_budget_usc: Optional[float] = None,
) -> dict:
    """Computes unified per-trade risk cap and target shared by live, broker, shadow, and replay."""
    dyn_cfg = (config or {}).get("dynamic_lot_sizing") or {}
    hard_cap = dynamic_risk_cap(config, dyn_cfg)
    if available_budget_usc is not None:
        if not math.isfinite(available_budget_usc):
            return {"ok": False, "code": "RISK_BUDGET_UNAVAILABLE", "reason": "Sisa anggaran risiko belum tersedia"}
        if available_budget_usc <= 0:
            return {
                "ok": False,
                "code": "RISK_BUDGET_EXHAUSTED",
                "reason": "Sisa anggaran risiko telah habis",
                "available_budget_usc": available_budget_usc,
            }
        hard_cap = min(hard_cap, available_budget_usc)

    risk_pct, risk_tier_or_code = resolve_risk_cap_pct(config, setup)
    if risk_pct is None:
        reasons = {
            "QUALITY_C_REJECTED": "Kualitas setup C ditolak oleh kebijakan risiko",
            "INVALID_AI_RISK_PCT": "Nilai risk_pct AI tidak valid atau non-finite",
            "MISSING_AI_RISK_PCT": "Persetujuan AI tidak menyertakan risk_pct wajib",
        }
        return {
            "ok": False,
            "code": risk_tier_or_code,
            "reason": reasons.get(risk_tier_or_code, risk_tier_or_code),
            "hard_cap_usc": hard_cap,
            "available_budget_usc": available_budget_usc,
        }

    raw_min = dyn_cfg.get("min_risk_usc")
    min_risk = float(10.0 if raw_min is None else raw_min)
    eq = float(equity)
    if not all(math.isfinite(v) and v > 0 for v in (risk_pct, min_risk, eq)):
        raise ValueError("Invalid equity or dynamic risk configuration")
    target_risk = min(hard_cap, max(min_risk, eq * risk_pct / 100))
    if dyn_cfg.get("hard_risk_pct_cap"):
        pct_cap = equity_risk_cap(dyn_cfg, eq, risk_pct)
        target_risk = min(target_risk, pct_cap)
        hard_cap = target_risk
    return {
        "ok": True,
        "risk_pct": risk_pct,
        "risk_tier": risk_tier_or_code,
        "target_risk_usc": target_risk,
        "hard_cap_usc": hard_cap,
        "available_budget_usc": available_budget_usc,
    }


def size_dynamic_volume(config, setup, equity, info, net_loss, *, available_budget_usc=None, max_volume=None):
    """Size against a broker lot grid and a linear net loss quote at a valid lot.

    In strict mode the broker minimum must also fit the equity percentage.
    Updates setup["lot_sizing"] with the projected risk or reason for skipping.
    """
    details = {}
    setup_context = {k: v for k, v in setup.items() if k != "lot_sizing"} if isinstance(setup, dict) else None
    if isinstance(setup, dict):
        setup["lot_sizing"] = details

    dyn_cfg = config.get("dynamic_lot_sizing", {})
    try:
        limits = compute_risk_limits(config, setup_context, equity, available_budget_usc=available_budget_usc)
        if not limits["ok"]:
            details.update({k: v for k, v in limits.items() if k != "ok"})
            return 0.0
        risk_pct = limits["risk_pct"]
        risk_tier = limits["risk_tier"]
        target_risk = limits["target_risk_usc"]
        hard_cap = limits["hard_cap_usc"]
        ai_risk = _parse_positive_pct(setup.get("ai_risk_pct")) if isinstance(setup, dict) else None
        if ai_risk is not None:
            details["ai_risk_pct"] = ai_risk
        details.update(risk_pct=risk_pct, target_risk_usc=target_risk, hard_cap_usc=hard_cap,
                       available_budget_usc=available_budget_usc)
        if isinstance(setup, dict):
            setup["risk_tier"] = risk_tier
    except (ArithmeticError, TypeError, ValueError) as error:
        details.update(code="INVALID_SIZING", reason=str(error))
        return 0.0

    try:
        step, minimum, maximum = (float(getattr(info, field))
                                  for field in ("volume_step", "volume_min", "volume_max"))
        if max_volume is not None:
            maximum = min(maximum, max_volume)
        if not all(math.isfinite(v) and v > 0 for v in (step, minimum, maximum)) or minimum > maximum:
            raise ValueError("Invalid broker lot limits")
        grid = Decimal(str(step))
        first_lot = (Decimal(str(minimum)) / grid).to_integral_value(rounding=ROUND_CEILING) * grid
        last_lot = (Decimal(str(maximum)) / grid).to_integral_value(rounding=ROUND_FLOOR) * grid
        if first_lot > last_lot:
            raise ValueError("Broker lot limits contain no valid volume")
        unit_lots = (Decimal(1) / grid).to_integral_value(rounding=ROUND_FLOOR) * grid
        probe = float(max(first_lot, min(unit_lots, last_lot)))
        risk_per_lot = net_loss(probe) / probe
        if not math.isfinite(risk_per_lot) or risk_per_lot <= 0:
            raise ValueError("Risk per lot is unavailable")

        min_lot_risk = float(first_lot) * risk_per_lot
        details.update(min_lot=float(first_lot), min_lot_risk_usc=min_lot_risk)
        if dyn_cfg.get("hard_risk_pct_cap", False) and min_lot_risk > target_risk + 1e-9:
            details.update(code="MIN_LOT_OVER_TARGET",
                           reason=f"Lot minimum {float(first_lot):g} berisiko {min_lot_risk:.4f} USC "
                                  f"melebihi batas target {target_risk:.4f} USC")
            return 0.0
        if min_lot_risk > hard_cap + 1e-9:
            details.update(code="MIN_LOT_OVER_RISK",
                           reason=f"Lot minimum {float(first_lot):g} berisiko {min_lot_risk:.4f} USC "
                                  f"dan melampaui batas {hard_cap:.4f} USC")
            return 0.0
        target_lots = Decimal(str(target_risk)) / Decimal(str(risk_per_lot)) / grid
        volume = float(max(first_lot, min(last_lot, target_lots.to_integral_value(rounding=ROUND_FLOOR) * grid)))
        details.update(code="OK", risk_usc=volume * risk_per_lot, volume=volume)
        return volume
    except (ArithmeticError, AttributeError, TypeError, ValueError) as error:
        details.update(code="SIZING_DATA_UNAVAILABLE", reason=str(error))
        return 0.0


