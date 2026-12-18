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


def size_dynamic_volume(config, setup, equity, info, net_loss, *, available_budget_usc=None, max_volume=None):
    """Size against a broker lot grid and a linear net loss quote at a valid lot.

    In strict mode the broker minimum must also fit the equity percentage.
    Updates setup["lot_sizing"] with the projected risk or reason for skipping.
    """
    details = {}
    setup_context = setup if setup else None
    if isinstance(setup, dict):
        setup["lot_sizing"] = details

    dyn_cfg = config.get("dynamic_lot_sizing", {})
    try:
        hard_cap = dynamic_risk_cap(config, dyn_cfg)
        if available_budget_usc is not None:
            if not math.isfinite(available_budget_usc):
                details.update(code="RISK_BUDGET_UNAVAILABLE", reason="Sisa anggaran risiko belum tersedia")
                return 0.0
            if available_budget_usc <= 0:
                details.update(code="RISK_BUDGET_EXHAUSTED", reason="Sisa anggaran risiko telah habis",
                               available_budget_usc=available_budget_usc)
                return 0.0
            hard_cap = min(hard_cap, available_budget_usc)
        risk_pct, risk_tier = determine_risk_tier(setup_context, dyn_cfg)
        raw_ai_risk = setup.get("ai_risk_pct") if isinstance(setup, dict) else None
        ai_risk = None
        if raw_ai_risk is not None and not isinstance(raw_ai_risk, bool):
            try:
                ai_risk = float(raw_ai_risk)
            except (TypeError, ValueError):
                pass
        if ai_risk is not None and math.isfinite(ai_risk) and ai_risk > 0:
            cap_pct = float(dyn_cfg.get("risk_pct", 2.0))
            risk_pct = max(min(0.1, cap_pct), min(ai_risk, cap_pct))
            if setup.get("quality"):
                risk_tier = f"Quality {setup['quality']} ({risk_pct:.1f}%)"
            details["ai_risk_pct"] = ai_risk

        raw_min = dyn_cfg.get("min_risk_usc")
        min_risk = float(10.0 if raw_min is None else raw_min)
        if not all(math.isfinite(v) and v > 0 for v in (risk_pct, min_risk, equity)):
            raise ValueError("Invalid equity or dynamic risk configuration")
        target_risk = min(hard_cap, max(min_risk, equity * risk_pct / 100))
        if dyn_cfg.get("hard_risk_pct_cap"):
            target_risk = min(target_risk, equity_risk_cap(dyn_cfg, equity, risk_pct))
            hard_cap = target_risk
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


