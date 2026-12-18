import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta
import pandas as pd

from sal_trade.mt5_client import ensure_mt5_connected, get_ohlcv, get_multi_timeframe_ohlcv, load_config
from sal_trade import retest
from sal_trade.strategy import evaluate_market_setup, populate_indicators, calculate_multi_tf_matrix


def run_diagnostic():
    if not ensure_mt5_connected():
        print("ERROR: Cannot connect to MT5")
        return
    try:
        _run_diagnostic()
    finally:
        mt5.shutdown()


def _run_diagnostic():
    acc = mt5.account_info()
    if acc is None:
        print(f"ERROR: MT5 account info unavailable: {mt5.last_error()}")
        return
    print("=" * 70)
    print(f"ACCOUNT STATUS: Login {acc.login} ({acc.company})")
    print(f"Balance: {acc.balance} {acc.currency} | Equity: {acc.equity} | Margin Free: {acc.margin_free}")
    print("=" * 70)

    # 1. Open positions
    positions = mt5.positions_get()
    print(f"\n[1] OPEN POSITIONS: {len(positions) if positions else 0}")
    if positions:
        for p in positions:
            t_open = datetime.fromtimestamp(p.time, tz=timezone.utc)
            dir_str = "BUY" if p.type == 0 else "SELL"
            print(f"  #{p.ticket} {p.symbol} {dir_str} vol={p.volume} open={p.price_open} sl={p.sl} tp={p.tp} profit={p.profit} USC")
            print(f"      Opened at: {t_open.strftime('%Y-%m-%d %H:%M:%S UTC')} (Age: {(datetime.now(timezone.utc) - t_open).total_seconds()/60:.1f} mins)")
            print(f"      Comment: {p.comment}")

    # 2. Deals in last 6 hours
    now = datetime.now(timezone.utc)
    from_time = now - timedelta(hours=6)
    deals = mt5.history_deals_get(from_time, now + timedelta(seconds=60))
    print(f"\n[2] DEALS IN LAST 6 HOURS: {len(deals) if deals else 0}")
    if deals:
        for d in deals[-10:]:
            d_time = datetime.fromtimestamp(d.time, tz=timezone.utc)
            d_type = {0: "BUY", 1: "SELL"}.get(d.type, f"TYPE_{d.type}")
            entry_type = {0: "IN (OPEN)", 1: "OUT (CLOSE)"}.get(d.entry, f"ENTRY_{d.entry}")
            print(f"  #{d.ticket} {d.symbol:<8} {entry_type:<12} {d_type:<6} vol={d.volume} price={d.price} profit={d.profit:+6.2f} {acc.currency} [{d_time.strftime('%H:%M:%S')}] comment='{d.comment}'")

    # 3. Deep Market Condition Analysis for all watched symbols (live parity: closed bars & full counts)
    cfg = load_config()  # absolute path; works from any working directory
    thresh = float(cfg.get("confluence_threshold_pct", 65.0))

    symbols = cfg.get("watched_symbols", [])
    tf = cfg.get("timeframe", "1m")
    is_v4_swing = cfg.get("strategy_mode") == "swing_donchian"
    is_quant_trend = cfg.get("strategy_mode") == "quant_trend"
    print("\n" + "=" * 70)
    print(f"[3] DEEP SCAN ACROSS ALL {len(symbols)} SYMBOLS (mode={cfg.get('strategy_mode', 'legacy')}, tf={tf})")
    print("=" * 70)

    for sym in symbols:
        df = get_ohlcv(sym, tf, 250, closed_only=True)
        if df is None or len(df) < 55:
            print(f"{sym:<10} | Insufficient {tf} data")
            continue

        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        spread = (tick.ask - tick.bid) if tick else 0.0001
        digits = info.digits if info else 2

        if is_v4_swing:
            multi_dfs = get_multi_timeframe_ohlcv(sym, timeframes=["1d"], closed_only=True)
            setup = evaluate_market_setup(sym, df, spread_price=spread, digits=digits,
                                          multi_tf_dfs=multi_dfs, config=cfg)
            candle_time = pd.to_datetime(df["date"].iloc[-1])
            print(f"\n--- {sym} (Latest {tf.upper()} Bar: {candle_time.strftime('%Y-%m-%d %H:%M UTC')}, Spread: {spread:.{digits}f}) ---")
            print(f"  Close: {df['close'].iloc[-1]} | D1 Bias: {setup.get('htf_bias')} | Donchian: [{setup.get('dc_low')} .. {setup.get('dc_high')}]")
            print(f"  Final Evaluation: has_setup={setup.get('has_setup')} | direction={setup.get('direction')} | reason: {setup.get('reason')}")
            continue

        if is_quant_trend:
            multi_dfs = get_multi_timeframe_ohlcv(sym, timeframes=retest.timeframes(cfg), closed_only=True)
            setup = evaluate_market_setup(
                sym, df, spread_price=spread, digits=digits,
                multi_tf_dfs=multi_dfs, config=cfg, run_ai_filter=False, as_of=pd.Timestamp.now(tz="UTC"),
            )
            candle_time = pd.to_datetime(df["date"].iloc[-1])
            print(f"\n--- {sym} (Latest {tf.upper()} Bar: {candle_time.strftime('%Y-%m-%d %H:%M UTC')}, Spread: {spread:.{digits}f}) ---")
            print(
                f"  Close: {setup.get('close', df['close'].iloc[-1])} | "
                f"Regime: {setup.get('regime')} | Trend Strength: {setup.get('trend_strength')} | "
                f"RVOL: {setup.get('rvol', setup.get('volume_ratio'))}"
            )
            print(
                f"  EMA20/50: {setup.get('ema_20')} / {setup.get('ema_50')} | "
                f"RSI: {setup.get('rsi')} | ATR: {setup.get('atr')}"
            )
            print(
                f"  Final Evaluation: has_setup={setup.get('has_setup')} | "
                f"direction={setup.get('direction')} | reason: {setup.get('reason')}"
            )
            continue

        df_1m = df
        multi_dfs = get_multi_timeframe_ohlcv(sym, closed_only=True)

        df_ind = populate_indicators(df_1m)
        last = df_ind.iloc[-1]
        prev = df_ind.iloc[-2]

        close = float(last["close"])
        ema9 = float(last["ema_9"])
        ema21 = float(last["ema_21"])
        ema50 = float(last["ema_50"])
        ema200 = float(last["ema_200"])
        rsi = float(last["rsi"])
        high20 = float(prev["high_20"])
        low20 = float(prev["low_20"])

        setup = evaluate_market_setup(sym, df_1m, spread_price=spread, digits=digits,
                                      df_htf=multi_dfs.get("15m"), multi_tf_dfs=multi_dfs,
                                      confluence_threshold_pct=thresh, config=cfg)

        # Distance to breakout / breakdown
        dist_to_high = high20 - close
        dist_to_low = close - low20
        high_diff_pct = (dist_to_high / close) * 100
        low_diff_pct = (dist_to_low / close) * 100

        # Multi TF Scores for both BUY and SELL
        multi_buy = calculate_multi_tf_matrix(multi_dfs, "BUY", threshold_pct=thresh)
        multi_sell = calculate_multi_tf_matrix(multi_dfs, "SELL", threshold_pct=thresh)

        is_bull_m1 = (close > ema50) and (ema9 >= ema21) and (close >= ema200)
        is_bear_m1 = (close < ema50) and (ema9 <= ema21) and (close <= ema200)

        candle_time = pd.to_datetime(last["date"])

        print(f"\n--- {sym} (Latest M1 Bar: {candle_time.strftime('%H:%M:%S UTC')}, Spread: {spread:.{digits}f}) ---")
        print(f"  Price: {close} | M1 Trend: {'BULLISH' if is_bull_m1 else ('BEARISH' if is_bear_m1 else 'SIDEWAYS/CHOPPY')}")
        print(f"  EMAs: EMA9={ema9:.{digits}f}, EMA21={ema21:.{digits}f}, EMA50={ema50:.{digits}f}, EMA200={ema200:.{digits}f}")
        print(f"  RSI: {rsi:.1f} | Prev RSI: {float(prev['rsi']):.1f}")
        print(f"  Breakout Levels: High20={high20} (Need +{dist_to_high:.{digits}f} / +{high_diff_pct:.3f}% to break)")
        print(f"                   Low20={low20} (Need -{dist_to_low:.{digits}f} / -{low_diff_pct:.3f}% to break)")
        print("  Multi-TF Matrix Confluence:")
        print(f"    - BUY Score:  {multi_buy['confluence_score_pct']:.1f}% (Passes: {multi_buy['passes_threshold']})")
        print(f"    - SELL Score: {multi_sell['confluence_score_pct']:.1f}% (Passes: {multi_sell['passes_threshold']})")
        print(f"  Final Evaluation Result: has_setup={setup.get('has_setup')} | reason: {setup.get('reason')}")

if __name__ == "__main__":
    run_diagnostic()
