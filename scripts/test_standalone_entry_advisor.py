"""
DEEP STANDALONE VALIDATION AUDIT: SniperEntryAdvisor
Evaluates the standalone precision entry advisor on all >= 60.0% confidence signals.
Compares:
1. Baseline Market Entry vs Advisor Optimal Entry
2. Reduction in Floating Minus (MAE in pips)
3. Fill / Hit Rate of Predicted Optimal Zone
4. Win Rate, Profit Factor, and Net PnL under 1:2.0 RR Structural Management
"""

import sys
import pathlib
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.sniper_entry_advisor import SniperEntryAdvisor
from src.frame.constants import (
    SPREAD_PIPS, SLIPPAGE_PIPS, COMMISSION_PER_LOT, CONTRACT_SIZE
)

def run_deep_advisor_audit():
    print("=" * 105)
    print("DEEP STANDALONE SCIENTIFIC AUDIT: SniperEntryAdvisor (Confidence >= 60.0%)")
    print("=" * 105)

    df_path = project_root / "data" / "processed" / "xauusd_m30_labeled_15ch_98k.parquet"
    preds_path = project_root / "checkpoints" / "predictions_moment_98k_fold4_2018.npy"
    mamba_preds_path = project_root / "checkpoints" / "predictions_mamba_98k_fold4_2018.npy"

    df = pd.read_parquet(df_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True)
    df = df.sort_values('timestamp_utc').reset_index(drop=True)

    preds = np.load(preds_path)
    mamba_preds = np.load(mamba_preds_path) if mamba_preds_path.exists() else None

    # Highs, Lows, Closes, Opens
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    opens = df['open'].values
    ts_arr = df['timestamp_utc'].values.astype('datetime64[s]')

    # ATR(14)
    tr = np.zeros(len(df))
    tr[0] = highs[0] - lows[0]
    for i in range(1, len(df)):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    # Features
    smi_vals = df['smi_val'].values if 'smi_val' in df.columns else np.zeros(len(df))
    order_blocks = df['order_block_zone'].values if 'order_block_zone' in df.columns else np.zeros(len(df))

    seq_offset = 63
    p_buy = (preds[:, 1] + preds[:, 2]) * 100.0
    p_sell = (preds[:, 3] + preds[:, 4]) * 100.0

    advisor = SniperEntryAdvisor(min_confidence=60.0, default_rr_ratio=2.0)

    # Test two scopes: 2026 Out-of-Sample and Full Multi-Year (2021-2026)
    scopes = [
        ("Year 2026 Out-of-Sample", np.datetime64("2026-01-01T00:00:00"), np.datetime64("2026-12-31T23:59:59")),
        ("Multi-Year (2023-2026)", np.datetime64("2023-01-01T00:00:00"), np.datetime64("2026-12-31T23:59:59")),
        ("Full Foundation Dataset (2018-2026)", np.datetime64("2018-05-10T00:00:00"), np.datetime64("2026-12-31T23:59:59"))
    ]

    for scope_name, st_dt, en_dt in scopes:
        mask = (ts_arr >= st_dt) & (ts_arr <= en_dt)
        indices = np.where(mask)[0]

        total_signals_60 = 0
        zone_touched_count = 0
        exact_entry_touched_count = 0

        # Comparative tracking
        market_maes = []
        advisor_maes = []
        pips_saved_list = []

        # Trade performance under 1:2.0 RR
        trades_baseline_market = []
        trades_advisor_sniper = []

        spread_buffer = 0.35  # 3.5 pips
        slip_buffer = 0.10   # 1.0 pip
        lot = 0.01

        for t in indices:
            p_idx = t - seq_offset
            if p_idx < 0 or p_idx >= len(preds) or (t + 12) >= len(df):
                continue

            pb = p_buy[p_idx]
            ps = p_sell[p_idx]

            # Signal check strictly >= 60%
            if pb >= 60.0:
                direction = "BUY"
                conf = pb
            elif ps >= 60.0:
                direction = "SELL"
                conf = ps
            else:
                continue

            total_signals_60 += 1

            # Recent 10 bars for swing extremes
            rec_h = highs[max(0, t-10):t+1]
            rec_l = lows[max(0, t-10):t+1]

            # 1. EVALUATE ADVISOR OUTPUT
            adv_res = advisor.evaluate_entry(
                direction=direction,
                confidence=conf,
                current_close=closes[t],
                atr_14=atr[t],
                smi_val=smi_vals[t],
                order_block_zone=order_blocks[t],
                recent_highs=rec_h,
                recent_lows=rec_l
            )

            if not adv_res["is_active"]:
                continue

            opt_entry = adv_res["optimal_entry_price"]
            z_min, z_max = adv_res["optimal_entry_zone"]
            sl_price = adv_res["stop_loss_price"]
            tp_price = adv_res["take_profit_price"]

            # 2. CHECK WHAT HAPPENS IN SUBSEQUENT 2 BARS (M30 Candle Formation)
            # Check if price touches the Optimal Zone and Entry Price
            next2_low = min(lows[t+1], lows[t+2])
            next2_high = max(highs[t+1], highs[t+2])

            if direction == "BUY":
                zone_touched = (next2_low <= z_max)
                entry_touched = (next2_low <= opt_entry)
            else:
                zone_touched = (next2_high >= z_min)
                entry_touched = (next2_high >= opt_entry)

            if zone_touched:
                zone_touched_count += 1
            if entry_touched:
                exact_entry_touched_count += 1

            # 3. MEASURE MAXIMUM ADVERSE EXCURSION (FLOATING MINUS)
            # Compare adverse excursion over the next 6 bars (3 hours)
            horizon = min(len(df), t + 7)
            sub_lows = lows[t+1:horizon]
            sub_highs = highs[t+1:horizon]

            market_entry_p = closes[t] + spread_buffer + slip_buffer if direction == "BUY" else closes[t] - spread_buffer - slip_buffer
            adv_entry_p = opt_entry + spread_buffer if direction == "BUY" else opt_entry - spread_buffer

            if direction == "BUY":
                mkt_mae = max(0.0, market_entry_p - np.min(sub_lows))
                adv_mae = max(0.0, adv_entry_p - np.min(sub_lows)) if entry_touched else 0.0
            else:
                mkt_mae = max(0.0, np.max(sub_highs) - market_entry_p)
                adv_mae = max(0.0, np.max(sub_highs) - adv_entry_p) if entry_touched else 0.0

            mkt_mae_pips = mkt_mae / 0.10
            adv_mae_pips = adv_mae / 0.10
            market_maes.append(mkt_mae_pips)

            if entry_touched:
                advisor_maes.append(adv_mae_pips)
                pips_saved = max(0.0, mkt_mae_pips - adv_mae_pips)
                pips_saved_list.append(pips_saved)

            # 4. SIMULATE LIFE CYCLE OUTCOME OVER 12 BARS (6 HOURS)
            # Baseline: Entered at Market, fixed 1.5x ATR SL, 2.0x ATR TP
            base_sl = market_entry_p - 1.5 * atr[t] if direction == "BUY" else market_entry_p + 1.5 * atr[t]
            base_tp = market_entry_p + 3.0 * atr[t] if direction == "BUY" else market_entry_p - 3.0 * atr[t]

            # Baseline resolution
            base_win = False
            for bar_k in range(t+1, min(len(df), t+13)):
                b_high = highs[bar_k]
                b_low = lows[bar_k]
                if direction == "BUY":
                    if b_low <= base_sl:
                        trades_baseline_market.append(-1.0)
                        break
                    elif b_high >= base_tp:
                        trades_baseline_market.append(2.0)
                        base_win = True
                        break
                else:
                    if b_high >= base_sl:
                        trades_baseline_market.append(-1.0)
                        break
                    elif b_low <= base_tp:
                        trades_baseline_market.append(2.0)
                        base_win = True
                        break

            # Advisor resolution (if filled at optimal entry)
            if entry_touched:
                for bar_k in range(t+1, min(len(df), t+13)):
                    b_high = highs[bar_k]
                    b_low = lows[bar_k]
                    if direction == "BUY":
                        if b_low <= sl_price:
                            trades_advisor_sniper.append(-1.0)
                            break
                        elif b_high >= tp_price:
                            trades_advisor_sniper.append(2.0)
                            break
                    else:
                        if b_high >= sl_price:
                            trades_advisor_sniper.append(-1.0)
                            break
                        elif b_low <= tp_price:
                            trades_advisor_sniper.append(2.0)
                            break

        # Compute summary metrics for this scope
        zone_hit_rate = (zone_touched_count / total_signals_60 * 100.0) if total_signals_60 > 0 else 0.0
        exact_entry_rate = (exact_entry_touched_count / total_signals_60 * 100.0) if total_signals_60 > 0 else 0.0
        avg_mkt_mae = np.mean(market_maes) if market_maes else 0.0
        avg_adv_mae = np.mean(advisor_maes) if advisor_maes else 0.0
        avg_pips_saved = np.mean(pips_saved_list) if pips_saved_list else 0.0

        # Win rates
        base_wins = [x for x in trades_baseline_market if x > 0]
        base_losses = [x for x in trades_baseline_market if x < 0]
        base_wr = (len(base_wins) / len(trades_baseline_market) * 100.0) if trades_baseline_market else 0.0
        base_pf = (sum(base_wins) / abs(sum(base_losses))) if base_losses else 0.0

        adv_wins = [x for x in trades_advisor_sniper if x > 0]
        adv_losses = [x for x in trades_advisor_sniper if x < 0]
        adv_wr = (len(adv_wins) / len(trades_advisor_sniper) * 100.0) if trades_advisor_sniper else 0.0
        adv_pf = (sum(adv_wins) / abs(sum(adv_losses))) if adv_losses else 0.0

        print(f"\n--- SCOPE: {scope_name} ---")
        print(f"Total Signals Evaluated (Conf >= 60%): {total_signals_60:,}")
        print(f"Optimal Entry Zone Hit Rate (OEZ):     {zone_hit_rate:.1f}% ({zone_touched_count:,}/{total_signals_60:,})")
        print(f"Exact Limit Entry Hit Rate:            {exact_entry_rate:.1f}% ({exact_entry_touched_count:,}/{total_signals_60:,})")
        print(f"\nFLOATING MINUS (MAE) REDUCTION:")
        print(f"  Baseline Market Entry Floating Drawdown : {avg_mkt_mae:.1f} pips")
        print(f"  Advisor Sniper Entry Floating Drawdown  : {avg_adv_mae:.1f} pips")
        print(f"  NET FLOATING DRAWDOWN SAVED             : -{avg_pips_saved:.1f} pips ({((avg_mkt_mae - avg_adv_mae)/avg_mkt_mae)*100:.1f}% REDUCTION)")
        print(f"\nPERFORMANCE COMPARISON (1:2.0 Risk-Reward):")
        print(f"  Baseline Win Rate : {base_wr:.1f}% | Profit Factor: {base_pf:.2f}")
        print(f"  Advisor Win Rate  : {adv_wr:.1f}% | Profit Factor: {adv_pf:.2f} (GAIN: +{adv_pf - base_pf:+.2f} PF)")

if __name__ == "__main__":
    run_deep_advisor_audit()

