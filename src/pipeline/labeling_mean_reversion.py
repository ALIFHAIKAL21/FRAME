"""
XAU_DEEP_SNIPER - Mean-Reversion Triple Barrier Labeling Engine
================================================================
Menghasilkan target label diskrit khusus untuk model Range/Scalper Expert:
- Class 0: NEUTRAL / HOLD (Bukan peluang mean-reversion berkualitas net-of-cost)
- Class 1: MR_BUY (Rebound bullish dari batas bawah range menuju mean)
- Class 2: MR_SELL (Rebound bearish dari batas atas range menuju mean)

Prinsip Kausal & Biaya Nyata (Net-of-Cost):
- Spread: 3.5 pips ($0.35)
- Slippage: 1.0 pip ($0.10)
- Komisi: $7.00 per lot ($0.07 / 0.01 lot)
- Total friction: $0.52 per trade
- Horizon Time Barrier: 8 bars M30 (4 jam)
- Worst-Case Intra-Bar: SL didahulukan jika bar menyentuh TP dan SL bersamaan.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple

SPREAD_PIPS = 3.5
SLIPPAGE_PIPS = 1.0
TOTAL_FRICTION = 0.52  # Spread $0.35 + Slip $0.10 + Komisi $0.07

def generate_mean_reversion_labels(
    df: pd.DataFrame,
    horizon_bars: int = 8,
    tp_atr_mult: float = 0.85,
    sl_atr_mult: float = 1.00,
    verbose: bool = True
) -> pd.Series:
    """
    Simulasi Triple Barrier kausal khusus Mean Reversion di pasar Rangebound.
    """
    n = len(df)
    labels = np.zeros(n, dtype=np.int64)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    
    # ATR(14)
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    period = 14
    atr = np.zeros(n)
    atr[:period] = np.mean(tr[:period])
    mult = 2.0 / (period + 1)
    for i in range(period, n):
        atr[i] = tr[i] * mult + atr[i - 1] * (1 - mult)

    smi_val = df["smi_val"].values if "smi_val" in df.columns else np.zeros(n)
    smi_rev = df["smi_reversal_zone"].values if "smi_reversal_zone" in df.columns else np.zeros(n)
    val_regime = df["valuation_regime"].values if "valuation_regime" in df.columns else np.zeros(n)

    # News blackout & Friday filters
    is_news = df["is_news_blackout"].values if "is_news_blackout" in df.columns else np.zeros(n, dtype=bool)
    dt_series = pd.to_datetime(df["timestamp_utc"], utc=True).dt
    dows = dt_series.dayofweek.values
    hours = dt_series.hour.values

    # Scan setiap bar t untuk mengecek apakah ada setup Mean Reversion
    for t in range(n - horizon_bars - 1):
        # Filter kalender
        if is_news[t] or (dows[t] == 4 and hours[t] >= 18):
            continue

        c_price = closes[t]
        atr_val = atr[t]
        if atr_val < 3.0:  # Hindari flat spread trap
            continue

        # Cek kondisi boundary ekstrim
        # Setup BUY: SMI oversold / reversal zone bullish / valuation discount
        is_buy_setup = (smi_val[t] <= -0.20 or smi_rev[t] == 1 or val_regime[t] <= -0.30)
        # Setup SELL: SMI overbought / reversal zone bearish / valuation premium
        is_sell_setup = (smi_val[t] >= 0.20 or smi_rev[t] == -1 or val_regime[t] >= 0.30)

        # -------------------------------------------------------------
        # EVALUASI SETUP BUY (Masuk pada Open bar t+1 + Spread + Slip)
        # -------------------------------------------------------------
        if is_buy_setup and not is_sell_setup:
            entry_price = opens[t + 1] + (SPREAD_PIPS + SLIPPAGE_PIPS) * 0.10
            tp_dist = max(1.20, atr_val * tp_atr_mult)
            sl_dist = max(1.50, atr_val * sl_atr_mult)

            tp_price = entry_price + tp_dist
            sl_price = entry_price - sl_dist

            hit_tp = False
            hit_sl = False

            for k in range(1, horizon_bars + 1):
                idx = t + 1 + k
                bar_h = highs[idx]
                bar_l = lows[idx]

                # Pessimistic collision check: SL dulu
                if bar_l <= sl_price:
                    hit_sl = True
                    break
                if bar_h >= tp_price:
                    hit_tp = True
                    break

            if hit_tp and not hit_sl:
                # Verifikasi profit bersih setelah gesekan
                net_usd_gain = (tp_price - entry_price) - TOTAL_FRICTION
                if net_usd_gain > 0.50:
                    labels[t] = 1  # MR_BUY

        # -------------------------------------------------------------
        # EVALUASI SETUP SELL (Masuk pada Open bar t+1 - Slip)
        # -------------------------------------------------------------
        elif is_sell_setup and not is_buy_setup:
            entry_price = opens[t + 1] - (SLIPPAGE_PIPS * 0.10)
            tp_dist = max(1.20, atr_val * tp_atr_mult)
            sl_dist = max(1.50, atr_val * sl_atr_mult)

            tp_price = entry_price - tp_dist
            sl_price = entry_price + sl_dist + (SPREAD_PIPS * 0.10)

            hit_tp = False
            hit_sl = False

            for k in range(1, horizon_bars + 1):
                idx = t + 1 + k
                bar_h = highs[idx] + (SPREAD_PIPS * 0.10)
                bar_l = lows[idx]

                # Pessimistic collision check: SL dulu
                if bar_h >= sl_price:
                    hit_sl = True
                    break
                if bar_l <= tp_price:
                    hit_tp = True
                    break

            if hit_tp and not hit_sl:
                net_usd_gain = (entry_price - tp_price) - TOTAL_FRICTION
                if net_usd_gain > 0.50:
                    labels[t] = 2  # MR_SELL

    if verbose:
        n_buy = int((labels == 1).sum())
        n_sell = int((labels == 2).sum())
        n_hold = int((labels == 0).sum())
        print(f"[LABELING MR] Total Bars: {n:,}")
        print(f"  - MR_BUY  (Class 1): {n_buy:6,} bars ({n_buy / n * 100:.2f}%)")
        print(f"  - MR_SELL (Class 2): {n_sell:6,} bars ({n_sell / n * 100:.2f}%)")
        print(f"  - NEUTRAL (Class 0): {n_hold:6,} bars ({n_hold / n * 100:.2f}%)")

    return pd.Series(labels, index=df.index, name="mr_action")
