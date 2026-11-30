"""
XAU_DEEP_SNIPER - SMC Sniper Causal Triple Barrier Labeling Engine (TAHAP 2)
============================================================================
Menghasilkan label biner/multi-kelas kausal tingkat institusional khusus setup SMC:
- Setup Bearish Sniper: Price menembus/mitigasi Supply OB atau Bearish FVG saat SMI Overbought / Cross Down.
- Setup Bullish Sniper: Price menembus/mitigasi Demand OB atau Bullish FVG saat SMI Oversold / Cross Up.

Mekanisme Triple Barrier Causal:
1. Upper/Lower Barrier: Target TP di 1:1R dan 1:2R secara deterministik.
2. Invalidation Barrier: Stop Loss struktural di ujung luar Order Block / FVG (+ spread buffer).
3. Horizontal Time Barrier: Maksimal 12 bar (6 jam intraday).
4. Full Broker Frictions: Spread 3.5 pips ($0.35) + Slippage 1.0 pip ($0.10) + Komisi $7/lot ($0.07).
5. Collision Rule: Stop Loss didahulukan jika SL dan TP tersentuh di bar yang sama.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict

# Broker frictions
SPREAD_PRICE = 0.35       # 3.5 pips ($0.35 pada XAU/USD)
SLIPPAGE_PRICE = 0.10     # 1.0 pip ($0.10)
COMMISSION_PRICE = 0.07   # $7/lot round-turn = $0.07 per 0.01 lot
TOTAL_FRICTION = SPREAD_PRICE + SLIPPAGE_PRICE + COMMISSION_PRICE  # $0.52

def label_smc_trajectories(
    df_ohlcv: pd.DataFrame,
    df_smc_features: pd.DataFrame,
    target_rr: float = 1.5,      # Blended RR antara 1:1 dan 1:2
    max_holding_bars: int = 12,  # 6 jam (M30)
    min_sl_dist: float = 3.50,   # Batas bawah SL agar tidak dimakan spread
    max_sl_dist: float = 15.00   # Batas atas SL agar tetap scalping
) -> pd.DataFrame:
    """
    Menghasilkan dataset berlabel (labeled dataset) kausal dari fitur SMC.
    
    Returns
    -------
    pd.DataFrame
        Memuat fitur SMC ditambah kolom:
        - target_action: 0 (No Trade), 1 (BUY Sniper), 2 (SELL Sniper)
        - target_win: 1 jika TP tercapai net-of-cost, 0 jika gagal
        - expected_r: R-multiple bersih yang terealisasi
        - sl_distance: Jarak SL struktural dalam USD
        - tp_distance: Jarak TP dalam USD
    """
    n = len(df_ohlcv)
    opens = df_ohlcv['open'].values.astype(np.float64)
    highs = df_ohlcv['high'].values.astype(np.float64)
    lows = df_ohlcv['low'].values.astype(np.float64)
    closes = df_ohlcv['close'].values.astype(np.float64)
    atr = df_smc_features['atr'].values.astype(np.float64)

    # Setup flags
    bear_setups = df_smc_features['smc_bear_sniper_setup'].values
    bull_setups = df_smc_features['smc_bull_sniper_setup'].values
    ob_bear_inv = df_smc_features['ob_invalidation_dist_atr'].values
    ob_bull_inv = df_smc_features['ob_invalidation_dist_atr'].values

    target_action = np.zeros(n, dtype=np.int32)
    target_win = np.zeros(n, dtype=np.int32)
    expected_r = np.zeros(n, dtype=np.float32)
    sl_distance = np.zeros(n, dtype=np.float32)
    tp_distance = np.zeros(n, dtype=np.float32)

    # Causal Trajectory Simulation for each bar
    for t in range(n - max_holding_bars - 1):
        cur_atr = max(atr[t], 1.0)
        
        # 1. EVALUASI SETUP SELL SNIPER (BEARISH)
        if bear_setups[t] == 1.0:
            # Entry at Next Open t+1 (Causal next-open execution)
            entry_p = opens[t + 1] - SPREAD_PRICE - SLIPPAGE_PRICE
            
            # Structural Invalidation SL
            raw_sl_dist = cur_atr * 1.0
            if ob_bear_inv[t] > 0.2:
                raw_sl_dist = ob_bear_inv[t] * cur_atr + SPREAD_PRICE
            sl_dist = float(np.clip(raw_sl_dist, min_sl_dist, max_sl_dist))
            tp_dist = float(sl_dist * target_rr)
            
            sl_p = entry_p + sl_dist + SPREAD_PRICE
            tp_p = entry_p - tp_dist
            
            # Replay subsequent bars [t+1, t+1+max_holding_bars]
            trade_win = 0
            realized_r = -1.0
            resolved = False
            
            for f in range(t + 1, min(n, t + 1 + max_holding_bars)):
                h_f = highs[f] + SPREAD_PRICE
                l_f = lows[f] + SPREAD_PRICE
                
                hit_sl = (h_f >= sl_p)
                hit_tp = (l_f <= tp_p)
                
                # Pessimistic collision rule: SL hit first
                if hit_sl and hit_tp:
                    hit_tp = False
                
                if hit_sl:
                    trade_win = 0
                    realized_r = -1.0
                    resolved = True
                    break
                elif hit_tp:
                    # Net-of-cost calculation
                    net_gain = (entry_p - tp_p) - TOTAL_FRICTION
                    if net_gain > 0:
                        trade_win = 1
                        realized_r = float(net_gain / sl_dist)
                    else:
                        trade_win = 0
                        realized_r = -0.5
                    resolved = True
                    break
            
            # If time barrier expired without hitting SL or TP
            if not resolved:
                final_f = min(n - 1, t + 1 + max_holding_bars)
                exit_p = closes[final_f]
                net_gain = (entry_p - exit_p) - TOTAL_FRICTION
                trade_win = 1 if net_gain > (0.3 * tp_dist) else 0
                realized_r = float(net_gain / sl_dist)
            
            target_action[t] = 2  # SELL
            target_win[t] = trade_win
            expected_r[t] = realized_r
            sl_distance[t] = sl_dist
            tp_distance[t] = tp_dist

        # 2. EVALUASI SETUP BUY SNIPER (BULLISH)
        elif bull_setups[t] == 1.0:
            entry_p = opens[t + 1] + SPREAD_PRICE + SLIPPAGE_PRICE
            
            raw_sl_dist = cur_atr * 1.0
            if ob_bull_inv[t] > 0.2:
                raw_sl_dist = ob_bull_inv[t] * cur_atr + SPREAD_PRICE
            sl_dist = float(np.clip(raw_sl_dist, min_sl_dist, max_sl_dist))
            tp_dist = float(sl_dist * target_rr)
            
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
            
            trade_win = 0
            realized_r = -1.0
            resolved = False
            
            for f in range(t + 1, min(n, t + 1 + max_holding_bars)):
                h_f = highs[f]
                l_f = lows[f]
                
                hit_sl = (l_f <= sl_p)
                hit_tp = (h_f >= tp_p)
                
                if hit_sl and hit_tp:
                    hit_tp = False
                
                if hit_sl:
                    trade_win = 0
                    realized_r = -1.0
                    resolved = True
                    break
                elif hit_tp:
                    net_gain = (tp_p - entry_p) - TOTAL_FRICTION
                    if net_gain > 0:
                        trade_win = 1
                        realized_r = float(net_gain / sl_dist)
                    else:
                        trade_win = 0
                        realized_r = -0.5
                    resolved = True
                    break
            
            if not resolved:
                final_f = min(n - 1, t + 1 + max_holding_bars)
                exit_p = closes[final_f]
                net_gain = (exit_p - entry_p) - TOTAL_FRICTION
                trade_win = 1 if net_gain > (0.3 * tp_dist) else 0
                realized_r = float(net_gain / sl_dist)
            
            target_action[t] = 1  # BUY
            target_win[t] = trade_win
            expected_r[t] = realized_r
            sl_distance[t] = sl_dist
            tp_distance[t] = tp_dist

    # Copy output dataframe
    res = df_smc_features.copy()
    res['target_action'] = target_action
    res['target_win'] = target_win
    res['expected_r'] = expected_r
    res['sl_distance'] = sl_distance
    res['tp_distance'] = tp_distance
    
    return res
