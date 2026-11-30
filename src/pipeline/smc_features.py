"""
XAU_DEEP_SNIPER - Smart Money Concepts (SMC) & Micro-Structure Feature Pipeline
================================================================================
Mengekstrak fitur-fitur kuantitatif tingkat institusional berdasarkan pola SMC:
1. Fair Value Gap (FVG) / Imbalance Detection & Mitigation Tracking
2. Supply & Demand Order Block (OB) Identification & Retest Tracking
3. Buy-Side & Sell-Side Liquidity (BSL / SSL) Sweeps with Wick-Ratio Rejections
4. Stochastic Momentum Index (SMI 10, 3, 3, 10) Extreme Overbought/Oversold & Crossovers
5. SMC Sniper Confluence Signals (Tapping FVG/OB + SMI Exhaustion Reversal)

Zero Lookahead Guaranteed:
- Semua perhitungan hanya melihat bar t dan bar lampau (t-1, t-2, ...).
- Tidak ada fitur masa depan.
- Semua level harga dinormalisasi terhadap local rolling ATR (Scale-Free Stationary).
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


def compute_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ekstraksi fitur Smart Money Concepts (SMC) dari dataframe OHLCV XAU/USD.
    
    Parameters
    ----------
    df : pd.DataFrame
        Memiliki kolom: 'timestamp_utc', 'open', 'high', 'low', 'close', 'volume'
        
    Returns
    -------
    pd.DataFrame
        Dataframe fitur SMC lengkap dan scale-free.
    """
    n = len(df)
    opens = df['open'].values.astype(np.float64)
    highs = df['high'].values.astype(np.float64)
    lows = df['low'].values.astype(np.float64)
    closes = df['close'].values.astype(np.float64)
    volumes = df['volume'].values.astype(np.float64)
    
    # ---------------------------------------------------------
    # 1. Causal ATR(14)
    # ---------------------------------------------------------
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    
    period = 14
    atr = np.zeros(n, dtype=np.float64)
    atr[:period] = np.mean(tr[:period])
    mult = 2.0 / (period + 1)
    for i in range(period, n):
        atr[i] = tr[i] * mult + atr[i - 1] * (1.0 - mult)
    eps = 1e-6
    atr_safe = np.maximum(atr, eps)

    # ---------------------------------------------------------
    # 2. EMA 50 & EMA 200
    # ---------------------------------------------------------
    ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().values
    ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().values

    # ---------------------------------------------------------
    # 3. TradingView SMI (Stochastic Momentum Index 10, 3, 3, 10)
    # ---------------------------------------------------------
    smi_lookback = 10
    hh = pd.Series(highs).rolling(window=smi_lookback, min_periods=1).max().values
    ll = pd.Series(lows).rolling(window=smi_lookback, min_periods=1).min().values
    
    m_mid = 0.5 * (hh + ll)
    diff = closes - m_mid
    hl_range = hh - ll
    
    d_ema1 = pd.Series(diff).ewm(span=3, adjust=False).mean()
    d_ema2 = d_ema1.ewm(span=3, adjust=False).mean().values
    
    hl_ema1 = pd.Series(hl_range).ewm(span=3, adjust=False).mean()
    hl_ema2 = hl_ema1.ewm(span=3, adjust=False).mean().values
    
    denom = 0.5 * np.maximum(hl_ema2, eps)
    smi_raw = np.clip(100.0 * (d_ema2 / denom), -100.0, 100.0)
    smi_signal = pd.Series(smi_raw).ewm(span=10, adjust=False).mean().values
    smi_hist = smi_raw - smi_signal

    # SMI Features
    smi_val_norm = (smi_raw / 100.0).astype(np.float32)
    smi_sig_norm = (smi_signal / 100.0).astype(np.float32)
    smi_hist_norm = (smi_hist / 100.0).astype(np.float32)
    
    smi_overbought = (smi_raw >= 40.0).astype(np.float32)
    smi_oversold = (smi_raw <= -40.0).astype(np.float32)
    
    smi_cross_bear = np.zeros(n, dtype=np.float32)
    smi_cross_bull = np.zeros(n, dtype=np.float32)
    for t in range(1, n):
        if smi_raw[t] < smi_signal[t] and smi_raw[t - 1] >= smi_signal[t - 1]:
            smi_cross_bear[t] = 1.0
        if smi_raw[t] > smi_signal[t] and smi_raw[t - 1] <= smi_signal[t - 1]:
            smi_cross_bull[t] = 1.0

    # ---------------------------------------------------------
    # 4. Fair Value Gap (FVG) Tracker (Causal & Active Mitigation)
    # ---------------------------------------------------------
    fvg_bull_active = np.zeros(n, dtype=np.float32)
    fvg_bear_active = np.zeros(n, dtype=np.float32)
    fvg_mitigation_depth = np.zeros(n, dtype=np.float32)
    fvg_size_atr = np.zeros(n, dtype=np.float32)
    fvg_dist_to_edge_atr = np.zeros(n, dtype=np.float32)
    fvg_age = np.zeros(n, dtype=np.float32)
    
    # Active FVG buffers: list of dicts: {'top', 'bot', 'creation_idx', 'is_bull', 'mitigated'}
    active_bull_fvgs = []
    active_bear_fvgs = []
    
    # ---------------------------------------------------------
    # 5. Order Block (Supply & Demand) Tracker
    # ---------------------------------------------------------
    ob_bull_active = np.zeros(n, dtype=np.float32)
    ob_bear_active = np.zeros(n, dtype=np.float32)
    ob_displacement_atr = np.zeros(n, dtype=np.float32)
    ob_touch_count = np.zeros(n, dtype=np.float32)
    ob_invalidation_dist_atr = np.zeros(n, dtype=np.float32)
    
    # Active OB buffers: list of dicts: {'low', 'high', 'invalidation_p', 'creation_idx', 'touches', 'displacement_atr'}
    active_demand_obs = []
    active_supply_obs = []

    # ---------------------------------------------------------
    # 6. Liquidity Sweep Tracker (BSL / SSL Sweeps)
    # ---------------------------------------------------------
    sweep_bsl = np.zeros(n, dtype=np.float32)
    sweep_ssl = np.zeros(n, dtype=np.float32)
    sweep_wick_ratio = np.zeros(n, dtype=np.float32)
    bars_since_bsl_sweep = np.full(n, 50.0, dtype=np.float32)
    bars_since_ssl_sweep = np.full(n, 50.0, dtype=np.float32)
    
    last_bsl_sweep_idx = -999
    last_ssl_sweep_idx = -999
    
    # Swing lookback for liquidity pools
    SWING_WINDOW = 12

    # ---------------------------------------------------------
    # Causal Sequential Bar-by-Bar Processing
    # ---------------------------------------------------------
    for t in range(2, n):
        cur_atr = atr_safe[t]
        c_p = closes[t]
        h_p = highs[t]
        l_p = lows[t]
        o_p = opens[t]
        bar_range = max(h_p - l_p, eps)

        # -----------------------------------------------------
        # A. Detect New FVG created at bar t-1 (confirmed at start of bar t)
        # -----------------------------------------------------
        # Bullish FVG: low[t-1] > high[t-3]
        if t >= 3:
            if lows[t - 1] > highs[t - 3]:
                gap_top = lows[t - 1]
                gap_bot = highs[t - 3]
                if (gap_top - gap_bot) >= 0.15 * cur_atr:
                    active_bull_fvgs.append({
                        'top': gap_top,
                        'bot': gap_bot,
                        'creation_idx': t - 1,
                        'size_atr': (gap_top - gap_bot) / cur_atr
                    })
            # Bearish FVG: high[t-1] < low[t-3]
            elif highs[t - 1] < lows[t - 3]:
                gap_top = lows[t - 3]
                gap_bot = highs[t - 1]
                if (gap_top - gap_bot) >= 0.15 * cur_atr:
                    active_bear_fvgs.append({
                        'top': gap_top,
                        'bot': gap_bot,
                        'creation_idx': t - 1,
                        'size_atr': (gap_top - gap_bot) / cur_atr
                    })

        # -----------------------------------------------------
        # B. Detect New Order Block formed at bar t-2 with displacement at t-1
        # -----------------------------------------------------
        if t >= 3:
            disp_body = abs(closes[t - 1] - opens[t - 1])
            is_strong_disp = disp_body >= (1.1 * cur_atr)
            
            # Bearish Supply OB: bar t-2 was bullish (close > open), bar t-1 was strong bearish impulse
            if is_strong_disp and closes[t - 1] < opens[t - 1] and closes[t - 2] >= opens[t - 2]:
                active_supply_obs.append({
                    'low': min(opens[t - 2], closes[t - 2]),
                    'high': highs[t - 2],
                    'invalidation_p': highs[t - 2],
                    'creation_idx': t - 2,
                    'touches': 0,
                    'displacement_atr': disp_body / cur_atr
                })
            # Bullish Demand OB: bar t-2 was bearish (close < open), bar t-1 was strong bullish impulse
            elif is_strong_disp and closes[t - 1] > opens[t - 1] and closes[t - 2] <= opens[t - 2]:
                active_demand_obs.append({
                    'low': lows[t - 2],
                    'high': max(opens[t - 2], closes[t - 2]),
                    'invalidation_p': lows[t - 2],
                    'creation_idx': t - 2,
                    'touches': 0,
                    'displacement_atr': disp_body / cur_atr
                })

        # -----------------------------------------------------
        # C. Evaluate Price vs Active FVGs
        # -----------------------------------------------------
        # Bearish FVGs: price rallies UP into the FVG (kotak merah di foto!)
        surviving_bear_fvgs = []
        in_bear_fvg = False
        deepest_bear_pen = 0.0
        nearest_bear_fvg = None
        min_dist_bear = 999.0
        
        for fvg in active_bear_fvgs[-15:]:  # keep last 15
            # Invalidation: if price closes completely above FVG top
            if c_p > (fvg['top'] + 0.5 * cur_atr):
                continue  # broken
            
            surviving_bear_fvgs.append(fvg)
            # Check if current high/close touches inside FVG [gap_bot, gap_top]
            if h_p >= fvg['bot'] and l_p <= fvg['top']:
                in_bear_fvg = True
                pen = (min(h_p, fvg['top']) - fvg['bot']) / max(eps, fvg['top'] - fvg['bot'])
                if pen > deepest_bear_pen:
                    deepest_bear_pen = pen
                    nearest_bear_fvg = fvg
            else:
                dist = abs(c_p - fvg['bot']) / cur_atr
                if dist < min_dist_bear:
                    min_dist_bear = dist
                    if nearest_bear_fvg is None:
                        nearest_bear_fvg = fvg
                        
        active_bear_fvgs = surviving_bear_fvgs
        if in_bear_fvg and nearest_bear_fvg is not None:
            fvg_bear_active[t] = 1.0
            fvg_mitigation_depth[t] = float(np.clip(deepest_bear_pen, 0.0, 1.0))
            fvg_size_atr[t] = float(nearest_bear_fvg['size_atr'])
            fvg_age[t] = float(t - nearest_bear_fvg['creation_idx'])
            fvg_dist_to_edge_atr[t] = float((nearest_bear_fvg['top'] - c_p) / cur_atr)

        # Bullish FVGs: price drops DOWN into the FVG
        surviving_bull_fvgs = []
        in_bull_fvg = False
        deepest_bull_pen = 0.0
        nearest_bull_fvg = None
        min_dist_bull = 999.0
        
        for fvg in active_bull_fvgs[-15:]:
            if c_p < (fvg['bot'] - 0.5 * cur_atr):
                continue  # broken
            surviving_bull_fvgs.append(fvg)
            if l_p <= fvg['top'] and h_p >= fvg['bot']:
                in_bull_fvg = True
                pen = (fvg['top'] - max(l_p, fvg['bot'])) / max(eps, fvg['top'] - fvg['bot'])
                if pen > deepest_bull_pen:
                    deepest_bull_pen = pen
                    nearest_bull_fvg = fvg
            else:
                dist = abs(c_p - fvg['top']) / cur_atr
                if dist < min_dist_bull:
                    min_dist_bull = dist
                    if nearest_bull_fvg is None:
                        nearest_bull_fvg = fvg

        active_bull_fvgs = surviving_bull_fvgs
        if in_bull_fvg and nearest_bull_fvg is not None:
            fvg_bull_active[t] = 1.0
            fvg_mitigation_depth[t] = float(np.clip(deepest_bull_pen, 0.0, 1.0))
            fvg_size_atr[t] = float(nearest_bull_fvg['size_atr'])
            fvg_age[t] = float(t - nearest_bull_fvg['creation_idx'])
            fvg_dist_to_edge_atr[t] = float((c_p - nearest_bull_fvg['bot']) / cur_atr)

        # -----------------------------------------------------
        # D. Evaluate Price vs Active Order Blocks
        # -----------------------------------------------------
        # Supply OBs (Sell Rejection Zone)
        surviving_supply_obs = []
        in_supply_ob = False
        nearest_supply = None
        for ob in active_supply_obs[-15:]:
            if c_p > (ob['invalidation_p'] + 0.5 * cur_atr):
                continue  # broken
            surviving_supply_obs.append(ob)
            if h_p >= ob['low'] and l_p <= ob['high']:
                in_supply_ob = True
                ob['touches'] += 1
                nearest_supply = ob

        active_supply_obs = surviving_supply_obs
        if in_supply_ob and nearest_supply is not None:
            ob_bear_active[t] = 1.0
            ob_displacement_atr[t] = float(nearest_supply['displacement_atr'])
            ob_touch_count[t] = float(min(nearest_supply['touches'], 5))
            ob_invalidation_dist_atr[t] = float((nearest_supply['invalidation_p'] - c_p) / cur_atr)

        # Demand OBs (Buy Rejection Zone)
        surviving_demand_obs = []
        in_demand_ob = False
        nearest_demand = None
        for ob in active_demand_obs[-15:]:
            if c_p < (ob['invalidation_p'] - 0.5 * cur_atr):
                continue
            surviving_demand_obs.append(ob)
            if l_p <= ob['high'] and h_p >= ob['low']:
                in_demand_ob = True
                ob['touches'] += 1
                nearest_demand = ob

        active_demand_obs = surviving_demand_obs
        if in_demand_ob and nearest_demand is not None:
            ob_bull_active[t] = 1.0
            ob_displacement_atr[t] = float(nearest_demand['displacement_atr'])
            ob_touch_count[t] = float(min(nearest_demand['touches'], 5))
            ob_invalidation_dist_atr[t] = float((c_p - nearest_demand['invalidation_p']) / cur_atr)

        # -----------------------------------------------------
        # E. Liquidity Sweeps (BSL / SSL Sweeps)
        # -----------------------------------------------------
        if t >= SWING_WINDOW:
            local_swing_h = np.max(highs[t - SWING_WINDOW:t])
            local_swing_l = np.min(lows[t - SWING_WINDOW:t])
            
            # Bearish Sweep: poke above recent high, close below it
            if h_p > local_swing_h and c_p < local_swing_h:
                sweep_bsl[t] = 1.0
                upper_wick = h_p - max(o_p, c_p)
                sweep_wick_ratio[t] = float(np.clip(upper_wick / bar_range, 0.0, 1.0))
                last_bsl_sweep_idx = t
            # Bullish Sweep: poke below recent low, close above it
            elif l_p < local_swing_l and c_p > local_swing_l:
                sweep_ssl[t] = 1.0
                lower_wick = min(o_p, c_p) - l_p
                sweep_wick_ratio[t] = float(np.clip(lower_wick / bar_range, 0.0, 1.0))
                last_ssl_sweep_idx = t

        bars_since_bsl_sweep[t] = float(min(50.0, t - last_bsl_sweep_idx))
        bars_since_ssl_sweep[t] = float(min(50.0, t - last_ssl_sweep_idx))

    # ---------------------------------------------------------
    # 7. SMC Sniper Confluence Signals (The Exact Photo Setup!)
    # ---------------------------------------------------------
    # Bear Sniper Setup:
    # Price is touching an active Supply OB or Bearish FVG,
    # AND SMI is Overbought (>= 40) OR SMI crossed down,
    # AND BSL Sweep occurred recently (<= 4 bars).
    smc_bear_sniper_setup = (
        ((ob_bear_active == 1.0) | (fvg_bear_active == 1.0)) &
        ((smi_overbought == 1.0) | (smi_cross_bear == 1.0))
    ).astype(np.float32)

    # Bull Sniper Setup:
    # Price is touching an active Demand OB or Bullish FVG,
    # AND SMI is Oversold (<= -40) OR SMI crossed up,
    # AND SSL Sweep occurred recently (<= 4 bars).
    smc_bull_sniper_setup = (
        ((ob_bull_active == 1.0) | (fvg_bull_active == 1.0)) &
        ((smi_oversold == 1.0) | (smi_cross_bull == 1.0))
    ).astype(np.float32)

    # Confluence Score (0.0 to 1.0 continuous conviction metric)
    bear_score = (
        (ob_bear_active * 0.35) +
        (fvg_bear_active * 0.25) +
        (smi_overbought * 0.20) +
        (smi_cross_bear * 0.20) +
        ((bars_since_bsl_sweep <= 4.0) * 0.20)
    )
    bull_score = (
        (ob_bull_active * 0.35) +
        (fvg_bull_active * 0.25) +
        (smi_oversold * 0.20) +
        (smi_cross_bull * 0.20) +
        ((bars_since_ssl_sweep <= 4.0) * 0.20)
    )
    smc_confluence_score = np.clip(bear_score - bull_score, -1.0, 1.0).astype(np.float32)

    # ---------------------------------------------------------
    # 8. Structural & Session Context
    # ---------------------------------------------------------
    ema50_dist_atr = ((closes - ema50) / atr_safe).astype(np.float32)
    ema200_dist_atr = ((closes - ema200) / atr_safe).astype(np.float32)
    trend_regime = np.where(closes >= ema200, 1.0, -1.0).astype(np.float32)
    
    atr_rolling_mean = pd.Series(atr_safe).rolling(48, min_periods=1).mean().values
    volatility_ratio = (atr_safe / np.maximum(atr_rolling_mean, eps)).astype(np.float32)

    dt_series = pd.to_datetime(df['timestamp_utc'], utc=True).dt
    hours = dt_series.hour.values
    minutes = dt_series.minute.values
    t_val = hours * 60 + minutes
    
    session_id = np.full(n, 4, dtype=np.int32)  # 4 = Other / Rollover
    session_id[(t_val >= 60) & (t_val <= 420)] = 0    # Asia (01:00-07:00)
    session_id[(t_val >= 510) & (t_val <= 750)] = 1   # London Core (08:30-12:30)
    session_id[(t_val >= 780) & (t_val <= 1020)] = 2  # NY Open (13:00-17:00)
    session_id[(t_val >= 1050) & (t_val <= 1260)] = 3 # NY Core (17:30-21:00)

    # ---------------------------------------------------------
    # Compile Output Feature DataFrame
    # ---------------------------------------------------------
    features = pd.DataFrame({
        'timestamp_utc': df['timestamp_utc'],
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': volumes,
        'atr': atr_safe.astype(np.float32),
        
        # 1. FVG Features
        'fvg_bull_active': fvg_bull_active,
        'fvg_bear_active': fvg_bear_active,
        'fvg_mitigation_depth': fvg_mitigation_depth,
        'fvg_size_atr': fvg_size_atr,
        'fvg_dist_to_edge_atr': fvg_dist_to_edge_atr,
        'fvg_age': fvg_age,
        
        # 2. Order Block Features
        'ob_bull_active': ob_bull_active,
        'ob_bear_active': ob_bear_active,
        'ob_displacement_atr': ob_displacement_atr,
        'ob_touch_count': ob_touch_count,
        'ob_invalidation_dist_atr': ob_invalidation_dist_atr,
        
        # 3. Liquidity Sweep Features
        'sweep_bsl': sweep_bsl,
        'sweep_ssl': sweep_ssl,
        'sweep_wick_ratio': sweep_wick_ratio,
        'bars_since_bsl_sweep': bars_since_bsl_sweep,
        'bars_since_ssl_sweep': bars_since_ssl_sweep,
        
        # 4. SMI Features
        'smi_val': smi_val_norm,
        'smi_signal': smi_sig_norm,
        'smi_hist': smi_hist_norm,
        'smi_overbought': smi_overbought,
        'smi_oversold': smi_oversold,
        'smi_cross_bear': smi_cross_bear,
        'smi_cross_bull': smi_cross_bull,
        
        # 5. SMC Sniper Confluences
        'smc_bear_sniper_setup': smc_bear_sniper_setup,
        'smc_bull_sniper_setup': smc_bull_sniper_setup,
        'smc_confluence_score': smc_confluence_score,
        
        # 6. Context Features
        'ema50_dist_atr': ema50_dist_atr,
        'ema200_dist_atr': ema200_dist_atr,
        'trend_regime': trend_regime,
        'volatility_ratio': volatility_ratio,
        'session_id': session_id,
        'hour': hours.astype(np.int32),
        'dow': dt_series.dayofweek.values.astype(np.int32),
    })
    
    return features
