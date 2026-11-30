"""
Institutional Execution Simulation: Baseline vs Option 1 vs Option 2 vs Option 3
Comparing execution dynamics on XAU/USD M30 Foundation Model.
"""

import sys
import pathlib
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.frame.constants import (
    CONTRACT_SIZE, SPREAD_PIPS, SLIPPAGE_PIPS, COMMISSION_PER_LOT,
    SL_ATR_MULT, TP_MAX_R, BE_TRIGGER_R, BE_BUFFER_PRICE, RATCHET_12_R,
    TRAIL_TRIGGER_R, TRAIL_DIST_R, STALE_DECAY_BARS, STALE_DECAY_R, TIME_BARRIER_BARS,
    TAU_BASE, UNCERTAINTY_MARGIN
)

def simulate_engine(
    start_year=2026,
    min_directional_conf=0.0, # e.g. 0.0 or 0.58
    oez_atr_mult=0.30,
    ttl_bars=2,
    capital=250.0
):
    df_path = project_root / "data" / "processed" / "xauusd_m30_labeled_15ch_98k.parquet"
    preds_path = project_root / "checkpoints" / "predictions_moment_98k_fold4_2018.npy"
    mamba_preds_path = project_root / "checkpoints" / "predictions_mamba_98k_fold4_2018.npy"

    df = pd.read_parquet(df_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True)
    df = df.sort_values('timestamp_utc').reset_index(drop=True)

    preds = np.load(preds_path)
    mamba_preds = np.load(mamba_preds_path) if mamba_preds_path.exists() else None

    # Compute Indicators
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean().round(2)
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean().round(2)

    high, low, close = df["high"].values, df["low"].values, df["close"].values
    tr = np.zeros(len(df))
    tr[0] = high[0] - low[0]
    for i in range(1, len(df)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    period = 14
    atr = np.zeros(len(df))
    atr[:period] = np.mean(tr[:period])
    multiplier = 2.0 / (period + 1)
    for i in range(period, len(df)):
        atr[i] = tr[i] * multiplier + atr[i - 1] * (1 - multiplier)

    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    ema50 = df['ema50'].values
    ema200 = df['ema200'].values
    ts_arr = df['timestamp_utc'].values.astype('datetime64[s]')
    dt_series = df['timestamp_utc'].dt
    dows = dt_series.dayofweek.values
    hours = dt_series.hour.values
    minutes = dt_series.minute.values
    day_ints = dt_series.strftime('%Y%m%d').astype(int).values

    entry_eligible = df['entry_eligible'].values if 'entry_eligible' in df.columns else np.ones(len(df), dtype=bool)
    is_news_blackout = df['is_news_blackout'].values if 'is_news_blackout' in df.columns else np.zeros(len(df), dtype=bool)

    st_dt = np.datetime64(f"{start_year}-01-01T00:00:00")
    en_dt = np.datetime64('2026-12-31T23:59:59')
    mask = (ts_arr >= st_dt) & (ts_arr <= en_dt)
    indices = np.where(mask)[0]

    session_defs = [
        (1*60, 4*60, "Asia Early (01:00-04:00)"),
        (4*60 + 30, 7*60, "Asia Late (04:30-07:00)"),
        (8*60 + 30, 12*60 + 30, "London Core (08:30-12:30)"),
        (13*60, 17*60, "NY Open (13:00-17:00)"),
        (17*60 + 30, 21*60, "NY Core (17:30-21:00)")
    ]

    seq_offset = 63
    spread_buffer = 0.35  # 3.5 pips
    slip_buffer = 0.10   # 1.0 pip

    modes = ["baseline", "option1_pure_limit", "option2_hybrid_scale", "option3_confirmation"]
    results = {}

    for mode in modes:
        eq_dyn = float(capital)
        trades = []
        open_trade = None
        last_session_traded = ""
        current_day = None
        daily_losses = 0
        daily_trades_count = 0
        traded_asia_today = False
        last_loss_dir = None

        pending_orders = [] # list of pending limit orders
        total_signals = 0
        filled_signals = 0
        missed_signals = 0

        for step_i, t in enumerate(indices):
            h = hours[t]
            m = minutes[t]
            dow = dows[t]
            t_val = h * 60 + m
            current_ts = ts_arr[t]

            d_int = day_ints[t]
            if d_int != current_day:
                current_day = d_int
                daily_losses = 0
                daily_trades_count = 0
                traded_asia_today = False
                last_loss_dir = None

            cur_session = None
            for w_st, w_en, s_name in session_defs:
                if w_st <= t_val <= w_en:
                    cur_session = s_name
                    break

            # -------------------------------------------------------------
            # 1. MANAGE ACTIVE POSITION
            # -------------------------------------------------------------
            if open_trade is not None:
                open_trade['bars_held'] += 1
                bars_held = open_trade['bars_held']
                d = open_trade['direction']
                ep = open_trade['entry_price']
                sl_dist = open_trade['sl_dist']
                cur_sl = open_trade['current_sl']
                tp_max_p = open_trade['tp_price']
                be_trigger_p = open_trade['be_trigger_price']
                lot_dy = open_trade['lot_dyn']
                fric_dy = open_trade['fric_dyn']

                f_open = opens[t]
                f_high = highs[t]
                f_low = lows[t]
                f_close = closes[t]

                # MAE tracking (Floating Minus in Dollars & Pips)
                if d == "BUY":
                    adverse = max(0.0, ep - f_low)
                else:
                    adverse = max(0.0, f_high - ep)
                if adverse > open_trade['max_adverse_excursion']:
                    open_trade['max_adverse_excursion'] = adverse

                # Exit evaluations
                is_fri = (dow == 4 and h >= 20) or dow in [5, 6]
                is_tb = (bars_held >= TIME_BARRIER_BARS)

                trade_closed = False
                exit_price = None
                exit_reason = None

                if is_fri:
                    exit_price = f_open
                    exit_reason = "Friday Closeout"
                    trade_closed = True
                elif is_tb:
                    exit_price = f_close
                    exit_reason = f"Time Barrier ({TIME_BARRIER_BARS//2}h)"
                    trade_closed = True
                else:
                    effective_stale_bars = 9 if open_trade.get('atr_at_entry', 20.0) < 14.0 else STALE_DECAY_BARS
                    if bars_held >= effective_stale_bars and not open_trade['be_activated'] and not open_trade['stale_decay_activated']:
                        open_trade['stale_decay_activated'] = True
                        decay_sl = round(ep - (STALE_DECAY_R * sl_dist), 2) if d == "BUY" else round(ep + (STALE_DECAY_R * sl_dist), 2)
                        cur_sl = max(cur_sl, decay_sl) if d == "BUY" else min(cur_sl, decay_sl)
                        open_trade['current_sl'] = cur_sl

                    if d == "BUY":
                        hit_sl = (f_low <= cur_sl)
                        hit_tp = (f_high >= tp_max_p)
                        if hit_sl and hit_tp:
                            dist_sl = abs(f_open - cur_sl)
                            dist_tp = abs(f_open - tp_max_p)
                            if dist_tp < dist_sl:
                                exit_price = tp_max_p
                                exit_reason = f"Max TP (+{open_trade.get('dyn_tp_r', TP_MAX_R)}R)"
                                trade_closed = True
                            else:
                                exit_price = cur_sl
                                exit_reason = "Protected Stop" if open_trade['be_activated'] else (
                                    "Stale Decay Stop" if open_trade['stale_decay_activated'] else "Stop Loss"
                                )
                                trade_closed = True
                        elif hit_sl:
                            exit_price = cur_sl
                            exit_reason = "Protected Stop" if open_trade['be_activated'] else (
                                "Stale Decay Stop" if open_trade['stale_decay_activated'] else "Stop Loss"
                            )
                            trade_closed = True
                        elif f_high >= tp_max_p:
                            exit_price = tp_max_p
                            exit_reason = f"Max TP (+{open_trade.get('dyn_tp_r', TP_MAX_R)}R)"
                            trade_closed = True
                        else:
                            if not open_trade['be_activated'] and f_high >= be_trigger_p:
                                open_trade['be_activated'] = True
                                new_sl = round(ep - (0.15 * sl_dist), 2)
                                open_trade['current_sl'] = max(cur_sl, new_sl)
                            r_gain = (f_high - ep) / sl_dist
                            if RATCHET_12_R > 0 and r_gain >= 1.2:
                                open_trade['ratchet_activated'] = True
                                open_trade['current_sl'] = max(open_trade['current_sl'], round(ep + (RATCHET_12_R * sl_dist), 2))
                            if r_gain >= TRAIL_TRIGGER_R:
                                open_trade['trail_activated'] = True
                                open_trade['current_sl'] = max(open_trade['current_sl'], round(f_high - (TRAIL_DIST_R * sl_dist), 2))
                    else:  # SELL
                        hit_sl = (f_high >= cur_sl)
                        hit_tp = (f_low <= tp_max_p)
                        if hit_sl and hit_tp:
                            dist_sl = abs(f_open - cur_sl)
                            dist_tp = abs(f_open - tp_max_p)
                            if dist_tp < dist_sl:
                                exit_price = tp_max_p
                                exit_reason = f"Max TP (+{open_trade.get('dyn_tp_r', TP_MAX_R)}R)"
                                trade_closed = True
                            else:
                                exit_price = cur_sl
                                exit_reason = "Protected Stop" if open_trade['be_activated'] else (
                                    "Stale Decay Stop" if open_trade['stale_decay_activated'] else "Stop Loss"
                                )
                                trade_closed = True
                        elif hit_sl:
                            exit_price = cur_sl
                            exit_reason = "Protected Stop" if open_trade['be_activated'] else (
                                "Stale Decay Stop" if open_trade['stale_decay_activated'] else "Stop Loss"
                            )
                            trade_closed = True
                        elif f_low <= tp_max_p:
                            exit_price = tp_max_p
                            exit_reason = f"Max TP (+{open_trade.get('dyn_tp_r', TP_MAX_R)}R)"
                            trade_closed = True
                        else:
                            if not open_trade['be_activated'] and f_low <= be_trigger_p:
                                open_trade['be_activated'] = True
                                new_sl = round(ep + (0.15 * sl_dist), 2)
                                open_trade['current_sl'] = min(cur_sl, new_sl)
                            r_gain = (ep - f_low) / sl_dist
                            if RATCHET_12_R > 0 and r_gain >= 1.2:
                                open_trade['ratchet_activated'] = True
                                open_trade['current_sl'] = min(open_trade['current_sl'], round(ep - (RATCHET_12_R * sl_dist), 2))
                            if r_gain >= TRAIL_TRIGGER_R:
                                open_trade['trail_activated'] = True
                                open_trade['current_sl'] = min(open_trade['current_sl'], round(f_low + (TRAIL_DIST_R * sl_dist), 2))

                if trade_closed:
                    price_diff = (exit_price - ep) if d == "BUY" else (ep - exit_price)
                    pnl_dy = round((price_diff * lot_dy * CONTRACT_SIZE) - fric_dy, 2)
                    eq_dyn = round(eq_dyn + pnl_dy, 2)
                    if pnl_dy < 0:
                        daily_losses += 1
                        last_loss_dir = d

                    trades.append({
                        'time': str(open_trade['entry_ts']),
                        'dir': d,
                        'entry': ep,
                        'exit': exit_price,
                        'bars_held': int(bars_held),
                        'conf': float(open_trade['conf']),
                        'sl_dist': float(sl_dist),
                        'lot': float(lot_dy),
                        'pnl': float(pnl_dy),
                        'equity': float(eq_dyn),
                        'win': 1 if pnl_dy > 0 else 0,
                        'exit_reason': exit_reason,
                        'mae_pips': float(round(open_trade['max_adverse_excursion'] / 0.10, 1)),
                        'source': open_trade.get('source', mode)
                    })
                    open_trade = None

            # -------------------------------------------------------------
            # 2. CHECK PENDING LIMIT ORDERS (OPTION 1 & OPTION 2)
            # -------------------------------------------------------------
            if len(pending_orders) > 0 and open_trade is None:
                rem_orders = []
                for p_ord in pending_orders:
                    p_ord['ttl'] -= 1
                    filled = False
                    if p_ord['direction'] == "BUY":
                        if lows[t] <= p_ord['limit_price']:
                            filled = True
                            fill_p = p_ord['limit_price'] + spread_buffer
                    else:
                        if highs[t] >= p_ord['limit_price']:
                            filled = True
                            fill_p = p_ord['limit_price'] - spread_buffer

                    if filled:
                        filled_signals += 1
                        if p_ord['mode'] == "option1_pure_limit":
                            ep = round(fill_p, 2)
                            lot_dy = p_ord['lot_dy']
                            fric_dy = p_ord['fric_dy']
                        elif p_ord['mode'] == "option2_hybrid_scale":
                            # Blended 40% Market + 60% Limit
                            ep = round(0.40 * p_ord['market_ep'] + 0.60 * fill_p, 2)
                            lot_dy = p_ord['lot_dy']
                            fric_dy = p_ord['fric_dy']

                        sl_dist = p_ord['sl_dist']
                        dyn_tp_r = p_ord['dyn_tp_r']
                        cur_sl = round(ep - sl_dist, 2) if p_ord['direction'] == "BUY" else round(ep + sl_dist, 2)
                        tp_max_p = round(ep + (dyn_tp_r * sl_dist), 2) if p_ord['direction'] == "BUY" else round(ep - (dyn_tp_r * sl_dist), 2)
                        be_trigger_p = round(ep + (BE_TRIGGER_R * sl_dist), 2) if p_ord['direction'] == "BUY" else round(ep - (BE_TRIGGER_R * sl_dist), 2)

                        open_trade = {
                            'entry_ts': current_ts,
                            'direction': p_ord['direction'],
                            'entry_price': ep,
                            'sl_dist': sl_dist,
                            'current_sl': cur_sl,
                            'tp_price': tp_max_p,
                            'dyn_tp_r': dyn_tp_r,
                            'be_trigger_price': be_trigger_p,
                            'be_activated': False,
                            'ratchet_activated': False,
                            'trail_activated': False,
                            'stale_decay_activated': False,
                            'bars_held': 0,
                            'conf': p_ord['conf'],
                            'lot_dyn': lot_dy,
                            'fric_dyn': fric_dy,
                            'atr_at_entry': p_ord['atr_val'],
                            'session': p_ord['session'],
                            'max_adverse_excursion': 0.0,
                            'source': p_ord['mode']
                        }
                        break
                    elif p_ord['ttl'] <= 0:
                        missed_signals += 1
                        if p_ord['mode'] == "option2_hybrid_scale":
                            # Limit leg missed, but 40% Leg A ran from market!
                            ep = p_ord['market_ep']
                            lot_dy = round(p_ord['lot_dy'] * 0.40, 2)
                            fric_dy = round(p_ord['fric_dy'] * 0.40, 3)
                            sl_dist = p_ord['sl_dist']
                            dyn_tp_r = p_ord['dyn_tp_r']
                            cur_sl = round(ep - sl_dist, 2) if p_ord['direction'] == "BUY" else round(ep + sl_dist, 2)
                            tp_max_p = round(ep + (dyn_tp_r * sl_dist), 2) if p_ord['direction'] == "BUY" else round(ep - (dyn_tp_r * sl_dist), 2)
                            be_trigger_p = round(ep + (BE_TRIGGER_R * sl_dist), 2) if p_ord['direction'] == "BUY" else round(ep - (BE_TRIGGER_R * sl_dist), 2)

                            open_trade = {
                                'entry_ts': current_ts,
                                'direction': p_ord['direction'],
                                'entry_price': ep,
                                'sl_dist': sl_dist,
                                'current_sl': cur_sl,
                                'tp_price': tp_max_p,
                                'dyn_tp_r': dyn_tp_r,
                                'be_trigger_price': be_trigger_p,
                                'be_activated': False,
                                'ratchet_activated': False,
                                'trail_activated': False,
                                'stale_decay_activated': False,
                                'bars_held': 1,
                                'conf': p_ord['conf'],
                                'lot_dyn': lot_dy,
                                'fric_dyn': fric_dy,
                                'atr_at_entry': p_ord['atr_val'],
                                'session': p_ord['session'],
                                'max_adverse_excursion': 0.0,
                                'source': 'option2_hybrid_legA_only'
                            }
                            break
                    else:
                        rem_orders.append(p_ord)
                pending_orders = rem_orders

            # -------------------------------------------------------------
            # 3. SCAN NEW SIGNAL ON CLOSED BAR t
            # -------------------------------------------------------------
            if open_trade is None and len(pending_orders) == 0:
                if cur_session is None or cur_session == last_session_traded:
                    continue
                if not entry_eligible[t] or is_news_blackout[t]:
                    continue
                if dow == 4 and h >= 18:
                    continue
                if h == 7 or (h == 8 and m < 30):
                    continue
                if d_int in [20260101, 20260102]:
                    continue
                if daily_losses >= 2 or daily_trades_count >= 2:
                    continue

                p_idx = t - seq_offset
                if p_idx < 0 or p_idx >= len(preds):
                    continue

                probs = preds[p_idx]
                p_hold = float(probs[0])
                p_buy = float(probs[1]) + float(probs[2])
                p_sell = float(probs[3]) + float(probs[4])

                t_probs = probs[1:]
                max_i = int(np.argmax(t_probs))
                conf = float(t_probs[max_i])
                margin = conf - p_hold
                atr_val = float(atr[t])

                c_price = closes[t]
                min_atr_floor = 9.0 if c_price >= 3000.0 else max(2.5, c_price * 0.0020)
                if atr_val < min_atr_floor:
                    continue

                med_atr_thresh = 13.0 if c_price >= 3000.0 else max(4.0, c_price * 0.0028)
                effective_tau = TAU_BASE + 0.04 if atr_val < med_atr_thresh else TAU_BASE
                effective_tau += 0.01  # Model 4 alignment
                if cur_session == "Asia Early (01:00-04:00)":
                    effective_tau += 0.02
                if cur_session == "London Core (08:30-12:30)":
                    effective_tau += 0.02

                high_atr_thresh = 20.0 if c_price >= 3000.0 else max(6.0, c_price * 0.0044)
                if atr_val >= high_atr_thresh and margin < 0.18:
                    continue
                max_atr_thresh = 65.0 if c_price >= 3000.0 else max(20.0, c_price * 0.0145)
                if atr_val > max_atr_thresh:
                    continue

                if conf < effective_tau or margin < UNCERTAINTY_MARGIN:
                    continue

                action = "BUY" if max_i in [0, 1] else "SELL"
                dir_conf = p_buy if action == "BUY" else p_sell

                # Filter by user's directional confidence threshold if requested
                if min_directional_conf > 0.0 and dir_conf < min_directional_conf:
                    continue

                if action == "BUY" and closes[t] < ema200[t]:
                    continue
                if action == "SELL" and closes[t] > ema200[t]:
                    continue

                counter_dist = (ema50[t] - closes[t]) if action == "BUY" else (closes[t] - ema50[t])
                counter_atr_val = counter_dist / atr_val if atr_val > 0 else 0.0
                if counter_atr_val > 1.2:
                    continue

                if last_loss_dir is not None and last_loss_dir == action:
                    continue

                dist_ema = abs(closes[t] - ema200[t])
                if (dist_ema / atr_val) > 7.0:
                    continue

                p_bull_trap = float(mamba_preds[t, 0]) if mamba_preds is not None else 0.0
                p_bear_trap = float(mamba_preds[t, 1]) if mamba_preds is not None else 0.0
                if mamba_preds is not None:
                    trap_threshold = 0.35
                    if action == "BUY" and p_bull_trap >= trap_threshold:
                        continue
                    if action == "SELL" and p_bear_trap >= trap_threshold:
                        continue

                # Signal passes all criteria!
                total_signals += 1
                if "Asia" in cur_session:
                    traded_asia_today = True
                last_session_traded = cur_session
                daily_trades_count += 1

                next_t = t + 1
                if next_t >= len(df):
                    break

                # Sizing
                capital_scale = float(capital) / 250.0
                base_lot = 0.01
                effective_max_lot = 0.04
                raw_lot_dy = (eq_dyn / capital) * base_lot
                if mamba_preds is not None:
                    active_trap = p_bull_trap if action == "BUY" else p_bear_trap
                    if active_trap < 0.10 and margin >= 0.20:
                        raw_lot_dy *= 1.50
                    elif active_trap < 0.15 and margin >= 0.18:
                        raw_lot_dy *= 1.35
                lot_dy = round(max(base_lot, min(effective_max_lot, raw_lot_dy)), 2)

                fric_dy = round(
                    (SPREAD_PIPS * 0.10 * lot_dy * CONTRACT_SIZE) +
                    (SLIPPAGE_PIPS * 0.10 * lot_dy * CONTRACT_SIZE * 2) +
                    (COMMISSION_PER_LOT * lot_dy), 3
                )
                sl_dist = round(max(8.0, min(25.0, atr_val * SL_ATR_MULT)), 2)
                dyn_tp_r = 2.7 if (atr_val >= 14.0 and (p_bull_trap if action == "BUY" else p_bear_trap) < 0.12 and margin >= 0.22) else (1.0 if atr_val < 18.0 else 1.8)

                # =========================================================
                # 4. EXECUTION MODE ROUTING
                # =========================================================
                if mode == "baseline":
                    filled_signals += 1
                    next_open = opens[next_t]
                    ep = round(next_open + spread_buffer + slip_buffer, 2) if action == "BUY" else round(next_open - spread_buffer - slip_buffer, 2)
                    cur_sl = round(ep - sl_dist, 2) if action == "BUY" else round(ep + sl_dist, 2)
                    tp_max_p = round(ep + (dyn_tp_r * sl_dist), 2) if action == "BUY" else round(ep - (dyn_tp_r * sl_dist), 2)
                    be_trigger_p = round(ep + (BE_TRIGGER_R * sl_dist), 2) if action == "BUY" else round(ep - (BE_TRIGGER_R * sl_dist), 2)

                    open_trade = {
                        'entry_ts': ts_arr[next_t],
                        'direction': action,
                        'entry_price': ep,
                        'sl_dist': sl_dist,
                        'current_sl': cur_sl,
                        'tp_price': tp_max_p,
                        'dyn_tp_r': dyn_tp_r,
                        'be_trigger_price': be_trigger_p,
                        'be_activated': False,
                        'ratchet_activated': False,
                        'trail_activated': False,
                        'stale_decay_activated': False,
                        'bars_held': 0,
                        'conf': dir_conf,
                        'lot_dyn': lot_dy,
                        'fric_dyn': fric_dy,
                        'atr_at_entry': atr_val,
                        'session': cur_session,
                        'max_adverse_excursion': 0.0,
                        'source': 'baseline'
                    }

                elif mode == "option1_pure_limit":
                    # Place Pending Limit at OEZ
                    oez_retrace = oez_atr_mult * atr_val
                    limit_price = round(closes[t] - oez_retrace, 2) if action == "BUY" else round(closes[t] + oez_retrace, 2)
                    pending_orders.append({
                        'direction': action,
                        'limit_price': limit_price,
                        'ttl': ttl_bars,
                        'lot_dy': lot_dy,
                        'fric_dy': fric_dy,
                        'sl_dist': sl_dist,
                        'dyn_tp_r': dyn_tp_r,
                        'conf': dir_conf,
                        'atr_val': atr_val,
                        'session': cur_session,
                        'mode': 'option1_pure_limit'
                    })

                elif mode == "option2_hybrid_scale":
                    # Leg A: Market
                    next_open = opens[next_t]
                    market_ep = round(next_open + spread_buffer + slip_buffer, 2) if action == "BUY" else round(next_open - spread_buffer - slip_buffer, 2)

                    # Leg B: Pending Limit at OEZ
                    oez_retrace = oez_atr_mult * atr_val
                    limit_price = round(closes[t] - oez_retrace, 2) if action == "BUY" else round(closes[t] + oez_retrace, 2)
                    pending_orders.append({
                        'direction': action,
                        'limit_price': limit_price,
                        'market_ep': market_ep,
                        'ttl': ttl_bars,
                        'lot_dy': lot_dy,
                        'fric_dy': fric_dy,
                        'sl_dist': sl_dist,
                        'dyn_tp_r': dyn_tp_r,
                        'conf': dir_conf,
                        'atr_val': atr_val,
                        'session': cur_session,
                        'mode': 'option2_hybrid_scale'
                    })

                elif mode == "option3_confirmation":
                    # Wait for bar t+1 to touch OEZ and reject
                    oez_retrace = 0.20 * atr_val
                    bar1_low = lows[next_t]
                    bar1_high = highs[next_t]
                    bar1_open = opens[next_t]
                    bar1_close = closes[next_t]

                    confirmed = False
                    if action == "BUY":
                        touched_zone = (bar1_low <= closes[t] - oez_retrace)
                        rejection = (bar1_close > bar1_open) or ((bar1_close - bar1_low) >= 0.40 * (bar1_high - bar1_low + 1e-4))
                        confirmed = touched_zone and rejection
                    else:  # SELL
                        touched_zone = (bar1_high >= closes[t] + oez_retrace)
                        rejection = (bar1_close < bar1_open) or ((bar1_high - bar1_close) >= 0.40 * (bar1_high - bar1_low + 1e-4))
                        confirmed = touched_zone and rejection

                    if confirmed:
                        filled_signals += 1
                        next2_t = t + 2
                        if next2_t < len(df):
                            ep = round(opens[next2_t] + spread_buffer + slip_buffer, 2) if action == "BUY" else round(opens[next2_t] - spread_buffer - slip_buffer, 2)
                            cur_sl = round(ep - sl_dist, 2) if action == "BUY" else round(ep + sl_dist, 2)
                            tp_max_p = round(ep + (dyn_tp_r * sl_dist), 2) if action == "BUY" else round(ep - (dyn_tp_r * sl_dist), 2)
                            be_trigger_p = round(ep + (BE_TRIGGER_R * sl_dist), 2) if action == "BUY" else round(ep - (BE_TRIGGER_R * sl_dist), 2)

                            open_trade = {
                                'entry_ts': ts_arr[next2_t],
                                'direction': action,
                                'entry_price': ep,
                                'sl_dist': sl_dist,
                                'current_sl': cur_sl,
                                'tp_price': tp_max_p,
                                'dyn_tp_r': dyn_tp_r,
                                'be_trigger_price': be_trigger_p,
                                'be_activated': False,
                                'ratchet_activated': False,
                                'trail_activated': False,
                                'stale_decay_activated': False,
                                'bars_held': 0,
                                'conf': dir_conf,
                                'lot_dyn': lot_dy,
                                'fric_dyn': fric_dy,
                                'atr_at_entry': atr_val,
                                'session': cur_session,
                                'max_adverse_excursion': 0.0,
                                'source': 'option3_confirmation'
                            }
                    else:
                        missed_signals += 1

        df_tr = pd.DataFrame(trades)
        if len(df_tr) > 0:
            wins = df_tr[df_tr['win'] == 1]
            losses = df_tr[df_tr['win'] == 0]
            wr = len(wins) / len(df_tr) * 100.0
            tot_p = wins['pnl'].sum() if len(wins) > 0 else 0.0
            tot_l = abs(losses['pnl'].sum()) if len(losses) > 0 else 1.0
            pf = tot_p / tot_l if tot_l > 0 else 999.0
            net_pnl = df_tr['pnl'].sum()
            avg_mae = df_tr['mae_pips'].mean()
            median_mae = df_tr['mae_pips'].median()
            p90_mae = df_tr['mae_pips'].quantile(0.90)

            eq_series = pd.Series([capital] + df_tr['equity'].tolist())
            peak = eq_series.cummax()
            dd = (peak - eq_series) / peak * 100.0
            max_dd = dd.max()

            fill_rate = (len(df_tr) / total_signals * 100.0) if total_signals > 0 else 100.0

            results[mode] = {
                'total_signals': total_signals,
                'total_trades': len(df_tr),
                'fill_rate': fill_rate,
                'win_rate': wr,
                'profit_factor': pf,
                'net_pnl': net_pnl,
                'max_dd': max_dd,
                'avg_mae_pips': avg_mae,
                'median_mae_pips': median_mae,
                'p90_mae_pips': p90_mae,
                'missed_signals': missed_signals,
                'trades': df_tr
            }
        else:
            results[mode] = {
                'total_signals': total_signals,
                'total_trades': 0,
                'fill_rate': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'net_pnl': 0.0,
                'max_dd': 0.0,
                'avg_mae_pips': 0.0,
                'median_mae_pips': 0.0,
                'p90_mae_pips': 0.0,
                'missed_signals': missed_signals,
                'trades': pd.DataFrame()
            }

    print("\n" + "=" * 115)
    print(f"RESULTS FOR {start_year}+ | Min Dir Conf: {min_directional_conf*100:.0f}% | OEZ Retracement: {oez_atr_mult}x ATR")
    print("=" * 115)
    print(f"{'Execution Mode':<25} | {'Signals':<7} | {'Trades':<6} | {'Fill%':<6} | {'WinRate':<7} | {'PF':<5} | {'Net PnL':<11} | {'MaxDD':<6} | {'Avg MAE':<9} | {'P90 MAE':<9}")
    print("-" * 115)
    for m in modes:
        r = results[m]
        print(f"{m:<25} | {r['total_signals']:<7} | {r['total_trades']:<6} | {r['fill_rate']:>5.1f}% | {r['win_rate']:>5.1f}% | {r['profit_factor']:>5.2f} | ${r['net_pnl']:>9.2f} | {r['max_dd']:>5.1f}% | {r['avg_mae_pips']:>6.1f}p | {r['p90_mae_pips']:>6.1f}p")
    print("=" * 115)

    return results

if __name__ == "__main__":
    print("Simulating Year 2026 (All Signals)...")
    res_2026_all = simulate_engine(start_year=2026, min_directional_conf=0.0, oez_atr_mult=0.30)

    print("\nSimulating Year 2026 (Directional Conf >= 58%)...")
    res_2026_58 = simulate_engine(start_year=2026, min_directional_conf=0.58, oez_atr_mult=0.30)

    print("\nSimulating Multi-Year 2023-2026 (All Signals)...")
    res_multi_all = simulate_engine(start_year=2023, min_directional_conf=0.0, oez_atr_mult=0.30)

    print("\nSimulating Multi-Year 2023-2026 (Directional Conf >= 58%)...")
    res_multi_58 = simulate_engine(start_year=2023, min_directional_conf=0.58, oez_atr_mult=0.30)
