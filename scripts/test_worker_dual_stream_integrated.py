"""
Full Implementation & Verification of _run_medallion_dual_stream()
"""
import sys
import pathlib
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.frame.gui.worker import BacktestWorker

def execute_medallion_dual_stream(worker):
    # 1. Run baseline
    w_base = BacktestWorker(
        mode=worker.mode,
        start_date=worker.start_date,
        end_date=worker.end_date,
        capital=worker.capital,
        lot=worker.lot,
        sizing_mode=worker.sizing_mode,
        max_lot=worker.max_lot,
        model_choice=worker.model_choice,
        opportunity_mode="institutional_baseline"
    )
    w_base.run()
    res_base = getattr(w_base, "last_results")
    base_trades = res_base['trades']
    
    # 2. Map baseline busy bars
    df_clean = pd.read_parquet(project_root / "data" / "processed" / "xauusd_m30_clean.parquet")
    df_smc = pd.read_parquet(project_root / "data" / "processed" / "xauusd_m30_smc_labeled.parquet")
    smc_preds = np.load(project_root / "checkpoints" / "predictions_lgbm_smc_98k.npy")
    
    clean_ts_arr = pd.to_datetime(df_clean['timestamp_utc'], utc=True).values.astype('datetime64[s]')
    ts_to_idx = {clean_ts_arr[idx]: idx for idx in range(len(clean_ts_arr))}
    
    baseline_busy_bars = set()
    for tr in base_trades:
        e_ts = pd.to_datetime(tr['time'], utc=True).to_datetime64().astype('datetime64[s]')
        x_ts = pd.to_datetime(tr['exit_time'], utc=True).to_datetime64().astype('datetime64[s]')
        if e_ts in ts_to_idx and x_ts in ts_to_idx:
            e_idx = ts_to_idx[e_ts]
            x_idx = ts_to_idx[x_ts]
            for b in range(e_idx, x_idx + 1):
                baseline_busy_bars.add(b)

    # 3. Date range for scalper
    if "2026" in worker.mode:
        st_dt = np.datetime64("2026-01-01T00:00:00")
        en_dt = np.datetime64("2026-10-02T23:59:59")
    elif "Multi-Year" in worker.mode or "Custom" in worker.mode:
        st_dt = np.datetime64(f"{worker.start_date}T00:00:00") if worker.start_date else np.datetime64("2024-01-01T00:00:00")
        en_dt = np.datetime64(f"{worker.end_date}T23:59:59") if worker.end_date else np.datetime64("2026-10-02T23:59:59")
    else:
        st_dt = np.datetime64("2026-01-01T00:00:00")
        en_dt = np.datetime64("2026-10-02T23:59:59")
        
    oos_indices = np.where((clean_ts_arr >= st_dt) & (clean_ts_arr <= en_dt))[0]
    
    opens = df_clean['open'].values
    highs = df_clean['high'].values
    lows = df_clean['low'].values
    closes = df_clean['close'].values
    atr = df_smc['atr'].values
    dows = pd.to_datetime(df_clean['timestamp_utc'], utc=True).dt.dayofweek.values
    hours = pd.to_datetime(df_clean['timestamp_utc'], utc=True).dt.hour.values
    day_ints = pd.to_datetime(df_clean['timestamp_utc'], utc=True).dt.strftime('%Y%m%d').astype(int).values

    spread_p = 0.35
    slip_p = 0.10
    comm_lot = 7.00
    CONTRACT_SIZE = 100.0

    scalp_trades = []
    open_scalps = []
    current_day = None
    daily_scalps = 0
    daily_scalp_losses = 0
    
    tau = 0.46
    rr = 1.5
    max_bars = 10
    max_scalps_per_day = 2
    flat_lot = 0.01

    for t in oos_indices:
        d_int = day_ints[t]
        if d_int != current_day:
            current_day = d_int
            daily_scalps = 0
            daily_scalp_losses = 0

        # Evaluate open scalp
        still_open = []
        for tr in open_scalps:
            tr['bars_held'] += 1
            direction = tr['dir']
            ep = tr['entry']
            sl_p = tr['sl']
            tp_p = tr['tp']
            lot = tr['lot']
            
            # If baseline becomes active on bar t, or Friday close, close scalp
            if t in baseline_busy_bars or (dows[t] == 4 and hours[t] >= 20):
                exit_p = closes[t] - spread_p if direction == "SELL" else closes[t]
                pnl = round(((exit_p - ep) if direction == "BUY" else (ep - exit_p)) * lot * CONTRACT_SIZE - (comm_lot * lot), 2)
                scalp_trades.append({
                    'time': tr['time'],
                    'month': tr['month'],
                    'dir': direction,
                    'entry': ep,
                    'exit': exit_p,
                    'exit_time': str(df_clean['timestamp_utc'].iloc[t]),
                    'bars_held': tr['bars_held'],
                    'conf': tr['conf'],
                    'sl_dist': tr['sl_dist'],
                    'lot': lot,
                    'pnl': pnl,
                    'equity': 0.0,
                    'win': 1 if pnl > 0 else 0,
                    'session': tr['session'],
                    'exit_reason': 'Blind Spot Exit',
                    'lot_flat': lot,
                    'pnl_flat': pnl,
                    'equity_flat': 0.0,
                    'lot_dyn': lot,
                    'pnl_dyn': pnl,
                    'equity_dyn': 0.0,
                    'p_bull_trap': 0.0,
                    'p_bear_trap': 0.0,
                    'source': 'LIGHTGBM_SMC_SCALP'
                })
                continue
                
            hit_tp = False; hit_sl = False
            if direction == "BUY":
                if lows[t] <= sl_p: hit_sl = True
                if highs[t] >= tp_p: hit_tp = True
            else:
                if (highs[t] + spread_p) >= sl_p: hit_sl = True
                if (lows[t] + spread_p) <= tp_p: hit_tp = True
            if hit_sl and hit_tp: hit_tp = False
            
            if hit_sl:
                exit_p = sl_p - slip_p if direction == "BUY" else sl_p + slip_p
                pnl = round(((exit_p - ep) if direction == "BUY" else (ep - exit_p)) * lot * CONTRACT_SIZE - (comm_lot * lot), 2)
                scalp_trades.append({
                    'time': tr['time'],
                    'month': tr['month'],
                    'dir': direction,
                    'entry': ep,
                    'exit': exit_p,
                    'exit_time': str(df_clean['timestamp_utc'].iloc[t]),
                    'bars_held': tr['bars_held'],
                    'conf': tr['conf'],
                    'sl_dist': tr['sl_dist'],
                    'lot': lot,
                    'pnl': pnl,
                    'equity': 0.0,
                    'win': 0,
                    'session': tr['session'],
                    'exit_reason': 'Stop Loss',
                    'lot_flat': lot,
                    'pnl_flat': pnl,
                    'equity_flat': 0.0,
                    'lot_dyn': lot,
                    'pnl_dyn': pnl,
                    'equity_dyn': 0.0,
                    'p_bull_trap': 0.0,
                    'p_bear_trap': 0.0,
                    'source': 'LIGHTGBM_SMC_SCALP'
                })
                daily_scalp_losses += 1
                continue
            elif hit_tp:
                exit_p = tp_p - slip_p if direction == "BUY" else tp_p + slip_p
                pnl = round(((exit_p - ep) if direction == "BUY" else (ep - exit_p)) * lot * CONTRACT_SIZE - (comm_lot * lot), 2)
                scalp_trades.append({
                    'time': tr['time'],
                    'month': tr['month'],
                    'dir': direction,
                    'entry': ep,
                    'exit': exit_p,
                    'exit_time': str(df_clean['timestamp_utc'].iloc[t]),
                    'bars_held': tr['bars_held'],
                    'conf': tr['conf'],
                    'sl_dist': tr['sl_dist'],
                    'lot': lot,
                    'pnl': pnl,
                    'equity': 0.0,
                    'win': 1,
                    'session': tr['session'],
                    'exit_reason': 'Target TP',
                    'lot_flat': lot,
                    'pnl_flat': pnl,
                    'equity_flat': 0.0,
                    'lot_dyn': lot,
                    'pnl_dyn': pnl,
                    'equity_dyn': 0.0,
                    'p_bull_trap': 0.0,
                    'p_bear_trap': 0.0,
                    'source': 'LIGHTGBM_SMC_SCALP'
                })
                continue
                
            if tr['bars_held'] >= max_bars:
                exit_p = closes[t] - spread_p if direction == "SELL" else closes[t]
                pnl = round(((exit_p - ep) if direction == "BUY" else (ep - exit_p)) * lot * CONTRACT_SIZE - (comm_lot * lot), 2)
                scalp_trades.append({
                    'time': tr['time'],
                    'month': tr['month'],
                    'dir': direction,
                    'entry': ep,
                    'exit': exit_p,
                    'exit_time': str(df_clean['timestamp_utc'].iloc[t]),
                    'bars_held': tr['bars_held'],
                    'conf': tr['conf'],
                    'sl_dist': tr['sl_dist'],
                    'lot': lot,
                    'pnl': pnl,
                    'equity': 0.0,
                    'win': 1 if pnl > 0 else 0,
                    'session': tr['session'],
                    'exit_reason': 'Time Barrier',
                    'lot_flat': lot,
                    'pnl_flat': pnl,
                    'equity_flat': 0.0,
                    'lot_dyn': lot,
                    'pnl_dyn': pnl,
                    'equity_dyn': 0.0,
                    'p_bull_trap': 0.0,
                    'p_bear_trap': 0.0,
                    'source': 'LIGHTGBM_SMC_SCALP'
                })
                continue
                
            still_open.append(tr)
            
        open_scalps = still_open
        
        # New scalp entry in blind spot
        if len(open_scalps) >= 1: continue
        if t in baseline_busy_bars: continue
        if (t + 1) in baseline_busy_bars: continue
        if daily_scalps >= max_scalps_per_day: continue
        if daily_scalp_losses >= 1: continue
        if dows[t] == 4 and hours[t] >= 18: continue
        
        p_buy = float(smc_preds[t, 1])
        p_sell = float(smc_preds[t, 2])
        cur_atr = float(atr[t])
        
        action = None
        s_conf = 0.0
        if p_sell >= tau and p_sell > p_buy:
            action = "SELL"
            s_conf = p_sell
        elif p_buy >= tau and p_buy > p_sell:
            action = "BUY"
            s_conf = p_buy
            
        if action is not None:
            ep = round(opens[t + 1] + spread_p + slip_p if action == "BUY" else opens[t + 1] - spread_p - slip_p, 2)
            sl_dist = round(max(3.50, min(14.0, cur_atr * 1.0)), 2)
            tp_dist = round(sl_dist * rr, 2)
            sl_p = round(ep - sl_dist if action == "BUY" else ep + sl_dist + spread_p, 2)
            tp_p = round(ep + tp_dist if action == "BUY" else ep - tp_dist, 2)
            
            # Identify session
            t_min = hours[t] * 60 + int(df_clean['timestamp_utc'].iloc[t].minute)
            cur_sess = "Other"
            if 60 <= t_min <= 420: cur_sess = "Asia"
            elif 510 <= t_min <= 750: cur_sess = "London"
            elif 780 <= t_min <= 1020: cur_sess = "NY Open"
            elif 1050 <= t_min <= 1260: cur_sess = "NY Core"
            
            open_scalps.append({
                'time': str(df_clean['timestamp_utc'].iloc[t + 1]),
                'month': str(df_clean['timestamp_utc'].iloc[t + 1])[:7],
                'dir': action,
                'lot': flat_lot,
                'entry': ep,
                'sl': sl_p,
                'tp': tp_p,
                'bars_held': 0,
                'conf': round(s_conf * 100, 1),
                'sl_dist': sl_dist,
                'session': cur_sess,
                'source': 'LIGHTGBM_SMC_SCALP'
            })
            daily_scalps += 1

    # 4. Merge All Trades chronologically
    all_trades = []
    for tr in base_trades:
        all_trades.append({**tr, 'source': 'MOMENT1_BASELINE'})
    for tr in scalp_trades:
        all_trades.append(tr)
        
    all_trades = sorted(all_trades, key=lambda x: str(x['time']))
    
    # 5. Recompute Running Equity Curves
    eq_dyn = float(worker.capital)
    eq_flat = float(worker.capital)
    curve_dyn = [eq_dyn]
    curve_flat = [eq_flat]
    equity_ts = [all_trades[0]['time'] if all_trades else "2026-01-01"]
    
    for tr in all_trades:
        eq_dyn = round(eq_dyn + tr['pnl'], 2)
        eq_flat = round(eq_flat + tr['pnl_flat'], 2)
        tr['equity'] = eq_dyn if worker.sizing_mode in ["dynamic", "dual"] else eq_flat
        tr['equity_dyn'] = eq_dyn
        tr['equity_flat'] = eq_flat
        curve_dyn.append(eq_dyn)
        curve_flat.append(eq_flat)
        equity_ts.append(tr['time'])
        
    primary_curve = curve_dyn if worker.sizing_mode in ["dynamic", "dual"] else curve_flat
    net_pnl = round(primary_curve[-1] - worker.capital, 2)
    ret_pct = round((net_pnl / worker.capital) * 100.0, 2)
    
    wins = [t for t in all_trades if t['win'] == 1]
    losses = [t for t in all_trades if t['win'] == 0]
    wr = round(len(wins) / len(all_trades) * 100.0, 2)
    gp = sum(t['pnl'] for t in wins)
    gl = abs(sum(t['pnl'] for t in losses))
    pf = round(gp / gl, 2) if gl > 0 else 99.0
    
    peaks = np.maximum.accumulate(primary_curve)
    dds = (peaks - primary_curve) / peaks * 100
    max_dd = round(float(np.max(dds)), 2)
    min_eq = round(float(np.min(primary_curve)), 2)
    
    tdf = pd.DataFrame(all_trades)
    monthly = []
    for m, grp in tdf.groupby('month'):
        m_w = len(grp[grp['win'] == 1])
        m_pnl = grp['pnl'].sum()
        m_wr = (m_w / len(grp)) * 100
        monthly.append({
            'month': m,
            'trades': int(len(grp)),
            'wins': int(m_w),
            'losses': int(len(grp) - m_w),
            'win_rate': round(float(m_wr), 1),
            'pnl': round(float(m_pnl), 2),
            'balance': round(float(grp.iloc[-1]['equity']), 2)
        })

    is_dual = (worker.sizing_mode == "dual")
    result = {
        'mode': worker.mode,
        'sizing_mode': worker.sizing_mode,
        'model_choice': worker.model_choice,
        'initial_capital': worker.capital,
        'lot_size': worker.lot,
        'peak_lot': max(t['lot'] for t in all_trades),
        'max_lot_cap': worker.max_lot,
        'final_equity': round(primary_curve[-1], 2),
        'net_pnl': net_pnl,
        'return_pct': ret_pct,
        'total_trades': len(all_trades),
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': wr,
        'profit_factor': pf,
        'max_drawdown': max_dd,
        'min_equity': min_eq,
        'equity_curve': primary_curve,
        'equity_dates': [str(t) for t in equity_ts],
        'trades': all_trades,
        'monthly': monthly,
        'df_candles': res_base['df_candles'],
        'dual_mode': is_dual,
        'equity_curve_flat': curve_flat if is_dual else None,
        'equity_curve_dyn': curve_dyn if is_dual else None,
        'final_equity_flat': round(curve_flat[-1], 2) if is_dual else None,
        'net_pnl_flat': round(curve_flat[-1] - worker.capital, 2) if is_dual else None,
        'ret_pct_flat': round(((curve_flat[-1] - worker.capital)/worker.capital)*100, 1) if is_dual else None,
        'max_dd_flat': max_dd if is_dual else None,
        'final_equity_dyn': round(curve_dyn[-1], 2) if is_dual else None,
        'net_pnl_dyn': round(curve_dyn[-1] - worker.capital, 2) if is_dual else None,
        'ret_pct_dyn': round(((curve_dyn[-1] - worker.capital)/worker.capital)*100, 1) if is_dual else None,
        'max_dd_dyn': max_dd if is_dual else None,
    }
    return result

# Test execution
worker_test = BacktestWorker(
    mode="2026",
    capital=250.0,
    lot=0.01,
    sizing_mode="dynamic",
    max_lot=0.05,
    model_choice="model_baru",
    opportunity_mode="medallion_dual_stream"
)

res = execute_medallion_dual_stream(worker_test)
print(f"[TEST SUCCESS] Total Trades: {res['total_trades']}, Net PnL: ${res['net_pnl']}, WR: {res['win_rate']}%, PF: {res['profit_factor']}, DD: {res['max_drawdown']}%")
for m in res['monthly']:
    print(f"  {m['month']}: +${m['pnl']:.2f} ({m['trades']}t, {m['win_rate']:.1f}% WR)")
