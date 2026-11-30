"""
Multi-Year (2023-2026) Parametric Sweep
"""
import sys
import pathlib
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.sweep_execution_options import run_single

def sweep_multi_year():
    df_path = project_root / "data" / "processed" / "xauusd_m30_labeled_15ch_98k.parquet"
    preds_path = project_root / "checkpoints" / "predictions_moment_98k_fold4_2018.npy"
    mamba_preds_path = project_root / "checkpoints" / "predictions_mamba_98k_fold4_2018.npy"

    df = pd.read_parquet(df_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True)
    df = df.sort_values('timestamp_utc').reset_index(drop=True)

    preds = np.load(preds_path)
    mamba_preds = np.load(mamba_preds_path) if mamba_preds_path.exists() else None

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

    smi_val = df['smi_val'].values if 'smi_val' in df.columns else np.zeros(len(df))
    order_block = df['order_block_zone'].values if 'order_block_zone' in df.columns else np.zeros(len(df))

    # Multi-Year (2023-2026)
    st_dt = np.datetime64("2023-01-01T00:00:00")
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
    spread_buffer = 0.35
    slip_buffer = 0.10
    capital = 250.0

    print("=" * 115)
    print("PARAMETRIC SWEEP: RETRACEMENT DEPTH IN MULTI-YEAR (2023-2026)")
    print("=" * 115)
    print(f"{'Config':<32} | {'Trades':<6} | {'Fill%':<6} | {'WinRate':<7} | {'PF':<5} | {'Net PnL':<11} | {'MaxDD':<6} | {'Avg MAE':<9} | {'P90 MAE':<9}")
    print("-" * 115)

    # 1. Baseline
    run_single(indices, opens, highs, lows, closes, ema50, ema200, ts_arr, dows, hours, minutes, day_ints,
               entry_eligible, is_news_blackout, session_defs, seq_offset, preds, mamba_preds, atr,
               smi_val, order_block, capital, spread_buffer, slip_buffer, "Baseline (Market at Open)",
               mode="baseline", k_ret=0.0)

    # 2. Sweep Option 1 (Pure Limit)
    for k in [0.10, 0.20, 0.30]:
        lbl = f"Opsi 1 (Limit {k:.2f}x ATR)"
        run_single(indices, opens, highs, lows, closes, ema50, ema200, ts_arr, dows, hours, minutes, day_ints,
                   entry_eligible, is_news_blackout, session_defs, seq_offset, preds, mamba_preds, atr,
                   smi_val, order_block, capital, spread_buffer, slip_buffer, lbl,
                   mode="option1", k_ret=k)

    print("-" * 115)
    # 3. Sweep Option 2 (Hybrid 40/60)
    for k in [0.10, 0.20, 0.30]:
        lbl = f"Opsi 2 (Hybrid 40/60 @ {k:.2f}x)"
        run_single(indices, opens, highs, lows, closes, ema50, ema200, ts_arr, dows, hours, minutes, day_ints,
                   entry_eligible, is_news_blackout, session_defs, seq_offset, preds, mamba_preds, atr,
                   smi_val, order_block, capital, spread_buffer, slip_buffer, lbl,
                   mode="option2", k_ret=k)

    print("-" * 115)
    # 4. Adaptive Smart Sniper
    for k in [0.15, 0.20, 0.25]:
        lbl = f"Smart-Sniper (Adaptive @ {k:.2f}x)"
        run_single(indices, opens, highs, lows, closes, ema50, ema200, ts_arr, dows, hours, minutes, day_ints,
                   entry_eligible, is_news_blackout, session_defs, seq_offset, preds, mamba_preds, atr,
                   smi_val, order_block, capital, spread_buffer, slip_buffer, lbl,
                   mode="adaptive", k_ret=k)
    print("=" * 115)

if __name__ == "__main__":
    sweep_multi_year()

