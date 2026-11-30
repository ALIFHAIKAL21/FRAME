"""
Export Dataset & Signals for FRAME Tablet Edition.
Generates an ultra-compact JSON/binary dataset with precomputed indicators & AI signals
covering 2023 to 2026 (plus warmup) for 100% offline local tablet operation.
"""

import sys, pathlib, json, gzip
import numpy as np
import pandas as pd

project_root = pathlib.Path(r'c:\Ngoding\xau_deep_sniper')

def export_data():
    df_path = project_root / "data" / "processed" / "xauusd_m30_labeled_15ch_98k.parquet"
    preds_moment_path = project_root / "checkpoints" / "predictions_moment_98k_fold4_2018.npy"
    preds_mamba_path = project_root / "checkpoints" / "predictions_mamba_98k_fold4_2018.npy"

    print("Loading data...")
    df = pd.read_parquet(df_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True)
    df = df.sort_values('timestamp_utc').reset_index(drop=True)

    moment_preds = np.load(preds_moment_path)
    mamba_preds = np.load(preds_mamba_path)

    print(f"Total df: {len(df)}, moment: {len(moment_preds)}, mamba: {len(mamba_preds)}")

    # Compute causal indicators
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
    df['atr'] = np.round(atr, 2)

    seq_offset = 63

    # Slice for tablet: from 2023-01-01 to end (with 200 bars warmup before 2023)
    start_ts = pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
    idx_2023 = (df['timestamp_utc'] >= start_ts).idxmax()
    warmup_start = max(0, idx_2023 - 250)

    sub_df = df.iloc[warmup_start:].reset_index(drop=True)
    sub_indices = df.index[warmup_start:]

    print(f"Exporting from {sub_df['timestamp_utc'].iloc[0]} to {sub_df['timestamp_utc'].iloc[-1]} ({len(sub_df)} bars)")

    bars = []
    for new_i, orig_i in enumerate(sub_indices):
        ts_sec = int(sub_df['timestamp_utc'].iloc[new_i].timestamp())
        o = float(round(sub_df['open'].iloc[new_i], 2))
        h = float(round(sub_df['high'].iloc[new_i], 2))
        l = float(round(sub_df['low'].iloc[new_i], 2))
        c = float(round(sub_df['close'].iloc[new_i], 2))
        v = float(round(sub_df['volume'].iloc[new_i], 1)) if 'volume' in sub_df.columns else 0.0
        
        atr_val = float(sub_df['atr'].iloc[new_i])
        e50 = float(sub_df['ema50'].iloc[new_i])
        e200 = float(sub_df['ema200'].iloc[new_i])
        eligible = int(sub_df['entry_eligible'].iloc[new_i]) if 'entry_eligible' in sub_df.columns else 1
        blackout = int(sub_df['is_news_blackout'].iloc[new_i]) if 'is_news_blackout' in sub_df.columns else 0

        # Predictions
        p_idx = orig_i - seq_offset
        if 0 <= p_idx < len(moment_preds):
            probs = moment_preds[p_idx]
            p_hold = float(probs[0])
            t_probs = probs[1:]
            max_i = int(np.argmax(t_probs))
            conf = float(round(float(t_probs[max_i]), 4))
            margin = float(round(conf - p_hold, 4))
            act = 1 if max_i in [0, 1] else 2  # 1=BUY, 2=SELL
        else:
            conf = 0.0
            margin = 0.0
            act = 0

        if orig_i < len(mamba_preds):
            p_bull_trap = float(round(float(mamba_preds[orig_i, 0]), 4))
            p_bear_trap = float(round(float(mamba_preds[orig_i, 1]), 4))
        else:
            p_bull_trap = 0.0
            p_bear_trap = 0.0

        bars.append([
            ts_sec, o, h, l, c, v,
            atr_val, e50, e200, eligible, blackout,
            conf, act, margin, p_bull_trap, p_bear_trap
        ])

    out_dir = project_root / "src" / "frame_tablet" / "www" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "xauusd_tablet_data.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(bars, f)
    
    # Also create a .js file that assigns the data to window.FRAME_DATA so it can load via local <script> tag without CORS issues in file:///!
    js_data_path = out_dir / "xauusd_tablet_data.js"
    with open(js_data_path, "w", encoding="utf-8") as f:
        f.write("window.FRAME_DATA = ")
        json.dump(bars, f)
        f.write(";")

    raw_size_mb = json_path.stat().st_size / (1024 * 1024)
    print(f"Exported {len(bars)} bars to {json_path}")
    print(f"JSON size: {raw_size_mb:.2f} MB")
    print(f"JS data size: {js_data_path.stat().st_size / (1024 * 1024):.2f} MB")

if __name__ == "__main__":
    export_data()

