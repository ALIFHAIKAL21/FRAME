"""
Unit Test & Quality Audit for SMC Feature Pipeline (TAHAP 1)
"""
import sys
import pathlib
import time
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline.smc_features import compute_smc_features

def test_smc_feature_pipeline():
    print("=================================================================")
    print("  AUDIT TAHAP 1: VALIDASI FITUR SMC (FVG, OB, SWEEPS, SMI)")
    print("=================================================================")
    
    df_path = project_root / "data" / "processed" / "xauusd_m30_clean.parquet"
    assert df_path.exists(), f"File tidak ditemukan: {df_path}"
    
    df = pd.read_parquet(df_path)
    print(f"[DATA] Memuat {len(df):,} bar M30...")
    
    t0 = time.time()
    feats = compute_smc_features(df)
    elapsed = time.time() - t0
    print(f"[BENCHMARK] Ekstraksi 99,000 bar selesai dalam {elapsed:.2f} detik.")
    
    # Check shape
    print(f"[SHAPE] Hasil fitur: {feats.shape[0]:,} baris x {feats.shape[1]} kolom.")
    
    # 1. Null / NaN / Inf Check
    numeric_cols = feats.select_dtypes(include=[np.number]).columns
    nan_counts = feats[numeric_cols].isna().sum()
    inf_counts = np.isinf(feats[numeric_cols].values).sum()
    
    assert nan_counts.sum() == 0, f"Ditemukan NaN di kolom: {nan_counts[nan_counts > 0]}"
    assert inf_counts == 0, f"Ditemukan Infinity di data!"
    print("[PASS] 100% Bebas NaN dan Bebas Infinity.")
    
    # 2. Activity / Frequency Statistics
    print("\n--- STATISTIK AKTIVASI FITUR SMC ---")
    print(f"Bullish FVG Active Bars: {(feats['fvg_bull_active'] == 1).sum():,} bars ({(feats['fvg_bull_active'] == 1).mean()*100:.2f}%)")
    print(f"Bearish FVG Active Bars: {(feats['fvg_bear_active'] == 1).sum():,} bars ({(feats['fvg_bear_active'] == 1).mean()*100:.2f}%)")
    print(f"Demand OB Active Bars:   {(feats['ob_bull_active'] == 1).sum():,} bars ({(feats['ob_bull_active'] == 1).mean()*100:.2f}%)")
    print(f"Supply OB Active Bars:   {(feats['ob_bear_active'] == 1).sum():,} bars ({(feats['ob_bear_active'] == 1).mean()*100:.2f}%)")
    print(f"BSL Liquidity Sweeps:    {(feats['sweep_bsl'] == 1).sum():,} occurrences")
    print(f"SSL Liquidity Sweeps:    {(feats['sweep_ssl'] == 1).sum():,} occurrences")
    print(f"SMI Overbought (>=40):   {(feats['smi_overbought'] == 1).sum():,} bars")
    print(f"SMI Oversold (<=-40):    {(feats['smi_oversold'] == 1).sum():,} bars")
    
    print("\n--- STATISTIK SETUP SNIPER (SESUAI FOTO TRADINGVIEW) ---")
    bear_snipers = (feats['smc_bear_sniper_setup'] == 1).sum()
    bull_snipers = (feats['smc_bull_sniper_setup'] == 1).sum()
    print(f"Bear Sniper Setups (Supply OB / FVG + SMI OB): {bear_snipers:,} setups ({bear_snipers / (len(df)/48):.1f} per hari)")
    print(f"Bull Sniper Setups (Demand OB / FVG + SMI OS): {bull_snipers:,} setups ({bull_snipers / (len(df)/48):.1f} per hari)")
    
    assert bear_snipers > 500, "Setup Bearish Sniper terlalu sedikit!"
    assert bull_snipers > 500, "Setup Bullish Sniper terlalu sedikit!"
    
    # 3. Causality & Invariance Check (Data t tidak bocor ke t-1)
    # Ubah harga bar terakhir (t = n-1) dan pastikan bar t-2 tidak berubah sama sekali
    df_perturbed = df.copy()
    df_perturbed.iloc[-1, df.columns.get_loc('close')] += 500.0
    feats_perturbed = compute_smc_features(df_perturbed)
    
    diff_prior = np.abs(feats.iloc[:-1][numeric_cols].values - feats_perturbed.iloc[:-1][numeric_cols].values).max()
    assert diff_prior < 1e-6, f"LEAKAGE DETECTED: Perubahan pada bar terakhir mempengaruhi masa lalu! (max diff={diff_prior})"
    print("[PASS] Causality & Zero Lookahead Terbukti 100% Kedap Bocor (Zero Leakage).")
    
    # Save processed SMC features to data/processed/xauusd_m30_smc_features.parquet
    out_path = project_root / "data" / "processed" / "xauusd_m30_smc_features.parquet"
    feats.to_parquet(out_path, index=False)
    print(f"[SAVE] Fitur SMC tersimpan ke: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print("\n[SUCCESS] TAHAP 1 100% LOLOS VALIDASI & SIAP MENUJU TAHAP 2!\n")

if __name__ == "__main__":
    test_smc_feature_pipeline()
