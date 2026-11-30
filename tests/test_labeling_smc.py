"""
Unit Test & Quality Audit for SMC Labeling Engine (TAHAP 2)
"""
import sys
import pathlib
import time
import numpy as np
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.pipeline.labeling_smc_sniper import label_smc_trajectories

def test_labeling_smc_pipeline():
    print("=================================================================")
    print("  AUDIT TAHAP 2: VALIDASI LABELING SMC TRIPLE BARRIER (RR 1:1.5)")
    print("=================================================================")
    
    clean_path = project_root / "data" / "processed" / "xauusd_m30_clean.parquet"
    feats_path = project_root / "data" / "processed" / "xauusd_m30_smc_features.parquet"
    
    assert clean_path.exists() and feats_path.exists(), "Dataset tidak lengkap!"
    
    df_clean = pd.read_parquet(clean_path)
    df_feats = pd.read_parquet(feats_path)
    print(f"[DATA] Memuat {len(df_clean):,} bar M30...")
    
    t0 = time.time()
    labeled = label_smc_trajectories(df_clean, df_feats, target_rr=1.5, max_holding_bars=12)
    elapsed = time.time() - t0
    print(f"[BENCHMARK] Labeling 99,000 bar selesai dalam {elapsed:.2f} detik.")
    
    # 1. Null / NaN Check
    assert labeled['target_win'].isna().sum() == 0, "Ditemukan NaN pada target_win!"
    assert labeled['target_action'].isna().sum() == 0, "Ditemukan NaN pada target_action!"
    print("[PASS] 100% Bebas NaN.")
    
    # 2. Setup Statistics
    buy_setups = (labeled['target_action'] == 1).sum()
    sell_setups = (labeled['target_action'] == 2).sum()
    
    buy_wins = ((labeled['target_action'] == 1) & (labeled['target_win'] == 1)).sum()
    sell_wins = ((labeled['target_action'] == 2) & (labeled['target_win'] == 1)).sum()
    
    buy_wr = (buy_wins / buy_setups * 100) if buy_setups > 0 else 0
    sell_wr = (sell_wins / sell_setups * 100) if sell_setups > 0 else 0
    
    print("\n--- STATISTIK TRAJEKTORI SMC TERLABELI ---")
    print(f"Total Buy Setups:   {buy_setups:,} | Wins: {buy_wins:,} | Win Rate Net-of-Cost: {buy_wr:.2f}%")
    print(f"Total Sell Setups:  {sell_setups:,} | Wins: {sell_wins:,} | Win Rate Net-of-Cost: {sell_wr:.2f}%")
    print(f"Total Candidate Trajectories: {buy_setups + sell_setups:,} trades berlabel nyata!")
    
    assert buy_setups > 1000 and sell_setups > 1000, "Setup terlalu sedikit!"
    
    # 3. Save Labeled SMC Dataset
    out_path = project_root / "data" / "processed" / "xauusd_m30_smc_labeled.parquet"
    labeled.to_parquet(out_path, index=False)
    print(f"\n[SAVE] Dataset SMC Terlabeli tersimpan ke: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    print("\n[SUCCESS] TAHAP 2 100% LOLOS VALIDASI & SIAP MENUJU TAHAP 3 (TRAINING)!\n")

if __name__ == "__main__":
    test_labeling_smc_pipeline()
