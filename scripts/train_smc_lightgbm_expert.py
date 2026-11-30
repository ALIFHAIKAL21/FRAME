"""
XAU_DEEP_SNIPER - LightGBM SMC Sniper Expert Training (TAHAP 3)
==============================================================
Melatih Dual LightGBM Classifier (Buy Sniper & Sell Sniper) menggunakan:
- 5-Fold Purged Walk-Forward Cross Validation (PWF-CV) pada In-Sample 2018 - 2025
- Embargo 48 bar (24 jam) untuk mencegah time-series leakage
- Evaluasi ketat pada Out-of-Sample (OOS) 2026
"""

import sys
import pathlib
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

FEATURE_COLS = [
    # 1. FVG Features
    'fvg_bull_active', 'fvg_bear_active', 'fvg_mitigation_depth',
    'fvg_size_atr', 'fvg_dist_to_edge_atr', 'fvg_age',
    
    # 2. Order Block Features
    'ob_bull_active', 'ob_bear_active', 'ob_displacement_atr',
    'ob_touch_count', 'ob_invalidation_dist_atr',
    
    # 3. Sweep Features
    'sweep_bsl', 'sweep_ssl', 'sweep_wick_ratio',
    'bars_since_bsl_sweep', 'bars_since_ssl_sweep',
    
    # 4. SMI Features
    'smi_val', 'smi_signal', 'smi_hist',
    'smi_overbought', 'smi_oversold', 'smi_cross_bear', 'smi_cross_bull',
    
    # 5. SMC Sniper Confluences
    'smc_bear_sniper_setup', 'smc_bull_sniper_setup', 'smc_confluence_score',
    
    # 6. Context Features
    'ema50_dist_atr', 'ema200_dist_atr', 'trend_regime',
    'volatility_ratio', 'session_id', 'hour', 'dow'
]

def purged_walk_forward_cv(df_in_sample, n_splits=5, embargo_bars=48):
    """
    Menghasilkan split PWF-CV dengan embargo.
    """
    n = len(df_in_sample)
    fold_size = n // (n_splits + 1)
    
    splits = []
    for i in range(1, n_splits + 1):
        train_end = fold_size * i
        val_start = train_end + embargo_bars
        val_end = min(n, val_start + fold_size)
        
        if val_start < val_end:
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(val_start, val_end)
            splits.append((train_idx, val_idx))
            
    return splits

def train_specialized_model(df_train, direction="SELL"):
    """
    Melatih GBDT khusus arah SELL atau BUY.
    """
    target_act = 2 if direction == "SELL" else 1
    mask_setup = (df_train['target_action'] == target_act)
    sub_df = df_train[mask_setup].copy().reset_index(drop=True)
    
    print(f"\n[{direction} MODEL] Dataset training in-sample: {len(sub_df):,} contoh trade.")
    
    X = sub_df[FEATURE_COLS]
    y = sub_df['target_win'].values
    
    # PWF-CV splits
    splits = purged_walk_forward_cv(sub_df, n_splits=5, embargo_bars=48)
    
    cv_aucs = []
    cv_precisions = []
    
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 31,
        'max_depth': 5,
        'min_child_samples': 40,
        'subsample': 0.85,
        'colsample_bytree': 0.80,
        'reg_alpha': 0.2,
        'reg_lambda': 1.5,
        'random_state': 42,
        'verbose': -1,
        'n_jobs': 4
    }
    
    for fold, (tr_idx, val_idx) in enumerate(splits):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]
        
        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=300,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )
        
        preds_val = model.predict(X_val)
        if len(np.unique(y_val)) > 1:
            auc = roc_auc_score(y_val, preds_val)
            pred_binary = (preds_val >= 0.40).astype(int)
            prec = precision_score(y_val, pred_binary, zero_division=0)
            cv_aucs.append(auc)
            cv_precisions.append(prec)
            print(f"  Fold {fold+1}: Validation AUC = {auc:.4f} | Precision (Top 40%) = {prec*100:.1f}%")

    print(f"[{direction} MODEL] Rata-rata PWF-CV AUC: {np.mean(cv_aucs):.4f} | Precision: {np.mean(cv_precisions)*100:.1f}%")
    
    # Train Final Full In-Sample Model
    print(f"[{direction} MODEL] Melatih Final In-Sample Checkpoint (2018-2025)...")
    final_dataset = lgb.Dataset(X, label=y)
    final_model = lgb.train(
        lgb_params,
        final_dataset,
        num_boost_round=220
    )
    
    return final_model

def main():
    print("=========================================================================")
    print("  TAHAP 3: TRAINING DUAL LIGHTGBM SMC SNIPER EXPERTS (2018 - 2025)")
    print("  5-Fold Purged Walk-Forward Cross Validation & Embargo Leakage Shield")
    print("=========================================================================\n")
    
    data_path = project_root / "data" / "processed" / "xauusd_m30_smc_labeled.parquet"
    df = pd.read_parquet(data_path)
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'], utc=True)
    
    # Split In-Sample (2018 - 2025) and Out-of-Sample (2026)
    split_date = pd.Timestamp("2026-01-01 00:00:00+00:00")
    df_train = df[df['timestamp_utc'] < split_date].copy().reset_index(drop=True)
    df_oos = df[df['timestamp_utc'] >= split_date].copy().reset_index(drop=True)
    
    print(f"[DATASET SPLIT] In-Sample (2018-2025): {len(df_train):,} bars")
    print(f"[DATASET SPLIT] Out-of-Sample (2026):  {len(df_oos):,} bars (UNTOUCHED)\n")
    
    # 1. Train Sell Sniper Expert
    model_sell = train_specialized_model(df_train, direction="SELL")
    
    # 2. Train Buy Sniper Expert
    model_buy = train_specialized_model(df_train, direction="BUY")
    
    # 3. Save Artifacts
    ckpt_dir = project_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_payload = {
        'model_sell': model_sell,
        'model_buy': model_buy,
        'feature_cols': FEATURE_COLS
    }
    ckpt_path = ckpt_dir / "lgbm_smc_sniper_dual_expert.joblib"
    joblib.dump(ckpt_payload, ckpt_path)
    print(f"\n[SAVE] Model Checkpoint tersimpan di: {ckpt_path}")
    
    # 4. Generate Precomputed Probabilities for full 99k dataset (Causal)
    print("\n[INFERENCE] Menghasilkan matriks probabilitas kausal penuh 99,000 bar...")
    X_full = df[FEATURE_COLS]
    prob_sell = model_sell.predict(X_full).astype(np.float32)
    prob_buy = model_buy.predict(X_full).astype(np.float32)
    
    # Shape: (N, 3) -> [P(Hold/NoTrade), P(BuySniper), P(SellSniper)]
    prob_matrix = np.zeros((len(df), 3), dtype=np.float32)
    prob_matrix[:, 1] = prob_buy
    prob_matrix[:, 2] = prob_sell
    prob_matrix[:, 0] = 1.0 - np.maximum(prob_buy, prob_sell)
    
    npy_path = ckpt_dir / "predictions_lgbm_smc_98k.npy"
    np.save(npy_path, prob_matrix)
    print(f"[SAVE] Matriks prediksi (99k, 3) tersimpan di: {npy_path} ({npy_path.stat().st_size / 1e6:.2f} MB)")
    
    print("\n[SUCCESS] TAHAP 3 100% SELESAI & SIAP MENUJU TAHAP 4 (BACKTEST OOS 2026)!\n")

if __name__ == "__main__":
    main()
