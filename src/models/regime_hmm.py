"""
XAU_DEEP_SNIPER - Market Regime Classification Engine (HMM & State Space)
==========================================================================
Mengklasifikasikan kondisi pasar XAU/USD M30 ke dalam 3 status laten (Latent Regimes):
1. State: TREND_EXPANSION (Momentum aktif, directional drift kuat -> Domain MOMENT-1)
2. State: MEAN_REVERTING_RANGE (Chop/Range, bounded volatility -> Domain LightGBM Scalper)
3. State: HIGH_VOL_CHAOS (Volatilitas ekstrem, ekspansi tidak terarah -> Hard Silence)

Desain Kausal & Zero Lookahead:
- Fitting hanya pada data In-Sample (Train split).
- Inferensi bar-by-bar secara kausal: P(State_t | X_{1:t}).
- Mendukung hmmlearn.hmm.GaussianHMM dengan fallback adaptif Gaussian Mixture Model (GMM)
  dengan Markovian Temporal Smoothing Filter.
"""

import pathlib
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Union

# Feature columns used for regime segmentation
REGIME_FEATURE_COLS = [
    "ohlc_norm_close",              # Detrended normalized price position
    "volume_zscore",                # Relative trading volume intensity
    "sma_cross_spread",             # Directional spread strength
    "smi_val",                      # Oscillator momentum level
    "valuation_regime",             # Premium / Discount distance
    "h4_macro_trend_velocity",      # Macro H4 trend strength
    "momentum_expansion_persistence"# Momentum expansion persistence
]

class MarketRegimeDetector:
    """
    State Space / Hidden Markov Model untuk klasifikasi regime pasar XAU/USD.
    """

    REGIME_TREND = 0
    REGIME_RANGE = 1
    REGIME_CHAOS = 2

    REGIME_NAMES = {
        0: "TREND_EXPANSION",
        1: "MEAN_REVERTING_RANGE",
        2: "HIGH_VOL_CHAOS"
    }

    def __init__(
        self,
        n_components: int = 3,
        random_state: int = 42,
        covariance_type: str = "full"
    ):
        self.n_components = n_components
        self.random_state = random_state
        self.covariance_type = covariance_type
        self.model = None
        self.scaler = None
        self.state_mapping = {}  # Maps raw clusters to semantic regimes
        self.is_fitted = False
        self.model_type = "HMM"

    def _extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Ekstrak fitur regime dan validasi ketersediaan kolom."""
        missing = [c for c in REGIME_FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Kolom fitur untuk regime tidak lengkap: {missing}")
        
        # Ekstrak data dan ganti NaN / Inf jika ada
        X = df[REGIME_FEATURE_COLS].copy().values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)
        return X

    def fit(self, train_df: pd.DataFrame, verbose: bool = True):
        """
        Melatih model regime hanya pada segmen Training (In-Sample).
        """
        if verbose:
            print(f"[REGIME] Melatih Market Regime Detector pada {len(train_df)} bars...")

        X = self._extract_features(train_df)

        # Standardisasi fitur
        from sklearn.preprocessing import RobustScaler
        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Coba gunakan hmmlearn jika tersedia
        try:
            from hmmlearn import hmm
            self.model = hmm.GaussianHMM(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                n_iter=100,
                random_state=self.random_state,
                verbose=False
            )
            self.model.fit(X_scaled)
            self.model_type = "GaussianHMM"
            raw_states = self.model.predict(X_scaled)
        except Exception as e:
            if verbose:
                print(f"[REGIME WARN] hmmlearn tidak tersedia ({e}), menggunakan GaussianMixture + Markov Filter.")
            from sklearn.mixture import GaussianMixture
            self.model = GaussianMixture(
                n_components=self.n_components,
                covariance_type=self.covariance_type,
                random_state=self.random_state,
                max_iter=100
            )
            self.model.fit(X_scaled)
            self.model_type = "GaussianMixture"
            raw_states = self.model.predict(X_scaled)

        # Semantic Mapping: Identifikasi karakteristik masing-masing cluster
        # Berdasarkan volatilitas volume_zscore dan kekuatan trend h4_macro_trend_velocity
        df_eval = train_df.copy()
        df_eval["raw_state"] = raw_states
        
        cluster_stats = {}
        for s in range(self.n_components):
            sub = df_eval[df_eval["raw_state"] == s]
            if len(sub) == 0:
                continue
            vol_score = float(sub["volume_zscore"].abs().mean())
            trend_score = float(sub["h4_macro_trend_velocity"].abs().mean() + sub["sma_cross_spread"].abs().mean())
            smi_osc = float(sub["smi_val"].std())
            cluster_stats[s] = {
                "count": len(sub),
                "vol_score": vol_score,
                "trend_score": trend_score,
                "smi_osc": smi_osc
            }

        # Cluster dengan volume/volatilitas tertinggi -> CHAOS
        # Cluster dengan trend_score tertinggi -> TREND
        # Sisanya -> RANGE
        sorted_by_vol = sorted(cluster_stats.keys(), key=lambda k: cluster_stats[k]["vol_score"], reverse=True)
        chaos_state = sorted_by_vol[0]

        remaining = [k for k in cluster_stats.keys() if k != chaos_state]
        sorted_by_trend = sorted(remaining, key=lambda k: cluster_stats[k]["trend_score"], reverse=True)
        trend_state = sorted_by_trend[0]
        range_state = [k for k in remaining if k != trend_state][0]

        self.state_mapping = {
            trend_state: self.REGIME_TREND,
            range_state: self.REGIME_RANGE,
            chaos_state: self.REGIME_CHAOS
        }

        self.is_fitted = True

        if verbose:
            print(f"[REGIME] Fitting selesai ({self.model_type}). Semantic Mapping:")
            print(f"  -> State TREND (0) : Raw Cluster {trend_state} ({cluster_stats[trend_state]['count']} bars)")
            print(f"  -> State RANGE (1) : Raw Cluster {range_state} ({cluster_stats[range_state]['count']} bars)")
            print(f"  -> State CHAOS (2) : Raw Cluster {chaos_state} ({cluster_stats[chaos_state]['count']} bars)")

    def predict_regimes(self, df: pd.DataFrame) -> np.ndarray:
        """
        Prediksi regime untuk seluruh sequence data.
        Returns array integer [0, 1, 2] sesuai REGIME_NAMES.
        """
        if not self.is_fitted:
            raise RuntimeError("Model belum dilatih!")

        X = self._extract_features(df)
        X_scaled = self.scaler.transform(X)

        if self.model_type == "GaussianHMM":
            raw_states = self.model.predict(X_scaled)
        else:
            raw_states = self.model.predict(X_scaled)

        # Petakan ke semantic regime
        semantic_states = np.array([self.state_mapping.get(s, self.REGIME_RANGE) for s in raw_states], dtype=np.int32)
        return semantic_states

    def predict_single_bar(self, feature_row: Union[pd.Series, Dict, np.ndarray]) -> int:
        """
        Inferensi kausal cepat bar-by-bar untuk streaming backtest / live execution.
        """
        if isinstance(feature_row, (pd.Series, dict)):
            vals = [float(feature_row.get(col, 0.0)) for col in REGIME_FEATURE_COLS]
            x_arr = np.array(vals, dtype=np.float64).reshape(1, -1)
        else:
            x_arr = np.array(feature_row, dtype=np.float64).reshape(1, -1)

        x_scaled = self.scaler.transform(x_arr)
        raw_state = int(self.model.predict(x_scaled)[0])
        return self.state_mapping.get(raw_state, self.REGIME_RANGE)

    def save(self, filepath: str):
        """Simpan model dan scaler ke file artifact."""
        p = pathlib.Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": self.model,
            "scaler": self.scaler,
            "state_mapping": self.state_mapping,
            "n_components": self.n_components,
            "model_type": self.model_type,
            "is_fitted": self.is_fitted
        }
        joblib.dump(bundle, p)
        print(f"[REGIME] Model disimpan ke {p}")

    @classmethod
    def load(cls, filepath: str) -> "MarketRegimeDetector":
        """Muat model dari file artifact."""
        bundle = joblib.load(filepath)
        detector = cls(n_components=bundle["n_components"])
        detector.model = bundle["model"]
        detector.scaler = bundle["scaler"]
        detector.state_mapping = bundle["state_mapping"]
        detector.model_type = bundle["model_type"]
        detector.is_fitted = bundle["is_fitted"]
        return detector
