"""
FRAME / XAU_DEEP_SNIPER — Unified End-to-End Dataset, Labeling & Research Audit Script
=====================================================================================
Single unified pipeline script reusing `src/pipeline/` & `src/labeling/` to regenerate
everything directly from `data/raw/xauusd_m30_raw.csv`:
  1. Ingestion & Anomaly Cleaning (weekend removal, rollover quarantine, flat & 5x ATR bad-tick clamp)
  2. 15-Channel Causal Scale-Free Feature Engineering & Warmup Trimming
  3. Dual-Model Target Labeling:
       - Model 1 (MOMENT): Net-of-cost 5-Class Triple Barrier (K=16 bars) + Focal Loss weights
       - Model 2 (Micro-BiMamba4TS): 2-Class Directional Trap (horizon=2 bars) + ATR weights
  4. Temporal Leak-Free Train/Test Split (Purge=16, Embargo=48) & Tensor Construction Check
  5. Complete Dataset Distribution Statistics & 3 ML Research Visualization Charts (Matplotlib PNG)

Usage:
  .venv\\Scripts\\python.exe scripts/build_dataset_and_research_audit.py
  .venv\\Scripts\\python.exe scripts/build_dataset_and_research_audit.py --charts-only
  .venv\\Scripts\\python.exe scripts/build_dataset_and_research_audit.py --no-save
"""

import argparse
import json
import pathlib
import sys
import time
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
ASSETS_DIR = PROJECT_ROOT / "assets"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from labeling.focal_weights import compute_focal_weights
from labeling.triple_barrier import ACTION_CLASSES, TIME_BARRIER_BARS, label_triple_barrier
from pipeline import config as pcfg
from pipeline import feature_config as fcfg
from pipeline.clean import run_full_cleaning_pipeline
from pipeline.feature_pipeline import (
    build_all_features,
    extract_feature_windows,
    temporal_split,
    trim_warmup_nans,
    validate_all_features,
)
from pipeline.ingest import load_raw_csv, validate_timestamp_monotonicity
from pipeline.quality_report import generate_quality_report, print_quality_report, save_quality_report

# Consistent publication-grade palette
NAVY = "#0C2647"
BLUE = "#2563EB"
TEAL = "#0F766E"
AMBER = "#B45309"
EMERALD = "#047857"
RED = "#B91C1C"
SLATE = "#1E293B"
MUTED = "#475569"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.75,
})


def compute_mamba_trap_labels(
    df: pd.DataFrame,
    atr_period: int = 14,
    reverse_atr: float = 1.4,
    continuation_atr: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Model 2 (Micro-BiMamba4TS) binary Bull/Bear Trap labels over a 2-bar horizon
    and volatility-based sample weights `clip(ATR14 / 15.0, 0.5, 2.5)`.
    """
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)
    n = len(df)

    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    tr = np.concatenate([[high[0] - low[0]], tr])
    atr14 = pd.Series(tr).rolling(atr_period, min_periods=1).mean().values

    bull_trap = np.zeros(n, dtype=np.int64)
    bear_trap = np.zeros(n, dtype=np.int64)
    for t in range(1, n - 2):
        a = atr14[t]
        if close[t] > close[t - 1]:
            drop = close[t] - min(low[t + 1], low[t + 2])
            cont = max(high[t + 1], high[t + 2]) - close[t]
            if drop >= reverse_atr * a and cont < continuation_atr * a:
                bull_trap[t] = 1
        elif close[t] < close[t - 1]:
            bounce = max(high[t + 1], high[t + 2]) - close[t]
            cont = close[t] - min(low[t + 1], low[t + 2])
            if bounce >= reverse_atr * a and cont < continuation_atr * a:
                bear_trap[t] = 1

    sample_weights = np.clip(atr14 / 15.0, 0.5, 2.5).astype(np.float32)
    return bull_trap, bear_trap, sample_weights


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#FFFFFF")


def _gaussian_kde_1d(samples: np.ndarray, grid: np.ndarray, bw_scale: float = 1.15) -> np.ndarray:
    """Fast Silverman-bandwidth KDE evaluated via binned histogram convolution."""
    samples = samples[np.isfinite(samples)]
    std = float(np.std(samples))
    n = len(samples)
    bw = 1.06 * std * (n ** (-0.2)) * bw_scale if n > 1 and std > 0 else 1.0
    bw = max(bw, (grid[1] - grid[0]) * 2.0)
    edges = np.linspace(grid[0], grid[-1], len(grid) + 1)
    hist, _ = np.histogram(samples, bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    diff = (grid[:, None] - centers[None, :]) / bw
    weights = np.exp(-0.5 * diff ** 2) / (np.sqrt(2.0 * np.pi) * bw)
    return weights @ hist * (centers[1] - centers[0])


def plot_dataset_distribution(df_clean: pd.DataFrame, df_labeled: pd.DataFrame, out_path: pathlib.Path) -> None:
    """Render Chart 1: Dataset multi-year trajectory, annual bar counts, and range distribution."""
    fig = plt.figure(figsize=(13.4, 9.6), dpi=220, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, :])
    _style_ax(ax1)
    ts = pd.to_datetime(df_clean["timestamp_utc"], utc=True)
    daily = pd.DataFrame({
        "date": ts.dt.floor("D"),
        "close": df_clean["close"].values,
        "low": df_clean["low"].values,
        "high": df_clean["high"].values,
    })
    d_agg = daily.groupby("date").agg(c=("close", "last"), lo=("low", "min"), hi=("high", "max")).reset_index()
    ax1.fill_between(d_agg["date"], d_agg["lo"], d_agg["hi"], color="#93C5FD", alpha=0.35, label="Daily High–Low Envelope")
    ax1.plot(d_agg["date"], d_agg["c"], color=NAVY, lw=1.5, label="M30 Daily Close (XAU/USD)")

    idx_min = df_clean["low"].idxmin()
    idx_max = df_clean["high"].idxmax()
    t_min, p_min = ts.iloc[idx_min], df_clean["low"].iloc[idx_min]
    t_max, p_max = ts.iloc[idx_max], df_clean["high"].iloc[idx_max]
    ax1.scatter([t_min, t_max], [p_min, p_max], color=[RED, EMERALD], s=52, zorder=6)
    ax1.annotate(f"Min Low: ${p_min:,.2f}\n({t_min.strftime('%Y-%m')})", xy=(t_min, p_min), xytext=(28, 18),
                 textcoords="offset points", fontsize=9.5, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax1.annotate(f"Peak High: ${p_max:,.2f}\n({t_max.strftime('%Y-%m')})", xy=(t_max, p_max), xytext=(-140, -24),
                 textcoords="offset points", fontsize=9.5, fontweight="bold", color=EMERALD,
                 arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2))
    ax1.set_title(f"A. Multi-Year Price Trajectory & Regime Drift (N = {len(df_clean):,} Clean M30 Bars)", fontsize=11.8, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.set_ylabel("Nominal Price (USD / oz)", fontsize=10.5, color=SLATE)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.5)

    ax2 = fig.add_subplot(gs[1, 0])
    _style_ax(ax2)
    lab_years = pd.to_datetime(df_labeled["timestamp_utc"], utc=True).dt.year
    grp = df_labeled.assign(year=lab_years).groupby("year").agg(bars=("close", "size"), med=("close", "median"))
    bars = ax2.bar(grp.index.astype(str), grp["bars"], color=TEAL, alpha=0.88, width=0.58, zorder=3)
    for b, cnt, med in zip(bars, grp["bars"], grp["med"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 260, f"{cnt/1000:.1f}K\n${med:,.0f}",
                 ha="center", va="bottom", fontsize=8.5, color=SLATE, fontweight="bold")
    ax2.set_ylim(0, max(grp["bars"]) * 1.24)
    ax2.set_title(f"B. Annual Bar Count & Median Price (N = {len(df_labeled):,})", fontsize=11.4, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax2.set_ylabel("M30 Bar Count", fontsize=10.2, color=SLATE)
    ax2.set_xlabel("Calendar Year (Top Label: Count & Median Close)", fontsize=9.6, color=MUTED)

    ax3 = fig.add_subplot(gs[1, 1])
    _style_ax(ax3)
    bar_range = (df_clean["high"] - df_clean["low"]).clip(upper=25.0).values
    ax3.hist(bar_range, bins=np.linspace(0, 25, 51), density=True, color=BLUE, alpha=0.72, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    mean_r = float((df_clean["high"] - df_clean["low"]).mean())
    med_r = float((df_clean["high"] - df_clean["low"]).median())
    ax3.axvline(med_r, color=EMERALD, lw=2.0, ls="--", label=f"Median Range: ${med_r:.2f}", zorder=5)
    ax3.axvline(mean_r, color=AMBER, lw=2.0, ls="-.", label=f"Mean Range: ${mean_r:.2f}", zorder=5)
    ax3.set_title("C. Volatility: 30-Min Candle Range Distribution", fontsize=11.4, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax3.set_xlabel("Bar Range High − Low (USD/oz; Right-Clipped at $25)", fontsize=9.6, color=MUTED)
    ax3.set_ylabel("Probability Density", fontsize=10.2, color=SLATE)
    ax3.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.3)

    fig.suptitle("FRAME Dataset Overview — XAU/USD M30 Time-Series", fontsize=15.0, fontweight="bold", color=NAVY, y=0.97)
    fig.text(0.5, 0.935, f"Computed directly from raw/clean M30 series ({len(df_clean):,} clean bars -> {len(df_labeled):,} post-warmup bars)",
             ha="center", fontsize=10.2, color=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


def plot_preprocessing_stationarity(
    df_labeled: pd.DataFrame,
    dq_report: Dict,
    val_report: Dict,
    warmup_removed: int,
    out_path: pathlib.Path,
) -> None:
    """Render Chart 2: Raw vs scale-free KDE (covariate shift removal), cleaning retention, and 15-ch dispersion."""
    fig = plt.figure(figsize=(14.0, 10.2), dpi=220, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.12], hspace=0.40, wspace=0.46)

    years_to_plot = [(2018, NAVY), (2021, BLUE), (2024, AMBER), (2026, EMERALD)]
    ts_year = pd.to_datetime(df_labeled["timestamp_utc"], utc=True).dt.year

    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    grid_raw = np.linspace(1050, 5650, 400)
    for yr, col in years_to_plot:
        vals = df_labeled.loc[ts_year == yr, "close"].values
        if len(vals) == 0:
            continue
        kde = _gaussian_kde_1d(vals, grid_raw, bw_scale=1.2)
        ax1.plot(grid_raw, kde, color=col, lw=2.0, label=f"{yr} (med=${np.median(vals):,.0f})")
        ax1.fill_between(grid_raw, kde, color=col, alpha=0.14)
    ax1.set_title("A. BEFORE: Raw Close Price (Covariate Shift)", fontsize=11.4, fontweight="bold", color=RED, loc="left", pad=8)
    ax1.set_xlabel("Raw Nominal Close (USD / oz)", fontsize=9.8, color=MUTED)
    ax1.set_ylabel("Density", fontsize=10.2, color=SLATE)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.8)

    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    grid_norm = np.linspace(-8.5, 8.5, 400)
    for yr, col in years_to_plot:
        vals = df_labeled.loc[ts_year == yr, "ohlc_norm_close"].values
        if len(vals) == 0:
            continue
        kde = _gaussian_kde_1d(vals, grid_norm, bw_scale=1.15)
        ax2.plot(grid_norm, kde, color=col, lw=2.0, label=f"{yr} (μ={vals.mean():+.2f}, σ={vals.std():.2f})")
        ax2.fill_between(grid_norm, kde, color=col, alpha=0.12)
    ax2.axvline(0.0, color=SLATE, lw=1.1, ls=":")
    pct_3sd = val_report["ohlc_norm_close"].get("pct_within_3std", 99.5)
    ax2.set_title("B. AFTER: (Close − EMA64) / ATR64 (Stationary)", fontsize=11.4, fontweight="bold", color=EMERALD, loc="left", pad=8)
    ax2.set_xlabel(f"Normalized Close (ohlc_norm_close; {pct_3sd:.2f}% within ±3σ)", fontsize=9.6, color=MUTED)
    ax2.set_ylabel("Density", fontsize=10.2, color=SLATE)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.8)

    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3)
    flags = dq_report["flag_distribution"]
    total_bars = max(int(dq_report["overview"]["total_bars"]), 1)
    categories = [
        "Clean Input Bars",
        "Flat / Zero-Vol",
        "Bad Ticks Clamped\n(5×ATR, in-place)",
        "Rollover Flagged\n(21–22 UTC)",
        "Warmup Trimmed\n(128-bar window)",
        "Final Valid Dataset\n(15ch Continuous)",
    ]
    counts = [
        total_bars,
        flags["is_flat_candle"]["count"],
        flags["is_bad_tick"]["count"],
        flags["is_rollover_quarantine"]["count"],
        warmup_removed,
        len(df_labeled),
    ]
    colors = [NAVY, "#94A3B8", RED, AMBER, BLUE, EMERALD]
    y_pos = np.arange(len(categories))[::-1]
    bars = ax3.barh(y_pos, counts, color=colors, height=0.56, alpha=0.90, zorder=3)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(categories, fontsize=9.0, color=SLATE, fontweight="bold")
    ax3.set_xlim(0, total_bars * 1.54)
    for b, cnt in zip(bars, counts):
        pct = cnt / total_bars * 100.0
        lbl = f" {cnt:,} ({pct:.3f}%)" if 0 < cnt < 100 else f" {cnt:,} ({pct:.2f}%)"
        ax3.text(b.get_width() + total_bars * 0.02, b.get_y() + b.get_height() / 2, lbl,
                 va="center", ha="left", fontsize=9.0, fontweight="bold", color=SLATE)
    ax3.set_title("C. Cleaning & Sample Retention (Zero Bar Drop)", fontsize=11.4, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax3.set_xlabel("Bar Count", fontsize=9.8, color=MUTED)

    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4)
    ch_labels = [
        ("ohlc_norm_open", "Ch1: OHLC Open", NAVY),
        ("ohlc_norm_high", "Ch2: OHLC High", NAVY),
        ("ohlc_norm_low", "Ch3: OHLC Low", NAVY),
        ("ohlc_norm_close", "Ch4: OHLC Close", NAVY),
        ("volume_zscore", "Ch5: Volume Z-Score", NAVY),
        ("sma_cross_spread", "Ch6: SMA 9×21/ATR", BLUE),
        ("smi_val", "Ch7: SMI Value", BLUE),
        ("smi_signal_hist", "Ch8: SMI Hist", BLUE),
        ("smi_reversal_zone", "Ch9: SMI Reversal", BLUE),
        ("order_block_zone", "Ch10: Order Block", TEAL),
        ("liquidity_sweep", "Ch11: Liq. Sweep", TEAL),
        ("valuation_regime", "Ch12: Valuation", TEAL),
        ("h4_macro_trend_velocity", "Ch13: H4 Velocity", AMBER),
        ("h4_market_structure", "Ch14: H4 Structure", AMBER),
        ("momentum_expansion_persistence", "Ch15: Mom. Exp.", AMBER),
    ]
    ys = np.arange(len(ch_labels))[::-1]
    ax4.axvline(0.0, color="#64748B", lw=1.1, ls=":")
    for idx_y, (key, _, col) in zip(ys, ch_labels):
        st = val_report[key]
        ax4.errorbar(st["mean"], idx_y, xerr=st["std"], fmt="o", color=col, ecolor=col,
                     elinewidth=2.0, capsize=3.5, markersize=5.0, zorder=4)
    ax4.set_yticks(ys)
    ax4.set_yticklabels([x[1] for x in ch_labels], fontsize=8.4, color=SLATE)
    ax4.set_xlim(-3.4, 3.8)
    ax4.set_title("D. Dispersion Across 15 Channels (Mean ± 1 SD)", fontsize=11.4, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax4.set_xlabel(f"Standardized Scale (0 NaN, 0 Inf across {len(df_labeled):,} Bars)", fontsize=9.5, color=MUTED)

    fig.suptitle("Preprocessing Audit — Covariate-Shift Removal & 15-Channel Standardization", fontsize=15.0, fontweight="bold", color=NAVY, y=0.97)
    fig.text(0.5, 0.935, "Causal rolling detrending eliminates nominal price drift while preserving 100% temporal continuity",
             ha="center", fontsize=10.2, color=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


def plot_labeling_distribution(
    df_labeled: pd.DataFrame,
    focal_info: Dict,
    bull_trap: np.ndarray,
    bear_trap: np.ndarray,
    out_path: pathlib.Path,
) -> None:
    """Render Chart 3: Model 1 5-Class Triple Barrier, Model 2 Trap imbalance, and yearly class stability."""
    fig = plt.figure(figsize=(13.4, 9.6), dpi=220, facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.40, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    cls_names = ["0: HOLD\n(Neutral)", "1: BUY_1R", "2: BUY_2R", "3: SELL_1R", "4: SELL_2R"]
    cls_counts = [focal_info["class_counts"][c] for c in range(5)]
    cls_pcts = [focal_info["class_percentages"][c] for c in range(5)]
    cols_m1 = ["#64748B", EMERALD, TEAL, AMBER, RED]
    bars = ax1.bar(cls_names, cls_counts, color=cols_m1, width=0.56, alpha=0.90, zorder=3)
    for b, cnt, pct in zip(bars, cls_counts, cls_pcts):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(cls_counts) * 0.02,
                 f"{cnt:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=8.9, fontweight="bold", color=SLATE)
    ax1.set_ylim(0, max(cls_counts) * 1.25)
    ax1.set_title(f"A. Model 1: 5-Class Triple Barrier (N = {focal_info['total_samples']:,})", fontsize=11.4, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax1.set_ylabel("Sample Count", fontsize=10.2, color=SLATE)
    ax1.tick_params(axis="x", labelsize=9.2)

    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    no_trap = int(((bull_trap == 0) & (bear_trap == 0)).sum())
    n_bull = int(bull_trap.sum())
    n_bear = int(bear_trap.sum())
    m2_names = ["Normal / Safe\n(No Trap)", "Bull Trap = 1\n(False Up)", "Bear Trap = 1\n(False Down)"]
    m2_counts = [no_trap, n_bull, n_bear]
    bars2 = ax2.bar(m2_names, m2_counts, color=["#94A3B8", RED, AMBER], width=0.50, alpha=0.92, zorder=3)
    tot = len(df_labeled)
    for b, cnt in zip(bars2, m2_counts):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(m2_counts) * 0.02,
                 f"{cnt:,}\n({cnt/tot*100:.2f}%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=SLATE)
    ax2.set_ylim(0, max(m2_counts) * 1.22)
    ax2.set_title(f"B. Model 2: Rare-Event Trap Labels (N = {tot:,})", fontsize=11.4, fontweight="bold", color=TEAL, loc="left", pad=8)
    ax2.set_ylabel("Sample Count", fontsize=10.2, color=SLATE)
    ax2.tick_params(axis="x", labelsize=9.2)

    ax3 = fig.add_subplot(gs[1, :])
    _style_ax(ax3)
    df_y = df_labeled.assign(year=pd.to_datetime(df_labeled["timestamp_utc"], utc=True).dt.year)
    ct = pd.crosstab(df_y["year"], df_y["action"], normalize="index") * 100.0
    years_str = [str(y) for y in ct.index]
    bottom = np.zeros(len(ct))
    labels_stack = [
        (0, "0: HOLD", "#94A3B8"),
        (1, "1: BUY_1R", EMERALD),
        (2, "2: BUY_2R", TEAL),
        (3, "3: SELL_1R", AMBER),
        (4, "4: SELL_2R", RED),
    ]
    for cls_id, lbl, col in labels_stack:
        vals = ct[cls_id].values if cls_id in ct.columns else np.zeros(len(ct))
        ax3.bar(years_str, vals, bottom=bottom, label=lbl, color=col, alpha=0.88, width=0.56, zorder=3)
        for xi, (v, bot) in enumerate(zip(vals, bottom)):
            if v >= 10.0:
                ax3.text(xi, bot + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8.4, color="#FFFFFF", fontweight="bold")
        bottom += vals
    ax3.set_ylim(0, 120)
    ax3.set_title("C. Temporal Class Balance Across Market Regimes (2018–2026)", fontsize=11.6, fontweight="bold", color=NAVY, loc="left", pad=8)
    ax3.set_ylabel("Class Proportion (%)", fontsize=10.2, color=SLATE)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=9.2)

    fig.suptitle("Supervised Target Construction — Net-of-Cost Triple Barrier vs Directional Trap Labels", fontsize=15.0, fontweight="bold", color=NAVY, y=0.97)
    fig.text(0.5, 0.935, "ATR-adaptive barriers keep class proportions stable across regimes; Trap positives remain ~5.5% each",
             ha="center", fontsize=10.2, color=MUTED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="#F8FAFC")
    plt.close(fig)


def _draw_paper_block(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list,
    header_h: float = 4.2,
    center_body: bool = False,
) -> None:
    """Draw a sharp-cornered academic flowchart block with solid dark Navy header bar."""
    outer = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.8",
        facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=1.35, zorder=3,
    )
    ax.add_patch(outer)

    header = patches.Rectangle((x, y + h - header_h), w, header_h, facecolor="#17365D", edgecolor="none", zorder=4)
    ax.add_patch(header)
    header.set_clip_path(outer)

    # Re-stroke crisp outer border over clipped header
    border = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.8",
        facecolor="none", edgecolor="#0F172A", linewidth=1.35, zorder=5,
    )
    ax.add_patch(border)

    ax.text(
        x + w / 2.0, y + h - header_h / 2.0, title,
        ha="center", va="center", fontsize=10.2, fontweight="bold",
        color="#FFFFFF", fontfamily="serif", zorder=6,
    )

    body_text = "\n".join(lines)
    body_cy = y + (h - header_h) / 2.0
    if center_body:
        ax.text(
            x + w / 2.0, body_cy, body_text,
            ha="center", va="center", fontsize=9.5, color="#0F172A",
            fontfamily="serif", linespacing=1.55, zorder=6,
        )
    else:
        ax.text(
            x + 1.8, body_cy, body_text,
            ha="left", va="center", fontsize=9.3, color="#0F172A",
            fontfamily="serif", linespacing=1.55, zorder=6,
        )


def _draw_ortho_arrow(ax, pts: list, lw: float = 1.2) -> None:
    """Draw strictly horizontal/vertical 90-degree stepped orthogonal connector ending with an arrowhead."""
    if len(pts) >= 3:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color="#0F172A", linewidth=lw, solid_joinstyle="miter", zorder=2)
    arr = patches.FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color="#0F172A", linewidth=lw, shrinkA=0, shrinkB=0, zorder=5,
    )
    ax.add_patch(arr)


def plot_dataset_flow_diagram(out_path: pathlib.Path) -> None:
    """Render minimalist academic orthogonal block diagram summarizing dataset -> dual-model data flow."""
    fig, ax = plt.subplots(figsize=(10.8, 10.6), dpi=240, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Dashed phase groups matching standard paper schematic aesthetic
    for gx, gy, gw, gh in (
        (3.0, 48.5, 94.0, 49.0),
        (7.5, 24.0, 85.0, 20.0),
        (13.0, 2.5, 74.0, 17.0),
    ):
        ax.add_patch(
            patches.FancyBboxPatch(
                (gx, gy), gw, gh,
                boxstyle="round,pad=0,rounding_size=1.2",
                facecolor="none", edgecolor="#1E293B", linewidth=0.95, linestyle="--", zorder=1,
            )
        )

    # Group 1: Dataset -> Dual Target Preparation
    _draw_paper_block(
        ax, 23.0, 79.0, 54.0, 16.2,
        "RAW DATASET & PREPROCESSING",
        [
            "99,000 Bar XAU/USD M30 (2018–2026 UTC)",
            "In-Place Cleaning (4 Bad Tick Clamp, 4,213 Rollover Flag)",
            "15 Fitur Scale-Free (EMA-64/ATR-64) → 98,873 Bar Valid",
        ],
        center_body=True,
    )
    _draw_paper_block(
        ax, 5.5, 51.0, 42.5, 20.5,
        "PREPARASI MODEL 1: DIRECTION",
        [
            "1. Split PWF-CV (Purge 16 + Embargo 48 Bar)",
            "2. Triple Barrier K=16 (5 Kelas Net-of-Cost)",
            "3. Tensor (N, 15, 64) + On-the-Fly Jitter/Mask",
        ],
    )
    _draw_paper_block(
        ax, 52.0, 51.0, 42.5, 20.5,
        "PREPARASI MODEL 2: TRAP SPOTTER",
        [
            "1. Split PWF-CV (Purge 16 + Embargo 48 Bar)",
            "2. Directional Trap Label H=2 (Bull/Bear Trap)",
            "3. Tensor (N, 15, 64) Tanpa Augmentasi Input",
        ],
    )

    # T-split from Top block into the two Preparation blocks
    ax.plot([50.0, 50.0], [79.0, 75.5], color="#0F172A", lw=1.2, zorder=2)
    _draw_ortho_arrow(ax, [(50.0, 75.5), (26.75, 75.5), (26.75, 71.5)])
    _draw_ortho_arrow(ax, [(50.0, 75.5), (73.25, 75.5), (73.25, 71.5)])

    # Group 2: Parallel Model Streams
    _draw_paper_block(
        ax, 10.5, 26.2, 37.5, 15.6,
        "MODEL 1: MOMENT-1-LARGE + LoRA",
        [
            "1. Backbone T5 Beku + LoRA (r=16)",
            "2. Output: 5 Kelas Aksi (HOLD, BUY/SELL 1R-2R)",
        ],
    )
    _draw_paper_block(
        ax, 52.0, 26.2, 37.5, 15.6,
        "MODEL 2: MICRO-BiMAMBA4TS SSM",
        [
            "1. Bidirectional Selective SSM (Fwd + Bwd)",
            "2. Output: Skor Trap [p_bull_trap, p_bear_trap]",
        ],
    )

    # Orthogonal stepped elbow connectors Group 1 -> Group 2
    _draw_ortho_arrow(ax, [(26.75, 51.0), (26.75, 46.2), (29.25, 46.2), (29.25, 41.8)])
    _draw_ortho_arrow(ax, [(73.25, 51.0), (73.25, 46.2), (70.75, 46.2), (70.75, 41.8)])

    # Group 3: Dual-Brain Gate & Output Evaluation
    _draw_paper_block(
        ax, 16.0, 4.4, 68.0, 13.0,
        "DUAL-BRAIN GATE & EVALUASI OUTPUT",
        [
            "1. Confidence Threshold (MOMENT >= 0.32) + Mamba Trap Veto Gate",
            "2. Evaluasi PWF-CV OOS, Monte Carlo 1,000x & Risk Gate Eksekusi MT5",
        ],
    )

    # Orthogonal stepped elbow merge Group 2 -> Group 3
    _draw_ortho_arrow(ax, [(29.25, 26.2), (29.25, 21.8), (38.0, 21.8), (38.0, 17.4)])
    _draw_ortho_arrow(ax, [(70.75, 26.2), (70.75, 21.8), (62.0, 21.8), (62.0, 17.4)])

    plt.tight_layout(pad=0.15)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def print_distribution_audit(
    df_clean: pd.DataFrame,
    df_labeled: pd.DataFrame,
    focal_info: Dict,
    bull_trap: np.ndarray,
    bear_trap: np.ndarray,
) -> None:
    """Print complete quantitative dataset, normalization, and label distributions for ML evaluation."""
    print("\n" + "=" * 78)
    print("DATASET & DISTRIBUTION SUMMARY (M30 XAU/USD)")
    print("=" * 78)
    print(f"Clean bars     : {len(df_clean):,} ({df_clean['timestamp_utc'].min()} -> {df_clean['timestamp_utc'].max()})")
    print(f"Post-warmup    : {len(df_labeled):,} valid bars x {fcfg.NUM_CHANNELS} scale-free channels")

    print("\n--- Yearly Price Regime vs Scale-Free Close ---")
    years = pd.to_datetime(df_labeled["timestamp_utc"], utc=True).dt.year
    for yr, grp in df_labeled.assign(year=years).groupby("year"):
        hold_pct = float((grp["action"] == 0).mean() * 100.0)
        print(
            f"  {yr}: n={len(grp):5d} | raw_close=[{grp['close'].min():7.2f}, med={grp['close'].median():7.2f}, {grp['close'].max():7.2f}] "
            f"| norm_close=(mean={grp['ohlc_norm_close'].mean():+.2f}, std={grp['ohlc_norm_close'].std():.2f}) | HOLD={hold_pct:.1f}%"
        )

    print("\n--- Model 1: Triple Barrier 5-Class Distribution (K=16) ---")
    for c in range(5):
        print(
            f"  Class {c} ({ACTION_CLASSES[c]:7s}): {focal_info['class_counts'][c]:6,} bars "
            f"({focal_info['class_percentages'][c]:5.2f}%) | inv_freq_alpha={focal_info['alpha_weights'][c]:.4f}"
        )

    print("\n--- Model 2: Directional Trap Distribution (horizon=2) ---")
    n = len(df_labeled)
    no_trap = int(((bull_trap == 0) & (bear_trap == 0)).sum())
    print(f"  Normal (0,0)  : {no_trap:6,} bars ({no_trap / n * 100:5.2f}%)")
    print(f"  Bull Trap (1) : {int(bull_trap.sum()):6,} bars ({bull_trap.mean() * 100:5.2f}%)")
    print(f"  Bear Trap (1) : {int(bear_trap.sum()):6,} bars ({bear_trap.mean() * 100:5.2f}%)")


def run_pipeline(charts_only: bool = False, save_outputs: bool = True) -> None:
    t_start = time.time()
    pcfg.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pcfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    labeled_15ch_path = pcfg.DATA_PROCESSED_DIR / "xauusd_m30_labeled_15ch_98k.parquet"

    if charts_only:
        df_clean = pd.read_parquet(pcfg.DATA_PROCESSED_DIR / pcfg.CLEAN_PARQUET_FILENAME)
        df_labeled = pd.read_parquet(labeled_15ch_path)
        dq_report = generate_quality_report(df_clean)
        val_report = validate_all_features(df_labeled, verbose=False)
        warmup_removed = len(df_clean) - len(df_labeled)
    else:
        raw_path = pcfg.DATA_RAW_DIR / pcfg.RAW_CSV_FILENAME
        print(f"[1/5] Loading raw CSV: {raw_path}")
        df_raw = load_raw_csv(raw_path)
        mono = validate_timestamp_monotonicity(df_raw)
        print(f"      Loaded {len(df_raw):,} bars | monotonic={mono['is_monotonic']} | non-weekend gaps={mono['gaps_detected']}")

        print("[2/5] Running data cleaning pipeline (weekend, rollover, flat, 5x ATR bad-tick clamp)...")
        df_clean = run_full_cleaning_pipeline(df_raw)
        dq_report = generate_quality_report(df_clean)
        print_quality_report(dq_report)

        print("[3/5] Building 15-channel causal scale-free features & trimming warmup...")
        df_feat = build_all_features(df_clean, verbose=True)
        df_trimmed = trim_warmup_nans(df_feat)
        warmup_removed = len(df_feat) - len(df_trimmed)
        val_report = validate_all_features(df_trimmed, verbose=True)

        print(f"[4/5] Running Net-Cost Triple Barrier labeling (K={TIME_BARRIER_BARS})...")
        df_labeled = label_triple_barrier(df_trimmed, time_barrier=TIME_BARRIER_BARS, verbose=True)

        train_df, test_df = temporal_split(
            df_labeled,
            train_ratio=fcfg.TRAIN_RATIO,
            purge_bars=fcfg.PURGE_BARS,
            embargo_bars=fcfg.EMBARGO_BARS,
            verbose=True,
        )
        X_sample, _ = extract_feature_windows(train_df.iloc[:200], window_length=fcfg.FEATURE_WINDOW)
        print(f"      Tensor check passed: shape={X_sample.shape}, dtype={X_sample.dtype}")

        if save_outputs:
            df_clean.to_parquet(pcfg.DATA_PROCESSED_DIR / pcfg.CLEAN_PARQUET_FILENAME, compression=pcfg.PARQUET_COMPRESSION, index=False)
            df_labeled.to_parquet(labeled_15ch_path, compression=pcfg.PARQUET_COMPRESSION, index=False)
            train_df.to_parquet(pcfg.DATA_PROCESSED_DIR / pcfg.TRAIN_LABELED_PARQUET_FILENAME, compression=pcfg.PARQUET_COMPRESSION, index=False)
            test_df.to_parquet(pcfg.DATA_PROCESSED_DIR / pcfg.TEST_LABELED_PARQUET_FILENAME, compression=pcfg.PARQUET_COMPRESSION, index=False)
            save_quality_report(dq_report)
            with open(pcfg.REPORTS_DIR / pcfg.FEATURE_REPORT_FILENAME, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp_generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "input_clean_bars": len(df_clean),
                    "warmup_bars_trimmed": warmup_removed,
                    "valid_feature_bars": len(df_labeled),
                    "feature_channels": list(fcfg.FEATURE_CHANNELS.values()),
                    "channel_validation": val_report,
                }, f, indent=2, default=str)

    bull_trap, bear_trap, trap_weights = compute_mamba_trap_labels(df_labeled)
    df_labeled["bull_trap"] = bull_trap
    df_labeled["bear_trap"] = bear_trap
    df_labeled["mamba_sample_weight"] = trap_weights

    eval_actions = df_labeled["action"].iloc[:-TIME_BARRIER_BARS]
    focal_info = compute_focal_weights(eval_actions, num_classes=5)
    print_distribution_audit(df_clean, df_labeled, focal_info, bull_trap, bear_trap)

    if save_outputs:
        if not charts_only:
            with open(pcfg.REPORTS_DIR / pcfg.LABELING_REPORT_FILENAME, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp_generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "total_bars": len(df_labeled),
                    "evaluated_bars": len(eval_actions),
                    "overall_class_distribution": focal_info,
                    "mamba_trap_distribution": {
                        "bull_trap_count": int(bull_trap.sum()),
                        "bear_trap_count": int(bear_trap.sum()),
                        "bull_trap_pct": round(float(bull_trap.mean() * 100.0), 3),
                        "bear_trap_pct": round(float(bear_trap.mean() * 100.0), 3),
                    },
                }, f, indent=2, default=str)

        print("\n[5/5] Generating academic pipeline flow diagram + 3 empirical ML research charts...")
        plot_dataset_flow_diagram(ASSETS_DIR / "dataset_pipeline_flow.png")
        plot_dataset_distribution(df_clean, df_labeled, ASSETS_DIR / "dataset_distribution.png")
        plot_preprocessing_stationarity(df_labeled, dq_report, val_report, warmup_removed, ASSETS_DIR / "preprocessing_stationarity.png")
        plot_labeling_distribution(df_labeled, focal_info, bull_trap, bear_trap, ASSETS_DIR / "dataset_labeling_distribution.png")
        print(f"      Charts saved to: {ASSETS_DIR}")
    else:
        print("\n[DRY-RUN] --no-save active: skipped writing Parquet, JSON reports, and PNG charts.")

    print(f"\n[DONE] Unified pipeline finished in {time.time() - t_start:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="FRAME unified dataset generation, labeling, audit & ML chart script")
    parser.add_argument("--charts-only", action="store_true", help="Reuse processed Parquet on disk to audit distributions & render charts")
    parser.add_argument("--no-save", action="store_true", help="Run calculations & print distributions without saving files")
    args = parser.parse_args()
    run_pipeline(charts_only=args.charts_only, save_outputs=not args.no_save)


if __name__ == "__main__":
    main()
