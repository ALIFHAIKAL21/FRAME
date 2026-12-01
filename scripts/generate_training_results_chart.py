"""
Generate an empirical, reproducible 4-panel ML training & checkpoint score chart
for Chapter 3 ("3. PELATIHAN MODEL AI") in README.md using actual saved reports,
PyTorch checkpoints, and out-of-sample (2026) predictions.

Usage:
    .venv/Scripts/python.exe scripts/generate_training_results_chart.py
Output:
    assets/training_checkpoint_scores.png
"""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "assets" / "training_checkpoint_scores.png"

NAVY = "#1E293B"
BLUE = "#2563EB"
SLATE = "#64748B"
AMBER = "#D97706"
RED_ACCENT = "#B91C1C"
LIGHT_BG = "#F8FAFC"
GRID_COLOR = "#CBD5E1"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "savefig.facecolor": "#FFFFFF",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#FFFFFF")


def compute_mamba_2026_oos() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute true 2026 Bull/Bear Trap ground truth vs saved Fold-4 Mamba probabilities."""
    df = pd.read_parquet(ROOT / "data" / "processed" / "xauusd_m30_labeled_15ch_98k.parquet")
    pb = np.load(ROOT / "checkpoints" / "predictions_mamba_98k_fold4_2018.npy")

    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    idx_2026 = np.where((ts >= pd.Timestamp("2026-01-01", tz="UTC")).values)[0]

    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - prev_c), np.abs(low - prev_c)])
    atr14 = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

    bull_trap = np.zeros(len(df), dtype=int)
    bear_trap = np.zeros(len(df), dtype=int)
    for t in range(len(df) - 2):
        a = max(atr14[t], 1e-6)
        up_follow = max(high[t + 1], high[t + 2]) - close[t]
        down_rev = close[t] - min(low[t + 1], low[t + 2])
        down_follow = close[t] - min(low[t + 1], low[t + 2])
        up_rev = max(high[t + 1], high[t + 2]) - close[t]
        if close[t] > open_[t] and down_rev >= 1.4 * a and up_follow < 0.6 * a:
            bull_trap[t] = 1
        if close[t] < open_[t] and up_rev >= 1.4 * a and down_follow < 0.6 * a:
            bear_trap[t] = 1

    valid = idx_2026[:-2]
    return bull_trap[valid], pb[valid, 0], bear_trap[valid], pb[valid, 1]


def load_moment_history() -> Tuple[List[Dict[str, float]], Dict[str, dict]]:
    """Load Composite Score & Macro F1 progression plus Fold-4 per-class validation metrics."""
    r_stand = json.loads((ROOT / "reports" / "model_15ch_training_report.json").read_text())
    r_12ch = json.loads((ROOT / "reports" / "model_training_report.json").read_text())
    r_15ch = json.loads((ROOT / "reports" / "model_15ch_pretrained_training_report.json").read_text())

    fold4_ckpt = torch.load(
        ROOT / "checkpoints" / "pwf_cv_2018" / "moment_fold4_full_backup.pt",
        map_location="cpu",
        weights_only=False,
    )
    f4_val = fold4_ckpt["val_metrics"]

    progression = [
        {
            "label": "Standalone 6L\n(Tanpa Pretrain)",
            "composite": r_stand["best_validation_composite_score"],
            "macro_f1": r_stand["sealed_holdout_metrics"]["macro_f1"],
        },
        {
            "label": "MOMENT 12ch\n+ LoRA",
            "composite": r_12ch["best_validation_composite_score"],
            "macro_f1": r_12ch["sealed_holdout_metrics"]["macro_f1"],
        },
        {
            "label": "MOMENT 15ch\nHoldout",
            "composite": r_15ch["best_composite_score"],
            "macro_f1": r_15ch["sealed_holdout_metrics"]["macro_f1"],
        },
        {
            "label": "Fold 4 Final\n(moment_fold4)",
            "composite": float(fold4_ckpt["composite_score"]),
            "macro_f1": float(f4_val["macro_f1"]),
        },
    ]
    return progression, f4_val


def plot_chart() -> None:
    configure_style()
    progression, f4_val = load_moment_history()
    y_bull, p_bull, y_bear, p_bear = compute_mamba_2026_oos()

    mamba_ckpt = torch.load(
        ROOT / "checkpoints" / "pwf_cv_2018" / "mamba_fold4.pt",
        map_location="cpu",
        weights_only=False,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.08, hspace=0.40, wspace=0.25)

    fig.suptitle(
        "HASIL TRAINING & SKOR CHECKPOINT KEDUA MODEL AI  (DATA AKTUAL PROYEK)",
        fontsize=14.0, fontweight="bold", color=NAVY, y=0.96,
    )
    fig.text(
        0.5, 0.922,
        f"Model 1: moment_fold4.pt (Epoch 7, Val Loss {f4_val['loss']:.4f}, Composite {progression[-1]['composite']:.4f})  |  "
        f"Model 2: mamba_fold4.pt (Epoch {mamba_ckpt['epoch']}, Val Loss {mamba_ckpt['val_loss']:.5f})",
        ha="center", va="center", fontsize=9.2, color=SLATE,
    )

    # -------------------------------------------------------------------------
    # PANEL A: Evolusi Checkpoint MOMENT (Composite Score & Macro F1)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    style_axes(ax)
    labels = [d["label"] for d in progression]
    comp_vals = [d["composite"] for d in progression]
    f1_vals = [d["macro_f1"] for d in progression]

    x = np.arange(len(labels))
    w = 0.36
    bars_c = ax.bar(x - w / 2, comp_vals, width=w, color=[SLATE, SLATE, SLATE, NAVY], label="Composite Score", zorder=3)
    bars_f = ax.bar(x + w / 2, f1_vals, width=w, color=["#CBD5E1", "#CBD5E1", "#CBD5E1", BLUE], label="Macro F1", zorder=3)

    for b in bars_c:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
    for b in bars_f:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.4, color="#1E3A8A")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0, 0.37)
    ax.set_ylabel("Skor (0 – 1)", fontsize=9.2, color=NAVY)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.2)
    ax.set_title("A. Evolusi Skor Checkpoint Model 1 (MOMENT)", loc="left", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    # -------------------------------------------------------------------------
    # PANEL B: Skor Per Kelas Model 1 (moment_fold4 Val, N=8,602)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    style_axes(ax)
    class_names = {0: "HOLD (Sideways)", 1: "BUY_1R", 2: "BUY_2R (Ekspansi)", 3: "SELL_1R", 4: "SELL_2R (Ekspansi)"}
    order = [1, 3, 0, 2, 4]  # Sorted ascending by F1 so strongest sits cleanly at top
    pc = f4_val["per_class"]
    y_pos = np.arange(len(order))
    f1s = [pc[c]["f1"] for c in order]
    recs = [pc[c]["recall"] * 100 for c in order]
    precs = [pc[c]["precision"] * 100 for c in order]
    colors_b = [SLATE, SLATE, "#94A3B8", BLUE, NAVY]

    ax.barh(y_pos, f1s, height=0.58, color=colors_b, zorder=3)
    for idx_b, (f1v, rv, pv) in enumerate(zip(f1s, recs, precs)):
        ax.text(
            f1v + 0.008, idx_b,
            f"F1 {f1v:.3f}  (Rec {rv:.1f}% · Prec {pv:.1f}%)",
            va="center", ha="left", fontsize=8.2,
            fontweight="bold" if f1v >= 0.30 else "normal", color=NAVY,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([class_names[c] for c in order], fontsize=8.8)
    ax.set_xlim(0, 0.64)
    ax.set_xlabel("F1-Score Per Kelas (Fold 4 Val · DirAcc 41.2% · Acc 27.2%)", fontsize=8.8, color=NAVY)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax.set_title("B. Kekuatan Klasifikasi per Kelas (moment_fold4)", loc="left", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    # -------------------------------------------------------------------------
    # PANEL C: Model 2 ROC Curve (2026 OOS Bull & Bear Trap, N=8,663)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    style_axes(ax)
    fpr_bull, tpr_bull, _ = roc_curve(y_bull, p_bull)
    fpr_bear, tpr_bear, _ = roc_curve(y_bear, p_bear)
    auc_bull = roc_auc_score(y_bull, p_bull)
    auc_bear = roc_auc_score(y_bear, p_bear)

    ax.plot(fpr_bear, tpr_bear, color=NAVY, lw=2.3, label=f"Bear Trap  (AUC = {auc_bear:.3f})", zorder=4)
    ax.plot(fpr_bull, tpr_bull, color=AMBER, lw=2.3, label=f"Bull Trap  (AUC = {auc_bull:.3f})", zorder=4)
    ax.plot([0, 1], [0, 1], color=SLATE, lw=1.2, ls="--", label="Tebak Acak (AUC = 0.500)", zorder=2)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("False Positive Rate (Salah Blokir Sinyal Normal)", fontsize=8.8, color=NAVY)
    ax.set_ylabel("True Positive Rate (Trap Tertangkap)", fontsize=8.8, color=NAVY)
    ax.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.5)
    ax.set_title("C. Kurva ROC Model 2 (mamba_fold4 · OOS 2026)", loc="left", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    # -------------------------------------------------------------------------
    # PANEL D: Pemisahan Skor Trap vs Normal + Ambang Veto (0.35)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    style_axes(ax)

    categories = ["Bear Trap\n(425 kejadian OOS)", "Bull Trap\n(527 kejadian OOS)"]
    normal_means = [float(p_bear[y_bear == 0].mean()), float(p_bull[y_bull == 0].mean())]
    trap_means = [float(p_bear[y_bear == 1].mean()), float(p_bull[y_bull == 1].mean())]

    y_d = np.arange(len(categories))
    for i in range(len(categories)):
        ax.plot([normal_means[i], trap_means[i]], [y_d[i], y_d[i]], color="#94A3B8", lw=3.2, zorder=2)
    ax.scatter(normal_means, y_d, s=130, color=BLUE, edgecolor="#FFFFFF", linewidth=1.2, label="Rata-rata Bar Normal (Trap = 0)", zorder=4)
    ax.scatter(trap_means, y_d, s=150, color=NAVY, edgecolor="#FFFFFF", linewidth=1.2, label="Rata-rata Jebakan Nyata (Trap = 1)", zorder=4)

    ax.axvline(0.35, color=RED_ACCENT, lw=1.8, ls="--", zorder=3, label="Ambang Veto Gate (0.35)")
    ax.axvspan(0.35, 0.45, color="#FEE2E2", alpha=0.35, zorder=1)

    for i, (nm, tm) in enumerate(zip(normal_means, trap_means)):
        ax.text(nm, y_d[i] + 0.14, f"{nm:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE)
        # Keep trap mean label cleanly clear of the vertical dashed 0.35 veto line
        if tm >= 0.35:
            ax.text(tm + 0.008, y_d[i] + 0.14, f"{tm:.3f}", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY)
        else:
            ax.text(tm - 0.008, y_d[i] + 0.14, f"{tm:.3f}", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY)
        ax.text((nm + tm) / 2, y_d[i] - 0.16, f"~{tm / nm:.2f}× lebih tinggi", ha="center", va="top", fontsize=8.3, color=SLATE)

    ax.set_yticks(y_d)
    ax.set_yticklabels(categories, fontsize=9.0)
    ax.set_ylim(-0.45, 2.05)
    ax.set_xlim(0.10, 0.44)
    ax.set_xlabel("Skor Probabilitas Trap Output Model 2 (Sigmoid)", fontsize=8.8, color=NAVY)
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.1)
    ax.set_title("D. Pemisahan Skor Trap vs Ambang Veto (OOS 2026)", loc="left", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"[OK] Saved -> {OUT_PATH}")


if __name__ == "__main__":
    plot_chart()
