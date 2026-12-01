"""
Generate clean, publication-grade Dual-Brain Neural Architecture diagram
for Chapter 2 ("2. ARSITEKTUR DAN ALGORITMA AI") in README.md.

Usage:
    .venv/Scripts/python.exe scripts/generate_architecture_diagram.py
Output:
    assets/dual_brain_architecture.png
"""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch


ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "assets" / "dual_brain_architecture.png"

# Classic research-paper palette (clean white background, muted fills, dark strokes)
BG_WHITE = "#FFFFFF"
BORDER_DARK = "#111827"
BORDER_MUTED = "#64748B"
TEXT_DARK = "#0F172A"
TEXT_SUB = "#334155"

FILL_NEUTRAL = "#F8FAFC"     # Inputs, pooling, reshape, concat
FILL_FROZEN = "#EFF6FF"      # Frozen Transformer weights / encoder blocks
BORDER_FROZEN = "#1E3A8A"
FILL_TRAIN = "#FEF3C7"       # Trainable LoRA, embeddings, heads, SSM core
BORDER_TRAIN = "#92400E"
FILL_GATE = "#ECFDF5"        # Activations, gates, consensus rules
BORDER_GATE = "#065F46"
FILL_LOSS = "#F5F3FF"        # Training-only objectives
BORDER_LOSS = "#5B21B6"
FILL_HEADER = "#0F172A"      # Final output / header contrast box


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER_DARK,
        "savefig.facecolor": BG_WHITE,
    })


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    subtitle: str = "",
    fc: str = FILL_NEUTRAL,
    ec: str = BORDER_DARK,
    lw: float = 1.3,
    ls: str = "-",
    title_size: float = 9.0,
    sub_size: float = 7.4,
    title_color: str = TEXT_DARK,
    sub_color: str = TEXT_SUB,
    rounding: float = 0.5,
    zorder: int = 3,
    top_pad: float = 0.55,
    title_ratio: float = 0.36,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)

    cx = x + w / 2.0
    if title and subtitle:
        title_y = y + h - top_pad
        sub_band_top = y + h * (1.0 - title_ratio)
        sub_y = (y + 0.35 + sub_band_top) / 2.0
        ax.text(
            cx, title_y, title,
            ha="center", va="top",
            fontsize=title_size, fontweight="bold", color=title_color,
            linespacing=1.18, zorder=zorder + 1,
        )
        ax.text(
            cx, sub_y, subtitle,
            ha="center", va="center",
            fontsize=sub_size, color=sub_color,
            linespacing=1.22, zorder=zorder + 1,
        )
    elif title:
        ax.text(
            cx, y + h / 2.0, title,
            ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=title_color,
            linespacing=1.2, zorder=zorder + 1,
        )
    return patch


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = BORDER_DARK,
    lw: float = 1.4,
    ls: str = "-",
    zorder: int = 4,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_residual_skip(
    ax: plt.Axes,
    x_right: float,
    y_bot: float,
    y_top: float,
    x_arc: float,
    color: str = BORDER_FROZEN,
) -> None:
    """Clean orthogonal Transformer/ResNet residual skip connection."""
    ax.plot(
        [x_right, x_arc, x_arc],
        [y_bot, y_bot, y_top],
        color=color,
        lw=1.15,
        zorder=4,
    )
    draw_arrow(ax, x_arc, y_top, x_right, y_top, color=color, lw=1.15)


def build_diagram() -> None:
    configure_style()
    fig, ax = plt.subplots(figsize=(16.0, 12.6), dpi=300)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # =========================================================================
    # HEADER & LEGEND (y: 91.5 .. 99.0)
    # =========================================================================
    ax.text(
        50, 97.9,
        "ARSITEKTUR AI DUAL-BRAIN: XAU/USD M30 (ALUR TENSOR BOTTOM-UP)",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color=TEXT_DARK,
    )
    ax.text(
        50, 95.7,
        "Paradigma Komplementer: Transformer Foundation Model (Arah Tren Makro)  +  Bidirectional Selective SSM (Detektor Jebakan Mikro)",
        ha="center", va="center", fontsize=9.0, color=TEXT_SUB,
    )

    legend_items = [
        patches.Patch(facecolor=FILL_FROZEN, edgecolor=BORDER_FROZEN, lw=1.1, label="Bobot Pretrained Beku (Frozen)"),
        patches.Patch(facecolor=FILL_TRAIN, edgecolor=BORDER_TRAIN, lw=1.1, label="Parameter Dilatih (LoRA / SSM / Head)"),
        patches.Patch(facecolor=FILL_GATE, edgecolor=BORDER_GATE, lw=1.1, label="Gate & Konsensus Sinyal"),
        patches.Patch(facecolor=FILL_LOSS, edgecolor=BORDER_LOSS, lw=1.1, label="Objektif Training (Offline)"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.0,
        handlelength=1.4,
        columnspacing=1.5,
    )

    # =========================================================================
    # TOP: FINAL SIGNAL + DUAL-BRAIN CONSENSUS GATE (2.4) (y: 77.0 .. 91.2)
    # =========================================================================
    draw_box(
        ax, 25.0, 86.7, 50.0, 4.4,
        title="FINAL AI DECISION:   BUY   |   SELL   |   HOLD   |   HOLD (TRAP BLOCKED)",
        subtitle="Sinyal bersih diteruskan ke Sistem Manajemen Risiko & Eksekusi (Bab 3)",
        fc=FILL_HEADER, ec=BORDER_DARK, lw=1.4,
        title_size=9.1, sub_size=7.6, title_color="#FFFFFF", sub_color="#CBD5E1",
        top_pad=0.65, title_ratio=0.45,
    )

    draw_box(
        ax, 11.0, 77.0, 78.0, 8.2,
        fc="#FFFFFF", ec=BORDER_GATE, lw=1.45, rounding=0.65, zorder=2,
    )
    ax.text(
        50.0, 83.9,
        "2.4 DUAL-BRAIN CONSENSUS GATE  (Aturan Fusi Saat Inferensi)",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=BORDER_GATE, zorder=4,
    )
    draw_box(
        ax, 13.0, 77.9, 34.5, 4.9,
        title="1. Filter Keyakinan MOMENT",
        subtitle="Ambil max P(BUY_1R..SELL_2R) → conf\nWajib: conf ≥ 0.32  &  (conf − P(HOLD)) ≥ 0.01",
        fc=FILL_GATE, ec=BORDER_GATE, lw=1.1, title_size=8.3, sub_size=7.2,
        top_pad=0.50, title_ratio=0.35,
    )
    draw_box(
        ax, 52.5, 77.9, 34.5, 4.9,
        title="2. Veto Jebakan Micro-BiMamba4TS",
        subtitle="Blokir BUY jika P(Bull Trap) ≥ 0.35 (atau 0.42)\nBlokir SELL jika P(Bear Trap) ≥ 0.35 (atau 0.42)",
        fc=FILL_GATE, ec=BORDER_GATE, lw=1.1, title_size=8.3, sub_size=7.2,
        top_pad=0.50, title_ratio=0.35,
    )
    draw_arrow(ax, 47.5, 80.35, 52.5, 80.35, color=BORDER_GATE, lw=1.5)
    draw_arrow(ax, 50.0, 85.2, 50.0, 86.7, color=BORDER_DARK, lw=1.55)

    # =========================================================================
    # LEFT TOWER (2.1): MOMENT-1-LARGE + LoRA (x: 3.0 .. 48.0, y: 18.8 .. 74.2)
    # =========================================================================
    draw_box(
        ax, 3.0, 18.8, 45.0, 55.4,
        fc="#FFFFFF", ec=BORDER_MUTED, lw=1.2, ls="--", rounding=0.8, zorder=1,
    )
    # Tower title placed cleanly to the right of exit arrow (x = 19.25)
    ax.text(
        21.2, 72.9,
        "2.1 MODEL 1: MOMENT-1-large + LoRA",
        ha="left", va="center", fontsize=9.1, fontweight="bold", color=BORDER_FROZEN,
    )
    ax.text(
        21.2, 71.1,
        "341.23M Beku (99.05%)  |  3.28M Dilatih (0.954%)",
        ha="left", va="center", fontsize=7.5, color=TEXT_SUB,
    )

    # 1. Classification Head (centered at x=19.25)
    draw_box(
        ax, 5.2, 64.0, 28.1, 5.5,
        title="Classification Head → Softmax",
        subtitle="LayerNorm(1024) → Dropout(0.2) → Linear(1024 → 5)\nOutput (B, 5): [HOLD, BUY_1R, BUY_2R, SELL_1R, SELL_2R]",
        fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.25, title_size=8.3, sub_size=6.9,
        top_pad=0.55, title_ratio=0.34,
    )

    # 2.3 Training Loss Badge (to the right of Head & Pool)
    draw_box(
        ax, 35.1, 57.5, 11.7, 12.0,
        title="2.3 Loss & Optimasi",
        subtitle="Train-Only:\nDirectional\nFocal Loss\n(γ=2.0, λ=0.5)\n+ AdamW (5e-5)\n+ Composite Stop",
        fc=FILL_LOSS, ec=BORDER_LOSS, lw=1.15, ls="--",
        title_size=7.8, sub_size=6.8, title_color=BORDER_LOSS,
        top_pad=0.65, title_ratio=0.22,
    )
    draw_arrow(ax, 33.3, 66.4, 35.1, 66.4, color=BORDER_LOSS, lw=1.2, ls="--")

    # 2. Mean Pooling
    draw_box(
        ax, 5.2, 57.9, 28.1, 4.3,
        title="Patch Mean Pooling",
        subtitle="Rata-rata 8 token patch: (B, 8, 1024) → (B, 1024)",
        fc=FILL_NEUTRAL, ec=BORDER_DARK, lw=1.2, title_size=8.4, sub_size=7.2,
        top_pad=0.52, title_ratio=0.40,
    )

    # 3. Nx = 24 T5 Encoder Stack Container
    draw_box(
        ax, 5.2, 29.8, 28.1, 26.2,
        fc=FILL_FROZEN, ec=BORDER_FROZEN, lw=1.35, rounding=0.6, zorder=2,
    )
    ax.text(
        19.25, 54.6, "Nx = 24 T5-Large Encoder Layers  (d_model = 1024)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=BORDER_FROZEN, zorder=4,
    )

    # FFN Sub-block + Add & Norm
    draw_box(
        ax, 7.2, 50.1, 22.3, 2.8,
        title="Add & LayerNorm",
        fc="#FFFFFF", ec=BORDER_FROZEN, lw=1.1, title_size=8.0,
    )
    draw_box(
        ax, 7.2, 45.2, 22.3, 3.8,
        title="Feed-Forward Network (T5 Beku)",
        subtitle="MLP 2-Layer: 1024 → 2816 → 1024",
        fc=FILL_FROZEN, ec=BORDER_FROZEN, lw=1.1, title_size=7.9, sub_size=6.9,
        top_pad=0.45, title_ratio=0.42,
    )
    draw_residual_skip(ax, 29.5, 44.3, 51.5, 31.8, color=BORDER_FROZEN)

    # Attention Sub-block + Add & Norm
    draw_box(
        ax, 7.2, 41.2, 22.3, 2.8,
        title="Add & LayerNorm",
        fc="#FFFFFF", ec=BORDER_FROZEN, lw=1.1, title_size=8.0,
    )
    draw_box(
        ax, 7.2, 31.0, 22.3, 9.1,
        fc="#FFFFFF", ec=BORDER_FROZEN, lw=1.15, rounding=0.45, zorder=3,
    )
    ax.text(
        18.35, 38.9,
        "Multi-Head Self-Attention (16 Heads)",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEXT_DARK, zorder=4,
    )
    draw_box(
        ax, 8.0, 31.9, 9.9, 5.6,
        title="T5 W_q,k,v,o",
        subtitle="Bobot Beku\n(General TS)",
        fc=FILL_FROZEN, ec=BORDER_FROZEN, lw=1.0, title_size=7.5, sub_size=6.7,
        top_pad=0.65, title_ratio=0.35, zorder=4,
    )
    draw_box(
        ax, 18.7, 31.9, 10.0, 5.6,
        title="+ LoRA (r=16)",
        subtitle="A × B (α=32)\nAdaptasi XAU",
        fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.1, title_size=7.5, sub_size=6.7,
        title_color=BORDER_TRAIN, top_pad=0.65, title_ratio=0.35, zorder=4,
    )
    draw_residual_skip(ax, 29.5, 30.3, 42.6, 31.8, color=BORDER_FROZEN)

    # 4. Patch Embedding Layer
    draw_box(
        ax, 5.2, 20.3, 41.6, 7.6,
        title="PatchEmbedding15ch + Positional Encoding  →  (B, 8, 1024)",
        subtitle="Potong 64 bar menjadi 8 Patch non-overlapping (8 bar / 4 jam per patch)\nLinear(15 × 8 = 120 → 1024)  |  Train Augment: Gaussian Jitter (0.01) + Mask (10%)",
        fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.25, title_size=8.4, sub_size=7.1,
        top_pad=0.60, title_ratio=0.34,
    )

    # Left Tower vertical arrows (spine at x = 19.25)
    draw_arrow(ax, 19.25, 27.9, 19.25, 29.8, color=BORDER_DARK)
    draw_arrow(ax, 18.35, 40.1, 18.35, 41.2, color=BORDER_DARK, lw=1.1)
    draw_arrow(ax, 18.35, 44.0, 18.35, 45.2, color=BORDER_DARK, lw=1.1)
    draw_arrow(ax, 18.35, 49.0, 18.35, 50.1, color=BORDER_DARK, lw=1.1)
    draw_arrow(ax, 19.25, 56.0, 19.25, 57.9, color=BORDER_DARK)
    draw_arrow(ax, 19.25, 62.2, 19.25, 64.0, color=BORDER_DARK)
    # Exit to Consensus Gate (clear of tower header text!)
    draw_arrow(ax, 19.25, 69.5, 19.25, 77.0, color=BORDER_DARK, lw=1.5)
    ax.text(20.1, 75.55, "probs (B, 5)", fontsize=7.6, fontweight="bold", color=TEXT_SUB)

    # =========================================================================
    # RIGHT TOWER (2.2): MICRO-BiMamba4TS SSM (x: 52.0 .. 97.0, y: 18.8 .. 74.2)
    # =========================================================================
    draw_box(
        ax, 52.0, 18.8, 45.0, 55.4,
        fc="#FFFFFF", ec=BORDER_MUTED, lw=1.2, ls="--", rounding=0.8, zorder=1,
    )
    # Tower title placed cleanly to the left of mirrored exit arrow (x = 80.75)
    ax.text(
        78.8, 72.9,
        "2.2 MODEL 2: Micro-BiMamba4TS SSM",
        ha="right", va="center", fontsize=9.1, fontweight="bold", color=BORDER_TRAIN,
    )
    ax.text(
        78.8, 71.1,
        "Bidirectional S6 (Pure PyTorch)  |  310,210 Params (~1.26 MB)",
        ha="right", va="center", fontsize=7.5, color=TEXT_SUB,
    )

    # 1. Trap Classifier Head
    draw_box(
        ax, 54.3, 64.0, 40.4, 5.5,
        title="Trap Classifier MLP → Sigmoid",
        subtitle="Linear(256 → 64) → GELU → Dropout → Linear(64 → 2) → Sigmoid\nOutput (B, 2): [P(Bull Trap), P(Bear Trap)]  |  Bobot sampel: clip(ATR14/15, 0.5, 2.5)",
        fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.25, title_size=8.4, sub_size=6.9,
        top_pad=0.55, title_ratio=0.34,
    )

    # 2. Concat Final Bidirectional States
    draw_box(
        ax, 54.3, 57.9, 40.4, 4.3,
        title="Concat State Akhir Dua Arah  [h_fwd(T), h_bwd(1)]",
        subtitle="Gabungkan ringkasan momentum maju & mundur: (B, 128) + (B, 128) → (B, 256)",
        fc=FILL_NEUTRAL, ec=BORDER_DARK, lw=1.2, title_size=8.3, sub_size=7.1,
        top_pad=0.52, title_ratio=0.40,
    )

    # 3. Nx = 2 Bidirectional Selective SSM Stack Container
    draw_box(
        ax, 54.0, 29.8, 41.0, 26.2,
        fc="#FFFBEB", ec=BORDER_TRAIN, lw=1.35, rounding=0.6, zorder=2,
    )
    ax.text(
        55.4, 54.7,
        "Nx = 2 Bidirectional Selective SSM",
        ha="left", va="center", fontsize=8.0, fontweight="bold", color=BORDER_TRAIN, zorder=4,
    )
    ax.text(
        93.6, 54.7,
        "(d_model = 128, d_state = 16)",
        ha="right", va="center", fontsize=7.6, fontweight="bold", color=TEXT_SUB, zorder=4,
    )

    for lane_idx, (lx, lane_title, lane_sub) in enumerate([
        (55.4, "Forward Scan (t: 1 → 64)", "Kronologis Historis"),
        (76.0, "Backward Scan (t: 64 → 1)", "Urutan Time-Reversed (Flip)"),
    ]):
        lw_box = 17.6
        draw_box(
            ax, lx, 49.4, lw_box, 2.8,
            title="Add & LayerNorm",
            fc="#FFFFFF", ec=BORDER_TRAIN, lw=1.05, title_size=7.8,
        )
        draw_box(
            ax, lx, 34.1, lw_box, 14.3,
            fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.1, rounding=0.45, zorder=3,
        )
        ax.text(
            lx + lw_box / 2.0, 47.2,
            lane_title,
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=BORDER_TRAIN, zorder=4,
        )
        ax.text(
            lx + lw_box / 2.0, 45.6,
            lane_sub,
            ha="center", va="center", fontsize=6.7, color=TEXT_SUB, zorder=4,
        )
        draw_box(
            ax, lx + 0.8, 41.3, lw_box - 1.6, 3.3,
            title="Multiplicative Gate",
            subtitle="Linear_out( y × SiLU(z) )",
            fc=FILL_GATE, ec=BORDER_GATE, lw=0.95, title_size=7.0, sub_size=6.5,
            top_pad=0.40, title_ratio=0.42, zorder=4,
        )
        draw_box(
            ax, lx + 0.8, 37.4, lw_box - 1.6, 3.4,
            title="Selective SSM (S6)",
            subtitle="h'=Ah+Bx  (Dinamis: Δ,B,C)",
            fc="#FFFFFF", ec=BORDER_DARK, lw=0.95, title_size=7.0, sub_size=6.4,
            top_pad=0.40, title_ratio=0.42, zorder=4,
        )
        draw_box(
            ax, lx + 0.8, 34.6, lw_box - 1.6, 2.3,
            title="Split [u,z] + Conv1D(k=4) + SiLU",
            fc=FILL_NEUTRAL, ec=BORDER_DARK, lw=0.9, title_size=6.5, zorder=4,
        )
        draw_box(
            ax, lx, 30.7, lw_box, 2.3,
            title="Scan Seq (B, 64, 128)" if lane_idx == 0 else "torch.flip (B, 64, 128)",
            fc="#FFFFFF", ec=BORDER_MUTED, lw=0.95, title_size=7.2,
        )
        draw_residual_skip(ax, lx + lw_box, 31.85, 50.8, lx + lw_box + 0.85, color=BORDER_TRAIN)
        draw_arrow(ax, lx + lw_box / 2.0, 33.0, lx + lw_box / 2.0, 34.1, color=BORDER_DARK, lw=1.05)
        draw_arrow(ax, lx + lw_box / 2.0, 48.4, lx + lw_box / 2.0, 49.4, color=BORDER_DARK, lw=1.05)
        ax.plot([lx + lw_box / 2.0, lx + lw_box / 2.0], [52.2, 53.2], color=BORDER_DARK, lw=1.25, zorder=4)

    # Central collector line -> Concat (zero text intersection!)
    ax.plot([64.2, 84.8], [53.2, 53.2], color=BORDER_DARK, lw=1.25, zorder=4)
    draw_arrow(ax, 74.5, 53.2, 74.5, 57.9, color=BORDER_DARK, lw=1.35)

    # 4. Permute + Input Projection
    draw_box(
        ax, 54.3, 20.3, 40.4, 7.6,
        title="Permute & Channel Projection  →  (B, 64, 128)",
        subtitle="(B, 15, 64) → (B, 64, 15) → Linear(15 → 128) + LayerNorm\nResolusi penuh 64 candle M30 (tanpa patching & tanpa jitter/masking)",
        fc=FILL_TRAIN, ec=BORDER_TRAIN, lw=1.25, title_size=8.4, sub_size=7.0,
        top_pad=0.60, title_ratio=0.34,
    )

    # Arrow split from Proj to Dual Lanes
    ax.plot([74.5, 74.5], [27.9, 28.9], color=BORDER_DARK, lw=1.4, zorder=4)
    ax.plot([64.2, 84.8], [28.9, 28.9], color=BORDER_DARK, lw=1.4, zorder=4)
    draw_arrow(ax, 64.2, 28.9, 64.2, 30.8, color=BORDER_DARK, lw=1.3)
    draw_arrow(ax, 84.8, 28.9, 84.8, 30.8, color=BORDER_DARK, lw=1.3)

    # Concat -> Head -> Mirrored Exit at x = 80.75 (clear of tower header text!)
    draw_arrow(ax, 74.5, 62.2, 74.5, 64.0, color=BORDER_DARK)
    draw_arrow(ax, 80.75, 69.5, 80.75, 77.0, color=BORDER_DARK, lw=1.5)
    ax.text(81.6, 75.55, "[p_bull, p_bear] (B, 2)", fontsize=7.6, fontweight="bold", color=TEXT_SUB)

    # =========================================================================
    # BOTTOM: SHARED INPUT TENSOR & 15 FEATURES (y: 1.0 .. 17.5)
    # =========================================================================
    draw_box(
        ax, 21.0, 10.6, 58.0, 5.5,
        title="SHARED INPUT TENSOR:   X ∈ ℝ^(B × 15 × 64)   (Scale-Free Stationary Features)",
        subtitle="64 Bar M30 Berurutan (32 Jam Lookback)  ×  15 Channel Ternormalisasi EMA-64 / ATR-64  (Dari Bab 1)",
        fc=FILL_NEUTRAL, ec=BORDER_DARK, lw=1.5, title_size=9.1, sub_size=7.6,
        top_pad=0.65, title_ratio=0.40,
    )

    ax.plot([50.0, 50.0], [16.1, 17.5], color=BORDER_DARK, lw=1.55, zorder=4)
    ax.plot([25.5, 74.5], [17.5, 17.5], color=BORDER_DARK, lw=1.55, zorder=4)
    draw_arrow(ax, 25.5, 17.5, 25.5, 20.3, color=BORDER_DARK, lw=1.5)
    draw_arrow(ax, 74.5, 17.5, 74.5, 20.3, color=BORDER_DARK, lw=1.5)

    draw_box(
        ax, 3.0, 1.0, 94.0, 8.2,
        fc="#FFFFFF", ec=BORDER_MUTED, lw=1.1, rounding=0.6, zorder=2,
    )
    ax.text(
        50.0, 7.9,
        "15 CHANNEL FITUR INPUT (XAU/USD M30 — IDENTIK UNTUK KEDUA MODEL)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEXT_SUB,
    )
    draw_arrow(ax, 50.0, 9.2, 50.0, 10.6, color=BORDER_MUTED, lw=1.25)

    feat_groups = [
        (4.2,  21.5, "Ch 1–4: Harga OHLC Norm", "Open, High, Low, Close\n(Scale-Free vs EMA64/ATR64)"),
        (26.7, 23.5, "Ch 5–9: Volume & Momentum", "Vol Z-Score, MA Cross (9×21),\nSMI Val, SMI Hist, SMI Zone"),
        (51.2, 22.0, "Ch 10–12: Market Structure", "Order Block Zone, Liquidity\nSweep, Valuation Regime"),
        (74.2, 21.6, "Ch 13–15: Konteks H4 Makro", "H4 Macro Velocity, H4 Ribbon,\nExpansion Persistence"),
    ]
    for fx, fw, ft, fs in feat_groups:
        draw_box(
            ax, fx, 1.8, fw, 5.1,
            title=ft, subtitle=fs,
            fc=FILL_NEUTRAL, ec="#94A3B8", lw=0.95, title_size=7.5, sub_size=6.6,
            top_pad=0.52, title_ratio=0.38,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {OUT_PATH}")


if __name__ == "__main__":
    build_diagram()
