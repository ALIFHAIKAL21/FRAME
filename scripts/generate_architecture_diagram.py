"""
Generate clean, executive top-down Dual-Brain Neural Architecture diagram
for Chapter 2 ("2. ARSITEKTUR DAN ALGORITMA AI") in README.md.

Design priorities:
- Minimalist research-paper aesthetic (white canvas, dark navy header bars, crisp dark borders).
- Top-down reading flow aligned with README scrolling & Chapter 1 flowchart.
- Large legible typography sized specifically for ~900px GitHub README rendering.
- Shared building blocks without duplicate visual clutter.

Usage:
    .venv/Scripts/python.exe scripts/generate_architecture_diagram.py
Output:
    assets/dual_brain_architecture_v2.png
"""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch


ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "assets" / "dual_brain_architecture_v2.png"

# Cohesive minimalist research palette
BG_WHITE = "#FFFFFF"
NAVY = "#1E293B"         # Header bar fill (matches minimalist reference style)
INK = "#0F172A"          # Primary borders & titles
MUTED_INK = "#475569"    # Secondary body text
LINE_GRAY = "#94A3B8"    # Subtle inner dividers

SURFACE_CARD = "#FFFFFF"
SURFACE_SUBTLE = "#F8FAFC"
SURFACE_FROZEN = "#EFF6FF"   # Soft tint for frozen pretrained parts
BORDER_FROZEN = "#1E40AF"
SURFACE_TRAIN = "#FEF3C7"    # Soft tint for trainable LoRA/SSM/Heads
BORDER_TRAIN = "#92400E"
SURFACE_TRAIN_OBJ = "#F1F5F9"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "savefig.facecolor": BG_WHITE,
    })


def draw_rect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = SURFACE_CARD,
    ec: str = INK,
    lw: float = 1.25,
    ls: str = "-",
    rounding: float = 0.45,
    zorder: int = 2,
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
    return patch


def draw_header_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    header_sub: str = "",
    header_h: float = 4.2,
    fc: str = SURFACE_CARD,
    ec: str = INK,
    header_fc: str = NAVY,
    lw: float = 1.4,
    zorder: int = 2,
) -> None:
    """Draw a clean card with a dark-navy header band (zero overlapping inner borders)."""
    draw_rect(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, rounding=0.5, zorder=zorder)
    draw_rect(
        ax, x, y + h - header_h, w, header_h,
        fc=header_fc, ec=ec, lw=lw, rounding=0.45, zorder=zorder + 1,
    )
    ax.add_patch(
        patches.Rectangle(
            (x + 0.08, y + h - header_h),
            w - 0.16,
            0.55,
            facecolor=header_fc,
            edgecolor="none",
            zorder=zorder + 2,
        )
    )
    cx = x + w / 2.0
    if header_sub:
        ax.text(
            cx, y + h - header_h * 0.35, header_text,
            ha="center", va="center", fontsize=10.2, fontweight="bold",
            color="#FFFFFF", zorder=zorder + 3,
        )
        ax.text(
            cx, y + h - header_h * 0.74, header_sub,
            ha="center", va="center", fontsize=8.4,
            color="#CBD5E1", zorder=zorder + 3,
        )
    else:
        ax.text(
            cx, y + h - header_h * 0.5, header_text,
            ha="center", va="center", fontsize=10.2, fontweight="bold",
            color="#FFFFFF", zorder=zorder + 3,
        )


def draw_step_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str = SURFACE_SUBTLE,
    ec: str = INK,
    lw: float = 1.1,
    badge: str = "",
    badge_fc: str = SURFACE_TRAIN,
    badge_ec: str = BORDER_TRAIN,
    title_size: float = 9.2,
    body_size: float = 8.1,
    zorder: int = 4,
) -> None:
    """Crisp flat block with generous pill width and non-overlapping body spacing."""
    draw_rect(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, rounding=0.4, zorder=zorder)
    title_y = y + h - 0.58
    if badge:
        ax.text(
            x + 1.0, title_y, title,
            ha="left", va="top", fontsize=title_size, fontweight="bold",
            color=INK, zorder=zorder + 1,
        )
        # Generous width per uppercase character so text never touches badge border
        bw = max(6.8, len(badge) * 0.68 + 1.8)
        bh = 1.9
        bx = x + w - bw - 0.75
        by = y + h - bh - 0.36
        draw_rect(
            ax, bx, by, bw, bh,
            fc=badge_fc, ec=badge_ec, lw=0.9, rounding=0.35, zorder=zorder + 1,
        )
        ax.text(
            bx + bw / 2.0, by + bh / 2.0, badge,
            ha="center", va="center", fontsize=7.3, fontweight="bold",
            color=badge_ec, zorder=zorder + 2,
        )
        if body:
            ax.text(
                x + 1.0, y + (h - 2.45) * 0.48 + 0.15, body,
                ha="left", va="center", fontsize=body_size, color=MUTED_INK,
                linespacing=1.30, zorder=zorder + 1,
            )
    else:
        ax.text(
            x + w / 2.0, title_y, title,
            ha="center", va="top", fontsize=title_size, fontweight="bold",
            color=INK, zorder=zorder + 1,
        )
        if body:
            ax.text(
                x + w / 2.0, y + (h - 2.35) * 0.48 + 0.15, body,
                ha="center", va="center", fontsize=body_size, color=MUTED_INK,
                linespacing=1.30, zorder=zorder + 1,
            )


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = INK,
    lw: float = 1.45,
    zorder: int = 5,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.5,head_width=0.3",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def build_diagram() -> None:
    configure_style()
    fig, ax = plt.subplots(figsize=(13.2, 13.8), dpi=300)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # =========================================================================
    # HEADER & COMPACT LEGEND (y: 92.2 .. 99.0)
    # =========================================================================
    ax.text(
        50, 97.8,
        "ARSITEKTUR AI DUAL-BRAIN  —  XAU/USD M30",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color=INK,
    )
    ax.text(
        50, 95.5,
        "Alur Top-Down: Tensor Bersama (15 Fitur × 64 Bar)  →  2 Model Komplementer  →  Gerbang Konsensus",
        ha="center", va="center", fontsize=9.4, color=MUTED_INK,
    )

    legend_items = [
        patches.Patch(facecolor=SURFACE_FROZEN, edgecolor=BORDER_FROZEN, lw=1.0, label="Komponen Pretrained Beku"),
        patches.Patch(facecolor=SURFACE_TRAIN, edgecolor=BORDER_TRAIN, lw=1.0, label="Komponen Dilatih (LoRA / SSM / Head)"),
        patches.Patch(facecolor=SURFACE_CARD, edgecolor=INK, lw=1.1, label="Operasi / Gate / Pooling"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=8.6,
        handlelength=1.5,
        columnspacing=1.8,
    )

    # =========================================================================
    # ROW 1 (TOP): SHARED INPUT TENSOR & 15 FEATURES (y: 78.6 .. 90.0)
    # =========================================================================
    draw_header_card(
        ax, 3.0, 78.6, 94.0, 11.4,
        header_text="INPUT BERSAMA:  Tensor X ∈ ℝ^(B × 15 × 64)   (64 Bar M30 = 32 Jam Terakhir)",
        header_h=3.1,
    )
    feat_groups = [
        (4.5,  21.5, "Ch 1–4: Harga OHLC", "Open, High, Low, Close\nNormalisasi EMA-64 / ATR-64"),
        (27.2, 22.8, "Ch 5–9: Vol & Momentum", "Volume Z-Score, MA 9×21,\nSMI Value, Hist, Reversal Zone"),
        (51.2, 22.0, "Ch 10–12: Struktur SMC", "Order Block Zone, Liquidity\nSweep, Valuation Regime"),
        (74.4, 21.1, "Ch 13–15: Konteks H4", "H4 Macro Velocity, Ribbon\nAlignment, Persistence"),
    ]
    for fx, fw, ft, fs in feat_groups:
        draw_step_box(
            ax, fx, 79.7, fw, 6.2,
            title=ft, body=fs,
            fc=SURFACE_SUBTLE, ec=LINE_GRAY, lw=1.0,
            title_size=8.8, body_size=8.0,
        )

    ax.plot([50.0, 50.0], [78.6, 76.9], color=INK, lw=1.6, zorder=4)
    ax.plot([25.8, 74.2], [76.9, 76.9], color=INK, lw=1.6, zorder=4)
    draw_arrow(ax, 25.8, 76.9, 25.8, 74.8, color=INK, lw=1.55)
    draw_arrow(ax, 74.2, 76.9, 74.2, 74.8, color=INK, lw=1.55)

    # =========================================================================
    # ROW 2 LEFT: 2.1 MODEL 1 — MOMENT-1-LARGE + LoRA (x: 3.0 .. 48.6, y: 24.5 .. 74.8)
    # =========================================================================
    draw_header_card(
        ax, 3.0, 24.5, 45.6, 50.3,
        header_text="2.1 MODEL 1: MOMENT-1-large + LoRA (Penentu Arah)",
        header_sub="Transformer T5-Large  ·  341.23M Beku (99.05%)  |  3.28M Dilatih (0.954%)",
        header_h=4.6,
    )

    # Step 1: Patch Embedding (concise copy so generous margin on right)
    draw_step_box(
        ax, 5.0, 62.5, 41.6, 6.5,
        title="1. PatchEmbedding15ch  →  (B, 8, 1024)",
        body="• 64 bar → 8 patch (4 jam) → Linear(120 → 1024) + PosEmb\n• Training saja: Jitter (σ=0.01) + Patch Masking (10%)",
        fc=SURFACE_TRAIN, ec=BORDER_TRAIN, lw=1.1,
        badge="DILATIH", badge_fc="#FFFFFF", badge_ec=BORDER_TRAIN,
        title_size=9.1, body_size=8.0,
    )
    draw_arrow(ax, 25.8, 62.5, 25.8, 60.7, color=INK)

    # Step 2: 24x T5 Encoder Stack
    draw_step_box(
        ax, 5.0, 46.9, 41.6, 13.8,
        title="2. T5 Encoder (24 Layer, d=1024)",
        body="", fc=SURFACE_FROZEN, ec=BORDER_FROZEN, lw=1.15,
        badge="BEKU + LoRA", badge_fc=SURFACE_CARD, badge_ec=BORDER_FROZEN,
        title_size=9.1,
    )
    draw_step_box(
        ax, 6.4, 52.7, 38.8, 5.1,
        title="Multi-Head Attention (16 Heads) + Add & Norm",
        body="W_q,k,v,o [Beku]  +  LoRA (r=16, α=32) [Dilatih]",
        fc=SURFACE_CARD, ec=BORDER_FROZEN, lw=1.0, title_size=8.7, body_size=8.0,
    )
    draw_step_box(
        ax, 6.4, 47.9, 38.8, 4.1,
        title="Feed-Forward Network + Add & Norm",
        body="MLP Beku (1024 → 2816 → 1024)  |  Konteks global antar-blok",
        fc=SURFACE_CARD, ec=LINE_GRAY, lw=0.95, title_size=8.7, body_size=8.0,
    )
    draw_arrow(ax, 25.8, 46.9, 25.8, 45.1, color=INK)

    # Step 3: Mean Pooling + Head
    draw_step_box(
        ax, 5.0, 37.7, 41.6, 7.4,
        title="3. Mean Pool & Head  →  (B, 5)",
        body="• Mean Pool 8 patch: (B, 8, 1024) → (B, 1024)\n• LayerNorm → Dropout(0.2) → Linear(1024 → 5) → Softmax\n• Output: [HOLD, BUY_1R, BUY_2R, SELL_1R, SELL_2R]",
        fc=SURFACE_TRAIN, ec=BORDER_TRAIN, lw=1.1,
        badge="DILATIH", badge_fc="#FFFFFF", badge_ec=BORDER_TRAIN,
        title_size=9.1, body_size=8.0,
    )

    # Integrated Footer: 2.3 Training & Loss
    draw_step_box(
        ax, 5.0, 26.0, 41.6, 10.4,
        title="2.3 Training & Loss MOMENT",
        body="• DirectionalFocalLoss: Focal (γ=2.0) + DirAux (λ=0.5)\n• Bobot Kelas α = [0.30, 1.10, 1.20, 1.10, 1.20]\n• AdamW (lr=5e-5), AMP FP16, Warmup + Cosine Annealing\n• Early Stop: Composite Score (≥ 500 sinyal aktif)",
        fc=SURFACE_TRAIN_OBJ, ec=LINE_GRAY, lw=1.05,
        badge="TRAIN ONLY", badge_fc="#FFFFFF", badge_ec=MUTED_INK,
        title_size=9.1, body_size=7.9,
    )

    # =========================================================================
    # ROW 2 RIGHT: 2.2 MODEL 2 — MICRO-BiMamba4TS SSM (x: 51.4 .. 97.0, y: 24.5 .. 74.8)
    # =========================================================================
    draw_header_card(
        ax, 51.4, 24.5, 45.6, 50.3,
        header_text="2.2 MODEL 2: Micro-BiMamba4TS SSM (Trap Spotter)",
        header_sub="Bidirectional S6 Pure PyTorch  ·  310,210 Params (~1.26 MB)  ·  O(L)",
        header_h=4.6,
    )

    # Step 1: Permute & Channel Projection
    draw_step_box(
        ax, 53.4, 62.5, 41.6, 6.5,
        title="1. Permute & Proyeksi  →  (B, 64, 128)",
        body="• (B, 15, 64) → (B, 64, 15) → Linear(15 → 128) + LayerNorm\n• Resolusi penuh 64 candle M30 (tanpa patch & augmentasi)",
        fc=SURFACE_TRAIN, ec=BORDER_TRAIN, lw=1.1,
        badge="DILATIH", badge_fc="#FFFFFF", badge_ec=BORDER_TRAIN,
        title_size=9.1, body_size=8.0,
    )
    draw_arrow(ax, 74.2, 62.5, 74.2, 60.7, color=INK)

    # Step 2: Clean Unified Bidirectional Selective SSM Block
    draw_step_box(
        ax, 53.4, 46.9, 41.6, 13.8,
        title="2. Dual-Scan SSM (2 Layer, d=128)",
        body="", fc="#FFFBEB", ec=BORDER_TRAIN, lw=1.15,
        badge="2 ARAH (N=16)", badge_fc="#FFFFFF", badge_ec=BORDER_TRAIN,
        title_size=9.1,
    )
    draw_rect(ax, 54.8, 55.4, 18.8, 2.5, fc="#FFFFFF", ec=BORDER_TRAIN, lw=0.95, rounding=0.35, zorder=5)
    ax.text(64.2, 56.65, "Forward Scan (t: 1 → 64)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=BORDER_TRAIN, zorder=6)
    draw_rect(ax, 74.8, 55.4, 18.8, 2.5, fc="#FFFFFF", ec=BORDER_TRAIN, lw=0.95, rounding=0.35, zorder=5)
    ax.text(84.2, 56.65, "Backward Scan (t: 64 → 1)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=BORDER_TRAIN, zorder=6)

    draw_step_box(
        ax, 54.8, 47.9, 38.8, 6.8,
        title="Mesin FastSelectiveSSM (Identik di Kedua Arah)",
        body="1. Split [u, z] → Causal Conv1D (k=4) + aktivasi SiLU\n2. State Kontinu: h'(t) = Ah(t) + Bx(t)  [Δ, B, C adaptif]\n3. Gating & Residual: Linear_out(y × SiLU(z)) → Add & Norm",
        fc="#FFFFFF", ec=LINE_GRAY, lw=0.95, title_size=8.6, body_size=7.9,
    )
    draw_arrow(ax, 74.2, 46.9, 74.2, 45.1, color=INK)

    # Step 3: Concat + Trap Head
    draw_step_box(
        ax, 53.4, 37.7, 41.6, 7.4,
        title="3. Concat & Trap Head  →  (B, 2)",
        body="• State akhir [h_fwd, h_bwd]: (B, 128) + (B, 128) → (B, 256)\n• Linear(256 → 64) → GELU → Dropout → Linear(64 → 2) → Sigmoid\n• Output Independen: [P(Bull Trap), P(Bear Trap)]",
        fc=SURFACE_TRAIN, ec=BORDER_TRAIN, lw=1.1,
        badge="DILATIH", badge_fc="#FFFFFF", badge_ec=BORDER_TRAIN,
        title_size=9.1, body_size=8.0,
    )

    # Integrated Footer: Target & Pembobotan
    draw_step_box(
        ax, 53.4, 26.0, 41.6, 10.4,
        title="2.3 Target & Bobot Trap Mamba",
        body="• Target Biner H = 2 bar (1 jam): Bull Trap & Bear Trap terpisah\n• Mendeteksi dorongan breakout palsu yang langsung berbalik\n• Pembobotan Sampel ATR: clip(ATR14 / 15.0, 0.5, 2.5)\n• Melengkapi prediksi tren makro MOMENT di level mikro",
        fc=SURFACE_TRAIN_OBJ, ec=LINE_GRAY, lw=1.05,
        badge="TRAIN ONLY", badge_fc="#FFFFFF", badge_ec=MUTED_INK,
        title_size=9.1, body_size=7.9,
    )

    # =========================================================================
    # CONVERGE ARROWS TO 2.4 CONSENSUS GATE
    # =========================================================================
    draw_arrow(ax, 25.8, 24.5, 25.8, 20.8, color=INK, lw=1.55)
    ax.text(27.0, 22.65, "probs (B, 5)", fontsize=8.6, fontweight="bold", color=INK)
    draw_arrow(ax, 74.2, 24.5, 74.2, 20.8, color=INK, lw=1.55)
    ax.text(75.4, 22.65, "[p_bull, p_bear] (B, 2)", fontsize=8.6, fontweight="bold", color=INK)

    # =========================================================================
    # ROW 3 (BOTTOM): 2.4 CONSENSUS GATE & FINAL AI SIGNAL (y: 1.4 .. 20.8)
    # =========================================================================
    draw_header_card(
        ax, 3.0, 9.2, 94.0, 11.6,
        header_text="2.4 ALGORITMA KONSENSUS DUAL-BRAIN  (Inference Fusion Gate)",
        header_h=3.1,
    )
    draw_step_box(
        ax, 5.0, 10.2, 42.5, 6.4,
        title="Langkah 1: Saringan Keyakinan MOMENT",
        body="• Ambil max kelas aksi: conf = max P(BUY_1R .. SELL_2R)\n• Wajib lolos: conf ≥ 0.32 (TAU_BASE) & margin (conf − P(HOLD)) ≥ 0.01",
        fc=SURFACE_SUBTLE, ec=INK, lw=1.1, title_size=9.1, body_size=8.0,
    )
    draw_arrow(ax, 47.5, 13.4, 52.5, 13.4, color=INK, lw=1.6)
    draw_step_box(
        ax, 52.5, 10.2, 42.5, 6.4,
        title="Langkah 2: Gerbang Veto Jebakan (Mamba Gate)",
        body="• Jika sinyal BUY & P(Bull Trap) ≥ 0.35 (atau 0.42) → DIBLOKIR\n• Jika sinyal SELL & P(Bear Trap) ≥ 0.35 (atau 0.42) → DIBLOKIR",
        fc=SURFACE_SUBTLE, ec=INK, lw=1.1, title_size=9.1, body_size=8.0,
    )

    draw_arrow(ax, 50.0, 9.2, 50.0, 6.9, color=INK, lw=1.65)
    draw_rect(ax, 15.0, 1.4, 70.0, 5.5, fc=NAVY, ec=INK, lw=1.4, rounding=0.6, zorder=3)
    ax.text(
        50.0, 4.9,
        "OUTPUT FINAL AI:   BUY   |   SELL   |   HOLD   |   HOLD (TRAP BLOCKED)",
        ha="center", va="center", fontsize=10.3, fontweight="bold", color="#FFFFFF", zorder=4,
    )
    ax.text(
        50.0, 2.65,
        "Sinyal bersih diteruskan ke Manajemen Risiko, Evaluasi PWF-CV & Eksekusi (Bab 3)",
        ha="center", va="center", fontsize=8.4, color="#CBD5E1", zorder=4,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"[OK] Saved -> {OUT_PATH}")


if __name__ == "__main__":
    build_diagram()
