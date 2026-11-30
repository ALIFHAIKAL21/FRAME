"""
Generate 5 high-resolution vertical colored flowcharts matching pipeline_utama.png
for the refactored FRAME README (total 6 cohesive diagrams including pipeline_utama.png).
"""

import pathlib
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ASSETS_DIR = pathlib.Path(__file__).resolve().parent
ROOT = ASSETS_DIR.parent
if str(ASSETS_DIR) not in sys.path:
    sys.path.insert(0, str(ASSETS_DIR))

from generate_pipeline_diagram import (
    AMBER,
    AMBER_SOFT,
    BG_PAGE,
    BORDER_PAGE,
    CARD_BG,
    EMERALD,
    EMERALD_SOFT,
    NAVY,
    NAVY_SOFT,
    RED_SOFT,
    RED_VETO,
    SLATE,
    SLATE_MUTED,
    TEAL,
    TEAL_SOFT,
    ZONE_BG,
    draw_arrow,
    draw_icon_candlestick,
    draw_icon_grid,
    draw_icon_lock,
    draw_icon_network,
    draw_icon_pause,
    draw_icon_shield,
    draw_icon_sliders,
    draw_icon_target,
    draw_icon_wave,
    draw_stage_pill,
    rounded_box,
)

# Vertical connector rails stay strictly aligned at x=26.8 and x=73.2
# so centered stage pills at x=50.0 never collide with arrows.
RAIL_L = 26.8
RAIL_R = 73.2


def draw_icon_layers(ax, cx, cy, s=1.25, color=NAVY):
    """Generic stacked data / feature layers icon."""
    for idx, dy in enumerate((0.62 * s, 0.0, -0.62 * s)):
        verts = [
            (cx, cy + dy + 0.36 * s),
            (cx + 1.05 * s, cy + dy),
            (cx, cy + dy - 0.36 * s),
            (cx - 1.05 * s, cy + dy),
        ]
        fc = NAVY_SOFT if idx == 0 else ("#FFFFFF" if idx == 1 else color)
        ax.add_patch(patches.Polygon(verts, closed=True, facecolor=fc, edgecolor=color, lw=1.7, zorder=6 - idx))


def draw_icon_split(ax, cx, cy, s=1.25, color=AMBER):
    """Generic timeline / walk-forward split icon."""
    ys = (0.62 * s, 0.0, -0.62 * s)
    splits = (0.35, 0.55, 0.78)
    for dy, sp in zip(ys, splits):
        x0 = cx - 1.05 * s
        w_tot = 2.10 * s
        w_tr = w_tot * (sp - 0.12)
        w_gap = w_tot * 0.12
        w_te = w_tot - w_tr - w_gap
        ax.add_patch(patches.Rectangle((x0, cy + dy - 0.18 * s), w_tr, 0.36 * s, facecolor=NAVY, edgecolor="none", zorder=6))
        ax.add_patch(patches.Rectangle((x0 + w_tr, cy + dy - 0.18 * s), w_gap, 0.36 * s, facecolor="#CBD5E1", edgecolor="none", zorder=6))
        ax.add_patch(patches.Rectangle((x0 + w_tr + w_gap, cy + dy - 0.18 * s), w_te, 0.36 * s, facecolor=color, edgecolor="none", zorder=6))


def draw_icon_gauge(ax, cx, cy, s=1.3, color=EMERALD):
    """Generic metrics / audit gauge icon."""
    ax.add_patch(patches.Arc((cx, cy - 0.25 * s), 1.95 * s, 1.95 * s, theta1=0, theta2=180, edgecolor=color, lw=2.4, zorder=5))
    ax.plot([cx - 1.0 * s, cx + 1.0 * s], [cy - 0.25 * s, cy - 0.25 * s], color="#CBD5E1", lw=1.4, zorder=5)
    ax.plot([cx, cx + 0.55 * s], [cy - 0.25 * s, cy + 0.52 * s], color=NAVY, lw=2.3, zorder=6)
    ax.add_patch(patches.Circle((cx, cy - 0.25 * s), 0.20 * s, facecolor=NAVY, zorder=7))


def draw_icon_terminal(ax, cx, cy, s=1.3, color=NAVY):
    """Generic desktop / terminal execution window icon."""
    ax.add_patch(
        patches.FancyBboxPatch(
            (cx - 1.05 * s, cy - 0.85 * s), 2.10 * s, 1.70 * s,
            boxstyle="round,pad=0,rounding_size=0.22",
            facecolor="#FFFFFF", edgecolor=color, lw=2.0, zorder=5,
        )
    )
    ax.add_patch(patches.Rectangle((cx - 1.05 * s, cy + 0.42 * s), 2.10 * s, 0.43 * s, facecolor=color, edgecolor="none", zorder=6))
    ax.plot([cx - 0.65 * s, cx - 0.25 * s, cx - 0.65 * s], [cy - 0.05 * s, cy - 0.25 * s, cy - 0.45 * s], color=EMERALD, lw=2.1, zorder=6)
    ax.plot([cx - 0.05 * s, cx + 0.65 * s], [cy - 0.45 * s, cy - 0.45 * s], color=color, lw=2.1, zorder=6)


def init_canvas(title, subtitle, ylim_top=146, fig_h=16.5):
    fig, ax = plt.subplots(figsize=(11.5, fig_h), dpi=220)
    fig.patch.set_facecolor(BG_PAGE)
    ax.set_facecolor(BG_PAGE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ylim_top)
    ax.axis("off")
    rounded_box(ax, 1.0, 1.0, 98.0, ylim_top - 2.0, facecolor=BG_PAGE, edgecolor=BORDER_PAGE, lw=2.0, radius=1.8, zorder=0)
    ax.text(50.0, ylim_top - 4.4, title, ha="center", va="center", fontsize=17.0, fontweight="bold", color=NAVY)
    ax.text(50.0, ylim_top - 7.8, subtitle, ha="center", va="center", fontsize=11.0, color=SLATE_MUTED)
    ax.plot([4.0, 96.0], [ylim_top - 10.2, ylim_top - 10.2], color="#CBD5E1", lw=1.2)
    return fig, ax


def save_canvas(fig, filename):
    out_path = ASSETS_DIR / filename
    plt.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor=BG_PAGE)
    plt.close(fig)
    print(f"[DIAGRAM] Saved: {out_path} ({out_path.stat().st_size:,} bytes)")


def stage_zone(ax, y_bottom, y_top, pill_text, pill_color):
    h = y_top - y_bottom
    rounded_box(ax, 3.2, y_bottom, 93.6, h, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, y_top - 2.1, pill_text, pill_color)


# ==============================================================================
# FLOWCHART 2: DATASET, PREPROCESSING, LABELING, AUGMENTATION & SPLITTING (BAB 3)
# ==============================================================================
def build_data_labeling():
    fig, ax = init_canvas(
        "FRAME — PIPELINE DATA, LABELING & SPLITTING",
        "Data Mentah & News  →  15 Fitur Scale-Free  →  Dual Labeling & Augmentasi  →  PWF-CV Anti-Leakage",
        ylim_top=148, fig_h=16.7,
    )

    # Stage 1: Raw Data & Cleaning (y=120.5 .. 135.8)
    stage_zone(ax, 120.5, 135.8, "1. DATA MENTAH & CLEANING KAUSAL", NAVY)
    rounded_box(ax, 5.2, 122.0, 89.6, 9.6, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 124.0, 6.2, 5.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_candlestick(ax, 10.3, 126.8, s=1.4, color=NAVY)
    ax.text(15.6, 128.6, "MT5 XAU/USD M30 (99,000 Bar | 2018–2026) + News Calendar (273 Event)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=NAVY)
    ax.text(
        15.6, 124.8,
        "• Cleaning: Filter bar akhir pekan, tandai rollover (21:00–22:00 UTC) & zona blackout berita\n"
        "• Clamping 4 bad tick tanpa menghapus baris agar kontinuitas time-series tetap utuh",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.4,
    )

    # Stage 2: 15-Channel Scale-Free Features (y=96.0 .. 116.5)
    stage_zone(ax, 96.0, 116.5, "2. TRANSFORMASI 15 FITUR SCALE-FREE", TEAL)
    rounded_box(ax, 5.2, 97.6, 89.6, 14.6, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 105.6, 6.2, 5.2, facecolor=TEAL_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_layers(ax, 10.3, 108.2, s=1.3, color=TEAL)
    ax.text(15.6, 109.6, "Tensor Input (15 Channel × 64 Bar) — Trim 127 Bar Warmup → 98,873 Bar Valid", ha="left", va="center", fontsize=12.5, fontweight="bold", color=TEAL)
    ax.text(15.6, 106.8, "Harga nominal emas (USD 1,160–5,598) dinormalisasi terhadap EMA-64 & ATR-64", ha="left", va="center", fontsize=10.6, color=SLATE_MUTED)
    ax.text(
        7.5, 101.6,
        "• Ch 1–5: OHLC ternormalisasi & volume z-score [-5, 5]     • Ch 6–9: SMA 9×21, SMI & zona reversal\n"
        "• Ch 10–12: Order Block, Liquidity Sweep & Valuasi       • Ch 13–15: Tren makro H4 dengan .shift(1) anti-leakage",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.45,
    )

    # Stage 3: Dual Labeling & Augmentation (y=58.0 .. 92.0)
    stage_zone(ax, 58.0, 92.0, "3. DUAL LABELING & AUGMENTASI PER MODEL", NAVY)

    # Left: MOMENT Labeling
    rounded_box(ax, 5.2, 59.8, 43.2, 28.0, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 81.4, 5.2, 4.8, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_grid(ax, 9.6, 83.8, s=1.2, color=NAVY)
    ax.text(13.6, 84.8, "Label MOMENT (5 Kelas)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 82.4, "Triple Barrier Horizon 16 Bar (8 Jam)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        7.2, 73.6,
        "• SL struktural (1.0–3.5× ATR) + TP 1R/2R\n"
        "• Biaya net: spread 0.75p + komisi $0.035/oz\n"
        "• Kena SL & TP di bar sama → HOLD\n"
        "• Augmentasi Train: Jitter 0.01 +\n"
        "  Temporal Patch Masking (10%–12.5%)",
        ha="left", va="center", fontsize=10.4, color=SLATE, linespacing=1.42,
    )
    rounded_box(ax, 7.2, 61.3, 39.2, 5.2, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.1, radius=0.7, zorder=4)
    ax.text(
        26.8, 63.9,
        "HOLD 39.82%  |  BUY 1R/2R: 15.78% / 13.58%\nSELL 1R/2R: 15.88% / 14.95%",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY, linespacing=1.35, zorder=6,
    )

    # Right: Mamba Labeling
    rounded_box(ax, 51.6, 59.8, 43.2, 28.0, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 81.4, 5.2, 4.8, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 83.8, s=1.2, color=TEAL)
    ax.text(60.0, 84.8, "Label Mamba (2 Kelas Trap)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 82.4, "Deteksi Jebakan Horizon 2 Bar (t+1, t+2)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        53.6, 73.6,
        "• Bull Trap: candle naik, lalu balik turun\n"
        "  >= 1.4× ATR & lanjut naik < 0.6× ATR\n"
        "• Bear Trap: pola simetris arah turun\n"
        "• Bobot sampel: clip(ATR14/15, 0.5, 2.5)\n"
        "• Tanpa augmentasi input (Dropout 0.15)",
        ha="left", va="center", fontsize=10.4, color=SLATE, linespacing=1.42,
    )
    rounded_box(ax, 53.6, 61.3, 39.2, 5.2, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.1, radius=0.7, zorder=4)
    ax.text(
        73.2, 63.9,
        "Output: [bull_trap, bear_trap]\n+ Bobot Volatilitas ATR",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color=TEAL, linespacing=1.35, zorder=6,
    )

    # Stage 4: Splitting PWF-CV (y=3.0 .. 53.8)
    stage_zone(ax, 3.0, 53.8, "4. EXPANDING PWF-CV SPLIT (ANTI-LEAKAGE)", AMBER)
    rounded_box(ax, 5.2, 4.8, 89.6, 44.6, facecolor=CARD_BG, edgecolor=AMBER, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 42.6, 6.0, 5.2, facecolor=AMBER_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_split(ax, 10.2, 45.2, s=1.35, color=AMBER)
    ax.text(15.2, 46.4, "Purge 16 Bar + Embargo 48 Bar = 64 Bar Zona Buang (32 Jam)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=AMBER)
    ax.text(15.2, 43.8, "Mencegah kebocoran autokorelasi time-series antara data latih dan evaluasi OOS", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)

    folds = [
        ("Fold 1", "Train 2018–2022", "Buffer 64 Bar", "OOS Test 2023", False),
        ("Fold 2", "Train 2018–2023", "Buffer 64 Bar", "OOS Test 2024", False),
        ("Fold 3", "Train 2018–2024", "Buffer 64 Bar", "OOS Test 2025", False),
        ("Fold 4 (Produksi)", "Train 2018–2025 (90,208)", "Purge 16 + Embargo 48", "OOS 2026 (8,665 Bar)", True),
    ]
    y_rows = [35.4, 27.6, 19.8, 11.4]
    for (fname, tr, buf, te, hi), yf in zip(folds, y_rows):
        fc = AMBER_SOFT if hi else "#F8FAFC"
        ec = AMBER if hi else "#CBD5E1"
        lw = 1.8 if hi else 1.1
        rounded_box(ax, 7.2, yf, 85.6, 5.8, facecolor=fc, edgecolor=ec, lw=lw, radius=0.8, zorder=4)
        ax.text(8.8, yf + 2.9, fname, ha="left", va="center", fontsize=10.6, fontweight="bold", color=AMBER if hi else NAVY, zorder=5)
        ax.text(27.5, yf + 2.9, tr, ha="left", va="center", fontsize=10.1, fontweight="bold" if hi else "normal", color=SLATE, zorder=5)
        ax.text(60.5, yf + 2.9, f"│ {buf} │", ha="center", va="center", fontsize=9.8, color=SLATE_MUTED, zorder=5)
        ax.text(91.2, yf + 2.9, te, ha="right", va="center", fontsize=10.1, fontweight="bold", color=EMERALD if hi else TEAL, zorder=5)

    ax.text(
        50.0, 7.6,
        "*Catatan transparansi: Di tiap fold, subset OOS dipakai sebagai val_loader untuk early stopping & pilih checkpoint terbaik.",
        ha="center", va="center", fontsize=9.8, style="italic", color=SLATE_MUTED, zorder=5,
    )

    # Clean orthogonal dual-rail arrows
    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 122.0), (rx, 112.2), color=col)
        draw_arrow(ax, (rx, 97.6), (rx, 87.8), color=col)
        draw_arrow(ax, (rx, 59.8), (rx, 49.4), color=col)

    save_canvas(fig, "pipeline_data_labeling.png")


# ==============================================================================
# FLOWCHART 3: ARSITEKTUR INTERNAL DUAL-BRAIN (BAB 4)
# ==============================================================================
def build_arsitektur_model():
    fig, ax = init_canvas(
        "FRAME — ARSITEKTUR INTERNAL DUAL-BRAIN",
        "Input Tensor (B, 15, 64)  →  Representasi Awal  →  Transformer + LoRA vs BiMamba SSM  →  Output",
        ylim_top=146, fig_h=16.5,
    )

    # Stage 1: Shared Input (y=120.5 .. 134.0)
    stage_zone(ax, 120.5, 134.0, "1. INPUT TENSOR STASIONER BERSAMA", NAVY)
    rounded_box(ax, 5.2, 122.0, 89.6, 8.2, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 123.6, 5.8, 5.0, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_layers(ax, 10.1, 126.1, s=1.25, color=NAVY)
    ax.text(15.2, 127.4, "Tensor Input Berdimensi (B, 15 Channel, 64 Bar M30)", ha="left", va="center", fontsize=13.2, fontweight="bold", color=NAVY)
    ax.text(15.2, 124.2, "Jendela historis 32 jam berurut waktu (kausal) disuapkan identik ke kedua otak model secara paralel", ha="left", va="center", fontsize=10.6, color=SLATE)

    # Stage 2: Patchify vs Step Projection (y=93.5 .. 116.5)
    stage_zone(ax, 93.5, 116.5, "2. PROYEKSI TOKEN & REPRESENTASI AWAL", SLATE)

    # Left: MOMENT Patchify
    rounded_box(ax, 5.2, 95.3, 43.2, 16.8, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 105.9, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_grid(ax, 9.6, 108.2, s=1.2, color=NAVY)
    ax.text(13.6, 109.2, "Patching Konteks Makro", ha="left", va="center", fontsize=12.6, fontweight="bold", color=NAVY)
    ax.text(13.6, 106.8, "Model 1: MOMENT-1-large", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        7.2, 100.2,
        "1. Patchify 8×8 → 8 token (B, 8, 120)\n"
        "2. Linear Proj + PosEmb → (B, 8, 1024)\n"
        "   Setiap token mewakili blok waktu 4 jam",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )

    # Right: Mamba Linear Projection
    rounded_box(ax, 51.6, 95.3, 43.2, 16.8, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    rounded_box(ax, 53.4, 105.9, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 108.2, s=1.2, color=TEAL)
    ax.text(60.0, 109.2, "Proyeksi Sekuensial Utuh", ha="left", va="center", fontsize=12.6, fontweight="bold", color=TEAL)
    ax.text(60.0, 106.8, "Model 2: Micro-BiMamba4TS", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        53.6, 100.2,
        "1. Linear Proj + LayerNorm → (B, 64, 128)\n"
        "2. Mempertahankan resolusi 64 bar penuh\n"
        "   tanpa pooling awal agar bar-by-bar tajam",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )

    # Stage 3: Backbone Engine (y=46.0 .. 89.5)
    stage_zone(ax, 46.0, 89.5, "3. MESIN UTAMA (TRANSFORMER vs SSM)", NAVY)

    # Left: MOMENT 24x T5 + LoRA
    rounded_box(ax, 5.2, 47.8, 43.2, 37.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.2, radius=1.2)
    rounded_box(ax, 7.0, 79.0, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 81.3, s=1.2, color=NAVY)
    ax.text(13.6, 82.3, "24× T5 Encoder + LoRA", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 79.9, "Total 344.5M Param (Backbone T5)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        7.2, 70.6,
        "• 24 Blok Multi-Head Self-Attention\n"
        "  (d_model = 1024, 16 Attention Head)\n"
        "• Bobot dasar W0 dibekukan (341.23M)\n"
        "• Adapter LoRA r=16 pada q, k, v, o\n"
        "  (hanya 3.28M parameter beradaptasi)",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 7.4, 54.0, 38.8, 7.2, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.2, radius=0.8, zorder=4)
    ax.text(
        26.8, 57.6,
        "h = W0·x + (α / r) · (B·A·x),  r = 16\nMengukur relasi struktur tren 32 jam",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY, linespacing=1.45, zorder=6,
    )
    ax.text(26.8, 50.4, "Mean Pooling 8 Token → Vektor (B, 1024)", ha="center", va="center", fontsize=10.4, fontweight="bold", color=SLATE)

    # Right: Mamba Bidirectional SSM
    rounded_box(ax, 51.6, 47.8, 43.2, 37.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.2, radius=1.2)
    rounded_box(ax, 53.4, 79.0, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 81.3, s=1.2, color=TEAL)
    ax.text(60.0, 82.3, "Bidirectional Selective SSM", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 79.9, "Total 310,210 Param (Pure PyTorch)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        53.6, 70.6,
        "• Dual Scan Paralel: 2× Forward SSM &\n"
        "  Flip Waktu → 2× Backward SSM\n"
        "• Blok FastSelectiveSSM: Causal Conv1d\n"
        "  (kernel=4) + SiLU + Gerbang Perkalian z\n"
        "• Parameter Δt, Bt, Ct adaptif per input",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 53.8, 54.0, 38.8, 7.2, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.2, radius=0.8, zorder=4)
    ax.text(
        73.2, 57.6,
        "ht = exp(A·Δt)·h(t-1) + (Δt·Bt)·ut\nMelacak dinamika momentum bar demi bar",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=TEAL, linespacing=1.45, zorder=6,
    )
    ax.text(73.2, 50.4, "Concat State Akhir Fwd + Bwd → (B, 256)", ha="center", va="center", fontsize=10.4, fontweight="bold", color=SLATE)

    # Stage 4: Classification Heads & Outputs (y=4.0 .. 42.0)
    stage_zone(ax, 4.0, 42.0, "4. CLASSIFICATION HEAD & OUTPUT MODEL", EMERALD)

    # Left Output: MOMENT Head
    rounded_box(ax, 5.2, 6.0, 43.2, 31.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 31.2, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_target(ax, 9.6, 33.5, s=1.2, color=NAVY)
    ax.text(13.6, 34.4, "Head Arah (5 Kelas)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 32.0, "LayerNorm + Dropout + Linear → Softmax", ha="left", va="center", fontsize=10.2, color=SLATE_MUTED)
    ax.text(
        26.8, 23.0,
        "Memetakan vektor 1024-d ke distribusi\nprobabilitas peluang arah M30 & target R:\n"
        "HOLD · BUY 1R · BUY 2R · SELL 1R · SELL 2R",
        ha="center", va="center", fontsize=10.5, color=SLATE, linespacing=1.5,
    )
    rounded_box(ax, 7.6, 8.2, 38.4, 6.2, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.3, radius=0.8, zorder=4)
    ax.text(26.8, 11.3, "Output MOMENT:\nProbabilitas Arah 5 Kelas (Sum = 1.0)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY, linespacing=1.35, zorder=6)

    # Right Output: Mamba Head
    rounded_box(ax, 51.6, 6.0, 43.2, 31.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 31.2, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_shield(ax, 56.0, 33.5, s=1.2, color=TEAL)
    ax.text(60.0, 34.4, "Head Detektor Trap (2 Skor)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 32.0, "MLP Head (GELU) → Sigmoid Independen", ha="left", va="center", fontsize=10.2, color=SLATE_MUTED)
    ax.text(
        73.2, 23.0,
        "Memeriksa apakah dorongan harga bar\nterakhir mengandung risiko pembalikan\n"
        "palsu mendadak dalam 1–2 bar ke depan",
        ha="center", va="center", fontsize=10.5, color=SLATE, linespacing=1.5,
    )
    rounded_box(ax, 54.0, 8.2, 38.4, 6.2, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.3, radius=0.8, zorder=4)
    ax.text(73.2, 11.3, "Output Mamba:\n[p_bull_trap, p_bear_trap] ∈ [0, 1]", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEAL, linespacing=1.35, zorder=6)

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 122.0), (rx, 112.1), color=col)
        draw_arrow(ax, (rx, 95.3), (rx, 85.2), color=col)
        draw_arrow(ax, (rx, 47.8), (rx, 37.4), color=col)

    save_canvas(fig, "pipeline_arsitektur_model.png")


# ==============================================================================
# FLOWCHART 4: METODE TRAINING TERPISAH & ASIMETRIS (BAB 5)
# ==============================================================================
def build_training():
    fig, ax = init_canvas(
        "FRAME — METODE TRAINING DUAL-MODEL",
        "Dilatih Terpisah & Asimetris agar Backbone Pretrained Bebas Catastrophic Forgetting",
        ylim_top=146, fig_h=16.5,
    )

    # Top Stage Header Note Banner (Stage 1: Init y=108.0 .. 134.0)
    stage_zone(ax, 108.0, 134.0, "1. INISIALISASI & PARAMETER DILATIH", NAVY)

    rounded_box(ax, 5.2, 109.8, 43.2, 19.8, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 123.4, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 125.7, s=1.2, color=NAVY)
    ax.text(13.6, 126.6, "MOMENT (PEFT / LoRA)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 124.2, "Continual Learning Antar Fold", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        7.2, 116.2,
        "• Fold 1 dari Pretrained; Fold 2–4 Warm-Start\n"
        "• Backbone 341.23M param dibekukan 100%\n"
        "• Trainable hanya 3.28M (0.954%):\n"
        "  PatchEmbed + LoRA (r=16, α=32) + Head",
        ha="left", va="center", fontsize=10.4, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 109.8, 43.2, 19.8, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 123.4, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 125.7, s=1.2, color=TEAL)
    ax.text(60.0, 126.6, "Mamba (From Scratch)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 124.2, "Supervised Independen Per Fold", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        53.6, 116.2,
        "• Inisialisasi ulang seluruh 310,210 param\n"
        "  dari nol di setiap fold PWF-CV\n"
        "• Tidak berbagi gradien dengan MOMENT\n"
        "• Regularisasi Dropout 0.15 pada MLP/SSM",
        ha="left", va="center", fontsize=10.4, color=SLATE, linespacing=1.42,
    )

    # Stage 2: Forward Pass & Loss Function (y=75.0 .. 104.0)
    stage_zone(ax, 75.0, 104.0, "2. FORWARD BATCH & LOSS FUNCTION KHUSUS", AMBER)

    rounded_box(ax, 5.2, 76.8, 43.2, 22.8, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    ax.text(26.8, 96.4, "DirectionalFocalLoss (5-Class)", ha="center", va="center", fontsize=12.4, fontweight="bold", color=NAVY)
    ax.text(
        7.2, 86.2,
        "• Batch 64 × 2 Accum (Eff. Batch = 128)\n"
        "  dengan akselerasi FP16 Mixed Precision\n"
        "• Focal Loss γ = 2.0 (tekan kelas sideways)\n"
        "  α = [0.30, 1.10, 1.20, 1.10, 1.20]\n"
        "• + Auxiliary Directional BCE (λ_dir = 0.5)\n"
        "  agar tidak salah prediksi BUY vs SELL",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 76.8, 43.2, 22.8, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    ax.text(73.2, 96.4, "MambaDirectionalFocalLoss", ha="center", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(
        53.6, 86.2,
        "• Batch = 128 window (15 ch × 64 bar)\n"
        "  tanpa augmentasi acak pada sinyal input\n"
        "• Binary Focal Loss (γ = 2.0, α = 0.6)\n"
        "  fokus pada sampel jebakan trap yang jarang\n"
        "• Dikalikan bobot volatilitas ATR(14)\n"
        "  rentang [0.5, 2.5] agar peka saat volatil",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    # Stage 3: Optimizer & LR Schedule (y=44.0 .. 71.0)
    stage_zone(ax, 44.0, 71.0, "3. OPTIMASI BOBOT & PENJADWALAN LR", SLATE)

    rounded_box(ax, 5.2, 45.8, 43.2, 20.8, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 60.4, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 9.6, 62.7, s=1.15, color=NAVY)
    ax.text(13.6, 63.6, "Optimasi Halus Adapter", ha="left", va="center", fontsize=12.2, fontweight="bold", color=NAVY)
    ax.text(13.6, 61.2, "Jaga Stabilitas Backbone Pretrained", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        7.2, 52.8,
        "• Optimizer: AdamW (lr = 5e-5, wd = 0.01)\n"
        "• Scheduler: Cosine Warmup Learning Rate\n"
        "• Stabilitas: Gradient Clipping norm = 1.0",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.5,
    )

    rounded_box(ax, 51.6, 45.8, 43.2, 20.8, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    rounded_box(ax, 53.4, 60.4, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 62.7, s=1.15, color=TEAL)
    ax.text(60.0, 63.6, "Optimasi Penuh SSM", ha="left", va="center", fontsize=12.2, fontweight="bold", color=TEAL)
    ax.text(60.0, 61.2, "Konvergensi Cepat 10 Epoch", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        53.6, 52.8,
        "• Optimizer: AdamW (lr = 1e-3, wd = 1e-4)\n"
        "• Scheduler: CosineAnnealingLR (10 Epoch)\n"
        "• Stabilitas: Gradient Clipping norm = 1.0",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.5,
    )

    # Stage 4: Validation Criteria & Checkpoint Selection (y=4.0 .. 40.0)
    stage_zone(ax, 4.0, 40.0, "4. KRITERIA EVALUASI & CHECKPOINT TERBAIK", EMERALD)

    rounded_box(ax, 5.2, 6.0, 43.2, 29.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.1, radius=1.2)
    rounded_box(ax, 7.0, 29.2, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 9.6, 31.5, s=1.2, color=NAVY)
    ax.text(13.6, 32.4, "Early Stopping MOMENT", ha="left", va="center", fontsize=12.4, fontweight="bold", color=NAVY)
    ax.text(13.6, 30.0, "Berbasis Composite Score OOS", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        26.8, 22.0,
        "Skor = 0.4×SignalPrec +\n"
        "0.4×DirAcc + 0.2×MacroF1\n"
        "Hentikan saat patience habis (tanpa membaik)",
        ha="center", va="center", fontsize=10.3, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 7.6, 8.2, 38.4, 6.4, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.4, radius=0.8, zorder=4)
    ax.text(26.8, 11.4, "Checkpoint Terpilih (Epoch 7):\nmoment_fold4.pt  (Score 0.3097)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY, linespacing=1.35, zorder=6)

    rounded_box(ax, 51.6, 6.0, 43.2, 29.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.1, radius=1.2)
    rounded_box(ax, 53.4, 29.2, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 56.0, 31.5, s=1.2, color=TEAL)
    ax.text(60.0, 32.4, "Seleksi Bobot Mamba", ha="left", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 30.0, "Berbasis Validation Loss Terendah", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        73.2, 22.0,
        "Evaluasi MambaDirectionalFocalLoss pada\n"
        "validation loader di akhir setiap epoch;\n"
        "simpan bobot dengan val_loss paling rendah",
        ha="center", va="center", fontsize=10.3, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 54.0, 8.2, 38.4, 6.4, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.4, radius=0.8, zorder=4)
    ax.text(73.2, 11.4, "Checkpoint Terpilih (Epoch 4):\nmamba_fold4.pt  (Val Loss 0.02475)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEAL, linespacing=1.35, zorder=6)

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 109.8), (rx, 99.6), color=col)
        draw_arrow(ax, (rx, 76.8), (rx, 66.6), color=col)
        draw_arrow(ax, (rx, 45.8), (rx, 35.4), color=col)

    save_canvas(fig, "pipeline_training.png")


# ==============================================================================
# FLOWCHART 5: HASIL EVALUASI & AUDIT 3 SCIENTIFIC GATES (BAB 6)
# ==============================================================================
def build_evaluasi_gates():
    fig, ax = init_canvas(
        "FRAME — EVALUASI MODEL & AUDIT 3 SCIENTIFIC GATES",
        "Checkpoint Terbaik Fold 4  →  Simulasi Trading OOS Realistis  →  Audit 3 Gate & Monte Carlo",
        ylim_top=146, fig_h=16.5,
    )

    # Stage 1: Raw Classification Metrics (y=110.5 .. 134.0)
    stage_zone(ax, 110.5, 134.0, "1. METRIK KLASIFIKASI CHECKPOINT TERBAIK", NAVY)

    rounded_box(ax, 5.2, 112.2, 43.2, 17.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 123.6, 5.2, 4.4, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 125.8, s=1.15, color=NAVY)
    ax.text(13.6, 126.7, "moment_fold4.pt (Epoch 7)", ha="left", va="center", fontsize=12.4, fontweight="bold", color=NAVY)
    ax.text(13.6, 124.3, "OOS 2026: 8,602 Window (Loss 1.1179)", ha="left", va="center", fontsize=10.0, color=SLATE_MUTED)
    ax.text(
        7.2, 117.4,
        "• Composite: 0.3097  |  Macro F1: 0.2573\n"
        "• Raw Acc: 27.18%  |  Dir Acc: 41.20%\n"
        "• Non-HOLD Prec: 23.37% (butuh gating)",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 112.2, 43.2, 17.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 123.6, 5.2, 4.4, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 125.8, s=1.15, color=TEAL)
    ax.text(60.0, 126.7, "mamba_fold4.pt (Epoch 4)", ha="left", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 124.3, "OOS 2026 Focal Val Loss: 0.02475", ha="left", va="center", fontsize=10.0, color=SLATE_MUTED)
    ax.text(
        53.6, 117.4,
        "• Tugas: mem-veto sinyal saat probabilitas\n"
        "  bull/bear trap melewati ambang batas\n"
        "• Binary Acc/AUC tidak disimpan di .pt",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    # Stage 2: OOS Trading Simulation (y=75.0 .. 106.5)
    stage_zone(ax, 75.0, 106.5, "2. SIMULASI TRADING DUAL-BRAIN OOS ($250)", SLATE)
    rounded_box(ax, 5.2, 76.8, 89.6, 25.4, facecolor=CARD_BG, edgecolor=SLATE, lw=2.0, radius=1.2)
    ax.text(
        50.0, 99.2,
        "Sinyal Disaring Confidence >= 0.32 + Mamba Trap Veto + RR 1:1.8–1:2.7 (Next-Open + Biaya Realistis)",
        ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY,
    )

    rows_sim = [
        ("Fold 3 (OOS 2025)", "52 Trade  |  WR 50.00%  |  Net +$84.83  |  PF 1.23  |  Sharpe 0.64  |  DD 33.23%", False),
        ("Fold 4 (OOS 2026)", "135 Trade |  WR 60.74%  |  Net +$636.12 |  PF 1.70  |  Sharpe 3.09  |  DD 17.20%", False),
        ("Gabungan OOS 25–26", "187 Trade |  WR 57.75%  |  Net +$720.95 |  PF 1.56  |  Sharpe 1.30  |  DD 33.23%", True),
    ]
    for (lbl, stats, hi), ys in zip(rows_sim, [91.4, 84.8, 78.2]):
        fc = EMERALD_SOFT if hi else "#F8FAFC"
        ec = EMERALD if hi else "#CBD5E1"
        rounded_box(ax, 7.2, ys, 85.6, 5.2, facecolor=fc, edgecolor=ec, lw=1.6 if hi else 1.0, radius=0.8, zorder=4)
        ax.text(9.0, ys + 2.6, lbl, ha="left", va="center", fontsize=10.6, fontweight="bold", color=EMERALD if hi else NAVY, zorder=5)
        ax.text(91.0, ys + 2.6, stats, ha="right", va="center", fontsize=10.1, fontweight="bold" if hi else "normal", color=SLATE, zorder=5)

    # Stage 3: 3 Scientific Gates + Monte Carlo (y=31.0 .. 71.0)
    stage_zone(ax, 31.0, 71.0, "3. AUDIT 3 SCIENTIFIC GATES + MONTE CARLO", AMBER)

    gates = [
        (
            "Gate 1 — Sharpe Ratio >= 1.40",
            "Aktual Gabungan: 1.30 (2026 kuat 3.09, tetapi 2025 masih marginal 0.64)",
            "FAIL",
            RED_VETO,
            RED_SOFT,
            56.4,
        ),
        (
            "Gate 2 — Monte Carlo 1,000× P95 DD <= 18%",
            "Aktual P95: -16.01%  (Namun P5 tail-risk -54.59%, probabilitas Circuit Breaker 99.2%)",
            "PASS*",
            AMBER,
            AMBER_SOFT,
            44.8,
        ),
        (
            "Gate 3 — Net Profit Factor >= 1.35",
            "Aktual Gabungan: 1.56 net-of-cost setelah spread, slippage & komisi realistis",
            "PASS",
            EMERALD,
            EMERALD_SOFT,
            33.2,
        ),
    ]
    for g_title, g_desc, badge, col, bg, yg in gates:
        rounded_box(ax, 5.2, yg, 89.6, 9.6, facecolor=bg, edgecolor=col, lw=2.0, radius=1.1)
        ax.text(8.0, yg + 6.4, g_title, ha="left", va="center", fontsize=12.4, fontweight="bold", color=col)
        ax.text(8.0, yg + 2.9, g_desc, ha="left", va="center", fontsize=10.4, color=SLATE)
        rounded_box(ax, 82.6, yg + 2.2, 10.2, 5.2, facecolor=col, edgecolor="none", radius=0.8, zorder=5)
        ax.text(87.7, yg + 4.8, badge, ha="center", va="center", fontsize=11.5, fontweight="bold", color="#FFFFFF", zorder=6)

    # Stage 4: Final Verdict (y=4.0 .. 26.8)
    stage_zone(ax, 4.0, 26.8, "4. VERDICT AUDIT & STATUS SAAT INI", RED_VETO)
    rounded_box(ax, 5.2, 5.8, 89.6, 16.4, facecolor=RED_SOFT, edgecolor=RED_VETO, lw=2.2, ls="--", radius=1.2)
    rounded_box(ax, 7.4, 11.0, 6.2, 6.0, facecolor="#FFFFFF", edgecolor=RED_VETO, lw=1.4, radius=0.8, zorder=4)
    draw_icon_pause(ax, 10.5, 14.0, s=1.4, color=RED_VETO)
    ax.text(16.0, 17.6, "VERDICT: all_gates_passed = false  (Belum Lulus Produksi Penuh)", ha="left", va="center", fontsize=13.4, fontweight="bold", color=RED_VETO)
    ax.text(
        16.0, 11.4,
        "• 2 Gate lulus (PF 1.56 & MC P95 -16.01%), tetapi Gate Sharpe (1.30 < 1.40) gagal\n"
        "• Status proyek masih Riset & Pengembangan — wajib uji Akun Demo MT5 lebih dahulu",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.45,
    )

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 112.2), (rx, 102.2), color=col)
        draw_arrow(ax, (rx, 76.8), (rx, 66.0), color=SLATE)
        draw_arrow(ax, (rx, 33.2), (rx, 22.2), color=RED_VETO, ls="--")

    save_canvas(fig, "pipeline_evaluasi_gates.png")


# ==============================================================================
# FLOWCHART 6: OPERASIONAL USER, GATE PRODUKSI & EKSEKUSI MT5 (BAB 1-2 & 7)
# ==============================================================================
def build_eksekusi_mt5():
    fig, ax = init_canvas(
        "FRAME — ALUR OPERASIONAL & EKSEKUSI MT5",
        "Setup & Gatekeeper  →  Mode Cockpit (MT5 / Backtest)  →  Threshold Dual-Brain  →  OMS 4-Tahap",
        ylim_top=146, fig_h=16.5,
    )

    # Stage 1: Setup & Login Gatekeeper (y=115.0 .. 134.0)
    stage_zone(ax, 115.0, 134.0, "1. SETUP LINGKUNGAN & LOGIN GATEKEEPER", NAVY)
    rounded_box(ax, 5.2, 116.8, 89.6, 12.8, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 120.4, 6.2, 5.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_terminal(ax, 10.3, 123.2, s=1.35, color=NAVY)
    ax.text(15.6, 126.2, "Instalasi (.venv + requirements.txt) → Jalankan START_DESKTOP_COCKPIT.bat", ha="left", va="center", fontsize=12.6, fontweight="bold", color=NAVY)
    ax.text(
        15.6, 121.0,
        "• PIN 789012 (MASTER_TRADER): Akses penuh LIVE TRADER & CAUSAL BACKTEST\n"
        "• PIN 123456 (AUDITOR_VIEWER): Mode Read-Only (eksekusi & simulasi dikunci)",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.42,
    )

    # Stage 2: Two Cockpit Modes + MT5 Prerequisite (y=82.5 .. 111.0)
    stage_zone(ax, 82.5, 111.0, "2. PILIHAN MODE COCKPIT & KONEKSI MT5", SLATE)

    # Left: LIVE TRADER + MT5 Strict
    rounded_box(ax, 5.2, 84.3, 43.2, 22.3, facecolor=CARD_BG, edgecolor=EMERALD, lw=2.1, radius=1.2)
    rounded_box(ax, 7.0, 100.4, 5.2, 4.6, facecolor=EMERALD_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_target(ax, 9.6, 102.7, s=1.18, color=EMERALD)
    ax.text(13.6, 103.6, "Tab 0: LIVE TRADER (MT5)", ha="left", va="center", fontsize=12.4, fontweight="bold", color=EMERALD)
    ax.text(13.6, 101.2, "Wajib Terminal MetaTrader 5 Aktif", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        7.2, 92.6,
        "• Buka MT5, Login (Demo dulu), XAUUSD aktif,\n"
        "  dan nyalakan tombol Algo Trading MT5\n"
        "• Klik TEST MT5 CONNECTION -> CONNECTED\n"
        "• STEP 1: LOCK CONFIG -> STEP 2: ARM AGENT\n"
        "• Tanpa MT5, order otomatis DIBLOKIR",
        ha="left", va="center", fontsize=10.2, color=SLATE, linespacing=1.4,
    )

    # Right: CAUSAL BACKTEST
    rounded_box(ax, 51.6, 84.3, 43.2, 22.3, facecolor=CARD_BG, edgecolor=TEAL, lw=2.1, radius=1.2)
    rounded_box(ax, 53.4, 100.4, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 56.0, 102.7, s=1.18, color=TEAL)
    ax.text(60.0, 103.6, "Tab 1: CAUSAL BACKTEST", ha="left", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 101.2, "Simulasi Historis Tanpa Eksekusi Broker", ha="left", va="center", fontsize=10.1, color=SLATE_MUTED)
    ax.text(
        53.6, 92.6,
        "• Pilih Period Scope (2023–2026), Modal,\n"
        "  Sizing & Profil (Medallion / Baseline)\n"
        "• Klik EXECUTE SIMULATION\n"
        "• Audit 5 Tab: Analytics, TradingView,\n"
        "  Monthly, Trade Journal & Diagnostics",
        ha="left", va="center", fontsize=10.2, color=SLATE, linespacing=1.4,
    )

    # Stage 3: Dual-Brain Threshold & Deterministic Gates (y=46.0 .. 78.5)
    stage_zone(ax, 46.0, 78.5, "3. GERBANG INFERENSI DUAL-BRAIN & RISK GATE", AMBER)
    rounded_box(ax, 5.2, 47.8, 89.6, 26.2, facecolor=CARD_BG, edgecolor=AMBER, lw=2.1, radius=1.2)
    rounded_box(ax, 7.2, 67.6, 5.8, 5.0, facecolor=AMBER_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_shield(ax, 10.1, 70.1, s=1.3, color=AMBER)
    ax.text(15.2, 71.2, "Pipeline Kausal Identik di Live Agent & Backtest Engine", ha="left", va="center", fontsize=12.6, fontweight="bold", color=AMBER)
    ax.text(15.2, 68.6, "Setiap candle M30 baru melewati 3 lapisan penyaringan wajib sebelum eksekusi:", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)

    gate_rows = [
        ("1. MOMENT Confidence", "Conf >= 0.32 & Margin atas HOLD >= 0.01  (jika kurang -> HOLD / Standby)", 61.2, NAVY, NAVY_SOFT),
        ("2. Mamba Trap Veto", "Tolak entry jika skor trap >= 0.35 (Live) atau >= 0.42 (PWF-CV)", 55.2, TEAL, TEAL_SOFT),
        ("3. Deterministic Gates", "Cek News Blackout (T±30m), Session Window & Filter Tren EMA200", 49.2, AMBER, AMBER_SOFT),
    ]
    for g_name, g_rule, yg, col, bg in gate_rows:
        rounded_box(ax, 7.2, yg, 85.6, 4.8, facecolor=bg, edgecolor=col, lw=1.2, radius=0.7, zorder=4)
        ax.text(9.0, yg + 2.4, g_name, ha="left", va="center", fontsize=10.6, fontweight="bold", color=col, zorder=5)
        ax.text(31.5, yg + 2.4, g_rule, ha="left", va="center", fontsize=10.2, color=SLATE, zorder=5)

    # Stage 4: 4-Stage OMS & Final Output (y=4.0 .. 41.8)
    stage_zone(ax, 4.0, 41.8, "4. MANAJEMEN POSISI OMS 4-TAHAP & OUTPUT", EMERALD)

    # Top OMS 4-Stage bar inside Stage 4
    rounded_box(ax, 5.2, 22.8, 89.6, 14.4, facecolor=CARD_BG, edgecolor=SLATE, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 30.8, 5.2, 4.6, facecolor="#E2E8F0", edgecolor="none", radius=0.7, zorder=4)
    draw_icon_lock(ax, 9.8, 33.1, s=1.2, color=SLATE)
    ax.text(14.2, 34.2, "OMS Deterministik 4-Tahap (Manajemen Risiko & Posisi Aktif)", ha="left", va="center", fontsize=12.4, fontweight="bold", color=SLATE)
    ax.text(14.2, 31.8, "Berlaku ketat plus aturan Friday Close-Out pukul 20:00 UTC (hindari gap akhir pekan)", ha="left", va="center", fontsize=10.2, color=SLATE_MUTED)

    oms_steps = [
        ("Tahap 1", "Entry + Structural SL/TP", 7.2),
        ("Tahap 2", "+0.75R → Geser SL BEP", 29.0),
        ("Tahap 3", "+1.2R → Ratchet Lock", 50.8),
        ("Tahap 4", "+1.5R → Trailing Stop", 72.6),
    ]
    for st_title, st_sub, sx in oms_steps:
        rounded_box(ax, sx, 24.4, 20.2, 5.4, facecolor="#F8FAFC", edgecolor=NAVY, lw=1.2, radius=0.7, zorder=4)
        ax.text(sx + 10.1, 28.0, st_title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY, zorder=5)
        ax.text(sx + 10.1, 25.8, st_sub, ha="center", va="center", fontsize=9.5, color=SLATE, zorder=5)

    # Bottom dual outputs inside Stage 4
    rounded_box(ax, 5.2, 5.8, 43.2, 13.8, facecolor=EMERALD_SOFT, edgecolor=EMERALD, lw=2.2, radius=1.2)
    ax.text(26.8, 16.0, "EKSEKUSI LIVE METATRADER 5", ha="center", va="center", fontsize=12.4, fontweight="bold", color=EMERALD)
    ax.text(
        26.8, 10.6,
        "Kirim order resmi ke broker via MT5 API\n+ tombol darurat EMERGENCY CLOSE ALL\n(tutup jendela = minimize ke System Tray 24/7)",
        ha="center", va="center", fontsize=10.0, color=SLATE, linespacing=1.4,
    )

    rounded_box(ax, 51.6, 5.8, 43.2, 13.8, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=2.0, radius=1.2)
    ax.text(73.2, 16.0, "LAPORAN BACKTEST & AUDIT OOS", ha="center", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(
        73.2, 10.6,
        "Simpan jurnal eksekusi, kurva ekuitas,\nstatistik PWF-CV & Monte Carlo 1,000 iterasi\nmelalui tombol EXPORT REPORT (JSON / PNG)",
        ha="center", va="center", fontsize=10.0, color=SLATE, linespacing=1.4,
    )

    for rx in (RAIL_L, RAIL_R):
        col_top = EMERALD if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 116.8), (rx, 106.6), color=col_top)
        draw_arrow(ax, (rx, 84.3), (rx, 74.0), color=col_top)
        draw_arrow(ax, (rx, 47.8), (rx, 37.2), color=AMBER)
        draw_arrow(ax, (rx, 22.8), (rx, 19.6), color=col_top)

    save_canvas(fig, "pipeline_eksekusi_mt5.png")


def main():
    build_data_labeling()
    build_arsitektur_model()
    build_training()
    build_evaluasi_gates()
    build_eksekusi_mt5()


if __name__ == "__main__":
    main()
