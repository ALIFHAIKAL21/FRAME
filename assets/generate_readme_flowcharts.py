"""
Generate 5 ultra-clear, unmixed vertical colored flowcharts (1 topic per flowchart)
matching pipeline_utama.png style with large typography and plain Indonesian wording.
"""

import pathlib
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ASSETS_DIR = pathlib.Path(__file__).resolve().parent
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

# Strictly keep arrows on dual vertical rails so centered stage pills at x=50.0 never collide.
RAIL_L = 26.8
RAIL_R = 73.2


def draw_icon_layers(ax, cx, cy, s=1.3, color=NAVY):
    """Generic stacked data / layers icon."""
    for idx, dy in enumerate((0.62 * s, 0.0, -0.62 * s)):
        verts = [
            (cx, cy + dy + 0.36 * s),
            (cx + 1.05 * s, cy + dy),
            (cx, cy + dy - 0.36 * s),
            (cx - 1.05 * s, cy + dy),
        ]
        fc = NAVY_SOFT if idx == 0 else ("#FFFFFF" if idx == 1 else color)
        ax.add_patch(patches.Polygon(verts, closed=True, facecolor=fc, edgecolor=color, lw=1.7, zorder=6 - idx))


def draw_icon_split(ax, cx, cy, s=1.3, color=AMBER):
    """Generic progressive timeline split icon."""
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
    """Generic metrics gauge icon."""
    ax.add_patch(patches.Arc((cx, cy - 0.25 * s), 1.95 * s, 1.95 * s, theta1=0, theta2=180, edgecolor=color, lw=2.4, zorder=5))
    ax.plot([cx - 1.0 * s, cx + 1.0 * s], [cy - 0.25 * s, cy - 0.25 * s], color="#CBD5E1", lw=1.4, zorder=5)
    ax.plot([cx, cx + 0.55 * s], [cy - 0.25 * s, cy + 0.52 * s], color=NAVY, lw=2.3, zorder=6)
    ax.add_patch(patches.Circle((cx, cy - 0.25 * s), 0.20 * s, facecolor=NAVY, zorder=7))


def draw_icon_terminal(ax, cx, cy, s=1.35, color=NAVY):
    """Generic application window icon."""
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


def init_canvas(title, subtitle, ylim_top=144, fig_h=16.2):
    fig, ax = plt.subplots(figsize=(11.5, fig_h), dpi=220)
    fig.patch.set_facecolor(BG_PAGE)
    ax.set_facecolor(BG_PAGE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ylim_top)
    ax.axis("off")
    rounded_box(ax, 1.0, 1.0, 98.0, ylim_top - 2.0, facecolor=BG_PAGE, edgecolor=BORDER_PAGE, lw=2.0, radius=1.8, zorder=0)
    ax.text(50.0, ylim_top - 4.4, title, ha="center", va="center", fontsize=17.2, fontweight="bold", color=NAVY)
    ax.text(50.0, ylim_top - 7.8, subtitle, ha="center", va="center", fontsize=11.3, color=SLATE_MUTED)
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
# FLOWCHART 2: KHUSUS PERSIAPAN DATA & PEMBAGIAN UJI (BAB 3)
# ==============================================================================
def build_data_labeling():
    fig, ax = init_canvas(
        "FRAME — PERSIAPAN DATA & PWF-CV SPLITTING",
        "1. Cleaning Data M30  →  2. 15 Fitur Scale-Free (Teknikal)  →  3. Labeling Terpisah  →  4. PWF-CV",
        ylim_top=146, fig_h=16.5,
    )

    # Stage 1: Clean Market Data
    stage_zone(ax, 118.5, 134.0, "1. CLEANING DATA PASAR MENTAH", NAVY)
    rounded_box(ax, 5.2, 120.2, 89.6, 9.6, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 122.2, 6.2, 5.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_candlestick(ax, 10.3, 125.0, s=1.4, color=NAVY)
    ax.text(15.6, 127.0, "99,000 Candle Emas XAU/USD M30 (2018–2026 UTC)", ha="left", va="center", fontsize=13.2, fontweight="bold", color=NAVY)
    ax.text(
        15.6, 123.1,
        "• Buang bar libur akhir pekan dan tandai jam spread lebar (Rollover Quarantine 21:00–22:00 UTC)\n"
        "• Rapikan 4 titik lonjakan rusak (Bad-Tick Clamping) tanpa memutus urutan waktu candle",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.42,
    )

    # Stage 2: Convert Prices to Fair Scale-Free Technical Features
    stage_zone(ax, 95.5, 114.5, "2. FITUR SCALE-FREE (MURNI TEKNIKAL)", TEAL)
    rounded_box(ax, 5.2, 97.2, 89.6, 13.0, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 103.6, 6.2, 5.2, facecolor=TEAL_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_layers(ax, 10.3, 106.2, s=1.35, color=TEAL)
    ax.text(15.6, 107.6, "15 Channel Scale-Free (98,873 Bar Siap Pakai) — Zero Raw Price", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(15.6, 104.8, "Harga dinormalkan ke EMA-64 & ATR-64 agar pola tahun 2018 (USD 1,160) setara dengan 2026 (USD 5,598)", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        7.5, 100.0,
        "100% Teknikal & SMC: OHLC Normal, Volume Z-Score, SMA 9×21, SMI, Order Block, Liquidity Sweep & Tren H4",
        ha="left", va="center", fontsize=10.7, color=SLATE,
    )

    # Stage 3: Separate Answer Labels per Model
    stage_zone(ax, 56.5, 91.5, "3. LABELING TERPISAH PER MODEL", NAVY)

    # Left: Label MOMENT
    rounded_box(ax, 5.2, 58.3, 43.2, 29.0, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 80.9, 5.2, 4.8, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_grid(ax, 9.6, 83.3, s=1.25, color=NAVY)
    ax.text(13.6, 84.3, "Triple Barrier Method (5 Kelas)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=NAVY)
    ax.text(13.6, 81.9, "Label Model 1: MOMENT (16 Bar / 8 Jam)", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        7.2, 72.8,
        "• Hitung peluang target TP (1R/2R) vs SL ATR\n"
        "• Net-of-cost (potong spread & komisi broker)\n"
        "• Jika ragu / kena SL dulu → anggap HOLD",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.55,
    )
    rounded_box(ax, 7.2, 60.2, 39.2, 4.6, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.2, radius=0.7, zorder=4)
    ax.text(26.8, 62.5, "Kelas: HOLD, BUY (1R/2R), atau SELL (1R/2R)", ha="center", va="center", fontsize=10.4, fontweight="bold", color=NAVY, zorder=6)

    # Right: Label Mamba
    rounded_box(ax, 51.6, 58.3, 43.2, 29.0, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 80.9, 5.2, 4.8, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 83.3, s=1.25, color=TEAL)
    ax.text(60.0, 84.3, "Directional Trap Label (2 Kelas)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=TEAL)
    ax.text(60.0, 81.9, "Label Model 2: Mamba (2 Bar / 1 Jam)", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        53.6, 72.8,
        "• Deteksi harga barusan langsung berbalik\n"
        "  tajam menjebak trader (Bull / Bear Trap)\n"
        "• Beri bobot ekstra saat volatilitas ATR tinggi",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.55,
    )
    rounded_box(ax, 53.6, 60.2, 39.2, 4.6, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.2, radius=0.7, zorder=4)
    ax.text(73.2, 62.5, "Label: [bull_trap, bear_trap] + Bobot ATR", ha="center", va="center", fontsize=10.4, fontweight="bold", color=TEAL, zorder=6)

    # Stage 4: Time-Series Split Without Leakage
    stage_zone(ax, 3.0, 52.5, "4. EXPANDING PWF-CV (ANTI-LEAKAGE)", AMBER)
    rounded_box(ax, 5.2, 4.8, 89.6, 43.4, facecolor=CARD_BG, edgecolor=AMBER, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 41.6, 6.0, 5.0, facecolor=AMBER_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_split(ax, 10.2, 44.1, s=1.35, color=AMBER)
    ax.text(15.2, 45.3, "Purged Walk-Forward Cross-Validation (PWF-CV) + Jeda Buang 64 Bar", ha="left", va="center", fontsize=12.6, fontweight="bold", color=AMBER)
    ax.text(15.2, 42.6, "Purge 16 bar + Embargo 48 bar (32 jam) di antara Train & OOS Test agar model tidak bocor masa depan", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)

    folds = [
        ("Fold 1", "Train 2018–2022", "Purge + Embargo 64 Bar", "OOS Test 2023", False),
        ("Fold 2", "Train 2018–2023", "Purge + Embargo 64 Bar", "OOS Test 2024", False),
        ("Fold 3", "Train 2018–2024", "Purge + Embargo 64 Bar", "OOS Test 2025", False),
        ("Fold 4 (Dipakai)", "Train 2018–2025", "Purge + Embargo 64 Bar", "OOS Test 2026", True),
    ]
    for (fname, tr, buf, te, hi), yf in zip(folds, [34.4, 26.8, 19.2, 11.4]):
        fc = AMBER_SOFT if hi else "#F8FAFC"
        ec = AMBER if hi else "#CBD5E1"
        rounded_box(ax, 7.2, yf, 85.6, 5.6, facecolor=fc, edgecolor=ec, lw=1.8 if hi else 1.1, radius=0.8, zorder=4)
        ax.text(9.0, yf + 2.8, fname, ha="left", va="center", fontsize=10.8, fontweight="bold", color=AMBER if hi else NAVY, zorder=5)
        ax.text(28.5, yf + 2.8, tr, ha="left", va="center", fontsize=10.6, fontweight="bold" if hi else "normal", color=SLATE, zorder=5)
        ax.text(59.0, yf + 2.8, f"│ {buf} │", ha="center", va="center", fontsize=9.8, color=SLATE_MUTED, zorder=5)
        ax.text(91.0, yf + 2.8, te, ha="right", va="center", fontsize=10.6, fontweight="bold", color=EMERALD if hi else TEAL, zorder=5)

    ax.text(
        50.0, 7.6,
        "*Catatan: Di tiap fold, subset OOS juga dipakai sebagai val_loader untuk early stopping checkpoint terbaik.",
        ha="center", va="center", fontsize=9.8, style="italic", color=SLATE_MUTED, zorder=5,
    )

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 120.2), (rx, 110.2), color=col)
        draw_arrow(ax, (rx, 97.2), (rx, 87.3), color=col)
        draw_arrow(ax, (rx, 58.3), (rx, 48.2), color=col)

    save_canvas(fig, "pipeline_data_labeling.png")


# ==============================================================================
# FLOWCHART 3: KHUSUS CARA KERJA DUA MODEL (BAB 4)
# ==============================================================================
def build_arsitektur_model():
    fig, ax = init_canvas(
        "FRAME — ARSITEKTUR DUAL-BRAIN (MOMENT+LoRA vs BiMamba)",
        "Input Teknikal 64 Bar  →  Patching vs Sekuensial  →  Transformer LoRA vs Selective SSM  →  Output",
        ylim_top=144, fig_h=16.2,
    )

    # Stage 1: Shared Input
    stage_zone(ax, 118.5, 132.0, "1. INPUT TEKNIKAL SCALE-FREE BERSAMA", NAVY)
    rounded_box(ax, 5.2, 120.2, 89.6, 7.8, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 121.6, 5.8, 5.0, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_layers(ax, 10.1, 124.1, s=1.3, color=NAVY)
    ax.text(15.2, 125.4, "64 Candle Terakhir (32 Jam) × 15 Fitur Teknikal & Struktur Pasar", ha="left", va="center", fontsize=13.2, fontweight="bold", color=NAVY)
    ax.text(15.2, 122.4, "Data harga & indikator murni teknikal dibaca serentak oleh kedua otak AI dengan metode berbeda", ha="left", va="center", fontsize=10.8, color=SLATE)

    # Stage 2: How Each Reads Data
    stage_zone(ax, 92.5, 114.5, "2. REPRESENTASI DATA AWAL", SLATE)

    rounded_box(ax, 5.2, 94.3, 43.2, 15.8, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 104.1, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_grid(ax, 9.6, 106.4, s=1.2, color=NAVY)
    ax.text(13.6, 107.4, "Patching 8×8 + PosEmb", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 105.0, "Model 1: MOMENT-1-large", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        7.2, 99.0,
        "Memotong 64 candle menjadi 8 blok waktu\n"
        "(per 4 jam) agar tren besar terlihat jelas\n"
        "tanpa gangguan fluktuasi per candle.",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 94.3, 43.2, 15.8, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    rounded_box(ax, 53.4, 104.1, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 106.4, s=1.2, color=TEAL)
    ax.text(60.0, 107.4, "Proyeksi Sekuensial (64 Step)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=TEAL)
    ax.text(60.0, 105.0, "Model 2: Micro-BiMamba4TS", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        53.6, 99.0,
        "Mempertahankan 64 candle satu per satu\n"
        "tanpa dipotong blok agar kejutan gerak\n"
        "cepat (1–2 bar) tidak terlewat.",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.42,
    )

    # Stage 3: Core Brain Process
    stage_zone(ax, 47.0, 88.5, "3. ARSITEKTUR INTI (LoRA vs SSM)", NAVY)

    rounded_box(ax, 5.2, 48.8, 43.2, 35.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.2, radius=1.2)
    rounded_box(ax, 7.0, 78.0, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 80.3, s=1.2, color=NAVY)
    ax.text(13.6, 81.3, "24× T5 Encoder + LoRA (r=16)", ha="left", va="center", fontsize=12.4, fontweight="bold", color=NAVY)
    ax.text(13.6, 78.9, "Multi-Head Attention (344.5M Param)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        7.2, 68.4,
        "• Backbone T5 341.23M param dikunci beku\n"
        "• Jalur adapter LoRA (r=16, 3.28M) adaptasi\n"
        "  membaca pola emas pada layer q, k, v, o\n"
        "• Mean Pooling 8 blok → fokus struktur tren\n"
        "  makro & target Risk-Reward (1R / 2R)",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 7.4, 51.0, 38.8, 5.8, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.2, radius=0.8, zorder=4)
    ax.text(26.8, 53.9, "Kelebihan: Peka terhadap arah tren besar", ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY, zorder=6)

    rounded_box(ax, 51.6, 48.8, 43.2, 35.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.2, radius=1.2)
    rounded_box(ax, 53.4, 78.0, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 80.3, s=1.2, color=TEAL)
    ax.text(60.0, 81.3, "Bidirectional Selective SSM", ha="left", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 78.9, "FastSelectiveSSM (310,210 Param)", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        53.6, 68.4,
        "• Dual Scan: 2× Forward SSM + Flip Waktu\n"
        "  2× Backward SSM (tanpa Self-Attention)\n"
        "• Pakai Causal Conv1d (k=4) + S6 selektif\n"
        "• Menggabungkan state akhir maju-mundur\n"
        "  untuk mendeteksi kelelahan momentum",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 53.8, 51.0, 38.8, 5.8, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.2, radius=0.8, zorder=4)
    ax.text(73.2, 53.9, "Kelebihan: Peka mendeteksi jebakan palsu", ha="center", va="center", fontsize=10.6, fontweight="bold", color=TEAL, zorder=6)

    # Stage 4: Outputs
    stage_zone(ax, 4.0, 43.0, "4. HEAD & OUTPUT MASING-MASING MODEL", EMERALD)

    rounded_box(ax, 5.2, 6.0, 43.2, 32.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 32.2, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_target(ax, 9.6, 34.5, s=1.2, color=NAVY)
    ax.text(13.6, 35.4, "Softmax Head: Prediksi Arah", ha="left", va="center", fontsize=12.5, fontweight="bold", color=NAVY)
    ax.text(13.6, 33.0, "Menjawab: Mau Masuk Arah Mana?", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        26.8, 23.6,
        "Memberi nilai persentase peluang untuk\n"
        "5 pilihan keputusan transaksi:\n"
        "HOLD · BUY 1R · BUY 2R · SELL 1R · SELL 2R",
        ha="center", va="center", fontsize=10.8, color=SLATE, linespacing=1.5,
    )
    rounded_box(ax, 7.6, 8.2, 38.4, 6.0, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.3, radius=0.8, zorder=4)
    ax.text(26.8, 11.2, "Output: Probabilitas 5 Aksi (Total 100%)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=NAVY, zorder=6)

    rounded_box(ax, 51.6, 6.0, 43.2, 32.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 32.2, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_shield(ax, 56.0, 34.5, s=1.2, color=TEAL)
    ax.text(60.0, 35.4, "Sigmoid MLP Head: Skor Trap", ha="left", va="center", fontsize=12.5, fontweight="bold", color=TEAL)
    ax.text(60.0, 33.0, "Menjawab: Aman Masuk atau Batal?", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        73.2, 23.6,
        "Memberi skor bahaya 0% sampai 100%\n"
        "apakah sinyal arah barusan rawan terkena\n"
        "jebakan naik (Bull) atau turun (Bear Trap)",
        ha="center", va="center", fontsize=10.8, color=SLATE, linespacing=1.5,
    )
    rounded_box(ax, 54.0, 8.2, 38.4, 6.0, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.3, radius=0.8, zorder=4)
    ax.text(73.2, 11.2, "Output: [p_bull_trap, p_bear_trap]", ha="center", va="center", fontsize=10.8, fontweight="bold", color=TEAL, zorder=6)

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 120.2), (rx, 110.1), color=col)
        draw_arrow(ax, (rx, 94.3), (rx, 84.2), color=col)
        draw_arrow(ax, (rx, 48.8), (rx, 38.4), color=col)

    save_canvas(fig, "pipeline_arsitektur_model.png")


# ==============================================================================
# FLOWCHART 4: KHUSUS CARA MELATIH KEDUA MODEL (BAB 5)
# ==============================================================================
def build_training():
    fig, ax = init_canvas(
        "FRAME — METODE TRAINING DUAL-MODEL",
        "Dilatih Terpisah (PEFT LoRA + Continual PWF-CV  vs  Supervised From Scratch)",
        ylim_top=144, fig_h=16.2,
    )

    # Stage 1: Initial Knowledge
    stage_zone(ax, 106.5, 132.0, "1. METODE ADAPTASI & INISIALISASI", NAVY)

    rounded_box(ax, 5.2, 108.3, 43.2, 19.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 121.5, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 123.8, s=1.2, color=NAVY)
    ax.text(13.6, 124.7, "PEFT / LoRA (MOMENT)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=NAVY)
    ax.text(13.6, 122.3, "Freeze 99% + Continual PWF-CV", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        7.2, 114.6,
        "• Otak bawaan 341.23M dikunci (frozen)\n"
        "• Adapter LoRA (r=16, α=32, 0.954%) dilatih\n"
        "  agar paham emas tanpa merusak ilmu dasar",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.45,
    )

    rounded_box(ax, 51.6, 108.3, 43.2, 19.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 121.5, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 123.8, s=1.2, color=TEAL)
    ax.text(60.0, 124.7, "From Scratch (Mamba SSM)", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 122.3, "Supervised Independen Per Fold", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)
    ax.text(
        53.6, 114.6,
        "• Seluruh 310,210 parameter dilatih dari nol\n"
        "• Terpisah total dari MOMENT agar tidak\n"
        "  memicu catastrophic forgetting antar model",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.45,
    )

    # Stage 2: Loss / Penalty
    stage_zone(ax, 74.0, 102.5, "2. FUNGSI LOSS & AUGMENTASI", AMBER)

    rounded_box(ax, 5.2, 75.8, 43.2, 22.4, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    ax.text(26.8, 95.0, "DirectionalFocalLoss + Augmentasi", ha="center", va="center", fontsize=12.2, fontweight="bold", color=NAVY)
    ax.text(
        7.2, 85.4,
        "• Class-Balanced Focal Loss agar model\n"
        "  tidak malas menjawab HOLD saat ragu\n"
        "• Aux Directional BCE (λ=0.5) hukum ekstra\n"
        "  jika arah BUY tertukar menjadi SELL\n"
        "• Gaussian Jitter 0.01 + Patch Mask 10–12.5%",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.44,
    )

    rounded_box(ax, 51.6, 75.8, 43.2, 22.4, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    ax.text(73.2, 95.0, "MambaDirectionalFocalLoss × ATR", ha="center", va="center", fontsize=12.2, fontweight="bold", color=TEAL)
    ax.text(
        53.6, 85.4,
        "• Binary Focal Loss (γ=2.0, α=0.6) khusus\n"
        "  menangkap jebakan trap yang jarang muncul\n"
        "• Dikalikan bobot volatilitas ATR(14) [0.5, 2.5]\n"
        "  agar makin peka saat pasar bergejolak\n"
        "• Tanpa noise input (pakai Dropout 0.15)",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.44,
    )

    # Stage 3: Optimization Speed
    stage_zone(ax, 44.0, 70.0, "3. OPTIMASI ADAMW & SCHEDULER", SLATE)

    rounded_box(ax, 5.2, 45.8, 43.2, 19.8, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 59.4, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 9.6, 61.7, s=1.15, color=NAVY)
    ax.text(13.6, 62.6, "AdamW + Cosine Warmup LR", ha="left", va="center", fontsize=12.2, fontweight="bold", color=NAVY)
    ax.text(13.6, 60.2, "FP16 AMP & Gradient Accumulation", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        7.2, 52.4,
        "• Learning rate halus (lr = 5e-5, wd = 0.01)\n"
        "• Warm-Start berlanjut dari Fold 1 ke Fold 4\n"
        "• Grad Clip 1.0 & Effective Batch 128",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.48,
    )

    rounded_box(ax, 51.6, 45.8, 43.2, 19.8, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    rounded_box(ax, 53.4, 59.4, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 61.7, s=1.15, color=TEAL)
    ax.text(60.0, 62.6, "AdamW + CosineAnnealingLR", ha="left", va="center", fontsize=12.2, fontweight="bold", color=TEAL)
    ax.text(60.0, 60.2, "Training Cepat 10 Epoch Per Fold", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        53.6, 52.4,
        "• Learning rate (lr = 1e-3, wd = 1e-4)\n"
        "• Berjalan 10 epoch (batch 128) tiap fold\n"
        "• Grad Clip 1.0 untuk kestabilan SSM",
        ha="left", va="center", fontsize=10.6, color=SLATE, linespacing=1.48,
    )

    # Stage 4: Save Best Version
    stage_zone(ax, 4.0, 40.0, "4. CHECKPOINT & SKOR TERBAIK FOLD 4", EMERALD)

    rounded_box(ax, 5.2, 6.0, 43.2, 29.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.1, radius=1.2)
    rounded_box(ax, 7.0, 29.2, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 9.6, 31.5, s=1.2, color=NAVY)
    ax.text(13.6, 32.4, "Early Stopping MOMENT", ha="left", va="center", fontsize=12.4, fontweight="bold", color=NAVY)
    ax.text(13.6, 30.0, "Berdasarkan Composite Score OOS", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        26.8, 22.0,
        "Gabungan SignalPrec (0.4), DirAcc (0.4),\n"
        "dan MacroF1 (0.2) — berhenti otomatis\n"
        "saat skor tidak lagi naik.",
        ha="center", va="center", fontsize=10.6, color=SLATE, linespacing=1.48,
    )
    rounded_box(ax, 7.6, 8.2, 38.4, 6.4, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.4, radius=0.8, zorder=4)
    ax.text(26.8, 11.4, "moment_fold4.pt (Epoch 7)\nComposite Score: 0.3097", ha="center", va="center", fontsize=10.6, fontweight="bold", color=NAVY, linespacing=1.35, zorder=6)

    rounded_box(ax, 51.6, 6.0, 43.2, 29.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.1, radius=1.2)
    rounded_box(ax, 53.4, 29.2, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 56.0, 31.5, s=1.2, color=TEAL)
    ax.text(60.0, 32.4, "Seleksi Bobot Mamba", ha="left", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 30.0, "Berdasarkan Val Loss + OOS ROC-AUC", ha="left", va="center", fontsize=10.3, color=SLATE_MUTED)
    ax.text(
        73.2, 22.0,
        "Menyimpan bobot dengan Focal Val Loss\n"
        "paling kecil di akhir epoch, lalu diuji\n"
        "kemampuan pisah trap (ROC-AUC) OOS 2026.",
        ha="center", va="center", fontsize=10.6, color=SLATE, linespacing=1.48,
    )
    rounded_box(ax, 54.0, 8.2, 38.4, 6.4, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.4, radius=0.8, zorder=4)
    ax.text(73.2, 11.4, "mamba_fold4.pt (Epoch 4)\nVal Loss 0.02475 · Mean ROC-AUC 0.8135", ha="center", va="center", fontsize=10.3, fontweight="bold", color=TEAL, linespacing=1.35, zorder=6)

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 108.3), (rx, 98.2), color=col)
        draw_arrow(ax, (rx, 75.8), (rx, 65.6), color=col)
        draw_arrow(ax, (rx, 45.8), (rx, 35.4), color=col)

    save_canvas(fig, "pipeline_training.png")


# ==============================================================================
# FLOWCHART 5: KHUSUS HASIL UJI & 3 SYARAT KELULUSAN (BAB 6)
# ==============================================================================
def build_evaluasi_gates():
    fig, ax = init_canvas(
        "FRAME — SKOR CHECKPOINT & AUDIT 3 SCIENTIFIC GATES",
        "Skor Kedua Checkpoint Fold 4  →  Simulasi PWF-CV OOS  →  3 Scientific Gates & Monte Carlo",
        ylim_top=144, fig_h=16.2,
    )

    # Stage 1: Both Checkpoint Scores Highlighted
    stage_zone(ax, 108.5, 132.0, "1. SKOR KEDUA CHECKPOINT TERAKHIR (FOLD 4)", NAVY)

    rounded_box(ax, 5.2, 110.3, 43.2, 17.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.0, 121.6, 5.2, 4.4, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 123.8, s=1.15, color=NAVY)
    ax.text(13.6, 124.7, "Model 1: moment_fold4.pt (Ep. 7)", ha="left", va="center", fontsize=12.0, fontweight="bold", color=NAVY)
    ax.text(13.6, 122.3, "Composite Score: 0.3097  (Loss 1.1179)", ha="left", va="center", fontsize=10.3, fontweight="bold", color=NAVY)
    ax.text(
        7.2, 115.4,
        "• Acc Mentah 27.18% | Macro F1: 0.2573\n"
        "• Dir Acc 41.20% | Non-HOLD Prec: 23.37%\n"
        "• Butuh filter Conf >= 0.32 & Mamba Veto",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 110.3, 43.2, 17.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.2)
    rounded_box(ax, 53.4, 121.6, 5.2, 4.4, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 123.8, s=1.15, color=TEAL)
    ax.text(60.0, 124.7, "Model 2: mamba_fold4.pt (Ep. 4)", ha="left", va="center", fontsize=12.0, fontweight="bold", color=TEAL)
    ax.text(60.0, 122.3, "Val Loss: 0.02475 | Mean ROC-AUC: 0.8135", ha="left", va="center", fontsize=10.1, fontweight="bold", color=TEAL)
    ax.text(
        53.6, 115.4,
        "• Bull Trap AUC: 0.8065 | Bear Trap: 0.8205\n"
        "• Recall Trap (@0.35): 64.90% / 62.35%\n"
        "• Mem-veto entry berisiko pembalikan cepat",
        ha="left", va="center", fontsize=10.3, color=SLATE, linespacing=1.42,
    )

    # Stage 2: OOS Trading Results
    stage_zone(ax, 74.0, 104.5, "2. HASIL SIMULASI PWF-CV OOS (MODAL $250)", SLATE)
    rounded_box(ax, 5.2, 75.8, 89.6, 24.4, facecolor=CARD_BG, edgecolor=SLATE, lw=2.0, radius=1.2)
    ax.text(
        50.0, 97.3,
        "Simulasi Nyata (+ Spread, Slippage & Komisi) Gabungan MOMENT+LoRA & BiMamba:",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color=NAVY,
    )

    rows_sim = [
        ("Fold 3 (OOS 2025)", "52 Transaksi  ·  Menang 50.00%  ·  Untung +$84.83  ·  PF 1.23  ·  Sharpe 0.64  ·  DD 33.2%", False),
        ("Fold 4 (OOS 2026)", "135 Transaksi ·  Menang 60.74%  ·  Untung +$636.12 ·  PF 1.70  ·  Sharpe 3.09  ·  DD 17.2%", False),
        ("Gabungan OOS 25–26", "187 Transaksi ·  Menang 57.75%  ·  Untung Bersih +$720.95  ·  PF 1.56  ·  Sharpe 1.30", True),
    ]
    for (lbl, stats, hi), ys in zip(rows_sim, [89.8, 83.5, 77.2]):
        fc = EMERALD_SOFT if hi else "#F8FAFC"
        ec = EMERALD if hi else "#CBD5E1"
        rounded_box(ax, 7.2, ys, 85.6, 5.0, facecolor=fc, edgecolor=ec, lw=1.6 if hi else 1.0, radius=0.8, zorder=4)
        ax.text(9.0, ys + 2.5, lbl, ha="left", va="center", fontsize=10.6, fontweight="bold", color=EMERALD if hi else NAVY, zorder=5)
        ax.text(91.0, ys + 2.5, stats, ha="right", va="center", fontsize=10.1, fontweight="bold" if hi else "normal", color=SLATE, zorder=5)

    # Stage 3: 3 Strict Scientific Gates
    stage_zone(ax, 30.5, 70.0, "3. AUDIT 3 SCIENTIFIC GATES + MONTE CARLO", AMBER)

    gates = [
        (
            "Gate 1 — Sharpe Ratio OOS >= 1.40",
            "Hasil gabungan: 1.30 (Tahun 2026 kuat 3.09, tapi tahun 2025 masih marginal 0.64)",
            "BELUM LULUS",
            RED_VETO,
            RED_SOFT,
            55.6,
        ),
        (
            "Gate 2 — Monte Carlo 1,000× (P95 DD <= 18%)",
            "Risiko normal P95: -16.01%  (Catatan: risiko kasus ekstrem P5 mencapai -54.59%)",
            "LULUS*",
            AMBER,
            AMBER_SOFT,
            44.2,
        ),
        (
            "Gate 3 — Net Profit Factor >= 1.35",
            "Hasil gabungan: 1.56 bersih setelah dipotong seluruh biaya trading realistis",
            "LULUS",
            EMERALD,
            EMERALD_SOFT,
            32.8,
        ),
    ]
    for g_title, g_desc, badge, col, bg, yg in gates:
        rounded_box(ax, 5.2, yg, 89.6, 9.4, facecolor=bg, edgecolor=col, lw=2.0, radius=1.1)
        ax.text(8.0, yg + 6.3, g_title, ha="left", va="center", fontsize=12.2, fontweight="bold", color=col)
        ax.text(8.0, yg + 2.8, g_desc, ha="left", va="center", fontsize=10.5, color=SLATE)
        rounded_box(ax, 78.6, yg + 2.1, 14.2, 5.2, facecolor=col, edgecolor="none", radius=0.8, zorder=5)
        ax.text(85.7, yg + 4.7, badge, ha="center", va="center", fontsize=10.8, fontweight="bold", color="#FFFFFF", zorder=6)

    # Stage 4: Status Conclusion
    stage_zone(ax, 4.0, 26.5, "4. KESIMPULAN STATUS SAAT INI", RED_VETO)
    rounded_box(ax, 5.2, 5.8, 89.6, 16.2, facecolor=RED_SOFT, edgecolor=RED_VETO, lw=2.2, ls="--", radius=1.2)
    rounded_box(ax, 7.4, 10.9, 6.2, 6.0, facecolor="#FFFFFF", edgecolor=RED_VETO, lw=1.4, radius=0.8, zorder=4)
    draw_icon_pause(ax, 10.5, 13.9, s=1.4, color=RED_VETO)
    ax.text(16.0, 17.5, "VERDICT: all_gates_passed = false (2 Gate Lulus, 1 Gate Belum Lulus)", ha="left", va="center", fontsize=13.0, fontweight="bold", color=RED_VETO)
    ax.text(
        16.0, 11.4,
        "• Belum memenuhi syarat produksi modal penuh (perlu penguatan performa pasar seperti 2025)\n"
        "• Wajib dijalankan di Akun Demo MetaTrader 5 untuk belajar, simulasi, & pemantauan riset",
        ha="left", va="center", fontsize=10.7, color=SLATE, linespacing=1.45,
    )

    for rx in (RAIL_L, RAIL_R):
        col = NAVY if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 110.3), (rx, 100.2), color=col)
        draw_arrow(ax, (rx, 75.8), (rx, 65.0), color=SLATE)
        draw_arrow(ax, (rx, 32.8), (rx, 22.0), color=RED_VETO, ls="--")

    save_canvas(fig, "pipeline_evaluasi_gates.png")


# ==============================================================================
# FLOWCHART 6: KHUSUS CARA PAKAI APLIKASI & ATURAN EKSEKUSI MT5 (BAB 1-2 & 7)
# ==============================================================================
def build_eksekusi_mt5():
    fig, ax = init_canvas(
        "FRAME — CARA PAKAI & ATURAN EKSEKUSI KE MT5",
        "1. Buka & Login  →  2. Pilih Mode Kerja  →  3. Cek 3 Syarat Aman  →  4. Kawal Order di MT5",
        ylim_top=144, fig_h=16.2,
    )

    # Stage 1: Open App & Login
    stage_zone(ax, 114.0, 132.0, "1. BUKA APLIKASI & PILIH HAK AKSES", NAVY)
    rounded_box(ax, 5.2, 115.8, 89.6, 11.8, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 118.9, 6.2, 5.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_terminal(ax, 10.3, 121.7, s=1.35, color=NAVY)
    ax.text(15.6, 124.5, "Jalankan START_DESKTOP_COCKPIT.bat  →  Masukkan PIN Login:", ha="left", va="center", fontsize=13.0, fontweight="bold", color=NAVY)
    ax.text(
        15.6, 119.6,
        "• PIN 789012 (Kendali Penuh): Bisa menjalankan Simulasi Backtest maupun Live Trading MT5\n"
        "• PIN 123456 (Mode Lihat Saja): Hanya melihat grafik & statistik tanpa bisa tekan order",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.45,
    )

    # Stage 2: Choose App Mode
    stage_zone(ax, 82.0, 110.0, "2. PILIH MODE KERJA DI COCKPIT", SLATE)

    rounded_box(ax, 5.2, 83.8, 43.2, 21.8, facecolor=CARD_BG, edgecolor=EMERALD, lw=2.1, radius=1.2)
    rounded_box(ax, 7.0, 99.4, 5.2, 4.6, facecolor=EMERALD_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_target(ax, 9.6, 101.7, s=1.18, color=EMERALD)
    ax.text(13.6, 102.6, "Tab 0: LIVE TRADER", ha="left", va="center", fontsize=12.8, fontweight="bold", color=EMERALD)
    ax.text(13.6, 100.2, "Wajib Terminal MetaTrader 5 Aktif", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        7.2, 91.6,
        "1. Buka MT5, login Akun Demo, tampilkan\n"
        "   XAUUSD & nyalakan Algo Trading\n"
        "2. Klik TEST MT5 CONNECTION → CONNECTED\n"
        "3. Klik STEP 1: LOCK → STEP 2: ARM AGENT\n"
        "   (Tanpa MT5, tombol order mati otomatis)",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 83.8, 43.2, 21.8, facecolor=CARD_BG, edgecolor=TEAL, lw=2.1, radius=1.2)
    rounded_box(ax, 53.4, 99.4, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_gauge(ax, 56.0, 101.7, s=1.18, color=TEAL)
    ax.text(60.0, 102.6, "Tab 1: CAUSAL BACKTEST", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEAL)
    ax.text(60.0, 100.2, "Simulasi Data Masa Lalu Tanpa Broker", ha="left", va="center", fontsize=10.4, color=SLATE_MUTED)
    ax.text(
        53.6, 91.6,
        "1. Pilih rentang tahun (2023–2026), modal\n"
        "   awal, ukuran lot, & profil strategi\n"
        "2. Klik EXECUTE SIMULATION\n"
        "3. Cek 5 tab hasil (kurva profit, grafik\n"
        "   TradingView, jurnal) & ekspor laporan",
        ha="left", va="center", fontsize=10.5, color=SLATE, linespacing=1.42,
    )

    # Stage 3: 3 Mandatory Checks Before Order
    stage_zone(ax, 46.5, 78.0, "3. 3 FILTER WAJIB SEBELUM BUKA ORDER", AMBER)
    rounded_box(ax, 5.2, 48.3, 89.6, 25.3, facecolor=CARD_BG, edgecolor=AMBER, lw=2.1, radius=1.2)
    rounded_box(ax, 7.2, 67.2, 5.8, 5.0, facecolor=AMBER_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_shield(ax, 10.1, 69.7, s=1.3, color=AMBER)
    ax.text(15.2, 70.8, "Aturan Ini Dipakai di Mode Live Trading Maupun Simulasi Backtest", ha="left", va="center", fontsize=12.8, fontweight="bold", color=AMBER)
    ax.text(15.2, 68.2, "Setiap candle 30 menit ditutup, sistem memeriksa 3 syarat wajib berikut:", ha="left", va="center", fontsize=10.6, color=SLATE_MUTED)

    gate_rows = [
        ("1. Keyakinan MOMENT+LoRA", "Yakin arah >= 32% dan unggul minimal 1% di atas pilihan HOLD", 61.2, NAVY, NAVY_SOFT),
        ("2. Rem Jebakan BiMamba", "Batal masuk jika skor bahaya trap >= 35% (Live) atau >= 42% (PWF-CV)", 55.3, TEAL, TEAL_SOFT),
        ("3. Filter Jam & Tren", "Cek jam sesi likuid, rollover spread & searah tren makro EMA200", 49.4, AMBER, AMBER_SOFT),
    ]
    for g_name, g_rule, yg, col, bg in gate_rows:
        rounded_box(ax, 7.2, yg, 85.6, 4.8, facecolor=bg, edgecolor=col, lw=1.2, radius=0.7, zorder=4)
        ax.text(9.0, yg + 2.4, g_name, ha="left", va="center", fontsize=10.8, fontweight="bold", color=col, zorder=5)
        ax.text(33.5, yg + 2.4, g_rule, ha="left", va="center", fontsize=10.5, color=SLATE, zorder=5)

    # Stage 4: 4-Stage OMS & MT5 Execution
    stage_zone(ax, 4.0, 42.5, "4. KAWAL TRANSAKSI 4 TAHAP → METATRADER 5", EMERALD)

    rounded_box(ax, 5.2, 22.8, 89.6, 15.2, facecolor=CARD_BG, edgecolor=SLATE, lw=2.0, radius=1.2)
    rounded_box(ax, 7.2, 31.4, 5.2, 4.6, facecolor="#E2E8F0", edgecolor="none", radius=0.7, zorder=4)
    draw_icon_lock(ax, 9.8, 33.7, s=1.2, color=SLATE)
    ax.text(14.2, 34.8, "Pengamanan Posisi Otomatis (4 Tahap Pengawalan Profit)", ha="left", va="center", fontsize=12.6, fontweight="bold", color=SLATE)
    ax.text(14.2, 32.4, "Posisi selalu memakai batas rugi (SL) dan otomatis ditutup Jumat pukul 20:00 UTC", ha="left", va="center", fontsize=10.5, color=SLATE_MUTED)

    oms_steps = [
        ("Tahap 1: Buka", "Pasang SL & TP Struktural", 7.2),
        ("Tahap 2: +0.75R", "Geser SL ke Modal (BEP)", 29.0),
        ("Tahap 3: +1.2R", "Kunci Profit Bertahap", 50.8),
        ("Tahap 4: +1.5R", "Trailing Ikuti Harga", 72.6),
    ]
    for st_title, st_sub, sx in oms_steps:
        rounded_box(ax, sx, 24.4, 20.2, 5.6, facecolor="#F8FAFC", edgecolor=NAVY, lw=1.2, radius=0.7, zorder=4)
        ax.text(sx + 10.1, 28.1, st_title, ha="center", va="center", fontsize=10.4, fontweight="bold", color=NAVY, zorder=5)
        ax.text(sx + 10.1, 25.8, st_sub, ha="center", va="center", fontsize=9.8, color=SLATE, zorder=5)

    rounded_box(ax, 5.2, 5.8, 43.2, 13.8, facecolor=EMERALD_SOFT, edgecolor=EMERALD, lw=2.2, radius=1.2)
    ax.text(26.8, 16.0, "ORDER MASUK KE METATRADER 5", ha="center", va="center", fontsize=12.4, fontweight="bold", color=EMERALD)
    ax.text(
        26.8, 10.6,
        "Order dikirim ke broker via MT5 API\n+ tombol darurat EMERGENCY CLOSE ALL\n(tutup jendela = jalan diam di System Tray)",
        ha="center", va="center", fontsize=10.2, color=SLATE, linespacing=1.42,
    )

    rounded_box(ax, 51.6, 5.8, 43.2, 13.8, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=2.0, radius=1.2)
    ax.text(73.2, 16.0, "HASIL BACKTEST & EKSPOR DATA", ha="center", va="center", fontsize=12.4, fontweight="bold", color=TEAL)
    ax.text(
        73.2, 10.6,
        "Catat semua simulasi trade, kurva profit,\ndan uji Monte Carlo untuk diekspor\nmenjadi file laporan (JSON / PNG)",
        ha="center", va="center", fontsize=10.2, color=SLATE, linespacing=1.42,
    )

    for rx in (RAIL_L, RAIL_R):
        col_top = EMERALD if rx == RAIL_L else TEAL
        draw_arrow(ax, (rx, 115.8), (rx, 105.6), color=col_top)
        draw_arrow(ax, (rx, 83.8), (rx, 73.6), color=col_top)
        draw_arrow(ax, (rx, 48.3), (rx, 38.0), color=AMBER)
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
