"""
Generate Main Opening ML Pipeline Flowchart (Vertical Top-to-Bottom, High-Readability)
for FRAME README. Deterministic Matplotlib vector-rendered PNG with geometric icons.
"""

import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "assets" / "pipeline_utama.png"

# Brand & Palette (harmonized with LOGO_UTAMA.jpg)
BG_PAGE = "#F8FAFC"
BORDER_PAGE = "#CBD5E1"
ZONE_BG = "#F1F5F9"
CARD_BG = "#FFFFFF"

NAVY = "#0C2647"
NAVY_SOFT = "#E8EEF5"
TEAL = "#0F766E"
TEAL_SOFT = "#E6F4F1"
AMBER = "#B45309"
AMBER_SOFT = "#FEF3C7"
EMERALD = "#047857"
EMERALD_SOFT = "#ECFDF5"
SLATE = "#1E293B"
SLATE_MUTED = "#475569"
RED_VETO = "#B91C1C"
RED_SOFT = "#FEF2F2"


def rounded_box(ax, x, y, w, h, facecolor=CARD_BG, edgecolor=BORDER_PAGE, lw=1.8, radius=1.3, ls="-", zorder=2):
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_icon_candlestick(ax, cx, cy, s=1.4, color=NAVY):
    """Generic candlestick chart icon."""
    bars = [
        (-1.1 * s, -0.4 * s, 0.9 * s, True),
        (0.0, -0.75 * s, 0.6 * s, False),
        (1.1 * s, -0.15 * s, 1.15 * s, True),
    ]
    for dx, lo, hi, filled in bars:
        ax.plot([cx + dx, cx + dx], [cy + lo - 0.4 * s, cy + hi + 0.4 * s], color=color, lw=2.0, zorder=5)
        rect = patches.Rectangle(
            (cx + dx - 0.34 * s, cy + lo),
            0.68 * s,
            hi - lo,
            facecolor=color if filled else "#FFFFFF",
            edgecolor=color,
            linewidth=1.8,
            zorder=6,
        )
        ax.add_patch(rect)


def draw_icon_grid(ax, cx, cy, s=1.3, color=NAVY):
    """Generic 2x2 structure / feature grid icon."""
    gap = 0.28 * s
    cell = 0.72 * s
    for ix in (-1, 1):
        for iy in (-1, 1):
            x0 = cx + (gap / 2 if ix > 0 else -gap / 2 - cell)
            y0 = cy + (gap / 2 if iy > 0 else -gap / 2 - cell)
            ax.add_patch(
                patches.FancyBboxPatch(
                    (x0, y0), cell, cell,
                    boxstyle="round,pad=0,rounding_size=0.18",
                    facecolor=NAVY_SOFT if (ix + iy) % 2 == 0 else color,
                    edgecolor=color, lw=1.6, zorder=6,
                )
            )


def draw_icon_sliders(ax, cx, cy, s=1.3, color=TEAL):
    """Generic signal sliders / pulse metrics icon."""
    offsets = [(0.75 * s, -0.4 * s), (0.0, 0.5 * s), (-0.75 * s, -0.12 * s)]
    for dy, kx in offsets:
        ax.plot([cx - 1.1 * s, cx + 1.1 * s], [cy + dy, cy + dy], color=color, lw=2.0, solid_capstyle="round", zorder=5)
        ax.add_patch(patches.Circle((cx + kx, cy + dy), 0.28 * s, facecolor="#FFFFFF", edgecolor=color, lw=2.0, zorder=6))


def draw_icon_network(ax, cx, cy, s=1.3, color=NAVY):
    """Generic 3-layer neural / transformer nodes icon."""
    layers = [
        [(cx - 0.95 * s, cy + 0.62 * s), (cx - 0.95 * s, cy - 0.62 * s)],
        [(cx, cy + 0.95 * s), (cx, cy), (cx, cy - 0.95 * s)],
        [(cx + 0.95 * s, cy + 0.50 * s), (cx + 0.95 * s, cy - 0.50 * s)],
    ]
    for i in range(len(layers) - 1):
        for p1 in layers[i]:
            for p2 in layers[i + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", lw=1.3, zorder=5)
    for layer in layers:
        for px, py in layer:
            ax.add_patch(patches.Circle((px, py), 0.25 * s, facecolor=color, edgecolor="#FFFFFF", lw=1.3, zorder=6))


def draw_icon_wave(ax, cx, cy, s=1.3, color=TEAL):
    """Generic state-space waveform / trap radar icon."""
    ts = np.linspace(-1.2 * s, 1.2 * s, 60)
    ys = np.sin(ts * 3.8 / s) * np.exp(-0.55 * (ts / s) ** 2) * 0.95 * s
    ax.plot(cx + ts, cy + ys, color=color, lw=2.5, zorder=6)
    ax.plot([cx - 1.2 * s, cx + 1.2 * s], [cy, cy], color="#CBD5E1", lw=1.1, ls="--", zorder=5)


def draw_icon_shield(ax, cx, cy, s=1.5, color=AMBER):
    """Generic validation shield icon."""
    verts = [
        (cx, cy + 1.15 * s),
        (cx + 0.98 * s, cy + 0.72 * s),
        (cx + 0.84 * s, cy - 0.28 * s),
        (cx, cy - 1.15 * s),
        (cx - 0.84 * s, cy - 0.28 * s),
        (cx - 0.98 * s, cy + 0.72 * s),
    ]
    poly = patches.Polygon(verts, closed=True, facecolor=AMBER_SOFT, edgecolor=color, lw=2.2, zorder=5)
    ax.add_patch(poly)
    ax.plot([cx - 0.38 * s, cx - 0.05 * s, cx + 0.48 * s], [cy - 0.05 * s, cy - 0.38 * s, cy + 0.38 * s], color=color, lw=2.4, zorder=6)


def draw_icon_lock(ax, cx, cy, s=1.3, color=SLATE):
    """Generic risk control lock icon."""
    body = patches.FancyBboxPatch(
        (cx - 0.75 * s, cy - 0.95 * s), 1.50 * s, 1.15 * s,
        boxstyle="round,pad=0,rounding_size=0.22",
        facecolor="#E2E8F0", edgecolor=color, lw=2.0, zorder=5,
    )
    ax.add_patch(body)
    arc = patches.Arc((cx, cy + 0.2 * s), 0.92 * s, 1.25 * s, theta1=0, theta2=180, edgecolor=color, lw=2.2, zorder=5)
    ax.add_patch(arc)
    ax.add_patch(patches.Circle((cx, cy - 0.36 * s), 0.20 * s, facecolor=color, zorder=6))


def draw_icon_target(ax, cx, cy, s=1.3, color=EMERALD):
    """Generic execution target icon."""
    ax.add_patch(patches.Circle((cx, cy), 1.0 * s, facecolor=EMERALD_SOFT, edgecolor=color, lw=2.0, zorder=5))
    ax.add_patch(patches.Circle((cx, cy), 0.52 * s, facecolor="#FFFFFF", edgecolor=color, lw=1.7, zorder=6))
    ax.add_patch(patches.Circle((cx, cy), 0.20 * s, facecolor=color, zorder=7))


def draw_icon_pause(ax, cx, cy, s=1.3, color=RED_VETO):
    """Generic hold/pause circle icon."""
    ax.add_patch(patches.Circle((cx, cy), 1.0 * s, facecolor=RED_SOFT, edgecolor=color, lw=2.0, zorder=5))
    for dx in (-0.28 * s, 0.28 * s):
        ax.plot([cx + dx, cx + dx], [cy - 0.42 * s, cy + 0.42 * s], color=color, lw=2.6, solid_capstyle="round", zorder=6)


def draw_arrow(ax, p1, p2, color=SLATE, lw=2.3, ls="-", rad=0.0, label=None, lx=None, ly=None, label_color=None):
    arrow = patches.FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=8.5,head_width=5.5",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arrow)
    if label:
        mx = lx if lx is not None else (p1[0] + p2[0]) / 2
        my = ly if ly is not None else (p1[1] + p2[1]) / 2
        ax.text(
            mx, my, label,
            ha="center", va="center",
            fontsize=11.0, fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=color, linewidth=1.3),
            zorder=8,
        )


def draw_stage_pill(ax, x, y, text, color):
    """Centered stage header badge placed safely in the middle lane away from vertical rails."""
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=10.8, fontweight="bold",
        color=color,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.1),
        zorder=4,
    )


def main():
    fig, ax = plt.subplots(figsize=(11.5, 16.0), dpi=220)
    fig.patch.set_facecolor(BG_PAGE)
    ax.set_facecolor(BG_PAGE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 142)
    ax.axis("off")

    # Outer Frame
    rounded_box(ax, 1.0, 1.0, 98.0, 140.0, facecolor=BG_PAGE, edgecolor=BORDER_PAGE, lw=2.0, radius=1.8, zorder=0)

    # Header
    ax.text(50.0, 137.4, "FRAME — ARSITEKTUR PIPELINE MACHINE LEARNING", ha="center", va="center", fontsize=17.5, fontweight="bold", color=NAVY)
    ax.text(50.0, 134.0, "Input Data  →  Fitur per Model  →  Proses Dual-Model  →  Validasi & Risiko  →  Keputusan Final", ha="center", va="center", fontsize=11.5, color=SLATE_MUTED)
    ax.plot([4.0, 96.0], [131.6, 131.6], color="#CBD5E1", lw=1.2)

    # ------------------------------------------------------------------
    # STAGE 1: INPUT DATA (y=115.2 .. 130.0)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.2, 115.2, 93.6, 14.8, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, 127.9, "1. INPUT DATA", NAVY)

    rounded_box(ax, 10.0, 116.6, 80.0, 9.2, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.2)
    rounded_box(ax, 12.2, 118.4, 6.4, 5.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_candlestick(ax, 15.4, 121.2, s=1.45, color=NAVY)
    ax.text(21.0, 122.6, "Data Pasar XAU/USD (Timeframe M30 — Murni Teknikal)", ha="left", va="center", fontsize=13.8, fontweight="bold", color=NAVY)
    ax.text(21.0, 119.4, "• 64 candle harga & volume terbaru    • 15 fitur teknikal & struktur pasar (H4 + M30)", ha="left", va="center", fontsize=11.3, color=SLATE)

    # ------------------------------------------------------------------
    # STAGE 2: FITUR SPESIFIK PER MODEL (y=86.2 .. 111.0)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.2, 86.2, 93.6, 24.8, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, 108.9, "2. EKSTRAKSI FITUR PER MODEL", SLATE)

    # Left: Input Model 1
    rounded_box(ax, 5.2, 87.8, 43.2, 18.0, facecolor=CARD_BG, edgecolor=NAVY, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 99.8, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_grid(ax, 9.6, 102.1, s=1.25, color=NAVY)
    ax.text(13.6, 103.0, "Input Model 1", ha="left", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(13.6, 100.6, "Struktur Harga & Tren Makro", ha="left", va="center", fontsize=11.0, color=SLATE_MUTED)
    ax.text(
        7.2, 93.2,
        "• Harga & Volume Ternormalisasi\n"
        "• Order Block & Liquidity Sweep\n"
        "• Tren Makro (H4) & Zona Valuasi",
        ha="left", va="center", fontsize=11.5, color=SLATE, linespacing=1.55,
    )

    # Right: Input Model 2
    rounded_box(ax, 51.6, 87.8, 43.2, 18.0, facecolor=CARD_BG, edgecolor=TEAL, lw=1.9, radius=1.2)
    rounded_box(ax, 53.4, 99.8, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_sliders(ax, 56.0, 102.1, s=1.25, color=TEAL)
    ax.text(60.0, 103.0, "Input Model 2", ha="left", va="center", fontsize=13.5, fontweight="bold", color=TEAL)
    ax.text(60.0, 100.6, "Dinamika Momentum & Kelelahan", ha="left", va="center", fontsize=11.0, color=SLATE_MUTED)
    ax.text(
        53.6, 93.2,
        "• Pergerakan Harga Bar-by-Bar\n"
        "• Momentum SMI & Sinyal Reversal\n"
        "• Kelelahan Tren & Volatilitas Pendek",
        ha="left", va="center", fontsize=11.5, color=SLATE, linespacing=1.55,
    )

    # ------------------------------------------------------------------
    # STAGE 3: PROSES DUAL-MODEL PARALEL (y=55.4 .. 82.0)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.2, 55.4, 93.6, 26.6, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, 79.9, "3. PROSES DUAL-MODEL (PARALEL)", NAVY)

    # Left: Model 1 MOMENT
    rounded_box(ax, 5.2, 57.0, 43.2, 19.8, facecolor=CARD_BG, edgecolor=NAVY, lw=2.2, radius=1.2)
    rounded_box(ax, 7.0, 70.6, 5.2, 4.6, facecolor=NAVY_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_network(ax, 9.6, 72.9, s=1.25, color=NAVY)
    ax.text(13.6, 73.8, "Model 1: MOMENT + LoRA", ha="left", va="center", fontsize=13.4, fontweight="bold", color=NAVY)
    ax.text(13.6, 71.4, "Transformer + LoRA (r=16) Penentu Arah", ha="left", va="center", fontsize=10.8, color=SLATE_MUTED)
    ax.text(
        26.8, 65.6,
        "Membaca pola konteks 64 bar untuk menilai\narah tren & potensi target (1R / 2R).",
        ha="center", va="center", fontsize=11.3, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 7.6, 58.6, 38.4, 3.5, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.2, radius=0.7, zorder=4)
    ax.text(26.8, 60.35, "Output: Probabilitas BUY / SELL / HOLD", ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY, zorder=6)

    # Right: Model 2 Mamba
    rounded_box(ax, 51.6, 57.0, 43.2, 19.8, facecolor=CARD_BG, edgecolor=TEAL, lw=2.2, radius=1.2)
    rounded_box(ax, 53.4, 70.6, 5.2, 4.6, facecolor=TEAL_SOFT, edgecolor="none", radius=0.7, zorder=4)
    draw_icon_wave(ax, 56.0, 72.9, s=1.25, color=TEAL)
    ax.text(60.0, 73.8, "Model 2: BiMamba SSM", ha="left", va="center", fontsize=13.4, fontweight="bold", color=TEAL)
    ax.text(60.0, 71.4, "Selective State Space Detektor Jebakan", ha="left", va="center", fontsize=10.8, color=SLATE_MUTED)
    ax.text(
        73.2, 65.6,
        "Melacak dinamika momentum maju-mundur\nuntuk mendeteksi jebakan balik arah (1–2 bar).",
        ha="center", va="center", fontsize=11.3, color=SLATE, linespacing=1.45,
    )
    rounded_box(ax, 54.0, 58.6, 38.4, 3.5, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.2, radius=0.7, zorder=4)
    ax.text(73.2, 60.35, "Output: Skor Risiko Bull / Bear Trap", ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEAL, zorder=6)

    # ------------------------------------------------------------------
    # STAGE 4: PENYATUAN & GERBANG VALIDASI (y=35.8 .. 51.2)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.2, 35.8, 93.6, 15.4, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, 49.1, "4. PENYATUAN & GERBANG VALIDASI", AMBER)

    rounded_box(ax, 10.0, 37.3, 80.0, 9.6, facecolor=CARD_BG, edgecolor=AMBER, lw=2.2, radius=1.2)
    rounded_box(ax, 12.2, 39.1, 6.4, 6.0, facecolor=AMBER_SOFT, edgecolor="none", radius=0.8, zorder=4)
    draw_icon_shield(ax, 15.4, 42.1, s=1.45, color=AMBER)
    ax.text(21.0, 44.3, "Gerbang Validasi & Anti-Trap", ha="left", va="center", fontsize=14.0, fontweight="bold", color=AMBER)
    ax.text(
        21.0, 40.3,
        "• Lolos hanya jika keyakinan MOMENT kuat & risiko trap BiMamba rendah\n"
        "• Filter teknikal tambahan: cek tren makro EMA200 & jam sesi likuid",
        ha="left", va="center", fontsize=11.3, color=SLATE, linespacing=1.45,
    )

    # ------------------------------------------------------------------
    # STAGE 5: MANAJEMEN RISIKO & KEPUTUSAN FINAL (y=2.6 .. 29.4)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.2, 2.6, 93.6, 26.8, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.2, radius=1.4, zorder=1)
    draw_stage_pill(ax, 50.0, 27.3, "5. RISIKO & KEPUTUSAN AKHIR", EMERALD)

    # Left Path: Manajemen Risiko -> BUY / SELL
    rounded_box(ax, 5.2, 16.0, 43.2, 9.2, facecolor=CARD_BG, edgecolor=SLATE, lw=1.9, radius=1.2)
    rounded_box(ax, 7.0, 18.0, 5.2, 5.2, facecolor="#E2E8F0", edgecolor="none", radius=0.7, zorder=4)
    draw_icon_lock(ax, 9.6, 20.6, s=1.25, color=SLATE)
    ax.text(13.6, 22.8, "Manajemen Risiko Otomatis", ha="left", va="center", fontsize=13.0, fontweight="bold", color=SLATE)
    ax.text(
        13.6, 18.8,
        "Hitung ukuran lot, Stop Loss,\nTake Profit & Trailing otomatis",
        ha="left", va="center", fontsize=10.8, color=SLATE_MUTED, linespacing=1.35,
    )

    rounded_box(ax, 5.2, 4.0, 43.2, 9.4, facecolor=EMERALD_SOFT, edgecolor=EMERALD, lw=2.3, radius=1.2)
    rounded_box(ax, 7.0, 6.1, 5.2, 5.2, facecolor="#FFFFFF", edgecolor=EMERALD, lw=1.2, radius=0.7, zorder=4)
    draw_icon_target(ax, 9.6, 8.7, s=1.25, color=EMERALD)
    ax.text(13.6, 11.1, "EKSEKUSI: BUY / SELL", ha="left", va="center", fontsize=14.0, fontweight="bold", color=EMERALD)
    ax.text(
        13.6, 6.9,
        "Kirim order resmi ke MetaTrader 5\nsesuai aturan manajemen risiko",
        ha="left", va="center", fontsize=10.8, color=SLATE, linespacing=1.35,
    )

    # Right Path: HOLD (Tahan)
    rounded_box(ax, 51.6, 4.0, 43.2, 21.2, facecolor=RED_SOFT, edgecolor=RED_VETO, lw=2.0, ls="--", radius=1.2)
    draw_icon_pause(ax, 73.2, 19.2, s=1.55, color=RED_VETO)
    ax.text(73.2, 13.8, "HOLD (TAHAN)", ha="center", va="center", fontsize=15.0, fontweight="bold", color=RED_VETO)
    ax.text(
        73.2, 8.4,
        "Tidak Membuka Posisi (Standby)\nKarena sinyal arah lemah, trap terdeteksi,\natau kondisi sesi/tren tidak aman.",
        ha="center", va="center", fontsize=11.3, color=SLATE, linespacing=1.45,
    )

    # ------------------------------------------------------------------
    # ARROWS (Aligned strictly on vertical rails x=26.8 & x=73.2; zero text collisions)
    # ------------------------------------------------------------------
    # Stage 1 -> Stage 2
    draw_arrow(ax, (26.8, 116.6), (26.8, 105.8), color=NAVY)
    draw_arrow(ax, (73.2, 116.6), (73.2, 105.8), color=TEAL)

    # Stage 2 -> Stage 3
    draw_arrow(ax, (26.8, 87.8), (26.8, 76.8), color=NAVY)
    draw_arrow(ax, (73.2, 87.8), (73.2, 76.8), color=TEAL)

    # Stage 3 -> Stage 4 Gate
    draw_arrow(ax, (26.8, 57.0), (26.8, 46.9), color=NAVY)
    draw_arrow(ax, (73.2, 57.0), (73.2, 46.9), color=TEAL)

    # Stage 4 Gate -> Left (Lolos -> Risk -> Execute)
    draw_arrow(ax, (26.8, 37.3), (26.8, 25.2), color=EMERALD, lw=2.4, label="Lolos Validasi", lx=26.8, ly=32.6)
    draw_arrow(ax, (26.8, 16.0), (26.8, 13.4), color=EMERALD, lw=2.4)

    # Stage 4 Gate -> Right (Veto / Lemah -> HOLD)
    draw_arrow(ax, (73.2, 37.3), (73.2, 25.2), color=RED_VETO, lw=2.2, ls="--", label="Veto / Lemah", lx=73.2, ly=32.6)

    plt.tight_layout(pad=0.3)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", facecolor=BG_PAGE)
    plt.close(fig)
    print(f"[DIAGRAM] Saved: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
