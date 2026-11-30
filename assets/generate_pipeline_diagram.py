"""
Generate Main Opening ML Pipeline Flowchart (Input -> Process -> Output) for FRAME README.
Deterministic Matplotlib vector-rendered PNG with clean geometric icons and zero AI slop.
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
SLATE = "#334155"
SLATE_MUTED = "#64748B"
RED_VETO = "#B91C1C"
RED_SOFT = "#FEF2F2"


def rounded_box(ax, x, y, w, h, facecolor=CARD_BG, edgecolor=BORDER_PAGE, lw=1.6, radius=1.1, ls="-", zorder=2):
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


def draw_icon_candlestick(ax, cx, cy, s=1.0, color=NAVY):
    """Generic candlestick chart icon."""
    bars = [
        (-0.95 * s, -0.35 * s, 0.85 * s, True),
        (0.0, -0.65 * s, 0.55 * s, False),
        (0.95 * s, -0.10 * s, 1.05 * s, True),
    ]
    for dx, lo, hi, filled in bars:
        ax.plot([cx + dx, cx + dx], [cy + lo - 0.35 * s, cy + hi + 0.35 * s], color=color, lw=1.6, zorder=5)
        rect = patches.Rectangle(
            (cx + dx - 0.28 * s, cy + lo),
            0.56 * s,
            hi - lo,
            facecolor=color if filled else "#FFFFFF",
            edgecolor=color,
            linewidth=1.5,
            zorder=6,
        )
        ax.add_patch(rect)


def draw_icon_grid(ax, cx, cy, s=1.0, color=NAVY):
    """Generic 2x2 structure / feature grid icon."""
    gap = 0.24 * s
    cell = 0.64 * s
    for ix in (-1, 1):
        for iy in (-1, 1):
            x0 = cx + (gap / 2 if ix > 0 else -gap / 2 - cell)
            y0 = cy + (gap / 2 if iy > 0 else -gap / 2 - cell)
            ax.add_patch(
                patches.FancyBboxPatch(
                    (x0, y0), cell, cell,
                    boxstyle="round,pad=0,rounding_size=0.14",
                    facecolor=NAVY_SOFT if (ix + iy) % 2 == 0 else color,
                    edgecolor=color, lw=1.3, zorder=6,
                )
            )


def draw_icon_sliders(ax, cx, cy, s=1.0, color=TEAL):
    """Generic signal sliders / pulse metrics icon."""
    offsets = [(0.65 * s, -0.35 * s), (0.0, 0.45 * s), (-0.65 * s, -0.1 * s)]
    for dy, kx in offsets:
        ax.plot([cx - 0.95 * s, cx + 0.95 * s], [cy + dy, cy + dy], color=color, lw=1.7, solid_capstyle="round", zorder=5)
        ax.add_patch(patches.Circle((cx + kx, cy + dy), 0.24 * s, facecolor="#FFFFFF", edgecolor=color, lw=1.7, zorder=6))


def draw_icon_network(ax, cx, cy, s=1.0, color=NAVY):
    """Generic 3-layer neural / transformer nodes icon."""
    layers = [
        [(cx - 0.85 * s, cy + 0.55 * s), (cx - 0.85 * s, cy - 0.55 * s)],
        [(cx, cy + 0.85 * s), (cx, cy), (cx, cy - 0.85 * s)],
        [(cx + 0.85 * s, cy + 0.45 * s), (cx + 0.85 * s, cy - 0.45 * s)],
    ]
    for i in range(len(layers) - 1):
        for p1 in layers[i]:
            for p2 in layers[i + 1]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#94A3B8", lw=1.0, zorder=5)
    for layer in layers:
        for px, py in layer:
            ax.add_patch(patches.Circle((px, py), 0.21 * s, facecolor=color, edgecolor="#FFFFFF", lw=1.1, zorder=6))


def draw_icon_wave(ax, cx, cy, s=1.0, color=TEAL):
    """Generic state-space waveform / trap radar icon."""
    ts = np.linspace(-1.05 * s, 1.05 * s, 60)
    ys = np.sin(ts * 3.8 / s) * np.exp(-0.55 * (ts / s) ** 2) * 0.85 * s
    ax.plot(cx + ts, cy + ys, color=color, lw=2.0, zorder=6)
    ax.plot([cx - 1.05 * s, cx + 1.05 * s], [cy, cy], color="#CBD5E1", lw=0.9, ls="--", zorder=5)


def draw_icon_shield(ax, cx, cy, s=1.0, color=AMBER):
    """Generic validation shield icon."""
    verts = [
        (cx, cy + 1.05 * s),
        (cx + 0.9 * s, cy + 0.65 * s),
        (cx + 0.78 * s, cy - 0.25 * s),
        (cx, cy - 1.05 * s),
        (cx - 0.78 * s, cy - 0.25 * s),
        (cx - 0.9 * s, cy + 0.65 * s),
    ]
    poly = patches.Polygon(verts, closed=True, facecolor=AMBER_SOFT, edgecolor=color, lw=1.8, zorder=5)
    ax.add_patch(poly)
    ax.plot([cx - 0.35 * s, cx - 0.05 * s, cx + 0.45 * s], [cy - 0.05 * s, cy - 0.35 * s, cy + 0.35 * s], color=color, lw=2.0, zorder=6)


def draw_icon_lock(ax, cx, cy, s=1.0, color=SLATE):
    """Generic risk control lock icon."""
    body = patches.FancyBboxPatch(
        (cx - 0.68 * s, cy - 0.85 * s), 1.36 * s, 1.05 * s,
        boxstyle="round,pad=0,rounding_size=0.18",
        facecolor="#E2E8F0", edgecolor=color, lw=1.6, zorder=5,
    )
    ax.add_patch(body)
    arc = patches.Arc((cx, cy + 0.2 * s), 0.85 * s, 1.15 * s, theta1=0, theta2=180, edgecolor=color, lw=1.8, zorder=5)
    ax.add_patch(arc)
    ax.add_patch(patches.Circle((cx, cy - 0.32 * s), 0.17 * s, facecolor=color, zorder=6))


def draw_icon_target(ax, cx, cy, s=1.0, color=EMERALD):
    """Generic execution target icon."""
    ax.add_patch(patches.Circle((cx, cy), 0.92 * s, facecolor=EMERALD_SOFT, edgecolor=color, lw=1.6, zorder=5))
    ax.add_patch(patches.Circle((cx, cy), 0.48 * s, facecolor="#FFFFFF", edgecolor=color, lw=1.4, zorder=6))
    ax.add_patch(patches.Circle((cx, cy), 0.18 * s, facecolor=color, zorder=7))


def draw_icon_pause(ax, cx, cy, s=1.0, color=RED_VETO):
    """Generic hold/pause circle icon."""
    ax.add_patch(patches.Circle((cx, cy), 0.90 * s, facecolor=RED_SOFT, edgecolor=color, lw=1.6, zorder=5))
    for dx in (-0.25 * s, 0.25 * s):
        ax.plot([cx + dx, cx + dx], [cy - 0.38 * s, cy + 0.38 * s], color=color, lw=2.2, solid_capstyle="round", zorder=6)


def draw_arrow(ax, p1, p2, color=SLATE, lw=1.8, ls="-", rad=0.0, label=None, lx=None, ly=None, label_color=None):
    arrow = patches.FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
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
            fontsize=8.0, fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=color, linewidth=0.9),
            zorder=8,
        )


def main():
    fig, ax = plt.subplots(figsize=(18, 7.2), dpi=180)
    fig.patch.set_facecolor(BG_PAGE)
    ax.set_facecolor(BG_PAGE)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 54)
    ax.axis("off")

    # Outer Frame
    rounded_box(ax, 0.8, 0.8, 106.4, 52.4, facecolor=BG_PAGE, edgecolor=BORDER_PAGE, lw=1.8, radius=1.5, zorder=0)

    # Header
    ax.text(2.8, 50.0, "FRAME — ARSITEKTUR UTAMA PIPELINE MACHINE LEARNING", fontsize=15.0, fontweight="bold", color=NAVY, va="center")
    ax.text(2.8, 47.4, "Alur Terpadu: Data Pasar  →  Fitur Spesifik per Model  →  Pemrosesan Dual-Model  →  Validasi & Risiko  →  Keputusan Akhir", fontsize=10.0, color=SLATE_MUTED, va="center")
    ax.plot([2.8, 105.2], [45.6, 45.6], color="#CBD5E1", lw=1.0)

    # 5 Zone Containers
    zones = [
        (2.2, 14.2, "1. INPUT DATA", NAVY),
        (18.6, 20.4, "2. FITUR PER MODEL", SLATE),
        (41.2, 19.6, "3. PROSES DUAL-MODEL", NAVY),
        (63.0, 26.8, "4. VALIDASI & RISIKO", AMBER),
        (92.0, 13.8, "5. OUTPUT FINAL", EMERALD),
    ]
    for zx, zw, ztitle, zcol in zones:
        rounded_box(ax, zx, 2.2, zw, 41.8, facecolor=ZONE_BG, edgecolor="#E2E8F0", lw=1.0, radius=1.1, zorder=1)
        ax.text(zx + zw / 2, 42.2, ztitle, ha="center", va="center", fontsize=8.8, fontweight="bold", color=zcol, zorder=3)

    # ------------------------------------------------------------------
    # ZONE 1: INPUT DATA (x=3.1 .. 15.5)
    # ------------------------------------------------------------------
    rounded_box(ax, 3.1, 13.8, 12.4, 17.5, facecolor=CARD_BG, edgecolor=NAVY, lw=1.8, radius=1.0)
    draw_icon_candlestick(ax, 9.3, 27.6, s=1.3, color=NAVY)
    ax.text(9.3, 23.6, "Data Pasar\nXAU/USD (M30)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
    ax.text(9.3, 18.0, "• 64 candle harga\n   & volume terbaru\n• Kalender berita\n   ekonomi makro", ha="center", va="center", fontsize=8.2, color=SLATE, linespacing=1.35)

    # ------------------------------------------------------------------
    # ZONE 2: FITUR SPESIFIK PER MODEL (x=19.5 .. 38.1)
    # ------------------------------------------------------------------
    # Top: Input Model 1
    rounded_box(ax, 19.5, 23.6, 18.6, 16.4, facecolor=CARD_BG, edgecolor=NAVY, lw=1.6, radius=1.0)
    rounded_box(ax, 20.6, 35.8, 3.1, 3.0, facecolor=NAVY_SOFT, edgecolor="none", radius=0.6, zorder=4)
    draw_icon_grid(ax, 22.15, 37.3, s=0.88, color=NAVY)
    ax.text(24.5, 37.9, "Input Model 1", ha="left", va="center", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(24.5, 36.1, "Struktur Harga & Tren Makro", ha="left", va="center", fontsize=8.0, color=SLATE_MUTED)
    ax.text(
        20.7, 29.3,
        "• Harga & Volume Ternormalisasi\n"
        "• Order Block & Liquidity Sweep\n"
        "• Tren Makro (H4) & Zona Valuasi\n"
        "   (Premium / Discount)",
        ha="left", va="center", fontsize=8.2, color=SLATE, linespacing=1.42,
    )

    # Bottom: Input Model 2
    rounded_box(ax, 19.5, 4.2, 18.6, 16.4, facecolor=CARD_BG, edgecolor=TEAL, lw=1.6, radius=1.0)
    rounded_box(ax, 20.6, 16.4, 3.1, 3.0, facecolor=TEAL_SOFT, edgecolor="none", radius=0.6, zorder=4)
    draw_icon_sliders(ax, 22.15, 17.9, s=0.88, color=TEAL)
    ax.text(24.5, 18.5, "Input Model 2", ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEAL)
    ax.text(24.5, 16.7, "Dinamika Momentum & Kelelahan", ha="left", va="center", fontsize=8.0, color=SLATE_MUTED)
    ax.text(
        20.7, 9.9,
        "• Pergerakan Harga Bar-by-Bar\n"
        "• Momentum SMI & Sinyal Reversal\n"
        "• Kelelahan Tren & Lonjakan\n"
        "   Volatilitas Jangka Pendek",
        ha="left", va="center", fontsize=8.2, color=SLATE, linespacing=1.42,
    )

    # ------------------------------------------------------------------
    # ZONE 3: PROSES DUAL-MODEL (x=42.1 .. 59.9)
    # ------------------------------------------------------------------
    # Top: Model 1 MOMENT
    rounded_box(ax, 42.1, 23.6, 17.8, 16.4, facecolor=CARD_BG, edgecolor=NAVY, lw=2.0, radius=1.0)
    rounded_box(ax, 43.2, 35.8, 3.1, 3.0, facecolor=NAVY_SOFT, edgecolor="none", radius=0.6, zorder=4)
    draw_icon_network(ax, 44.75, 37.3, s=0.92, color=NAVY)
    ax.text(47.1, 37.9, "Model 1: MOMENT", ha="left", va="center", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(47.1, 36.1, "Transformer Penentu Arah", ha="left", va="center", fontsize=8.0, color=SLATE_MUTED)
    ax.text(
        51.0, 31.1,
        "Membaca konteks 64 bar untuk\nmenilai probabilitas arah tren &\npotensi target (1R / 2R).",
        ha="center", va="center", fontsize=8.1, color=SLATE, linespacing=1.38,
    )
    rounded_box(ax, 43.4, 24.9, 15.2, 2.8, facecolor=NAVY_SOFT, edgecolor=NAVY, lw=1.0, radius=0.6, zorder=4)
    ax.text(51.0, 26.3, "Output: Probabilitas BUY / SELL / HOLD", ha="center", va="center", fontsize=7.8, fontweight="bold", color=NAVY, zorder=6)

    # Bottom: Model 2 Mamba
    rounded_box(ax, 42.1, 4.2, 17.8, 16.4, facecolor=CARD_BG, edgecolor=TEAL, lw=2.0, radius=1.0)
    rounded_box(ax, 43.2, 16.4, 3.1, 3.0, facecolor=TEAL_SOFT, edgecolor="none", radius=0.6, zorder=4)
    draw_icon_wave(ax, 44.75, 17.9, s=0.92, color=TEAL)
    ax.text(47.1, 18.5, "Model 2: Mamba", ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEAL)
    ax.text(47.1, 16.7, "Detektor Jebakan Harga", ha="left", va="center", fontsize=8.0, color=SLATE_MUTED)
    ax.text(
        51.0, 11.7,
        "Melacak dinamika momentum\nmaju-mundur untuk mendeteksi\njebakan balik arah (1-2 bar).",
        ha="center", va="center", fontsize=8.1, color=SLATE, linespacing=1.38,
    )
    rounded_box(ax, 43.4, 5.5, 15.2, 2.8, facecolor=TEAL_SOFT, edgecolor=TEAL, lw=1.0, radius=0.6, zorder=4)
    ax.text(51.0, 6.9, "Output: Skor Risiko Bull / Bear Trap", ha="center", va="center", fontsize=7.8, fontweight="bold", color=TEAL, zorder=6)

    # ------------------------------------------------------------------
    # ZONE 4: VALIDASI & RISIKO (x=63.6 .. 89.2)
    # ------------------------------------------------------------------
    # Left-center: Gerbang Validasi
    rounded_box(ax, 63.6, 13.8, 11.4, 17.5, facecolor=CARD_BG, edgecolor=AMBER, lw=1.9, radius=1.0)
    draw_icon_shield(ax, 69.3, 28.0, s=1.05, color=AMBER)
    ax.text(69.3, 24.1, "Gerbang Validasi\n& Anti-Trap", ha="center", va="center", fontsize=9.2, fontweight="bold", color=AMBER)
    ax.text(
        69.3, 18.2,
        "• Cek batas keyakinan\n• Veto jika trap tinggi\n• Filter berita & sesi",
        ha="center", va="center", fontsize=7.8, color=SLATE, linespacing=1.42,
    )

    # Top-right of Zone 4: Manajemen Risiko
    rounded_box(ax, 79.2, 24.4, 10.0, 15.2, facecolor=CARD_BG, edgecolor=SLATE, lw=1.7, radius=1.0)
    draw_icon_lock(ax, 84.2, 36.2, s=1.0, color=SLATE)
    ax.text(84.2, 32.4, "Manajemen\nRisiko", ha="center", va="center", fontsize=9.3, fontweight="bold", color=SLATE)
    ax.text(
        84.2, 27.6,
        "Ukuran Lot,\nStop Loss, TP &\nTrailing Otomatis",
        ha="center", va="center", fontsize=7.8, color=SLATE_MUTED, linespacing=1.35,
    )

    # ------------------------------------------------------------------
    # ZONE 5: OUTPUT FINAL (x=92.9 .. 104.9)
    # ------------------------------------------------------------------
    # Top: EKSEKUSI MT5
    rounded_box(ax, 92.9, 24.4, 12.0, 15.2, facecolor=EMERALD_SOFT, edgecolor=EMERALD, lw=2.0, radius=1.0)
    draw_icon_target(ax, 98.9, 36.2, s=1.05, color=EMERALD)
    ax.text(98.9, 32.2, "BUY / SELL", ha="center", va="center", fontsize=11.0, fontweight="bold", color=EMERALD)
    ax.text(98.9, 27.7, "Eksekusi Order\nke MetaTrader 5\n(Sesuai Aturan Risiko)", ha="center", va="center", fontsize=8.0, color=SLATE, linespacing=1.35)

    # Bottom: HOLD
    rounded_box(ax, 92.9, 5.2, 12.0, 14.2, facecolor=RED_SOFT, edgecolor=RED_VETO, lw=1.7, ls="--", radius=1.0)
    draw_icon_pause(ax, 98.9, 16.0, s=1.0, color=RED_VETO)
    ax.text(98.9, 12.2, "HOLD (TAHAN)", ha="center", va="center", fontsize=10.2, fontweight="bold", color=RED_VETO)
    ax.text(98.9, 8.2, "Tidak Masuk Posisi\n(Sinyal Lemah / Trap)", ha="center", va="center", fontsize=7.9, color=SLATE, linespacing=1.35)

    # ------------------------------------------------------------------
    # ARROWS (Zero crossings, clean left-to-right flow)
    # ------------------------------------------------------------------
    # Zone 1 -> Zone 2
    draw_arrow(ax, (15.5, 24.6), (19.5, 31.8), color=NAVY, rad=-0.12)
    draw_arrow(ax, (15.5, 20.4), (19.5, 12.4), color=TEAL, rad=0.12)

    # Zone 2 -> Zone 3
    draw_arrow(ax, (38.1, 31.8), (42.1, 31.8), color=NAVY)
    draw_arrow(ax, (38.1, 12.4), (42.1, 12.4), color=TEAL)

    # Zone 3 -> Zone 4 Gate
    draw_arrow(ax, (59.9, 31.8), (63.6, 25.4), color=NAVY, rad=-0.10)
    draw_arrow(ax, (59.9, 12.4), (63.6, 19.4), color=TEAL, rad=0.10)

    # Gate -> Risk Management (Lolos) -> Execute
    draw_arrow(ax, (75.0, 27.6), (79.2, 31.8), color=EMERALD, lw=2.1, rad=-0.08, label="Lolos", lx=77.1, ly=30.0)
    draw_arrow(ax, (89.2, 31.8), (92.9, 31.8), color=EMERALD, lw=2.2)

    # Gate -> HOLD (Ditolak / Trap) passing cleanly below Risk box
    draw_arrow(ax, (75.0, 17.5), (92.9, 12.3), color=RED_VETO, lw=1.8, ls="--", rad=0.12, label="Veto / Lemah", lx=84.0, ly=13.7)

    plt.tight_layout(pad=0.3)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight", facecolor=BG_PAGE)
    plt.close(fig)
    print(f"[DIAGRAM] Saved: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
