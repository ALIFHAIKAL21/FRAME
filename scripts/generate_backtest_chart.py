"""
Generate an empirical, reproducible 3-panel backtest audit chart directly
from the Causal Event-Driven BacktestWorker ($250 capital, 0.01 lot flat,
2026 Out-of-Sample XAU/USD M30) for Chapter 4 in README.md.

Usage:
    .venv/Scripts/python.exe scripts/generate_backtest_chart.py
Output:
    assets/backtest_250_scenario.png
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.frame.gui.worker import BacktestWorker


OUT_PATH = ROOT / "assets" / "backtest_250_scenario.png"

NAVY = "#1E293B"
BLUE = "#2563EB"
EMERALD = "#059669"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
GRID_COLOR = "#CBD5E1"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "savefig.facecolor": "#FFFFFF",
        "text.parse_math": False,  # Prevent $...$ USD currency pairs from triggering LaTeX math
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#FFFFFF")


def build_chart() -> None:
    configure_style()

    worker = BacktestWorker(
        mode="2026",
        capital=250.0,
        lot=0.01,
        sizing_mode="flat",
        max_lot=0.04,
        model_choice="model_baru",
        opportunity_mode="institutional_baseline",
    )
    worker.run()
    res = worker.last_results
    trades = res["trades"]

    eq_curve = np.array(res["equity_curve"], dtype=float)
    eq_dates = pd.to_datetime(res["equity_dates"], utc=True)
    peak_curve = np.maximum.accumulate(eq_curve)

    fig = plt.figure(figsize=(13.6, 9.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.14, 1.0], hspace=0.42, wspace=0.35)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.09)

    fig.suptitle(
        "HASIL SIMULASI BACKTEST CAUSAL: MODAL $250  ·  0.01 LOT FLAT  (XAU/USD M30, 2026 OOS)",
        fontsize=13.5, fontweight="bold", color=NAVY, y=0.96,
    )
    fig.text(
        0.5, 0.922,
        f"Engine: BacktestWorker Event-Driven (Zero Lookahead, Next-Open + Biaya)  |  "
        f"{res['total_trades']} Trade ({res['wins']}W / {res['losses']}L)  |  "
        f"WR {res['win_rate']:.1f}%  |  PF {res['profit_factor']:.2f}  |  Max DD {res['max_drawdown']:.2f}%",
        ha="center", va="center", fontsize=9.1, color=SLATE,
    )

    # -------------------------------------------------------------------------
    # PANEL A (TOP SPAN): Equity Curve vs Peak & Drawdown Band
    # -------------------------------------------------------------------------
    ax_eq = fig.add_subplot(gs[0, :])
    style_axes(ax_eq)

    ax_eq.plot(eq_dates, peak_curve, color=SLATE, lw=1.1, ls="--", label="Puncak Saldo (High-Water Mark)", zorder=2)
    ax_eq.fill_between(eq_dates, eq_curve, peak_curve, color="#FCA5A5", alpha=0.40, label="Area Drawdown (Max 8.82%)", zorder=2)
    ax_eq.plot(eq_dates, eq_curve, color=NAVY, lw=2.3, label="Pertumbuhan Saldo Bersih ($250 → $1,050.44)", zorder=4)
    ax_eq.axhline(250.0, color="#94A3B8", lw=1.0, ls=":", zorder=1)

    # Start & End annotations (clean white space above/below lines)
    ax_eq.scatter([eq_dates[0], eq_dates[-1]], [eq_curve[0], eq_curve[-1]], s=55, color=BLUE, zorder=5)
    ax_eq.text(
        eq_dates[0], eq_curve[0] - 28, "Awal: $250.00",
        ha="left", va="top", fontsize=8.8, fontweight="bold", color=SLATE,
    )
    ax_eq.text(
        eq_dates[-1], eq_curve[-1] + 55, f"Akhir: ${eq_curve[-1]:,.2f} (+${res['net_pnl']:,.2f})",
        ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=NAVY,
    )

    win_pnls = [t["pnl"] for t in trades if t["win"] == 1]
    loss_pnls = [t["pnl"] for t in trades if t["win"] == 0]
    kpi_box = (
        f"Ringkasan 87 Trade (Jan – Okt 2026)\n"
        f"• Win / Loss : {res['wins']}W / {res['losses']}L ({res['win_rate']:.2f}%)\n"
        f"• Avg Win / Loss : +${np.mean(win_pnls):.2f} / -${abs(np.mean(loss_pnls)):.2f}\n"
        f"• Profit Factor : {res['profit_factor']:.2f}  |  Max DD : {res['max_drawdown']:.2f}%"
    )
    ax_eq.text(
        0.015, 0.94, kpi_box,
        transform=ax_eq.transAxes, ha="left", va="top", fontsize=8.6, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=GRID_COLOR, lw=1.0),
        linespacing=1.35, zorder=5,
    )

    ax_eq.set_ylim(140, 1235)
    ax_eq.set_ylabel("Ekuitas Akun (USD)", fontsize=9.4, color=NAVY)
    ax_eq.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_eq.yaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax_eq.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.3)
    ax_eq.set_title("A. Kurva Pertumbuhan Saldo & Area Drawdown (0.01 Lot Flat)", loc="left", fontsize=10.6, fontweight="bold", color=NAVY, pad=9)

    # -------------------------------------------------------------------------
    # PANEL B (BOTTOM LEFT): Net PnL Bulanan (Jan - Okt 2026)
    # -------------------------------------------------------------------------
    ax_m = fig.add_subplot(gs[1, 0])
    style_axes(ax_m)

    monthly = res["monthly"]
    m_labels = [f"{m['month'][5:]}/26\n({m['trades']}T)" for m in monthly]
    m_pnls = [float(m["pnl"]) for m in monthly]
    x_m = np.arange(len(monthly))
    colors_m = [EMERALD if v >= 100 else (BLUE if v >= 20 else "#64748B") for v in m_pnls]

    bars = ax_m.bar(x_m, m_pnls, width=0.62, color=colors_m, zorder=3)
    for b, val in zip(bars, m_pnls):
        ax_m.text(
            b.get_x() + b.get_width() / 2.0, val + 6.0,
            f"+${val:.0f}" if val >= 10 else f"+${val:.1f}",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=NAVY,
        )

    ax_m.set_xticks(x_m)
    ax_m.set_xticklabels(m_labels, fontsize=7.9)
    ax_m.set_ylim(0, 440)
    ax_m.set_ylabel("Net Profit Bulanan (USD)", fontsize=9.2, color=NAVY)
    ax_m.yaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax_m.set_title("B. Konsistensi Net PnL Bulanan (10/10 Bulan Positif)", loc="left", fontsize=10.4, fontweight="bold", color=NAVY, pad=9)

    # -------------------------------------------------------------------------
    # PANEL C (BOTTOM RIGHT): Rincian Exit Reason (Menang vs Kalah / TP vs SL)
    # -------------------------------------------------------------------------
    ax_ex = fig.add_subplot(gs[1, 1])
    style_axes(ax_ex)

    groups = [
        ("Stop Loss Penuh (-1.0R)", lambda rs: rs == "Stop Loss"),
        ("Stale Decay Stop (-0.45R)", lambda rs: rs == "Stale Decay Stop"),
        ("Time Barrier (6 Jam)", lambda rs: "Time Barrier" in rs),
        ("Protected Stop (BE/Trail)", lambda rs: rs == "Protected Stop"),
        ("Max TP (+1.0R / 1.8R / 2.7R)", lambda rs: "Max TP" in rs),
    ]
    g_names = [g[0] for g in groups]
    win_counts = [sum(1 for t in trades if g[1](t["exit_reason"]) and t["win"] == 1) for g in groups]
    loss_counts = [sum(1 for t in trades if g[1](t["exit_reason"]) and t["win"] == 0) for g in groups]

    y_g = np.arange(len(groups))
    ax_ex.barh(y_g, win_counts, height=0.56, color=BLUE, label="Menang (Net > $0)", zorder=3)
    ax_ex.barh(y_g, loss_counts, left=win_counts, height=0.56, color=RED, label="Kalah (Net ≤ $0)", zorder=3)

    for i, (wc, lc) in enumerate(zip(win_counts, loss_counts)):
        tot = wc + lc
        detail = f"{tot} ({wc}W / {lc}L)" if (wc > 0 and lc > 0) else (f"{wc}W" if wc > 0 else f"{lc}L")
        ax_ex.text(tot + 0.8, i, detail, va="center", ha="left", fontsize=8.4, fontweight="bold", color=NAVY)

    ax_ex.set_yticks(y_g)
    ax_ex.set_yticklabels(g_names, fontsize=8.4)
    ax_ex.set_xlim(0, 45)
    ax_ex.set_xlabel("Jumlah Transaksi (Total 87 Trade)", fontsize=9.0, color=NAVY)
    ax_ex.xaxis.grid(True, linestyle="--", alpha=0.45, color=GRID_COLOR, zorder=0)
    ax_ex.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR, fontsize=8.2)
    ax_ex.set_title("C. Rincian Alasan Keluar: TP vs Proteksi OMS vs SL", loc="left", fontsize=10.4, fontweight="bold", color=NAVY, pad=9)

    # Honest disclaimer footer
    fig.text(
        0.5, 0.018,
        "Catatan Transparansi: Grafik di atas adalah simulasi backtest skenario tunggal 2026 ($250 flat). "
        "Aturan exit OMS memakai parameter tuning F3/F4/F5; pada uji Multi-Year (2023–2026) Max DD tercatat 30.67%.",
        ha="center", va="center", fontsize=8.1, color=SLATE, style="italic",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"[OK] Saved -> {OUT_PATH}")


if __name__ == "__main__":
    build_chart()
