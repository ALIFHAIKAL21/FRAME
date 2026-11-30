"""
Comparative Engine Audit:
Mode A: Ultra-Institutional Baseline (MOMENT-1 + Mamba)
Mode B: Medallion Dual-Stream (Baseline 87-Anchor + LightGBM SMC Blind-Spot Scalper)
"""
import sys
import pathlib
import pandas as pd

project_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.frame.gui.worker import BacktestWorker

def run_audit():
    print("=" * 80)
    print("AUDIT 1: Running Ultra-Institutional Baseline (Mode A)...")
    print("=" * 80)
    worker_base = BacktestWorker(
        mode="2026",
        capital=250.0,
        lot=0.01,
        sizing_mode="dynamic",
        max_lot=0.04,
        model_choice="model_baru",
        opportunity_mode="institutional_baseline"
    )
    worker_base.run()
    res_base = worker_base.last_results

    print(f"BASELINE METRICS:")
    print(f"  Total Trades   : {res_base['total_trades']}")
    print(f"  Net Profit     : ${res_base['net_pnl']:+,.2f} ({res_base['return_pct']:+.1f}%)")
    print(f"  Win Rate       : {res_base['win_rate']:.2f}% ({res_base['wins']}W / {res_base['losses']}L)")
    print(f"  Profit Factor  : {res_base['profit_factor']:.2f}")
    print(f"  Max Drawdown   : {res_base['max_drawdown']:.2f}%")
    print(f"  Ending Balance : ${res_base['final_equity']:,.2f}")
    print()

    print("=" * 80)
    print("AUDIT 2: Running Medallion Dual-Stream (Mode B)...")
    print("=" * 80)
    worker_dual = BacktestWorker(
        mode="2026",
        capital=250.0,
        lot=0.01,
        sizing_mode="dynamic",
        max_lot=0.04,
        model_choice="model_baru",
        opportunity_mode="medallion_dual_stream"
    )
    worker_dual.run()
    res_dual = worker_dual.last_results

    print(f"DUAL-STREAM METRICS:")
    print(f"  Total Trades   : {res_dual['total_trades']}")
    print(f"  Net Profit     : ${res_dual['net_pnl']:+,.2f} ({res_dual['return_pct']:+.1f}%)")
    print(f"  Win Rate       : {res_dual['win_rate']:.2f}% ({res_dual['wins']}W / {res_dual['losses']}L)")
    print(f"  Profit Factor  : {res_dual['profit_factor']:.2f}")
    print(f"  Max Drawdown   : {res_dual['max_drawdown']:.2f}%")
    print(f"  Ending Balance : ${res_dual['final_equity']:,.2f}")
    print()

    # Compare monthly breakdowns
    print("=" * 80)
    print("SIDE-BY-SIDE MONTHLY BREAKDOWN COMPARISON:")
    print("=" * 80)
    print(f"{'Month':<10} | {'Base Trades':<11} | {'Base PnL ($)':<12} | {'Dual Trades':<11} | {'Dual PnL ($)':<12} | {'Scalp Gain ($)':<14} | {'Status'}")
    print("-" * 80)
    
    m_base_map = {m['month']: m for m in res_base['monthly']}
    m_dual_map = {m['month']: m for m in res_dual['monthly']}
    all_months = sorted(list(set(list(m_base_map.keys()) + list(m_dual_map.keys()))))

    total_scalp_gain = 0.0
    all_green = True
    for m in all_months:
        b_pnl = m_base_map[m]['pnl'] if m in m_base_map else 0.0
        b_tr = m_base_map[m]['trades'] if m in m_base_map else 0
        d_pnl = m_dual_map[m]['pnl'] if m in m_dual_map else 0.0
        d_tr = m_dual_map[m]['trades'] if m in m_dual_map else 0
        diff = d_pnl - b_pnl
        total_scalp_gain += diff
        status = "HIJAU (+)" if d_pnl > 0 else "MERAH (-)"
        if d_pnl <= 0:
            all_green = False
        print(f"{m:<10} | {b_tr:<11} | ${b_pnl:<11.2f} | {d_tr:<11} | ${d_pnl:<11.2f} | ${diff:<13.2f} | {status}")

    print("-" * 80)
    print(f"Total Scalper Net Contribution: ${total_scalp_gain:+,.2f}")
    print(f"10/10 Months Green: {all_green}")
    print()

    # Integrity verification
    base_in_dual = [t for t in res_dual['trades'] if t.get('source') == 'MOMENT1_BASELINE']
    scalps_in_dual = [t for t in res_dual['trades'] if t.get('source') == 'LIGHTGBM_SMC_SCALP']
    print("INTEGRITY VERIFICATION:")
    print(f"  Original Baseline Trades : {len(res_base['trades'])}")
    print(f"  Baseline Trades in Dual  : {len(base_in_dual)} (100% MATCH: {len(res_base['trades']) == len(base_in_dual)})")
    print(f"  LightGBM Scalper Trades  : {len(scalps_in_dual)}")
    print(f"  Sum of Individual Trades : {len(base_in_dual) + len(scalps_in_dual)} == Total {len(res_dual['trades'])}")
    
    # Check each baseline trade
    mismatches = 0
    for i, (tb, td) in enumerate(zip(res_base['trades'], base_in_dual)):
        if tb['time'] != td['time'] or tb['entry'] != td['entry'] or tb['pnl'] != td['pnl']:
            mismatches += 1
    print(f"  Trade-by-Trade Baseline PnL Mismatches: {mismatches} (0 = 100% PERFECT PRESERVATION)")

if __name__ == "__main__":
    run_audit()
