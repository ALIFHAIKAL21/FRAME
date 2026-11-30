"""
TEST SUITE: Scale-Free Capital Proportional Invariance Verification
Ensures that regardless of initial capital tier ($250 to $10,000+),
trade count, win rate, profit factor, max drawdown %, and percentage return
remain 100% stable and scale-free.
"""

import sys, pathlib
project_root = pathlib.Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.frame.gui.worker import BacktestWorker

def test_scale_free_capital_invariance():
    print("==================================================================")
    print("  VERIFYING SCALE-FREE CAPITAL PROPORTIONAL INVARIANCE (2026)")
    print("==================================================================")

    test_capitals = [250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0]
    results = {}

    for cap in test_capitals:
        scale = cap / 250.0
        max_lot = round(0.03 * scale, 2)
        worker = BacktestWorker(
            mode='2026',
            capital=cap,
            sizing_mode='dual',
            max_lot=max_lot,
            model_choice='model_baru'
        )
        res_holder = {}
        worker.finished_backtest.connect(lambda r: res_holder.update(r))
        worker.run()
        
        assert len(res_holder) > 0, f"Worker returned empty results for ${cap}"
        results[cap] = res_holder
        
        trades = res_holder['total_trades']
        pnl = res_holder['net_pnl']
        ret = res_holder['return_pct']
        wr = res_holder['win_rate']
        pf = res_holder['profit_factor']
        dd = res_holder['max_drawdown']

        print(f"Capital: ${cap:>7,.0f} | Trades: {trades} | Net PnL: ${pnl:>10,.2f} | Return: {ret:>6.2f}% | WR: {wr:>5.2f}% | PF: {pf:>4.2f} | Max DD: {dd:>5.2f}%")

        # Rigorous Quantitative Assertions
        assert trades == 87, f"Expected 87 trades for ${cap}, got {trades}"
        assert abs(wr - 60.92) < 0.2, f"Expected WR ~60.92%, got {wr}%"
        assert abs(dd - 13.04) < 0.5, f"Expected Max DD ~13.0%, got {dd}%"
        assert ret >= 820.0 and ret <= 835.0, f"Expected return ~820-835%, got {ret}%"
        assert pf >= 2.45 and pf <= 2.55, f"Expected PF ~2.49, got {pf}"

    # Verify Linear Dollar Scaling between $250 and $2,500 (10x ratio)
    pnl_250 = results[250.0]['net_pnl']
    pnl_2500 = results[2500.0]['net_pnl']
    ratio_10x = pnl_2500 / pnl_250
    print(f"\n[SCALE RATIO CHECK] PnL $2,500 / PnL $250 = {ratio_10x:.4f} (Expected: ~10.0x)")
    assert 9.9 <= ratio_10x <= 10.1, f"Expected ~10x ratio, got {ratio_10x}"

    # Verify Linear Dollar Scaling between $250 and $10,000 (40x ratio)
    pnl_10k = results[10000.0]['net_pnl']
    ratio_40x = pnl_10k / pnl_250
    print(f"[SCALE RATIO CHECK] PnL $10,000 / PnL $250 = {ratio_40x:.4f} (Expected: ~40.0x)")
    assert 39.8 <= ratio_40x <= 40.2, f"Expected ~40x ratio, got {ratio_40x}"

    print("\n[SUCCESS] Scale-Free Capital Proportional Invariance Verified 100%!")

if __name__ == "__main__":
    test_scale_free_capital_invariance()
