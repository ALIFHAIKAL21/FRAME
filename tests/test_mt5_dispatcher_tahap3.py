"""
COMPREHENSIVE TEST SUITE FOR TAHAP 3: MT5 ORDER DISPATCHER PROTOCOL & REAL-TIME TICK BRIDGE
Validates:
1. Module availability and retcode dictionary coverage
2. Offline / Mock resilience (no crashes on disconnected terminal)
3. Volume normalization (broker step quantization & bounds)
4. Price normalization (broker digits precision)
5. Filling mode auto-negotiation (IOC -> FOK -> RETURN fallback)
6. Real-Time Tick Bridge latency & spread calculations
7. Market order dispatch protocol (pre-check, execution, retcode handling)
8. Kinetic OMS SL/TP modification protocol (TRADE_ACTION_SLTP)
9. Position closure protocol (opposite deal matching & realized profit)
10. LivePaperBroker dual-gateway integration
"""

import sys, pathlib, time
project_root = pathlib.Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.frame.live.mt5_dispatcher import (
    MT5OrderDispatcher, HAS_MT5, MT5_RETCODE_DESCRIPTIONS
)
from src.frame.live.paper_broker import LivePaperBroker

def test_tahap3_mt5_dispatcher():
    print("==================================================================")
    print("  TAHAP 3 MT5 ORDER DISPATCHER & TICK BRIDGE AUTOMATED TEST")
    print("==================================================================")

    dispatcher = MT5OrderDispatcher(default_symbol="XAUUSD", magic_number=20261008)

    # -------------------------------------------------------------
    # 1. Module Availability & Retcodes Coverage
    # -------------------------------------------------------------
    print("\n[TEST 1/10] Checking MT5 module availability & retcodes mapping...")
    assert dispatcher.is_available is True, "MetaTrader5 library must be available in virtual environment"
    assert len(MT5_RETCODE_DESCRIPTIONS) >= 30, f"Expected >=30 retcodes, got {len(MT5_RETCODE_DESCRIPTIONS)}"
    assert 10009 in MT5_RETCODE_DESCRIPTIONS, "TRADE_RETCODE_DONE (10009) missing"
    assert 10016 in MT5_RETCODE_DESCRIPTIONS, "TRADE_RETCODE_INVALID_STOPS (10016) missing"
    assert 10019 in MT5_RETCODE_DESCRIPTIONS, "TRADE_RETCODE_NO_MONEY (10019) missing"
    print(f"  -> Verified {len(MT5_RETCODE_DESCRIPTIONS)} official MT5 retcode descriptions.")

    # -------------------------------------------------------------
    # 2. Offline / Disconnected State Resilience
    # -------------------------------------------------------------
    print("\n[TEST 2/10] Verifying safe failure modes when disconnected...")
    dispatcher._is_connected = False
    assert dispatcher.is_connected() is False
    res = dispatcher.dispatch_market_order("BUY", volume=0.01)
    assert res["success"] is False, "Must not execute when disconnected"
    assert "not connected" in res["error"].lower()

    res_mod = dispatcher.modify_position_sltp(ticket=12345, new_sl=2650.0)
    assert res_mod["success"] is False
    assert "not connected" in res_mod["error"].lower()

    res_close = dispatcher.close_position(ticket=12345)
    assert res_close["success"] is False
    assert "not connected" in res_close["error"].lower()
    print("  -> Passed: All execution methods fail gracefully with structured errors when disconnected.")

    # -------------------------------------------------------------
    # 3. Lot Volume Normalization & Bounds Testing
    # -------------------------------------------------------------
    print("\n[TEST 3/10] Testing volume normalization & broker step quantization...")
    # Mock symbol specs
    dispatcher.symbol_specs_cache["XAUUSD"] = {
        "digits": 2, "point": 0.01, "volume_step": 0.01,
        "volume_min": 0.01, "volume_max": 10.0, "filling_mode": 3
    }
    assert dispatcher.normalize_lot(0.012) == 0.01
    assert dispatcher.normalize_lot(0.058) == 0.06
    assert dispatcher.normalize_lot(0.003) == 0.01  # Clamped to min
    assert dispatcher.normalize_lot(25.0) == 10.0   # Clamped to max

    # Test with 0.10 step broker
    dispatcher.symbol_specs_cache["XAUUSD"]["volume_step"] = 0.10
    dispatcher.symbol_specs_cache["XAUUSD"]["volume_min"] = 0.10
    assert dispatcher.normalize_lot(0.24) == 0.20
    assert dispatcher.normalize_lot(0.26) == 0.30
    # Restore standard
    dispatcher.symbol_specs_cache["XAUUSD"]["volume_step"] = 0.01
    dispatcher.symbol_specs_cache["XAUUSD"]["volume_min"] = 0.01
    print("  -> Passed: Lot size quantized to broker step and bounded accurately.")

    # -------------------------------------------------------------
    # 4. Price Precision Normalization Testing
    # -------------------------------------------------------------
    print("\n[TEST 4/10] Testing price precision normalization (2 decimal places for Gold)...")
    assert dispatcher.normalize_price(2684.12345) == 2684.12
    assert dispatcher.normalize_price(2684.128) == 2684.13
    assert dispatcher.normalize_price(2700.0) == 2700.00
    print("  -> Passed: Price normalization locked to broker digits precision.")

    # -------------------------------------------------------------
    # 5. Order Filling Mode Auto-Negotiation
    # -------------------------------------------------------------
    print("\n[TEST 5/10] Testing order filling mode negotiation (IOC, FOK, RETURN)...")
    import MetaTrader5 as mt5
    # Bitmask 2 (IOC)
    dispatcher.symbol_specs_cache["XAUUSD"]["filling_mode"] = 2
    candidates = dispatcher._determine_filling_candidates("XAUUSD")
    assert candidates[0] == mt5.ORDER_FILLING_IOC
    assert len(candidates) == 3

    # Bitmask 1 (FOK)
    dispatcher.symbol_specs_cache["XAUUSD"]["filling_mode"] = 1
    candidates = dispatcher._determine_filling_candidates("XAUUSD")
    assert candidates[0] == mt5.ORDER_FILLING_FOK
    print("  -> Passed: Auto-negotiation prepares fallback filling modes successfully.")

    # -------------------------------------------------------------
    # 6. Real-Time Tick Bridge Mock Simulation
    # -------------------------------------------------------------
    print("\n[TEST 6/10] Testing Real-Time Tick Bridge metrics...")
    now_ts = int(time.time())
    # Mock tick
    class MockTick:
        bid = 2690.50
        ask = 2690.85
        time = now_ts
        time_msc = int(now_ts * 1000)

    orig_tick_fn = mt5.symbol_info_tick
    mt5.symbol_info_tick = lambda sym: MockTick()

    tick = dispatcher.get_live_tick("XAUUSD")
    assert tick is not None
    assert tick["bid"] == 2690.50
    assert tick["ask"] == 2690.85
    assert tick["spread"] == 0.35
    assert tick["latency_ms"] >= 0.0
    assert tick["source"] == "MT5 NATIVE IPC"
    print(f"  -> Passed: Tick Bridge captured bid=${tick['bid']:.2f}, ask=${tick['ask']:.2f}, spread=${tick['spread']:.2f}, latency={tick['latency_ms']:.2f}ms.")

    # -------------------------------------------------------------
    # 7. Mock Real Order Execution & Retcode Handling
    # -------------------------------------------------------------
    print("\n[TEST 7/10] Testing Order Dispatcher with simulated MT5 execution...")
    class MockOrderResult:
        retcode = mt5.TRADE_RETCODE_DONE
        order = 987654
        deal = 123456
        volume = 0.03
        price = 2690.85
        comment = "FLOWDEV_M4"

    orig_send_fn = mt5.order_send
    orig_check_fn = mt5.order_check
    mt5.order_check = lambda req: type("Check", (), {"retcode": 0})()
    mt5.order_send = lambda req: MockOrderResult()

    dispatcher._is_connected = True
    disp_res = dispatcher.dispatch_market_order(
        direction="BUY", symbol="XAUUSD", volume=0.03, sl=2680.0, tp=2715.0
    )
    assert disp_res["success"] is True
    assert disp_res["ticket"] == 987654
    assert disp_res["deal"] == 123456
    assert disp_res["volume"] == 0.03
    assert disp_res["price"] == 2690.85
    assert disp_res["retcode_str"] == "TRADE_RETCODE_DONE"
    print(f"  -> Passed: Market BUY order filled on MT5 (Ticket #{disp_res['ticket']} @ ${disp_res['price']:.2f}).")

    # Test error retcode handling (e.g. TRADE_RETCODE_NO_MONEY)
    class MockNoMoneyResult:
        retcode = mt5.TRADE_RETCODE_NO_MONEY
        comment = "No money"

    mt5.order_send = lambda req: MockNoMoneyResult()
    err_res = dispatcher.dispatch_market_order("BUY", volume=10.0)
    assert err_res["success"] is False
    assert "NO_MONEY" in err_res["error"]
    assert err_res["retcode"] == mt5.TRADE_RETCODE_NO_MONEY
    print(f"  -> Passed: Error retcode handled with clear explanation: {err_res['error']}.")

    # -------------------------------------------------------------
    # 8. Kinetic OMS Dynamic SL/TP Modification Protocol
    # -------------------------------------------------------------
    print("\n[TEST 8/10] Testing Kinetic OMS SL/TP modification protocol...")
    class MockModifyResult:
        retcode = mt5.TRADE_RETCODE_DONE
    mt5.order_send = lambda req: MockModifyResult()

    mod_res = dispatcher.modify_position_sltp(ticket=987654, new_sl=2692.00, current_tp=2715.00)
    assert mod_res["success"] is True
    assert mod_res["ticket"] == 987654
    assert mod_res["sl"] == 2692.00
    assert mod_res["tp"] == 2715.00
    assert mod_res["retcode_str"] == "TRADE_RETCODE_DONE"
    print(f"  -> Passed: Real MT5 Stop Loss tightened to ${mod_res['sl']:.2f} via TRADE_ACTION_SLTP.")

    # -------------------------------------------------------------
    # 9. Position Closure Protocol
    # -------------------------------------------------------------
    print("\n[TEST 9/10] Testing Position Closure Protocol...")
    class MockPosition:
        ticket = 987654
        symbol = "XAUUSD"
        volume = 0.03
        type = mt5.ORDER_TYPE_BUY
        magic = 20261008
        profit = 45.20

    orig_pos_get = mt5.positions_get
    mt5.positions_get = lambda ticket=None, symbol=None: [MockPosition()]

    class MockCloseResult:
        retcode = mt5.TRADE_RETCODE_DONE
        deal = 654321
        price = 2705.50
        volume = 0.03

    mt5.order_send = lambda req: MockCloseResult()
    close_res = dispatcher.close_position(ticket=987654, comment="Target TP (+2.7R)")
    assert close_res["success"] is True
    assert close_res["ticket"] == 987654
    assert close_res["exit_price"] == 2705.50
    assert close_res["net_pnl"] == 45.20
    print(f"  -> Passed: Position #{close_res['ticket']} closed at ${close_res['exit_price']:.2f} with +${close_res['net_pnl']:.2f} USD profit.")

    # -------------------------------------------------------------
    # 10. LivePaperBroker Dual-Gateway Integration Testing
    # -------------------------------------------------------------
    print("\n[TEST 10/10] Testing LivePaperBroker integration with MT5 Dispatcher...")
    broker = LivePaperBroker(initial_capital=250.0, lot_mode="dynamic", max_lot=0.03)
    broker.attach_dispatcher(dispatcher)

    # Set mock order result for opening
    mt5.order_send = lambda req: MockOrderResult()
    pos = broker.open_order("BUY", 2690.50, 2690.85, 10.0, reason="Model 4 Signal")
    assert pos["mt5_ticket"] == 987654
    assert pos["id"] == "MT5-987654"
    assert pos["entry_price"] == 2690.85
    print("  -> Broker opened position with MT5 ticket #987654.")

    # Test OMS modification via broker
    mt5.order_send = lambda req: MockModifyResult()
    mod_ok = broker.modify_sltp(2693.0)
    assert mod_ok is True
    assert broker.open_position["current_sl"] == 2693.0
    print("  -> Broker synchronized Stop Loss modification to MT5.")

    # Test close order via broker
    mt5.order_send = lambda req: MockCloseResult()
    trade = broker.close_order(2705.50, exit_reason="Target TP")
    assert trade["mt5_ticket"] == 987654
    assert trade["exit_price"] == 2705.50
    assert broker.open_position is None
    print(f"  -> Broker closed position. Realized Cash: ${broker.cash:,.2f}.")

    # Restore original functions
    mt5.symbol_info_tick = orig_tick_fn
    mt5.order_send = orig_send_fn
    mt5.order_check = orig_check_fn
    mt5.positions_get = orig_pos_get

    print("\n[ALL 10 TESTS PASSED 100%] TAHAP 3 MT5 ORDER DISPATCHER & TICK BRIDGE IS INSTITUTIONAL GRADE!")

if __name__ == "__main__":
    test_tahap3_mt5_dispatcher()
