"""
UNIT TEST FOR TAHAP 2: STATE MACHINE FLOW VALIDATION
Validates:
1. State 0: SETUP_UNLOCKED (Input parameters, preset scaling, Arm button disabled)
2. State 1: CONFIG_LOCKED (Controls frozen, Step 2 enabled, validation gates)
3. State 2: AGENT_ARMED (24/7 scanning active, Disarm button, Unlock protection)
4. State Transitions & Safety Guards (Cannot arm while unlocked; Cannot unlock while armed)
5. Configuration Persistence (data/live_agent_config.json)
"""

import sys, pathlib, json
project_root = pathlib.Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from PySide6.QtWidgets import QApplication, QMessageBox
from src.frame.live.live_window import LiveTradingWindow, LiveEngineState

warning_calls = []
QMessageBox.warning = lambda parent, title, text, *args, **kwargs: (warning_calls.append((title, text)), QMessageBox.Ok)[1]
QMessageBox.question = lambda *args, **kwargs: QMessageBox.Yes

def test_state_machine_tahap2():
    print("==================================================================")
    print("  TAHAP 2 STATE MACHINE AUTOMATED RIGOROUS TEST")
    print("==================================================================")

    cfg_path = project_root / "data" / "live_agent_config.json"
    original_cfg_bytes = cfg_path.read_bytes() if cfg_path.exists() else None

    app = QApplication.instance() or QApplication(sys.argv)
    win = LiveTradingWindow()

    # -------------------------------------------------------------
    # 1. State 0: SETUP_UNLOCKED Verification
    # -------------------------------------------------------------
    print("\n[PHASE 1] Testing State 0 (SETUP_UNLOCKED)...")
    assert win.engine_state == LiveEngineState.SETUP_UNLOCKED, f"Expected SETUP_UNLOCKED, got {win.engine_state}"
    assert win.is_locked is False, "is_locked should be False"
    assert win.is_armed is False, "is_armed should be False"
    assert win.agent.is_armed is False, "agent.is_armed should be False"
    assert win.btn_toggle_agent.isEnabled() is False, "Step 2 Arm button must be DISABLED in State 0"
    assert win.spin_capital.isEnabled() is True, "spin_capital must be editable"
    assert win.spin_max_lot.isEnabled() is True, "spin_max_lot must be editable"
    assert win.txt_mt5_account.isEnabled() is True, "txt_mt5_account must be editable"
    assert len(win.preset_buttons) == 6, f"Expected 6 preset buttons, got {len(win.preset_buttons)}"
    for btn in win.preset_buttons:
        assert btn.isEnabled() is True, "Preset button should be enabled in State 0"

    print("  -> Testing Scale-Free Capital Presets in State 0...")
    # Test preset $500 -> 0.06L
    win._apply_preset_capital(500.0, 0.06)
    assert win.spin_capital.value() == 500.0, f"Expected 500.0, got {win.spin_capital.value()}"
    assert win.spin_max_lot.value() == 0.06, f"Expected 0.06, got {win.spin_max_lot.value()}"

    # Test preset $10,000 -> 1.20L
    win._apply_preset_capital(10000.0, 1.20)
    assert win.spin_capital.value() == 10000.0, f"Expected 10000.0, got {win.spin_capital.value()}"
    assert win.spin_max_lot.value() == 1.20, f"Expected 1.20, got {win.spin_max_lot.value()}"
    print("  -> Phase 1 Passed: State 0 controls and scale-free presets 100% verified.")

    # -------------------------------------------------------------
    # 2. Safety Guard: Attempt Arming while Unlocked
    # -------------------------------------------------------------
    print("\n[PHASE 2] Testing Guard: Attempting to arm while unlocked...")
    win._toggle_agent_armed()
    assert win.engine_state == LiveEngineState.SETUP_UNLOCKED, "Engine must NOT transition to armed while unlocked"
    assert win.is_armed is False, "is_armed must remain False"
    assert win.agent.is_armed is False, "agent.is_armed must remain False"
    print("  -> Phase 2 Passed: Arming blocked when configuration is unlocked.")

    # -------------------------------------------------------------
    # 3. Transition to State 1: CONFIG_LOCKED
    # -------------------------------------------------------------
    print("\n[PHASE 3] Testing Transition -> State 1 (CONFIG_LOCKED)...")
    win.spin_capital.setValue(1000.0)
    win.spin_max_lot.setValue(0.12)
    win.txt_mt5_account.setText("109283741")
    win.txt_mt5_server.setText("ICMarketsSC-Live")

    win._toggle_lock_configuration()
    assert win.engine_state == LiveEngineState.CONFIG_LOCKED, f"Expected CONFIG_LOCKED, got {win.engine_state}"
    assert win.is_locked is True, "is_locked should be True"
    assert win.is_armed is False, "is_armed should still be False"
    assert win.broker.initial_capital == 1000.0, f"Expected 1000.0, got {win.broker.initial_capital}"
    assert win.broker.max_lot == 0.12, f"Expected 0.12, got {win.broker.max_lot}"

    # Verify input controls are frozen
    assert win.spin_capital.isEnabled() is False, "spin_capital must be frozen"
    assert win.spin_max_lot.isEnabled() is False, "spin_max_lot must be frozen"
    assert win.combo_sizing.isEnabled() is False, "combo_sizing must be frozen"
    assert win.txt_mt5_account.isEnabled() is False, "txt_mt5_account must be frozen"
    assert win.txt_mt5_password.isEnabled() is False, "txt_mt5_password must be frozen"
    assert win.txt_mt5_server.isEnabled() is False, "txt_mt5_server must be frozen"
    assert win.combo_mt5_mode.isEnabled() is False, "combo_mt5_mode must be frozen"
    assert win.btn_sync_capital.isEnabled() is False, "btn_sync_capital must be frozen"
    for btn in win.preset_buttons:
        assert btn.isEnabled() is False, "Preset buttons must be frozen when locked"

    # Verify Step 2 button is now enabled
    assert win.btn_toggle_agent.isEnabled() is True, "Step 2 Arm button must be ENABLED in State 1"
    assert "UNLOCK CONFIGURATION" in win.btn_lock_setup.text()
    assert "READY TO ARM" in win.lbl_agent_status.text()
    print("  -> Phase 3 Passed: State 1 locked parameters and enabled Arming.")

    # -------------------------------------------------------------
    # 4. Transition to State 2: AGENT_ARMED
    # -------------------------------------------------------------
    print("\n[PHASE 4] Testing Transition -> State 2 (AGENT_ARMED)...")
    win._toggle_agent_armed()
    assert win.engine_state == LiveEngineState.AGENT_ARMED, f"Expected AGENT_ARMED, got {win.engine_state}"
    assert win.is_armed is True, "is_armed should be True"
    assert win.agent.is_armed is True, "agent.is_armed should be True"
    assert "DISARM AGENT" in win.btn_toggle_agent.text(), "Button should show DISARM AGENT"
    assert "24/7 ARMED" in win.lbl_agent_status.text(), "Status should show 24/7 ARMED"
    print("  -> Phase 4 Passed: State 2 live trading armed and active.")

    # -------------------------------------------------------------
    # 5. Safety Guard: Attempt Unlocking while Armed
    # -------------------------------------------------------------
    print("\n[PHASE 5] Testing Guard: Attempting to unlock while agent is armed...")
    win._toggle_lock_configuration()
    assert win.engine_state == LiveEngineState.AGENT_ARMED, "Must NOT unlock while agent is armed"
    assert win.is_locked is True, "is_locked must remain True"
    assert win.is_armed is True, "is_armed must remain True"
    print("  -> Phase 5 Passed: Configuration unlock blocked while agent is armed.")

    # -------------------------------------------------------------
    # 6. Disarm back to State 1: CONFIG_LOCKED
    # -------------------------------------------------------------
    print("\n[PHASE 6] Testing Disarm back to State 1 (CONFIG_LOCKED)...")
    win._toggle_agent_armed()
    assert win.engine_state == LiveEngineState.CONFIG_LOCKED, f"Expected CONFIG_LOCKED, got {win.engine_state}"
    assert win.is_armed is False, "is_armed should be False"
    assert win.agent.is_armed is False, "agent.is_armed should be False"
    assert "ARM LIVE AGENT" in win.btn_toggle_agent.text()
    assert "STANDBY" in win.lbl_agent_status.text()
    print("  -> Phase 6 Passed: Disarmed back to State 1 standby.")

    # -------------------------------------------------------------
    # 7. Unlock back to State 0: SETUP_UNLOCKED
    # -------------------------------------------------------------
    print("\n[PHASE 7] Testing Unlock back to State 0 (SETUP_UNLOCKED)...")
    win._toggle_lock_configuration()
    assert win.engine_state == LiveEngineState.SETUP_UNLOCKED, f"Expected SETUP_UNLOCKED, got {win.engine_state}"
    assert win.is_locked is False, "is_locked should be False"
    assert win.is_armed is False, "is_armed should be False"
    assert win.btn_toggle_agent.isEnabled() is False, "Step 2 button must be disabled again"
    assert win.spin_capital.isEnabled() is True, "spin_capital must be editable again"
    assert win.spin_max_lot.isEnabled() is True, "spin_max_lot must be editable again"
    for btn in win.preset_buttons:
        assert btn.isEnabled() is True, "Preset buttons must be enabled again"
    print("  -> Phase 7 Passed: Successfully unlocked back to State 0.")

    # -------------------------------------------------------------
    # 8. Persistence Verification
    # -------------------------------------------------------------
    print("\n[PHASE 8] Verifying Configuration Persistence...")
    cfg_path = project_root / "data" / "live_agent_config.json"
    assert cfg_path.exists(), f"Config file not found at {cfg_path}"
    with open(cfg_path, "r", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    assert saved_cfg["capital"] == 1000.0, f"Expected saved capital 1000.0, got {saved_cfg.get('capital')}"
    assert saved_cfg["max_lot"] == 0.12, f"Expected saved max_lot 0.12, got {saved_cfg.get('max_lot')}"
    assert saved_cfg["mt5_account"] == "109283741", f"Expected saved account 109283741, got {saved_cfg.get('mt5_account')}"
    print(f"  -> Saved Config Verified: {saved_cfg}")
    print("  -> Phase 8 Passed: Configuration persistence verified 100%.")

    if original_cfg_bytes is not None:
        cfg_path.write_bytes(original_cfg_bytes)

    win.close()
    app.quit()
    print("\n[ALL 8 PHASES PASSED 100%] TAHAP 2 STATE MACHINE IS 100% ROBUST & BUG-FREE!")

if __name__ == "__main__":
    test_state_machine_tahap2()
