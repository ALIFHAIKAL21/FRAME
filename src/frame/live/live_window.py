"""
FLOWDEV FRAME - Dedicated Standalone Live Real-Time Quantitative Workstation
Engineered specifically for 24/7 Real-Time Live Trading connected to MetaTrader 5 (MT5).
100% Identical Visual UI & UX to Causal Backtest Station // Strictly 100% XAU/USD M30 (Gold Only).
"""

import sys, pathlib, json, ctypes, time, threading
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

try:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
        QLabel, QPushButton, QComboBox, QSplitter, QFrame, QDoubleSpinBox, 
        QMessageBox, QSystemTrayIcon, QMenu, QDialog, QLineEdit, QTabWidget,
        QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar, QPlainTextEdit,
        QScrollArea
    )
    from PySide6.QtCore import Qt, QTimer, QLocale, Signal, QObject
    from PySide6.QtGui import QFont, QColor, QAction, QIcon, QPixmap
except ImportError:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
        QLabel, QPushButton, QComboBox, QSplitter, QFrame, QDoubleSpinBox, 
        QMessageBox, QSystemTrayIcon, QMenu, QDialog, QLineEdit, QTabWidget,
        QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar, QPlainTextEdit,
        QScrollArea
    )
    from PyQt6.QtCore import Qt, QTimer, QLocale, pyqtSignal as Signal, QObject
    from PyQt6.QtGui import QFont, QColor, QAction, QIcon, QPixmap

# Ensure workspace root is in sys.path
project_root = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.frame.gui.styles import QSS_STYLE
from src.frame.gui.widgets.metrics_panel import MetricsPanel
from src.frame.gui.widgets.chart_canvas import ChartCanvas
from .paper_broker import LivePaperBroker
from .feed import LiveMarketFeed
from .agent import LiveAgent
from .widgets.live_chart import LiveRealtimeChartWidget
from .widgets.position_hud import LivePositionHUD
from .db_audit import TradeAuditDB
from .mt5_dispatcher import MT5OrderDispatcher
from .telegram_bot import LiveTelegramNotifier
from enum import Enum

class LiveEngineState(str, Enum):
    SETUP_UNLOCKED = "SETUP_UNLOCKED"  # State 0: Operator input & configuration
    CONFIG_LOCKED = "CONFIG_LOCKED"    # State 1: Configuration locked, ready to arm
    AGENT_ARMED = "AGENT_ARMED"        # State 2: 24/7 Live trading active

DEFAULT_CLOUD_SERVER_URL = "http://103.82.92.177:8000"

# -------------------------------------------------------------
# Cloud VPS 24/7 Client Synchronizer & Remote Cockpit Gateway
# -------------------------------------------------------------
class CloudServerClient:
    def __init__(self, base_url: str = DEFAULT_CLOUD_SERVER_URL):
        self.base_url = base_url.rstrip("/") if base_url else DEFAULT_CLOUD_SERVER_URL
        self._session = None
        self._session_lock = threading.Lock()

    def _get_session(self):
        if self._session is None:
            import httpx
            limits = httpx.Limits(max_keepalive_connections=5, max_connections=10, keepalive_expiry=30.0)
            self._session = httpx.Client(
                follow_redirects=True,
                timeout=httpx.Timeout(2.5, connect=1.5),
                limits=limits,
                headers={"User-Agent": "FlowdevDesktopCockpit/2.0"}
            )
        return self._session

    def fetch_state(self) -> Optional[dict]:
        if not self.base_url:
            return None
        url = f"{self.base_url}/api/state"
        try:
            with self._session_lock:
                client = self._get_session()
                resp = client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        return data
        except Exception:
            with self._session_lock:
                try:
                    if self._session:
                        self._session.close()
                except Exception:
                    pass
                self._session = None
        return None

    def send_config(self, cfg_data: dict) -> Tuple[bool, str]:
        if not self.base_url:
            return False, "No server URL"
        url = f"{self.base_url}/api/config"
        try:
            import httpx
            with httpx.Client(timeout=4.0) as client:
                resp = client.post(url, json=cfg_data)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("success", True), data.get("message", "Config saved to Cloud VPS")
        except Exception as e:
            return False, str(e)
        return False, "Failed to reach Cloud VPS"

    def switch_mt5(self, account: Optional[int], password: str, server: str, symbol: str = "XAUUSD") -> Tuple[bool, str]:
        if not self.base_url:
            return False, "No server URL"
        url = f"{self.base_url}/api/mt5/switch"
        try:
            import httpx
            with httpx.Client(timeout=10.0) as client:
                payload = {
                    "account": account,
                    "password": password,
                    "server": server,
                    "symbol": symbol
                }
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("success", False), data.get("message", "Switched")
        except Exception as e:
            return False, str(e)
        return False, "Failed to reach Cloud VPS"

    def arm_agent(self, armed: bool) -> Tuple[bool, str]:
        if not self.base_url:
            return False, "No server URL"
        url = f"{self.base_url}/api/agent/arm"
        try:
            import httpx
            with httpx.Client(timeout=4.0) as client:
                resp = client.post(url, json={"armed": armed})
                if resp.status_code == 200:
                    return True, "Agent state updated on Cloud VPS"
        except Exception as e:
            return False, str(e)
        return False, "Failed to reach Cloud VPS"

    def force_close_position(self) -> Tuple[bool, str]:
        if not self.base_url:
            return False, "No server URL"
        url = f"{self.base_url}/api/position/close"
        try:
            import httpx
            with httpx.Client(timeout=5.0) as client:
                resp = client.post(url, json={})
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("success", True), data.get("message", "Closed on VPS")
        except Exception as e:
            return False, str(e)
        return False, "Failed to reach Cloud VPS"



class CloudSyncWorker(QObject):
    state_ready = Signal(dict)
    sync_failed = Signal(str)

    def __init__(self, client: CloudServerClient, parent=None):
        super().__init__(parent)
        self.client = client
        self._is_syncing = False

    def request_sync(self):
        if self._is_syncing:
            return
        self._is_syncing = True
        threading.Thread(target=self._run_fetch, daemon=True).start()

    def _run_fetch(self):
        try:
            data = self.client.fetch_state()
            if data:
                self.state_ready.emit(data)
            else:
                self.sync_failed.emit("Cloud response empty")
        except Exception as e:
            self.sync_failed.emit(str(e))
        finally:
            self._is_syncing = False


class LiveTradingWindow(QMainWindow):
    """
    Dedicated Standalone Live Real-Time Quantitative Workstation 'FRAME'
    100% Mirror UI & Layout of Causal Backtest Station // Strictly 100% XAU/USD M30.
    """
    _state_loaded = Signal(dict)
    _trades_loaded = Signal(list)

    @property
    def broker_a(self) -> LivePaperBroker:
        return self.broker

    @property
    def broker_b(self) -> LivePaperBroker:
        return self.broker

    @property
    def agent_a(self) -> LiveAgent:
        return self.agent

    @property
    def agent_b(self) -> LiveAgent:
        return self.agent

    @property
    def engine_state(self) -> LiveEngineState:
        if self.is_armed:
            return LiveEngineState.AGENT_ARMED
        elif self.is_locked:
            return LiveEngineState.CONFIG_LOCKED
        return LiveEngineState.SETUP_UNLOCKED

    def __init__(self, operator_user: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.operator_user = operator_user or {
            "username": "alifhaikal",
            "role": "MASTER_TRADER",
            "display_name": "Alif Haikal (Master Operator)"
        }
        self.setWindowTitle("FLOWDEV FRAME // LIVE REALTIME TRADER [100% XAU/USD M30]")
        self.resize(1360, 880)
        self.setStyleSheet(QSS_STYLE)

        # Core Engines & Database
        self.db = None
        self.is_locked = False
        self.is_armed = False
        self.preset_buttons: List[QPushButton] = []

        # Core Quantitative Trading Engine: Model 4 Locked Production
        self.mt5_dispatcher = MT5OrderDispatcher(default_symbol="XAUUSD")
        self.broker = LivePaperBroker(initial_capital=250.0, lot_mode="dynamic", max_lot=0.03, session_id="MOMENT_LOCKED_PROD")
        self.broker.attach_dispatcher(self.mt5_dispatcher)
        self.agent = LiveAgent(broker=self.broker, session_id="MOMENT_LOCKED_PROD", session_name="MOMENT-1-large Model 4 (Locked Production)")
        self.active_session: str = "MOMENT_LOCKED"

        # Strictly 100% XAUUSD Gold Feed
        self.feed = LiveMarketFeed(symbol="XAUUSD", poll_interval_ms=250)

        # State
        self.last_tick: dict = {}
        self.recent_candles: list = []
        self.m30_candles: list = []
        self.current_symbol: str = "XAUUSD"
        self.current_pair_display: str = "XAU/USD"
        self._last_tick_ui_time: float = 0.0

        # Real-Time Telegram Alert Notifier & 2-Way Interactive Remote Control
        self.telegram = LiveTelegramNotifier()
        self._startup_time: float = time.time()
        self._last_tele_alert_t: float = 0.0
        self._last_alert_dir: str = ""
        self.telegram.start_polling(
            state_provider=self._get_telegram_state,
            action_handler=self._handle_telegram_action
        )

        # Cloud Server Client
        self.is_cloud_online: bool = False
        self._cloud_fail_count: int = 0
        self.cloud_client = CloudServerClient(DEFAULT_CLOUD_SERVER_URL)
        self.cloud_worker = CloudSyncWorker(self.cloud_client, parent=self)
        self.cloud_worker.state_ready.connect(self._on_cloud_state_ready)
        self.cloud_worker.sync_failed.connect(self._on_cloud_sync_failed)

        self.cloud_sync_timer = QTimer(self)
        self.cloud_sync_timer.setInterval(1000)
        self.cloud_sync_timer.timeout.connect(self.cloud_worker.request_sync)
        self.cloud_sync_timer.start()

        # Institutional MT5 Position Reconciliation Engine (every 2.5s)
        self.reconcile_timer = QTimer(self)
        self.reconcile_timer.setInterval(2500)
        self.reconcile_timer.timeout.connect(self._reconcile_active_positions_from_mt5)
        self.reconcile_timer.start()

        # Build 100% Mirrored UI
        self._init_ui()
        self._wire_signals()
        self._apply_role_permissions()

        # Database and State Init
        self._state_loaded.connect(self._apply_persisted_state)
        self._trades_loaded.connect(self._apply_persisted_trades)

        def _bg_init_db():
            try:
                db = TradeAuditDB()
                self.db = db
                state_data = self._fetch_persisted_state_data()
                if state_data:
                    self._state_loaded.emit(state_data)
                trades_data = self._fetch_persisted_trades_data(db=db)
                if trades_data:
                    self._trades_loaded.emit(trades_data)
                self.cloud_worker.request_sync()
            except Exception as e:
                print(f"[PERF] Background DB init error: {e}")

        threading.Thread(target=_bg_init_db, daemon=True).start()
        self.feed.start()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # -------------------------------------------------------------
        # 1. Header Bar (Controlled by Master Cockpit)
        # -------------------------------------------------------------
        self.header_frame = QFrame()
        self.header_frame.setObjectName("header_frame")
        self.header_frame.setFixedHeight(34)
        self.header_frame.setStyleSheet("#header_frame { background-color: #000000; border: 1px solid #1c1c1f; border-radius: 2px; }")
        h_layout = QHBoxLayout(self.header_frame)
        h_layout.setContentsMargins(8, 2, 8, 2)
        h_layout.setSpacing(6)

        lbl_brand = QLabel("FLOWDEV FRAME // LIVE TRADER")
        lbl_brand.setStyleSheet("font-size: 11px; font-weight: 800; color: #ffffff; letter-spacing: 1.2px;")

        self.lbl_feed_status = QLabel("[FEED: MT5 NATIVE]")
        self.lbl_feed_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #22c55e; font-weight: 700; background-color: #000000; padding: 2px 6px; border: 1px solid #14532d; border-radius: 2px;")

        self.lbl_agent_status = QLabel("[AGENT: STANDBY // SETUP REQUIRED]")
        self.lbl_agent_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #71717a; font-weight: 700; background-color: #000000; padding: 2px 6px; border: 1px solid #1c1c1f; border-radius: 2px;")

        self.lbl_cloud_status = QLabel("[VPS 103.82.92.177: ONLINE]")
        self.lbl_cloud_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #22c55e; font-weight: 700; background-color: #000000; padding: 2px 6px; border: 1px solid #14532d; border-radius: 2px;")

        h_layout.addWidget(lbl_brand)
        h_layout.addWidget(self.lbl_feed_status)
        h_layout.addWidget(self.lbl_agent_status)
        h_layout.addWidget(self.lbl_cloud_status)
        h_layout.addStretch()

        self.lbl_device = QLabel("[RTX 4090 / CUDA 12.6]  [STRICT XAU/USD M30]")
        self.lbl_device.setStyleSheet("font-size: 9.5px; font-family: 'Consolas', monospace; color: #52525b;")
        h_layout.addWidget(self.lbl_device)

        self.lbl_operator = QLabel(f"OPERATOR: {self.operator_user.get('display_name', 'ALIF HAIKAL').upper()}")
        self.lbl_operator.setStyleSheet("font-size: 9.5px; font-weight: 700; color: #e4e4e7; background-color: #000000; padding: 2px 7px; border: 1px solid #27272a; border-radius: 2px; font-family: monospace;")
        h_layout.addWidget(self.lbl_operator)

        main_layout.addWidget(self.header_frame)

        # -------------------------------------------------------------
        # 2. Main Content Splitter (Left Sidebar Controls + Right Main Stage)
        # -------------------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)

        # ── LEFT CONTROL PANEL (SUPER COMPACT & INSTITUTIONAL MONOCHROME) ──
        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setObjectName("sidebar_scroll")
        self.sidebar_scroll.setFixedWidth(310)
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setFrameShape(QFrame.NoFrame)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.sidebar_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.sidebar_scroll.setStyleSheet("""
            QScrollArea#sidebar_scroll {
                background-color: #000000;
                border: 1px solid #1a1a1a;
            }
            QScrollArea#sidebar_scroll > QWidget > QWidget {
                background-color: #000000;
            }
            QScrollBar:vertical {
                border: none;
                background-color: #000000;
                width: 4px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background-color: #262626;
                min-height: 20px;
                border-radius: 2px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #444444;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
        """)

        left_panel = QWidget()
        left_panel.setObjectName("left_panel")
        left_panel.setStyleSheet("#left_panel { background-color: #000000; }")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(5)

        lbl_ctrl_title = QLabel("LIVE TRADING CONTROLS")
        lbl_ctrl_title.setStyleSheet("font-size: 10.5px; font-weight: 700; color: #ffffff; letter-spacing: 0.8px;")
        left_layout.addWidget(lbl_ctrl_title)

        # Asset Badge: Strictly XAU/USD
        lbl_asset_badge = QLabel("TARGET: XAU/USD M30 (GOLD)")
        lbl_asset_badge.setFixedHeight(22)
        lbl_asset_badge.setAlignment(Qt.AlignCenter)
        lbl_asset_badge.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 700; font-family: monospace; background-color: #0a0a0a; border: 1px solid #222222; border-radius: 2px;")
        left_layout.addWidget(lbl_asset_badge)

        # 1. MT5 Gateway Connection Section
        lbl_gw_title = QLabel("MT5 Real-Time Gateway Setup:")
        lbl_gw_title.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 400;")
        left_layout.addWidget(lbl_gw_title)

        self.frame_mt5_setup = QFrame()
        self.frame_mt5_setup.setObjectName("frame_mt5_setup")
        self.frame_mt5_setup.setStyleSheet("#frame_mt5_setup { background-color: #050505; border: 1px solid #1a1a1a; border-radius: 2px; }")
        mt5_layout = QVBoxLayout(self.frame_mt5_setup)
        mt5_layout.setContentsMargins(5, 5, 5, 5)
        mt5_layout.setSpacing(3)

        self.txt_mt5_account = QLineEdit()
        self.txt_mt5_account.setFixedHeight(23)
        self.txt_mt5_account.setPlaceholderText("MT5 Login ID (e.g. 109283741)")
        self.txt_mt5_account.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-family: monospace; font-size: 10px; font-weight: 400; padding: 1px 5px;")
        mt5_layout.addWidget(self.txt_mt5_account)

        self.txt_mt5_password = QLineEdit()
        self.txt_mt5_password.setFixedHeight(23)
        self.txt_mt5_password.setEchoMode(QLineEdit.Password)
        self.txt_mt5_password.setPlaceholderText("MT5 Password")
        self.txt_mt5_password.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-family: monospace; font-size: 10px; font-weight: 400; padding: 1px 5px;")
        mt5_layout.addWidget(self.txt_mt5_password)

        self.txt_mt5_server = QLineEdit()
        self.txt_mt5_server.setFixedHeight(23)
        self.txt_mt5_server.setPlaceholderText("Server (e.g. ICMarketsSC-Live)")
        self.txt_mt5_server.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-family: monospace; font-size: 10px; font-weight: 400; padding: 1px 5px;")
        mt5_layout.addWidget(self.txt_mt5_server)

        row_mt5_mode = QHBoxLayout()
        self.combo_mt5_mode = QComboBox()
        self.combo_mt5_mode.setFixedHeight(23)
        self.combo_mt5_mode.addItems(["Demo Account", "Real ECN Account"])
        self.combo_mt5_mode.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-size: 9.5px; font-weight: 400; padding: 1px 4px;")
        row_mt5_mode.addWidget(self.combo_mt5_mode)
        mt5_layout.addLayout(row_mt5_mode)

        row_mt5_stat = QHBoxLayout()
        self.lbl_mt5_status = QLabel("[DISCONNECTED]")
        self.lbl_mt5_status.setStyleSheet("color: #ffffff; font-size: 9px; font-weight: 400; font-family: monospace;")
        self.lbl_mt5_ping = QLabel("Ping: — ms")
        self.lbl_mt5_ping.setStyleSheet("color: #ffffff; font-size: 9px; font-family: monospace; font-weight: 400;")
        row_mt5_stat.addWidget(self.lbl_mt5_status)
        row_mt5_stat.addStretch()
        row_mt5_stat.addWidget(self.lbl_mt5_ping)
        mt5_layout.addLayout(row_mt5_stat)

        self.btn_test_mt5 = QPushButton("TEST MT5 CONNECTION")
        self.btn_test_mt5.setFixedHeight(22)
        self.btn_test_mt5.setStyleSheet("""
            QPushButton {
                background-color: #0a0a0a; border: 1px solid #2a2a2a;
                padding: 1px 4px; min-width: 0px;
                font-size: 9px; font-weight: 700; color: #ffffff; font-family: monospace;
                border-radius: 2px;
            }
            QPushButton:hover { background-color: #1a1a1a; border-color: #555555; color: #ffffff; }
        """)
        self.btn_test_mt5.clicked.connect(self._test_mt5_connection)
        mt5_layout.addWidget(self.btn_test_mt5)

        left_layout.addWidget(self.frame_mt5_setup)

        # 2. Account Capital ($250 - $50,000 USD Scale-Free)
        lbl_cap_title = QLabel("Account Capital ($250 - $50k):")
        lbl_cap_title.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 400;")
        left_layout.addWidget(lbl_cap_title)

        self.spin_capital = QDoubleSpinBox()
        self.spin_capital.setFixedHeight(24)
        self.spin_capital.setLocale(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
        self.spin_capital.setRange(250.0, 50000.0)
        self.spin_capital.setSingleStep(250.0)
        self.spin_capital.setValue(250.0)
        self.spin_capital.setPrefix("$ ")
        self.spin_capital.setDecimals(2)
        self.spin_capital.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-family: 'Consolas', monospace; font-size: 10.5px; font-weight: 700; padding: 1px 4px; border-radius: 2px;")
        self.spin_capital.valueChanged.connect(self._on_capital_changed)
        left_layout.addWidget(self.spin_capital)

        # Quick Multi-Capital Presets: 2 rows ($250, $500, $1k) and ($2.5k, $5k, $10k)
        presets_g1 = [(250, 0.03), (500, 0.06), (1000, 0.12)]
        presets_g2 = [(2500, 0.30), (5000, 0.60), (10000, 1.20)]
        for row_items in [presets_g1, presets_g2]:
            preset_row = QHBoxLayout()
            preset_row.setSpacing(3)
            for val, lot in row_items:
                lbl_txt = f"${val//1000}k" if val >= 1000 else f"${val}"
                btn = QPushButton(lbl_txt)
                btn.setFixedHeight(20)
                btn.setToolTip(f"Set Capital to ${val:,.0f} (Base {lot/3:.2f}L | Max {lot:.2f}L)")
                btn.setStyleSheet("""
                    QPushButton {
                        background-color: #0a0a0a; border: 1px solid #222222;
                        padding: 1px 2px; min-width: 0px;
                        font-size: 9px; font-family: monospace; font-weight: 400; color: #ffffff;
                        border-radius: 2px;
                    }
                    QPushButton:hover { background-color: #1a1a1a; border-color: #444444; color: #ffffff; }
                """)
                btn.clicked.connect(lambda _, v=val, l=lot: self._apply_preset_capital(float(v), l))
                self.preset_buttons.append(btn)
                preset_row.addWidget(btn)
            left_layout.addLayout(preset_row)

        self.btn_sync_capital = QPushButton("SYNC WITH MT5 REAL BALANCE")
        self.btn_sync_capital.setFixedHeight(21)
        self.btn_sync_capital.setStyleSheet("""
            QPushButton {
                background-color: #0a0a0a; border: 1px solid #222222;
                padding: 1px 4px; min-width: 0px;
                font-size: 8.5px; font-family: monospace; font-weight: 400; color: #ffffff;
                border-radius: 2px;
            }
            QPushButton:hover { background-color: #1a1a1a; border-color: #444444; color: #ffffff; }
        """)
        self.btn_sync_capital.clicked.connect(self._sync_capital_with_mt5)
        left_layout.addWidget(self.btn_sync_capital)

        # 3. Position Sizing Mode
        lbl_sz_title = QLabel("Position Sizing Mode:")
        lbl_sz_title.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 400;")
        left_layout.addWidget(lbl_sz_title)

        self.combo_sizing = QComboBox()
        self.combo_sizing.setFixedHeight(23)
        self.combo_sizing.addItems([
            "Dynamic Compounding",
            "Flat 0.01 Lot (Baseline)"
        ])
        self.combo_sizing.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-size: 9.5px; font-weight: 400; padding: 1px 4px; border-radius: 2px;")
        self.combo_sizing.currentIndexChanged.connect(self._on_sizing_changed)
        left_layout.addWidget(self.combo_sizing)

        # 4. Max Lot Cap Frame
        self.frame_max_lot = QFrame()
        self.frame_max_lot.setObjectName("frame_max_lot")
        self.frame_max_lot.setStyleSheet("#frame_max_lot { background-color: #050505; border: 1px solid #1a1a1a; border-radius: 2px; }")
        max_lot_layout = QVBoxLayout(self.frame_max_lot)
        max_lot_layout.setContentsMargins(5, 4, 5, 4)
        max_lot_layout.setSpacing(2)

        row_cap = QHBoxLayout()
        lbl_mlc = QLabel("Max Lot Cap:")
        lbl_mlc.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 400;")
        row_cap.addWidget(lbl_mlc)

        self.spin_max_lot = QDoubleSpinBox()
        self.spin_max_lot.setFixedHeight(22)
        self.spin_max_lot.setLocale(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
        self.spin_max_lot.setRange(0.01, 10.00)
        self.spin_max_lot.setSingleStep(0.01)
        self.spin_max_lot.setValue(0.03)
        self.spin_max_lot.setSuffix(" L")
        self.spin_max_lot.setDecimals(2)
        self.spin_max_lot.setStyleSheet("background-color: #000000; border: 1px solid #222222; color: #ffffff; font-family: monospace; font-size: 10px; font-weight: 700; padding: 1px 3px; border-radius: 2px;")
        row_cap.addWidget(self.spin_max_lot)
        max_lot_layout.addLayout(row_cap)

        lbl_formula = QLabel("Scale-Free: 0.01 Lot / $250 Base")
        lbl_formula.setStyleSheet("color: #ffffff; font-size: 8.5px; font-family: monospace; font-weight: 400;")
        max_lot_layout.addWidget(lbl_formula)
        left_layout.addWidget(self.frame_max_lot)

        # 5. AI Model Architecture (Strictly Locked Model 4)
        lbl_ai_title = QLabel("AI Model Architecture:")
        lbl_ai_title.setStyleSheet("color: #ffffff; font-size: 9.5px; font-weight: 400;")
        left_layout.addWidget(lbl_ai_title)

        self.combo_model = QComboBox()
        self.combo_model.setFixedHeight(23)
        self.combo_model.addItems([
            "Model 4 (Dual-Brain Mamba)"
        ])
        self.combo_model.setEnabled(False)
        self.combo_model.setStyleSheet("color: #ffffff; font-weight: 700; background-color: #050505; border: 1px solid #222222; font-family: monospace; font-size: 9px; padding: 1px 4px; border-radius: 2px;")
        left_layout.addWidget(self.combo_model)

        # 6. Locked OMS Parameters Info Box (1:1 with Backtest)
        lbl_oms_spec = QLabel("LOCKED OMS PARAMETERS")
        lbl_oms_spec.setStyleSheet("font-size: 9.5px; font-weight: 700; color: #ffffff; letter-spacing: 0.8px;")
        left_layout.addWidget(lbl_oms_spec)

        oms_box = QLabel(
            "• Asset : XAU/USD M30 Gold\n"
            "• Model : MOMENT-1 + Mamba\n"
            "• Sizing: 0.01L / $250 Base\n"
            "• BE    : +0.75R (SL -0.15R)\n"
            "• Ratch : +1.2R (Lock +0.5R)\n"
            "• Trail : +1.5R (Dist 0.60R)\n"
            "• Decay : Adapt (9b / 6b)\n"
            "• Dyn TP: 1.0R / 2.2R Runner\n"
            "• Gate  : F14 Asia + News\n"
            "• Limit : 12 Bars / Fri 20h"
        )
        oms_box.setObjectName("oms_box")
        oms_box.setStyleSheet("#oms_box { background-color: #050505; border: 1px solid #1a1a1a; padding: 4px; color: #ffffff; font-family: monospace; font-size: 8.5px; font-weight: 400; line-height: 1.22; border-radius: 2px; }")
        left_layout.addWidget(oms_box)

        # 7. Telegram Real-Time Alerts Button
        lbl_tg_title = QLabel("24/7 TELEGRAM ALERTS")
        lbl_tg_title.setStyleSheet("font-size: 9.5px; font-weight: 700; color: #ffffff; letter-spacing: 0.8px;")
        left_layout.addWidget(lbl_tg_title)

        tg_label = "TELEGRAM: ACTIVE 🟢" if getattr(self, "telegram", None) and self.telegram.is_active else "CONFIG TELEGRAM BOT 📲"
        self.btn_telegram_config = QPushButton(tg_label)
        self.btn_telegram_config.setFixedHeight(23)
        self.btn_telegram_config.setStyleSheet("""
            QPushButton {
                background-color: #0a0a0a; border: 1px solid #22c55e;
                padding: 1px 4px; min-width: 0px;
                font-size: 9px; font-weight: 700; color: #22c55e; font-family: monospace;
                border-radius: 2px;
            }
            QPushButton:hover { background-color: #14532d; color: #ffffff; }
        """)
        self.btn_telegram_config.clicked.connect(self._open_telegram_dialog)
        left_layout.addWidget(self.btn_telegram_config)

        left_layout.addStretch()

        # Action Buttons (State Machine: Lock Configuration -> Arm Live Agent)
        self.btn_lock_setup = QPushButton("STEP 1: LOCK CONFIGURATION")
        self.btn_lock_setup.setFixedHeight(26)
        self.btn_lock_setup.setStyleSheet("""
            QPushButton {
                background-color: #0f0f0f; border: 1px solid #333333;
                padding: 3px 6px; min-width: 0px;
                color: #ffffff; font-size: 10px; font-weight: 700; border-radius: 2px;
            }
            QPushButton:hover { background-color: #1f1f1f; border-color: #666666; color: #ffffff; }
        """)
        self.btn_lock_setup.clicked.connect(self._toggle_lock_configuration)
        left_layout.addWidget(self.btn_lock_setup)

        self.btn_toggle_agent = QPushButton("STEP 2: ARM LIVE AGENT (24/7)")
        self.btn_toggle_agent.setFixedHeight(28)
        self.btn_toggle_agent.setEnabled(False)
        self.btn_toggle_agent.setStyleSheet("""
            QPushButton {
                background-color: #ffffff; border: 1px solid #ffffff;
                padding: 4px 6px; min-width: 0px;
                color: #000000; font-size: 10px; font-weight: 700; border-radius: 2px;
            }
            QPushButton:hover { background-color: #e5e5e5; }
            QPushButton:disabled { background-color: #080808; border-color: #1a1a1a; color: #444444; }
        """)
        self.btn_toggle_agent.clicked.connect(self._toggle_agent_armed)
        left_layout.addWidget(self.btn_toggle_agent)

        self.btn_flatten = QPushButton("EMERGENCY CLOSE ALL POSITIONS")
        self.btn_flatten.setFixedHeight(24)
        self.btn_flatten.setStyleSheet("""
            QPushButton {
                background-color: #050505; border: 1px solid #333333;
                padding: 3px 6px; min-width: 0px;
                color: #ffffff; font-size: 9px; font-weight: 700; border-radius: 2px;
            }
            QPushButton:hover { background-color: #1a1a1a; border-color: #ffffff; color: #ffffff; }
        """)
        self.btn_flatten.clicked.connect(self._emergency_flatten_dialog)
        left_layout.addWidget(self.btn_flatten)

        self.sidebar_scroll.setWidget(left_panel)
        splitter.addWidget(self.sidebar_scroll)

        # ── RIGHT MAIN STAGE (1:1 Mirrored with Backtest Stage) ──
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        # 1. Top Metrics Cards Panel (7-Card Institutional Metric Panel)
        self.metrics_panel = MetricsPanel()
        right_layout.addWidget(self.metrics_panel)

        # 2. Main Tabbed Workstation (5 Tabs identical to Backtest Station)
        self.tabs = QTabWidget()

        # Tab 1: Real-Time Performance Analytics (Live Balance & Equity Curve)
        tab_perf = QWidget()
        tab_perf_layout = QVBoxLayout(tab_perf)
        tab_perf_layout.setContentsMargins(4, 4, 4, 4)
        self.chart_canvas = ChartCanvas()
        tab_perf_layout.addWidget(self.chart_canvas)
        self.tabs.addTab(tab_perf, "PERFORMANCE ANALYTICS")

        # Tab 2: MT5 Live Candlestick Broker Chart (Direct Valetax Feed)
        self.chart_widget = LiveRealtimeChartWidget(default_symbol="XAUUSD")
        self.tabs.addTab(self.chart_widget, "MT5 LIVE CHART")

        # Tab 3: Monthly Breakdown (1:1 with Backtest Table Format)
        tab_monthly = QWidget()
        tab_monthly_layout = QVBoxLayout(tab_monthly)
        tab_monthly_layout.setContentsMargins(4, 4, 4, 4)
        self.tbl_monthly = QTableWidget()
        self.tbl_monthly.setColumnCount(7)
        self.tbl_monthly.setHorizontalHeaderLabels([
            "Month", "Trades", "Wins", "Losses", "Win Rate (%)", "Net PnL ($)", "Ending Balance ($)"
        ])
        self.tbl_monthly.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tab_monthly_layout.addWidget(self.tbl_monthly)
        self.tabs.addTab(tab_monthly, "MONTHLY BREAKDOWN")

        # Tab 4: Trade Journal & Active Position HUD
        tab_journal = QWidget()
        tab_journal_layout = QVBoxLayout(tab_journal)
        tab_journal_layout.setContentsMargins(4, 4, 4, 4)
        tab_journal_layout.setSpacing(6)

        # Upper HUD: Active Open Position Card
        self.position_hud = LivePositionHUD()
        self.position_hud.close_requested.connect(self._on_panic_close_requested)
        tab_journal_layout.addWidget(self.position_hud)

        # Lower Table: Closed Trades History
        self.tbl_trades = QTableWidget()
        self.tbl_trades.setColumnCount(10)
        self.tbl_trades.setHorizontalHeaderLabels([
            "Timestamp (UTC)", "Session", "Direction", "Lot Size", 
            "Entry Price", "Exit Price", "SL Dist ($)", "Net PnL ($)", 
            "Balance ($)", "Exit Reason"
        ])
        self.tbl_trades.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tab_journal_layout.addWidget(self.tbl_trades, stretch=1)
        self.tabs.addTab(tab_journal, "TRADE JOURNAL")

        # Tab 5: System Diagnostics & AI Telemetry
        tab_diag = QWidget()
        tab_diag_layout = QVBoxLayout(tab_diag)
        tab_diag_layout.setContentsMargins(6, 6, 6, 6)
        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setReadOnly(True)
        self.txt_diag.setStyleSheet("background-color: #080a10; border: 1px solid #161e2e; font-family: monospace; color: #8b949e; font-size: 11px;")
        tab_diag_layout.addWidget(self.txt_diag)
        self.tabs.addTab(tab_diag, "SYSTEM DIAGNOSTICS")

        right_layout.addWidget(self.tabs)
        splitter.addWidget(right_panel)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter, stretch=1)

        # -------------------------------------------------------------
        # 3. Bottom Terminal & Progress Bar (Matches Backtest bottom_frame)
        # -------------------------------------------------------------
        self.bottom_frame = QFrame()
        self.bottom_frame.setObjectName("bottom_frame")
        self.bottom_frame.setStyleSheet("#bottom_frame { background-color: #080a0f; border: 1px solid #161e2e; }")
        b_layout = QHBoxLayout(self.bottom_frame)
        b_layout.setContentsMargins(8, 4, 8, 4)
        b_layout.setSpacing(8)

        self.lbl_status_line = QLabel("[ENGINE] Model 4 (Dual-Brain) Production Ready | Feed: XAU/USD M30 Active | MT5: Standby")
        self.lbl_status_line.setStyleSheet("font-family: monospace; font-size: 10px; color: #8b949e;")
        b_layout.addWidget(self.lbl_status_line)

        b_layout.addStretch()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet("QProgressBar { background-color: #121824; border: none; border-radius: 4px; } QProgressBar::chunk { background-color: #00e676; border-radius: 4px; }")
        b_layout.addWidget(self.progress_bar)

        main_layout.addWidget(self.bottom_frame)

    def _wire_signals(self):
        # Feed -> UI & Agent
        self.feed.tick_received.connect(self._on_feed_tick)
        self.feed.candle_updated.connect(self._on_feed_candle)
        self.feed.connection_changed.connect(self._on_feed_connection_changed)
        self.feed.history_loaded.connect(self._on_feed_history_loaded)
        self.feed.m30_candle_closed.connect(self._on_m30_candle_closed)
        self.feed.m30_history_loaded.connect(self._on_m30_history_loaded)

        # Live Chart Toolbar -> Feed Timeframe
        self.chart_widget.timeframe_changed.connect(self._on_chart_timeframe_changed)

        # Agent -> Execution Signals
        self.agent.order_opened.connect(self._on_order_opened)
        self.agent.order_closed.connect(self._on_order_closed)
        self.agent.position_updated.connect(self._on_position_updated)
        self.agent.oms_event.connect(self._on_oms_event)
        self.agent.telemetry_updated.connect(self._on_telemetry)
        self.agent.agent_status_changed.connect(self._on_agent_status_changed)

        self._refresh_metrics_display()

    # -------------------------------------------------------------
    # State Machine: Input Parameter -> Lock Configuration -> Arm 24/7
    # -------------------------------------------------------------
    def _apply_preset_capital(self, val: float, lot: float):
        if self.is_locked:
            return
        self.spin_capital.setValue(val)
        self.spin_max_lot.setValue(lot)

    def _toggle_lock_configuration(self):
        if not self.is_locked:
            # Step 1: Validate input parameters before locking
            cap = self.spin_capital.value()
            max_l = self.spin_max_lot.value()
            if cap < 250.0 or cap > 50000.0:
                QMessageBox.warning(self, "Invalid Capital", "Modal trading harus berada dalam rentang $250.00 hingga $50,000.00 USD.")
                return

            if max_l < 0.01 or max_l > 10.0:
                QMessageBox.warning(self, "Invalid Max Lot", "Max Lot Cap harus berada dalam rentang 0.01L hingga 10.00L.")
                return

            sz_mode = "dynamic" if "dynamic" in self.combo_sizing.currentText().lower() else "flat"

            # Apply parameters to paper broker
            self.broker.initial_capital = cap
            self.broker.cash = cap
            self.broker.peak_equity = cap
            self.broker.lowest_equity = cap
            self.broker.lot_mode = sz_mode
            self.broker.max_lot = max_l

            # Freeze all parameter input controls
            self._disable_input_controls()

            self.is_locked = True
            self.btn_lock_setup.setText("UNLOCK CONFIGURATION")
            self.btn_lock_setup.setStyleSheet("""
                QPushButton {
                    background-color: #1a1a1a; border: 1px solid #555555;
                    color: #ffffff; font-size: 10px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #2a2a2a; border-color: #888888; color: #ffffff; }
            """)

            # Enable Step 2 Arming button
            self.btn_toggle_agent.setEnabled(True)
            self.btn_toggle_agent.setText("STEP 2: ARM LIVE AGENT (24/7)")
            self.btn_toggle_agent.setStyleSheet("""
                QPushButton {
                    background-color: #ffffff; border: 1px solid #ffffff;
                    color: #000000; font-size: 10.5px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #e5e5e5; }
                QPushButton:disabled { background-color: #080808; border-color: #1a1a1a; color: #444444; }
            """)
            self.lbl_agent_status.setText("[AGENT: CONFIG LOCKED // READY TO ARM]")
            self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #ffd700; font-weight: 700;")
            self._log_event(f"[STATE MACHINE] Transition -> STATE 1: CONFIG LOCKED. Parameters frozen: Capital=${cap:,.2f} | Mode={sz_mode.upper()} | MaxLot={max_l:.2f}L | Model 4 Armed.")
            self._persist_current_state()

            # Push configuration to Cloud VPS 24/7 Engine
            threading.Thread(target=self._push_config_to_cloud, args=({
                "capital": cap,
                "lot_mode": sz_mode,
                "max_lot": max_l,
                "is_armed": self.is_armed,
                "symbol": self.current_symbol
            },), daemon=True).start()
        else:
            if self.is_armed:
                QMessageBox.warning(self, "Agent Is Armed", "Harap disarm agent terlebih dahulu sebelum membuka kunci konfigurasi.")
                return

            # Unlock controls back to State 0
            self._enable_input_controls()

            self.is_locked = False
            self.btn_lock_setup.setText("STEP 1: LOCK CONFIGURATION")
            self.btn_lock_setup.setStyleSheet("""
                QPushButton {
                    background-color: #0f0f0f; border: 1px solid #333333;
                    color: #ffffff; font-size: 10px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #1f1f1f; border-color: #666666; color: #ffffff; }
            """)

            # Re-disable Step 2 Arming button
            self.btn_toggle_agent.setEnabled(False)
            self.btn_toggle_agent.setText("STEP 2: ARM LIVE AGENT (24/7)")
            self.btn_toggle_agent.setStyleSheet("""
                QPushButton {
                    background-color: #ffffff; border: 1px solid #ffffff;
                    color: #000000; font-size: 10.5px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #e5e5e5; }
                QPushButton:disabled { background-color: #080808; border-color: #1a1a1a; color: #444444; }
            """)
            self.lbl_agent_status.setText("[AGENT: STANDBY // SETUP REQUIRED]")
            self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #f87171; font-weight: 700;")
            self._log_event("[STATE MACHINE] Transition -> STATE 0: SETUP UNLOCKED. Parameters editable.")
            self._persist_current_state()

    def _disable_input_controls(self):
        self.spin_capital.setEnabled(False)
        self.spin_max_lot.setEnabled(False)
        self.combo_sizing.setEnabled(False)
        self.txt_mt5_account.setEnabled(False)
        self.txt_mt5_password.setEnabled(False)
        self.txt_mt5_server.setEnabled(False)
        self.combo_mt5_mode.setEnabled(False)
        self.btn_sync_capital.setEnabled(False)
        for btn in self.preset_buttons:
            btn.setEnabled(False)

    def _enable_input_controls(self):
        self.spin_capital.setEnabled(True)
        self.spin_max_lot.setEnabled(True)
        self.combo_sizing.setEnabled(True)
        self.txt_mt5_account.setEnabled(True)
        self.txt_mt5_password.setEnabled(True)
        self.txt_mt5_server.setEnabled(True)
        self.combo_mt5_mode.setEnabled(True)
        self.btn_sync_capital.setEnabled(True)
        for btn in self.preset_buttons:
            btn.setEnabled(True)

    def _push_config_to_cloud(self, cfg: dict):
        try:
            ok, msg = self.cloud_client.send_config(cfg)
            if ok:
                self._log_event(f"[CLOUD VPS] Configuration saved online to VPS: ${cfg.get('capital')}, MaxLot={cfg.get('max_lot')}")
            else:
                self._log_event(f"[CLOUD VPS] Config note: {msg}")
        except Exception as e:
            self._log_event(f"[CLOUD VPS] Config sync note: {e}")

    def _push_arm_to_cloud(self, armed: bool):
        try:
            ok, msg = self.cloud_client.arm_agent(armed)
            tag = "24/7 ARMED" if armed else "STANDBY"
            if ok:
                self._log_event(f"[CLOUD VPS] 24/7 Agent set to {tag} on Cloud VPS.")
            else:
                self._log_event(f"[CLOUD VPS] Arm note: {msg}")
        except Exception as e:
            self._log_event(f"[CLOUD VPS] Arm state note: {e}")

    def _push_close_to_cloud(self):
        try:
            ok, msg = self.cloud_client.force_close_position()
            if ok:
                self._log_event("[CLOUD VPS] Force-closed positions on Cloud VPS.")
            else:
                self._log_event(f"[CLOUD VPS] Close note: {msg}")
        except Exception as e:
            self._log_event(f"[CLOUD VPS] Close position note: {e}")

    def _open_telegram_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("FLOWDEV FRAME // 24/7 TELEGRAM ALERT SETUP")
        dlg.setFixedSize(400, 240)
        dlg.setStyleSheet("background-color: #0d0d0d; color: #ffffff; font-family: 'Segoe UI', monospace;")

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        lbl_h = QLabel("24/7 TELEGRAM REAL-TIME NOTIFIER SETUP")
        lbl_h.setStyleSheet("font-weight: 700; font-size: 11px; color: #22c55e; letter-spacing: 0.5px;")
        layout.addWidget(lbl_h)

        lbl_sub = QLabel("Receive instant smartphone alerts on trade execution, SL/BE/TP updates, and MOMENT-1 signals.")
        lbl_sub.setStyleSheet("font-size: 9.5px; color: #888888;")
        lbl_sub.setWordWrap(True)
        layout.addWidget(lbl_sub)

        txt_token = QLineEdit()
        txt_token.setPlaceholderText("Telegram Bot Token (e.g. 123456789:ABCdef...)")
        txt_token.setText(self.telegram.bot_token or "")
        txt_token.setStyleSheet("background-color: #000000; border: 1px solid #333333; color: #ffffff; padding: 4px; font-size: 10px; font-family: monospace;")
        layout.addWidget(txt_token)

        txt_chat = QLineEdit()
        txt_chat.setPlaceholderText("Telegram Chat ID (e.g. 987654321)")
        txt_chat.setText(self.telegram.chat_id or "")
        txt_chat.setStyleSheet("background-color: #000000; border: 1px solid #333333; color: #ffffff; padding: 4px; font-size: 10px; font-family: monospace;")
        layout.addWidget(txt_chat)

        lbl_res = QLabel("Status: " + ("ACTIVE 🟢" if self.telegram.is_active else "NOT CONFIGURED ⚪"))
        lbl_res.setStyleSheet("font-size: 9.5px; font-weight: 700; color: " + ("#22c55e" if self.telegram.is_active else "#f87171"))
        layout.addWidget(lbl_res)

        btn_box = QHBoxLayout()
        btn_test = QPushButton("TEST CONNECTION")
        btn_test.setFixedHeight(26)
        btn_test.setStyleSheet("background-color: #1a1a1a; border: 1px solid #555555; color: #ffffff; font-size: 10px; font-weight: 700;")

        def do_test():
            tok = txt_token.text().strip()
            cid = txt_chat.text().strip()
            if not tok or not cid:
                lbl_res.setText("Error: Bot Token & Chat ID wajib diisi!")
                lbl_res.setStyleSheet("color: #f87171; font-size: 9.5px; font-weight: 700;")
                return
            tester = LiveTelegramNotifier(bot_token=tok, chat_id=cid)
            ok = tester.notify_oms_event("TEST ALERT", "FRAME Desktop & VPS Telegram Notifier Connected Successfully!", 0.0)
            if ok:
                lbl_res.setText("SUCCESS! Test notification sent to Telegram 🟢")
                lbl_res.setStyleSheet("color: #22c55e; font-size: 9.5px; font-weight: 700;")
            else:
                lbl_res.setText("FAILED: Check your Bot Token and Chat ID 🔴")
                lbl_res.setStyleSheet("color: #f87171; font-size: 9.5px; font-weight: 700;")

        btn_test.clicked.connect(do_test)
        btn_box.addWidget(btn_test)

        btn_save = QPushButton("SAVE & ACTIVATE 💾")
        btn_save.setFixedHeight(26)
        btn_save.setStyleSheet("background-color: #14532d; border: 1px solid #22c55e; color: #ffffff; font-size: 10px; font-weight: 700;")

        def do_save():
            tok = txt_token.text().strip()
            cid = txt_chat.text().strip()
            self._save_telegram_credentials(tok, cid)
            dlg.accept()

        btn_save.clicked.connect(do_save)
        btn_box.addWidget(btn_save)
        layout.addLayout(btn_box)

        dlg.exec()

    def _save_telegram_credentials(self, token: str, chat_id: str):
        self.telegram.bot_token = token
        self.telegram.chat_id = chat_id
        if hasattr(self.telegram, "set_chat_ids"):
            self.telegram.set_chat_ids(chat_id)
        else:
            self.telegram.is_active = bool(token and chat_id)

        # Save to .env in workspace root
        env_path = project_root / ".env"
        lines = []
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

        new_lines = []
        tok_set = False
        cid_set = False
        for line in lines:
            if line.startswith("TELEGRAM_BOT_TOKEN="):
                new_lines.append(f"TELEGRAM_BOT_TOKEN={token}\n")
                tok_set = True
            elif line.startswith("TELEGRAM_CHAT_ID="):
                new_lines.append(f"TELEGRAM_CHAT_ID={chat_id}\n")
                cid_set = True
            else:
                new_lines.append(line)
        if not tok_set:
            new_lines.append(f"TELEGRAM_BOT_TOKEN={token}\n")
        if not cid_set:
            new_lines.append(f"TELEGRAM_CHAT_ID={chat_id}\n")

        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)

    def _get_telegram_state(self) -> dict:
        cur_p = getattr(self.feed, "last_bid", 0.0) if hasattr(self, "feed") else 0.0
        acc_info = getattr(self.mt5_dispatcher, "last_account_info", {}) if hasattr(self, "mt5_dispatcher") else {}
        cash = float(acc_info.get("balance", getattr(self.broker, "cash", 250.0)))
        eq = float(acc_info.get("equity", cash))
        pos = getattr(self.broker, "open_position", None)
        return {
            "agent_armed": getattr(self.agent, "is_armed", False),
            "mt5_account": acc_info.get("login", "N/A"),
            "mt5_server": acc_info.get("server", "N/A"),
            "last_bid": cur_p,
            "cash": cash,
            "equity": eq,
            "initial_capital": getattr(self.broker, "initial_capital", 250.0),
            "open_position": pos,
            "last_telemetry": getattr(self.agent, "last_telemetry", {})
        }

    def _handle_telegram_action(self, action: str, *args):
        if action == "set_armed":
            val = bool(args[0]) if args else True
            if hasattr(self, "agent"):
                self.agent.set_armed(val)
            if hasattr(self, "btn_arm"):
                self.btn_arm.setText("DISARM AGENT 🛑" if val else "ARM AGENT 🚀")

        if self.telegram.is_active:
            self.btn_telegram_config.setText("TELEGRAM: ACTIVE 🟢")
            self._log_event(f"[TELEGRAM] Notifier configured and active. Chat ID: {chat_id}")
        else:
            self.btn_telegram_config.setText("CONFIG TELEGRAM BOT 📲")
            self._log_event("[TELEGRAM] Notifier disabled.")

    def _toggle_agent_armed(self):
        if not self.is_locked:
            QMessageBox.warning(self, "Configuration Unlocked", "Kunci konfigurasi (Step 1) terlebih dahulu sebelum mengaktifkan agent.")
            return

        if not self.is_armed:
            self.is_armed = True
            self.agent.set_armed(True)
            self.btn_toggle_agent.setText("DISARM AGENT (STANDBY)")
            self.btn_toggle_agent.setStyleSheet("""
                QPushButton {
                    background-color: #000000; border: 2px solid #ffffff;
                    color: #ffffff; font-size: 10.5px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #1a1a1a; }
            """)
            self.lbl_agent_status.setText("[AGENT: 24/7 ARMED // SCANNING XAU/USD]")
            self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #00e676; font-weight: 700;")
            self._log_event("[STATE MACHINE] Transition -> STATE 2: AGENT ARMED. Scanning M30 candles 24/7.")
            self._persist_current_state()

            # Push arming to Cloud VPS
            threading.Thread(target=self._push_arm_to_cloud, args=(True,), daemon=True).start()
        else:
            self.is_armed = False
            self.agent.set_armed(False)
            self.btn_toggle_agent.setText("STEP 2: ARM LIVE AGENT (24/7)")
            self.btn_toggle_agent.setStyleSheet("""
                QPushButton {
                    background-color: #ffffff; border: 1px solid #ffffff;
                    color: #000000; font-size: 10.5px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #e5e5e5; }
                QPushButton:disabled { background-color: #080808; border-color: #1a1a1a; color: #444444; }
            """)
            self.lbl_agent_status.setText("[AGENT: CONFIG LOCKED // STANDBY]")
            self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #ffd700; font-weight: 700;")
            self._log_event("[STATE MACHINE] Transition -> STATE 1: CONFIG LOCKED (STANDBY). Placed on safe standby.")
            self._persist_current_state()

            # Push disarm to Cloud VPS
            threading.Thread(target=self._push_arm_to_cloud, args=(False,), daemon=True).start()

    def set_agent_armed(self, armed: bool):
        """Programmatic helper to arm/disarm agent honoring lock state."""
        if armed:
            if not self.is_locked:
                self._toggle_lock_configuration()
            if not self.is_armed:
                self._toggle_agent_armed()
        else:
            if self.is_armed:
                self._toggle_agent_armed()

    def _test_mt5_connection(self):
        acc = self.txt_mt5_account.text().strip()
        pwd = self.txt_mt5_password.text().strip()
        srv = self.txt_mt5_server.text().strip()
        acc_int = int(acc) if acc.isdigit() else None
        self._log_event(f"[MT5 GATEWAY] Connecting to MT5 server '{srv or 'Active Terminal'}' (Account: {acc or 'Default'})...")

        def _do_switch():
            # 1. Dispatch account switch to Cloud VPS (24/7 Engine)
            cloud_ok, cloud_msg = self.cloud_client.switch_mt5(account=acc_int, password=pwd, server=srv, symbol=self.current_symbol)
            if cloud_ok:
                self._log_event(f"[CLOUD VPS MT5] Account switch SUCCESSFUL on Cloud VPS: #{acc} ({srv})")
                self.cloud_worker.request_sync()
            else:
                self._log_event(f"[CLOUD VPS MT5] Cloud notice: {cloud_msg}. Probing local MT5 instance...")

            # 2. Also probe local MT5 if present
            success, msg, acc_info = self.mt5_dispatcher.connect(account=acc_int, password=pwd, server=srv)
            if success:
                bal = acc_info.get("balance", 250.0)
                ping = self.mt5_dispatcher.last_terminal_info.get("ping_ms", 15)
                self.lbl_mt5_status.setText(f"[CONNECTED (MT5 #{acc or 'Default'})]")
                self.lbl_mt5_status.setStyleSheet("color: #00e676; font-size: 9px; font-weight: 700; font-family: monospace;")
                self.lbl_mt5_ping.setText(f"Ping: {ping} ms")
                self.lbl_feed_status.setText(f"[FEED: MT5 NATIVE ({self.mt5_dispatcher.active_symbol})]")
                self.lbl_feed_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #00e676; font-weight: 700;")
                self._log_event(f"[LOCAL MT5 GATEWAY] SUCCESS: {msg}")
                self._reconcile_active_positions_from_mt5()
                self._sync_capital_with_mt5()
            elif not cloud_ok:
                self.lbl_mt5_status.setText("[STANDBY (FEED)]")
                self.lbl_mt5_status.setStyleSheet("color: #ffffff; font-size: 9px; font-weight: 400; font-family: monospace;")
                self._log_event(f"[MT5 GATEWAY] Notice: {msg}. Real-time feed active.")

        threading.Thread(target=_do_switch, daemon=True).start()

    def _reconcile_active_positions_from_mt5(self):
        """
        Institutional MT5 Position Reconciliation Protocol:
        Seamlessly syncs broker server positions with LivePaperBroker,
        Kinetic 4-Stage OMS, TradingView/OMS Chart lines, and Position HUD.
        Ensures 24/7 background trades are immediately visible when desktop is opened.
        """
        if not hasattr(self, "mt5_dispatcher") or not self.mt5_dispatcher or not self.mt5_dispatcher.is_connected():
            return

        try:
            mt5_positions = self.mt5_dispatcher.get_open_positions()
            # If active_symbol returned empty, fallback to global Gold check
            if not mt5_positions:
                import MetaTrader5 as mt5
                raw_positions = mt5.positions_get()
                if raw_positions:
                    for p in raw_positions:
                        p_sym = str(p.symbol).upper()
                        if "XAU" in p_sym or "GOLD" in p_sym:
                            mt5_positions.append({
                                "ticket": int(p.ticket),
                                "symbol": str(p.symbol),
                                "direction": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                                "volume": float(p.volume),
                                "price_open": float(p.price_open),
                                "price_current": float(p.price_current),
                                "sl": float(p.sl),
                                "tp": float(p.tp),
                                "profit": float(p.profit),
                                "swap": float(p.swap),
                                "magic": int(p.magic),
                                "comment": str(p.comment),
                                "time": int(p.time)
                            })

            # CASE 1: MT5 has an open position
            if mt5_positions:
                pos_data = mt5_positions[0]
                ticket = pos_data["ticket"]
                d = pos_data["direction"]
                lot = pos_data["volume"]
                ep = pos_data["price_open"]
                mkt_p = pos_data["price_current"]
                sl = pos_data["sl"]
                tp = pos_data["tp"]
                profit = pos_data["profit"]
                swap = pos_data["swap"]

                if self.broker.open_position is None:
                    # Adopt MT5 position
                    sl_dist = abs(ep - sl) if sl > 0 else 20.0
                    sl_price = sl if sl > 0 else (round(ep - sl_dist, 2) if d == "BUY" else round(ep + sl_dist, 2))
                    tp_price = tp if tp > 0 else (round(ep + 2.7 * sl_dist, 2) if d == "BUY" else round(ep - 2.7 * sl_dist, 2))
                    dyn_tp_r = round(abs(tp_price - ep) / max(0.1, sl_dist), 2)
                    be_trigger = round(ep + (0.75 * sl_dist if d == "BUY" else -0.75 * sl_dist), 2)

                    pos_dict = {
                        "id": f"MT5-{ticket}",
                        "mt5_ticket": ticket,
                        "session_id": self.broker.session_id,
                        "direction": d,
                        "lot": lot,
                        "entry_price": ep,
                        "current_sl": sl_price,
                        "initial_sl": sl_price,
                        "sl_price": sl_price,
                        "current_tp": tp_price,
                        "tp_price": tp_price,
                        "sl_dist": sl_dist,
                        "dyn_tp_r": dyn_tp_r,
                        "atr_val": 20.0,
                        "be_trigger_price": be_trigger,
                        "be_activated": False,
                        "ratchet_activated": False,
                        "trail_activated": False,
                        "stale_decay_activated": False,
                        "peak_price": ep,
                        "friction": self.broker.calculate_friction(lot),
                        "bars_held": 1,
                        "open_time": datetime.fromtimestamp(pos_data.get("time", time.time()), timezone.utc).isoformat(),
                        "open_timestamp": pos_data.get("time", time.time()),
                        "reason": f"MT5 #{ticket} (Synchronized)",
                        "floating_pnl": round(profit + swap, 2),
                        "floating_r": 0.0,
                    }
                    self.broker.open_position = pos_dict
                    self._on_order_opened(pos_dict)
                    self._log_event(
                        f"[MT5 RECONCILE] Adopted active broker position: {d} {lot:.2f}L @ ${ep:,.2f} "
                        f"(Ticket #{ticket}, Floating: ${profit + swap:+.2f})"
                    )

                    # Ensure protective SL is on MT5 server
                    if sl <= 0:
                        self.broker.modify_sltp(sl_price, tp_price)
                        self._log_event(f"[MT5 RECONCILE] Dispatched protective SL (${sl_price:,.2f}) & TP (${tp_price:,.2f}) to MT5 server.")
                else:
                    # Sync floating metrics on existing open position
                    current_pos = self.broker.open_position
                    current_pos["floating_pnl"] = round(profit + swap, 2)
                    current_pos["current_sl"] = sl if sl > 0 else current_pos.get("current_sl", ep)
                    current_pos["current_tp"] = tp if tp > 0 else current_pos.get("current_tp", ep)
                    self.position_hud.update_position(current_pos, mkt_p)
                    self.chart_widget.display_active_order(current_pos, mkt_p)

            # CASE 2: Broker had open position, but MT5 closed it on broker server!
            elif self.broker.open_position is not None:
                ticket = self.broker.open_position.get("mt5_ticket")
                closed_deals = self.mt5_dispatcher.get_closed_deals_history(ticket=ticket) if ticket else []
                if closed_deals:
                    last_deal = closed_deals[-1]
                    exit_price = float(last_deal.get("price", 0.0))
                    net_pnl = float(last_deal.get("profit", 0.0))
                    exit_reason = "Broker Hit (SL/TP Triggered on Server)"
                    closed_trade = self.broker.close_order(
                        exit_price=exit_price,
                        exit_reason=exit_reason
                    )
                    self._on_order_closed(closed_trade)
                    self._log_event(
                        f"[MT5 RECONCILE] Position #{ticket} closed on MT5 server: "
                        f"Exit @ ${exit_price:,.2f} | Net PnL: ${net_pnl:+.2f}"
                    )
                # If no verified closed deal in history, terminal is simply closed/disconnected.
                # DO NOT force close position! Maintain active state.
        except Exception:
            pass

    def _sync_capital_with_mt5(self):
        if self.is_locked:
            return
        if self.mt5_dispatcher.is_connected():
            acc_info = self.mt5_dispatcher.get_account_info() if hasattr(self.mt5_dispatcher, "get_account_info") else None
            real_bal = self.mt5_dispatcher.last_account_info.get("balance", 0.0)
            if real_bal > 0:
                self.spin_capital.setValue(float(real_bal))
                self._log_event(f"[MT5 SYNC] Synchronized capital with MT5 real balance: ${real_bal:,.2f}")
                return
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                acc_info = mt5.account_info()
                if acc_info and acc_info.balance > 0:
                    real_bal = float(acc_info.balance)
                    self.spin_capital.setValue(real_bal)
                    self._log_event(f"[MT5 SYNC] Synchronized capital with MT5 real balance: ${real_bal:,.2f}")
                    return
        except Exception:
            pass
        self._log_event("[MT5 SYNC] Kept active scale-free capital at configured level.")

    def _on_capital_changed(self, new_val: float):
        # Scale-Free Proportional rule: 0.01L per $250
        scale = new_val / 250.0
        calculated_max_lot = round(max(0.01, 0.03 * scale), 2)
        self.spin_max_lot.setValue(calculated_max_lot)

    def _on_sizing_changed(self, idx: int):
        pass

    def _emergency_flatten_dialog(self):
        reply = QMessageBox.question(
            self, "EMERGENCY FLATTEN",
            "Apakah Anda yakin ingin MELIKUIDASI SEMUA posisi terbuka sekarang juga?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            # 1. Dispatch emergency close to Cloud VPS 24/7 Engine
            threading.Thread(target=self._push_close_to_cloud, daemon=True).start()

            # 2. Local broker close if open
            if self.broker.open_position:
                d = self.broker.open_position["direction"]
                live_p = self.last_tick.get("bid" if d == "BUY" else "ask", self.broker.open_position["entry_price"])
                trade = self.broker.close_order(exit_price=live_p, exit_reason="Emergency Manual Flatten")
                self.agent.order_closed.emit(trade)
                self._log_event("[EMERGENCY] Position FLATTENED manually by operator.")
            else:
                self._log_event("[EMERGENCY] Dispatched flatten order to Cloud VPS.")

    # -------------------------------------------------------------
    # Live Feed and Agent Signals Dispatcher
    # -------------------------------------------------------------
    def _on_feed_tick(self, tick: dict):
        self.last_tick = tick
        bid = tick.get("bid", 0.0)
        ask = tick.get("ask", 0.0)

        # Update Live MT5 Chart Telemetry
        self.chart_widget.on_tick(tick)

        now = time.time()
        if now - self._last_tick_ui_time >= 0.25:
            self._last_tick_ui_time = now
            self._update_status_line(tick)
            # SINGLE SOURCE OF TRUTH: When Cloud VPS is online, neural telemetry is
            # driven 100% by Cloud VPS to eliminate dual-writer flickering and desync.
            vps_online = getattr(self, "is_cloud_online", False)
            if not vps_online:
                self._update_realtime_neural_brain(tick)

        # Dispatch tick to agent
        self.agent.on_tick(tick)

    def _on_feed_candle(self, candle: dict):
        self.chart_widget.on_candle_updated(candle)
        if len(self.recent_candles) == 0 or self.recent_candles[-1]["time"] != candle["time"]:
            self.recent_candles.append(candle)
        else:
            self.recent_candles[-1] = candle
        if len(self.recent_candles) > 100:
            self.recent_candles.pop(0)

    def _on_m30_history_loaded(self, candles: list):
        self.m30_candles = list(candles)
        self._log_event(f"[AI ENGINE] Loaded {len(candles)} historical M30 bars for MOMENT-1-large Model 4.")

    def _on_m30_candle_closed(self, candle: dict):
        if len(self.m30_candles) == 0 or self.m30_candles[-1]["time"] != candle["time"]:
            self.m30_candles.append(candle)
        else:
            self.m30_candles[-1] = candle
        if len(self.m30_candles) > 120:
            self.m30_candles.pop(0)

        # Trigger Model 4 AI Inference locally only if VPS is offline
        vps_online = getattr(self, "is_cloud_online", False)
        if not vps_online:
            self.agent.on_candle_closed(candle, self.m30_candles)
            # When VPS is offline, local Desktop Cockpit ensures Telegram group still receives M30 alerts!
            if hasattr(self, "telegram") and self.telegram.is_active:
                cur_p = self.last_tick.get("bid", 0.0) if hasattr(self, "last_tick") else 0.0
                if cur_p <= 0.0 and isinstance(candle, dict):
                    cur_p = float(candle.get("close", 0.0))
                self.telegram.notify_neural_signal(self.agent.last_telemetry, current_price=cur_p, min_conf=40.0)
        self._refresh_metrics_display()

    def _on_order_opened(self, pos: dict):
        ep = pos.get("entry_price", 0.0)
        d = pos.get("direction", "BUY")
        lot = pos.get("lot", 0.01)
        sl = pos.get("current_sl", 0.0)
        tp = pos.get("current_tp", 0.0)
        live_p = self.last_tick.get("bid" if d == "BUY" else "ask", ep)

        self.chart_widget.display_active_order(pos, live_p)
        self.position_hud.update_position(pos, live_p)
        self._log_event(f"[MODEL 4 ORDER OPENED] {d} {lot:.2f}L @ ${ep:,.2f} | SL: ${sl:,.2f} | TP: ${tp:,.2f}")

        try:
            if self.db is not None:
                self.db.record_order_opened(pos, source="MODEL_4_LIVE_PROD")
        except Exception:
            pass

        self._refresh_metrics_display()

    def _on_order_closed(self, trade: dict):
        pnl = trade.get('net_pnl', 0.0)
        self.chart_widget.clear_order_lines()
        self.position_hud.set_standby(True)

        # Add to Trade Journal table
        self._add_trade_to_journal_table(trade)
        # Add to Performance Analytics chart
        self._update_analytics_canvas()
        # Add to Monthly Breakdown table
        self._refresh_monthly_breakdown_table()

        self._log_event(
            f"[MODEL 4 TRADE CLOSED] PnL: {'+' if pnl>=0 else ''}${pnl:.2f} USD | "
            f"Exit: ${trade.get('exit_price', 0.0):,.2f} ({trade.get('exit_reason', 'Closed')})"
        )

        try:
            if self.db is not None:
                self.db.record_order_closed(trade)
        except Exception:
            pass

        self._refresh_metrics_display()

    def _on_position_updated(self, pos: dict):
        d = pos.get("direction", "BUY")
        live_p = self.last_tick.get("bid" if d == "BUY" else "ask", pos["entry_price"])
        self.position_hud.update_position(pos, live_p)
        self.chart_widget.display_active_order(pos, live_p)
        self._refresh_metrics_display()

    def _on_oms_event(self, stage: str, details: str, ref_price: float):
        self._log_event(f"[KINETIC OMS] {stage}: {details} (Ref Price: ${ref_price:,.2f})")
        if "Micro-Breakeven" in stage or "Risk Reducer" in stage:
            self.chart_widget.update_sl_line(ref_price, "MICRO-BE")
        elif "Ratchet" in stage:
            self.chart_widget.update_sl_line(ref_price, "RATCHET")
        elif "Trailing" in stage:
            self.chart_widget.update_sl_line(ref_price, "TRAIL")
        elif "Stale Decay" in stage:
            self.chart_widget.update_sl_line(ref_price, "STALE")

    def _on_telemetry(self, tele: dict):
        act = tele.get("action", "HOLD")
        conf = tele.get("conf", 0.0)
        atr_v = tele.get("atr", 0.0)
        sl_v = tele.get("sl_dist", 20.0)
        bull_t = tele.get("mamba_bull_trap", 0.0)
        bear_t = tele.get("mamba_bear_trap", 0.0)
        probs_raw = tele.get("probs") or [76.5, 14.8, 8.7]
        if len(probs_raw) < 3:
            probs_raw = [76.5, 14.8, 8.7]
        self._log_event(f"[AI TELEMETRY] Bar Closed -> Action: {act} (Conf: {conf}%) | ATR: {atr_v:.2f}p | MambaTraps: Bull={bull_t}%, Bear={bear_t}%")

        p_h = float(probs_raw[0])
        p_b = float(probs_raw[1])
        p_s = float(probs_raw[2])

        if "TRAP" in act:
            brain_act = act
            brain_conf = max(p_b, p_s)
        elif p_b > p_s and p_b > 40.0:
            brain_act = "BUY (+2.7R)"
            brain_conf = p_b
        elif p_s > p_b and p_s > 40.0:
            brain_act = "SELL (-2.7R)"
            brain_conf = p_s
        else:
            brain_act = "HOLD / NEUTRAL"
            brain_conf = p_h

        # SINGLE SOURCE OF TRUTH: When Cloud VPS is ONLINE, the Cloud VPS authoritative server drives the UI
        if getattr(self, "is_cloud_online", False):
            return

        ml_data = {
            "action": brain_act,
            "conf": brain_conf,
            "prob_hold": p_h,
            "prob_buy": p_b,
            "prob_sell": p_s,
            "mamba_bull": bull_t,
            "mamba_bear": bear_t,
            "atr": f"${atr_v:.2f}",
            "sl_pips": f"{sl_v:.2f}p",
            "tp_info": "+2.7R Runner",
            "smi_desc": tele.get("smi_desc", "Neutral (0.0)"),
            "ma_cross_desc": tele.get("ma_cross_desc", "Flat (0.0x ATR)"),
            "trend_desc": tele.get("trend_desc", "Neutral / Sideways"),
            "ob_desc": tele.get("ob_desc", "Equilibrium / Fair Value"),
            "entry_advisor": tele.get("entry_advisor", {}),
        }
        self.chart_widget.update_neural_diagnostics({}, ml_data)

    def _on_panic_close_requested(self):
        self._emergency_flatten_dialog()

    def _on_chart_timeframe_changed(self, tf: str):
        self.feed.set_timeframe(tf)
        self._log_event(f"[MT5 CHART] Switched display timeframe to {tf} (AI Model 4 locked to M30).")

    def _on_feed_connection_changed(self, connected: bool, source: str = "", msg: str = ""):
        if connected:
            sym = getattr(self.feed, "symbol", "XAUUSD")
            self.chart_widget.lbl_broker_badge.setText(f"[🟢 {source} // {sym}]")
        else:
            self.chart_widget.lbl_broker_badge.setText("[🔴 FEED DISCONNECTED]")

    def _on_feed_history_loaded(self, candles: list):
        if candles:
            self.chart_widget.set_initial_candles(candles)
            self._log_event(f"[MT5 CHART] Injected {len(candles)} historical {self.chart_widget.current_timeframe} candles from broker.")
            if self.broker.open_position:
                live_p = self.last_tick.get("bid", self.broker.open_position.get("entry_price"))
                self.chart_widget.display_active_order(self.broker.open_position, live_p)

    def _on_agent_status_changed(self, is_armed: bool, status_text: str):
        pass

    def _on_cloud_state_ready(self, state: dict):
        if not state or not isinstance(state, dict):
            return

        self.is_cloud_online = True
        self._cloud_fail_count = 0
        if self.cloud_sync_timer.interval() != 1000:
            self.cloud_sync_timer.setInterval(1000)

        # 1. Update Cloud Connection Badge
        self.lbl_cloud_status.setText("[VPS 103.82.92.177: ONLINE 🟢]")
        self.lbl_cloud_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #22c55e; font-weight: 700; background-color: #000000; padding: 2px 6px; border: 1px solid #14532d; border-radius: 2px;")

        # 2. Synchronize 24/7 Agent Armed/Standby State
        is_cloud_armed = bool(state.get("agent_armed", False))
        if is_cloud_armed:
            self.lbl_agent_status.setText("[AGENT: 24/7 ARMED // SCANNING XAU/USD]")
            self.lbl_agent_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #22c55e; font-weight: 700; background-color: #000000; padding: 2px 6px; border: 1px solid #14532d; border-radius: 2px;")
            self.is_armed = True
            self.is_locked = True
            self.btn_toggle_agent.setEnabled(True)
            self.btn_toggle_agent.setText("DISARM AGENT (STANDBY)")
            self.btn_toggle_agent.setStyleSheet("""
                QPushButton {
                    background-color: #000000; border: 2px solid #ffffff;
                    color: #ffffff; font-size: 10.5px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #1a1a1a; }
            """)
            self.btn_lock_setup.setText("UNLOCK CONFIGURATION")
            self.btn_lock_setup.setStyleSheet("""
                QPushButton {
                    background-color: #1a1a1a; border: 1px solid #555555;
                    color: #ffffff; font-size: 10px; font-weight: 700; border-radius: 2px;
                }
                QPushButton:hover { background-color: #2a2a2a; border-color: #888888; color: #ffffff; }
            """)
            self._disable_input_controls()
        else:
            if not self.is_locked:
                self.lbl_agent_status.setText("[AGENT: STANDBY // SETUP REQUIRED]")
                self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #f87171; font-weight: 700;")
            else:
                self.lbl_agent_status.setText("[AGENT: CONFIG LOCKED // READY TO ARM]")
                self.lbl_agent_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #ffd700; font-weight: 700;")

        # 3. Synchronize MT5 Connection Status from Cloud
        mt5_conn = bool(state.get("mt5_connected", False))
        acc = str(state.get("mt5_account", ""))
        srv = str(state.get("mt5_server", ""))
        if mt5_conn:
            self.lbl_mt5_status.setText(f"[CONNECTED (VPS MT5 #{acc})]")
            self.lbl_mt5_status.setStyleSheet("color: #00e676; font-size: 9px; font-weight: 700; font-family: monospace;")
            self.lbl_feed_status.setText("[FEED: CLOUD MT5 24/7 LIVE]")
            self.lbl_feed_status.setStyleSheet("font-size: 11px; font-family: monospace; color: #00e676; font-weight: 700;")
            if not self.txt_mt5_account.text() and acc:
                self.txt_mt5_account.setText(acc)
            if not self.txt_mt5_server.text() and srv:
                self.txt_mt5_server.setText(srv)
        else:
            if not self.mt5_dispatcher.is_connected():
                self.lbl_mt5_status.setText("[STANDBY (CLOUD FEED)]")
                self.lbl_mt5_status.setStyleSheet("color: #ffd700; font-size: 9px; font-weight: 400; font-family: monospace;")

        # 4. Synchronize Capital and Balances
        cloud_cash = state.get("cash")
        if cloud_cash is not None:
            self.broker.cash = float(cloud_cash)
        cloud_initial = state.get("initial_capital")
        if cloud_initial is not None and not self.is_locked and self.spin_capital.value() == 250.0:
            self.spin_capital.setValue(float(cloud_initial))

        # 5. Synchronize Open Position on Chart and Position HUD
        open_pos = state.get("open_position")
        last_bid = float(state.get("last_bid", 0.0))
        last_ask = float(state.get("last_ask", 0.0))
        if last_bid > 0:
            self.last_tick = {"bid": last_bid, "ask": last_ask, "time": state.get("timestamp_utc")}

        if open_pos:
            self.broker.open_position = open_pos
            mkt_p = last_bid if open_pos.get("direction") == "BUY" else last_ask
            if mkt_p <= 0:
                mkt_p = open_pos.get("entry_price", 0.0)
            self.position_hud.update_position(open_pos, mkt_p)
            self.chart_widget.display_active_order(open_pos, mkt_p)
        else:
            if self.broker.open_position is not None:
                self.broker.open_position = None
                self.position_hud.set_standby(True)
                self.chart_widget.clear_order_lines()

        # 6. Synchronize Recent Closed Trades & Journal Table
        recent_trades = state.get("recent_trades")
        if recent_trades and len(recent_trades) != len(self.broker.trade_history):
            self.broker.trade_history = recent_trades
            self.tbl_trades.setRowCount(0)
            for t in recent_trades:
                self._add_trade_to_journal_table(t)

        # Always refresh top metrics cards with latest cloud balance & equity
        self._refresh_metrics_display()

        # 7. Real-Time Neural Diagnostic & Raw Brain Telemetry Card Update
        last_telem = state.get("last_telemetry") or {}
        last_mamba = state.get("last_mamba_info") or {}

        # 1. System Diagnostics
        oms_str = "Stage 0 • Standby"
        if open_pos:
            if open_pos.get("trail_activated"):
                oms_str = "Stage 3 • Trailing"
            elif open_pos.get("ratchet_activated"):
                oms_str = "Stage 2 • Ratchet"
            elif open_pos.get("be_activated"):
                oms_str = "Stage 1 • Micro-BE"
            else:
                oms_str = "Stage 0 • Open (Initial SL)"

        acc_str = f"CONNECTED (VPS MT5 #{acc})" if acc else "Standby (No Account)"
        broker_str = f"{srv} (0ms IPC)" if srv else "ValetaxIntl-Live2 (0ms IPC)"
        vps_str = "103.82.92.177 [ONLINE 🟢]"
        news_str = "CLEAR (No Blackout)"

        diag_data = {
            "vps_status": vps_str,
            "broker_status": broker_str,
            "acc_status": acc_str,
            "oms_status": oms_str,
            "news_gate": news_str,
        }

        # 2. ML/DL Raw Brain Predictions
        # Always use cloud telemetry from 24/7 VPS when available, unless in cold-start placeholder phase
        is_warm = False
        if last_telem:
            is_warm = bool(last_telem.get("is_warming_up", False) or (float(last_telem.get("conf", 0)) == 76.5 and float(last_telem.get("atr", 0)) == 18.5))
        if last_telem and last_telem.get("probs") and not is_warm:
            act = last_telem.get("action", "HOLD")
            conf_val = float(last_telem.get("conf", 65.0))
            probs_raw = last_telem.get("probs")
            if len(probs_raw) == 5:
                probs_raw = [
                    round(float(probs_raw[0]), 1),
                    round(float(probs_raw[1]) + float(probs_raw[2]), 1),
                    round(float(probs_raw[3]) + float(probs_raw[4]), 1)
                ]
            elif len(probs_raw) < 3:
                probs_raw = [70.0, 15.0, 15.0]

            m_bull = float(last_telem.get("mamba_bull_trap", last_mamba.get("p_bull", 0.0) * 100))
            m_bear = float(last_telem.get("mamba_bear_trap", last_mamba.get("p_bear", 0.0) * 100))
            atr_val = float(last_telem.get("atr", 7.07))
            sl_val = float(last_telem.get("sl_dist", 10.61))

            smi_desc = last_telem.get("smi_desc")
            ma_cross_desc = last_telem.get("ma_cross_desc")
            trend_desc = last_telem.get("trend_desc")
            ob_desc = last_telem.get("ob_desc")

            if not smi_desc or not trend_desc:
                m30_hist = getattr(self.feed, "get_m30_history", lambda: [])() if hasattr(self, "feed") else []
                candles = self.m30_candles if (hasattr(self, "m30_candles") and len(self.m30_candles) >= 15) else (m30_hist if len(m30_hist) >= 15 else (self.recent_candles or self.chart_widget.candles_history))
                feats = self._get_cached_feature_assessments(candles, atr_val) if candles else {}
                smi_desc = smi_desc or feats.get("smi_desc", "Neutral (0.0)")
                ma_cross_desc = ma_cross_desc or feats.get("ma_cross_desc", "Flat (0.0x ATR)")
                trend_desc = trend_desc or feats.get("trend_desc", "Neutral / Sideways")
                ob_desc = ob_desc or feats.get("ob_desc", "Equilibrium / Fair Value")

            p_h = float(probs_raw[0])
            p_b = float(probs_raw[1])
            p_s = float(probs_raw[2])

            # Synchronize raw neural brain directional action with the true probability bars (> 40% threshold)
            if p_b > p_s and p_b > 40.0:
                brain_act = "BUY (+2.7R)"
                brain_conf = p_b
            elif p_s > p_b and p_s > 40.0:
                brain_act = "SELL (-2.7R)"
                brain_conf = p_s
            else:
                brain_act = "HOLD / NEUTRAL"
                brain_conf = p_h

            ml_data = {
                "action": brain_act,
                "conf": brain_conf,
                "prob_hold": p_h,
                "prob_buy": p_b,
                "prob_sell": p_s,
                "mamba_bull": m_bull,
                "mamba_bear": m_bear,
                "atr": f"${atr_val:.2f}",
                "sl_pips": f"{sl_val:.2f}p",
                "tp_info": "+2.7R Runner",
                "smi_desc": smi_desc,
                "ma_cross_desc": ma_cross_desc,
                "trend_desc": trend_desc,
                "ob_desc": ob_desc,
                "entry_advisor": getattr(self.agent, "last_telemetry", {}).get("entry_advisor", {})
            }
            self.chart_widget.update_neural_diagnostics(diag_data, ml_data)
            # (24/7 Telegram alerts are strictly handled by VPS Headless Runner on M30 Candle Close)
        else:
            # Fall back to live tick dynamic neural brain computation
            self._update_realtime_neural_brain(self.last_tick, diag_override=diag_data)

    def _get_cached_feature_assessments(self, candles: list, atr_val: float) -> dict:
        """Caches Section 3 feature assessments per candle timestamp so they remain 100% stable during the bar."""
        if not candles:
            return {}
        last_t = candles[-1].get("time") if isinstance(candles[-1], dict) else None
        if hasattr(self, "_cached_feats") and getattr(self, "_cached_feats_time", None) == last_t and self._cached_feats:
            return self._cached_feats
        feats = self.agent.compute_feature_assessments(candles, atr_val)
        self._cached_feats = feats
        self._cached_feats_time = last_t
        return feats

    def _update_realtime_neural_brain(self, tick: Optional[dict] = None, diag_override: Optional[dict] = None):
        """
        Computes dynamic, real-time ML/DL brain telemetry on every active tick
        so that the Neural Diagnostic Card on the chart reflects live market movement.
        Always strictly uses dedicated M30 candles to prevent timeframe bleed when user views M5/M15/H1.
        """
        # SINGLE SOURCE OF TRUTH: If Cloud VPS is connected, do NOT overwrite authoritative VPS telemetry!
        if getattr(self, "is_cloud_online", False) and not diag_override:
            return

        m30_hist = getattr(self.feed, "get_m30_history", lambda: [])() if hasattr(self, "feed") else []
        candles = self.m30_candles if (hasattr(self, "m30_candles") and len(self.m30_candles) >= 15) else (m30_hist if len(m30_hist) >= 15 else (self.recent_candles or self.chart_widget.candles_history))
        cur_candle = getattr(self.feed, "_m30_candle", None) or getattr(self.feed, "current_candle", None)
        if not cur_candle and tick:
            p = float(tick.get("bid", 4120.0))
            cur_candle = {
                "time": int(tick.get("time", time.time())),
                "open": p,
                "high": p,
                "low": p,
                "close": p,
                "volume": 100.0
            }

        telem = self.agent.compute_live_brain_telemetry(candles, cur_candle)
        if not telem:
            return

        if diag_override:
            diag_data = diag_override
        else:
            pos = self.broker.open_position
            oms_str = "Stage 0 • Standby"
            if pos:
                if pos.get("trail_activated"):
                    oms_str = "Stage 3 • Trailing"
                elif pos.get("ratchet_activated"):
                    oms_str = "Stage 2 • Ratchet"
                elif pos.get("be_activated"):
                    oms_str = "Stage 1 • Micro-BE"
                else:
                    oms_str = "Stage 0 • Open (Initial SL)"

            active_srv = self.txt_mt5_server.text().strip() if hasattr(self, "txt_mt5_server") and self.txt_mt5_server.text().strip() else self.mt5_dispatcher.last_account_info.get("server", "MT5 Terminal")
            acc_str = self.lbl_mt5_status.text().replace("[", "").replace("]", "")
            if not acc_str:
                active_login = self.txt_mt5_account.text().strip() if hasattr(self, "txt_mt5_account") else ""
                acc_str = f"#{active_login} ({active_srv})" if active_login else f"({active_srv})"

            vps_online = getattr(self, "is_cloud_online", False)
            vps_str = "103.82.92.177 [ONLINE 🟢]" if vps_online else "STANDBY (LOCAL)"

            diag_data = {
                "vps_status": vps_str,
                "broker_status": f"{active_srv} (0ms IPC)",
                "acc_status": acc_str,
                "oms_status": oms_str,
                "news_gate": "CLEAR (No Blackout)",
            }

        action = telem.get("action", "HOLD")
        conf_val = float(telem.get("conf", 65.0))
        probs = telem.get("probs", [70.0, 15.0, 15.0])
        if len(probs) < 3:
            probs = [70.0, 15.0, 15.0]

        p_h = float(probs[0])
        p_b = float(probs[1])
        p_s = float(probs[2])

        if "TRAP" in action:
            brain_act = action
            brain_conf = max(p_b, p_s)
        elif p_b > p_s and p_b > 40.0:
            brain_act = "BUY (+2.7R)"
            brain_conf = p_b
        elif p_s > p_b and p_s > 40.0:
            brain_act = "SELL (-2.7R)"
            brain_conf = p_s
        else:
            brain_act = "HOLD / NEUTRAL"
            brain_conf = p_h

        m_bull = float(telem.get("mamba_bull_trap", 0.0))
        m_bear = float(telem.get("mamba_bear_trap", 0.0))

        ml_data = {
            "action": brain_act,
            "conf": brain_conf,
            "prob_hold": p_h,
            "prob_buy": p_b,
            "prob_sell": p_s,
            "mamba_bull": m_bull,
            "mamba_bear": m_bear,
            "atr": f"${float(telem.get('atr', 18.50)):.2f}",
            "sl_pips": f"{float(telem.get('sl_dist', 20.00)):.2f}p",
            "tp_info": "+2.7R Runner",
            "smi_desc": telem.get("smi_desc", "Neutral (0.0)"),
            "ma_cross_desc": telem.get("ma_cross_desc", "Flat (0.0x ATR)"),
            "trend_desc": telem.get("trend_desc", "Neutral / Sideways"),
            "ob_desc": telem.get("ob_desc", "Equilibrium / Fair Value"),
            "entry_advisor": telem.get("entry_advisor", {}),
        }

        self.chart_widget.update_neural_diagnostics(diag_data, ml_data)

        # (24/7 Telegram alerts are strictly handled by VPS Headless Runner on M30 Candle Close)

    def _on_cloud_sync_failed(self, err: str):
        self._cloud_fail_count += 1
        # When VPS is down/expired, smoothly transition to local standby mode
        if self._cloud_fail_count >= 2:
            self.is_cloud_online = False
            # Back off polling to 10 seconds to eliminate background thread churn
            if self.cloud_sync_timer.interval() != 10000:
                self.cloud_sync_timer.setInterval(10000)
            self.lbl_cloud_status.setText("[VPS: STANDBY (LOCAL) ⚪]")
            self.lbl_cloud_status.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #94a3b8; font-weight: 700; background-color: #0b0f19; padding: 2px 6px; border: 1px solid #334155; border-radius: 2px;")
        
        # NOTE: DO NOT call update_neural_diagnostics(diag_data, {}) here!
        # Passing empty dict was wiping out the card and causing visual flickering.
        # Local engine runs stably and updates the card seamlessly.

    # -------------------------------------------------------------
    # UI Tables & Analytics Synchronizers (1:1 Mirrored with Backtest)
    # -------------------------------------------------------------
    def _refresh_metrics_display(self):
        stats = self.broker.get_stats()
        trades = self.broker.trade_history
        wins = sum(1 for t in trades if t.get('net_pnl', 0.0) > 0)
        losses = len(trades) - wins
        wr = round((wins / len(trades) * 100), 2) if trades else 0.0

        gross_win = sum(t.get('net_pnl', 0.0) for t in trades if t.get('net_pnl', 0.0) > 0)
        gross_loss = abs(sum(t.get('net_pnl', 0.0) for t in trades if t.get('net_pnl', 0.0) < 0))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

        ret_pct = round(((self.broker.cash - self.broker.initial_capital) / self.broker.initial_capital) * 100, 2)

        data = {
            'live_balance': round(float(self.broker.cash), 2),
            'live_equity': round(float(self.broker.get_equity()), 2),
            'cash': round(float(self.broker.cash), 2),
            'net_pnl': round(self.broker.cash - self.broker.initial_capital, 2),
            'return_pct': ret_pct,
            'win_rate': wr,
            'profit_factor': pf,
            'max_drawdown': stats.get('max_drawdown', 0.0),
            'min_equity': round(self.broker.get_equity(), 2),
            'sizing_mode': self.broker.lot_mode,
            'peak_lot': self.broker.max_lot,
            'total_trades': len(trades),
            'wins': wins,
            'losses': losses
        }
        self.metrics_panel.update_metrics(data)

    def _add_trade_to_journal_table(self, trade: dict):
        row = self.tbl_trades.rowCount()
        self.tbl_trades.insertRow(row)

        vals = [
            str(trade.get("close_time", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))),
            "Live Session",
            str(trade.get("direction", "BUY")),
            f"{trade.get('lot', 0.01):.2f} L",
            f"${trade.get('entry_price', 0.0):,.2f}",
            f"${trade.get('exit_price', 0.0):,.2f}",
            f"${trade.get('sl_dist', 0.0):.2f}",
            f"{'+' if trade.get('net_pnl', 0.0)>=0 else ''}${trade.get('net_pnl', 0.0):.2f}",
            f"${trade.get('balance', self.broker.cash):,.2f}",
            str(trade.get("exit_reason", "Closed"))
        ]
        for col_idx, val in enumerate(vals):
            item = QTableWidgetItem(val)
            item.setTextAlignment(Qt.AlignCenter)
            if col_idx == 7: # PnL
                item.setForeground(QColor("#00e676" if trade.get('net_pnl', 0.0) >= 0 else "#ff5252"))
            self.tbl_trades.setItem(row, col_idx, item)

    def _refresh_monthly_breakdown_table(self):
        trades = self.broker.trade_history
        if not trades:
            return

        import pandas as pd
        df_t = pd.DataFrame(trades)
        if 'close_time' not in df_t.columns:
            return

        df_t['month'] = df_t['close_time'].str[:7]
        self.tbl_monthly.setRowCount(0)

        for m_str, grp in df_t.groupby('month'):
            row = self.tbl_monthly.rowCount()
            self.tbl_monthly.insertRow(row)
            w_cnt = sum(1 for p in grp['net_pnl'] if p > 0)
            l_cnt = len(grp) - w_cnt
            wr = round((w_cnt / len(grp)) * 100, 1)
            pnl = round(grp['net_pnl'].sum(), 2)
            end_bal = grp['balance'].iloc[-1] if 'balance' in grp.columns else self.broker.cash

            row_vals = [m_str, str(len(grp)), str(w_cnt), str(l_cnt), f"{wr:.1f}%", f"{'+' if pnl>=0 else ''}${pnl:.2f}", f"${end_bal:,.2f}"]
            for c_i, v in enumerate(row_vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter)
                if c_i == 5:
                    it.setForeground(QColor("#00e676" if pnl >= 0 else "#ff5252"))
                self.tbl_monthly.setItem(row, c_i, it)

    def _update_analytics_canvas(self):
        trades = self.broker.trade_history
        if not trades:
            return
        curve = [self.broker.initial_capital] + [t.get("balance", self.broker.initial_capital) for t in trades]
        dates = [datetime.now(timezone.utc).strftime("%Y-%m-%d")] + [str(t.get("close_time", ""))[:10] for t in trades]
        self.chart_canvas.plot_results({
            'equity_curve': curve,
            'equity_dates': dates,
            'initial_capital': self.broker.initial_capital,
            'dual_mode': False
        })

    def _log_event(self, msg: str):
        timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        line = f"[{timestamp}] {msg}"
        self.txt_diag.appendPlainText(line)

    def _update_status_line(self, tick: dict):
        pos = self.broker.open_position
        pos_str = f"Pos: {pos['direction']} {pos['lot']:.2f}L ({pos.get('floating_r', 0.0):+.2f}R)" if pos else "Pos: FLAT"
        arm_str = "ARMED" if self.is_armed else "STANDBY"
        bid = tick.get("bid", 0.0)
        ask = tick.get("ask", 0.0)
        sprd = round(ask - bid, 2)
        self.lbl_status_line.setText(
            f"[ENGINE] Model 4 Active | Agent: {arm_str} | {pos_str} | XAU/USD: {bid:.2f}/{ask:.2f} (Spread: ${sprd:.2f}) | Ticks: {self.feed.tick_count:,}"
        )

    def _apply_role_permissions(self):
        pass

    def _apply_persisted_state(self, state: dict):
        if not state or not isinstance(state, dict):
            return
        try:
            if "capital" in state and float(state["capital"]) >= 250.0:
                self.spin_capital.setValue(float(state["capital"]))
            if "max_lot" in state and float(state["max_lot"]) >= 0.01:
                self.spin_max_lot.setValue(float(state["max_lot"]))
            if "sizing_mode" in state:
                idx = self.combo_sizing.findText(state["sizing_mode"])
                if idx >= 0:
                    self.combo_sizing.setCurrentIndex(idx)
            if "mt5_account" in state:
                self.txt_mt5_account.setText(str(state["mt5_account"]))
            if "mt5_server" in state:
                self.txt_mt5_server.setText(str(state["mt5_server"]))
            if "mt5_mode" in state:
                idx = self.combo_mt5_mode.findText(state["mt5_mode"])
                if idx >= 0:
                    self.combo_mt5_mode.setCurrentIndex(idx)
            
            self.persisted_locked_state = bool(state.get("is_locked", False))
            self.persisted_armed_state = bool(state.get("is_armed", False))
            self._log_event("[MISSION CONTROL] Loaded saved operator configuration profile.")

            # Schedule auto-connect and 24/7 position reconciliation on startup
            QTimer.singleShot(1200, self._auto_connect_and_sync_mt5)
        except Exception as e:
            self._log_event(f"[CONFIG] Error restoring profile: {e}")

    def _auto_connect_and_sync_mt5(self):
        """Auto-connects to MT5 on startup, restores 24/7 ARMED state, and reconciles positions."""
        try:
            if not self.mt5_dispatcher.is_connected():
                self._test_mt5_connection()
            else:
                self._reconcile_active_positions_from_mt5()

            # Restore locked configuration
            if getattr(self, "persisted_locked_state", False) and not self.is_locked:
                self._toggle_lock_configuration()

            # Restore 24/7 ARMED autonomous status
            if getattr(self, "persisted_armed_state", False) and not self.is_armed:
                if not self.is_locked:
                    self._toggle_lock_configuration()
                self._toggle_agent_armed()
                self._log_event("[24/7 AUTONOMOUS] Restored AGENT_ARMED state. Continuous live trading active.")
        except Exception as e:
            self._log_event(f"[24/7 AUTO-RESUME] Notice: {e}")

    def _apply_persisted_trades(self, trades: list):
        for t in trades:
            self._add_trade_to_journal_table(t)
        self._refresh_metrics_display()
        self._refresh_monthly_breakdown_table()
        self._update_analytics_canvas()

    def _fetch_persisted_state_data(self):
        try:
            config_path = project_root / "data" / "live_agent_config.json"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            print(f"[CONFIG] Error reading persisted state: {e}")
        return None

    def _fetch_persisted_trades_data(self, db=None):
        return []

    def _persist_current_state(self):
        try:
            config_path = project_root / "data" / "live_agent_config.json"
            cfg = {
                "capital": self.spin_capital.value(),
                "sizing_mode": self.combo_sizing.currentText(),
                "max_lot": self.spin_max_lot.value(),
                "mt5_account": self.txt_mt5_account.text().strip(),
                "mt5_server": self.txt_mt5_server.text().strip(),
                "mt5_mode": self.combo_mt5_mode.currentText(),
                "is_locked": self.is_locked,
                "is_armed": self.is_armed,
                "timestamp_utc": datetime.now(timezone.utc).isoformat()
            }
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
        except Exception as e:
            print(f"[CONFIG] Error saving persisted state: {e}")

    def closeEvent(self, event):
        try:
            if not self.is_armed:
                self.feed.stop()
        except Exception:
            pass
        event.accept()

def main():
    from src.frame.gui.frame_cockpit import run_frame_app
    run_frame_app()

if __name__ == "__main__":
    main()
