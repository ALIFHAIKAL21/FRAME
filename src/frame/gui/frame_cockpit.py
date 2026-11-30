"""
FLOWDEV FRAME - Master Quantitative Desktop Cockpit
Unified Single-Window Enterprise Terminal combining:
- Tab 0: 🔴 LIVE REALTIME TRADER (Sub-second chart, Kinetic 4-stage OMS, live feed, paper broker, Neon DB & Cloud sync)
- Tab 1: ⚡ CAUSAL BACKTEST STATION (Locked MOMENT-1 model, 15-channel analytics, TradingView inspector, monthly breakdown)
"""

import os
# Chromium / QtWebEngine stability flags for Windows & Python 3.14 (prevents 0x80000003 crashes)
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--no-sandbox --disable-gpu-watchdog"

import sys, pathlib, json, time, threading
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QStackedWidget, QFrame, QMessageBox, QDialog,
    QSystemTrayIcon, QMenu
)
from PySide6.QtCore import Qt, QTimer, QLocale, QCoreApplication
from PySide6.QtGui import QFont, QColor, QIcon, QPixmap, QAction

# Enable OpenGL context sharing for multiple QWebEngineViews in Qt6
QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

# Ensure workspace root is in sys.path
project_root = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.frame.gui.styles import QSS_STYLE
from src.frame.live.live_window import LiveTradingWindow
from src.frame.gui.app import MainWindow as BacktestMainWindow
from src.frame.security.auth_dialog import DesktopAuthGatekeeper


class FrameMasterCockpit(QMainWindow):
    """
    Unified Master Desktop Application 'FRAME'
    Seamlessly integrates Live Trading and Backtest Station in a single window with tabs.
    """
    def __init__(self, operator_user: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.operator_user = operator_user or {
            "username": "alifhaikal",
            "role": "MASTER_TRADER",
            "display_name": "Alif Haikal (Master Operator)"
        }
        self.setWindowTitle("FRAME // QUANTITATIVE ENTERPRISE DESKTOP TERMINAL")
        self.resize(1440, 930)
        self.setMinimumSize(1200, 780)
        self.setStyleSheet(QSS_STYLE)

        icon_file = project_root / "assets" / "frame_icon.ico"
        if icon_file.exists():
            self.setWindowIcon(QIcon(str(icon_file)))

        # Instantiate the two specialized workstations
        self.live_workstation = LiveTradingWindow(operator_user=self.operator_user)
        self.backtest_workstation = BacktestMainWindow(operator_user=self.operator_user)

        self._init_master_ui()
        self._wire_tab_buttons()
        self._init_system_tray()
        self._setup_ipc_server()

    def _setup_ipc_server(self):
        """Sets up local IPC server so double-clicking shortcut restores this window from tray."""
        try:
            from PySide6.QtNetwork import QLocalServer
            self.ipc_server = QLocalServer(self)
            QLocalServer.removeServer("FLOWDEV_FRAME_MASTER_IPC")
            if self.ipc_server.listen("FLOWDEV_FRAME_MASTER_IPC"):
                self.ipc_server.newConnection.connect(self._handle_ipc_connection)
        except Exception:
            pass

    def _handle_ipc_connection(self):
        try:
            client = self.ipc_server.nextPendingConnection()
            if client:
                client.readyRead.connect(lambda: self._on_ipc_read(client))
        except Exception:
            pass

    def _on_ipc_read(self, client):
        try:
            data = bytes(client.readAll()).decode("utf-8", errors="ignore").strip()
            if "SHOW" in data:
                self.showNormal()
                self.raise_()
                self.activateWindow()
        except Exception:
            pass

    def _lock_session(self):
        self.hide()
        dialog = DesktopAuthGatekeeper(parent=self, is_lock_screen=True)
        if dialog.exec() == QDialog.Accepted:
            self.operator_user = dialog.authenticated_user or self.operator_user
            self.lbl_operator.setText(f"👤 {self.operator_user.get('display_name', 'OPERATOR').upper()}")
            self.showNormal()
            self.raise_()
            self.activateWindow()
        else:
            QApplication.quit()

    def _init_master_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(6, 4, 6, 6)
        root_layout.setSpacing(4)

        # -------------------------------------------------------------
        # Master Global Header Bar (Super Compact & Pure Pitch Black)
        # -------------------------------------------------------------
        header = QFrame()
        header.setFixedHeight(34)
        header.setStyleSheet("background-color: #000000; border: 1px solid #1c1c1f; border-radius: 2px;")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(8, 2, 8, 2)
        h_layout.setSpacing(6)

        # Logo / Brand
        lbl_brand = QLabel("FRAME")
        lbl_brand.setStyleSheet("font-size: 11px; font-weight: 900; color: #ffffff; letter-spacing: 1.5px;")
        h_layout.addWidget(lbl_brand)

        lbl_sep = QLabel("|")
        lbl_sep.setStyleSheet("color: #27272a; font-size: 11px; font-weight: 400;")
        h_layout.addWidget(lbl_sep)

        # Master Navigation Tabs
        self.btn_tab_live = QPushButton("LIVE TRADER")
        self.btn_tab_live.setCursor(Qt.PointingHandCursor)
        self.btn_tab_live.setToolTip("Switch to Live Real-Time Market Workstation")
        h_layout.addWidget(self.btn_tab_live)

        self.btn_tab_backtest = QPushButton("CAUSAL BACKTEST")
        self.btn_tab_backtest.setCursor(Qt.PointingHandCursor)
        self.btn_tab_backtest.setToolTip("Switch to Causal Historical Backtest & Analytics Workstation")
        h_layout.addWidget(self.btn_tab_backtest)

        h_layout.addSpacing(6)

        # Forward status badges from live workstation
        self.lbl_cloud = self.live_workstation.lbl_cloud_status
        h_layout.addWidget(self.lbl_cloud)

        self.lbl_feed = self.live_workstation.lbl_feed_status
        h_layout.addWidget(self.lbl_feed)

        h_layout.addStretch()

        # Telemetry info
        lbl_device = QLabel("[RTX 4090 / CUDA 12.6] [XAU/USD M30]")
        lbl_device.setStyleSheet("font-size: 9.5px; font-family: monospace; color: #52525b;")
        h_layout.addWidget(lbl_device)

        # Operator Badge
        self.lbl_operator = QLabel(f"OPERATOR: {self.operator_user.get('display_name', 'ALIF HAIKAL').upper()}")
        self.lbl_operator.setStyleSheet("font-size: 9.5px; font-weight: 700; color: #e4e4e7; background-color: #000000; padding: 2px 7px; border: 1px solid #27272a; border-radius: 2px; font-family: monospace;")
        h_layout.addWidget(self.lbl_operator)

        # Master Lock Button
        btn_lock = QPushButton("LOCK")
        btn_lock.setToolTip("Lock Desktop Terminal Session")
        btn_lock.setStyleSheet("""
            QPushButton {
                background-color: #000000; border: 1px solid #27272a;
                font-size: 9.5px; padding: 2px 8px; font-weight: 700; color: #71717a; border-radius: 2px;
            }
            QPushButton:hover { background-color: #18181b; color: #ef4444; border-color: #7f1d1d; }
        """)
        btn_lock.clicked.connect(self._lock_session)
        h_layout.addWidget(btn_lock)

        root_layout.addWidget(header)

        # -------------------------------------------------------------
        # Central Stacked Container
        # -------------------------------------------------------------
        self.stack = QStackedWidget()

        # Tab 0: Live Trader central widget (Clean, duplicate internal header hidden)
        w_live = self.live_workstation.centralWidget()
        if hasattr(self.live_workstation, "header_frame"):
            self.live_workstation.header_frame.setVisible(False)
        self.stack.addWidget(w_live)

        # Tab 1: Backtest central widget (Clean, duplicate internal header hidden)
        w_bt = self.backtest_workstation.centralWidget()
        if hasattr(self.backtest_workstation, "header_frame"):
            self.backtest_workstation.header_frame.setVisible(False)
        self.stack.addWidget(w_bt)

        root_layout.addWidget(self.stack, stretch=1)

        # Initialize to Tab 0 (Live Trader)
        self.switch_tab(0)

    def _wire_tab_buttons(self):
        self.btn_tab_live.clicked.connect(lambda: self.switch_tab(0))
        self.btn_tab_backtest.clicked.connect(lambda: self.switch_tab(1))

        # Re-route the internal cross-window buttons to tab switches instead!
        if hasattr(self.live_workstation, 'btn_switch_historical'):
            self.live_workstation.btn_switch_historical.clicked.disconnect()
            self.live_workstation.btn_switch_historical.clicked.connect(lambda: self.switch_tab(1))

        if hasattr(self.backtest_workstation, 'btn_live'):
            self.backtest_workstation.btn_live.clicked.disconnect()
            self.backtest_workstation.btn_live.clicked.connect(lambda: self.switch_tab(0))

    def switch_tab(self, idx: int):
        self.stack.setCurrentIndex(idx)
        if idx == 0:
            # Live Trader Tab Active
            self.btn_tab_live.setStyleSheet("""
                QPushButton {
                    background-color: #141416; border: 1px solid #3f3f46;
                    font-size: 10px; padding: 3px 10px; font-weight: 700; color: #ffffff;
                    border-radius: 2px;
                }
            """)
            self.btn_tab_backtest.setStyleSheet("""
                QPushButton {
                    background-color: #000000; border: 1px solid #1c1c1f;
                    font-size: 10px; padding: 3px 10px; font-weight: 600; color: #71717a;
                    border-radius: 2px;
                }
                QPushButton:hover { background-color: #09090b; color: #e4e4e7; border-color: #27272a; }
            """)
        else:
            # Backtest Tab Active
            self.btn_tab_live.setStyleSheet("""
                QPushButton {
                    background-color: #000000; border: 1px solid #1c1c1f;
                    font-size: 10px; padding: 3px 10px; font-weight: 600; color: #71717a;
                    border-radius: 2px;
                }
                QPushButton:hover { background-color: #09090b; color: #e4e4e7; border-color: #27272a; }
            """)
            self.btn_tab_backtest.setStyleSheet("""
                QPushButton {
                    background-color: #141416; border: 1px solid #3f3f46;
                    font-size: 10px; padding: 3px 10px; font-weight: 700; color: #ffffff;
                    border-radius: 2px;
                }
            """)

    def _init_system_tray(self):
        """Initializes 24/7 System Tray Icon for continuous background autonomous trading."""
        icon_file = project_root / "assets" / "frame_icon.ico"
        tray_icon = QIcon(str(icon_file)) if icon_file.exists() else self.windowIcon()
        self.tray = QSystemTrayIcon(tray_icon, self)
        self.tray.setToolTip("FLOWDEV FRAME // 24/7 Autonomous Algo Trader (XAU/USD M30)")

        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background-color: #000000;
                border: 1px solid #333333;
                color: #ffffff;
                font-family: monospace;
                font-size: 11px;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 20px;
                border-radius: 2px;
            }
            QMenu::item:selected {
                background-color: #1a1a1a;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background-color: #333333;
                margin: 4px 6px;
            }
        """)

        act_open = QAction("Open FRAME Cockpit", self)
        act_open.triggered.connect(self._restore_from_tray)
        menu.addAction(act_open)

        menu.addSeparator()

        act_flatten = QAction("Emergency Close All Positions", self)
        act_flatten.triggered.connect(self.live_workstation._emergency_flatten_dialog)
        menu.addAction(act_flatten)

        menu.addSeparator()

        act_quit = QAction("Exit FRAME (Hentikan 24/7 Trading)", self)
        act_quit.triggered.connect(self._force_quit_application)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason):
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _force_quit_application(self):
        reply = QMessageBox.question(
            self,
            "Konfirmasi Keluar FRAME",
            "Apakah Anda yakin ingin MENGHENTIKAN engine trading dan keluar sepenuhnya?\n\n"
            "Catatan: Order terbuka di MT5 akan tetap aktif dan dijaga oleh server broker.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._cleanup_and_exit()

    def _cleanup_and_exit(self):
        try:
            if hasattr(self.live_workstation, "feed") and self.live_workstation.feed is not None:
                self.live_workstation.feed.stop()
        except Exception:
            pass
        # Clean up lockfile
        lock_file = project_root / "data" / "frame_instance.lock"
        try:
            if lock_file.exists():
                lock_file.unlink(missing_ok=True)
        except Exception:
            pass
        QApplication.quit()
        import os
        os._exit(0)

    def closeEvent(self, event):
        """
        24/7 Autonomous Background Protocol:
        If Agent is ARMED, closing the window does NOT terminate the engine.
        It minimizes to System Tray so algo trading runs continuously 24/7 uninterrupted.
        """
        is_armed = getattr(self.live_workstation, "is_armed", False)
        if is_armed:
            event.ignore()
            self.hide()
            if self.tray.isVisible():
                self.tray.showMessage(
                    "FLOWDEV FRAME // 24/7 ALGO ACTIVE",
                    "Jendela ditutup, namun Agent TETAP AKTIF 24/7 di background!\n"
                    "Memonitor M30 & mengelola order MT5 secara autonomous. Klik ikon tray untuk membuka.",
                    QSystemTrayIcon.Information,
                    4000
                )
            if hasattr(self.live_workstation, "_log_event"):
                self.live_workstation._log_event("[BACKGROUND 24/7] Desktop minimized to System Tray. Trading engine active.")
            return

        # If not armed, prompt user whether to keep running in background or exit completely
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("FRAME Cockpit")
        msg_box.setText(
            "Agent trading saat ini dalam status STANDBY (Belum ARMED).\n\n"
            "Pilih opsi penutupan:"
        )
        btn_tray = msg_box.addButton("Jalankan di Background (Tray)", QMessageBox.AcceptRole)
        btn_exit = msg_box.addButton("Keluar Aplikasi Sepenuhnya", QMessageBox.DestructiveRole)
        btn_cancel = msg_box.addButton("Batal", QMessageBox.RejectRole)
        msg_box.setDefaultButton(btn_tray)
        msg_box.exec()

        clicked = msg_box.clickedButton()
        if clicked == btn_tray:
            event.ignore()
            self.hide()
            if self.tray.isVisible():
                self.tray.showMessage(
                    "FRAME // Standby Background",
                    "FRAME berjalan di background System Tray. Klik ikon untuk membuka kembali.",
                    QSystemTrayIcon.Information,
                    3000
                )
        elif clicked == btn_exit:
            self._cleanup_and_exit()
        else:
            event.ignore()


def _activate_existing_instance() -> bool:
    """Attempts to signal an already running FRAME instance to restore to foreground."""
    try:
        from PySide6.QtNetwork import QLocalSocket
        sock = QLocalSocket()
        sock.connectToServer("FLOWDEV_FRAME_MASTER_IPC")
        if sock.waitForConnected(400):
            sock.write(b"SHOW\n")
            sock.waitForBytesWritten(400)
            sock.disconnectFromServer()
            return True
    except Exception:
        pass
    return False


def _check_and_acquire_lock() -> bool:
    lock_file = project_root / "data" / "frame_instance.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.exists():
        try:
            with open(lock_file, "r") as f:
                old_pid = int(f.read().strip())
            import psutil, os
            if old_pid != os.getpid() and psutil.pid_exists(old_pid):
                proc = psutil.Process(old_pid)
                pname = proc.name().lower()
                cmd = " ".join(proc.cmdline() or []).lower()
                # Verify it is actually an active FRAME cockpit process
                if "frame.py" in cmd or "frame_cockpit" in cmd:
                    return False  # Active FRAME process found
        except Exception:
            pass
    try:
        import os
        with open(lock_file, "w") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass
    return True


def run_frame_app():
    # 1. Seamless Single-Instance Handshake:
    # If FRAME is already running (e.g. background 24/7 or minimized to tray),
    # signal it to restore to foreground and exit silently without error popups!
    if _activate_existing_instance():
        print("[FRAME] Instansi aktif terdeteksi di background. Jendela utama dipanggil ke depan.")
        sys.exit(0)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("FRAME")
    app.setOrganizationName("FLOWDEV")
    icon_file = project_root / "assets" / "frame_icon.ico"
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))

    if not _check_and_acquire_lock():
        # Try once more to signal the existing window
        if _activate_existing_instance():
            sys.exit(0)
        QMessageBox.information(
            None,
            "FRAME Sedang Berjalan (24/7 Active)",
            "FLOWDEV FRAME sudah aktif dan sedang berjalan 24/7 di sistem Anda.\n\n"
            "Jika jendela desktop tertutup, aplikasi tetap aktif memonitor pasar di background.\n"
            "Klik ikon FRAME di System Tray (Taskbar dekat jam Windows) untuk membuka kembali."
        )
        sys.exit(0)

    user = DesktopAuthGatekeeper.try_restore_session()
    if not user:
        gate = DesktopAuthGatekeeper()
        if gate.exec() != QDialog.Accepted:
            # Clean lock
            lock_file = project_root / "data" / "frame_instance.lock"
            if lock_file.exists(): lock_file.unlink(missing_ok=True)
            sys.exit(0)
        user = gate.authenticated_user

    master = FrameMasterCockpit(operator_user=user)
    master.show()
    exit_code = app.exec()
    lock_file = project_root / "data" / "frame_instance.lock"
    if lock_file.exists(): lock_file.unlink(missing_ok=True)
    import os
    os._exit(exit_code)


if __name__ == "__main__":
    run_frame_app()
