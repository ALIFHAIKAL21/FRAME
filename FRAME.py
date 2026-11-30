"""
FLOWDEV FRAME - Enterprise Quantitative Trading Cockpit Launcher
Unified Desktop Application combining Live Trader and Causal Backtest Station.
"""

import sys, pathlib, os

# Chromium / QtWebEngine stability flags for Windows & Python 3.14 (prevents 0x80000003 crashes)
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--no-sandbox --disable-gpu-watchdog"

# Ensure workspace root is in sys.path
app_root = pathlib.Path(__file__).resolve().parent
if str(app_root) not in sys.path:
    sys.path.insert(0, str(app_root))

# Ensure Windows Taskbar displays the custom FRAME icon instead of Python's default icon
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("FLOWDEV.FRAME.DesktopTerminal.1")
    except Exception:
        pass

from PySide6.QtCore import Qt, QCoreApplication
QCoreApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

import faulthandler
try:
    crash_log_path = app_root / "logs" / "faulthandler.log"
    crash_log_path.parent.mkdir(parents=True, exist_ok=True)
    _fh_file = open(crash_log_path, "a", encoding="utf-8")
    faulthandler.enable(file=_fh_file)
except Exception:
    pass

from src.frame.gui.frame_cockpit import run_frame_app

if __name__ == "__main__":
    try:
        run_frame_app()
    except Exception as e:
        import traceback, datetime, ctypes
        tb_str = traceback.format_exc()
        try:
            log_dir = app_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "frame_crash.log", "a", encoding="utf-8") as f:
                f.write(f"\n[{datetime.datetime.now()}] CRITICAL LAUNCH ERROR:\n{tb_str}\n")
        except Exception:
            pass
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                f"FLOWDEV FRAME gagal berjalan karena error berikut:\n\n{tb_str}\n\nDetail disimpan di logs/frame_crash.log",
                "FLOWDEV FRAME - Launch Error",
                0x10
            )
        except Exception:
            pass
        sys.exit(1)
