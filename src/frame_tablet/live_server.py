"""
FLOWDEV FRAME - Tablet Edition Live Gateway Server
Connects directly to local MetaTrader 5 (Valetax XAUUSD.vx), executes real-time PyTorch Model 4 inference,
computes Sniper Entry Advisor, and streams live market data to the tablet app via HTTP/REST.
"""

import sys
import os
import pathlib
import time
import json
import threading
from datetime import datetime, timezone
from http.server import HTTPServer, SimpleHTTPRequestHandler
import urllib.parse

# Ensure workspace root is in sys.path
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WWW_DIR = REPO_ROOT / "src" / "frame_tablet" / "www"

from src.frame.live.feed import LiveMarketFeed
from src.frame.live.agent import LiveAgent
from src.frame.live.paper_broker import LivePaperBroker
from src.models.sniper_entry_advisor import SniperEntryAdvisor

class TabletLiveGateway:
    def __init__(self, port: int = 8080):
        self.port = port
        self.broker = LivePaperBroker(initial_capital=250.0, lot_mode="dynamic")
        self.feed = LiveMarketFeed(symbol="XAUUSD", poll_interval_ms=250)
        self.agent = LiveAgent(broker=self.broker, session_id="TABLET_LIVE", session_name="Model 4 (PWF-CV 2018-2026 Dual-Brain)")
        self.agent.set_armed(True)
        self.advisor = SniperEntryAdvisor(min_confidence=60.0, default_rr_ratio=2.0)

        self._lock = threading.Lock()
        self.last_tick = {"bid": 0.0, "ask": 0.0, "spread": 0.0, "time": int(time.time())}
        self.m30_candles = []
        self.current_m30 = None
        self.last_telemetry = {}
        self._running = False
        self._worker_thread = None

    def start(self):
        print("[GATEWAY] Initializing Live Market Feed (Valetax MT5)...")
        self.feed._connect()
        self._running = True

        # Load initial M30 history from feed
        hist = self.feed.get_m30_history() if hasattr(self.feed, 'get_m30_history') else []
        if hist:
            self.m30_candles = list(hist)
            print(f"[GATEWAY] Loaded {len(self.m30_candles)} initial M30 bars from broker.")

        # Dedicated high-frequency polling thread (250ms interval = sub-second real-time streaming)
        self._worker_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._worker_thread.start()
        print("[GATEWAY] 250ms Real-Time Tick & PyTorch AI Engine Started.")

    def stop(self):
        self._running = False
        self.feed.stop()

    def _poll_loop(self):
        while self._running:
            try:
                # 1. Poll tick directly from MT5
                self.feed._poll_tick()

                bid = float(getattr(self.feed, "last_bid", 0.0))
                ask = float(getattr(self.feed, "last_ask", 0.0))
                spd = round(max(0.0, ask - bid), 2)
                t_now = int(time.time())

                if bid > 100.0:
                    tick_data = {
                        "bid": bid,
                        "ask": ask,
                        "spread": spd,
                        "time": t_now
                    }

                    # 2. Update current forming M30 candle
                    cur_bar = getattr(self.feed, "_m30_candle", None)
                    if not cur_bar or not isinstance(cur_bar, dict):
                        t_bar = (t_now // 1800) * 1800
                        cur_bar = {
                            "time": t_bar,
                            "open": bid,
                            "high": bid,
                            "low": bid,
                            "close": bid,
                            "volume": 100.0
                        }

                    # 3. Pull M30 history for inference
                    hist = self.feed.get_m30_history() if hasattr(self.feed, 'get_m30_history') else self.m30_candles
                    if hist and len(hist) > 0:
                        self.m30_candles = list(hist)

                    # 4. Run PyTorch MOMENT-1-large Model 4 + Mamba SSM Real-Time Inference
                    telemetry = self.agent.compute_live_brain_telemetry(self.m30_candles, cur_bar)

                    with self._lock:
                        self.last_tick = tick_data
                        self.current_m30 = cur_bar
                        self.last_telemetry = telemetry

            except Exception as e:
                # Keep loop resilient
                pass

            time.sleep(0.25)

    def get_live_state(self) -> dict:
        with self._lock:
            cur_price = self.last_tick.get("bid", 0.0)
            cur_bar = dict(self.current_m30) if self.current_m30 else None

            if not cur_bar and cur_price > 0:
                t_sec = int(time.time() // 1800) * 1800
                cur_bar = {
                    "time": t_sec,
                    "open": cur_price,
                    "high": cur_price,
                    "low": cur_price,
                    "close": cur_price
                }

            history_bars = []
            for c in self.m30_candles[-150:]:
                history_bars.append({
                    "time": int(c.get("time", 0)),
                    "open": float(c.get("open", 0)),
                    "high": float(c.get("high", 0)),
                    "low": float(c.get("low", 0)),
                    "close": float(c.get("close", 0))
                })

            return {
                "status": "LIVE_ACTIVE",
                "symbol": getattr(self.feed, "symbol", "XAUUSD"),
                "source": getattr(self.feed, "active_source", "MT5 NATIVE"),
                "server_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "tick": self.last_tick,
                "current_bar": cur_bar,
                "history": history_bars,
                "telemetry": self.last_telemetry
            }


class TabletHTTPHandler(SimpleHTTPRequestHandler):
    gateway: TabletLiveGateway = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WWW_DIR), **kwargs)

    def _send_json(self, data: dict, status: int = 200):
        try:
            body = json.dumps(data, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ('/api/live', '/api/live_state', '/api/state'):
            state = self.gateway.get_live_state() if self.gateway else {}
            self._send_json(state)
        elif parsed.path == '/api/health':
            self._send_json({"status": "OK", "service": "FRAME_TABLET_GATEWAY"})
        else:
            # Serve static files from WWW_DIR
            super().do_GET()

    def log_message(self, format, *args):
        # Silence HTTP access logs for clean console
        pass


def run_server(port: int = 8080):
    gateway = TabletLiveGateway(port=port)
    TabletHTTPHandler.gateway = gateway
    gateway.start()

    server = HTTPServer(("0.0.0.0", port), TabletHTTPHandler)
    print("==========================================================================")
    print("  FLOWDEV FRAME // TABLET LIVE WORKSTATION GATEWAY")
    print(f"  Connected to Broker : {getattr(gateway.feed, 'symbol', 'XAUUSD')} via MT5")
    print(f"  AI Neural Model 4   : PyTorch MOMENT-1-large + Mamba SSM (ACTIVE)")
    print(f"  Tablet Live Stream  : http://localhost:{port}")
    print(f"  Wi-Fi IP Tablet     : http://10.184.126.232:{port}")
    print("==========================================================================")
    print("  Menyiarkan harga lilin emas & prediksi AI real-time ke tablet...")
    print("  Tekan Ctrl+C untuk menghentikan server.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        gateway.stop()
        server.server_close()

if __name__ == "__main__":
    run_server(8080)
