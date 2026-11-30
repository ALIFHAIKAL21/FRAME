"""
FLOWDEV FRAME - Headless 24/7 Live Autonomous Trader & Remote Cockpit Gateway
Runs continuously in background on Windows Cloud VPS (103.82.92.177).
1. Monitors XAU/USD M30 ticks, executes LoRA PyTorch inference on candle completion.
2. Drives 4-Stage Kinetic OMS, enforces deterministic News Blackout & Friday Close gates.
3. Exposes high-performance embedded REST API on port 8000 for Desktop Cockpit remote control.
4. Allows seamless remote account switching (Demo <-> Real ECN) from Desktop without RDP.
"""

import sys, pathlib, time, signal, json, threading
from datetime import datetime, timezone
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

try:
    from PySide6.QtCore import QCoreApplication, QTimer
except ImportError:
    from PyQt6.QtCore import QCoreApplication, QTimer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.frame.banner import print_frame_banner
from .paper_broker import LivePaperBroker
from .feed import LiveMarketFeed
from .agent import LiveAgent
from .telegram_bot import LiveTelegramNotifier
from .db_audit import TradeAuditDB
from .mt5_dispatcher import MT5OrderDispatcher

class HeadlessAPIHandler(BaseHTTPRequestHandler):
    trader: 'HeadlessLiveTrader' = None

    def _send_json(self, data: dict, status: int = 200):
        try:
            body = json.dumps(data, default=str).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
            self.end_headers()
            self.wfile.write(body)
        except Exception:
            pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in ('/api/state', '/api/telemetry') or query.get('api') == ['state']:
            state = self.trader.get_full_state()
            self._send_json(state)
        elif path in ('/', '/api/health'):
            self._send_json({
                "service": "FLOWDEV_FRAME_VPS",
                "version": "2.0_CLOUD",
                "status": "RUNNING",
                "agent_armed": self.trader.agent.is_armed if self.trader else False,
                "mt5_connected": self.trader.mt5_dispatcher.is_connected() if self.trader else False,
                "time_utc": datetime.now(timezone.utc).isoformat()
            })
        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get('Content-Length', 0))
        raw_body = self.rfile.read(length) if length > 0 else b'{}'
        try:
            body = json.loads(raw_body.decode('utf-8'))
        except Exception:
            body = {}

        if path == '/api/config':
            res = self.trader.update_config(body)
            self._send_json(res)
        elif path == '/api/mt5/switch':
            res = self.trader.switch_mt5_account(body)
            self._send_json(res)
        elif path == '/api/position/close':
            res = self.trader.force_close_position()
            self._send_json(res)
        elif path == '/api/agent/arm':
            armed = body.get('armed', True)
            self.trader.agent.set_armed(armed)
            self.trader._save_state()
            self._send_json({"success": True, "armed": armed, "status": "ARMED" if armed else "STANDBY"})
        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    def log_message(self, format, *args):
        # Quiet HTTP server to keep console output clean
        pass


class HeadlessLiveTrader:
    def __init__(self, initial_capital: float = 250.0, lot_mode: str = "dynamic", max_lot: float = 0.02, api_port: int = 8000):
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv)
        self.api_port = api_port

        # Engines
        self.mt5_dispatcher = MT5OrderDispatcher(default_symbol="XAUUSD")
        self.broker = LivePaperBroker(initial_capital=initial_capital, lot_mode=lot_mode, max_lot=max_lot, session_id="MOMENT_LOCKED_PROD")
        self.broker.attach_dispatcher(self.mt5_dispatcher)
        self.feed = LiveMarketFeed(symbol="XAUUSD", poll_interval_ms=250)
        self.agent = LiveAgent(broker=self.broker, session_id="MOMENT_LOCKED_PROD", session_name="Model 4 (PWF-CV 2018-2026 Fold 4 Dual-Brain)", model_choice="model_baru")
        self.agent.set_armed(True)
        self.telegram = LiveTelegramNotifier()
        self.db = TradeAuditDB()

        # Dynamic MT5 configuration: fully agnostic of broker.
        # Loads from live_agent_config.json if present; otherwise auto-detects
        # whatever account is currently active in the MT5 terminal.
        self._default_mt5_account = None
        self._default_mt5_server = None

        # Connect MT5 dynamically from saved config or active terminal session
        self._init_mt5_connection()

        # State output
        self.state_file = REPO_ROOT / "data" / "cloud_trader_state.json"
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        self._wire_signals()

        # Periodic status logger & MT5 reconciliation (every 10 seconds)
        self.log_timer = QTimer()
        self.log_timer.timeout.connect(self._log_heartbeat)
        self.log_timer.start(10000)

        # Embedded API Server for Remote Desktop Cockpit
        HeadlessAPIHandler.trader = self
        self._start_api_server(self.api_port)

        # Start 2-Way Interactive Telegram Remote Control Listener
        self.telegram.start_polling(
            state_provider=self.get_full_state,
            action_handler=self._handle_telegram_action
        )

    def _handle_telegram_action(self, action: str, *args):
        if action == "set_armed":
            val = bool(args[0]) if args else True
            self.agent.set_armed(val)
            print(f"[TELEGRAM COMMAND] Agent armed set to: {val}")
            self._save_state()

    def _start_api_server(self, port: int):
        def _serve():
            try:
                server = HTTPServer(('0.0.0.0', port), HeadlessAPIHandler)
                server.timeout = 2.0
                print(f"[API GATEWAY] Remote Cockpit Server active on http://0.0.0.0:{port} (Single-thread Zero-Leak mode)")
                server.serve_forever()
            except Exception as e:
                print(f"[API GATEWAY] Warning: Could not bind API server to port {port}: {e}")
        t = threading.Thread(target=_serve, daemon=True, name="HeadlessAPIServerThread")
        t.start()

    def get_full_state(self) -> dict:
        stats = self.broker.get_stats()
        # [PERF] Use cached telemetry unless in cold-start placeholder phase
        live_telem = getattr(self.agent, "last_telemetry", None)
        is_warm = False
        if live_telem:
            is_warm = bool(live_telem.get("is_warming_up", False) or (float(live_telem.get("conf", 0)) == 76.5 and float(live_telem.get("atr", 0)) == 18.5))
        if not live_telem or is_warm:
            candles = self.feed.get_m30_history()
            cur_c = getattr(self.feed, "_m30_candle", None) or getattr(self.feed, "current_candle", None)
            if candles and len(candles) >= 64:
                try:
                    computed = self.agent.compute_live_brain_telemetry(candles, cur_c)
                    if computed and not computed.get("is_warming_up"):
                        live_telem = computed
                except Exception:
                    pass
            elif not live_telem:
                live_telem = {}

        return {
            "status": "ONLINE",
            "agent_armed": self.agent.is_armed,
            "session_id": self.broker.session_id,
            "model_name": self.agent.session_name,
            "symbol": self.agent.symbol,
            "cash": round(self.broker.cash, 2),
            "equity": round(self.broker.get_equity(), 2),
            "initial_capital": self.broker.initial_capital,
            "lot_mode": self.broker.lot_mode,
            "max_lot": self.broker.max_lot,
            "open_position": self.broker.open_position,
            "last_bid": getattr(self.feed, "last_bid", 0.0),
            "last_ask": getattr(self.feed, "last_ask", 0.0),
            "last_mamba_info": getattr(self.agent, "last_mamba_info", {}),
            "last_telemetry": live_telem,
            "mt5_connected": self.mt5_dispatcher.is_connected(),
            "mt5_account": str(self.mt5_dispatcher.last_account_info.get("login", "")),
            "mt5_server": str(self.mt5_dispatcher.last_account_info.get("server", "")),
            "recent_trades": self.broker.trade_history[-10:],
            "stats": stats,
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        }

    def update_config(self, cfg: dict) -> dict:
        try:
            if "capital" in cfg:
                self.broker.initial_capital = float(cfg["capital"])
                if not self.broker.open_position:
                    self.broker.cash = float(cfg["capital"])
            if "lot_mode" in cfg:
                self.broker.lot_mode = str(cfg["lot_mode"])
            if "max_lot" in cfg:
                self.broker.max_lot = float(cfg["max_lot"])
            if "is_armed" in cfg:
                self.agent.set_armed(bool(cfg["is_armed"]))
            if "symbol" in cfg:
                self.agent.set_symbol(str(cfg["symbol"]))
                self.feed.set_symbol(str(cfg["symbol"]))
            if "opportunity_mode" in cfg:
                self.agent.opportunity_mode = str(cfg["opportunity_mode"])

            cfg_path = REPO_ROOT / "data" / "live_agent_config.json"
            persisted = {
                "capital": self.broker.initial_capital,
                "sizing_mode": self.broker.lot_mode,
                "max_lot": self.broker.max_lot,
                "opportunity_mode": getattr(self.agent, "opportunity_mode", "high_frequency"),
                "mt5_account": str(self.mt5_dispatcher.last_account_info.get("login", "")),
                "mt5_server": str(self.mt5_dispatcher.last_account_info.get("server", "")),
                "mt5_mode": "Live Account" if "live" in str(self.mt5_dispatcher.last_account_info.get("server", "")).lower() else "Demo Account",
                "is_locked": True,
                "is_armed": self.agent.is_armed,
                "timestamp_utc": datetime.now(timezone.utc).isoformat()
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(persisted, f, indent=2)
            self._save_state()
            print(f"[API] Config updated from Remote Desktop Cockpit: Capital=${self.broker.initial_capital}, Lot={self.broker.max_lot}, Armed={self.agent.is_armed}")
            return {"success": True, "message": "Config updated and persisted on Cloud VPS.", "config": persisted}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def switch_mt5_account(self, data: dict) -> dict:
        """Switches MT5 account with full state isolation and history clearing."""
        try:
            acc_str = str(data.get("account", ""))
            acc = int(acc_str) if acc_str.isdigit() else None
            if acc is None:
                return {"success": False, "message": "Invalid account number provided."}
            pwd = str(data.get("password", ""))
            srv = str(data.get("server", self._default_mt5_server))
            sym = str(data.get("symbol", self.mt5_dispatcher.active_symbol))

            print(f"[API] Switching MT5 to account #{acc} on {srv}...")

            # 1. Force close any open position BEFORE switching accounts
            if self.broker.open_position is not None:
                try:
                    cur_bid = getattr(self.feed, "last_bid", self.broker.open_position["entry_price"])
                    closed = self.broker.close_order(exit_price=cur_bid, exit_reason="Account Switch - Force Closed")
                    self._on_order_closed(closed)
                    print(f"[API] Force-closed open position before account switch.")
                except Exception as ce:
                    print(f"[API] Warning: Could not cleanly close position during switch: {ce}")

            # 2. Connect to new MT5 account
            ok, msg, info = self.mt5_dispatcher.connect(account=acc, password=pwd, server=srv)
            if not ok:
                print(f"[API] MT5 account switch failed: {msg}")
                return {"success": False, "message": msg}

            self.mt5_dispatcher.active_symbol = sym
            if hasattr(self.agent, "set_symbol"):
                self.agent.set_symbol(sym)
            if hasattr(self.feed, "set_symbol"):
                self.feed.set_symbol(sym)
            actual_login = info.get('login', acc)

            # 3. FULL STATE RESET - isolate this account from previous history
            new_session_id = f"MOMENT_PROD_{actual_login}"
            capital = self.broker.initial_capital  # Preserve capital setting
            self.broker.reset_for_account(new_capital=capital, new_session_id=new_session_id)
            self.broker.session_id = new_session_id

            # 4. Reset agent daily counters
            self.agent.daily_losses = 0
            self.agent.daily_trades_count = 0
            self.agent.traded_asia_today = False
            self.agent.last_loss_dir = None
            self.agent.current_trading_day = None
            self.agent.last_evaluated_bar_time = 0
            self.agent.last_session_traded = ""

            # 5. Clear the state file so Cockpit sees clean slate
            try:
                state_file = REPO_ROOT / "data" / "cloud_trader_state.json"
                if state_file.exists():
                    state_file.unlink()
            except Exception:
                pass

            # 6. Persist new config
            self._persist_account_config(actual_login, srv, info)
            self._save_state()

            # 7. Reconcile - adopt any real open position on the new account
            self._reconcile_mt5()

            print(f"[API] [OK] MT5 switched to #{actual_login} ({srv}) | Balance: ${info.get('balance', 0):.2f}")
            return {"success": True, "message": f"Switched to #{actual_login} on {srv}. State fully reset.", "info": info}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def force_close_position(self) -> dict:
        if self.broker.open_position is None:
            return {"success": False, "message": "No open position to close"}
        closed = self.broker.close_order(exit_price=getattr(self.feed, "last_bid", self.broker.open_position["entry_price"]), exit_reason="Operator Manual Close via Remote Desktop Cockpit")
        self._on_order_closed(closed)
        return {"success": True, "message": "Position closed by operator", "trade": closed}

    def _init_mt5_connection(self):
        """Connects MT5 dynamically on startup from persisted config or active terminal session."""
        cfg_path = REPO_ROOT / "data" / "live_agent_config.json"
        acc = None
        srv = None
        try:
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                cfg_acc = cfg.get("mt5_account", "")
                cfg_srv = cfg.get("mt5_server", "")
                if "opportunity_mode" in cfg:
                    self.agent.opportunity_mode = str(cfg["opportunity_mode"])
                if str(cfg_acc).isdigit():
                    acc = int(cfg_acc)
                if cfg_srv:
                    srv = str(cfg_srv)
        except Exception as e:
            print(f"[MT5 HEADLESS] Config read warning: {e}")

        # 1. Try saved config if account & server exist
        ok = False
        msg = ""
        info = {}
        if acc and srv:
            print(f"[MT5 HEADLESS] Connecting to saved account #{acc} on {srv}...")
            ok, msg, info = self.mt5_dispatcher.connect(account=acc, server=srv)

        # 2. Fallback: probe active MT5 terminal session (whatever is currently logged in)
        if not ok:
            print("[MT5 HEADLESS] Probing active MT5 terminal session...")
            ok, msg, info = self.mt5_dispatcher.connect()

        if ok:
            actual_login = info.get('login', acc or 'Terminal')
            actual_srv = info.get('server', srv or 'DefaultServer')
            print(f"[MT5 HEADLESS] [OK] Connected: #{actual_login} ({actual_srv}) | Balance: ${info.get('balance', 0):.2f} | Symbol: {self.mt5_dispatcher.active_symbol}")
            self.broker.session_id = f"MOMENT_PROD_{actual_login}"
            self._persist_account_config(actual_login, actual_srv, info)
            self._reconcile_mt5()
        else:
            print(f"[MT5 HEADLESS] [WARN] MT5 connection failed: {msg}")

    def _persist_account_config(self, login: int, server: str, info: dict):
        """Single source of truth for persisting live_agent_config.json to disk."""
        try:
            cfg_path = REPO_ROOT / "data" / "live_agent_config.json"
            is_live = "live" in server.lower() or "real" in server.lower()
            persisted = {
                "capital": self.broker.initial_capital,
                "sizing_mode": self.broker.lot_mode,
                "max_lot": self.broker.max_lot,
                "opportunity_mode": getattr(self.agent, "opportunity_mode", "high_frequency"),
                "mt5_account": str(login),
                "mt5_server": server,
                "mt5_mode": "Live Account" if is_live else "Demo Account",
                "mt5_balance": round(float(info.get("balance", 0.0)), 2),
                "is_locked": True,
                "is_armed": self.agent.is_armed,
                "timestamp_utc": datetime.now(timezone.utc).isoformat()
            }
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(persisted, f, indent=2)
            print(f"[CONFIG] live_agent_config.json updated: acc={login}, server={server}, balance=${persisted['mt5_balance']:.2f}")
        except Exception as e:
            print(f"[CONFIG] Warning: Could not persist account config: {e}")

    def _reconcile_mt5(self):
        if not self.mt5_dispatcher.is_connected():
            now_mono = time.time()
            if (now_mono - getattr(self, "_last_mt5_reconnect_attempt", 0.0)) >= 15.0:
                self._last_mt5_reconnect_attempt = now_mono
                print("[MT5 RECONCILE] Connection dropped. Probing auto-reconnect to MT5...")
                self._init_mt5_connection()
            return
        try:
            positions = self.mt5_dispatcher.get_open_positions()
            if positions and self.broker.open_position is None:
                p = positions[0]
                ep = float(p["price_open"])
                sl = float(p["sl"])
                tp = float(p["tp"])
                d = p["direction"]
                sl_dist = abs(ep - sl) if sl > 0 else 20.0
                self.broker.open_position = {
                    "id": f"MT5-{p['ticket']}",
                    "mt5_ticket": p["ticket"],
                    "session_id": self.broker.session_id,
                    "direction": d,
                    "lot": float(p["volume"]),
                    "entry_price": ep,
                    "current_sl": sl if sl > 0 else (ep - sl_dist if d == "BUY" else ep + sl_dist),
                    "initial_sl": sl if sl > 0 else (ep - sl_dist if d == "BUY" else ep + sl_dist),
                    "sl_price": sl if sl > 0 else (ep - sl_dist if d == "BUY" else ep + sl_dist),
                    "current_tp": tp if tp > 0 else (ep + 2.7 * sl_dist if d == "BUY" else ep - 2.7 * sl_dist),
                    "tp_price": tp if tp > 0 else (ep + 2.7 * sl_dist if d == "BUY" else ep - 2.7 * sl_dist),
                    "sl_dist": sl_dist,
                    "dyn_tp_r": 2.7,
                    "atr_val": 20.0,
                    "be_trigger_price": ep + 0.75 * sl_dist if d == "BUY" else ep - 0.75 * sl_dist,
                    "be_activated": False,
                    "ratchet_activated": False,
                    "trail_activated": False,
                    "stale_decay_activated": False,
                    "peak_price": ep,
                    "friction": self.broker.calculate_friction(float(p["volume"])),
                    "bars_held": 1,
                    "open_time": datetime.now(timezone.utc).isoformat(),
                    "open_timestamp": time.time(),
                    "reason": f"MT5 Real Order #{p['ticket']}",
                    "floating_pnl": float(p.get("profit", 0.0)),
                    "floating_r": 0.0,
                }
                print(f"[MT5 HEADLESS] Adopted active position #{p['ticket']}: {d} {p['volume']}L @ {ep}")
            elif not positions and self.broker.open_position is not None:
                ticket = self.broker.open_position.get("mt5_ticket")
                closed_deals = self.mt5_dispatcher.get_closed_deals_history(ticket=ticket) if ticket else []
                exit_p = float(closed_deals[-1].get("price", self.broker.open_position["entry_price"])) if closed_deals else getattr(self.feed, "last_bid", self.broker.open_position["entry_price"])
                closed = self.broker.close_order(exit_price=exit_p, exit_reason="Broker Hit (SL/TP Triggered on Server / Terminal)")
                self._on_order_closed(closed)
        except Exception:
            pass

    def _wire_signals(self):
        self.feed.tick_received.connect(self.agent.on_tick)
        self.feed.m30_candle_closed.connect(self._on_m30_candle_closed)
        self.feed.connection_changed.connect(self._on_connection_changed)

        self.agent.order_opened.connect(self._on_order_opened)
        self.agent.order_closed.connect(self._on_order_closed)
        self.agent.oms_event.connect(self._on_oms_event)
        self.agent.telemetry_updated.connect(self._on_telemetry)

    def _on_connection_changed(self, connected: bool, source: str, msg: str):
        status_tag = "[CONNECTED]" if connected else "[DISCONNECTED]"
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {status_tag} Feed Source: {source} | {msg}")

    def _on_m30_candle_closed(self, candle: dict):
        c_price = float(candle.get("close", 0.0))
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [M30 CANDLE CLOSED] Time: {candle.get('time')} | Close: ${c_price:,.2f}")
        try:
            self.agent.on_candle_closed(candle, self.feed.get_m30_history())
        except RuntimeError as e:
            # MT5 rejected order - log prominently but keep engine running
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [BLOCKED] [ORDER BLOCKED] {e}")
            self.telegram.notify_oms_event("MT5 Order Rejected", str(e), 0.0)
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [ERROR] on_candle_closed exception: {e}")

        # Real-time Telegram neural signal notification (Conf > 40.0% on M30 Candle Close)
        try:
            live_telem = getattr(self.agent, "last_telemetry", None)
            if live_telem and self.telegram.is_active:
                sent = self.telegram.notify_neural_signal(live_telem, current_price=c_price, min_conf=40.0)
                if sent:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM] Candle-close alert dispatched to Telegram: {live_telem.get('action')} ({live_telem.get('conf')}%)")
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM] Candle-close alert skipped: {live_telem.get('action')} ({live_telem.get('conf')}%) [<= 40% / Neutral]")
        except Exception as e:
            print(f"[TELEGRAM] Signal alert error: {e}")

    def _on_order_opened(self, pos: dict):
        d = pos.get('direction')
        ep = pos.get('entry_price')
        lot = pos.get('lot')
        sl = pos.get('current_sl')
        tp = pos.get('current_tp')
        mt5_ticket = pos.get('mt5_ticket')
        ticket_str = f"MT5 Ticket #{mt5_ticket}" if mt5_ticket else "[WARN] NO MT5 TICKET (check terminal!)"
        print(f"\n>>> [EXECUTION] NEW REAL ORDER: {d} {lot:.2f}L @ ${ep:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f} | {ticket_str} <<<")
        self.telegram.notify_order_opened(pos, self.broker.cash)
        if self.db is not None:
            self.db.record_order_opened(pos, source=self.broker.session_id)
        self._save_state()

    def _on_order_closed(self, trade: dict):
        pnl = trade.get('net_pnl', 0.0)
        reason = trade.get('exit_reason', 'Closed')
        print(f"\n>>> [CLOSED] {trade.get('direction')} closed @ ${trade.get('exit_price', 0.0):.2f} | Net PnL: {'+' if pnl>=0 else ''}${pnl:.2f} ({reason}) <<<")
        if self.db is not None:
            self.db.record_order_closed(trade)
        stats = self.broker.get_stats()
        self.telegram.notify_order_closed(trade, stats)
        self._save_state()

    def _on_oms_event(self, stage: str, details: str, sl: float):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] [KINETIC OMS] {stage}: {details} (SL: ${sl:.2f})")
        if self.db is not None:
            trade_id = self.broker.open_position.get("id", "") if self.broker.open_position else ""
            self.db.record_oms_event(trade_id, stage, details, sl)
        # Only notify Telegram of OMS escalations (SL moves) when a real trade is active
        if self.broker.open_position is not None:
            self.telegram.notify_oms_event(stage, details, sl)
        self._save_state()

    def _on_telemetry(self, tele: dict):
        action = tele.get('action')
        conf = tele.get('conf')
        session = tele.get('session')
        if action != "HOLD":
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [AI TELEMETRY] Session: {session} | Signal: {action} ({conf:.1f}%)")
            if self.db is not None:
                self.db.record_ai_telemetry(tele, executed=True, source="MOMENT_LOCKED_PROD")

    def _log_heartbeat(self):
        self._reconcile_mt5()
        stats = self.broker.get_stats()
        pos = self.broker.open_position
        now_str = datetime.now().strftime('%H:%M:%S')
        if pos is not None:
            fl_pnl = pos.get('floating_pnl', 0.0)
            fl_r = pos.get('floating_r', 0.0)
            print(f"[{now_str}] [HEARTBEAT] ACTIVE: {pos['direction']} {pos['lot']:.2f}L | Floating PnL: {'+' if fl_pnl>=0 else ''}${fl_pnl:.2f} ({fl_r:+.2f}R) | Balance: ${self.broker.cash:.2f}")
        else:
            status_text = "ARMED" if self.agent.is_armed else "STANDBY"
            print(f"[{now_str}] [HEARTBEAT] {status_text} | Balance: ${self.broker.cash:.2f} | Trades: {stats['total_trades']} (WR: {stats['win_rate']:.1f}%)")

        # Compute fresh real-time neural brain telemetry from forming bar (every 10s)
        try:
            m30_hist = self.feed.get_m30_history()
            cur_c = getattr(self.feed, "_m30_candle", None) or getattr(self.feed, "current_candle", None)
            if m30_hist and len(m30_hist) >= 64:
                self.agent.compute_live_brain_telemetry(m30_hist, cur_c)
        except Exception:
            pass

        # (Neural Signal alerts are strictly dispatched on M30 Candle Close in _on_m30_candle_closed)

        self._save_state()
        import gc
        gc.collect()

    def _save_state(self):
        try:
            stats = self.broker.get_stats()
            state = {
                "session_id": "MOMENT_LOCKED_PROD",
                "model_choice": "model_baru",
                "model_name": "Model 4: Model Baru (PWF-CV 2018-2026 Fold 4 Dual-Brain)",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "cash": self.broker.cash,
                "equity": self.broker.get_equity(),
                "initial_capital": self.broker.initial_capital,
                "lot_mode": self.broker.lot_mode,
                "max_lot": self.broker.max_lot,
                "open_position": self.broker.open_position,
                "agent_armed": self.agent.is_armed,
                "broker": {
                    "cash": self.broker.cash,
                    "open_position": self.broker.open_position,
                    "stats": stats
                },
                "stats": stats,
                "recent_trades": self.broker.trade_history[-10:]
            }
            if self.db is not None:
                self.db.save_operational_state(state, "GLOBAL_STATE")

            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2, default=str)
        except Exception:
            pass

    def run(self):
        print_frame_banner()
        print("  Architecture: 15-Channel MOMENT LoRA + 4-Stage Kinetic OMS")
        print("  Mode        : Live Realtime Autonomous Engine (Net-of-Cost Protected)")
        print(f"  Device      : {self.agent.device} (PyTorch Runtime)")
        print(f"  API Gateway : http://0.0.0.0:{self.api_port} (Active for Remote Desktop Cockpit)")
        print("==========================================================================")
        print("  Engine started in 24/7 background mode. Press Ctrl+C to terminate.")
        print("==========================================================================\n")

        self.feed.start()
        self.app.exec()

    def stop(self):
        print("\nStopping headless trader engine gracefully...")
        self.feed.stop()
        self.app.quit()

def main():
    trader = HeadlessLiveTrader(initial_capital=250.0, lot_mode="dynamic", max_lot=0.03)
    signal.signal(signal.SIGINT, lambda sig, frame: trader.stop())
    signal.signal(signal.SIGTERM, lambda sig, frame: trader.stop())
    trader.run()

if __name__ == "__main__":
    main()
