"""
FLOWDEV FRAME - Real-Time Telegram Alert Notifier & 2-Way Interactive Bot
Sends real-time trade execution, Kinetic OMS escalations, and performance updates
directly to your smartphone, and responds to remote control commands (/status, /balance, /signal, etc.).
"""

import os, json, urllib.request, urllib.parse, urllib.error, pathlib, threading, time, html, re
from typing import Optional, Dict, Any, Callable
from datetime import datetime, timezone

DEFAULT_BOT_TOKEN = "8987794702:AAEjt4AX4DiBhFZdIrmbbpF3IEpaIkzZz3o"
DEFAULT_CHAT_ID = "8671743533"

class LiveTelegramNotifier:
    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "").strip()

        # Fallback: Read directly from .env file if not present in os.environ
        if not self.bot_token or not self.chat_id:
            try:
                for base in [pathlib.Path.cwd(), pathlib.Path(__file__).resolve().parent.parent.parent.parent]:
                    env_p = base / ".env"
                    if env_p.exists():
                        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                            line = line.strip()
                            if line.startswith("#") or "=" not in line:
                                continue
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip()
                            if k == "TELEGRAM_BOT_TOKEN" and not self.bot_token:
                                self.bot_token = v
                            elif k == "TELEGRAM_CHAT_ID" and not self.chat_id:
                                self.chat_id = v
            except Exception:
                pass

        # Production hardcoded fallback (Guarantees VPS never goes silent even if .env is missing)
        if not self.bot_token:
            self.bot_token = DEFAULT_BOT_TOKEN
        if not self.chat_id:
            self.chat_id = DEFAULT_CHAT_ID

        self._parse_chat_ids()
        self.is_active = bool(self.bot_token and self.chat_ids)
        self._init_time = time.time()
        
        # 2-Way Command Listener State
        self._polling_thread = None
        self._stop_polling = threading.Event()
        self._last_update_id = 0
        self.state_provider: Optional[Callable[[], dict]] = None
        self.action_handler: Optional[Callable[[str, Any], Any]] = None

    def _parse_chat_ids(self):
        """Extracts individual chat IDs from comma/semicolon/newline separated string."""
        self.chat_ids = []
        if self.chat_id:
            raw_ids = [c.strip() for c in re.split(r"[,;\s]+", str(self.chat_id)) if c.strip()]
            self.chat_ids = list(dict.fromkeys(raw_ids))
        if not self.chat_ids and self.chat_id:
            self.chat_ids = [str(self.chat_id).strip()]

    def set_chat_ids(self, new_chat_id: str):
        self.chat_id = new_chat_id
        self._parse_chat_ids()
        self.is_active = bool(self.bot_token and self.chat_ids)

    def start_polling(self, state_provider: Optional[Callable[[], dict]] = None, action_handler: Optional[Callable[[str, Any], Any]] = None):
        """Starts background daemon thread to listen for incoming Telegram commands."""
        if not self.is_active or self._polling_thread is not None:
            return
        self.state_provider = state_provider
        self.action_handler = action_handler
        self._stop_polling.clear()
        self._polling_thread = threading.Thread(target=self._poll_loop, daemon=True, name="TelegramBotPolling")
        self._polling_thread.start()
        print(f"[TELEGRAM] 2-Way Interactive Command Listener STARTED for Chat IDs: {', '.join(self.chat_ids)}")

    def stop_polling(self):
        """Stops the polling loop."""
        if self._polling_thread:
            self._stop_polling.set()
            self._polling_thread = None

    def _poll_loop(self):
        """Continuous long-polling loop for Telegram updates."""
        while not self._stop_polling.is_set():
            try:
                url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates?offset={self._last_update_id + 1}&timeout=15"
                req = urllib.request.Request(url, headers={"User-Agent": "FlowdevFrame/1.0"})
                try:
                    import ssl
                    ctx = ssl._create_unverified_context()
                    resp = urllib.request.urlopen(req, timeout=20, context=ctx)
                except Exception:
                    resp = urllib.request.urlopen(req, timeout=20)

                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("ok"):
                        for item in data.get("result", []):
                            self._last_update_id = item["update_id"]
                            msg = item.get("message") or item.get("edited_message")
                            if msg:
                                self._handle_incoming_message(msg)
            except Exception:
                time.sleep(3)

    def _handle_incoming_message(self, msg: dict):
        chat = msg.get("chat", {})
        chat_id = str(chat.get("id", ""))
        chat_type = chat.get("type", "private")
        from_user = msg.get("from", {})
        user_id = str(from_user.get("id", chat_id))
        
        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            return

        cmd = text.split()[0].lower().split("@")[0]

        # Public Discovery Command: /myid or /id works in both private chat and groups!
        if cmd in ("/myid", "/id", "/groupid", "/whoami"):
            user_first = html.escape(from_user.get("first_name", "User"))
            user_name = f"@{from_user.get('username')}" if from_user.get("username") else "tidak ada"
            
            if chat_type in ("group", "supergroup"):
                grp_title = html.escape(chat.get("title", "Telegram Group"))
                reply = (
                    "🆔 <b>INFORMASI ID GRUP TELEGRAM</b>\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    f"👥 <b>Nama Grup:</b> {grp_title}\n"
                    f"📌 <b>GROUP CHAT ID:</b> <code>{chat_id}</code>\n"
                    f"👤 <b>Pengirim:</b> {user_first} (ID: <code>{user_id}</code>)\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    "💡 <i>Salin <b>GROUP CHAT ID</b> di atas (yang ada tanda minusnya) ke <code>TELEGRAM_CHAT_ID</code> di file <code>.env</code> jika ingin bot mengirim ke grup ini!</i>"
                )
            else:
                reply = (
                    "🆔 <b>INFORMASI AKUN TELEGRAM</b>\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    f"<b>Chat ID Anda:</b> <code>{chat_id}</code>\n"
                    f"<b>Nama:</b> {user_first}\n"
                    f"<b>Username:</b> {user_name}\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    "💡 <i>Gunakan Chat ID di atas untuk dimasukkan ke <code>TELEGRAM_CHAT_ID</code> di file <code>.env</code> server trading Anda.</i>"
                )
            self.send_message(reply, target_chat_id=chat_id)
            return

        # Strict security: Only respond to authorized chat_ids!
        sender_id = chat_id
        if self.chat_ids and sender_id not in self.chat_ids and user_id not in self.chat_ids:
            return

        if cmd in ("/start", "/help", "/menu"):
            self._cmd_help(target_chat_id=sender_id)
        elif cmd in ("/status", "/stats"):
            self._cmd_status(target_chat_id=sender_id)
        elif cmd in ("/balance", "/saldo"):
            self._cmd_balance(target_chat_id=sender_id)
        elif cmd in ("/signal", "/brain"):
            self._cmd_signal(target_chat_id=sender_id)
        elif cmd in ("/position", "/positions", "/pos"):
            self._cmd_position(target_chat_id=sender_id)
        elif cmd == "/arm":
            self._cmd_arm(True, target_chat_id=sender_id)
        elif cmd == "/disarm":
            self._cmd_arm(False, target_chat_id=sender_id)
        elif cmd == "/ping":
            self.send_message("🏓 <b>PONG!</b>\nServer FLOWDEV FRAME 24/7 Aktif & Responsif 🟢", target_chat_id=sender_id)

    def _cmd_help(self, target_chat_id: Optional[str] = None):
        msg = (
            "🦅 <b>FLOWDEV FRAME // 24/7 COMMAND CENTER</b>\n"
            "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            "Halo! Bot trading Anda aktif dan siap menerima remote commands:\n\n"
            "📊 /status - Status lengkap server, MT5 & model\n"
            "💰 /balance - Cek saldo kas, ekuitas & profit\n"
            "🎯 /signal - Snapshot prediksi Neural Brain M30\n"
            "📈 /position - Detail posisi trading yang sedang aktif\n"
            "🟢 /arm - Aktifkan eksekusi auto-trading\n"
            "🟡 /disarm - Nonaktifkan auto-trading (standby)\n"
            "🆔 /myid - Cek Chat ID akun Telegram Anda\n"
            "🏓 /ping - Cek koneksi server & latency\n"
            "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            "<i>Model: MOMENT-1 Large + Mamba + LightGBM</i>"
        )
        self.send_message(msg, target_chat_id=target_chat_id)

    def _cmd_status(self, target_chat_id: Optional[str] = None):
        if callable(self.state_provider):
            try:
                st = self.state_provider()
                armed = st.get("agent_armed", False)
                armed_str = "🟢 ARMED (Auto-Trading ON)" if armed else "🟡 STANDBY (Monitoring Only)"
                cash = st.get("cash", 0.0)
                equity = st.get("equity", 0.0)
                pos = st.get("open_position")
                pos_str = f"Aktif ({pos.get('direction')} {pos.get('lot')}L | PnL: ${pos.get('floating_pnl', 0.0):+.2f})" if pos else "Tidak ada (Flat)"
                mt5_acc = st.get("mt5_account", "N/A")
                mt5_srv = st.get("mt5_server", "N/A")
                last_p = st.get("last_bid", 0.0)
                p_str = f"${last_p:,.2f}" if last_p > 0 else "N/A"
                
                msg = (
                    "📊 <b>FLOWDEV FRAME // SYSTEM STATUS</b>\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    f"<b>Status Bot:</b> 🟢 ONLINE 24/7\n"
                    f"<b>Engine Mode:</b> {armed_str}\n"
                    f"<b>MT5 Account:</b> <code>#{mt5_acc} ({mt5_srv})</code>\n"
                    f"<b>Harga Gold:</b> <code>{p_str}</code>\n"
                    f"<b>Balance:</b> <code>${cash:,.2f} USD</code>\n"
                    f"<b>Equity:</b> <code>${equity:,.2f} USD</code>\n"
                    f"<b>Open Trade:</b> {pos_str}\n"
                    f"<b>Waktu:</b> <code>{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}</code>"
                )
                self.send_message(msg, target_chat_id=target_chat_id)
                return
            except Exception:
                pass
        
        self.send_message(
            "📊 <b>FLOWDEV FRAME // SYSTEM STATUS</b>\n"
            "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            "Status: 🟢 <b>ONLINE 24/7</b>\n"
            "Telegram Notifier aktif dan terhubung ke engine.",
            target_chat_id=target_chat_id
        )

    def _cmd_balance(self, target_chat_id: Optional[str] = None):
        if callable(self.state_provider):
            try:
                st = self.state_provider()
                cash = st.get("cash", 0.0)
                equity = st.get("equity", 0.0)
                init_cap = st.get("initial_capital", 250.0)
                profit = equity - init_cap
                pct = (profit / init_cap * 100) if init_cap > 0 else 0.0
                msg = (
                    "💰 <b>FLOWDEV FRAME // SALDO & EKUITAS</b>\n"
                    "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                    f"<b>Balance:</b> <code>${cash:,.2f} USD</code>\n"
                    f"<b>Equity:</b> <code>${equity:,.2f} USD</code>\n"
                    f"<b>Initial Capital:</b> <code>${init_cap:,.2f} USD</code>\n"
                    f"<b>Total Profit:</b> <code>{'+' if profit>=0 else ''}${profit:,.2f} ({pct:+.2f}%)</code>"
                )
                self.send_message(msg, target_chat_id=target_chat_id)
                return
            except Exception:
                pass
        self.send_message("💰 Informasi saldo tersedia saat engine terhubung ke broker MT5.", target_chat_id=target_chat_id)

    def _cmd_signal(self, target_chat_id: Optional[str] = None):
        if callable(self.state_provider):
            try:
                st = self.state_provider()
                telem = st.get("last_telemetry", {})
                if telem:
                    probs = telem.get("probs", [70.0, 15.0, 15.0])
                    p_h = float(probs[0]) if len(probs) > 0 else 0.0
                    p_b = float(probs[1]) if len(probs) > 1 else 0.0
                    p_s = float(probs[2]) if len(probs) > 2 else 0.0
                    act = telem.get("action", "HOLD")
                    conf = telem.get("conf", p_h)
                    m_bull = float(telem.get("mamba_bull_trap", 0.0))
                    m_bear = float(telem.get("mamba_bear_trap", 0.0))
                    
                    msg = (
                        "🎯 <b>FLOWDEV FRAME // NEURAL BRAIN SNAPSHOT</b>\n"
                        "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                        f"<b>Decision:</b> <code>{act} ({conf:.1f}%)</code>\n"
                        f"<code>HOLD: {p_h:4.1f}% | BUY: {p_b:4.1f}% | SELL: {p_s:4.1f}%</code>\n"
                        f"<code>Mamba Traps -> Bull: {m_bull:.1f}% | Bear: {m_bear:.1f}%</code>\n"
                        f"<b>SMI Momentum:</b> {telem.get('smi_desc', 'Neutral')}\n"
                        f"<b>Multi-Trend:</b> {telem.get('trend_desc', 'Sideways')}"
                    )
                    self.send_message(msg, target_chat_id=target_chat_id)
                    return
            except Exception:
                pass
        self.send_message("🎯 Snapshot sinyal Neural Brain sedang menunggu penutupan bar M30 berikutnya.", target_chat_id=target_chat_id)

    def _cmd_position(self, target_chat_id: Optional[str] = None):
        if callable(self.state_provider):
            try:
                st = self.state_provider()
                pos = st.get("open_position")
                if pos:
                    d = pos.get("direction")
                    lot = pos.get("lot", 0.01)
                    ep = pos.get("entry_price", 0.0)
                    sl = pos.get("current_sl", 0.0)
                    tp = pos.get("current_tp", 0.0)
                    fl = pos.get("floating_pnl", 0.0)
                    be = pos.get("be_activated", False)
                    be_str = "🛡️ LOCKED (BEP Active)" if be else "STANDBY"
                    msg = (
                        "📈 <b>FLOWDEV FRAME // POSISI TERBUKA</b>\n"
                        "<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
                        f"<b>Arah:</b> {'🟢 BUY' if d=='BUY' else '🔴 SELL'} ({lot:.2f} Lot)\n"
                        f"<b>Entry Price:</b> <code>${ep:.2f}</code>\n"
                        f"<b>Stop Loss:</b> <code>${sl:.2f}</code>\n"
                        f"<b>Take Profit:</b> <code>${tp:.2f}</code> (+2.7R)\n"
                        f"<b>Floating PnL:</b> <code>{'+' if fl>=0 else ''}${fl:.2f} USD</code>\n"
                        f"<b>Kinetic OMS:</b> {be_str}"
                    )
                    self.send_message(msg, target_chat_id=target_chat_id)
                    return
                else:
                    self.send_message("📈 <b>POSISI TERBUKA:</b> Tidak ada posisi aktif saat ini (Flat / Standby).", target_chat_id=target_chat_id)
                    return
            except Exception:
                pass
        self.send_message("📈 Tidak ada posisi aktif yang terdeteksi.", target_chat_id=target_chat_id)

    def _cmd_arm(self, armed: bool, target_chat_id: Optional[str] = None):
        if callable(self.action_handler):
            try:
                self.action_handler("set_armed", armed)
                status = "🟢 <b>AUTO-TRADING DIAKTIFKAN (ARMED)</b>\nBot akan otomatis mengeksekusi order saat ada sinyal valid." if armed else "🟡 <b>AUTO-TRADING DINONAKTIFKAN (STANDBY)</b>\nBot hanya memantau sinyal tanpa mengeksekusi order."
                self.send_message(status, target_chat_id=target_chat_id)
                return
            except Exception as e:
                self.send_message(f"⚠️ Gagal mengubah mode: {e}", target_chat_id=target_chat_id)
                return
        self.send_message(f"Status Auto-Trading disetel ke: {'ARMED' if armed else 'STANDBY'}", target_chat_id=target_chat_id)

    def send_trade_alert(self, action: str, data: Dict[str, Any]):
        """Unified compatibility dispatch for cloud & local traders."""
        try:
            if action.upper() == 'OPEN':
                self.notify_order_opened(data, data.get("balance", 0.0))
            elif action.upper() == 'CLOSE':
                self.notify_order_closed(data, {})
        except Exception:
            pass

    def _send_to_single_chat(self, cid: str, text: str) -> bool:
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        try:
            data = urllib.parse.urlencode({
                "chat_id": cid,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": "true"
            }).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "FlowdevFrame/1.0"})
            try:
                import ssl
                ctx = ssl._create_unverified_context()
                resp = urllib.request.urlopen(req, timeout=15, context=ctx)
            except Exception:
                resp = urllib.request.urlopen(req, timeout=15)

            ok = (resp.status == 200)
            if ok:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM OK] Alert delivered to Chat #{cid}")
            return ok
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM FAIL] HTTP {e.code}: {e.reason} - {err_body}")
            # Robust Fallback: If Telegram rejected due to HTML parse entity error (HTTP 400), strip HTML and retry as plain text!
            if e.code == 400:
                try:
                    clean_text = re.sub(r"<[^>]+>", "", text)
                    data_fb = urllib.parse.urlencode({
                        "chat_id": cid,
                        "text": clean_text,
                        "disable_web_page_preview": "true"
                    }).encode("utf-8")
                    req_fb = urllib.request.Request(url, data=data_fb, headers={"User-Agent": "FlowdevFrame/1.0"})
                    try:
                        import ssl
                        ctx = ssl._create_unverified_context()
                        resp_fb = urllib.request.urlopen(req_fb, timeout=15, context=ctx)
                    except Exception:
                        resp_fb = urllib.request.urlopen(req_fb, timeout=15)
                    if resp_fb.status == 200:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM OK] Alert delivered to Chat #{cid} via Plain-Text Fallback!")
                        return True
                except Exception as fb_err:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM FAIL] Plain-text fallback failed: {fb_err}")
            return False
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [TELEGRAM FAIL] Error sending to Telegram #{cid}: {e}")
            return False

    def send_message(self, text: str, target_chat_id: Optional[str] = None) -> bool:
        if not self.is_active:
            print("[TELEGRAM] Notifier inactive (missing bot token or chat ID)")
            return False

        if target_chat_id:
            return self._send_to_single_chat(str(target_chat_id), text)

        # Broadcast to all registered chat IDs
        destinations = self.chat_ids if self.chat_ids else ([str(self.chat_id)] if self.chat_id else [])
        if not destinations:
            return False

        overall_ok = False
        for cid in destinations:
            if cid:
                if self._send_to_single_chat(str(cid), text):
                    overall_ok = True
        return overall_ok

    def notify_order_opened(self, pos: Dict[str, Any], balance: float):
        d_emoji = "🟢 BUY" if pos.get("direction") == "BUY" else "🔴 SELL"
        msg = (
            f"🦅 <b>FLOWDEV FRAME // NEW TRADE OPENED</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Direction:</b> {d_emoji}\n"
            f"<b>Pair:</b> XAU/USD (Gold Spot M30)\n"
            f"<b>Lot Size:</b> <code>{pos.get('lot', 0.01):.2f} Lot</code>\n"
            f"<b>Entry Price:</b> <code>${pos.get('entry_price', 0.0):.2f}</code>\n"
            f"<b>Initial SL:</b> <code>${pos.get('current_sl', 0.0):.2f}</code> (Risk: ${pos.get('sl_dist', 0.0):.2f})\n"
            f"<b>Take Profit:</b> <code>${pos.get('current_tp', 0.0):.2f}</code> (+2.7R)\n"
            f"<b>Current Balance:</b> <code>${balance:,.2f} USD</code>\n"
            f"<b>Time:</b> {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}"
        )
        self.send_message(msg)

    def notify_oms_event(self, stage_name: str, details: str, new_sl: float):
        msg = (
            f"⚡ <b>KINETIC OMS ESCALATION</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Stage:</b> {stage_name}\n"
            f"<b>Event:</b> {details}\n"
            f"<b>New Locked SL:</b> <code>${new_sl:.2f}</code>\n"
            f"<b>Protection Status:</b> ACTIVE 🛡️"
        )
        self.send_message(msg)

    def notify_order_closed(self, trade: Dict[str, Any], stats: Dict[str, Any]):
        pnl = trade.get("net_pnl", 0.0)
        res_emoji = "💰 PROFIT" if pnl >= 0 else "🔻 LOSS"
        msg = (
            f"🏁 <b>TRADE CLOSED [{res_emoji}]</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Direction:</b> {trade.get('direction')} ({trade.get('lot', 0.01):.2f} Lot)\n"
            f"<b>Exit Price:</b> <code>${trade.get('exit_price', 0.0):.2f}</code>\n"
            f"<b>Net PnL:</b> <code>{'+' if pnl>=0 else ''}${pnl:.2f} USD</code>\n"
            f"<b>Exit Reason:</b> {trade.get('exit_reason', 'Closed')}\n"
            f"<b>Bars Held:</b> {trade.get('bars_held', 1)} bars ({trade.get('bars_held', 1)*0.5:.1f} hrs)\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>New Balance:</b> <code>${stats.get('cash', 0.0):,.2f} USD</code>\n"
            f"<b>Win Rate:</b> {stats.get('win_rate', 0.0):.1f}% ({stats.get('wins', 0)}W / {stats.get('losses', 0)}L)\n"
            f"<b>Total Return:</b> {stats.get('return_pct', 0.0):+.2f}%"
        )
        self.send_message(msg)

    def test_connection(self) -> tuple:
        """Sends a test ping to verify bot_token and chat_id are valid."""
        if not self.bot_token or not (self.chat_id or self.chat_ids):
            return False, "Token atau Chat ID belum diisi!"
        n_accs = len(self.chat_ids)
        msg = (
            "🦅 <b>FLOWDEV FRAME // TELEGRAM BOT CONNECTED</b>\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "Status: 🟢 <b>ONLINE & ACTIVE</b>\n"
            f"Jumlah Akun Terdaftar: <code>{n_accs} Akun/Grup</code>\n"
            "Peringatan Real-Time Neural Signal (Conf > 40.0%) siap otomatis dikirim ke smartphone Anda!\n"
            f"Waktu: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
        )
        ok = self.send_message(msg)
        return (True, f"Berhasil terhubung ke {n_accs} akun/grup Telegram!") if ok else (False, "Gagal kirim! Periksa Bot Token & Chat ID.")

    @staticmethod
    def _format_bar(pct: float, total_blocks: int = 10) -> str:
        """Renders exact visual progress bar meter matching FRAME HUD."""
        filled = int(round((pct / 100.0) * total_blocks))
        filled = max(0, min(total_blocks, filled))
        return "▓" * filled + "░" * (total_blocks - filled)

    def notify_neural_signal(self, telemetry: Dict[str, Any], current_price: float = 0.0, min_conf: float = 40.0) -> bool:
        """
        Sends rich Telegram alert matching the EXACT visual design of FRAME Neural HUD card.
        STRICT RULE: ONLY fires when ML detects BUY or SELL with confidence > 40.0%.
        """
        # Gate 1: Reject signals if system is in warmup phase or initial startup window
        if (time.time() - getattr(self, "_init_time", 0.0)) < 3.0:
            return False

        if telemetry.get("is_warming_up", False) or "WARM" in str(telemetry.get("action", "")):
            return False

        if "prob_buy" in telemetry and "prob_sell" in telemetry:
            p_hold = float(telemetry.get("prob_hold", 70.0))
            p_buy = float(telemetry.get("prob_buy", 15.0))
            p_sell = float(telemetry.get("prob_sell", 15.0))
        else:
            probs = telemetry.get("probs", [70.0, 15.0, 15.0])
            if len(probs) == 5:
                p_hold = round(float(probs[0]), 1)
                p_buy = round(float(probs[1]) + float(probs[2]), 1)
                p_sell = round(float(probs[3]) + float(probs[4]), 1)
            elif len(probs) >= 3:
                p_hold = float(probs[0])
                p_buy = float(probs[1])
                p_sell = float(probs[2])
            else:
                p_hold, p_buy, p_sell = 70.0, 15.0, 15.0

        # Gate 2: Directional dominance threshold (> 40.0%)
        is_buy = (p_buy > min_conf and p_buy > p_sell)
        is_sell = (p_sell > min_conf and p_sell > p_buy)
        if not (is_buy or is_sell):
            return False

        if is_buy:
            conf = p_buy
            box_header = f"🟢 BUY (+2.7R)  CONF: {conf:.1f}%"
            star_buy = " ⭐"
            star_sell = ""
        else:
            conf = p_sell
            box_header = f"🔴 SELL (-2.7R) CONF: {conf:.1f}%"
            star_buy = ""
            star_sell = " ⭐"

        m_bull = float(telemetry.get("mamba_bull_trap", 0.0))
        m_bear = float(telemetry.get("mamba_bear_trap", 0.0))
        bull_tag = "[SAFE]" if m_bull < 25.0 else "[TRAP]"
        bear_tag = "[SAFE]" if m_bear < 25.0 else "[TRAP]"

        atr = float(telemetry.get("atr", 9.12))
        sl_pips = float(telemetry.get("sl_dist", 13.68))
        smi = html.escape(str(telemetry.get("smi_desc", "Neutral (0.0)")))
        ma = html.escape(str(telemetry.get("ma_cross_desc", "Flat (0.0x ATR)")))
        trend = html.escape(str(telemetry.get("trend_desc", "Neutral / Sideways")))
        ob = html.escape(str(telemetry.get("ob_desc", "Equilibrium")))

        p_str = f"${current_price:,.2f}" if current_price > 0 else "Live Market"

        # Gate & Execution status display
        gate_status = telemetry.get("gate_status", "")
        gate_reason = telemetry.get("gate_reason", "")
        if not gate_status:
            if telemetry.get("mamba_blocked"):
                m_trap_val = m_bull if is_buy else m_bear
                gate_status = f"🛡️ BLOCKED: Mamba Trap Risk ({m_trap_val:.1f}% >= 35%)"
                gate_reason = "Order prevented by Mamba SSM to avoid extreme exhaustion entry"
            else:
                gate_status = "🟢 ACTIVE MONITORING (Signal Evaluated)"

        gate_section = (
            f"<b>4. EXECUTION & SAFETY GATES</b>\n"
            f"<code>• Status: {html.escape(str(gate_status))}</code>\n"
        )
        if gate_reason:
            gate_section += f"<code>• Reason: {html.escape(str(gate_reason))}</code>\n"

        msg = (
            f"🦅 <b>FLOWDEV FRAME // 24/7 NEURAL SIGNAL</b>\n"
            f"<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            f"<b>2. ML/DL PREDICTION (RAW BRAIN)</b>\n"
            f"<code>┌────────────────────────────┐\n"
            f"│ {box_header:<26} │\n"
            f"└────────────────────────────┘</code>\n"
            f"<code>HOLD (NEUTRAL) {self._format_bar(p_hold)} {p_hold:4.1f}%\n"
            f"BUY  (+2.7R)   {self._format_bar(p_buy)} {p_buy:4.1f}%{star_buy}\n"
            f"SELL (-2.7R)   {self._format_bar(p_sell)} {p_sell:4.1f}%{star_sell}</code>\n"
            f"\n"
            f"<code>┌──────────────┬─────────────┐\n"
            f"│MAMBA BULL TRP│MAMBA BEAR TR│\n"
            f"│{m_bull:4.1f}% {bull_tag:<7}│{m_bear:4.1f}% {bear_tag:<6}│\n"
            f"└──────────────┴─────────────┘</code>\n"
            f"<code>ATR: ${atr:.2f} • SL: {sl_pips:.2f}p • TP: +2.7R</code>\n"
            f"\n"
            f"<b>3. ML FEATURE WEIGHTS & SMC STRUCTURE</b>\n"
            f"<code>• SMI Momentum : {smi}\n"
            f"• MA Cross(9x21): {ma}\n"
            f"• Multi-Trend  : {trend}\n"
            f"• Order Block  : {ob}</code>\n"
            f"<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            f"{gate_section}"
            f"<code>━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━</code>\n"
            f"📍 <b>Price:</b> <code>{p_str} (XAU/USD M30)</code>\n"
            f"⏰ <b>Time:</b> <code>{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}</code>"
        )
        return self.send_message(msg)
