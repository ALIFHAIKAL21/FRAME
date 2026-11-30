"""
FLOWDEV FRAME - MetaTrader 5 (MT5) Real-Time Order Dispatcher & Tick Bridge
Institutional-grade execution protocol for XAU/USD (Gold) M30 quantitative trading.
Handles direct market execution, filling mode negotiation, slippage guard,
dynamic Kinetic OMS SL/TP modification, position closures, and real-time tick streaming.
"""

import time, logging
from typing import Optional, Dict, Any, Tuple, List
from datetime import datetime, timezone

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

logger = logging.getLogger("MT5Dispatcher")

# -------------------------------------------------------------
# Official MT5 Retcodes Translation Map
# -------------------------------------------------------------
MT5_RETCODE_DESCRIPTIONS = {
    10004: ("TRADE_RETCODE_REQUOTE", "Requote received during order execution"),
    10006: ("TRADE_RETCODE_REJECT", "Order rejected by broker server"),
    10007: ("TRADE_RETCODE_CANCEL", "Order canceled by trader or broker"),
    10008: ("TRADE_RETCODE_PLACED", "Order placed on exchange book"),
    10009: ("TRADE_RETCODE_DONE", "Request completed successfully (Filled)"),
    10010: ("TRADE_RETCODE_DONE_PARTIAL", "Request executed partially"),
    10011: ("TRADE_RETCODE_ERROR", "Order execution error"),
    10012: ("TRADE_RETCODE_TIMEOUT", "Request canceled due to timeout"),
    10013: ("TRADE_RETCODE_INVALID", "Invalid trade request parameters"),
    10014: ("TRADE_RETCODE_INVALID_VOLUME", "Invalid order volume / lot size"),
    10015: ("TRADE_RETCODE_INVALID_PRICE", "Invalid order price"),
    10016: ("TRADE_RETCODE_INVALID_STOPS", "Invalid Stop Loss or Take Profit distance"),
    10017: ("TRADE_RETCODE_TRADE_DISABLED", "Trading disabled by broker"),
    10018: ("TRADE_RETCODE_MARKET_CLOSED", "Market is currently closed"),
    10019: ("TRADE_RETCODE_NO_MONEY", "Insufficient margin to open order"),
    10020: ("TRADE_RETCODE_PRICE_CHANGED", "Prices changed during execution"),
    10021: ("TRADE_RETCODE_PRICE_OFF", "No quotes available to process order"),
    10022: ("TRADE_RETCODE_INVALID_EXPIRATION", "Invalid order expiration date"),
    10023: ("TRADE_RETCODE_ORDER_CHANGED", "Order state changed"),
    10024: ("TRADE_RETCODE_TOO_MANY_REQUESTS", "Too frequent requests sent to server"),
    10025: ("TRADE_RETCODE_NO_CHANGES", "No changes made to position parameters"),
    10026: ("TRADE_RETCODE_SERVER_DISABLES_AT", "Autotrading disabled by server"),
    10027: ("TRADE_RETCODE_CLIENT_DISABLES_AT", "Autotrading disabled by client terminal"),
    10028: ("TRADE_RETCODE_LOCKED", "Trade request locked by another thread"),
    10029: ("TRADE_RETCODE_FROZEN", "Order or position is frozen"),
    10030: ("TRADE_RETCODE_INVALID_FILL", "Unsupported order filling type (IOC/FOK/Return)"),
    10031: ("TRADE_RETCODE_CONNECTION", "No active connection to broker trade server"),
    10032: ("TRADE_RETCODE_ONLY_REAL", "Operation allowed only for live accounts"),
    10033: ("TRADE_RETCODE_LIMIT_ORDERS", "Number of pending orders reached maximum limit"),
    10034: ("TRADE_RETCODE_LIMIT_VOLUME", "Volume of orders reached maximum limit"),
    10035: ("TRADE_RETCODE_POSITION_CLOSED", "Position is already closed"),
}


class MT5OrderDispatcher:
    """
    Dedicated Institutional Order Dispatcher and Real-Time Tick Bridge
    Directly interfaces with MetaTrader 5 native IPC API for 100% XAU/USD trading.
    """

    def __init__(self, default_symbol: str = "XAUUSD", magic_number: int = 20261008):
        self.default_symbol = default_symbol
        self.magic_number = magic_number
        self.active_symbol = default_symbol
        self._is_connected = False
        self.last_account_info: Dict[str, Any] = {}
        self.last_terminal_info: Dict[str, Any] = {}
        self.symbol_specs_cache: Dict[str, Any] = {}

    @property
    def is_available(self) -> bool:
        """Returns True if the MetaTrader5 Python package is installed."""
        return HAS_MT5

    def is_connected(self) -> bool:
        """Checks if terminal is currently connected to broker trade server."""
        if not HAS_MT5 or not self._is_connected:
            return False
        try:
            term = mt5.terminal_info()
            if term is not None:
                is_conn = bool(getattr(term, "connected", False))
                self._is_connected = is_conn
                return is_conn
            self._is_connected = False
            return False
        except Exception:
            self._is_connected = False
            return False

    # -------------------------------------------------------------
    # 1. Connection & Authentication Gateway
    # -------------------------------------------------------------
    def connect(
        self,
        account: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        path: Optional[str] = None,
        timeout: int = 5000
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Connects and authenticates to MetaTrader 5 terminal.
        Returns: (success: bool, message: str, account_info: dict)
        """
        if not HAS_MT5:
            return False, "MetaTrader5 Python library is not installed in current environment.", {}

        try:
            # 1. Initialize terminal connection (passing explicit login credentials if provided)
            init_kwargs = {"timeout": timeout}
            if path:
                init_kwargs["path"] = path
            if account:
                init_kwargs["login"] = int(account)
            if password:
                init_kwargs["password"] = str(password)
            if server:
                init_kwargs["server"] = str(server)

            init_ok = mt5.initialize(**init_kwargs)
            if not init_ok:
                # Fallback: try clean terminal initialize, then explicit mt5.login
                fallback_kwargs = {"timeout": timeout}
                if path:
                    fallback_kwargs["path"] = path
                if not mt5.initialize(**fallback_kwargs):
                    err = mt5.last_error()
                    return False, f"MT5 initialize failed: {err}", {}

                if account and password and server:
                    login_success = mt5.login(login=int(account), password=str(password), server=str(server))
                    if not login_success:
                        err = mt5.last_error()
                        return False, f"MT5 login failed for account {account} on server {server}: {err}", {}
                elif account and server:
                    login_success = mt5.login(login=int(account), server=str(server))
                    if not login_success:
                        err = mt5.last_error()
                        return False, f"MT5 login failed for account {account} on server {server}: {err}", {}

            # Ensure active account matches requested account if specified
            acc_check = mt5.account_info()
            if acc_check and account and int(account) != getattr(acc_check, "login", 0):
                if password and server:
                    mt5.login(login=int(account), password=str(password), server=str(server))
                elif server:
                    mt5.login(login=int(account), server=str(server))

            # 3. Retrieve terminal and account parameters
            term = mt5.terminal_info()
            acc = mt5.account_info()
            if acc is None:
                err = mt5.last_error()
                return False, f"Failed to retrieve account info from MT5: {err}", {}

            self._is_connected = True
            ping_ms = getattr(term, "ping_last", 18) // 1000 if term else 18
            self.last_terminal_info = {
                "name": getattr(term, "name", "MetaTrader 5"),
                "build": getattr(term, "build", 0),
                "connected": getattr(term, "connected", True),
                "trade_allowed": getattr(term, "trade_allowed", True),
                "ping_ms": max(2, ping_ms)
            }

            self.last_account_info = {
                "login": getattr(acc, "login", 0),
                "name": getattr(acc, "name", ""),
                "server": getattr(acc, "server", ""),
                "currency": getattr(acc, "currency", "USD"),
                "leverage": getattr(acc, "leverage", 100),
                "balance": float(getattr(acc, "balance", 0.0)),
                "equity": float(getattr(acc, "equity", 0.0)),
                "margin": float(getattr(acc, "margin", 0.0)),
                "margin_free": float(getattr(acc, "margin_free", 0.0)),
                "trade_allowed": getattr(acc, "trade_allowed", True),
                "trade_expert": getattr(acc, "trade_expert", True),
            }

            # 4. Resolve exact XAU/USD symbol name on broker
            matched_sym = self.find_gold_symbol()
            if matched_sym:
                self.active_symbol = matched_sym
                self.get_symbol_specs(matched_sym)

            msg = (
                f"MT5 Connected | Acc: {self.last_account_info['login']} ({self.last_account_info['server']}) | "
                f"Balance: ${self.last_account_info['balance']:,.2f} | Symbol: {self.active_symbol} | Ping: {ping_ms}ms"
            )
            return True, msg, self.last_account_info

        except Exception as e:
            self._is_connected = False
            return False, f"MT5 connection exception: {e}", {}

    def disconnect(self):
        """Cleanly disconnects from MT5 terminal."""
        if HAS_MT5 and self._is_connected:
            try:
                mt5.shutdown()
            except Exception:
                pass
        self._is_connected = False

    def find_gold_symbol(self) -> Optional[str]:
        """Resolves broker-specific Gold symbol name (e.g. XAUUSD, GOLD, XAUUSD.m)."""
        if not HAS_MT5:
            return self.default_symbol

        candidates = [self.default_symbol, "XAUUSD", "GOLD", "XAUUSD.m", "XAUUSDm", "XAUUSD_i", "XAUUSD.a", "XAUUSD.r"]
        for cand in candidates:
            s = mt5.symbol_info(cand)
            if s is not None:
                if not s.visible:
                    mt5.symbol_select(cand, True)
                return cand

        # Fallback search across symbol catalogue
        symbols = mt5.symbols_get()
        if symbols:
            for s in symbols:
                if "XAU" in s.name.upper() or "GOLD" in s.name.upper():
                    if not s.visible:
                        mt5.symbol_select(s.name, True)
                    return s.name
        return "XAUUSD"

    # -------------------------------------------------------------
    # 2. Market Specs & Real-Time Tick Bridge
    # -------------------------------------------------------------
    def get_symbol_specs(self, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Retrieves exact broker contract specifications for precise lot and price calculations."""
        sym = symbol or self.active_symbol
        if not HAS_MT5:
            return {
                "symbol": sym, "digits": 2, "point": 0.01,
                "volume_min": 0.01, "volume_max": 100.0, "volume_step": 0.01,
                "contract_size": 100.0, "stops_level": 0, "filling_mode": 1
            }

        s_info = mt5.symbol_info(sym)
        if s_info is None:
            return None

        specs = {
            "symbol": sym,
            "digits": int(s_info.digits),
            "point": float(s_info.point),
            "volume_min": float(s_info.volume_min),
            "volume_max": float(s_info.volume_max),
            "volume_step": float(s_info.volume_step),
            "contract_size": float(s_info.trade_contract_size),
            "stops_level": int(s_info.trade_stops_level),
            "freeze_level": int(s_info.trade_freeze_level),
            "filling_mode": int(s_info.filling_mode),
            "tick_value": float(s_info.trade_tick_value),
            "spread": int(s_info.spread)
        }
        self.symbol_specs_cache[sym] = specs
        return specs

    def get_live_tick(self, symbol: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Sub-millisecond real-time tick streamer from MT5."""
        sym = symbol or self.active_symbol
        if not HAS_MT5:
            return None

        t0 = time.perf_counter()
        t = mt5.symbol_info_tick(sym)
        if t is None or t.bid <= 0:
            return None

        bid = float(t.bid)
        ask = float(t.ask)
        spread = round(ask - bid, 2)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "symbol": sym,
            "bid": bid,
            "ask": ask,
            "spread": spread,
            "time": int(t.time),
            "time_msc": int(getattr(t, "time_msc", int(t.time * 1000))),
            "latency_ms": latency_ms,
            "source": "MT5 NATIVE IPC"
        }

    # -------------------------------------------------------------
    # 3. Order Dispatcher Protocol (Execution Engine)
    # -------------------------------------------------------------
    def normalize_lot(self, lot: float, symbol: Optional[str] = None) -> float:
        """Quantizes order volume to broker step and bounds between min and max volume."""
        sym = symbol or self.active_symbol
        specs = self.symbol_specs_cache.get(sym) or self.get_symbol_specs(sym) or {}
        step = specs.get("volume_step", 0.01)
        min_v = specs.get("volume_min", 0.01)
        max_v = specs.get("volume_max", 100.0)

        steps = round(lot / step)
        quantized = round(steps * step, 2)
        return max(min_v, min(max_v, quantized))

    def normalize_price(self, price: float, symbol: Optional[str] = None) -> float:
        """Rounds price to symbol digits."""
        sym = symbol or self.active_symbol
        specs = self.symbol_specs_cache.get(sym) or self.get_symbol_specs(sym) or {}
        digits = specs.get("digits", 2)
        return round(float(price), digits)

    def _determine_filling_candidates(self, symbol: Optional[str] = None) -> List[int]:
        """
        Determines ordered list of valid MT5 filling modes to prevent TRADE_RETCODE_INVALID_FILL.
        Priority: Broker bitmask preference -> IOC -> FOK -> RETURN.
        """
        sym = symbol or self.active_symbol
        specs = self.symbol_specs_cache.get(sym) or self.get_symbol_specs(sym) or {}
        filling_bitmask = specs.get("filling_mode", 0)

        candidates = []
        # Bit 1 (2) = IOC, Bit 0 (1) = FOK
        if filling_bitmask & 2:
            candidates.append(mt5.ORDER_FILLING_IOC)
        if filling_bitmask & 1:
            candidates.append(mt5.ORDER_FILLING_FOK)
        candidates.append(mt5.ORDER_FILLING_RETURN)

        # Ensure all standard filling modes are in candidate list as fallback
        for fm in [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_RETURN]:
            if fm not in candidates:
                candidates.append(fm)
        return candidates

    def dispatch_market_order(
        self,
        direction: str,
        symbol: Optional[str] = None,
        volume: float = 0.01,
        sl: float = 0.0,
        tp: float = 0.0,
        deviation: int = 25,
        magic: Optional[int] = None,
        comment: str = "FLOWDEV_M4"
    ) -> Dict[str, Any]:
        """
        Dispatches real MT5 market order with strict price validation,
        slippage tolerance, filling mode auto-negotiation, and retcode auditing.
        """
        if not HAS_MT5:
            return {"success": False, "error": "MT5 library not installed."}
        if not self.is_connected():
            return {"success": False, "error": "MT5 terminal not connected to broker server."}

        sym = symbol or self.active_symbol
        dir_clean = direction.upper().strip()
        if dir_clean not in ["BUY", "SELL"]:
            return {"success": False, "error": f"Invalid order direction: {direction}"}

        # 1. Fetch latest real market tick
        tick = self.get_live_tick(sym)
        if tick is None:
            return {"success": False, "error": f"Failed to get live market tick for {sym}"}

        exec_price = tick["ask"] if dir_clean == "BUY" else tick["bid"]
        norm_volume = self.normalize_lot(volume, sym)
        norm_sl = self.normalize_price(sl, sym) if sl > 0 else 0.0
        norm_tp = self.normalize_price(tp, sym) if tp > 0 else 0.0
        order_type = mt5.ORDER_TYPE_BUY if dir_clean == "BUY" else mt5.ORDER_TYPE_SELL
        mg = magic or self.magic_number

        filling_candidates = self._determine_filling_candidates(sym)
        last_result = None

        t0 = time.perf_counter()
        # 2. Execute order with self-healing filling mode traversal
        for filling_mode in filling_candidates:
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": sym,
                "volume": float(norm_volume),
                "type": order_type,
                "price": float(exec_price),
                "sl": float(norm_sl),
                "tp": float(norm_tp),
                "deviation": int(deviation),
                "magic": int(mg),
                "comment": str(comment[:31]),  # MT5 comments max 31 chars
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling_mode
            }

            # Pre-check request if available
            check = mt5.order_check(request)
            if check is not None and getattr(check, "retcode", 0) != 0:
                rc = check.retcode
                # If invalid filling, try next mode immediately
                if rc == 10030:  # TRADE_RETCODE_INVALID_FILL
                    continue

            # Send order
            res = mt5.order_send(request)
            last_result = res
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            if res is not None:
                if res.retcode == mt5.TRADE_RETCODE_DONE:
                    return {
                        "success": True,
                        "ticket": int(getattr(res, "order", 0)),
                        "deal": int(getattr(res, "deal", 0)),
                        "symbol": sym,
                        "direction": dir_clean,
                        "volume": float(getattr(res, "volume", norm_volume)),
                        "price": float(getattr(res, "price", exec_price)),
                        "sl": float(norm_sl),
                        "tp": float(norm_tp),
                        "comment": str(comment),
                        "retcode": int(res.retcode),
                        "retcode_str": "TRADE_RETCODE_DONE",
                        "latency_ms": latency_ms,
                        "timestamp": datetime.now(timezone.utc).isoformat()
                    }
                elif res.retcode == 10030:  # Invalid fill, continue loop
                    continue
                else:
                    # Other broker error (e.g. no money, market closed)
                    ret_name, ret_desc = MT5_RETCODE_DESCRIPTIONS.get(res.retcode, ("UNKNOWN", "Unknown MT5 error"))
                    return {
                        "success": False,
                        "error": f"MT5 Rejected: {ret_name} ({res.retcode}) - {ret_desc}",
                        "retcode": int(res.retcode),
                        "retcode_str": ret_name,
                        "comment": getattr(res, "comment", "")
                    }

        # If all filling modes failed
        ret_code = getattr(last_result, "retcode", -1) if last_result else -1
        ret_name, ret_desc = MT5_RETCODE_DESCRIPTIONS.get(ret_code, ("FAILED", "Order execution failed across all filling modes"))
        return {
            "success": False,
            "error": f"MT5 Order Send Failed: {ret_name} - {ret_desc}",
            "retcode": ret_code
        }

    # -------------------------------------------------------------
    # 4. Kinetic OMS Order Modification Protocol
    # -------------------------------------------------------------
    def modify_position_sltp(
        self,
        ticket: int,
        symbol: Optional[str] = None,
        new_sl: float = 0.0,
        current_tp: float = 0.0
    ) -> Dict[str, Any]:
        """
        Modifies real protective Stop Loss and Take Profit on MT5 broker server.
        Used by 4-Stage Kinetic OMS (Micro-BE, Ratchet, Trailing Stop, Stale Decay).
        """
        if not HAS_MT5:
            return {"success": False, "error": "MT5 library not installed."}
        if not self.is_connected():
            return {"success": False, "error": "MT5 terminal not connected."}

        sym = symbol or self.active_symbol
        norm_sl = self.normalize_price(new_sl, sym) if new_sl > 0 else 0.0
        norm_tp = self.normalize_price(current_tp, sym) if current_tp > 0 else 0.0

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": int(ticket),
            "symbol": sym,
            "sl": float(norm_sl),
            "tp": float(norm_tp)
        }

        t0 = time.perf_counter()
        res = mt5.order_send(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
            return {
                "success": True,
                "ticket": ticket,
                "sl": norm_sl,
                "tp": norm_tp,
                "latency_ms": latency_ms,
                "retcode": int(res.retcode),
                "retcode_str": "TRADE_RETCODE_DONE"
            }
        
        ret_code = getattr(res, "retcode", -1) if res else -1
        ret_name, ret_desc = MT5_RETCODE_DESCRIPTIONS.get(ret_code, ("FAILED", "SL/TP Modification rejected"))
        return {
            "success": False,
            "ticket": ticket,
            "error": f"{ret_name} ({ret_code}): {ret_desc}",
            "retcode": ret_code
        }

    # -------------------------------------------------------------
    # 5. Position Closure Protocol
    # -------------------------------------------------------------
    def close_position(
        self,
        ticket: int,
        symbol: Optional[str] = None,
        deviation: int = 25,
        comment: str = "FLOWDEV_CLOSE"
    ) -> Dict[str, Any]:
        """
        Closes an open position on the MT5 broker server by dispatching
        an opposite market deal referencing the position ticket.
        """
        if not HAS_MT5:
            return {"success": False, "error": "MT5 library not installed."}
        if not self.is_connected():
            return {"success": False, "error": "MT5 terminal not connected."}

        # 1. Fetch active position details
        positions = mt5.positions_get(ticket=int(ticket))
        if not positions or len(positions) == 0:
            # Check history deals: position may have already been closed by server-side SL/TP
            deals = self.get_closed_deals_history(ticket=ticket)
            if deals:
                last_deal = deals[-1]
                return {
                    "success": True,
                    "ticket": ticket,
                    "exit_price": float(last_deal.get("price", 0.0)),
                    "net_pnl": float(last_deal.get("profit", 0.0)),
                    "already_closed": True,
                    "comment": "Server-side hit (SL/TP closed by broker)"
                }
            return {"success": False, "error": f"Position ticket #{ticket} not found in MT5."}

        pos = positions[0]
        sym = pos.symbol
        pos_vol = float(pos.volume)
        pos_type = pos.type

        # 2. Opposite direction to close
        close_type = mt5.ORDER_TYPE_SELL if pos_type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        tick = self.get_live_tick(sym)
        if tick is None:
            return {"success": False, "error": f"Failed to get live tick to close #{ticket}"}

        close_price = tick["bid"] if close_type == mt5.ORDER_TYPE_SELL else tick["ask"]
        filling_candidates = self._determine_filling_candidates(sym)
        last_res = None

        t0 = time.perf_counter()
        for fm in filling_candidates:
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": int(ticket),
                "symbol": sym,
                "volume": pos_vol,
                "type": close_type,
                "price": float(close_price),
                "deviation": int(deviation),
                "magic": int(pos.magic),
                "comment": str(comment[:31]),
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": fm
            }
            res = mt5.order_send(request)
            last_res = res
            if res is not None:
                if res.retcode == mt5.TRADE_RETCODE_DONE:
                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    return {
                        "success": True,
                        "ticket": ticket,
                        "deal": int(getattr(res, "deal", 0)),
                        "exit_price": float(getattr(res, "price", close_price)),
                        "volume": float(getattr(res, "volume", pos_vol)),
                        "net_pnl": float(getattr(pos, "profit", 0.0)),
                        "latency_ms": latency_ms,
                        "retcode_str": "TRADE_RETCODE_DONE"
                    }
                elif res.retcode == 10030:
                    continue
                else:
                    break

        ret_code = getattr(last_res, "retcode", -1) if last_res else -1
        ret_name, ret_desc = MT5_RETCODE_DESCRIPTIONS.get(ret_code, ("FAILED", "Position closure failed"))
        return {
            "success": False,
            "ticket": ticket,
            "error": f"Closure Failed: {ret_name} ({ret_code}) - {ret_desc}",
            "retcode": ret_code
        }

    # -------------------------------------------------------------
    # 6. Audit & History Synchronization
    # -------------------------------------------------------------
    def get_open_positions(self, symbol: Optional[str] = None, magic: Optional[int] = None) -> List[Dict[str, Any]]:
        """Queries currently open positions in MT5."""
        if not HAS_MT5 or not self.is_connected():
            return []

        sym = symbol or self.active_symbol
        positions = mt5.positions_get(symbol=sym)
        if positions is None:
            return []

        mg = magic or self.magic_number
        result = []
        for p in positions:
            if magic is not None and getattr(p, "magic", 0) != mg:
                continue
            result.append({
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
        return result

    def get_closed_deals_history(self, ticket: Optional[int] = None, days: int = 1) -> List[Dict[str, Any]]:
        """Queries historical deals for closed profit calculations."""
        if not HAS_MT5 or not self.is_connected():
            return []

        now = datetime.now()
        from_date = datetime.fromtimestamp(now.timestamp() - (days * 86400))
        deals = mt5.history_deals_get(from_date, now)
        if deals is None:
            return []

        res = []
        for d in deals:
            if ticket is not None and getattr(d, "position_id", 0) != ticket:
                continue
            res.append({
                "ticket": int(d.ticket),
                "order": int(d.order),
                "position_id": int(d.position_id),
                "symbol": str(d.symbol),
                "type": int(d.type),
                "volume": float(d.volume),
                "price": float(d.price),
                "profit": float(d.profit),
                "commission": float(getattr(d, "commission", 0.0)),
                "swap": float(getattr(d, "swap", 0.0)),
                "time": int(d.time)
            })
        return res
