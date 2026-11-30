"""
FLOWDEV FRAME - Real-Time Paper Trading Broker Engine
Realistic simulated execution engine tracking live cash, floating equity,
lot volume, realistic spread, slippage, commissions, and order lifecycle.
"""

import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone
import pandas as pd

from src.frame.constants import (
    CONTRACT_SIZE, SPREAD_PIPS, SLIPPAGE_PIPS, COMMISSION_PER_LOT, TP_MAX_R
)

class LivePaperBroker:
    def __init__(self, initial_capital: float = 250.0, lot_mode: str = "dynamic", max_lot: float = 2.0, session_id: str = "MOMENT_LOCKED_PROD"):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.lot_mode = lot_mode  # "flat" or "dynamic"
        self.max_lot = float(max_lot)
        self.session_id = str(session_id)
        
        # Open position: only 1 concurrent position allowed by contract
        self.open_position: Optional[Dict[str, Any]] = None
        self.trade_history: List[Dict[str, Any]] = []
        
        # Real-time metrics
        self.peak_equity = float(initial_capital)
        self.lowest_equity = float(initial_capital)
        self.dispatcher = None  # Optional MT5OrderDispatcher

    def attach_dispatcher(self, dispatcher):
        """Attaches real MT5 order dispatcher to broker."""
        self.dispatcher = dispatcher
        
    def reset(self, new_capital: Optional[float] = None):
        if new_capital is not None:
            self.initial_capital = float(new_capital)
        self.cash = self.initial_capital
        self.open_position = None
        self.trade_history.clear()
        self.peak_equity = self.initial_capital
        self.lowest_equity = self.initial_capital

    def reset_for_account(self, new_capital: Optional[float] = None, new_session_id: Optional[str] = None):
        """
        Full state isolation reset when switching MT5 accounts.
        Clears ALL trade history, open positions, and equity tracking.
        Called by HeadlessLiveTrader.switch_mt5_account() to prevent cross-account pollution.
        """
        if new_capital is not None:
            self.initial_capital = float(new_capital)
        if new_session_id is not None:
            self.session_id = str(new_session_id)
        self.cash = self.initial_capital
        self.open_position = None
        self.trade_history.clear()
        self.peak_equity = self.initial_capital
        self.lowest_equity = self.initial_capital
        print(f"[LivePaperBroker] State fully reset for new account. Capital=${self.initial_capital:.2f}")

    def calculate_lot(
        self,
        action: str = "BUY",
        ep: float = 2000.0,
        active_trap: float = 0.0,
        margin: float = 0.0,
        model_choice: str = "model_baru"
    ) -> float:
        """
        Scale-Free Tiered Compounding Lot Calculation
        100% mathematically identical to Backtest Worker Model 4.
        """
        capital_scale = float(self.initial_capital) / 250.0
        base_lot = max(0.01, round(capital_scale * 0.01, 2))

        if self.lot_mode != "dynamic":
            return base_lot

        eq = self.get_equity()
        growth_threshold = self.initial_capital * 2.4
        tier1_cap = round(base_lot * 2.0, 2)
        tier2_cap = round(base_lot * 3.0, 2)

        user_max_lot_effective = max(self.max_lot, round(self.max_lot * capital_scale, 2)) if self.max_lot < base_lot else self.max_lot

        if model_choice in ["model_baru", "fold4_2018", "retrained_2018", "MODEL4_FOLD4_DUAL_BRAIN"]:
            if eq < growth_threshold:
                effective_max_lot = min(user_max_lot_effective, tier1_cap)
            else:
                effective_max_lot = min(user_max_lot_effective, tier2_cap)
        else:
            if eq < growth_threshold:
                effective_max_lot = min(user_max_lot_effective, round(base_lot * 2.0, 2))
            else:
                effective_max_lot = min(user_max_lot_effective, round(base_lot * 4.0, 2))

        raw_lot = (eq / self.initial_capital) * base_lot
        # Asymmetric Conviction Sizing for Mamba: High conviction + ultra-low trap risk
        if active_trap < 0.15 and margin >= 0.18:
            raw_lot = raw_lot * 1.35

        max_allowed_lot = (eq * 0.70) / max(1.0, ep)  # 30% margin safety buffer
        lot = round(max(base_lot, min(effective_max_lot, raw_lot, max_allowed_lot)), 2)
        return lot

    def calculate_friction(self, lot: float) -> float:
        spread_cost = SPREAD_PIPS * 0.10 * lot * CONTRACT_SIZE
        slippage_cost = SLIPPAGE_PIPS * 0.10 * lot * CONTRACT_SIZE * 2
        comm_cost = COMMISSION_PER_LOT * lot
        return round(spread_cost + slippage_cost + comm_cost, 3)

    def open_order(
        self,
        direction: str,
        current_bid: float,
        current_ask: float,
        sl_dist: float,
        timestamp: Optional[datetime] = None,
        reason: str = "Signal",
        atr_val: float = 20.0,  # ATR passed from agent for Dynamic TP calculation
        dyn_tp_r: Optional[float] = None,  # Trend-regime adaptive TP ratio (1.4R trend, 1.0R chop)
        lot: Optional[float] = None
    ) -> Dict[str, Any]:
        if self.open_position is not None:
            raise RuntimeError("Cannot open order: a position is already active.")
        
        if lot is None:
            ep_estimate = current_ask if direction.upper() == "BUY" else current_bid
            lot = self.calculate_lot(action=direction, ep=ep_estimate)
        friction = self.calculate_friction(lot)
        
        # [F5] Dynamic TP: Trend-Regime Adaptive (1.4R trend, 1.0R chop, 2.7R normal)
        if dyn_tp_r is None:
            ATR_TP_THRESHOLD = 18.0
            dyn_tp_r = 1.0 if atr_val < ATR_TP_THRESHOLD else 2.7

        # Execution price includes half slippage + actual spread
        if direction.upper() == "BUY":
            entry_price = round(current_ask + (SLIPPAGE_PIPS * 0.10), 2)
            sl_price = round(entry_price - sl_dist, 2)
            tp_price = round(entry_price + (dyn_tp_r * sl_dist), 2)
            be_trigger = round(entry_price + (0.75 * sl_dist), 2)
        else: # SELL
            entry_price = round(current_bid - (SLIPPAGE_PIPS * 0.10), 2)
            sl_price = round(entry_price + sl_dist, 2)
            tp_price = round(entry_price - (dyn_tp_r * sl_dist), 2)
            be_trigger = round(entry_price - (0.75 * sl_dist), 2)

        # ==============================================================================
        # STRICT REAL MT5 EXECUTION GATE
        # NO silent virtual fallback — if MT5 rejects, the trade is fully aborted.
        # This prevents ghost MOMT-xxxx trades appearing in dashboard without real orders.
        # ==============================================================================
        mt5_ticket = None
        if self.dispatcher and hasattr(self.dispatcher, "is_connected") and self.dispatcher.is_connected():
            sym = getattr(self.dispatcher, "active_symbol", "XAUUSD")
            # ECN Two-Step Execution: open with sl=0, tp=0 first (ECN brokers like Valetax
            # reject orders that include SL/TP in the initial market order packet)
            disp_res = self.dispatcher.dispatch_market_order(
                direction=direction,
                symbol=sym,
                volume=lot,
                sl=0.0,
                tp=0.0,
                comment=f"M4_{direction[:1]}"
            )
            if disp_res.get("success"):
                mt5_ticket = disp_res.get("ticket")
                if mt5_ticket and disp_res.get("price", 0) > 0:
                    entry_price = round(float(disp_res["price"]), 2)
                    sl_price = round(entry_price - sl_dist, 2) if direction.upper() == "BUY" else round(entry_price + sl_dist, 2)
                    tp_price = round(entry_price + (dyn_tp_r * sl_dist), 2) if direction.upper() == "BUY" else round(entry_price - (dyn_tp_r * sl_dist), 2)
                # Step 2: Immediately set SL/TP on the confirmed ticket
                if mt5_ticket:
                    self.dispatcher.modify_position_sltp(
                        ticket=mt5_ticket,
                        symbol=sym,
                        new_sl=sl_price,
                        current_tp=tp_price
                    )
            else:
                # HARD ABORT: MT5 rejected the order. Do NOT create a virtual paper trade.
                err = disp_res.get("error", "Unknown MT5 rejection")
                retcode = disp_res.get("retcode", -1)
                print(f"[LivePaperBroker] CRITICAL: MT5 order REJECTED — no trade opened. Error: {err} (retcode={retcode})")
                raise RuntimeError(f"MT5 order rejected: {err} (retcode={retcode})")
        elif self.dispatcher and hasattr(self.dispatcher, "is_connected") and not self.dispatcher.is_connected():
            # MT5 dispatcher exists but is NOT connected — hard abort, no paper trade
            print(f"[LivePaperBroker] CRITICAL: MT5 dispatcher not connected — order ABORTED. No virtual trade created.")
            raise RuntimeError("MT5 dispatcher is not connected to broker server. Order aborted.")

        now = timestamp or datetime.now(timezone.utc)
        order_prefix = f"MT5-{mt5_ticket}" if mt5_ticket else f"MOMT-{int(time.time()*1000)%1000000}"
        self.open_position = {
            "id": order_prefix,
            "mt5_ticket": mt5_ticket,
            "session_id": self.session_id,
            "direction": direction.upper(),
            "lot": lot,
            "entry_price": entry_price,
            "current_sl": sl_price,
            "initial_sl": sl_price,
            "sl_price": sl_price,
            "current_tp": tp_price,
            "tp_price": tp_price,
            "sl_dist": sl_dist,
            "dyn_tp_r": dyn_tp_r,
            "atr_val": atr_val,
            "be_trigger_price": be_trigger,
            "be_activated": False,
            "ratchet_activated": False,
            "trail_activated": False,
            "stale_decay_activated": False,
            "peak_price": entry_price,
            "friction": friction,
            "bars_held": 1,
            "open_time": now.isoformat(),
            "open_timestamp": time.time(),
            "reason": reason,
            "floating_pnl": -friction,
            "floating_r": 0.0,
        }
        return self.open_position

    def modify_sltp(self, new_sl: float, new_tp: Optional[float] = None) -> bool:
        """Modifies Stop Loss and Take Profit, synchronizing with MT5 if connected."""
        if self.open_position is None:
            return False
        self.open_position["current_sl"] = round(new_sl, 2)
        if new_tp is not None:
            self.open_position["current_tp"] = round(new_tp, 2)

        if self.dispatcher and hasattr(self.dispatcher, "is_connected") and self.dispatcher.is_connected():
            ticket = self.open_position.get("mt5_ticket")
            if ticket:
                sym = getattr(self.dispatcher, "active_symbol", "XAUUSD")
                tp_val = self.open_position.get("current_tp", 0.0)
                self.dispatcher.modify_position_sltp(ticket=ticket, symbol=sym, new_sl=new_sl, current_tp=tp_val)
        return True

    def update_tick(self, current_bid: float, current_ask: float) -> Optional[Dict[str, Any]]:
        """
        Updates floating PnL and monitors price for active position.
        Returns closed trade dictionary if SL or TP is reached, else None.
        """
        if self.open_position is None:
            return None
        
        pos = self.open_position
        d = pos["direction"]
        ep = pos["entry_price"]
        lot = pos["lot"]
        sl_dist = pos["sl_dist"]
        friction = pos["friction"]

        if d == "BUY":
            price_for_pnl = current_bid
            price_for_sl = current_bid
            price_for_tp = current_bid
            # update peak
            if current_bid > pos["peak_price"]:
                pos["peak_price"] = current_bid
            
            raw_gain = (price_for_pnl - ep) * lot * CONTRACT_SIZE
            pos["floating_pnl"] = round(raw_gain - friction, 2)
            pos["floating_r"] = round((price_for_pnl - ep) / sl_dist, 2) if sl_dist > 0 else 0.0

            # 1. Take Profit
            if current_bid >= pos["current_tp"]:
                tp_r_label = pos.get('dyn_tp_r', TP_MAX_R)
                return self.close_order(pos["current_tp"], exit_reason=f"Max TP (+{tp_r_label:.1f}R)")
            
            # 2. Stop Loss
            if current_bid <= pos["current_sl"]:
                reason = "Protected Stop (BE/Ratchet)" if pos["be_activated"] else (
                    "Stale Decay Stop" if pos["stale_decay_activated"] else "Stop Loss"
                )
                return self.close_order(pos["current_sl"], exit_reason=reason)

        else: # SELL
            price_for_pnl = current_ask
            price_for_sl = current_ask
            price_for_tp = current_ask
            if current_ask < pos["peak_price"]:
                pos["peak_price"] = current_ask
            
            raw_gain = (ep - price_for_pnl) * lot * CONTRACT_SIZE
            pos["floating_pnl"] = round(raw_gain - friction, 2)
            pos["floating_r"] = round((ep - price_for_pnl) / sl_dist, 2) if sl_dist > 0 else 0.0

            # 1. Take Profit
            if current_ask <= pos["current_tp"]:
                tp_r_label = pos.get('dyn_tp_r', TP_MAX_R)
                return self.close_order(pos["current_tp"], exit_reason=f"Max TP (+{tp_r_label:.1f}R)")
            
            # 2. Stop Loss
            if current_ask >= pos["current_sl"]:
                reason = "Protected Stop (BE/Ratchet)" if pos["be_activated"] else (
                    "Stale Decay Stop" if pos["stale_decay_activated"] else "Stop Loss"
                )
                return self.close_order(pos["current_sl"], exit_reason=reason)

        # Track lowest/peak equity
        cur_eq = self.get_equity()
        if cur_eq > self.peak_equity:
            self.peak_equity = cur_eq
        if cur_eq < self.lowest_equity:
            self.lowest_equity = cur_eq

        return None

    def close_order(
        self,
        exit_price: float,
        exit_reason: str = "Manual Close",
        timestamp: Optional[datetime] = None
    ) -> Dict[str, Any]:
        if self.open_position is None:
            raise RuntimeError("No position is currently open.")
        
        pos = self.open_position
        d = pos["direction"]
        ep = pos["entry_price"]
        lot = pos["lot"]
        friction = pos.get("friction", 0.0)
        # If MT5 position is active, dispatch close to broker server
        if self.dispatcher and hasattr(self.dispatcher, "is_connected") and self.dispatcher.is_connected():
            ticket = pos.get("mt5_ticket")
            if ticket:
                sym = getattr(self.dispatcher, "active_symbol", "XAUUSD")
                disp_res = self.dispatcher.close_position(
                    ticket=ticket,
                    symbol=sym,
                    comment=f"M4_{exit_reason[:15]}"
                )
                if disp_res.get("success"):
                    if "exit_price" in disp_res and disp_res["exit_price"] > 0:
                        exit_price = round(float(disp_res["exit_price"]), 2)
                    if "net_pnl" in disp_res and not disp_res.get("already_closed"):
                        pass

        price_diff = (exit_price - ep) if d == "BUY" else (ep - exit_price)
        net_pnl = round((price_diff * lot * CONTRACT_SIZE) - friction, 2)

        self.cash = round(self.cash + net_pnl, 2)
        now = timestamp or datetime.now(timezone.utc)

        trade = {
            "id": pos["id"],
            "mt5_ticket": pos.get("mt5_ticket"),
            "session_id": self.session_id,
            "direction": d,
            "lot": lot,
            "entry_price": ep,
            "exit_price": round(exit_price, 2),
            "sl_dist": pos["sl_dist"],
            "net_pnl": net_pnl,
            "friction": friction,
            "balance": self.cash,
            "bars_held": pos["bars_held"],
            "open_time": pos["open_time"],
            "close_time": now.isoformat(),
            "close_timestamp": now,
            "exit_reason": exit_reason,
            "win": 1 if net_pnl > 0 else 0
        }

        self.trade_history.append(trade)
        self.open_position = None

        if self.cash > self.peak_equity:
            self.peak_equity = self.cash
        if self.cash < self.lowest_equity:
            self.lowest_equity = self.cash

        return trade

    def get_equity(self) -> float:
        if self.open_position is not None:
            return round(self.cash + self.open_position.get("floating_pnl", 0.0), 2)
        return round(self.cash, 2)

    def get_stats(self) -> Dict[str, Any]:
        equity = self.get_equity()
        n_trades = len(self.trade_history)
        wins = [t for t in self.trade_history if t["win"] == 1]
        losses = [t for t in self.trade_history if t["win"] == 0]
        wr = (len(wins) / n_trades * 100) if n_trades > 0 else 0.0
        
        tot_win = sum(t["net_pnl"] for t in wins)
        tot_loss = abs(sum(t["net_pnl"] for t in losses))
        pf = round(tot_win / tot_loss, 2) if tot_loss > 0 else (999.0 if tot_win > 0 else 0.0)
        
        net_profit = round(equity - self.initial_capital, 2)
        ret_pct = round((net_profit / self.initial_capital) * 100, 2)
        peak = max(self.peak_equity, equity)
        max_dd = round(((peak - equity) / peak * 100), 2) if peak > 0 else 0.0
        
        return {
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "equity": equity,
            "net_profit": net_profit,
            "return_pct": ret_pct,
            "total_trades": n_trades,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(wr, 1),
            "profit_factor": pf,
            "max_drawdown": max_dd,
            "lowest_equity": self.lowest_equity,
            "has_open_position": (self.open_position is not None),
            "open_position": self.open_position
        }
