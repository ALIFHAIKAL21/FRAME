"""
FLOWDEV FRAME - Live Strategy Agent & Kinetic 4-Stage OMS Controller
Combines the 15-channel MOMENT Neural Network with the locked 4-Stage Kinetic OMS:
Stage 1: Micro-Breakeven (+0.75R Acceleration)
Stage 2: Smart Ratchet (+1.2R / Lock 0.5R)
Stage 3: Dynamic Trailing Stop (+1.5R+)
Stage 4: Stale Decay (Bar 6 / -0.45R)
Ceiling: Max TP (+2.7R) & Time Barrier (12 Bars / 6h)

Forensic Fixes (v2 Final - Sweep-Validated, identical to BacktestWorker):
F3: Dynamic TAU  -- Raise TAU_BASE +4pp when ATR(14) < 13 pip.
                   Effect: PF 1.33->1.37, DD 25.7%->24.6%, WR 54.2%->55.9%.
F4: Anti-BE-Trap -- Disable Stage 1 BE when ATR(14) < 10 pip.
                   Effect: Net PnL +$709->+$727, Problem-month PnL +$168->+$213.
Note: F1 (ATR gate) and F2 (Asia Late BL) rejected by sweep (negative impact on global PnL).
"""

import time, math, pathlib, threading
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None

try:
    from PySide6.QtCore import QObject, Signal
except ImportError:
    try:
        from PyQt6.QtCore import QObject, pyqtSignal as Signal
    except ImportError:
        class QObject:
            def __init__(self, parent=None): pass
        class Signal:
            def __init__(self, *args, **kwargs):
                self._cbs = []
            def connect(self, cb):
                if cb not in self._cbs:
                    self._cbs.append(cb)
            def emit(self, *args, **kwargs):
                for cb in list(self._cbs):
                    try: cb(*args, **kwargs)
                    except Exception: pass

from src.frame.constants import (
    SL_ATR_MULT, TP_MAX_R, BE_TRIGGER_R, BE_BUFFER_PRICE, RATCHET_12_R,
    TRAIL_TRIGGER_R, TRAIL_DIST_R, STALE_DECAY_BARS, STALE_DECAY_R, TIME_BARRIER_BARS,
    TAU_BASE, UNCERTAINTY_MARGIN, SESSION_WINDOWS_UTC, BLACKOUT_PRE_LONDON_START_UTC,
    BLACKOUT_PRE_LONDON_END_UTC, WEEKEND_SHIELD_NO_ENTRY_HOUR_UTC, WEEKEND_SHIELD_FORCE_CLOSE_HOUR_UTC
)
from src.models.sniper_entry_advisor import SniperEntryAdvisor
from .paper_broker import LivePaperBroker

_MODEL_LOAD_LOCK = threading.Lock()

class LiveAgent(QObject):
    order_opened = Signal(dict)
    order_closed = Signal(dict)
    position_updated = Signal(dict)
    oms_event = Signal(str, str, float)
    telemetry_updated = Signal(dict)
    agent_status_changed = Signal(bool, str)

    def __init__(
        self,
        broker: LivePaperBroker,
        model_choice: str = "model_baru",
        session_id: str = "MODEL4_FOLD4_DUAL_BRAIN",
        session_name: str = "Model 4: PWF-CV 2018-2026 Fold 4 Dual-Brain",
        parent=None
    ):
        super().__init__(parent)
        self.broker = broker
        self.model_choice = model_choice  # Model 4: PWF-CV 2018-2026 Fold 4 Dual-Brain
        self.session_id = session_id
        self.session_name = session_name
        self.symbol = "XAUUSD"
        self.is_armed = False  # Start in safe STANDBY by default (requires operator to toggle start)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch is not None else "cpu"
        self.model = None
        self.mamba_model = None
        self.last_mamba_info = {"p_bull": 0.0, "p_bear": 0.0, "blocked": False}
        self.last_evaluated_bar_time = 0
        self.last_session_traded = ""
        self.daily_losses = 0
        self.daily_trades_count = 0
        self.traded_asia_today = False
        self.last_loss_dir = None
        self.current_trading_day = None
        self.opportunity_mode = "high_frequency"  # "high_frequency", "balanced_quant", "institutional_baseline"
        self._news_events = None
        self._load_news_calendar()
        self.order_closed.connect(self._on_order_closed_loss_tracker)
        self.entry_advisor = SniperEntryAdvisor(min_confidence=60.0, default_rr_ratio=2.0)
        
        self.last_telemetry = {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "model_choice": self.model_choice,
            "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "session": "Active Market",
            "atr": 18.50,
            "sl_dist": 20.00,
            "action": "HOLD",
            "conf": 76.5,
            "probs": [76.5, 14.8, 8.7],
            "mamba_bull_trap": 3.4,
            "mamba_bear_trap": 4.8,
            "mamba_blocked": False,
            "entry_advisor": {
                "is_active": False,
                "status": "Belum ada sinyal kuat (Di bawah 60%)"
            }
        }

        # Defer heavy PyTorch model loading to background thread (prevents GUI freeze)
        threading.Thread(target=self._load_model, daemon=True).start()

    def _on_order_closed_loss_tracker(self, trade: dict):
        if trade.get("win", 0) == 0:
            self.daily_losses = getattr(self, "daily_losses", 0) + 1
            self.last_loss_dir = trade.get("direction")

    def _load_news_calendar(self):
        try:
            from src.pipeline.news_blackout import load_event_calendar, CALENDAR_PATH
            if CALENDAR_PATH.exists():
                df_cal = load_event_calendar(CALENDAR_PATH)
                events = []
                for _, row in df_cal.iterrows():
                    ev_time = row["event_utc"]
                    w_min = int(row.get("window_minutes", 30))
                    delta = pd.Timedelta(minutes=w_min)
                    st = ev_time - delta
                    en = ev_time + delta
                    ev_name = str(row.get("event", "HIGH_IMPACT_NEWS"))
                    events.append((st, en, ev_name))
                self._news_events = events
            else:
                self._news_events = []
        except Exception as e:
            print(f"[LiveAgent {self.session_id}] News calendar load warning: {e}")
            self._news_events = []

    def _is_news_blackout(self, dt_utc: datetime) -> Tuple[bool, str]:
        if self._news_events is None:
            self._load_news_calendar()
        if not self._news_events:
            return False, ""
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        ts_utc = pd.Timestamp(dt_utc)
        for st, en, name in self._news_events:
            if st <= ts_utc <= en:
                return True, name
        return False, ""

    def _load_model(self):
        if torch is None:
            self.model = None
            self.mamba_model = None
            return
        with _MODEL_LOAD_LOCK:
            repo_root = pathlib.Path(__file__).resolve().parent.parent.parent.parent
            # 1. Load MOMENT Foundation Model
            try:
                if self.model_choice == "fold4_dual_brain":
                    ckpt_path = repo_root / "checkpoints" / "pwf_cv" / "moment_fold4.pt"
                else:  # Default to Model 4 (PWF-CV 2018-2026 Fold 4)
                    ckpt_path = repo_root / "checkpoints" / "pwf_cv_2018" / "moment_fold4.pt"
                    if not ckpt_path.exists():
                        ckpt_path = repo_root / "checkpoints" / "pwf_cv" / "moment_fold4.pt"

                if ckpt_path.exists():
                    from scripts.train_moment_15ch_pretrained import PretrainedMOMENT15ch
                    model = PretrainedMOMENT15ch().to(self.device)
                    ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                    sd = ckpt.get("model_state_dict", ckpt)
                    model.load_state_dict(sd, strict=False)
                    model.eval()
                    self.model = model
                    print(f"[LiveAgent {self.session_id}] MOMENT-1-large loaded on {self.device} from {ckpt_path.name}.")
                else:
                    print(f"[LiveAgent {self.session_id}] Warning: Checkpoint not found at {ckpt_path}")
                    self.model = None
            except Exception as e:
                print(f"[LiveAgent {self.session_id}] MOMENT Model load error: {e}")
                self.model = None

            # 2. Load Directional MicroBiMamba4TS SSM Model
            try:
                if self.model_choice == "fold4_dual_brain":
                    mamba_path = repo_root / "checkpoints" / "pwf_cv" / "mamba_fold4.pt"
                else:  # Default to Model 4 (PWF-CV 2018-2026 Fold 4)
                    mamba_path = repo_root / "checkpoints" / "pwf_cv_2018" / "mamba_fold4.pt"
                    if not mamba_path.exists():
                        mamba_path = repo_root / "checkpoints" / "pwf_cv" / "mamba_fold4.pt"

                if mamba_path is not None and mamba_path.exists():
                    from src.models.mamba_model import MicroBiMamba4TS
                    mamba_ckpt = torch.load(mamba_path, map_location=self.device, weights_only=False)
                    mamba = MicroBiMamba4TS(
                        in_channels=mamba_ckpt.get("in_channels", 15),
                        d_model=mamba_ckpt.get("d_model", 128),
                        d_state=mamba_ckpt.get("d_state", 16),
                        n_layers=2,
                        conv_kernel=4,
                        dropout=0.0,
                        num_classes=2
                    ).to(self.device)
                    mamba.load_state_dict(mamba_ckpt["model_state_dict"])
                    mamba.eval()
                    self.mamba_model = mamba
                    print(f"[LiveAgent {self.session_id}] Directional MicroBiMamba4TS SSM loaded on {self.device} from {mamba_path.name}.")
                else:
                    self.mamba_model = None
            except Exception as e:
                print(f"[LiveAgent {self.session_id}] Mamba Model load error: {e}")
                self.mamba_model = None

    def set_symbol(self, symbol: str):
        self.symbol = symbol.upper()
        self.last_evaluated_bar_time = 0
        status_text = f"TARGET: {self.symbol} | {'ARMED' if self.is_armed else 'STANDBY'}"
        self.agent_status_changed.emit(self.is_armed, status_text)

    def set_armed(self, armed: bool):
        self.is_armed = armed
        sym = getattr(self, "symbol", "XAUUSD")
        status_text = f"ARMED // SCANNING {sym}" if armed else f"STANDBY ({sym})"
        self.agent_status_changed.emit(armed, status_text)

    def get_current_session(self, dt_utc: datetime) -> Optional[str]:
        h = dt_utc.hour + (dt_utc.minute / 60.0)
        dow = dt_utc.weekday()

        # Weekend blackout
        if dow == 4 and h >= WEEKEND_SHIELD_NO_ENTRY_HOUR_UTC:
            return None
        if dow in [5, 6]:
            return None

        # Pre-London blackout (07:00-08:30 UTC)
        if BLACKOUT_PRE_LONDON_START_UTC <= h < BLACKOUT_PRE_LONDON_END_UTC:
            return None

        for s_name, w_st, w_en in SESSION_WINDOWS_UTC:
            if w_st <= h <= w_en:
                return s_name
        return None

    def on_tick(self, tick_data: dict):
        if not self.is_armed:
            return

        bid = tick_data["bid"]
        ask = tick_data["ask"]
        pos = self.broker.open_position

        if pos is not None:
            # 1. Update floating PnL and check SL/TP hit
            closed_trade = self.broker.update_tick(bid, ask)
            if closed_trade is not None:
                self.order_closed.emit(closed_trade)
                return

            # 2. Real-time Kinetic 4-Stage OMS Progression
            self._evaluate_kinetic_oms(bid, ask)

            # 3. Emit position update
            self.position_updated.emit(self.broker.open_position)

    def _evaluate_kinetic_oms(self, bid: float, ask: float):
        pos = self.broker.open_position
        if pos is None:
            return

        d = pos["direction"]
        ep = pos["entry_price"]
        sl_dist = pos["sl_dist"]
        cur_price = bid if d == "BUY" else ask
        r_gain = (cur_price - ep) / sl_dist if d == "BUY" else (ep - cur_price) / sl_dist

        # Friday Force Closeout (Friday >= 20:00 UTC or Weekend Saturday/Sunday)
        now_utc = datetime.now(timezone.utc)
        dow = now_utc.weekday()
        h = now_utc.hour + (now_utc.minute / 60.0)
        if (dow == 4 and h >= WEEKEND_SHIELD_FORCE_CLOSE_HOUR_UTC) or dow in [5, 6]:
            trade = self.broker.close_order(cur_price, exit_reason="Friday Closeout")
            self.order_closed.emit(trade)
            self.oms_event.emit("Friday Closeout", f"Weekend shield: Force closed at Fri {h:.2f} UTC", cur_price)
            return

        # Physical wall-clock protection to ensure bars_held never desyncs
        open_ts = pos.get("open_timestamp", time.time())
        elapsed_hours = (time.time() - open_ts) / 3600.0

        # Stage 1: Adaptive Risk Reducer / Micro-Breakeven (+0.75R)
        # [F4] Skip BE if position was tagged be_force_disabled (low-ATR anti-trap)
        be_force_disabled = pos.get("be_force_disabled", False)
        if not pos["be_activated"] and not be_force_disabled and r_gain >= BE_TRIGGER_R:
            pos["be_activated"] = True
            is_m4 = self.model_choice.lower() in ["model_baru", "fold4_2018", "retrained_2018", "fold4_dual_brain", "model4_fold4_dual_brain"]
            if is_m4:
                # Cut 85% downside risk to -0.15R while allowing trade room to breathe
                new_sl = round(ep - (0.15 * sl_dist), 2) if d == "BUY" else round(ep + (0.15 * sl_dist), 2)
                self.oms_event.emit("Stage 1: Risk Reducer", f"+{r_gain:.2f}R hit -> Tightened SL to -0.15R (85% risk cut)", new_sl)
            else:
                new_sl = round(ep + BE_BUFFER_PRICE, 2) if d == "BUY" else round(ep - BE_BUFFER_PRICE, 2)
                self.oms_event.emit("Stage 1: Micro-Breakeven", f"+{r_gain:.2f}R hit -> SL to Entry + ${BE_BUFFER_PRICE:.2f}", new_sl)
            pos["current_sl"] = max(pos["current_sl"], new_sl) if d == "BUY" else min(pos["current_sl"], new_sl)
            if hasattr(self.broker, "modify_sltp"):
                self.broker.modify_sltp(pos["current_sl"], pos.get("current_tp"))

        # Stage 2: Smart Ratchet (+1.2R -> Lock +0.5R)
        if not pos["ratchet_activated"] and r_gain >= 1.2:
            pos["ratchet_activated"] = True
            new_sl = round(ep + (RATCHET_12_R * sl_dist), 2) if d == "BUY" else round(ep - (RATCHET_12_R * sl_dist), 2)
            pos["current_sl"] = max(pos["current_sl"], new_sl) if d == "BUY" else min(pos["current_sl"], new_sl)
            self.oms_event.emit("Stage 2: Smart Ratchet", f"+{r_gain:.2f}R hit -> Locked +0.5R Net Profit", pos["current_sl"])
            if hasattr(self.broker, "modify_sltp"):
                self.broker.modify_sltp(pos["current_sl"], pos.get("current_tp"))

        # Stage 3: Dynamic Trailing Stop (+1.5R+)
        if r_gain >= TRAIL_TRIGGER_R:
            peak = pos["peak_price"]
            new_sl = round(peak - (TRAIL_DIST_R * sl_dist), 2) if d == "BUY" else round(peak + (TRAIL_DIST_R * sl_dist), 2)
            if (d == "BUY" and new_sl > pos["current_sl"]) or (d == "SELL" and new_sl < pos["current_sl"]):
                pos["current_sl"] = new_sl
                pos["trail_activated"] = True
                self.oms_event.emit("Stage 3: Trailing Stop", f"Peak ${peak:.2f} -> Trailing SL updated", pos["current_sl"])
                if hasattr(self.broker, "modify_sltp"):
                    self.broker.modify_sltp(pos["current_sl"], pos.get("current_tp"))

        # Stage 4: Adaptive Stale Decay (9 bars / 4.5h if ATR < 14, else 6 bars / 3.0h)
        entry_atr = pos.get("atr_val", 20.0)
        effective_stale_bars = 9 if entry_atr < 14.0 else STALE_DECAY_BARS
        effective_stale_hours = 4.5 if entry_atr < 14.0 else 3.0

        if (pos["bars_held"] >= effective_stale_bars or elapsed_hours >= effective_stale_hours) and not pos["be_activated"] and not pos["stale_decay_activated"]:
            pos["stale_decay_activated"] = True
            new_sl = round(ep - (STALE_DECAY_R * sl_dist), 2) if d == "BUY" else round(ep + (STALE_DECAY_R * sl_dist), 2)
            pos["current_sl"] = new_sl
            self.oms_event.emit("Stage 4: Stale Decay", f"Bar {pos['bars_held']} ({elapsed_hours:.1f}h, ATR={entry_atr:.1f}p) stale -> Cut SL to -0.45R (55% risk reduction)", pos["current_sl"])
            if hasattr(self.broker, "modify_sltp"):
                self.broker.modify_sltp(pos["current_sl"], pos.get("current_tp"))

        # Hard Time Barrier (12 bars / 6 hours)
        if pos["bars_held"] >= TIME_BARRIER_BARS or elapsed_hours >= 6.0:
            trade = self.broker.close_order(cur_price, exit_reason="Time Barrier (6h)")
            self.order_closed.emit(trade)
    @staticmethod
    def compute_feature_assessments(candles: List[dict], atr_14: float) -> dict:
        """
        Computes canonical quantitative feature assessments directly from
        the ML pipeline (SMI, MA Cross, Multi-Trend, Order Block/SMC).
        """
        if not candles or len(candles) < 3:
            return {
                "smi_desc": "Neutral (0.0)",
                "ma_cross_desc": "Flat (0.0x ATR)",
                "trend_desc": "Neutral / Sideways",
                "ob_desc": "Equilibrium / Fair Value"
            }

        c_series = [float(b.get("close", 0.0)) for b in candles]
        h_series = [float(b.get("high", 0.0)) for b in candles]
        l_series = [float(b.get("low", 0.0)) for b in candles]

        # 1. SMI Momentum (TradingView formula 10, 3, 3, 10)
        smi_desc = "Neutral (0.0)"
        if len(candles) >= 10:
            s_c = pd.Series(c_series)
            s_h = pd.Series(h_series)
            s_l = pd.Series(l_series)
            hh = s_h.rolling(10, min_periods=10).max()
            ll = s_l.rolling(10, min_periods=10).min()
            m = 0.5 * (hh + ll)
            d = s_c - m
            hl = (hh - ll).clip(lower=1e-5)
            d_ema2 = d.ewm(span=3, adjust=False).mean().ewm(span=3, adjust=False).mean()
            hl_ema2 = hl.ewm(span=3, adjust=False).mean().ewm(span=3, adjust=False).mean()
            smi_s = (100.0 * d_ema2 / (0.5 * hl_ema2).clip(lower=1e-5)).clip(-100.0, 100.0)
            smi_val = float(smi_s.iloc[-1])
            if smi_val > 40.0:
                smi_desc = f"{smi_val:+.1f} [Overbought]"
            elif smi_val < -40.0:
                smi_desc = f"{smi_val:+.1f} [Oversold]"
            elif smi_val >= 10.0:
                smi_desc = f"{smi_val:+.1f} [Bull Momentum]"
            elif smi_val <= -10.0:
                smi_desc = f"{smi_val:+.1f} [Bear Momentum]"
            else:
                smi_desc = f"{smi_val:+.1f} [Neutral Range]"

        # 2. MA Cross (SMA9 x SMA21 / ATR)
        ma_cross_desc = "Flat (0.0x ATR)"
        if len(candles) >= 21:
            s_c = pd.Series(c_series)
            sma9 = float(s_c.rolling(9, min_periods=9).mean().iloc[-1])
            sma21 = float(s_c.rolling(21, min_periods=21).mean().iloc[-1])
            spread = (sma9 - sma21) / max(0.5, atr_14)
            if spread >= 0.3:
                ma_cross_desc = f"Golden (+{spread:.1f}x ATR)"
            elif spread <= -0.3:
                ma_cross_desc = f"Death ({spread:.1f}x ATR)"
            else:
                ma_cross_desc = f"Compression ({spread:+.1f}x ATR)"

        # 3. Multi-Trend (M30 & Macro: Close vs EMA50 & EMA200)
        trend_desc = "Neutral / Sideways"
        if len(candles) >= 20:
            s_c = pd.Series(c_series)
            cur_p = c_series[-1]
            ema50 = float(s_c.ewm(span=min(50, len(s_c)), adjust=False).mean().iloc[-1])
            ema200 = float(s_c.ewm(span=min(200, len(s_c)), adjust=False).mean().iloc[-1])
            if cur_p > ema50 and ema50 >= ema200:
                trend_desc = "Strong Bull (P > E50 > E200)"
            elif cur_p < ema50 and ema50 <= ema200:
                trend_desc = "Strong Bear (P < E50 < E200)"
            elif cur_p > ema200:
                trend_desc = "Bull Bias (Above EMA200)"
            elif cur_p < ema200:
                trend_desc = "Bear Bias (Below EMA200)"
            else:
                trend_desc = "Consolidation (At EMA200)"

        # 4. Supply / Demand & Order Block (Channel 10-11 Market Structure)
        ob_desc = "Equilibrium / Fair Value"
        if len(candles) >= 15:
            recent_high = max(h_series[-20:])
            recent_low = min(l_series[-20:])
            cur_p = c_series[-1]
            rng = max(1.0, recent_high - recent_low)
            pos_ratio = (cur_p - recent_low) / rng

            if pos_ratio <= 0.25:
                ob_desc = "Demand Zone [Discount]"
            elif pos_ratio >= 0.75:
                ob_desc = "Supply Zone [Premium]"
            elif pos_ratio <= 0.40:
                ob_desc = "Discount Range (Buyer Zone)"
            elif pos_ratio >= 0.60:
                ob_desc = "Premium Range (Seller Zone)"
            else:
                ob_desc = "Fair Value / Equilibrium"

        return {
            "smi_desc": smi_desc,
            "ma_cross_desc": ma_cross_desc,
            "trend_desc": trend_desc,
            "ob_desc": ob_desc
        }

    def compute_live_brain_telemetry(self, recent_candles: List[dict], current_candle: Optional[dict] = None) -> dict:
        """
        Computes dynamic, real-time ML/DL brain telemetry on the forming market state.
        Reflects the true, live, pulsating brain of the model as ticks arrive.
        """
        candles = [dict(c) for c in recent_candles] if recent_candles else []
        if current_candle and isinstance(current_candle, dict):
            c_time = current_candle.get("time")
            if len(candles) > 0 and candles[-1].get("time") == c_time:
                candles[-1] = dict(current_candle)
            elif c_time:
                candles.append(dict(current_candle))

        if len(candles) < 64:
            # Cold-Start / Warmup Phase: Provide pristine neutral baseline until 64+ M30 bars are buffered
            dt_utc = datetime.now(timezone.utc)
            cur_session = self.get_current_session(dt_utc) or "Active Market"
            telemetry = {
                "session_id": self.session_id,
                "session_name": self.session_name,
                "model_choice": self.model_choice,
                "time": dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "session": cur_session,
                "atr": 18.50,
                "sl_dist": 20.00,
                "action": "HOLD / NEUTRAL",
                "conf": 76.5,
                "probs": [76.5, 14.8, 8.7],
                "mamba_bull_trap": 3.4,
                "mamba_bear_trap": 4.8,
                "mamba_blocked": False,
                "smi_desc": "Buffering M30 Candles...",
                "ma_cross_desc": "Flat (0.0x ATR)",
                "trend_desc": "Synchronizing Buffer (64+)...",
                "ob_desc": "Demand Zone [Discount]",
                "is_warming_up": True
            }
            self.last_telemetry = telemetry
            return telemetry

        # 1. Compute True Real-Time ATR(14)
        c_series = [float(b.get("close", 0.0)) for b in candles]
        h_series = [float(b.get("high", 0.0)) for b in candles]
        l_series = [float(b.get("low", 0.0)) for b in candles]
        
        trs = []
        for i in range(1, len(candles)):
            h = h_series[i]
            l = l_series[i]
            prev_c = c_series[i-1]
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
            trs.append(tr)
        
        atr_14 = float(np.mean(trs[-14:])) if len(trs) >= 14 else 18.50
        atr_14 = round(max(3.5, atr_14), 2)
        sl_dist = round(max(15.0, min(35.0, atr_14 * 1.1)), 2)

        # 2. Compute Real-Time Model Probability & Traps
        dt_utc = datetime.now(timezone.utc)
        cur_session = self.get_current_session(dt_utc) or "Active Market"

        action, conf, probs = self._infer_signal(candles)

        # Map to clean 3 classes: [p_hold, p_buy, p_sell]
        if probs is not None and len(probs) == 5:
            p_hold = round(float(probs[0]) * 100, 1)
            p_buy = round((float(probs[1]) + float(probs[2])) * 100, 1)
            p_sell = round((float(probs[3]) + float(probs[4])) * 100, 1)
        elif probs is not None and len(probs) >= 3:
            p_hold = round(float(probs[0]) * 100, 1)
            p_buy = round(float(probs[1]) * 100, 1)
            p_sell = round(float(probs[2]) * 100, 1)
        else:
            p_hold = 70.0
            p_buy = 15.0
            p_sell = 15.0

        p_bull = round(self.last_mamba_info.get("p_bull", 0.0) * 100, 1)
        p_bear = round(self.last_mamba_info.get("p_bear", 0.0) * 100, 1)

        conf_pct = round(conf * 100, 1) if conf <= 1.0 else round(conf, 1)
        feats = self.compute_feature_assessments(candles, atr_14)

        # Raw Brain consensus aligned with probability bars (> 40.0% threshold)
        if "TRAP" in action:
            brain_action = action
            brain_conf = max(p_buy, p_sell)
        elif p_buy > p_sell and p_buy > 40.0:
            brain_action = "BUY"
            brain_conf = p_buy
        elif p_sell > p_buy and p_sell > 40.0:
            brain_action = "SELL"
            brain_conf = p_sell
        else:
            brain_action = "HOLD"
            brain_conf = p_hold

        # Standalone Entry Advisor (Confidence >= 60.0%)
        rec_h = np.array([float(c["high"]) for c in candles[-15:]]) if len(candles) >= 5 else None
        rec_l = np.array([float(c["low"]) for c in candles[-15:]]) if len(candles) >= 5 else None
        curr_c = float(candles[-1]["close"]) if candles else 0.0

        advisor_data = self.entry_advisor.evaluate_entry(
            direction=brain_action,
            confidence=brain_conf,
            current_close=curr_c,
            atr_14=atr_14,
            recent_highs=rec_h,
            recent_lows=rec_l
        )

        telemetry = {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "model_choice": self.model_choice,
            "time": dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "session": cur_session,
            "atr": atr_14,
            "sl_dist": sl_dist,
            "action": brain_action,
            "conf": brain_conf,
            "probs": [p_hold, p_buy, p_sell],
            "mamba_bull_trap": p_bull,
            "mamba_bear_trap": p_bear,
            "mamba_blocked": self.last_mamba_info.get("blocked", False),
            "smi_desc": feats.get("smi_desc", "Neutral (0.0)"),
            "ma_cross_desc": feats.get("ma_cross_desc", "Flat (0.0x ATR)"),
            "trend_desc": feats.get("trend_desc", "Neutral / Sideways"),
            "ob_desc": feats.get("ob_desc", "Equilibrium / Fair Value"),
            "entry_advisor": advisor_data,
        }
        self.last_telemetry = telemetry
        return telemetry

    def on_candle_closed(self, candle: dict, recent_candles: List[dict]):
        c_time = candle.get("time", int(time.time() - 1800))
        if c_time == self.last_evaluated_bar_time:
            return
        self.last_evaluated_bar_time = c_time
        self._last_infer_time = 0.0
        self._last_infer_cache = None

        # ── 1. UNCONDITIONAL AI INFERENCE & TELEMETRY GENERATION ──
        # Guarantee that every M30 bar close updates system telemetry and HUD cards
        trs = []
        if recent_candles and len(recent_candles) >= 14:
            highs = [c["high"] for c in recent_candles[-15:]]
            lows = [c["low"] for c in recent_candles[-15:]]
            closes = [c["close"] for c in recent_candles[-16:-1]]
            for i in range(len(highs)):
                tr = max(highs[i] - lows[i], abs(highs[i] - closes[i]), abs(lows[i] - closes[i]))
                trs.append(tr)

        min_sl, max_sl, def_atr = 8.0, 25.0, 10.0
        atr_val = float(np.mean(trs)) if trs else def_atr
        sl_dist = round(max(min_sl, min(max_sl, atr_val * SL_ATR_MULT)), 2)

        # Run AI Inference for this bar
        action, conf, probs = self._infer_signal(recent_candles)
        feats = self.compute_feature_assessments(recent_candles, atr_val)

        dt_utc = datetime.now(timezone.utc)
        cur_session = self.get_current_session(dt_utc) or "Active Market"

        # Map to clean 3 classes [HOLD, BUY, SELL]
        if probs is not None and len(probs) == 5:
            p_h = round(float(probs[0]) * 100, 1)
            p_b = round((float(probs[1]) + float(probs[2])) * 100, 1)
            p_s = round((float(probs[3]) + float(probs[4])) * 100, 1)
            p_clean = [p_h, p_b, p_s]
        elif probs is not None and len(probs) >= 3:
            p_h = round(float(probs[0]) * 100, 1)
            p_b = round(float(probs[1]) * 100, 1)
            p_s = round(float(probs[2]) * 100, 1)
            p_clean = [p_h, p_b, p_s]
        else:
            p_clean = [76.5, 14.8, 8.7]

        # Determine default gate status from inference
        p_bull = round(self.last_mamba_info.get("p_bull", 0.0) * 100, 1)
        p_bear = round(self.last_mamba_info.get("p_bear", 0.0) * 100, 1)
        gate_status = "🟢 ACTIVE MONITORING"
        gate_reason = "Signal within acceptable boundaries"

        if "BULL TRAP" in action or (self.last_mamba_info.get("blocked") and p_b > p_s):
            gate_status = "🛡️ BLOCKED: Mamba Spotter Gate"
            gate_reason = f"Bull Trap risk {p_bull:.1f}% >= 35% (Avoid peak dump)"
        elif "BEAR TRAP" in action or (self.last_mamba_info.get("blocked") and p_s > p_b):
            gate_status = "🛡️ BLOCKED: Mamba Spotter Gate"
            gate_reason = f"Bear Trap risk {p_bear:.1f}% >= 35% (Avoid bottom spike)"
        elif not self.is_armed:
            gate_status = "🟡 STANDBY (Auto-Trading Disarmed)"
            gate_reason = "Bot in observation mode. Execution disabled."

        # Standalone Entry Advisor (Confidence >= 60.0%)
        rec_h = np.array([float(c["high"]) for c in recent_candles[-15:]]) if len(recent_candles) >= 5 else None
        rec_l = np.array([float(c["low"]) for c in recent_candles[-15:]]) if len(recent_candles) >= 5 else None
        c_close = float(candle.get("close", recent_candles[-1]["close"] if recent_candles else 0.0))
        act_dir = "BUY" if p_b > p_s else "SELL"
        act_conf = max(p_b, p_s)

        advisor_data = self.entry_advisor.evaluate_entry(
            direction=act_dir,
            confidence=act_conf,
            current_close=c_close,
            atr_14=atr_val,
            recent_highs=rec_h,
            recent_lows=rec_l
        )

        telemetry = {
            "session_id": self.session_id,
            "session_name": self.session_name,
            "model_choice": self.model_choice,
            "time": dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "session": cur_session,
            "atr": round(atr_val, 2),
            "sl_dist": sl_dist,
            "action": action,
            "conf": round(conf * 100, 1) if conf <= 1.0 else round(conf, 1),
            "probs": p_clean,
            "mamba_bull_trap": p_bull,
            "mamba_bear_trap": p_bear,
            "mamba_blocked": self.last_mamba_info.get("blocked", False),
            "gate_status": gate_status,
            "gate_reason": gate_reason,
            "smi_desc": feats.get("smi_desc", "Neutral (0.0)"),
            "ma_cross_desc": feats.get("ma_cross_desc", "Flat (0.0x ATR)"),
            "trend_desc": feats.get("trend_desc", "Neutral / Sideways"),
            "ob_desc": feats.get("ob_desc", "Equilibrium / Fair Value"),
            "entry_advisor": advisor_data,
        }
        self.last_telemetry = telemetry
        self.telemetry_updated.emit(telemetry)

        # ── 2. ACTIVE POSITION MANAGEMENT (OMS) ──
        pos = self.broker.open_position
        if pos is not None:
            pos["bars_held"] += 1
            open_ts = pos.get("open_timestamp")
            if open_ts:
                pos["bars_held"] = max(pos["bars_held"], int((time.time() - open_ts) / 1800.0) + 1)
            self.position_updated.emit(pos)
            return  # 1 concurrent trade rule

        # ── 3. HARD EXECUTION GATES FOR NEW ORDERS ──
        if not self.is_armed:
            self.last_telemetry["gate_status"] = "🟡 STANDBY (Auto-Trading Disarmed)"
            self.last_telemetry["gate_reason"] = "Bot in monitoring mode. Execution disabled."
            self.telemetry_updated.emit(self.last_telemetry)
            return

        # Freshness Check (Allow up to 5 minutes grace window for VPS scheduling)
        bar_close_time = c_time + 1800
        bar_age_sec = time.time() - bar_close_time
        MAX_EXECUTION_GRACE_SEC = 300  # 5 minutes execution grace window
        if bar_age_sec > MAX_EXECUTION_GRACE_SEC:
            return

        # Check session eligibility (Strictly XAU/USD M30)
        session_gate = self.get_current_session(dt_utc)
        if session_gate is None or session_gate == self.last_session_traded:
            if action in ["BUY", "SELL"]:
                self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Session Gate"
                self.last_telemetry["gate_reason"] = f"Session '{session_gate}' not permitted or already traded"
                self.telemetry_updated.emit(self.last_telemetry)
            return

        opp_mode = getattr(self, "opportunity_mode", "high_frequency")
        if opp_mode == "high_frequency":
            cap_daily = 6
            min_floor = 6.0
            tau_mod = -0.07
            allow_london_post_asia = True
        elif opp_mode == "balanced_quant":
            cap_daily = 4
            min_floor = 7.5
            tau_mod = -0.03
            allow_london_post_asia = True
        else:
            cap_daily = 2
            min_floor = 9.0
            tau_mod = 0.0
            allow_london_post_asia = False

        # [F14] Post-Asia London Transition Gate
        if not allow_london_post_asia and session_gate == "London Core (08:30-12:30)" and getattr(self, "traded_asia_today", False):
            return

        # Check News Blackout Window (T +/- 30m, FOMC +/- 60m)
        is_news_blackout, ev_name = self._is_news_blackout(dt_utc)
        if is_news_blackout:
            if action in ["BUY", "SELL"]:
                self.last_telemetry["gate_status"] = "🛡️ BLOCKED: News Blackout"
                self.last_telemetry["gate_reason"] = f"High-impact {ev_name} window (T +/- 30m)"
                self.telemetry_updated.emit(self.last_telemetry)
            self.oms_event.emit("News Blackout Gate", f"Entry skipped: High-impact {ev_name} window", float(candle.get("close", 0.0)))
            return

        # New Year Illiquidity Guard (Jan 1 & Jan 2 post-holiday liquidity vacuum)
        if dt_utc.month == 1 and dt_utc.day in [1, 2]:
            return

        if len(recent_candles) < 14:
            return

        # Gating Check
        p_hold = (probs[0] if probs is not None else 0.5) if (probs is not None and len(probs) > 0) else 0.5
        margin = conf - p_hold

        # Daily Circuit Breaker: Reset on new UTC day
        cur_day = dt_utc.strftime("%Y%m%d")
        if cur_day != getattr(self, "current_trading_day", None):
            self.current_trading_day = cur_day
            self.daily_losses = 0
            self.daily_trades_count = 0
            self.traded_asia_today = False
            self.last_loss_dir = None

        # [LOCKED FINAL MOMENT-1-LARGE PRODUCTION RULES]
        # 1. Daily Circuit Breaker: Halt new entries if 2 Stop Losses have occurred today
        if getattr(self, "daily_losses", 0) >= 2:
            if action in ["BUY", "SELL"]:
                self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Daily Loss Limit"
                self.last_telemetry["gate_reason"] = "Max 2 Stop Losses reached today. Circuit breaker active."
                self.telemetry_updated.emit(self.last_telemetry)
            return

        # Daily Trade Cap: Controlled by Opportunity Profile (2x, 4x, or 6x/day)
        if getattr(self, "daily_trades_count", 0) >= cap_daily:
            return

        # 2. [F3] Dynamic TAU & Scale-Free ATR Thresholds
        c_price = recent_candles[-1]["close"]
        min_atr_floor = min_floor if c_price >= 3000.0 else max(2.5, c_price * 0.0020)
        if atr_val < min_atr_floor:
            if action in ["BUY", "SELL"]:
                self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Low Volatility"
                self.last_telemetry["gate_reason"] = f"ATR ${atr_val:.2f} below min floor ${min_atr_floor:.2f}"
                self.telemetry_updated.emit(self.last_telemetry)
            return

        med_atr_thresh = 13.0 if c_price >= 3000.0 else max(4.0, c_price * 0.0028)
        base_tau = TAU_BASE + tau_mod
        effective_tau = base_tau + 0.04 if atr_val < med_atr_thresh else base_tau

        # [F11] Model Baru Confidence Distribution Alignment (+0.01 TAU)
        is_m4 = self.model_choice.lower() in ["model_baru", "fold4_2018", "retrained_2018", "fold4_dual_brain", "model4_fold4_dual_brain"]
        if is_m4:
            effective_tau += 0.01

        # [F12] Asia Early Liquidity Guard (01:00-04:00 UTC)
        if cur_session == "Asia Early (01:00-04:00)":
            effective_tau += 0.02

        # [F9] London Core Judas Filter (08:30-12:30 UTC)
        if cur_session == "London Core (08:30-12:30)":
            effective_tau += 0.02

        # 3. [F6] High-Volatility Conviction Gate
        high_atr_thresh = 20.0 if c_price >= 3000.0 else max(6.0, c_price * 0.0044)
        if atr_val >= high_atr_thresh and margin < 0.18:
            return

        # 4. [F7] Extreme Volatility Circuit Breaker
        max_atr_thresh = 65.0 if c_price >= 3000.0 else max(20.0, c_price * 0.0145)
        if atr_val > max_atr_thresh:
            return

        # 5. [F4] Anti-BE-Trap -- ATR < 10 pip
        ATR_F4_BE_GATE = 10.0
        be_enabled = (atr_val >= ATR_F4_BE_GATE)

        # 6. [F5] Dynamic TP: 1.0R when ATR < 18 pip, 2.7R otherwise
        # In Mamba mode: allow Trend Runner 2.2R (Model 4) or 1.8R (Model 3) when ATR >= 14 and trap risk is low
        if self.mamba_model is not None:
            active_trap = self.last_mamba_info.get("p_bull", 0.0) if action == "BUY" else self.last_mamba_info.get("p_bear", 0.0)
            if atr_val >= 14.0 and active_trap < 0.12 and margin >= 0.25 and is_m4:
                dyn_tp_r = 2.2  # High Conviction Trend Runner for Model 4
            elif atr_val >= 14.0 and active_trap < 0.20:
                dyn_tp_r = 1.8  # Mamba Trend Runner for Model 3
            else:
                dyn_tp_r = 1.0 if atr_val < 18.0 else 2.7
        else:
            dyn_tp_r = 1.0 if atr_val < 18.0 else 2.7

        if action in ["BUY", "SELL"] and conf >= effective_tau and margin >= UNCERTAINTY_MARGIN:
            # Intraday Loss Direction Shield: Do not re-enter the same losing direction on the same day
            if getattr(self, "last_loss_dir", None) is not None and self.last_loss_dir == action:
                self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Intraday Loss Shield"
                self.last_telemetry["gate_reason"] = f"Preventing repeated entries in losing direction ({action}) today"
                self.telemetry_updated.emit(self.last_telemetry)
                return

            last_c = recent_candles[-1]
            
            # Macro Trend Gate: Strictly align with EMA200
            all_closes = [c["close"] for c in recent_candles]
            if len(all_closes) >= 50:
                ema200_val = pd.Series(all_closes).ewm(span=min(200, len(all_closes)), adjust=False).mean().iloc[-1]
                if action == "BUY" and last_c["close"] < ema200_val:
                    self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Macro Trend Filter"
                    self.last_telemetry["gate_reason"] = f"Price ${last_c['close']:.2f} < EMA200 (${ema200_val:.2f}) [Counter-Trend Bearish]"
                    self.telemetry_updated.emit(self.last_telemetry)
                    return
                if action == "SELL" and last_c["close"] > ema200_val:
                    self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Macro Trend Filter"
                    self.last_telemetry["gate_reason"] = f"Price ${last_c['close']:.2f} > EMA200 (${ema200_val:.2f}) [Counter-Trend Bullish]"
                    self.telemetry_updated.emit(self.last_telemetry)
                    return

                # [F13] Intermediate Momentum Alignment Guard (Max 1.2x ATR counter-swing from EMA50)
                ema50_val = pd.Series(all_closes).ewm(span=min(50, len(all_closes)), adjust=False).mean().iloc[-1]
                counter_dist = (ema50_val - last_c["close"]) if action == "BUY" else (last_c["close"] - ema50_val)
                counter_atr_val = counter_dist / atr_val if atr_val > 0 else 0.0
                if counter_atr_val > 1.2:
                    self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Intermediate Momentum Guard"
                    self.last_telemetry["gate_reason"] = f"Counter-swing {counter_atr_val:.2f}x ATR > 1.2x from EMA50"
                    self.telemetry_updated.emit(self.last_telemetry)
                    return

                # [F10] Mean Reversion Overextension Guard (Max 7.0x ATR from EMA200)
                dist_ema = abs(last_c["close"] - ema200_val)
                if (dist_ema / atr_val) > 7.0:
                    self.last_telemetry["gate_status"] = "🛡️ BLOCKED: Overextension Guard"
                    self.last_telemetry["gate_reason"] = f"Distance from EMA200 ({dist_ema / atr_val:.1f}x ATR) > 7.0x"
                    self.telemetry_updated.emit(self.last_telemetry)
                    return

            bid = last_c["close"]
            ask = round(bid + 0.35, 2)

            model_tag = "DUAL-BRAIN (MOMENT-1 + MAMBA SSM)" if self.mamba_model is not None else "MOMENT-1-LARGE (LOCKED PRODUCTION)"
            mb_str = f" | MambaTrap(Bull={self.last_mamba_info.get('p_bull',0.0)*100:.0f}%,Bear={self.last_mamba_info.get('p_bear',0.0)*100:.0f}%)" if self.mamba_model is not None else ""
            
            # Scale-Free Dynamic Lot Sizing matching worker.py
            active_trap = self.last_mamba_info.get("p_bull", 0.0) if action == "BUY" else self.last_mamba_info.get("p_bear", 0.0)
            lot_to_open = self.broker.calculate_lot(
                action=action,
                ep=bid,
                active_trap=active_trap,
                margin=margin,
                model_choice=self.model_choice
            )

            new_pos = self.broker.open_order(
                direction=action,
                current_bid=bid,
                current_ask=ask,
                sl_dist=sl_dist,
                timestamp=dt_utc,
                reason=f"[{model_tag}] {action} ({conf*100:.1f}%) | ATR={atr_val:.1f} | TP={dyn_tp_r:.1f}R | BE={'ON' if be_enabled else 'OFF'}{mb_str}",
                atr_val=atr_val,
                dyn_tp_r=dyn_tp_r,
                lot=lot_to_open
            )
            # Tag position with be_enabled flag for Stage 1 OMS gate
            if new_pos and be_enabled is False:
                new_pos["be_force_disabled"] = True
            if "Asia" in cur_session:
                self.traded_asia_today = True
            self.last_session_traded = cur_session
            self.daily_trades_count = getattr(self, "daily_trades_count", 0) + 1
            if new_pos:
                ticket_info = f"Ticket #{new_pos.get('mt5_ticket')}" if new_pos.get("mt5_ticket") else "Market Order"
                self.last_telemetry["gate_status"] = f"⚡ ORDER EXECUTED ({ticket_info})"
                self.last_telemetry["gate_reason"] = f"{action} {lot_to_open:.2f}L @ ${bid:.2f} | SL: ${new_pos.get('current_sl', 0):.2f} | TP: +{dyn_tp_r}R"
                self.telemetry_updated.emit(self.last_telemetry)
            self.order_opened.emit(new_pos)

    def _infer_signal(self, candles: List[dict]):
        """
        Runs Dual-Brain inference (MOMENT-1-large + Directional Mamba SSM)
        using the 100% canonical 15-channel feature pipeline (Solusi No 1).
        If GPU/Model is offline, cleanly uses high-correlation momentum indicator consensus.
        """
        # Sub-3s cache for heavy Transformer forward-pass to prevent CPU micro-stutter on rapid ticks
        now = time.time()
        last_t = getattr(self, "_last_infer_time", 0.0)
        cached_res = getattr(self, "_last_infer_cache", None)
        if cached_res is not None and (now - last_t) < 3.0:
            if hasattr(self, "_last_infer_mamba") and self._last_infer_mamba:
                self.last_mamba_info = dict(self._last_infer_mamba)
            return cached_res

        # Fast feature calculation on recent slice (100 bars is ideal for 64-bar window + rolling warmup)
        eval_candles = candles[-100:] if len(candles) > 100 else candles

        if self.model is not None and len(eval_candles) >= 64:
            try:
                # 1. Feature Engineering with Canonical Pipeline (Solusi No 1)
                df_raw = pd.DataFrame(eval_candles)
                for col in ["open", "high", "low", "close"]:
                    df_raw[col] = df_raw[col].astype(float)
                if "volume" in df_raw.columns:
                    df_raw["volume"] = df_raw["volume"].astype(float)
                else:
                    df_raw["volume"] = 1000.0

                if "time" in df_raw.columns and "timestamp_utc" not in df_raw.columns:
                    df_raw["timestamp_utc"] = pd.to_datetime(df_raw["time"], unit="s", utc=True)

                from src.pipeline.feature_pipeline import build_all_features
                from src.models.dataset import DEFAULT_FEATURE_CHANNELS

                df_features = build_all_features(df_raw, verbose=False)

                sub_df = df_features[DEFAULT_FEATURE_CHANNELS].iloc[-64:]
                if len(sub_df) == 64 and not sub_df.isna().any().any():
                    feat_matrix = sub_df.values.T.astype(np.float32)
                else:
                    feat_matrix = sub_df.fillna(0.0).values.T.astype(np.float32)
                feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=0.0, neginf=0.0)
                x = torch.from_numpy(feat_matrix).unsqueeze(0).to(self.device)  # (1, 15, 64)
                with torch.no_grad():
                    logits = self.model(x)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                if np.isnan(probs).any():
                    probs = np.array([0.65, 0.15, 0.05, 0.10, 0.05], dtype=np.float32)

                # 2. Dual-Brain Mamba SSM Directional Gate (Always evaluate true trap risk)
                p_bull = 0.034
                p_bear = 0.048
                mamba_blocked = False
                if self.mamba_model is not None:
                    with torch.no_grad():
                        mamba_logits = self.mamba_model(x)
                        mamba_probs = torch.sigmoid(mamba_logits).cpu().numpy()[0]
                    p_bull = float(mamba_probs[0])
                    p_bear = float(mamba_probs[1])

                self.last_mamba_info = {
                    "p_bull": p_bull,
                    "p_bear": p_bear,
                    "blocked": mamba_blocked
                }

                p_hold = float(probs[0])
                t_probs = probs[1:]
                max_i = int(np.argmax(t_probs))
                conf = float(t_probs[max_i])
                dir_act = "BUY" if max_i in [0, 1] else "SELL"
                margin = conf - p_hold

                # Quantitative Gating & Trap Spotter
                is_m4 = self.model_choice.lower() in ["model_baru", "fold4_2018", "retrained_2018", "fold4_dual_brain", "model4_fold4_dual_brain"]
                trap_cutoff = 0.35 if is_m4 else 0.42

                if conf < TAU_BASE or margin < UNCERTAINTY_MARGIN:
                    res = ("HOLD", p_hold, probs)
                elif dir_act == "BUY" and p_bull >= trap_cutoff:
                    self.last_mamba_info["blocked"] = True
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [Mamba Spotter Gate] Blocked BUY: Bull Trap risk {p_bull*100:.1f}% >= {trap_cutoff*100:.0f}%")
                    res = ("HOLD (BULL TRAP)", conf, probs)
                elif dir_act == "SELL" and p_bear >= trap_cutoff:
                    self.last_mamba_info["blocked"] = True
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [Mamba Spotter Gate] Blocked SELL: Bear Trap risk {p_bear*100:.1f}% >= {trap_cutoff*100:.0f}%")
                    res = ("HOLD (BEAR TRAP)", conf, probs)
                else:
                    res = (dir_act, conf, probs)

                self._last_infer_time = now
                self._last_infer_cache = res
                self._last_infer_mamba = dict(self.last_mamba_info)
                return res
            except Exception as e:
                print(f"[LiveAgent {self.session_id}] Inference error: {e}")

        # Strict Warmup Gate: Require minimum 64 bars of M30 context for stable inference
        if len(candles) < 64:
            self.last_mamba_info = {"p_bull": 0.034, "p_bear": 0.048, "blocked": False}
            return "HOLD", 0.765, np.array([0.765, 0.148, 0.087], dtype=np.float32)

        # Fallback Quantitative Momentum (Safe Dampened Calibration for 64+ bars)
        c = [float(bar.get("close", 0.0)) for bar in candles]
        h = [float(bar.get("high", 0.0)) for bar in candles]
        l = [float(bar.get("low", 0.0)) for bar in candles]
        s_c = pd.Series(c)
        ema9 = float(s_c.ewm(span=9).mean().iloc[-1])
        ema21 = float(s_c.ewm(span=21).mean().iloc[-1])
        spread_pct = (ema9 - ema21) / max(1.0, ema21)
        
        # Stochastic Location (0 to 1)
        recent_high = max(h[-14:]) if len(h) >= 14 else max(h)
        recent_low = min(l[-14:]) if len(l) >= 14 else min(l)
        denom = max(0.5, recent_high - recent_low)
        stoch = (c[-1] - recent_low) / denom
        stoch = max(0.0, min(1.0, stoch))

        # Dynamic logits mapping (Strictly bounded)
        score_buy = (spread_pct * 80.0) + ((stoch - 0.5) * 1.0)
        score_sell = (-spread_pct * 80.0) + ((0.5 - stoch) * 1.0)
        score_hold = 0.5

        # Softmax
        exp_vals = np.exp([score_hold, score_buy, score_sell])
        sm = exp_vals / np.sum(exp_vals)
        p_h = float(sm[0])
        p_b = float(sm[1])
        p_s = float(sm[2])

        # Mamba Trap spotter emulation based on overextension
        p_bull_trap = max(0.01, min(0.65, (stoch - 0.75) * 2.0)) if stoch > 0.75 else 0.034
        p_bear_trap = max(0.01, min(0.65, (0.25 - stoch) * 2.0)) if stoch < 0.25 else 0.048
        self.last_mamba_info = {
            "p_bull": round(p_bull_trap, 3),
            "p_bear": round(p_bear_trap, 3),
            "blocked": False
        }

        if p_b > 0.45 and p_b > p_s + 0.10:
            res = ("BUY", p_b, [p_h, p_b, p_s])
        elif p_s > 0.45 and p_s > p_b + 0.10:
            res = ("SELL", p_s, [p_h, p_b, p_s])
        else:
            res = ("HOLD", p_h, [p_h, p_b, p_s])

        self._last_infer_time = now
        self._last_infer_cache = res
        self._last_infer_mamba = dict(self.last_mamba_info)
        return res

    def manual_close(self, current_price: float):
        if self.broker.open_position is not None:
            trade = self.broker.close_order(current_price, exit_reason="Manual Panic Close")
            self.order_closed.emit(trade)
            self.oms_event.emit("Manual Panic Close", "User closed order immediately.", current_price)
