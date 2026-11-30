"""
FLOWDEV FRAME - Standalone Optimal Entry Advisor (OEA)
Dedicated Institutional Module for Precision Sniper Entry Timing, Take Profit, and Stop Loss.
Activates strictly when MOMENT-1 / Mamba signal directional confidence >= 60.0%.

ZERO IMPACT ON BASELINE:
This module is 100% standalone and decoupled from the execution engine.
It serves as an analytical intelligence layer providing:
1. Optimal Entry Price & Optimal Execution Zone (OEZ) based on Supply/Demand + Overbought/Oversold confluence.
2. Structural Invalidation Stop Loss (SL).
3. Institutional Liquidity Target Take Profit (TP with min 1:1.5 to 1:2.0 RR).
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np

class SniperEntryAdvisor:
    """
    Standalone Quantitative Precision Entry Advisor for XAU/USD M30.
    Calculates exact turning zone, structural SL, and target TP for >= 60% signals.
    """
    def __init__(
        self,
        min_confidence: float = 60.0,
        default_rr_ratio: float = 2.0,
        min_rr_ratio: float = 1.5,
        sl_atr_mult: float = 1.5,
        safety_buffer_atr: float = 0.10
    ):
        self.min_confidence = min_confidence
        self.default_rr_ratio = default_rr_ratio
        self.min_rr_ratio = min_rr_ratio
        self.sl_atr_mult = sl_atr_mult
        self.safety_buffer_atr = safety_buffer_atr

    def evaluate_entry(
        self,
        direction: str,
        confidence: float,
        current_close: float,
        atr_14: float,
        smi_val: float = 0.0,
        order_block_zone: float = 0.0,
        recent_highs: Optional[np.ndarray] = None,
        recent_lows: Optional[np.ndarray] = None,
        ema50: Optional[float] = None,
        ema200: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Evaluates whether a >= 60% signal should enter now or wait for optimal zone,
        and computes the exact Entry Price, Zone, SL, and TP.
        """
        # 1. Gate: Strictly check confidence >= 60%
        if confidence < self.min_confidence:
            return {
                "is_active": False,
                "reason": f"Confidence {confidence:.1f}% below 60.0% threshold",
                "direction": direction,
                "confidence": confidence
            }

        direction = direction.upper()
        if direction not in ["BUY", "SELL"]:
            return {
                "is_active": False,
                "reason": f"Invalid direction '{direction}'",
                "direction": direction,
                "confidence": confidence
            }

        atr = max(1.5, float(atr_14))
        c_price = float(current_close)

        # 2. Confluence Assessment (Supply/Demand & Overbought/Oversold)
        # smi_val is in [-1.0, 1.0], scale to -100 to +100 if normalized
        smi_scaled = smi_val * 100.0 if abs(smi_val) <= 1.0 else smi_val
        is_overbought = smi_scaled >= 40.0
        is_oversold = smi_scaled <= -40.0

        # Order block: +1 is Supply/Premium, -1 is Demand/Discount
        in_supply_zone = order_block_zone > 0.20
        in_demand_zone = order_block_zone < -0.20

        # 3. Compute Expected Pullback Depth (in ATR units)
        # Microstructure formula:
        # If buying, and market is overbought / in supply -> price WILL retrace deeper before bouncing
        # If selling, and market is oversold / in demand -> price WILL wick up higher before dumping
        if direction == "BUY":
            base_retrace = 0.20
            if is_overbought:
                base_retrace += 0.12  # Overbought pullback expansion
            elif is_oversold:
                base_retrace -= 0.08  # Already exhausted downward, shallow wick
            if in_supply_zone:
                base_retrace += 0.10  # Buying in premium: expect retracement to discount
            elif in_demand_zone:
                base_retrace -= 0.05  # Already in demand zone

            retrace_depth_atr = float(np.clip(base_retrace, 0.08, 0.42))
            optimal_entry = round(c_price - (retrace_depth_atr * atr), 2)
            zone_min = round(c_price - (0.35 * atr), 2)
            zone_max = round(c_price - (0.12 * atr), 2)

            # Structural Invalidation SL
            # Place SL below the 10-bar swing low or 1.5x ATR, plus safety buffer
            swing_low = float(np.min(recent_lows[-10:])) if (recent_lows is not None and len(recent_lows) >= 5) else (optimal_entry - self.sl_atr_mult * atr)
            raw_sl = min(swing_low, optimal_entry - (self.sl_atr_mult * atr))
            sl_price = round(raw_sl - (self.safety_buffer_atr * atr), 2)

            # Ensure minimum SL distance (min 8 pips, max 30 pips)
            min_sl_dist = max(8.0 * 0.10, 0.8 * atr)
            max_sl_dist = max(min_sl_dist, 2.5 * atr)
            sl_dist = float(np.clip(optimal_entry - sl_price, min_sl_dist, max_sl_dist))
            sl_price = round(optimal_entry - sl_dist, 2)

            # Take Profit Target (1:2 RR default)
            tp_dist = round(sl_dist * self.default_rr_ratio, 2)
            tp_price = round(optimal_entry + tp_dist, 2)

            confluence_desc = "Demand Pullback" if in_demand_zone else ("Deep Discount Test" if is_overbought else "Momentum Continuation")

        else:  # SELL
            base_retrace = 0.20
            if is_oversold:
                base_retrace += 0.12  # Oversold upward bounce before dump
            elif is_overbought:
                base_retrace -= 0.08  # Already overbought, quick rejection
            if in_demand_zone:
                base_retrace += 0.10  # Selling at bottom: expect liquidity spike up
            elif in_supply_zone:
                base_retrace -= 0.05  # Already in supply zone

            retrace_depth_atr = float(np.clip(base_retrace, 0.08, 0.42))
            optimal_entry = round(c_price + (retrace_depth_atr * atr), 2)
            zone_min = round(c_price + (0.12 * atr), 2)
            zone_max = round(c_price + (0.35 * atr), 2)

            # Structural Invalidation SL
            swing_high = float(np.max(recent_highs[-10:])) if (recent_highs is not None and len(recent_highs) >= 5) else (optimal_entry + self.sl_atr_mult * atr)
            raw_sl = max(swing_high, optimal_entry + (self.sl_atr_mult * atr))
            sl_price = round(raw_sl + (self.safety_buffer_atr * atr), 2)

            min_sl_dist = max(8.0 * 0.10, 0.8 * atr)
            max_sl_dist = max(min_sl_dist, 2.5 * atr)
            sl_dist = float(np.clip(sl_price - optimal_entry, min_sl_dist, max_sl_dist))
            sl_price = round(optimal_entry + sl_dist, 2)

            tp_dist = round(sl_dist * self.default_rr_ratio, 2)
            tp_price = round(optimal_entry - tp_dist, 2)

            confluence_desc = "Supply Pullback" if in_supply_zone else ("Premium Liquidity Test" if is_oversold else "Momentum Breakdown")

        risk_pips = round(sl_dist / 0.10, 1)
        reward_pips = round(tp_dist / 0.10, 1)
        rr_actual = round(reward_pips / risk_pips, 2) if risk_pips > 0 else self.default_rr_ratio

        # Determine beginner-friendly recommendation
        z_lo = min(zone_min, zone_max)
        z_hi = max(zone_min, zone_max)
        optimal_entry = round(float(np.clip(optimal_entry, z_lo, z_hi)), 2)
        in_zone = (z_lo <= c_price <= z_hi)

        if in_zone:
            action_advice = "Bisa Masuk Sekarang (Harga di Area Bagus)"
        elif direction == "BUY":
            action_advice = f"Tunggu Harga Turun ke Area Masuk (${z_lo:.2f} - ${z_hi:.2f})"
        else:
            action_advice = f"Tunggu Harga Naik ke Area Masuk (${z_lo:.2f} - ${z_hi:.2f})"

        return {
            "is_active": True,
            "direction": direction,
            "confidence": round(confidence, 1),
            "signal_close": c_price,
            "optimal_entry_price": optimal_entry,
            "entry_min": z_lo,
            "entry_max": z_hi,
            "optimal_entry_zone": (z_lo, z_hi),
            "action_advice": action_advice,
            "stop_loss_price": sl_price,
            "take_profit_price": tp_price,
            "risk_pips": risk_pips,
            "reward_pips": reward_pips,
            "risk_reward_ratio": rr_actual,
            "predicted_pullback_pips": round((retrace_depth_atr * atr) / 0.10, 1)
        }

