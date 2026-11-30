"""
FLOWDEV FRAME - Live Institutional Metrics Cards Panel
Super compact, high-contrast, pure black aesthetic (#000000) without blue tints.
Displays real-time balance, equity, and live performance metrics.
"""

from typing import Dict, Any, Optional

try:
    from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QFrame
    from PySide6.QtCore import Qt
except ImportError:
    from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QFrame
    from PyQt6.QtCore import Qt


class LiveMetricCard(QFrame):
    def __init__(self, label: str, initial_val: str = "—", val_color: str = "#f0f6fc"):
        super().__init__()
        self.setProperty("class", "panel-card")
        self.setFixedHeight(42)
        self.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border: 1px solid #1c1c1f;
                border-radius: 3px;
                padding: 1px 4px;
            }
            QFrame:hover {
                background-color: #050505;
                border-color: #27272a;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 3, 7, 3)
        layout.setSpacing(1)

        self.lbl_title = QLabel(label.upper())
        self.lbl_title.setStyleSheet("font-size: 8.5px; color: #71717a; font-weight: 700; letter-spacing: 0.6px; border: none; background: transparent;")

        self.val_color = val_color
        self.lbl_value = QLabel(initial_val)
        self.lbl_value.setStyleSheet(f"font-size: 13.5px; font-weight: 700; font-family: 'Consolas', 'JetBrains Mono', 'Courier New', monospace; color: {val_color}; border: none; background: transparent;")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)

    def set_value(self, val_text: str, custom_color: str = None):
        self.lbl_value.setText(val_text)
        color = custom_color if custom_color else self.val_color
        self.lbl_value.setStyleSheet(f"font-size: 13.5px; font-weight: 700; font-family: 'Consolas', 'JetBrains Mono', 'Courier New', monospace; color: {color}; border: none; background: transparent;")


class LiveMetricsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background-color: transparent;")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.card_equity = LiveMetricCard("Live Saldo", "$250.00", "#00e676")
        self.card_net_pnl = LiveMetricCard("Net Profit", "$0.00 (+0.0%)", "#a1a1aa")
        self.card_wr = LiveMetricCard("Win Rate", "0.00%", "#ffd700")
        self.card_pf = LiveMetricCard("Profit Factor", "0.00", "#38bdf8")
        self.card_dd = LiveMetricCard("Max Drawdown", "0.00%", "#f43f5e")
        self.card_pos = LiveMetricCard("Active Position", "STANDBY (FLAT)", "#a1a1aa")
        self.card_trades = LiveMetricCard("Total Trades", "0 (W:0/L:0)", "#e4e4e7")

        layout.addWidget(self.card_equity)
        layout.addWidget(self.card_net_pnl)
        layout.addWidget(self.card_wr)
        layout.addWidget(self.card_pf)
        layout.addWidget(self.card_dd)
        layout.addWidget(self.card_pos)
        layout.addWidget(self.card_trades)

    def update_metrics(self, stats: Dict[str, Any], current_session: Optional[str] = None):
        cash = float(stats.get("cash", 250.0))
        equity = float(stats.get("equity", cash))
        net_profit = float(stats.get("net_profit", 0.0))
        ret_pct = float(stats.get("return_pct", 0.0))
        wr = float(stats.get("win_rate", 0.0))
        pf = float(stats.get("profit_factor", 0.0))
        dd = float(stats.get("max_drawdown", 0.0))
        trades = int(stats.get("total_trades", 0))
        wins = int(stats.get("wins") if "wins" in stats else stats.get("winning_trades", 0))
        losses = int(stats.get("losses") if "losses" in stats else stats.get("losing_trades", 0))

        # 1. Equity & Realtime Saldo
        eq_color = "#00e676" if equity >= cash else "#f43f5e"
        if abs(equity - cash) >= 0.05:
            self.card_equity.set_value(f"${cash:,.2f} (${equity:,.2f})", eq_color)
        else:
            self.card_equity.set_value(f"${cash:,.2f}", eq_color)

        # 2. Net Profit
        pnl_color = "#00e676" if net_profit > 0 else ("#f43f5e" if net_profit < 0 else "#a1a1aa")
        self.card_net_pnl.set_value(f"${net_profit:+,.2f} ({ret_pct:+,.1f}%)", pnl_color)

        # 3. Win Rate
        self.card_wr.set_value(f"{wr:.2f}%", "#ffd700")

        # 4. Profit Factor
        self.card_pf.set_value(f"{pf:.2f}", "#38bdf8")

        # 5. Drawdown
        self.card_dd.set_value(f"{dd:.2f}%", "#f43f5e")

        # 6. Active Position
        pos = stats.get("open_position")
        if pos and pos.get("direction"):
            d = str(pos["direction"]).upper()
            lot = float(pos.get("lot", 0.01))
            fl_r = float(pos.get("floating_r", 0.0))
            pos_color = "#00e676" if d == "BUY" else "#f43f5e"
            self.card_pos.set_value(f"{d} {lot:.2f}L ({fl_r:+.2f}R)", pos_color)
        else:
            self.card_pos.set_value("STANDBY (FLAT)", "#a1a1aa")

        # 7. Total Trades
        self.card_trades.set_value(f"{trades} (W:{wins}/L:{losses})", "#e4e4e7")
