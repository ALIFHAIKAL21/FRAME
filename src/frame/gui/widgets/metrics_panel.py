"""
FLOWDEV FRAME - Clean Institutional Metrics Cards Panel
Super compact, high-contrast, pure black aesthetic (#000000) without blue tints.
Displays real-time balance, equity, and live performance metrics.
"""

from typing import Dict, Any

try:
    from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QFrame
    from PySide6.QtCore import Qt
except ImportError:
    from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QFrame
    from PyQt6.QtCore import Qt


class MetricCard(QFrame):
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


class MetricsPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("background-color: transparent;")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # 1. Realtime Balance Card (LIVE SALDO)
        self.card_balance = MetricCard("Live Saldo", "$250.00", "#00e676")
        # 2. Performance & Risk Cards
        self.card_net_pnl = MetricCard("Net Profit", "$0.00 (+0.0%)", "#a1a1aa")
        self.card_wr = MetricCard("Win Rate", "0.00%", "#ffd700")
        self.card_pf = MetricCard("Profit Factor", "0.00", "#38bdf8")
        self.card_max_dd = MetricCard("Max Drawdown", "0.00%", "#f43f5e")
        self.card_dip = MetricCard("Lowest Dip", "$250.00", "#e4e4e7")
        self.card_sizing = MetricCard("Sizing / Peak Lot", "Dyn (0.03L)", "#00e676")
        self.card_trades = MetricCard("Total Trades", "0 (W:0/L:0)", "#e4e4e7")

        layout.addWidget(self.card_balance)
        layout.addWidget(self.card_net_pnl)
        layout.addWidget(self.card_wr)
        layout.addWidget(self.card_pf)
        layout.addWidget(self.card_max_dd)
        layout.addWidget(self.card_dip)
        layout.addWidget(self.card_sizing)
        layout.addWidget(self.card_trades)

    def update_metrics(self, data: Dict[str, Any]):
        # 1. Balance & Equity (Live Trader uses live_balance/live_equity; Backtest uses final_equity)
        if 'live_balance' in data or 'cash' in data:
            self.card_balance.lbl_title.setText("LIVE SALDO")
            bal = float(data.get('live_balance', data.get('cash', 250.0)))
            eq = float(data.get('live_equity', bal))
        else:
            self.card_balance.lbl_title.setText("FINAL SALDO")
            bal = float(data.get('final_equity', data.get('initial_capital', 250.0)))
            eq = bal

        if abs(eq - bal) >= 0.05:
            self.card_balance.set_value(f"${bal:,.2f} (${eq:,.2f})", "#00e676")
        else:
            self.card_balance.set_value(f"${bal:,.2f}", "#00e676")

        # 2. Net Profit
        net = data.get('net_pnl', 0.0)
        ret_pct = data.get('return_pct', 0.0)
        pnl_color = "#00e676" if net > 0 else ("#f43f5e" if net < 0 else "#a1a1aa")
        self.card_net_pnl.set_value(f"${net:+,.2f} ({ret_pct:+,.1f}%)", pnl_color)

        # 3. Win Rate
        wr = data.get('win_rate', 0.0)
        self.card_wr.set_value(f"{wr:.2f}%", "#ffd700")

        # 4. Profit Factor
        pf = data.get('profit_factor', 0.0)
        self.card_pf.set_value(f"{pf:.2f}", "#38bdf8")

        # 5. Drawdown
        dd = data.get('max_drawdown', 0.0)
        self.card_max_dd.set_value(f"{dd:.2f}%", "#f43f5e")

        # 6. Lowest Dip / Equity
        min_eq = data.get('min_equity', bal)
        self.card_dip.set_value(f"${min_eq:,.2f}", "#e4e4e7")

        # 7. Sizing / Peak Lot
        sizing_mode = data.get('sizing_mode', 'dynamic').lower()
        peak_lot = data.get('peak_lot', 0.03)
        if sizing_mode == 'dual':
            self.card_sizing.set_value(f"Dual ({peak_lot:.2f}L)", "#38bdf8")
        elif sizing_mode == 'dynamic':
            self.card_sizing.set_value(f"Dyn ({peak_lot:.2f}L)", "#00e676")
        else:
            self.card_sizing.set_value(f"Flat ({peak_lot:.2f}L)", "#e4e4e7")

        # 8. Total Trades
        trades = data.get('total_trades', 0)
        wins = data.get('wins', 0)
        losses = data.get('losses', 0)
        self.card_trades.set_value(f"{trades} (W:{wins}/L:{losses})", "#e4e4e7")
