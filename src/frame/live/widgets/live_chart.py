import json, pathlib
from typing import List, Dict, Any, Optional

try:
    from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame, QButtonGroup, QSizePolicy
    from PySide6.QtCore import Qt, QUrl, Signal
    from PySide6.QtWebEngineWidgets import QWebEngineView
except ImportError:
    from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFrame, QButtonGroup, QSizePolicy
    from PyQt6.QtCore import Qt, QUrl, pyqtSignal as Signal
    from PyQt6.QtWebEngineWidgets import QWebEngineView

_LIVE_JS_CACHED = None

def _get_live_js_bundle() -> str:
    global _LIVE_JS_CACHED
    if _LIVE_JS_CACHED is None:
        possible_paths = [
            pathlib.Path(__file__).resolve().parent.parent.parent / "gui" / "assets" / "lightweight-charts.standalone.production.js",
            pathlib.Path(r"c:\Ngoding\bot_trading\src\frame\gui\assets\lightweight-charts.standalone.production.js"),
        ]
        for p in possible_paths:
            if p.exists():
                _LIVE_JS_CACHED = p.read_text(encoding="utf-8")
                break
        if _LIVE_JS_CACHED is None:
            _LIVE_JS_CACHED = ""
    return _LIVE_JS_CACHED

def get_tradingview_html(symbol: str = "OANDA:XAUUSD", interval: str = "30") -> str:
    """Official TradingView Advanced Real-Time Chart Widget (Sub-millisecond WebSocket streaming)."""
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <style>
        body, html {{ margin: 0; padding: 0; width: 100%; height: 100%; background-color: #050505; overflow: hidden; }}
        .tradingview-widget-container {{ width: 100%; height: 100%; }}
    </style>
</head>
<body>
    <div class="tradingview-widget-container">
        <div id="tv_chart" style="width: 100%; height: 100%;"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
        <script type="text/javascript">
            new TradingView.widget({{
                "autosize": true,
                "symbol": "{symbol}",
                "interval": "{interval}",
                "timezone": "Asia/Jakarta",
                "theme": "dark",
                "style": "1",
                "locale": "en",
                "toolbar_bg": "#050505",
                "enable_publishing": false,
                "hide_top_toolbar": false,
                "hide_side_toolbar": false,
                "allow_symbol_change": true,
                "container_id": "tv_chart",
                "backgroundColor": "#050505",
                "gridColor": "rgba(255, 255, 255, 0.055)",
                "overrides": {{
                    "paneProperties.background": "#050505",
                    "paneProperties.backgroundType": "solid",
                    "paneProperties.vertGridProperties.color": "#151515",
                    "paneProperties.horzGridProperties.color": "#151515",
                    "mainSeriesProperties.candleStyle.upColor": "#ffd700",
                    "mainSeriesProperties.candleStyle.downColor": "#000000",
                    "mainSeriesProperties.candleStyle.borderUpColor": "#ffd700",
                    "mainSeriesProperties.candleStyle.borderDownColor": "#a1a1aa",
                    "mainSeriesProperties.candleStyle.wickUpColor": "#ffd700",
                    "mainSeriesProperties.candleStyle.wickDownColor": "#a1a1aa"
                }},
                "withdateranges": true,
                "hide_volume": false,
                "save_image": false,
                "details": false,
                "hotlist": false,
                "calendar": false
            }});
        </script>
    </div>
</body>
</html>"""

def get_lightweight_chart_html() -> str:
    js_bundle = _get_live_js_bundle()
    script_tag = f"<script>{js_bundle}</script>" if js_bundle else '<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>'
    
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>MT5 Live Broker Chart</title>
    {script_tag}
    <style>
        body, html {{
            margin: 0; padding: 0; width: 100%; height: 100%;
            background-color: #000000; overflow: hidden;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
        }}
        #chart {{ width: 100%; height: 100%; position: absolute; top: 0; left: 0; }}
        #badge {{
            position: absolute; top: 8px; left: 12px; z-index: 10;
            background: rgba(0, 0, 0, 0.90); border: 1px solid #1e293b;
            border-radius: 3px; padding: 5px 12px; font-size: 11px;
            color: #888888; font-family: 'Consolas', monospace; pointer-events: none;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.7);
        }}
        #badge span.val {{ color: #ffffff; font-weight: bold; }}
        #badge span.live {{ color: #00e676; font-weight: 800; animation: blink 1.2s infinite; }}
        @keyframes blink {{ 0% {{ opacity: 1; }} 50% {{ opacity: 0.3; }} 100% {{ opacity: 1; }} }}

        /* Institutional Minimalist Neural Diagnostic Card */
        #neural_diag_card {{
            position: absolute; top: 8px; right: 80px; z-index: 50;
            width: 310px;
            background: rgba(5, 5, 5, 0.94);
            border: 1px solid #222222;
            border-radius: 4px;
            padding: 8px 10px;
            font-family: 'Consolas', monospace;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.85);
            user-select: none;
        }}
        .card_header {{
            display: flex; justify-content: space-between; align-items: center;
            border-bottom: 1px solid #1a1a1a; padding-bottom: 5px; margin-bottom: 6px;
        }}
        .card_title {{
            font-size: 9.5px; font-weight: 800; color: #ffffff; letter-spacing: 0.8px;
            display: flex; align-items: center; gap: 6px;
        }}
        .pulse_dot {{ color: #00e676; font-size: 11px; }}
        .toggle_btn {{
            font-size: 9.5px; color: #888888; cursor: pointer; padding: 1px 4px;
        }}
        .toggle_btn:hover {{ color: #ffffff; }}
        .sec_label {{
            font-size: 8.5px; font-weight: 800; color: #64748b; letter-spacing: 0.6px; margin: 4px 0 2px 0;
        }}
        .diag_grid {{
            display: flex; flex-direction: column; gap: 2px; font-size: 9.5px;
        }}
        .diag_row {{
            display: flex; justify-content: space-between; align-items: center;
        }}
        .diag_row .key {{ color: #888888; }}
        .diag_row .val {{ color: #ffffff; font-weight: 600; }}
        .highlight_green {{ color: #00e676 !important; }}
        .highlight_blue {{ color: #38bdf8 !important; }}
        .divider {{ height: 1px; background: #1a1a1a; margin: 5px 0; }}
        .signal_container {{
            display: flex; justify-content: space-between; align-items: center;
            background: #000000; border: 1px solid #1f2937; padding: 4px 8px; border-radius: 3px; margin-bottom: 5px;
        }}
        .signal_action {{
            font-size: 11px; font-weight: 800; color: #ffffff; letter-spacing: 0.5px;
        }}
        .signal_conf {{
            font-size: 10px; font-weight: 700; color: #00e676;
        }}
        .probs_container {{
            display: flex; flex-direction: column; gap: 3px; margin-bottom: 5px;
        }}
        .prob_row {{
            display: flex; align-items: center; gap: 6px; font-size: 9px;
        }}
        .prob_label {{ width: 90px; color: #888888; white-space: nowrap; }}
        .prob_bar_bg {{
            flex: 1; height: 5px; background: #111111; border-radius: 2px; overflow: hidden;
        }}
        .prob_bar_fill {{ height: 100%; border-radius: 2px; transition: width 0.3s ease; }}
        .hold_fill {{ background: #64748b; }}
        .buy_fill {{ background: #ffd700; }}
        .sell_fill {{ background: #ff5252; }}
        .prob_pct {{ width: 38px; text-align: right; color: #ffffff; font-weight: 700; }}
        .mamba_grid {{
            display: flex; gap: 5px; margin-bottom: 5px;
        }}
        .mamba_box {{
            flex: 1; background: #000000; border: 1px solid #1a1a1a; padding: 3px 5px; border-radius: 2px;
        }}
        .mamba_title {{ font-size: 8px; color: #64748b; font-weight: 700; }}
        .mamba_val {{ font-size: 9.5px; color: #ffffff; font-weight: 700; }}
        .tag_safe {{ color: #00e676; font-size: 8px; }}
        .tag_danger {{ color: #ff5252; font-size: 8px; }}
        .mechanics_row {{
            display: flex; justify-content: space-between; font-size: 8.5px; color: #888888;
            border-top: 1px solid #151515; padding-top: 3px; margin-top: 2px;
        }}
        .mechanics_row b {{ color: #ffffff; }}
        .feature_grid {{
            display: flex; flex-direction: column; gap: 3px; font-size: 8.5px; margin-top: 3px;
        }}
        .feature_row {{
            display: flex; justify-content: space-between; align-items: center;
        }}
        .feature_row .f_key {{ color: #888888; font-size: 8.5px; }}
        .feature_row .f_val {{ color: #ffffff; font-weight: 700; font-size: 8.5px; }}
        #sniper_zone_band {{
            position: absolute; left: 0; right: 65px; pointer-events: none; z-index: 4; display: none;
            box-sizing: border-box;
        }}
    </style>
</head>
<body>
    <div id="badge">
        <div style="display: flex; align-items: center; gap: 8px;">
            <span class="live">● LIVE MT5</span>
            <span id="b_tf" style="color: #ffffff; font-weight: 700;">[VALETAX] XAU/USD M30</span>
            <span style="color: #334155;">|</span>
            <span>BID: <span id="b_bid" class="val">--</span></span>
            <span>ASK: <span id="b_ask" class="val">--</span></span>
            <span>SPD: <span id="b_spd" class="val">--</span></span>
        </div>
        <div id="ohlc_strip" style="display: flex; align-items: center; gap: 8px; margin-top: 4px; font-size: 10px; color: #64748b; border-top: 1px solid #1a1a1a; padding-top: 3px;">
            <span>O: <span id="ohlc_o" style="color: #cbd5e1;">--</span></span>
            <span>H: <span id="ohlc_h" style="color: #cbd5e1;">--</span></span>
            <span>L: <span id="ohlc_l" style="color: #cbd5e1;">--</span></span>
            <span>C: <span id="ohlc_c" style="color: #cbd5e1;">--</span></span>
            <span id="ohlc_chg" style="font-weight: 700; color: #888888;">--</span>
        </div>
    </div>

    <!-- Pinned Real-Time Neural Diagnostic & Raw Brain Card -->
    <div id="neural_diag_card">
        <div class="card_header">
            <div class="card_title">
                <span class="pulse_dot">●</span> SYSTEM DIAGNOSTIC // NEURAL BRAIN
            </div>
            <div id="btn_toggle_card" class="toggle_btn" onclick="toggleCard()">[—]</div>
        </div>
        <div id="card_content">
            <div class="sec_label">1. SYSTEM REAL-TIME DIAGNOSTIC</div>
            <div class="diag_grid">
                <div class="diag_row">
                    <span class="key">VPS Engine</span>
                    <span class="val highlight_green" id="vps_status">103.82.92.177 [ONLINE 🟢]</span>
                </div>
                <div class="diag_row">
                    <span class="key">Broker Native</span>
                    <span class="val" id="broker_status">MT5 Direct IPC</span>
                </div>
                <div class="diag_row">
                    <span class="key">Active Account</span>
                    <span class="val" id="acc_status">Connected (MT5 IPC)</span>
                </div>
                <div class="diag_row">
                    <span class="key">Kinetic OMS</span>
                    <span class="val highlight_blue" id="oms_status">Stage 0 • Standby</span>
                </div>
                <div class="diag_row">
                    <span class="key">News Gate</span>
                    <span class="val highlight_green" id="news_gate">CLEAR (No Blackout)</span>
                </div>
            </div>

            <div class="divider"></div>

            <div class="sec_label">2. ML/DL PREDICTION (RAW BRAIN)</div>
            <div class="signal_container">
                <div class="signal_action" id="ml_action">HOLD / NEUTRAL</div>
                <div class="signal_conf" id="ml_conf">CONF: 76.5%</div>
            </div>

            <div class="probs_container">
                <div class="prob_row">
                    <span class="prob_label">HOLD (NEUTRAL)</span>
                    <div class="prob_bar_bg"><div class="prob_bar_fill hold_fill" id="bar_hold" style="width: 76.5%;"></div></div>
                    <span class="prob_pct" id="pct_hold">76.5%</span>
                </div>
                <div class="prob_row">
                    <span class="prob_label">BUY (+2.7R)</span>
                    <div class="prob_bar_bg"><div class="prob_bar_fill buy_fill" id="bar_buy" style="width: 14.8%;"></div></div>
                    <span class="prob_pct" id="pct_buy">14.8%</span>
                </div>
                <div class="prob_row">
                    <span class="prob_label">SELL (-2.7R)</span>
                    <div class="prob_bar_bg"><div class="prob_bar_fill sell_fill" id="bar_sell" style="width: 8.7%;"></div></div>
                    <span class="prob_pct" id="pct_sell">8.7%</span>
                </div>
            </div>

            <div class="mamba_grid">
                <div class="mamba_box">
                    <div class="mamba_title">MAMBA BULL TRAP</div>
                    <div class="mamba_val" id="mamba_bull">3.4% <span class="tag_safe">[SAFE]</span></div>
                </div>
                <div class="mamba_box">
                    <div class="mamba_title">MAMBA BEAR TRAP</div>
                    <div class="mamba_val" id="mamba_bear">4.8% <span class="tag_safe">[SAFE]</span></div>
                </div>
            </div>

            <div class="mechanics_row">
                <span>ATR: <b id="val_atr">$18.50</b></span>
                <span>•</span>
                <span>SL: <b id="val_sl">20.00p</b></span>
                <span>•</span>
                <span>TP: <b id="val_tp">+2.7R Runner</b></span>
            </div>

            <div class="divider"></div>

            <div class="sec_label" style="color: #38bdf8;">3. PANDUAN MASUK POSISI (CONF >= 60%)</div>
            <div id="advisor_box" style="background: #09090b; border: 1px solid #1f2937; border-radius: 3px; padding: 5px 8px; font-size: 9px; margin-bottom: 5px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                    <span style="color: #888888;">Area Masuk</span>
                    <span id="adv_zone" style="color: #ffffff; font-weight: 700;">--</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                    <span style="color: #888888;">Waktu Masuk</span>
                    <span id="adv_action" style="color: #ffd700; font-weight: 700;">Standby (Di bawah 60%)</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                    <span style="color: #888888;">Batas Rugi (SL)</span>
                    <span id="adv_sl" style="color: #ff5252; font-weight: 700;">--</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #888888;">Target Untung (TP)</span>
                    <span id="adv_tp" style="color: #00e676; font-weight: 700;">--</span>
                </div>
            </div>

            <div class="divider"></div>

            <div class="sec_label">4. ML FEATURE WEIGHTS & SMC STRUCTURE</div>
            <div class="feature_grid">
                <div class="feature_row">
                    <span class="f_key">SMI Momentum</span>
                    <span class="f_val" id="feat_smi">Neutral (0.0)</span>
                </div>
                <div class="feature_row">
                    <span class="f_key">MA Cross (9x21)</span>
                    <span class="f_val" id="feat_ma">Flat (0.0x ATR)</span>
                </div>
                <div class="feature_row">
                    <span class="f_key">Multi-Trend (EMA)</span>
                    <span class="f_val" id="feat_trend">Neutral / Sideways</span>
                </div>
                <div class="feature_row">
                    <span class="f_key">Order Block / SMC</span>
                    <span class="f_val" id="feat_ob">Equilibrium / Fair Value</span>
                </div>
            </div>
        </div>
    </div>

    <div id="chart">
        <div id="sniper_zone_band">
            <div id="sniper_zone_label" style="position: absolute; left: 12px; top: 3px; font-size: 9.5px; font-family: 'Consolas', monospace; font-weight: 800; padding: 2px 8px; border-radius: 2px;"></div>
        </div>
    </div>

    <script>
        let chart = null;
        let candleSeries = null;
        let entryLine = null;
        let slLine = null;
        let tpLine = null;
        let sniperState = null;
        let sniperEntryLine = null;
        let sniperSLLine = null;
        let sniperTPLine = null;

        function initChart() {{
            if (chart) return;
            const container = document.getElementById('chart');
            if (!container) return;

            chart = LightweightCharts.createChart(container, {{
                width: container.clientWidth || 800,
                height: container.clientHeight || 500,
                layout: {{
                    background: {{ type: 'solid', color: '#000000' }},
                    textColor: '#64748b',
                    fontSize: 11,
                    fontFamily: 'Consolas, monospace',
                }},
                grid: {{
                    vertLines: {{ color: 'rgba(255, 255, 255, 0.025)' }},
                    horzLines: {{ color: 'rgba(255, 255, 255, 0.025)' }},
                }},
                crosshair: {{
                    mode: LightweightCharts.CrosshairMode.Normal,
                    vertLine: {{ color: 'rgba(255, 255, 255, 0.22)', width: 1, style: LightweightCharts.LineStyle.Dashed }},
                    horzLine: {{ color: 'rgba(255, 255, 255, 0.22)', width: 1, style: LightweightCharts.LineStyle.Dashed }},
                }},
                rightPriceScale: {{
                    borderColor: '#1a1a1a',
                    autoScale: true,
                    scaleMargins: {{
                        top: 0.16,
                        bottom: 0.08,
                    }},
                }},
                timeScale: {{
                    borderColor: '#1a1a1a',
                    timeVisible: true,
                    secondsVisible: false,
                    rightOffset: 10,
                    barSpacing: 9,
                    minBarSpacing: 3,
                }},
                watermark: {{
                    visible: true,
                    fontSize: 22,
                    horzAlign: 'center',
                    vertAlign: 'center',
                    color: 'rgba(255, 255, 255, 0.02)',
                    text: 'FLOWDEV FRAME // MT5 DIRECT (VALETAX)',
                }},
            }});

            candleSeries = chart.addCandlestickSeries({{
                upColor: '#ffd700',
                downColor: '#000000',
                borderVisible: true,
                borderUpColor: '#ffd700',
                borderDownColor: '#a1a1aa',
                wickUpColor: '#ffd700',
                wickDownColor: '#a1a1aa',
                priceFormat: {{
                    type: 'price',
                    precision: 2,
                    minMove: 0.01,
                }},
            }});

            chart.subscribeCrosshairMove(param => {{
                if (!param || !param.time || !param.seriesData || !param.seriesData.get(candleSeries)) {{
                    return;
                }}
                const d = param.seriesData.get(candleSeries);
                if (d) {{
                    const o = Number(d.open).toFixed(2);
                    const h = Number(d.high).toFixed(2);
                    const l = Number(d.low).toFixed(2);
                    const c = Number(d.close).toFixed(2);
                    const chg = ((d.close - d.open) / d.open) * 100;
                    document.getElementById('ohlc_o').innerText = o;
                    document.getElementById('ohlc_h').innerText = h;
                    document.getElementById('ohlc_l').innerText = l;
                    document.getElementById('ohlc_c').innerText = c;
                    const elChg = document.getElementById('ohlc_chg');
                    elChg.innerText = (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%';
                    elChg.style.color = chg >= 0 ? '#ffffff' : '#a1a1aa';
                }}
            }});

            chart.timeScale().subscribeVisibleLogicalRangeChange(() => {{
                updateSniperZonePosition();
            }});

            const ro = new ResizeObserver(entries => {{
                for (const entry of entries) {{
                    const width = entry.contentRect.width;
                    const height = entry.contentRect.height;
                    if (chart && width > 10 && height > 10) {{
                        chart.resize(width, height);
                        updateSniperZonePosition();
                    }}
                }}
            }});
            ro.observe(container);
            window.addEventListener('resize', () => {{
                if (chart && container) {{
                    chart.resize(container.clientWidth, container.clientHeight);
                    updateSniperZonePosition();
                }}
            }});
        }}

        function loadCandles(candles) {{
            if (!candleSeries) initChart();
            if (!candleSeries || !candles || candles.length === 0) return;
            try {{
                const clean = [];
                const seen = new Set();
                candles.sort((a, b) => Number(a.time) - Number(b.time));
                for (let i = 0; i < candles.length; i++) {{
                    const c = candles[i];
                    const t = parseInt(c.time);
                    if (isNaN(t) || seen.has(t)) continue;
                    const o = parseFloat(c.open);
                    const h = parseFloat(c.high);
                    const l = parseFloat(c.low);
                    const cl = parseFloat(c.close);
                    if (isNaN(o) || isNaN(h) || isNaN(l) || isNaN(cl)) continue;
                    seen.add(t);
                    clean.push({{ time: t, open: o, high: h, low: l, close: cl }});
                }}
                if (clean.length > 0) {{
                    candleSeries.setData(clean);
                    chart.timeScale().fitContent();
                    const last = clean[clean.length - 1];
                    document.getElementById('ohlc_o').innerText = last.open.toFixed(2);
                    document.getElementById('ohlc_h').innerText = last.high.toFixed(2);
                    document.getElementById('ohlc_l').innerText = last.low.toFixed(2);
                    document.getElementById('ohlc_c').innerText = last.close.toFixed(2);
                    const chg = ((last.close - last.open) / last.open) * 100;
                    const elChg = document.getElementById('ohlc_chg');
                    elChg.innerText = (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%';
                    elChg.style.color = chg >= 0 ? '#ffd700' : '#a1a1aa';
                    updateSniperZonePosition();
                }}
            }} catch (e) {{
                console.error("loadCandles error:", e);
            }}
        }}

        function updateCandle(c) {{
            if (!candleSeries) initChart();
            if (!candleSeries || !c) return;
            try {{
                const t = parseInt(c.time);
                if (isNaN(t)) return;
                candleSeries.update({{
                    time: t,
                    open: parseFloat(c.open),
                    high: parseFloat(c.high),
                    low: parseFloat(c.low),
                    close: parseFloat(c.close)
                }});
                updateSniperZonePosition();
            }} catch (e) {{
                console.error("updateCandle error:", e);
            }}
        }}

        function updateCandleWithHUD(c, bid, ask, spd) {{
            updateCandle(c);
            updateTickHUD(bid, ask, spd);
        }}

        function updateTickHUD(bid, ask, spd) {{
            const b1 = document.getElementById('b_bid');
            if (b1) {{
                b1.innerText = Number(bid).toFixed(2);
                document.getElementById('b_ask').innerText = Number(ask).toFixed(2);
                document.getElementById('b_spd').innerText = '$' + Number(spd).toFixed(2);
            }}
        }}

        function setOrderLines(entry, sl, tp, dir, lot) {{
            clearOrderLines();
            if (!candleSeries) return;

            const isBuy = (dir === 'BUY');
            const entryColor = isBuy ? '#ffd700' : '#ff9100';

            entryLine = candleSeries.createPriceLine({{
                price: parseFloat(entry),
                color: entryColor,
                lineWidth: 2,
                lineStyle: LightweightCharts.LineStyle.Solid,
                axisLabelVisible: true,
                title: `${{dir}} ${{lot}}L @ ${{Number(entry).toFixed(2)}}`,
            }});

            if (sl && sl > 0) {{
                slLine = candleSeries.createPriceLine({{
                    price: parseFloat(sl),
                    color: '#ff1744',
                    lineWidth: 2,
                    lineStyle: LightweightCharts.LineStyle.Dashed,
                    axisLabelVisible: true,
                    title: `SL: ${{Number(sl).toFixed(2)}}`,
                }});
            }}

            if (tp && tp > 0) {{
                tpLine = candleSeries.createPriceLine({{
                    price: parseFloat(tp),
                    color: '#00e676',
                    lineWidth: 2,
                    lineStyle: LightweightCharts.LineStyle.Dashed,
                    axisLabelVisible: true,
                    title: `TP (+2.7R): ${{Number(tp).toFixed(2)}}`,
                }});
            }}
        }}

        function updateSLLine(new_sl, stageTitle) {{
            if (slLine) {{
                slLine.applyOptions({{
                    price: parseFloat(new_sl),
                    title: `SL [${{stageTitle}}] @ ${{Number(new_sl).toFixed(2)}}`,
                }});
            }}
        }}

        function clearOrderLines() {{
            if (candleSeries) {{
                if (entryLine) {{ candleSeries.removePriceLine(entryLine); entryLine = null; }}
                if (slLine) {{ candleSeries.removePriceLine(slLine); slLine = null; }}
                if (tpLine) {{ candleSeries.removePriceLine(tpLine); tpLine = null; }}
            }}
        }}

        function updateSniperZonePosition() {{
            const band = document.getElementById('sniper_zone_band');
            if (!band) return;
            if (!chart || !candleSeries || !sniperState || !sniperState.is_active) {{
                band.style.display = 'none';
                return;
            }}
            try {{
                const y1 = candleSeries.priceToCoordinate(parseFloat(sniperState.entry_max));
                const y2 = candleSeries.priceToCoordinate(parseFloat(sniperState.entry_min));
                const lbl = document.getElementById('sniper_zone_label');
                if (y1 !== null && y2 !== null && !isNaN(y1) && !isNaN(y2)) {{
                    const top = Math.min(y1, y2);
                    const height = Math.max(8, Math.abs(y2 - y1));
                    band.style.top = top + 'px';
                    band.style.height = height + 'px';
                    const isBuy = (sniperState.direction === 'BUY');
                    band.style.backgroundColor = isBuy ? 'rgba(0, 230, 118, 0.15)' : 'rgba(255, 82, 82, 0.15)';
                    band.style.borderTop = isBuy ? '1px dashed #00e676' : '1px dashed #ff5252';
                    band.style.borderBottom = isBuy ? '1px dashed #00e676' : '1px dashed #ff5252';
                    band.style.display = 'block';

                    if (lbl) {{
                        lbl.innerText = `AREA MASUK ${{isBuy ? 'BELI' : 'JUAL'}}: $${{Number(sniperState.entry_min).toFixed(2)}} - $${{Number(sniperState.entry_max).toFixed(2)}}`;
                        lbl.style.color = isBuy ? '#00e676' : '#ff5252';
                        lbl.style.background = isBuy ? 'rgba(0, 230, 118, 0.20)' : 'rgba(255, 82, 82, 0.20)';
                    }}
                }} else {{
                    band.style.display = 'none';
                }}
            }} catch (e) {{
                console.error("updateSniperZonePosition error:", e);
            }}
        }}

        function renderSniperPriceLines(adv) {{
            clearSniperPriceLines();
            if (!candleSeries || !adv || !adv.is_active) return;

            const isBuy = (adv.direction === 'BUY');
            const entryColor = isBuy ? '#00e676' : '#ff5252';

            sniperEntryLine = candleSeries.createPriceLine({{
                price: parseFloat(adv.optimal_entry_price),
                color: entryColor,
                lineWidth: 2,
                lineStyle: LightweightCharts.LineStyle.Solid,
                axisLabelVisible: true,
                title: `HARGA MASUK: $${{Number(adv.optimal_entry_price).toFixed(2)}}`,
            }});

            if (adv.stop_loss_price && adv.stop_loss_price > 0) {{
                sniperSLLine = candleSeries.createPriceLine({{
                    price: parseFloat(adv.stop_loss_price),
                    color: '#ff1744',
                    lineWidth: 2,
                    lineStyle: LightweightCharts.LineStyle.Dashed,
                    axisLabelVisible: true,
                    title: `BATAS RUGI (SL): $${{Number(adv.stop_loss_price).toFixed(2)}}`,
                }});
            }}

            if (adv.take_profit_price && adv.take_profit_price > 0) {{
                sniperTPLine = candleSeries.createPriceLine({{
                    price: parseFloat(adv.take_profit_price),
                    color: '#00e676',
                    lineWidth: 2,
                    lineStyle: LightweightCharts.LineStyle.Dashed,
                    axisLabelVisible: true,
                    title: `TARGET UNTUNG (TP): $${{Number(adv.take_profit_price).toFixed(2)}}`,
                }});
            }}
        }}

        function clearSniperPriceLines() {{
            if (candleSeries) {{
                if (sniperEntryLine) {{ candleSeries.removePriceLine(sniperEntryLine); sniperEntryLine = null; }}
                if (sniperSLLine) {{ candleSeries.removePriceLine(sniperSLLine); sniperSLLine = null; }}
                if (sniperTPLine) {{ candleSeries.removePriceLine(sniperTPLine); sniperTPLine = null; }}
            }}
        }}

        function updateAdvisorHUD(adv) {{
            if (!adv || !adv.is_active) {{
                setTxt('adv_zone', '--');
                setTxt('adv_action', 'Standby (Belum ada sinyal >= 60%)');
                setColor('adv_action', '#94a3b8');
                setTxt('adv_sl', '--');
                setTxt('adv_tp', '--');
                clearSniperPriceLines();
                sniperState = null;
                updateSniperZonePosition();
                return;
            }}

            sniperState = adv;
            const isBuy = (adv.direction === 'BUY');
            const zMin = Number(adv.entry_min).toFixed(2);
            const zMax = Number(adv.entry_max).toFixed(2);
            setTxt('adv_zone', `$${{zMin}} - $${{zMax}}`);
            setColor('adv_zone', isBuy ? '#00e676' : '#ff5252');

            setTxt('adv_action', adv.action_advice || 'Siap Eksekusi');
            setColor('adv_action', (adv.action_advice && adv.action_advice.includes('Bisa Masuk')) ? '#00e676' : '#ffd700');

            setTxt('adv_sl', `$${{Number(adv.stop_loss_price).toFixed(2)}}`);
            setTxt('adv_tp', `$${{Number(adv.take_profit_price).toFixed(2)}}`);

            renderSniperPriceLines(adv);
            updateSniperZonePosition();
        }}

        function toggleCard() {{
            const content = document.getElementById('card_content');
            const btn = document.getElementById('btn_toggle_card');
            if (!content || !btn) return;
            if (content.style.display === 'none') {{
                content.style.display = 'block';
                btn.innerText = '[—]';
            }} else {{
                content.style.display = 'none';
                btn.innerText = '[+]';
            }}
        }}

        function setTxt(id, val) {{
            const el = document.getElementById(id);
            if (el && el.innerText !== val) el.innerText = val;
        }}
        function setHtml(id, val) {{
            const el = document.getElementById(id);
            if (el && el.innerHTML !== val) el.innerHTML = val;
        }}
        function setWidth(id, val) {{
            const el = document.getElementById(id);
            if (el && el.style.width !== val) el.style.width = val;
        }}
        function setColor(id, col) {{
            const el = document.getElementById(id);
            if (el && el.style.color !== col) el.style.color = col;
        }}

        function updateNeuralDiagnosticCard(payload) {{
            if (!payload) return;
            const diag = payload.diag || {{}};
            const ml = payload.ml || {{}};

            // 1. System Diagnostics
            if (diag.vps_status) {{
                setTxt('vps_status', diag.vps_status);
                if (diag.vps_status.includes('ONLINE')) {{
                    setColor('vps_status', '#00e676');
                }} else {{
                    setColor('vps_status', '#94a3b8');
                }}
            }}
            if (diag.broker_status) setTxt('broker_status', diag.broker_status);
            if (diag.acc_status) setTxt('acc_status', diag.acc_status);
            if (diag.oms_status) setTxt('oms_status', diag.oms_status);
            if (diag.news_gate) setTxt('news_gate', diag.news_gate);

            // 2. ML/DL Raw Prediction
            if (ml.action) {{
                setTxt('ml_action', ml.action);
                if (ml.action.includes('TRAP')) {{
                    setColor('ml_action', '#ffd700');
                }} else if (ml.action.includes('BUY')) {{
                    setColor('ml_action', '#00e676');
                }} else if (ml.action.includes('SELL')) {{
                    setColor('ml_action', '#ff5252');
                }} else {{
                    setColor('ml_action', '#ffffff');
                }}
            }}
            if (ml.conf !== undefined) {{
                setTxt('ml_conf', 'CONF: ' + Number(ml.conf).toFixed(1) + '%');
                if (ml.action && ml.action.includes('BUY')) {{
                    setColor('ml_conf', '#00e676');
                }} else if (ml.action && ml.action.includes('SELL')) {{
                    setColor('ml_conf', '#ff5252');
                }} else {{
                    setColor('ml_conf', '#94a3b8');
                }}
            }}

            // Raw Probabilities
            if (ml.prob_hold !== undefined) {{
                const pHold = Math.min(100, Math.max(0, Number(ml.prob_hold)));
                setWidth('bar_hold', pHold.toFixed(1) + '%');
                setTxt('pct_hold', pHold.toFixed(1) + '%');
            }}
            if (ml.prob_buy !== undefined) {{
                const pBuy = Math.min(100, Math.max(0, Number(ml.prob_buy)));
                setWidth('bar_buy', pBuy.toFixed(1) + '%');
                setTxt('pct_buy', pBuy.toFixed(1) + '%');
            }}
            if (ml.prob_sell !== undefined) {{
                const pSell = Math.min(100, Math.max(0, Number(ml.prob_sell)));
                setWidth('bar_sell', pSell.toFixed(1) + '%');
                setTxt('pct_sell', pSell.toFixed(1) + '%');
            }}

            // Mamba SSM Trap Spotter
            if (ml.mamba_bull !== undefined) {{
                const val = Number(ml.mamba_bull);
                const tag = val > 35 ? '<span class=\"tag_danger\">[TRAP DETECTED]</span>' : '<span class=\"tag_safe\">[SAFE]</span>';
                setHtml('mamba_bull', val.toFixed(1) + '% ' + tag);
            }}
            if (ml.mamba_bear !== undefined) {{
                const val = Number(ml.mamba_bear);
                const tag = val > 35 ? '<span class=\"tag_danger\">[TRAP DETECTED]</span>' : '<span class=\"tag_safe\">[SAFE]</span>';
                setHtml('mamba_bear', val.toFixed(1) + '% ' + tag);
            }}

            // Dynamic Mechanics
            if (ml.atr) setTxt('val_atr', ml.atr);
            if (ml.sl_pips) setTxt('val_sl', ml.sl_pips);
            if (ml.tp_info) setTxt('val_tp', ml.tp_info);

            // 3. Quantitative ML Feature Pipeline Assessments
            if (ml.smi_desc) {{
                setTxt('feat_smi', ml.smi_desc);
                if (ml.smi_desc.includes('Bull')) setColor('feat_smi', '#00e676');
                else if (ml.smi_desc.includes('Bear')) setColor('feat_smi', '#ff5252');
                else if (ml.smi_desc.includes('Overbought') || ml.smi_desc.includes('Oversold')) setColor('feat_smi', '#ffd700');
                else setColor('feat_smi', '#94a3b8');
            }}
            if (ml.ma_cross_desc) {{
                setTxt('feat_ma', ml.ma_cross_desc);
                if (ml.ma_cross_desc.includes('Golden')) setColor('feat_ma', '#00e676');
                else if (ml.ma_cross_desc.includes('Death')) setColor('feat_ma', '#ff5252');
                else setColor('feat_ma', '#94a3b8');
            }}
            if (ml.trend_desc) {{
                setTxt('feat_trend', ml.trend_desc);
                if (ml.trend_desc.includes('Strong Bull') || ml.trend_desc.includes('Bull Bias')) setColor('feat_trend', '#00e676');
                else if (ml.trend_desc.includes('Strong Bear') || ml.trend_desc.includes('Bear Bias')) setColor('feat_trend', '#ff5252');
                else setColor('feat_trend', '#94a3b8');
            }}
            if (ml.ob_desc) {{
                setTxt('feat_ob', ml.ob_desc);
                if (ml.ob_desc.includes('Demand') || ml.ob_desc.includes('Discount')) setColor('feat_ob', '#38bdf8');
                else if (ml.ob_desc.includes('Supply') || ml.ob_desc.includes('Premium')) setColor('feat_ob', '#f43f5e');
                else setColor('feat_ob', '#cbd5e1');
            }}

            // 4. Standalone Precision Entry Advisor (Confidence >= 60%)
            const adv = payload.entry_advisor || ml.entry_advisor;
            updateAdvisorHUD(adv);
        }}

        // Card Draggable Handler
        (function makeDraggable() {{
            const card = document.getElementById('neural_diag_card');
            const header = document.querySelector('.card_header');
            if (!card || !header) return;
            let isDragging = false;
            let startX, startY, origX, origY;
            header.style.cursor = 'move';
            header.addEventListener('mousedown', (e) => {{
                if (e.target && e.target.id === 'btn_toggle_card') return;
                isDragging = true;
                startX = e.clientX;
                startY = e.clientY;
                origX = card.offsetLeft;
                origY = card.offsetTop;
                card.style.right = 'auto';
                card.style.left = origX + 'px';
                card.style.top = origY + 'px';
                e.preventDefault();
            }});
            window.addEventListener('mousemove', (e) => {{
                if (!isDragging) return;
                const dx = e.clientX - startX;
                const dy = e.clientY - startY;
                card.style.left = Math.max(0, origX + dx) + 'px';
                card.style.top = Math.max(0, origY + dy) + 'px';
            }});
            window.addEventListener('mouseup', () => {{
                isDragging = false;
            }});
        }})();

        window.onload = initChart;
    </script>
</body>
</html>"""


class TradeOverlayCard(QFrame):
    """
    Floating institutional HUD pinned over the live chart canvas.
    Displays active trade levels (Entry, SL, TP, RR, floating PnL) in both
    TradingView and Flowdev OMS modes.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setStyleSheet("""
            TradeOverlayCard {
                background-color: rgba(5, 5, 5, 0.96);
                border: 1px solid #242424;
                border-radius: 6px;
            }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        # Header row: Direction & Lot | PnL
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        self.lbl_dir = QLabel("BUY 0.01L")
        self.lbl_dir.setStyleSheet("""
            background-color: #1e3a8a; color: #93c5fd; font-weight: 800;
            padding: 3px 8px; border-radius: 3px; font-size: 11px; font-family: monospace;
        """)
        top_row.addWidget(self.lbl_dir)

        self.lbl_pnl = QLabel("+$0.00")
        self.lbl_pnl.setStyleSheet("font-size: 13px; font-weight: 800; font-family: monospace; color: #00e676;")
        top_row.addWidget(self.lbl_pnl)
        top_row.addStretch()

        self.lbl_stage = QLabel("STAGE 0")
        self.lbl_stage.setStyleSheet("color: #38bdf8; font-size: 9.5px; font-family: monospace; font-weight: 700; background: #0c1c2e; padding: 2px 6px; border-radius: 2px; border: 1px solid #1e3a5f;")
        top_row.addWidget(self.lbl_stage)
        layout.addLayout(top_row)

        # Levels grid: TP, ENTRY, SL
        self.lbl_tp = QLabel("🟢 TP (+2.7R): $0.00")
        self.lbl_tp.setStyleSheet("color: #00e676; font-size: 10.5px; font-family: monospace; font-weight: 700;")
        layout.addWidget(self.lbl_tp)

        self.lbl_entry = QLabel("🔵 ENTRY:     $0.00")
        self.lbl_entry.setStyleSheet("color: #93c5fd; font-size: 10.5px; font-family: monospace; font-weight: 600;")
        layout.addWidget(self.lbl_entry)

        self.lbl_sl = QLabel("🔴 SL:         $0.00")
        self.lbl_sl.setStyleSheet("color: #ff5252; font-size: 10.5px; font-family: monospace; font-weight: 700;")
        layout.addWidget(self.lbl_sl)

        self.set_standby()

    def set_standby(self):
        self.hide()

    def update_position(self, pos: dict, live_price: Optional[float] = None):
        if not pos or not pos.get("direction"):
            self.set_standby()
            return

        d = str(pos.get("direction", "BUY")).upper()
        lot = float(pos.get("lot", 0.01))
        ep = float(pos.get("entry_price", 0.0))
        sl = float(pos.get("current_sl", pos.get("sl_price", 0.0)))
        tp = float(pos.get("current_tp", pos.get("tp_price", 0.0)))
        pnl = float(pos.get("floating_pnl", 0.0))
        r_val = float(pos.get("floating_r", 0.0))

        if d == "BUY":
            self.lbl_dir.setText(f"BUY {lot:.2f}L")
            self.lbl_dir.setStyleSheet("background-color: #1e3a8a; color: #93c5fd; font-weight: 800; padding: 3px 8px; border-radius: 3px; font-size: 11px; font-family: monospace;")
        else:
            self.lbl_dir.setText(f"SELL {lot:.2f}L")
            self.lbl_dir.setStyleSheet("background-color: #7c2d12; color: #fdba74; font-weight: 800; padding: 3px 8px; border-radius: 3px; font-size: 11px; font-family: monospace;")

        pnl_col = "#00e676" if pnl >= 0 else "#ff5252"
        self.lbl_pnl.setText(f"{'+' if pnl>=0 else ''}${pnl:,.2f} ({r_val:+.2f}R)")
        self.lbl_pnl.setStyleSheet(f"font-size: 13px; font-weight: 800; font-family: monospace; color: {pnl_col};")

        tp_diff = abs(tp - ep)
        sl_diff = abs(ep - sl)
        self.lbl_tp.setText(f"🟢 TP (+2.7R): ${tp:,.2f}  (+${tp_diff:.2f})")
        mkt_str = f"  [MKT: ${live_price:,.2f}]" if live_price else ""
        self.lbl_entry.setText(f"🔵 ENTRY:     ${ep:,.2f}{mkt_str}")
        self.lbl_sl.setText(f"🔴 SL:         ${sl:,.2f}  (-${sl_diff:.2f})")

        stage = "STAGE 0: INITIAL SL"
        if pos.get("trail_activated"):
            stage = "STAGE 3: TRAILING"
        elif pos.get("ratchet_activated"):
            stage = "STAGE 2: RATCHET"
        elif pos.get("be_activated"):
            stage = "STAGE 1: MICRO-BE"
        elif pos.get("stale_decay_activated"):
            stage = "STAGE 4: STALE"
        self.lbl_stage.setText(stage)

        self.adjustSize()
        self.show()
        self.raise_()

    def update_sl(self, new_sl: float, stage_title: str):
        self.lbl_sl.setText(f"🔴 SL [{stage_title}]: ${new_sl:,.2f}")
        self.lbl_stage.setText(stage_title)
        self.adjustSize()


class LiveRealtimeChartWidget(QWidget):
    timeframe_changed = Signal(str)

    def __init__(self, parent=None, default_symbol: str = "XAUUSD"):
        super().__init__(parent)
        self.default_symbol = default_symbol
        self.symbol = default_symbol
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.current_timeframe = "30M"
        self.chart_mode = "flowdev_oms"  # 100% MT5 Broker Native Canvas
        self.candles_history: List[Dict[str, Any]] = []
        self.active_position: Optional[Dict[str, Any]] = None

        # -------------------------------------------------------------
        # 1. Institutional Multi-Timeframe Toolbar (Super Compact & Pure Black)
        # -------------------------------------------------------------
        self.toolbar = QFrame()
        self.toolbar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toolbar.setFixedHeight(30)
        self.toolbar.setStyleSheet("""
            QFrame {
                background-color: #000000;
                border-bottom: 1px solid #1c1c1f;
                padding: 1px 4px;
            }
        """)
        tb_layout = QHBoxLayout(self.toolbar)
        tb_layout.setContentsMargins(4, 1, 4, 1)
        tb_layout.setSpacing(4)

        lbl_tf = QLabel("TF:")
        lbl_tf.setStyleSheet("color: #52525b; font-size: 9.5px; font-weight: 700; font-family: monospace;")
        tb_layout.addWidget(lbl_tf)

        self.tf_buttons = {}
        self.tf_group = QButtonGroup(self)
        self.tf_group.setExclusive(True)

        timeframes = [("1M", "1"), ("5M", "5"), ("15M", "15"), ("30M", "30"), ("1H", "60"), ("4H", "240"), ("1D", "D")]
        for tf_label, tv_res in timeframes:
            btn = QPushButton(tf_label)
            btn.setCheckable(True)
            btn.setChecked(tf_label == "30M")
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #000000; border: 1px solid #1c1c1f;
                    color: #71717a; font-size: 9.5px; font-weight: 700;
                    padding: 2px 6px; border-radius: 2px; font-family: monospace;
                }
                QPushButton:hover { background-color: #09090b; color: #e4e4e7; border-color: #27272a; }
                QPushButton:checked {
                    background-color: #141416; border: 1px solid #3f3f46;
                    color: #ffffff; font-weight: 800;
                }
            """)
            btn.clicked.connect(lambda _, l=tf_label: self.set_timeframe(l))
            self.tf_group.addButton(btn)
            self.tf_buttons[tf_label] = btn
            tb_layout.addWidget(btn)

        tb_layout.addSpacing(6)

        # Broker Feed Badge (Clean Institutional Monospace Tag)
        self.lbl_broker_badge = QLabel("[MT5 NATIVE // DIRECT EXECUTION]")
        self.lbl_broker_badge.setStyleSheet("""
            color: #22c55e; font-size: 9px; font-weight: 700; font-family: monospace;
            background: #000000; border: 1px solid #14532d; padding: 2px 6px; border-radius: 2px;
        """)
        tb_layout.addWidget(self.lbl_broker_badge)

        tb_layout.addStretch()

        # Engine Safety Tag (Crisp, Non-buzzword Institutional Tag)
        lbl_safety = QLabel("[TIMEFRAME: M30 LOCKED]")
        lbl_safety.setStyleSheet("color: #71717a; font-size: 9px; font-weight: 700; font-family: monospace; background: #000000; padding: 2px 6px; border: 1px solid #1c1c1f; border-radius: 2px;")
        tb_layout.addWidget(lbl_safety)

        layout.addWidget(self.toolbar)

        # -------------------------------------------------------------
        # 2. Web Engine View & Floating Order Overlay
        # -------------------------------------------------------------
        self.web_view = QWebEngineView(self)
        self.web_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.web_view.setMinimumHeight(250)
        self.web_view.setContextMenuPolicy(Qt.NoContextMenu)
        self.web_view.loadFinished.connect(self._on_web_loaded)
        layout.addWidget(self.web_view)

        # Visual SL/TP Floating Card
        self.overlay_card = TradeOverlayCard(self.web_view)

        self._reload_chart_html()

    def _on_web_loaded(self, ok: bool):
        if not ok:
            return
        if self.candles_history:
            data_json = json.dumps(self.candles_history)
            self.web_view.page().runJavaScript(f"if (typeof loadCandles === 'function') {{ loadCandles({data_json}); }}")
        if self.active_position:
            pos = self.active_position
            p_dir = pos.get("direction", "BUY")
            p_ep = float(pos.get("entry_price", 0.0))
            p_sl = float(pos.get("current_sl", pos.get("sl_price", 0.0)))
            p_tp = float(pos.get("current_tp", pos.get("tp_price", 0.0)))
            p_lot = float(pos.get("lot", 0.01))
            self.web_view.page().runJavaScript(f"if (typeof setOrderLines === 'function') {{ setOrderLines({p_ep}, {p_sl}, {p_tp}, '{p_dir}', {p_lot}); }}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_overlay()

    def _reposition_overlay(self):
        if hasattr(self, "overlay_card") and self.overlay_card:
            # Anchor to top-left right under the OHLC bar so it never overlaps the Neural Diagnostic Card
            self.overlay_card.move(12, 68)
            self.overlay_card.raise_()

    def set_symbol(self, symbol: str):
        self.symbol = symbol.upper()

    def _reload_chart_html(self):
        self.web_view.setHtml(get_lightweight_chart_html())
        if self.active_position:
            self.overlay_card.update_position(self.active_position)
            self._reposition_overlay()

    def set_timeframe(self, tf_label: str):
        self.current_timeframe = tf_label
        if tf_label in self.tf_buttons:
            self.tf_buttons[tf_label].setChecked(True)
        self.web_view.page().runJavaScript(f"const b = document.getElementById('b_tf'); if (b) b.innerText = '[VALETAX] XAU/USD {tf_label}';")
        self.timeframe_changed.emit(tf_label)

    def set_initial_candles(self, candles: List[Dict[str, Any]]):
        self.candles_history = list(candles)
        if self.chart_mode == "flowdev_oms":
            data_json = json.dumps(candles)
            js = f"if (typeof loadCandles === 'function') {{ loadCandles({data_json}); }}"
            self.web_view.page().runJavaScript(js)
            if self.active_position:
                pos = self.active_position
                p_dir = pos.get("direction", "BUY")
                p_ep = float(pos.get("entry_price", 0.0))
                p_sl = float(pos.get("current_sl", pos.get("sl_price", 0.0)))
                p_tp = float(pos.get("current_tp", pos.get("tp_price", 0.0)))
                p_lot = float(pos.get("lot", 0.01))
                self.draw_order_lines(p_dir, p_ep, p_sl, p_tp, p_lot)

    def on_tick(self, tick_data: dict):
        if self.chart_mode == "flowdev_oms":
            bid = tick_data.get("bid", 0.0)
            ask = tick_data.get("ask", 0.0)
            spd = tick_data.get("spread", 0.0)
            js = f"if (typeof updateTickHUD === 'function') {{ updateTickHUD({bid}, {ask}, {spd}); }}"
            self.web_view.page().runJavaScript(js)

    def on_candle_updated(self, candle: dict):
        if self.chart_mode == "flowdev_oms":
            c_clean = {
                "time": int(candle["time"]),
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"])
            }
            c_json = json.dumps(c_clean)
            js = f"if (typeof updateCandle === 'function') {{ updateCandle({c_json}); }}"
            self.web_view.page().runJavaScript(js)

    def update_tick_and_candle(self, tick_data: dict, candle: dict):
        if self.chart_mode == "flowdev_oms":
            c_clean = {
                "time": int(candle["time"]),
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"])
            }
            c_json = json.dumps(c_clean)
            bid = tick_data.get("bid", 0.0)
            ask = tick_data.get("ask", 0.0)
            spd = tick_data.get("spread", 0.0)
            js = f"if (typeof updateCandleWithHUD === 'function') {{ updateCandleWithHUD({c_json}, {bid}, {ask}, {spd}); }}"
            self.web_view.page().runJavaScript(js)

    def display_active_order(self, pos: dict, live_price: Optional[float] = None):
        """Displays visual TP/SL markers and overlay on the chart."""
        if not pos or not pos.get("direction"):
            self.clear_order_lines()
            return
        self.active_position = dict(pos)
        self.overlay_card.update_position(pos, live_price)
        self._reposition_overlay()

        if self.chart_mode == "flowdev_oms":
            direction = pos.get("direction", "BUY")
            entry_price = float(pos.get("entry_price", 0.0))
            sl_price = float(pos.get("current_sl", pos.get("sl_price", 0.0)))
            tp_price = float(pos.get("current_tp", pos.get("tp_price", 0.0)))
            lot = float(pos.get("lot", 0.01))
            self.draw_order_lines(direction, entry_price, sl_price, tp_price, lot)

    def draw_order_lines(self, direction: str, entry_price: float, sl_price: float, tp_price: float, lot: float = 0.01):
        if self.chart_mode == "flowdev_oms":
            js = f"if (typeof setOrderLines === 'function') {{ setOrderLines({entry_price}, {sl_price}, {tp_price}, '{direction}', {lot}); }}"
            self.web_view.page().runJavaScript(js)

    def update_sl_line(self, new_sl: float, stage_title: str):
        if self.active_position:
            self.active_position["current_sl"] = new_sl
        self.overlay_card.update_sl(new_sl, stage_title)
        self._reposition_overlay()

        if self.chart_mode == "flowdev_oms":
            js = f"if (typeof updateSLLine === 'function') {{ updateSLLine({new_sl}, '{stage_title}'); }}"
            self.web_view.page().runJavaScript(js)

    def clear_order_lines(self):
        self.active_position = None
        self.overlay_card.set_standby()
        if self.chart_mode == "flowdev_oms":
            js = "if (typeof clearOrderLines === 'function') { clearOrderLines(); }"
            self.web_view.page().runJavaScript(js)

    def update_neural_diagnostics(self, diag: dict, ml: dict):
        """Dispatches real-time system diagnostic and ML/DL raw brain telemetry to the chart card."""
        if self.chart_mode == "flowdev_oms":
            payload = {
                "diag": diag or {},
                "ml": ml or {},
                "entry_advisor": (ml or {}).get("entry_advisor", {})
            }
            try:
                payload_json = json.dumps(payload, default=str)
                js = f"if (typeof updateNeuralDiagnosticCard === 'function') {{ updateNeuralDiagnosticCard({payload_json}); }}"
                self.web_view.page().runJavaScript(js)
            except Exception:
                pass
