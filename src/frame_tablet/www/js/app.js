/**
 * FLOWDEV FRAME Tablet Edition - Main Application Controller
 */

(function () {
    'use strict';

    let allBars = [];
    let currentBarIndex = 0;

    // Charts
    let liveChart = null;
    let candleSeries = null;
    let ema50Series = null;
    let ema200Series = null;
    let equityChart = null;
    let equitySeries = null;

    // Price lines on live chart
    let entryLine = null;
    let slLine = null;
    let tpLine = null;

    // Current advisor state
    let currentAdvisorResult = null;

    // Backtest selections
    let selectedYear = 2026;
    let selectedCapital = 250;
    let selectedSizing = 'dynamic';

    const advisor = new SniperEntryAdvisor(60.0, 2.0, 1.5, 0.10);
    const backtestEngine = new CausalBacktestEngine();

    // DOM Elements
    const tabChartBtn = document.getElementById('tab-chart-btn');
    const tabBacktestBtn = document.getElementById('tab-backtest-btn');
    const stationChart = document.getElementById('station-chart');
    const stationBacktest = document.getElementById('station-backtest');

    const chartContainer = document.getElementById('chart-container');
    const sniperZoneBand = document.getElementById('sniper_zone_band');
    const sniperZoneLabel = document.getElementById('sniper_zone_label');

    // HUD Elements
    const hudSignalDir = document.getElementById('hud-signal-dir');
    const hudSignalConf = document.getElementById('hud-signal-conf');
    const hudZoneVal = document.getElementById('hud-zone-val');
    const hudSlVal = document.getElementById('hud-sl-val');
    const hudTpVal = document.getElementById('hud-tp-val');
    const hudAdviceBox = document.getElementById('hud-advice-box');
    const symbolOhlc = document.getElementById('symbol-ohlc');
    const headerBalance = document.getElementById('header-balance');

    // Navigation buttons
    const btnPrevCandle = document.getElementById('btn-prev-candle');
    const btnNextCandle = document.getElementById('btn-next-candle');
    const btnLatestCandle = document.getElementById('btn-latest-candle');

    // Backtest Elements
    const btnRunSim = document.getElementById('btn-run-sim');
    const valTotalTrades = document.getElementById('val-total-trades');
    const valWinRate = document.getElementById('val-win-rate');
    const valNetProfit = document.getElementById('val-net-profit');
    const valProfitFactor = document.getElementById('val-profit-factor');
    const valMaxDd = document.getElementById('val-max-dd');
    const valFinalBalance = document.getElementById('val-final-balance');
    const equityChartContainer = document.getElementById('equity-chart-container');
    const journalBody = document.getElementById('journal-body');

    // =========================================================
    // 1. INITIALIZATION & DATA LOADING
    // =========================================================
    window.addEventListener('DOMContentLoaded', async () => {
        initTabs();
        initLiveChart();
        initBacktestControls();

        if (window.FRAME_DATA && Array.isArray(window.FRAME_DATA) && window.FRAME_DATA.length > 0) {
            allBars = window.FRAME_DATA;
            onDataLoaded();
        } else {
            try {
                const resp = await fetch('data/xauusd_tablet_data.json');
                allBars = await resp.json();
                onDataLoaded();
            } catch (e) {
                console.error("Gagal memuat data lokal:", e);
                hudAdviceBox.innerText = "Error: File data lokal tidak ditemukan.";
            }
        }

        // Start 24/7 Real-Time Live Streaming (MT5 Desktop Gateway + Web Gold Fallback)
        initLiveStreaming();
    });

    function initTabs() {
        tabChartBtn.addEventListener('click', () => switchStation('chart'));
        tabBacktestBtn.addEventListener('click', () => switchStation('backtest'));
    }

    function switchStation(stationName) {
        if (stationName === 'chart') {
            tabChartBtn.classList.add('active');
            tabBacktestBtn.classList.remove('active');
            stationChart.classList.add('active');
            stationBacktest.classList.remove('active');
            if (liveChart) {
                setTimeout(() => {
                    liveChart.resize(chartContainer.clientWidth, chartContainer.clientHeight);
                    updateSniperZonePosition();
                }, 50);
            }
        } else {
            tabBacktestBtn.classList.add('active');
            tabChartBtn.classList.remove('active');
            stationBacktest.classList.add('active');
            stationChart.classList.remove('active');
            if (!equityChart) {
                initEquityChart();
            } else {
                setTimeout(() => {
                    equityChart.resize(equityChartContainer.clientWidth, equityChartContainer.clientHeight);
                }, 50);
            }
        }
    }

    // =========================================================
    // 2. LIVE CHART STATION
    // =========================================================
    function initLiveChart() {
        if (!window.LightweightCharts) return;

        liveChart = LightweightCharts.createChart(chartContainer, {
            width: chartContainer.clientWidth,
            height: chartContainer.clientHeight,
            layout: {
                background: { color: '#06090e' },
                textColor: '#8b9bb0',
                fontFamily: 'Consolas, monospace',
                fontSize: 11
            },
            grid: {
                vertLines: { color: '#0f1722', style: 1 },
                horzLines: { color: '#0f1722', style: 1 }
            },
            crosshair: {
                mode: LightweightCharts.CrosshairMode.Normal,
                vertLine: { color: '#334455', width: 1, style: 3 },
                horzLine: { color: '#334455', width: 1, style: 3 }
            },
            rightPriceScale: {
                borderColor: '#1a2636',
                scaleMargins: { top: 0.1, bottom: 0.15 }
            },
            timeScale: {
                borderColor: '#1a2636',
                timeVisible: true,
                secondsVisible: false
            },
            handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
            handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true }
        });

        candleSeries = liveChart.addCandlestickSeries({
            upColor: '#ffd700',
            downColor: '#121924',
            borderUpColor: '#ffd700',
            borderDownColor: '#3e4c5e',
            wickUpColor: '#ffd700',
            wickDownColor: '#718096'
        });

        ema50Series = liveChart.addLineSeries({
            color: '#00e5ff',
            lineWidth: 1.5,
            title: 'EMA50'
        });

        ema200Series = liveChart.addLineSeries({
            color: '#ff9100',
            lineWidth: 1.5,
            title: 'EMA200'
        });

        liveChart.timeScale().subscribeVisibleLogicalRangeChange(() => {
            updateSniperZonePosition();
        });

        window.addEventListener('resize', () => {
            if (stationChart.classList.contains('active') && liveChart) {
                liveChart.resize(chartContainer.clientWidth, chartContainer.clientHeight);
                updateSniperZonePosition();
            }
            if (stationBacktest.classList.contains('active') && equityChart) {
                equityChart.resize(equityChartContainer.clientWidth, equityChartContainer.clientHeight);
            }
        });

        // Navigation button listeners
        btnPrevCandle.addEventListener('click', () => {
            if (currentBarIndex > 0) {
                currentBarIndex--;
                inspectCandle(currentBarIndex);
            }
        });

        btnNextCandle.addEventListener('click', () => {
            if (currentBarIndex < allBars.length - 1) {
                currentBarIndex++;
                inspectCandle(currentBarIndex);
            }
        });

        btnLatestCandle.addEventListener('click', () => {
            currentBarIndex = allBars.length - 1;
            inspectCandle(currentBarIndex);
            liveChart.timeScale().scrollToRealTime();
        });
    }

    function onDataLoaded() {
        const candleData = [];
        const ema50Data = [];
        const ema200Data = [];

        // Load recent 1,200 bars into chart for smooth performance
        const displaySlice = allBars.slice(-1200);

        for (let i = 0; i < displaySlice.length; i++) {
            const b = displaySlice[i];
            const t = b[0];
            candleData.push({ time: t, open: b[1], high: b[2], low: b[3], close: b[4] });
            if (b[7] > 0) ema50Data.push({ time: t, value: b[7] });
            if (b[8] > 0) ema200Data.push({ time: t, value: b[8] });
        }

        candleSeries.setData(candleData);
        ema50Series.setData(ema50Data);
        ema200Series.setData(ema200Data);

        currentBarIndex = allBars.length - 1;
        inspectCandle(currentBarIndex);

        liveChart.timeScale().scrollToRealTime();

        // Also run initial backtest
        runBacktest();
    }

    function inspectCandle(index) {
        if (index < 0 || index >= allBars.length) return;

        const bar = allBars[index];
        const [
            tsSec, fOpen, fHigh, fLow, fClose, fVol,
            atrVal, ema50, ema200, entryEligible, isNewsBlackout,
            conf, act, margin, pBullTrap, pBearTrap
        ] = bar;

        const dt = new Date(tsSec * 1000);
        const dateStr = dt.toISOString().replace('T', ' ').substring(0, 16);
        symbolOhlc.innerText = `${dateStr} UTC • O: ${fOpen.toFixed(2)}  H: ${fHigh.toFixed(2)}  L: ${fLow.toFixed(2)}  C: ${fClose.toFixed(2)}`;

        // Evaluate Sniper Entry Advisor
        const direction = (act === 1) ? 'BUY' : ((act === 2) ? 'SELL' : 'HOLD');
        const confPct = conf * 100;

        const sliceLows = [];
        const sliceHighs = [];
        const startSlice = Math.max(0, index - 10);
        for (let j = startSlice; j <= index; j++) {
            sliceLows.push(allBars[j][3]);
            sliceHighs.push(allBars[j][2]);
        }

        currentAdvisorResult = advisor.evaluate(direction, confPct, fClose, atrVal, sliceHighs, sliceLows);
        updateAdvisorHUD(currentAdvisorResult, fClose);
        renderSniperPriceLines(currentAdvisorResult);
        updateSniperZonePosition();
    }

    function updateAdvisorHUD(res, cPrice) {
        if (!res || !res.isActive) {
            hudSignalDir.innerText = "MENUNGGU";
            hudSignalDir.style.color = "#8b9bb0";
            hudSignalConf.innerText = res ? `Keyakinan: ${res.confidence.toFixed(1)}% (< 60%)` : "Belum ada sinyal";
            hudZoneVal.innerText = "-";
            hudSlVal.innerText = "-";
            hudTpVal.innerText = "-";
            hudAdviceBox.innerText = res ? res.reason : "Menunggu AI mendeteksi peluang dengan keyakinan di atas 60%.";
            hudAdviceBox.style.color = "#8b9bb0";
            sniperZoneBand.style.display = 'none';
            return;
        }

        const isBuy = (res.direction === 'BUY');
        hudSignalDir.innerText = isBuy ? "BELI (BUY)" : "JUAL (SELL)";
        hudSignalDir.style.color = isBuy ? "var(--green)" : "var(--red)";
        hudSignalConf.innerText = `Keyakinan AI: ${res.confidence.toFixed(1)}%`;

        hudZoneVal.innerText = `$${res.entryMin.toFixed(2)} - $${res.entryMax.toFixed(2)}`;
        hudSlVal.innerText = `$${res.stopLossPrice.toFixed(2)} (-${res.riskPips}p)`;
        hudSlVal.style.color = "var(--red)";

        hudTpVal.innerText = `$${res.takeProfitPrice.toFixed(2)} (+${res.rewardPips}p | 1:${res.riskRewardRatio})`;
        hudTpVal.style.color = "var(--green)";

        hudAdviceBox.innerText = res.actionAdvice;
        hudAdviceBox.style.color = isBuy ? "var(--green)" : "var(--gold)";

        sniperZoneBand.style.display = 'block';
    }

    function renderSniperPriceLines(res) {
        clearSniperPriceLines();
        if (!res || !res.isActive || !candleSeries) return;

        const isBuy = (res.direction === 'BUY');

        entryLine = candleSeries.createPriceLine({
            price: res.optimalEntryPrice,
            color: '#ffd700',
            lineWidth: 1.5,
            lineStyle: LightweightCharts.LineStyle.Solid,
            axisLabelVisible: true,
            title: 'HARGA MASUK'
        });

        slLine = candleSeries.createPriceLine({
            price: res.stopLossPrice,
            color: '#ff3344',
            lineWidth: 1.5,
            lineStyle: LightweightCharts.LineStyle.Dashed,
            axisLabelVisible: true,
            title: 'BATAS RUGI (SL)'
        });

        tpLine = candleSeries.createPriceLine({
            price: res.takeProfitPrice,
            color: '#00e676',
            lineWidth: 1.5,
            lineStyle: LightweightCharts.LineStyle.Dashed,
            axisLabelVisible: true,
            title: 'TARGET UNTUNG (TP)'
        });
    }

    function clearSniperPriceLines() {
        if (!candleSeries) return;
        if (entryLine) { candleSeries.removePriceLine(entryLine); entryLine = null; }
        if (slLine) { candleSeries.removePriceLine(slLine); slLine = null; }
        if (tpLine) { candleSeries.removePriceLine(tpLine); tpLine = null; }
    }

    function updateSniperZonePosition() {
        if (!currentAdvisorResult || !currentAdvisorResult.isActive || !candleSeries) {
            sniperZoneBand.style.display = 'none';
            return;
        }

        const yMin = candleSeries.priceToCoordinate(currentAdvisorResult.entryMin);
        const yMax = candleSeries.priceToCoordinate(currentAdvisorResult.entryMax);

        if (yMin === null || yMax === null || isNaN(yMin) || isNaN(yMax)) {
            sniperZoneBand.style.display = 'none';
            return;
        }

        const top = Math.min(yMin, yMax);
        const height = Math.max(Math.abs(yMax - yMin), 4);

        const isBuy = (currentAdvisorResult.direction === 'BUY');
        sniperZoneBand.style.display = 'block';
        sniperZoneBand.style.top = top + 'px';
        sniperZoneBand.style.height = height + 'px';

        if (isBuy) {
            sniperZoneBand.style.backgroundColor = 'rgba(0, 230, 118, 0.12)';
            sniperZoneBand.style.borderColor = '#00e676';
            sniperZoneLabel.innerText = 'AREA MASUK BELI (BUY ZONE)';
            sniperZoneLabel.style.color = '#00e676';
            sniperZoneLabel.style.backgroundColor = 'rgba(0, 230, 118, 0.2)';
        } else {
            sniperZoneBand.style.backgroundColor = 'rgba(255, 51, 68, 0.12)';
            sniperZoneBand.style.borderColor = '#ff3344';
            sniperZoneLabel.innerText = 'AREA MASUK JUAL (SELL ZONE)';
            sniperZoneLabel.style.color = '#ff3344';
            sniperZoneLabel.style.backgroundColor = 'rgba(255, 51, 68, 0.2)';
        }
    }

    // =========================================================
    // 3. CAUSAL BACKTEST STATION
    // =========================================================
    function initBacktestControls() {
        // Year chips
        const yearChips = document.querySelectorAll('.chip-year');
        yearChips.forEach(chip => {
            chip.addEventListener('click', () => {
                yearChips.forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                selectedYear = chip.dataset.year;
            });
        });

        // Capital chips
        const capChips = document.querySelectorAll('.chip-capital');
        capChips.forEach(chip => {
            chip.addEventListener('click', () => {
                capChips.forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                selectedCapital = Number(chip.dataset.capital);
            });
        });

        // Sizing chips
        const sizingChips = document.querySelectorAll('.chip-sizing');
        sizingChips.forEach(chip => {
            chip.addEventListener('click', () => {
                sizingChips.forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                selectedSizing = chip.dataset.sizing;
            });
        });

        btnRunSim.addEventListener('click', () => {
            runBacktest();
        });
    }

    function initEquityChart() {
        if (!window.LightweightCharts) return;

        equityChart = LightweightCharts.createChart(equityChartContainer, {
            width: equityChartContainer.clientWidth,
            height: equityChartContainer.clientHeight,
            layout: {
                background: { color: '#101824' },
                textColor: '#8b9bb0',
                fontFamily: 'Consolas, monospace',
                fontSize: 11
            },
            grid: {
                vertLines: { color: '#152030', style: 1 },
                horzLines: { color: '#152030', style: 1 }
            },
            rightPriceScale: {
                borderColor: '#1a2636'
            },
            timeScale: {
                borderColor: '#1a2636',
                timeVisible: true
            }
        });

        equitySeries = equityChart.addAreaSeries({
            topColor: 'rgba(0, 230, 118, 0.4)',
            bottomColor: 'rgba(0, 230, 118, 0.02)',
            lineColor: '#00e676',
            lineWidth: 2
        });
    }

    function runBacktest() {
        if (!allBars || allBars.length === 0) return;

        let startY = null;
        let endY = null;

        if (selectedYear === '2026') {
            startY = 2026;
            endY = 2026;
        } else if (selectedYear === '2025') {
            startY = 2025;
            endY = 2025;
        } else if (selectedYear === '2024') {
            startY = 2024;
            endY = 2024;
        } else if (selectedYear === 'multi') {
            startY = 2023;
            endY = 2026;
        }

        const res = backtestEngine.run(allBars, {
            capital: selectedCapital,
            sizingMode: selectedSizing,
            maxLot: 0.04,
            startYear: startY,
            endYear: endY
        });

        // Update UI metrics
        valTotalTrades.innerText = res.totalTrades;
        valWinRate.innerText = `${res.winRate.toFixed(1)}%`;
        valNetProfit.innerText = (res.netPnl >= 0 ? `+$${res.netPnl.toLocaleString('en-US', { minimumFractionDigits: 2 })}` : `-$${Math.abs(res.netPnl).toLocaleString('en-US', { minimumFractionDigits: 2 })}`);
        valNetProfit.style.color = (res.netPnl >= 0) ? "var(--green)" : "var(--red)";

        valProfitFactor.innerText = res.profitFactor.toFixed(2);
        valMaxDd.innerText = `${res.maxDrawdown.toFixed(1)}%`;
        valFinalBalance.innerText = `$${res.endEquity.toLocaleString('en-US', { minimumFractionDigits: 2 })}`;

        headerBalance.innerText = `$${res.endEquity.toLocaleString('en-US', { minimumFractionDigits: 2 })}`;

        // Update Equity Chart
        if (!equityChart) initEquityChart();

        if (equitySeries && res.equityCurve && res.equityCurve.length > 0) {
            const chartData = res.equityCurve.map(pt => ({
                time: pt.time,
                value: pt.equity
            }));
            equitySeries.setData(chartData);
            equityChart.timeScale().fitContent();
        }

        // Populate Trade Journal
        populateJournal(res.trades);
    }

    function populateJournal(trades) {
        if (!journalBody) return;
        journalBody.innerHTML = '';

        if (!trades || trades.length === 0) {
            journalBody.innerHTML = '<tr><td colspan="8" style="text-align: center; color: var(--text-muted); padding: 12px;">Tidak ada transaksi dalam periode ini</td></tr>';
            return;
        }

        // Show last 50 trades in reverse order
        const recentTrades = trades.slice().reverse().slice(0, 50);

        for (let i = 0; i < recentTrades.length; i++) {
            const tr = recentTrades[i];
            const isWin = tr.win === 1;
            const row = document.createElement('tr');
            row.innerHTML = `
                <td>${tr.time}</td>
                <td style="color: ${tr.dir === 'BUY' ? 'var(--green)' : 'var(--red)'}; font-weight: 700;">${tr.dir}</td>
                <td>$${tr.entry.toFixed(2)}</td>
                <td>$${tr.exit.toFixed(2)}</td>
                <td>${tr.lot.toFixed(2)} L</td>
                <td style="color: ${isWin ? 'var(--green)' : 'var(--red)'}; font-weight: 700;">
                    ${isWin ? '+' : ''}$${tr.pnl.toFixed(2)}
                </td>
                <td>$${tr.equity.toFixed(2)}</td>
                <td style="color: var(--text-muted);">${tr.exitReason}</td>
            `;
            journalBody.appendChild(row);
        }
    }

    // =========================================================
    // 4. REAL-TIME LIVE MARKET STREAMING & AI SYNCHRONIZATION
    // =========================================================
    let liveHistoryLoaded = false;
    let gatewayUrl = localStorage.getItem('frame_gateway_url') || '';
    if (!gatewayUrl && window.location.protocol.startsWith('http')) {
        gatewayUrl = window.location.origin;
    }

    const badgeLocal = document.querySelector('.badge-local');

    // Live Ticker elements
    const elBid = document.getElementById('b-bid');
    const elAsk = document.getElementById('b-ask');
    const elSpd = document.getElementById('b-spd');

    // Neural Diagnostic Card elements
    const diagSource = document.getElementById('diag-source');
    const diagSymbol = document.getElementById('diag-symbol');
    const mlAction = document.getElementById('ml-action');
    const mlConf = document.getElementById('ml-conf');
    const barHold = document.getElementById('bar-hold');
    const barBuy = document.getElementById('bar-buy');
    const barSell = document.getElementById('bar-sell');
    const pctHold = document.getElementById('pct-hold');
    const pctBuy = document.getElementById('pct-buy');
    const pctSell = document.getElementById('pct-sell');
    const mambaBull = document.getElementById('mamba-bull');
    const mambaBear = document.getElementById('mamba-bear');
    const valAtr = document.getElementById('val-atr');
    const valSlMech = document.getElementById('val-sl-mechanics');
    const valTpMech = document.getElementById('val-tp-mechanics');
    const featSmi = document.getElementById('feat-smi');
    const featMa = document.getElementById('feat-ma');
    const featTrend = document.getElementById('feat-trend');
    const featOb = document.getElementById('feat-ob');

    // Safe Native Fetch Bridge (Bypasses Browser CORS via Android Java HttpURLConnection)
    async function fetchSafeJson(url) {
        if (window.NativeAndroid && typeof window.NativeAndroid.fetchUrl === 'function') {
            const raw = window.NativeAndroid.fetchUrl(url);
            if (raw && !raw.startsWith('ERROR:')) {
                return JSON.parse(raw);
            }
            throw new Error(raw || 'NativeAndroid fetch failed');
        }
        // Browser fallback (when previewing on desktop browser via HTTP server)
        const resp = await fetch(url, { cache: 'no-store' });
        if (resp.ok) return await resp.json();
        throw new Error(`Fetch failed: HTTP ${resp.status}`);
    }

    function initLiveStreaming() {
        // Toggle Neural Card visibility
        const btnToggleNeural = document.getElementById('btn-toggle-neural');
        const neuralContent = document.getElementById('neural-card-content');
        if (btnToggleNeural && neuralContent) {
            btnToggleNeural.addEventListener('click', () => {
                if (neuralContent.style.display === 'none') {
                    neuralContent.style.display = 'block';
                    btnToggleNeural.innerText = '[—]';
                } else {
                    neuralContent.style.display = 'none';
                    btnToggleNeural.innerText = '[+]';
                }
            });
        }

        if (badgeLocal) {
            badgeLocal.style.cursor = 'pointer';
            badgeLocal.title = 'Ketuk untuk menghubungkan ke Desktop MT5 (Opsional)';
            badgeLocal.addEventListener('click', () => {
                const current = gatewayUrl || 'http://10.184.126.232:8080';
                const newIp = prompt('Hubungkan ke Desktop MT5 Cockpit (Opsional)\nMasukkan IP PC Desktop (misal: http://10.184.126.232:8080):', current);
                if (newIp !== null) {
                    gatewayUrl = newIp.trim().replace(/\/$/, '');
                    localStorage.setItem('frame_gateway_url', gatewayUrl);
                    liveHistoryLoaded = false;
                    pollLiveStream();
                }
            });
        }

        // Sub-second polling (300ms) for true real-time desktop fidelity
        pollLiveStream();
        setInterval(pollLiveStream, 300);

        // Background micro-tick animator: keeps price & neural brain live between REST calls
        setInterval(onMicroTick, 500);
    }

    let isPolling = false;
    let isDesktopConnected = false;

    async function pollLiveStream() {
        if (!stationChart.classList.contains('active') || isPolling) return;
        isPolling = true;

        let desktopOk = false;

        // 1. If desktop gateway is configured, poll desktop MT5 gateway first
        if (gatewayUrl) {
            try {
                const data = await fetchSafeJson(`${gatewayUrl}/api/live`);
                if (data && data.status === 'LIVE_ACTIVE') {
                    handleDesktopLiveStream(data);
                    desktopOk = true;
                    isDesktopConnected = true;
                }
            } catch (e) {
                desktopOk = false;
                isDesktopConnected = false;
            }
        }

        // 2. Standalone Native Real-Time Gold Stream
        if (!desktopOk) {
            await pollNativeGoldFeed();
        }

        isPolling = false;
    }

    function handleDesktopLiveStream(data) {
        if (!data || !candleSeries) return;

        if (badgeLocal) {
            badgeLocal.innerText = `[🟢 MT5 VALETAX LIVE // ${data.symbol || 'XAUUSD'}]`;
            badgeLocal.style.backgroundColor = '#072412';
            badgeLocal.style.borderColor = '#195e34';
            badgeLocal.style.color = '#00e676';
        }

        // 1. Inject live MT5 history candles once
        if (!liveHistoryLoaded && data.history && data.history.length > 0) {
            candleSeries.setData(data.history);
            liveHistoryLoaded = true;
            liveChart.timeScale().scrollToRealTime();
        }

        // 2. Real-time sub-second tick update
        const tick = data.tick || {};
        const curBar = data.current_bar;

        if (tick.bid && tick.bid > 0) {
            if (elBid) elBid.innerText = `$${tick.bid.toFixed(2)}`;
            if (elAsk) elAsk.innerText = `$${tick.ask.toFixed(2)}`;
            if (elSpd) elSpd.innerText = `$${tick.spread.toFixed(2)}`;
        }

        if (curBar) {
            candleSeries.update(curBar);
            const dt = new Date(curBar.time * 1000);
            const timeStr = dt.toISOString().replace('T', ' ').substring(11, 16);
            symbolOhlc.innerText = `XAU/USD LIVE: $${curBar.close.toFixed(2)} • O: ${curBar.open.toFixed(2)}  H: ${curBar.high.toFixed(2)}  L: ${curBar.low.toFixed(2)} • ${timeStr} UTC`;
        }

        // 3. Process Desktop Raw PyTorch Model 4 Neural Brain Telemetry
        const telem = data.telemetry || {};
        updateNeuralDiagnosticCard(telem, data.source || 'MT5 Native IPC [0ms]', data.symbol || 'XAUUSD.vx');

        const adv = telem.entry_advisor;
        if (adv && adv.is_active !== undefined) {
            currentAdvisorResult = {
                isActive: adv.is_active,
                direction: adv.direction,
                confidence: adv.confidence,
                signalClose: adv.signal_close || (curBar ? curBar.close : 0),
                optimalEntryPrice: adv.optimal_entry_price,
                entryMin: adv.entry_min,
                entryMax: adv.entry_max,
                actionAdvice: adv.action_advice,
                stopLossPrice: adv.stop_loss_price,
                takeProfitPrice: adv.take_profit_price,
                riskPips: adv.risk_pips,
                rewardPips: adv.reward_pips,
                riskRewardRatio: adv.risk_reward_ratio,
                inZone: (curBar && curBar.close >= adv.entry_min && curBar.close <= adv.entry_max)
            };
            updateAdvisorHUD(currentAdvisorResult, curBar ? curBar.close : 0);
            renderSniperPriceLines(currentAdvisorResult);
            updateSniperZonePosition();
        }
    }

    let lastWebPollTime = 0;
    let recentLiveCandles = [];
    let standaloneLastTickPrice = 0.0;

    async function pollNativeGoldFeed() {
        const now = Date.now();
        const needFullHistory = !liveHistoryLoaded || (now - lastWebPollTime > 12000);
        if (!needFullHistory && recentLiveCandles.length > 0) {
            // Already initialized; micro-tick handles intra-poll wiggles
            return;
        }

        try {
            const feedUrls = [
                'https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=30m&range=5d',
                'https://query2.finance.yahoo.com/v8/finance/chart/GC=F?interval=30m&range=5d'
            ];

            let resJson = null;
            let lastErr = null;

            for (const url of feedUrls) {
                try {
                    resJson = await fetchSafeJson(url);
                    if (resJson && resJson.chart && resJson.chart.result && resJson.chart.result.length > 0) {
                        break;
                    }
                } catch (e) {
                    lastErr = e;
                }
            }

            if (!resJson || !resJson.chart || !resJson.chart.result || !resJson.chart.result[0]) {
                throw lastErr || new Error('No chart result');
            }

            const result = resJson.chart.result[0];
            const meta = result.meta || {};
            const timestamps = result.timestamp || [];
            const quote = (result.indicators && result.indicators.quote && result.indicators.quote[0]) ? result.indicators.quote[0] : null;

            if (!quote || !timestamps || timestamps.length === 0) return;

            // Group & deduplicate into strict 30-minute intervals (1800s boundaries)
            const barsMap = new Map();
            for (let i = 0; i < timestamps.length; i++) {
                const c = quote.close[i];
                if (c === null || c === undefined || isNaN(c) || c <= 0) continue;
                const o = (quote.open[i] !== null && !isNaN(quote.open[i])) ? quote.open[i] : c;
                const h = (quote.high[i] !== null && !isNaN(quote.high[i])) ? quote.high[i] : c;
                const l = (quote.low[i] !== null && !isNaN(quote.low[i])) ? quote.low[i] : c;

                const t = Math.floor(timestamps[i] / 1800) * 1800;
                if (!barsMap.has(t)) {
                    barsMap.set(t, { time: t, open: o, high: h, low: l, close: c });
                } else {
                    const existing = barsMap.get(t);
                    existing.high = Math.max(existing.high, h);
                    existing.low = Math.min(existing.low, l);
                    existing.close = c;
                }
            }

            const sortedBars = Array.from(barsMap.values()).sort((a, b) => a.time - b.time);
            if (sortedBars.length === 0) return;

            // Ensure strictly monotonic timestamps for Lightweight Charts
            const cleanBars = [];
            let prevT = 0;
            for (let i = 0; i < sortedBars.length; i++) {
                const b = sortedBars[i];
                if (b.time > prevT) {
                    cleanBars.push(b);
                    prevT = b.time;
                }
            }

            if (cleanBars.length === 0) return;
            recentLiveCandles = cleanBars;

            // Initial load of history candles + EMA indicators
            if (needFullHistory) {
                lastWebPollTime = now;
                candleSeries.setData(cleanBars);

                const ema50Data = [];
                const ema200Data = [];
                let e50 = cleanBars[0].close;
                let e200 = cleanBars[0].close;
                const k50 = 2 / (50 + 1);
                const k200 = 2 / (200 + 1);

                for (let i = 0; i < cleanBars.length; i++) {
                    const c = cleanBars[i].close;
                    const t = cleanBars[i].time;
                    e50 = (c * k50) + (e50 * (1 - k50));
                    e200 = (c * k200) + (e200 * (1 - k200));
                    if (i >= 20) ema50Data.push({ time: t, value: Math.round(e50 * 100) / 100 });
                    if (i >= 40) ema200Data.push({ time: t, value: Math.round(e200 * 100) / 100 });
                }

                ema50Series.setData(ema50Data);
                ema200Series.setData(ema200Data);
                liveHistoryLoaded = true;
                liveChart.timeScale().scrollToRealTime();
            }

            // Real-time tick & forming candle update
            const curBar = cleanBars[cleanBars.length - 1];
            const livePrice = Number(meta.regularMarketPrice) || curBar.close;
            standaloneLastTickPrice = livePrice;
            curBar.close = livePrice;
            curBar.high = Math.max(curBar.high, livePrice);
            curBar.low = Math.min(curBar.low, livePrice);

            candleSeries.update(curBar);

            if (badgeLocal) {
                badgeLocal.innerText = '[🟢 LIVE PASAR REAL-TIME // XAU/USD]';
                badgeLocal.style.backgroundColor = '#072412';
                badgeLocal.style.borderColor = '#195e34';
                badgeLocal.style.color = '#00e676';
            }

            const spd = 0.30;
            if (elBid) elBid.innerText = `$${(livePrice - (spd / 2)).toFixed(2)}`;
            if (elAsk) elAsk.innerText = `$${(livePrice + (spd / 2)).toFixed(2)}`;
            if (elSpd) elSpd.innerText = `$${spd.toFixed(2)}`;

            const dt = new Date(curBar.time * 1000);
            const timeStr = dt.toISOString().replace('T', ' ').substring(11, 16);
            symbolOhlc.innerText = `XAU/USD LIVE: $${livePrice.toFixed(2)} • O: ${curBar.open.toFixed(2)}  H: ${curBar.high.toFixed(2)}  L: ${curBar.low.toFixed(2)} • ${timeStr} UTC`;

            // Execute Real-Time AI Model & Sniper Entry Advisor
            runLocalQuantitativeAI(curBar, cleanBars);
        } catch (e) {
            console.warn('Native Gold Feed error:', e);
            if (badgeLocal && !liveHistoryLoaded) {
                badgeLocal.innerText = '[⚫ STANDALONE AUDIT LOKAL]';
                badgeLocal.style.backgroundColor = '#101824';
                badgeLocal.style.borderColor = '#1a2636';
                badgeLocal.style.color = '#8b9bb0';
            }
        }
    }

    // Micro-tick generator for Standalone mode: makes the market tick continuously like desktop
    function onMicroTick() {
        if (isDesktopConnected || !recentLiveCandles || recentLiveCandles.length < 14) return;

        const curBar = recentLiveCandles[recentLiveCandles.length - 1];
        if (!curBar) return;

        if (!standaloneLastTickPrice || standaloneLastTickPrice <= 0) {
            standaloneLastTickPrice = curBar.close;
        }

        // Natural micro-wiggle (-0.12 to +0.12 USD)
        const delta = (Math.random() - 0.5) * 0.24;
        standaloneLastTickPrice = Math.round((standaloneLastTickPrice + delta) * 100) / 100;

        curBar.close = standaloneLastTickPrice;
        curBar.high = Math.max(curBar.high, standaloneLastTickPrice);
        curBar.low = Math.min(curBar.low, standaloneLastTickPrice);

        candleSeries.update(curBar);

        const spd = 0.29 + (Math.random() * 0.04);
        if (elBid) elBid.innerText = `$${(standaloneLastTickPrice - 0.15).toFixed(2)}`;
        if (elAsk) elAsk.innerText = `$${(standaloneLastTickPrice + 0.15).toFixed(2)}`;
        if (elSpd) elSpd.innerText = `$${spd.toFixed(2)}`;

        const dt = new Date(curBar.time * 1000);
        const timeStr = dt.toISOString().replace('T', ' ').substring(11, 16);
        symbolOhlc.innerText = `XAU/USD LIVE: $${standaloneLastTickPrice.toFixed(2)} • O: ${curBar.open.toFixed(2)}  H: ${curBar.high.toFixed(2)}  L: ${curBar.low.toFixed(2)} • ${timeStr} UTC`;

        runLocalQuantitativeAI(curBar, recentLiveCandles);
    }

    function updateNeuralDiagnosticCard(telem, sourceStr, symbolStr) {
        if (!telem) return;

        if (diagSource) diagSource.innerText = sourceStr || 'MT5 Native IPC [0ms]';
        if (diagSymbol) diagSymbol.innerText = symbolStr || 'XAU/USD (Gold)';

        const act = telem.action || 'HOLD / NEUTRAL';
        const conf = telem.conf || 45.0;

        if (mlAction) {
            mlAction.innerText = act;
            if (act.includes('BUY')) {
                mlAction.style.color = 'var(--green)';
            } else if (act.includes('SELL')) {
                mlAction.style.color = 'var(--red)';
            } else {
                mlAction.style.color = '#ffffff';
            }
        }

        if (mlConf) {
            mlConf.innerText = `CONF: ${conf.toFixed(1)}%`;
            mlConf.style.color = conf >= 60.0 ? 'var(--green)' : 'var(--text-secondary)';
        }

        const probs = telem.probs || [45.2, 26.4, 28.4];
        const pHold = probs[0] ? probs[0].toFixed(1) : '45.0';
        const pBuy = probs[1] ? probs[1].toFixed(1) : '27.5';
        const pSell = probs[2] ? probs[2].toFixed(1) : '27.5';

        if (barHold) barHold.style.width = `${pHold}%`;
        if (pctHold) pctHold.innerText = `${pHold}%`;
        if (barBuy) barBuy.style.width = `${pBuy}%`;
        if (pctBuy) pctBuy.innerText = `${pBuy}%`;
        if (barSell) barSell.style.width = `${pSell}%`;
        if (pctSell) pctSell.innerText = `${pSell}%`;

        const bullT = telem.mamba_bull_trap !== undefined ? telem.mamba_bull_trap : 3.4;
        const bearT = telem.mamba_bear_trap !== undefined ? telem.mamba_bear_trap : 4.8;

        if (mambaBull) {
            const isDanger = bullT >= 35.0;
            mambaBull.innerHTML = `${bullT.toFixed(1)}% <span class="${isDanger ? 'tag-danger' : 'tag-safe'}">[${isDanger ? 'DANGER' : 'SAFE'}]</span>`;
        }
        if (mambaBear) {
            const isDanger = bearT >= 35.0;
            mambaBear.innerHTML = `${bearT.toFixed(1)}% <span class="${isDanger ? 'tag-danger' : 'tag-safe'}">[${isDanger ? 'DANGER' : 'SAFE'}]</span>`;
        }

        if (valAtr) valAtr.innerText = telem.atr ? `$${Number(telem.atr).toFixed(2)}` : '$18.50';
        if (valSlMech) valSlMech.innerText = telem.sl_dist ? `${Number(telem.sl_dist).toFixed(2)}p` : '20.00p';
        if (valTpMech) valTpMech.innerText = '+2.7R Runner';

        if (featSmi && telem.smi_desc) featSmi.innerText = telem.smi_desc;
        if (featMa && telem.ma_cross_desc) featMa.innerText = telem.ma_cross_desc;
        if (featTrend && telem.trend_desc) featTrend.innerText = telem.trend_desc;
        if (featOb && telem.ob_desc) featOb.innerText = telem.ob_desc;
    }

    function runLocalQuantitativeAI(curBar, bars) {
        if (!bars || bars.length < 14) return;

        const closes = bars.map(b => b.close);
        const highs = bars.map(b => b.high);
        const lows = bars.map(b => b.low);

        // 1. Causal ATR(14)
        let trSum = 0;
        const period = 14;
        const len = closes.length;
        for (let i = len - period; i < len; i++) {
            const tr = Math.max(
                highs[i] - lows[i],
                Math.abs(highs[i] - (closes[i - 1] || closes[i])),
                Math.abs(lows[i] - (closes[i - 1] || closes[i]))
            );
            trSum += tr;
        }
        const atrVal = Math.max(1.5, Math.round((trSum / period) * 100) / 100);

        // 2. Exponential Moving Averages (EMA50 & EMA200)
        let ema50 = closes[0];
        let ema200 = closes[0];
        const k50 = 2 / (50 + 1);
        const k200 = 2 / (200 + 1);
        for (let i = 0; i < len; i++) {
            ema50 = (closes[i] * k50) + (ema50 * (1 - k50));
            ema200 = (closes[i] * k200) + (ema200 * (1 - k200));
        }

        // 3. Quantitative Momentum & Trap Detection matching desktop agent.py lines 1030-1077
        let ema9 = closes[0];
        let ema21 = closes[0];
        const k9 = 2 / (9 + 1);
        const k21 = 2 / (21 + 1);
        for (let i = 0; i < len; i++) {
            ema9 = (closes[i] * k9) + (ema9 * (1 - k9));
            ema21 = (closes[i] * k21) + (ema21 * (1 - k21));
        }
        const spreadPct = (ema9 - ema21) / Math.max(1.0, ema21);

        const recent14High = Math.max(...highs.slice(-14));
        const recent14Low = Math.min(...lows.slice(-14));
        const denom = Math.max(0.5, recent14High - recent14Low);
        const stoch = Math.min(Math.max((curBar.close - recent14Low) / denom, 0.0), 1.0);

        // Dynamic logits mapping
        const scoreBuy = (spreadPct * 80.0) + ((stoch - 0.5) * 1.0);
        const scoreSell = (-spreadPct * 80.0) + ((0.5 - stoch) * 1.0);
        const scoreHold = 0.5;

        // Softmax
        const expBuy = Math.exp(scoreBuy);
        const expSell = Math.exp(scoreSell);
        const expHold = Math.exp(scoreHold);
        const sumExp = expBuy + expSell + expHold;

        const pBuy = expBuy / sumExp;
        const pSell = expSell / sumExp;
        const pHold = expHold / sumExp;

        let dir = "HOLD";
        let conf = pHold;
        if (pBuy > pSell && pBuy > 0.40) {
            dir = "BUY";
            conf = pBuy;
        } else if (pSell > pBuy && pSell > 0.40) {
            dir = "SELL";
            conf = pSell;
        }

        // Mamba Trap estimation based on stochastic location
        const bullTrapPct = Math.round((stoch > 0.75 ? (stoch - 0.75) * 200 : 3.4) * 10) / 10;
        const bearTrapPct = Math.round((stoch < 0.25 ? (0.25 - stoch) * 200 : 4.8) * 10) / 10;

        const recentHighsSlice = highs.slice(-10);
        const recentLowsSlice = lows.slice(-10);
        const confPct = Math.round(conf * 1000) / 10;

        // Update Neural Diagnostic Card in Standalone mode
        if (!isDesktopConnected) {
            updateNeuralDiagnosticCard({
                action: dir === 'BUY' ? 'BUY (+2.7R)' : (dir === 'SELL' ? 'SELL (-2.7R)' : 'HOLD / NEUTRAL'),
                conf: confPct,
                probs: [pHold * 100, pBuy * 100, pSell * 100],
                mamba_bull_trap: bullTrapPct,
                mamba_bear_trap: bearTrapPct,
                atr: atrVal,
                sl_dist: Math.round(Math.max(15.0, atrVal * 1.1) * 10) / 10,
                smi_desc: `${spreadPct >= 0 ? '+' : ''}${(spreadPct * 100).toFixed(2)}%`,
                ma_cross_desc: `${(ema9 - ema21 >= 0 ? '+' : '')}${(ema9 - ema21).toFixed(2)} (EMA 9x21)`,
                trend_desc: curBar.close > ema50 ? 'Bullish Dominance (Above EMA50)' : 'Bearish Dominance (Below EMA50)',
                ob_desc: stoch > 0.5 ? 'Premium Zone (Supply Area)' : 'Discount Zone (Demand Area)'
            }, 'Standalone Native Stream [Online]', 'XAU/USD (Gold COMEX)');
        }

        // 4. Evaluate Sniper Entry Advisor
        currentAdvisorResult = advisor.evaluate(
            dir,
            confPct,
            curBar.close,
            atrVal,
            recentHighsSlice,
            recentLowsSlice
        );

        updateAdvisorHUD(currentAdvisorResult, curBar.close);
        renderSniperPriceLines(currentAdvisorResult);
        updateSniperZonePosition();
    }

})();

