/**
 * FLOWDEV FRAME Tablet Edition - Causal Backtest Simulation Engine (JavaScript)
 * 100% Deterministic Event-Driven Replay matching Python BacktestWorker.
 */

class CausalBacktestEngine {
    constructor() {
        this.CONTRACT_SIZE = 100;
        this.SPREAD_PIPS = 0.75;
        this.SLIPPAGE_PIPS = 0.30;
        this.COMMISSION_PER_LOT = 3.50;
        this.SL_ATR_MULT = 1.5;
        this.TP_MAX_R = 2.7;
        this.BE_TRIGGER_R = 0.75;
        this.RATCHET_12_R = 1.2;
        this.TRAIL_TRIGGER_R = 1.5;
        this.TRAIL_DIST_R = 0.5;
        this.STALE_DECAY_BARS = 6;
        this.STALE_DECAY_R = 0.65;
        this.TIME_BARRIER_BARS = 12;
        this.TAU_BASE = 0.32;
        this.UNCERTAINTY_MARGIN = 0.01;
        this.LEVERAGE = 100.0;
        this.STOP_OUT_LEVEL = 0.50;
        this.SPREAD_BUFFER = 0.35;
        this.SLIP_BUFFER = 0.10;
    }

    run(bars, options = {}) {
        const capital = Math.max(100.0, Number(options.capital || 250.0));
        const sizingMode = options.sizingMode || 'dynamic'; // 'flat' or 'dynamic'
        const maxLotUser = Number(options.maxLot || 0.04);
        const startYear = options.startYear ? Number(options.startYear) : null;
        const endYear = options.endYear ? Number(options.endYear) : null;

        const sessionDefs = [
            { start: 1 * 60, end: 4 * 60, name: "Asia Early (01:00-04:00)" },
            { start: 4 * 60 + 30, end: 7 * 60, name: "Asia Late (04:30-07:00)" },
            { start: 8 * 60 + 30, end: 12 * 60 + 30, name: "London Core (08:30-12:30)" },
            { start: 13 * 60, end: 17 * 60, name: "NY Open (13:00-17:00)" },
            { start: 17 * 60 + 30, end: 21 * 60, name: "NY Core (17:30-21:00)" }
        ];

        let eqFlat = capital;
        let eqDyn = capital;
        let mcFlat = false;
        let mcDyn = false;

        const curveFlat = [{ time: bars[0][0], equity: eqFlat }];
        const curveDyn = [{ time: bars[0][0], equity: eqDyn }];
        const trades = [];

        let openTrade = null;
        let lastSessionTraded = "";
        let currentDay = null;
        let dailyLosses = 0;
        let dailyTradesCount = 0;
        let tradedAsiaToday = false;
        let lastLossDir = null;

        const totalBars = bars.length;

        for (let t = 0; t < totalBars; t++) {
            const bar = bars[t];
            const [
                tsSec, fOpen, fHigh, fLow, fClose, fVol,
                atrVal, ema50, ema200, entryEligible, isNewsBlackout,
                conf, act, margin, pBullTrap, pBearTrap
            ] = bar;

            const dt = new Date(tsSec * 1000);
            const year = dt.getUTCFullYear();
            const month = dt.getUTCMonth() + 1;
            const date = dt.getUTCDate();
            const dow = dt.getUTCDay(); // 0 is Sunday, 1 is Monday ... 5 is Friday, 6 is Saturday
            const h = dt.getUTCHours();
            const m = dt.getUTCMinutes();
            const tVal = h * 60 + m;
            const dInt = year * 10000 + month * 100 + date;

            // Date filtering
            if (startYear !== null && year < startYear) continue;
            if (endYear !== null && year > endYear) continue;

            // Day rollover
            if (dInt !== currentDay) {
                currentDay = dInt;
                dailyLosses = 0;
                dailyTradesCount = 0;
                tradedAsiaToday = false;
                lastLossDir = null;
            }

            // Active session
            let curSession = null;
            for (let s = 0; s < sessionDefs.length; s++) {
                if (tVal >= sessionDefs[s].start && tVal <= sessionDefs[s].end) {
                    curSession = sessionDefs[s].name;
                    break;
                }
            }

            // =========================================================
            // 1. EVALUATE ACTIVE POSITION
            // =========================================================
            if (openTrade !== null) {
                openTrade.barsHeld += 1;
                const barsHeld = openTrade.barsHeld;
                const d = openTrade.direction;
                const ep = openTrade.entryPrice;
                const slDist = openTrade.slDist;
                let curSl = openTrade.currentSl;
                const tpMaxP = openTrade.tpPrice;
                const beTriggerP = openTrade.beTriggerPrice;

                const lotFl = openTrade.lotFlat;
                const fricFl = openTrade.fricFlat;
                const lotDy = openTrade.lotDyn;
                const fricDy = openTrade.fricDyn;

                // Stop Out / Margin Call check
                const worstPrice = (d === "BUY") ? fLow : fHigh;
                const worstDiff = (d === "BUY") ? (worstPrice - ep) : (ep - worstPrice);

                if (!mcFlat) {
                    const worstFl = (worstDiff * lotFl * this.CONTRACT_SIZE) - fricFl;
                    const flFloatEq = eqFlat + worstFl;
                    const reqMFl = (lotFl * this.CONTRACT_SIZE * ep) / this.LEVERAGE;
                    if (flFloatEq <= (reqMFl * this.STOP_OUT_LEVEL)) {
                        mcFlat = true;
                        eqFlat = Math.max(0.0, flFloatEq);
                    }
                }

                if (!mcDyn) {
                    const worstDy = (worstDiff * lotDy * this.CONTRACT_SIZE) - fricDy;
                    const dyFloatEq = eqDyn + worstDy;
                    const reqMDy = (lotDy * this.CONTRACT_SIZE * ep) / this.LEVERAGE;
                    if (dyFloatEq <= (reqMDy * this.STOP_OUT_LEVEL)) {
                        mcDyn = true;
                        eqDyn = Math.max(0.0, dyFloatEq);
                    }
                }

                // Check Friday Closeout (Friday 20:00 UTC)
                const isFri = (dow === 5 && h >= 20) || dow === 6 || dow === 0;
                const isTb = (barsHeld >= this.TIME_BARRIER_BARS);

                let tradeClosed = false;
                let exitPrice = null;
                let exitReason = null;

                if (isFri) {
                    exitPrice = fOpen;
                    exitReason = "Penutupan Jumat (Bebas Risiko Akhir Pekan)";
                    tradeClosed = true;
                } else if (isTb) {
                    exitPrice = fClose;
                    exitReason = `Batas Waktu Maksimal (${this.TIME_BARRIER_BARS / 2} Jam)`;
                    tradeClosed = true;
                } else {
                    const effectiveStaleBars = (openTrade.atrAtEntry < 14.0) ? 9 : this.STALE_DECAY_BARS;
                    if (barsHeld >= effectiveStaleBars && !openTrade.beActivated && !openTrade.staleDecayActivated) {
                        openTrade.staleDecayActivated = true;
                        const decaySl = (d === "BUY")
                            ? Math.round((ep - (this.STALE_DECAY_R * slDist)) * 100) / 100
                            : Math.round((ep + (this.STALE_DECAY_R * slDist)) * 100) / 100;
                        curSl = (d === "BUY") ? Math.max(curSl, decaySl) : Math.min(curSl, decaySl);
                        openTrade.currentSl = curSl;
                    }

                    if (d === "BUY") {
                        const hitSl = (fLow <= curSl);
                        const hitTp = (fHigh >= tpMaxP);
                        if (hitSl && hitTp) {
                            const distSl = Math.abs(fOpen - curSl);
                            const distTp = Math.abs(fOpen - tpMaxP);
                            if (distTp < distSl) {
                                exitPrice = tpMaxP;
                                exitReason = `Target Untung (+${openTrade.dynTpR}R)`;
                                tradeClosed = true;
                            } else {
                                exitPrice = curSl;
                                exitReason = openTrade.beActivated ? "Titik Impas / BEP Terlindungi" :
                                    (openTrade.staleDecayActivated ? "Pemotongan Risiko Waktu Stagnan" : "Batas Rugi (SL)");
                                tradeClosed = true;
                            }
                        } else if (hitSl) {
                            exitPrice = curSl;
                            exitReason = openTrade.beActivated ? "Titik Impas / BEP Terlindungi" :
                                (openTrade.staleDecayActivated ? "Pemotongan Risiko Waktu Stagnan" : "Batas Rugi (SL)");
                            tradeClosed = true;
                        } else if (fHigh >= tpMaxP) {
                            exitPrice = tpMaxP;
                            exitReason = `Target Untung (+${openTrade.dynTpR}R)`;
                            tradeClosed = true;
                        } else {
                            if (!openTrade.beActivated && fHigh >= beTriggerP) {
                                openTrade.beActivated = true;
                                const newSl = Math.round((ep - (0.15 * slDist)) * 100) / 100;
                                openTrade.currentSl = Math.max(curSl, newSl);
                            }
                            const rGain = (fHigh - ep) / slDist;
                            if (this.RATCHET_12_R > 0 && rGain >= 1.2) {
                                openTrade.ratchetActivated = true;
                                openTrade.currentSl = Math.max(openTrade.currentSl, Math.round((ep + (this.RATCHET_12_R * slDist)) * 100) / 100);
                            }
                            if (rGain >= this.TRAIL_TRIGGER_R) {
                                openTrade.trailActivated = true;
                                openTrade.currentSl = Math.max(openTrade.currentSl, Math.round((fHigh - (this.TRAIL_DIST_R * slDist)) * 100) / 100);
                            }
                        }
                    } else { // SELL
                        const hitSl = (fHigh >= curSl);
                        const hitTp = (fLow <= tpMaxP);
                        if (hitSl && hitTp) {
                            const distSl = Math.abs(fOpen - curSl);
                            const distTp = Math.abs(fOpen - tpMaxP);
                            if (distTp < distSl) {
                                exitPrice = tpMaxP;
                                exitReason = `Target Untung (+${openTrade.dynTpR}R)`;
                                tradeClosed = true;
                            } else {
                                exitPrice = curSl;
                                exitReason = openTrade.beActivated ? "Titik Impas / BEP Terlindungi" :
                                    (openTrade.staleDecayActivated ? "Pemotongan Risiko Waktu Stagnan" : "Batas Rugi (SL)");
                                tradeClosed = true;
                            }
                        } else if (hitSl) {
                            exitPrice = curSl;
                            exitReason = openTrade.beActivated ? "Titik Impas / BEP Terlindungi" :
                                (openTrade.staleDecayActivated ? "Pemotongan Risiko Waktu Stagnan" : "Batas Rugi (SL)");
                            tradeClosed = true;
                        } else if (fLow <= tpMaxP) {
                            exitPrice = tpMaxP;
                            exitReason = `Target Untung (+${openTrade.dynTpR}R)`;
                            tradeClosed = true;
                        } else {
                            if (!openTrade.beActivated && fLow <= beTriggerP) {
                                openTrade.beActivated = true;
                                const newSl = Math.round((ep + (0.15 * slDist)) * 100) / 100;
                                openTrade.currentSl = Math.min(curSl, newSl);
                            }
                            const rGain = (ep - fLow) / slDist;
                            if (this.RATCHET_12_R > 0 && rGain >= 1.2) {
                                openTrade.ratchetActivated = true;
                                openTrade.currentSl = Math.min(openTrade.currentSl, Math.round((ep - (this.RATCHET_12_R * slDist)) * 100) / 100);
                            }
                            if (rGain >= this.TRAIL_TRIGGER_R) {
                                openTrade.trailActivated = true;
                                openTrade.currentSl = Math.min(openTrade.currentSl, Math.round((fLow + (this.TRAIL_DIST_R * slDist)) * 100) / 100);
                            }
                        }
                    }
                }

                if (tradeClosed) {
                    const priceDiff = (d === "BUY") ? (exitPrice - ep) : (ep - exitPrice);

                    let pnlFl = 0.0;
                    if (!mcFlat) {
                        pnlFl = Math.round(((priceDiff * lotFl * this.CONTRACT_SIZE) - fricFl) * 100) / 100;
                        eqFlat = Math.round((eqFlat + pnlFl) * 100) / 100;
                        curveFlat.push({ time: tsSec, equity: eqFlat });
                    }

                    let pnlDy = 0.0;
                    if (!mcDyn) {
                        pnlDy = Math.round(((priceDiff * lotDy * this.CONTRACT_SIZE) - fricDy) * 100) / 100;
                        eqDyn = Math.round((eqDyn + pnlDy) * 100) / 100;
                        curveDyn.push({ time: tsSec, equity: eqDyn });
                    }

                    const activePnl = (sizingMode === 'dynamic') ? pnlDy : pnlFl;
                    const activeLot = (sizingMode === 'dynamic') ? lotDy : lotFl;
                    const activeEq = (sizingMode === 'dynamic') ? eqDyn : eqFlat;

                    if (activePnl < 0) {
                        dailyLosses += 1;
                        lastLossDir = d;
                    }

                    const entryDt = new Date(openTrade.entryTs * 1000);
                    const monthStr = `${entryDt.getUTCFullYear()}-${String(entryDt.getUTCMonth() + 1).padStart(2, '0')}`;

                    trades.push({
                        time: entryDt.toISOString().replace('T', ' ').substring(0, 19),
                        month: monthStr,
                        dir: d,
                        entry: ep,
                        exit: exitPrice,
                        exitTime: dt.toISOString().replace('T', ' ').substring(0, 19),
                        barsHeld: barsHeld,
                        conf: Math.round(openTrade.conf * 1000) / 10,
                        slDist: slDist,
                        lot: activeLot,
                        pnl: activePnl,
                        equity: activeEq,
                        win: activePnl > 0 ? 1 : 0,
                        session: openTrade.session,
                        exitReason: exitReason,
                        lotFlat: lotFl,
                        pnlFlat: pnlFl,
                        equityFlat: eqFlat,
                        lotDyn: lotDy,
                        pnlDyn: pnlDy,
                        equityDyn: eqDyn
                    });

                    openTrade = null;
                }
            }

            // =========================================================
            // 2. SCAN FOR ENTRY ON CLOSED BAR t (IF FLAT)
            // =========================================================
            if (openTrade === null) {
                const primaryMc = (sizingMode === 'dynamic') ? mcDyn : mcFlat;
                if (primaryMc) continue;

                if (!curSession) continue;
                if (curSession === lastSessionTraded) continue;
                if (curSession === "London Core (08:30-12:30)" && tradedAsiaToday) continue;
                if (!entryEligible) continue;
                if (isNewsBlackout) continue;
                if (dow === 5 && h >= 18) continue; // Friday after 18:00 UTC
                if (h === 7 || (h === 8 && m < 30)) continue; // Pre-London blackout
                if (dInt === 20260101 || dInt === 20260102) continue; // New Year holiday

                if (dailyLosses >= 2) continue;
                if (dailyTradesCount >= 2) continue;

                if (conf <= 0 || act === 0) continue;

                // Minimum Volatility Floor
                const minAtrFloor = (fClose >= 3000.0) ? 9.0 : Math.max(2.5, fClose * 0.0020);
                if (atrVal < minAtrFloor) continue;

                const medAtrThresh = (fClose >= 3000.0) ? 13.0 : Math.max(4.0, fClose * 0.0028);
                let effectiveTau = this.TAU_BASE;
                if (atrVal < medAtrThresh) effectiveTau += 0.04;
                effectiveTau += 0.01; // Model 4 calibration

                if (curSession === "Asia Early (01:00-04:00)") effectiveTau += 0.02;
                if (curSession === "London Core (08:30-12:30)") effectiveTau += 0.02;

                const highAtrThresh = (fClose >= 3000.0) ? 20.0 : Math.max(6.0, fClose * 0.0044);
                if (atrVal >= highAtrThresh && margin < 0.18) continue;

                const maxAtrThresh = (fClose >= 3000.0) ? 65.0 : Math.max(20.0, fClose * 0.0145);
                if (atrVal > maxAtrThresh) continue;

                let shouldFire = false;
                let action = null;
                if (conf >= effectiveTau && margin >= this.UNCERTAINTY_MARGIN) {
                    shouldFire = true;
                    action = (act === 1) ? "BUY" : "SELL";
                }

                if (shouldFire && action) {
                    // Macro Trend Gate (EMA200)
                    if (action === "BUY" && fClose < ema200) continue;
                    if (action === "SELL" && fClose > ema200) continue;

                    // Intermediate Momentum Guard (EMA50)
                    const counterDist = (action === "BUY") ? (ema50 - fClose) : (fClose - ema50);
                    const counterAtr = (atrVal > 0) ? (counterDist / atrVal) : 0.0;
                    if (counterAtr > 1.2) continue;

                    if (lastLossDir !== null && lastLossDir === action) continue;

                    // Mean Reversion Overextension (EMA200)
                    const distEma = Math.abs(fClose - ema200);
                    if ((distEma / atrVal) > 7.0) continue;

                    // Mamba SSM Anti-Trap Gate
                    if (action === "BUY" && pBullTrap >= 0.35) continue;
                    if (action === "SELL" && pBearTrap >= 0.35) continue;

                    if (curSession.includes("Asia")) tradedAsiaToday = true;
                    lastSessionTraded = curSession;
                    dailyTradesCount += 1;

                    // Next-Open Fill at bar t+1
                    const nextT = t + 1;
                    if (nextT >= totalBars) break;

                    const nextBar = bars[nextT];
                    const nextOpen = nextBar[1];
                    const nextTs = nextBar[0];

                    const ep = (action === "BUY")
                        ? Math.round((nextOpen + this.SPREAD_BUFFER + this.SLIP_BUFFER) * 100) / 100
                        : Math.round((nextOpen - this.SPREAD_BUFFER - this.SLIP_BUFFER) * 100) / 100;

                    const capitalScale = capital / 250.0;
                    const baseLot = Math.max(0.01, Math.round(capitalScale * 0.01 * 100) / 100);
                    const lotFl = baseLot;

                    const userMaxLotEffective = (maxLotUser < baseLot)
                        ? Math.max(maxLotUser, Math.round(maxLotUser * capitalScale * 100) / 100)
                        : maxLotUser;

                    const tier1Cap = Math.round(baseLot * 2.0 * 100) / 100;
                    const tier2Cap = Math.round(baseLot * 3.0 * 100) / 100;
                    const tier3Cap = Math.round(baseLot * 3.5 * 100) / 100;
                    const tier4Cap = Math.round(baseLot * 4.0 * 100) / 100;

                    let effectiveMaxLot;
                    if (eqDyn < (capital * 2.4)) {
                        effectiveMaxLot = Math.min(userMaxLotEffective, tier1Cap);
                    } else if (eqDyn < (capital * 4.8)) {
                        effectiveMaxLot = Math.min(userMaxLotEffective, tier2Cap);
                    } else if (eqDyn < (capital * 7.2)) {
                        effectiveMaxLot = Math.min(userMaxLotEffective, tier3Cap);
                    } else {
                        effectiveMaxLot = Math.min(userMaxLotEffective, tier4Cap);
                    }

                    let rawLotDy = (eqDyn / capital) * baseLot;
                    const activeTrap = (action === "BUY") ? pBullTrap : pBearTrap;
                    if (activeTrap < 0.10 && margin >= 0.20) {
                        rawLotDy = rawLotDy * 1.50;
                    } else if (activeTrap < 0.15 && margin >= 0.18) {
                        rawLotDy = rawLotDy * 1.35;
                    }

                    const maxAllowedLot = (eqDyn * 0.70) / ep;
                    const lotDy = Math.round(Math.max(baseLot, Math.min(effectiveMaxLot, rawLotDy, maxAllowedLot)) * 100) / 100;

                    const fricFl = Math.round((
                        (this.SPREAD_PIPS * 0.10 * lotFl * this.CONTRACT_SIZE) +
                        (this.SLIPPAGE_PIPS * 0.10 * lotFl * this.CONTRACT_SIZE * 2) +
                        (this.COMMISSION_PER_LOT * lotFl)
                    ) * 1000) / 1000;

                    const fricDy = Math.round((
                        (this.SPREAD_PIPS * 0.10 * lotDy * this.CONTRACT_SIZE) +
                        (this.SLIPPAGE_PIPS * 0.10 * lotDy * this.CONTRACT_SIZE * 2) +
                        (this.COMMISSION_PER_LOT * lotDy)
                    ) * 1000) / 1000;

                    const slDist = Math.round(Math.max(8.0, Math.min(25.0, atrVal * this.SL_ATR_MULT)) * 100) / 100;
                    const beEnabled = (atrVal >= 10.0);

                    let dynTpR;
                    const activeTrapProb = (action === "BUY") ? pBullTrap : pBearTrap;
                    if (atrVal >= 14.0 && activeTrapProb < 0.12 && margin >= 0.22) {
                        dynTpR = 2.7;
                    } else {
                        dynTpR = (atrVal < 18.0) ? 1.0 : this.TP_MAX_R;
                    }

                    let slP, tpMaxP, beTriggerP;
                    if (action === "BUY") {
                        slP = Math.round((ep - slDist) * 100) / 100;
                        tpMaxP = Math.round((ep + (dynTpR * slDist)) * 100) / 100;
                        beTriggerP = beEnabled ? Math.round((ep + (this.BE_TRIGGER_R * slDist)) * 100) / 100 : Math.round((ep + (dynTpR * slDist * 10)) * 100) / 100;
                    } else {
                        slP = Math.round((ep + slDist) * 100) / 100;
                        tpMaxP = Math.round((ep - (dynTpR * slDist)) * 100) / 100;
                        beTriggerP = beEnabled ? Math.round((ep - (this.BE_TRIGGER_R * slDist)) * 100) / 100 : Math.round((ep - (dynTpR * slDist * 10)) * 100) / 100;
                    }

                    openTrade = {
                        entryTs: nextTs,
                        session: curSession,
                        direction: action,
                        entryPrice: ep,
                        slDist: slDist,
                        currentSl: slP,
                        tpPrice: tpMaxP,
                        dynTpR: dynTpR,
                        beTriggerPrice: beTriggerP,
                        beActivated: false,
                        ratchetActivated: false,
                        trailActivated: false,
                        staleDecayActivated: false,
                        atrAtEntry: atrVal,
                        barsHeld: 0,
                        lotFlat: lotFl,
                        fricFlat: fricFl,
                        lotDyn: lotDy,
                        fricDyn: fricDy,
                        conf: conf
                    };
                }
            }
        }

        // Performance Metrics calculation
        const chosenCurve = (sizingMode === 'dynamic') ? curveDyn : curveFlat;
        const endEq = chosenCurve[chosenCurve.length - 1].equity;
        const netPnl = Math.round((endEq - capital) * 100) / 100;

        let wins = 0;
        let totalWinAmt = 0;
        let totalLossAmt = 0;
        let peakEq = capital;
        let maxDdPct = 0;

        for (let i = 0; i < trades.length; i++) {
            const tr = trades[i];
            const p = tr.pnl;
            if (p > 0) {
                wins++;
                totalWinAmt += p;
            } else {
                totalLossAmt += Math.abs(p);
            }
        }

        for (let i = 0; i < chosenCurve.length; i++) {
            const eq = chosenCurve[i].equity;
            if (eq > peakEq) peakEq = eq;
            const dd = ((peakEq - eq) / peakEq) * 100;
            if (dd > maxDdPct) maxDdPct = dd;
        }

        const winRate = trades.length > 0 ? Math.round((wins / trades.length) * 1000) / 10 : 0.0;
        const profitFactor = totalLossAmt > 0 ? Math.round((totalWinAmt / totalLossAmt) * 100) / 100 : (totalWinAmt > 0 ? 99.0 : 0.0);

        return {
            totalTrades: trades.length,
            winRate: winRate,
            netPnl: netPnl,
            endEquity: endEq,
            profitFactor: profitFactor,
            maxDrawdown: Math.round(maxDdPct * 10) / 10,
            trades: trades,
            equityCurve: chosenCurve
        };
    }
}

if (typeof window !== 'undefined') {
    window.CausalBacktestEngine = CausalBacktestEngine;
}
if (typeof module !== 'undefined' && module.exports) {
    module.exports = CausalBacktestEngine;
}
