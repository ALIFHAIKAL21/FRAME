/**
 * FLOWDEV FRAME Tablet Edition - Standalone Sniper Entry Advisor (JavaScript)
 * Dedicated Institutional Module for Precision Entry Timing, TP, and SL.
 * Activates strictly when AI directional confidence >= 60.0%.
 */

class SniperEntryAdvisor {
    constructor(minConfidence = 60.0, defaultRrRatio = 2.0, slAtrMult = 1.5, safetyBufferAtr = 0.10) {
        this.minConfidence = minConfidence;
        this.defaultRrRatio = defaultRrRatio;
        this.slAtrMult = slAtrMult;
        this.safetyBufferAtr = safetyBufferAtr;
    }

    evaluate(direction, confidence, currentClose, atr14, recentHighs = null, recentLows = null) {
        if (confidence < this.minConfidence) {
            return {
                isActive: false,
                reason: `Keyakinan AI (${confidence.toFixed(1)}%) belum mencapai batas minimal 60.0%`,
                direction: direction,
                confidence: confidence
            };
        }

        const dir = String(direction).toUpperCase();
        if (dir !== 'BUY' && dir !== 'SELL') {
            return {
                isActive: false,
                reason: `Arah tidak valid: ${direction}`,
                direction: direction,
                confidence: confidence
            };
        }

        const atr = Math.max(1.5, Number(atr14));
        const cPrice = Number(currentClose);
        const retraceDepthAtr = 0.20;

        let optimalEntry, zoneMin, zoneMax, slPrice, tpPrice, slDist, tpDist;

        if (dir === 'BUY') {
            optimalEntry = Math.round((cPrice - (retraceDepthAtr * atr)) * 100) / 100;
            zoneMin = Math.round((cPrice - (0.35 * atr)) * 100) / 100;
            zoneMax = Math.round((cPrice - (0.12 * atr)) * 100) / 100;

            let swingLow = optimalEntry - (this.slAtrMult * atr);
            if (recentLows && recentLows.length >= 5) {
                const slice = recentLows.slice(-10);
                swingLow = Math.min(...slice);
            }
            const rawSl = Math.min(swingLow, optimalEntry - (this.slAtrMult * atr));
            slPrice = Math.round((rawSl - (this.safetyBufferAtr * atr)) * 100) / 100;

            const minSlDist = Math.max(8.0 * 0.10, 0.8 * atr);
            const maxSlDist = Math.max(minSlDist, 2.5 * atr);
            slDist = Math.min(Math.max(optimalEntry - slPrice, minSlDist), maxSlDist);
            slPrice = Math.round((optimalEntry - slDist) * 100) / 100;

            tpDist = Math.round((slDist * this.defaultRrRatio) * 100) / 100;
            tpPrice = Math.round((optimalEntry + tpDist) * 100) / 100;
        } else {
            optimalEntry = Math.round((cPrice + (retraceDepthAtr * atr)) * 100) / 100;
            zoneMin = Math.round((cPrice + (0.12 * atr)) * 100) / 100;
            zoneMax = Math.round((cPrice + (0.35 * atr)) * 100) / 100;

            let swingHigh = optimalEntry + (this.slAtrMult * atr);
            if (recentHighs && recentHighs.length >= 5) {
                const slice = recentHighs.slice(-10);
                swingHigh = Math.max(...slice);
            }
            const rawSl = Math.max(swingHigh, optimalEntry + (this.slAtrMult * atr));
            slPrice = Math.round((rawSl + (this.safetyBufferAtr * atr)) * 100) / 100;

            const minSlDist = Math.max(8.0 * 0.10, 0.8 * atr);
            const maxSlDist = Math.max(minSlDist, 2.5 * atr);
            slDist = Math.min(Math.max(slPrice - optimalEntry, minSlDist), maxSlDist);
            slPrice = Math.round((optimalEntry + slDist) * 100) / 100;

            tpDist = Math.round((slDist * this.defaultRrRatio) * 100) / 100;
            tpPrice = Math.round((optimalEntry - tpDist) * 100) / 100;
        }

        const zLo = Math.min(zoneMin, zoneMax);
        const zHi = Math.max(zoneMin, zoneMax);
        optimalEntry = Math.round(Math.min(Math.max(optimalEntry, zLo), zHi) * 100) / 100;
        const inZone = (cPrice >= zLo && cPrice <= zHi);

        let actionAdvice;
        if (inZone) {
            actionAdvice = "Bisa Masuk Sekarang (Harga Sudah di Area Bagus)";
        } else if (dir === 'BUY') {
            actionAdvice = `Tunggu Harga Turun ke Area Masuk ($${zLo.toFixed(2)} - $${zHi.toFixed(2)})`;
        } else {
            actionAdvice = `Tunggu Harga Naik ke Area Masuk ($${zLo.toFixed(2)} - $${zHi.toFixed(2)})`;
        }

        const riskPips = Math.round((slDist / 0.10) * 10) / 10;
        const rewardPips = Math.round((tpDist / 0.10) * 10) / 10;
        const rrActual = riskPips > 0 ? Math.round((rewardPips / riskPips) * 100) / 100 : this.defaultRrRatio;

        return {
            isActive: true,
            direction: dir,
            confidence: Math.round(confidence * 10) / 10,
            signalClose: cPrice,
            optimalEntryPrice: optimalEntry,
            entryMin: zLo,
            entryMax: zHi,
            actionAdvice: actionAdvice,
            stopLossPrice: slPrice,
            takeProfitPrice: tpPrice,
            riskPips: riskPips,
            rewardPips: rewardPips,
            riskRewardRatio: rrActual,
            inZone: inZone
        };
    }
}

if (typeof window !== 'undefined') {
    window.SniperEntryAdvisor = SniperEntryAdvisor;
}
if (typeof module !== 'undefined' && module.exports) {
    module.exports = SniperEntryAdvisor;
}
