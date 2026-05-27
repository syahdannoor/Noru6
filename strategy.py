"""
Strategy Engine — Smart Money + Technical Analysis for XAUUSD
AGGRESSIVE MODE: M15 signals, tight SL, momentum catches
"""

import pandas as pd
import numpy as np
from datetime import datetime
from config import STRATEGY, RISK


class StrategyEngine:
    def __init__(self):
        self.symbol = "XAUUSD"
        self.last_signal = None
        self.signal_cooldown = 900  # 15 minutes between same-direction signals

    def analyze(self, df_d1: pd.DataFrame, df_h1: pd.DataFrame, df_m15: pd.DataFrame) -> dict:
        """
        Full market analysis — returns signal dict
        """
        if df_d1.empty or df_h1.empty:
            return {"signal": "NONE", "confidence": 0, "reason": "No data"}

        # Compute indicators
        trend = self._analyze_trend(df_d1, df_h1)
        support_resistance = self._find_support_resistance(df_m15)  # Use M15 for near-term S/R
        ob_patterns = self._detect_order_blocks(df_m15)  # Detect OBs on M15 for quick entries
        price_action = self._price_action_signal(df_m15)

        # Combine signals
        buy_score = 0
        sell_score = 0
        reasons = []

        # --- Trend (weight: medium) ---
        if trend["direction"] == "BULLISH":
            buy_score += 2
            reasons.append("H1 trend bullish")
        elif trend["direction"] == "BEARISH":
            sell_score += 2
            reasons.append("H1 trend bearish")

        # --- Momentum (weight: high) ---
        rsi_m15 = trend.get("rsi_m15", 50)
        if rsi_m15 < 30:
            buy_score += 3
            reasons.append(f"M15 RSI oversold ({rsi_m15:.0f})")
        elif rsi_m15 > 70:
            sell_score += 3
            reasons.append(f"M15 RSI overbought ({rsi_m15:.0f})")

        # Momentum on M5 direction
        if price_action["bull_streak"] >= 2:
            buy_score += 1.5
        if price_action["bear_streak"] >= 2:
            sell_score += 1.5

        # --- Price Action (weight: high on M15) ---
        if price_action.get("bullish_engulf"):
            buy_score += 3
            reasons.append("Bullish engulfing M15")
        elif price_action.get("bearish_engulf"):
            sell_score += 3
            reasons.append("Bearish engulfing M15")

        # Recent candle close direction
        last_candle = df_m15.iloc[-1] if not df_m15.empty else None
        if last_candle is not None:
            if last_candle["close"] > last_candle["open"]:
                # Bullish candle - check size
                body = last_candle["close"] - last_candle["open"]
                range_c = last_candle["high"] - last_candle["low"]
                if range_c > 0 and body / range_c > 0.6:
                    buy_score += 2
                    reasons.append("Large bullish M15 candle")
            else:
                body = last_candle["open"] - last_candle["close"]
                range_c = last_candle["high"] - last_candle["low"]
                if range_c > 0 and body / range_c > 0.6:
                    sell_score += 2
                    reasons.append("Large bearish M15 candle")

        # --- Order Block (weight: high) ---
        if ob_patterns["bullish_ob"]:
            buy_score += 2.5
            reasons.append(f"Bullish OB M15")
        elif ob_patterns["bearish_ob"]:
            sell_score += 2.5
            reasons.append(f"Bearish OB M15")

        # --- Support/Resistance (weight: medium) ---
        current_price = df_m15.iloc[-1]["close"] if not df_m15.empty else (df_h1.iloc[-1]["close"] if not df_h1.empty else 0)
        sr = support_resistance
        if sr.get("nearest_support"):
            dist_s = (current_price - sr["nearest_support"]) / current_price * 100
            if 0 < dist_s < 0.15:  # Very close to support (within 0.15%)
                buy_score += 1.5
                reasons.append(f"At support ${sr['nearest_support']:.1f}")
        if sr.get("nearest_resistance"):
            dist_r = (sr["nearest_resistance"] - current_price) / current_price * 100
            if 0 < dist_r < 0.15:
                sell_score += 1.5
                reasons.append(f"At resistance ${sr['nearest_resistance']:.1f}")

        # --- Volume / momentum ---
        avg_vol = df_m15["tick_volume"].tail(10).mean() if not df_m15.empty else 1
        cur_vol = df_m15.iloc[-1]["tick_volume"] if not df_m15.empty else 1
        vol_ratio = cur_vol / avg_vol if avg_vol > 0 else 1
        if vol_ratio > 1.8:
            reasons.append(f"Volume spiking ({vol_ratio:.1f}x)")

        # Decision - easier threshold for aggressive
        threshold = 4.0  # Lower threshold = more trades

        signal = "NONE"
        confidence = 0

        if buy_score > sell_score and buy_score >= threshold:
            signal = "BUY"
            confidence = min(buy_score / 8.0, 0.95)
        elif sell_score > buy_score and sell_score >= threshold:
            signal = "SELL"
            confidence = min(sell_score / 8.0, 0.95)
        else:
            signal = "NONE"
            confidence = 0
            reasons.append(f"No edge (buy:{buy_score:.1f} sell:{sell_score:.1f})")

        return {
            "signal": signal,
            "direction": "BUY" if signal == "BUY" else ("SELL" if signal == "SELL" else "NONE"),
            "confidence": round(confidence, 2),
            "entry_price": current_price,
            "buy_score": round(buy_score, 1),
            "sell_score": round(sell_score, 1),
            "reason": " | ".join(reasons),
            "support_resistance": support_resistance,
            "indicators": {
                "rsi_m15": round(rsi_m15, 1),
                "trend": trend["direction"],
                "atr": round(trend.get("atr", 0), 2),
            },
            "timestamp": datetime.now().isoformat(),
        }

    def _analyze_trend(self, df_d1: pd.DataFrame, df_h1: pd.DataFrame) -> dict:
        """Analyze trend — focus on H1 and M15 momentum"""
        # H1 EMA trend
        df_h1["ema20"] = df_h1["close"].ewm(span=20, adjust=False).mean()
        df_h1["ema50"] = df_h1["close"].ewm(span=50, adjust=False).mean()
        last_h1 = df_h1.iloc[-1]
        h1_bull = last_h1["close"] > last_h1["ema50"]

        # RSI on H1
        delta = df_h1["close"].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        rsi_h1 = 100 - (100 / (1 + rs))

        # ATR on H1
        high_low = df_h1["high"] - df_h1["low"]
        high_close = abs(df_h1["high"] - df_h1["close"].shift())
        low_close = abs(df_h1["low"] - df_h1["close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1] if len(tr) >= 14 else tr.mean()

        # D1 direction
        df_d1["ema20"] = df_d1["close"].ewm(span=20, adjust=False).mean()
        last_d1 = df_d1.iloc[-1]
        d1_bull = last_d1["close"] > last_d1["ema20"]

        direction = "BULLISH" if h1_bull else "BEARISH"
        d1_direction = "BULLISH" if d1_bull else "BEARISH"

        return {
            "direction": direction,
            "d1_direction": d1_direction,
            "rsi_h1": rsi_h1.iloc[-1] if not rsi_h1.empty else 50,
            "atr": atr,
        }

    def _find_support_resistance(self, df: pd.DataFrame) -> dict:
        """Find near-term S/R from recent price action"""
        if df.empty or len(df) < 10:
            return {}

        recent = df.tail(20)
        highs = recent["high"].values
        lows = recent["low"].values
        current_price = df.iloc[-1]["close"]

        pivot_highs = []
        pivot_lows = []
        for i in range(2, len(recent) - 2):
            if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and \
               highs[i] > highs[i + 1] and highs[i] > highs[i + 2]:
                pivot_highs.append(highs[i])
            if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and \
               lows[i] < lows[i + 1] and lows[i] < lows[i + 2]:
                pivot_lows.append(lows[i])

        supports_below = [l for l in pivot_lows if l < current_price]
        resistances_above = [h for h in pivot_highs if h > current_price]

        return {
            "nearest_support": max(supports_below) if supports_below else None,
            "nearest_resistance": min(resistances_above) if resistances_above else None,
        }

    def _detect_order_blocks(self, df: pd.DataFrame) -> dict:
        """Detect order blocks on M15 for quick entries"""
        if df.empty or len(df) < 20:
            return {"bullish_ob": False, "bearish_ob": False}

        recent = df.tail(20)
        avg_body = abs(recent["close"] - recent["open"]).mean()
        current_price = df.iloc[-1]["close"]

        bullish_ob = False
        bearish_ob = False

        lookback = min(20, len(recent) - 2)
        for i in range(lookback):
            candle = recent.iloc[i]
            body = abs(candle["close"] - candle["open"])
            range_c = candle["high"] - candle["low"]
            if range_c == 0:
                continue
            body_ratio = body / range_c

            if body_ratio >= 0.5 and body >= 0.015 * avg_body:
                # Bullish OB
                if candle["close"] > candle["open"]:
                    ob_low = candle["close"]
                    candles_after = recent.iloc[i + 1:]
                    if not candles_after.empty:
                        if candles_after["low"].min() <= ob_low and current_price >= ob_low * 0.998:
                            bullish_ob = True
                # Bearish OB
                elif candle["close"] < candle["open"]:
                    ob_high = candle["open"]
                    candles_after = recent.iloc[i + 1:]
                    if not candles_after.empty:
                        if candles_after["high"].max() >= ob_high and current_price <= ob_high * 1.002:
                            bearish_ob = True

        return {"bullish_ob": bullish_ob, "bearish_ob": bearish_ob}

    def _price_action_signal(self, df_m15: pd.DataFrame) -> dict:
        """Analyze M15 price action"""
        if df_m15.empty or len(df_m15) < 5:
            return {"bullish": False, "bearish": False, "bull_streak": 0, "bear_streak": 0}

        last_5 = df_m15.tail(5)
        bull_streak = sum(1 for i in range(len(last_5)) if last_5.iloc[i]["close"] > last_5.iloc[i]["open"])
        bear_streak = sum(1 for i in range(len(last_5)) if last_5.iloc[i]["close"] < last_5.iloc[i]["open"])

        # Engulfing
        bullish_engulf = False
        bearish_engulf = False
        if len(last_5) >= 2:
            prev = last_5.iloc[-2]
            curr = last_5.iloc[-1]
            if curr["close"] > curr["open"] and prev["close"] < prev["open"]:
                if curr["open"] < prev["close"] and curr["close"] > prev["open"]:
                    bullish_engulf = True
            elif curr["close"] < curr["open"] and prev["close"] > prev["open"]:
                if curr["open"] > prev["close"] and curr["close"] < prev["open"]:
                    bearish_engulf = True

        return {
            "bullish": bull_streak >= 3 or bullish_engulf,
            "bearish": bear_streak >= 3 or bearish_engulf,
            "bull_streak": bull_streak,
            "bear_streak": bear_streak,
            "bullish_engulf": bullish_engulf,
            "bearish_engulf": bearish_engulf,
        }
