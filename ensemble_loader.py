"""
ensemble_loader.py — Load pre-computed ensemble forecasts from _ensemble_train.py.

Decouples training from inference:
  - _ensemble_train.py trains all 28 models → saves ensemble_results.json
  - EnsembleLoader loads the JSON and provides consensus signal
  - auto_trade uses EnsembleLoader instead of its own NHITS engines
"""
import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta


class EnsembleLoader:
    """Load ensemble forecasts and provide multi-TF weighted consensus."""

    TF_ORDER = ["M3", "M5", "M15", "M30", "H1", "H4", "D1"]
    TF_WEIGHTS = {"M3": 0.8, "M5": 1.0, "M15": 1.2, "M30": 1.5, "H1": 1.5, "H4": 1.5, "D1": 1.5}

    def __init__(self, results_path: str = None):
        base = Path(__file__).parent / "ensemble"
        self.results_path = results_path or str(base / "ensemble_results.json")
        self.data = {}
        self.generated_at = None
        self.price = 0
        self.final_bias = "NEUTRAL"
        self.loaded_at = None
        self._load()

    def _load(self):
        """Load ensemble results from JSON."""
        if not os.path.exists(self.results_path):
            print(f"[ENSEMBLE] ⚠ No results at {self.results_path}")
            self.data = {}
            return

        with open(self.results_path) as f:
            raw = json.load(f)

        # Top-level metadata
        self.generated_at = raw.get("generated_at", "")
        self.price = raw.get("price", 0)
        self.final_bias = raw.get("final_bias", "NEUTRAL")

        # Per-TF data lives under "ensemble" key
        self.data = raw.get("ensemble", {})
        self.loaded_at = datetime.now()
        loaded_tfs = list(self.data.keys())
        print(f"[ENSEMBLE] ✅ Loaded {len(loaded_tfs)} TF forecasts: {loaded_tfs}")
        print(f"[ENSEMBLE] Weighted bias: {self.final_bias} | Price: ${self.price:.2f}")

    def refresh(self, max_age_minutes: int = 60) -> bool:
        """Reload if file is fresher than our cache or older than max_age."""
        if not os.path.exists(self.results_path):
            return False
        mtime = datetime.fromtimestamp(os.path.getmtime(self.results_path))
        if self.loaded_at is None or mtime > self.loaded_at or (datetime.now() - self.loaded_at) > timedelta(minutes=max_age_minutes):
            self._load()
            return True
        return False

    @property
    def ready(self) -> bool:
        return len(self.data) >= 3  # at least 3 TFs loaded

    def get_consensus(self, price: float) -> dict:
        """Compute weighted multi-TF consensus from all available TFs.

        Returns same shape as old _get_consensus for drop-in replacement.
        """
        if not self.ready:
            return {
                "signal": "NONE",
                "confidence": 0.0,
                "tp_price": price,
                "forecast_change_pct": 0.0,
                "details": {},
            }

        buy_weight = sell_weight = total_weight = 0.0
        tf_signals = {}
        all_forecasts_buy = []
        all_forecasts_sell = []

        for tf in self.TF_ORDER:
            tf_data = self.data.get(tf)
            if not tf_data:
                continue

            signal = tf_data.get("signal", "NEUTRAL")
            conf = tf_data.get("confidence", 0)
            agreement = tf_data.get("agreement_pct", 0)
            change_pct = tf_data.get("change_pct", 0)
            forecast = tf_data.get("avg_forecast", [])

            w = self.TF_WEIGHTS.get(tf, 1.0)

            # Weight multiplier from agreement
            if agreement >= 80:
                aggr_mult = 1.0  # strong agreement
            elif agreement >= 50:
                aggr_mult = 0.7  # partial
            else:
                aggr_mult = 0.4  # weak

            tf_conf = conf * w * aggr_mult

            if signal == "BUY" and conf >= 0.5:
                buy_weight += tf_conf
                all_forecasts_buy.extend(forecast)
                tf_signals[tf] = "BUY"
            elif signal == "SELL" and conf >= 0.5:
                sell_weight += tf_conf
                all_forecasts_sell.extend(forecast)
                tf_signals[tf] = "SELL"
            else:
                tf_signals[tf] = "NEUTRAL"

            total_weight += w

        # Consensus direction
        if buy_weight > sell_weight and buy_weight > 0:
            consensus = "BUY"
            confidence = min(buy_weight / (buy_weight + sell_weight + 0.001), 0.98)
            # TP: use closest bullish TF forecast (M5/M15/M30), not H4/D1
            tp_price = self._closest_tp(direction="BUY", price=price, all_forecasts_buy=all_forecasts_buy)
        elif sell_weight > buy_weight and sell_weight > 0:
            consensus = "SELL"
            confidence = min(sell_weight / (buy_weight + sell_weight + 0.001), 0.98)
            tp_price = self._closest_tp(direction="SELL", price=price, all_forecasts_sell=all_forecasts_sell)
        else:
            consensus = "NONE"
            confidence = 0.0
            tp_price = price

        # Average forecast change across all TFs
        changes = [d.get("change_pct", 0) for d in self.data.values() if d.get("change_pct") is not None]
        avg_change = sum(changes) / len(changes) if changes else 0

        return {
            "signal": consensus,
            "confidence": round(confidence, 2),
            "tp_price": round(tp_price, 2),
            "forecast_change_pct": round(avg_change, 2),
            "details": {
                "ensemble": {
                    "buy_weight": round(buy_weight, 2),
                    "sell_weight": round(sell_weight, 2),
                    "total_weight": round(total_weight, 2),
                    "tf_signals": tf_signals,
                }
            },
        }

    def get_tf_signal(self, tf: str) -> Optional[dict]:
        """Get the ensemble signal for a specific timeframe."""
        return self.data.get(tf)

    def _closest_tp(self, direction: str, price: float,
                    all_forecasts_buy: list = None,
                    all_forecasts_sell: list = None) -> float:
        """Calculate TP from nearest TFs only (M3/M5/M15/M30), not H4/D1."""
        # Priority order: shorter TFs first
        short_tfs = ["M3", "M5", "M15", "M30"]
        forecasts = []

        for tf in short_tfs:
            d = self.data.get(tf)
            if not d:
                continue
            sig = d.get("signal", "NEUTRAL")
            avg_fc = d.get("avg_forecast", [])
            if direction == "BUY" and sig == "BUY" and avg_fc:
                last_fc = avg_fc[-1]
                if last_fc > price:  # only use if above current price
                    forecasts.append(last_fc)
            elif direction == "SELL" and sig == "SELL" and avg_fc:
                last_fc = avg_fc[-1]
                if last_fc < price:  # only use if below current price
                    forecasts.append(last_fc)

        if forecasts:
            # Use average of forecasts (they're all from short TFs)
            tp = sum(forecasts) / len(forecasts)
        else:
            # Fallback: moderate ATR-based TP
            tp = price * (1.005 if direction == "BUY" else 0.995)

        return round(tp, 2)

    def report(self) -> str:
        """Format a quick status line."""
        if not self.ready:
            return "❌ Ensemble not loaded"

        lines = ["📊 Ensemble Status:"]
        for tf in self.TF_ORDER:
            d = self.data.get(tf)
            if d:
                sig = d.get("signal", "?")
                conf = d.get("confidence", 0)
                chg = d.get("change_pct", 0)
                agree = d.get("agreement_pct", 0)
                arrow = "🟢" if sig == "BUY" else ("🔴" if sig == "SELL" else "⚪")
                lines.append(f"  {tf:4s} {arrow} {sig:7s} conf={conf:.2f} Δ={chg:+.2f}% agree={agree:.0f}%")

        ws = self.get_consensus(0)
        if ws["signal"] != "NONE":
            lines.append(f"  ───")
            bull = "🟢🟢 BULLISH" if ws["signal"] == "BUY" else "🔴🔴 BEARISH"
            lines.append(f"  🧠 Weighted: {bull} ({ws['confidence']*100:.0f}%)")
        return "\n".join(lines)
