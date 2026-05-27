"""
Risk Manager — Position sizing, SL/TP, drawdown limits, trailing
Uses MT5 margin calculator for accurate lot sizing
"""

import math
import json
import os
import MetaTrader5 as mt5
from config import RISK, STRATEGY, MONITOR
from datetime import datetime


class RiskManager:
    def __init__(self):
        self.daily_loss = 0
        self.trade_log = []
        self.daily_trades = 0

    def calculate_position_size(self, account_info: dict, atr: float, entry_price: float,
                                  stop_loss: float, direction: str = "BUY") -> float:
        """
        Calculate lot size using MT5's margin calculator.
        Handles IDR and USD account currencies properly.
        """
        equity = account_info.get("equity", 10000)

        # Calculate based on risk percentage
        risk_pct = RISK["risk_per_trade_pct"]
        risk_amount_ccy = equity * (risk_pct / 100.0)  # in account currency (IDR)

        # SL distance in price
        sl_distance = abs(entry_price - stop_loss)
        if sl_distance <= 0:
            return RISK["lot_min"]

        # For XAUUSD: $1 price move on 1 lot = $100
        # Find lot that matches risk amount
        # risk_amount_ccy / sl_distance / 100 = optimal lot (in USD)
        # But we need to convert to account currency
        # Use MT5 to get tick value for proper conversion
        symbol_info = mt5.symbol_info("XAUUSD")
        if symbol_info:
            tick_value = symbol_info.trade_tick_value  # value per tick (minimum price change) for 1 lot
            tick_size = symbol_info.trade_tick_size  # minimum price change (usually 0.01)
            # Risk = lot * (sl_distance / tick_size) * tick_value
            # lot = risk_amount_ccy / ((sl_distance / tick_size) * tick_value)
            if tick_size > 0 and tick_value > 0:
                lot_risk = risk_amount_ccy / ((sl_distance / tick_size) * tick_value)
                lot_risk = max(lot_risk, RISK["lot_min"])
            else:
                lot_risk = RISK["lot_min"]
        else:
            lot_risk = RISK["lot_min"]

        # Use MT5 to find maximum lot by margin
        order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
        max_lot = 0.01
        # Binary search for max lot
        margin_free = account_info.get("margin_free", 0)
        if margin_free > 0:
            lo, hi = 0.01, RISK["lot_max"]
            for _ in range(8):  # binary search iterations
                mid = round((lo + hi) / 2, 2)
                margin = mt5.order_calc_margin(order_type, "XAUUSD", mid, entry_price)
                if margin is None or margin <= 0:
                    margin = 0
                    lo = mid
                    max_lot = mid
                elif margin <= margin_free * 0.95:  # 95% of free margin
                    lo = mid
                    max_lot = mid
                else:
                    hi = mid
        else:
            max_lot = RISK["lot_min"]

        # Take the more conservative of the two
        lot = min(lot_risk, max_lot)

        # Clamp to min/max
        lot = max(lot, RISK["lot_min"])
        lot = min(lot, RISK["lot_max"])

        # Round to 2 decimals
        return round(lot, 2)

    def calculate_sl_tp(self, entry_price: float, direction: str, atr: float) -> tuple:
        """
        Calculate stop-loss and take-profit levels.
        Returns (sl_price, tp_price)
        """
        sl_mult = RISK["sl_atr_multiplier"]
        tp_mult = RISK["tp_atr_multiplier"]

        sl_distance = atr * sl_mult
        tp_distance = atr * tp_mult

        if direction == "BUY":
            sl = round(entry_price - sl_distance, 2)
            tp = round(entry_price + tp_distance, 2)
        else:  # SELL
            sl = round(entry_price + sl_distance, 2)
            tp = round(entry_price - tp_distance, 2)

        return sl, tp

    def check_drawdown(self, account_info: dict) -> bool:
        """
        Check if drawdown limits are breached.
        Uses EQUITY as base (not balance), so floating profit counts.
        Returns True if trading should continue, False if halt.
        """
        equity = account_info.get("equity", 0)
        balance = account_info.get("balance", 1)
        if equity <= 0:
            print(f"⛔ Equity is zero/negative (${equity:.2f}) — stopping")
            return False

        # Use peak equity (or peak balance if equity is higher) for drawdown calc
        peak = getattr(self, 'peak_equity', balance)
        if equity > peak:
            self.peak_equity = equity
            peak = equity

        dd_from_peak = (1 - equity / peak) * 100
        max_dd = RISK["max_daily_drawdown_pct"]

        if dd_from_peak >= max_dd:
            print(f"⛔ Drawdown from peak: {dd_from_peak:.1f}% (max: {max_dd}%)")
            return False
        return True

    def check_entry_filters(self, signal: dict, open_positions: int) -> tuple:
        """Check if entry meets risk criteria"""
        max_pos = RISK["max_positions"]
        if open_positions >= max_pos:
            return False, f"Max positions ({max_pos}) reached"

        # Check signal cooldown (reuse from strategy if needed)
        # Skip if cooldown not met for same direction

        return True, "OK"

    def check_daily_loss(self, today_pnl: float, equity: float) -> bool:
        """
        Check if daily loss limit is breached.
        Returns True if trading should continue.
        """
        max_daily_risk = RISK.get("max_daily_risk_pct", 99.0)
        daily_loss_pct = abs(today_pnl) / max(equity, 1) * 100 if today_pnl < 0 else 0
        if daily_loss_pct >= max_daily_risk:
            print(f"⛔ Daily loss limit: {daily_loss_pct:.1f}% (max: {max_daily_risk:.0f}%)")
            return False
        return True

    def get_trailing_stop(self, position: dict, current_price: float, atr: float = 10) -> float:
        """
        Trailing stop logic — called from auto_trade
        Returns new SL price, or 0 to keep current
        """
        # Store ATR in position for trail_stop usage
        position = position.copy()  # avoid modifying original if not desired
        position['atr_for_trail'] = atr
        return self.trail_stop(current_price, position)
    def trail_stop(self, current_price: float, position: dict) -> float:
        """
        ATR-based trailing stop.
        Returns new SL price > 0 when trailing should update, else 0.
        """
        sl = position.get("sl", 0) or 0
        pos_type = position.get("type", "BUY")
        direction = "BUY" if pos_type in (0, "BUY") else "SELL"
        # ATR for trailing: prefer stored value, else compute default
        atr = position.get("atr_for_trail", None)
        if atr is None:
            # fallback: compute a simple ATR approximation from recent data if possible
            # For safety, use a default value
            atr = 10.0
        trail_dist = RISK.get("trailing_distance_atr", 0.5)  # ATR multiplier for trailing distance (tight)
        if direction == "BUY":
            new_sl = current_price - atr * trail_dist
            if new_sl > sl:
                print(f"[TRAIL DEBUG] BUY: price={current_price:.2f}, atr={atr:.2f}, dist={trail_dist}, new_sl={new_sl:.2f}, old_sl={sl:.2f}")
                return round(new_sl, 2)
            else:
                print(f"[TRAIL DEBUG] BUY: new_sl ({new_sl:.2f}) <= old_sl ({sl:.2f}), no update")
        else:
            new_sl = current_price + atr * trail_dist
            if new_sl < sl:
                print(f"[TRAIL DEBUG] SELL: price={current_price:.2f}, atr={atr:.2f}, dist={trail_dist}, new_sl={new_sl:.2f}, old_sl={sl:.2f}")
                return round(new_sl, 2)
            else:
                print(f"[TRAIL DEBUG] SELL: new_sl ({new_sl:.2f}) >= old_sl ({sl:.2f}), no update")
        return 0  # No trailing needed
    def log_trade(self, trade_data: dict):
        """Log a completed trade to history"""
        self.trade_log.append(trade_data)
        log_path = os.path.join(os.path.dirname(__file__), "trade_history.json")
        try:
            with open(log_path, "w") as f:
                json.dump(self.trade_log, f, indent=2, default=str)
        except Exception:
            pass
