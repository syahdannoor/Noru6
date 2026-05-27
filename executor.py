"""
Executor — MT5 Order Execution
Handles: market orders, SL/TP modification, position close
"""

import MetaTrader5 as mt5
import time
from datetime import datetime
from config import MT5_CONFIG, RISK


class Executor:
    def __init__(self, connector):
        self.connector = connector
        self.symbol = MT5_CONFIG["symbol"]

    def market_order(self, direction: str, lot: float, sl: float = 0, tp: float = 0,
                     comment: str = "Noru Auto") -> dict:
        """
        Execute a market order (BUY or SELL)
        Returns {success: bool, ticket: int, message: str}
        """
        if not self.connector.ensure_connection():
            return {"success": False, "ticket": 0, "message": "MT5 not connected"}

        # Determine order type
        order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL

        # Get current price
        tick = mt5.symbol_info_tick(self.symbol)
        if not tick:
            return {"success": False, "ticket": 0, "message": "Cannot get price"}

        price = tick.ask if direction == "BUY" else tick.bid

        # Build request dynamically — exclude SL/TP if 0 to avoid "Invalid argument" error
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": lot,
            "type": order_type,
            "price": price,
            "deviation": 50,
            "magic": 123456,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
        }

        # Only add SL/TP if non-zero (MT5 rejects 0 values on some brokers)
        if sl > 0:
            request["sl"] = sl
        if tp > 0:
            request["tp"] = tp

        # Try multiple filling modes
        filling_modes_to_try = [
            ("IOC", mt5.ORDER_FILLING_IOC),
            ("FOK", mt5.ORDER_FILLING_FOK),
        ]

        last_error = None
        for mode_name, mode in filling_modes_to_try:
            request["type_filling"] = mode
            result = mt5.order_send(request)

            if result is None:
                last_error = f"{mode_name}: {mt5.last_error()}"
                continue

            if result.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[EXECUTOR] ✅ {direction} {lot} lots @ {price:.2f} | SL:{sl:.2f} TP:{tp:.2f} | Ticket: {result.order} | Filling: {mode_name}")
                return {
                    "success": True,
                    "ticket": result.order,
                    "message": f"{direction} {lot} lots at {price:.2f}",
                    "price": price,
                    "volume": lot,
                    "sl": sl,
                    "tp": tp,
                }

            last_error = f"{mode_name}: retcode={result.retcode} ({result.comment})"

        # All modes failed
        return {
            "success": False,
            "ticket": 0,
            "message": f"Order failed: {last_error}",
        }

    def modify_position(self, ticket: int, sl: float = 0, tp: float = 0) -> bool:
        """
        Modify SL/TP for an existing position
        Always passes current position values if not specified (MT5 clears unset fields)
        """
        if not self.connector.ensure_connection():
            return False

        positions = mt5.positions_get(ticket=ticket)
        if not positions or len(positions) == 0:
            print(f"[EXECUTOR] Position {ticket} not found")
            return False

        pos = positions[0]
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": self.symbol,
            "position": ticket,
        }

        # Always set both SL and TP (MT5 clears fields not sent!)
        # Use current position values if not explicitly provided
        sl = sl if sl > 0 else (pos.sl or 0)
        tp = tp if tp > 0 else (pos.tp or 0)

        # Skip if nothing changed
        if sl == (pos.sl or 0) and tp == (pos.tp or 0):
            return True

        request["sl"] = sl
        request["tp"] = tp

        result = mt5.order_send(request)
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"[EXECUTOR] ✅ Modified {ticket}: SL={sl:.2f} TP={tp:.2f}")
            return True
        else:
            err = mt5.last_error() if result is None else f"retcode={result.retcode}"
            print(f"[EXECUTOR] ❌ Modify failed {ticket}: {err}")
            return False

    def close_position(self, ticket: int) -> bool:
        """
        Close an open position
        """
        if not self.connector.ensure_connection():
            return False

        positions = mt5.positions_get(ticket=ticket)
        if not positions or len(positions) == 0:
            print(f"[EXECUTOR] Position {ticket} not found")
            return False

        pos = positions[0]
        order_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(self.symbol).bid if pos.type == 0 else mt5.symbol_info_tick(self.symbol).ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": pos.volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "deviation": 50,
            "magic": 123456,
            "comment": "Noru Close",
            "type_time": mt5.ORDER_TIME_GTC,
        }

        # Try both filling modes for close too
        for mode in [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK]:
            request["type_filling"] = mode
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                print(f"[EXECUTOR] ✅ Closed {ticket} @ {price:.2f} | Profit: {pos.profit:.2f}")
                return True

        err = mt5.last_error() if result is None else f"retcode={result.retcode}"
        print(f"[EXECUTOR] ❌ Close failed {ticket}: {err}")
        return False

    def close_all_positions(self) -> int:
        """Close all open positions. Returns count of closed positions."""
        positions = self.connector.get_positions()
        closed = 0
        for pos in positions:
            if self.close_position(pos["ticket"]):
                closed += 1
            time.sleep(0.1)
        return closed
