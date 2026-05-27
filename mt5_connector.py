"""
MT5 Connector — Robust connection to MetaTrader 5
Blackout Recovery: auto-retry with backoff, handles terminal restart
"""

import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
from config import MT5_CONFIG, ACCOUNT
import time
import traceback


class MT5Connector:
    def __init__(self):
        self.connected = False
        self.symbol = MT5_CONFIG["symbol"]
        self.path = MT5_CONFIG["path"]
        self._last_init_attempt = 0
        self._consec_fails = 0

    def connect(self, max_retries: int = 10) -> bool:
        """Initialize MT5 terminal connection with retry on failure"""
        if self.connected:
            # But still verify terminal is alive
            if mt5.terminal_info():
                return True
            self.connected = False
            mt5.shutdown()

        self._consec_fails = 0

        for attempt in range(1, max_retries + 1):
            if attempt > 1:
                delay = min(attempt * 3, 30)  # 3, 6, 9, ... up to 30s
                print(f"[MT5] Retry {attempt}/{max_retries} in {delay}s...")
                time.sleep(delay)

            # Fresh init — starts terminal and logs in to account
            init_result = mt5.initialize(
                path=self.path,
                login=ACCOUNT["login"],
                password=ACCOUNT["password"],
                server=ACCOUNT["server"],
                timeout=30000  # 30s timeout for connection
            )
            if not init_result:
                err = mt5.last_error()
                if attempt == 1:
                    print(f"[MT5] Init failed: {err}")
                mt5.shutdown()
                continue

            print(f"[MT5] Logged in to {ACCOUNT['login']} @ {ACCOUNT['server']}")

            # Select symbol
            selected = False
            for _ in range(3):  # retry symbol select (terminal might be syncing)
                if mt5.symbol_select(self.symbol, True):
                    selected = True
                    break
                time.sleep(1)

            if not selected:
                print(f"[MT5] Symbol select failed, retrying...")
                mt5.shutdown()
                continue

            # Success!
            self.connected = True
            self._consec_fails = 0
            account = mt5.account_info()
            if account:
                print(f"[MT5] Connected | Login: {account.login} | Server: {account.server} | Balance: ${account.balance:.2f}")
            return True

        self.connected = False
        self._consec_fails += 1
        return False

    def disconnect(self):
        """Shutdown MT5"""
        try:
            mt5.shutdown()
        except Exception:
            pass
        self.connected = False
        print("[MT5] Disconnected")

    def ensure_connection(self) -> bool:
        """
        Check and restore connection.
        Returns True if connected and ready.
        """
        # Check if terminal is alive
        terminal_ok = False
        try:
            terminal_ok = bool(mt5.terminal_info())
        except Exception:
            terminal_ok = False

        if not terminal_ok:
            self.connected = False
            # Clean shutdown to reset MT5 Python state
            try:
                mt5.shutdown()
            except Exception:
                pass
            time.sleep(1)

        if not self.connected:
            return self.connect(max_retries=5)  # Quick reconnect attempt

        # Even if connected, verify with a light check
        try:
            info = mt5.account_info()
            if info is None:
                self.connected = False
                return self.connect(max_retries=3)
            return True
        except Exception:
            self.connected = False
            return self.connect(max_retries=3)

    def get_account_info(self) -> dict:
        """Get account balance, equity, etc."""
        if not self.ensure_connection():
            return {}
        acc = mt5.account_info()
        if not acc:
            return {}
        return {
            "login": acc.login,
            "server": acc.server,
            "balance": acc.balance,
            "equity": acc.equity,
            "margin": acc.margin,
            "margin_free": acc.margin_free,
            "leverage": acc.leverage,
            "currency": acc.currency,
        }

    def get_symbol_info(self) -> dict:
        """Get current symbol info (bid, ask, spread)"""
        if not self.ensure_connection():
            return {}
        info = mt5.symbol_info(self.symbol)
        tick = mt5.symbol_info_tick(self.symbol)
        if not info or not tick:
            return {}
        return {
            "bid": tick.bid,
            "ask": tick.ask,
            "spread": info.spread,
            "point": info.point,
            "digits": info.digits,
            "trade_mode": info.trade_mode,
        }

    def get_rates(self, timeframe: str, count: int = 100) -> pd.DataFrame:
        """
        Get OHLCV data for a timeframe.
        timeframe: 'M1','M5','M15','M30','H1','H4','D1','W1'
        """
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M2": mt5.TIMEFRAME_M2,
            "M3": mt5.TIMEFRAME_M3,
            "M4": mt5.TIMEFRAME_M4,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
            "W1": mt5.TIMEFRAME_W1,
        }
        if not self.ensure_connection():
            return pd.DataFrame()

        tf = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_H1)
        rates = mt5.copy_rates_from_pos(self.symbol, tf, 0, count)

        if rates is None or len(rates) == 0:
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df

    def get_current_candle(self, timeframe: str = "H1") -> dict:
        """Get the current forming candle"""
        df = self.get_rates(timeframe, count=2)
        if df.empty:
            return {}
        candle = df.iloc[-1]
        return {
            "time": candle["time"],
            "open": candle["open"],
            "high": candle["high"],
            "low": candle["low"],
            "close": candle["close"],
            "volume": candle["tick_volume"],
        }

    def get_positions(self) -> list:
        """Get open positions"""
        if not self.ensure_connection():
            return []
        positions = mt5.positions_get(symbol=self.symbol)
        if not positions:
            return []
        result = []
        for pos in positions:
            result.append({
                "ticket": pos.ticket,
                "type": "BUY" if pos.type == 0 else "SELL",
                "volume": pos.volume,
                "price_open": pos.price_open,
                "sl": pos.sl,
                "tp": pos.tp,
                "profit": pos.profit,
                "swap": pos.swap,
                "time": pd.to_datetime(pos.time, unit="s"),
            })
        return result

    def get_today_pnl(self) -> float:
        """Get today's closed PnL"""
        if not self.ensure_connection():
            return 0.0
        now = datetime.now()
        start_today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        deals = mt5.history_deals_get(start_today, now)
        if not deals:
            return 0.0
        total = sum(d.profit for d in deals if d.profit is not None)
        return total

    def get_peak_equity(self) -> float:
        """Get peak equity from history (last 7 days) for drawdown calc"""
        if not self.ensure_connection():
            return 0.0
        now = datetime.now()
        week_ago = now - timedelta(days=7)
        # Approximate from account history
        acc = mt5.account_info()
        if acc:
            return acc.balance + abs(self.get_today_pnl())  # rough approximation
        return 0.0
