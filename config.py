"""
Auto-Trade Noru — Configuration [AGGRESSIVE MODE]
XAUUSD | HFMarketsGlobal-Demo
Target: Rp 300rb → $1,000 (Rp 16.5jt) in 7 days
"""

# MT5 Connection
MT5_CONFIG = {
    "path": "C:/Program Files/MetaTrader 5/terminal64.exe",
    "symbol": "XAUUSD",
    "timeout_ms": 5000,
}

# Account
ACCOUNT = {
    "login": 235001316,
    "password": "Noru1369!",
    "server": "HFMarketsGlobal-Demo4",
}

# Risk Management [IDR 300k → 20jt MODE]
RISK = {
    "risk_per_trade_pct": 50.0,           # Risk 50% equity per trade
    "max_daily_risk_pct": 999.0,           # No daily limit
    "max_drawdown_pct": 99.9,              # Only stop if 99.9% wiped
    "max_daily_drawdown_pct": 99.9,        # 
    "max_positions": 2,                    # Max BUY + SELL
    "max_open_positions": 2,               #
    "min_rr_ratio": 1.5,                   #
    "sl_atr_multiplier": 0.5,              # TIGHT SL = ATR * 0.5
    "tp_atr_multiplier": 4.0,              # BIG TP = ATR * 4.0
    "trailing_activation_pct": 0.5,        #
    "trailing_distance_atr": 0.3,          #
    "trailing_atr_multiplier": 2.0,        #
    "lot_min": 0.01,
    "lot_max": 0.01,            # hard cap — IDR 300k balance
}

# Strategy Parameters — XAUUSD [AGGRESSIVE]
STRATEGY = {
    "timeframes": {
        "entry": "M15",          # Entry decision on M15 (more signals)
        "trend": "H1",           # Trend filter
        "confirm": "M5",         # Entry confirmation on M5
    },
    "rsi": {
        "oversold": 25,          # Wider RSI bands for more signals
        "overbought": 75,
        "period": 14,
    },
    "ema": {
        "fast": 20,
        "medium": 50,
        "slow": 200,
    },
    "smart_money": {
        "body_ratio": 0.5,       # Lower threshold = more OBs detected
        "lookback": 20,          # Shorter lookback = more responsive
        "confluence_window": 0.6, # Wider window = more retracements caught
        "min_ob_size": 0.015,    # Smaller OB size = more signals
    },
    "trading_hours": {
        "start_hour": 6,         # 06:00 WIB (earlier for Asian session)
        "end_hour": 23,          # 23:00 WIB
    },
}

# Scalp Counter — 1 position max, hanya pas overextended
SCALP = {
    "enabled": True,
    "lot": 0.01,                        # Fixed tiny lot
    "sl_atr_multiplier": 0.6,           # SL = ATR * 0.6 (~$8) — wider for XAUUSD wicks
    "tp_atr_multiplier": 1.2,           # TP = ATR * 1.2 (~$17) atau S/R terdekat
    "adx_period": 14,                   # ADX period
    "adx_min": 20,                      # Min ADX for impulse zone
    "adx_max": 35,                      # Max ADX (ADX > 35 = too strong trend)
    "consecutive_loss_limit": 1,        # Max consecutive scalp entries same direction before cooldown
    "loss_cooldown_minutes": 120,       # Cooldown after hitting consecutive limit (minutes)
}

# Monitoring
MONITOR = {
    "check_interval_seconds": 1,       # 1-second monitoring
    "status_file": "trade_status.json",
    "log_file": "trade_log.txt",
}
