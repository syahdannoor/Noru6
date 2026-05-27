"""
NORU TIMEFRAME COMPARISON v1
M2 vs M3 vs M5 vs M15 vs M30 vs H1 vs H4 vs D1
Analisa Teknikal + NHITS Forecast
GPU CUDA accelerated
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time as time_module
from datetime import datetime as dt
from nhits_forecast import NHITSEngine

# ── CONFIG per timeframe ──
TIMEFRAMES = {
    "M2":  {"mt5_tf": mt5.TIMEFRAME_M2,  "lookback": 200, "horizon": 20, "samples": 250, "pool": [2,4,6]},
    "M3":  {"mt5_tf": mt5.TIMEFRAME_M3,  "lookback": 200, "horizon": 20, "samples": 350, "pool": [4,8,12]},
    "M5":  {"mt5_tf": mt5.TIMEFRAME_M5,  "lookback": 96,  "horizon": 12, "samples": 500, "pool": [2,4,8]},
    "M15": {"mt5_tf": mt5.TIMEFRAME_M15, "lookback": 60,  "horizon": 10, "samples": 300, "pool": [2,4]},
    "M30": {"mt5_tf": mt5.TIMEFRAME_M30, "lookback": 48,  "horizon": 8,  "samples": 200, "pool": [2,4]},
    "H1":  {"mt5_tf": mt5.TIMEFRAME_H1,  "lookback": 36,  "horizon": 6,  "samples": 150, "pool": [2]},
    "H4":  {"mt5_tf": mt5.TIMEFRAME_H4,  "lookback": 30,  "horizon": 5,  "samples": 100, "pool": [2]},
    "D1":  {"mt5_tf": mt5.TIMEFRAME_D1,  "lookback": 20,  "horizon": 3,  "samples": 60,  "pool": [2]},
}

SYMBOL = "XAUUSD"

# ── Helpers ──
def rsi(series, period=14):
    deltas = series.diff()
    gains = deltas.clip(lower=0)
    losses = -deltas.clip(upper=0)
    avg_g = gains.rolling(period, min_periods=period).mean()
    avg_l = losses.rolling(period, min_periods=period).mean()
    rs = avg_g / avg_l
    return 100 - (100 / (1 + rs))

def adx(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    up = high.diff()
    dn = low.diff()
    plus_dm = pd.Series(0.0, index=df.index)
    minus_dm = pd.Series(0.0, index=df.index)
    plus_dm[(up > dn) & (up > 0)] = up
    minus_dm[(dn > up) & (dn > 0)] = dn

    def wilder(s, p):
        r = s.copy()
        for i in range(1, len(r)):
            r.iloc[i] = r.iloc[i-1] - (r.iloc[i-1]/p) + s.iloc[i]
        return r

    tr14 = wilder(tr, period)
    pdi = 100 * wilder(plus_dm, period) / tr14.replace(0, 0.001)
    mdi = 100 * wilder(minus_dm, period) / tr14.replace(0, 0.001)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 0.001)
    adx_val = wilder(dx, period)
    return adx_val.iloc[-1], pdi.iloc[-1], mdi.iloc[-1]

def atr14(df):
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift()).abs()
    lc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(14).mean().iloc[-1]

def bb_position(close, period=20, std=2):
    if len(close) < period:
        return 0, 0, 0, 0
    sma = close.rolling(period).mean()
    std_val = close.rolling(period).std()
    upper = sma + std * std_val
    lower = sma - std * std_val
    last = close.iloc[-1]
    # position 0..100 where 50=middle
    rng = upper.iloc[-1] - lower.iloc[-1]
    pos = ((last - lower.iloc[-1]) / rng * 100) if rng > 0 else 50
    return pos, upper.iloc[-1], sma.iloc[-1], lower.iloc[-1]

def ema_cross(df, fast=9, slow=21):
    ema_f = df['close'].ewm(span=fast).mean()
    ema_s = df['close'].ewm(span=slow).mean()
    return "BULL" if ema_f.iloc[-1] > ema_s.iloc[-1] else "BEAR"

# ── NHITS training per TF ──
def train_nhits_tf(tf_name, tf_cfg, connector):
    """Train NHITS for a specific timeframe and return signal."""
    cfg = {
        "timeframe": tf_name,
        "lookback": tf_cfg["lookback"],
        "horizon": tf_cfg["horizon"],
        "n_stacks": 3 if tf_cfg["horizon"] > 10 else 2,
        "mlp_units": [256, 128] if tf_cfg["horizon"] > 10 else [128, 64],
        "n_blocks": [1, 1],
        "batch_size": 32,
        "learning_rate": 1e-3,
        "max_epochs": 50,
        "early_stop_patience": 5,
        "val_split": 0.1,
        "pool_sizes": tf_cfg["pool"],
    }
    engine = NHITSEngine(cfg)

    t0 = time_module.time()
    ok = engine.train(connector, force=True)
    elapsed = time_module.time() - t0

    if ok and engine.ready:
        # Get signal
        tick = connector.symbol_info_tick(SYMBOL)
        price = tick.bid if tick else df['close'].iloc[-1]
        signal = engine.predict_signal(connector, price)
        return {
            "ready": True,
            "train_time": round(elapsed, 2),
            "signal": signal["signal"] if signal["signal"] != "NONE_FORECAST" else "NEUTRAL",
            "confidence": round(signal.get("confidence", 0), 2),
            "forecast_prices": [round(p, 2) for p in signal.get("forecast_prices", [])],
            "val_loss": round(engine.last_val_loss, 4) if hasattr(engine, 'last_val_loss') else 0,
            "val_mae": round(engine.last_val_mae, 4) if hasattr(engine, 'last_val_mae') else 0,
            "change_pct": round(
                (signal["forecast_prices"][-1] - signal["forecast_prices"][0]) / signal["forecast_prices"][0] * 100, 2
            ) if signal.get("forecast_prices") and len(signal["forecast_prices"]) > 1 else 0,
        }
    else:
        return {"ready": False, "train_time": round(elapsed, 2), "error": "Training failed"}


# ── MAIN ──
print("=" * 90)
print("  NORU TIMEFRAME COMPARISON v1")
print(f"  {dt.now().strftime('%Y-%m-%d %H:%M:%S WIB')}")
print(f"  Symbol: {SYMBOL}")
print("=" * 90)

# Connect
if not mt5.initialize():
    print("[FATAL] Cannot connect to MT5")
    sys.exit(1)

acc = mt5.account_info()
print(f"Account: {acc.login} | Balance: ${acc.balance:.2f}")
print()

# ── PHASE 1: TECHNICAL ANALYSIS ──
print("─" * 90)
print("  PHASE 1: TECHNICAL ANALYSIS")
print("─" * 90)

results = {}
for tf_name, tf_cfg in TIMEFRAMES.items():
    try:
        rates = mt5.copy_rates_from_pos(SYMBOL, tf_cfg["mt5_tf"], 0, max(tf_cfg["samples"], 100))
        if rates is None or len(rates) < 30:
            print(f"  {tf_name}: ❌ insufficient data ({len(rates) if rates else 0} candles)")
            continue

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        close = df['close']

        # Indicators
        rsi_val = rsi(close).iloc[-1]
        adx_val, pdi, mdi = adx(df)
        atr_val = atr14(df)
        ema_dir = ema_cross(df)
        bb_pos, bb_upper, bb_mid, bb_lower = bb_position(close)

        # Trend based on ADX + EMA
        if adx_val >= 25:
            trend_strength = "STRONG"
        elif adx_val >= 20:
            trend_strength = "MODERATE"
        else:
            trend_strength = "WEAK"

        if ema_dir == "BULL" and rsi_val > 50:
            trend_dir = "BULLISH"
        elif ema_dir == "BEAR" and rsi_val < 50:
            trend_dir = "BEARISH"
        elif ema_dir == "BULL":
            trend_dir = "BULLISH-"
        elif ema_dir == "BEAR":
            trend_dir = "BEARISH-"
        else:
            trend_dir = "NEUTRAL"

        # Overbought / Oversold
        ob_os = "OB" if rsi_val > 70 else ("OS" if rsi_val < 30 else "NORMAL")

        # BB position description
        if bb_pos > 90:
            bb_desc = "TOP (overextended)"
        elif bb_pos < 10:
            bb_desc = "BOTTOM (overextended)"
        elif bb_pos > 70:
            bb_desc = "UPPER"
        elif bb_pos < 30:
            bb_desc = "LOWER"
        else:
            bb_desc = "MIDDLE"

        # Support/Resistance sniff (simple: nearest swing high/low)
        swing_high = df['high'].rolling(10).max().iloc[-1]
        swing_low = df['low'].rolling(10).min().iloc[-1]
        last_close = close.iloc[-1]
        dist_to_high = (swing_high - last_close) / last_close * 100
        dist_to_low = (last_close - swing_low) / last_close * 100

        entry_signal = "NONE"
        if trend_dir.startswith("BULL") and rsi_val < 40:
            entry_signal = "BUY"
        elif trend_dir.startswith("BEAR") and rsi_val > 60:
            entry_signal = "SELL"
        elif trend_dir.startswith("BULL"):
            entry_signal = "BUY-"
        elif trend_dir.startswith("BEAR"):
            entry_signal = "SELL-"

        results[tf_name] = {
            "price": last_close,
            "rsi": round(rsi_val, 1),
            "adx": round(adx_val, 1),
            "+di": round(pdi, 1),
            "-di": round(mdi, 1),
            "atr": round(atr_val, 2),
            "ema_dir": ema_dir,
            "trend": f"{trend_dir} ({trend_strength})",
            "ob_os": ob_os,
            "bb%": round(bb_pos, 0),
            "bb_pos": bb_desc,
            "swing_h": round(swing_high, 2),
            "swing_l": round(swing_low, 2),
            "dist_h%": round(dist_to_high, 2),
            "dist_l%": round(dist_to_low, 2),
            "entry": entry_signal,
            "candle_time": df.iloc[-1]['time'].strftime('%H:%M'),
            "n_candles": len(df),
        }

        print(f"  {tf_name:4s} | ${last_close:.2f} | RSI:{rsi_val:5.1f} | ADX:{adx_val:5.1f} | "
              f"{ema_dir:4s} | {ob_os:6s} | BB:{bb_pos:3.0f}% | {entry_signal:6s}")
    except Exception as e:
        print(f"  {tf_name}: ERROR — {e}")

print()

# ── PHASE 2: NHITS FORECAST ──
print("─" * 90)
print("  PHASE 2: NHITS FORECAST (GPU CUDA)")
print("─" * 90)

# Create a connector-like object for nhits
class ConnectorWrapper:
    """Minimal connector for NHITS to get rates"""
    def __init__(self, tf_name, tf_cfg):
        self.tf_name = tf_name
        self.tf_cfg = tf_cfg
        self.mt5_tf_int = tf_cfg["mt5_tf"]

    def get_rates(self, *args, **kwargs):
        count = self.tf_cfg["samples"] + 50
        rates = mt5.copy_rates_from_pos(SYMBOL, self.mt5_tf_int, 0, count)
        if rates is None:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df

    def symbol_info_tick(self, symbol):
        return mt5.symbol_info_tick(symbol)

    def get_account_info(self):
        acc = mt5.account_info()
        return {"balance": acc.balance, "equity": acc.equity} if acc else {}

nhits_results = {}

for tf_name, tf_cfg in TIMEFRAMES.items():
    print(f"\n  ⚡ {tf_name}...", end=" ")
    try:
        connector = ConnectorWrapper(tf_name, tf_cfg)
        nhits = train_nhits_tf(tf_name, tf_cfg, connector)
        nhits_results[tf_name] = nhits

        if nhits["ready"]:
            sig = nhits["signal"]
            conf = nhits["confidence"]
            fp = nhits["forecast_prices"]
            chg = nhits["change_pct"]
            train_t = nhits["train_time"]
            loss = nhits["val_loss"]
            print(f"✅ {train_t}s | {sig} conf={conf} | Δ={chg:+.2f}% | val_loss={loss} | price→${fp[-1]}")
            if len(fp) >= 3:
                print(f"     Forecast path: {fp}")
        else:
            print(f"❌ {nhits.get('error', 'failed')} ({nhits['train_time']}s)")
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

print()

# ── PHASE 3: COMPARISON TABLE ──
print("─" * 90)
print("  PHASE 3: SIDE-BY-SIDE COMPARISON")
print("─" * 90)

header = f"{'TF':4s} | {'Price':8s} | {'RSI':5s} | {'ADX':5s} | {'+DI':4s}|{'-DI':4s}| {'EMA':4s} | {'BB%':4s} | {'Entry':7s} | NHITS Signal     | Δ%      | Conf"
print(header)
print("-" * 90)

for tf_name in TIMEFRAMES:
    ta = results.get(tf_name)
    nh = nhits_results.get(tf_name, {})

    if ta:
        price = f"${ta['price']:.2f}"
        rsi = f"{ta['rsi']}"
        adx = f"{ta['adx']}"
        pdi = f"{ta['+di']}"
        mdi = f"{ta['-di']}"
        ema = ta['ema_dir']
        bb = f"{ta['bb%']:.0f}%"
        entry_sig = ta['entry']
    else:
        price = rsi = adx = pdi = mdi = ema = bb = entry_sig = "?"

    if nh and nh.get("ready"):
        nh_sig = nh["signal"]
        nh_conf = f"{nh['confidence']:.2f}"
        nh_chg = f"{nh['change_pct']:+.2f}%"
    else:
        nh_sig = "N/A"
        nh_conf = "N/A"
        nh_chg = "N/A"

    print(f"{tf_name:4s} | {price:8s} | {rsi:5s} | {adx:5s} | {pdi:4s}|{mdi:4s}| {ema:4s} | {bb:4s} | {entry_sig:7s} | {nh_sig:16s} | {nh_chg:6s} | {nh_conf:4s}")

print()
print("─" * 90)
print("  LEGEND")
print("─" * 90)
print("  Entry: BUY/SELL (w/ conf), BUY-/SELL- (w/o conf), NONE = no clear signal")
print("  NHITS Signal: direction + confidence level")
print("  Δ%: forecast change percentage (+ = bullish forecast, - = bearish)")
print("─" * 90)

# ── PHASE 4: CONSENSUS MATRIX ──
print()
print("─" * 90)
print("  PHASE 4: CONSENSUS MATRIX — ALL TIMEFRAMES VOTE")
print("─" * 90)

votes = {"BUY": 0, "SELL": 0, "NEUTRAL": 0, "NONE": 0}
weighted = {"BUY": 0.0, "SELL": 0.0}
total_weight = 0.0

for tf_name in TIMEFRAMES:
    ta = results.get(tf_name)
    nh = nhits_results.get(tf_name, {})

    # Vote weights: higher TF = higher weight
    weights = {"M2": 0.5, "M3": 0.6, "M5": 0.7, "M15": 0.8, "M30": 1.0, "H1": 1.5, "H4": 2.0, "D1": 3.0}
    w = weights.get(tf_name, 1.0)

    # Technical vote
    if ta:
        if "BUY" in ta['entry']:
            votes["BUY"] += 1
            weighted["BUY"] += w
        elif "SELL" in ta['entry']:
            votes["SELL"] += 1
            weighted["SELL"] += w
        else:
            votes["NONE"] += 1

    # NHITS vote
    if nh and nh.get("ready"):
        if nh["signal"] == "BUY":
            nh_w = w * 1.5  # NHITS weighted more
            votes["BUY"] += 1
            weighted["BUY"] += nh_w
        elif nh["signal"] == "SELL":
            nh_w = w * 1.5
            votes["SELL"] += 1
            weighted["SELL"] += nh_w
        else:
            votes["NEUTRAL"] += 1

total_weight = sum(weighted.values()) if sum(weighted.values()) > 0 else 1
buy_pct = weighted["BUY"] / total_weight * 100
sell_pct = weighted["SELL"] / total_weight * 100

print(f"  {'Timeframe':8s} | {'TA Entry':10s} | {'NHITS Sig':12s} | {'NHITS Δ%':8s} | {'Vote Weight':10s}")
print(f"  {'-'*8} | {'-'*10} | {'-'*12} | {'-'*8} | {'-'*10}")
for tf_name in TIMEFRAMES:
    ta = results.get(tf_name, {})
    nh = nhits_results.get(tf_name, {})
    ta_entry = ta.get('entry', '?') if ta else '?'
    nh_sig = nh.get('signal', 'N/A') if nh else 'N/A'
    nh_chg = f"{nh.get('change_pct', 0):+.2f}%" if nh and nh.get('ready') else 'N/A'
    weight = weights.get(tf_name, 1.0)
    print(f"  {tf_name:8s} | {ta_entry:10s} | {nh_sig:12s} | {nh_chg:8s} | {weight:>5.1f}x")

print()
print(f"  📊 RAW VOTES:    BUY={votes['BUY']} | SELL={votes['SELL']} | NEUTRAL={votes['NEUTRAL']} | NONE={votes['NONE']}")
print(f"  📊 WEIGHTED:     BUY={buy_pct:.1f}% | SELL={sell_pct:.1f}% (higher TF weighted more)")
if buy_pct > sell_pct:
    print(f"  🧠 FINAL BIAS:   {'🟢 BULLISH' if buy_pct > 60 else '🟡 SLIGHTLY BULLISH' if buy_pct > 55 else '⚪ NEUTRAL-BUY'}")
elif sell_pct > buy_pct:
    print(f"  🧠 FINAL BIAS:   {'🔴 BEARISH' if sell_pct > 60 else '🟡 SLIGHTLY BEARISH' if sell_pct > 55 else '⚪ NEUTRAL-SELL'}")
else:
    print(f"  🧠 FINAL BIAS:   ⚪ NEUTRAL")

print("=" * 90)
print(f"  📅 {dt.now().strftime('%Y-%m-%d %H:%M:%S WIB')}")
print("=" * 90)

mt5.shutdown()
