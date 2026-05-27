"""
NORU v2 — Multi-Timeframe Analysis v2
RSI REMOVED. CCI + MACD + ADX + BB + NHITS.
M3 | M5 | M15 | M30 | H1 | H4 | D1
"""

import sys, os, time as time_module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime as dt
from nhits_forecast import NHITSEngine, _TIMEFRAME_PRESETS

SYMBOL = "XAUUSD"
TIMEFRAMES = ["M3", "M5", "M15", "M30", "H1", "H4", "D1"]

TF_MT5 = {
    "M3": mt5.TIMEFRAME_M3,  "M5": mt5.TIMEFRAME_M5,  "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}

# ── INDICATORS (NO RSI!) ──

def cci(high, low, close, period=20):
    """Commodity Channel Index — better for XAUUSD than RSI."""
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
    cci_val = (tp - sma) / (0.015 * mad.replace(0, 0.001))
    return cci_val

def macd(close, fast=12, slow=26, signal=9):
    """MACD — trend momentum without RSI whipsaws."""
    ema_f = close.ewm(span=fast).mean()
    ema_s = close.ewm(span=slow).mean()
    macd_line = ema_f - ema_s
    sig_line = macd_line.ewm(span=signal).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist

def adx_full(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([
        high - low, (high - close.shift()).abs(), (low - close.shift()).abs()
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
    adx_v = wilder(dx, period)
    return adx_v.iloc[-1], pdi.iloc[-1], mdi.iloc[-1]

def bb_pos(close, period=20, std=2):
    if len(close) < period:
        return 50, 0, 0, 0
    sma = close.rolling(period).mean()
    sd = close.rolling(period).std()
    upper = sma + std * sd
    lower = sma - std * sd
    last = close.iloc[-1]
    rng = upper.iloc[-1] - lower.iloc[-1]
    pos = ((last - lower.iloc[-1]) / rng * 100) if rng > 0 else 50
    return pos, upper.iloc[-1], sma.iloc[-1], lower.iloc[-1]

def ema_cross(df, fast=9, slow=21):
    ema_f = df['close'].ewm(span=fast).mean()
    ema_s = df['close'].ewm(span=slow).mean()
    return "BULL" if ema_f.iloc[-1] > ema_s.iloc[-1] else "BEAR"

def atr14_val(df):
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift()).abs()
    lc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(14).mean().iloc[-1]

# ── NHITS Training ──
class ConnectorWrapper:
    def __init__(self, tf_name):
        self.tf_name = tf_name
    def get_rates(self, *args, **kwargs):
        count = kwargs.get('count', 300)
        rates = mt5.copy_rates_from_pos(SYMBOL, TF_MT5[self.tf_name], 0, count)
        if rates is None: return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df
    def symbol_info_tick(self, symbol):
        return mt5.symbol_info_tick(symbol)
    def get_account_info(self):
        acc = mt5.account_info()
        return {"balance": acc.balance, "equity": acc.equity} if acc else {}

def train_nhits(tf_name):
    preset = _TIMEFRAME_PRESETS.get(tf_name, _TIMEFRAME_PRESETS["M5"])
    cfg = {
        "timeframe": tf_name,
        "lookback": preset["lookback"],
        "horizon": preset["horizon"],
        "pool_sizes": preset["pool_sizes"],
        "n_stacks": preset["n_stacks"],
        "mlp_units": preset["mlp_units"],
        "min_train_samples": preset["min_train_samples"],
        "retrain_interval_hours": preset["retrain_interval_hours"],
        "batch_size": 32,
        "learning_rate": 1e-3,
        "max_epochs": 50,
        "early_stop_patience": 5,
        "val_split": 0.1,
    }
    engine = NHITSEngine(cfg)
    connector = ConnectorWrapper(tf_name)
    t0 = time_module.time()
    ok = engine.train(connector, force=True)
    elapsed = time_module.time() - t0
    if ok and engine.ready:
        tick = mt5.symbol_info_tick(SYMBOL)
        price = tick.bid if tick else 0
        sig = engine.predict_signal(connector, price)
        return {
            "ready": True,
            "train_time": round(elapsed, 2),
            "signal": "NEUTRAL" if sig["signal"] == "NONE_FORECAST" else sig["signal"],
            "confidence": round(sig.get("confidence", 0), 2),
            "forecast_prices": [round(p, 2) for p in sig.get("forecast_prices", [])],
            "val_loss": round(engine._last_val.get("val_loss", 0), 5) if hasattr(engine, '_last_val') else 0,
            "val_mae": round(engine._last_val.get("val_mae", 0), 5) if hasattr(engine, '_last_val') else 0,
        }
    return {"ready": False, "train_time": round(elapsed, 2)}

# ── MAIN ──
print("=" * 110)
print("  NORU v2 — MULTI-TIMEFRAME ANALYSIS")
print("  Indicators: CCI + MACD + ADX + BB + NHITS (RSI REMOVED)")
print(f"  {dt.now().strftime('%Y-%m-%d %H:%M:%S WIB')}  |  {SYMBOL}")
print("=" * 110)

if not mt5.initialize():
    print("[FATAL] MT5 connection failed")
    sys.exit(1)

acc = mt5.account_info()
print(f"  Account: {acc.login} | Balance: ${acc.balance:.2f} | Equity: ${acc.equity:.2f}")
print()

# ── PHASE 1: TECHNICAL ANALYSIS (NO RSI!) ──
print("─" * 110)
print("  PHASE 1: TECHNICAL ANALYSIS — CCI + MACD + ADX + BB")
print("─" * 110)

results = {}
for tf_name in TIMEFRAMES:
    try:
        count = {"M3": 400, "M5": 300, "M15": 300, "M30": 250, "H1": 200, "H4": 150, "D1": 100}[tf_name]
        rates = mt5.copy_rates_from_pos(SYMBOL, TF_MT5[tf_name], 0, count)
        if rates is None or len(rates) < 50:
            print(f"  {tf_name:4s}: ❌ insufficient data")
            continue
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        close = df['close']
        high, low = df['high'], df['low']
        last_c = close.iloc[-1]

        # ── CCI (replaces RSI) ──
        cci_v = cci(high, low, close, 20)
        cci_last = cci_v.iloc[-1]
        if cci_last > 100: cci_state = "OVERBOUGHT 🔥"
        elif cci_last < -100: cci_state = "OVERSOLD ❄️"
        elif cci_last > 50: cci_state = "Bullish"
        elif cci_last < -50: cci_state = "Bearish"
        else: cci_state = "Neutral"

        # ── MACD ──
        macd_l, macd_s, macd_h = macd(close, 12, 26, 9)
        macd_dir = "BULL" if macd_h.iloc[-1] > 0 else "BEAR"
        macd_cross = "NONE"
        if len(macd_h) >= 2:
            if macd_h.iloc[-1] > 0 and macd_h.iloc[-2] <= 0:
                macd_cross = "BUY  ⬆"
            elif macd_h.iloc[-1] < 0 and macd_h.iloc[-2] >= 0:
                macd_cross = "SELL ⬇"
            elif macd_h.iloc[-1] > macd_h.iloc[-2]:
                macd_cross = "ACCEL"
            else:
                macd_cross = "DECEL"

        # ── ADX ──
        adx_v, pdi, mdi = adx_full(df)
        trend = "BULL" if pdi > mdi else "BEAR"
        trend_s = ("STRONG" if adx_v > 25 else "MODERATE" if adx_v > 20 else "WEAK")

        # ── BB ──
        bb_p, bb_u, bb_m, bb_l = bb_pos(close)
        if bb_p > 90: bb_desc = "TOP 🔥"
        elif bb_p < 10: bb_desc = "BOTTOM ❄️"
        elif bb_p > 70: bb_desc = "Upper"
        elif bb_p < 30: bb_desc = "Lower"
        else: bb_desc = "Middle"

        # ── EMA Cross ──
        ema = ema_cross(df)

        # ── Entry Signal (CCI-based, no RSI) ──
        entry = "NONE"
        entry_why = []
        if cci_last < -80 and trend == "BULL":
            entry = "BUY"
            entry_why.append(f"CCI OS + BULL trend")
        elif cci_last > 80 and trend == "BEAR":
            entry = "SELL"
            entry_why.append(f"CCI OB + BEAR trend")
        elif macd_cross in ("BUY  ⬆", "SELL ⬇"):
            entry = macd_cross[:4] if macd_cross == "BUY  ⬆" else "SELL"
            entry_why.append(f"MACD cross {macd_cross}")
        elif adx_v > 25 and pdi > mdi + 8:
            entry = "BUY"
            entry_why.append(f"ADX+P DI strong BULL")
        elif adx_v > 25 and mdi > pdi + 8:
            entry = "SELL"
            entry_why.append(f"ADX+DI strong BEAR")

        results[tf_name] = {
            "price": last_c,
            "cci": round(cci_last, 1), "cci_state": cci_state,
            "macd": round(macd_h.iloc[-1], 2), "macd_dir": macd_dir, "macd_cross": macd_cross,
            "adx": round(adx_v, 1), "+di": round(pdi, 1), "-di": round(mdi, 1),
            "trend": f"{trend}({trend_s})",
            "ema": ema, "bb%": round(bb_p, 0), "bb_pos": bb_desc,
            "entry": entry, "entry_why": " | ".join(entry_why),
            "n_candles": len(df), "atr": round(atr14_val(df), 2),
        }

        print(f"  {tf_name:4s} | ${last_c:.2f} | CCI:{cci_last:6.1f} {cci_state:12s} | "
              f"MACD:{macd_dir:4s} {macd_cross:6s} | ADX:{adx_v:5.1f} | "
              f"{trend:4s} | BB:{bb_p:3.0f}% | →{entry:6s}")
    except Exception as e:
        print(f"  {tf_name}: ERROR — {e}")
        import traceback; traceback.print_exc()

print()

# ── PHASE 2: NHITS FORECAST (ALL 7 TFs) ──
print("─" * 110)
print("  PHASE 2: NHITS FORECAST — ALL 7 TIMEFRAMES (GPU)")
print("─" * 110)

nhits_r = {}
for tf_name in TIMEFRAMES:
    print(f"  ⚡ {tf_name}...", end=" ", flush=True)
    try:
        nh = train_nhits(tf_name)
        nhits_r[tf_name] = nh
        if nh["ready"]:
            fp = nh["forecast_prices"]
            chg = round((fp[-1] - fp[0]) / fp[0] * 100, 2) if len(fp) > 1 else 0
            print(f"✅ {nh['train_time']}s | {nh['signal']:7s} conf={nh['confidence']:.2f} | "
                  f"Δ={chg:+.2f}% | val_loss={nh['val_loss']:.5f} | →${fp[-1]:.2f}")
            if len(fp) >= 3:
                print(f"     Forecast: {fp}")
        else:
            print(f"❌ failed ({nh['train_time']}s)")
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback; traceback.print_exc()
    # Clear GPU cache between TFs
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print()

# ── PHASE 3: COMPARISON TABLE ──
print("─" * 110)
print("  PHASE 3: SIDE-BY-SIDE — ALL INDICATORS + NHITS")
print("─" * 110)

h = f"{'TF':4s} | {'Price':8s} | {'CCI':7s} | {'MACD':10s} | {'ADX':5s} | {'+DI':4s}|{'-DI':4s}| {'Trend':10s} | {'BB%':4s} | {'Entry':7s} | NHITS          | Δ%      | Conf"
print(h)
print("-" * 110)
for tf_name in TIMEFRAMES:
    ta = results.get(tf_name, {})
    nh = nhits_r.get(tf_name, {})
    if ta:
        p = f"${ta['price']:.2f}"
        cci = f"{ta['cci']}"
        macd = f"{ta['macd_dir']} {ta['macd_cross']}"
        adx = f"{ta['adx']}"
        pdi = f"{ta['+di']}"
        mdi = f"{ta['-di']}"
        tr = ta['trend']
        bb = f"{ta['bb%']:.0f}%"
        entry = ta['entry']
    else:
        p=cci=macd=adx=pdi=mdi=tr=bb=entry="?"
    if nh.get("ready"):
        ns = nh["signal"]
        nc = f"{nh['confidence']:.2f}"
        fp = nh["forecast_prices"]
        nd = f"{round((fp[-1]-fp[0])/fp[0]*100,2):+.2f}%" if len(fp)>1 else "0.00%"
    else:
        ns, nc, nd = "N/A", "N/A", "N/A"
    print(f"{tf_name:4s} | {p:8s} | {cci:7s} | {macd:10s} | {adx:5s} | {pdi:4s}|{mdi:4s}| {tr:10s} | {bb:4s} | {entry:7s} | {ns:15s} | {nd:6s} | {nc:4s}")

print()
print("─" * 110)
print("  LEGEND")
print("─" * 110)
print("  CCI: Commodity Channel Index — >+100 OB, <-100 OS, better than RSI for Gold")
print("  MACD: Momentum direction + cross signal")
print("  Trend: Direction(ADX strength)")
print("  Entry: CCI-based + MACD cross + ADX filter")

# ── PHASE 4: WEIGHTED CONSENSUS ──
print()
print("─" * 110)
print("  PHASE 4: WEIGHTED CONSENSUS")
print("─" * 110)

weights = {"M3": 0.6, "M5": 0.8, "M15": 1.0, "M30": 1.2, "H1": 1.5, "H4": 2.0, "D1": 3.0}
w_buy = w_sell = 0.0
print(f"  {'TF':6s} | {'TA Entry':10s} | {'NHITS Sig':12s} | {'NHITS Δ%':8s} | {'Weight':8s}")
print(f"  {'-'*6} | {'-'*10} | {'-'*12} | {'-'*8} | {'-'*8}")
for tf_name in TIMEFRAMES:
    ta = results.get(tf_name, {})
    nh = nhits_r.get(tf_name, {})
    ta_entry = ta.get('entry', '?') if ta else '?'
    nh_sig = nh.get('signal', 'N/A') if nh else 'N/A'
    fp = nh.get("forecast_prices", [])
    nh_chg = f"{round((fp[-1]-fp[0])/fp[0]*100,2):+.2f}%" if len(fp) > 1 else 'N/A'
    w = weights.get(tf_name, 1.0)

    # Weighted vote
    if ta_entry in ("BUY",):
        w_buy += w * 1.0
    elif ta_entry in ("SELL",):
        w_sell += w * 1.0

    if nh_sig == "BUY":
        w_buy += w * 1.5
    elif nh_sig == "SELL":
        w_sell += w * 1.5

    print(f"  {tf_name:6s} | {ta_entry:10s} | {nh_sig:12s} | {nh_chg:8s} | {w:>5.1f}x")

total = w_buy + w_sell if w_buy + w_sell > 0 else 1
buy_pct = w_buy / total * 100
sell_pct = w_sell / total * 100

print()
print(f"  📊 WEIGHTED VOTE:   BUY = {buy_pct:.1f}% | SELL = {sell_pct:.1f}%")
if buy_pct > sell_pct + 20:
    print(f"  🧠 FINAL: 🟢🟢 BULLISH ({buy_pct:.0f}%)")
elif buy_pct > sell_pct + 5:
    print(f"  🧠 FINAL: 🟢 BULLISH-LEAN ({buy_pct:.0f}%)")
elif sell_pct > buy_pct + 20:
    print(f"  🧠 FINAL: 🔴🔴 BEARISH ({sell_pct:.0f}%)")
elif sell_pct > buy_pct + 5:
    print(f"  🧠 FINAL: 🔴 BEARISH-LEAN ({sell_pct:.0f}%)")
else:
    print(f"  🧠 FINAL: ⚪ NEUTRAL")

print()
print("─" * 110)
print("  BIAS BREAKDOWN")
print("─" * 110)
for tf_name in TIMEFRAMES:
    ta = results.get(tf_name, {})
    nh = nhits_r.get(tf_name, {})
    ta_e = ta.get('entry', '—') if ta else '—'
    nh_s = nh.get('signal', '—') if nh else '—'
    fp = nh.get("forecast_prices", [])
    nh_c = round((fp[-1]-fp[0])/fp[0]*100, 2) if len(fp) > 1 else 0
    cci_v = ta.get('cci', 0) if ta else 0
    macd_d = ta.get('macd_dir', '?') if ta else '?'
    
    # Build bias string
    signals = []
    if ta_e == "BUY": signals.append("TA:BULL")
    elif ta_e == "SELL": signals.append("TA:BEAR")
    if nh_s == "BUY": signals.append(f"NHITS:BULL({nh_c:+.1f}%)")
    elif nh_s == "SELL": signals.append(f"NHITS:BEAR({nh_c:+.1f}%)")
    bias = "⚪ MIXED" if (ta_e in ("BUY","SELL") and nh_s in ("BUY","SELL") and ta_e[:2] != nh_s[:2]) else "|".join(signals) if signals else "⚪ NEUTRAL"
    
    print(f"  {tf_name:4s} | CCI:{cci_v:+.0f} | MACD:{macd_d} | TA:{ta_e:6s} | NHITS:{nh_s:6s}({nh_c:+.2f}%) | {bias}")

print("=" * 110)
print(f"  {dt.now().strftime('%Y-%m-%d %H:%M:%S WIB')}")
print("=" * 110)

mt5.shutdown()
