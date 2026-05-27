"""Quick ADX debug"""
import pandas as pd
import numpy as np
import MetaTrader5 as mt5

def ema(data, n):
    a = 2 / (n + 1)
    o = np.empty_like(data, dtype=np.float64)
    o[0] = data[0]
    for i in range(1, len(data)):
        o[i] = a * data[i] + (1 - a) * o[i - 1]
    return o

def atr(h, l, c, n=14):
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return ema(tr, n)

def adx_calc(h, l, c, n=14):
    up = np.diff(h, prepend=h[0])
    dn = np.diff(l, prepend=l[0])
    p = np.where((up > dn) & (up > 0), up, 0.0)
    m = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(h, l, c, n)
    a = np.where(a == 0, 1e-10, a)
    pdi = 100 * ema(p, n) / a
    mdi = 100 * ema(m, n) / a
    dx = 100 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-10)
    return ema(dx, n), pdi, mdi

if not mt5.initialize():
    print(f"MT5 fail: {mt5.last_error()}")
    exit()

mt5.symbol_select("XAUUSD", True)
r = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M15, 0, 15000)
df = pd.DataFrame(r)
h, l, c = df['high'].values.astype(float), df['low'].values.astype(float), df['close'].values.astype(float)

adx_v, pdi, mdi = adx_calc(h, l, c)
mt5.shutdown()

print(f"ADX stats after warmup (bar 100+):")
adx_valid = adx_v[100:]
print(f"  Mean: {np.mean(adx_valid):.1f}")
print(f"  Median: {np.median(adx_valid):.1f}")
print(f"  Min: {np.min(adx_valid):.1f}")
print(f"  Max: {np.max(adx_valid):.1f}")
print(f"  Pct > 22: {np.mean(adx_valid > 22) * 100:.1f}%")
print(f"  Pct > 20: {np.mean(adx_valid > 20) * 100:.1f}%")
print(f"  Pct > 15: {np.mean(adx_valid > 15) * 100:.1f}%")

print(f"\nPDI stats (100+):")
print(f"  Mean PDI: {np.mean(pdi[100:]):.1f}")
print(f"  Mean MDI: {np.mean(mdi[100:]):.1f}")
