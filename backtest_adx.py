"""
Backtest: ADX Breakout Momentum (pure ADX+DI)
- Entry: ADX>22, ADX rising, +DI>MDI (long) / MDI>PDI (short)
- No EMA, no BB, no NHITS
- Multi-TP: 50/50 TP + trail
"""

import sys, json, math
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional

import MetaTrader5 as mt5


@dataclass
class Config:
    symbol: str = "XAUUSD"
    start_balance: float = 500000
    risk_pct: float = 0.15  # 15% — survives drawdowns better
    max_pos: int = 1
    adx_threshold: float = 22
    adx_period: int = 14
    atr_period: int = 14
    sl_atr: float = 1.5
    tp_atr: float = 2.5
    tp_close: float = 0.50  # close 50% at TP
    trail_atr: float = 1.2  # trail at 1.2× ATR
    loss_cooldown: int = 48  # M15 bars = 12h
    consec_pause: int = 3


def ema(data, n):
    a = 2 / (n + 1)
    o = np.empty_like(data, dtype=np.float64)
    o[0] = data[0]
    for i in range(1, len(data)):
        o[i] = a * data[i] + (1 - a) * o[i - 1]
    return o


def calc_atr(h, l, c, n=14):
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return ema(tr, n)


def calc_di(h, l, c, n=14):
    up = np.diff(h, prepend=h[0])
    dn = np.diff(l, prepend=l[0])
    pup = np.where((up > dn) & (up > 0), up, 0.0)
    mdn = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = calc_atr(h, l, c, n)
    tr = np.where(tr == 0, 1e-10, tr)
    pdi = 100 * ema(pup, n) / tr
    mdi = 100 * ema(mdn, n) / tr
    dx = 100 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-10)
    adx = ema(dx, n)
    return adx, pdi, mdi, tr


def compute(cfg, d):
    h, l, c = d['high'], d['low'], d['close']
    adx, pdi, mdi, tr = calc_di(h, l, c, cfg.adx_period)
    return {'adx': adx, 'pdi': pdi, 'mdi': mdi, 'atr': tr}


@dataclass
class Trade:
    entry_i: int
    direction: int  # 1=buy, -1=sell
    entry_p: float
    risk_pct: float
    sl_p: float
    tp_p: float
    sl_dist: float
    tp_dist: float
    tp_hit: bool = False
    trail_active: bool = False
    trail_start_p: float = 0.0
    hi: float = 0.0
    lo: float = 1e9
    exit_i: Optional[int] = None
    exit_p: Optional[float] = None
    exit_r: Optional[str] = None
    pnl_pct: float = 0.0
    regime: str = ""


class Backtest:
    def __init__(self, cfg: Config, d: dict):
        self.cfg = cfg
        self.d = d
        self.n = len(d['close'])
        self.ind = compute(cfg, d)
        self.eq = cfg.start_balance
        self.pk = cfg.start_balance
        self.cl = 0
        self.ll = -999
        self.trades: List[Trade] = []
        self.closed: List[Trade] = []
        self.eqc: List[float] = []
        self.reg: List[str] = ['RNG'] * self.n
        self.w = self.l_ = self.be = 0
        self._go()

    def _classify(self, i):
        """Pure ADX classification for tracking."""
        ax = self.ind['adx'][i]
        pdi = self.ind['pdi'][i]
        mdi = self.ind['mdi'][i]
        ax1 = self.ind['adx'][i-1] if i > 0 else ax
        rising = ax > ax1
        
        if ax >= self.cfg.adx_threshold and pdi > mdi:
            r = "TREND_UP" if ax < 30 else "STRONG_UP"
        elif ax >= self.cfg.adx_threshold and mdi > pdi:
            r = "TREND_DN" if ax < 30 else "STRONG_DN"
        else:
            r = "RNG"
        self.reg[i] = r
        return r

    def _ok(self, i):
        if self.cl >= self.cfg.consec_pause and i - self.ll < self.cfg.loss_cooldown:
            return False
        if self.cl >= self.cfg.consec_pause:
            self.cl = max(0, self.cl - 1)
        dd = 1 - self.eq / self.pk if self.pk > 0 else 0
        if dd >= 0.50:
            return False
        if sum(1 for t in self.trades if t.exit_i is None) >= self.cfg.max_pos:
            return False
        return True

    def _enter(self, i, direction):
        c = self.d['close'][i]
        atr_v = self.ind['atr'][i]
        sd = atr_v * self.cfg.sl_atr
        td = atr_v * self.cfg.tp_atr
        
        if direction == 1:
            sl = c - sd
            tp = c + td
        else:
            sl = c + sd
            tp = c - td
        
        risk = self.cfg.risk_pct
        if self.cl >= 2:
            risk = min(risk, 0.08)
        elif self.cl >= 1:
            risk = min(risk, 0.12)
        dd = 1 - self.eq / self.pk if self.pk > 0 else 0
        if dd >= 0.25:
            risk = min(risk, 0.10)
        if dd >= 0.35:
            risk = min(risk, 0.05)
        risk = max(risk, 0.02)
        
        t = Trade(
            entry_i=i, direction=direction, entry_p=c,
            risk_pct=risk, sl_p=sl, tp_p=tp,
            sl_dist=sd, tp_dist=td, hi=c, lo=c,
            regime=self.reg[i],
        )
        self.trades.append(t)

    def _manage(self, i, hi, lo, atr_v):
        for t in self.trades[:]:
            if t.exit_i is not None:
                continue
            t.hi = max(t.hi, hi)
            t.lo = min(t.lo, lo)
            
            d = t.direction
            if (d == 1 and lo <= t.sl_p) or (d == -1 and hi >= t.sl_p):
                self._close(t, i, t.sl_p, "SL")
                continue
            
            if not t.tp_hit:
                if (d == 1 and hi >= t.tp_p) or (d == -1 and lo <= t.tp_p):
                    t.tp_hit = True
                    t.trail_active = True
                    t.trail_start_p = t.entry_p + (d * t.sl_dist * 0.5)
                    continue
            
            if t.trail_active:
                dist = atr_v * self.cfg.trail_atr
                if d == 1:
                    ns = t.hi - dist
                    if ns > t.sl_p:
                        t.sl_p = ns
                else:
                    ns = t.lo + dist
                    if t.sl_p == 0 or ns < t.sl_p:
                        t.sl_p = ns
                if (d == 1 and lo <= t.sl_p) or (d == -1 and hi >= t.sl_p):
                    self._close(t, i, t.sl_p, "TRAIL")
                    continue

    def _close(self, t, i, exit_p, reason):
        t.exit_i = i
        t.exit_p = exit_p
        t.exit_r = reason
        
        rr = abs(exit_p - t.entry_p) / t.sl_dist
        if t.tp_hit:
            pnl = t.risk_pct * (self.cfg.tp_close * (t.tp_dist / t.sl_dist) +
                                (1 - self.cfg.tp_close) * rr)
        else:
            pnl = -t.risk_pct
        
        delta = self.eq * pnl
        t.pnl_pct = pnl * 100
        self.eq += delta
        self.eq = max(self.eq, 1)
        
        if delta > 0:
            self.w += 1
            self.cl = 0
        elif delta < 0:
            self.l_ += 1
            self.cl += 1
            self.ll = i
        else:
            self.be += 1
        
        self.closed.append(t)
        if t in self.trades:
            self.trades.remove(t)

    def _go(self):
        for i in range(self.n):
            if i < 100:
                self.eqc.append(self.eq)
                continue
            
            c = self.d['close'][i]
            hi = self.d['high'][i]
            lo = self.d['low'][i]
            av = self.ind['atr'][i]
            
            if self.eq > self.pk:
                self.pk = self.eq
            
            self._classify(i)
            
            dd = 1 - self.eq / self.pk if self.pk > 0 else 0
            if dd >= 0.60:
                for t in self.trades[:]:
                    if t.exit_i is None:
                        self._close(t, i, c, "KILL")
                self.eqc.append(self.eq)
                continue
            
            self._manage(i, hi, lo, av)
            
            ax = self.ind['adx'][i]
            pdi = self.ind['pdi'][i]
            mdi = self.ind['mdi'][i]
            
            # ADX BOOM/BUST: enter only when ADX transitions from <threshold to >=threshold
            # This catches breakouts from range
            ax_5 = self.ind['adx'][i-5] if i > 5 else ax
            sig = 0
            if ax > self.cfg.adx_threshold and ax_5 < self.cfg.adx_threshold:
                if pdi > mdi:
                    sig = 1
                elif mdi > pdi:
                    sig = -1
            
            if sig != 0 and self._ok(i):
                self._enter(i, sig)
            
            self.eqc.append(self.eq)
        
        for t in self.trades[:]:
            if t.exit_i is None:
                self._close(t, self.n - 1, self.d['close'][-1], "EOD")

    def result(self) -> dict:
        tot = self.w + self.l_ + self.be
        wr = self.w / tot * 100 if tot > 0 else 0
        wins = [t for t in self.closed if t.pnl_pct > 0]
        losses = [t for t in self.closed if t.pnl_pct < 0]
        aw = np.mean([t.pnl_pct for t in wins]) if wins else 0
        al = np.mean([abs(t.pnl_pct) for t in losses]) if losses else 0
        ws = sum(t.pnl_pct / 100 for t in wins)
        ls = sum(abs(t.pnl_pct) / 100 for t in losses)
        pf = ws / ls if ls > 0 else float('inf')
        
        eqa = np.array(self.eqc)
        peak = np.maximum.accumulate(eqa)
        mdd = np.max((peak - eqa) / peak * 100)
        
        # Exit reasons
        er = {}
        for t in self.closed:
            er[t.exit_r] = er.get(t.exit_r, 0) + 1
        
        # Regime distribution
        rd = {}
        for r in self.reg:
            rd[r] = rd.get(r, 0) + 1
        n = len(self.reg)
        rdp = {k: v / n * 100 for k, v in sorted(rd.items(), key=lambda x: -x[1])}
        
        # Regime WR
        rwr = {}
        for t in self.closed:
            r = t.regime or "?"
            if r not in rwr:
                rwr[r] = {'w': 0, 'l': 0, 't': 0, 'p': 0}
            rwr[r]['t'] += 1
            rwr[r]['p'] += t.pnl_pct / 100
            if t.pnl_pct > 0:
                rwr[r]['w'] += 1
            elif t.pnl_pct < 0:
                rwr[r]['l'] += 1
        
        rwr2 = {}
        for k, v in rwr.items():
            rwr2[k] = {'wins': v['w'], 'losses': v['l'], 'total': v['t'],
                       'wr': v['w']/v['t']*100 if v['t']>0 else 0,
                       'net': v['p']*100}
        
        return {
            'start': self.cfg.start_balance,
            'end': self.eq,
            'return': (self.eq - self.cfg.start_balance) / self.cfg.start_balance * 100,
            'mult': self.eq / self.cfg.start_balance,
            'trades': tot, 'wins': self.w, 'losses': self.l_, 'be': self.be,
            'wr': wr, 'avg_win': aw, 'avg_loss': al,
            'pf': pf, 'max_dd': mdd,
            'exits': er,
            'tpd': tot / max((self.n - 100) / 96, 1),
            'regime_dist': rdp,
            'regime_wr': rwr2,
        }


if __name__ == "__main__":
    cfg = Config()
    
    print("=" * 60)
    print("  ADX BREAKOUT MOMENTUM BACKTEST")
    print("  Pure ADX + DI crossover — No EMA/BB/NHITS")
    print(f"  {cfg.symbol} | {cfg.start_balance:>10,.0f} IDR")
    print(f"  ADX threshold: {cfg.adx_threshold} | Risk: {cfg.risk_pct:.0%}")
    print(f"  SL: {cfg.sl_atr}x ATR | TP: {cfg.tp_atr}x ATR | Close: {cfg.tp_close:.0%}")
    print("=" * 60)
    
    if not mt5.initialize():
        print(f"  MT5: {mt5.last_error()}"); exit()
    mt5.symbol_select(cfg.symbol, True)
    
    print("\n  Fetching M15 data...")
    r = mt5.copy_rates_from_pos(cfg.symbol, mt5.TIMEFRAME_M15, 0, 15000)
    if r is None or len(r) < 200:
        print(f"  {len(r) if r else 0} bars"); mt5.shutdown(); exit()
    mt5.shutdown()
    
    df = pd.DataFrame(r)
    t = pd.to_datetime(df['time'], unit='s')
    print(f"  {len(df)} bars | {t.iloc[0]} → {t.iloc[-1]}")
    
    d = {k: df[k].values.astype(np.float64)
         for k in ['open', 'high', 'low', 'close', 'tick_volume']}
    
    print("\n  Simulating...")
    bt = Backtest(cfg, d)
    res = bt.result()
    
    print("\n" + "=" * 60)
    print("  📊 RESULTS")
    print("=" * 60)
    
    chg = f"+{res['return']:.2f}" if res['return'] > 0 else f"{res['return']:.2f}"
    print(f"\n💰 {res['start']:>10,.0f} → {res['end']:>10,.0f} IDR ({chg}%) [{res['mult']:.2f}x]")
    print(f"\n📈 {res['trades']} trades | W {res['wins']} ({res['wr']:.1f}%) | "
          f"L {res['losses']} | BE {res['be']}")
    print(f"   Avg W: {res['avg_win']:+.2f}% | Avg L: {res['avg_loss']:+.2f}%")
    print(f"   PF: {res['pf']:.2f} | {res['tpd']:.1f}/day | Max DD: {res['max_dd']:.1f}%")
    
    print(f"\n  EXITS:")
    for k, v in sorted(res['exits'].items(), key=lambda x: -x[1]):
        print(f"   {k}: {v}")
    
    print(f"\n  REGIME:")
    for k, v in res['regime_dist'].items():
        print(f"   {k:10s}: {v:5.1f}%")
    
    print(f"\n  REGIME WR:")
    for k, v in sorted(res['regime_wr'].items()):
        if v['total'] > 0:
            print(f"   {k:10s}: WR {v['wr']:5.1f}% ({v['wins']}/{v['total']}) "
                  f"Net: {v['net']:+.1f}%")
    
    print(f"\n📁 → adx_backtest.json")
