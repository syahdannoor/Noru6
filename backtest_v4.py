"""
Gold Tsunami Backtest v4
- Practical entry: EMA touch + crossover + pullback signals
- Correct P&L: each partial close calculated at actual R:R
- Multi-TP: 40/30/20/10% with breakeven after TP1
"""

import sys, json, math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import MetaTrader5 as mt5


@dataclass
class Config:
    symbol: str = "XAUUSD"
    start_balance: float = 500000  # IDR
    risk_per_trade: float = 0.50
    max_positions: int = 2
    atr_period: int = 14
    sl_atr: float = 1.5
    tp1_atr: float = 2.5
    tp2_atr: float = 4.0
    tp3_atr: float = 7.0
    tp1_close: float = 0.40
    tp2_close: float = 0.30
    tp3_close: float = 0.20
    risk_after_1: float = 0.35
    risk_after_2: float = 0.20
    loss_cooldown: int = 60
    consec_pause: int = 3
    ema_f: int = 8
    ema_m: int = 21
    ema_s: int = 55
    adx_period: int = 14
    adx_trend: float = 22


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

def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0)
    lo = np.where(d < 0, -d, 0.0)
    return 100 - 100 / (1 + ema(g, n) / np.maximum(ema(lo, n), 1e-10))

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


def compute_indicators(cfg: Config, d: dict) -> dict:
    o, h, l, c, v = d['open'], d['high'], d['low'], d['close'], d['tick_volume']
    a = atr(h, l, c)
    r = rsi(c)
    ax, pdi, mdi = adx_calc(h, l, c)
    ef = ema(c, cfg.ema_f)
    em_ = ema(c, cfg.ema_m)
    es_ = ema(c, cfg.ema_s)
    return {'atr': a, 'rsi': r, 'adx': ax, 'pdi': pdi, 'mdi': mdi,
            'ef': ef, 'em': em_, 'es': es_, 'close': c, 'high': h, 'low': l,
            'vol': v}


@dataclass
class Trade:
    entry_i: int
    dir: int
    entry_p: float
    risk_pct: float  # % of equity at risk
    init_risk: float  # unchanged copy
    sl_p: float
    tp1_p: float
    tp2_p: float
    tp3_p: float
    sl_dist: float  # price distance to SL
    tp1_dist: float
    tp2_dist: float
    tp3_dist: float
    t1: bool = False
    t2: bool = False
    t3: bool = False
    trail: bool = False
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
        self.ind = compute_indicators(self.cfg, d)
        self.eq = self.cfg.start_balance
        self.pk = self.cfg.start_balance
        self.cl = 0
        self.ll = -999
        self.trades: List[Trade] = []
        self.closed: List[Trade] = []
        self.eqc: List[float] = []
        self.reg: List[str] = ['RNG'] * self.n
        self.w = self.l_ = self.be = 0
        # Debug ADX
        adx_vals = self.ind['adx'][100:]
        print(f"   ADX>22: {np.mean(adx_vals>22)*100:.1f}% | mean={np.mean(adx_vals):.1f}")
        self._go()
    
    def _regime(self, i):
        ax = self.ind['adx'][i]
        ef = self.ind['ef'][i]; em_ = self.ind['em'][i]; es_ = self.ind['es'][i]
        pdi = self.ind['pdi'][i]; mdi = self.ind['mdi'][i]
        bs = ef > em_ > es_
        br = ef < em_ < es_
        if ax >= 30:
            r = "STRONG_UP" if (pdi > mdi and bs) else "STRONG_DN" if (mdi > pdi and br) else \
                "TREND_UP" if pdi > mdi else "TREND_DN"
        elif ax >= self.cfg.adx_trend:
            r = "TREND_UP" if pdi > mdi else "TREND_DN"
        else:
            r = "RNG"
        self.reg[i] = r
        mult = {"STRONG_UP": 1.0, "STRONG_DN": 1.0, "TREND_UP": 0.85,
                "TREND_DN": 0.85, "RNG": 0.35}.get(r, 0.5)
        return r, mult
    
    def _risk_pct(self):
        r = self.cfg.risk_per_trade
        if self.cl >= 2: r = min(r, 0.20)
        elif self.cl >= 1: r = min(r, 0.35)
        dd = 1 - self.eq / self.pk if self.pk > 0 else 0
        if dd >= 0.25: r = min(r, 0.25)
        if dd >= 0.35: r = min(r, 0.15)
        return max(r, 0.05)
    
    def _ok(self, i):
        if self.cl >= self.cfg.consec_pause and i - self.ll < self.cfg.loss_cooldown:
            return False
        if self.cl >= self.cfg.consec_pause:
            self.cl = max(0, self.cl - 1)
        dd = 1 - self.eq / self.pk if self.pk > 0 else 0
        if dd >= 0.40: return False
        if dd >= 0.60: return False
        if sum(1 for t in self.trades if t.exit_i is None) >= self.cfg.max_positions:
            return False
        return True
    
    def _sig(self, i):
        """Score-based entry signal matching strategy.py approach."""
        ef = self.ind['ef'][i]; em_ = self.ind['em'][i]; es_ = self.ind['es'][i]
        rs = self.ind['rsi'][i]; ax = self.ind['adx'][i]
        c = self.d['close'][i]
        o = self.d['open'][i]
        hi = self.d['high'][i]
        lo = self.d['low'][i]
        
        pdi = self.ind['pdi'][i]; mdi = self.ind['mdi'][i]
        
        buy = 0.0
        sell = 0.0
        
        # Trend score (0-3)
        if ef > em_ > es_:
            buy += 2
            if pdi > mdi: buy += 1
        elif ef < em_ < es_:
            sell += 2
            if mdi > pdi: sell += 1
        elif ef > em_:
            buy += 1
        elif ef < em_:
            sell += 1
        
        # RSI (0-2)
        if rs < 30: buy += 2
        elif rs > 70: sell += 2
        elif rs < 40: buy += 1
        elif rs > 60: sell += 1
        
        # Price action: engulfing check (0-3)
        if i > 1:
            po = self.d['open'][i-1]; pc = self.d['close'][i-1]
            if c > o and pc < po and o <= pc and c >= po: buy += 3
            if c < o and pc > po and o >= pc and c <= po: sell += 3
        
        # Candle strength (0-2)
        body = abs(c - o)
        rng = hi - lo
        if rng > 0 and body / rng > 0.6:
            if c > o: buy += 2
            else: sell += 2
        
        # ADX boost for trend (0-2)
        if ax >= self.cfg.adx_trend + 3:
            if (ef > em_ > es_) and pdi > mdi: buy += 2
            elif (ef < em_ < es_) and mdi > pdi: sell += 2
        elif ax < self.cfg.adx_trend - 4:
            if rs < 30: buy += 1
            elif rs > 70: sell += 1
        
        if buy >= 4 and buy > sell:
            return 1
        if sell >= 4 and sell > buy:
            return -1
        return 0
    
    def _enter(self, i, dir_, risk_mult, atr_v, regime):
        c = self.d['close'][i]
        
        sd = atr_v * self.cfg.sl_atr
        tp1d = atr_v * self.cfg.tp1_atr
        tp2d = atr_v * self.cfg.tp2_atr
        tp3d = atr_v * self.cfg.tp3_atr
        
        if dir_ == 1:
            sl = c - sd; tp1 = c + tp1d; tp2 = c + tp2d; tp3 = c + tp3d
        else:
            sl = c + sd; tp1 = c - tp1d; tp2 = c - tp2d; tp3 = c - tp3d
        
        risk_pct = self._risk_pct() * risk_mult
        risk_pct = max(risk_pct, 0.01)
        
        t = Trade(
            entry_i=i, dir=dir_, entry_p=c, risk_pct=risk_pct, init_risk=risk_pct,
            sl_p=sl, tp1_p=tp1, tp2_p=tp2, tp3_p=tp3,
            sl_dist=sd, tp1_dist=tp1d, tp2_dist=tp2d, tp3_dist=tp3d,
            hi=c, lo=c, regime=regime,
        )
        self.trades.append(t)
    
    def _manage(self, i, hi, lo, c, atr_v):
        for t in self.trades[:]:
            if t.exit_i is not None:
                continue
            
            t.hi = max(t.hi, hi)
            t.lo = min(t.lo, lo)
            
            if (t.dir == 1 and lo <= t.sl_p) or (t.dir == -1 and hi >= t.sl_p):
                self._close_trade(t, i, t.sl_p, "SL")
                continue
            
            self._tp_check(t, i, hi, lo)
            
            if t.trail:
                dist = atr_v * 1.5
                if t.dir == 1:
                    ns = t.hi - dist
                    if ns > t.sl_p:
                        t.sl_p = ns
                        if lo <= t.sl_p:
                            self._close_trade(t, i, t.sl_p, "TRAIL")
                else:
                    ns = t.lo + dist
                    if t.sl_p == 0 or ns < t.sl_p:
                        t.sl_p = ns
                        if hi >= t.sl_p:
                            self._close_trade(t, i, t.sl_p, "TRAIL")
    
    def _tp_check(self, t, i, hi, lo):
        d = t.dir
        if not t.t1:
            if (d == 1 and hi >= t.tp1_p) or (d == -1 and lo <= t.tp1_p):
                t.t1 = True
                t.sl_p = t.entry_p + (0.1 * (t.tp1_dist / self.cfg.tp1_atr) * d)
                return
        
        if t.t1 and not t.t2:
            if (d == 1 and hi >= t.tp2_p) or (d == -1 and lo <= t.tp2_p):
                t.t2 = True
                t.trail = True
                return
        
        if t.t2 and not t.t3:
            if (d == 1 and hi >= t.tp3_p) or (d == -1 and lo <= t.tp3_p):
                t.t3 = True
                return
    
    def _close_trade(self, t, i, exit_p, reason):
        t.exit_i = i
        t.exit_p = exit_p
        t.exit_r = reason
        
        total_pnl = 0.0
        
        if t.t1:
            rr1 = t.tp1_dist / t.sl_dist
            pnl1 = t.init_risk * rr1 * self.cfg.tp1_close
            total_pnl += pnl1
            rem_risk = t.init_risk * (1 - self.cfg.tp1_close)
        else:
            rem_risk = t.init_risk
        
        if t.t2:
            rr2 = t.tp2_dist / t.sl_dist
            pnl2 = t.init_risk * rr2 * self.cfg.tp2_close
            total_pnl += pnl2
            rem_risk = t.init_risk * (1 - self.cfg.tp1_close - self.cfg.tp2_close)
        
        if t.t3:
            rr3 = t.tp3_dist / t.sl_dist
            pnl3 = t.init_risk * rr3 * self.cfg.tp3_close
            total_pnl += pnl3
            rem_risk = t.init_risk * (1 - self.cfg.tp1_close - self.cfg.tp2_close - self.cfg.tp3_close)
        
        if reason == "SL":
            if not t.t1 and not t.t2 and not t.t3:
                total_pnl = -t.init_risk
            else:
                total_pnl += rem_risk * -1  # remaining hits SL at 1:1
        elif reason == "TRAIL" or reason == "eod":
            move = abs(exit_p - t.entry_p)
            rr = move / t.sl_dist
            total_pnl += rem_risk * rr
        
        eq_delta = self.eq * total_pnl
        t.pnl_pct = total_pnl * 100
        self.eq += eq_delta
        self.eq = max(self.eq, 1)
        
        if eq_delta > 0:
            self.w += 1; self.cl = 0
        elif eq_delta < 0:
            self.l_ += 1; self.cl += 1; self.ll = i
        else:
            self.be += 1
        
        self.closed.append(t)
        if t in self.trades: self.trades.remove(t)
    
    def _go(self):
        for i in range(self.n):
            if i < 100:
                self.eqc.append(self.eq)
                continue
            
            c = self.d['close'][i]
            hi = self.d['high'][i]
            lo = self.d['low'][i]
            av = self.ind['atr'][i]
            
            if self.eq > self.pk: self.pk = self.eq
            
            _ = self._regime(i)  # track regime every bar (BEFORE kill check)
            
            dd = 1 - self.eq / self.pk if self.pk > 0 else 0
            if dd >= 0.60:
                for t in self.trades[:]:
                    if t.exit_i is None: self._close_trade(t, i, c, "kill")
                self.eqc.append(self.eq); continue
            
            sig = self._sig(i)
            self._manage(i, hi, lo, c, av)
            
            if sig != 0:
                reg, mult = self._regime(i)
                if self._ok(i):
                    self._enter(i, sig, mult, av, reg)
            
            self.eqc.append(self.eq)
        
        lc = self.d['close'][-1]
        for t in self.trades[:]:
            if t.exit_i is None:
                self._close_trade(t, self.n - 1, lc, "eod")
        # Debug regime count
        reg_counts = {'RNG': 0, 'TREND_UP': 0, 'TREND_DN': 0, 'STRONG_UP': 0, 'STRONG_DN': 0}
        for r in self.reg:
            if r in reg_counts: reg_counts[r] += 1
            else: reg_counts[r] = 1
        adx_high = np.sum(self.ind['adx'][100:] > self.cfg.adx_trend)
        print(f"   REGIMES: {reg_counts}")
        print(f"   ADX>{self.cfg.adx_trend}: {adx_high}/{len(self.ind['adx'][100:])} "
              f"({adx_high/len(self.ind['adx'][100:])*100:.1f}%)")
        print(f"   ADX stats mid (bars 5000-5050): "
              f"mean={np.mean(self.ind['adx'][5000:5050]):.1f} "
              f">22={np.mean(self.ind['adx'][5000:5050]>22)*100:.0f}%")
    
    def result(self) -> dict:
        tot = self.w + self.l_ + self.be
        wr = self.w / tot * 100 if tot > 0 else 0
        wl = [t.pnl_pct for t in self.closed if t.pnl_pct > 0]
        ll = [abs(t.pnl_pct) for t in self.closed if t.pnl_pct < 0]
        aw = np.mean(wl) if wl else 0
        al = np.mean(ll) if ll else 0
        
        ws = sum(t.pnl_pct / 100 for t in self.closed if t.pnl_pct > 0)
        ls = sum(abs(t.pnl_pct / 100) for t in self.closed if t.pnl_pct < 0)
        pf = ws / ls if ls > 0 else float('inf')
        
        eqa = np.array(self.eqc)
        peak = np.maximum.accumulate(eqa)
        dd = (peak - eqa) / peak * 100
        mdd = np.max(dd)
        
        rs = {}
        for t in self.closed:
            r = t.regime or "?"
            if r not in rs: rs[r] = {'w': 0, 'l': 0, 't': 0, 'p': 0}
            rs[r]['t'] += 1; rs[r]['p'] += t.pnl_pct / 100
            if t.pnl_pct > 0: rs[r]['w'] += 1
            elif t.pnl_pct < 0: rs[r]['l'] += 1
        
        er = {}
        for t in self.closed:
            r = t.exit_r or "?"
            er[r] = er.get(r, 0) + 1
        
        rd = {}
        for r in self.reg: rd[r] = rd.get(r, 0) + 1
        tb = len(self.reg)
        rdp = {k: v / tb * 100 for k, v in sorted(rd.items(), key=lambda x: -x[1])}
        
        tph = {'TP1': 0, 'TP2': 0, 'TP3': 0}
        for t in self.closed:
            if t.t1: tph['TP1'] += 1
            if t.t2: tph['TP2'] += 1
            if t.t3: tph['TP3'] += 1
        
        rwr = {}
        for k, v in rs.items():
            rwr[k] = {'wins': v['w'], 'losses': v['l'], 'total': v['t'],
                      'wr': v['w'] / v['t'] * 100 if v['t'] > 0 else 0,
                      'net_pnl': v['p'] * 100}
        
        return {
            'start': self.cfg.start_balance,
            'end': self.eq,
            'return_pct': (self.eq - self.cfg.start_balance) / self.cfg.start_balance * 100,
            'mult': self.eq / self.cfg.start_balance,
            'trades': tot, 'wins': self.w, 'losses': self.l_, 'be': self.be,
            'wr': wr, 'avg_win_pct': aw, 'avg_loss_pct': al,
            'pf': pf, 'max_dd': mdd,
            'exit': er, 'tp_hits': tph,
            'tpd': tot / max(self.n / 96, 1),
            'regime_dist': rdp,
            'regime_wr': rwr,
        }


# ─── RUN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = Config()
    
    print("=" * 60)
    print("  GOLD TSUNAMI BACKTEST v4")
    print(f"  XAUUSD | {cfg.start_balance:>10,.0f} IDR")
    print(f"  Risk: {cfg.risk_per_trade:.0%} | SL: {cfg.sl_atr}x | "
          f"TP: {cfg.tp1_atr}/{cfg.tp2_atr}/{cfg.tp3_atr}x ATR")
    print(f"  Partial: {cfg.tp1_close:.0%}/{cfg.tp2_close:.0%}/{cfg.tp3_close:.0%}")
    print("=" * 60)
    
    if not mt5.initialize():
        print(f"❌ MT5: {mt5.last_error()}"); exit()
    mt5.symbol_select(cfg.symbol, True)
    
    print("\n📥 Fetching M15 data...")
    r = mt5.copy_rates_from_pos(cfg.symbol, mt5.TIMEFRAME_M15, 0, 15000)
    if r is None or len(r) < 200:
        print(f"❌ {len(r) if r else 0} bars"); mt5.shutdown(); exit()
    
    df = pd.DataFrame(r)
    t = pd.to_datetime(df['time'], unit='s')
    print(f"   {len(df)} bars | {t.iloc[0]} → {t.iloc[-1]}")
    mt5.shutdown()
    
    d = {k: df[k].values.astype(np.float64)
         for k in ['open', 'high', 'low', 'close', 'tick_volume']}
    
    print("\n⚙️  Simulating...")
    bt = Backtest(cfg, d)
    res = bt.result()
    
    print("\n" + "=" * 60)
    print("  📊 RESULTS")
    print("=" * 60)
    
    print(f"\n💰 EQUITY:  {res['start']:>12,.0f} → {res['end']:>12,.0f} IDR"
          f" ({res['return_pct']:+.2f}%) [{res['mult']:.2f}x]")
    print(f"\n📈 TRADES:  {res['trades']} | "
          f"W {res['wins']} ({res['wr']:.1f}%) | "
          f"L {res['losses']} | BE {res['be']}")
    print(f"   Avg W: +{res['avg_win_pct']:.2f}% | Avg L: -{res['avg_loss_pct']:.2f}%")
    print(f"   PF: {res['pf']:.2f} | Freq: {res['tpd']:.1f}/day | Max DD: {res['max_dd']:.2f}%")
    
    print(f"\n🏁 EXITS:")
    for k, v in sorted(res['exit'].items(), key=lambda x: -x[1]):
        print(f"   {k}: {v}")
    
    print(f"\n🏆 TP HITS:")
    for k, v in res['tp_hits'].items():
        print(f"   {k}: {v}")
    
    print(f"\n🌡️ REGIME:")
    for k, v in res['regime_dist'].items():
        print(f"   {k:10s}: {v:5.1f}%")
    
    print(f"\n🏆 REGIME WR:")
    for k, v in sorted(res['regime_wr'].items()):
        if v['total'] > 0:
            print(f"   {k:10s}: WR {v['wr']:5.1f}% ({v['wins']}/{v['total']}) "
                  f"Net: {v['net_pnl']:+.1f}%")
    
    cl = {}
    for k, v in res.items():
        if isinstance(v, dict): cl[k] = {str(kk): float(vv) if isinstance(vv, (np.floating, np.integer)) else vv for kk, vv in v.items()}
        elif isinstance(v, (np.floating, np.integer)): cl[k] = float(v)
        else: cl[k] = v
    with open("backtest_v4.json", 'w') as f: json.dump(cl, f, indent=2)
    print(f"\n📁 → backtest_v4.json")
    
    if res['return_pct'] >= 10000:
        print("\n✅🎯 10,000% ACHIEVED!")
    elif res['return_pct'] > 0:
        print(f"\n📊 {res['return_pct']/10000*100:.2f}% of target")
