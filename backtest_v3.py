"""
Gold Tsunami Backtest v3 — Correct P&L Modeling
Uses R:R ratio for position sizing: each trade risks exactly N% of equity.
No inflated multipliers, no abstract volumes.
"""

import sys, json, math
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import MetaTrader5 as mt5


# ─── Configuration ───────────────────────────────────────────
@dataclass
class Config:
    symbol: str = "XAUUSD"
    start_balance: float = 500000  # IDR
    risk_per_trade: float = 0.50  # 50% — aggressive compound
    max_positions: int = 2
    
    # ATR Based SL/TP (Multi-TP structure)
    atr_period: int = 14
    sl_atr_mult: float = 1.5
    tp1_atr: float = 2.5
    tp2_atr: float = 4.0
    tp3_atr: float = 7.0
    tp1_close: float = 0.40
    tp2_close: float = 0.30
    tp3_close: float = 0.20
    
    # Adaptive risk
    risk_after_1_loss: float = 0.35
    risk_after_2_loss: float = 0.20
    consec_loss_pause: int = 3
    loss_cooldown_bars: int = 60
    
    # EMA parameters
    ema_fast: int = 8
    ema_med: int = 21
    ema_slow: int = 55
    adx_period: int = 14
    adx_trend: float = 22
    adx_ranging: float = 18
    
    min_ema_dist_pct: float = 0.001
    atr_min_pct: float = 0.002


# ─── Indicator Engine ────────────────────────────────────────
def ema(data: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    out = np.empty_like(data, dtype=np.float64)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = alpha * data[i] + (1 - alpha) * out[i - 1]
    return out

def atr(high, low, close, period=14):
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    return ema(tr, period)

def rsi(close, period=14):
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_g = ema(gains, period)
    avg_l = ema(losses, period)
    avg_l = np.where(avg_l == 0, 1e-10, avg_l)
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))

def adx_ind(high, low, close, period=14):
    up = np.diff(high, prepend=high[0])
    dn = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(high, low, close, period)
    a = np.where(a == 0, 1e-10, a)
    plus_di = 100 * ema(plus_dm, period) / a
    minus_di = 100 * ema(minus_dm, period) / a
    di_sum = plus_di + minus_di
    di_sum = np.where(di_sum == 0, 1e-10, di_sum)
    dx = 100 * np.abs(plus_di - minus_di) / di_sum
    adx_v = ema(dx, period)
    return adx_v, plus_di, minus_di


def compute_indicators(ohlcv: dict) -> dict:
    o, h, l, c, v = ohlcv['open'], ohlcv['high'], ohlcv['low'], ohlcv['close'], ohlcv['volume']
    atr_v = atr(h, l, c)
    rsi_v = rsi(c)
    adx_v, pdi, mdi = adx_ind(h, l, c)
    ef = ema(c, 8)
    em_ = ema(c, 21)
    es = ema(c, 55)
    return {
        'atr': atr_v, 'rsi': rsi_v, 'adx': adx_v,
        'plus_di': pdi, 'minus_di': mdi,
        'ema_fast': ef, 'ema_medium': em_, 'ema_slow': es,
    }


# ─── Trade Simulation ────────────────────────────────────────
@dataclass
class Trade:
    bar_entry: int
    direction: int  # 1 buy, -1 sell
    entry_price: float
    risk_pct: float  # % of equity risked on this trade
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    trail_active: bool = False
    trail_extreme: float = 0.0
    exit_bar: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_pct: float = 0.0  # % of equity gained/lost
    regime_at_entry: str = ""

    def sl_distance(self) -> float:
        return abs(self.entry_price - self.sl_price)
    
    def tp1_distance(self) -> float:
        return abs(self.tp1_price - self.entry_price)
    
    def tp2_distance(self) -> float:
        return abs(self.tp2_price - self.entry_price)
    
    def tp3_distance(self) -> float:
        return abs(self.tp3_price - self.entry_price)


# ─── Backtest Engine ─────────────────────────────────────────
class BacktestEngine:
    def __init__(self, cfg: Config, ohlcv: dict):
        self.cfg = cfg
        self.ohlcv = ohlcv
        self.n = len(ohlcv['close'])
        self.ind = compute_indicators(ohlcv)
        self.ind['close'] = ohlcv['close']
        self.ind['high'] = ohlcv['high']
        self.ind['low'] = ohlcv['low']
        
        self.trades: List[Trade] = []
        self.closed: List[Trade] = []
        self.equity: float = cfg.start_balance
        self.peak_equity: float = cfg.start_balance
        self.consec_losses: int = 0
        self.last_loss_bar: int = -999
        self.equity_curve: List[float] = []
        self.regime_history: List[str] = ['RANGING'] * self.n
        
        self.total_wins = 0
        self.total_losses = 0
        self.total_be = 0
        
        self._run()
    
    def _regime(self, i: int) -> Tuple[str, float]:
        adx_v = self.ind['adx'][i]
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        es = self.ind['ema_slow'][i]
        pdi = self.ind['plus_di'][i]
        mdi = self.ind['minus_di'][i]
        
        bull_stack = ef > em_ > es
        bear_stack = ef < em_ < es
        
        if adx_v >= 30:
            r = ("STRONG_TREND_UP" if (pdi > mdi and bull_stack)
                 else "STRONG_TREND_DOWN" if (mdi > pdi and bear_stack)
                 else "TREND_UP" if pdi > mdi else "TREND_DOWN")
        elif adx_v >= self.cfg.adx_trend:
            r = "TREND_UP" if pdi > mdi else "TREND_DOWN"
        else:
            r = "RANGING"
        
        self.regime_history[i] = r
        risk_mult = {"STRONG_TREND_UP": 1.0, "STRONG_TREND_DOWN": 1.0,
                     "TREND_UP": 0.85, "TREND_DOWN": 0.85,
                     "RANGING": 0.40}.get(r, 0.5)
        return r, risk_mult
    
    def _get_risk(self) -> float:
        risk = self.cfg.risk_per_trade
        if self.consec_losses >= 2:
            risk = min(risk, self.cfg.risk_after_2_loss)
        elif self.consec_losses >= 1:
            risk = min(risk, self.cfg.risk_after_1_loss)
        dd = 1 - (self.equity / self.peak_equity) if self.peak_equity > 0 else 0
        if dd >= 0.25: risk = min(risk, 0.25)
        if dd >= 0.35: risk = min(risk, 0.15)
        return max(risk, 0.05)
    
    def _can_trade(self, i: int) -> Tuple[bool, str]:
        if self.consec_losses >= self.cfg.consec_loss_pause:
            if i - self.last_loss_bar < self.cfg.loss_cooldown_bars:
                return False, "cooldown"
            self.consec_losses = max(0, self.consec_losses - 1)
        dd = 1 - (self.equity / self.peak_equity) if self.peak_equity > 0 else 0
        if dd >= 0.40: return False, "dd_pause"
        if dd >= 0.60: return False, "kill"
        if sum(1 for t in self.trades if t.exit_bar is None) >= self.cfg.max_positions:
            return False, "max_pos"
        return True, "ok"
    
    def _signals(self, i: int) -> Tuple[int, float]:
        """Generate entry signals using EMA + ADX + RSI."""
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        es = self.ind['ema_slow'][i]
        rsi_v = self.ind['rsi'][i]
        adx_v = self.ind['adx'][i]
        close = self.ohlcv['close'][i]
        
        ef_prev = self.ind['ema_fast'][i-1] if i > 0 else ef
        em_prev = self.ind['ema_medium'][i-1] if i > 0 else em_
        
        if adx_v >= self.cfg.adx_trend:
            # EMA cross
            if ef_prev <= em_prev and ef > em_:
                return 1, 0.75
            if ef_prev >= em_prev and ef < em_:
                return -1, 0.75
            
            # EMA alignment + price
            if ef > em_ > es and close > em_:
                return 1, 0.50
            if ef < em_ < es and close < em_:
                return -1, 0.50
        else:
            if rsi_v < 30 and close < em_:
                return 1, 0.50
            if rsi_v > 70 and close > em_:
                return -1, 0.50
        
        return 0, 0.0
    
    def _simulate(self, i: int):
        if i < 100:
            self.equity_curve.append(self.equity)
            return
        
        close = self.ohlcv['close'][i]
        high = self.ohlcv['high'][i]
        low = self.ohlcv['low'][i]
        atr_v = self.ind['atr'][i]
        
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        
        # Kill
        dd = 1 - (self.equity / self.peak_equity) if self.peak_equity > 0 else 0
        if dd >= 0.60:
            for t in self.trades[:]:
                if t.exit_bar is None:
                    self._close_trade(t, i, close, "kill")
            self.equity_curve.append(self.equity)
            return
        
        dir_, conf = self._signals(i)
        self._manage(i, high, low, close, atr_v)
        
        if dir_ != 0:
            regime, risk_mult = self._regime(i)
            ok, reason = self._can_trade(i)
            if ok:
                self._enter(i, dir_, conf, regime, risk_mult, atr_v)
        
        self.equity_curve.append(self.equity)
    
    def _enter(self, i: int, direction: int, conf: float,
               regime: str, risk_mult: float, atr_v: float):
        close = self.ohlcv['close'][i]
        if atr_v / close < self.cfg.atr_min_pct:
            return
        
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        if abs(ef - em_) / close < self.cfg.min_ema_dist_pct:
            conf *= 0.7
        
        sl_d = atr_v * self.cfg.sl_atr_mult
        tp1 = atr_v * self.cfg.tp1_atr
        tp2 = atr_v * self.cfg.tp2_atr
        tp3 = atr_v * self.cfg.tp3_atr
        
        if direction == 1:
            sl = close - sl_d
            tp1_p = close + tp1
            tp2_p = close + tp2
            tp3_p = close + tp3
        else:
            sl = close + sl_d
            tp1_p = close - tp1
            tp2_p = close - tp2
            tp3_p = close - tp3
        
        risk_pct = self._get_risk() * risk_mult * conf
        risk_pct = max(risk_pct, 0.01)
        
        trade = Trade(
            bar_entry=i, direction=direction, entry_price=close,
            risk_pct=risk_pct,
            sl_price=sl, tp1_price=tp1_p,
            tp2_price=tp2_p, tp3_price=tp3_p,
            trail_extreme=close, regime_at_entry=regime,
        )
        self.trades.append(trade)
    
    def _manage(self, i: int, high: float, low: float, close: float, atr_v: float):
        for t in self.trades[:]:
            if t.exit_bar is not None:
                continue
            
            if t.direction == 1:
                t.trail_extreme = max(t.trail_extreme, high)
            else:
                t.trail_extreme = min(t.trail_extreme, low) if t.trail_extreme != 0 else low
            
            sl_hit = (t.direction == 1 and low <= t.sl_price) or \
                     (t.direction == -1 and high >= t.sl_price)
            
            self._check_tp(t, i, high, low)
            
            if sl_hit:
                # P&L: risk_pct * 1.5 (SL multiplier) / sl_atr_mult but actually we risk exactly risk_pct
                # SL hit = loss of exactly risk_pct of equity at entry
                self._close_trade(t, i, t.sl_price, "SL")
                continue
            
            # Trailing for TP3 runner
            if t.trail_active:
                if t.direction == 1:
                    new_sl = t.trail_extreme - atr_v * 1.5
                    if new_sl > t.sl_price:
                        t.sl_price = new_sl
                        if low <= t.sl_price:
                            self._close_trade(t, i, t.sl_price, "trail")
                else:
                    new_sl = t.trail_extreme + atr_v * 1.5
                    if t.sl_price == 0 or new_sl < t.sl_price:
                        t.sl_price = new_sl
                        if high >= t.sl_price:
                            self._close_trade(t, i, t.sl_price, "trail")
    
    def _check_tp(self, t: Trade, i: int, high: float, low: float):
        d = t.direction
        if not t.tp1_hit:
            if (d == 1 and high >= t.tp1_price) or (d == -1 and low <= t.tp1_price):
                t.tp1_hit = True
                t.risk_pct *= (1 - self.cfg.tp1_close)
                return
        if t.tp1_hit and not t.tp2_hit:
            if (d == 1 and high >= t.tp2_price) or (d == -1 and low <= t.tp2_price):
                t.tp2_hit = True
                close_pct = self.cfg.tp2_close / (1.0 - self.cfg.tp1_close)
                t.risk_pct *= (1 - close_pct)
                t.trail_active = True
                return
        if t.tp2_hit and not t.tp3_hit:
            if (d == 1 and high >= t.tp3_price) or (d == -1 and low <= t.tp3_price):
                t.tp3_hit = True
                close_pct = self.cfg.tp3_close / (1.0 - self.cfg.tp1_close - self.cfg.tp2_close)
                t.risk_pct *= (1 - close_pct)
                return
    
    def _close_trade(self, t: Trade, i: int, exit_price: float, reason: str):
        """Calculate P&L based on actual R:R of the trade."""
        t.exit_bar = i
        t.exit_price = exit_price
        t.exit_reason = reason
        
        # SL distance in price
        sl_dist = t.sl_distance()
        if sl_dist == 0:
            sl_dist = 1  # safety
        
        # Determine what fraction of risk was realized
        
        # Case 1: SL hit → full risk loss
        if reason == "SL":
            pnl_pct = -t.risk_pct  # loss = risk_pct of equity
        
        # Case 2: TP hit / trail → calculate actual R:R of closed portion
        else:
            # Calculate price move in SL units
            move = abs(exit_price - t.entry_price)
            rr = move / sl_dist  # how many SL's we made
            
            pnl_pct = t.risk_pct * rr  # profit = risk_pct × R:R
            
            # Apply partial close boost
            if t.tp1_hit:
                # TP1 closed at 2.5/1.5 = 1.67x the SL distance
                tp1_rr = t.tp1_distance() / sl_dist
                pnl_pct = tp1_rr * t.risk_pct * self.cfg.tp1_close
                
                # Remaining after TP1 is risk-free
                remaining_risk = t.risk_pct  # this has been reduced by partial closes
                unpnl = rr * remaining_risk
                pnl_pct += unpnl
        
        # Apply P&L to equity
        eq_change = self.equity * pnl_pct
        t.pnl_pct = pnl_pct
        self.equity += eq_change
        self.equity = max(self.equity, 1)
        
        # Stats
        if eq_change > 0:
            self.total_wins += 1
            self.consec_losses = 0
        elif eq_change < 0:
            self.total_losses += 1
            self.consec_losses += 1
            self.last_loss_bar = i
        else:
            self.total_be += 1
        
        self.closed.append(t)
        if t in self.trades:
            self.trades.remove(t)
    
    def _run(self):
        for i in range(self.n):
            self._simulate(i)
        last = self.ohlcv['close'][-1]
        for t in self.trades[:]:
            if t.exit_bar is None:
                self._close_trade(t, self.n - 1, last, "eod")
    
    def results(self) -> dict:
        total = self.total_wins + self.total_losses + self.total_be
        wr = self.total_wins / total * 100 if total > 0 else 0
        
        wins = [t for t in self.closed if t.pnl_pct > 0]
        losses = [t for t in self.closed if t.pnl_pct < 0]
        avg_win = np.mean([t.pnl_pct * 100 for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t.pnl_pct * 100 for t in losses])) if losses else 0
        
        win_sum = sum(t.pnl_pct for t in wins)
        loss_sum = abs(sum(t.pnl_pct for t in losses))
        pf = win_sum / loss_sum if loss_sum > 0 else float('inf')
        
        eq_arr = np.array(self.equity_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (peak - eq_arr) / peak * 100
        max_dd = np.max(dd)
        
        # Regime analysis
        regime_stats = {}
        for t in self.closed:
            r = t.regime_at_entry
            if r not in regime_stats:
                regime_stats[r] = {'wins': 0, 'losses': 0, 'total': 0, 'pnl': 0}
            regime_stats[r]['total'] += 1
            regime_stats[r]['pnl'] += t.pnl_pct
            if t.pnl_pct > 0:
                regime_stats[r]['wins'] += 1
            elif t.pnl_pct < 0:
                regime_stats[r]['losses'] += 1
        
        exit_reasons = {}
        for t in self.closed:
            r = t.exit_reason or "?"
            exit_reasons[r] = exit_reasons.get(r, 0) + 1
        
        regime_dist = {}
        for r in self.regime_history:
            regime_dist[r] = regime_dist.get(r, 0) + 1
        tb = len(self.regime_history)
        rp = {k: v / tb * 100 for k, v in sorted(regime_dist.items(), key=lambda x: -x[1])}
        
        return {
            'start_balance': self.cfg.start_balance,
            'end_balance': self.equity,
            'total_return_pct': (self.equity - self.cfg.start_balance) / self.cfg.start_balance * 100,
            'multiplier': self.equity / self.cfg.start_balance,
            'total_trades': total,
            'wins': self.total_wins, 'losses': self.total_losses, 'be': self.total_be,
            'winrate': wr,
            'avg_win_pct': avg_win,
            'avg_loss_pct': avg_loss,
            'profit_factor': pf,
            'max_drawdown_pct': max_dd,
            'exit_reasons': exit_reasons,
            'trades_per_day': total / max(self.n / 96, 1),
            'regime_distribution': rp,
            'regime_performance': {k: {
                'wins': v['wins'], 'losses': v['losses'], 'total': v['total'],
                'wr': v['wins'] / v['total'] * 100 if v['total'] > 0 else 0,
                'net_pnl_pct': v['pnl'] * 100,
            } for k, v in sorted(regime_stats.items())},
        }


# ─── Main ────────────────────────────────────────────────────
def main():
    cfg = Config()
    
    print("=" * 60)
    print("  GOLD TSUNAMI BACKTEST v3")
    print(f"  Symbol: {cfg.symbol} | Start: {cfg.start_balance:>10,.0f} IDR")
    print(f"  Risk: {cfg.risk_per_trade:.0%} | SL: {cfg.sl_atr_mult}x ATR | "
          f"TP: {cfg.tp1_atr}x/{cfg.tp2_atr}x/{cfg.tp3_atr}x ATR")
    print(f"  Partial close: {cfg.tp1_close:.0%}/{cfg.tp2_close:.0%}/{cfg.tp3_close:.0%}")
    print("=" * 60)
    
    if not mt5.initialize():
        print(f"❌ MT5: {mt5.last_error()}")
        return
    mt5.symbol_select(cfg.symbol, True)
    
    print("\n📥 Fetching M15 data...")
    rates = mt5.copy_rates_from_pos(cfg.symbol, mt5.TIMEFRAME_M15, 0, 15000)
    if rates is None or len(rates) < 200:
        print(f"❌ {len(rates) if rates else 0} bars")
        mt5.shutdown(); return
    
    df = pd.DataFrame(rates)
    t = pd.to_datetime(df['time'], unit='s')
    print(f"   {len(df)} bars | {t.iloc[0]} → {t.iloc[-1]}")
    mt5.shutdown()
    
    ohlcv = {
        'open': df['open'].values.astype(np.float64),
        'high': df['high'].values.astype(np.float64),
        'low': df['low'].values.astype(np.float64),
        'close': df['close'].values.astype(np.float64),
        'volume': df['tick_volume'].values.astype(np.float64),
    }
    
    print("\n⚙️  Running...")
    bt = BacktestEngine(cfg, ohlcv)
    r = bt.results()
    
    print("\n" + "=" * 60)
    print("  📊 BACKTEST RESULTS")
    print("=" * 60)
    
    print(f"\n💰 EQUITY:")
    print(f"   Start:  {r['start_balance']:>12,.0f} IDR")
    print(f"   End:    {r['end_balance']:>12,.0f} IDR")
    print(f"   Return: {r['total_return_pct']:>+9.2f}%")
    print(f"   Mult:   {r['multiplier']:.2f}x")
    
    print(f"\n📈 TRADES:")
    print(f"   Total:  {r['total_trades']}")
    print(f"   Wins:   {r['wins']} ({r['winrate']:.1f}%)")
    print(f"   Losses: {r['losses']} ({100 - r['winrate']:.1f}%)")
    print(f"   BE:     {r['be']}")
    print(f"   Avg Win:  {r['avg_win_pct']:+.2f}%/trade")
    print(f"   Avg Loss: -{r['avg_loss_pct']:.2f}%/trade")
    print(f"   PF:    {r['profit_factor']:.2f}")
    print(f"   Freq:  {r['trades_per_day']:.1f}/day")
    
    print(f"\n🔴 RISK:")
    print(f"   Max DD: {r['max_drawdown_pct']:.2f}%")
    
    print(f"\n🏁 EXIT REASONS:")
    for k, v in sorted(r['exit_reasons'].items(), key=lambda x: -x[1]):
        print(f"   {k}: {v}")
    
    print(f"\n🌡️ REGIME DISTRIBUTION:")
    for k, v in r['regime_distribution'].items():
        print(f"   {k:20s}: {v:5.1f}%")
    
    print(f"\n🏆 REGIME WINRATE:")
    for k, v in sorted(r['regime_performance'].items()):
        if v['total'] > 0:
            print(f"   {k:20s}: WR {v['wr']:5.1f}% ({v['wins']}/{v['total']}) "
                  f"Net P&L: {v['net_pnl_pct']:+.1f}%")
    
    # Save
    clean = {}
    for k, v in r.items():
        if isinstance(v, dict):
            clean[k] = {str(kk): float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                       for kk, vv in v.items()}
        elif isinstance(v, (np.floating, np.integer)):
            clean[k] = float(v)
        else:
            clean[k] = v
    with open("backtest_v3.json", 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"\n📁 → backtest_v3.json")
    
    if r['total_return_pct'] >= 10000:
        print("\n✅🎯 10,000% TARGET ACHIEVED!")
    elif r['total_return_pct'] > 0:
        print(f"\n📊 Progress: {r['total_return_pct']/10000*100:.2f}% of target")


if __name__ == "__main__":
    main()
