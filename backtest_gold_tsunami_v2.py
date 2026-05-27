"""
Gold Tsunami Backtest v2
Simulates the complete strategy on historical M15 XAUUSD data.
Uses practical entry logic: EMA crossovers, ADX regime filter, BB/RSI extremes.
"""

import sys, json, math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from collections import deque

import MetaTrader5 as mt5


# ─── Configuration ───────────────────────────────────────────
@dataclass
class Config:
    symbol: str = "XAUUSD"
    start_balance: float = 500000  # IDR
    risk_per_trade: float = 0.50
    max_positions: int = 2
    
    # ATR Based SL/TP (Multi-TP structure)
    atr_period: int = 14
    sl_atr_mult: float = 1.5
    tp1_atr: float = 2.5
    tp2_atr: float = 4.0
    tp3_atr: float = 7.0
    tp1_close: float = 0.40   # close 40% at TP1
    tp2_close: float = 0.30   # close 30% at TP2
    tp3_close: float = 0.20   # close 20% at TP3
    
    # Consecutive loss scaling
    risk_after_1_loss: float = 0.35
    risk_after_2_loss: float = 0.20
    consec_loss_pause: int = 3
    loss_cooldown_bars: int = 60  # ~1 hour on M15
    
    # EMA parameters
    ema_fast: int = 8
    ema_med: int = 21
    ema_slow: int = 55
    
    # ADX / Regime
    adx_period: int = 14
    adx_strong: float = 30
    adx_trend: float = 22
    adx_ranging: float = 18
    
    # Entry filters
    min_ema_dist_pct: float = 0.001  # 0.1% min distance between fast/med EMA
    atr_min_pct: float = 0.002       # min ATR as % of price (too tight = skip)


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

def adx(high, low, close, period=14):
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
    adx_v, pdi, mdi = adx(h, l, c)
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
    volume: float  # position size multiplier (1.0 = base)
    initial_volume: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    trail_active: bool = False
    trail_extreme: float = 0.0
    exit_bar: Optional[int] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0  # % of equity at entry
    partials: list = field(default_factory=list)
    regime_at_entry: str = ""


# ─── Backtest Engine ─────────────────────────────────────────
class BacktestEngine:
    def __init__(self, cfg: Config, ohlcv: dict):
        self.cfg = cfg
        self.ohlcv = ohlcv
        self.n = len(ohlcv['close'])
        
        # Compute indicators
        self.ind = compute_indicators(ohlcv)
        self.ind['close'] = ohlcv['close']
        self.ind['high'] = ohlcv['high']
        self.ind['low'] = ohlcv['low']
        
        # State
        self.trades: List[Trade] = []
        self.closed: List[Trade] = []
        self.equity: float = cfg.start_balance
        self.peak_equity: float = cfg.start_balance
        self.consec_losses: int = 0
        self.last_loss_bar: int = -999
        self.equity_curve: List[float] = []
        self.regime_history: List[str] = ['RANGING'] * self.n
        
        # Performance tracking
        self.total_wins = 0
        self.total_losses = 0
        self.total_be = 0
        self.current_regime: str = "RANGING"
        
        # Run
        self._run()
    
    def _get_regime(self, i: int) -> Tuple[str, float, float]:
        """Classify market regime at bar i."""
        adx_v = self.ind['adx'][i]
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        es = self.ind['ema_slow'][i]
        pdi = self.ind['plus_di'][i]
        mdi = self.ind['minus_di'][i]
        
        bull_stack = ef > em_ > es
        bear_stack = ef < em_ < es
        
        if adx_v >= self.cfg.adx_strong:
            if pdi > mdi and bull_stack:
                regime = "STRONG_TREND_UP"
            elif mdi > pdi and bear_stack:
                regime = "STRONG_TREND_DOWN"
            elif pdi > mdi:
                regime = "TREND_UP"
            else:
                regime = "TREND_DOWN"
        elif adx_v >= self.cfg.adx_trend:
            regime = "TREND_UP" if pdi > mdi else "TREND_DOWN"
        elif adx_v <= self.cfg.adx_ranging:
            regime = "RANGING"
        else:
            regime = "RANGING"
        
        self.regime_history[i] = regime
        self.current_regime = regime
        
        # Risk multiplier
        risk_map = {
            "STRONG_TREND_UP": 1.0, "STRONG_TREND_DOWN": 1.0,
            "TREND_UP": 0.85, "TREND_DOWN": 0.85,
            "RANGING": 0.40,  # reduced but still tradeable (mean reversion)
        }
        return regime, risk_map.get(regime, 0.5), adx_v
    
    def _current_risk(self) -> float:
        risk = self.cfg.risk_per_trade
        if self.consec_losses >= 2:
            risk = min(risk, self.cfg.risk_after_2_loss)
        elif self.consec_losses >= 1:
            risk = min(risk, self.cfg.risk_after_1_loss)
        
        dd = 0
        if self.peak_equity > 0:
            dd = 1 - (self.equity / self.peak_equity)
            if dd >= 0.25: risk = min(risk, 0.25)
            if dd >= 0.35: risk = min(risk, 0.15)
        
        return max(risk, 0.05)
    
    def _can_trade(self, bar_i: int) -> Tuple[bool, str]:
        if self.consec_losses >= self.cfg.consec_loss_pause:
            if bar_i - self.last_loss_bar < self.cfg.loss_cooldown_bars:
                return False, "loss_cooldown"
            else:
                self.consec_losses = max(0, self.consec_losses - 1)
        
        dd = 1 - (self.equity / self.peak_equity) if self.peak_equity > 0 else 0
        if dd >= 0.40: return False, "dd_pause"
        if dd >= 0.60: return False, "kill"
        
        open_count = sum(1 for t in self.trades if t.exit_bar is None)
        if open_count >= self.cfg.max_positions:
            return False, "max_pos"
        
        return True, "ok"
    
    def _get_signals(self, i: int) -> Tuple[int, float]:
        """
        Generate trading signals.
        Returns (direction, confidence) where direction = 1 (buy), -1 (sell), 0 (none)
        
        Strategy uses EMA crossovers for trend entries, 
        and RSI extremes for mean reversion in ranging markets.
        """
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        es = self.ind['ema_slow'][i]
        rsi_v = self.ind['rsi'][i]
        adx_v = self.ind['adx'][i]
        pdi = self.ind['plus_di'][i]
        mdi = self.ind['minus_di'][i]
        close = self.ohlcv['close'][i]
        
        # Also check previous bar for crossover detection
        ef_prev = self.ind['ema_fast'][i-1] if i > 0 else ef
        em_prev = self.ind['ema_medium'][i-1] if i > 0 else em_
        
        # Directional bias
        regime, _, _ = self._get_regime(i)
        
        # ── TRENDING MODE: EMA Crossovers ──
        if adx_v >= self.cfg.adx_trend:
            # EMA 8/21 crossover (momentum shift)
            if ef_prev <= em_prev and ef > em_:
                return 1, 0.75  # bullish crossover
            
            if ef_prev >= em_prev and ef < em_:
                return -1, 0.75  # bearish crossover
            
            # EMA alignment (no cross but aligned)
            if ef > em_ > es and close > em_ and close > es:
                return 1, 0.50  # trending up
            if ef < em_ < es and close < em_ and close < es:
                return -1, 0.50  # trending down
            
            # DI cross
            pdi_prev = self.ind['plus_di'][i-1] if i > 0 else pdi
            mdi_prev = self.ind['minus_di'][i-1] if i > 0 else mdi
            if pdi_prev <= mdi_prev and pdi > mdi:
                return 1, 0.55
            if pdi_prev >= mdi_prev and pdi < mdi:
                return -1, 0.55
        
        # ── RANGING MODE: Mean Reversion ──
        else:
            # RSI extremes + direction
            if rsi_v < 30 and close < em_:
                return 1, 0.60  # oversold bounce
            if rsi_v > 70 and close > em_:
                return -1, 0.60  # overbought pullback
            
            # RSI moderate + EMA position
            if rsi_v < 40:
                return 1, 0.40
            if rsi_v > 60:
                return -1, 0.40
        
        return 0, 0.0
    
    def _simulate_bar(self, i: int):
        """Process one M15 bar."""
        if i < 100:
            self.equity_curve.append(self.equity)
            return
        
        close = self.ohlcv['close'][i]
        high = self.ohlcv['high'][i]
        low = self.ohlcv['low'][i]
        atr_v = self.ind['atr'][i]
        
        # Update peak
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        
        # Kill switch
        dd = 1 - (self.equity / self.peak_equity) if self.peak_equity > 0 else 0
        if dd >= 0.60:
            for t in self.trades[:]:
                if t.exit_bar is None:
                    self._close_trade(t, i, close, "kill")
            self.equity_curve.append(self.equity)
            return
        
        # ── Get signals ──
        direction, confidence = self._get_signals(i)
        
        # ── Manage existing positions ──
        self._manage_positions(i, high, low, close, atr_v)
        
        # ── Entry ──
        if direction != 0:
            regime, risk_mult, adx_v = self._get_regime(i)
            can_trade, reason = self._can_trade(i)
            if can_trade:
                self._try_entry(i, direction, confidence, regime, risk_mult, atr_v)
        
        self.equity_curve.append(self.equity)
    
    def _try_entry(self, i: int, direction: int, confidence: float,
                   regime: str, risk_mult: float, atr_v: float):
        """Attempt to enter a trade."""
        close = self.ohlcv['close'][i]
        
        # Check ATR minimum
        if atr_v / close < self.cfg.atr_min_pct:
            return
        
        # Check EMA distance (avoid flat EMA = no momentum)
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        if abs(ef - em_) / close < self.cfg.min_ema_dist_pct:
            confidence *= 0.7
        
        # Calculate SL/TP
        sl_dist = atr_v * self.cfg.sl_atr_mult
        tp1_dist = atr_v * self.cfg.tp1_atr
        tp2_dist = atr_v * self.cfg.tp2_atr
        tp3_dist = atr_v * self.cfg.tp3_atr
        
        if direction == 1:
            sl = close - sl_dist
            tp1 = close + tp1_dist
            tp2 = close + tp2_dist
            tp3 = close + tp3_dist
        else:
            sl = close + sl_dist
            tp1 = close - tp1_dist
            tp2 = close - tp2_dist
            tp3 = close - tp3_dist
        
        # Position sizing
        risk_pct = self._current_risk() * risk_mult * confidence
        volume = risk_pct / 0.50  # scale from base 50%
        volume = max(0.1, min(2.0, volume))
        
        trade = Trade(
            bar_entry=i, direction=direction, entry_price=close,
            volume=volume, initial_volume=volume,
            sl=sl, tp1=tp1, tp2=tp2, tp3=tp3,
            trail_extreme=close, regime_at_entry=regime,
        )
        self.trades.append(trade)
    
    def _manage_positions(self, i: int, high: float, low: float,
                          close: float, atr_v: float):
        """Check TP/SL for all open positions."""
        for t in self.trades[:]:
            if t.exit_bar is not None:
                continue
            
            # Update extreme
            if t.direction == 1:
                t.trail_extreme = max(t.trail_extreme, high)
            else:
                t.trail_extreme = min(t.trail_extreme, low) if t.trail_extreme != 0 else low
            
            # Check SL
            sl_hit = (t.direction == 1 and low <= t.sl) or \
                     (t.direction == -1 and high >= t.sl)
            
            self._check_tp(t, i, high, low, atr_v)
            
            if sl_hit:
                self._close_trade(t, i, t.sl, "SL")
                continue
            
            # Trailing
            if t.trail_active:
                if t.direction == 1:
                    new_sl = t.trail_extreme - atr_v * 1.5
                    if new_sl > t.sl:
                        t.sl = new_sl
                        if low <= t.sl:
                            self._close_trade(t, i, t.sl, "trail")
                else:
                    new_sl = t.trail_extreme + atr_v * 1.5
                    if t.sl == 0 or new_sl < t.sl:
                        t.sl = new_sl
                        if high >= t.sl:
                            self._close_trade(t, i, t.sl, "trail")
    
    def _check_tp(self, t: Trade, i: int, high: float, low: float, atr_v: float):
        """Check partial TP levels."""
        if not t.tp1_hit:
            hit = (t.direction == 1 and high >= t.tp1) or (t.direction == -1 and low <= t.tp1)
            if hit:
                t.tp1_hit = True
                t.volume *= (1 - self.cfg.tp1_close)
                t.partials.append({'bar': i, 'type': 'TP1', 'pct': self.cfg.tp1_close})
                # Move SL to breakeven
                t.sl = t.entry_price + (atr_v * 0.1 * t.direction)
                return
        
        if t.tp1_hit and not t.tp2_hit:
            hit = (t.direction == 1 and high >= t.tp2) or (t.direction == -1 and low <= t.tp2)
            if hit:
                t.tp2_hit = True
                close_pct = self.cfg.tp2_close / (1.0 - self.cfg.tp1_close)
                t.volume *= (1 - close_pct)
                t.partials.append({'bar': i, 'type': 'TP2', 'pct': close_pct})
                t.trail_active = True
                return
        
        if t.tp2_hit and not t.tp3_hit:
            hit = (t.direction == 1 and high >= t.tp3) or (t.direction == -1 and low <= t.tp3)
            if hit:
                t.tp3_hit = True
                close_pct = self.cfg.tp3_close / (1.0 - self.cfg.tp1_close - self.cfg.tp2_close)
                t.volume *= (1 - close_pct)
                t.partials.append({'bar': i, 'type': 'TP3', 'pct': close_pct})
                return
    
    def _close_trade(self, t: Trade, bar_i: int, exit_price: float, reason: str):
        """Close trade, calculate P&L."""
        t.exit_bar = bar_i
        t.exit_price = exit_price
        t.exit_reason = reason
        
        # P&L calculation as % of equity
        if t.direction == 1:
            move_pct = (exit_price - t.entry_price) / t.entry_price
        else:
            move_pct = (t.entry_price - exit_price) / t.entry_price
        
        # Net volume accounting for partial closes
        total_closed = 1.0 - t.volume  # fraction already closed at TP1/TP2/TP3
        
        # Simplified: assume closed portions hit their targets
        tp1_pnl_pct = (t.tp1 - t.entry_price) / t.entry_price * t.direction
        tp2_pnl_pct = (t.tp2 - t.entry_price) / t.entry_price * t.direction
        tp3_pnl_pct = (t.tp3 - t.entry_price) / t.entry_price * t.direction
        
        # Weighted P&L
        pnl_pct = 0.0
        if t.tp1_hit:
            pnl_pct += tp1_pnl_pct * self.cfg.tp1_close
        if t.tp2_hit:
            pnl_pct += tp2_pnl_pct * self.cfg.tp2_close
        if t.tp3_hit:
            pnl_pct += tp3_pnl_pct * self.cfg.tp3_close
        # Remaining volume
        remaining_vol = t.initial_volume * t.volume
        pnl_pct += move_pct * t.volume
        
        # Convert to equity impact
        entry_equity = self.equity  # approximate
        pnl_value = entry_equity * pnl_pct * t.initial_volume * 100  # leverage factor
        pnl_value = pnl_value  # scale
        # Cap at reasonable levels
        max_loss = entry_equity * 0.50
        max_gain = entry_equity * 5.0
        pnl_value = max(-max_loss, min(max_gain, pnl_value))
        
        t.pnl = pnl_value
        t.pnl_pct = pnl_value / entry_equity * 100
        
        # Update equity
        self.equity += pnl_value
        self.equity = max(self.equity, 1)
        
        if pnl_value > 0:
            self.total_wins += 1
            self.consec_losses = 0
        elif pnl_value < 0:
            self.total_losses += 1
            self.consec_losses += 1
            self.last_loss_bar = bar_i
        else:
            self.total_be += 1
        
        self.closed.append(t)
        if t in self.trades:
            self.trades.remove(t)
    
    def _run(self):
        for i in range(self.n):
            self._simulate_bar(i)
        
        # Close any remaining
        last_close = self.ohlcv['close'][-1]
        for t in self.trades[:]:
            if t.exit_bar is None:
                self._close_trade(t, self.n - 1, last_close, "eod")
    
    def results(self) -> dict:
        total = self.total_wins + self.total_losses + self.total_be
        wr = self.total_wins / total * 100 if total > 0 else 0
        
        wins_pnl = [t.pnl for t in self.closed if t.pnl > 0]
        losses_pnl = [t.pnl for t in self.closed if t.pnl < 0]
        avg_win = np.mean(wins_pnl) if wins_pnl else 0
        avg_loss = abs(np.mean(losses_pnl)) if losses_pnl else 0
        pf = sum(wins_pnl) / abs(sum(losses_pnl)) if losses_pnl else float('inf')
        
        # Max drawdown
        eq_arr = np.array(self.equity_curve)
        peak = np.maximum.accumulate(eq_arr)
        dd = (peak - eq_arr) / peak * 100
        max_dd = np.max(dd)
        
        # Winrate by regime
        regime_stats = {}
        for t in self.closed:
            r = t.regime_at_entry
            if r not in regime_stats:
                regime_stats[r] = {'wins': 0, 'losses': 0, 'total': 0}
            regime_stats[r]['total'] += 1
            if t.pnl > 0:
                regime_stats[r]['wins'] += 1
            elif t.pnl < 0:
                regime_stats[r]['losses'] += 1
        
        # Exit breakdown
        exit_reasons = {}
        for t in self.closed:
            r = t.exit_reason or "unknown"
            exit_reasons[r] = exit_reasons.get(r, 0) + 1
        
        # TP hit rate
        tp_hits = {'TP1': 0, 'TP2': 0, 'TP3': 0, 'Runner': 0}
        for t in self.closed:
            if t.tp1_hit: tp_hits['TP1'] += 1
            if t.tp2_hit: tp_hits['TP2'] += 1
            if t.tp3_hit: tp_hits['TP3'] += 1
            if t.tp3_hit and t.exit_reason not in ('SL', 'trail', 'kill', 'eod'):
                tp_hits['Runner'] += 1
        
        # Regime distribution
        regime_dist = {}
        for r in self.regime_history:
            regime_dist[r] = regime_dist.get(r, 0) + 1
        total_bars = len(self.regime_history)
        regime_pct = {k: v / total_bars * 100 for k, v in sorted(regime_dist.items(), key=lambda x: -x[1])}
        
        return {
            'start_balance': self.cfg.start_balance,
            'end_balance': self.equity,
            'total_return_pct': (self.equity - self.cfg.start_balance) / self.cfg.start_balance * 100,
            'total_trades': total,
            'wins': self.total_wins,
            'losses': self.total_losses,
            'be': self.total_be,
            'winrate': wr,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': pf,
            'max_drawdown_pct': max_dd,
            'exit_reasons': exit_reasons,
            'tp_hits': tp_hits,
            'regime_performance': {k: {'wins': v['wins'], 'losses': v['losses'],
                                       'total': v['total'],
                                       'wr': v['wins']/v['total']*100 if v['total'] > 0 else 0}
                                   for k, v in sorted(regime_stats.items())},
            'regime_distribution': regime_pct,
            'avg_trades_per_day': total / max(self.n / 96, 1),
            'final_multiplier': self.equity / self.cfg.start_balance,
        }


# ─── Main ────────────────────────────────────────────────────
def main():
    cfg = Config()
    
    print("=" * 60)
    print("  GOLD TSUNAMI BACKTEST v2")
    print(f"  Symbol: {cfg.symbol}")
    print(f"  Start:   {cfg.start_balance:>10,.0f} IDR")
    print(f"  Risk:    {cfg.risk_per_trade:.0%} | ATR SL: {cfg.sl_atr_mult}x | "
          f"TP: {cfg.tp1_atr}x/{cfg.tp2_atr}x/{cfg.tp3_atr}x")
    print("=" * 60)
    
    if not mt5.initialize():
        print(f"❌ MT5 init: {mt5.last_error()}")
        return
    
    mt5.symbol_select(cfg.symbol, True)
    print("\n📥 Fetching M15 data...")
    rates = mt5.copy_rates_from_pos(cfg.symbol, mt5.TIMEFRAME_M15, 0, 15000)
    
    if rates is None or len(rates) < 200:
        print(f"❌ Only {len(rates) if rates else 0} bars")
        mt5.shutdown()
        return
    
    df = pd.DataFrame(rates)
    times = pd.to_datetime(df['time'], unit='s')
    print(f"   {len(df)} bars | {times.iloc[0]} → {times.iloc[-1]}")
    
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
    print(f"   Return: {r['total_return_pct']:>+10.2f}%")
    print(f"   Multiplier: {r['final_multiplier']:.2f}x")
    
    print(f"\n📈 TRADES:")
    print(f"   Total:  {r['total_trades']}")
    print(f"   Wins:   {r['wins']} ({r['winrate']:.1f}%)")
    print(f"   Losses: {r['losses']} ({100 - r['winrate']:.1f}%)")
    print(f"   BE:     {r['be']}")
    print(f"   Avg Win:  {r['avg_win']:>+10,.0f}")
    print(f"   Avg Loss: {r['avg_loss']:>10,.0f}")
    print(f"   PF:    {r['profit_factor']:.2f}")
    print(f"   Freq:  {r['avg_trades_per_day']:.1f}/day")
    
    print(f"\n🔴 RISK:")
    print(f"   Max DD: {r['max_drawdown_pct']:.2f}%")
    
    print(f"\n🏁 EXIT REASONS:")
    for k, v in sorted(r['exit_reasons'].items(), key=lambda x: -x[1]):
        print(f"   {k}: {v}")
    
    print(f"\n🏆 TP HITS:")
    for k, v in r['tp_hits'].items():
        print(f"   {k}: {v}")
    
    print(f"\n🌡️ REGIME DISTRIBUTION:")
    for k, v in r['regime_distribution'].items():
        print(f"   {k:20s}: {v:5.1f}%")
    
    print(f"\n🏆 REGIME WINRATE:")
    for k, v in sorted(r['regime_performance'].items()):
        if v['total'] > 0:
            print(f"   {k:20s}: {v['wr']:5.1f}% ({v['wins']}/{v['total']})")
    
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
    
    with open("backtest_gold_tsunami_v2.json", 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"\n📁 → backtest_gold_tsunami_v2.json")
    
    # Check 10k%
    if r['total_return_pct'] >= 10000:
        print("\n✅🎯 10,000% TARGET ACHIEVED!")
    elif r['total_return_pct'] > 0:
        progress = r['total_return_pct'] / 10000 * 100
        print(f"\n📊 {r['total_return_pct']:.1f}% of 10,000% ({progress:.2f}%)")


if __name__ == "__main__":
    main()
