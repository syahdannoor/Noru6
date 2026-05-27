"""
Gold Tsunami Backtest
Simulates the complete strategy on historical M15 XAUUSD data.
Strategy: Regime Detection + NHITS proxy + Multi-TP (40/30/20/10%) + Adaptive Risk
"""

import sys
import json
import math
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
    magic: int = 999001
    deviation: int = 50

    # Risk
    risk_per_trade: float = 0.50
    max_positions: int = 2
    max_exposure: float = 0.80
    
    # Drawdown
    dd_reduce_pct: float = 0.25
    dd_pause_pct: float = 0.40
    dd_kill_pct: float = 0.60

    # Consecutive loss scaling
    risk_after_1_loss: float = 0.35
    risk_after_2_loss: float = 0.20
    consec_loss_pause: int = 3
    loss_cooldown_bars: int = 60  # ~1 hour on M15
    min_risk: float = 0.10

    # ATR Based SL/TP
    atr_period: int = 14
    sl_atr_mult: float = 1.5
    tp1_atr: float = 2.5
    tp2_atr: float = 4.0
    tp3_atr: float = 7.0

    # Partial close percentages
    tp1_close: float = 0.40
    tp2_close: float = 0.30
    tp3_close: float = 0.20

    # Entry thresholds
    entry_threshold: int = 65
    entry_threshold_2nd: int = 75

    # Technical
    ema_fast: int = 8
    ema_med: int = 21
    ema_slow: int = 55
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    keltner_period: int = 20
    keltner_atr_mult: float = 1.5
    adx_period: int = 14

    adx_strong: float = 30
    adx_trend: float = 20
    bb_squeeze_pct: float = 20

    # Starting capital
    start_balance: float = 500000  # IDR


# ─── Indicator Engine ────────────────────────────────────────
def ema(data: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    out = np.empty_like(data, dtype=np.float64)
    out[0] = data[0]
    for i in range(1, len(data)):
        out[i] = alpha * data[i] + (1 - alpha) * out[i - 1]
    return out

def sma(data: np.ndarray, period: int) -> np.ndarray:
    out = np.full_like(data, np.nan, dtype=np.float64)
    cs = np.cumsum(data)
    out[period - 1:] = (cs[period - 1:] - np.concatenate(([0], cs[:-period]))) / period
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

def macd(close, fast=12, slow=26, signal=9):
    ef = ema(close, fast)
    es = ema(close, slow)
    line = ef - es
    sig = ema(line, signal)
    hist = line - sig
    return line, sig, hist

def bollinger_bands(close, period=20, std_mult=2.0):
    mid = sma(close, period)
    rstd = np.full_like(close, np.nan, dtype=np.float64)
    for i in range(period - 1, len(close)):
        rstd[i] = np.std(close[i - period + 1:i + 1], ddof=1)
    upper = mid + std_mult * rstd
    lower = mid - std_mult * rstd
    bw = np.where(mid > 0, (upper - lower) / mid, 0)
    return upper, mid, lower, bw

def keltner_channel(high, low, close, period=20, atr_mult=1.5):
    mid = ema(close, period)
    a = atr(high, low, close, period)
    return mid + atr_mult * a, mid, mid - atr_mult * a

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
    macd_l, macd_s, macd_h = macd(c)
    bb_u, bb_m, bb_lo, bb_bw = bollinger_bands(c)
    kc_u, kc_m, kc_lo = keltner_channel(h, l, c)
    adx_v, pdi, mdi = adx(h, l, c)
    
    ef = ema(c, 8)
    em_ = ema(c, 21)
    es = ema(c, 55)
    
    squeeze = (bb_u < kc_u) & (bb_lo > kc_lo)
    
    return {
        'atr': atr_v, 'rsi': rsi_v,
        'macd_line': macd_l, 'macd_signal': macd_s, 'macd_hist': macd_h,
        'bb_upper': bb_u, 'bb_mid': bb_m, 'bb_lower': bb_lo, 'bb_bandwidth': bb_bw,
        'kc_upper': kc_u, 'kc_mid': kc_m, 'kc_lower': kc_lo,
        'adx': adx_v, 'plus_di': pdi, 'minus_di': mdi,
        'ema_fast': ef, 'ema_medium': em_, 'ema_slow': es,
        'squeeze': squeeze,
    }


# ─── Regime Detection ────────────────────────────────────────
REGIMES = {
    'STRONG_TREND_UP': 'STRONG_TREND_UP',
    'STRONG_TREND_DOWN': 'STRONG_TREND_DOWN',
    'TREND_UP': 'TREND_UP',
    'TREND_DOWN': 'TREND_DOWN',
    'BREAKOUT_UP': 'BREAKOUT_UP',
    'BREAKOUT_DOWN': 'BREAKOUT_DOWN',
    'RANGING': 'RANGING',
    'SQUEEZE': 'SQUEEZE',
    'VOLATILE_CHAOS': 'VOLATILE_CHAOS',
}

REGIME_RISK = {
    'STRONG_TREND_UP': 1.0, 'STRONG_TREND_DOWN': 1.0,
    'BREAKOUT_UP': 0.95, 'BREAKOUT_DOWN': 0.95,
    'TREND_UP': 0.85, 'TREND_DOWN': 0.85,
    'VOLATILE_CHAOS': 0.40,
    'SQUEEZE': 0.0, 'RANGING': 0.0,
}

def detect_regime(ind: dict, i: int, atr_history: np.ndarray, bw_history: np.ndarray) -> str:
    """Detect market regime at index i."""
    adx_v = ind['adx'][i]
    pdi = ind['plus_di'][i]
    mdi = ind['minus_di'][i]
    atr_v = ind['atr'][i]
    bb_bw = ind['bb_bandwidth'][i]
    sqz = ind['squeeze'][i]
    ef = ind['ema_fast'][i]
    em_ = ind['ema_medium'][i]
    es = ind['ema_slow'][i]
    close = ind.get('close', 0)  # need post-set
    
    bull_stack = (ef > em_ > es)
    bear_stack = (ef < em_ < es)
    
    # Volatility extreme
    extreme_vol = False
    if len(atr_history) > 10:
        extreme_vol = atr_v > np.percentile(atr_history, 95)
    
    # Squeeze tight
    tight = False
    if len(bw_history) > 10:
        tight = bb_bw <= np.percentile(bw_history, 20)
    
    is_squeeze = bool(sqz) and tight
    
    # Squeeze release (was squeezed before)
    prev_sqz = ind['squeeze'][max(i - 3, 0)]
    squeeze_release = bool(prev_sqz) and not bool(sqz)
    
    adx_rising = i >= 3 and ind['adx'][i] > ind['adx'][i - 3]
    
    # Cascade
    if extreme_vol and adx_v < 20:
        regime = 'VOLATILE_CHAOS'
    elif is_squeeze:
        regime = 'SQUEEZE'
    elif squeeze_release and adx_rising:
        regime = 'BREAKOUT_UP' if pdi > mdi else 'BREAKOUT_DOWN'
    elif adx_v >= 30:
        if pdi > mdi and bull_stack:
            regime = 'STRONG_TREND_UP'
        elif mdi > pdi and bear_stack:
            regime = 'STRONG_TREND_DOWN'
        elif pdi > mdi:
            regime = 'TREND_UP'
        else:
            regime = 'TREND_DOWN'
    elif adx_v >= 20:
        if pdi > mdi:
            regime = 'TREND_UP'
        elif mdi > pdi:
            regime = 'TREND_DOWN'
        else:
            regime = 'RANGING'
    else:
        regime = 'RANGING'
    
    return regime


# ─── Entry Scoring ───────────────────────────────────────────
def score_entry(regime: str, ind: dict, i: int, utc_hour: int,
                spread_points: float, direction: int, regime_risk: float) -> Tuple[int, dict]:
    """Score 0-100. Returns (score, breakdown)."""
    if direction == 0:
        return 0, {'reason': 'no_direction'}
    
    breakdown = {}
    
    # ── Regime alignment (0-20) ──
    regime_dir = 1 if 'UP' in regime else (-1 if 'DOWN' in regime else 0)
    if 'STRONG' in regime and regime_dir == direction:
        r_score = 20
    elif 'STRONG' not in regime and 'TREND' in regime and regime_dir == direction:
        r_score = 15
    elif 'BREAKOUT' in regime and regime_dir == direction:
        r_score = 18
    elif 'CHAOS' in regime:
        r_score = 5
    else:
        r_score = 0 if regime_dir == direction else 5
    
    if regime_dir != 0 and regime_dir != direction:
        r_score = max(0, r_score - 10)
    
    breakdown['regime'] = r_score
    
    # ── Price Action (0-30) ──
    pa = 0.0
    ef = ind['ema_fast'][i]
    em_ = ind['ema_medium'][i]
    es = ind['ema_slow'][i]
    rsi_v = ind['rsi'][i]
    mh = ind['macd_hist'][i]
    mh_prev = ind['macd_hist'][i-1] if i > 0 else 0
    bb_u = ind['bb_upper'][i]
    bb_l = ind['bb_lower'][i]
    bb_m = ind['bb_mid'][i]
    close = ind['close'][i]
    
    # EMA alignment (0-10)
    if direction == 1:
        if ef > em_ > es: pa += 10
        elif ef > em_: pa += 6
        elif close > es: pa += 3
    else:
        if ef < em_ < es: pa += 10
        elif ef < em_: pa += 6
        elif close < es: pa += 3
    
    # RSI (0-5)
    if direction == 1:
        if 40 < rsi_v < 70: pa += 5
        elif rsi_v >= 70: pa += 3
        elif 30 < rsi_v <= 40: pa += 2
    else:
        if 30 < rsi_v < 60: pa += 5
        elif rsi_v <= 30: pa += 3
        elif 60 <= rsi_v < 70: pa += 2
    
    # MACD (0-8)
    if direction == 1:
        if mh > 0 and mh > mh_prev: pa += 8
        elif mh > 0: pa += 4
        elif mh > mh_prev: pa += 2
    else:
        if mh < 0 and mh < mh_prev: pa += 8
        elif mh < 0: pa += 4
        elif mh < mh_prev: pa += 2
    
    # BB position (0-7)
    if direction == 1:
        if bb_m < close < bb_u: pa += 7
        elif close > bb_u: pa += 4
        elif close > bb_l: pa += 2
    else:
        if bb_l < close < bb_m: pa += 7
        elif close < bb_l: pa += 4
        elif close < bb_u: pa += 2
    
    pa = min(30, pa)
    breakdown['pa'] = pa
    
    # ── Session + Volatility (0-15) ──
    sv = 0.0
    if 13 <= utc_hour < 16:    # overlap
        sv += 10
    elif 7 <= utc_hour < 21:   # prime
        sv += 6
    else:
        sv += 2
    
    if i > 20:
        vr = ind['volume'][i] / max(np.mean(ind['volume'][i-20:i]), 1)
        if 0.5 <= vr <= 3.0: sv += 5
    
    sv = min(15, sv)
    breakdown['session'] = sv
    
    total = int(r_score + pa + sv)
    breakdown['total'] = total
    
    # Direction filter - penalize if going against regime
    if regime_dir != 0 and direction != regime_dir:
        total = int(total * 0.3)
        breakdown['penalty'] = 'regime_mismatch'
    
    return total, breakdown


# ─── Trade Simulation ────────────────────────────────────────
@dataclass
class Trade:
    bar_entry: int
    direction: int  # 1 buy, -1 sell
    entry_price: float
    volume: float  # lot fraction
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
    exit_price: Optional[float] = None
    exit_bar: Optional[int] = None
    result: Optional[str] = None  # win/loss/BE
    pnl: float = 0.0
    trades: list = field(default_factory=list)  # sub-trades for partial


# ─── Backtest Engine ─────────────────────────────────────────
class BacktestEngine:
    def __init__(self, cfg: Config, ohlcv: dict, hourly: list):
        self.cfg = cfg
        self.ohlcv = ohlcv
        self.hourly = hourly  # list of hour for each bar
        self.n = len(ohlcv['close'])
        
        # Compute indicators
        self.ind = compute_indicators(ohlcv)
        self.ind['close'] = ohlcv['close']
        self.ind['volume'] = ohlcv['volume']
        
        # Regime history
        self.regime_history = ['RANGING'] * self.n
        
        # Trades
        self.trades: List[Trade] = []
        self.closed_trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.peak_balance = cfg.start_balance
        self.consec_losses = 0
        self.last_loss_bar = -999
        
        # Run
        self._run()
    
    def _current_risk(self, bar_i: int) -> float:
        risk = self.cfg.risk_per_trade
        
        # After consecutive losses
        if self.consec_losses >= 2:
            risk = min(risk, self.cfg.risk_after_2_loss)
        elif self.consec_losses >= 1:
            risk = min(risk, self.cfg.risk_after_1_loss)
        
        # Drawdown scaling
        dd = 0
        if self.peak_balance > 0:
            current_eq = self._calc_equity(bar_i)
            dd = 1 - (current_eq / self.peak_balance)
            if dd >= self.cfg.dd_reduce_pct:
                risk = min(risk, 0.25)
            if dd >= 0.35:
                risk = min(risk, 0.15)
        
        return max(risk, self.cfg.min_risk)
    
    def _calc_equity(self, bar_i: int) -> float:
        """Calculate equity at a given bar."""
        eq = self.cfg.start_balance
        for t in self.closed_trades:
            eq += t.pnl
        
        # Add open trade P&L
        for t in self.trades:
            if t.exit_bar is None:
                cp = self.ohlcv['close'][bar_i]
                if t.direction == 1:
                    pnl = (cp - t.entry_price) / t.entry_price * eq * t.volume * 100
                else:
                    pnl = (t.entry_price - cp) / t.entry_price * eq * t.volume * 100
                eq += pnl
        
        return max(eq, 0)
    
    def _can_trade(self, bar_i: int) -> Tuple[bool, str]:
        """Check if we can open new positions."""
        # Consecutive loss cooldown
        if self.consec_losses >= self.cfg.consec_loss_pause:
            if bar_i - self.last_loss_bar < self.cfg.loss_cooldown_bars:
                return False, "loss_cooldown"
            else:
                self.consec_losses = max(0, self.consec_losses - 1)
        
        # Drawdown pause
        current_eq = self._calc_equity(bar_i)
        if self.peak_balance > 0:
            dd = 1 - (current_eq / self.peak_balance)
            if dd >= self.cfg.dd_pause_pct:
                return False, "drawdown_pause"
            if dd >= self.cfg.dd_kill_pct:
                return False, "kill_switch"
        
        # Max positions
        open_count = sum(1 for t in self.trades if t.exit_bar is None)
        if open_count >= self.cfg.max_positions:
            return False, "max_pos"
        
        return True, "ok"
    
    def _simulate_bar(self, bar_i: int):
        """Process one M15 bar."""
        if bar_i < 100:  # warm-up
            self.equity_curve.append(self.cfg.start_balance)
            return
        
        i = bar_i
        close = self.ohlcv['close'][i]
        high = self.ohlcv['high'][i]
        low = self.ohlcv['low'][i]
        
        # ── Update peak equity ──
        current_eq = self._calc_equity(i)
        if current_eq > self.peak_balance:
            self.peak_balance = current_eq
        
        # Kill switch
        dd = 1 - (current_eq / self.peak_balance) if self.peak_balance > 0 else 0
        if dd >= self.cfg.dd_kill_pct:
            # Close all
            for t in self.trades[:]:
                if t.exit_bar is None:
                    self._close_trade(t, i, close, "kill_switch")
            self.equity_curve.append(current_eq)
            return
        
        # ── Detect regime ──
        atr_hist = self.ind['atr'][max(0, i-100):i+1]
        bw_hist = self.ind['bb_bandwidth'][max(0, i-100):i+1]
        regime = detect_regime(self.ind, i, atr_hist, bw_hist)
        self.regime_history[i] = regime
        
        regime_risk = REGIME_RISK.get(regime, 0)
        current_atr = self.ind['atr'][i]
        
        # ── Manage open positions ──
        self._manage_positions(i, close, high, low, current_atr, regime)
        
        # ── Entry evaluation ──
        can_trade, reason = self._can_trade(i)
        if can_trade and regime_risk > 0 and regime not in ('RANGING', 'SQUEEZE'):
            self._evaluate_entry(i, close, regime, regime_risk, current_atr)
        
        # Store equity
        self.equity_curve.append(current_eq)
    
    def _manage_positions(self, i: int, close: float, high: float, low: float,
                          atr_v: float, regime: str):
        """Check TP/SL for all open positions, update trailing."""
        for t in self.trades[:]:
            if t.exit_bar is not None:
                continue
            
            dir_str = "BUY" if t.direction == 1 else "SELL"
            
            # Update extreme price
            if t.direction == 1:
                t.trail_extreme = max(t.trail_extreme, high)
            else:
                t.trail_extreme = min(t.trail_extreme, low) if t.trail_extreme != 0 else low
            
            # Check SL hit (using low for BUY, high for SELL)
            sl_hit = (t.direction == 1 and low <= t.sl) or \
                     (t.direction == -1 and high >= t.sl)
            
            # Check TP hit during bar
            self._check_tp(t, i, close, high, low, atr_v)
            
            if sl_hit:
                self._close_trade(t, i, t.sl, "SL")
                continue
            
            # Trailing update for remaining runner
            if t.trail_active:
                if t.direction == 1:
                    new_sl = t.trail_extreme - atr_v * 1.8
                    if new_sl > t.sl:
                        t.sl = new_sl
                        # Check if new SL hit
                        if low <= t.sl:
                            self._close_trade(t, i, t.sl, "trail_SL")
                else:
                    new_sl = t.trail_extreme + atr_v * 1.8
                    if new_sl < t.sl:
                        t.sl = new_sl
                        if high >= t.sl:
                            self._close_trade(t, i, t.sl, "trail_SL")
    
    def _check_tp(self, t: Trade, i: int, close: float, high: float,
                  low: float, atr_v: float):
        """Check partial TP levels."""
        dir_str = "BUY" if t.direction == 1 else "SELL"
        
        # TP1: close 40%
        if not t.tp1_hit:
            hit = (t.direction == 1 and high >= t.tp1) or \
                  (t.direction == -1 and low <= t.tp1)
            if hit:
                t.tp1_hit = True
                t.volume *= (1 - self.cfg.tp1_close)
                t.trades.append({'bar': i, 'type': 'TP1', 'pct': self.cfg.tp1_close,
                                  'price': t.tp1, 'remaining': t.volume})
                # Move SL to breakeven
                t.sl = t.entry_price + (0.1 * atr_v * t.direction)
                
                if t.direction == 1:
                    t.sl = t.entry_price + atr_v * 0.1  # slight buffer above entry
                else:
                    t.sl = t.entry_price - atr_v * 0.1
                return
        
        # TP2: close 30%
        if t.tp1_hit and not t.tp2_hit:
            hit = (t.direction == 1 and high >= t.tp2) or \
                  (t.direction == -1 and low <= t.tp2)
            if hit:
                t.tp2_hit = True
                close_pct = self.cfg.tp2_close / (1.0 - self.cfg.tp1_close)
                t.volume *= (1 - close_pct)
                t.trades.append({'bar': i, 'type': 'TP2', 'pct': close_pct,
                                  'price': t.tp2, 'remaining': t.volume})
                t.trail_active = True
                return
        
        # TP3: close 20%
        if t.tp2_hit and not t.tp3_hit:
            hit = (t.direction == 1 and high >= t.tp3) or \
                  (t.direction == -1 and low <= t.tp3)
            if hit:
                t.tp3_hit = True
                close_pct = self.cfg.tp3_close / (
                    1.0 - self.cfg.tp1_close - self.cfg.tp2_close)
                t.volume *= (1 - close_pct)
                t.trades.append({'bar': i, 'type': 'TP3', 'pct': close_pct,
                                  'price': t.tp3, 'remaining': t.volume})
                return
    
    def _close_trade(self, t: Trade, bar_i: int, exit_price: float, reason: str):
        """Close a trade and record result."""
        t.exit_bar = bar_i
        t.exit_price = exit_price
        t.result = reason
        
        # Calculate P&L in account currency (simplified)
        # For XAUUSD, 1 lot = 100 oz, tick value varies
        # Using simplified: pnl_pct * equity * exposure
        eq_at_entry = self.cfg.start_balance
        for ct in self.closed_trades:
            eq_at_entry += ct.pnl
        
        if t.direction == 1:
            pnl_pct = (exit_price - t.entry_price) / t.entry_price
        else:
            pnl_pct = (t.entry_price - exit_price) / t.entry_price
        
        # Effective P&L = % move × volume × equity × leverage factor (~100 lot mult)
        pnl = pnl_pct * t.initial_volume * eq_at_entry * 100
        
        t.pnl = pnl
        
        # Track win/loss
        is_win = pnl > 0
        if is_win:
            self.consec_losses = 0
        else:
            self.consec_losses += 1
            self.last_loss_bar = bar_i
        
        self.closed_trades.append(t)
        if t in self.trades:
            self.trades.remove(t)
    
    def _evaluate_entry(self, i: int, close: float, regime: str,
                        regime_risk: float, atr_v: float):
        """Score and potentially enter a trade."""
        # Simplified ensemble proxy - use PA + regime as signal direction
        ef = self.ind['ema_fast'][i]
        em_ = self.ind['ema_medium'][i]
        es = self.ind['ema_slow'][i]
        rsi_v = self.ind['rsi'][i]
        mh = self.ind['macd_hist'][i]
        
        # Determine direction from indicators (proxy for ensemble)
        bull_score = 0
        bear_score = 0
        
        if ef > em_ > es: bull_score += 10
        elif ef < em_ < es: bear_score += 10
        
        if 40 < rsi_v < 55: bull_score += 3
        elif 45 < rsi_v < 60: bear_score -= 3  # mild bearish bias slight
        if rsi_v > 70: bear_score += 3  # overbought = bearish
        if rsi_v < 30: bull_score += 3  # oversold = bullish
        
        if mh > 0: bull_score += 4
        elif mh < 0: bear_score += 4
        
        # Regime direction
        if 'UP' in regime: bull_score += 8
        elif 'DOWN' in regime: bear_score += 8
        
        direction = 1 if bull_score > bear_score else (-1 if bear_score > bull_score else 0)
        
        if direction == 0:
            return
        
        utc_hour = self.hourly[i] if i < len(self.hourly) else 12
        
        # Score entry
        score, breakdown = score_entry(regime, self.ind, i, utc_hour, 5, direction, regime_risk)
        
        # Threshold
        open_count = sum(1 for t in self.trades if t.exit_bar is None)
        threshold = self.cfg.entry_threshold if open_count == 0 else self.cfg.entry_threshold_2nd
        
        if score < threshold:
            return
        
        # ── Calculate SL/TP levels ──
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
        
        # ── Position sizing ──
        risk_pct = self._current_risk(i) * regime_risk
        eq = self._calc_equity(i)
        
        # Simplified lot: risk% of equity / SL distance
        # For backtest, use unit exposure
        volume = risk_pct / 0.50  # scale from base 50%
        volume = max(0.1, min(2.0, volume))  # clamp
        
        trade = Trade(
            bar_entry=i,
            direction=direction,
            entry_price=close,
            volume=volume,
            initial_volume=volume,
            sl=sl,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            trail_extreme=close,
        )
        self.trades.append(trade)
    
    def _run(self):
        for i in range(self.n):
            self._simulate_bar(i)
        
        # Close any remaining open trades at end
        last_close = self.ohlcv['close'][-1]
        for t in self.trades[:]:
            if t.exit_bar is None:
                self._close_trade(t, self.n - 1, last_close, "end_of_data")
    
    def results(self) -> dict:
        """Calculate comprehensive results."""
        eq_curve = np.array(self.equity_curve)
        start_eq = self.cfg.start_balance
        end_eq = eq_curve[-1] if len(eq_curve) > 0 else start_eq
        
        total_return = (end_eq - start_eq) / start_eq * 100
        
        # Trade stats
        wins = [t for t in self.closed_trades if t.pnl > 0]
        losses = [t for t in self.closed_trades if t.pnl < 0]
        be = [t for t in self.closed_trades if t.pnl == 0]
        
        total_trades = len(self.closed_trades)
        win_count = len(wins)
        loss_count = len(losses)
        winrate = win_count / total_trades * 100 if total_trades > 0 else 0
        
        avg_win = np.mean([t.pnl for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t.pnl for t in losses])) if losses else 0
        profit_factor = sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses)) if losses else float('inf')
        
        # Max drawdown
        peak = np.maximum.accumulate(eq_curve)
        dd = (peak - eq_curve) / peak * 100
        max_dd = np.max(dd)
        
        # Monthly returns
        if total_trades > 0:
            expectancy = (winrate / 100 * avg_win - (1 - winrate / 100) * avg_loss)
        else:
            expectancy = 0
        
        # Regime stats
        regime_counts = {}
        for r in self.regime_history:
            regime_counts[r] = regime_counts.get(r, 0) + 1
        
        total_bars = len(self.regime_history)
        regime_pct = {k: v / total_bars * 100 for k, v in regime_counts.items()}
        
        # Winrate by regime
        regime_wins = {}
        for t in self.closed_trades:
            regime_at_entry = self.regime_history[t.bar_entry] if t.bar_entry < len(self.regime_history) else 'UNKNOWN'
            if regime_at_entry not in regime_wins:
                regime_wins[regime_at_entry] = {'wins': 0, 'losses': 0, 'total': 0}
            regime_wins[regime_at_entry]['total'] += 1
            if t.pnl > 0:
                regime_wins[regime_at_entry]['wins'] += 1
            elif t.pnl < 0:
                regime_wins[regime_at_entry]['losses'] += 1
        
        # TP level stats
        tp_hits = {'TP1': 0, 'TP2': 0, 'TP3': 0, 'Runner': 0, 'SL': 0}
        for t in self.closed_trades:
            for sub in t.trades:
                if sub['type'] in tp_hits:
                    tp_hits[sub['type']] += 1
            if t.result == 'SL' or t.result == 'trail_SL':
                tp_hits['SL'] += 1
            if t.tp3_hit:
                tp_hits['Runner'] += 1
        
        return {
            'start_balance': start_eq,
            'end_balance': end_eq,
            'total_return_pct': total_return,
            'total_trades': total_trades,
            'win_count': win_count,
            'loss_count': loss_count,
            'be_count': len(be),
            'winrate': winrate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown_pct': max_dd,
            'expectancy': expectancy,
            'regime_distribution': regime_pct,
            'regime_performance': regime_wins,
            'tp_hits': tp_hits,
            'avg_trades_per_day': total_trades / max(self.n / 96, 1),  # 96 M15 bars per day
        }


# ─── Main ────────────────────────────────────────────────────
def main():
    cfg = Config()
    
    print("=" * 60)
    print("  GOLD TSUNAMI BACKTEST")
    print(f"  Symbol: {cfg.symbol}")
    print(f"  Starting Balance: {cfg.start_balance:,} IDR")
    print("=" * 60)
    
    # Connect MT5
    if not mt5.initialize():
        print(f"❌ MT5 init failed: {mt5.last_error()}")
        return
    
    acct = mt5.account_info()
    if acct:
        print(f"📍 Account: {acct.login} | Server: {acct.server}")
    
    # Select symbol
    mt5.symbol_select(cfg.symbol, True)
    
    # Fetch max available M15 data
    print("\n📥 Fetching M15 data...")
    rates = mt5.copy_rates_from_pos(cfg.symbol, mt5.TIMEFRAME_M15, 0, 15000)
    
    if rates is None or len(rates) < 200:
        print(f"❌ Not enough M15 data: {len(rates) if rates else 0} bars")
        mt5.shutdown()
        return
    
    df = pd.DataFrame(rates)
    print(f"   Got {len(df)} M15 bars")
    print(f"   Date range: {pd.to_datetime(df['time'].iloc[0], unit='s')} → "
          f"{pd.to_datetime(df['time'].iloc[-1], unit='s')}")
    
    mt5.shutdown()
    
    # Prepare data
    ohlcv = {
        'open': df['open'].values.astype(np.float64),
        'high': df['high'].values.astype(np.float64),
        'low': df['low'].values.astype(np.float64),
        'close': df['close'].values.astype(np.float64),
        'volume': df['tick_volume'].values.astype(np.float64),
    }
    
    hourly = pd.to_datetime(df['time'], unit='s').dt.hour.values
    
    # Run backtest
    print("\n⚙️  Running backtest...")
    bt = BacktestEngine(cfg, ohlcv, hourly)
    
    # Results
    r = bt.results()
    
    print("\n" + "=" * 60)
    print("  📊 BACKTEST RESULTS")
    print("=" * 60)
    
    eq_start = r['start_balance']
    eq_end = r['end_balance']
    
    print(f"\n💰 EQUITY:")
    print(f"   Start:        {eq_start:>15,.0f} IDR")
    print(f"   End:          {eq_end:>15,.0f} IDR")
    print(f"   Return:       {r['total_return_pct']:>14.2f}%")
    
    if eq_end > eq_start:
        mult = eq_end / eq_start
        print(f"   Multiplier:   {mult:>14.2f}x")
    
    print(f"\n📈 PERFORMANCE:")
    print(f"   Total Trades: {r['total_trades']:>5}")
    print(f"   Wins:         {r['win_count']:>5}  ({r['winrate']:.1f}%)")
    print(f"   Losses:       {r['loss_count']:>5}  ({100 - r['winrate']:.1f}%)")
    print(f"   BE:           {r['be_count']:>5}")
    
    if r['avg_win'] != 0 or r['avg_loss'] != 0:
        print(f"   Avg Win:      {r['avg_win']:>15,.0f} IDR")
        print(f"   Avg Loss:     {r['avg_loss']:>15,.0f} IDR")
        print(f"   Profit Factor:{r['profit_factor']:>14.2f}")
        print(f"   Expectancy:   {r['expectancy']:>15,.0f} IDR/trade")
    
    print(f"\n🔴 RISK:")
    print(f"   Max Drawdown: {r['max_drawdown_pct']:.2f}%")
    print(f"   Winrate:      {r['winrate']:.1f}%")
    
    print(f"\n🏁 EXIT BREAKDOWN:")
    for k, v in sorted(r['tp_hits'].items()):
        print(f"   {k}: {v}")
    
    print(f"\n🌡️  REGIME DISTRIBUTION:")
    for regime, pct in sorted(r['regime_distribution'].items(), key=lambda x: -x[1]):
        print(f"   {regime:20s}: {pct:5.1f}%")
    
    print(f"\n🏆 REGIME WINRATE:")
    for regime, stats in sorted(r['regime_performance'].items()):
        if stats['total'] > 0:
            wr = stats['wins'] / stats['total'] * 100
            print(f"   {regime:20s}: {wr:5.1f}%  ({stats['wins']}/{stats['total']})")
    
    print(f"\n📅 Trade frequency: {r['avg_trades_per_day']:.1f} trades/day")
    
    # Save detailed results
    results_file = "backtest_gold_tsunami_results.json"
    # Convert numpy types for JSON
    clean = {}
    for k, v in r.items():
        if isinstance(v, dict):
            clean[k] = {str(kk): float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                       for kk, vv in v.items()}
        elif isinstance(v, (np.floating, np.integer)):
            clean[k] = float(v)
        else:
            clean[k] = v
    
    with open(results_file, 'w') as f:
        json.dump(clean, f, indent=2)
    print(f"\n📁 Full results saved to: {results_file}")
    
    # Check if 10,000% achieved
    if r['total_return_pct'] >= 10000:
        print("\n✅🎯 10,000% TARGET ACHIEVED!")
    elif r['total_return_pct'] > 0:
        ratio = r['total_return_pct'] / 10000 * 100
        print(f"\n📊 {r['total_return_pct']:.1f}% of 10,000% target ({ratio:.1f}%)")
    
    return bt, r


if __name__ == "__main__":
    main()
