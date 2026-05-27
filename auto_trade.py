"""
Auto Trade Noru v2 — Ensemble GPU Edition
Orchestrates: strategy + 7-TF NHITS ensemble consensus → risk → execute → monitor
"""

import os
import time
import traceback
import pandas as pd
from datetime import datetime
from config import MONITOR, RISK, SCALP

from mt5_connector import MT5Connector
from strategy import StrategyEngine
from risk_manager import RiskManager
from executor import Executor
from ensemble_loader import EnsembleLoader


class AutoTradeNoru:
    def __init__(self):
        self.connector = MT5Connector()
        self.strategy = StrategyEngine()
        self.risk = RiskManager()
        self.executor = Executor(self.connector)

        self.is_running = False
        self.cycle_count = 0
        self.peak_balance = 0
        self.start_balance = 0
        self.trade_log = []

        # Scalp tracking
        self.scalp_last_time = {"BUY": 0, "SELL": 0}
        self.scalp_streak = {"BUY": 0, "SELL": 0}

        # Ensemble forecast loader (replaces dual NHITS)
        self.ensemble = None

        # Retrain throttle (max once per 6h)
        self._last_retrain_time = 0

    # ── Ensemble Forecast Engine ──────────────────
    def _init_nhits(self):
        """Initialize ensemble forecast loader (loads pre-computed ensemble results)."""
        print("[ENSEMBLE] Loading pre-computed ensemble forecasts...")
        try:
            self.ensemble = EnsembleLoader()
            if self.ensemble.ready:
                print(f"[ENSEMBLE] ✅ Loaded {len(self.ensemble.data)} TF forecasts")
                print(self.ensemble.report())
            else:
                print("[ENSEMBLE] ℹ Ensemble results not ready — run _ensemble_train.py first")
        except Exception as e:
            print(f"[ENSEMBLE] ⚠ Load error: {e}")
            self.ensemble = None

    def _get_consensus(self, price: float) -> dict:
        """Get weighted multi-TF ensemble consensus.

        Loads pre-computed ensemble results — no live inference needed.
        Returns same schema as before for backward compatibility.
        """
        tf_conf_threshold = 0.5  # minimum confidence per TF to count

        if not self.ensemble or not self.ensemble.ready:
            return {
                "signal": "NONE",
                "confidence": 0.0,
                "tp_price": price,
                "forecast_change_pct": 0.0,
                "details": {},
            }

        # Refresh if stale
        self.ensemble.refresh(max_age_minutes=30)

        # Build per-TF signal summary logged
        signals = {}
        for tf in self.ensemble.TF_ORDER:
            d = self.ensemble.get_tf_signal(tf)
            if d:
                sig = d.get("signal", "NEUTRAL")
                conf = d.get("confidence", 0)
                chg = d.get("change_pct", 0)
                signals[tf] = {"signal": sig, "confidence": conf, "change_pct": chg}
                if sig != "NEUTRAL":
                    arrow = "🟢" if sig == "BUY" else "🔴"
                    print(f"  🧠 {tf}: {arrow} {sig} (conf={conf}) | Δ={chg:+.2f}%")
                else:
                    print(f"  🧠 {tf}: ⚪ neutral (Δ={chg:+.2f}%)")

        # Get weighted consensus
        result = self.ensemble.get_consensus(price)

        # Log final
        if result["signal"] != "NONE":
            buy_sell_pct = result["details"]["ensemble"]
            print(f"  🧠 Weighted: {result['signal']} "
                  f"(BUY={buy_sell_pct['buy_weight']:.1f} SELL={buy_sell_pct['sell_weight']:.1f}) "
                  f"conf={result['confidence']}")
        else:
            print(f"  🧠 Consensus: NEUTRAL — no dominant signal")

        return result

    def _retrain_nhits(self):
        """Trigger ensemble retraining (max once per 6 hours)."""
        # Throttle: skip if retrained less than 6h ago
        RETRAIN_COOLDOWN = 6 * 3600  # 6 hours in seconds
        if time.time() - self._last_retrain_time < RETRAIN_COOLDOWN:
            return

        import subprocess
        import os

        script = os.path.join(os.path.dirname(__file__), "scripts", "_ensemble_train.py")
        if not os.path.exists(script):
            print("[ENSEMBLE] ⚠ _ensemble_train.py not found — can't retrain")
            return

        print(f"[ENSEMBLE] 🚀 Retraining bg (28 models) — last was {max(0, int((time.time() - self._last_retrain_time)/3600))}h ago...")
        self._last_retrain_time = time.time()
        subprocess.Popen(  # non-blocking
            ["python", "-u", script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        print("[ENSEMBLE] ✅ Retrain launched in background — old forecasts still active")

    # ── PID Lock (anti double-instance) ─────
    def _lock_pid(self):
        """WMIC-based singleton: find & kill older instances running auto_trade.py OR run.py."""
        import subprocess
        my_pid = os.getpid()
        lock_path = os.path.join(os.path.dirname(__file__), ".noru.pid")
        self._lock_path = lock_path
        targets = ("auto_trade.py", "run.py")

        # Scan WMIC for rival python processes running the same entry scripts
        rivals = []
        try:
            result = subprocess.run(
                ["wmic", "process", "where", "name like '%python%'",
                 "get", "ProcessId,CommandLine,CreationDate", "/format:csv"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0:
                for line in result.stdout.strip().split("\n"):
                    if not any(t in line for t in targets):
                        continue
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        try:
                            pid = int(parts[2])
                            if pid == my_pid:
                                continue
                            cd = parts[3]
                            epoch = int(cd[:14]) if cd and len(cd) >= 14 else 0
                            rivals.append((pid, epoch))
                        except (ValueError, IndexError):
                            pass
        except Exception:
            pass

        if rivals:
            print(f"[LOCK] ⚔️ Found {len(rivals)} other instance(s) — clearing them")
            for pid, epoch in sorted(rivals, key=lambda x: x[1]):
                try:
                    print(f"[LOCK] 🔫 Killing PID {pid}...")
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                                   capture_output=True, text=True, timeout=5)
                    time.sleep(0.3)
                except Exception as e:
                    print(f"[LOCK] ⚠️ Kill failed PID {pid}: {e}")

        # Write our PID
        with open(lock_path, "w") as f:
            f.write(str(my_pid))
        print(f"[LOCK] 🔐 PID {my_pid} sole instance — locked")

    def _unlock_pid(self):
        """Remove PID lock on exit."""
        try:
            if os.path.exists(self._lock_path):
                with open(self._lock_path) as f:
                    if f.read().strip() == str(os.getpid()):
                        os.remove(self._lock_path)
                        print("[LOCK] 🔓 Lock released")
        except Exception:
            pass

    # ── Core Loop ──────────────────────────
    def start(self):
        print("=" * 60)
        print("  ╔══════════════════════════════════════╗")
        print("  ║   🔥 NORU v2 — ENSEMBLE GPU        ║")
        print("  ║   XAUUSD | HFMarketsGlobal-Demo     ║")
        print("  ╚══════════════════════════════════════╝")
        print("=" * 60)

        # PID lock — prevent multiple instances
        self._lock_pid()

        if not self.connector.connect():
            print("[FATAL] Cannot connect to MT5. Exiting.")
            return

        acc = self.connector.get_account_info()
        self.start_balance = acc.get("balance", 0)
        self.peak_balance = self.start_balance
        self.risk.peak_equity = acc.get("equity", 0)
        self.risk.initial_balance = self.start_balance

        print(f"📊 STARTING BALANCE: ${self.start_balance:.2f}")
        print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S WIB')}")
        print(f"⏱ Check interval: {MONITOR['check_interval_seconds']}s")
        print(f"💰 Risk per trade: {RISK['risk_per_trade_pct']}%")
        print(f"🔢 Max positions: {RISK['max_open_positions']}")
        print("=" * 60)

        # Initialize ensemble loader
        self._init_nhits()

        self.is_running = True

        try:
            while self.is_running:
                try:
                    self._tick()
                except Exception as tick_e:
                    print(f"\n[⚠ TICK ERROR] {tick_e}")
                    traceback.print_exc()
                    print("[RECOVERY] Continuing in 15s...")
                    time.sleep(8)  # initial connection wait
                self.cycle_count += 1
                time.sleep(MONITOR["check_interval_seconds"])

        except KeyboardInterrupt:
            print("\n[STOP] Received interrupt")
        except Exception as e:
            print(f"\n[FATAL] {e}")
            traceback.print_exc()
        finally:
            self._shutdown()
            self._unlock_pid()

    def stop(self):
        self.is_running = False
        print("[STOP] Stop signal received")
        self._print_summary()

    def _tick(self):
        print(f"\n{'─' * 50}")
        print(f"[TICK {self.cycle_count}] {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'─' * 50}")

        # 1. Connection
        if not self.connector.ensure_connection():
            print("[TICK] ❌ MT5 disconnected. Attempting reconnect...")
            time.sleep(5)
            return

        # 2. Account info
        account = self.connector.get_account_info()
        if not account:
            return
        print(f"📊 Balance: ${account['balance']:.2f} | Equity: ${account['equity']:.2f}")

        if account["balance"] > self.peak_balance:
            self.peak_balance = account["balance"]

        # 3. Drawdown check
        if not self.risk.check_drawdown(account):
            print("⛔ MAX DRAWDOWN — stopping!")
            self.is_running = False
            return

        # 4. Daily loss check
        today_pnl = self.connector.get_today_pnl()
        print(f"📅 Today PnL: ${today_pnl:.2f}")
        if not self.risk.check_daily_loss(today_pnl, account["equity"]):
            print("⛔ DAILY LOSS LIMIT — pausing until tomorrow")
            return

        # 5. Positions
        positions = self.connector.get_positions()
        print(f"📌 Open positions: {len(positions)}")

        # Detect closed positions (ticket disappeared between ticks)
        current_tickets = {p["ticket"] for p in positions}
        if hasattr(self, "_last_tickets") and self._last_tickets:
            closed = self._last_tickets - current_tickets
            for ticket in closed:
                self._log_execution("CLOSE", ticket=int(ticket),
                                    direction="?", price=0, lot=0,
                                    profit=0, reason="position_closed",
                                    balance=account.get("balance", 0))
        self._last_tickets = current_tickets

        # 5b. Ensemble retrain
        self._retrain_nhits()

        # 6. Manage trailing
        if positions:
            self._manage_positions(positions, account)

        # 7. Entry evaluation
        if len(positions) < RISK["max_open_positions"]:
            existing_dirs = [p["type"] for p in positions]
            self._evaluate_entry(account, existing_dirs)
        else:
            print("⏸ Max positions — no new entries")

    # ── Strategy helpers ───────────────────
    def _compute_adx(self, df: pd.DataFrame, period: int = 14) -> tuple:
        if df.empty or len(df) < period + 1:
            return (20.0, 50.0, 50.0)
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low, (high - prev_close).abs(), (low - prev_close).abs()
        ], axis=1).max(axis=1)
        up_move, down_move = high.diff(), low.diff()
        plus_dm = pd.Series(0.0, index=df.index)
        minus_dm = pd.Series(0.0, index=df.index)
        plus_dm[(up_move > down_move) & (up_move > 0)] = up_move
        minus_dm[(down_move > up_move) & (down_move > 0)] = down_move

        def wilder(series, p):
            s = series.copy()
            for i in range(1, len(s)):
                s.iloc[i] = s.iloc[i-1] - (s.iloc[i-1] / p) + series.iloc[i]
            return s

        tr_s = wilder(tr, period)
        pdm_s = wilder(plus_dm, period)
        mdm_s = wilder(minus_dm, period)
        pdi = 100 * pdm_s / tr_s.replace(0, 0.001)
        mdi = 100 * mdm_s / tr_s.replace(0, 0.001)
        dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, 0.001)
        adx = wilder(dx, period)
        return (adx.iloc[-1], pdi.iloc[-1], mdi.iloc[-1])

    def _check_scalp_conditions(self, signal: dict, df_h1: pd.DataFrame, h1_trend: str) -> bool:
        if not SCALP["enabled"]:
            return False
        direction = signal["direction"]
        if direction != h1_trend:
            print(f"⏭ Scalp {direction} — H1 trend is {h1_trend}, must follow trend")
            return False

        adx, pdi, mdi = self._compute_adx(df_h1, SCALP["adx_period"])
        print(f"🔎 Scalp ADX: {adx:.1f} [{SCALP['adx_min']}..{SCALP['adx_max']}]", end="")
        if adx < SCALP["adx_min"] or adx > SCALP["adx_max"]:
            print(f" → skip")
            return False
        print(f" ✓")

        now = time.time()
        last = self.scalp_last_time.get(direction, 0)
        cd = SCALP["loss_cooldown_minutes"] * 60
        if now - last < cd:
            print(f"⏭ Scalp {direction} cooldown {int(cd-(now-last))}s")
            return False

        streak = self.scalp_streak.get(direction, 0)
        if streak > 0 and (now - self.scalp_last_time.get(direction, 0)) > 21600:
            self.scalp_streak[direction] = 0
            streak = 0
        if streak >= SCALP["consecutive_loss_limit"]:
            print(f"⏭ Scalp {direction} streak {streak} ≥ max — skip")
            return False

        sr = signal.get("support_resistance", {})
        price = signal["entry_price"]
        conds = []
        if direction == "BUY":
            if pdi > mdi:
                conds.append(f"+DI {pdi:.0f} > -DI {mdi:.0f}")
            if sr.get("nearest_support"):
                dist = (price - sr["nearest_support"]) / price * 100
                if 0 < dist < 0.15:
                    conds.append(f"At support ${sr['nearest_support']:.1f}")
        else:
            if mdi > pdi:
                conds.append(f"-DI {mdi:.0f} > +DI {pdi:.0f}")
            if sr.get("nearest_resistance"):
                dist = (sr["nearest_resistance"] - price) / price * 100
                if 0 < dist < 0.15:
                    conds.append(f"At resistance ${sr['nearest_resistance']:.1f}")
        if len(conds) >= 2 and any("At" in c for c in conds):
            print(f"🔎 Scalp confirmed: {' | '.join(conds)}")
            return True
        print(f"⏭ Not overextended — skip {direction} counter")
        return False

    # ── Entry Logic ────────────────────────
    def _evaluate_entry(self, account: dict, existing_dirs: list = None):
        print("🔍 Scanning for entry signals...")

        df_d1 = self.connector.get_rates("D1", count=50)
        df_h1 = self.connector.get_rates("H1", count=72)
        df_m15 = self.connector.get_rates("M15", count=30)

        if df_h1.empty:
            print("⚠ No H1 data")
            return

        entry_price = df_h1["close"].iloc[-1]

        # ── ENSEMBLE IS THE PRIMARY DIRECTION DECIDER ──
        has_ensemble = self.ensemble and self.ensemble.ready
        consensus = self._get_consensus(entry_price) if has_ensemble else None

        direction = "NONE"
        conf = 0
        reason = ""

        if consensus and consensus["signal"] != "NONE":
            # Ensemble has clear direction — use it
            direction = consensus["signal"]
            conf = consensus["confidence"]
            reason = f"Ensemble {direction} (conf={conf:.0%})"
            # Print TF breakdown
            print(f"🧠 Ensemble says: {direction} ({conf:.1%} confidence)")
            if consensus.get("details") and "ensemble" in consensus["details"]:
                for tf, sig in consensus["details"]["ensemble"].get("tf_signals", {}).items():
                    print(f"   {tf}: {sig}")
        else:
            # No ensemble — fallback to strategy but be very strict
            signal = self.strategy.analyze(df_d1, df_h1, df_m15)
            print(f"📡 Strategy fallback: {signal['signal']} ({signal['confidence']})")
            if signal["signal"] == "NONE":
                return
            # Only allow if confidence > 0.7
            if signal["confidence"] < 0.7:
                print(f"⏭ Strategy conf too low ({signal['confidence']}) — skip")
                return
            direction = signal["signal"]
            conf = signal["confidence"]
            reason = signal["reason"]

        if direction == "NONE":
            print("⏭ No direction — skip")
            return

        # ── Direction check vs existing positions ──
        if existing_dirs:
            if direction in existing_dirs:
                opposite = "SELL" if direction == "BUY" else "BUY"
                print(f"⏭ Already in {direction} — waiting for {opposite}")
                return

        # ── Minimum confidence threshold ──
        MIN_CONF = 0.40  # 40% minimum
        if conf < MIN_CONF:
            print(f"⏭ Conf {conf:.0%} < minimum {MIN_CONF:.0%} — skip")
            return

        # ── Get SL/TP from ATR ──
        atr = 10
        if len(df_h1) >= 14:
            hl = df_h1["high"] - df_h1["low"]
            hc = abs(df_h1["high"] - df_h1["close"].shift())
            lc = abs(df_h1["low"] - df_h1["close"].shift())
            tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
            atr = tr.rolling(14).mean().iloc[-1]

        # Conservative SL/TP
        sl_mult = 1.5  # tighter SL
        tp_mult = 2.5  # wider TP

        if direction == "BUY":
            sl = round(entry_price - atr * sl_mult, 2)
            tp = round(entry_price + atr * tp_mult, 2)
        else:
            sl = round(entry_price + atr * sl_mult, 2)
            tp = round(entry_price - atr * tp_mult, 2)

        # ── Ensemble-based TP (primary) ──
        if consensus and consensus.get("tp_price") and consensus["signal"] == direction:
            ensemble_tp = consensus["tp_price"]
            if direction == "BUY" and ensemble_tp > entry_price:
                tp = ensemble_tp
                # Ensure min 2:1 RR vs SL
                min_tp = entry_price + abs(entry_price - sl) * 2
                if tp < min_tp:
                    tp = round(min_tp, 2)
                    print(f"  📐 TP raised to min RR: ${tp:.2f}")
                print(f"  🎯 Ensemble TP: ${tp:.2f}")
            elif direction == "SELL" and ensemble_tp < entry_price:
                tp = ensemble_tp
                min_tp = entry_price - abs(entry_price - sl) * 2
                if tp > min_tp:
                    tp = round(min_tp, 2)
                    print(f"  📐 TP raised to min RR: ${tp:.2f}")
                print(f"  🎯 Ensemble TP: ${tp:.2f}")

        # ── Lot sizing (CONSERVATIVE) ──
        risk_per_trade = RISK.get("risk_per_trade", 0.5)  # 50%
        max_risk_amount = account["equity"] * risk_per_trade
        sl_distance = abs(entry_price - sl)
        # Account currency is IDR — compute in min lots
        base_lot = max(round(max_risk_amount / (sl_distance * 100), 2), 0.01)

        # Ensemble confidence boost (capped!)
        boost = 1.0
        if consensus:
            boost = min(1.0 + (conf - 0.5) * 2.0, 1.5)  # 1.0x to 1.5x max
        lot = round(base_lot * boost, 2)
        lot = min(lot, RISK.get("lot_max", 0.1))  # hard cap

        risk_amount = lot * sl_distance * 100
        risk_pct = risk_amount / account["equity"] * 100

        print(f"\n{'─' * 40}")
        print(f"{'🎯' if direction == 'BUY' else '🔻'} ENTRY: {direction}")
        print(f"   Entry: ${entry_price:.2f} | SL: ${sl:.2f} | TP: ${tp:.2f}")
        print(f"   Lot: {lot} (base: {base_lot}, boost: {boost:.2f}x)")
        print(f"   Risk: ${risk_amount:.2f} ({risk_pct:.2f}%)")
        print(f"   Reason: {reason}")

        # ── Execute ──
        result = self.executor.market_order(
            direction=direction,
            lot=lot,
            sl=sl,
            tp=tp,
            comment=f"Ensemble {direction} {conf:.0%}",
        )

        if result["success"]:
            entry = {
                "time": datetime.now().isoformat(),
                "direction": direction,
                "entry": entry_price,
                "sl": sl,
                "tp": tp,
                "lot": lot,
                "confidence": conf,
                "ensemble_conf": conf,
                "reason": reason,
                "ticket": result["ticket"],
                "balance": account["balance"],
                "type": "MAIN",
            }
            self.trade_log.append(entry)
            self._log_execution("OPEN", direction=direction, ticket=result["ticket"],
                                price=entry_price, lot=lot, sl=sl, tp=tp,
                                reason=reason, balance=account["balance"])
            print(f"\n✅ ORDER EXECUTED! Ticket: {result['ticket']}")
        else:
            print(f"\n❌ Order failed: {result['message']}")

    def _log_execution(self, action: str, **kwargs):
        """Write execution event to JSON lines log (consumed by telegram_reporter.py)."""
        import json
        ev = {"time": datetime.now().isoformat(), "action": action}
        ev.update(kwargs)
        log_dir = os.path.join(os.path.dirname(__file__), "logs")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "executions.jsonl"), "a") as f:
            f.write(json.dumps(ev) + "\n")

    # ── Position Management ────────────────
    def _manage_positions(self, positions: list, account: dict):
        current_data = self.connector.get_symbol_info()
        if not current_data:
            return
        current_price = current_data["bid"]

        df_h1 = self.connector.get_rates("H1", count=20)
        atr_h1 = 10
        if not df_h1.empty and len(df_h1) >= 14:
            hl = df_h1["high"] - df_h1["low"]
            hc = abs(df_h1["high"] - df_h1["close"].shift())
            lc = abs(df_h1["low"] - df_h1["close"].shift())
            tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
            atr_h1 = tr.rolling(14).mean().iloc[-1]

        for pos in positions:
            profit = pos.get("profit", 0)
            pct = profit / self.start_balance * 100 if self.start_balance > 0 else 0

            # Standard trailing
            try:
                new_sl = self.risk.get_trailing_stop(pos, current_price, atr_h1)
                if new_sl and new_sl != pos.get("sl", 0):
                    self.executor.modify_position(pos["ticket"], sl=new_sl)
                    self._log_execution("MODIFY", ticket=pos["ticket"], direction=pos["type"],
                                        sl=new_sl, tp=pos.get("tp", 0), reason="trailing")
                    print(f"📍 Trail {pos['ticket']}: SL → {new_sl:.2f}")
            except Exception as e:
                print(f"⚠ Trailing error: {e}")

            # Ensemble-based dynamic TP update (extend TP if forecast suggests further move)
            try:
                if profit > 0 and self.ensemble and self.ensemble.ready:
                    # Use H4 ensemble forecast for position-direction alignment
                    tf_check = "H4"
                    m5_data = self.ensemble.get_tf_signal(tf_check)
                    if m5_data and m5_data.get("signal") == pos["type"]:
                        cur_tp = pos.get("tp", 0)
                        avg_fc_list = m5_data.get("avg_forecast", [])
                        avg_fc = avg_fc_list[-1] if isinstance(avg_fc_list, list) and avg_fc_list else 0
                        if avg_fc > 0:
                            if pos["type"] == "BUY" and avg_fc > current_price:
                                new_tp = round(max(avg_fc, cur_tp), 2) if cur_tp else round(avg_fc, 2)
                                if new_tp > cur_tp:
                                    new_sl_val = new_sl if (new_sl and new_sl != pos.get("sl", 0)) else pos.get("sl", 0)
                                    self.executor.modify_position(pos["ticket"], sl=new_sl_val, tp=new_tp)
                                    self._log_execution("MODIFY", ticket=pos["ticket"], direction=pos["type"],
                                                        sl=new_sl_val, tp=new_tp, reason="tp_update")
                                    print(f"📈 Ensemble TP update {pos['ticket']}: TP → {new_tp:.2f}")
                            elif pos["type"] == "SELL" and avg_fc < current_price:
                                new_tp = round(min(avg_fc, cur_tp), 2) if cur_tp else round(avg_fc, 2)
                                if 0 < new_tp < cur_tp:
                                    new_sl_val = new_sl if (new_sl and new_sl != pos.get("sl", 0)) else pos.get("sl", 0)
                                    self.executor.modify_position(pos["ticket"], sl=new_sl_val, tp=new_tp)
                                    self._log_execution("MODIFY", ticket=pos["ticket"], direction=pos["type"],
                                                        sl=new_sl_val, tp=new_tp, reason="tp_update")
                                    print(f"📈 Ensemble TP update {pos['ticket']}: TP → {new_tp:.2f}")
            except Exception as e:
                print(f"⚠ Ensemble TP update error: {e}")

            # ── Early exit: opposing weight too strong ──
            try:
                if self.ensemble and self.ensemble.ready and profit < 0:
                    consensus = self.ensemble.get_consensus(current_price)
                    if consensus.get("details"):
                        buy_w = consensus["details"]["ensemble"]["buy_weight"]
                        sell_w = consensus["details"]["ensemble"]["sell_weight"]
                        total = buy_w + sell_w
                        if total > 0:
                            if pos["type"] == "BUY":
                                opp_ratio = sell_w / total
                                if opp_ratio > 0.30:
                                    print(f"⚠ Early exit: SELL weight {opp_ratio:.0%} > 30% — closing BUY")
                                    self.executor.close_position(pos["ticket"])
                                    self._log_execution("CLOSE", ticket=pos["ticket"],
                                                        direction=pos["type"], reason="early_exit_high_opposition")
                                    continue
                            elif pos["type"] == "SELL":
                                opp_ratio = buy_w / total
                                if opp_ratio > 0.30:
                                    print(f"⚠ Early exit: BUY weight {opp_ratio:.0%} > 30% — closing SELL")
                                    self.executor.close_position(pos["ticket"])
                                    self._log_execution("CLOSE", ticket=pos["ticket"],
                                                        direction=pos["type"], reason="early_exit_high_opposition")
                                    continue
            except Exception as e:
                print(f"⚠ Early exit check error: {e}")

            status = "🟢" if profit >= 0 else "🔴"
            print(f"   {status} #{pos['ticket']} {pos['type']} {pos['volume']} lot | PnL: ${profit:.2f} ({pct:.2f}%)")

    # ── Shutdown ───────────────────────────
    def _shutdown(self):
        print("\n" + "=" * 60)
        print("  SHUTTING DOWN NORU v2")
        print("=" * 60)
        self.connector.disconnect()
        self._print_summary()

    def _print_summary(self):
        print("\n" + "=" * 60)
        print("  📊 SESSION SUMMARY")
        print("=" * 60)
        print(f"  Cycles: {self.cycle_count}")
        print(f"  Trades: {len(self.trade_log)}")
        if self.start_balance > 0:
            acc = self.connector.get_account_info()
            bal = acc.get("balance", 0) if acc else 0
            pnl = bal - self.start_balance
            pnl_pct = (pnl / self.start_balance) * 100
            print(f"  Start: ${self.start_balance:.2f}")
            print(f"  Now:   ${bal:.2f}")
            print(f"  P&L:   ${pnl:.2f} ({pnl_pct:.2f}%)")
            print(f"  Peak:  ${self.peak_balance:.2f}")
        if self.trade_log:
            print(f"\n  📋 Recent Trades:")
            for t in self.trade_log[-5:]:
                print(f"    {t['time'][:19]} | {t['direction']} {t['lot']} lot | ${t['entry']:.2f}")
        print("=" * 60)


if __name__ == "__main__":
    bot = AutoTradeNoru()
    bot.start()
