#!/usr/bin/env python
"""
telegram_reporter.py — Tails executions.jsonl and outputs new events as Telegram text.
Used by cron (no_agent=True) to deliver real-time execution reports.

Usage: python telegram_reporter.py
  Outputs new execution events since last run, then exits.
  State tracked in logs/.telegram_reporter_offset
"""
import os, sys, json, time
from pathlib import Path

BASE = Path(__file__).parent
LOG_DIR = BASE / "logs"
LOG_FILE = LOG_DIR / "executions.jsonl"
STATE_FILE = LOG_DIR / ".telegram_reporter_offset"

def get_offset():
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return int(f.read().strip())
    return 0

def save_offset(offset):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        f.write(str(offset))

def format_event(ev: dict) -> str:
    """Format an execution event as a Telegram message."""
    ts = ev.get("time", "?")
    action = ev.get("action", "?")
    direction = ev.get("direction", "?")
    ticket = ev.get("ticket", "?")
    price = ev.get("price", 0)
    lot = ev.get("lot", 0)
    pnl = ev.get("profit", 0)
    reason = ev.get("reason", "")
    balance = ev.get("balance", 0)

    if action == "OPEN":
        icon = "🟢" if direction == "BUY" else "🔴"
        sl = ev.get("sl", 0)
        tp = ev.get("tp", 0)
        return (
            f"┌─ {icon} **{action} {direction}** ─────────────\n"
            f"│ Ticket: `{ticket}`\n"
            f"│ Lot: {lot} | Price: ${price:.2f}\n"
            f"│ SL: ${sl:.2f} | TP: ${tp:.2f}\n"
            f"│ Reason: {reason}\n"
            f"└─ Balance: ${balance:,.2f}\n"
        )
    elif action == "MODIFY":
        icon = "📎"
        return (
            f"┌─ {icon} **{action}** ──────────────────\n"
            f"│ Ticket: `{ticket}`\n"
            f"│ SL: ${ev.get('sl', 0):.2f} | TP: ${ev.get('tp', 0):.2f}\n"
            f"│ Reason: {reason}\n"
            f"└───────────────────────────\n"
        )
    elif action == "CLOSE":
        if pnl >= 0:
            icon, label = "🟢 WIN", f"+${pnl:.2f}"
        else:
            icon, label = "🔴 LOSS", f"-${abs(pnl):.2f}"
        return (
            f"┌─ {icon} **{label}** ────────────\n"
            f"│ Ticket: `{ticket}` {direction}\n"
            f"│ Lot: {lot} | Close: ${price:.2f}\n"
            f"│ Reason: {reason}\n"
            f"└─ Balance: ${balance:,.2f}\n"
        )
    elif action == "STATUS":
        return (
            f"📊 **Status** — ${balance:,.2f} | PnL: {ev.get('daily_pnl', 0):+.2f}\n"
            f"└ Open: {ev.get('positions', 0)} | Ensemble: {ev.get('ensemble_bias', '?')}\n"
        )
    return json.dumps(ev, indent=1)

def main():
    if not LOG_FILE.exists():
        return  # silent — nothing to report

    offset = get_offset()
    file_size = os.path.getsize(LOG_FILE)

    if file_size <= offset:
        return  # no new data

    with open(LOG_FILE) as f:
        f.seek(offset)
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                msg = format_event(ev)
                print(msg)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"⚠ Parse error: {e}")

    save_offset(file_size)

if __name__ == "__main__":
    main()
