"""
Auto Trade Noru — Run Script (Singleton)
Start the auto-trade engine with clean terminal output.
Enforces single-instance: on startup, finds & kills older instances of the same script.
"""

import sys
import os
import subprocess
import time

SCRIPT_NAME = os.path.basename(__file__)
LOCK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".run.pid")


def _find_older_instances():
    """Scan WMIC for other python processes running this script. Returns [(pid, creation_epoch)]."""
    my_pid = os.getpid()
    rivals = []
    try:
        result = subprocess.run(
            ["wmic", "process", "where", "name like '%python%'",
             "get", "ProcessId,CommandLine,CreationDate", "/format:csv"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split("\n"):
                if SCRIPT_NAME not in line:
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
    return rivals


def enforce_singleton():
    """Kill ALL other instances of this script — we are the newest."""
    my_pid = os.getpid()
    rivals = _find_older_instances()

    if not rivals:
        print(f"[SINGLETON] ✅ No other instance of {SCRIPT_NAME} — starting")
        with open(LOCK_FILE, "w") as f:
            f.write(str(my_pid))
        return

    print(f"[SINGLETON] ⚔️ Found {len(rivals)} older instance(s) — clearing them")
    for pid, epoch in rivals:
        try:
            print(f"[SINGLETON] 🔫 Killing PID {pid}...")
            subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                           capture_output=True, text=True, timeout=5)
            time.sleep(0.3)
        except Exception as e:
            print(f"[SINGLETON] ⚠️ Kill failed PID {pid}: {e}")

    with open(LOCK_FILE, "w") as f:
        f.write(str(my_pid))
    print(f"[SINGLETON] 🔐 PID {my_pid} now sole instance")


def cleanup_lock():
    """Remove our lock file on exit (only if we still own it)."""
    try:
        if os.path.exists(LOCK_FILE):
            with open(LOCK_FILE) as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(LOCK_FILE)
                    print("[SINGLETON] 🔓 Lock released")
    except Exception:
        pass


if __name__ == "__main__":
    enforce_singleton()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from auto_trade import AutoTradeNoru

    bot = AutoTradeNoru()
    try:
        bot.start()
    except KeyboardInterrupt:
        print("\nNoru Auto-Trade stopped by user.")
    except Exception as e:
        print(f"\nNoru Auto-Trade crashed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup_lock()
