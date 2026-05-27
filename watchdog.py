"""
Noru Watchdog — Silent guardian that auto-restarts the engine on crash/startup
Runs in background, monitors engine process, restarts on failure.
For Windows startup — no console window, minimal footprint.
"""

import subprocess
import sys
import time
import os
import threading

ENGINE_SCRIPT = os.path.join(os.path.dirname(__file__), "run.py")
PYTHON = r"C:\Users\syahd\AppData\Local\Programs\Python\Python312\python.exe"
LOG_FILE = os.path.join(os.path.dirname(__file__), "watchdog.log")
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"


def log(msg: str):
    """Log with timestamp"""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def ensure_mt5_running():
    """Check if MT5 is running, start if not"""
    import ctypes

    # Simple check via tasklist
    try:
        result = subprocess.run(
            ["tasklist", "/fi", "IMAGENAME eq terminal64.exe"],
            capture_output=True, text=True, timeout=10
        )
        if "terminal64.exe" not in result.stdout:
            log("[MT5] Not running. Starting MetaTrader 5...")
            subprocess.Popen([MT5_PATH], shell=True)
            log("[MT5] Waiting 15s for terminal to initialize...")
            time.sleep(15)
            return True
        else:
            return True
    except Exception as e:
        log(f"[MT5] Check error: {e}")
        return False


def run_engine():
    """Run the engine and return exit code"""
    log("[ENGINE] Starting Noru Auto-Trade...")
    proc = subprocess.Popen(
        [PYTHON, "-u", ENGINE_SCRIPT],
        cwd=os.path.dirname(ENGINE_SCRIPT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if hasattr(subprocess, 'CREATE_NO_WINDOW') else 0,
    )
    # Wait for process
    stdout, _ = proc.communicate()
    exit_code = proc.returncode
    if stdout:
        # Log last few lines for debugging
        lines = stdout.decode("utf-8", errors="replace").strip().split("\n")
        for line in lines[-5:]:
            log(f"[ENGINE] {line.strip()}")
    return exit_code


def main():
    log("=" * 50)
    log("  NORU WATCHDOG — Started")
    log("=" * 50)

    consecutive_failures = 0

    while True:
        # Ensure MT5 is running before starting engine
        ensure_mt5_running()

        # Run engine (blocking)
        exit_code = run_engine()

        if exit_code == 0:
            log("[ENGINE] Clean exit (shutdown requested)")
            consecutive_failures = 0
        elif exit_code == -15 or exit_code == 143:  # SIGTERM
            log("[ENGINE] Terminated by signal")
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            log(f"[ENGINE] Crashed (exit: {exit_code}) — crash #{consecutive_failures}")

        # Wait before restart
        delay = min(consecutive_failures * 5, 60)  # Max 60s delay on repeated crashes
        log(f"[ENGINE] Restarting in {delay}s...")
        time.sleep(delay)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("[WATCHDOG] Stopped by user")
    except Exception as e:
        log(f"[WATCHDOG] Fatal: {e}")
        raise
