@echo off
title NORU Auto-Trade Engine
cd /d "C:\Users\syahd\auto-trade-noru"

echo ==========================================
echo   🔥 NORU AUTO-TRADE ENGINE
echo   Blackout Recovery — Startup Script
echo   %date% %time%
echo ==========================================

:: Kill any existing Noru Python processes to avoid duplicates
taskkill /f /fi "WINDOWTITLE eq python*Noru*" 2>nul
taskkill /f /im python.exe /fi "CPUNUMBER ge 0" 2>nul
timeout /t 2 /nobreak >nul

:: Start MT5 if not already running
tasklist /fi "IMAGENAME eq terminal64.exe" 2>nul | find /i "terminal64.exe" >nul
if %errorlevel% neq 0 (
    echo [MT5] Starting MetaTrader 5...
    start "" "C:\Program Files\MetaTrader 5\terminal64.exe"
    echo [MT5] Waiting 15 seconds for terminal to initialize...
    timeout /t 15 /nobreak >nul
) else (
    echo [MT5] Already running
)

:: Wait for Python engine to connect to MT5
echo [ENGINE] Starting Noru Auto-Trade...
echo [ENGINE] Auto-restart enabled — will restart on crash/blackout

:: Loop forever — restart on crash
:restart
echo.
echo [%date% %time%] Starting engine...
"C:\Users\syahd\AppData\Local\Programs\Python\Python312\python.exe" -u "run.py" >> live_trade.log 2>&1

echo [%date% %time%] ⚠ Engine stopped (exit code: %errorlevel%)
echo [%date% %time%] Restarting in 10 seconds...
timeout /t 10 /nobreak >nul
goto restart
