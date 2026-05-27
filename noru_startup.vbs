' Noru Watchdog Launcher — Runs silently (no console window)
' This VBS script starts the Python watchdog in the background

Dim shell
Set shell = CreateObject("WScript.Shell")

' Run the batch startup script (hides the console window initially)
' The batch file will auto-restart the engine on crash
shell.Run "C:\Users\syahd\auto-trade-noru\start_noru.bat", 0, False

Set shell = Nothing
