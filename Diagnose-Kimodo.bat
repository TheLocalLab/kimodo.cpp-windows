@echo off
REM One-click diagnose: system + GPU info, model files, two timed test generations with GPU memory peak.
REM Writes kimodo-diagnose-<date>.txt in this folder - send that file.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch-Kimodo.ps1" -Mode diagnose %*
echo.
pause
