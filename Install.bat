@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set "EW_EXIT=%errorlevel%"
if not "%EW_EXIT%"=="0" pause
exit /b %EW_EXIT%
