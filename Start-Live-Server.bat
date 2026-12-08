@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" (
    if exist "%~dp0EveryweebTray.exe" (
        start "" "%~dp0EveryweebTray.exe"
        exit /b 0
    )
)
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Virtual environment not found. Run Install.bat or setup.ps1 first.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 -u -m app.server --preload-models %*
set "EW_EXIT=%errorlevel%"
if not "%EW_EXIT%"=="0" pause
exit /b %EW_EXIT%
