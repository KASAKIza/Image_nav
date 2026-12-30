@echo off
setlocal
powershell.exe -NoProfile -File "%~dp0scripts\run_go2_docker.ps1" gui
if errorlevel 1 (
    echo Please make sure Docker Desktop and the go2-gs-nav:local image are ready.
    pause
    exit /b 1
)
