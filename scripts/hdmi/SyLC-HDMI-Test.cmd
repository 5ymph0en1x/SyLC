@echo off
setlocal
cd /d "%~dp0"
if not exist "SyLC_3D_Player.exe" exit /b 1
rem Test sessions start windowed. F keeps its normal meaning.
set "SYLC_HDMI_MANUAL=1"
start "" "SyLC_3D_Player.exe"
