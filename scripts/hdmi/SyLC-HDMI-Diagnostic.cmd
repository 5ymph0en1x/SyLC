@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\sylc_hdmi.exe" exit /b 1
set "report=SyLC-HDMI-%RANDOM%-%RANDOM%.txt"
if exist "%report%" exit /b 2
"runtime\sylc_hdmi.exe" --probe > "%report%" 2>&1
if errorlevel 1 echo Probe failed.>> "%report%"
"runtime\sylc_hdmi.exe" --selftest >> "%report%" 2>&1
if errorlevel 1 echo GPU test failed.>> "%report%"
type "%report%"
echo.
echo Diagnostic saved in %report%
pause
