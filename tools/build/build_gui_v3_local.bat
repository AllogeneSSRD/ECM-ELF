@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_local.ps1" -Component GuiV3 %*
set "result=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %result%
