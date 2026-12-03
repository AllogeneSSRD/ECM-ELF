@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_local.ps1" -Component OpenCl %*
set "result=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %result%
