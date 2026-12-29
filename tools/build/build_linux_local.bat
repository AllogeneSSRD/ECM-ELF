@echo off
setlocal EnableExtensions DisableDelayedExpansion
for %%I in ("%~dp0..\..") do set "repo=%%~fI"
if defined ECM_WSL_DISTRO (
    wsl.exe --distribution "%ECM_WSL_DISTRO%" --cd "%repo%" --exec bash tools/build/build_linux_local.sh %*
) else (
    wsl.exe --cd "%repo%" --exec bash tools/build/build_linux_local.sh %*
)
set "result=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %result%
