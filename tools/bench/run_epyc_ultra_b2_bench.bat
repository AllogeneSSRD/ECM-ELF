@echo off
setlocal
cd /d "%~dp0"
echo ====================================================================
echo   ECM-ELF Ultra-B2 EDS-GW Benchmark & Validation Suite (Click-to-Run)
echo ====================================================================
echo.
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3 not found in PATH. Please install Python 3.9+ or run from a shell with Python.
    pause
    exit /b 1
)
python -B "%~dp0epyc_ultra_b2_bench.py" %*
set "rc=%ERRORLEVEL%"
echo.
if not "%rc%"=="0" (
    echo [ERROR] Benchmark finished with exit code %rc%.
) else (
    echo [OK] Benchmark finished. You can send back the generated summary.md file.
)
pause
exit /b %rc%
