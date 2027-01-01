@echo off
rem Use the same standalone entry point as the CMake ecm_edwards_standalone target.
setlocal
set "ECM_TOOL_BASELINE=1"
call "%~dp0build_tool.bat" tools\bench\ecm_edwards_standalone.cpp src\cpu\stage1\edwards\scalar_edwards.cpp
exit /b %errorlevel%
