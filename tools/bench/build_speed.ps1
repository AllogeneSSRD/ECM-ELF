# Build + run the focused Edwards speed benchmark with a chosen MSVC flag set.
# Usage: powershell -File tools/bench/build_speed.ps1 -Flags "/O2" -Tag "O2" -Bits 991 -B1 1000000 -W 8 -Reps 3
param(
    [string]$Flags = "/O2",
    [ValidatePattern("^[a-zA-Z0-9_-]+$")][string]$Tag = "O2",
    [int]$Bits = 991,
    [long]$B1 = 1000000,
    [int]$W = 8,
    [int]$Reps = 3,
    [switch]$BuildOnly
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$previous = $env:ECM_TOOL_DIR, $env:ECM_TOOL_BASELINE, $env:_CL_
try {
    $tools = if ($env:ECM_TOOL_DIR) { $env:ECM_TOOL_DIR } else { Join-Path $root 'build_vs18\tools' }
    $env:ECM_TOOL_DIR = Join-Path $tools "speed_$Tag"
    $env:ECM_TOOL_BASELINE = '1'
    $env:_CL_ = "$env:_CL_ $Flags"
    & (Join-Path $root 'tools\build_tool.bat') 'tools\bench\ecm_edwards_speed.cpp' 'src\cpu\stage1\edwards\scalar_edwards.cpp'
    if ($LASTEXITCODE) { throw "Compile failed ($Tag, exit $LASTEXITCODE)" }
    if (!$BuildOnly) {
        & (Join-Path $env:ECM_TOOL_DIR 'ecm_edwards_speed.exe') $Bits $B1 $W $Reps
        if ($LASTEXITCODE) { throw "Benchmark failed ($Tag, exit $LASTEXITCODE)" }
    }
} finally {
    $env:ECM_TOOL_DIR, $env:ECM_TOOL_BASELINE, $env:_CL_ = $previous
}
