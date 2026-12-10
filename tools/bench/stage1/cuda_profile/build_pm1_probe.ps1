param(
    [Parameter(Mandatory=$true)][string]$Build,
    [string]$CudaRoot = '',
    [string]$VcVars = ''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
. (Join-Path $repo 'tools/build/internal/cuda_toolchain.ps1')
$cuda = Resolve-EcmCudaToolkit '89' $CudaRoot
$vc = Resolve-EcmVcEnvironment $cuda $VcVars
$out = New-Item -ItemType Directory -Path $Build -Force
if (Test-Path -LiteralPath (Join-Path $out.FullName 'pm1_probe.exe')) { throw "Probe already exists in $Build" }
Set-Content -LiteralPath (Join-Path $out.FullName '.gitignore') -Value '*' -Encoding Ascii
foreach ($path in @($repo,$cuda.Root,$vc.VcVars,$PSScriptRoot,$out.FullName)) {
    if ($path -match '["%\r\n]') { throw "Unsupported cmd path: $path" }
}
$lines = @('@echo off', $vc.Setup, 'if errorlevel 1 exit /b 1',
    ('cl.exe /nologo /std:c++20 /utf-8 /EHsc /O2 /MT /I"{0}" /I"{1}/include" "{2}/pm1_probe.cpp" "{1}/lib/x64/cuda.lib" /Fe:pm1_probe.exe' -f $repo,$cuda.Root,$PSScriptRoot))
Set-Content -LiteralPath (Join-Path $out.FullName 'build.cmd') -Value $lines -Encoding Ascii
Push-Location -LiteralPath $out.FullName
try {
    & cmd.exe /d /c build.cmd
    if ($LASTEXITCODE -ne 0) { throw "PRPLL probe build failed ($LASTEXITCODE)" }
} finally { Pop-Location }
