param(
    [string]$Build = 'data/experiments/prpll_m31m61_probe/build_native',
    [string]$Toolkit = '',
    [string]$VcVars = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_toolchain.ps1')
$Build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
Initialize-EcmBuildDirectory $Build
$cuda = Resolve-EcmCudaToolkit 'sm_89' $Toolkit
$vc = Resolve-EcmVcEnvironment $cuda $VcVars
$source = Join-Path $repo 'tools/experiments/cuda/prpll_m31m61_native_probe.cpp'
$command = Join-Path $Build 'build.cmd'
$exe = Join-Path $Build 'prpll_m31m61_native_probe.exe'
$log = Join-Path $Build 'build.log'
@(
    '@echo off'
    $vc.Setup
    'if errorlevel 1 exit /b 1'
    ('cl.exe /nologo /std:c++20 /utf-8 /EHsc /O2 /W4 /MT /I"{0}\include" "{1}" "{0}\lib\x64\cuda.lib" /Fe:"{2}"' -f $cuda.Root, $source, $exe)
) | Set-Content -LiteralPath $command -Encoding ASCII
Push-Location $Build
try {
    & cmd.exe /d /c build.cmd *> $log
    if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath $log -Tail 30; throw '3161 native probe build failed' }
} finally {
    Pop-Location
}
[ordered]@{
    binary = $exe
    sha256 = (Get-FileHash -LiteralPath $exe).Hash.ToLowerInvariant()
    source_sha256 = (Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()
    toolkit = $cuda.Root
    toolset = $vc.Version
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Build 'manifest.json') -Encoding UTF8
Write-Output $exe
