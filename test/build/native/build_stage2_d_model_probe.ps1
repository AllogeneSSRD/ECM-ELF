#Requires -Version 5.1
param([string]$Build='build_dev/build_cuda_cmake/d_model_probe',[ValidatePattern('^sm_[0-9]+$')][string]$Arch='sm_89',
      [ValidateSet('legacy','frozen-production')][string]$Profiles='legacy')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
if($Profiles -eq 'frozen-production') {
    . (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_ntt_probe.ps1')
    Invoke-EcmNttProbeBuild -Repo $repo -Build $Build -Arch $Arch -Source 'test/stage2/stage2_d_model_probe.cu' `
        -Name 'stage2_d_model_probe' -Defines @('ECM_STAGE2_FROZEN_PRODUCTION_PROFILES=1')
    exit 0
}
$vcvars=(Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\*\Auxiliary\Build\vcvars64.bat' -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
if(-not $vcvars){throw 'vcvars64.bat not found'}
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
Initialize-EcmBuildDirectory $Build
$exe=Join-Path $Build 'stage2_d_model_probe.exe'
$log=Join-Path $Build 'build.log'
$deps=@('test/stage2/stage2_d_model_probe.cu','tools/experiments/cuda/stage2_tree/legacy_d_model_profiles.h',
    'tools/experiments/cuda/ntt_variants/main.cu','tools/experiments/cuda/ntt_variants/ntt_coop_outer.cuh',
    'tools/experiments/cuda/ntt_variants/ntt_goldilocks_reduce.cuh','tools/experiments/cuda/ntt_variants/ntt_goldilocks_ptx.cuh','test/build/native/build_stage2_d_model_probe.ps1')
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_build_state.ps1')
$deps=@(Get-EcmSourceClosure $repo $deps @('include','third_party/gmp-zen3/dist/include'))+
    @('tools/build/internal/cuda_build_state.ps1')
$sourceHashes=[ordered]@{}
foreach($dep in $deps){$sourceHashes[$dep]=(Get-FileHash -LiteralPath $dep -Algorithm SHA256).Hash}
$line="call `"$vcvars`" >nul 2>&1 && nvcc -std=c++17 -O3 -arch=$Arch -I third_party/gmp-zen3/dist/include -Xcompiler /wd4819 test/stage2/stage2_d_model_probe.cu -L third_party/gmp-zen3/dist/lib -lgmp -o `"$exe`" > `"$log`" 2>&1"
$timer=[Diagnostics.Stopwatch]::StartNew()
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_timing.ps1')
$line=ConvertTo-EcmTimedNvccCommand $line $Build
& cmd.exe /c $line
if($LASTEXITCODE -ne 0){Get-Content $log -Tail 30;throw 'D model probe build failed'}
$timer.Stop()
foreach($dep in $deps){if((Get-FileHash -LiteralPath $dep -Algorithm SHA256).Hash -ne $sourceHashes[$dep]){throw "Source changed during build: $dep"}}
Copy-Item third_party/gmp-zen3/dist/bin/gmp-10.dll $Build -Force
$manifest=[ordered]@{exe=(Resolve-Path $exe).Path;sha256=(Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash;
    architecture=$Arch;build_seconds=$timer.Elapsed.TotalSeconds;sources=$sourceHashes}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $Build 'manifest.json')
Write-Host "built $exe"
