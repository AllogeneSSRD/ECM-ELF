param([string]$Build='build_dev/pm1_crt_square_probe', [string]$ModuleBuild='',
      [ValidatePattern('^sm_[0-9]+$')][string]$Arch='sm_89')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_ntt_probe.ps1')
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
$Build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
Initialize-EcmBuildDirectory $Build
$probeTemp = Join-Path $Build 'nvtmp'
New-Item -ItemType Directory -Path $probeTemp -Force | Out-Null
$savedTemp = $env:TEMP
$savedTmp = $env:TMP
try {
    # Keep NVCC's device-link intermediates out of redirected Windows temp paths.
    $env:TEMP = $probeTemp
    $env:TMP = $probeTemp
    Invoke-EcmNttProbeBuild -Repo $repo -Build $Build -Arch $Arch -ModuleBuild $ModuleBuild `
        -Source 'test/stage1/pm1_crt_square_probe.cu' -Name 'pm1_crt_square_probe' `
        -ExtraSources 'src/cuda/stage1/ntt/pm1_crt.cu'
} finally {
    $env:TEMP = $savedTemp
    $env:TMP = $savedTmp
}
