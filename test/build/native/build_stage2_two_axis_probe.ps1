param([string]$Build='build_dev/stage2_two_axis_probe', [string]$ModuleBuild='',
      [string]$Arch='sm_89')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_ntt_probe.ps1')
Invoke-EcmNttProbeBuild -Repo $repo -Build $Build -Arch $Arch -ModuleBuild $ModuleBuild `
    -Source 'test/stage2/stage2_two_axis_probe.cu' -Name 'stage2_two_axis_probe' `
    -ExtraSources 'src/cuda/stage2/device/two_axis.cu'
