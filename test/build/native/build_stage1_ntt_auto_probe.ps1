param([string]$Build='build_dev/stage1_ntt_auto_probe', [string]$ModuleBuild='',
      [string]$Arch='sm_89')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_ntt_probe.ps1')
Invoke-EcmNttProbeBuild -Repo $repo -Build $Build -Arch $Arch -ModuleBuild $ModuleBuild `
    -Source 'test/stage1/stage1_ntt_auto_probe.cpp' -Name 'stage1_ntt_auto_probe' `
    -LocalConformingPreprocessor `
    -ExtraSources @('src/cuda/stage1/ntt/ladder.cu', 'src/cuda/stage1/ntt/crt_edwards.cu', `
                    'src/cuda/stage1/ntt/tune.cpp', 'src/common/stage1/options.cpp', `
                    'src/common/stage1/scalar.cpp', 'src/io/files.cpp', `
                    'src/platform/logging.cpp', 'src/platform/stop.cpp', `
                    'src/common/runtime_config.cpp')
