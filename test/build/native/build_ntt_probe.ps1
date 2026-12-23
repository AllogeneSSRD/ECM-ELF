#Requires -Version 5.1
# Probe targets that link the production NTT inventory.
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('ntt_carry_production','pm1_crt_square','pm1_exact_ntt','stage1_mersenne_ntt',
                 'stage1_ntt_auto','stage2_giant_point','stage2_ntt_twist','stage2_pack_zero','stage2_two_axis')]
    [string]$Target,
    [string]$Build,
    [string]$Arch = 'sm_89',
    [string]$WorkerBuild,
    [string]$ModuleBuild = '',
    [ValidateRange(1,64)][int]$SplitCompile = 1
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Set-Location -LiteralPath $repo
$Target = $Target.ToLowerInvariant()
$name = if ($Target -eq 'stage1_mersenne_ntt') { $Target } else { "${Target}_probe" }
$output = "build_dev/$name"
$options = @{}

if ($Target -in 'pm1_crt_square','pm1_exact_ntt','ntt_carry_production','stage2_pack_zero' -and
    $Arch -notmatch '^sm_[0-9]+$') { throw "$Target requires -Arch sm_<number>" }
if ($Target -in 'stage2_giant_point','stage2_pack_zero') {
    . (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_build_state.ps1')
    $inventory = Get-EcmCudaInventory $repo
    $output = "build_dev/build_cuda_cmake/$name"
}
switch ($Target) {
    'ntt_carry_production' {
        $source = 'test/stage1/ntt_carry_partial_probe.cu'
        $options.WorkerBuild = if ($PSBoundParameters.ContainsKey('WorkerBuild')) { $WorkerBuild } else { 'build_local/stage2' }
        $options.Defines = @('ECM_CARRY_PRODUCTION=1')
    }
    'pm1_crt_square' {
        $source = 'test/stage1/pm1_crt_square_probe.cu'
        $options.ExtraSources = 'src/cuda/stage1/ntt/pm1_crt.cu'
    }
    'pm1_exact_ntt' {
        $source = 'test/stage1/pm1_crt_square_probe.cu'
        $options.ExtraSources = 'tools/experiments/cuda/pm1_exact_ntt.cu'
        # NVCC 13.3 host launch syntax needs the traditional MSVC preprocessor.
        $options.LocalDefines = 'CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING'
    }
    'stage1_mersenne_ntt' {
        $source = "test/stage1/$name.cpp"
        $options.ExtraSources = @('src/cuda/stage1/ntt/ladder.cu','src/common/stage1/scalar.cpp')
        $options.SplitCompile = $SplitCompile
    }
    'stage1_ntt_auto' {
        $source = "test/stage1/$name.cpp"
        $options.LocalConformingPreprocessor = $true
        $options.ExtraSources = @(
            'src/cuda/stage1/ntt/ladder.cu','src/cuda/stage1/ntt/crt_edwards.cu',
            'src/cuda/stage1/ntt/tune.cpp','src/common/stage1/options.cpp',
            'src/common/stage1/scalar.cpp','src/io/files.cpp','src/platform/logging.cpp',
            'src/platform/stop.cpp','src/common/runtime_config.cpp'
        )
    }
    'stage2_giant_point' {
        $source = "test/stage2/$name.cu"
        $options.ModuleGroup = 'STAGE2_ARITHMETIC'
        $options.DefaultStream = 'legacy'
        $options.WorkerBuild = $WorkerBuild
        $options.ExtraSources = @($inventory.groups.EXPERIMENT_GIANT)
    }
    'stage2_ntt_twist' { $source = "test/stage2/$name.cu" }
    'stage2_pack_zero' {
        $source = "tools/bench/$name.cu"
        $options.DefaultStream = 'per-thread'
        $options.AdditionalProductionSources = @($inventory.groups.STAGE2_ARITHMETIC)
    }
    'stage2_two_axis' {
        $source = "test/stage2/$name.cu"
        $options.ExtraSources = 'src/cuda/stage2/device/two_axis.cu'
    }
}
if ($Target -notin 'stage2_giant_point','stage2_pack_zero','ntt_carry_production') {
    $options.ModuleBuild = $ModuleBuild
}
foreach ($key in 'WorkerBuild','ModuleBuild','SplitCompile') {
    if ($PSBoundParameters.ContainsKey($key) -and -not $options.ContainsKey($key)) {
        throw "$Target does not support -$key"
    }
}
if (-not $PSBoundParameters.ContainsKey('Build')) { $Build = $output }
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_ntt_probe.ps1')
$useScratch = $Target -in 'pm1_crt_square','pm1_exact_ntt'
if ($useScratch) {
    # Keep NVCC device-link intermediates out of redirected Windows temp paths.
    . (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
    $Build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
    Initialize-EcmBuildDirectory $Build
    $scratch = Join-Path $Build 'nvtmp'
    New-Item -ItemType Directory -Path $scratch -Force | Out-Null
    $savedTemp, $savedTmp = $env:TEMP, $env:TMP
}
try {
    if ($useScratch) { $env:TEMP = $env:TMP = $scratch }
    Invoke-EcmNttProbeBuild -Repo $repo -Build $Build -Arch $Arch -Source $source -Name $name @options
} finally {
    if ($useScratch) { $env:TEMP, $env:TMP = $savedTemp, $savedTmp }
}
