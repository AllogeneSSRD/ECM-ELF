#Requires -Version 5.1
# Standalone Stage2 probes that compile a single experimental CUDA unit.
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('baby_device','baby_wheel','point_coop','point_coop_chain',
                 'point_coop_ladder','point_coop_seed','point_mersenne','point_square','s4_warp')]
    [string]$Target,
    [string]$Build,
    [string]$Arch = 'sm_89',
    [ValidateSet(4,8,16,32)][int]$Tpi = 16,
    [ValidateSet(64,128,256)][int]$MaxWords = 256,
    [ValidateSet(160,192,224,256)][int]$Words = 256,
    [ValidateRange(1,64)][int]$SplitCompile = 8,
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
Set-Location -LiteralPath $repo
$Target = $Target.ToLowerInvariant()
$name = "stage2_${Target}_probe"
$output = "build_dev/$name"
$options = @{}

switch ($Target) {
    { $_ -in 'baby_device','point_mersenne' } {
        if ($Arch -notmatch '^sm_[0-9]+$') { throw "$Target requires -Arch sm_<number>" }
        $output = "build_dev/build_cuda_cmake/${Target}_probe"
        $allowed = 'Rebuild'
    }
    'baby_wheel' {
        $output = 'data/experiments/stage2_baby_wheel_06322/build'
        $allowed = 'SplitCompile','Rebuild'
    }
    'point_coop' {
        if ($Tpi -notin 4,8,16) { throw "$Target requires -Tpi 4, 8 or 16" }
        $allowed = 'Tpi','MaxWords','SplitCompile','Rebuild'
        $options.Defines = @("ECM_COOP_TPI=$Tpi","ECM_COOP_MAX_WORDS=$MaxWords")
    }
    'point_coop_chain' {
        if ($Tpi -notin 16,32) { throw "$Target requires -Tpi 16 or 32" }
        $allowed = 'Tpi','Words','SplitCompile','Rebuild'
        $options.Defines = @("ECM_CHAIN_TPI=$Tpi","ECM_CHAIN_WORDS=$Words")
    }
    { $_ -in 'point_coop_ladder','point_coop_seed' } {
        $allowed = 'Words','SplitCompile'
        $kind = $Target.Split('_')[-1].ToUpperInvariant()
        $options.Defines = @("ECM_${kind}_WORDS=$Words")
    }
    'point_square' { $allowed = 'Rebuild' }
    's4_warp' {
        $allowed = 'SplitCompile'
        if (-not $PSBoundParameters.ContainsKey('SplitCompile')) { $SplitCompile = 1 }
    }
}
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -in 'Tpi','MaxWords','Words','SplitCompile','Rebuild' -and $key -notin $allowed) {
        throw "$Target does not support -$key"
    }
}
if (-not $PSBoundParameters.ContainsKey('Build')) { $Build = $output }
if ('Rebuild' -in $allowed) { $options.Rebuild = $Rebuild }
if ('SplitCompile' -in $allowed) { $options.SplitCompile = $SplitCompile }

. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_experiment_probe.ps1')
Invoke-EcmExperimentBuild -Repo $repo -Build $Build -Arch $Arch -Name $name -Sources @("test/stage2/$name.cu") @options
