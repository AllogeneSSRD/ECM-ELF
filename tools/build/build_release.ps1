#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('all','cu11.8','cu12.6')][string]$Profile='all',
    [ValidateSet('all','cuda','stage1','stage2')][string]$Component='all',
    [ValidateSet('grouped')][string]$Stage2KernelLayout='grouped',
    [string]$BuildRoot='build_dev', [string]$OutDir='release',
    [ValidateRange(1,64)][int]$VerifyJobs=8,
    [ValidateRange(1,64)][int]$Jobs=16,
    [string]$Gmp='', [string]$Cuda118Root='', [string]$Cuda126Root='', [string]$VcVars='',
    [string]$OpenSslRoot='', [string]$OpenClRoot='', [string]$NinjaPath='',
    [switch]$SkipBuild, [switch]$SkipPackage, [switch]$ReinspectCuda,
    [Parameter(DontShow=$true)][switch]$LogWorker
)
$ErrorActionPreference='Stop'
# A .bat launched from PowerShell 7 can pass its module path to Windows PowerShell.
$standardModules = "$PSHOME\Modules"
$env:PSModulePath = (@($standardModules) + @($env:PSModulePath -split ';' | Where-Object { $_ -and $_ -ine $standardModules })) -join ';'
$repo=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if(-not $LogWorker){
    . (Join-Path $PSScriptRoot 'internal/release_logging.ps1')
    $code=Invoke-EcmReleaseLogged $repo $PSCommandPath $PSBoundParameters $Profile $OutDir
    exit $code
}
. (Join-Path $PSScriptRoot 'internal/release_profiles.ps1')
. (Join-Path $PSScriptRoot 'internal/gmp_dependency.ps1')
. (Join-Path $PSScriptRoot 'internal/cuda_build_profile.ps1')
. (Join-Path $PSScriptRoot 'internal/local_backend.ps1')
foreach($name in @('BuildRoot','OutDir')) {
    $path=Get-Variable $name -ValueOnly
    if(-not [IO.Path]::IsPathRooted($path)){$path=Join-Path $repo $path}
    Set-Variable $name ([IO.Path]::GetFullPath($path))
}
Assert-EcmSeparatePackageDirectory $BuildRoot $OutDir
$localRoot=(Join-Path $repo 'build_local')+'\'
if(($BuildRoot.TrimEnd('\','/')+'\').StartsWith($localRoot,[StringComparison]::OrdinalIgnoreCase)){
    throw 'Release build root cannot be inside build_local'
}
foreach($generator in @('generate_ecm_config.py','generate_gui_v2_state.py','generate_gui_v2_localization.py')){
    $generatorArgs=@()
    if($SkipBuild){$generatorArgs=@('--check')}
    $action=if($SkipBuild){'check'}else{'synchronize'}
    Write-Host "== Release configuration: $action $generator =="
    & python (Join-Path $repo "tools/gen/$generator") @generatorArgs
    if($LASTEXITCODE){throw "Release configuration $action failed: $generator"}
}
Write-Host '== Release: resolve GMP and CUDA toolchains =='
if($SkipBuild -and -not $Gmp){$Gmp='third_party/gmp-fat/dist'}
$gmpDependency=Resolve-EcmGmp $repo $Gmp
$names=@('cu11.8','cu12.6')
if($Profile -ne 'all'){$names=@($Profile)}
$toolchains=[ordered]@{}
foreach($name in $names) {
    $target=Get-EcmReleaseTarget $name $Stage2KernelLayout
    $cudaRoot=if($name -eq 'cu11.8'){$Cuda118Root}else{$Cuda126Root}
    $toolchains[$name]=Resolve-EcmReleaseToolchain $target $cudaRoot $VcVars
}
if(-not $OpenSslRoot){$OpenSslRoot=Get-EcmOpenSslRoot $repo}
$OpenSslRoot=[IO.Path]::GetFullPath($OpenSslRoot)
$cmake=(Get-Command cmake.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$hostVc=Get-EcmLocalVc $VcVars
$root=Join-Path $BuildRoot 'unified-release'
Initialize-EcmBuildDirectory $root
$lock=[IO.File]::Open((Join-Path $root '.release-build.lock'),'OpenOrCreate','ReadWrite','None')
$previousTmp,$previousTemp=$env:TMP,$env:TEMP
Push-Location -LiteralPath $repo
try {
    $scratch=Join-Path $root 'tmp'
    Initialize-EcmBuildDirectory $scratch
    $env:TMP=$env:TEMP=$scratch
    $records=Join-Path $root 'components'
    Initialize-EcmBuildDirectory $records
    $buildShared=$Component -eq 'all'
    $package=$buildShared -and -not $SkipPackage
    $packager=Join-Path $repo 'tools/packaging/package_unified_release.py'
    $planPath=Join-Path $records 'package-plan.json'
    $snapshotPath=Join-Path $records 'inputs.json'
    $dumpbin=Join-Path (Split-Path -Parent $hostVc.Compiler) 'dumpbin.exe'
    $plan=[ordered]@{
        build_root=$root; out=$OutDir; gmp=$gmpDependency.Root
        dumpbin=$dumpbin; verify_jobs=$VerifyJobs; profiles=$names
        shared=$buildShared; package=$package; skip_build=[bool]$SkipBuild; reinspect_cuda=[bool]$ReinspectCuda
        components=[ordered]@{}; cuda=[ordered]@{}
    }
    $plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $planPath -Encoding UTF8
    & python $packager --plan $planPath --capture-inputs $snapshotPath
    if($LASTEXITCODE){throw 'Unified release input preflight failed'}

    if($buildShared){
        $logs=Join-Path $root 'logs/shared'
        Initialize-EcmBuildDirectory $logs
        $plan.components.cpu=Build-EcmLocalBackend cpu -Role release -SkipBuild:$SkipBuild
        $plan.components.opencl=Build-EcmLocalBackend opencl -Role release -SkipBuild:$SkipBuild
        $plan.components.gwnum=Build-EcmLocalGwnum -Role release -SkipBuild:$SkipBuild
        $gui=Join-Path $root 'gui-v2'
        if(-not $SkipBuild){
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'internal/build_gui_v2.ps1') -BuildDir $gui -VcVars $hostVc.VcVars -GmpRoot $gmpDependency.Root -OpenSslRoot $OpenSslRoot -BasePetOnly
            if($LASTEXITCODE){throw 'Release GUI v2 build failed'}
        }
        $plan.components.gui=$gui
    }
    foreach($name in $names){
        $logs=Join-Path $root "logs/$name"
        Initialize-EcmBuildDirectory $logs
        $tools=$toolchains[$name]
        $leaf=Build-EcmLocalBackend cuda $tools -Role release -SkipBuild:$SkipBuild
        $plan.cuda[$name]=[ordered]@{ build=$leaf; toolkit=$tools.Cuda.Root }
    }
    $plan | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $planPath -Encoding UTF8
    & python $packager --plan $planPath --check-inputs $snapshotPath
    if($LASTEXITCODE){throw 'Unified release verification or packaging failed'}
    if($package){Write-Host "Release complete: $($names -join ',') -> $OutDir"}
    else{Write-Host "Unified release components verified: $($names -join ',')"}
} finally {
    Pop-Location
    $env:TMP=$previousTmp
    $env:TEMP=$previousTemp
    $lock.Dispose()
}
