#Requires -Version 5.1
[CmdletBinding()]
param([string]$Build='', [string]$VcVars='', [switch]$Plugin, [switch]$Cuda,
      [string]$CudaRoot='', [ValidatePattern('^[0-9]+$')][string]$Arch='89',
      [string]$Ninja='', [ValidateRange(1, 64)][int]$Jobs=4, [string]$GwnumDll='')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
if ($Plugin -and $Cuda) { throw 'Build one backend module at a time' }
if (-not $Build) {
    $leaf=if ($Cuda) { "cuda-sm$Arch" } elseif ($Plugin) { 'opencl' } else { 'host' }
    $generatorName=if ($Ninja) { 'ninja' } else { 'nmake' }
    $Build="build_dev/stage-dll-pilot/$leaf-$generatorName"
}
if (-not [IO.Path]::IsPathRooted($Build)) { $Build=Join-Path $repo $Build }
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
Initialize-EcmBuildDirectory $Build
if ($Cuda) {
    . (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_toolchain.ps1')
    $toolkit=Resolve-EcmCudaToolkit -CudaRoot $CudaRoot -Archs $Arch
    $vc=Resolve-EcmVcEnvironment $toolkit -VcVars $VcVars
    $VcVars=$vc.VcVars
} elseif (-not $VcVars) {
    $VcVars=Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat' |
        Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $VcVars) { throw 'MSVC x64 developer environment not found' }
$definitions='-DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DECM_STAGE1_DLL_PILOT=ON -DECM_ENABLE_CUDA=OFF -DECM_BUILD_TOOLS=OFF -DECM_BUILD_GUI=OFF -DECM_BUILD_GUI_V2=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE'
$target=if ($Plugin) { 'ecm_opencl_module_payload ecm_stage1_dll_wrong_abi' } else { 'ecm' }
if ($Plugin) { $definitions+=' -DECM_BUILD_OPENCL_STAGE1_MODULE=ON -DCMAKE_DISABLE_FIND_PACKAGE_OpenCL=FALSE' }
else { $definitions+=' -DECM_BUILD_OPENCL_STAGE1_MODULE=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenCL=TRUE' }
$setup='call "{0}"' -f $VcVars
if ($Cuda) {
    $target='ecm_cuda_module_payload'
    $setup=$vc.Setup
    $definitions+=' -DECM_BUILD_CUDA_STAGE1_MODULE=ON -DECM_CUDA_FULL_BUILD=ON -DECM_CUDA_ENABLE_PRAC=ON -DECM_TIERS= -DECM_NO_PARAM2=0 -DECM_MERS_FOLD=0 "-DECM_CUDA_ARCHITECTURES={0}-real" "-DCMAKE_CUDA_COMPILER={1}" "-DCMAKE_CUDA_HOST_COMPILER={2}"' -f $Arch,$toolkit.Nvcc,$vc.Compiler
} else { $definitions+=' -DECM_BUILD_CUDA_STAGE1_MODULE=OFF' }
$generator='NMake Makefiles'
$parallel=''
if ($Ninja) {
    $generator='Ninja'
    $definitions+=' "-DCMAKE_MAKE_PROGRAM={0}"' -f (Resolve-Path -LiteralPath $Ninja).Path
    $parallel=" --parallel $Jobs"
}
$commands=@('@echo off','chcp 65001 >nul',$setup,'if errorlevel 1 exit /b 1',
    ('cmake -G "{0}" -S "{1}" -B "{2}" {3}' -f $generator,$repo,$Build,$definitions),
    'if errorlevel 1 exit /b 1',('cmake --build "{0}" --target {1}{2}' -f $Build,$target,$parallel))
$batch=Join-Path $Build 'build.cmd'
[IO.File]::WriteAllText($batch,($commands -join "`r`n")+"`r`n",[Text.UTF8Encoding]::new($false))
$ErrorActionPreference='Continue'
& cmd.exe /d /c $batch 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object (Join-Path $Build 'build.log')
$code=$LASTEXITCODE
if ($code -eq 0 -and -not $Plugin -and -not $Cuda -and $GwnumDll) {
    $ErrorActionPreference='Stop'
    Copy-Item -LiteralPath $GwnumDll -Destination (Join-Path $Build 'gwnum.dll') -Force
}
exit $code
