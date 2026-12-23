param(
    [string]$Build = 'data/experiments/weighted_crt_probe/build',
    [ValidatePattern('^sm_[0-9]+$')][string]$Arch = 'sm_89'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_toolchain.ps1')
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
$cuda = Resolve-EcmCudaToolkit -Archs $Arch
$vc = Resolve-EcmVcEnvironment $cuda
$Build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
Initialize-EcmBuildDirectory $Build
$scratch = Join-Path $Build 'nvtmp'
Initialize-EcmBuildDirectory $scratch
$gmp = Join-Path $repo 'third_party/gmp-zen3/dist'
$source = 'test/stage1/weighted_crt_probe.cu'
$scalar = 'src/common/stage1/scalar.cpp'
$exe = Join-Path $Build 'weighted_crt_probe.exe'
$batch = Join-Path $Build 'compile.cmd'
$log = Join-Path $Build 'build.log'
$compile = '"{0}" -ccbin "{1}" -std=c++17 -O3 -arch={2} -lineinfo -Xptxas=-v -Xcompiler=/utf-8,/Zc:preprocessor -DNTT_GL_FIXED_MODE=3 -DNTT_GL_ADD_SUB_MASK=1 -I include -I "{3}/include" -L "{3}/lib" -lgmp "{4}" "{6}" -o "{5}"' -f $cuda.Nvcc,$vc.Compiler,$Arch,$gmp,$source,$exe,$scalar
@('@echo off',$vc.Setup,'if errorlevel 1 exit /b 1',$compile,'exit /b %errorlevel%') |
    Set-Content -LiteralPath $batch -Encoding ASCII
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    $env:TEMP = $scratch
    $env:TMP = $scratch
    & cmd.exe /d /c $batch 2>&1 | Out-File -LiteralPath $log -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $log -Tail 45
        throw 'weighted CRT probe build failed'
    }
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
Copy-Item -LiteralPath (Join-Path $gmp 'bin/gmp-10.dll') -Destination $Build -Force
$sources = @($source,$scalar,'src/cuda/stage1/ntt/crt32.cuh',
    'src/cuda/stage1/ntt/weighted.cuh','src/cuda/stage1/ntt/m61_field.cuh','src/cuda/ntt/device/tile_pass.cuh',
    'kernels/cuda/stage1_ntt_segments.cuh','test/build/native/build_weighted_crt_probe.ps1')
[ordered]@{
    sha256 = (Get-FileHash -LiteralPath $exe).Hash
    architecture = $Arch
    toolchain = $cuda.VersionText
    msvc = $vc.Version
    gmp_dll_sha256 = (Get-FileHash -LiteralPath (Join-Path $Build 'gmp-10.dll')).Hash
    sources = @($sources | ForEach-Object { @{path = $_; sha256 = (Get-FileHash -LiteralPath $_).Hash} })
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $Build 'manifest.json') -Encoding utf8
Write-Output $exe
