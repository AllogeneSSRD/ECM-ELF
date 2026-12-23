param(
    [string]$Build = 'data/experiments/prpll_m31m61_probe/build',
    [string]$Source = '.refactor/gpuowl',
    [string]$Revision = 'HEAD',
    [string]$VisualStudio = 'C:/Program Files/Microsoft Visual Studio/18/Community',
    [string]$Toolkit = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3',
    [string]$Toolset = 'v145',
    [switch]$NativePlan
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
$Build = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
$Source = (Resolve-Path -LiteralPath $Source).Path
$separator = [IO.Path]::DirectorySeparatorChar
$buildPrefix = $Build.TrimEnd('\', '/') + $separator
$sourcePrefix = $Source.TrimEnd('\', '/') + $separator
if ($buildPrefix.StartsWith($sourcePrefix, [StringComparison]::OrdinalIgnoreCase) -or
    $sourcePrefix.StartsWith($buildPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The probe build and upstream checkout must be separate directories'
}
$commit = git -C $Source rev-parse --verify "$Revision^{commit}"
if ($LASTEXITCODE -ne 0) { throw "Unknown PRPLL revision $Revision" }
$short = $commit.Substring(0, 12)
Initialize-EcmBuildDirectory $Build
$snapshot = Join-Path $Build $short
[void][IO.Directory]::CreateDirectory($snapshot)
$archive = Join-Path $Build "$short.tar"
git -C $Source archive --format=tar "--output=$archive" $commit src PRPLL.vcxproj genbundle.sh LICENSE
if ($LASTEXITCODE -ne 0) { throw 'Could not export the PRPLL source' }
tar.exe -xf $archive -C $snapshot
if ($LASTEXITCODE -ne 0) { throw 'Could not unpack the PRPLL source' }

function Insert-ProbeHook([string]$file, [string]$anchor, [string]$addition, [switch]$Before) {
    $content = [IO.File]::ReadAllText($file)
    $index = $content.IndexOf($anchor, [StringComparison]::Ordinal)
    if ($index -lt 0 -or $index -ne $content.LastIndexOf($anchor, [StringComparison]::Ordinal)) {
        throw "Probe hook requires exactly one matching anchor in $file"
    }
    if (-not $Before) { $index += $anchor.Length }
    [IO.File]::WriteAllText($file, $content.Insert($index, $addition))
}

$src = Join-Path $snapshot 'src'
$probe = Join-Path $repo 'tools/experiments/cuda/prpll_m31m61_probe.inc'
Copy-Item -LiteralPath $probe -Destination $src
Insert-ProbeHook (Join-Path $src 'Gpu.h') '  double timePRP(int quick = 7);' "`n  static void runEcmProbe(GpuCommon shared);"
Insert-ProbeHook (Join-Path $src 'main.cpp') '    shared.background = &background;' `
    "`n    if (std::getenv(`"ECM_PRPLL_PROBE_INPUT`")) { Gpu::runEcmProbe(shared); return 0; }"
$probeCache = @'

#ifdef _WIN32
  if (const auto* path = _wgetenv(L"ECM_PRPLL_KERNEL_CACHE_DIR"); path && *path) { cacheDir = path; }
#else
  if (const auto* path = std::getenv("ECM_PRPLL_KERNEL_CACHE_DIR"); path && *path) { cacheDir = path; }
#endif
'@
Insert-ProbeHook (Join-Path $src 'Args.cpp') '  for (auto& p : {proofResultDir, proofToVerifyDir, cacheDir}) { fs::create_directory(p); }' `
    ($probeCache + "`n") -Before
if ($NativePlan) {
    $capture = Join-Path $repo 'src/cuda/stage1/ntt/prpll_plan_capture.inc'
    $hybridGuard = Join-Path $repo 'third_party/prpll/src/cl/ecm_hybrid_guard.cl'
    $shim = Join-Path $src 'cuda/clwrap_cuda.cpp'
    $carry = Join-Path $src 'cl/carryinc.cl'
    Insert-ProbeHook $carry 'i128 OVERLOAD weightAndCarryOne(F uF, Z31 u31, Z61 u61,' `
        ([IO.File]::ReadAllText($hybridGuard) + "`n") -Before
    Insert-ProbeHook $carry '  float uFint = fma(uF, 2.0194839183061857038255724444152e-28f, RNDVAL);   // Divide by M31*M61 and round to int' `
        "`n  ecmPrpllCheckQuotient(uF, uFint, RNDVAL);"
    Copy-Item -LiteralPath $capture -Destination (Join-Path $src 'cuda')
    Insert-ProbeHook $shim 'static std::mutex g_allocatedBuffersMutex;' "`n#include `"prpll_plan_capture.inc`""
    Insert-ProbeHook $shim 'moduleRetain(k->parentModule);  // kernel keeps the module alive past clReleaseProgram' `
        "`n  ecmPrpllPlan::keepImage(prog);"
    Insert-ProbeHook $shim 'k->buildArgPointers(argPtrs);' `
        "`n  if (ecmPrpllPlan::capture(q, k, numBlocksX, numBlocksY, lsX, lsY, argPtrs)) return CL_SUCCESS;"
    [IO.File]::AppendAllText((Join-Path $src 'Gpu.cpp'), "`n#define ECM_PRPLL_NATIVE_EXPORT 1`n")
}
[IO.File]::AppendAllText((Join-Path $src 'Gpu.cpp'), "`n#include `"prpll_m31m61_probe.inc`"`n")

$msbuild = Join-Path $VisualStudio 'MSBuild/Current/Bin/amd64/MSBuild.exe'
$gitCore = git --exec-path
if ($LASTEXITCODE -ne 0) { throw 'Could not locate Git for Windows' }
$bash = Join-Path ([IO.Path]::GetFullPath((Join-Path $gitCore '../../..'))) 'bin/bash.exe'
$project = Join-Path $snapshot 'PRPLL.vcxproj'
$bin = Join-Path $snapshot 'build-msvc/CUDA/Release'
Initialize-EcmBuildDirectory (Join-Path $snapshot 'build-msvc')
$log = Join-Path $Build 'build.log'
& $msbuild $project /nologo /m /nodeReuse:false /v:minimal /p:Configuration=CUDA-Release /p:Platform=x64 `
    "/p:PlatformToolset=$Toolset" "/p:CUDA_PATH=$Toolkit" "/p:Bash=$bash" /p:StaticCUDA=false `
    "/p:PrpllVersion=$short-ecm-probe" *> $log
if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath $log -Tail 30; throw 'PRPLL CUDA probe build failed' }
$exe = Join-Path $bin 'prpll.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing probe $exe" }
$nvrtc = @(Get-ChildItem (Join-Path $Toolkit 'bin') -Recurse -File -Filter 'nvrtc*.dll' |
    Where-Object { $_.Name -match '^nvrtc(?:-builtins)?64_' })
if ($nvrtc.Count -lt 2) { throw "Missing NVRTC runtime under $Toolkit" }
foreach ($dll in $nvrtc) { Copy-Item -LiteralPath $dll.FullName -Destination $bin -Force }
[ordered]@{
    revision = $commit
    binary = $exe
    sha256 = (Get-FileHash -LiteralPath $exe).Hash.ToLowerInvariant()
    probe_source_sha256 = (Get-FileHash -LiteralPath $probe).Hash.ToLowerInvariant()
    native_plan_capture_sha256 = $(if ($NativePlan) { (Get-FileHash -LiteralPath $capture).Hash.ToLowerInvariant() })
    native_hybrid_guard_sha256 = $(if ($NativePlan) { (Get-FileHash -LiteralPath $hybridGuard).Hash.ToLowerInvariant() })
    toolkit = $Toolkit
    toolset = $Toolset
    nvrtc = @($nvrtc | ForEach-Object { [ordered]@{ name = $_.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant() } })
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Build 'manifest.json') -Encoding UTF8
Write-Output $exe
