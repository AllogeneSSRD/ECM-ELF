#Requires -Version 5.1
param(
    [string]$BuildDir = 'build_dev/build_gui_v2_test',
    [string]$VcVars = '',
    [string]$VulkanRoot = '',
    [string]$BackendRoot = '',
    [string]$GmpRoot = '',
    [string]$OpenSslRoot = '',
    [switch]$BasePetOnly,
    [switch]$TestHelpers,
    [switch]$WithoutLocalPari
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
# Synchronize before collecting input hashes: generated headers/XML are frozen inputs too.
foreach ($generator in @('generate_ecm_config.py','generate_gui_v2_state.py','generate_gui_v2_localization.py')) {
    Write-Host "== GUI v2 configuration: synchronize $generator =="
    & python (Join-Path $repo "tools/gen/$generator")
    if ($LASTEXITCODE -ne 0) { throw "GUI v2 configuration synchronization failed: $generator" }
}
if (-not [IO.Path]::IsPathRooted($BuildDir)) { $BuildDir = Join-Path $repo $BuildDir }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
if ($GmpRoot) { $GmpRoot = [IO.Path]::GetFullPath($GmpRoot) }
if (-not $OpenSslRoot) { $OpenSslRoot = 'D:/code/vcpkg/installed/x64-windows' }
$OpenSslRoot = [IO.Path]::GetFullPath($OpenSslRoot)
$tlsFiles = [ordered]@{
    'libssl-3-x64.dll' = 'bin/libssl-3-x64.dll'
    'libcrypto-3-x64.dll' = 'bin/libcrypto-3-x64.dll'
    'licenses/OpenSSL.txt' = 'share/openssl/copyright'
}
$tlsHashes = [ordered]@{}
foreach ($name in $tlsFiles.Keys) {
    $tlsHashes[$name] = (Get-FileHash -LiteralPath (Join-Path $OpenSslRoot $tlsFiles[$name])).Hash.ToLowerInvariant()
}
$gmpIdentity = $null
if ($GmpRoot) {
    . (Join-Path $PSScriptRoot 'gmp_dependency.ps1')
    $gmpIdentity = Resolve-EcmGmp $repo $GmpRoot -Release
}
if ($WithoutLocalPari -and (Test-Path -LiteralPath (Join-Path $BuildDir 'resource/pari/libpari.dll'))) { throw 'WithoutLocalPari requires a fresh build directory without a retained PARI runtime' }
$catalog = @('config/resource_layout.json','tools/build/internal/resource_layout.cmake','src/gui/v2','src/gui/shared','src/gui/legacy',
    'src/platform/generated','src/io','src/sync/stage2_worker_policy.h','src/common/group_order','src/common/curve','src/diagnostics','include/ecm','third_party/imgui','third_party/imgui_vulkan','third_party/gui_v2_vulkan','assets/gui_v2','tools/packaging/diagnostics_runtime.py','tools/packaging/gmp_payload.py','tools/build/internal/build_diagnostics.ps1')
if (-not $GmpRoot) { $catalog += 'third_party/gmp-zen3/dist' }
$catalog += @('tools/build/internal/build_gui_v2.ps1','tools/build/internal/check_gui_v2_config.cmake',
    'tools/build/internal/gui_v2_build_io.py','tools/gen/generate_ecm_config.py','tools/gen/generate_gui_v2_state.py',
    'tools/gen/generate_gui_v2_localization.py',
    'config/ecm_options.json','config/ecm_config.generated.json','config/gui_v2_localization_aliases.json',
    'config/gui_v2_localization.generated.json','config/gui_v2_state.generated.json')
foreach ($legacy in @($repo, (Join-Path $repo 'build_gui'), (Join-Path $repo 'build_gui_local'), (Join-Path $repo 'build_local/gui'))) {
    if ($BuildDir.TrimEnd('\') -eq $legacy.TrimEnd('\')) { throw 'GUI v2 requires an independent build directory' }
}
if (-not $VcVars) {
    $candidate = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat' |
        Where-Object FullName -NotMatch 'BuildTools' | Select-Object -First 1
    if (-not $candidate) { throw 'MSVC vcvars64.bat not found; pass -VcVars' }
    $VcVars = $candidate.FullName
}
. (Join-Path $PSScriptRoot 'build_directory.ps1')
Initialize-EcmBuildDirectory $BuildDir
$defs = @('-DCMAKE_BUILD_TYPE=Release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release')
$defs += "-DOPENSSL_ROOT_DIR=`"$OpenSslRoot`""
if ($GmpRoot) { $defs += "-DECM_GROUP_ORDER_GMP_ROOT=`"$GmpRoot`"" }
if ($BasePetOnly) { $defs += '-DECM_GUI_V2_BASE_PET_ONLY=ON' } else { $defs += '-DECM_GUI_V2_BASE_PET_ONLY=OFF' }
if ($WithoutLocalPari) { $defs += '-DECM_GUI_V2_LOCAL_PARI=OFF' } else { $defs += '-DECM_GUI_V2_LOCAL_PARI=ON' }
if ($VulkanRoot) { $defs += "-DECM_GUI_V2_VULKAN=`"$VulkanRoot`"" }
if ($BackendRoot) { $defs += "-DECM_GUI_V2_BACKEND=`"$BackendRoot`"" }
$configure = "cmake -S `"$repo/src/gui/v2`" -B `"$BuildDir`" -G `"NMake Makefiles`" " + ($defs -join ' ')
$helper = Join-Path $repo 'tools/build/internal/gui_v2_build_io.py'
function Invoke-Compiler([string]$ConfigureCommand, [string]$BuildCommand) {
    $saved = $ErrorActionPreference
    $encoding = [Console]::OutputEncoding
    $ErrorActionPreference = 'Continue'
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        $configureToken = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($ConfigureCommand))
        $buildToken = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($BuildCommand))
        & python $helper run --directory $BuildDir --vcvars $VcVars --configure $configureToken --build $buildToken
        $code = $LASTEXITCODE
    } finally {
        [Console]::OutputEncoding = $encoding
        $ErrorActionPreference = $saved
    }
    if ($code) { throw "GUI v2 command failed ($code). Build directory: $BuildDir" }
}
$snapshot = Join-Path $BuildDir ("gui-v2-inputs-{0}.json" -f [Guid]::NewGuid().ToString('N'))
$snapshotArgs = @('--root', $repo, '--snapshot', $snapshot)
if ($BasePetOnly) { $snapshotArgs += '--base-pet-only' }
if ($WithoutLocalPari) { $snapshotArgs += '--without-local-pari' }
$phase = [Diagnostics.Stopwatch]::StartNew()
try {
    Write-Host '== GUI v2 source preflight =='
    & python $helper snapshot @snapshotArgs @catalog
    if ($LASTEXITCODE) { throw 'GUI v2 source preflight failed' }
    Write-Host ('GUI v2 source preflight completed in {0:N1}s' -f $phase.Elapsed.TotalSeconds)
    $targets = if ($TestHelpers) { 'ecm_gui_v2 ecm_gui_v2_fake_worker ecm_gui_v2_owner_probe ecm_gui_v2_state_test ecm_gui_v2_config_identity_test ecm_gui_v2_app_test ecm_gui_v2_gpu_clock_test ecm_gui_v2_group_order_test ecm_gui_v2_native_timeout_fixture' } else { 'ecm_gui_v2' }
    Invoke-Compiler $configure "cmake --build `"$BuildDir`" --target $targets"
    Write-Host '== GUI v2 source postcheck =='
    & python $helper snapshot --verify @snapshotArgs @catalog
    if ($LASTEXITCODE) { throw 'GUI v2 source postcheck failed' }
    $inputHashes = Get-Content -LiteralPath $snapshot -Raw -Encoding UTF8 | ConvertFrom-Json
} finally {
    [IO.File]::Delete($snapshot)
}
$binary = Join-Path $BuildDir 'ecm_gui_v2.exe'
$versionHeader = [IO.File]::ReadAllText((Join-Path $repo 'include/ecm/platform/program_version.h'))
if ($versionHeader -notmatch 'version\[\]\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"') { throw 'Public program version not found' }
$programVersion = $Matches[1]
$versionBanner = (& $binary --version | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $versionBanner -notmatch ('^ECM-ELF GUI v2 ' + [regex]::Escape($programVersion) + ' ')) {
    throw "GUI v2 version mismatch: expected $programVersion; actual $versionBanner"
}
Write-Host "GUI v2 version: $programVersion"
foreach ($name in $tlsFiles.Keys) {
    $inputHash = (Get-FileHash -LiteralPath (Join-Path $OpenSslRoot $tlsFiles[$name])).Hash
    $outputHash = (Get-FileHash -LiteralPath (Join-Path $BuildDir $name)).Hash
    if ($inputHash -ine $tlsHashes[$name] -or $outputHash -ine $tlsHashes[$name]) {
        throw "GUI OpenSSL payload mismatch: $name"
    }
}
if ($gmpIdentity) {
    foreach ($name in $gmpIdentity.Hashes.Keys) {
        if ((Get-FileHash -LiteralPath (Join-Path $GmpRoot $name)).Hash -ne $gmpIdentity.Hashes[$name]) { throw "GUI GMP dependency changed during build: $name" }
    }
}
$sourceCommit = 'source archive without git metadata'
if (Test-Path -LiteralPath (Join-Path $repo '.git')) { $sourceCommit = & git -C $repo rev-parse HEAD }
elseif (Test-Path -LiteralPath (Join-Path $repo 'SOURCE_IDENTITY.json')) {
    $sourceCommit = (Get-Content -LiteralPath (Join-Path $repo 'SOURCE_IDENTITY.json') -Raw -Encoding UTF8 | ConvertFrom-Json).source_commit
}
[ordered]@{schema=1;program_version=$programVersion;version_banner=$versionBanner;exe_sha256=(Get-FileHash -LiteralPath $binary).Hash.ToLowerInvariant();
    diagnostics_host_sha256=(Get-FileHash -LiteralPath (Join-Path $BuildDir 'ecm_diagnostics_host.exe')).Hash.ToLowerInvariant();
    group_order_embedded=$true;
    worker_tls_files_sha256=$tlsHashes;
    group_order_runtime_sha256=(Get-FileHash -LiteralPath (Join-Path $BuildDir 'gmp-10.dll')).Hash.ToLowerInvariant();
    native_pari_enabled=(-not $WithoutLocalPari);
    gmp_root=$GmpRoot;gmp_hashes=$(if($gmpIdentity){$gmpIdentity.Hashes}else{$null});base_pet_only=[bool]$BasePetOnly;
    native_pari_sha256=$(if (-not $WithoutLocalPari) { (Get-FileHash -LiteralPath (Join-Path $BuildDir 'resource/pari/libpari.dll')).Hash.ToLowerInvariant() } else { $null });
    source_commit=$sourceCommit;source_catalog_sha256=$inputHashes;
    boundary='Conservative repository source catalog frozen before configure and checked after build; not a claim that every catalog file is linked';
    vcvars=$VcVars;cmake_cache_sha256=(Get-FileHash -LiteralPath (Join-Path $BuildDir 'CMakeCache.txt')).Hash.ToLowerInvariant()
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $BuildDir 'gui_v2_build_manifest.json') -Encoding utf8
Write-Host "GUI v2 executable: $(Join-Path $BuildDir 'ecm_gui_v2.exe')"
