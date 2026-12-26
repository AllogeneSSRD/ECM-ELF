#Requires -Version 5.1
# Standalone GUI. Does not modify existing workflows or an installed GUI.
[CmdletBinding()]
param(
    [string]$WebViewSdk = $env:WEBVIEW2_SDK,
    [string]$OpenSslRoot = $env:OPENSSL_ROOT_DIR,
    [string]$XrtRoot = $env:XRT_ROOT,
    [string]$VcVars = '',
    [string]$BuildDir = 'build_dev/gui-v3',
    [string]$Output = '',
    [switch]$Preview
)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
. (Join-Path $PSScriptRoot 'internal/build_directory.ps1')
. (Join-Path $PSScriptRoot 'internal/local_backend.ps1')

$WebViewSdk = Get-EcmWebViewSdk $repo $WebViewSdk
if (-not $OpenSslRoot) { $OpenSslRoot = Get-EcmOpenSslRoot $repo }
$OpenSslRoot = (Resolve-Path -LiteralPath $OpenSslRoot).Path
if ($XrtRoot) { $XrtRoot = (Resolve-Path -LiteralPath $XrtRoot).Path }
$vc = Get-EcmLocalVc $VcVars
if (-not [IO.Path]::IsPathRooted($BuildDir)) { $BuildDir = Join-Path $repo $BuildDir }
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
$source = Join-Path $repo 'src/gui/v3'
foreach ($folder in @($source,$BuildDir,$WebViewSdk,$OpenSslRoot,$vc.VcVars,$XrtRoot)) {
    if ($folder -match '[%"\r\n]') { throw "Unsupported character in build path: $folder" }
}
if ($Output) {
    $Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output).TrimEnd('\','/')
    if ((Test-Path -LiteralPath $Output) -or (Test-Path -LiteralPath "$Output.zip")) {
        throw 'Use a new output directory and archive name.'
    }
}
$runtime = [ordered]@{
    'WebView2Loader.dll' = Join-Path $WebViewSdk 'build/native/x64/WebView2Loader.dll'
    'LICENSE.txt' = Join-Path $WebViewSdk 'LICENSE.txt'
    'NOTICE.txt' = Join-Path $WebViewSdk 'NOTICE.txt'
    'libssl-3-x64.dll' = Join-Path $OpenSslRoot 'bin/libssl-3-x64.dll'
    'libcrypto-3-x64.dll' = Join-Path $OpenSslRoot 'bin/libcrypto-3-x64.dll'
    'OpenSSL-license.txt' = Join-Path $OpenSslRoot 'share/openssl/copyright'
    'Saira-OFL.txt' = Join-Path $source 'web/Saira-OFL.txt'
}
foreach ($path in $runtime.Values) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "GUI runtime input not found: $path" }
}
Initialize-EcmBuildDirectory $BuildDir
$logs = $BuildDir
$configure = 'cmake -S "{0}" -B "{1}" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DWEBVIEW2_SDK={2}" "-DOPENSSL_ROOT_DIR={3}"' -f $source,$BuildDir,$WebViewSdk,$OpenSslRoot
Invoke-EcmLocalBatch $BuildDir 'gui-v3' @(
    ($vc.Setup+' || exit /b 1'),
    ($configure+' "-DECM_GUI_V3_XRT_ROOT='+$XrtRoot+'" || exit /b 1'),
    ('cmake --build "{0}" --target ecm_gui_v3 || exit /b 1' -f $BuildDir)
)
$exe = Join-Path $BuildDir 'ecm_gui_v3.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Missing GUI v3 executable.' }
foreach ($item in $runtime.GetEnumerator()) {
    $deployed = Join-Path $BuildDir $item.Key
    if ((Get-FileHash -LiteralPath $item.Value).Hash -ne (Get-FileHash -LiteralPath $deployed).Hash) {
        throw "GUI runtime input changed. Rebuild in a fresh directory: $($item.Key)"
    }
}

function Copy-EcmGuiV3Resources([string]$Destination) {
    [IO.Directory]::CreateDirectory($Destination) | Out-Null
    foreach ($name in 'index.html','gui.js','offline-languages.js','gui.css','saira.ttf','Saira-OFL.txt') {
        $asset = Join-Path $BuildDir "v3_assets/$name"
        Copy-Item -LiteralPath $asset -Destination $Destination
    }
}
function Copy-EcmGuiV3Languages([string]$Root) {
    $languageDirectory = Join-Path $Root 'localization/v3'
    [IO.Directory]::CreateDirectory($languageDirectory) | Out-Null
    foreach ($file in 'english.xml','chineseSimplified.xml') {
        Copy-Item -LiteralPath (Join-Path $BuildDir "v3_assets/localization/v3/$file") -Destination $languageDirectory
    }
}
Copy-EcmGuiV3Languages $BuildDir
if ($Preview) { Copy-EcmGuiV3Resources (Join-Path $repo 'docs/web/gui-v3') }
if ($Output) {
    [IO.Directory]::CreateDirectory($Output) | Out-Null
    foreach ($name in (@('ecm_gui_v3.exe') + @($runtime.Keys))) {
        Copy-Item -LiteralPath (Join-Path $BuildDir $name) -Destination $Output
    }
    foreach ($opt in @('gmp-10.dll', 'libpari.dll', 'ecm_diagnostics_host.exe')) {
        $src = Join-Path $BuildDir $opt
        if (Test-Path -LiteralPath $src -PathType Leaf) { Copy-Item -LiteralPath $src -Destination $Output }
    }
    $pariRes = Join-Path $BuildDir 'resource/pari'
    if (Test-Path -LiteralPath $pariRes -PathType Container) {
        [IO.Directory]::CreateDirectory((Join-Path $Output 'resource')) | Out-Null
        Copy-Item -LiteralPath $pariRes -Destination (Join-Path $Output 'resource') -Recurse
    }
    Copy-EcmGuiV3Languages $Output
    Copy-EcmGuiV3Resources (Join-Path $Output 'offline')
    Copy-Item -LiteralPath (Join-Path $repo 'LICENSE') -Destination (Join-Path $Output 'ECM-ELF-LICENSE.txt')
    Copy-Item -LiteralPath (Join-Path $repo 'docs/usage/GUI_V3.md') -Destination (Join-Path $Output 'README.md')
    [IO.File]::WriteAllLines((Join-Path $Output 'preview.cmd'),[string[]]@('@echo off','start "" "%~dp0ecm_gui_v3.exe" --preview'),[Text.Encoding]::ASCII)
    [IO.File]::WriteAllLines((Join-Path $Output 'monitor.cmd'),[string[]]@('@echo off','start "" "%~dp0ecm_gui_v3.exe" --monitor'),[Text.Encoding]::ASCII)
    [IO.File]::WriteAllLines((Join-Path $Output 'safe-start.cmd'),[string[]]@('@echo off','start "" "%~dp0ecm_gui_v3.exe" --no-autostart --no-web'),[Text.Encoding]::ASCII)
    $lines = Get-ChildItem -LiteralPath $Output -File -Recurse | Sort-Object FullName | ForEach-Object {
        '{0}  {1}' -f (Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant(),$_.FullName.Substring($Output.Length+1).Replace('\','/')
    }
    [IO.File]::WriteAllLines((Join-Path $Output 'SHA256SUMS.txt'),[string[]]$lines,[Text.UTF8Encoding]::new($false))
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory($Output,"$Output.zip")
    Write-Host "GUI v3 archive: $Output.zip"
}
Write-Host "GUI v3: $exe"
