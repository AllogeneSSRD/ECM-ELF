#Requires -Version 5.1
param([string]$BuildDir='',[Parameter(Mandatory=$true)][string]$Output,[string]$Python='python')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $BuildDir) {
    foreach ($path in @('build_local/gui-v2/bin/build-manifest.json','build_local/bin/build-manifest.json')) {
        $receipt = Join-Path $repo $path
        if (-not [IO.File]::Exists($receipt)) { continue }
        $manifest = Get-Content -LiteralPath $receipt -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest.complete -and $manifest.components.gui_v2) {
            $BuildDir = $manifest.components.gui_v2
            break
        }
    }
    if (-not $BuildDir) { $BuildDir = 'build_local/gui-v2' }
}
if(-not [IO.Path]::IsPathRooted($BuildDir)){$BuildDir=Join-Path $repo $BuildDir}
& $Python (Join-Path $repo 'tools/packaging/package_gui_v2.py') --exe (Join-Path $BuildDir 'ecm_gui_v2.exe') --out $Output
if($LASTEXITCODE){throw 'GUI v2 packaging failed'}
