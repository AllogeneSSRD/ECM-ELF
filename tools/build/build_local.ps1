#Requires -Version 5.1
<#
.SYNOPSIS
Build and deploy the complete Windows desktop runtime to build_local/bin.
.DESCRIPTION
Uses the full local CUDA Stage1 catalog and the production combined Stage2.
The component build directories retain their normal verified incremental state.
#>
[CmdletBinding()]
param(
    [ValidatePattern('^[0-9]+$')][string]$Arch = '89',
    [ValidateRange(1,64)][int]$Jobs = 8,
    [ValidateRange(1,64)][int]$VerifyJobs = 4,
    [ValidateRange(1,64)][int]$SplitCompile = 8,
    [string]$CudaRoot = '',
    [string]$VcVars = '',
    [string]$OpenSslRoot = '',
    [string]$OpenClRoot = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$root = Join-Path $repo 'build_local'
$logs = Join-Path $root 'logs'
$bin = Join-Path $root 'bin'
. (Join-Path $PSScriptRoot 'internal/build_directory.ps1')
. (Join-Path $PSScriptRoot 'internal/diagnostics_payload.ps1')
Initialize-EcmBuildDirectory $logs
$lock = [IO.File]::Open((Join-Path $root '.complete-build.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$previousTmp, $previousTemp = $env:TMP, $env:TEMP

function Invoke-LocalComponent([string]$Name, [string]$Script, [string[]]$Options) {
    $scratch = Join-Path $root "tmp/$Name"
    Initialize-EcmBuildDirectory $scratch
    $env:TMP = $env:TEMP = $scratch
    $log = Join-Path $logs "$Name.log"
    Write-Host "== Local $Name =="
    $oldPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $Script) @Options 2>&1 |
            ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldPreference
    }
    if ($code -ne 0) { throw "Local $Name build failed ($code). See $log" }
}

function Read-LocalManifest([string]$Leaf, [string]$Name) {
    Get-Content -LiteralPath (Join-Path $Leaf $Name) -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Copy-LocalFile([string]$Source, [string]$Destination, [string]$ExpectedHash = '') {
    $actual = (Get-FileHash -LiteralPath $Source).Hash
    if ($ExpectedHash -and $actual -ne $ExpectedHash) { throw "Local build payload changed: $Source" }
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Destination))
    if ((Test-Path -LiteralPath $Destination -PathType Leaf) -and
        (Get-FileHash -LiteralPath $Destination).Hash -eq $actual) { return }
    [IO.File]::Copy($Source, $Destination, $true)
}

function Copy-LocalTree([string]$Leaf, [string]$Name, [string]$Destination) {
    $source = Join-Path $Leaf $Name
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) { throw "Local build resource missing: $Source" }
    foreach ($file in (Get-ChildItem -LiteralPath $Source -File -Recurse)) {
        $relative = $file.FullName.Substring($Leaf.Length + 1)
        Copy-LocalFile $file.FullName (Join-Path $Destination $relative)
        $relative
    }
}

function Assert-LocalVersion([string]$Directory, [string]$Name, [string[]]$Options) {
    $banner = (& (Join-Path $Directory $Name) @Options | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $banner -notmatch ("^ECM-ELF (?:GUI v2 )?$([regex]::Escape($version))(?:\s|$)")) {
        throw "Local runtime version probe failed for $Name $Options ($LASTEXITCODE): $banner"
    }
}

function Write-LocalBuildRecord([System.Collections.IDictionary]$Record) {
    $path = Join-Path $root 'local-build.json'
    $temporary = "$path.tmp"
    $json = $Record | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText($temporary, $json + "`n", [Text.UTF8Encoding]::new($false))
    if ([IO.File]::Exists($path)) {
        [IO.File]::Replace($temporary, $path, [NullString]::Value)
    } else {
        [IO.File]::Move($temporary, $path)
    }
}

try {
    Push-Location -LiteralPath $repo
    try {
        $header = Get-Content -LiteralPath (Join-Path $repo 'include/ecm/platform/program_version.h') -Raw
        if ($header -notmatch 'version\[\]\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"') { throw 'Public program version not found' }
        $version = $Matches[1]
        $cudaOptions = @()
        if ($CudaRoot) { $cudaOptions += @('-CudaRoot',$CudaRoot) }
        if ($VcVars) { $cudaOptions += @('-VcVars',$VcVars) }
        $sslOptions = @()
        if ($VcVars) { $sslOptions += @('-VcVars',$VcVars) }
        if ($OpenSslRoot) { $sslOptions += @('-OpenSslRoot',$OpenSslRoot) }
        $openclOptions = $sslOptions
        if ($OpenClRoot) { $openclOptions += @('-OpenClRoot',$OpenClRoot) }
        $stage1Options = $cudaOptions
        if ($OpenSslRoot) { $stage1Options += @('-OpenSslRoot',$OpenSslRoot) }
        if ($OpenClRoot) { $stage1Options += @('-OpenClRoot',$OpenClRoot) }

        $stage1 = Join-Path $root 'stage1'
        $stage2 = Join-Path $root 'stage2'
        $gui = Join-Path $root 'gui-v2'
        $openclRecord = Join-Path $logs 'opencl-result.json'
        Invoke-LocalComponent 'stage1' 'build_stage1_local.ps1' (@('-Arch',$Arch,'-Jobs',$Jobs) + $stage1Options)
        Invoke-LocalComponent 'stage2' 'build_stage2_local.ps1' (@('-Arch',"sm_$Arch",'-Jobs',$Jobs,
            '-VerifyJobs',$VerifyJobs,'-SplitCompile',$SplitCompile) + $cudaOptions)
        Invoke-LocalComponent 'opencl' 'build_opencl_local.ps1' (@('-PortableResources','-ResultFile',$openclRecord) + $openclOptions)
        Invoke-LocalComponent 'gui-v2' 'internal/build_gui_v2.ps1' $sslOptions

        $opencl = (Read-LocalManifest $logs 'opencl-result.json').build
        $stage1Manifest = Read-LocalManifest $stage1 'stage1_local_manifest.json'
        $stage2Manifest = Read-LocalManifest $stage2 'build_manifest.json'
        $openclManifest = Read-LocalManifest $opencl 'build_manifest.json'
        $guiManifest = Read-LocalManifest $gui 'gui_v2_build_manifest.json'
        if ($stage1Manifest.role -ne 'local' -or $stage1Manifest.tiers -or -not $stage1Manifest.enable_prac -or
            $stage1Manifest.architecture -ne $Arch -or $stage2Manifest.role -ne 'local' -or
            $stage2Manifest.architecture -ne "sm_$Arch" -or $stage2Manifest.engine -ne 'production' -or
            $openclManifest.role -ne 'local' -or -not $openclManifest.complete) {
            throw 'Complete local build produced an unexpected component profile'
        }

        Write-Host '== Assemble and verify the local runtime =='
        $staging = Join-Path $root 'runtime-staging'
        Initialize-EcmBuildDirectory $staging
        $payload = [ordered]@{
            'ecm_cuda.exe' = @($stage1, $stage1Manifest.executable_sha256)
            'ecm_stage2.exe' = @($stage2, $stage2Manifest.sha256)
            'ecm.exe' = @($opencl, $openclManifest.executable_sha256)
            'ecm_opencl_stage2.exe' = @($opencl, $openclManifest.stage2_executable_sha256)
            'ecm_gui_v2.exe' = @($gui, $guiManifest.exe_sha256)
        }
        foreach ($name in $payload.Keys) {
            $leaf, $digest = $payload[$name]
            if (-not $digest) { throw "Local build manifest is missing an executable hash: $name" }
            Copy-LocalFile (Join-Path $leaf $name) (Join-Path $staging $name) $digest
        }
        $gmp = Get-FileHash -LiteralPath (Join-Path $gui 'gmp-10.dll')
        foreach ($leaf in @($stage1,$stage2,$opencl)) {
            if ((Get-FileHash -LiteralPath (Join-Path $leaf 'gmp-10.dll')).Hash -ne $gmp.Hash) {
                throw "Local component uses a different GMP runtime: $leaf"
            }
        }
        Copy-LocalFile $gmp.Path (Join-Path $staging 'gmp-10.dll') $guiManifest.group_order_runtime_sha256
        $assemblyFiles = @($payload.Keys) + @('gmp-10.dll','gwnum.dll')
        Copy-LocalFile (Join-Path $stage2 'gwnum.dll') (Join-Path $staging 'gwnum.dll')
        $nvrtc = @(Get-ChildItem -LiteralPath $stage1 -File | Where-Object { $_.Name -match '^nvrtc(?:-builtins)?64_.*\.dll$' })
        if ($nvrtc.Count -ne 2) { throw 'CUDA Stage1 must provide both NVRTC runtime DLLs' }
        foreach ($file in $nvrtc) {
            Copy-LocalFile $file.FullName (Join-Path $staging $file.Name)
            $assemblyFiles += $file.Name
        }
        foreach ($name in @('libcrypto-3-x64.dll','libssl-3-x64.dll')) {
            Copy-LocalFile (Join-Path $opencl $name) (Join-Path $staging $name) $guiManifest.worker_tls_files_sha256.$name
            $assemblyFiles += $name
        }
        $sslLicense = 'licenses/OpenSSL.txt'
        Copy-LocalFile (Join-Path $gui $sslLicense) (Join-Path $staging $sslLicense) $guiManifest.worker_tls_files_sha256.$sslLicense
        $assemblyFiles += $sslLicense
        $assemblyFiles += @(Copy-EcmDiagnosticsPayload $repo $gui $staging)
        foreach ($name in @('assets','localization')) {
            $assemblyFiles += @(Copy-LocalTree $gui $name $staging)
        }
        foreach ($entry in $openclManifest.resources.PSObject.Properties) {
            $name = 'opencl_resources/' + $entry.Name
            Copy-LocalFile (Join-Path $opencl $name) (Join-Path $staging $name) $entry.Value
            $assemblyFiles += $name
        }
        foreach ($name in $payload.Keys) { Assert-LocalVersion $staging $name @('--version') }
        Assert-LocalVersion $staging 'ecm.exe' @('stage1','--version')
        Assert-LocalVersion $staging 'ecm.exe' @('stage2','--version')

        Initialize-EcmBuildDirectory $bin
        $receipt = [ordered]@{
            schema = 1; complete = $false; version = $version; architecture = "sm_$Arch"
            components = [ordered]@{ stage1 = $stage1; stage2 = $stage2; opencl = $opencl; gui_v2 = $gui }
        }
        Write-LocalBuildRecord $receipt
        $installed = [ordered]@{}
        foreach ($name in $assemblyFiles) {
            $source = Join-Path $staging $name
            $digest = (Get-FileHash -LiteralPath $source).Hash
            Copy-LocalFile $source (Join-Path $bin $name) $digest
            $installed[$name] = $digest
        }
        $example = Join-Path $repo 'config/ecm.toml.example'
        Copy-LocalFile $example (Join-Path $bin 'ecm.toml.example')
        if (-not (Test-Path -LiteralPath (Join-Path $bin 'ecm.toml'))) {
            Copy-LocalFile $example (Join-Path $bin 'ecm.toml')
        }
        $queue = Join-Path $bin 'worktodo.txt'
        if (-not (Test-Path -LiteralPath $queue)) {
            [IO.File]::WriteAllText($queue, "# Add ECM or ECMSTAGE2 tasks here.`r`n")
        }
        $receipt.payload_sha256 = $installed
        $receipt.complete = $true
        Write-LocalBuildRecord $receipt
        Write-Host "Complete local runtime: $bin"
    } finally {
        Pop-Location
    }
} finally {
    $env:TMP = $previousTmp
    $env:TEMP = $previousTemp
    $lock.Dispose()
}
