#Requires -Version 5.1
<#
.SYNOPSIS
    Build and deploy the unified Windows local host and selected backend payload.
#>
[CmdletBinding()]
param(
    [ValidateSet('All','Cpu','OpenCl','Cuda','GuiV2')][string]$Component = 'All',
    [ValidatePattern('^[0-9]+$')][string]$Arch = '89',
    [ValidateRange(1,64)][int]$Jobs = 8,
    [ValidateRange(1,64)][int]$VerifyJobs = 8,
    [ValidateRange(1,10000)][int]$OutputInterval = 10,
    [ValidateRange(1,64)][int]$SplitCompile = 8,
    [string]$CudaRoot = '',
    [string]$VcVars = '',
    [string]$OpenSslRoot = '',
    [string]$OpenClRoot = '',
    [Alias('Ninja')][string]$NinjaPath = '',
    [switch]$NoReuse
)
$ErrorActionPreference = 'Stop'
$standardModules = "$PSHOME\Modules"
$otherModules = @($env:PSModulePath -split ';' | Where-Object { $_ -and $_ -ine $standardModules })
$env:PSModulePath = (@($standardModules) + $otherModules) -join ';'
Import-Module "$standardModules/Microsoft.PowerShell.Management/Microsoft.PowerShell.Management.psd1"
Import-Module "$standardModules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$root = Join-Path $repo 'build_local'
$logs = Join-Path $root 'logs'
. (Join-Path $PSScriptRoot 'internal/cuda_build_profile.ps1')
. (Join-Path $PSScriptRoot 'internal/cuda_toolchain.ps1')
. (Join-Path $PSScriptRoot 'internal/gmp_dependency.ps1')
. (Join-Path $PSScriptRoot 'internal/diagnostics_payload.ps1')
. (Join-Path $PSScriptRoot 'internal/local_backend.ps1')

function Write-LocalJson([string]$Path, $Value) {
    $temporary = "$Path.tmp"
    [IO.File]::WriteAllText($temporary, ($Value | ConvertTo-Json -Depth 6) + "`n", [Text.UTF8Encoding]::new($false))
    if ([IO.File]::Exists($Path)) { [IO.File]::Replace($temporary, $Path, [NullString]::Value) }
    else { [IO.File]::Move($temporary, $Path) }
}

function Copy-LocalFile([string]$Source, [string]$Destination, [string]$ExpectedHash = '') {
    $hash = (Get-FileHash -LiteralPath $Source).Hash
    if ($ExpectedHash -and $hash -ne $ExpectedHash) { throw "Payload changed: $Source" }
    $parent = [IO.Path]::GetDirectoryName($Destination)
    [void][IO.Directory]::CreateDirectory($parent)
    if ([IO.File]::Exists($Destination) -and (Get-FileHash -LiteralPath $Destination).Hash -eq $hash) { return }
    $temporary = "$Destination.local-copy.tmp"
    [IO.File]::Copy($Source, $temporary, $true)
    if ([IO.File]::Exists($Destination)) { [IO.File]::Replace($temporary, $Destination, [NullString]::Value) }
    else { [IO.File]::Move($temporary, $Destination) }
}

function Copy-LocalTree([string]$Leaf, [string]$Name, [string]$Destination) {
    $source = Join-Path $Leaf $Name
    if (-not (Test-Path -LiteralPath $source -PathType Container)) { throw "Local build resource missing: $source" }
    foreach ($file in (Get-ChildItem -LiteralPath $source -File -Recurse)) {
        $relative = $file.FullName.Substring($Leaf.Length + 1).Replace('\','/')
        Copy-LocalFile $file.FullName (Join-Path $Destination $relative)
        $relative
    }
}

function Build-EcmLocalGui([Collections.Generic.List[object]]$Pending) {
    $fields = Get-EcmLocalBuildProfile $hostVc 'NMake Makefiles' ''
    $fields.source_directory = (Resolve-Path -LiteralPath (Join-Path $repo "src/gui/v2")).Path
    $fields.openssl_root = $OpenSslRoot
    foreach ($name in @('include/openssl/ssl.h','lib/libcrypto.lib','lib/libssl.lib')) {
        $fields["openssl/$name"] = (Get-FileHash -LiteralPath (Join-Path $OpenSslRoot $name)).Hash
    }
    $build = Get-EcmLocalCache 'gui-v2' $fields
    $script = Join-Path $PSScriptRoot 'internal/build_gui_v2.ps1'
    Invoke-EcmLocalBatch $build 'gui-v2' @(
        ('powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{0}" -BuildDir "{1}" -VcVars "{2}" -OpenSslRoot "{3}"' -f
            $script,$build,$hostVc.VcVars,$OpenSslRoot)) -Pending $Pending
    return $build
}

function Show-LocalRuntime {
    Write-Host "Local $profile runtime: $bin"
    foreach ($name in @('opencl','cuda')) {
        if ($components.Contains($name)) { Write-Host "   Backend DLL: $(Join-Path $bin "ecm_$name.dll")" }
    }
}

function Assert-LocalVersion([string]$Directory, [string]$Name, [string[]]$Options) {
    $banner = (& (Join-Path $Directory $Name) @Options | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $banner -notmatch ("^ECM-ELF (?:GUI v2 )?$([regex]::Escape($version))(?:\s|$)")) {
        throw "Local runtime version probe failed for $Name $Options ($LASTEXITCODE): $banner"
    }
}

function Get-LocalPath([string]$Directory, [string]$Relative) {
    $prefix = [IO.Path]::GetFullPath($Directory).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    $path = [IO.Path]::GetFullPath((Join-Path $prefix $Relative))
    if (-not $path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Invalid payload path: $Relative" }
    return $path
}

function Remove-RetiredLocalFiles([string]$Install, [Collections.IDictionary]$Retired) {
    foreach ($entry in $Retired.GetEnumerator()) {
        $path = Get-LocalPath $Install $entry.Key
        if ([IO.File]::Exists($path) -and (Get-FileHash -LiteralPath $path).Hash -eq $entry.Value) {
            [IO.File]::Delete($path)
        }
    }
}

Initialize-EcmBuildDirectory $logs
$lock = [IO.File]::Open((Join-Path $root '.complete-build.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$previousTmp, $previousTemp = $env:TMP, $env:TEMP
Push-Location -LiteralPath $repo
try {
    $scratch = Join-Path $root 'tmp/unified'
    Initialize-EcmBuildDirectory $scratch
    $env:TMP = $env:TEMP = $scratch
    $header = Get-Content -LiteralPath (Join-Path $repo 'include/ecm/platform/program_version.h') -Raw
    if ($header -notmatch 'version\[\]\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"') { throw 'Public program version not found' }
    $version = $Matches[1]
    if ($CudaRoot) { $CudaRoot = [IO.Path]::GetFullPath($CudaRoot) }
    if ($OpenClRoot) { $OpenClRoot = [IO.Path]::GetFullPath($OpenClRoot) }
    if (-not $OpenSslRoot) { $OpenSslRoot = 'D:/code/vcpkg/installed/x64-windows' }
    $OpenSslRoot = [IO.Path]::GetFullPath($OpenSslRoot)
    Write-Host "== Check local $Component build inputs =="
    $cmake = (Get-Command cmake.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    $hostVc = Get-EcmLocalVc $VcVars
    $gmpDependency = Resolve-EcmGmp $repo ''
    $pending = [Collections.Generic.List[object]]::new()
    $components = [ordered]@{ cpu=(Build-EcmLocalBackend 'cpu' -Pending $pending); gwnum=(Build-EcmLocalGwnum -Pending $pending) }
    if ($Component -in @('All','OpenCl')) { $components.opencl = Build-EcmLocalBackend 'opencl' -Pending $pending }
    if ($Component -in @('All','Cuda')) { $components.cuda = Build-EcmLocalBackend 'cuda' -Pending $pending }
    if ($Component -in @('All','GuiV2')) { $components.gui_v2 = Build-EcmLocalGui -Pending $pending }

    $profile = switch ($Component) { 'GuiV2' { 'gui-v2' } default { $Component.ToLowerInvariant() } }
    $staging = Join-Path $root "runtime-staging/$profile"
    $bin = Join-Path $root $(if ($Component -eq 'All') { 'bin' } else { "$profile/bin" })
    Initialize-EcmBuildDirectory $staging
    $reuse = Join-Path $PSScriptRoot 'internal/local_reuse.py'
    $reuseArgs = @($staging,$bin,'--jobs',$VerifyJobs)
    foreach ($entry in $components.GetEnumerator()) { $reuseArgs += @('--component',$entry.Key,$entry.Value) }
    if ($NoReuse) { $reuseArgs += '--force' }
    & python -B $reuse probe @reuseArgs
    if ($LASTEXITCODE -eq 0) {
        Show-LocalRuntime
        return
    }
    if ($LASTEXITCODE -ne 3) { throw "Local reuse probe failed ($LASTEXITCODE)" }
    foreach ($batch in $pending) {
        Write-Host "== Build $($batch.Name) =="
        Invoke-EcmLocalBatch @batch
    }
    Copy-LocalFile (Join-Path $components.cpu 'ecm.exe') (Join-Path $staging 'ecm.exe')
    Copy-LocalFile (Join-Path $components.cpu 'gmp-10.dll') (Join-Path $staging 'gmp-10.dll') $gmpDependency.Hashes['bin/gmp-10.dll']
    Copy-LocalFile (Join-Path $components.gwnum 'gwnum.dll') (Join-Path $staging 'gwnum.dll')
    $assemblyFiles = @('ecm.exe','gmp-10.dll','gwnum.dll') + @(Copy-EcmDiagnosticsPayload $repo $components.cpu $staging)
    $layout = Get-Content -LiteralPath (Join-Path $repo 'config/resource_layout.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($file in $layout.xdna_files) {
        $name = "$($layout.xdna)/$file"
        Copy-LocalFile (Join-Path $components.cpu $name) (Join-Path $staging $name) `
            (Get-FileHash -LiteralPath (Join-Path $repo "src/xdna/$file")).Hash
        $assemblyFiles += $name
    }
    foreach ($backend in @('opencl','cuda')) {
        if (-not $components.Contains($backend)) { continue }
        $name = "ecm_$backend.dll"
        Copy-LocalFile (Join-Path $components[$backend] $name) (Join-Path $staging $name)
        $assemblyFiles += $name
    }
    if ($components.Contains('cuda')) {
        $runtime = Get-Content -LiteralPath (Join-Path $components.cuda 'cuda-module-runtime.txt')
        foreach ($name in $runtime) {
            Copy-LocalFile (Join-Path $components.cuda $name) (Join-Path $staging $name)
            $assemblyFiles += $name
        }
    }
    if ($components.Contains('opencl')) {
        $resourceRoot = Join-Path $repo 'src/opencl/resources'
        foreach ($file in Get-ChildItem -LiteralPath $resourceRoot -File -Recurse) {
            $relative = $file.FullName.Substring($resourceRoot.Length + 1).Replace('\','/')
            $name = "$($layout.opencl)/$relative"
            Copy-LocalFile (Join-Path $components.opencl $name) (Join-Path $staging $name) `
                (Get-FileHash -LiteralPath $file.FullName).Hash
            $assemblyFiles += $name
        }
    }
    if ($components.Contains('gui_v2')) {
        $gui = $components.gui_v2
        $manifest = Get-Content -LiteralPath (Join-Path $gui 'gui_v2_build_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($manifest.group_order_runtime_sha256 -ne $gmpDependency.Hashes['bin/gmp-10.dll']) {
            throw 'GUI v2 and the unified host use different GMP runtimes'
        }
        Copy-LocalFile (Join-Path $gui 'ecm_gui_v2.exe') (Join-Path $staging 'ecm_gui_v2.exe') $manifest.exe_sha256
        $assemblyFiles += 'ecm_gui_v2.exe'
        foreach ($entry in $manifest.worker_tls_files_sha256.PSObject.Properties) {
            Copy-LocalFile (Join-Path $gui $entry.Name) (Join-Path $staging $entry.Name) $entry.Value
            $assemblyFiles += $entry.Name
        }
        foreach ($name in @($layout.gui_assets,$layout.localization)) { $assemblyFiles += @(Copy-LocalTree $gui $name $staging) }
    }
    $assemblyFiles = @($assemblyFiles | ForEach-Object { $_.Replace('\','/') } | Sort-Object -Unique)

    Assert-LocalVersion $staging 'ecm.exe' @('stage1','--version')
    # Read-only PRP preflight goes through the staged host, without a GPU or a queue owner.
    $prpCheck = 'PRP=1,2,29,-1,99,0,"233,1103"' | & (Join-Path $staging 'ecm.exe') prpcf --check
    if ($LASTEXITCODE -ne 0 -or $prpCheck -notmatch '^PRP-CF M29 type=5 factors=2 ') {
        throw "Local PRP-CF preflight failed ($LASTEXITCODE): $prpCheck"
    }
    Assert-LocalVersion $staging 'ecm.exe' @('stage2','--target','cpu','--version')
    if ($components.Contains('gui_v2')) { Assert-LocalVersion $staging 'ecm_gui_v2.exe' @('--version') }
    $plan = Join-Path $staging 'payload-files.json'
    $hashFile = Join-Path $staging 'payload-sha256.json'
    Write-LocalJson $plan @{ files=$assemblyFiles }
    $verifier = Join-Path $PSScriptRoot 'internal/verify_local_payload.py'
    $dumpbin = Join-Path (Split-Path -Parent $hostVc.Compiler) 'dumpbin.exe'
    & python $verifier $staging $plan $hashFile --dumpbin $dumpbin --jobs $VerifyJobs --quiet
    if ($LASTEXITCODE) { throw 'Staged local runtime verification failed' }
    $hashes = Get-Content -LiteralPath $hashFile -Raw -Encoding UTF8 | ConvertFrom-Json

    Initialize-EcmBuildDirectory $bin
    $receiptPath = Join-Path $bin 'build-manifest.json'
    $previousReceiptPath = if ([IO.File]::Exists($receiptPath)) { $receiptPath }
        elseif ($Component -eq 'All') { Join-Path $root 'local-build.json' }
    $retired = [ordered]@{}
    if ($previousReceiptPath -and [IO.File]::Exists($previousReceiptPath)) {
        try {
            $previous = Get-Content -LiteralPath $previousReceiptPath -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch {
            Write-Warning "Cannot read previous manifest. Leaving retired files in place: $previousReceiptPath"
            $previous = $null
        }
        foreach ($set in @($previous.retired_payload_sha256, $previous.payload_sha256)) {
            foreach ($entry in $set.PSObject.Properties) {
                $name = $entry.Name.Replace('\','/')
                if ($name -notin $assemblyFiles) { $retired[$name] = $entry.Value }
            }
        }
    }
    $receipt = [ordered]@{
        schema=2; complete=$false; component=$profile; version=$version
        architecture=$(if ($components.Contains('cuda')) { "sm_$Arch" } else { $null })
        components=$components; payload_sha256=$hashes; retired_payload_sha256=$retired
    }
    Write-LocalJson $receiptPath $receipt
    & python $verifier $bin $plan $hashFile --verify --install-from $staging --jobs $VerifyJobs --interval $OutputInterval
    if ($LASTEXITCODE) { throw 'Installed local runtime verification failed' }
    Remove-RetiredLocalFiles $bin $retired

    $example = Join-Path $repo 'config/ecm.toml.example'
    $exampleText = [IO.File]::ReadAllText($example)
    # Default to CPU on hosts without a GPU or optional runtime installed.
    $exampleText = [regex]::new('(?m)^target = "gpu"(?=\s|$)').Replace($exampleText, 'target = "cpu"', 1)
    $examplePath = Join-Path $staging 'ecm.toml.example'
    [IO.File]::WriteAllText($examplePath, $exampleText, [Text.UTF8Encoding]::new($false))
    Copy-LocalFile $examplePath (Join-Path $bin 'ecm.toml.example')
    if (-not [IO.File]::Exists((Join-Path $bin 'ecm.toml'))) {
        Copy-LocalFile $examplePath (Join-Path $bin 'ecm.toml')
    }
    $queue = Join-Path $bin 'worktodo.txt'
    if (-not [IO.File]::Exists($queue)) { [IO.File]::WriteAllText($queue, "# Add ECM, ECMSTAGE2, Pminus1, PRP or PRPDC tasks here.`r`n") }
    $receipt.complete = $true
    $receipt.Remove('retired_payload_sha256')
    Write-LocalJson $receiptPath $receipt
    if ($Component -eq 'All') { Write-LocalJson (Join-Path $root 'local-build.json') $receipt }
    & python -B $reuse record @reuseArgs
    if ($LASTEXITCODE) { throw "Local reuse recording failed ($LASTEXITCODE)" }
    Show-LocalRuntime
} finally {
    Pop-Location
    $env:TMP = $previousTmp
    $env:TEMP = $previousTemp
    $lock.Dispose()
}
