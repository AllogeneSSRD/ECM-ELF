# Shared policy: only the TOML references are distributed as user documentation.
$script:EcmReleaseConfigReferences = @('ECM_TOML_REFERENCE.en.md','ECM_TOML_REFERENCE.zh-CN.md')

# Manage the reference and examples separately from the user's workflow.
function Copy-EcmWorkflowExamples([string]$Repo, [string]$Directory) {
    $layout = Get-Content -LiteralPath (Join-Path $Repo 'config/resource_layout.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    [void][IO.Directory]::CreateDirectory((Join-Path $Directory $layout.example))
    [IO.File]::Copy((Join-Path $Repo 'config/ecm.readme.toml'), (Join-Path $Directory 'ecm.readme.toml'), $true)
    'ecm.readme.toml'
    foreach ($file in $layout.example_files.PSObject.Properties) {
        $relative = "$($layout.example)/$($file.Name)"
        [IO.File]::Copy((Join-Path $Repo $file.Value), (Join-Path $Directory $relative), $true)
        $relative
    }
}

function Initialize-EcmWorkingConfig([string]$Repo, [string]$Directory, [string]$Component) {
    $path = Join-Path $Directory 'ecm.toml'
    if ([IO.File]::Exists($path)) { return }
    $hardware = if ($Component -in 'Cuda','OpenCl') { 'gpu' } else { 'cpu' }
    [IO.File]::Copy((Join-Path $Repo "config/ecm.$hardware.default"), $path, $false)
}

function Copy-EcmReleaseConfigReferences([string]$Repo, [string]$Directory) {
    foreach ($name in $script:EcmReleaseConfigReferences) {
        Copy-Item -LiteralPath (Join-Path $Repo "docs/$name") -Destination $Directory -Force
        $name
    }
}

function Remove-EcmReleaseMetadata([string]$Directory) {
    # Remove obsolete generated metadata/docs from older packages, without recursion.
    $root = [IO.Path]::GetFullPath($Directory).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    foreach ($file in @(Get-ChildItem -LiteralPath $root -File)) {
        if ($file.Name -like '*manifest.json' -or $file.Name -like 'DEV_*' -or
            ($file.Extension -ieq '.md' -and $file.Name -notin $script:EcmReleaseConfigReferences)) {
            if (-not $file.FullName.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Release cleanup outside package directory: $($file.FullName)"
            }
            Remove-Item -LiteralPath $file.FullName -Force
        }
    }
}
function Assert-EcmReleasePayload([string[]]$Files) {
    foreach ($name in $Files) {
        if ($name -like '*manifest.json' -or $name -like 'DEV_*' -or
            ([IO.Path]::GetExtension($name) -ieq '.md' -and $name -notin $script:EcmReleaseConfigReferences)) {
            throw "Internal metadata/documentation is not a release payload: $name"
        }
    }
}
