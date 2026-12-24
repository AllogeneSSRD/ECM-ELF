# All Windows package builders use one verified Fat GMP prefix.
function Resolve-EcmGmp([string]$Repo, [string]$Gmp) {
    $builder = Join-Path $Repo 'tools/build/gmp/build.py'
    $default = -not $Gmp
    if ($default) { $Gmp = 'third_party/gmp-fat/dist' }
    if (-not [IO.Path]::IsPathRooted($Gmp)) { $Gmp = Join-Path $Repo $Gmp }
    $Gmp = [IO.Path]::GetFullPath($Gmp)
    if ($default -and -not (Test-Path -LiteralPath $Gmp)) {
        . (Join-Path $PSScriptRoot 'local_backend.ps1')
        $vc = Get-EcmLocalVc $VcVars
        Write-Host '== Building Windows x64 Fat GMP =='
        # vcvars64 can replace a caller's download cache with Visual Studio's bundled vcpkg.
        $setup = $vc.Setup
        if ($env:VCPKG_ROOT) { $setup += ' && set "VCPKG_ROOT=%VCPKG_ROOT%"' }
        & cmd.exe /d /c ('{0} && python -B "{1}"' -f $setup,$builder) | Out-Host
        if ($LASTEXITCODE) { throw 'Fat GMP build failed. See docs/usage/BUILD.md.' }
    }
    & python -B $builder --verify --prefix $Gmp
    if ($LASTEXITCODE) { throw "Invalid Windows x64 Fat GMP SDK: $Gmp" }
    $hashes = [ordered]@{}
    foreach ($name in @('include/gmp.h','lib/gmp.lib','bin/gmp-10.dll','share/gmp/fat.json')) {
        $hashes[$name] = (Get-FileHash -LiteralPath (Join-Path $Gmp $name) -Algorithm SHA256).Hash
    }
    return [pscustomobject]@{ Root = $Gmp; Hashes = $hashes }
}

# Legacy single-worker archives keep their single notice filename.
function Write-EcmGmpNotice([string]$Prefix, [string]$Directory) {
    $parts = foreach ($name in @('README','COPYING.LESSERv3','COPYINGv3','COPYINGv2')) {
        [IO.File]::ReadAllText((Join-Path $Prefix "share/gmp/$name"))
    }
    $parts += [IO.File]::ReadAllText((Join-Path $PSScriptRoot '../gmp/VCPKG-LICENSE.txt'))
    [IO.File]::WriteAllLines((Join-Path $Directory 'GMP-COPYRIGHT.txt'), [string[]]$parts, [Text.UTF8Encoding]::new($false))
}
