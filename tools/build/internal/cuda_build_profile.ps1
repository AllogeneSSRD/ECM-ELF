. (Join-Path $PSScriptRoot 'build_directory.ps1')

function Get-EcmStage1Modules([string]$Repo, [string]$Build, [string]$Tiers, $Cuda) {
    Initialize-EcmBuildDirectory $Build
    $version = [regex]::Match($Cuda.VersionText, 'release\s+(\d+\.\d+)')
    if (-not $version.Success) { throw 'Cannot identify CUDA version for Stage1 instance generation' }
    & cmake "-DECM_STAGE1_MODULES_OUTPUT=$Build" "-DECM_TIERS=$Tiers" '-DECM_CUDA_FULL_BUILD=ON' `
        "-DCMAKE_CUDA_COMPILER_VERSION=$($version.Groups[1].Value)" `
        -P (Join-Path $PSScriptRoot 'cuda_modules.cmake')
    if ($LASTEXITCODE -ne 0) { throw 'Stage1 instance generation failed' }
    return Get-Content -LiteralPath (Join-Path $Build 'cuda_modules/stage1/modules.json') -Raw | ConvertFrom-Json
}

function Get-EcmStage1Tiers([string]$Tiers) {
    $normalizer = Join-Path $PSScriptRoot 'stage1_tiers.cmake'
    $result = @(& cmake '-DECM_STAGE1_TIERS_QUERY=ON' "-DECM_TIERS=$Tiers" -P $normalizer 2>&1)
    if ($LASTEXITCODE -ne 0) { throw ($result -join [Environment]::NewLine) }
    $line = @($result | Where-Object { [string]$_ -like 'ECM_STAGE1_TIERS=*' })
    if ($line.Count -ne 1) { throw 'Stage1 tier normalizer returned no unique canonical value' }
    return ([string]$line[0]).Substring('ECM_STAGE1_TIERS='.Length)
}

# Configuration compatibility is distinct from source/TU and executable identity.
# Values are flat strings so PS 5.1 and PS 7 produce the same framed digest.
function Get-EcmProfileHash($Fields) {
    $names = if ($Fields -is [Collections.IDictionary]) { [string[]]@($Fields.Keys) }
        else { [string[]]@($Fields.PSObject.Properties.Name) }
    [Array]::Sort($names, [StringComparer]::Ordinal)
    $text = New-Object Text.StringBuilder
    foreach ($name in $names) {
        foreach ($value in @($name, [string]$Fields.$name)) {
            [void]$text.Append($value.Length.ToString([Globalization.CultureInfo]::InvariantCulture)).Append(':').Append($value)
        }
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text.ToString()))).Replace('-','').ToLowerInvariant() }
    finally { $sha.Dispose() }
}

function Get-EcmProfileDifferences($Before, $After) {
    $oldNames = if ($Before -is [Collections.IDictionary]) { @($Before.Keys) } else { @($Before.PSObject.Properties.Name) }
    $newNames = if ($After -is [Collections.IDictionary]) { @($After.Keys) } else { @($After.PSObject.Properties.Name) }
    foreach ($name in @($oldNames + $newNames | Sort-Object -Unique)) {
        if ($name -notin $oldNames -or $name -notin $newNames -or [string]$Before.$name -cne [string]$After.$name) { $name }
    }
}

function New-EcmCudaProfile([string]$Repo,
        [ValidateSet('local','dev','release')][string]$Role,
        [ValidateSet('stage1','stage2')][string]$Stage,
        [ValidateSet('production','development')][string]$Engine,
        [string]$Archs, $Cuda, $Vc, $GmpDependency, $Options) {
    if ($Role -eq 'release' -and $Engine -ne 'production') { throw 'Release profiles require the production engine' }
    $architectures = $Archs -replace 'sm_', ''
    $fields = [ordered]@{
        role = $Role; stage = $Stage; engine = $Engine; architectures = $architectures
        source_root = [IO.Path]::GetFullPath($Repo)
        cuda_root = $Cuda.Root; toolkit = $Cuda.VersionText.Replace("`r`n", "`n")
        nvcc_sha256 = (Get-FileHash -LiteralPath $Cuda.Nvcc).Hash
        host_compiler = $Vc.Compiler; host_version = $Vc.Version
        host_compiler_sha256 = (Get-FileHash -LiteralPath $Vc.Compiler).Hash
        gmp_root = $GmpDependency.Root
    }
    if ($Stage -eq 'stage1') {
        $cmake = (Get-Command cmake -ErrorAction Stop).Source
        $versionText = (& $cmake --version | Out-String).Trim()
        $version = [regex]::Match($versionText, '^cmake version ([^\s]+)')
        if ($LASTEXITCODE -ne 0 -or -not $version.Success) { throw 'Cannot identify CMake for the Stage1 profile' }
        $fields['cmake_version'] = $version.Groups[1].Value
        $fields['cmake_path'] = $cmake
        $fields['cmake_sha256'] = (Get-FileHash -LiteralPath $cmake).Hash
    }
    foreach ($name in $GmpDependency.Hashes.Keys) { $fields["gmp/$name"] = $GmpDependency.Hashes[$name] }
    foreach ($name in $Options.Keys) { $fields["option/$name"] = [string]$Options[$name] }
    $hash = Get-EcmProfileHash $fields
    $archLabel = 'sm' + $architectures.Replace(',', '-sm')
    $relative = if ($Role -eq 'release') {
        $version = [regex]::Match($Cuda.VersionText, 'release\s+(\d+)\.(\d+)')
        if (-not $version.Success) { throw 'Cannot identify the CUDA toolkit group' }
        "$Stage/cuda$($version.Groups[1].Value)_$($version.Groups[2].Value)/$archLabel/$($hash.Substring(0,16))"
    } elseif ($Stage -eq 'stage2') {
        $label = if ($Engine -eq 'development') { 'experimental' } else { 'production' }
        "$Stage/$label/$archLabel/$($hash.Substring(0,16))"
    } else { "$Stage/$archLabel/$($hash.Substring(0,16))" }
    return [pscustomobject]@{ Hash = $hash; Key = $hash.Substring(0,16); Fields = $fields
        Role = $Role; Stage = $Stage; Engine = $Engine; Relative = $relative }
}

function New-EcmStage2Profile([string]$Repo, [string]$Role, [string]$Engine, [string]$Arch,
        [string]$GlBackend, [int]$OuterUnrollU, [int]$AddSubMask, [int]$SplitCompile,
        $Cuda, $Vc, $GmpDependency, [string]$PtxArch = '',
        [ValidateSet('grouped','isolated')][string]$KernelLayout = 'grouped') {
    if ($Engine -eq 'production' -and ($GlBackend -ne 'ptx' -or $OuterUnrollU -ne 0 -or $AddSubMask -ne 1)) {
        throw 'Production requires -GlBackend ptx -OuterUnrollU 0 -AddSubMask 1; use -Engine development for comparisons'
    }
    if ($KernelLayout -eq 'isolated' -and $Engine -ne 'production') { throw 'Isolated device modules require the production engine' }
    $mode = @{runtime=-1;fold=0;short=1;ptx=3}[$GlBackend]
    $gmpRoot = $GmpDependency.Root
    $codeFlags = if ($PtxArch) { "--generate-code=arch=compute_$PtxArch,code=compute_$PtxArch --generate-code=arch=compute_$($Arch.Substring(3)),code=$Arch" } else { "-arch=$Arch" }
    $cudaVersion = [version]([regex]::Match($Cuda.VersionText,'release\s+(\d+\.\d+)').Groups[1].Value)
    if ($cudaVersion.Major -lt 12 -and $SplitCompile -ne 1) { throw 'CUDA 11.x requires SplitCompile=1; --split-compile is unavailable' }
    $splitFlag = if ($cudaVersion.Major -ge 12) { "--split-compile=$SplitCompile" } else { '' }
    $compile = "`"$($Cuda.Nvcc)`" -ccbin `"$($Vc.Compiler)`" -std=c++17 -O3 $codeFlags -DNTT_GL_FIXED_MODE=$mode -DNTT_OUTER_UNROLL_U=$OuterUnrollU -DNTT_GL_ADD_SUB_MASK=$AddSubMask " +
        "$splitFlag -I `"$gmpRoot/include`" -I `"$Repo/include`" -Xcompiler /utf-8 -Xcompiler /wd4819"
    $link = "$($Vc.Setup) && `"$($Cuda.Nvcc)`" -ccbin `"$($Vc.Compiler)`" -std=c++17 -O3 $codeFlags"
    # Match the existing nvcc .cpp host invocation and object CRT directives.
    # Device TUs and the nvcc link command retain their existing flags/default stream.
    $hostCompile = "`"$($Vc.Compiler)`" /nologo /TP /std:c++17 /O2 /EHsc /MT /utf-8 /wd4819 " +
        "/DNTT_GL_FIXED_MODE=$mode /DNTT_OUTER_UNROLL_U=$OuterUnrollU /DNTT_GL_ADD_SUB_MASK=$AddSubMask " +
        "/I `"$gmpRoot/include`" /I `"$Repo/include`" /I `"$Repo/src`" /I `"$($Cuda.Root)/include`" /I `"$($Cuda.Root)/include/cccl`""
    if ($KernelLayout -eq 'isolated') {
        $compile += ' -DECM_CUDA_ISOLATED_DEVICE=1'
        $hostCompile += ' /DECM_CUDA_ISOLATED_DEVICE=1'
    }
    $options = [ordered]@{ generator = 'direct-msvc-nvcc'; configuration = 'optimized'; host_driver = 'msvc'
        gl_backend = $GlBackend; gl_fixed_mode = $mode; outer_unroll_u = $OuterUnrollU
        add_sub_mask = $AddSubMask; split_compile = $SplitCompile; compile = $compile; host_compile = $hostCompile; link = $link }
    if ($PtxArch) { $options['ptx_architecture'] = $PtxArch }
    # Preserve existing grouped local profiles; release and optional isolation
    # explicitly record the selected layout as well as its compiler defines.
    if ($Role -eq 'release' -or $KernelLayout -eq 'isolated') { $options['kernel_layout'] = $KernelLayout }
    $buildProfile = New-EcmCudaProfile $Repo $Role stage2 $Engine $Arch $Cuda $Vc $GmpDependency $options
    $buildProfile | Add-Member -NotePropertyName CompilePrefix -NotePropertyValue $compile
    $buildProfile | Add-Member -NotePropertyName HostCompilePrefix -NotePropertyValue $hostCompile
    $buildProfile | Add-Member -NotePropertyName LinkPrefix -NotePropertyValue $link
    return $buildProfile
}

function Resolve-EcmBuildDirectory([string]$Repo, $buildProfile, [string]$Leaf = '', [string]$Root = '') {
    if ($Leaf -and $Root) { throw 'Specify a final build directory or a build root, not both' }
    if (-not $Leaf) {
        if (-not $Root -and $buildProfile.Role -eq 'local') {
            $Leaf = "build_local/$($buildProfile.Stage)"
        } else {
            if (-not $Root) { $Root = if ($buildProfile.Role -eq 'release') { 'build_dev' } else { 'build_cuda_dev' } }
            $Leaf = Join-Path $Root $buildProfile.Relative
        }
    }
    if (-not [IO.Path]::IsPathRooted($Leaf)) { $Leaf = Join-Path $Repo $Leaf }
    $leafPath = [IO.Path]::GetFullPath($Leaf).TrimEnd('\','/')
    if ($leafPath -ieq [IO.Path]::GetFullPath($Repo).TrimEnd('\','/') -or $leafPath -eq [IO.Path]::GetPathRoot($leafPath).TrimEnd('\','/')) {
        throw 'Repository and filesystem roots cannot be build directories'
    }
    if ($leafPath -match '(^|[\\/])build_dev[\\/](stage[12])[\\/]cuda\d+_\d+([\\/]|$)') {
        if ($buildProfile.Role -ne 'release') { throw 'Build directory belongs to another role: release' }
        if ($Matches[2] -ne $buildProfile.Stage) { throw "Build directory belongs to another stage: $($Matches[2])" }
    }
    foreach ($part in $leafPath.Split([char[]]'\/')) {
        if ($part -eq 'build_local' -and $buildProfile.Role -ne 'local') {
            throw "Build directory belongs to another role: $part; requested $($buildProfile.Role)"
        }
        if ($part -match '^(?:build_cuda_|build_stage[12]_)(local|dev|release)$' -and $Matches[1] -ne $buildProfile.Role) {
            throw "Build directory belongs to another role: $part; requested $($buildProfile.Role)"
        }
        if ($part -match '^build_(stage[12])_(?:local|dev|release)$' -and $Matches[1] -ne $buildProfile.Stage) {
            throw "Build directory belongs to another stage: $part; requested $($buildProfile.Stage)"
        }
    }
    $otherStage = if ($buildProfile.Stage -eq 'stage1') { 'stage2' } else { 'stage1' }
    $otherLocal = [IO.Path]::GetFullPath((Join-Path $Repo "build_local/$otherStage"))
    if ($leafPath -ieq $otherLocal -or
        $leafPath.StartsWith($otherLocal+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) {
        throw "Build directory belongs to another stage: $otherStage; requested $($buildProfile.Stage)"
    }
    if ($Root) {
        if (-not [IO.Path]::IsPathRooted($Root)) { $Root = Join-Path $Repo $Root }
        $rootPath = [IO.Path]::GetFullPath($Root).TrimEnd('\','/')
        if ($rootPath -ine [IO.Path]::GetFullPath($Repo).TrimEnd('\','/') -and
            $rootPath -ne [IO.Path]::GetPathRoot($rootPath).TrimEnd('\','/')) {
            Initialize-EcmBuildDirectory $rootPath
        }
    }
    return $leafPath
}

function Assert-EcmLegacyProfile([string]$Leaf, $buildProfile) {
    $f = $buildProfile.Fields
    $release = $buildProfile.Role -eq 'release'
    $name = if ($buildProfile.Stage -eq 'stage2') { 'build_manifest.json' }
        elseif ($release) { 'stage1_build_manifest.json' } else { 'stage1_local_manifest.json' }
    $manifestPath = Join-Path $Leaf $name
    if (-not (Test-Path -LiteralPath $manifestPath)) { throw 'Unmarked build has no matching formal manifest; choose a fresh directory' }
    $m = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    if ($m.role -and $m.role -ne $buildProfile.Role) { throw 'Legacy build belongs to another role' }
    if ($m.identity_schema -ne 1 -or $m.cuda_root -ine $f.cuda_root -or
        $m.toolkit.Replace("`r`n", "`n") -cne $f.toolkit -or $m.host_compiler -ine $f.host_compiler -or $m.host_version -ne $f.host_version) {
        throw 'Legacy build toolchain identity differs; choose a fresh directory'
    }
    if ($buildProfile.Stage -eq 'stage2') {
        $legacyLayout = if ($m.module_directory) { 'isolated' } else { 'grouped' }
        $expectedLayout = if ($f.'option/kernel_layout') { $f.'option/kernel_layout' } else { 'grouped' }
        if ($legacyLayout -ne $expectedLayout) { throw 'Legacy Stage2 kernel layout differs; choose a fresh directory' }
        if ($m.host_driver -ne $f.'option/host_driver') {
            throw 'Legacy Stage2 host compiler driver differs; choose a fresh directory'
        }
        foreach ($name in @('engine','architecture','gl_backend','gl_fixed_mode','outer_unroll_u','add_sub_mask','split_compile')) {
            $expected = if ($name -eq 'engine') { $f.engine } elseif ($name -eq 'architecture') { 'sm_' + $f.architectures } else { $f."option/$name" }
            if ([string]$m.$name -cne [string]$expected) { throw "Legacy Stage2 profile differs: $name" }
        }
        $oldRole = if ($Leaf -match '(^|[\\/])(release[^\\/]*|build_cuda_release|build_dev[\\/]stage2[\\/]cuda\d+_\d+)([\\/]|$)') { 'release' }
            elseif ($Leaf -match '(^|[\\/])(development_stage2|build_cuda_dev)([\\/]|$)') { 'dev' } else { 'local' }
        if ($oldRole -ne $buildProfile.Role) { throw 'Legacy build belongs to another role' }
        foreach ($name in @('include/gmp.h','lib/gmp.lib','bin/gmp-10.dll')) {
            if ($m.gmp_hashes.$name -ne $f."gmp/$name") { throw "Legacy GMP identity differs: $name" }
        }
    } else {
        if (-not $release -and -not $m.role) {
            $oldRole = if ($Leaf -match '(^|[\\/])build_cuda_dev([\\/]|$)') { 'dev' } else { 'local' }
            if ($oldRole -ne $buildProfile.Role) { throw 'Legacy build belongs to another role' }
        }
        $arch = if ($release) { $m.architectures } else { $m.architecture }
        if ($arch -ne $f.architectures -or $m.tiers -ne $f.'option/tiers' -or
            [bool]$m.enable_prac -ne ($f.'option/enable_prac' -eq '1')) { throw 'Legacy Stage1 architecture/tiers/PRAC differs' }
        if ($f.'option/extra') { throw 'Legacy Extra options have no recorded profile; choose a fresh directory' }
        foreach ($entry in @(@('header','include/gmp.h'),@('library','lib/gmp.lib'),@('runtime','bin/gmp-10.dll'))) {
            if ($m.dependency_hashes.($entry[0]) -ne $f.('gmp/' + $entry[1])) { throw "Legacy GMP identity differs: $($entry[1])" }
        }
        # Every requested CMake definition must already describe this cache.
        $cache = Get-Content -LiteralPath (Join-Path $Leaf 'CMakeCache.txt') -Raw
        $cacheVersion = @('MAJOR','MINOR','PATCH') | ForEach-Object {
            $found = [regex]::Match($cache, "(?m)^CMAKE_CACHE_$($_)_VERSION:INTERNAL=([^\r\n]+)")
            $found.Groups[1].Value
        }
        if (($cacheVersion -join '.') -ne $f.cmake_version) { throw 'Legacy CMake version differs; choose a fresh directory' }
        foreach ($entry in [regex]::Matches($f.'option/configure', '-D([A-Za-z0-9_]+)(?::[A-Za-z]+)?=(?:"([^"]*)"|([^\s"]*))')) {
            $key = $entry.Groups[1].Value
            $expected = if ($entry.Groups[2].Success) { $entry.Groups[2].Value } else { $entry.Groups[3].Value }
            $actual = [regex]::Match($cache, '(?m)^' + [regex]::Escape($key) + ':[^=]+=([^\r\n]*)')
            if (-not $actual.Success -or $actual.Groups[1].Value.Replace('\','/') -ine $expected.Replace('\','/')) {
                throw "Legacy CMake profile differs: $key"
            }
        }
    }
}

function Test-EcmStage1PracProfileChange($Before, $After, [string[]]$Changed) {
    if ($Changed.Count -ne 2 -or 'option/enable_prac' -notin $Changed -or 'option/configure' -notin $Changed) {
        return $false
    }
    $oldPrac = $Before.'option/enable_prac'
    $newPrac = $After.'option/enable_prac'
    if ($oldPrac -notin @('0','1') -or $newPrac -notin @('0','1')) { return $false }
    $oldFlag = if ($oldPrac -eq '1') { 'ON' } else { 'OFF' }
    $newFlag = if ($newPrac -eq '1') { 'ON' } else { 'OFF' }
    $configure = $Before.'option/configure'
    $flag = " -DECM_CUDA_ENABLE_PRAC=$oldFlag "
    return $configure.Contains($flag) -and
        $configure.Replace($flag, " -DECM_CUDA_ENABLE_PRAC=$newFlag ") -ceq $After.'option/configure'
}

function Assert-EcmBuildProfile([string]$Leaf, $buildProfile, [switch]$ReadOnly,
                               [switch]$ArchiveLocalStage2, [switch]$ReconfigureLocalStage1) {
    if ($ArchiveLocalStage2 -or $ReconfigureLocalStage1) {
        $sourceRoot = [IO.Path]::GetFullPath($buildProfile.Fields.source_root).TrimEnd('\','/')
        $stage = if ($ReconfigureLocalStage1) { 'stage1' } else { 'stage2' }
        $fixed = Join-Path $sourceRoot "build_local/$stage"
        if ($buildProfile.Role -ne 'local' -or $buildProfile.Stage -ne $stage -or
            [IO.Path]::GetFullPath($Leaf).TrimEnd('\','/') -ine $fixed) {
            throw "Automatic archiving is restricted to the fixed local $stage directory"
        }
    }
    $path = Join-Path $Leaf 'profile.json'
    if (Test-Path -LiteralPath $path) {
        $marker = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
        if ($marker.schema -ne 1 -or $marker.profile_sha256 -cne $buildProfile.Hash -or
            (Get-EcmProfileHash $marker.fields) -cne $buildProfile.Hash) {
            $differences = @(Get-EcmProfileDifferences $marker.fields $buildProfile.Fields)
            $changed = $differences -join ', '
            if (-not $changed) { $changed = 'marker schema/content hash' }
            # An implicit local build keeps one stable output path. Preserve a
            # valid older cache before admitting a different profile; never
            # relabel old objects or bypass damaged/foreign marker checks.
            if (($ArchiveLocalStage2 -or $ReconfigureLocalStage1) -and -not $ReadOnly -and $marker.schema -eq 1 -and
                $marker.fields.role -eq 'local' -and $marker.fields.stage -eq $stage -and
                (-not $ReconfigureLocalStage1 -or $marker.fields.engine -eq $buildProfile.Engine) -and
                $marker.fields.source_root -ieq $sourceRoot -and
                (Get-EcmProfileHash $marker.fields) -ceq $marker.profile_sha256) {
                if ($ReconfigureLocalStage1 -and (Test-EcmStage1PracProfileChange $marker.fields $buildProfile.Fields $differences)) {
                    Initialize-EcmBuildDirectory $Leaf
                    $next = [ordered]@{ schema = 1; profile_sha256 = $buildProfile.Hash; fields = $buildProfile.Fields }
                    $temp = "$path.$([Guid]::NewGuid().ToString('N')).tmp"
                    try {
                        [IO.File]::WriteAllText($temp, ($next | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
                        [IO.File]::Replace($temp, $path, [NullString]::Value)
                    } finally {
                        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Force }
                    }
                    Write-Host "== Local Stage1 PRAC changed in place: $($buildProfile.Fields.'option/enable_prac') =="
                    return
                }
                $archiveRoot = Join-Path $sourceRoot "build_dev/${stage}_local_profiles"
                $archiveName = $marker.profile_sha256.Substring(0,16) + '_' + [Guid]::NewGuid().ToString('N')
                $archive = Join-Path $archiveRoot $archiveName
                Move-EcmBuildDirectory $sourceRoot $Leaf $archive
                Write-Host "== Local $stage profile changed: $changed =="
                Write-Host "   Previous build archived: $archive"
                Write-Host "   Fixed output directory : $Leaf"
                Assert-EcmBuildProfile $Leaf $buildProfile
                return
            }
            throw "Build profile/role/engine differs; directory: $Leaf; changed fields: $changed; choose its matching leaf or a fresh directory"
        }
        Initialize-EcmBuildDirectory $Leaf
        return
    }
    if ($ReadOnly) { throw 'A matching profile marker is required for SkipBuild; build/verify this leaf first' }
    if ((Test-Path -LiteralPath $Leaf) -and @(Get-ChildItem -LiteralPath $Leaf -Force | Where-Object { $_.Name -ne '.gitignore' -or $_.PSIsContainer }).Count) {
        Assert-EcmLegacyProfile $Leaf $buildProfile
    }
    Initialize-EcmBuildDirectory $Leaf
    $marker = [ordered]@{ schema = 1; profile_sha256 = $buildProfile.Hash; fields = $buildProfile.Fields }
    [IO.File]::WriteAllText($path, ($marker | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
}

function Assert-EcmSeparatePackageDirectory([string]$Build, [string]$Package) {
    $buildPath = [IO.Path]::GetFullPath($Build).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    $packagePath = [IO.Path]::GetFullPath($Package).TrimEnd('\','/') + [IO.Path]::DirectorySeparatorChar
    if ($buildPath.StartsWith($packagePath, [StringComparison]::OrdinalIgnoreCase) -or
        $packagePath.StartsWith($buildPath, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Build and package directories must be separate, non-nested directories'
    }
}
