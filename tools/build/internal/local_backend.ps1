# Toolchain profiles for unified local builds. Only compile inputs select a cache.
function Get-EcmWebViewSdk([string]$Repo, [string]$Requested) {
    $sdk = if ($Requested) { $Requested } else { Join-Path $Repo '.refactor/WebView2' }
    if ($sdk -match '[%"\r\n]' -or -not (Test-Path -LiteralPath (Join-Path $sdk 'build/native/include/WebView2.h') -PathType Leaf)) {
        throw 'Set WEBVIEW2_SDK or pass -WebViewSdk pointing to an extracted Microsoft.Web.WebView2 package.'
    }
    return (Resolve-Path -LiteralPath $sdk).Path
}

function Get-EcmLocalVc([string]$VcVars) {
    $candidates = if ($VcVars) { @(Get-Item -LiteralPath $VcVars) } else {
        @(Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat' -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending)
    }
    foreach ($candidate in $candidates) {
        $vc = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $candidate.FullName))
        $toolsets = Get-ChildItem -LiteralPath (Join-Path $vc 'Tools/MSVC') -Directory -ErrorAction SilentlyContinue |
            Where-Object Name -Match '^\d+\.\d+\.\d+$' | Sort-Object { [version]$_.Name } -Descending
        foreach ($toolset in $toolsets) {
            $compiler = Join-Path $toolset.FullName 'bin/Hostx64/x64/cl.exe'
            if (Test-Path -LiteralPath $compiler -PathType Leaf) {
                return [pscustomobject]@{
                    VcVars = $candidate.FullName; Version = $toolset.Name; Compiler = $compiler
                    Setup = 'call "{0}" -vcvars_ver={1} >nul 2>&1' -f $candidate.FullName,$toolset.Name
                }
            }
        }
    }
    throw 'MSVC x64 environment not found; pass -VcVars'
}

function Get-EcmLocalNinja([string]$ExplicitPath, $Vc) {
    if ($ExplicitPath) { return (Resolve-Path -LiteralPath $ExplicitPath).Path }
    # Avoid PowerShell's module discovery when Ninja is absent from PATH.
    foreach ($entry in $env:PATH.Split(';')) {
        $folder = $entry.Trim('"')
        if (-not $folder) { continue }
        if (-not [IO.Path]::IsPathRooted($folder)) { $folder = "$PWD\$folder" }
        $candidate = "$folder\ninja.exe"
        if ([IO.File]::Exists($candidate)) { return [IO.Path]::GetFullPath($candidate) }
    }
    $install = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $Vc.VcVars)))
    $bundled = Join-Path $install 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
    if (Test-Path -LiteralPath $bundled -PathType Leaf) { return $bundled }
    return ''
}

function Get-EcmOpenSslRoot([string]$Repo) {
    foreach ($base in @($env:VCPKG_ROOT,$env:VCPKG_INSTALLATION_ROOT,
                        (Join-Path (Split-Path -Parent $Repo) 'vcpkg'),'D:/code/vcpkg','C:/code/vcpkg')) {
        if (-not $base) { continue }
        $prefix = Join-Path $base 'installed/x64-windows'
        if (Test-Path -LiteralPath (Join-Path $prefix 'bin/libssl-3-x64.dll')) { return $prefix }
    }
    throw 'OpenSSL not found. Set VCPKG_ROOT or pass -OpenSslRoot.'
}

function Get-EcmLocalOpenCl([string]$RequestedRoot, [string]$DependencyRoot) {
    $candidates = if ($RequestedRoot) { @($RequestedRoot) } else {
        @($env:CUDA_PATH, $DependencyRoot) +
        @(Get-ChildItem (Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit/CUDA') -Directory -ErrorAction SilentlyContinue |
            Where-Object Name -Match '^v\d+(\.\d+)+$' |
            Sort-Object { [version]($_.Name.TrimStart('v')) } -Descending | Select-Object -ExpandProperty FullName)
    }
    foreach ($candidate in $candidates) {
        if (-not $candidate) { continue }
        $sdk = [IO.Path]::GetFullPath($candidate)
        $include = Join-Path $sdk 'include'
        if (-not (Test-Path -LiteralPath (Join-Path $include 'CL/cl.h') -PathType Leaf)) { continue }
        foreach ($leaf in @('lib/x64/OpenCL.lib','lib/OpenCL.lib')) {
            $library = Join-Path $sdk $leaf
            if (Test-Path -LiteralPath $library -PathType Leaf) {
                return [pscustomobject]@{ Include=$include; Library=$library }
            }
        }
    }
    throw 'OpenCL headers/import library not found; pass -OpenClRoot'
}

function Get-EcmLocalBuildProfile($Vc, [string]$Generator, [string]$MakeTool, [string]$Role = 'local') {
    $fields = [ordered]@{
        role=$Role; layout='backend-dll-v1'; source_root=$repo; generator=$Generator
        cmake=$cmake; cmake_sha256=(Get-FileHash -LiteralPath $cmake).Hash
        vcvars=$Vc.VcVars; toolset=$Vc.Version; compiler=$Vc.Compiler
        compiler_sha256=(Get-FileHash -LiteralPath $Vc.Compiler).Hash; gmp_root=$gmpDependency.Root
    }
    if ($MakeTool) {
        $fields.make_tool = $MakeTool
        $fields.make_tool_sha256 = (Get-FileHash -LiteralPath $MakeTool).Hash
    }
    foreach ($name in $gmpDependency.Hashes.Keys) { $fields["gmp/$name"] = $gmpDependency.Hashes[$name] }
    return $fields
}

function Get-EcmLocalCache([string]$Name, $Fields) {
    $Fields.backend = $Name
    $hash = Get-EcmProfileHash $Fields
    $directory = Join-Path $root "$Name/objects/$($hash.Substring(0,16))"
    Assert-EcmBuildProfile $directory ([pscustomobject]@{ Hash=$hash; Fields=$Fields })
    if ($Fields.role -eq 'release') { Write-Host "   Cache: $directory" }
    else { Write-Verbose "Cache: $directory" }
    return $directory
}

function Invoke-EcmLocalBatch([string]$Directory, [string]$Name, [string[]]$Commands,
        [Collections.Generic.List[object]]$Pending = $null) {
    # Local deployment resolves every toolchain before deciding whether the
    # installed runtime can be reused. Release builds still run immediately.
    if ($null -ne $Pending) {
        $Pending.Add(@{ Directory=$Directory; Name=$Name; Commands=$Commands })
        return
    }
    $batch = Join-Path $Directory "$Name.cmd"
    [IO.File]::WriteAllText($batch, ((@('@echo off', 'chcp 65001 >nul') + $Commands) -join "`r`n") + "`r`n",
        [Text.UTF8Encoding]::new($false))
    $log = Join-Path $logs "$Name.log"
    $savedPreference = $ErrorActionPreference
    $savedEncoding = [Console]::OutputEncoding
    try {
        $ErrorActionPreference = 'Continue'
        # PowerShell opens the native output pipe before the batch runs chcp.
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        & cmd.exe /d /c $batch 2>&1 | ForEach-Object { $line=$_.ToString(); Write-Host $line; $line } |
            Out-File -LiteralPath $log -Encoding UTF8
        $code = $LASTEXITCODE
    } finally {
        [Console]::OutputEncoding = $savedEncoding
        $ErrorActionPreference = $savedPreference
    }
    if ($code) { throw "Local $Name failed ($code). See $log" }
}

function Invoke-EcmLocalBuildPasses($Batches, [string]$ReuseScript, [string[]]$ReuseArguments) {
    # A concurrent edit can also break the link. Check before propagating the
    # error, but never retry an ordinary compiler failure on unchanged inputs.
    for ($attempt = 0; $attempt -lt 2; $attempt++) {
        $failure = $null
        try {
            foreach ($batch in $Batches) {
                Write-Host "== Build $($batch.Name) =="
                Invoke-EcmLocalBatch @batch
            }
        } catch { $failure = $_ }
        & python -B $ReuseScript check @ReuseArguments
        $check = $LASTEXITCODE
        if ($check -eq 0) {
            if ($failure) { throw $failure }
            return
        }
        if ($check -ne 4) { throw "Local source check failed ($check). Deployment stopped." }
        if ($attempt) { throw 'Sources changed again during retry. Deployment stopped. Rerun after edits finish.' }
        foreach ($batch in $Batches) {
            $log = Join-Path $logs "$($batch.Name).log"
            if ([IO.File]::Exists($log)) { [IO.File]::Copy($log, "$log.first", $true) }
        }
        Write-Host '== Sources changed during compilation. Retrying incremental build once =='
    }
}

function Build-EcmLocalBackend([ValidateSet('cpu','cuda','opencl')][string]$Backend,
        $ReleaseToolchain = $null, [ValidateSet('local','release')][string]$Role = 'local', [switch]$SkipBuild,
        [Collections.Generic.List[object]]$Pending = $null) {
    if ($null -eq $Pending) { Write-Host "== $Role $Backend ==" }
    $vc = $hostVc
    $cuda = $null
    if ($Backend -eq 'cuda') {
        if ($ReleaseToolchain) {
            $cuda = $ReleaseToolchain.Cuda
            $vc = $ReleaseToolchain.Vc
        } else {
            $cuda = Resolve-EcmCudaToolkit -Archs $Arch -CudaRoot $CudaRoot
            $vc = Resolve-EcmVcEnvironment $cuda -VcVars $VcVars -MinimumMsc 1930
        }
    }
    $ninja = Get-EcmLocalNinja $NinjaPath $vc
    $generator = if ($ninja) { 'Ninja' } else { 'NMake Makefiles' }
    $fields = Get-EcmLocalBuildProfile $vc $generator $ninja $Role
    $defs = @('-DCMAKE_BUILD_TYPE=Release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release',
        '-DECM_STAGE1_DLL_PILOT=ON','-DECM_ENABLE_CUDA=OFF','-DECM_BUILD_TOOLS=OFF',
        '-DECM_BUILD_GUI=OFF','-DECM_BUILD_GUI_V2=OFF','-DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE',
        "-DCMAKE_C_COMPILER=$($vc.Compiler)","-DCMAKE_CXX_COMPILER=$($vc.Compiler)",
        "-DECM_WINDOWS_GMP_ROOT=$($gmpDependency.Root)",
        "-DECM_BUILD_CUDA_STAGE1_MODULE=$(if ($cuda) {'ON'} else {'OFF'})",
        "-DECM_BUILD_OPENCL_STAGE1_MODULE=$(if ($Backend -eq 'opencl') {'ON'} else {'OFF'})",
        "-DCMAKE_DISABLE_FIND_PACKAGE_OpenCL=$(if ($Backend -eq 'opencl') {'FALSE'} else {'TRUE'})")
    $target = 'ecm'
    if ($ninja) { $defs += "-DCMAKE_MAKE_PROGRAM=$ninja" }
    if ($Backend -eq 'opencl') {
        $ocl = Get-EcmLocalOpenCl $OpenClRoot $OpenSslRoot
        $target = 'ecm_opencl_module_payload'
        $defs += @("-DOpenCL_INCLUDE_DIR=$($ocl.Include)","-DOpenCL_LIBRARY=$($ocl.Library)")
        $fields['sdk/include'] = $ocl.Include
        $fields['sdk/library'] = $ocl.Library
        $fields['sdk/library_sha256'] = (Get-FileHash -LiteralPath $ocl.Library).Hash
    }
    if ($cuda) {
        $target = 'ecm_cuda_module_payload'
        $architecture = if ($ReleaseToolchain) { $ReleaseToolchain.Target.Sass } else { $Arch }
        $tiers = ''
        if ($Role -eq 'local') {
            # Limit only local CGBN instances. An empty ECM_TIERS means *all* widths.
            $widths = foreach ($line in [IO.File]::ReadLines((Join-Path $repo 'src/cuda/dispatch/tiers.def'))) {
                if ($line -match '^ECM_CUDA_TIER\(([0-9]+),' -and [int]$Matches[1] -le 10240) { $Matches[1] }
            }
            if (-not $widths) { throw 'No local CUDA CGBN tiers found in tiers.def' }
            $tiers = $widths -join ','
            $fields.tiers = $tiers
        }
        $defs += @("-DCMAKE_CUDA_COMPILER=$($cuda.Nvcc)","-DCMAKE_CUDA_HOST_COMPILER=$($vc.Compiler)",
                   "-DECM_CUDA_ARCHITECTURES=$architecture-real",'-DECM_CUDA_FULL_BUILD=ON',
                   '-DECM_CUDA_ENABLE_PRAC=ON',"-DECM_TIERS=$tiers",'-DECM_NO_PARAM2=0','-DECM_MERS_FOLD=0')
        $fields.architecture = $architecture
        $fields.nvcc = $cuda.Nvcc
        $fields.nvcc_sha256 = (Get-FileHash -LiteralPath $cuda.Nvcc).Hash
        $split = if ($ReleaseToolchain) { $ReleaseToolchain.Target.SplitCompile } else { $SplitCompile }
        if ($ReleaseToolchain) {
            $fields.ptx_architecture = $ReleaseToolchain.Target.Ptx
            $fields.toolkit = $cuda.VersionText
            $defs += @("-DECM_CUDA_PTX_ARCH=$($fields.ptx_architecture)", '-DECM_CUDA_COMPRESS=OFF',
                       '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON')
        }
        if ($split -gt 1 -and -not ((& $cuda.Nvcc --help) -match '^\s*--split-compile\s')) {
            Write-Host '   This CUDA toolkit uses single-threaded device compilation.'
            $split = 1
        }
        $fields.split_compile = $split
        if ($split -gt 1) { $defs += "-DCMAKE_CUDA_FLAGS=--split-compile=$split" }
    }
    $build = Get-EcmLocalCache $Backend $fields
    if ($SkipBuild) { return $build }
    $definitions = ($defs | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $parallel = if ($ninja) { " --parallel $Jobs" } else { '' }
    Invoke-EcmLocalBatch $build $Backend @($vc.Setup,'if errorlevel 1 exit /b 1',
        ('"{0}" -S "{1}" -B "{2}" -G "{3}" {4}' -f $cmake,$repo,$build,$generator,$definitions),
        'if errorlevel 1 exit /b 1',
        ('"{0}" --build "{1}" --target {2}{3}' -f $cmake,$build,$target,$parallel)) -Pending $Pending
    return $build
}

function Build-EcmLocalGwnum([ValidateSet('local','release')][string]$Role = 'local', [switch]$SkipBuild,
        [Collections.Generic.List[object]]$Pending = $null) {
    if ($null -eq $Pending) { Write-Host "== $Role GWNUM ==" }
    $fields = Get-EcmLocalBuildProfile $hostVc 'NMake Makefiles' '' $Role
    $build = Get-EcmLocalCache 'gwnum' $fields
    if ($SkipBuild) { return $build }
    $script = Join-Path $repo 'tools/build/build_gwnum_local.ps1'
    Invoke-EcmLocalBatch $build 'gwnum' @($hostVc.Setup,'if errorlevel 1 exit /b 1',
        ('powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{0}" -BuildDir "{1}" -GmpRoot "{2}" -Stage2' -f
            $script,$build,$gmpDependency.Root)) -Pending $Pending
    return $build
}
