#Requires -Version 5.1
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('file_lock_delete_pending','resource_leases','shared_writer_contract',
                 'publication_contract','result_batch_contract','storage_concurrency')]
    [string]$Target,
    [Parameter(Mandatory=$true)][string]$Build,
    [string]$WorkerBuild = 'build_local/stage1',
    [string]$Evidence
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location -LiteralPath $repo
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')

# The first two probes use the installed MSVC toolchain. The other four reuse
# the worker's environment and GMP, with an independent output manifest.
$targets = @{
    file_lock_delete_pending = @{
        name = 'file_lock_delete_pending'
        sources = @('test/io/file_lock_delete_pending.cpp','src/io/files.cpp')
        standalone = $true
        extra = ' /I third_party/gmp-zen3/dist/include'
    }
    resource_leases = @{
        name = 'resource_lease_probe'
        sources = @('test/io/resource_lease_probe.cpp','src/io/files.cpp')
        standalone = $true
        evidence = $true
    }
    shared_writer_contract = @{
        name = 'shared_writer_contract'
        sources = @(
            'test/io/shared_writer_contract.cpp','test/support/adapters/shared_writer_prime95.cpp',
            'test/support/adapters/shared_writer_results.cpp','test/support/adapters/shared_writer_gui.cpp',
            'src/io/files.cpp','src/io/worktodo.cpp','src/io/save.cpp','src/sync/p95.cpp',
            'src/common/stage2/input.cpp','src/io/expression.cpp',
            'src/platform/logging.cpp','src/common/runtime_config.cpp'
        )
    }
    publication_contract = @{
        name = 'publication_contract'
        sources = @(
            'test/io/publication_contract.cpp','test/support/adapters/publication_files.cpp',
            'src/io/results.cpp','src/io/save.cpp','src/io/expression.cpp',
            'src/io/stage1_checkpoint.cpp','src/platform/stop.cpp',
            'src/opencl/stage1/montgomery/checkpoint.cpp','src/platform/logging.cpp',
            'src/common/runtime_config.cpp'
        )
    }
    result_batch_contract = @{
        name = 'result_batch_contract'
        sources = @(
            'test/io/result_batch_contract.cpp','src/io/results.cpp','src/io/files.cpp',
            'src/io/save.cpp','src/io/expression.cpp','src/io/stage1_checkpoint.cpp',
            'src/platform/stop.cpp','src/opencl/stage1/montgomery/checkpoint.cpp',
            'src/platform/logging.cpp','src/common/runtime_config.cpp'
        )
        evidence = $true
    }
    storage_concurrency = @{
        name = 'storage_concurrency'
        sources = @(
            'test/io/storage_concurrency_contract.cpp','src/io/worktodo.cpp',
            'src/io/files.cpp','src/common/stage1/scalar.cpp'
        )
        hashOnly = @('src/io/exponent_cache.cpp','src/sync/stage2.cpp')
    }
}
$spec = $targets[$Target]
if ($spec.evidence -and -not $Evidence) { throw "$Target requires -Evidence" }
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
$exe = Join-Path $output ($spec.name + '.exe')
$resultBatch = $Target -eq 'result_batch_contract'
$sharedWriter = $Target -eq 'shared_writer_contract'
if (-not $spec.standalone) {
    $worker = Get-Content -LiteralPath (Join-Path $WorkerBuild 'stage1_local_manifest.json') -Raw | ConvertFrom-Json
    if (Test-Path -LiteralPath $output) { throw 'Use a fresh build directory' }
}
Initialize-EcmBuildDirectory $output

if ($spec.standalone) {
    $vcvars = (Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat' |
        Sort-Object FullName -Descending | Select-Object -First 1).FullName
    $setup = 'call "' + $vcvars + '" >nul 2>&1'
    $commands = @('cl /nologo /std:c++17 /EHsc /MD /O2 /utf-8 /DNOMINMAX /I src /I include' +
        $spec.extra + ' ' + ($spec.sources -join ' ') + ' /Fo"' + $output + '/" /Fe"' + $exe + '"')
} else {
    $setup = $worker.compile_setup
    $compiler = '"' + $worker.host_compiler + '" /nologo'
    $flags = ' /TP /std:c++17 /O2 /EHsc /MD /utf-8'
    if (-not $resultBatch) { $flags += ' /DNOMINMAX' }
    if ($Target -eq 'storage_concurrency') {
        $flags += ' /I "' + $repo + '/include" /I "' + $repo + '/src"'
    } else {
        $flags += ' /I include /I src'
    }
    $flags += ' /I "' + $worker.gmp_root + '/include"'
    $objects = @()
    $hashes = [ordered]@{}
    $commands = @()
    foreach ($source in $spec.sources) {
        $object = Join-Path $output ($source.Replace('/','_') + '.obj')
        $objects += '"' + $object + '"'
        $line = $compiler + $flags + ' /c "' + $source + '" /Fo"' + $object + '"'
        if ($sharedWriter) { $line += ' /sourceDependencies "' + $object + '.deps.json"' }
        $commands += $line
        $commands += 'if errorlevel 1 exit /b 1'
        if (-not $resultBatch) { $hashes[$source] = (Get-FileHash -LiteralPath $source).Hash }
    }
    foreach ($source in $spec.hashOnly) { $hashes[$source] = (Get-FileHash -LiteralPath $source).Hash }
    $link = $compiler + ' ' + ($objects -join ' ')
    if ($resultBatch) {
        $commands += $link + ' /Fe"' + $output + '/result_batch_contract.exe" /link /LIBPATH:"' + $worker.gmp_root + '/lib" gmp.lib'
    } else {
        $commands += $link + ' "' + $worker.gmp_root + '/lib/gmp.lib" /Fe"' + $exe + '"'
    }
}

$batch = Join-Path $output 'build.cmd'
$log = Join-Path $output 'build.log'
$lines = @('@echo off',$setup,'if errorlevel 1 exit /b 1') + $commands + @('exit /b %errorlevel%','')
[IO.File]::WriteAllText($batch,($lines -join "`r`n"),[Text.UTF8Encoding]::new($false))
$timer = [Diagnostics.Stopwatch]::StartNew()
if ($resultBatch) {
    & cmd.exe /d /c $batch 2>&1 | Tee-Object -FilePath $log
} else {
    & cmd.exe /d /c $batch 2>&1 | Out-File -LiteralPath $log -Encoding utf8
}
if ($LASTEXITCODE) {
    Get-Content -LiteralPath $log -Tail 35
    throw "$Target build failed"
}
if ($spec.standalone) {
    if ($Target -eq 'resource_leases') {
        python test/io/test_resource_leases.py --probe $exe --out $Evidence
        if ($LASTEXITCODE) { throw 'Lease checks failed' }
    } else {
        Write-Host "Built $exe"
    }
    return
}

Copy-Item -LiteralPath (Join-Path $worker.gmp_root 'bin/gmp-10.dll') -Destination $output
if ($resultBatch) {
    $evidencePath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Evidence)
    & $exe $evidencePath 2>&1 | Tee-Object -FilePath (Join-Path $output 'test.log')
    if ($LASTEXITCODE) { throw 'Result batch contract failed' }
    $report = [ordered]@{
        passed = $true
        exe_sha256 = (Get-FileHash -LiteralPath $exe).Hash
        source_sha256 = @($spec.sources | ForEach-Object {
            [ordered]@{path=$_; sha256=(Get-FileHash -LiteralPath $_).Hash}
        })
    }
} else {
    $report = [ordered]@{source_hashes=$hashes}
    if ($sharedWriter) {
        $headers = [ordered]@{}
        foreach ($object in $objects) {
            $deps = Get-Content -LiteralPath ($object.Trim('"') + '.deps.json') -Raw | ConvertFrom-Json
            foreach ($path in $deps.Data.Includes) { $headers[$path] = (Get-FileHash -LiteralPath $path).Hash }
        }
        $report.header_hashes = $headers
    }
    $report.exe_sha256 = (Get-FileHash -LiteralPath $exe).Hash
    if ($Target -eq 'publication_contract') {
        $report.cuda_compiler_invocations = 0
    } else {
        $report.build_seconds = $timer.Elapsed.TotalSeconds
        if ($sharedWriter) { $report.gpu_curves = 0 }
    }
}
$report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $output 'manifest.json') -Encoding utf8
