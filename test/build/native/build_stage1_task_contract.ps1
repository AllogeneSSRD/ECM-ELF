# Compile the real host task module and file collaborators; no CUDA compiler/SDK.
param([Parameter(Mandatory=$true)][string]$WorkerBuild,
      [Parameter(Mandatory=$true)][string]$Build,
      [switch]$QueueWorkflow,
      [switch]$MontgomeryPolicy,
      [switch]$HistorySnapshot,
      [string]$PolicyBaseline='')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
$worker=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkerBuild)
$buildPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
if(Test-Path -LiteralPath $buildPath){throw 'Use a fresh build directory'}
$manifest=Get-Content -LiteralPath (Join-Path $worker 'stage1_local_manifest.json') -Raw|ConvertFrom-Json
if(-not $manifest.host_compiler -or -not $manifest.compile_setup){throw 'Formal host toolchain identity required'}
. (Join-Path $PSScriptRoot '../../../tools/build/internal/cuda_build_state.ps1')
$inventory=Get-EcmCudaInventory $repo
$production=@($inventory.groups.STAGE1_COMMON)+@($inventory.groups.STAGE1_CUDA)
$sources=@('src/io/results.cpp','src/common/stage1/selection.cpp','src/common/stage1/options.cpp','src/common/stage1/task.cpp','src/common/stage1/computation.cpp','src/opencl/stage1/montgomery/checkpoint.cpp',
    'src/io/stage1_checkpoint.cpp','src/platform/stop.cpp','src/platform/logging.cpp','src/common/runtime_config.cpp',
    'src/common/stage1/scalar.cpp','src/common/stage1/progress.cpp','src/cpu/stage1/edwards/ecm_edwards_cpu.cpp')
if($QueueWorkflow){
    & (Join-Path $PSScriptRoot 'build_stage1_host_io.ps1') -WorkerBuild $WorkerBuild -Build $Build
    return
}
if(-not $MontgomeryPolicy){$sources+=@('src/io/expression.cpp','src/io/files.cpp','src/io/save.cpp','src/io/exponent_cache.cpp')}
if($MontgomeryPolicy){
    if($QueueWorkflow -or -not (Test-Path -LiteralPath (Join-Path $PolicyBaseline 'baseline_policy.inc'))){throw 'Supply only MontgomeryPolicy and its frozen policy oracle directory'}
    $PolicyBaseline=(Resolve-Path -LiteralPath $PolicyBaseline).Path
    $sources=@('src/cuda/stage1/montgomery/host_policy.cpp')
}
foreach($source in $sources){if($source -notin $production){throw "Missing production collaborator: $source"}}
if($HistorySnapshot){
    if($MontgomeryPolicy){throw 'HistorySnapshot is a task-only adapter'}
    $sources=@($sources|Where-Object {$_ -ne 'src/io/save.cpp'})
    $sources+=@('test/support/adapters/stage1_history_snapshot.cpp')
}
$fixture=if($MontgomeryPolicy){'stage1_policy_contract'}elseif($QueueWorkflow){'stage1_queue_contract'}else{'stage1_task_contract'}
$sources+=@('test/stage1/'+$fixture+'.cpp')
New-Item -ItemType Directory -Path $buildPath|Out-Null
[IO.File]::WriteAllText((Join-Path $buildPath ".gitignore"),"*`n")
$objects=@();$commands=@();$hashes=[ordered]@{}
foreach($source in $sources){
    $name=$source.Replace('/','_')+'.obj';$object=Join-Path $buildPath $name;$objects+=('"'+$object+'"')
    $commands+=('"'+$manifest.host_compiler+'" /nologo /TP /std:c++17 /O2 /EHsc /MD /utf-8 /wd4819'+
        ' /I "'+$repo+'/include" /I "'+$repo+'/src" /I "'+$manifest.gmp_root+'/include"'+
        $(if($HistorySnapshot){' /DECM_TEST_HISTORY_SNAPSHOT=1'}else{''})+
        $(if($MontgomeryPolicy){' /I "'+$PolicyBaseline+'"'}else{''})+
        ' /c "'+$source+'" /Fo"'+$object+'" /sourceDependencies "'+$object+'.deps.json"')
    $commands+='if errorlevel 1 exit /b 1'
    $hashes[$source]=(Get-FileHash -LiteralPath (Join-Path $repo $source)).Hash
}
$exe=Join-Path $buildPath ($fixture+'.exe')
$commands+=('"'+$manifest.host_compiler+'" /nologo '+($objects -join ' ')+' "'+$manifest.gmp_root+'/lib/gmp.lib" /Fe"'+$exe+'"')
$batch=Join-Path $buildPath 'build.cmd'
[IO.File]::WriteAllText($batch,"@echo off`r`n$($manifest.compile_setup)`r`nif errorlevel 1 exit /b 1`r`n"+($commands -join "`r`n")+"`r`n",[Text.UTF8Encoding]::new($false))
& cmd.exe /d /c $batch 2>&1|Out-File -LiteralPath (Join-Path $buildPath 'build.log') -Encoding utf8
if($LASTEXITCODE){Get-Content -LiteralPath (Join-Path $buildPath 'build.log') -Tail 35;throw 'Task host contract build failed'}
Copy-Item -LiteralPath (Join-Path $manifest.gmp_root 'bin/gmp-10.dll') -Destination $buildPath
$headers=[ordered]@{}
foreach($source in $sources){
    $object=Join-Path $buildPath ($source.Replace('/','_')+'.obj')
    $deps=Get-Content -LiteralPath "$object.deps.json" -Raw -Encoding UTF8|ConvertFrom-Json
    foreach($path in $deps.Data.Includes){
        if($path.Replace('\','/').StartsWith($manifest.cuda_root.Replace('\','/'),[StringComparison]::OrdinalIgnoreCase)){
            throw "Host task test unexpectedly depends on CUDA SDK: $path"
        }
        $headers[$path]=(Get-FileHash -LiteralPath $path).Hash
    }
}
[ordered]@{complete=$true;compiler=$manifest.host_compiler;crt='MD';cuda_compiler_invocations=0;cuda_sdk_include_paths=0;
    cuda_sdk_headers=0;source_hashes=$hashes;header_hashes=$headers;exe_sha256=(Get-FileHash -LiteralPath $exe).Hash}|
    ConvertTo-Json -Depth 4|Set-Content -LiteralPath (Join-Path $buildPath 'manifest.json') -Encoding utf8
Write-Host "Built real host task contract: $exe"
