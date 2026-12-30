# CPU-only mutation gates for real CUDA build/dependency identity helpers.
# No CUDA compilation, GPU queries, or edits to repository sources.
param([Parameter(Mandatory=$true)][string]$Output, [string]$AlternatePowerShell = '')
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
. (Join-Path $repo 'tools/build/internal/stage1_release_sources.ps1')
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $out) { throw 'Use a fresh output directory' }
New-Item -ItemType Directory -Path $out | Out-Null
$tests = New-Object 'System.Collections.Generic.List[string]'
function Check([bool]$Condition, [string]$Name) {
    if (-not $Condition) { throw "FAIL: $Name" }
    $tests.Add($Name)
}
function Reject([scriptblock]$Action, [string]$Message, [string]$Name) {
    $errorText = ''
    try { & $Action | Out-Null } catch { $errorText = $_.Exception.Message }
    Check ($errorText -like "*$Message*") $Name
}
function Write-Fixture([string]$Path, [string]$Text) {
    [IO.File]::WriteAllText($Path, $Text, [Text.UTF8Encoding]::new($false))
}

# Capture the actual configure commands without requiring NVCC or an installed GPU.
& {
    . (Join-Path $repo 'tools/build/internal/local_backend.ps1')
    function Get-EcmLocalNinja { return '' }
    function Get-EcmLocalBuildProfile($Vc, $Generator, $MakeTool, $Role) { return [ordered]@{role=$Role} }
    function Get-EcmLocalCache($Name, $Fields) {
        $profiles[$Fields.role] = $Fields
        return (Join-Path $out $Fields.role)
    }
    function Resolve-EcmCudaToolkit { return $toolchain.Cuda }
    function Resolve-EcmVcEnvironment { return $toolchain.Vc }
    $toolchain = @{ Cuda=@{Nvcc=$PSCommandPath}; Vc=@{Setup='fixture'}; Target=@{Sass='89'; SplitCompile=1} }
    $Arch = '89'
    $SplitCompile = 1
    $pending = [Collections.Generic.List[object]]::new()
    $profiles = @{}
    $catalog = @{}
    foreach ($role in 'local','release') {
        $tools = if ($role -eq 'release') { $toolchain }
        $directory = Build-EcmLocalBackend cuda $tools -Role $role -Pending $pending
        $flags = [regex]::Matches(($pending[-1].Commands -join ' '), '-DECM_(?:TIERS|CUDA_FULL_BUILD|CUDA_ENABLE_PRAC)=[^"]*').Value
        Check ($flags.Count -eq 3) "$role CUDA tier flags"
        & cmake "-DECM_STAGE1_MODULES_OUTPUT=$directory" '-DCMAKE_CUDA_COMPILER_VERSION=13.3' @flags -P (Join-Path $repo 'tools/build/internal/cuda_modules.cmake')
        if ($LASTEXITCODE) { throw "Cannot generate $role modules" }
        $catalog[$role] = (Get-Content (Join-Path $directory 'cuda_modules/stage1/modules.json') -Raw | ConvertFrom-Json)
    }
    $expected = @($catalog.release.modules | Where-Object bits -LE 10240)
    Check ($profiles.local.tiers -eq $catalog.local.tiers -and $catalog.local.tiers) 'local CUDA cache records selected tiers'
    Check ($catalog.release.tiers -eq '' -and $expected.Count -lt $catalog.release.modules.Count) 'release retains full CUDA inventory'
    Check (10240 -in $catalog.local.modules.bits) 'local retains 10240-bit CGBN'
    Check (($catalog.local.modules.label -join ',') -ceq ($expected.label -join ',')) 'local CUDA modules preserve all tiers through 10240 in order'
}

$fixture = Join-Path $out 'fixture'
foreach ($dir in @('src','headers/nested','build','tools/bench')) {
    New-Item -ItemType Directory -Path (Join-Path $fixture $dir) -Force | Out-Null
}
$source = Join-Path $fixture 'src/main.cu'
$header = Join-Path $fixture 'headers/nested/table.inc'
$inl = Join-Path $fixture 'headers/nested/loop.inl'
$def = Join-Path $fixture 'headers/nested/widths.def'
$macro = Join-Path $fixture 'headers/macro.h'
$rsp = Join-Path $fixture 'build/includes.rsp'
$obj = Join-Path $fixture 'build/main.obj'
Write-Fixture $source "#include <nested/table.inc>`n"
Write-Fixture $header "#include `"loop.inl`"`n"
Write-Fixture $inl "#include `"widths.def`"`n"
Write-Fixture $def 'WIDTH(1024)'
Write-Fixture $macro 'macro dependency'
Write-Fixture $obj 'compiled object'
Write-Fixture $rsp ('-I"' + (Join-Path $fixture 'headers') + '" -DFLAG=1')
$entry = [pscustomobject]@{ file=$source; directory=$fixture; command='nvcc --options-file build/includes.rsp -c src/main.cu -o build/main.obj'; output=$obj }
$base = Get-EcmCompileState $fixture $entry
Check ($base.source_hashes.Count -eq 5) 'transitive angle/quoted .inc/.inl/.def and response file'
Check (-not (Test-EcmCompileState $base)) 'old object without dependency record compiles once'
Save-EcmCompileState $base
Check (Test-EcmCompileState (Get-EcmCompileState $fixture $entry)) 'unchanged object reusable'
$record = "$obj.ecm-state.json"
$badRecord = Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
$badRecord.source_hashes.'headers/nested/widths.def' = '0'*64
Write-Fixture $record ($badRecord | ConvertTo-Json -Depth 5)
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'corrupted dependency hash table rejected even with unchanged fingerprint'
Save-EcmCompileState $base
$mtime = (Get-Item -LiteralPath $def).LastWriteTimeUtc
Write-Fixture $def 'WIDTH(2048)'
(Get-Item -LiteralPath $def).LastWriteTimeUtc = $mtime
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'same-timestamp nested definition content change invalidates object'
Write-Fixture $def 'WIDTH(1024)'
Write-Fixture (Join-Path $fixture 'src/report.cpp') 'unrelated host report changed'
Check (Test-EcmCompileState (Get-EcmCompileState $fixture $entry)) 'unrelated host reporting does not invalidate CUDA object'
Write-Fixture $rsp ('-I"' + (Join-Path $fixture 'headers') + '" -DFLAG=2')
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'response-file compile definition invalidates object'
Write-Fixture $rsp ('-I"' + (Join-Path $fixture 'headers') + '" -DFLAG=1')
$entry.command += ' -DCHANGED=1'
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'compile command change invalidates object'
$entry.command = $entry.command.Replace(' -DCHANGED=1','')
Write-Fixture $obj 'replacement object'
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'object tampering rejected'
Write-Fixture $obj 'compiled object'
$spacedDir = Join-Path $fixture 'headers/space dir'
New-Item -ItemType Directory -Path $spacedDir | Out-Null
$spacedHeader = Join-Path $spacedDir 'hash#table.h'
Write-Fixture $spacedHeader 'escaped compiler dependency'
$escapedHeader = $spacedHeader.Replace('\','/').Replace(' ','\ ').Replace('#','\#')
Write-Fixture "$obj.ecm.d" ($obj.Replace('\','/') + ': ' + $source.Replace('\','/') + ' ' + $macro.Replace('\','/') + ' ' + $escapedHeader)
$withDepfile = Get-EcmCompileState $fixture $entry
Check ($withDepfile.source_hashes.Contains('headers/macro.h')) 'compiler depfile adds macro include'
Check ($withDepfile.source_hashes.Contains('headers/space dir/hash#table.h')) 'compiler depfile decodes spaces and hash characters'
Save-EcmCompileState $withDepfile
$depfileText = [IO.File]::ReadAllText("$obj.ecm.d")
$experiment = Join-Path $fixture 'tools/bench/experiment.cuh'
Write-Fixture $experiment '// experimental macro include'
Write-Fixture "$obj.ecm.d" ($depfileText + ' ' + $experiment.Replace('\','/'))
Reject { Get-EcmCompileState $fixture $entry -Production } 'depends on experiment' 'compiler-discovered experimental macro include rejected'
Write-Fixture "$obj.ecm.d" $depfileText
$obsolete = Join-Path $fixture 'headers/obsolete-sdk.h'
Write-Fixture $obsolete 'old SDK dependency'
Write-Fixture "$obj.ecm.d" ($depfileText + ' ' + $obsolete.Replace('\','/'))
Save-EcmCompileState (Get-EcmCompileState $fixture $entry)
Remove-Item -LiteralPath $obsolete
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'removed obsolete compiler dependency requests recompilation instead of blocking it'
Write-Fixture "$obj.ecm.d" $depfileText
Save-EcmCompileState $withDepfile
Write-Fixture $macro 'changed macro dependency'
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'macro header mutation invalidates object'
Write-Fixture $macro 'macro dependency'
Remove-Item -LiteralPath $def
Reject { Get-EcmCompileState $fixture $entry } 'Unresolved local include' 'deleted transitive dependency rejected'
Write-Fixture $def 'WIDTH(1024)'
Write-Fixture (Join-Path $fixture 'headers/new.h') 'new header'
Write-Fixture $source "#include <nested/table.inc>`n#include <new.h>`n"
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $entry))) 'new local dependency invalidates object'
Write-Fixture (Join-Path $fixture 'tools/bench/experiment.cuh') '// experiment'
Write-Fixture $source "#include `"../tools/bench/experiment.cuh`"`n"
Reject { Get-EcmSourceClosure $fixture @('src/main.cu') @() -Production } 'depends on experiment' 'production cannot include experiment source'
New-Item -ItemType Directory -Force (Join-Path $fixture 'test') | Out-Null
Write-Fixture (Join-Path $fixture 'test/fixture.h') '// test-only fixture'
Write-Fixture $source "#include `"../test/fixture.h`"`n"
Reject { Get-EcmSourceClosure $fixture @('src/main.cu') @() -Production } 'depends on experiment' 'production cannot include a test adapter or oracle'
Write-Fixture $source "#include <nested/table.inc>`n"
$names = Get-EcmObjectNames @('one/runtime.cpp','two/runtime.cpp','unique.cu')
Check ($names['one/runtime.cpp'] -ne $names['two/runtime.cpp'] -and $names['unique.cu'] -eq 'unique') 'same-basename object names remain unique; existing unique names preserved'
$outside = [pscustomobject]@{file=$source; directory=$fixture; command=''; output=(Join-Path $out 'outside.obj')}
Reject { Get-EcmObjectPath $outside (Join-Path $fixture 'build') } 'outside build directory' 'object paths constrained to build directory'
$entries = @(
    [ordered]@{file=$source;directory=$fixture;command='nvcc -o CMakeFiles/ecm_cuda.dir/main.obj'},
    [ordered]@{file=$source;directory=$fixture;command='nvcc -o CMakeFiles/cuda_kernels.dir/kernel.obj'},
    [ordered]@{file=$source;directory=$fixture;command='nvcc -o CMakeFiles/unrelated.dir/kernel.obj'})
Write-Fixture (Join-Path $fixture 'build/compile_commands.json') ($entries | ConvertTo-Json)
Write-Fixture (Join-Path $fixture 'build/cuda_target_graph.json') '{"schema":1,"targets":{"ecm_cuda":["ecm_cuda","cuda_kernels"]}}'
Check (@(Get-EcmTargetCompileEntries (Join-Path $fixture 'build') ecm_cuda).Count -eq 2) 'object-module target closure includes kernels and excludes unrelated target'
$state = Get-EcmCompileState $fixture $entry
$manifest = [pscustomobject]@{identity_schema=1;compile_setup='';compile_units=[pscustomobject]@{
    'src/main.cu'=[pscustomobject]@{entry=$entry;fingerprint=$state.fingerprint;object_sha256=(Get-FileHash $obj).Hash}}}
Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') $manifest @('src/main.cu')
Check $true 'complete compile-unit manifest accepted'
Reject { Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') $manifest @('src/main.cu','src/missing.cu') } 'set changed' 'missing manifest translation unit rejected'
Write-Fixture $obj 'replaced again'
Reject { Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') $manifest @('src/main.cu') } 'object changed' 'manifest object tampering rejected'
Reject { Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') ([pscustomobject]@{}) @('src/main.cu') } 'rebuild old manifests' 'old manifest cannot claim current identity'
Write-Fixture $obj 'compiled object'
$otherSource = Join-Path $fixture 'src/other.cu'
$otherObject = Join-Path $fixture 'build/other.obj'
Write-Fixture $otherSource "#include <nested/table.inc>`n"
Write-Fixture $otherObject 'second CUDA object'
$otherEntry = [pscustomobject]@{file=$otherSource;directory=$fixture;output=$otherObject;
    command=$entry.command.Replace('src/main.cu','src/other.cu').Replace('build/main.obj','build/other.obj')}
$otherState = Get-EcmCompileState $fixture $otherEntry
$manifest.compile_units | Add-Member -NotePropertyName 'src/other.cu' -NotePropertyValue ([pscustomobject]@{
    entry=$otherEntry;fingerprint=$otherState.fingerprint;object_sha256=(Get-FileHash $otherObject).Hash})
Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') $manifest @('src/main.cu','src/other.cu')
Check $true 'multiple CUDA translation units accepted without single-object assumptions'
Write-Fixture $otherObject 'tampered second CUDA object'
Reject { Assert-EcmBuildUnits $fixture (Join-Path $fixture 'build') $manifest @('src/main.cu','src/other.cu') } 'src/other.cu' 'second CUDA object tampering rejected'
if ($AlternatePowerShell) {
    $captureScript = Join-Path $out 'capture_fingerprint.ps1'
    $entryPath = Join-Path $out 'entry.json'
    $fingerprintPath = Join-Path $out 'alternate_fingerprint.txt'
    Write-Fixture $entryPath ($entry | ConvertTo-Json -Depth 4)
    $capture = @'
param([string]$Helper,[string]$Repo,[string]$EntryPath,[string]$Output)
. $Helper
$entry=Get-Content -LiteralPath $EntryPath -Raw -Encoding UTF8|ConvertFrom-Json
$state=Get-EcmCompileState $Repo $entry
[IO.File]::WriteAllText($Output,$state.fingerprint,[Text.UTF8Encoding]::new($false))
'@
    Write-Fixture $captureScript $capture
    & $AlternatePowerShell -NoProfile -ExecutionPolicy Bypass -File $captureScript -Helper (Join-Path $repo 'tools/build/internal/cuda_build_state.ps1') -Repo $fixture -EntryPath $entryPath -Output $fingerprintPath
    if ($LASTEXITCODE -ne 0) { throw 'Alternate PowerShell fingerprint failed' }
    $current = Get-EcmCompileState $fixture $entry
    Check ([IO.File]::ReadAllText($fingerprintPath) -eq $current.fingerprint) 'same content fingerprint across PowerShell runtimes'
}
$inventory = Get-EcmCudaInventory $repo (Join-Path $out 'cuda_sources.json')
$ntt=@('src/cuda/ntt/shape.cpp','src/cuda/ntt/runtime.cpp','src/cuda/ntt/graph.cpp','src/cuda/ntt/checks.cpp','src/cuda/ntt/device/transform_kernels.cu')
$arithmetic=@('arithmetic_kernels','point_coop_kernels','point_coop_ladder_kernels') |
    ForEach-Object { 'src/cuda/stage2/device/'+$_+'.cu' }
$arithmetic += @('low','mid','high') | ForEach-Object { "src/cuda/stage2/eds/coop_tier_$_.cu" }
Check (@($inventory.groups.STAGE2_NTT).Count -eq 5 -and
    @(Compare-Object ($inventory.groups.STAGE2_NTT|Sort-Object) ($ntt|Sort-Object)).Count -eq 0 -and
    @($inventory.groups.STAGE2_ARITHMETIC).Count -eq 6 -and
    @(Compare-Object $inventory.groups.STAGE2_ARITHMETIC $arithmetic -SyncWindow 0).Count -eq 0) 'Stage2 arithmetic and NTT module membership'
$expectedProduction=@($inventory.groups.STAGE2_ENGINE)+@($inventory.groups.STAGE2_ARITHMETIC)+@($inventory.groups.STAGE2_NTT)
$engine=@('constants','context','host_wait','options','resources','plan','engine','batch','points','product','tree','remainder','s4','factors','checks','diagnostics','tune') | ForEach-Object { 'src/cuda/stage2/'+$_+'.cpp' }
$engine += 'src/cuda/ntt/module_dispatch.cpp'
$engine += @('src/cuda/stage2/device/two_axis.cu','src/cuda/stage2/device/type20_baby.cu')
$engine += @('device_context','coop_dispatch','middle_product','pipeline') |
    ForEach-Object { 'src/cuda/stage2/eds/'+$_+'.cpp' }
Check (@($inventory.groups.STAGE2_ENGINE).Count -eq 24 -and
    @(Compare-Object ($inventory.groups.STAGE2_ENGINE|Sort-Object) ($engine|Sort-Object)).Count -eq 0) 'Stage2 host module membership'
$expectedProduction=@($expectedProduction|Where-Object {$_})
$production=@($inventory.groups.STAGE2_PRODUCTION)
Check ($production.Count -eq $expectedProduction.Count -and
    @(Compare-Object ($production|Sort-Object) ($expectedProduction|Sort-Object)).Count -eq 0 -and
    @($inventory.groups.STAGE2_DEVELOPMENT).Count -eq 1 -and
    $inventory.groups.STAGE2_DEVELOPMENT[0] -eq 'tools/experiments/cuda/stage2_tree/worker.cu' -and
    @($production|Where-Object {$_ -like 'tools/*' -or $_ -like 'test/*'}).Count -eq 0) 'production and development source groups separate'
$set = Get-EcmStage2SourceSet $repo $inventory production @('include','src','src/cuda')
Check (-not @($set.Dependencies | Where-Object { $_ -match '^(test/|tools/(bench|experiments|test)/)' }).Count) 'actual production Stage2 source closure isolated'
Check (@($set.Dependencies | Where-Object { $_ -like '*.def' }).Count -ge 2) 'Stage2 definition tables present in source identity'
$stage1 = Get-Stage1ReleaseSources $repo
foreach ($name in @('src/cuda/dispatch/tiers.def','src/cuda/stage1/edwards/device_loop.inl','src/cuda/stage1/edwards/workflow.cpp')) {
    Check ($stage1.Contains($name)) "Stage1 release records $name"
}
$enabled = Get-Stage1ReleaseSources $repo -EnablePrac $true
Check ($enabled.Contains('src/common/stage1/montgomery/prac/ecm_prac_plan.cpp') -and $stage1.Contains('src/common/stage1/montgomery/prac/ecm_prac_plan.cpp') -and
    $enabled.Contains('src/cuda/stage1/montgomery/prac/runtime.cu') -and -not $stage1.Contains('src/cuda/stage1/montgomery/prac/runtime.cu')) 'host PRAC plan is shared while device PRAC follows explicit feature flag'
Reject { Assert-Stage1ReleaseSources ([pscustomobject]@{}) $stage1 } 'Stage1 source changed' 'missing release source entries rejected'
$moduleSource = Join-Path $fixture 'src/host_module.cpp'
$moduleHeader = Join-Path $fixture 'src/module_private.inc'
Write-Fixture $moduleSource "#include `"module_private.inc`"`n"
Write-Fixture $moduleHeader 'host module input'
$entries += [ordered]@{file=$moduleSource;directory=$fixture;command='cl /FoCMakeFiles/host_module.dir/module.obj'}
Write-Fixture (Join-Path $fixture 'build/compile_commands.json') ($entries | ConvertTo-Json)
Write-Fixture (Join-Path $fixture 'build/cuda_target_graph.json') '{"schema":1,"targets":{"ecm_cuda":["ecm_cuda","cuda_kernels","host_module"]}}'
New-Item -ItemType Directory -Path (Join-Path $fixture 'build/cuda_modules/stage1') -Force | Out-Null
Write-Fixture (Join-Path $fixture 'build/cuda_modules/stage1/modules.json') '{"schema":1,"tiers":"","modules":[]}'
$linked = Get-Stage1ReleaseSources $repo -BuildDir (Join-Path $fixture 'build')
Check ($linked.Contains((Get-EcmSourceKey $repo $moduleHeader))) 'linked host-module private includes enter Stage1 release identity'
Write-Fixture $moduleHeader 'changed host module input'
Reject { Assert-Stage1ReleaseSources $linked (Get-Stage1ReleaseSources $repo -BuildDir (Join-Path $fixture 'build')) } 'Stage1 source changed' 'linked host-module dependency mutation rejected'
$msvcHeader = Join-Path $fixture 'sdk/macro include.h'
New-Item -ItemType Directory -Force (Split-Path -Parent $msvcHeader) | Out-Null
Write-Fixture $msvcHeader 'SDK/macro include content'
$msvcObject = Join-Path $fixture 'build/host.obj'
Write-Fixture $msvcObject 'MSVC host object'
$msvcEntry = [pscustomobject]@{file=$moduleSource;directory=$fixture;output=$msvcObject;
    command="cl /std:c++17 /MT /EHsc /c `"$moduleSource`" /Fo`"$msvcObject`" /sourceDependencies `"$msvcObject.ecm-msvc.json`""}
$msvcDeps = [ordered]@{Version='1.2';Data=[ordered]@{Source=$moduleSource;Includes=@($msvcHeader);ImportedModules=@();ImportedHeaderUnits=@()}}
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
$msvcState = Get-EcmCompileState $fixture $msvcEntry
Save-EcmCompileState $msvcState
Check ($msvcState.source_hashes.Contains((Get-EcmSourceKey $fixture $msvcHeader))) 'MSVC compiler discovers macro and SDK includes with spaces'
Check (Test-EcmCompileState $msvcState) 'MSVC dependency record reused with unchanged inputs'
# New compiler dependencies may legitimately retire an old SDK/macro include.
# Recheck actual bytes, including relative keys under a different caller cwd.
$beforeRetirement=Get-EcmCompileState $fixture $msvcEntry
$msvcDeps.Data.Includes=@()
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
$afterRetirement=Get-EcmCompileState $fixture $msvcEntry
Assert-EcmCompileInputs $beforeRetirement $afterRetirement
Check $true 'retired unchanged compiler include accepted after real content recheck'
Check (-not (Test-EcmCompileState $afterRetirement)) 'retired include still invalidates the previous object fingerprint'
Check ($beforeRetirement.source_root -eq [IO.Path]::GetFullPath($fixture)) 'retired relative dependency resolved from its source root rather than caller cwd'
Write-Fixture $msvcHeader 'changed during compilation after retirement'
Reject { Assert-EcmCompileInputs $beforeRetirement $afterRetirement } 'Source changed during build' 'retired dependency changed during compilation rejected'
Remove-Item -LiteralPath $msvcHeader
Reject { Assert-EcmCompileInputs $beforeRetirement $afterRetirement } 'missing' 'retired dependency removed during compilation rejected'
Write-Fixture $msvcHeader 'SDK/macro include content'
$missingContext=[pscustomobject]@{source_hashes=$beforeRetirement.source_hashes}
Reject { Assert-EcmCompileInputs $missingContext $afterRetirement } 'without source root' 'unverifiable retired dependency fails closed'
$msvcDeps.Data.Includes=@($msvcHeader)
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
$sameInputs=Get-EcmCompileState $fixture $msvcEntry
Assert-EcmCompileInputs $beforeRetirement $sameInputs
Check $true 'unchanged active compiler includes remain accepted'
Write-Fixture $msvcHeader 'changed active include during compilation'
$changedInputs=Get-EcmCompileState $fixture $msvcEntry
Reject { Assert-EcmCompileInputs $beforeRetirement $changedInputs } 'Source changed during build' 'active compiler dependency mutation remains rejected'
Write-Fixture $msvcHeader 'SDK/macro include content'
$newHeader=Join-Path $fixture 'sdk/new compiler include.h'
Write-Fixture $newHeader 'newly discovered compiler dependency'
$msvcDeps.Data.Includes=@($msvcHeader,$newHeader)
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
$expandedInputs=Get-EcmCompileState $fixture $msvcEntry
Assert-EcmCompileInputs $beforeRetirement $expandedInputs
Check $true 'newly discovered compiler include remains accepted and enters the new fingerprint'
$msvcDeps.Data.Includes=@($msvcHeader)
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
$stamp = (Get-Item -LiteralPath $msvcHeader).LastWriteTimeUtc
Write-Fixture $msvcHeader 'changed SDK/macro include content'
(Get-Item -LiteralPath $msvcHeader).LastWriteTimeUtc = $stamp
Check (-not (Test-EcmCompileState (Get-EcmCompileState $fixture $msvcEntry))) 'MSVC discovered header content invalidates object despite preserved timestamp'
$msvcDeps.Data.Source=$source
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
Reject { Get-EcmCompileState $fixture $msvcEntry } 'Invalid MSVC compiler dependency' 'MSVC dependency file cannot identify another source'
$msvcDeps.Data.Source=$moduleSource; $msvcDeps.Data.ImportedModules=@('unexpected-module')
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
Reject { Get-EcmCompileState $fixture $msvcEntry } 'explicit build contract' 'unsupported MSVC module imports are rejected rather than ignored'
$msvcDeps.Data.ImportedModules=@();$msvcDeps.Version='future'
Write-Fixture "$msvcObject.ecm-msvc.json" ($msvcDeps | ConvertTo-Json -Depth 5)
Reject { Get-EcmCompileState $fixture $msvcEntry } 'Invalid MSVC compiler dependency' 'unknown MSVC dependency format fails closed'
$result = [ordered]@{complete=$true;checks=$tests.Count;tests=@($tests);gpu_runs=0}
$result | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $out 'result.json') -Encoding utf8
Write-Host "PASS: $($tests.Count) CUDA build identity mutation gates (CPU only)"
