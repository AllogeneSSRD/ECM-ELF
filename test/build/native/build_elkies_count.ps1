#Requires -Version 5.1
param([string]$Build='build_dev/build_elkies_count',[string]$GmpRoot='third_party/gmp-zen3/dist')
$ErrorActionPreference='Stop'
$repo=Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
Set-Location $repo
$Build=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
$GmpRoot=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($GmpRoot)
$vcvars=Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
if(-not $vcvars){throw 'MSVC x64 tools not found'}
if(-not (Test-Path -LiteralPath (Join-Path $GmpRoot 'lib/gmp.lib'))){throw 'GMP import library not found'}
. (Join-Path $PSScriptRoot '../../../tools/build/internal/build_directory.ps1')
Initialize-EcmBuildDirectory $Build
$exe=Join-Path $Build 'elkies_count.exe'
$flags='/O2 /MD /std:c++17'
# Only the bundled x64 GMP has a verified private low-product ABI.
$runtime=(Get-FileHash -LiteralPath (Join-Path $GmpRoot 'bin/gmp-10.dll')).Hash
if($runtime -eq '969F0E96AC587DEDFECF611CA3442FC7211F9218F1A553214C83548DCDBCFD6E'){
    $flags+=' /DECM_GMP_MULLO'
}
$command='cl.exe /nologo '+$flags+' /EHsc /W4 /utf-8 /I src /I include /I "'+$GmpRoot+'/include" src/common/group_order/group_order.cpp tools/ecm_dataset/elkies_count.cpp /Fo"'+$Build+'/" /Fe"'+$exe+'" /link /LIBPATH:"'+$GmpRoot+'/lib" gmp.lib'
$file=Join-Path $Build 'build.cmd'
[IO.File]::WriteAllText($file,"@echo off`r`ncall `"$($vcvars.FullName)`" >nul 2>&1`r`nif errorlevel 1 exit /b 1`r`n$command`r`n",[Text.UTF8Encoding]::new($false))
& cmd.exe /d /c $file 2>&1 | Out-File (Join-Path $Build 'build.log') -Encoding utf8
if($LASTEXITCODE -ne 0){Get-Content (Join-Path $Build 'build.log') -Tail 50;throw 'Elkies count compilation failed'}
Copy-Item -LiteralPath (Join-Path $GmpRoot 'bin/gmp-10.dll') -Destination $Build -Force
$hashes=[ordered]@{}
foreach($source in @('src/common/group_order/elkies/field.h','src/common/group_order/elkies/packed_power.h','src/common/group_order/elkies/polynomial.h','src/common/group_order/elkies/isogeny.h','src/common/group_order/elkies/eigen.h','src/common/group_order/elkies/count.h','src/common/group_order/elkies/counter.h','src/io/json.h','src/common/group_order/group_order.h','src/common/group_order/group_order.cpp','src/common/curve/edwards.h','tools/ecm_dataset/elkies_count.cpp','test/build/native/build_elkies_count.ps1')){
    $hashes[$source]=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
}
$compilerVersion=& cmd.exe /d /c ('call "'+$vcvars.FullName+'" >nul 2>&1 && cl.exe 2>&1') | Out-String
[ordered]@{exe=$exe;sha256=(Get-FileHash -LiteralPath $exe).Hash;runtime_sha256=(Get-FileHash -LiteralPath (Join-Path $Build 'gmp-10.dll')).Hash;sources=$hashes;compiler=$compilerVersion.Trim();flags=$flags;cuda_required=$false}|ConvertTo-Json -Depth 5|Set-Content (Join-Path $Build 'manifest.json') -Encoding utf8
Write-Host "Built $exe"
