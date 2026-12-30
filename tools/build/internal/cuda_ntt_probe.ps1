# Production NTT consumers compile/link the explicit inventory, never a copied
# implementation header. Per-thread experiments build every unit with that ABI.
function Invoke-EcmNttProbeBuild {
    param([string]$Repo,[string]$Build,[string]$Arch,[string]$Source,[string]$Name,
          [ValidateSet('legacy','per-thread')][string]$DefaultStream='legacy',
          [string]$WorkerBuild='',[string]$ModuleBuild='',[string]$Gmp='third_party/gmp-fat/dist',
          [ValidateSet('STAGE2_NTT','STAGE2_ARITHMETIC')][string]$ModuleGroup='STAGE2_NTT',
          [string[]]$AdditionalProductionSources=@(),[string[]]$ExtraSources=@(),[string[]]$Defines=@(),
          [string[]]$LocalDefines=@(),[switch]$LocalConformingPreprocessor,[switch]$Stage1Selector,[ValidateRange(1,64)][int]$SplitCompile=1)
    . (Join-Path $PSScriptRoot 'cuda_toolchain.ps1')
    . (Join-Path $PSScriptRoot 'cuda_build_state.ps1')
    $cuda=Resolve-EcmCudaToolkit -Archs $Arch
    $vc=Resolve-EcmVcEnvironment $cuda
    $Build=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Build)
    $Gmp=Resolve-EcmSourcePath $Repo $Gmp
    $inventory=Get-EcmCudaInventory $Repo
    $moduleSources=@($inventory.groups.$ModuleGroup)+$AdditionalProductionSources
    $sources=@($Source)+$ExtraSources+$moduleSources
    $dirs=@((Join-Path $Gmp 'include'),'include','src','src/cuda')
    $deps=@(Get-EcmSourceClosure $Repo $sources $dirs)
    foreach($dep in $deps) {
        if($dep -match '^(src|kernels|include|tools)/' -and [IO.Path]::GetExtension($dep) -in @('.cu','.cuh','.cpp','.h')) {
            $body=[IO.File]::ReadAllText((Resolve-EcmSourcePath $Repo $dep))
            if($body -match '(?m)^\s*#\s*include\s*"[^"\r\n]+\.(cu|cpp|inl)"') {
                throw "Probe includes an implementation instead of linking a module: $dep"
            }
        }
    }
    $deps+=@('tools/build/internal/cuda_ntt_probe.ps1','tools/build/internal/sources.cmake',
             'tools/build/internal/cuda_build_state.ps1','tools/build/internal/cuda_toolchain.ps1','tools/build/internal/build_directory.ps1')
    if($Stage1Selector) {
        $deps+=@('CMakeLists.txt','third_party/prpll/CMakeLists.txt','tools/build/internal/bundle_prpll.py',
                 'src/cuda/stage1/ntt/prpll_nvrtc_win.cpp','tools/build/internal/nmake_host_dependencies.cmake',
                 'test/build/native/build_ntt_probe.ps1','tools/build/internal/local_backend.ps1')
        $deps+=@(Get-ChildItem -LiteralPath (Join-Path $Repo 'third_party/prpll/src') -Recurse -File |
            ForEach-Object { Get-EcmSourceKey $Repo $_.FullName })
    }
    $hashes=Get-EcmSourceHashes $Repo $deps
    . (Join-Path $PSScriptRoot 'build_directory.ps1')
    Initialize-EcmBuildDirectory $Build
    $objects=@();$objectHashes=[ordered]@{};$moduleObjects=[ordered]@{};$compile=@();$watch=[Diagnostics.Stopwatch]::StartNew()
    if($WorkerBuild -and $ModuleBuild){throw 'Choose WorkerBuild or ModuleBuild, not both'}
    if($ModuleBuild) {
        # Reuse an independently built, explicitly mapped module set. Local
        # probe defines never affect these objects; all module dependencies,
        # common defines, ABI and object bytes must still match current input.
        $ModuleBuild=Resolve-EcmSourcePath $Repo $ModuleBuild
        $cached=Get-Content (Join-Path $ModuleBuild 'manifest.json') -Raw|ConvertFrom-Json
        if($cached.ntt_abi_schema -ne 1 -or $cached.architecture -ne $Arch -or
           $cached.default_stream -ne $DefaultStream -or $cached.gl_fixed_mode -ne 3 -or
           $cached.production_module_group -ne $ModuleGroup -or
           (@($cached.ntt_defines) -join "`n") -ne (@($Defines) -join "`n") -or
           (@($cached.production_sources) -join "`n") -ne ($moduleSources -join "`n") -or
           $cached.gmp_dll_sha256 -ne (Get-FileHash (Join-Path $Gmp 'bin/gmp-10.dll')).Hash) {throw 'Cached module ABI differs'}
        $moduleDeps=Get-EcmSourceClosure $Repo $moduleSources $dirs
        foreach($dep in $moduleDeps) {
            if(-not $cached.sources.$dep -or $cached.sources.$dep -ne $hashes[$dep]){throw "Cached module dependency changed: $dep"}
        }
        foreach($src in $moduleSources) {
            $obj=$cached.module_objects.$src
            $digest=$cached.compiled_objects.$obj
            if(-not $digest){$digest=$cached.production_objects.$obj}
            if(-not $obj -or -not $digest -or -not (Test-Path -LiteralPath $obj) -or
               (Get-FileHash -LiteralPath $obj).Hash -ne $digest){throw "Cached module object changed: $src"}
            $objects+=('"'+$obj+'"');$objectHashes[$obj]=$digest;$moduleObjects[$src]=$obj
        }
        $sources=@($Source)+$ExtraSources
    }
    if($WorkerBuild) {
        if($DefaultStream -ne 'legacy'){throw 'Production objects use the legacy default stream'}
        $WorkerBuild=Resolve-EcmSourcePath $Repo $WorkerBuild
        $worker=Get-Content (Join-Path $WorkerBuild 'build_manifest.json') -Raw | ConvertFrom-Json
        if($worker.engine -ne 'production' -or $worker.architecture -ne $Arch -or $worker.gl_fixed_mode -ne 3 -or
           $worker.add_sub_mask -ne 1 -or $worker.outer_unroll_u -ne 0 -or $worker.gmp_root -ne $Gmp){throw 'Worker ABI differs'}
        $set=Get-EcmStage2SourceSet $Repo $inventory production $dirs
        Assert-EcmBuildUnits $Repo $WorkerBuild $worker $set.Sources $dirs -Production
        foreach($src in $moduleSources) {
            $obj=$worker.compile_units.$src.entry.output
            if(-not $obj){throw "Missing production module object: $src"}
            $objects+=('"'+$obj+'"');$objectHashes[$obj]=(Get-FileHash $obj).Hash;$moduleObjects[$src]=$obj
        }
        $sources=@($Source)+$ExtraSources
    }
    $exe=Join-Path $Build ($Name+'.exe')
    $compiledObjects=[ordered]@{}
    if ($Stage1Selector) {
        # The selector also reaches runtime tuning, the scalar cache and the PRPLL builder.
        # Use the NTT-only worker inventory and its private CMake dependencies.
        . (Join-Path $PSScriptRoot 'local_backend.ps1')
        $ninja=Get-EcmLocalNinja '' $vc
        if(-not $ninja){throw 'The standalone selector needs Ninja'}
        Assert-EcmCmakeToolchain $Build $cuda $vc
        $cachedObjects=($moduleObjects.Values -join ';').Replace('\','/')
        $flags=@('-G','Ninja',"-DCMAKE_MAKE_PROGRAM=$ninja",'-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
            '-DECM_STAGE1_DLL_PILOT=ON','-DECM_ENABLE_CUDA=ON','-DECM_CUDA_STAGE1_BACKENDS=ntt',
            '-DECM_CUDA_NTT_PROBE_ONLY=ON','-DECM_BUILD_TOOLS=OFF','-DECM_BUILD_TESTS=OFF',
            '-DECM_BUILD_GUI=OFF','-DECM_BUILD_GUI_V2=OFF',"-DECM_WINDOWS_GMP_ROOT=$Gmp",
            "-DCMAKE_C_COMPILER=$($vc.Compiler)","-DCMAKE_CXX_COMPILER=$($vc.Compiler)",
            "-DCMAKE_CUDA_COMPILER=$($cuda.Nvcc)","-DCMAKE_CUDA_HOST_COMPILER=$($vc.Compiler)",
            "-DCMAKE_CUDA_FLAGS=--split-compile=$SplitCompile","-DECM_CUDA_ARCHITECTURES=$($Arch.Substring(3))",
            "-DECM_NTT_PROBE_OBJECTS=$cachedObjects")
        $argsText=($flags | ForEach-Object {'"'+$_+'"'}) -join ' '
        $batch=Join-Path $Build 'compile.cmd'
        $log=Join-Path $Build 'build.log'
        $commands=@('@echo off','set VSLANG=1033',$vc.Setup,'if errorlevel 1 exit /b 1',
            ('cmake -S "'+$Repo+'" -B "'+$Build+'" '+$argsText),'if errorlevel 1 exit /b 1',
            ('cmake --build "'+$Build+'" --target '+$Name+' --parallel 6'))
        [IO.File]::WriteAllLines($batch,$commands,[Text.UTF8Encoding]::new($false))
        & cmd.exe /d /c $batch 2>&1 | Out-File $log -Encoding utf8
        if($LASTEXITCODE -ne 0){Get-Content $log -Tail 20;throw "Selector build failed: $Source"}
        $units=Get-Content (Join-Path $Build 'compile_commands.json') -Raw | ConvertFrom-Json
        $built=@{}
        foreach($unit in $units) {
            if($unit.output.Replace('\','/') -notmatch "CMakeFiles/($Name|ecm_prpll_builder)\.dir/"){continue}
            $src=Get-EcmSourceKey $Repo (Resolve-EcmSourcePath $unit.directory $unit.file)
            $obj=Resolve-EcmSourcePath $unit.directory $unit.output
            $compiledObjects[$obj]=(Get-FileHash -LiteralPath $obj).Hash
            $built[$src]=$obj
            if($src -in $moduleSources){$moduleObjects[$src]=$obj}
        }
        foreach($src in $sources) {
            if(-not $built[$src]){throw "Missing selector unit: $src"}
        }
    } else {
        $names=Get-EcmObjectNames $sources
        foreach($src in $sources) {
            $obj=Join-Path $Build ($names[$src]+'.obj')
            $unitDefines=@($Defines)
            $localFlags=''
            if($src -notin $moduleSources){
                $unitDefines+=@($LocalDefines)
                if($LocalConformingPreprocessor){$localFlags='-Xcompiler /Zc:preprocessor'}
            }else{$moduleObjects[$src]=$obj}
            $compile+=('"'+$cuda.Nvcc+'" -ccbin "'+$vc.Compiler+'" -std=c++17 -O3 --default-stream '+$DefaultStream+
                ' --split-compile='+$SplitCompile+' -arch='+$Arch+' -DNTT_GL_FIXED_MODE=3 -DNTT_GL_ADD_SUB_MASK=1 -DNTT_OUTER_UNROLL_U=0'+
                ' '+(($unitDefines|ForEach-Object {'-D'+$_}) -join ' ')+
                ' -I "'+$Repo+'/include" -I "'+$Repo+'/src" -I "'+$Gmp+'/include" -Xcompiler /utf-8 -Xcompiler /wd4819 '+$localFlags+' -c "'+$src+'" -o "'+$obj+'"')
            $compile+='if errorlevel 1 exit /b 1';$objects+=('"'+$obj+'"')
        }
        $compile+=('"'+$cuda.Nvcc+'" -ccbin "'+$vc.Compiler+'" '+($objects -join ' ')+' -L "'+$Gmp+'/lib" -lgmp -o "'+$exe+'"')
        $batch=Join-Path $Build 'compile.cmd';$log=Join-Path $Build 'build.log'
        [IO.File]::WriteAllText($batch,("@echo off`r`n$($vc.Setup)`r`nif errorlevel 1 exit /b 1`r`n"+($compile -join "`r`n")+"`r`n"),[Text.UTF8Encoding]::new($false))
        . (Join-Path $PSScriptRoot 'cuda_timing.ps1')
        Enable-EcmNvccBatchTiming $batch $Build
        & cmd.exe /d /c $batch 2>&1 | Out-File $log -Encoding utf8
        if($LASTEXITCODE -ne 0){Get-Content $log -Tail 40;throw "NTT consumer build failed: $Source"}
        foreach($src in $sources) {
            $obj=Join-Path $Build ($names[$src]+'.obj')
            $compiledObjects[$obj]=(Get-FileHash $obj).Hash
        }
    }
    foreach($dep in $hashes.Keys){if((Get-FileHash (Resolve-EcmSourcePath $Repo $dep)).Hash -ne $hashes[$dep]){throw "Source changed: $dep"}}
    foreach($obj in $objectHashes.Keys){if((Get-FileHash $obj).Hash -ne $objectHashes[$obj]){throw "Production object changed: $obj"}}
    Copy-Item (Join-Path $Gmp 'bin/gmp-10.dll') $Build -Force
    $watch.Stop()
    [ordered]@{sha256=(Get-FileHash $exe).Hash;architecture=$Arch;default_stream=$DefaultStream;
        gl_fixed_mode=3;production_runtime=($ModuleGroup -eq 'STAGE2_NTT');production_module_group=$ModuleGroup;
        build_seconds=$watch.Elapsed.TotalSeconds;toolkit=$cuda.VersionText;msvc=$vc.Version;
        gmp_dll_sha256=(Get-FileHash (Join-Path $Build 'gmp-10.dll')).Hash;sources=$hashes;
        production_sources=$moduleSources;extra_sources=$ExtraSources;defines=$Defines;
        ntt_abi_schema=1;ntt_defines=@($Defines);local_defines=@($LocalDefines);local_conforming_preprocessor=[bool]$LocalConformingPreprocessor;module_objects=$moduleObjects;
        production_objects=$objectHashes;compiled_objects=$compiledObjects;worker=$WorkerBuild;module_build=$ModuleBuild} |
        ConvertTo-Json -Depth 6 | Set-Content (Join-Path $Build 'manifest.json') -Encoding utf8
    Write-Host "built $exe"
}
