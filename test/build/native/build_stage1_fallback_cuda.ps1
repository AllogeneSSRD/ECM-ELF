#Requires -Version 5.1
param([string]$WorkerBuild='build_local/stage1')
$ErrorActionPreference='Stop'
& (Join-Path $PSScriptRoot '../../../tools/build/internal/build_legacy_stage1.ps1') -BuildDir $WorkerBuild -HostOnly
if($LASTEXITCODE){throw 'Stage1 CUDA fallback host build failed'}
