#Requires -Version 5.1
param([string]$BuildDir='build_local/gui-v2', [string]$VcVars='', [string]$VulkanRoot='', [string]$BackendRoot='', [string]$OpenSslRoot='')
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '../test/build_gui_v2.ps1') -BuildDir $BuildDir -VcVars $VcVars -VulkanRoot $VulkanRoot -BackendRoot $BackendRoot -OpenSslRoot $OpenSslRoot
exit $LASTEXITCODE
