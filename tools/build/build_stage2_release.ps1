#Requires -Version 5.1
[CmdletBinding()]
param(
    [ValidateSet('all','cu11.8','cu12.6')][string]$Profile='all',
    [ValidateSet('grouped')][string]$KernelLayout='grouped',
    [string]$BuildRoot='build_dev', [string]$OutDir='release',
    [ValidateRange(1,64)][int]$VerifyJobs=8,
    [ValidateRange(1,64)][int]$Jobs=16,
    [string]$Gmp='', [string]$Cuda118Root='', [string]$Cuda126Root='', [string]$VcVars='',
    [switch]$SkipBuild
)
$parameters=@{Profile=$Profile;Component='stage2';Stage2KernelLayout=$KernelLayout;BuildRoot=$BuildRoot;OutDir=$OutDir;Jobs=$Jobs;VerifyJobs=$VerifyJobs;SkipBuild=$SkipBuild;SkipPackage=$true}
foreach($name in @('Gmp','Cuda118Root','Cuda126Root','VcVars')) {if(Get-Variable $name -ValueOnly){$parameters[$name]=Get-Variable $name -ValueOnly}}
& (Join-Path $PSScriptRoot 'build_release.ps1') @parameters
exit $LASTEXITCODE
