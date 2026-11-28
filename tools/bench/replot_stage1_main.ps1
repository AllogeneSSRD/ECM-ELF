param(
    [string]$BenchmarkRoot,
    [string]$GmpEcmCgbn,
    [string]$OutputDirectory,
    [string]$VersionOutputDirectory,
    [string]$VersionSummary,
    [switch]$Publish
)

& (Join-Path $PSScriptRoot 'stage1/plot_ntt_cgbn_prime95.ps1') @PSBoundParameters
