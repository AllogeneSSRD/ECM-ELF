# Sequential MSVC flag sweep for the Edwards speed benchmark (M991 B1=1e6 w=8).
$sets = @(
    @{ Tag="O2";            Flags="/O2" },
    @{ Tag="O2_AVX2";       Flags="/O2 /arch:AVX2" },
    @{ Tag="O2_AVX512";     Flags="/O2 /arch:AVX512" },
    @{ Tag="O2_GL";         Flags="/O2 /GL" },
    @{ Tag="O2_AMD64";      Flags="/O2 /favor:AMD64" },
    @{ Tag="Ox";            Flags="/Ox" },
    @{ Tag="O2_GL_AVX2";    Flags="/O2 /GL /arch:AVX2" }
)

$failures = 0
foreach ($set in $sets) {
    Write-Host "=== $($set.Tag) ($($set.Flags)) ==="
    try {
        & (Join-Path $PSScriptRoot 'build_speed.ps1') @set
    } catch {
        Write-Warning $_
        $failures++
    }
}
if ($failures) { throw "$failures benchmark configurations failed." }
