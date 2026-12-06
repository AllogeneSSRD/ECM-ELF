"""Exercise the local build logger from Windows PowerShell with a legacy code page."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = """
param([string]$Directory, [string]$Helper)
$ErrorActionPreference = 'Stop'
$logs = $Directory
. $Helper
$originalEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [Text.Encoding]::GetEncoding(936)
    $commands = @(
        ('type "{0}"' -f (Join-Path $Directory 'stdout.txt')),
        ('type "{0}" 1>&2' -f (Join-Path $Directory 'stderr.txt'))
    )
    Invoke-EcmLocalBatch $Directory 'success' ($commands + 'exit /b 0')
    if ([Console]::OutputEncoding.CodePage -ne 936) { throw 'Success changed the caller encoding' }

    try {
        Invoke-EcmLocalBatch $Directory 'failure' ($commands + 'exit /b 17')
        throw 'The build failure was not reported'
    } catch {
        if ($_.Exception.Message -notlike 'Local failure failed (17).*') { throw }
    }
    if ([Console]::OutputEncoding.CodePage -ne 936) { throw 'Failure changed the caller encoding' }
} finally {
    [Console]::OutputEncoding = $originalEncoding
}
"""


@unittest.skipUnless(sys.platform == "win32", "Windows local build")
class LocalBuildOutputTests(unittest.TestCase):
    def test_utf8_diagnostics_from_both_streams(self):
        base = ROOT / "data" / "experiments"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="local-build-output-", dir=base) as directory:
            work = Path(directory)
            (work / ".gitignore").write_text("*\n", encoding="ascii")
            script = work / "fixture.ps1"
            script.write_text(FIXTURE, encoding="ascii")
            stdout = 'warning C4458: “status”的声明隐藏了类成员'
            stderr = 'note: 参见“App::status”的声明'
            (work / "stdout.txt").write_text(stdout + "\n", encoding="utf-8", newline="\r\n")
            (work / "stderr.txt").write_text(stderr + "\n", encoding="utf-8", newline="\r\n")
            helper = ROOT / "tools" / "build" / "internal" / "local_backend.ps1"
            completed = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 str(script), str(work), str(helper)],
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            for name in ("success", "failure"):
                output = (work / f"{name}.log").read_text(encoding="utf-8-sig").splitlines()
                self.assertCountEqual(output, [stdout, stderr])


if __name__ == "__main__":
    unittest.main()
