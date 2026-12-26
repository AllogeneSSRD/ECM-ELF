"""Local deployment reuse, installation integrity and Windows build logging."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/build/internal"))
import local_reuse
from verify_local_payload import check_payload, sha256


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/experiments/tests"
        base.mkdir(parents=True, exist_ok=True)
        work = tempfile.TemporaryDirectory(prefix="local-reuse-", dir=base)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        (self.root / ".gitignore").write_text("*\n", encoding="ascii")
        self.install = self.root / "bin"
        self.stage = self.root / "cpu"
        self.build = self.root / "object cache"
        self.sources = self.root / "sources"
        for directory in (self.install, self.stage, self.build, self.sources):
            directory.mkdir()
        (self.sources / "input.h").write_bytes(b"old")
        (self.build / "CMakeCache.txt").write_bytes(b"cmake")
        for directory in (self.install, self.stage, self.build):
            (directory / "ecm.exe").write_bytes(b"image")
        for name in ("ecm.toml", "worktodo.txt"):
            (self.install / name).write_text(name)
        self.hashes = {"ecm.exe": sha256(self.install / "ecm.exe")}
        for name in ("ecm.readme.toml", "example/ecm.example.toml"):
            for directory in (self.install, self.stage):
                (directory / name).parent.mkdir(exist_ok=True)
                (directory / name).write_text(name)
            self.hashes[name] = sha256(self.install / name)
        self.receipt = self.install / "build-manifest.json"
        self.receipt.write_text(json.dumps(dict(schema=2, complete=True, component="cpu",
            components={"cpu": str(self.build)}, payload_sha256=self.hashes)))

    def call(self, action, *options):
        args = ["reuse", action, str(self.stage), str(self.install), "--component", "cpu", str(self.build), *options]
        with patch.object(sys, "argv", args), patch.object(local_reuse, "inputs",
                lambda *_: local_reuse.tree(self.sources)), patch.object(local_reuse.subprocess,
                "check_output", return_value=b"head"), redirect_stdout(StringIO()):
            return local_reuse.main()

    def seed(self):
        self.assertEqual(self.call("probe", "--force"), 3)
        self.assertEqual(self.call("record"), 0)
        self.assertEqual(self.call("probe"), 0)

    def test_content_and_membership(self):
        self.seed()
        source = self.sources / "input.h"
        stamp = source.stat()
        source.write_bytes(b"new")
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(self.call("probe"), 3)
        self.seed()
        extra = self.sources / "new.cpp"
        extra.write_bytes(b"extra")
        self.assertEqual(self.call("probe"), 3)
        self.seed()
        extra.unlink()
        self.assertEqual(self.call("probe"), 3)

    def test_changed_during_build_and_incomplete_receipt(self):
        self.assertEqual(self.call("probe"), 3)
        (self.sources / "input.h").write_bytes(b"edited while building")
        self.call("record")
        self.assertEqual(self.call("probe"), 3)
        self.seed()
        self.receipt.write_text(self.receipt.read_text().replace("true", "false"))
        self.assertEqual(self.call("probe"), 3)

    def test_force_environment_and_component_changes(self):
        self.seed()
        self.assertEqual(self.call("probe", "--force"), 3)
        self.assertEqual(self.call("probe"), 3)
        self.seed()
        with patch.dict(os.environ, {"CL": "/DLOCAL_REUSE_TEST"}):
            self.assertEqual(self.call("probe"), 3)
        self.seed()
        (self.build / "CMakeCache.txt").write_bytes(b"new flags")
        self.assertEqual(self.call("probe"), 3)
        self.seed()
        (self.build / "ecm.exe").write_bytes(b"new image")
        self.assertEqual(self.call("probe"), 3)

    def test_malformed_records(self):
        for path in (self.stage / "reuse.json", self.receipt):
            with self.subTest(path=path):
                self.seed()
                path.write_bytes(b"{")
                self.assertEqual(self.call("probe"), 3)

    def test_workflow_presets_and_upgrade(self):
        script = self.root / "presets.ps1"
        script.write_text("""param($Repo, $Root)
$ErrorActionPreference = 'Stop'
. (Join-Path $Repo 'tools/build/internal/release_payload.ps1')
foreach ($component in 'All','Cpu','GuiV2','GuiV3','OpenCl','Cuda') {
    $dir = Join-Path $Root $component
    [void][IO.Directory]::CreateDirectory($dir)
    [IO.File]::WriteAllText((Join-Path $dir 'worktodo.txt'), 'private queue')
    $files = @(Copy-EcmWorkflowExamples $Repo $dir)
    if ($files.Count -ne 5 -or 'ecm.readme.toml' -notin $files -or 'example/ecm.example.toml' -notin $files) {
        throw 'Expected the root reference, commented example, two presets and sample queue'
    }
    Initialize-EcmWorkingConfig $Repo $dir $component
    $live = Join-Path $dir 'ecm.toml'
    [IO.File]::Copy($live, (Join-Path $dir 'first.toml'))
    [IO.File]::WriteAllText($live, 'user data')
    Copy-EcmWorkflowExamples $Repo $dir | Out-Null
    Initialize-EcmWorkingConfig $Repo $dir $component
}
""", encoding="utf-8")
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(script), str(ROOT), str(self.root)], check=True)
        for component in ("All", "Cpu", "GuiV2", "GuiV3", "OpenCl", "Cuda"):
            folder = self.root / component
            hardware = "gpu" if component in ("OpenCl", "Cuda") else "cpu"
            with self.subTest(component=component):
                self.assertEqual((folder / "ecm.readme.toml").read_bytes(),
                                 (ROOT / "config/ecm.readme.toml").read_bytes())
                self.assertEqual((folder / "example/ecm.example.toml").read_bytes(),
                                 (ROOT / "config/ecm.toml.example").read_bytes())
                self.assertFalse((folder / "ecm.toml.example").exists())
                for name in ("ecm.cpu.toml", "ecm.gpu.toml"):
                    self.assertEqual((folder / "example" / name).read_bytes(),
                                     (ROOT / "config" / name).read_bytes())
                self.assertEqual((folder / "example/worktodo.txt").read_bytes(),
                                 (ROOT / "config/worktodo.example.txt").read_bytes())
                self.assertEqual((folder / "worktodo.txt").read_bytes(), b"private queue")
                self.assertFalse((folder / "resource/config").exists())
                raw = (folder / "first.toml").read_bytes()
                self.assertEqual(raw, (ROOT / "config" / f"ecm.{hardware}.default").read_bytes())
                self.assertEqual(tomllib.loads(raw.decode("utf-8")), {
                    "config_version": 4, "shared": {"worker_count": 1},
                    "stage1": {"hardware": hardware}, "stage2": {"hardware": hardware},
                })
                self.assertEqual(raw.count(b"  # "), 3)
                self.assertEqual((folder / "ecm.toml").read_bytes(), b"user data")
                text = (folder / "example" / f"ecm.{hardware}.toml").read_text(encoding="utf-8")
                data = tomllib.loads(text)
                self.assertEqual(data["shared"], {"worker_count": 1, "worktodo_file": "worktodo.txt"})
                self.assertEqual(data["worker"], {"1": {"autostart": False}})
                self.assertEqual(data["primenet"], {"enabled": False})
                self.assertEqual(data["stage1"]["hardware"], hardware)
                self.assertEqual(data["stage2"]["hardware"], hardware)
                self.assertEqual(data["stage1"]["stage1_save_dir"], ".")
                for line in text.splitlines():
                    self.assertFalse(line.strip().startswith("#"), line)
                    if "=" in line and not line.startswith("config_version"):
                        self.assertRegex(line, r"  # .+: .+ \| default=.+", line)

    def test_parallel_first_install(self):
        names = [f"resource/opencl/kernels/{i}.clh" for i in range(24)]
        for name in names:
            path = self.stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name, encoding="ascii")
        hashes = check_payload(self.stage, names, 5, 1, quiet=True)
        self.assertEqual(check_payload(self.install, names, 5, 1, hashes, self.stage, quiet=True), hashes)
        with self.assertRaisesRegex(ValueError, "Payload path escapes"):
            check_payload(self.install, ["../escape/file"], 5, 1, {"../escape/file": "x"}, self.stage, quiet=True)
        self.assertFalse((self.install.parent / "escape").exists())

    def test_working_data_and_corrupt_output(self):
        self.seed()
        for name in ("ecm.toml", "worktodo.txt"):
            (self.install / name).write_bytes(b"user data")
        self.assertEqual(self.call("probe", "--jobs", "1"), 0)
        for name in ("ecm.readme.toml", "example/ecm.example.toml"):
            (self.install / name).unlink()
            self.assertEqual(self.call("probe"), 3)
            check_payload(self.install, self.hashes, 2, 1, self.hashes, self.stage, quiet=True)
            self.seed()
        (self.install / "ecm.exe").write_bytes(b"wrong")
        self.assertEqual(self.call("probe"), 3)
        check_payload(self.install, self.hashes, 2, 1, self.hashes, self.stage, quiet=True)
        self.assertEqual((self.install / "ecm.exe").read_bytes(), b"image")
        self.assertEqual((self.install / "worktodo.txt").read_bytes(), b"user data")
        self.seed()
        (self.install / "ecm.exe").unlink()
        self.assertEqual(self.call("probe"), 3)

    def test_verify_once_and_fail_before_replacement(self):
        destination = self.install / "ecm.exe"
        stamp = destination.stat().st_mtime_ns
        output = StringIO()
        with redirect_stdout(output):
            check_payload(self.stage, list(self.hashes), 2, 1, quiet=True)
            check_payload(self.install, list(self.hashes), 2, 1, self.hashes, self.stage)
        self.assertEqual(output.getvalue().count("== Verify"), 1)
        self.assertEqual(stamp, destination.stat().st_mtime_ns)
        destination.write_bytes(b"existing")
        (self.stage / "ecm.exe").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Staged payload changed"):
            check_payload(self.install, self.hashes, 2, 1, self.hashes, self.stage, quiet=True)
        self.assertEqual(destination.read_bytes(), b"existing")
        with self.assertRaisesRegex(ValueError, "escapes"):
            check_payload(self.install, ["../outside"], 2, 1, {"../outside": "x"}, self.stage, quiet=True)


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
    def test_ninja_resolution_priority(self):
        base = ROOT / "data/experiments/tests"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            work = Path(directory)
            (work / ".gitignore").write_text("*\n", encoding="ascii")
            paths = ["explicit/ninja.exe", "path with spaces/ninja.exe",
                     "Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"]
            for name in paths:
                file = work / name
                file.parent.mkdir(parents=True)
                file.touch()
            script = work / "ninja-path.ps1"
            script.write_text("""
param($Helper)
$ErrorActionPreference = 'Stop'
. $Helper
$vc = @{VcVars = "$PSScriptRoot/VC/Auxiliary/Build/vcvars64.bat"}
$explicit = Join-Path $PSScriptRoot 'explicit/ninja.exe'
$first = Join-Path $PSScriptRoot 'path with spaces/ninja.exe'
$bundled = Join-Path $PSScriptRoot 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$env:PATH = '"{0}";{1}' -f (Split-Path $first), (Split-Path $explicit)
if ((Get-EcmLocalNinja $explicit $vc) -ne $explicit) { throw 'explicit override lost' }
if ((Get-EcmLocalNinja '' $vc) -ne $first) { throw 'PATH order lost' }
$env:PATH = $PSScriptRoot
if ((Get-EcmLocalNinja '' $vc) -ne $bundled) { throw 'bundled ninja not found' }
""", encoding="ascii")
            subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(script), str(ROOT / "tools/build/internal/local_backend.ps1")],
                           check=True, timeout=30)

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
