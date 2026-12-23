"""Exercise GUI v2 config synchronization through the actual PowerShell entry."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
GENERATORS = ('generate_ecm_config', 'generate_gui_v2_state', 'generate_gui_v2_localization')


class GuiSchemaTests(unittest.TestCase):
    def test_preferences_and_gui_only_defaults(self):
        schema = json.loads((ROOT / 'config/ecm_options.json').read_text(encoding='utf-8'))
        self.assertTrue(schema['gui_preferences']['fields'])
        for key in ('gpu_clock_ranges', 'group_order_gp'):
            with self.subTest(key=key):
                matches = [option for option in schema['options']
                           if option['owner'] == 'gui' and option['key'] == key]
                self.assertEqual(len(matches), 1)
                option = matches[0]
                self.assertEqual(option['field'], key)
                self.assertEqual(option['type'], 'string')
                self.assertEqual(option['default'], '')
                self.assertEqual(option['parser'], 'gui')


@unittest.skipUnless(sys.platform == 'win32', 'Windows GUI build entry')
class GuiPrebuildTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'data/experiments/gui_v2_prebuild_20261031/fixtures'
        base.mkdir(parents=True, exist_ok=True)
        (base / '.gitignore').write_bytes(b'*\n')
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.repo = Path(self.temp.name)
        build = self.repo / 'tools/build'
        (build / 'internal').mkdir(parents=True)
        shutil.copy2(ROOT / 'tools/build/internal/build_gui_v2.ps1', build / 'internal/build_gui_v2.ps1')
        (build / 'internal/gmp_dependency.ps1').write_text(
            'function Resolve-EcmGmp([string]$Repo,[string]$Gmp,[switch]$Release) {\n'
            'Add-Content -LiteralPath (Join-Path $Repo "visits.txt") -Value dependency\n'
            'throw "fixture dependency boundary"\n}\n', encoding='utf-8')
        for relative in ('bin/libssl-3-x64.dll', 'bin/libcrypto-3-x64.dll', 'share/openssl/copyright'):
            fixture = self.repo / 'openssl' / relative
            fixture.parent.mkdir(parents=True, exist_ok=True)
            fixture.write_bytes(b'fixture')
        gen = self.repo / 'tools/gen'
        gen.mkdir()
        for name in GENERATORS:
            (gen / (name + '.py')).write_text(
                'from pathlib import Path\nimport sys\n'
                'repo=Path(__file__).resolve().parents[2]\n'
                'name=Path(__file__).stem\n'
                'with (repo/"visits.txt").open("a") as log:log.write(name+"\\n")\n'
                'raise SystemExit(17 if (repo/(name+".fail")).exists() else 0)\n', encoding='utf-8')

    def tearDown(self):
        self.temp.cleanup()

    def run_entry(self, cwd):
        target = self.repo / 'build with spaces'
        # Let Windows PowerShell discover its own modules when launched from pwsh.
        env = os.environ.copy()
        env['PSMODULEPATH'] = str(Path(env['SYSTEMROOT']) / 'System32/WindowsPowerShell/v1.0/Modules')
        result = subprocess.run([
            'powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
            str(self.repo / 'tools/build/internal/build_gui_v2.ps1'),
            '-BuildDir', str(target), '-GmpRoot', str(self.repo / 'gmp'),
            '-OpenSslRoot', str(self.repo / 'openssl'),
        ], cwd=cwd, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)  # Fixture stops before dependency/compiler work.
        self.assertFalse(target.exists())
        return (self.repo / 'visits.txt').read_text(encoding='utf-8-sig').splitlines(), result.stdout + result.stderr

    def test_sync_precedes_dependency_resolution_and_source_freeze(self):
        visits, output = self.run_entry(self.repo)
        self.assertEqual(visits, [*GENERATORS, 'dependency'])
        for name in GENERATORS:
            self.assertIn(f'synchronize {name}.py', output)

    def test_sync_uses_repository_paths_from_build_working_directory(self):
        visits, _ = self.run_entry(self.repo / 'tools/build')
        self.assertEqual(visits, [*GENERATORS, 'dependency'])

    def test_generator_failure_stops_remaining_build_work(self):
        for index, name in enumerate(GENERATORS):
            with self.subTest(generator=name):
                (self.repo / 'visits.txt').unlink(missing_ok=True)
                failure = self.repo / (name + '.fail')
                failure.touch()
                visits, output = self.run_entry(self.repo)
                self.assertEqual(visits, list(GENERATORS[:index + 1]))
                self.assertIn('GUI v2 configuration synchronization failed: ' + name + '.py', output)
                failure.unlink()


if __name__ == '__main__':
    unittest.main()
