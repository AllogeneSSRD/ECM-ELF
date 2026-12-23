"""Exercise the runner without building or opening a desktop application."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from support import stage_cli


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.reports = Path(directory.name) / 'reports'

    def run_cli(self, *args):
        with patch.object(run, 'REPORTS', self.reports), patch.object(sys, 'argv', ['run.py', *args]), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            return run.main(), log

    def report(self):
        path, = self.reports.glob('*/summary.json')
        return json.loads(path.read_text(encoding='utf-8'))

    def test_registered_scripts_exist_and_names_are_unique(self):
        names = [case.name for case in run.CASES]
        self.assertEqual(len(names), len(set(names)))
        for case in run.CASES:
            for arg in case.command:
                if arg.startswith('{root}/'):
                    with self.subTest(case=case.name, path=arg):
                        self.assertTrue((run.ROOT / arg[len('{root}/'):]).exists())

    def test_selection(self):
        quick = set(run.select(['quick']))
        standard = set(run.select(['standard']))
        release = set(run.select(['release']))
        self.assertTrue(quick < standard < release)
        restricted = {'desktop', 'network', 'hardware'}
        for case in run.select(['gui']):
            self.assertFalse(restricted.intersection(case.requires))
            self.assertNotEqual(case.group, 'manual')
        self.assertTrue(set(run.select(['native'])).isdisjoint(release))
        self.assertEqual(len(run.CASES), len({case.name for case in run.CASES}))
        self.assertEqual(run.select(['quick', 'quick']), run.select(['quick']))
        with self.assertRaises(ValueError):
            run.select(['invalid'])

    def test_listing_writes_nothing(self):
        code, log = self.run_cli('--list', '--requires', 'desktop')
        self.assertEqual(code, 0)
        self.assertIn('gui.v2.desktop', log.getvalue())
        self.assertNotIn('io.config', log.getvalue())
        self.assertFalse(self.reports.exists())

    def test_missing_package_and_excluded_desktop_are_incomplete(self):
        with patch.object(run, 'invoke') as invoke:
            code, _ = self.run_cli('packaging.bundle', 'gui.v2.desktop', '--headless')
        self.assertEqual(code, 1)
        self.assertEqual([row['status'] for row in self.report()['results']], ['BLOCKED', 'SKIP'])
        invoke.assert_not_called()

    def test_empty_manifest_cannot_pass_without_testing_any_profile(self):
        manifest = self.reports.parent/'manifest.json'
        manifest.write_text('{"profiles":{}}', encoding='utf-8')
        with patch.object(run, 'invoke') as invoke:
            code, _ = self.run_cli('packaging.bundle', '--release-dir', str(manifest.parent),
                                   '--manifest', str(manifest))
        self.assertEqual(code, 1)
        self.assertEqual(self.report()['results'][0]['status'], 'ERROR')
        invoke.assert_not_called()

    def test_retry_uses_only_unsuccessful_ids_and_keeps_evidence(self):
        cases = (run.Case('ok', 'quick', run.PYTHON + ('-c', 'print(1)')),
                 run.Case('bad', 'quick', run.PYTHON + ('-c', 'raise SystemExit(3)')))
        with patch.object(run, 'CASES', cases):
            self.assertEqual(self.run_cli()[0], 1)
            self.assertEqual(self.report()['passed'], 1)
            with patch.object(run, 'invoke', return_value=0) as invoke:
                self.assertEqual(self.run_cli('--failed')[0], 0)
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(invoke.call_args.args[0][-1], 'raise SystemExit(3)')
        self.assertEqual(len(list(self.reports.glob('*/summary.json'))), 2)
        self.assertEqual(next(self.reports.glob('*/ok/stdout.log')).read_bytes().strip(), b'1')

    def test_no_matches_is_not_a_pass(self):
        case = run.Case('empty', 'quick', run.PYTHON + ('-c', 'import unittest; unittest.main()'),
                        unittest=True)
        with patch.object(run, 'CASES', (case,)):
            self.assertEqual(self.run_cli('empty', '--match', 'missing')[0], 1)
        self.assertEqual(self.report()['results'][0]['status'], 'ERROR')

    def test_timeout_is_distinct_from_test_failure(self):
        with patch.object(run, 'invoke', side_effect=subprocess.TimeoutExpired('test', 1)):
            self.assertEqual(self.run_cli('architecture.boundaries')[0], 1)
        self.assertEqual(self.report()['results'][0]['status'], 'TIMEOUT')


class StageCliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()

    def test_workspace_preserves_evidence(self):
        folder = stage_cli.fresh_dir(self.out / 'run')
        with self.assertRaises(FileExistsError):
            stage_cli.fresh_dir(folder)
        self.assertEqual(stage_cli.fresh_dir(folder, allow_empty=True), folder)
        report = folder / 'result.json'
        stage_cli.write_json(report, {'complete': False})
        with self.assertRaises(ValueError):
            stage_cli.fresh_dir(folder, allow_empty=True)
        self.assertEqual(report.read_text(encoding='utf-8'), '{\n  "complete": false\n}\n')

    def test_child_environment_and_binary_logs(self):
        with patch.dict(stage_cli.os.environ, {'A_DROP': 'a', 'B_DROP': 'b', 'ONLY': 'c', 'KEEP': 'd'}):
            env = stage_cli.clean_env('A_', 'B_', drop=('ONLY',))
            self.assertFalse({'A_DROP', 'B_DROP', 'ONLY'}.intersection(env))
            self.assertEqual(stage_cli.os.environ['ONLY'], 'c')
        log = self.out / 'expected-error.log'
        script = ("import os, pathlib, sys\n"
                  "assert os.environ['KEEP'] == 'd' and 'ONLY' not in os.environ\n"
                  "assert pathlib.Path.cwd() == pathlib.Path(sys.argv[1])\n"
                  "sys.stdout.buffer.write(sys.stdin.buffer.read())\n"
                  "sys.stderr.buffer.write(b'failure')\n"
                  "sys.exit(7)")
        proc = stage_cli.run_logged([*run.PYTHON, '-c', script, self.out], log, cwd=self.out,
                                    env=env, input=b'\xff', timeout=15)
        self.assertEqual((proc.returncode, proc.stdout, proc.stderr), (7, b'\xff', b'failure'))
        self.assertEqual(log.read_bytes(), b'\xfffailure')
        self.assertEqual(stage_cli.read_log(log), '\ufffdfailure')
        with self.assertRaises(UnicodeDecodeError):
            stage_cli.read_log(log, errors='strict')

    def test_interleaved_text(self):
        log = self.out / 'combined.log'
        script = "import sys; print('error', file=sys.stderr, flush=True); print('output')"
        proc = stage_cli.run_logged([*run.PYTHON, '-c', script], log, cwd=self.out, text=True,
                                    merge=True, timeout=15)
        self.assertEqual((proc.returncode, proc.stderr), (0, None))
        self.assertEqual(proc.stdout, 'error\noutput\n')
        self.assertEqual(stage_cli.read_log(log), proc.stdout)

    def test_timeout_keeps_partial_output(self):
        for name, stdout, stderr, expected in [
            ('bytes', b'partial', b'error', b'partialerror'),
            ('text', '进度', 'error', '进度error'.encode('utf-8')),
            ('merged', 'partial', None, b'partial'),
            ('silent', None, None, b''),
        ]:
            with self.subTest(name=name):
                log = self.out / (name + '.log')
                error = subprocess.TimeoutExpired(['worker'], 1, output=stdout, stderr=stderr)
                with patch.object(subprocess, 'run', side_effect=error), self.assertRaises(subprocess.TimeoutExpired):
                    stage_cli.run_logged(['worker'], log, timeout=1, text=True, merge=name == 'merged')
                self.assertEqual(log.read_bytes(), expected)


if __name__ == '__main__':
    unittest.main()
