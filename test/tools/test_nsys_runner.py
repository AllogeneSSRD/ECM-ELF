"""Exercise capture cleanup without requiring an NVIDIA GPU or administrator rights."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/bench'))
import nsys_runner


FAKE = """
import os, pathlib, subprocess, sys, time
tmp = pathlib.Path(os.environ['TMP'])
assert tmp.is_absolute() and str(tmp) == os.environ['TEMP'] == os.environ['TMPDIR']
(tmp / 'trace.bin').write_text('scratch')
pathlib.Path(sys.argv[1]).write_text(str(tmp))
if sys.argv[2] == 'tree':
    subprocess.Popen([sys.executable, '-c',
        "import os, pathlib, time; f=open(os.path.join(os.environ['TMP'],'locked.bin'),'wb'); "
        "pathlib.Path('ready').touch(); time.sleep(30); pathlib.Path('leaked').touch()"])
    time.sleep(30)
else:
    time.sleep(0.1)
    assert (tmp / 'trace.bin').is_file()
    sys.exit(int(sys.argv[2]))
"""


class NsysRunnerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.root = self.work / 'nsys'
        self.root.mkdir()
        self.other = self.root / 'run-unrelated'
        self.other.mkdir()
        (self.other / 'keep').touch()
        scratch = patch.object(nsys_runner, 'SCRATCH', self.root)
        scratch.start()
        self.addCleanup(scratch.stop)

    def tearDown(self):
        self.assertEqual(list(self.root.iterdir()), [self.other])
        self.assertTrue((self.other / 'keep').is_file())

    def capture(self, report, mode='0', timeout=8):
        return nsys_runner.run([sys.executable, '-c', FAKE, report, mode],
                               cwd=self.work, timeout=timeout, check=True)

    def test_parallel_reports_survive(self):
        before = os.environ.copy()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.capture, ['a.nsys-rep', 'b.nsys-rep']))
        paths = [Path(p.read_text()) for p in self.work.glob('*.nsys-rep')]
        self.assertEqual(len(set(paths)), 2)
        self.assertTrue(all(p.parent == self.root for p in paths))
        self.assertEqual(before, os.environ)

    def test_failure_and_missing_executable(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.capture('failed', '17')
        self.assertEqual(error.exception.returncode, 17)
        with self.assertRaises(FileNotFoundError):
            nsys_runner.run([self.work / 'absent.exe'], timeout=5)

    def test_timeout(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.capture('partial', 'tree', timeout=2)
        self.assertTrue((self.work / 'ready').exists())

    def test_interrupt(self):
        def interrupt(*args, **kwargs):
            deadline = time.monotonic() + 5
            while not (self.work / 'ready').exists():
                if time.monotonic() > deadline:
                    self.fail('Child did not start')
                time.sleep(0.02)
            raise KeyboardInterrupt

        with patch.object(subprocess.Popen, 'communicate', interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.capture('partial', 'tree')

    def test_generated_command(self):
        command = nsys_runner.wrapped([sys.executable, '-c', FAKE, 'output file', '0'], 8)
        subprocess.run(command, cwd=self.work, timeout=12, check=True)
        path = Path((self.work / 'output file').read_text())
        self.assertFalse(path.exists())
        self.assertEqual(path.parent, nsys_runner.RUNNER.parents[2] / 'nsys')


if __name__ == '__main__':
    unittest.main()
