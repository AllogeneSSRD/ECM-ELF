"""Only runs the lock maintenance tool against a newly created test tree."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TOOL = Path(__file__).resolve().parents[2] / "tools/maintenance/runtime_locks.py"


def test(root):
    root.mkdir(parents=True, exist_ok=False)

    def run(*args, code=0):
        result = subprocess.run([sys.executable, TOOL, root, *args], capture_output=True, timeout=15)
        assert result.returncode == code, result
        return json.loads(result.stdout)

    expected = ['worktodo.txt.worker4.stage2.lock', 'pm1/M501-B1-100/p1-501.owner.lock',
                'prpcf/M512-3/M512.result.lock', 'prpcf/M512-3/chain.owner.lock',
                'ecm.toml.primenet/runner.owner.lock']
    protected = ['worktodo.txt.owner.lock', 'worktodo.txt.gui-control.lock', 'worktodo.txt.edit.lock',
                 'pm1/M501-B1-100/p1-02.owner.lock', 'prpcf/M512-3/M89.result.lock',
                 'a.ckpt.lock', 'backup/worktodo.txt.worker4.stage2.lock', 'readme.txt',
                 'worktodo.txt.worker9.stage2.lock']
    for name in expected + protected:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    (root / protected[-1]).write_bytes(b'not a lock')
    # A zero-length hard link with a whitelisted name still belongs to
    # another file. Both names must survive the actual apply pass.
    unsafe = root / 'worktodo.txt.worker11.stage2.lock'
    os.link(root / 'readme.txt', unsafe)
    before = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}
    assert run() == {'candidate': 5, 'protected': 8}
    assert all(path.read_bytes() == data for path, data in before.items())
    if os.name == 'nt':
        held = root / expected[1]
        with held.open('rb'):
            outcome = run('--apply', code=1)
            assert outcome == {'removed': 4, 'protected': 8, 'busy-or-inaccessible': 1}, outcome
            assert held.exists()
        assert run('--apply') == {'removed': 1, 'protected': 8}
        assert run('--apply') == {'protected': 8}
        assert all(not (root / name).exists() for name in expected)
        assert unsafe.samefile(root / 'readme.txt')
        assert all((root / name).read_bytes() == before[root / name] for name in protected)
    else:
        refused = subprocess.run([sys.executable, TOOL, root, '--apply'], capture_output=True, check=False)
        assert refused.returncode == 2 and b'POSIX' in refused.stderr
        assert all(path.read_bytes() == data for path, data in before.items())
    print('PASS preview, whitelist, busy owner, backups, nonempty and hard-link protection, repeat cleanup')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    test(parser.parse_args().out.resolve())
