"""File ownership and carrier lifetime on Windows and POSIX. Use a fresh --out directory."""
import argparse
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


def test(probe, root):
    root.mkdir(parents=True)
    target = 'task'
    marker = root / 'task.owner.lock'
    batch = root / 'batch.ckpt.lock'

    def check(mode, name=target, busy=False):
        result = subprocess.run([probe, mode, name], cwd=root, input=b'\n', capture_output=True, timeout=10)
        assert result.returncode == (3 if busy else 0), (mode, name, result)
        assert (b'ready' in result.stdout) != busy

    @contextmanager
    def held(mode, name=target):
        proc = subprocess.Popen([probe, mode, name], cwd=root, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdout.readline().strip() == b'ready', (mode, proc.stderr.read())
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)

    def idle(path):
        if os.name == 'nt':
            deadline = time.monotonic() + 2
            while path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not path.exists(), path
        else:
            assert path.is_file() and path.stat().st_size == 0, path

    (root / 'alias').mkdir()
    with held('first', 'queue') as owner:
        check('whole', 'queue', True)
        check('first', 'alias/../queue', True)
        check('second', 'queue')
        with held('gui', 'queue'):
            check('gui', 'queue', True)
            check('second', 'queue')
        owner.kill()
        owner.wait(timeout=5)
    with held('whole', 'queue'):
        check('second', 'queue', True)
    check('first', 'queue')
    print('PASS shared gate, worker sections, GUI ownership, aliases and crash release')

    for mode, name, path in [('task', target, marker), ('checkpoint', 'batch.ckpt', batch)]:
        with held(mode, name):
            check(mode, name, True)
            check(mode, 'alias/../' + name, True)
            if mode == 'task':
                check('whole', name, True)
            check(mode, 'independent')
        idle(path)
        check(mode, name)
        idle(path)
    with held('whole'):
        check('task', busy=True)
    # The previous owner's persistent marker must be safely reusable.
    assert marker.is_file()
    check('reopen')
    idle(marker)
    print('PASS checkpoint and task contention, previous protocol, termination and repeated handoff')

    # Never dispose of a non-marker or a second name for another file.
    marker.write_bytes(b'keep this data')
    check('task', busy=True)
    assert marker.read_bytes() == b'keep this data'
    other = root / 'other.owner.lock'
    original = root / 'original'
    original.touch()
    os.link(original, other)
    check('task', 'other', True)
    assert original.samefile(other)
    print('PASS nonempty and hard-linked carrier protection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    test(args.probe.resolve(strict=True), args.out.resolve())
