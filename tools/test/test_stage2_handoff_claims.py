"""Check that a final Stage2 handoff leaves queued PART work available."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from test_cpu_stage2_queue import POINTS
from test_stage2_partial_handoff import hold_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def fixture(folder):
        folder.mkdir()
        save = folder / 'points.save'
        save.write_text(POINTS * 3, encoding='ascii')
        (folder / 'ecm.toml').write_text(
            'config_version=4\n[shared]\nworktodo_file="worktodo.txt"\nlog_file=""\n'
            '[stage2]\ndevice="cpu"\ncpu_backend="plain"\n'
            'stage2_submission_file="public.json"\n', encoding='ascii')
        group = '1' * 32
        checkpoint = save.with_suffix('.save.stage2.ckpt')
        checkpoint.write_text(f'ECMSTAGE2SHARED1 1 0 0\n{group} 1 "{(1 << 127)-1:x}" '
                              '6 0 6 6 0 0 18446744073709551615\n', encoding='ascii')
        queue = folder / 'worktodo.txt'
        queue.write_text(f'[Worker #3]\nECMSTAGE2PART=1,2,127,-1,"{save.as_posix()}",1200,0,3\n'
                         f'[Worker #4]\nECMSTAGE2=1,2,127,-1,"{save.as_posix()}",1200,0,6,group={group}\n',
                         encoding='utf-8', newline='\n')
        return queue, checkpoint.with_name(checkpoint.name + '.claims')

    def run(folder, worker, label, once=True):
        command = [exe, 'stage2', '--config', 'ecm.toml', '--worker', str(worker),
                   '--gui-events', '--log-level', 'batches']
        if once:
            command.append('--once')
        result = subprocess.run(command, cwd=folder, capture_output=True,
                                encoding='utf-8', errors='replace', timeout=60)
        log = result.stdout + result.stderr
        (folder / (label + '.log')).write_text(log, encoding='utf-8')
        assert result.returncode == 0, log
        return log, [int(n) for n in re.findall(r'curve_start: \d+/\d+ record=(\d+)', log)]

    fallback = out / 'absent-part-worker'
    fixture(fallback)
    _, starts = run(fallback, 4, 'final')
    assert starts == [4, 5, 6, 1, 2, 3], starts
    public, = map(json.loads, (fallback / 'public.json').read_text().splitlines())
    assert public['status'] == 'NF' and public['curves'] == 6, public
    assert run(fallback, 3, 'late-part')[1] == []

    occupied = out / 'live-part-worker'
    queue, claims = fixture(occupied)
    original_queue = queue.read_bytes()
    original_mtime = queue.stat().st_mtime_ns
    with hold_curves(claims, [1, 2, 3]):
        log, starts = run(occupied, 3, 'part-wait', once=False)
        assert not starts and 'reason=curve_claimed' in log, log
        assert queue.read_bytes() == original_queue and queue.stat().st_mtime_ns == original_mtime
        log, starts = run(occupied, 4, 'final-wait')
        assert starts == [4, 5, 6] and 'reason=curve_claimed' in log, (starts, log)
        assert 'ECMSTAGE2=' in queue.read_text()
        assert not (occupied / 'public.json').exists()
    assert run(occupied, 3, 'part')[1] == [1, 2, 3]
    assert run(occupied, 4, 'final-close')[1] == []
    public, = map(json.loads, (occupied / 'public.json').read_text().splitlines())
    assert public['status'] == 'NF' and public['curves'] == 6 and 'ECMSTAGE2' not in queue.read_text(), public
    print('PASS: final-only range first, PART fallback, unchanged blocked queue and a single NF')


if __name__ == '__main__':
    main()
