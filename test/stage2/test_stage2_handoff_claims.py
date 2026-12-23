"""Check that a final Stage2 handoff leaves queued PART work available."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/cpu'))

import argparse
import hashlib
import json
import re
import subprocess

from stage2_journal import decode, migrate_fixture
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
        return queue, checkpoint

    def run(folder, worker, label, once=True, expect=0):
        command = [exe, 'stage2', '--config', 'ecm.toml', '--worker', str(worker),
                   '--gui-events', '--log-level', 'batches']
        if once:
            command.append('--once')
        result = subprocess.run(command, cwd=folder, capture_output=True,
                                encoding='utf-8', errors='replace', timeout=60)
        log = result.stdout + result.stderr
        (folder / (label + '.log')).write_text(log, encoding='utf-8')
        assert result.returncode == expect, log
        return log, [int(n) for n in re.findall(r'curve_start: \d+/\d+ record=(\d+)', log)]

    fallback = out / 'absent-part-worker'
    queue, checkpoint = fixture(fallback)
    retry = queue.read_text().split(',group=')[0].split('[Worker #4]')[1].strip()
    _, starts = run(fallback, 4, 'final')
    assert starts == [1, 2, 3, 4, 5, 6], starts  # SHARED1 lacks the delivered PART frontier.
    public, = map(json.loads, (fallback / 'public.json').read_text().splitlines())
    assert public['status'] == 'NF' and public['curves'] == 6, public
    assert run(fallback, 3, 'late-part')[1] == []

    before = (fallback / 'public.json').read_bytes(), checkpoint.read_bytes()
    queue.write_text(f'[Worker #4]\n{retry}\n')
    assert run(fallback, 4, 'retry-no-group')[1] == []
    assert before == ((fallback / 'public.json').read_bytes(), checkpoint.read_bytes())
    assert 'ECMSTAGE2' not in queue.read_text()

    # Reconstruct an old grouped SHARED1 receipt, including its frozen
    # output, and replay both spellings of the same final task.
    legacy = out / 'legacy-receipts'
    queue, ckpt = fixture(legacy)
    original = queue.read_text().splitlines()[-1]
    grouped = original.split('group=')[1]
    prefix = f'{legacy / "points.save"}|{(1 << 127)-1:x}||0|6|'
    marker = hashlib.sha256((prefix + grouped).encode()).hexdigest()
    rows = decode(checkpoint)['curves']
    header = ckpt.read_text().replace('1 0 0\n', '1 1 1\n')
    header += f'"{(1 << 127)-1:x}" 6\n'
    for (_, pos), row in rows.items():
        header += (f'{pos} {row["point"]} {row["lower"]} {row["upper"]} '
                   f'{json.dumps(row["report"])}\n')
    output = legacy / 'public.json'
    frozen = json.dumps(before[0].decode().rstrip())[:-1] + '\n"'
    snapshot = header + f'"NF|{marker}" 0 {json.dumps(str(output))} {frozen} 1 0 ""\n'
    queue.write_text(f'[Worker #4]\n{original.split(",group=")[0]}\n')
    for label, broken in [('bad-status', snapshot.replace('NF\\"', 'NX\\"', 1)),
                          ('bad-checksum', snapshot.replace('b2\\":1200', 'b2\\":1201', 1)),
                          ('bad-batch', snapshot.replace('NF\\"', 'NX\\"'))]:
        if label == 'bad-batch':
            broken = header + broken[len(header):]
        assert broken != snapshot
        ckpt.write_bytes(broken.encode())
        saved = queue.read_bytes()
        run(legacy, 4, label, expect=1)
        assert ckpt.read_bytes() == broken.encode() and queue.read_bytes() == saved
        assert not output.exists()
    ckpt.write_bytes(snapshot.encode())
    assert run(legacy, 4, 'recover-grouped-receipt')[1] == []
    assert output.read_bytes() == before[0] and len(decode(ckpt)['publications']) == 1
    finished = legacy / 'worktodo.finished.txt'
    finished.write_text(f'# stage2_task_id={marker}\n{original}\n')
    prior = finished.read_bytes()
    queue.write_text(f'[Worker #4]\n{original}\n')
    assert run(legacy, 4, 'recover-finished')[1] == []
    assert finished.read_bytes() == prior and output.read_bytes() == before[0]

    sealed = out / 'sealed-no-group'
    queue, checkpoint = fixture(sealed)
    migrate_fixture(checkpoint)
    queue.write_text(queue.read_text().replace(',group=' + '1' * 32, ''))
    assert run(sealed, 4, 'tail-first')[1] == [4, 5, 6, 1, 2, 3]
    assert not list(sealed.glob('*.claims'))

    windows = out / 'many-windows'
    queue, checkpoint = fixture(windows)
    (windows / 'points.save').write_text(POINTS * 10)
    queue.write_text(queue.read_text().replace(',0,6,group=' + '1' * 32, ',0,20'))
    checkpoint.write_text(checkpoint.read_text().replace(' 6 0 6 6 ', ' 20 0 20 20 '))
    migrate_fixture(checkpoint, part_end=20)
    log, starts = run(windows, 4, 'multiple-windows')
    assert starts == list(range(1, 21)), starts
    assert log.count('stage2_handoff_reuse: records=20') == 2, log
    single, = map(json.loads, (windows / 'public.json').read_text().splitlines())
    assert single['curves'] == 20 and single['status'] == 'NF'

    occupied = out / 'live-part-worker'
    queue, checkpoint = fixture(occupied)
    migrate_fixture(checkpoint)
    original_queue = queue.read_bytes()
    original_mtime = queue.stat().st_mtime_ns
    with hold_curves(checkpoint, [1, 2, 3]):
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
    print('PASS: legacy fallback, PART overlap, unchanged blocked queue and a single NF')


if __name__ == '__main__':
    main()
