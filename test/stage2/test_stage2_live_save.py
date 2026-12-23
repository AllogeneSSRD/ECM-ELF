"""Check CPU Stage2 reads while a Stage1 save grows or is replaced."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/cpu'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/opencl'))


import argparse
import subprocess
from threading import Timer

from check_opencl_stage2_worker import records
from test_cpu_stage2_queue import POINTS, workflow


def run(exe, folder, args, on_first_curve=None):
    cmd = [str(exe), '--config', str(folder / 'ecm.toml'), '--gui-events',
           '--log-level', 'curve', '--backend', 'plain', *args]
    log = []
    called = False
    with subprocess.Popen(cmd, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace') as process:
        timer = Timer(90, process.kill)
        timer.start()
        try:
            for line in process.stdout:
                log.append(line)
                if on_first_curve is not None and not called and 'curve_start: 1/2 ' in line:
                    called = True
                    on_first_curve()
            code = process.wait()
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
            (folder / 'run.log').write_text(''.join(log), encoding='utf-8')
    assert on_first_curve is None or called, ''.join(log)
    return code, ''.join(log)


def fingerprint(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    exe, out = args.exe.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    first, second = POINTS.splitlines(keepends=True)
    task = 'ECMSTAGE2=1,2,127,-1,"points.save",5000000,0,2\n'
    for changed in (False, True):
        folder = out / ('changed_record' if changed else 'grown_history')
        workflow(folder, 0, 'cpu')
        queue = folder / 'worktodo.txt'
        queue.write_text(task, encoding='utf-8')
        save = folder / 'points.save'
        replacement = folder / 'points.next'
        history = first + '# offsets changed\n' + (first if changed else second) + first
        replacement.write_text(history, encoding='utf-8')
        code, log = run(exe, folder, ['--once'], lambda: replacement.replace(save))
        sigmas = [row['Edwards']['sigma'] for row in records(folder)]
        if changed:
            assert code != 0 and 'save record 2 changed after planning' in log, log
            assert sigmas == [17] and task.strip() in queue.read_text(), sigmas
        else:
            assert code == 0 and sigmas == [17, 18] and not queue.read_text().strip(), log

    folder = out / 'uncommitted_tail'
    workflow(folder, 0, 'cpu')
    save = folder / 'points.save'
    prefix, tail = save.read_bytes(), first.encode()
    journal = f'SAVE-APPEND-1 {len(prefix)} {fingerprint(prefix)} {fingerprint(tail)}\n'.encode() + tail
    save.with_suffix('.save.append.pending').write_bytes(journal)
    save.write_bytes(prefix + tail[:19])
    code, log = run(exe, folder, ['--save', str(save), '--b2', '40000',
                                 '--results', str(folder / 'results.jsonl')])
    assert code == 0 and [row['Edwards']['sigma'] for row in records(folder)] == [17, 18], log
    assert save.read_bytes() == prefix + tail[:19]
    print('PASS live replacement, record identity, shifted offsets and uncommitted append tail')


if __name__ == '__main__':
    main()
