"""Stage2 journal integration: concurrent writers, recovery and direct interoperability."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/cpu'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/opencl'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/io'))

import argparse
from contextlib import contextmanager
import json
import os
import time
import subprocess

from check_opencl_stage2_worker import run
from stage2_journal import decode
from test_cpu_stage2_queue import POINTS, workflow
from test_result_output_consistency import crc_valid


@contextmanager
def block_publication(path):
    marker = str(path) + '.publish.lock'
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateFileW(marker, 0xc0000000, 0, None, 4, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl
        with open(marker, 'a') as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            yield


def wait_for_receipt(checkpoint, proc):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            # The snapshot can be between writes while the worker runs.
            if decode(checkpoint)['publications']:
                return
        except (OSError, AssertionError):
            pass
        time.sleep(0.02)
    raise AssertionError('worker never froze a batch')


def test(exe, root, modules):
    root.mkdir(parents=True)
    queue_row = 'ECMSTAGE2=1,2,127,-1,"points.save",1200'
    part = queue_row.replace('ECMSTAGE2=', 'ECMSTAGE2PART=')
    folder = root / 'concurrent'
    workflow(folder, 0, 'cpu')
    config = folder / 'ecm.toml'
    config.write_text(config.read_text().replace('gwpoly', 'plain'))
    save = folder / 'points.save'
    save.write_text(POINTS * 6)
    checkpoint = folder / 'points.save.stage2.ckpt'
    queue = folder / 'worktodo.txt'
    final = queue_row + ',0,12'
    queue.write_text(f'[Worker #1]\n{part},0,8\n[Worker #2]\n{part},4,8\n[Worker #3]\n{final}\n')
    cmd = [exe, 'stage2', '--config', config, '--once', '--worker']
    writers = [subprocess.Popen([*cmd, str(i)], cwd=folder, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT) for i in (1, 2)]
    for i, worker in enumerate(writers):
        log, _ = worker.communicate(timeout=90)
        (folder / f'worker-{i+1}.log').write_bytes(log)
        assert worker.returncode == 0, log
    observed = decode(checkpoint)
    assert len(observed['curves']) == 12 and not observed['publications']
    assert not list(folder.glob('*.claims'))
    assert not list(folder.glob('*.worker*.stage2.lock'))
    before = checkpoint.read_bytes()
    for worker in (1, 2, 3):
        run(exe, folder, ['--once', '--worker', worker], label=f'close-{worker}')
    assert 'ECMSTAGE2' not in queue.read_text()
    assert checkpoint.read_bytes().startswith(before)
    result = folder / 'results.json_3.txt'
    original = result.read_bytes()
    row, = map(json.loads, original.splitlines())
    assert row['curves'] == 12 and crc_valid(row)
    image = decode(checkpoint)
    assert len(image['curves']) == 12 and len(image['publications']) == 1
    assert next(iter(image['publications'].values()))['published']
    # Simulate interruption halfway through acknowledgement after output install.
    complete = checkpoint.read_bytes()
    checkpoint.write_bytes(complete[:-2])
    queue.write_text(final + '\n')
    log = run(exe, folder, ['--once', '--log-level', 'batches'], label='torn-ack')
    assert 'curve_start:' not in log and result.read_bytes() == original
    assert checkpoint.read_bytes() == complete and not queue.read_text().strip()
    assert not (folder / 'results.json.txt').exists()
    # A fully present corrupt transaction must preserve both the queue and evidence.
    bad = bytearray(complete)
    bad[image['frames'][1] + 25] ^= 1
    checkpoint.write_bytes(bad)
    queue.write_text(final + '\n')
    log = run(exe, folder, ['--once'], label='corrupt', expect=1)
    assert 'invalid Stage2 checkpoint' in log and queue.read_text().strip() == final
    assert checkpoint.read_bytes() == bad and result.read_bytes() == original
    print('PASS concurrent PART overlap, single NF, torn acknowledgment, corrupt input retained')

    # A valid save edit can remove a completed point from the executable
    # plan. Reject it before acknowledging the old frozen NF.
    folder = root / 'changed-to-identity'
    workflow(folder, 0, 'cpu')
    config = folder / 'ecm.toml'
    config.write_text(config.read_text().replace('gwpoly', 'plain'))
    queue = folder / 'worktodo.txt'
    queue.write_text(queue_row + ',0,2\n')
    blocker = folder / 'results.json.txt.publish.tmp'
    blocker.mkdir()
    run(exe, folder, ['--once'], label='freeze', expect=1)
    blocker.rmdir()
    checkpoint = folder / 'points.save.stage2.ckpt'
    before = checkpoint.read_bytes()
    identity = POINTS.splitlines()[1].split(' X=')[0] + ' X=0x0; STATUS=IDENTITY; CHECKSUM=7607769186038950742;'
    (folder / 'points.save').write_text(POINTS.splitlines()[0] + '\n' + identity + '\n')
    log = run(exe, folder, ['--once'], label='changed', expect=1)
    assert 'completed Stage2 record changed: 2' in log, log
    assert queue.read_text().strip() == queue_row + ',0,2' and before == checkpoint.read_bytes()
    assert not (folder / 'results.json.txt').exists()
    print('PASS completed record cannot disappear through a save status change')

    # A cancelled first batch is a positive full range. It must not publish NF.
    for status, label in [(0, 'open'), (2, 'factored')]:
        folder = root / label
        workflow(folder, 0, 'cpu')
        checkpoint = folder / 'points.save.stage2.ckpt'
        checkpoint.write_text('ECMSTAGE2SHARED1 1 0 0\n' +
                              f'source {status} "{(1<<127)-1:x}" 2 0 2 0 0 0 18446744073709551615\n')
        queue = folder / 'worktodo.txt'
        queue.write_text(queue_row + ',0,2\n')
        log = run(exe, folder, ['--once', '--log-level', 'batches'])
        assert 'curve_start:' not in log and not (folder / 'results.json.txt').exists()
        if status == 0:
            assert 'producer_open' in log and queue.read_text().strip()
        else:
            assert not queue.read_text().strip() and not decode(checkpoint)['curves']
    print('PASS open producer deferral and first-batch cancellation')

    folder = root / 'factor'
    workflow(folder, 0, 'cpu')
    queue = folder / 'worktodo.txt'
    queue.write_text('ECMSTAGE2N=N/A,"hit.save",40000,0,1\n')
    blocker = folder / 'results.json.txt.publish.tmp'
    blocker.mkdir()
    run(exe, folder, ['--once'], label='failed', expect=1)
    image = decode(folder / 'hit.save.stage2.ckpt')
    pub, = image['publications'].values()
    assert pub['pending'] and len(image['curves']) == 1
    blocker.rmdir()
    log = run(exe, folder, ['--once','--log-level','batches'], label='retry')
    factor, = map(json.loads, (folder / 'results.json.txt').read_bytes().splitlines())
    assert 'curve_start:' not in log and factor['status'] == 'F' and crc_valid(factor)
    assert not queue.read_text().strip()
    print('PASS durable F before publication and retry without execution')

    folder = root / 'killed-publisher'
    workflow(folder, 0, 'cpu')
    queue = folder / 'worktodo.txt'
    queue.write_text('ECMSTAGE2N=N/A,"hit.save",40000,0,1\n')
    checkpoint = folder / 'hit.save.stage2.ckpt'
    output = folder / 'results.json.txt'
    with block_publication(output):
        child = subprocess.Popen([exe, 'stage2', '--config', folder / 'ecm.toml', '--once'],
                                 cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            wait_for_receipt(checkpoint, child)
            assert not output.exists() and queue.read_text().strip()
        finally:
            child.kill()
            log, _ = child.communicate(timeout=10)
            (folder / 'killed.log').write_bytes(log)
    pub, = decode(checkpoint)['publications'].values()
    assert not pub['published'] and not pub['pending']
    log = run(exe, folder, ['--once', '--log-level', 'batches'], label='after-kill')
    assert 'curve_start:' not in log and output.read_bytes() == pub['report'].encode()
    assert not queue.read_text().strip()
    print('PASS forced worker termination after F commit and before output cursor')

    folder = root / 'separate-publications'
    workflow(folder, 0, 'cpu')
    config = folder / 'ecm.toml'
    config.write_text(config.read_text().replace('gwpoly', 'plain'))
    queue = folder / 'worktodo.txt'
    queue.write_text(f'[Worker #1]\n{queue_row},0,1\n[Worker #2]\n{queue_row},1,1\n'
                     f'[Worker #3]\n{part},0,1\n')
    checkpoint = folder / 'points.save.stage2.ckpt'
    first = folder / 'first.json'
    blocker = folder / 'first.json.publish.tmp'
    blocker.mkdir()
    args = ['--once', '--worker', 1, '--submission', first, '--log-level', 'batches']
    run(exe, folder, args, label='blocked', expect=1)
    assert sum(p['pending'] for p in decode(checkpoint)['publications'].values()) == 1
    run(exe, folder, ['--once', '--worker', 2], label='independent-final')
    second = folder / 'results.json_2.txt'
    prior = second.read_bytes()
    blocker.rmdir()
    run(exe, folder, ['--once', '--worker', 3], label='late-part')
    assert not first.exists()
    log = run(exe, folder, args, label='retry')
    assert 'curve_start:' not in log and second.read_bytes() == prior
    for output in first, second:
        result, = map(json.loads, output.read_bytes().splitlines())
        assert result['curves'] == 1 and crc_valid(result)
    assert 'ECMSTAGE2' not in queue.read_text()
    print('PASS isolated range publications and PART leaves pending NF untouched')

    folder = root / 'publication-lock'
    workflow(folder, 0, 'cpu')
    config = folder / 'ecm.toml'
    config.write_text(config.read_text().replace('gwpoly', 'plain'))
    queue = folder / 'worktodo.txt'
    queue.write_text(f'[Worker #1]\n{queue_row},0,1\n[Worker #2]\n{queue_row},1,1\n'
                     f'[Worker #3]\n{queue_row},0,1\n')
    checkpoint = folder / 'points.save.stage2.ckpt'
    output = folder / 'first.json'
    cmd = [exe, 'stage2', '--config', config, '--once', '--submission', output, '--worker']
    writers = []
    try:
        with block_publication(output):
            writers.append(subprocess.Popen([*cmd, '1'], cwd=folder, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT))
            wait_for_receipt(checkpoint, writers[0])
            duplicate = run(exe, folder, ['--once', '--worker', 1], label='duplicate', expect=1)
            assert 'queue worker already owned' in duplicate, duplicate
            assert not list(folder.glob('*.worker*.stage2.lock'))
            writers.append(subprocess.Popen([*cmd, '3'], cwd=folder, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT))
            run(exe, folder, ['--once', '--worker', 2], label='other-range')
            assert all(worker.poll() is None for worker in writers)
            assert (folder / 'results.json_2.txt').exists() and not output.exists()
    finally:
        for i, worker in enumerate(writers):
            log, _ = worker.communicate(timeout=20)
            (folder / f'wait-{i}.log').write_bytes(log)
    assert all(worker.returncode == 0 for worker in writers)
    assert len(output.read_bytes().splitlines()) == 1 and 'ECMSTAGE2' not in queue.read_text()
    assert all(p['published'] for p in decode(checkpoint)['publications'].values())
    print('PASS output lock contention, independent progress and two simultaneous retries')

    backends = ['cpu', *modules]
    for src in backends:
        for dest in backends:
            if src == dest:
                continue
            folder = root / f'direct-{src}-to-{dest}'
            workflow(folder, 0, 'cpu' if src == 'cpu' else 'gpu')
            config = folder / 'ecm.toml'
            template = config.read_text()

            def select(backend):
                settings = template.replace('device = "gpu"', 'device = "cpu"')
                if backend != 'cpu':
                    settings = settings.replace('device = "cpu"', 'device = "gpu"')
                    settings += f'stage2_gpu_backend = "{backend}"\n'
                config.write_text(settings)

            select(src)
            task = ['--save', str(folder / 'points.save'), '--curves', '2', '--b2', '40000',
                    '--submission', str(folder / 'direct.json'), '--gui-events', '--log-level', 'batches']
            # Direct modes can stop inside a curve. Recreate a crash at the
            # exact first durable result using a prefix of real worker output.
            run(exe, folder, task, label='seed')
            checkpoint = folder / 'points.save.stage2.ckpt'
            seed = decode(checkpoint)
            assert len(seed['curves']) == 2
            initial = checkpoint.read_bytes()[:seed['frames'][2]]
            checkpoint.rename(folder / 'seed.snapshot')
            (folder / 'direct.json').rename(folder / 'seed.json')
            checkpoint.write_bytes(initial)
            assert len(decode(checkpoint)['curves']) == 1
            select(dest)
            log = run(exe, folder, task, label='resume')
            assert 'completed=1 remaining=1' in log and 'curve_start: 2/2' in log
            assert checkpoint.read_bytes().startswith(initial)
            restored = checkpoint.read_bytes()
            log = run(exe, folder, task, label='replay')
            assert 'curve_start:' not in log and checkpoint.read_bytes() == restored
            result, = map(json.loads, (folder / 'direct.json').read_bytes().splitlines())
            assert result['curves'] == 2 and crc_valid(result)
            rows = decode(checkpoint)['curves']
            assert len(rows) == 2 and not list(folder.glob('*.dat'))
            assert not list(folder.glob('*.claims'))
            if dest != 'cpu':
                diagnostic = (folder / 'results.jsonl').read_text().splitlines()
                assert json.loads(diagnostic[-1])['stage2-engine']['name'] == dest + '-ntt'
            print(f'PASS direct {src} to {dest}, completed retry')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--modules', nargs='*', choices=('cuda', 'opencl'), default=[])
    args = parser.parse_args()
    test(args.exe.resolve(strict=True), args.out.resolve(), args.modules)
