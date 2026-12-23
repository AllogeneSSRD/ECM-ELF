"""Exercise V3 mixed-progress, CPU scalar interchange, growth and legacy import."""
import argparse
import os
import re
from pathlib import Path
import struct
import subprocess
import time

from stage1_checkpoint_decode import batch, random_sigma
from test_stage1_ntt_task_batches import pausable_process


def run_case(root, writer, reader, model, source, target, random=False, legacy=False):
    name = f"{model}-{source}-{target}-{'v2' if legacy else 'random' if random else 'fixed'}"
    work = root / name
    work.mkdir(parents=True)
    config = work / 'ecm.toml'
    todo = work / 'worktodo.txt'
    def setup(folder, engine, threads, count, sigma):
        (folder / 'ecm.toml').write_text(f'''config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finished.txt"
log_file=""
[stage1]
target="cpu"
param="{model}"
stage1_cpu_threads={threads}
cpu_implementation="{engine}"
checkpoint_interval_seconds=0.01
edwards_naf_window_bits=6
exponent_cache_dir="off"
random_sigma={str(random).lower()}
handoff_mode="off"
stage1_save_dir="{folder.as_posix()}"
''', encoding='utf-8')
        suffix = '' if sigma is None else f',{sigma}'
        (folder / 'worktodo.txt').write_text(f'ECM2=1,2,521,-1,30000,30000,{count}{suffix}\n')
    setup(work, source, 1, 3, None if random else 26)
    with pausable_process([str(writer), 'stage1', '--config', str(config)], work, os.environ.copy(),
                          work / 'stop.log') as (proc, stop):
        deadline = time.monotonic()+60
        while proc.poll() is None and time.monotonic() < deadline:
            path = next((p for p in work.glob('*.ckpt') if '.bak' not in p.name), None)
            try:
                if path:
                    _, rows = batch(path)
                    if legacy:
                        ready = any((model == 'e' and r) or (model == 'm0' and b'BITNUM=' in r
                                      and b'BITNUM=0\n' not in r) for _, r in rows)
                    else:
                        ready = any(r.startswith(b'RES1') for _, r in rows) and any(
                            r.startswith((b'EDN1', b'MNT1')) for _, r in rows)
                    if ready:
                        stop()
                        assert proc.wait(timeout=30) != 0
                        break
            except (PermissionError, FileNotFoundError, struct.error):
                pass
            time.sleep(0.001)
        else:
            raise AssertionError((work / 'stop.log').read_text(errors='replace')[-1200:])
    raw = path.read_bytes()
    (work / 'paused.bin').write_bytes(raw)
    assert raw[:8] == (b'ECMS1B2\0' if legacy else b'ECMS1B3\0')
    _, rows = batch(path)
    total = 3 if legacy else 5
    if random:
        mode, seed = struct.unpack_from('<IQ', raw, 24)
        assert mode == 2
        expected = [random_sigma(seed, i) for i in range(total)]
    else:
        expected = list(range(26, 26+total))
    assert [s for s, _ in rows] == expected[:3]
    if not legacy:
        assert any(r.startswith(b'RES1') for _, r in rows)
        assert any(r.startswith((b'EDN1', b'MNT1')) for _, r in rows)
    assert todo.read_text().strip()
    setup(work, target, 2, total, None if random else 26)
    def finish(folder):
        run = subprocess.run([reader, 'stage1', '--config', folder / 'ecm.toml'], cwd=folder,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        (folder / 'finish.log').write_bytes(run.stdout)
        assert run.returncode == 0, run.stdout[-1400:]
        lines = next(folder.glob('*.save')).read_text().splitlines()
        return sorted(line.split("; TIME=")[0] for line in lines), run.stdout
    actual, log = finish(work)
    assert b'Stage1 batch resume' in log and not path.exists()
    assert b'resume STAGE1 checkpoint' in log if model == 'e' else re.search(rb'[1-9]\d* in flight', log)
    reference = []
    for sigma in expected:
        folder = work / str(sigma)
        folder.mkdir()
        setup(folder, source, 1, 1, sigma)
        reference.extend(finish(folder)[0])
    assert actual == sorted(reference), name
    print(name, 'PASS', flush=True)


def run_gpu(root, exe, gpu, dev):
    # Native Montgomery batches retain the sampled start and all lane values.
    param = 'm3' if gpu == 'opencl' else 'm0'
    work = root / f'{gpu}-{param}'
    work.mkdir(parents=True)
    cfg = work / 'ecm.toml'
    (work / 'worktodo.txt').write_text("ECM=1,2,347,-1,10000,10000,8\n")
    cfg.write_text(f"""config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finished.txt"
log_file=""
[stage1]
target="gpu"
param="{param}"
stage1_gpu_backend="{gpu}"
stage1_gpu_device={dev}
gpu_algorithm="cgbn"
checkpoint_interval_seconds=0.01
stage1_save_dir="{work.as_posix()}"
random_sigma=true
handoff_mode="off"
exponent_cache_dir="off"
""")
    cmd = [str(exe), 'stage1', '--config', str(cfg)]
    path = work / f'.{param}_s1_m347_10000.ckpt'
    log = work / 'stop.log'
    with pausable_process(cmd, work, os.environ, log) as (proc, stop):
        deadline = time.monotonic() + 80
        while time.monotonic() < deadline and proc.poll() is None:
            if path.exists():
                stop()
                assert proc.wait(timeout=40) != 0
                break
            time.sleep(0.002)
        else:
            raise AssertionError(log.read_text(errors='replace')[-1500:])
    raw = path.read_bytes()
    (work / 'paused.bin').write_bytes(raw)
    mode, seed = struct.unpack_from('<IQ', raw, 24)
    rows = batch(path)[1]
    assert mode == 1 and seed and [s for s, _ in rows] == list(range(seed, seed + 8)), (mode, seed)
    result = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    (work / 'resume.log').write_bytes(result.stdout)
    assert result.returncode == 0 and not path.exists(), result.stdout[-1200:]
    assert b'Stage1 batch resume' in result.stdout and not (work / 'worktodo.txt').read_text().strip()
    print(gpu, param, 'PASS', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exe', type=Path, required=True)
    cli.add_argument('--previous', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--gpu', choices=['cuda', 'opencl'], help='Check native Montgomery seed and resume instead')
    cli.add_argument('--device', type=int, default=0)
    args = cli.parse_args()
    path = args.output.resolve()
    exe = args.exe.resolve()
    if args.gpu:
        run_gpu(path, exe, args.gpu, args.device)
        raise SystemExit(0)
    for model in ('e', 'm0'):
        for source, target in [('gwnum', 'scalar'), ('scalar', 'gwnum')]:
            run_case(path, exe, exe, model, source, target)
        if args.previous:
            run_case(path, args.previous.resolve(), exe, model, 'gwnum', 'gwnum', legacy=True)
        run_case(path, exe, exe, model, 'gwnum', 'scalar', random=True)
