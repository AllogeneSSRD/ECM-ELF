"""CLI, process and log conventions shared by standalone Stage2 probes."""
import argparse
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'test/support'))
from stage_cli import clean_env, fresh_dir, read_log, run_logged, sha256, write_json

__all__ = [
    'ROOT', 'DEFAULT_EXE', 'probe_parser', 'prepare', 'reference', 'run_hex', 'checked_hex',
    'first_fields', 'report', 'copy_worker', 'worker_environment', 'allowed_processes', 'run_monitored',
    'clean_env', 'fresh_dir', 'read_log', 'run_logged', 'sha256', 'write_json',
]

DEFAULT_EXE = ROOT / 'build_dev/build_cuda_cmake/stage2_tree_gpu.exe'


def probe_parser(description, cases=(), *, default_exe=None, require_output=True):
    p = argparse.ArgumentParser(description=description)
    if cases:
        p.add_argument('--case', choices=cases, required=True)
    p.add_argument('--exe', type=Path, required=default_exe is None, default=default_exe)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--output', type=Path, required=require_output)
    return p


def prepare(args):
    if not __debug__:
        raise RuntimeError('Stage2 probes require Python assertions')
    args.exe = args.exe.resolve()
    args.output = fresh_dir(args.output, allow_empty=True)
    return clean_env('NTT_')


def reference():
    spec = importlib.util.spec_from_file_location('mont_ref', ROOT / 'tools/stat/suyama_mont_ref.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_hex(args, env, name, n, b1=20, b2=1000, d=210, *, timeout, sigma=26, curves=None):
    """Keep the process status available for both successful runs and fault tests."""
    cmd = [args.exe, '--real', '--n-hex', format(n, 'x'), '--sigma', sigma, '--b1', b1,
           '--b2', b2, '--d', d, '--device', args.device]
    if curves is not None:
        cmd.extend(['--curves', curves])
    log = args.output / (name + '.log')
    proc = run_logged(cmd, log, env=env, cwd=args.output, timeout=timeout, text=True)
    return proc.returncode, proc.stdout + proc.stderr, log


def checked_hex(*args, canonical=False, **kwargs):
    code, text, log = run_hex(*args, **kwargs)
    assert code == 0, (log, code)
    assert not re.search(r'FATAL|MISMATCH|gmp_check_bad=[1-9]', text), log
    if canonical:
        assert not re.search(r'slot_canonical_bad=[1-9]', text), log
    return text, log


def first_fields(text, log):
    """Read the first record for each requested label, retaining the log on failure."""
    def stat(prefix):
        line = re.search(r'(?m)^' + re.escape(prefix) + r': (.*)', text)
        assert line, (log, prefix)
        return dict(re.findall(r'(\w+)=(\S+)', line[1]))
    return stat


def report(args, rows, **details):
    write_json(args.output / 'summary.json', dict(passed=len(rows), failed=0, runs=rows,
                                                  binary_sha256=sha256(args.exe), **details))
    print(f'TOTAL {len(rows)} passed / 0 failed', flush=True)


def copy_worker(exe, destination, *, name=None, required=('gmp-10.dll', 'build_manifest.json'), optional=()):
    """Isolate a worker and only the runtime files required by this case."""
    destination.mkdir()
    (destination / '.gitignore').write_text('*\n', encoding='ascii')
    target = destination / (name or exe.name)
    shutil.copy2(exe, target)
    for item in (*required, *optional):
        source = exe.parent / item
        if item in required or source.exists():
            shutil.copy2(source, destination / item)
    return target


def worker_environment():
    return clean_env('NTT_', 'ECM_', drop=('CUDA_VISIBLE_DEVICES', 'CUDA_LAUNCH_BLOCKING'))


def allowed_processes(pids):
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader'
    ], text=True)
    rows = [line.split(',', 2) for line in output.splitlines() if line.strip()]
    if any(len(row) != 3 for row in rows):
        raise ValueError('Malformed nvidia-smi process list')
    allowed = []
    for pid in pids:
        names = {row[2].strip() for row in rows if row[1].strip() == str(pid)}
        if len(names) != 1 or not Path(next(iter(names))).is_absolute():
            raise ValueError(f'Cannot bind allowed process {pid}')
        allowed.append(dict(pid=pid, process_name=next(iter(names))))
    return allowed


def run_monitored(command, folder, *, env, timeout, monitor, allowed):
    """Keep the live combined log on disk and verify other processes around the call."""
    from bench_stage2_version import check_gpu_processes

    check_gpu_processes(monitor, folder.parent, folder / 'before.json', allowed=allowed)
    with (folder / 'console.log').open('wb') as log:
        result = subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    check_gpu_processes(monitor, folder.parent, folder / 'after.json', allowed=allowed)
    return result
