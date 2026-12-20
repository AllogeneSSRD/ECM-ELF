"""Run one Nsight Systems command with private scratch space and a bounded lifetime."""
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time


RUNNER = Path(__file__).resolve()
SCRATCH = RUNNER.parents[2] / 'nsys'


def wrapped(command, timeout):
    """For generated .cmd files the supervisor must run *after* elevation."""
    return [sys.executable, '-I', str(RUNNER), '--timeout', str(timeout), '--', *map(str, command)]


@contextmanager
def _scratch():
    SCRATCH.mkdir(exist_ok=True)
    if SCRATCH.resolve(strict=True) != SCRATCH:
        raise RuntimeError(f'Refusing redirected scratch directory: {SCRATCH}')
    path = Path(tempfile.mkdtemp(prefix='run-', dir=SCRATCH))
    try:
        yield path
    finally:
        # Windows can retain file locks briefly while job members terminate.
        for attempt in range(21):
            try:
                if path.resolve() != path or path.parent != SCRATCH:
                    raise RuntimeError(f'Refusing redirected scratch directory: {path}')
                shutil.rmtree(path)
                break
            except OSError as error:
                if isinstance(error, FileNotFoundError) and not path.exists():
                    break
                if attempt == 20:
                    raise RuntimeError(f'Could not clean Nsight scratch: {path}') from error
            time.sleep(0.1)


@contextmanager
def _windows_job():
    """Close the entire capture tree, including helpers that outlive nsys.exe."""
    import ctypes as ct
    from ctypes import wintypes as wt

    class BasicLimits(ct.Structure):
        _fields_ = [('process_time', ct.c_longlong), ('job_time', ct.c_longlong),
                    ('flags', wt.DWORD), ('min_ws', ct.c_size_t), ('max_ws', ct.c_size_t),
                    ('processes', wt.DWORD), ('affinity', ct.c_size_t),
                    ('priority', wt.DWORD), ('scheduling', wt.DWORD)]

    class ExtendedLimits(ct.Structure):
        _fields_ = [('basic', BasicLimits), ('io_counters', ct.c_ulonglong * 6),
                    ('memory_limits_and_peaks', ct.c_size_t * 4)]

    kernel = ct.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ct.c_void_p, wt.LPCWSTR]
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    resume = ct.WinDLL('ntdll').NtResumeProcess
    resume.argtypes = [wt.HANDLE]
    resume.restype = wt.LONG
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())

        def start(process):
            # Popen closes the initial thread handle. Resume the suspended process
            # only once it belongs to our job, before it can start any helpers.
            handle = int(process._handle)
            if not kernel.AssignProcessToJobObject(job, handle):
                raise ct.WinError(ct.get_last_error())
            status = resume(handle)
            if status < 0:
                raise OSError(f'NtResumeProcess failed: {status:#x}')

        yield start
    finally:
        kernel.CloseHandle(job)


@contextmanager
def _capture(command, **kwargs):
    if os.name == 'nt':
        with subprocess.Popen(command, creationflags=4, **kwargs) as process:  # CREATE_SUSPENDED
            try:
                # Close the job before Popen waits for any inherited pipe handles.
                with _windows_job() as start:
                    start(process)
                    yield process
            finally:
                if process.poll() is None:  # Also covers job setup failure.
                    process.kill()
    else:
        with subprocess.Popen(command, start_new_session=True, **kwargs) as process:
            try:
                yield process
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def run(command, *, timeout, env=None, check=False, **kwargs):
    """Run a noninteractive CLI command. Reports and logs keep their original cwd."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Nsight timeout must be finite and positive')
    with _scratch() as directory:
        child = dict(os.environ if env is None else env)
        child.update(TEMP=str(directory), TMP=str(directory), TMPDIR=str(directory))
        with _capture(list(map(str, command)), env=child, stdin=subprocess.DEVNULL, **kwargs) as process:
            stdout, stderr = process.communicate(timeout=timeout)
            result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, required=True, help='Maximum seconds per command')
    parser.add_argument('command', nargs='+', help='-- nsys profile ...')
    args = parser.parse_args()
    try:
        return run(args.command, timeout=args.timeout).returncode
    except subprocess.TimeoutExpired:
        print(f'Nsight timed out after {args.timeout:g}s', file=sys.stderr)
        return 124
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
