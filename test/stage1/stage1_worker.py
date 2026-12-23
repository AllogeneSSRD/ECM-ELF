"""Stage1 worker processes, stop requests and per-invocation evidence."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'support'))
from stage_cli import read_log, run_logged, sha256, write_json

__all__ = ['pausable_process', 'read_log', 'worker_calls']


def worker_calls(out, env, report, *, timeout=600, verify=None):
    """Record each completed call even when a later assertion in the scenario fails."""
    def persist():
        write_json(out / 'summary.json', report)

    def call(name, command, input=None, *, good=True, extra=None):
        log = out / (name + '.log')
        if verify:
            verify()
        proc = run_logged(command, log, cwd=out, env=env | (extra or {}), input=input, timeout=timeout)
        raw = proc.stdout + proc.stderr
        if (proc.returncode == 0) != good:
            raise AssertionError((name, proc.returncode, raw[-2000:]))
        if verify:
            verify()
        report['checks'].append(dict(name=name, exit=proc.returncode, log_sha256=sha256(log)))
        persist()
        print('PASS', name, flush=True)
        return raw.decode('utf-8', 'replace')

    return call, persist


@contextmanager
def pausable_process(command, work, env, log_path):
    """Stop a queue worker via its inherited event or SIGINT and always reap it."""
    with log_path.open('wb') as output:
        event = None
        process = None
        args = list(map(str, command))
        options = {}
        if os.name == 'nt':
            class SecurityAttributes(ctypes.Structure):
                _fields_ = [('length', wintypes.DWORD), ('descriptor', wintypes.LPVOID),
                            ('inherit', wintypes.BOOL)]

            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.CreateEventW.argtypes = [ctypes.POINTER(SecurityAttributes), wintypes.BOOL,
                                            wintypes.BOOL, wintypes.LPCWSTR]
            kernel.CreateEventW.restype = wintypes.HANDLE
            kernel.SetEvent.argtypes = kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.SetEvent.restype = kernel.CloseHandle.restype = wintypes.BOOL
            attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)
            event = kernel.CreateEventW(ctypes.byref(attributes), True, False, None)
            if not event:
                raise ctypes.WinError(ctypes.get_last_error())
            args += ['--stage1-stop-handle', str(event)]
            options = dict(close_fds=False, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            options = dict(start_new_session=True)

        def stop():
            if event is None:
                process.send_signal(signal.SIGINT)
            elif not kernel.SetEvent(event):
                raise ctypes.WinError(ctypes.get_last_error())

        try:
            process = subprocess.Popen(args, cwd=work, env=env, stdout=output, stderr=output, **options)
            yield process, stop
        finally:
            try:
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
            finally:
                if event is not None:
                    kernel.CloseHandle(event)
