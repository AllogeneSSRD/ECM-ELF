"""Select one native host scenario, keeping Vulkan checks outside the DX11 suite."""

import argparse
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from renderer_probe import renderer_clean
from win32_probe import capture, close, kernel, process_sample, psapi, user, window


def modules(pid):
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    kernel.OpenProcess.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    psapi.EnumProcessModulesEx.argtypes = [w.HANDLE, c.POINTER(c.c_void_p), w.DWORD, c.POINTER(w.DWORD), w.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [w.HANDLE, c.c_void_p, w.LPWSTR, w.DWORD]
    handle = kernel.OpenProcess(0x410, False, pid)
    assert handle
    try:
        values = (c.c_void_p * 2048)()
        needed = w.DWORD()
        assert psapi.EnumProcessModulesEx(handle, values, c.sizeof(values), c.byref(needed), 3)
        assert needed.value <= c.sizeof(values)
        result = []
        for item in values[: needed.value // c.sizeof(c.c_void_p)]:
            name = c.create_unicode_buffer(32768)
            assert psapi.GetModuleFileNameExW(handle, item, name, len(name))
            result.append(Path(name.value).name.lower())
        return sorted(result)
    finally:
        kernel.CloseHandle(handle)


def dx11(exe, out):
    log = out / 'dx11.log'
    env = os.environ.copy()
    env.pop('VULKAN_SDK', None)
    env.pop('VK_LAYER_PATH', None)
    env.pop('VK_INSTANCE_LAYERS', None)
    config = out / 'ecm.toml'
    config.write_text('config_version=4\n')
    proc = subprocess.Popen(
        [str(exe), '--config', str(config), '--diagnostics', str(log), '--no-nvml'], cwd=out, env=env
    )
    hwnd = window(proc.pid, 'ecm_gui_v2')
    user.ShowWindow(hwnd, 4)
    try:
        end = time.monotonic() + 12
        while 'frame: 1' not in log.read_text(encoding='utf-8'):
            assert proc.poll() is None and time.monotonic() < end
            time.sleep(0.05)
        loaded = modules(proc.pid)
        assert 'd3d11.dll' in loaded and 'dxgi.dll' in loaded
        assert 'gmp-10.dll' not in loaded and 'libpari.dll' not in loaded
        assert 'vulkan-1.dll' not in loaded and 'nvoglv64.dll' not in loaded
        for x, y, width, height in [(80, 80, 1400, 1000), (100, 100, 900, 700), (80, 80, 1400, 1000)]:
            assert user.SetWindowPos(hwnd, None, x, y, width, height, 0x14)
            time.sleep(0.2)
        user.ShowWindow(hwnd, 6)
        time.sleep(0.3)
        user.ShowWindow(hwnd, 9)
        time.sleep(0.3)
        capture(hwnd, out / 'restored.png')
    finally:
        close(proc, hwnd)
    text = log.read_text(encoding='utf-8')
    assert proc.returncode == 0 and renderer_clean(text, 'dx11')
    assert text.count('dx11_swapchain: rebuild=') >= 2
    return dict(
        passed=True,
        renderer='dx11',
        default_without_renderer_override=True,
        vulkan_loader_not_loaded=True,
        loaded_modules=loaded,
        resize_minimize_restore=True,
        exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        desktop_refresh_qualified=False,
    )


def vulkan_command(exe, log, *switches, state=None):
    return [str(exe), '--renderer', 'vulkan', '--diagnostics', str(log),
            '--ui-state', str(state or log.with_suffix('.toml')), '--no-nvml', *switches]


def vulkan(exe, out, env, startup):
    cases = []
    for name, switches, expected in [
        ('normal', ['--frames', '12'], 0),
        ('no-loader', ['--no-loader'], 1),
        ('device-lost', ['--inject-failure', 'device-lost'], 1),
        ('surface-lost', ['--inject-failure', 'surface-lost'], 1),
        ('invalid-option', ['--unknown'], 1),
    ]:
        command = vulkan_command(exe, out / (name + '.log'), *switches)
        run = subprocess.run(command, startupinfo=startup, env=env, cwd=out, capture_output=True, timeout=30)
        (out / (name + '.stdout')).write_bytes(run.stdout + run.stderr)
        assert run.returncode == expected, (name, run.returncode)
        if name != 'invalid-option':
            text = (out / (name + '.log')).read_text(encoding='utf-8')
            assert 'validation_summary: errors=0' in text, text
            assert ('error:' in text) == (expected != 0), text
            if name in ('device-lost', 'surface-lost'):
                assert 'injected renderer failure' in text, text
        cases.append(
            {'name': name, 'exit': run.returncode, 'injected': name in ('device-lost', 'surface-lost', 'no-loader')}
        )
    log = out / 'lifecycle.log'
    command = vulkan_command(exe, log, '--validation')
    process = subprocess.Popen(
        command, startupinfo=startup, env=env, cwd=out, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    hwnd = window(process.pid, 'ecm_gui_v2')
    try:
        end = time.monotonic() + 15
        while time.monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError(log.read_text(encoding='utf-8'))
            if log.exists() and 'frame: 1' in log.read_text(encoding='utf-8'):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError('Vulkan first frame was not submitted')
        for size in [(800, 600), (1280, 800), (900, 650), (1100, 760)]:
            assert user.SetWindowPos(hwnd, None, 0, 0, *size, 0x0016)
            time.sleep(0.3)
        user.ShowWindow(hwnd, 6)
        time.sleep(0.4)
        user.ShowWindow(hwnd, 4)
        time.sleep(0.5)
        begin = process_sample(process)
        time.sleep(2)
        end_sample = process_sample(process)
        capture(hwnd, out / 'host.png')
        measurement = {
            'duration_seconds': 2,
            'cpu_seconds': end_sample['cpu_seconds'] - begin['cpu_seconds'],
            'working_set_bytes': end_sample['working_set_bytes'],
            'private_bytes': end_sample['private_bytes'],
        }
    finally:
        if process.poll() is None:
            close(process, hwnd)
    text = log.read_text(encoding='utf-8')
    assert process.returncode == 0, text
    assert 'validation=1' in text and 'validation_summary: errors=0 warnings=0' in text, text
    assert len(re.findall(r'swapchain: rebuild=', text)) >= 4, text
    assert 'worker_processes=0' in text, text
    cases.append({'name': 'validation-lifecycle', 'exit': process.returncode, 'resize_minimize_restore': True})
    return {
        'passed': True,
        'exe': str(exe),
        'sha256': hashlib.sha256(exe.read_bytes()).hexdigest(),
        'cases': cases,
        'validation': True,
        'measurement': measurement,
        'limits': ['Single window only. Use viewport for detached windows.',
                   'Lost device or surface cases use injected faults.'],
    }


def viewport(exe, out, env, startup):
    log = out / 'viewport.log'
    command = vulkan_command(exe, log, '--frames', '10', '--multi-viewport', '--detach-probe',
                             '--validation', '--audit-app', state=out / 'ui.toml')
    run = subprocess.run(command, cwd=out, env=env, startupinfo=startup, timeout=20)
    text = log.read_text(encoding='utf-8')
    assert run.returncode == 0 and 'validation_summary: errors=0 warnings=0' in text, text

    return dict(passed=True, acquire_before_use=True)


def failure_shutdown(exe, out, env, startup, worker):
    cfg = out / 'ecm.toml'
    queue = out / 'worktodo.txt'
    queue.write_text('[Worker #1]\nECMSTAGE1=1,2,127,-1,100,1\n')
    cfg.write_text(
        f'[shared]\nworktodo={json.dumps(str(queue))}\n'
        f'[gui]\nNumWorkers=1\ngraceful_stop_ms=1200\nexe={json.dumps(str(worker.resolve()))}\n'
        '[workers.1]\nautostart=0\nextra_args="--scenario v2-checkpoint-stop"\n'
    )
    before = cfg.read_bytes()
    kernel.OpenProcess.argtypes = [c.c_ulong, c.c_int, c.c_ulong]
    kernel.OpenProcess.restype = c.c_void_p
    kernel.GetExitCodeProcess.argtypes = [c.c_void_p, c.POINTER(c.c_ulong)]
    kernel.CloseHandle.argtypes = [c.c_void_p]
    cases = {}
    for fault in ['device-lost', 'surface-lost']:
        log = out / (fault + '.log')
        command = vulkan_command(exe, log, '--config', str(cfg), '--validation', '--start-worker', '1',
                                 '--inject-failure', fault)
        run = subprocess.run(command, cwd=out, env=env, startupinfo=startup, timeout=30)
        text = log.read_text(encoding='utf-8')
        assert (
            run.returncode == 1
            and 'injected renderer failure' in text
            and 'graceful stop requested' in text
            and 'shutdown: terminated' not in text
        )
        assert 'validation_summary: errors=0 warnings=0' in text
        pid = int(re.search(r'started pid=(\d+)', text)[1])
        handle = kernel.OpenProcess(0x1000, False, pid)
        if handle:
            code = c.c_ulong()
            assert kernel.GetExitCodeProcess(handle, c.byref(code))
            kernel.CloseHandle(handle)
            assert code.value != 259
        cases[fault] = dict(worker_pid=pid, safely_stopped=True)
    assert cfg.read_bytes() == before

    return dict(passed=True, cases=cases, business_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('dx11', 'vulkan', 'viewport', 'failure-shutdown'), required=True)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--layers', type=Path, help='Vulkan validation layer directory')
    parser.add_argument('--worker', type=Path, help='Fake worker for failure-shutdown')
    args = parser.parse_args()
    if args.case in ('viewport', 'failure-shutdown') and not args.layers:
        parser.error(f'{args.case} requires --layers')
    if args.case == 'dx11' and args.layers:
        parser.error('DX11 does not use --layers')
    if bool(args.worker) != (args.case == 'failure-shutdown'):
        parser.error('Supply --worker only for failure-shutdown')
    exe, out = args.exe.resolve(), args.out.resolve()
    out.mkdir(parents=True)
    if args.case == 'dx11':
        result = dx11(exe, out)
    else:
        env = os.environ.copy()
        if args.layers:
            env['VK_LAYER_PATH'] = str(args.layers.resolve())
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        if args.case == 'failure-shutdown':
            result = failure_shutdown(exe, out, env, startup, args.worker)
        elif args.case == 'viewport':
            result = viewport(exe, out, env, startup)
        else:
            result = vulkan(exe, out, env, startup)
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
