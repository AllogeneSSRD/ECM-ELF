"""Interactive Win32 test. Uses a disposable workflow and the real mouse for edge drags."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import subprocess
import tempfile
import time

from test_exit import user, window


def rect(hwnd):
    r = wt.RECT()
    assert user.GetWindowRect(hwnd, ct.byref(r))
    return [r.left, r.top, r.right, r.bottom]


def until(check):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        result = check()
        if result:
            return result
        time.sleep(.05)
    raise AssertionError('Window did not reach the requested state')


HITS = {'e': 11, 'w': 10, 's': 15, 'n': 12, 'se': 17, 'nw': 13, 'sw': 16, 'ne': 14}


def edge_point(hwnd, side):
    l, t, r, b = rect(hwnd)
    x = l+3 if 'w' in side else r-4 if 'e' in side else (l+r)//2
    y = t+3 if 'n' in side else b-4 if 's' in side else (t+b)//2
    return x, y


def hit_test(hwnd, side):
    x, y = edge_point(hwnd, side)
    # Inspect the actual top child and its clipping region, even if another
    # application covers the test window. Only --drag requires pointer access.
    target = user.GetWindow(hwnd, 5)  # GW_CHILD
    assert target == user.FindWindowExW(hwnd, None, 'ECMELFv3Resize', None)
    assert user.IsWindowVisible(target)
    l, t, r, b = rect(target)
    region = gdi.CreateRectRgn(0, 0, 0, 0)
    try:
        assert user.GetWindowRgn(target, region)
        assert gdi.PtInRegion(region, x-l, y-t)
        assert not gdi.PtInRegion(region, (r-l)//2, (b-t)//2)
    finally:
        gdi.DeleteObject(region)
    return user.SendMessageW(target, 0x84, 0, (x & 65535) | (y & 65535) << 16)


def drag(hwnd, side):
    before = rect(hwnd)
    x, y = edge_point(hwnd, side)
    dx = -36 if 'w' in side else 36 if 'e' in side else 0
    dy = -36 if 'n' in side else 36 if 's' in side else 0
    assert not user.GetAsyncKeyState(1) & 0x8000, 'Left mouse button in use'
    assert user.GetAncestor(user.WindowFromPoint(wt.POINT(x, y)), 2) == hwnd, 'Test window obstructed'
    assert user.SetCursorPos(x, y), ct.WinError(ct.get_last_error())
    time.sleep(.08)
    target = user.WindowFromPoint(wt.POINT(x, y))
    assert user.GetAncestor(target, 2) == hwnd, 'Test window obstructed'
    name = ct.create_unicode_buffer(128)
    user.GetClassNameW(target, name, len(name))
    try:
        user.mouse_event(2, 0, 0, 0, 0)
        time.sleep(.08)
        for step in range(1, 5):
            assert user.SetCursorPos(x+dx*step//4, y+dy*step//4), ct.WinError(ct.get_last_error())
            time.sleep(.035)
    finally:
        user.mouse_event(4, 0, 0, 0, 0)
    time.sleep(.09)
    actual = [end-start for start, end in zip(before, rect(hwnd))]
    expected = [dx if 'w' in side else 0, dy if 'n' in side else 0,
                dx if 'e' in side else 0, dy if 's' in side else 0]
    print(side, 'target', name.value, 'delta', actual, flush=True)
    return actual == expected


def run(args, maximized):
    root = Path(tempfile.mkdtemp(dir=args.output, prefix='window-')).resolve()
    config = root / 'ecm.toml'
    config.write_text(f"""config_version=4
[shared]
worker_count=1
worktodo_file='worktodo.txt'
[gui]
web_autostart=false
window_x=135
window_y=129
window_width=940
window_height=650
window_maximized={str(maximized).lower()}
[worker.1]
autostart=false
""", encoding='utf8')
    (root / 'worktodo.txt').touch()
    original = config.read_bytes()
    proc = subprocess.Popen([args.exe.resolve(), '--config', config, '--no-autostart',
                             '--no-sensors', '--no-web', '--profile', root/'profile'], cwd=root)
    hwnd = None
    try:
        hwnd = until(lambda: window(proc.pid))
        until(lambda: user.IsWindowVisible(hwnd))
        until(lambda: user.FindWindowExW(hwnd, None, 'ECMELFv3Resize', None))
        # The controller is created before the web document is loaded.
        time.sleep(1)
        report = {'start': rect(hwnd), 'maximized': bool(user.IsZoomed(hwnd))}
        print(report, flush=True)
        user.ShowWindow(hwnd, 9)
        until(lambda: not user.IsZoomed(hwnd))
        report['restored'] = rect(hwnd)
        time.sleep(.3)
        report['hits'] = {side: hit_test(hwnd, side) for side in HITS}
        print('WM_NCHITTEST', report['hits'], flush=True)
        assert report['hits'] == HITS, report
        if args.drag:
            cursor = wt.POINT()
            until(lambda: user.GetCursorPos(ct.byref(cursor)))
            try:
                report['edges'] = {}
                for side in HITS:
                    assert user.SetWindowPos(hwnd, None, 100, 90, 900, 640, 0)
                    time.sleep(.1)
                    report['edges'][side] = drag(hwnd, side)
            finally:
                if not user.GetAsyncKeyState(1) & 0x8000:
                    user.SetCursorPos(cursor.x, cursor.y)
        before = rect(hwnd)
        user.ShowWindow(hwnd, 3)
        until(lambda: user.IsZoomed(hwnd))
        user.ShowWindow(hwnd, 9)
        until(lambda: not user.IsZoomed(hwnd))
        report['roundtrip'] = rect(hwnd) == before
        (root/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        if args.drag:
            assert all(report['edges'].values()), report
        assert report['roundtrip'], report
        assert report['restored'] == [135, 129, 1075, 779], report
        assert report['maximized'] == maximized, report
        assert maximized or report['start'] == report['restored'], report
    finally:
        if hwnd:
            user.PostMessageW(hwnd, 0x10, 0, 0)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
    assert proc.returncode == 0 and config.read_bytes() == original


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--drag', action='store_true', help='Also perform physical mouse drags')
    args = parser.parse_args()
    gdi = ct.WinDLL('gdi32')
    gdi.CreateRectRgn.restype = wt.HANDLE
    gdi.PtInRegion.argtypes = [wt.HANDLE, ct.c_int, ct.c_int]
    gdi.DeleteObject.argtypes = [wt.HANDLE]
    user.GetWindowRgn.argtypes = [wt.HWND, wt.HANDLE]
    user.GetWindow.argtypes = [wt.HWND, wt.UINT]
    user.GetWindow.restype = wt.HWND
    user.SetThreadDpiAwarenessContext(ct.c_void_p(-4))
    user.WindowFromPoint.argtypes = [wt.POINT]
    user.WindowFromPoint.restype = user.GetAncestor.restype = wt.HWND
    user.GetAncestor.argtypes = [wt.HWND, wt.UINT]
    user.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ct.c_int]
    user.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    user.SendMessageW.restype = ct.c_ssize_t
    user.GetWindowRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
    user.IsWindowVisible.argtypes = user.IsZoomed.argtypes = [wt.HWND]
    user.ShowWindow.argtypes = [wt.HWND, ct.c_int]
    user.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT]
    args.output.mkdir(exist_ok=True, parents=True)
    for maximized in (False, True):
        run(args, maximized)
