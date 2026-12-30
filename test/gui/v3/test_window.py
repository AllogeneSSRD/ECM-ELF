"""Win32 geometry and caption checks. Real mouse and keyboard tests are opt-in."""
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


def caption_point(hwnd):
    """Wait for a drag report from the loaded UI, independent of menu widths."""
    target = user.FindWindowExW(hwnd, None, 'ECMELFv3Resize', None)
    if not target or not user.IsWindowVisible(target):
        return None
    left, top, right, _ = rect(target)
    scale = user.GetDpiForWindow(hwnd) / 96
    width, y, pad = right - left, round(17 * scale), round(9 * scale)
    region = gdi.CreateRectRgn(0, 0, 0, 0)
    try:
        if not user.GetWindowRgn(target, region):
            return None
        # The resize border must not masquerade as a draggable caption, and
        # the rightmost window button must still receive WebView clicks.
        if gdi.PtInRegion(region, width - round(18 * scale), y):
            return None
        # Prefer the empty strip to the right of the menu. A correct logo hit
        # alone cannot prove the central drag region is working.
        for x in range(width - pad, max(pad, round(130 * scale)), -3):
            if all(gdi.PtInRegion(region, x + offset, y) for offset in (0, -3, 3)):
                point = left+x, top+y
                packed = (point[0] & 65535) | (point[1] & 65535) << 16
                assert user.SendMessageW(target, 0x84, 0, packed) == 2  # HTCAPTION
                return point
    finally:
        gdi.DeleteObject(region)
    return None


def toggle_caption(hwnd, maximized):
    target = user.FindWindowExW(hwnd, None, 'ECMELFv3Resize', None)
    x, y = until(lambda: caption_point(hwnd))
    packed = (x & 65535) | (y & 65535) << 16
    # Exercise the native caption procedure without taking over the mouse.
    user.SendMessageW(target, 0xA3, 2, packed)  # WM_NCLBUTTONDBLCLK / HTCAPTION
    until(lambda: bool(user.IsZoomed(hwnd)) == maximized)


def popout_for(pid):
    handle = None
    while True:
        handle = user.FindWindowExW(None, handle, 'ECMELFv3Popout', None)
        if not handle:
            return None
        owner = wt.DWORD()
        user.GetWindowThreadProcessId(handle, ct.byref(owner))
        if owner.value == pid:
            return handle


def launch_popout(hwnd, pid):
    user.SetForegroundWindow(hwnd)
    until(lambda: user.GetForegroundWindow() == hwnd)
    class GuiThreadInfo(ct.Structure):
        _fields_ = [('cbSize', wt.DWORD), ('flags', wt.DWORD), ('hwndActive', wt.HWND),
                    ('hwndFocus', wt.HWND), ('other', wt.HWND * 4), ('caret', wt.RECT)]
    def focused():
        info = GuiThreadInfo()
        info.cbSize = ct.sizeof(info)
        if not user.GetGUIThreadInfo(0, ct.byref(info)) or info.hwndActive != hwnd:
            return False
        return info.hwndFocus != hwnd and user.GetAncestor(info.hwndFocus, 2) == hwnd
    until(focused)
    assert not any(user.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 16, 17, 18, 80, 91, 92)), 'Input in use'
    pressed = []
    try:
        for key in (17, 16, 80):  # Ctrl+Shift+P
            assert user.GetForegroundWindow() == hwnd and focused(), 'Test WebView lost focus'
            user.keybd_event(key, 0, 0, 0)
            pressed.append(key)
            time.sleep(.035)
    finally:
        for key in reversed(pressed):
            user.keybd_event(key, 0, 2, 0)
    popup = until(lambda: popout_for(pid))
    until(lambda: caption_point(popup))
    assert not user.GetWindow(popup, 4)  # GW_OWNER
    return popup


def check_popout(hwnd, pid):
    before = rect(hwnd)
    popup = launch_popout(hwnd, pid)
    assert user.SetWindowPos(popup, None, 48, 40, 760, 550, 0)
    assert rect(popup) == [48, 40, 808, 590] and rect(hwnd) == before
    user.ShowWindow(hwnd, 6)
    until(lambda: user.IsIconic(hwnd))
    assert user.IsWindowVisible(popup) and not user.IsIconic(popup)
    user.ShowWindow(hwnd, 9)
    until(lambda: not user.IsIconic(hwnd))
    assert user.PostMessageW(popup, 0x10, 0, 0)
    until(lambda: not popout_for(pid))
    assert window(pid) == hwnd and rect(hwnd) == before
    # Leave another view open to exercise coordinated process shutdown.
    launch_popout(hwnd, pid)


def drag(hwnd, side):
    before = rect(hwnd)
    if side == 'caption':
        x, y = until(lambda: caption_point(hwnd))
        dx, dy = 36, 24
        expected = [dx, dy, dx, dy]
    else:
        x, y = edge_point(hwnd, side)
        dx = -36 if 'w' in side else 36 if 'e' in side else 0
        dy = -36 if 'n' in side else 36 if 's' in side else 0
        expected = [dx if 'w' in side else 0, dy if 'n' in side else 0,
                    dx if 'e' in side else 0, dy if 's' in side else 0]
    assert not user.GetAsyncKeyState(1) & 0x8000, 'Left mouse button in use'
    assert user.GetForegroundWindow() == hwnd, 'Test window lost focus'
    assert user.GetAncestor(user.WindowFromPoint(wt.POINT(x, y)), 2) == hwnd, 'Test window obstructed'
    assert user.SetCursorPos(x, y), ct.WinError(ct.get_last_error())
    time.sleep(.08)
    target = user.WindowFromPoint(wt.POINT(x, y))
    assert user.GetAncestor(target, 2) == hwnd, 'Test window obstructed'
    name = ct.create_unicode_buffer(128)
    user.GetClassNameW(target, name, len(name))
    assert name.value == 'ECMELFv3Resize' and user.GetForegroundWindow() == hwnd, ('Unexpected input target', name.value)
    pointer = wt.POINT()
    assert user.GetCursorPos(ct.byref(pointer)) and (pointer.x, pointer.y) == (x, y), 'Pointer moved'
    try:
        user.mouse_event(2, 0, 0, 0, 0)
        time.sleep(.08)
        for step in range(1, 5):
            assert user.GetForegroundWindow() == hwnd, 'Test window lost focus'
            assert user.SetCursorPos(x+dx*step//4, y+dy*step//4), ct.WinError(ct.get_last_error())
            time.sleep(.035)
    finally:
        user.mouse_event(4, 0, 0, 0, 0)
    time.sleep(.09)
    actual = [end-start for start, end in zip(before, rect(hwnd))]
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
    command = [args.exe.resolve(), '--config', config, '--no-autostart',
               '--no-sensors', '--no-web', '--profile', root/'profile']
    proc = subprocess.Popen(command, cwd=root)
    hwnd = None
    try:
        hwnd = until(lambda: window(proc.pid))
        until(lambda: user.IsWindowVisible(hwnd))
        until(lambda: user.FindWindowExW(hwnd, None, 'ECMELFv3Resize', None))
        # The controller is created before the web document is loaded.
        until(lambda: caption_point(hwnd))
        report = {'start': rect(hwnd), 'maximized': bool(user.IsZoomed(hwnd))}
        print(report, flush=True)
        user.ShowWindow(hwnd, 9)
        until(lambda: not user.IsZoomed(hwnd))
        report['restored'] = rect(hwnd)
        time.sleep(.3)
        report['caption'] = until(lambda: caption_point(hwnd))
        report['hits'] = {side: hit_test(hwnd, side) for side in HITS}
        print('WM_NCHITTEST', report['hits'], flush=True)
        assert report['hits'] == HITS, report
        if args.drag:
            user.SetForegroundWindow(hwnd)
            until(lambda: user.GetForegroundWindow() == hwnd)
            cursor = wt.POINT()
            until(lambda: user.GetCursorPos(ct.byref(cursor)))
            try:
                report['edges'] = {}
                for side in (*HITS, 'caption'):
                    assert user.SetWindowPos(hwnd, None, 100, 90, 900, 640, 0)
                    time.sleep(.1)
                    report['edges'][side] = drag(hwnd, side)
            finally:
                if user.GetForegroundWindow() == hwnd and not user.GetAsyncKeyState(1) & 0x8000:
                    user.SetCursorPos(cursor.x, cursor.y)
        before = rect(hwnd)
        user.ShowWindow(hwnd, 3)
        until(lambda: user.IsZoomed(hwnd))
        report['maximized_caption'] = until(lambda: caption_point(hwnd))
        user.ShowWindow(hwnd, 9)
        until(lambda: not user.IsZoomed(hwnd))
        report['roundtrip'] = rect(hwnd) == before
        toggle_caption(hwnd, True)
        toggle_caption(hwnd, False)
        report['double_click'] = rect(hwnd) == before
        assert report['double_click'], report
        if args.popout:
            check_popout(hwnd, proc.pid)
            report['popout'] = True
        (root/'report.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        if args.drag:
            assert all(report['edges'].values()), report
        assert report['roundtrip'], report
        assert report['restored'] == [135, 129, 1075, 779], report
        assert report['maximized'] == maximized, report
        assert maximized or report['start'] == report['restored'], report
        # Persist the normal rectangle even if the user exits maximized or minimized.
        assert user.SetWindowPos(hwnd, None, 73, 62, 870, 530, 0)
        moved = [73, 62, 943, 592]
        until(lambda: rect(hwnd) == moved)
        user.ShowWindow(hwnd, 6 if maximized else 3)
        until(lambda: user.IsIconic(hwnd) if maximized else user.IsZoomed(hwnd))
    finally:
        if hwnd:
            user.PostMessageW(hwnd, 0x10, 0, 0)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
    assert proc.returncode == 0 and config.read_bytes() == original

    def reopen(expected, zoomed):
        child = subprocess.Popen(command, cwd=root)
        handle = None
        try:
            handle = until(lambda: window(child.pid))
            until(lambda: user.IsWindowVisible(handle) and caption_point(handle))
            assert not user.IsIconic(handle)
            assert bool(user.IsZoomed(handle)) == zoomed
            if zoomed:
                user.ShowWindow(handle, 9)
            until(lambda: rect(handle) == expected)
            print('Reopened', expected, 'maximized', zoomed, flush=True)
        finally:
            if handle:
                user.PostMessageW(handle, 0x10, 0, 0)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                raise
        assert child.returncode == 0

    reopen(moved, not maximized)
    assert config.read_bytes() == original
    # An explicit change to the workflow's geometry takes priority over local history.
    edited = original.replace(b'window_width=940', b'window_width=800')
    config.write_bytes(edited)
    reopen([135, 129, 935, 779], maximized)
    assert config.read_bytes() == edited


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--drag', action='store_true', help='Also perform physical mouse drags')
    parser.add_argument('--popout', action='store_true', help='Use the real Ctrl+Shift+P shortcut to test independent views')
    args = parser.parse_args()
    gdi = ct.WinDLL('gdi32')
    gdi.CreateRectRgn.restype = wt.HANDLE
    gdi.PtInRegion.argtypes = [wt.HANDLE, ct.c_int, ct.c_int]
    gdi.DeleteObject.argtypes = [wt.HANDLE]
    user.GetWindowRgn.argtypes = [wt.HWND, wt.HANDLE]
    user.GetWindow.argtypes = [wt.HWND, wt.UINT]
    user.GetWindow.restype = wt.HWND
    user.GetDpiForWindow.argtypes = [wt.HWND]
    user.GetForegroundWindow.restype = wt.HWND
    user.SetForegroundWindow.argtypes = user.IsIconic.argtypes = [wt.HWND]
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
