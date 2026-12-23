"""Native static anchoring, idle motion and edge contact in separate workspaces."""

import argparse
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from renderer_probe import renderer_args, renderer_clean
from win32_probe import capture, close, user, window


def rect(hwnd):
    box = w.RECT()
    assert user.GetWindowRect(hwnd, c.byref(box))
    return [box.left, box.top, box.right, box.bottom]


def client(hwnd):
    area, origin = w.RECT(), w.POINT()
    assert user.GetClientRect(hwnd, c.byref(area)) and user.ClientToScreen(hwnd, c.byref(origin))
    return [origin.x, origin.y, origin.x + area.right, origin.y + area.bottom]


def anchor(hwnd, pet, out):
    time.sleep(0.4)
    user.PostMessageW(hwnd, 0x8022, 8, 5)
    time.sleep(0.4)
    for position, side in [('bottom', 3), ('top', 1)]:
        if position == 'top':
            user.SetWindowPos(hwnd, None, 200, 400, 1000, 800, 0x14)
            time.sleep(0.4)
        bottom, owner = rect(pet)[3], client(hwnd)
        assert bottom == owner[side], (position, bottom, owner)
        capture(pet, out / f'doze-{position}.png')
    user.SendMessageW.restype = c.c_ssize_t
    assert user.SendMessageW(pet, 0x21, hwnd, 0x2010001) == 3
    return dict(
        passed=True, client_bottom_anchor=True, client_top_anchor=True, sleep_native_capture=True, no_activation=True
    )


def idle(proc, hwnd, pet, out, log):
    samples = []
    time.sleep(0.5)
    capture(pet, out / 'idle.png')
    start = time.monotonic()
    for index in range(260):
        assert proc.poll() is None
        box = rect(pet)
        samples.append([round(time.monotonic() - start, 3), box[0], box[1]])
        if index in [120, 125, 130, 135]:
            capture(pet, out / f'motion-{index}.png')
        time.sleep(0.1)
    ys = [s[2] for s in samples]
    limit = math.ceil(3 * user.GetDpiForWindow(hwnd) / 96) + 1
    assert 0 < max(ys) - min(ys) <= limit, (min(ys), max(ys), limit)
    before = len(log.read_text(encoding='utf-8'))
    user.PostMessageW(pet, 0x201, 1, 0)
    user.PostMessageW(pet, 0x202, 0, 0)
    end = time.monotonic() + 3
    wink = False
    while time.monotonic() < end:
        text = log.read_text(encoding='utf-8')[before:]
        wink = wink or 'pet: mood=6 ' in text
        if wink and 'pet: mood=0 ' in text:
            break
        time.sleep(0.05)
    assert wink and 'pet: mood=0 ' in text
    assert log.read_text(encoding='utf-8').count('pet: mood=0 ') <= 3, 'Floating should not spam transition logs'

    return dict(
        passed=True,
        samples=samples,
        movement_pixels=max(ys) - min(ys),
        click_response=True,
        no_compute_or_clock_writes=True,
    )


def edge_float(proc, hwnd, pet, out, log):
    def observe(edge, seconds):
        samples = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert proc.poll() is None
            owner, spot = client(hwnd), rect(pet)
            offset = spot[3] - owner[1] if edge == 'top' else owner[3] - spot[3]
            samples.append(dict(offset=offset, owner=owner, pet=spot))
            time.sleep(0.04)
        capture(pet, out / (edge + '.png'))
        return samples

    cases = {}
    samples = {}
    time.sleep(0.3)
    samples['top'] = observe('top', 7.4)
    limit = math.ceil(3 * user.GetDpiForWindow(hwnd) / 96) + 1
    offsets = [s['offset'] for s in samples['top']]
    cases['external_float_never_separates'] = min(offsets) >= 0 and max(offsets) <= limit
    cases['external_float_preserved'] = max(offsets) > min(offsets)
    # Reuse the frame-paused OS move path that updates pet placement directly.
    user.PostMessageW(hwnd, 0x112, 0xF010, 0)
    time.sleep(0.3)
    paused_frames = log.read_text(encoding='utf-8').count('\nframe:')
    before_owner, before_pet = client(hwnd), rect(pet)
    moves = []
    try:
        for x, y in [(300, 430), (400, 470)]:
            user.SetWindowPos(hwnd, None, x, y, 1000, 800, 0x14)
            owner, spot = client(hwnd), rect(pet)
            moves.append(dict(owner=owner, pet=spot))
    finally:
        user.PostMessageW(hwnd, 0x100, 0x1B, 1)
        user.PostMessageW(hwnd, 0x101, 0x1B, 0xC0000001)
    cases['native_move_keeps_contact'] = all(0 <= m['pet'][3] - m['owner'][1] <= limit for m in moves)
    cases['native_move_preserves_offset'] = all(
        m['pet'][3] - m['owner'][1] == before_pet[3] - before_owner[1] for m in moves
    )
    # Escape ends the OS modal loop asynchronously and restores its original
    # owner position. Wait for normal rendering before starting the next case.
    deadline = time.monotonic() + 4
    while log.read_text(encoding='utf-8').count('\nframe:') <= paused_frames and time.monotonic() < deadline:
        time.sleep(0.03)
    assert log.read_text(encoding='utf-8').count('\nframe:') > paused_frames
    user.SetWindowPos(hwnd, None, 200, 0, 1000, 800, 0x14)
    time.sleep(0.3)
    assert client(hwnd)[1] == 0
    samples['bottom'] = observe('bottom', 4)
    offsets = [s['offset'] for s in samples['bottom']]
    cases['internal_float_stays_inside'] = min(offsets) >= 0 and max(offsets) <= limit

    return dict(
        passed=all(cases.values()),
        cases=cases,
        samples=samples,
        moves=moves,
        scope='DX11, isolated empty workflow, no ECM or NVML',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('anchor', 'idle', 'edge-float'), default='anchor')
    parser.add_argument('--renderer', choices=('dx11', 'vulkan'), default='dx11')
    parser.add_argument('--layers', type=Path)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.case == 'anchor' and args.layers is None:
        parser.error('anchor requires --layers')
    if args.case != 'anchor' and (args.renderer != 'dx11' or args.layers):
        parser.error('idle and edge-float require default DX11 without --layers')

    exe, out = args.exe.resolve(), args.out.resolve()
    out.mkdir(parents=True)
    cfg = out / 'ecm.toml'
    log = out / ('idle.log' if args.case == 'idle' else 'pet.log')
    env = os.environ.copy()
    cmd = [str(exe), '--config', str(cfg), '--diagnostics', str(log), '--no-nvml', '--pet']
    if args.case == 'anchor':
        env['VK_LAYER_PATH'] = str(args.layers.resolve())
        cfg.write_text('config_version=4\n', encoding='utf-8')
        cmd += ['--pet-static', '--audit-app', *renderer_args(args.renderer)]
    elif args.case == 'idle':
        cfg.write_text('config_version=4\n[gui]\nlogs=false\ninspector=false\npet_enabled=true\npet_animate=true\n')
    else:
        cfg.write_text('[gui]\nNumWorkers=1\n[workers.1]\nautostart=0\n')
        original = cfg.read_bytes()
        state = out / 'ui.toml'
        state.write_text('[ui]\nlogs=false\n[window]\ntitle_bar=false\n[pet]\nenabled=true\nanimate=true\nleft=72\n')
        cmd += ['--ui-state', str(state)]

    user.SetThreadDpiAwarenessContext.argtypes = [c.c_void_p]
    user.SetThreadDpiAwarenessContext.restype = c.c_void_p
    previous_context = user.SetThreadDpiAwarenessContext(c.c_void_p(-4))
    if args.case == 'anchor':
        assert previous_context
    user.ClientToScreen.argtypes = [w.HWND, c.POINTER(w.POINT)]
    user.ClientToScreen.restype = w.BOOL
    proc = subprocess.Popen(cmd, cwd=out, env=env)
    hwnd = None
    try:
        hwnd = window(proc.pid, 'ecm_gui_v2')
        y = {'anchor': 0, 'idle': 350, 'edge-float': 400}[args.case]
        user.SetWindowPos(hwnd, None, 200, y, 1000, 800, 0x14)
        user.ShowWindow(hwnd, 4)
        pet = window(proc.pid, 'ecm_gui_v2_pet')
        if args.case == 'anchor':
            report = anchor(hwnd, pet, out)
            report['renderer'] = args.renderer
        elif args.case == 'idle':
            report = idle(proc, hwnd, pet, out, log)
        else:
            report = edge_float(proc, hwnd, pet, out, log)
    finally:
        if hwnd is not None:
            close(proc, hwnd)
        elif proc.poll() is None:
            proc.kill()
            proc.wait()
    if args.case == 'edge-float':
        assert cfg.read_bytes() == original
    assert renderer_clean(log.read_text(encoding='utf-8'), args.renderer)
    if args.case != 'anchor':
        report['exe_sha256'] = hashlib.sha256(exe.read_bytes()).hexdigest()
    (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('samples', 'moves')}))
    assert report['passed'], report['cases']


if __name__ == '__main__':
    main()
