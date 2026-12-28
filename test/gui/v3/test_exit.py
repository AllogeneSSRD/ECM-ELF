"""Windows GUI v3 close regression. Use only an isolated V2 fake worker."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

user = ct.WinDLL("user32", use_last_error=True)
user.FindWindowExW.argtypes = [wt.HWND, wt.HWND, wt.LPCWSTR, wt.LPCWSTR]
user.FindWindowExW.restype = wt.HWND
user.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
user.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ct.c_int]


def window(pid):
    h = None
    while True:
        h = user.FindWindowExW(None, h, "ECMELFv3", None)
        if not h:
            return None
        owner = wt.DWORD()
        user.GetWindowThreadProcessId(h, ct.byref(owner))
        if owner.value == pid:
            return h


def run(args, name, delay, timeout, count, *, cancel=False):
    root = Path(tempfile.mkdtemp(prefix=name+"-", dir=args.output))
    profile = root / "profile"
    profile.mkdir()
    (profile / "station.json").write_text('{"close":"exit"}', encoding="utf8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = root / "ecm.toml"
    fake = args.worker.resolve().as_posix()
    origin = f"http://127.0.0.1:{port}"
    token = secrets.token_hex(16)
    config.write_text(f"""config_version=4
[shared]
worktodo_file='worktodo.txt'
worker_count={count}
[stage1]
target='cpu'
[gui]
stage1_exe='{fake}'
stage2_exe='{fake}'
graceful_stop_ms={timeout}
web_autostart=true
web_bind='127.0.0.1'
web_port={port}
web_token='{token}'
""" + "".join(f"""[worker.{i}]
name='close-test-{i}'
autostart=true
extra_args='--scenario v2-exit-wait --stop-delay {delay if i == 1 else 150}'
""" for i in range(1, count+1)), encoding="utf8")
    (root / "worktodo.txt").write_text("".join(
        f"[Worker #{i}]\nECMSTAGE1=1,2,127,-1,100,1\n" for i in range(1,count+1)), encoding="utf8")
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    child = subprocess.Popen([args.exe.resolve(), "--profile", profile, "--config", config, "--no-sensors"],
                             startupinfo=startup, cwd=root,
                             env=dict(os.environ, WEBVIEW2_USER_DATA_FOLDER=str(root / "webview")))
    try:
        start = time.monotonic()
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor())
        def action(path, **headers):
            req = urllib.request.Request(origin+"/api/"+path, method="POST",
                headers={"Origin": origin, "X-ECM-Action": "1", **headers})
            try:
                with http.open(req, timeout=1) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code
        states = []
        while time.monotonic() - start < 15:
            assert child.poll() is None
            h = window(child.pid)
            if h:
                try:
                    with http.open(f"http://127.0.0.1:{port}/api/workers", timeout=.6) as r:
                        states = [w["state_code"] for w in json.load(r)["workers"]]
                    if len(states) == count and all(s == "running" for s in states):
                        break
                except OSError:
                    pass
            time.sleep(.1)
        else:
            raise AssertionError(("fixture startup",states))
        if cancel:
            assert action("session", Authorization="Bearer "+token) == 204
        time.sleep(1.3)
        assert user.PostMessageW(h, 0x10, 0, 0)
        start = time.monotonic()
        captions = []
        repeated = False
        cancelled = restored = stopping = False
        while child.poll() is None and time.monotonic()-start < timeout/1000+12:
            if not repeated and time.monotonic()-start > .55:
                assert user.PostMessageW(h, 0x10, 0, 0)
                repeated = True
            buf = ct.create_unicode_buffer(512)
            user.GetWindowTextW(h,buf,len(buf))
            if buf.value and (not captions or captions[-1] != buf.value):
                captions.append(buf.value)
            if cancel and repeated and not cancelled and len({t for t in captions if "最多" in t}) >= 2:
                with http.open(origin+"/api/workers", timeout=1) as r:
                    pending = json.load(r)
                assert pending["control"] is False and pending["tools_api"] is False
                assert pending["workers"][0]["state_code"] == "stopping"
                assert action("watch/on") == 503
                assert action("tools/history") == 503
                # Exercise the Win32 event posted by the WebView's cancel-exit
                # handler. Only the fake worker runs, and its stop must continue.
                assert user.PostMessageW(h, 0x8000+4, 0, 0)
                cancelled = True
            if cancelled and not restored and "GUI v3" in buf.value:
                try:
                    with http.open(f"http://127.0.0.1:{port}/api/workers", timeout=.6) as r:
                        data = json.load(r)
                    if data.get("control") and len(data["workers"]) == count:
                        assert data["task_watch"] is False
                        stopping |= any(w["state_code"] == "stopping" for w in data["workers"])
                        if not data["busy"] and all(w["state_code"] == "stopped" and w["can_start"]
                                                    for w in data["workers"]):
                            assert time.monotonic()-start >= delay/1000-.15
                            assert action("watch/off") == 202
                            restored = True
                            # A second exit after cancellation must still work.
                            assert user.PostMessageW(h, 0x10, 0, 0)
                except OSError:
                    pass
            time.sleep(.05)
        elapsed = time.monotonic()-start
        result = dict(scenario=name, seconds=round(elapsed,2), exit=child.poll(), titles=captions,
                      cancelled=cancelled, stopping_after_cancel=stopping, restored=restored)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        (root / "result.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
        assert child.returncode == 0 and elapsed >= min(delay,timeout)/1000-.15
        assert elapsed < min(delay,timeout)/1000+5
        assert repeated
        if cancel:
            assert cancelled and stopping and restored, result
        assert any(f"剩余 {count} 个" in title for title in captions)
        assert any("剩余 1 个" in title for title in captions)
        assert len({title for title in captions if "最多" in title}) >= 2
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("exe","worker","output"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    assert args.worker.name == "ecm_gui_v2_fake_worker.exe" and args.worker.is_file()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args, "delayed", 2200, 8000, 3)
    run(args, "timeout", 9000, 1500, 1)
    run(args, "cancel", 2900, 8000, 1, cancel=True)
