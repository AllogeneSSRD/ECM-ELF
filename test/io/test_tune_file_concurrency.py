"""Exercise the shared tune writer through the Windows Stage2 merge CLI, without a GPU."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import time
import tomllib


@contextmanager
def open_file(path, access, share, disposition):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    handle = create(str(path), access, share, None, disposition, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        close(handle)


def fixture(path, gpu, length):
    row = dict(length=length, iter_per_s=1000, batch=1, ntt_type="stage2_convolution",
               condition=0, repeats=2, stddev_seconds=0.00001)
    path.write_text('[profile]\nformat = 16\nunit = "full_stage2"\n'
                    f'[condition.0]\nuuid_hex = "{gpu}"\n[ntt]\nmatrix = [\n'
                    f'{json.dumps(list(row))},\n{json.dumps(list(row.values()))},\n]\n', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dest, config = out / "tune.toml", out / "ecm.toml"
    marker = out / "tune.toml.publish.lock"
    config.write_text("config_version=4\n", encoding="utf-8")
    initial = out / "initial.toml"
    fixture(initial, "a" * 32, 8192)
    dest.write_bytes(initial.read_bytes() + b"\n[cpu_stage2]\nformat = 1\n# preserved section\n")
    seed = dest.read_bytes()

    def command(name, length):
        source = out / f"{name}.toml"
        fixture(source, name * 32, length)
        return [str(args.exe.resolve()), "--target", "gpu", "--device", "9999", "--config", str(config),
                "--tune", "ecm", "--tune-merge", str(source), "--tune-file", str(dest)]

    def start(stack, call, name):
        log = stack.enter_context((out / f"{name}.log").open("wb"))
        return stack.enter_context(subprocess.Popen(call, cwd=out, stdout=log, stderr=subprocess.STDOUT))

    # GENERIC_READ | GENERIC_WRITE, no sharing, OPEN_ALWAYS. Both CLI writers
    # must wait for this third publisher and then merge under the same lock.
    with ExitStack() as stack:
        with open_file(marker, 0xc0000000, 0, 4):
            first = start(stack, command("b", 16384), "first")
            second = start(stack, command("c", 32768), "second")
            time.sleep(0.8)
            assert first.poll() is None and second.poll() is None
            assert dest.read_bytes() == seed
        assert first.wait(timeout=15) == second.wait(timeout=15) == 0

    # A legacy reader that omits FILE_SHARE_DELETE can briefly delay replacement.
    # Wait until the writer owns its marker so the reader overlaps publication.
    with ExitStack() as stack:
        with open_file(dest, 0x80000000, 3, 3):  # GENERIC_READ, share read/write, OPEN_EXISTING
            third = start(stack, command("d", 65536), "reader_overlap")
            deadline = time.monotonic() + 5
            while not marker.exists() and third.poll() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            assert marker.exists() and third.poll() is None
            time.sleep(0.15)
            assert third.poll() is None
        assert third.wait(timeout=15) == 0

    result = tomllib.loads(dest.read_text(encoding="utf-8"))
    columns, *values = result["ntt"]["matrix"]
    rows = [dict(zip(columns, cells)) for cells in values]
    assert len(rows) == 4
    assert {(result["condition"][str(row["condition"])]["uuid_hex"], row["length"], row["repeats"])
            for row in rows} == {(name * 32, length, 2) for name, length in
                                 zip("abcd", ("8K", "16K", "32K", "64K"))}
    assert result["cpu_stage2"]["format"] == 1
    assert "# preserved section" in dest.read_text(encoding="utf-8")
    print("PASS: two waiting writers preserve all rows and a legacy reader may release during publication")


if __name__ == "__main__":
    main()
