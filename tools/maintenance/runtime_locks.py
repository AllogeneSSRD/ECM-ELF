"""Inventory ECM-ELF lock carriers. Default is metadata-only preview.

Use --apply only on an offline Windows installation. A candidate is a
known empty file, not a claim that no process currently owns the resource.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import stat
import sys


PATTERNS = {
    "stage2-worker": r"worktodo\.txt\.worker[0-9]+\.stage2\.lock",
    "pm1": r"pm1/M([0-9]+)-B1-[0-9]+/p1-\1\.owner\.lock",
    "prpcf-chain": r"prpcf/M[0-9]+-3/chain\.owner\.lock",
    "prpcf-result": r"prpcf/M([0-9]+)-3/M\1\.result\.lock",
    "primenet": r"ecm\.toml\.primenet/runner\.owner\.lock",
}


def ordinary(info):
    return not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def directories(root):
    # Never recurse through backups, arbitrary subtrees or redirected task roots.
    yield root
    for base in ("pm1", "prpcf", "ecm.toml.primenet"):
        parent = root / base
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode) or not ordinary(info):
            continue
        yield parent
        if base == "ecm.toml.primenet":
            continue
        for task in parent.iterdir():
            if not re.fullmatch(r"M[0-9]+-B1-[0-9]+" if base == "pm1" else r"M[0-9]+-3", task.name):
                continue
            info = task.lstat()
            if stat.S_ISDIR(info.st_mode) and ordinary(info):
                yield task


def retire(path, expected):
    # Open existing only. One unshared handle covers validation through
    # disposition so a new owner can never be deleted by a later path lookup.
    import ctypes as c
    import msvcrt
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    kernel.CreateFileW.restype = w.HANDLE
    kernel.SetFileInformationByHandle.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
    kernel.GetFinalPathNameByHandleW.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD]
    kernel.GetFinalPathNameByHandleW.restype = w.DWORD
    kernel.CloseHandle.argtypes = [w.HANDLE]

    # DELETE | GENERIC_READ, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT.
    handle = kernel.CreateFileW(str(path), 0x80010000, 0, None, 3, 0x00200000, None)
    if handle == w.HANDLE(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(handle)
        raise
    try:
        info = os.fstat(fd)
        name = c.create_unicode_buffer(32768)
        size = kernel.GetFinalPathNameByHandleW(handle, name, len(name), 0)
        if not 0 < size < len(name):
            raise c.WinError(c.get_last_error())
        if (name.value != "\\\\?\\" + str(path) or not os.path.samestat(info, expected) or
                not stat.S_ISREG(info.st_mode) or not ordinary(info) or info.st_nlink != 1 or info.st_size):
            return "changed"
        disposition = c.c_ubyte(1)
        if not kernel.SetFileInformationByHandle(handle, 4, c.byref(disposition), c.sizeof(disposition)):
            raise c.WinError(c.get_last_error())
    finally:
        os.close(fd)
    return "removed"


def scan(root, apply=False, verbose=False):
    if apply and os.name != "nt":
        raise ValueError("POSIX lock carriers must retain their inode")
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or not ordinary(info):
        raise ValueError("expected a real installation directory")
    root = root.resolve(strict=True)
    counts = Counter()
    for folder in directories(root):
        for path in folder.glob("*.lock"):
            rel = path.relative_to(root).as_posix()
            kind = next((key for key, pattern in PATTERNS.items() if re.fullmatch(pattern, rel)), None)
            action = "protected"
            if kind:
                try:
                    info = path.lstat()
                    if stat.S_ISREG(info.st_mode) and ordinary(info) and info.st_nlink == 1 and not info.st_size:
                        action = retire(path, info) if apply else "candidate"
                except OSError as exc:
                    action = "busy-or-inaccessible"
                    print(f"{rel}  {exc}", file=sys.stderr)
            counts[action] += 1
            if verbose:
                print(f"{action:22} {rel}")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--apply", action="store_true", help="Retire eligible markers on an offline Windows installation")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    try:
        result = scan(args.root, args.apply, args.verbose)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
    if result.get("busy-or-inaccessible") or result.get("changed"):
        sys.exit(1)
