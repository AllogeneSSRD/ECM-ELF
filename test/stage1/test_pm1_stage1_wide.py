"""Exercise wide P-1 iteration, the carry scan, and Prime95 handoff."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))

import argparse
import json
import math
import re
import struct
import subprocess
import tempfile
import tomllib
import zlib

from stage2_tune_tables import ntt_matrix_lengths
from test_pm1_stage1_extend import prime_file
from test_pm1_stage1_queue import prime95_name, saved_residue


def check(exe, root, device, p, length, expected_length):
    directory = root / str(p)
    directory.mkdir()
    receiver = directory / "prime95"
    receiver.mkdir()
    name = prime95_name(p)
    # B1=2 -> 3 consumes K=3. Use a nearly full, canonical residue
    # to exercise the carry ring across groups assigned to different scan passes.
    modulus = (1 << p) - 1
    (receiver / name).write_bytes(prime_file(p, 2, modulus - 2))
    line = f"Pminus1=1,2,{p},-1,3,30"
    (directory / "worktodo.txt").write_text(line + "\n")
    cfg = directory / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\nlog_file=""\ntune_file=""\n'
                   'worktodo_file="worktodo.txt"\nfinished_file="finished.txt"\n[stage1]\n'
                   f'stage1_gpu_device={device}\nntt_length={length}\n'
                   f'prime95_save_dir={json.dumps(receiver.as_posix())}\n'
                   f'prime95_worktodo_file={json.dumps((receiver / "worktodo.txt").as_posix())}\n'
                   '[stage2]\nstage2_after_factored=1\n')
    result = subprocess.run([exe, "--config", cfg], cwd=directory, stdout=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=180)
    (directory / "worker.log").write_bytes(result.stdout)
    log = result.stdout.decode(errors="replace")
    assert result.returncode == 0 and "B1=2 -> 3 K_bits=2" in log, log
    assert f"pm1_stage1_ntt: length={expected_length} " in log, log
    archive = directory / "pm1" / f"M{p}-B1-3"
    assert saved_residue(archive, p, 3) == modulus - 8
    assert (receiver / name).read_bytes() == (archive / name).read_bytes()
    assert (receiver / "worktodo.add").read_text().strip() == line
    assert (directory / "finished.txt").read_text().startswith(line + " # P-1 Stage1 ")
    assert not (directory / "worktodo.txt").read_text().strip()
    print(f"M{p}, NTT {expected_length}: verified residue and Prime95 handoff", flush=True)


def check_resume(exe, root, device, p, length, tile, graph=None):
    directory = root / (f"resume-{p}" if graph is None else f"resume-{p}-graph{graph}")
    archive = directory / "pm1" / f"M{p}-B1-512"
    saves = archive / f"p1-{p}"
    saves.mkdir(parents=True)
    exponent = 2 * p * math.lcm(*range(1, 513))
    bits = exponent.bit_length()
    remaining = 16
    k = bits - remaining
    modulus = (1 << p) - 1
    words = (modulus - 2).to_bytes(4 * ((p + 31) // 32), "little")
    header = f"OWL P1 2 N=1*2^{p}-1 B1=512 B2=0 k={k} bits={bits} err=0 time=0\n"
    (saves / f"{p}-{k:09d}.p1").write_bytes(
        header.encode("ascii") + struct.pack("<I", zlib.crc32(words)) + words)
    (directory / "worktodo.txt").write_text(f"Pminus1=1,2,{p},-1,512,0\n")
    cfg = directory / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\nlog_file=""\ntune_file=""\n[stage1]\n'
                   f'stage1_gpu_device={device}\nhandoff_mode_pm1="off"\nntt_length={length}\n'
                   + (f'ntt_window_bits={graph}\n' if graph is not None else ""))
    result = subprocess.run([exe, "--config", cfg], cwd=directory, stdout=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=180)
    (directory / "worker.log").write_bytes(result.stdout)
    log = result.stdout.decode(errors="replace")
    assert result.returncode == 0 and f"k={k}/{bits}" in log, log
    shape = re.search(rf"pm1_stage1_ntt: length={length} bpw=\d+ shape=1:([^: ]+):[0-3]\b", log)
    assert shape and shape[1].rstrip(")").split("x")[-1] == str(1 << tile), log
    if length == 1048576:
        assert "pipeline=pack+outer,square+tiles,deweight+carry,mul3+carry" in log and "dataflow=" not in log, log
        assert ("carry+pack" in log) == (graph != 0), log
    # The checkpoint is -2. Advance its suffix by independent integer arithmetic.
    suffix = exponent & ((1 << remaining) - 1)
    assert saved_residue(archive, p, 512) == (pow(3, suffix) << (1 << remaining)) % modulus
    print(f"M{p}, NTT {length}, tile {tile}: verified resumed suffix", flush=True)


def check_wide_tune(exe, root, device):
    directory = root / "tune-radix5"
    directory.mkdir()
    cfg = directory / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\nlog_file=""\ntune_file="tune.toml"\n[stage1]\n'
                   f'stage1_gpu_device={device}\nntt_window_bits=4\n')
    command = [exe, "--config", cfg, "-tune", "pm1,length=655360,batch=1,time=0.1,repeat=1:1", "128"]
    for tag in ("cold", "hot"):
        result = subprocess.run(command,cwd=directory,capture_output=True,text=True,errors="replace",timeout=180)
        (directory / f"{tag}.log").write_text(result.stdout + result.stderr,encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
    assert "phase=recheck" in result.stdout, result.stdout
    columns, row = ntt_matrix_lengths(tomllib.loads((directory / "tune.toml").read_text())["pm1"]["stage1"]["matrix"])
    winner = dict(zip(columns,row))
    assert (winner["length"],winner["max_exp"],winner["batch"]) == (655360,13762560,1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="wide-", dir=args.output)).resolve()
    print(f"P-1 wide evidence: {root}", flush=True)
    for p, length, expected in (
        (5767169, 393216, 393216),
        (8388593, 524288, 524288),
        (8388617, 524288, 524288),
        (16515067, 0, 786432),
        (20971507, 0, 1048576),
    ):
        check(args.exe.resolve(strict=True), root, args.device, p, length, expected)
    for p, length, tile in ((5767169, 393216, 10), (6000011, 327680, 12), (11534351, 655360, 12),
                            (15000017, 786432, 10), (20000003, 1048576, 12)):
        check_resume(args.exe.resolve(strict=True), root, args.device, p, length, tile)
    check_resume(args.exe.resolve(strict=True), root, args.device, 20000003, 1048576, 12, graph=0)
    check_wide_tune(args.exe.resolve(strict=True),root,args.device)
