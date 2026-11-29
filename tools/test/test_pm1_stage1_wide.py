"""Exercise the wide P-1 CUDA carry scan and Prime95 handoff."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from test_pm1_stage1_extend import prime_file
from test_pm1_stage1_queue import saved_residue


def check(exe, root, device, p, length, expected_length):
    directory = root / str(p)
    directory.mkdir()
    receiver = directory / "prime95"
    receiver.mkdir()
    name = f"m{p:07d}"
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
        (5767169, 0, 393216),
        (8388593, 524288, 524288),
        (8388617, 524288, 524288),
        (16515067, 0, 786432),
        (20971507, 0, 1048576),
    ):
        check(args.exe.resolve(strict=True), root, args.device, p, length, expected)
