"""Compare CPU Edwards Stage1 layouts on Windows x64, one worker process per run.

Example: python bench_gwnum_scaling.py --exe build_local/cpu/bin/ecm.exe
    --out data/experiments/edwards-scaling --layout 1 0,1 1,3 --curves 8
Use --topology to identify SMT siblings first. A layout is a list of logical CPUs.
Use --batch-size to run several consecutive tasks in the same queue process.
Pass --compare with a previous measurements.jsonl to verify identical endpoints.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess
import time


def topology():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    length = ct.c_uint32()
    kernel.GetLogicalProcessorInformationEx(0, None, ct.byref(length))
    data = ct.create_string_buffer(length.value)
    if not kernel.GetLogicalProcessorInformationEx(0, data, ct.byref(length)):
        raise ct.WinError(ct.get_last_error())
    cores = []
    offset = 0
    while offset < length.value:
        relation, size, flags, efficiency = struct.unpack_from("<IIBB", data, offset)
        groups, mask, group = struct.unpack_from("<H Q H", data, offset + 30)
        if relation or groups != 1 or group or size < 48:
            raise RuntimeError("requires one Windows processor group, x64")
        cores.append(dict(cpus=[i for i in range(64) if mask >> i & 1],
                          efficiency=efficiency, smt=bool(flags & 1)))
        offset += size
    return cores


class Memory(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                ("peak_ws", ct.c_size_t), ("ws", ct.c_size_t),
                ("quota", ct.c_size_t * 4), ("pagefile", ct.c_size_t),
                ("peak_commit", ct.c_size_t), ("private", ct.c_size_t)]


def monitor(command, folder):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    counters = Memory()
    counters.size = ct.sizeof(counters)
    start = time.monotonic()
    peak_ws = peak_commit = 0
    with (folder / "run.log").open("wb") as log, subprocess.Popen(
            command, cwd=folder, stdout=log, stderr=subprocess.STDOUT) as proc:
        handle = ct.c_void_p(int(proc._handle))
        while proc.poll() is None:
            if kernel.K32GetProcessMemoryInfo(handle, ct.byref(counters), counters.size):
                peak_ws = max(peak_ws, counters.peak_ws)
                peak_commit = max(peak_commit, counters.peak_commit)
            time.sleep(0.025)
        if proc.returncode or not peak_ws:
            raise RuntimeError(f"failed to run worker or measure memory, see {folder}")
        times = [ct.c_uint64() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ct.byref(t) for t in times)):
            raise ct.WinError(ct.get_last_error())
    return dict(wall=time.monotonic()-start, peak_ws=peak_ws, peak_commit=peak_commit,
                cpu_seconds=(times[2].value + times[3].value) / 1e7)


def run(args, folder, layout):
    folder.mkdir(parents=True)
    cpus = ",".join(map(str, layout))
    config = folder / "ecm.toml"
    config.write_text(f"""config_version = 4
[shared]
worktodo_file = "worktodo.txt"
finished_file = "finished.txt"
log_file = ""
tune_file = ""
[stage1]
target = "cpu"
param = "e"
cpu_implementation = "gwnum"
stage1_cpu_threads = {len(layout)}
stage1_save_dir = "{folder.as_posix()}"
handoff_mode = "off"
exponent_cache_dir = "off"
edwards_naf_window_bits = {args.window}
""", encoding="utf-8")
    tasks = [f"ECM2=1,2,{args.bits},-1,{args.b1},{args.b1},{args.batch_size},{sigma}\n"
             for sigma in range(args.sigma, args.sigma + args.curves, args.batch_size)]
    (folder / "worktodo.txt").write_text("".join(tasks), encoding="ascii")
    result = monitor([args.exe, "stage1", "--config", config, "--affinity", cpus], folder)
    log = (folder / "run.log").read_text(encoding="utf-8", errors="replace")
    plans = re.findall(r"CPU Edwards memory: estimate=(\d+) bytes .*workers=\d+->(\d+) window=\d+->(\d+)", log)
    if (len(plans) != len(tasks) or len(set(plans)) != 1 or int(plans[0][1]) != len(layout)
            or f"worker t -> cpu[{cpus}]" not in log):
        raise RuntimeError(f"unexpected worker plan or affinity, see {folder}")
    estimated, _, window = map(int, plans[0])
    if args.window and window != args.window:
        raise RuntimeError(f"window reduced by the memory budget, see {folder}")
    return dict(**result, layout=layout, estimated=estimated, window=window, folder=folder.name,
                **read_results(args, folder))


def read_results(args, folder):
    saved = {}
    lines = (line for path in folder.glob("*.save") for line in path.read_text().splitlines())
    for line in lines:
        fields = dict(item.strip().split("=", 1) for item in line.split(";") if "=" in item)
        sigma = int(fields["SIGMA"])
        if sigma in saved:
            raise ValueError(f"duplicate sigma {sigma}")
        saved[sigma] = [fields[k] for k in ("N", "STATUS", "X", "CHECKSUM")]
    if set(saved) != set(range(args.sigma, args.sigma + args.curves)):
        raise ValueError(f"wrong curve set in {folder}")
    digest = hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest()
    records = (folder / "stage1_results.jsonl").read_text(encoding="utf-8").splitlines()
    if len(records) != args.curves:
        raise ValueError(f"unexpected result count in {folder}")
    factors = []
    durations = []
    for i, line in enumerate(records):
        row = json.loads(line)
        engine = row["stage1-engine"]
        sigma = row["Edwards"]["sigma"]
        if sigma != args.sigma + i or engine["curve"] != i % args.batch_size:
            raise ValueError(f"unexpected batch result sequence in {folder}")
        if bool(row.get("factors")) != (saved[sigma][1] == "FACTOR"):
            raise ValueError(f"inconsistent factor status for sigma {sigma}")
        for value in row.get("factors", []):
            divisor = int(value)
            n = int(saved[sigma][0], 0)
            if not 1 < divisor < n or n % divisor:
                raise ValueError(f"invalid factor for sigma {sigma}")
            factors.append((str(divisor), str(sigma)))
        # Every curve in a task repeats the same batch duration.
        if engine["curve"] == 0:
            durations.append(engine["batch-seconds"])
    batch = sum(durations)
    factor_digest = hashlib.sha256(json.dumps(sorted(factors)).encode()).hexdigest()
    return dict(factors=len(factors), factor_digest=factor_digest, seconds=batch,
                curves_per_second=args.curves/batch, digest=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", action="store_true")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--layout", nargs="+")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--bits", type=int, default=32749)
    parser.add_argument("--b1", type=int, default=10000)
    parser.add_argument("--curves", type=int, default=24)
    parser.add_argument("--batch-size", type=int, help="curves per worktodo line (default: single task)")
    parser.add_argument("--sigma", type=int, default=20260922)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--window", type=int, default=0, choices=[0, *range(3, 13)])
    args = parser.parse_args()
    cores = topology()
    if args.topology:
        print(json.dumps(cores, indent=2))
        return
    if not (args.exe and args.out and args.layout and min(args.curves, args.repeat, args.bits, args.b1) > 0):
        parser.error("provide --exe, --out, --layout and positive sizes")
    if args.batch_size is None:
        args.batch_size = args.curves
    if args.batch_size <= 0 or args.curves % args.batch_size or args.sigma <= 0:
        parser.error("need positive sigma and a positive batch size dividing the curve count")
    args.exe = args.exe.resolve(strict=True)
    args.out = args.out.resolve()
    valid = {i for core in cores for i in core["cpus"]}
    layouts = [list(map(int, spec.split(","))) for spec in args.layout]
    for cpus in layouts:
        if len(cpus) > args.batch_size or len(set(cpus)) != len(cpus) or not set(cpus) <= valid:
            parser.error(f"invalid layout {cpus}")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (args.exe, args.exe.with_name("gwnum.dll"))}
    expected = None
    if args.compare:
        with args.compare.open(encoding="utf-8") as source:
            first = json.loads(next(source))
            expected = first["digest"], first["factor_digest"]
    args.out.mkdir(parents=True)
    (args.out / "settings.json").write_text(
        json.dumps(dict(args=vars(args), cores=cores, sha256=hashes), default=str, indent=2))
    rng = random.Random(47)
    with (args.out / "measurements.jsonl").open("x") as data:
        for i in range(args.repeat):
            for layout in rng.sample(layouts, len(layouts)):
                folder = args.out / f"r{i}-{'-'.join(map(str, layout))}"
                sample = run(args, folder, layout)
                print(json.dumps(sample), file=data, flush=True)
                print(folder.name, sample["seconds"], sample["peak_ws"], flush=True)
                identity = sample["digest"], sample["factor_digest"]
                if expected and expected != identity:
                    raise ValueError(f"endpoint mismatch in {folder}")
                expected = identity


if __name__ == "__main__":
    main()
