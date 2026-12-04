"""Collect paired timings from the isolated weighted CRT CUDA probe."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import time


TELEMETRY = (
    "timestamp,index,name,driver_version,power.draw,power.limit,clocks.sm,"
    "utilization.gpu,memory.used,temperature.gpu"
)


def args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--case", action="append", required=True, metavar="BITS,LENGTH,BATCH,OP",
                        help="use L1/L2/... to assign a different length to each mode")
    parser.add_argument("--modes", default="gold,crt")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--replays", type=int, default=128)
    return parser.parse_args()


def key_values(text):
    return dict(item.split("=", 1) for item in text.strip().split())


def run(options, raw):
    modes = options.modes.split(",")
    summary = []
    for spec in options.case:
        bits, length, batch, op = spec.split(",")
        lengths = length.split("/")
        if len(lengths) == 1:
            lengths *= len(modes)
        lengths = dict(zip(modes, lengths, strict=True))
        results = {mode: [] for mode in modes}
        geometry = {}
        for epoch in range(options.rounds):
            order = modes if epoch % 2 == 0 else modes[::-1]
            cycle = {}
            for mode in order:
                command = [
                    str(options.exe.resolve()), str(options.device), bits, lengths[mode], batch, mode,
                    op, str(options.replays), str(28 + epoch),
                ]
                begin = datetime.now(timezone.utc).isoformat()
                started = time.perf_counter()
                process = subprocess.run(command, capture_output=True, text=True, check=False)
                end = datetime.now(timezone.utc).isoformat()
                row = {
                    "round": epoch, "begin_utc": begin, "end_utc": end,
                    "wall_seconds": time.perf_counter() - started,
                    "command": command, "returncode": process.returncode,
                    "stdout": process.stdout, "stderr": process.stderr,
                }
                if process.returncode == 0:
                    row["metrics"] = key_values(process.stdout)
                raw.write(json.dumps(row) + "\n")
                raw.flush()
                process.check_returncode()
                measured = row["metrics"]["length"], row["metrics"].get("bpw")
                if geometry.setdefault(mode, measured) != measured:
                    raise RuntimeError(f"shape changed between rounds for {mode}")
                cycle[mode] = float(row["metrics"]["us_per_batch"])
            for mode in modes:
                results[mode].append(cycle[mode])
        for mode, values in results.items():
            baseline = results[modes[0]]
            summary.append({
                "device": options.device, "bits": bits, "length": geometry[mode][0], "batch": batch,
                "bpw": geometry[mode][1],
                "operation": op, "mode": mode, "samples": len(values),
                "median_us": median(values), "min_us": min(values), "max_us": max(values),
                "speedup_vs_first": median(a / b for a, b in zip(baseline, values, strict=True)),
            })
        print(f"device {options.device} {spec} " +
              " ".join(f"{mode}={median(values):.3f}us" for mode, values in results.items()), flush=True)
    with (options.out / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


def main():
    options = args()
    if options.rounds < 1 or options.replays < 1:
        raise ValueError("round and replay counts must be positive")
    options.out.mkdir(parents=True)
    with options.exe.open("rb") as binary:
        identity = {"sha256": hashlib.file_digest(binary, "sha256").hexdigest()}
    identity["options"] = vars(options)
    (options.out / "run.json").write_text(json.dumps(identity, default=str, indent=2), encoding="utf-8")
    with (options.out / "telemetry.csv").open("w", encoding="utf-8") as telemetry:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=" + TELEMETRY, "--format=csv", "-lms", "150"],
            stdout=telemetry, stderr=subprocess.STDOUT,
        )
        try:
            with (options.out / "samples.jsonl").open("w", encoding="utf-8") as raw:
                run(options, raw)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    main()
