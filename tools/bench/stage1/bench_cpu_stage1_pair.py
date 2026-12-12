"""Compare two CPU Stage1 builds using alternating tune runs and paired medians."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tomllib


# A change in any of these means the timings are no longer directly comparable.
KEY = ("cpu", "logical_cpus", "threads", "curve", "reference_bits", "b1", "length", "naf_window",
       "total_iters", "warmup", "mode", "iterations", "nonzero", "segments", "time_ms", "phase",
       "repeats", "fft_impl", "fft_type", "fft_arch", "pass1", "pass2", "clm")


def identity(exe):
    hashes = {}
    for path in (exe, exe.with_name("gwnum.dll")):
        with path.open("rb") as stream:
            hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def measure(exe, folder, spec, affinity):
    folder.mkdir()
    config = folder / "ecm.toml"
    config.write_text('config_version=4\n[shared]\ntune_file="matrix.toml"\nlog_file=""\n'
                      f'cpu_affinity={json.dumps(affinity)}\n', encoding="utf-8")
    with (folder / "run.log").open("wb") as log:
        subprocess.run([exe, "stage1", "--config", config, "-tune", "cpu_stage1," + spec],
                       cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (folder / "matrix.toml").open("rb") as stream:
        header, *data = tomllib.load(stream)["cpu_stage1"]["matrix"]
    rows = {}
    for cells in data:
        row = dict(zip(header, cells, strict=True))
        row.setdefault("segments", 1)  # V2 always used a contiguous sample.
        key = tuple(row[k] for k in KEY)
        if key in rows:
            raise ValueError(f"Duplicate observation in {folder}")
        rows[key] = row["iter_per_s"] / row["total_iters"]
    if not rows:
        raise ValueError(f"No CPU samples in {folder}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--spec", required=True, help="cpu_stage1 arguments without the cpu_stage1, prefix")
    parser.add_argument("--affinity", default="auto")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for logs, matrices and summary")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    builds = {"base": args.base.resolve(strict=True), "candidate": args.candidate.resolve(strict=True)}
    root = args.output.resolve()
    root.mkdir(parents=True)
    metadata = {"builds": {k: identity(v) for k, v in builds.items()}, "spec": args.spec,
                "affinity": args.affinity, "pairs": args.pairs}
    (root / "inputs.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    observations = {}
    for i in range(args.pairs):
        pair = {name: measure(builds[name], root / f"{i:03}-{name}", args.spec, args.affinity)
                for name in list(builds)[::(-1)**i]}
        if pair["base"].keys() != pair["candidate"].keys() or (
                i and pair["base"].keys() != observations.keys()):
            raise ValueError(f"Unmatched plans in pair {i}. Check CPU pools, memory skips and finalists in {root}")
        for key, base in pair["base"].items():
            observations.setdefault(key, []).append(100 * (pair["candidate"][key] / base - 1))
    if metadata["builds"] != {k: identity(v) for k, v in builds.items()}:
        raise ValueError("Binary changed during benchmark")
    summary = []
    for key, gains in observations.items():
        row = dict(zip(KEY, key, strict=True))
        median = statistics.median(gains)
        mad = statistics.median(abs(value - median) for value in gains)
        summary.append(dict(row, paired_pct=gains, median_pct=median, mad_points=mad))
        print(f"{row['curve']} M{row['reference_bits']} threads={row['threads']} w={row['naf_window']} "
              f"fft={row['fft_impl']} {row['phase']} gain={median:+.2f}% MAD={mad:.2f} pp")
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
