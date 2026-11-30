"""Run the isolated PRPLL CUDA square probe on a canonical binary residue."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess


def probe_command(exe, input_file, output_file, exponent, steps, scale, batch, device, fft, uses, carry=None):
    env = {
        **os.environ,
        "ECM_PRPLL_PROBE_INPUT": str(input_file.resolve(strict=True)) if input_file else "plan-export",
        "ECM_PRPLL_PROBE_OUTPUT": str(output_file.resolve()) if output_file else "plan-export",
        "ECM_PRPLL_PROBE_EXPONENT": str(exponent),
        "ECM_PRPLL_PROBE_STEPS": str(steps),
        "ECM_PRPLL_PROBE_SCALE": str(scale),
        "ECM_PRPLL_PROBE_BATCH": str(batch),
    }
    command = [str(exe.resolve(strict=True)), "-d", str(device), "-workers", "1", "-fft", fft]
    if uses:
        command += ["-use", uses]
    if carry:
        command += ["-carry", carry]
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tune", type=Path, help="copy a tune.txt to a new run directory")
    parser.add_argument("--exp", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--scale", type=int, choices=(1, 3), default=3)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32, 64, 128, 256), default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fft", default="1:256:4:256:202")
    parser.add_argument("--uses", default="INPLACE=1,L2PERSIST=1")
    parser.add_argument("--carry", choices=("short", "long"))
    parser.add_argument("--export-plan", type=Path, help="export a plan with a -NativePlan build")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if not args.export_plan:
        if not args.input or not args.output:
            parser.error("a square probe requires --input and --output")
        if args.input.resolve() == args.output.resolve():
            parser.error("input and output residue paths must differ")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.tune:
        tune = args.run_dir / "tune.txt"
        if not tune.exists():
            shutil.copyfile(args.tune, tune)
        elif tune.read_bytes() != args.tune.read_bytes():
            parser.error(f"existing tune settings differ in {args.run_dir}")

    uses = args.uses
    expected = "ECM_PRPLL_PROBE p="
    if args.export_plan:
        plan_dir = args.export_plan.resolve()
        if plan_dir.exists() and any(plan_dir.iterdir()):
            parser.error("--export-plan requires an empty output directory")
        required = {"INPLACE": "1", "GRAPHS": "0", "MULTI_Q": "0", "L2_STRIPING": "0", "PDL": "0", "STATS": "0"}
        settings = dict(pair.split("=", 1) for pair in uses.split(",") if pair)
        settings.update(required)
        uses = ",".join(f"{key}={value}" for key, value in settings.items())
        expected = "ECM_PRPLL_NATIVE_PLAN p="
    command, env = probe_command(args.exe, None if args.export_plan else args.input,
                                 None if args.export_plan else args.output, args.exp, args.steps,
                                 args.scale, args.batch, args.device, args.fft, uses, args.carry)
    if args.export_plan:
        env["ECM_PRPLL_NATIVE_PLAN"] = str(plan_dir)
    result = subprocess.run(command, cwd=args.run_dir, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, errors="replace", timeout=args.timeout)
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode:
        raise SystemExit(result.returncode)
    if expected not in result.stdout:
        raise SystemExit(f"PRPLL binary did not emit {expected}")
    if args.export_plan:
        match = re.search(r"ECM_PRPLL_NATIVE_PLAN p=\d+ fft=(\S+) length=\d+", result.stdout)
        if not match:
            raise SystemExit("PRPLL plan export did not report its FFT shape")
        (plan_dir / "fft.txt").write_text(match[1] + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
