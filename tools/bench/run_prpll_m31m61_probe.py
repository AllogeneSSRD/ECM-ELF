"""Run the isolated PRPLL CUDA square probe on a canonical binary residue."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess


def probe_command(exe, input_file, output_file, exponent, steps, scale, batch, device, fft, uses, carry=None):
    env = {
        **os.environ,
        "ECM_PRPLL_PROBE_INPUT": str(input_file.resolve(strict=True)),
        "ECM_PRPLL_PROBE_OUTPUT": str(output_file.resolve()),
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
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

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

    command, env = probe_command(args.exe, args.input, args.output, args.exp, args.steps,
                                 args.scale, args.batch, args.device, args.fft, args.uses, args.carry)
    result = subprocess.run(command, cwd=args.run_dir, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, errors="replace", timeout=args.timeout)
    print(result.stdout, end="")
    print(result.stderr, end="")
    if result.returncode:
        raise SystemExit(result.returncode)
    if "ECM_PRPLL_PROBE p=" not in result.stdout:
        raise SystemExit("PRPLL binary did not run the square probe")


if __name__ == "__main__":
    main()
