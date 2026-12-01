"""Run the PRPLL CUDA probe or export an isolated diagnostic plan."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KERNEL_CACHE = REPO_ROOT / "cache" / "kernel"
USE_ORDER = {key: index for index, key in enumerate(re.findall(
    r"^ECM_PRPLL_USE\(([A-Z0-9_]+)\)$",
    (REPO_ROOT / "include/ecm/stage1/prpll_use_order.def").read_text(encoding="ascii"), re.MULTILINE,
))}
REPLAY_SETTINGS = {"INPLACE": "1", "GRAPHS": "0", "MULTI_Q": "0", "L2_STRIPING": "0", "PDL": "0", "STATS": "0"}


def parse_uses(text):
    settings = {}
    for item in text.split(","):
        if not item.strip():
            continue
        key, sep, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Z0-9_]+", key) or not re.fullmatch(r"[!-~]+", value):
            raise ValueError(f"expected a PRPLL KEY=VALUE setting, got {item!r}")
        if key in settings and settings[key] != value:
            raise ValueError(f"conflicting PRPLL -use key: {key}")
        settings[key] = value
    return settings


def use_order(key):
    return USE_ORDER.get(key, len(USE_ORDER)), key


def use_text(settings, separator=", "):
    return separator.join(f"{key}={settings[key]}" for key in sorted(settings, key=use_order))


def probe_command(exe, input_file, output_file, exponent, steps, scale, batch, device, fft, uses, carry=None,
                  kernel_cache=None):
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
    if kernel_cache:
        env["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(kernel_cache)
        command.append("-cache")
    return command, env


def invoke(args, uses, plan_dir=None):
    command, env = probe_command(args.exe, None if plan_dir else args.input, None if plan_dir else args.output,
                                 args.exp, args.steps, args.scale, args.batch, args.device, args.fft, uses, args.carry,
                                 args.kernel_cache_dir)
    if plan_dir:
        env["ECM_PRPLL_NATIVE_PLAN"] = str(plan_dir)
    result = subprocess.run(command, cwd=args.run_dir, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, errors="replace", timeout=args.timeout)
    print(result.stdout, end="")
    print(result.stderr, end="")
    return result


def export_plan(args, output, uses):
    result = invoke(args, use_text(parse_uses(uses), separator=","), output)
    match = re.search(r"ECM_PRPLL_NATIVE_PLAN p=(\d+) fft=(\S+) length=\d+", result.stdout)
    if result.returncode or not match or int(match[1]) != args.exp or not (output / "plan.txt").is_file():
        raise RuntimeError(f"PRPLL failed to export {output.name}")
    if re.search(r"unrecognized -use key", result.stdout + result.stderr, re.IGNORECASE):
        raise RuntimeError("PRPLL reported an unrecognized -use key")
    (output / "fft.txt").write_text(match[2] + "\n", encoding="ascii")
    (output / "uses.txt").write_text(uses + "\n", encoding="ascii")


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
    parser.add_argument("--export-plan", type=Path, help="export one diagnostic plan with a -NativePlan build")
    parser.add_argument("--kernel-cache-dir", type=Path, default=DEFAULT_KERNEL_CACHE,
                        help="shared PRPLL binary cache (default: repository cache/kernel)")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    try:
        settings = parse_uses(args.uses)
    except ValueError as error:
        parser.error(str(error))
    if not args.export_plan:
        if not args.input or not args.output:
            parser.error("a square probe requires --input and --output")
        if args.input.resolve() == args.output.resolve():
            parser.error("input and output residue paths must differ")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.kernel_cache_dir = args.kernel_cache_dir.resolve()
    args.kernel_cache_dir.mkdir(parents=True, exist_ok=True)
    if args.tune:
        tune = args.run_dir / "tune.txt"
        if not tune.exists():
            shutil.copyfile(args.tune, tune)
        elif tune.read_bytes() != args.tune.read_bytes():
            parser.error(f"existing tune settings differ in {args.run_dir}")

    if not args.export_plan:
        result = invoke(args, use_text(settings, separator=","))
        if result.returncode:
            raise SystemExit(result.returncode)
        if "ECM_PRPLL_PROBE p=" not in result.stdout:
            raise SystemExit("PRPLL binary did not emit ECM_PRPLL_PROBE")
        return

    try:
        settings.update(REPLAY_SETTINGS)
        plan = args.export_plan.resolve()
        if plan.exists() and any(plan.iterdir()):
            parser.error("--export-plan requires an empty output directory")
        export_plan(args, plan, use_text(settings))
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
