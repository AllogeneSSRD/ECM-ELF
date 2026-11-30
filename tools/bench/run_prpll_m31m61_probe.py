"""Run the PRPLL CUDA probe or export plans for ECM-ELF P-1 tuning."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KERNEL_CACHE = REPO_ROOT / "cache" / "kernel"
USE_ORDER = {key: index for index, key in enumerate(re.findall(
    r"^ECM_PRPLL_USE\(([A-Z0-9_]+)\)$",
    (REPO_ROOT / "include/ecm/stage1/prpll_use_order.def").read_text(encoding="ascii"), re.MULTILINE,
))}
REPLAY_SETTINGS = {"INPLACE": "1", "GRAPHS": "0", "MULTI_Q": "0", "L2_STRIPING": "0", "PDL": "0", "STATS": "0"}
RUNTIME_SETTINGS = {"GRAPH_BATCH", "L1CUDA", "L2PERSIST", "L2PERSISTPCT"}
COMMON_AXES = {
    "NTT_WEIGHT_TABLE": (0, 1, 2, 3), "TILE32": (8, 16), "TILE64": (8, 16),
    "TAIL_KERNELS": (0, 1, 2, 3), "WMUL": (1, 2), "TAIL_TRIGS31": (0, 1),
    "TAIL_TRIGS61": (0, 1), "TABMUL_CHAIN31": (0, 1), "TABMUL_CHAIN61": (0, 1),
    "CMUL61WHERE": (0, 1, 10, 100, 111), "MODM31": (0, 1, 2, 3),
}


def default_axes(fft_type, settings):
    loads, stores = (int(settings.get(key, "0")) for key in ("LOADS", "STORES"))
    axes = {
        "LOADS": tuple(loads // 10 * 10 + value for value in (0, 2, 3, 4)) + (loads // 100 * 100 + 40 + loads % 10,),
        "STORES": tuple(stores // 10 * 10 + value for value in (0, 2, 3)) + (stores // 100 * 100 + 20 + stores % 10,),
        **COMMON_AXES,
    }
    fields = (31, 61)
    if fft_type == 4:
        axes.update(TAIL_TRIGS32=(0, 1, 2), TABMUL_CHAIN32=(0, 1))
        fields += (32,)
    axes["REGCF3161" if fft_type == 1 else "REGCF323161"] = (-1, 8, 64)
    for field in fields:
        axes[f"REGMI{field}"] = (-1, 48, 64)
        axes[f"REGMO{field}"] = (-1, 48, 64)
        axes[f"REGTS{field}"] = (-1, 56, 72)
    return dict(sorted(axes.items(), key=lambda item: use_order(item[0])))


def tune_axis(text):
    key, sep, values = text.partition("=")
    if not sep or not re.fullmatch(r"[A-Z0-9_]+", key) or not re.fullmatch(r"-?\d+(?::-?\d+)*", values):
        raise argparse.ArgumentTypeError("expected KEY=VALUE[:VALUE...] with integer values")
    if key in REPLAY_SETTINGS or key in RUNTIME_SETTINGS:
        raise argparse.ArgumentTypeError(f"{key} is controlled by the exporter or ECM-ELF replay")
    axis = tuple(dict.fromkeys(map(int, values.split(":"))))
    if key == "TAIL_KERNELS" and any(value not in range(4) for value in axis):
        raise argparse.ArgumentTypeError("replay supports TAIL_KERNELS=0,1,2,3")
    return key, axis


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


def export_plan(args, output, uses, marker=""):
    result = invoke(args, use_text(parse_uses(uses), separator=","), output)
    match = re.search(r"ECM_PRPLL_NATIVE_PLAN p=(\d+) fft=(\S+) length=\d+", result.stdout)
    if result.returncode or not match or int(match[1]) != args.exp or not (output / "plan.txt").is_file():
        raise RuntimeError(f"PRPLL failed to export {output.name}")
    if re.search(r"unrecognized -use key", result.stdout + result.stderr, re.IGNORECASE):
        raise RuntimeError("PRPLL reported an unrecognized -use key")
    (output / "fft.txt").write_text(match[2] + "\n", encoding="ascii")
    (output / "uses.txt").write_text(uses + "\n", encoding="ascii")
    if marker:
        (output / "tune-use.txt").write_text(marker + "\n", encoding="ascii")


def export_tune_plans(args, settings):
    fft_type = int(args.fft.split(":", 1)[0])
    if fft_type not in (1, 4):
        raise ValueError("PRPLL compile tuning requires an explicit 1: or 4: FFT shape")
    axes = {}
    if args.tune_use:
        for key, values in args.tune_use:
            axes.setdefault(key, []).extend(values)
    else:
        axes = default_axes(fft_type, settings)
    root = args.export_tune_plans.resolve() / str(args.device) / str(70 + fft_type) / str(args.exp)
    root.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(args.exe.read_bytes())
    for name in ("config.txt", "tune.txt"):
        source = args.run_dir / name
        if source.is_file():
            identity.update(source.read_bytes())
    identity.update(f"\n{args.fft}\n{args.carry or ''}\n".encode())

    def export_variant(prefix, uses, marker=""):
        settings = parse_uses(uses)
        # Preserve the identity of existing plans across display-order changes.
        identity_uses = ",".join(f"{key}={value}" for key, value in sorted(settings.items()))
        signature = identity.copy()
        signature.update(f"{identity_uses}\n{marker}".encode())
        plan = root / f"{prefix}-{signature.hexdigest()[:16]}"
        if plan.exists():
            saved_uses, saved_marker = plan / "uses.txt", plan / "tune-use.txt"
            if ((plan / "plan.txt").is_file() and (plan / "fft.txt").is_file() and saved_uses.is_file()
                    and parse_uses(saved_uses.read_text(encoding="ascii")) == settings):
                if not marker or (saved_marker.is_file() and saved_marker.read_text(encoding="ascii").strip() == marker):
                    return plan
            raise RuntimeError(f"incomplete PRPLL plan already exists at {plan}")
        with tempfile.TemporaryDirectory(prefix=".export-", dir=root) as temporary:
            payload = Path(temporary) / "plan"
            export_plan(args, payload, uses, marker)
            payload.rename(plan)
        return plan

    base = export_variant("fft", use_text(settings))
    exported = failed = 0
    for key, values in axes.items():
        for value in dict.fromkeys(map(str, values)):
            if settings.get(key) == value:
                continue
            option = f"{key}={value}"
            try:
                export_variant(f"use-{key.lower()}", use_text({**settings, key: value}), f"{base.name} {option}")
                exported += 1
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"PRPLL tune option {option} skipped: {error}")
                failed += 1
    print(f"ECM_PRPLL_TUNE_PLANS base={base.name} keys={len(axes)} plans={exported} failed={failed}")
    if failed and not exported:
        raise RuntimeError("no PRPLL compile variants could be exported")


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
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-plan", type=Path, help="export one plan with a -NativePlan build")
    export.add_argument("--export-tune-plans", type=Path, metavar="PLAN_ROOT",
                        help="export a baseline and one-parameter variants into ECM_PRPLL_PLAN_DIR")
    parser.add_argument("--tune-use", action="append", type=tune_axis, metavar="KEY=VALUE[:VALUE...]",
                        help="replace the default search axes for --export-tune-plans, repeatable")
    parser.add_argument("--kernel-cache-dir", type=Path, default=DEFAULT_KERNEL_CACHE,
                        help="shared PRPLL binary cache (default: repository cache/kernel)")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    if args.tune_use and not args.export_tune_plans:
        parser.error("--tune-use requires --export-tune-plans")
    try:
        settings = parse_uses(args.uses)
    except ValueError as error:
        parser.error(str(error))
    exporting = args.export_plan or args.export_tune_plans
    if not exporting:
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

    if not exporting:
        result = invoke(args, use_text(settings, separator=","))
        if result.returncode:
            raise SystemExit(result.returncode)
        if "ECM_PRPLL_PROBE p=" not in result.stdout:
            raise SystemExit("PRPLL binary did not emit ECM_PRPLL_PROBE")
        return

    try:
        settings.update(REPLAY_SETTINGS)
        if args.export_tune_plans:
            export_tune_plans(args, settings)
        else:
            plan = args.export_plan.resolve()
            if plan.exists() and any(plan.iterdir()):
                parser.error("--export-plan requires an empty output directory")
            export_plan(args, plan, use_text(settings))
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
