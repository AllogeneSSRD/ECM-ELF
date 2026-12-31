"""Run a single isolated native reference case, or read an existing case offline."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from .evidence import measurement, parse_task, pm1_checkpoint, pm1_save_name, read, stage_line
else:
    from evidence import measurement, parse_task, pm1_checkpoint, pm1_save_name, read, stage_line


MODES = ("stage1", "stage2", "point", "plan")
METHODS = ("pairing", "tree", "eds")


def settings(mode, cpus, memory, method, variant, *, pminus1=False, p1_method=None,
             options=()):
    lines = ["UsePrimenet=0", "StressTester=0", "NumWorkers=1", "ScreenLog=1",
             "HideIcon=1", "TrayIcon=0", "AllowLowB1=1", "V30OptionsConverted=1"]
    if pminus1:
        lines.extend(["KeepPminus1SaveFiles=1", "Pminus1BestB2=0"])
    else:
        lines.extend(["MontgSigma=0", "MontgStage1=0"])
    lines.append(f"CoresPerWorker={len(cpus)}")
    if mode == "stage1":
        lines.append("EnableSetPriority=0")
    else:
        lines.extend(["Stage2ExtraThreads=0", "TimeStamp=6", "Priority=9", "RunOnBattery=1",
                      f"Memory={memory}", "SequentialWork=1", "AffinityVerbosity=1"])
        lines.append("Pm1Stage2AutoAdjust=0" if pminus1 else "EcmStage2AutoAdjust=0")
        if pminus1 and p1_method:
            lines.append(f"ForceP1Stage2Type={1 if p1_method == 'polymult' else 0}")
        if mode == "point":
            lines.append("GmpEcmHook=1")
        if mode == "plan":
            lines.extend(["ECMBestB2=1", "Stage2CostDebug=1",
                          f"Stage2CostTimings={int(variant != 'formula')}"])
            if variant == "cap200":
                lines.append("MaxOptimalB2Multiplier=200")
        if sys.platform == "linux" and not pminus1:
            lines.append("EcmSaveDuringStage2=0")
            if mode != "plan":
                lines.extend(["Stage2CostTimings=1", "Stage2CostDebug=2", "PolyVerbose=0",
                              "ResultsFile=results.txt"])
        if method:
            lines.append(f"ForceECMStage2Type={METHODS.index(method)}")
    lines.extend(option for option in options if option not in lines)
    lines.extend(["[Worker #1]", "Affinity=" + ",".join(map(str, cpus))])
    return "\n".join(lines) + "\n"


def windows_affinity(process, cpus, *, set_mask=False):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = ctypes.c_void_p(int(process._handle))
    mask = ctypes.c_size_t(sum(1 << cpu for cpu in cpus))
    if set_mask and not kernel.SetProcessAffinityMask(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())
    actual, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(actual), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if actual.value != mask.value:
        raise RuntimeError("Prime95 process affinity changed")


def peak_memory(process):
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
                (name, ctypes.c_size_t) for name in ("peak_ws", "ws", "peak_paged", "paged",
                                                     "peak_nonpaged", "nonpaged", "page", "peak_page")]
        info = Counters()
        info.size = ctypes.sizeof(info)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        if not psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(process._handle)), ctypes.byref(info), info.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(peak_working_set_mib=info.peak_ws / 1048576,
                    peak_private_commit_mib=info.peak_page / 1048576)
    for line in read(Path(f"/proc/{process.pid}/status")).splitlines():
        if line.startswith("VmHWM:"):
            return {"peak_rss_mib": int(line.split()[1]) / 1024}
    return {}


def collect(command, folder, mode, task, cpus, timeout, save, *, resume=False):
    options = {}
    if os.name == "nt":
        options["startupinfo"] = subprocess.STARTUPINFO(
            dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=subprocess.SW_HIDE)
    start = time.monotonic()
    with (folder / "stdout.log").open("xb") as output:
        process = subprocess.Popen(command, cwd=folder, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, **options)
        try:
            if os.name == "nt":
                windows_affinity(process, cpus, set_mask=True)
            while True:
                code = process.poll()
                if code not in (None, 0):
                    raise RuntimeError(f"native process exited with code {code}")
                row = measurement(folder, mode, task, save, resume=resume)
                if row and task.pminus1 and mode == "stage1" and row["status"] == "NF":
                    # The results line may precede publication of the DONE save.
                    endpoint = folder / pm1_save_name(task.p)
                    try:
                        row["save"] = pm1_checkpoint(endpoint.read_bytes(), task, stage1=True)
                        row["save"]["name"] = endpoint.name
                    except (FileNotFoundError, PermissionError, ValueError):
                        if code is not None or "No work to do" in read(folder / "screen.log"):
                            raise
                        row = None
                elapsed = time.monotonic() - start
                if row is not None:
                    if os.name == "nt" and code is None:
                        windows_affinity(process, cpus)
                    if mode == "stage2":
                        row.update(peak_memory(process))
                    return row | {"wall": elapsed}
                if code is not None:
                    raise RuntimeError("native process exited without complete evidence")
                if elapsed >= timeout:
                    raise TimeoutError(f"no {mode} result within {timeout:g} seconds")
                time.sleep(min(.1, timeout - elapsed))
        finally:
            # Prime95 normally waits for another task. Only stop the process we started.
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inspect(args):
    if any(value is not None for value in (args.exe, args.output, args.line, args.cpus, args.variant,
                                            args.method, args.p1_method, args.resume_save,
                                            args.memory, args.timeout)) or args.prepare_only:
        raise ValueError("--inspect accepts only an evidence directory and optional --save")
    folder = args.inspect.resolve(strict=True)
    expected = None
    for name in ("requested.worktodo.txt", "input.worktodo.txt"):
        if (folder / name).is_file():
            expected = parse_task(read(folder / name).strip(), args.mode)
            break
    manifest = read(folder / "run.json")
    resume = bool(manifest and json.loads(manifest).get("resume_save_sha256"))
    result = measurement(folder, args.mode, expected, args.save, resume=resume)
    if result is None:
        raise ValueError(f"incomplete {args.mode} evidence in {folder}")
    return result


def resume_input(source, task):
    name = pm1_save_name(task.p)
    if source.is_dir():
        source = source / name
    if not source.is_file() or source.name != name:
        raise ValueError(f"--resume-save requires {name} or its directory")
    data = source.read_bytes()
    info = pm1_checkpoint(data, task)
    return data, dict(resume_save_name=name, resume_save_sha256=info["sha256"],
                      resume_state=info["state"], resume_c_done=info["c_done"])


def run(args):
    mode = args.mode
    if args.save and (mode != "point" or not args.save.is_file()):
        raise ValueError("--save requires point mode and an existing reference save")
    if args.inspect:
        return inspect(args)
    if not args.output or (not args.exe and not args.prepare_only):
        raise ValueError("supply --output and either --exe or --prepare-only")
    if args.exe and args.prepare_only:
        raise ValueError("--prepare-only cannot use --exe")
    if args.line is not None and not args.worktodo:
        raise ValueError("--line requires --worktodo")
    if args.worktodo:
        lines = args.worktodo.read_text(encoding="utf-8-sig").splitlines()
        if args.line is None and len(lines) != 1:
            raise ValueError("select a single physical line with --line")
        index = 1 if args.line is None else args.line
        if not 1 <= index <= len(lines):
            raise ValueError("invalid worktodo line number")
        line = lines[index - 1].strip()
    else:
        line = args.task.strip()
    original = line
    line = stage_line(original, mode)
    task = parse_task(line, mode)
    if task.pminus1 and args.method:
        raise ValueError("--method is for ECM tasks")
    if task.pminus1 and args.variant:
        raise ValueError("--variant is for ECM tasks")
    if (args.p1_method or args.resume_save) and (mode != "stage2" or not task.pminus1):
        raise ValueError("--p1-method and --resume-save require a Pminus1 stage2 task")

    cpus = tuple(map(int, args.cpus.split(","))) if args.cpus is not None else (
        (1,) if mode == "stage1" else (0, 2, 4, 6))
    if min(cpus) < 0 or len(set(cpus)) != len(cpus) or (os.name == "nt" and max(cpus) >= 64):
        raise ValueError("invalid or duplicate logical CPU")
    if mode == "stage1" and (args.memory is not None or (not task.pminus1 and len(cpus) != 1)):
        raise ValueError("stage1 takes no Stage2 memory option and ECM stage1 requires one CPU")
    if args.method and mode not in ("stage2", "plan"):
        raise ValueError("--method requires stage2 or plan")
    if args.variant and mode != "plan":
        raise ValueError("--variant requires plan")
    memory = 4096 if args.memory is None else args.memory
    timeout = args.timeout if args.timeout is not None else dict(
        stage1=24, plan=115, stage2=1200, point=240)[mode]
    if not math.isfinite(timeout) or timeout <= 0 or not 0 < memory < 2**31:
        raise ValueError("invalid timeout or memory size")

    folder = args.output.resolve()
    metadata = dict(mode=mode, cpus=cpus, timeout=timeout, platform=sys.platform)
    if task.pminus1:
        metadata.update(worktype="P-1", p=task.p, b1=task.b1, b2=task.b2)
    if args.exe:
        exe = args.exe.resolve(strict=True)
        if not exe.is_file() or (os.name == "nt" and exe.suffix.lower() != ".exe"):
            raise ValueError("expected a native executable")
        command = [str(exe), f"-W{folder}"]
        if sys.platform == "linux":
            taskset = shutil.which("taskset")
            if not taskset:
                raise RuntimeError("mprime requires taskset")
            command = [taskset, "-c", ",".join(map(str, cpus)), *command]
        elif os.name != "nt":
            raise RuntimeError("native execution requires Windows or Linux/WSL")
        with exe.open("rb") as stream:
            metadata["exe_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata["command"] = command
    if args.resume_save:
        snapshot, source_info = resume_input(args.resume_save, task)
        metadata.update(source_info)

    folder.mkdir(parents=True, exist_ok=False)
    config = settings(mode, cpus, memory, args.method, args.variant,
                      pminus1=task.pminus1, p1_method=args.p1_method)
    for prefix in ("requested.", ""):
        (folder / (prefix + "prime.txt")).write_text(config, encoding="ascii")
        (folder / (prefix + "worktodo.txt")).write_text(line + "\n", encoding="ascii")
    if original != line:
        (folder / "input.worktodo.txt").write_text(original + "\n", encoding="ascii")
    if args.resume_save:
        (folder / metadata["resume_save_name"]).write_bytes(snapshot)
        del snapshot
    manifest = folder / "run.json"
    metadata["state"] = "prepared" if args.prepare_only else "running"
    write_json(manifest, metadata)
    if args.prepare_only:
        return metadata
    try:
        result = collect(command, folder, mode, task, cpus, timeout, args.save,
                         resume=args.resume_save is not None)
        method = args.p1_method or args.method
        if method and not result.get("early") and result.get("method") != method:
            raise ValueError("native Stage2 method differs from the requested method")
        write_json(folder / "measurement.json", result)
    except (Exception, KeyboardInterrupt) as error:
        write_json(manifest, metadata | {"state": "failed", "error": str(error) or type(error).__name__})
        raise
    write_json(manifest, metadata | {"state": "complete"})
    return result


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inspect", type=Path, help="read existing native logs only")
    source.add_argument("--worktodo", type=Path, help="read one task from an input file")
    source.add_argument("--task", help="one ECM, ECM2 or Pminus1 line (Pminus1 stage1 sets B2=B1)")
    parser.add_argument("--line", type=int, help="1-based physical line of --worktodo")
    parser.add_argument("--exe", type=Path, help="explicit path to prime95.exe or mprime")
    parser.add_argument("--output", type=Path, help="new isolated directory, must not exist")
    parser.add_argument("--prepare-only", action="store_true", help="write inputs without starting a process")
    parser.add_argument("--cpus", help="logical CPUs, comma separated")
    parser.add_argument("--timeout", type=float, help="wall clock limit in seconds")
    parser.add_argument("--memory", type=int, help="Stage2 memory in MiB")
    parser.add_argument("--method", choices=METHODS, help="native Stage2 method override")
    parser.add_argument("--p1-method", choices=("pairing", "polymult"),
                        help="Pminus1 Stage2 implementation override")
    parser.add_argument("--variant", choices=("formula", "cap200"), help="archived plan variants")
    parser.add_argument("--save", type=Path, help="point mode reference save")
    parser.add_argument("--resume-save", type=Path,
                        help="Pminus1 stage2: resume from a native save file or Stage1 directory")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        result = run(arguments())
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Prime95: {error}")
    print(json.dumps(result, indent=2, allow_nan=False))
