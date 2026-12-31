"""P-1 (Pminus1) handoff and performance suite for Prime95 and ECM-ELF.

This is an explicit, external-tool test entry. It never searches for or changes
user Prime95 installations. Every run uses a fresh directory and its own
prime.txt. Windows only because the suite creates a native stop event and uses
Prime95's save-file checkpoints.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.prime95 import evidence, run as p95run  # noqa: E402


PERF_WORKTODO = REPO / "tools/benchmarks/prime95/worktodo_ecm2_cpu_stage2_b1000.txt"
SAVE_B2 = 1_000_000
CARRIER_B2 = SAVE_B2
HANDOFF_OPTIONS = (
    "DiskWriteTime=0",
    "KeepPminus1SaveFiles=1",
    "SaveBeforeStage2=1",
    "PolyVerbose=1",
)

# Selected references from tools/benchmarks/prime95/worktodo_ecm2_stage2_wide_b1000.txt.
# M400381 is the factor established by the earlier M1/M2 P-1 verification.
SAVE_CASES = (
    {"p": 16001, "b1": 1000, "factor": "288146009", "stage2_prime": 2251,
     "source": "worktodo_ecm2_stage2_wide_b1000.txt:1"},
    {"p": 32749, "b1": 1000, "factor": "817023623953", "stage2_prime": 1693,
     "source": "worktodo_ecm2_stage2_wide_b1000.txt:2"},
    {"p": 58631, "b1": 1000, "factor": "177287948753", "stage2_prime": 4021,
     "source": "worktodo_ecm2_stage2_wide_b1000.txt:3"},
    {"p": 65521, "b1": 1000, "factor": "790298445919", "stage2_prime": 46751,
     "source": "worktodo_ecm2_stage2_wide_b1000.txt:4"},
    {"p": 400381, "b1": 500, "factor": "671839319", "stage2_prime": 839,
     "source": "previous M1/M2 P-1 verification"},
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    def default(item):
        if isinstance(item, Path):
            return str(item)
        raise TypeError(f"not JSON serializable: {type(item).__name__}")

    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                     allow_nan=False, default=default) + "\n",
                          encoding="utf-8")


def set_affinity(process, cpus, metadata):
    try:
        p95run.windows_affinity(process, cpus, set_mask=True)
    except Exception as error:
        metadata["affinity_error"] = f"{type(error).__name__}: {error}"


def pm1_line(p, b1, b2, known=()):
    text = f"Pminus1=1,2,{p},-1,{b1},{b2}"
    if known:
        text += ',"' + ",".join(known) + '"'
    return text


def factor_integer(n):
    factors = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d = 3 if d == 2 else d + 2
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def parse_save(data):
    info = evidence.pm1_header(data)
    if info["state"] == 3:
        version = info["version"]
        if len(data) < (136 if version >= 8 else 132):
            raise ValueError("truncated Prime95 P-1 Stage2 header")
        if version >= 8:
            values = struct.unpack_from("<QIiiQQQQQi", data, 72)
            names = ("interim_c", "stage2_type", "d", "numrels", "b2_start",
                     "num_d_sections", "d_section", "first_relocatable",
                     "last_relocatable", "required_missing")
        else:
            values = struct.unpack_from("<QIiiQQQQQ", data, 72)
            names = ("interim_c", "stage2_type", "d", "numrels", "b2_start",
                     "num_d_sections", "d_section", "first_relocatable",
                     "last_relocatable")
        info.update(dict(zip(names, values)))
        info.setdefault("required_missing", 0)
    return info


def read_save(path, p=None):
    info = parse_save(Path(path).read_bytes())
    if p is not None and info["p"] != p:
        raise ValueError(f"save exponent {info['p']} differs from M{p}")
    return info


def load_perf_cases(path):
    if not path.is_file():
        raise ValueError(f"missing reference worktodo: {path}")
    cases = []
    name_set = set()
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        task = evidence.parse_task(line, "stage2")
        product = math.prod(int(f) for f in task.known)
        modulus = (1 << task.p) - 1
        if modulus % product:
            raise ValueError(f"reference factors do not divide M{task.p}")
        name = f"M{task.p}"
        if name in name_set:
            raise ValueError(f"duplicate performance exponent M{task.p}")
        name_set.add(name)
        try:
            source = f"{path.relative_to(REPO)}:{number}"
        except ValueError:
            source = f"{path}:{number}"
        cases.append({
            "name": name, "p": task.p, "b1": task.b1,
            "b2_requested": task.b2, "known": list(task.known),
            "reference_line": line, "source": source,
            "cofactor_bits": (modulus // product).bit_length(),
            "p95_line": pm1_line(task.p, task.b1, task.b2, task.known),
        })
    if not cases:
        raise ValueError("reference worktodo contains no tasks")
    return cases


def load_save_cases():
    cases = []
    for spec in SAVE_CASES:
        p, b1, factor = spec["p"], spec["b1"], int(spec["factor"])
        modulus = (1 << p) - 1
        if modulus % factor:
            raise ValueError(f"{factor} does not divide M{p}")
        q_minus_1 = factor_integer(factor - 1)
        needed = max((prime for prime in q_minus_1 if prime != p), default=1)
        if needed != spec["stage2_prime"]:
            raise ValueError(f"M{p} factor needs stage2 prime {needed}, "
                             f"expected {spec['stage2_prime']}")
        if not b1 < needed <= SAVE_B2:
            raise ValueError(f"M{p} factor is not a Stage2 case for B1={b1}, B2={SAVE_B2}")
        cases.append(spec | {
            "name": f"M{p}-B1-{b1}", "save_name": evidence.pm1_save_name(p),
            "m_bits": p, "cofactor_bits_with_factor": (modulus // factor).bit_length(),
            "factor": str(factor),
        })
    return cases


def select_cases(cases, tokens, strict=True):
    if not tokens:
        return cases
    wanted = {token.strip().lower() for token in tokens.split(",") if token.strip()}
    selected = []
    for case in cases:
        keys = {case["name"].lower(), str(case["p"]).lower(),
                case["name"].lower().removeprefix("m").split("-")[0]}
        if keys & wanted:
            selected.append(case)
    missing = wanted - {key for case in selected for key in
                        {case["name"].lower(), str(case["p"]).lower(),
                         case["name"].lower().removeprefix("m").split("-")[0]}}
    if missing and strict:
        raise ValueError(f"no case matches: {', '.join(sorted(missing))}")
    return selected


def parse_tokens(line, prefix):
    result = {}
    for token in line[len(prefix):].split():
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value
    return result


def parse_ecm_log(text):
    plan, complete, stopped, progress = [], None, None, []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("pm1_stage2_plan:"):
            plan.append(parse_tokens(line, "pm1_stage2_plan:"))
        elif line.startswith("pm1_stage2_complete:"):
            complete = parse_tokens(line, "pm1_stage2_complete:")
        elif line.startswith("pm1_stage2_stopped:"):
            stopped = parse_tokens(line, "pm1_stage2_stopped:")
        elif line.startswith("pm1_stage2_progress:"):
            progress.append(parse_tokens(line, "pm1_stage2_progress:"))
    return {"plan": plan, "complete": complete, "stopped": stopped, "progress": progress}


def ecm_outcome(complete):
    if not complete:
        return None
    result = complete.get("result", "")
    if result.startswith("factor="):
        stage = complete.get("stage")
        return {"kind": "factor", "factor": result.split("=", 1)[1],
                "stage": int(stage) if stage else None}
    return {"kind": result, "factor": None, "stage": None}


def ecm_seconds(complete):
    if not complete:
        return None
    try:
        return float(complete["init_s"]) + float(complete["main_s"]) + float(complete["gcd_s"])
    except (KeyError, ValueError):
        return None


def p95_stage1(args, case, output):
    line = pm1_line(case["p"], case["b1"], case["b1"], case.get("known", ()))
    measurement = p95run.run(p95run.arguments([
        "stage1", "--task", line, "--exe", str(args.prime95_exe),
        "--output", str(output), "--cpus", ",".join(map(str, args.cpu_list)),
        "--timeout", str(args.timeout),
    ]))
    save_name = evidence.pm1_save_name(case["p"])
    header = read_save(output / save_name, case["p"])
    if header["state"] != 5 or header["b1"] != case["b1"] or header["c_done"] != case["b1"]:
        raise RuntimeError(f"unexpected P-1 Stage1 save: {header}")
    if measurement["status"] != "NF":
        raise RuntimeError(f"Stage1 unexpectedly finished with {measurement['status']}")
    return {"line": line, "measurement": measurement, "save": header,
            "save_name": save_name, "save_path": output / save_name}


def p95_run(args, case, output, line, memory, resume=None):
    argv = ["stage2", "--task", line, "--exe", str(args.prime95_exe),
            "--output", str(output), "--cpus", ",".join(map(str, args.cpu_list)),
            "--timeout", str(args.timeout), "--memory", str(memory),
            "--p1-method", "polymult"]
    if resume is not None:
        argv += ["--resume-save", str(resume)]
    measurement = p95run.run(p95run.arguments(argv))
    return {"line": line, "measurement": measurement}


def p95_carrier(args, case, output, source_save, desired, b2, memory):
    output.mkdir(parents=True, exist_ok=False)
    save_name = evidence.pm1_save_name(case["p"])
    shutil.copyfile(source_save, output / save_name)
    line = pm1_line(case["p"], case["b1"], b2)
    config = p95run.settings("stage2", args.cpu_list, memory, None, None,
                             pminus1=True, p1_method="polymult",
                             options=HANDOFF_OPTIONS)
    for prefix in ("requested.", ""):
        (output / (prefix + "prime.txt")).write_text(config, encoding="ascii")
        (output / (prefix + "worktodo.txt")).write_text(line + "\n", encoding="ascii")
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    metadata = {
        "command": [str(args.prime95_exe), f"-W{output}"], "cpus": list(args.cpu_list),
        "timeout": args.timeout, "desired_state": desired, "b2": b2,
        "exe_sha256": sha256(args.prime95_exe), "state": "carrier",
        "test": "P-1 carrier",
    }
    process = None
    log = None
    started = time.monotonic()
    try:
        log = (output / "stdout.log").open("xb")
        process = subprocess.Popen([str(args.prime95_exe), f"-W{output}"], cwd=output,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   startupinfo=startupinfo)
        # The checkpoint run does not publish timings. With DiskWriteTime=0 the
        # save timer thread is active, so keep the process mask unrestricted;
        # the worker still uses the [Worker #1] Affinity setting.
        metadata["process_affinity"] = "unrestricted carrier"
        save_path = output / save_name
        deadline = time.monotonic() + args.timeout
        found = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            try:
                data = save_path.read_bytes()
            except OSError:
                data = b""
            if data:
                try:
                    header = parse_save(data)
                except ValueError:
                    header = None
                if header and header["p"] == case["p"] and (
                        (desired == "midstage" and header["state"] == 2) or
                        (desired == "stage2" and header["state"] == 3 and
                         header.get("d_section", 0) > 0)):
                    found = (data, header)
                    break
            time.sleep(0.002)
        if not found:
            raise TimeoutError(f"Prime95 did not write the requested {desired} save")
        data, header = found
        snapshot = output / (save_name + ".carrier")
        snapshot.write_bytes(data)
        elapsed = time.monotonic() - started
        metadata |= {"save": header, "snapshot": snapshot.name,
                     "snapshot_sha256": sha256(snapshot), "elapsed": elapsed}
        write_json(output / "run.json", metadata)
        return {"line": line, "save": header, "snapshot": snapshot,
                "output": output, "elapsed": elapsed}
    except Exception as error:
        metadata |= {"state": "failed", "error": str(error)}
        write_json(output / "run.json", metadata)
        raise
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if log is not None:
            log.close()


def make_stop_event():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [("nLength", ctypes.c_uint32), ("lpSecurityDescriptor", ctypes.c_void_p),
                    ("bInheritHandle", ctypes.c_int)]

    attributes = SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, 1)
    handle = kernel.CreateEventW(ctypes.byref(attributes), 1, 0, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


def ecm_run(args, case, output, save_path, b2, known, memory, stop=False):
    output.mkdir(parents=True, exist_ok=False)
    if save_path.parent != output:
        live_save = output / evidence.pm1_save_name(case["p"])
        shutil.copyfile(save_path, live_save)
    else:
        live_save = save_path
    command = [str(args.ecm_exe), "stage2", "--pm1-save", str(live_save),
               "--exponent", str(case["p"]), "--b2", str(b2),
               "--threads", str(len(args.cpu_list)), "--memory-mib", str(memory)]
    for factor in known:
        command += ["--known-factor", factor]
    kernel = handle = None
    if stop:
        kernel, handle = make_stop_event()
        command += ["--stage2-stop-handle", str(handle)]
    metadata = {
        "command": command, "cpus": list(args.cpu_list), "threads": len(args.cpu_list),
        "memory_mib": memory, "timeout": args.timeout, "known": list(known),
        "stop_event": stop, "incoming_save": save_path.name,
        "incoming_save_sha256": sha256(save_path),
        "exe_sha256": sha256(args.ecm_exe), "state": "running",
    }
    write_json(output / "run.json", metadata)
    started = time.monotonic()
    process = None
    timed_out = False
    log = None
    reader_thread = None
    try:
        if stop:
            log = (output / "stdout.log").open("x", encoding="utf-8", errors="replace")
            process = subprocess.Popen(command, cwd=output, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", close_fds=False)
            fired = {"value": False}

            def read_child():
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    match = re.search(r"pm1_stage2_progress:\s+M\d+\s+section=(\d+)/", line)
                    if not fired["value"] and match and int(match[1]) > 0:
                        kernel.SetEvent(handle)
                        fired["value"] = True

            reader_thread = threading.Thread(target=read_child, daemon=True)
            reader_thread.start()
        else:
            log = (output / "stdout.log").open("xb")
            process = subprocess.Popen(command, cwd=output, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
        set_affinity(process, args.cpu_list, metadata)
        try:
            process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait(timeout=10)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if reader_thread is not None:
            reader_thread.join(timeout=10)
        if log is not None:
            log.close()
        if handle is not None:
            kernel.CloseHandle(handle)
    text = (output / "stdout.log").read_text(encoding="utf-8", errors="replace")
    parsed = parse_ecm_log(text)
    result = {
        "returncode": None if process is None else process.returncode,
        "timed_out": timed_out, "wall_seconds": time.monotonic() - started,
        **parsed,
    }
    metadata |= {"state": "complete", "returncode": result["returncode"],
                 "timed_out": timed_out, "wall_seconds": result["wall_seconds"]}
    write_json(output / "run.json", metadata)
    return result


def record(case_result, case_dir, name, ok, details, error=None):
    entry = {"name": name, "ok": bool(ok), "details": details, "error": error}
    case_result["scenarios"].append(entry)
    case_result["ok"] = case_result["ok"] and ok
    write_json(case_dir / "case.json", case_result)


def scenario(function, case_result, case_dir, name, **kwargs):
    try:
        details = function(**kwargs)
        record(case_result, case_dir, name, True, details)
        return details
    except Exception as error:  # keep running the other independent cases
        record(case_result, case_dir, name, False, None, f"{type(error).__name__}: {error}")
        return None


def save_case(args, case, root):
    case_dir = root / case["name"]
    case_dir.mkdir(parents=True)
    result = {"case": case, "scenarios": [], "ok": True}
    write_json(case_dir / "case.json", result)

    base = scenario(
        lambda: p95_stage1(args, case, case_dir / "prime95_stage1"),
        result, case_dir, "prime95_stage1")
    if base is None:
        return result
    base_save = base["save_path"]
    base_header = base["save"]

    scenario(
        lambda: ecm_scenario(args, case, case_dir / "ecm_from_p95_done",
                             base_save, SAVE_B2, (), "factor"),
        result, case_dir, "p95_done_to_ecm")

    midstage_carriers = []
    for attempt, b2 in enumerate((CARRIER_B2, CARRIER_B2 * 10)):
        target_dir = case_dir / ("prime95_midstage" if attempt == 0 else "prime95_midstage_2")
        details = scenario(
            lambda b2=b2, target_dir=target_dir: p95_carrier(
                args, case, target_dir, base_save, "midstage", b2, args.handoff_memory),
            result, case_dir, f"p95_midstage{'' if attempt == 0 else '_2'}")
        if details:
            midstage_carriers.append(details)
            break
    if midstage_carriers:
        carrier = midstage_carriers[0]
        scenario(
            lambda: ecm_scenario(args, case, case_dir / "ecm_from_p95_midstage",
                                 carrier["snapshot"], SAVE_B2, (), "factor"),
            result, case_dir, "p95_midstage_to_ecm")

    stage2_carriers = []
    for attempt, b2 in enumerate((CARRIER_B2, CARRIER_B2 * 10)):
        target_dir = case_dir / ("prime95_stage2" if attempt == 0 else "prime95_stage2_2")
        details = scenario(
            lambda b2=b2, target_dir=target_dir: p95_carrier(
                args, case, target_dir, base_save, "stage2", b2, args.handoff_memory),
            result, case_dir, f"p95_stage2{'' if attempt == 0 else '_2'}")
        if details:
            stage2_carriers.append(details)
            break
    if stage2_carriers:
        carrier = stage2_carriers[0]

        def consume_stage2():
            save_name = evidence.pm1_save_name(case["p"])
            work = case_dir / "ecm_from_p95_stage2"
            live = work / save_name
            incoming = read_save(carrier["snapshot"], case["p"])
            measured = ecm_run(args, case, work, carrier["snapshot"], incoming["interim_c"], (),
                               args.handoff_memory)
            complete = measured["complete"]
            outcome = ecm_outcome(complete)
            if measured["returncode"] != 0 or measured["timed_out"] or complete is None:
                raise RuntimeError("ECM-ELF did not resume the Prime95 Stage2 save")
            if outcome != {"kind": "factor", "factor": case["factor"], "stage": 2}:
                raise RuntimeError(f"unexpected ECM-ELF result: {outcome}")
            plan = measured["plan"][-1] if measured["plan"] else {}
            if plan.get("D") != str(incoming["d"]) or \
                    plan.get("sections") != str(incoming["num_d_sections"]) or \
                    plan.get("B2") != f"{incoming['b2_start']}..{incoming['interim_c']}":
                raise RuntimeError(f"ECM-ELF did not keep the saved Stage2 plan: {plan}")
            first = None
            for row in measured["progress"]:
                match = re.match(r"(\d+)/", row.get("section", ""))
                if match:
                    first = int(match[1])
                    break
            if first is None or first < incoming["d_section"]:
                raise RuntimeError(f"ECM-ELF restarted at section {first}, "
                                   f"save had {incoming['d_section']}")
            final = read_save(live, case["p"])
            if final["state"] != 5 or final["b1"] != case["b1"]:
                raise RuntimeError(f"unexpected final save: {final}")
            return {"incoming_save": incoming, "measurement": measured,
                    "outcome": outcome, "final_save": final, "first_section": first}

        scenario(consume_stage2, result, case_dir, "p95_stage2_to_ecm")

    # ECM-ELF -> Prime95: finish an ECM-ELF Stage2 range without finding the
    # reference factor, then let Prime95 extend from the written DONE save.
    def ecm_done_producer():
        save_name = evidence.pm1_save_name(case["p"])
        work = case_dir / "ecm_done"
        live = work / save_name
        measured = ecm_run(args, case, work, base_save, SAVE_B2, (case["factor"],),
                           args.handoff_memory)
        complete = measured["complete"]
        outcome = ecm_outcome(complete)
        if measured["returncode"] != 0 or complete is None or outcome["kind"] != "NF":
            raise RuntimeError(f"ECM-ELF did not produce the reference NF DONE save: {outcome}")
        header = read_save(live, case["p"])
        if header["state"] != 5 or header["c_done"] <= case["b1"]:
            raise RuntimeError(f"unexpected ECM-ELF DONE save: {header}")
        return {"incoming_save": read_save(base_save, case["p"]),
                "measurement": measured, "outcome": outcome,
                "final_save": header, "save": live, "save_name": save_name}

    done_producer = scenario(ecm_done_producer, result, case_dir, "ecm_done")
    if done_producer:
        def p95_from_ecm_done():
            c_done = done_producer["final_save"]["c_done"]
            resume_b2 = max(c_done * 50, c_done + SAVE_B2)
            line = pm1_line(case["p"], case["b1"], resume_b2)
            work = case_dir / "prime95_from_ecm_done"
            measured = p95_run(args, case, work, line, args.handoff_memory,
                               done_producer["save"])
            row = measured["measurement"]
            if row["status"] != "F" or case["factor"] not in row.get("factors", []):
                raise RuntimeError(f"Prime95 did not extend the ECM-ELF DONE save: {row}")
            if f"Resuming P-1 in stage 2 with B2 from {c_done} to " not in \
                    " ".join(row.get("resume_messages", [])):
                raise RuntimeError(f"Prime95 did not report a Stage2 resume: "
                                   f"{row.get('resume_messages')}")
            log = (work / "screen.log").read_text(encoding="utf-8", errors="replace")
            if re.search(r"(?i)stage 1 complete\.", log):
                raise RuntimeError("Prime95 ran Stage 1 while resuming the DONE save")
            return {"source_save": done_producer["final_save"], "resume_b2": resume_b2,
                    "measurement": row, "line": line}
        scenario(p95_from_ecm_done, result, case_dir, "ecm_done_to_p95")

    # ECM-ELF -> Prime95: stop a real ECM-ELF Stage2 checkpoint, then let
    # Prime95 continue from that STAGE2 save.
    def ecm_stage2_producer():
        save_name = evidence.pm1_save_name(case["p"])
        last_error = None
        for attempt, b2 in enumerate((CARRIER_B2, CARRIER_B2 * 10)):
            name = "ecm_stage2" if attempt == 0 else "ecm_stage2_2"
            work = case_dir / name
            live = work / save_name
            measured = ecm_run(args, case, work, base_save, b2, (),
                               args.handoff_memory, stop=True)
            header = read_save(live, case["p"]) if live.exists() else {}
            if measured["returncode"] == 0 and measured["stopped"] and \
                    header.get("state") == 3 and header.get("d_section", 0) > 0:
                return {"measurement": measured, "save": live, "save_name": save_name,
                        "header": header}
            last_error = f"attempt B2={b2}: rc={measured['returncode']} header={header}"
        raise RuntimeError(f"ECM-ELF did not write a Stage2 checkpoint ({last_error})")

    stage2_producer = scenario(ecm_stage2_producer, result, case_dir, "ecm_stage2")
    if stage2_producer:
        def p95_from_ecm_stage2():
            header = stage2_producer["header"]
            line_b2 = CARRIER_B2
            if line_b2 >= header["interim_c"]:
                line_b2 = max(case["b1"] + 1, header["interim_c"] - 1)
            line = pm1_line(case["p"], case["b1"], line_b2)
            work = case_dir / "prime95_from_ecm_stage2"
            measured = p95_run(args, case, work, line, args.handoff_memory,
                               stage2_producer["save"])
            row = measured["measurement"]
            if row["status"] != "F" or case["factor"] not in row.get("factors", []):
                raise RuntimeError(f"Prime95 did not continue the ECM-ELF Stage2 save: {row}")
            expected = f"Ignoring suggested B2 value, using B2={header['interim_c']} " \
                       f"from the save file"
            if expected not in " ".join(row.get("resume_messages", [])):
                raise RuntimeError(f"Prime95 did not adopt the saved B2: "
                                   f"{row.get('resume_messages')}")
            log = (work / "screen.log").read_text(encoding="utf-8", errors="replace")
            if re.search(r"(?i)stage 1 complete\.", log):
                raise RuntimeError("Prime95 ran Stage 1 while resuming the Stage2 save")
            return {"source_save": header, "line_b2": line_b2,
                    "measurement": row, "line": line}
        scenario(p95_from_ecm_stage2, result, case_dir, "ecm_stage2_to_p95")

    return result


def ecm_scenario(args, case, output, source_save, target, known, expect):
    save_name = evidence.pm1_save_name(case["p"])
    live = output / save_name
    incoming = read_save(source_save, case["p"])
    measured = ecm_run(args, case, output, source_save, target, known, args.handoff_memory)
    complete = measured["complete"]
    outcome = ecm_outcome(complete)
    if measured["returncode"] != 0 or measured["timed_out"] or complete is None:
        raise RuntimeError(f"ECM-ELF Stage2 did not complete: {measured['returncode']}")
    if expect == "factor":
        if outcome != {"kind": "factor", "factor": case["factor"], "stage": 2}:
            raise RuntimeError(f"unexpected ECM-ELF result: {outcome}")
        if pow(2, case["p"], int(case["factor"])) != 1:
            raise RuntimeError("reported factor does not divide the Mersenne number")
    elif outcome["kind"] != "NF":
        raise RuntimeError(f"expected NF, got {outcome}")
    final = read_save(live, case["p"])
    if final["state"] != 5 or final["b1"] != case["b1"]:
        raise RuntimeError(f"unexpected final save: {final}")
    return {"incoming_save": incoming, "measurement": measured, "outcome": outcome,
            "final_save": final, "seconds": ecm_seconds(complete)}


def perf_case(args, case, root):
    case_dir = root / case["name"]
    case_dir.mkdir(parents=True)
    result = {"case": case, "scenarios": [], "ok": True, "repeats": []}
    write_json(case_dir / "case.json", result)
    base = scenario(
        lambda: p95_stage1(args, case, case_dir / "prime95_stage1"),
        result, case_dir, "prime95_stage1")
    if base is None:
        return result
    base_save = base["save_path"]
    for repeat in range(args.repeats):
        try:
            p95 = p95_run(args, case, case_dir / f"prime95_stage2_{repeat}",
                          case["p95_line"], args.memory, base_save)
            row = p95["measurement"]
            if row["status"] != "NF":
                raise RuntimeError(f"Prime95 discovered a factor early: {row['status']}")
            actual = row["actual"]
            ecm_work = case_dir / f"ecm_stage2_{repeat}"
            ecm_work.mkdir(parents=True, exist_ok=False)
            save_name = evidence.pm1_save_name(case["p"])
            live = ecm_work / save_name
            shutil.copyfile(base_save, live)
            ecm = ecm_run(args, case, ecm_work, live, actual, case["known"], args.memory)
            complete = ecm["complete"]
            outcome = ecm_outcome(complete)
            if ecm["returncode"] != 0 or ecm["timed_out"] or complete is None:
                raise RuntimeError(f"ECM-ELF Stage2 did not complete: {ecm['returncode']}")
            if outcome["kind"] != "NF":
                raise RuntimeError(f"ECM-ELF discovered a factor early: {outcome}")
            pair = {
                "repeat": repeat,
                "prime95": {"measurement": row,
                            "seconds": row["seconds"], "actual_b2": actual,
                            "init": row["init"], "main": row["main"], "gcd": row["gcd"],
                            "d": row.get("d"), "fft": row.get("fft"),
                            "poly": [row.get("poly1_size"), row.get("poly2_size")]},
                "ecm_elf": {"measurement": ecm, "seconds": ecm_seconds(complete),
                            "actual_b2": int(complete["B2"]),
                            "init": float(complete["init_s"]),
                            "main": float(complete["main_s"]),
                            "gcd": float(complete["gcd_s"]),
                            "d": int(complete["D"]),
                            "fft": int(complete["fft"]),
                            "poly": [int(x) for x in complete["poly"].split("x")]},
            }
            p95_seconds = pair["prime95"]["seconds"]
            ecm_seconds_value = pair["ecm_elf"]["seconds"]
            pair["ratio"] = ecm_seconds_value / p95_seconds if p95_seconds else None
            pair["b2_ratio"] = pair["ecm_elf"]["actual_b2"] / actual if actual else None
            if pair["ratio"] is not None and not math.isfinite(pair["ratio"]):
                raise RuntimeError("non-finite performance ratio")
            result["repeats"].append(pair)
            record(result, case_dir, f"repeat_{repeat}", True, pair)
        except Exception as error:
            record(result, case_dir, f"repeat_{repeat}", False, None,
                   f"{type(error).__name__}: {error}")
    return result


def summarize(suite):
    summary = {}
    if suite.get("save"):
        summary["save"] = all(case["ok"] for case in suite["save"].values())
    if suite.get("perf"):
        summary["perf"] = all(case["ok"] for case in suite["perf"].values())
    return summary


def print_summary(suite):
    if "save" in suite:
        for name, case in suite["save"].items():
            failed = [entry["name"] for entry in case["scenarios"] if not entry["ok"]]
            print(f"save {name}: {'PASS' if case['ok'] else 'FAIL'}"
                  + (f" ({', '.join(failed)})" if failed else ""))
    if "perf" in suite:
        for name, case in suite["perf"].items():
            if not case["ok"]:
                failed = [entry["name"] for entry in case["scenarios"] if not entry["ok"]]
                print(f"perf {name}: FAIL ({', '.join(failed)})")
                continue
            ratios = [pair["ratio"] for pair in case["repeats"] if pair["ratio"]]
            if not ratios:
                print(f"perf {name}: FAIL (no complete pair)")
                continue
            print(f"perf {name}: PASS  ratio_median={statistics.median(ratios):.3f}  "
                  f"repeats={len(ratios)}")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("save", "perf", "all"))
    parser.add_argument("--prime95-exe", type=Path, required=True)
    parser.add_argument("--ecm-exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new evidence directory")
    parser.add_argument("--perf-worktodo", type=Path, default=PERF_WORKTODO,
                        help="ECM2 or Pminus1 reference worktodo")
    parser.add_argument("--cases", help="comma-separated case names or exponents")
    parser.add_argument("--cpus", default="1", help="logical CPUs, comma separated")
    parser.add_argument("--memory", type=int, default=4096,
                        help="perf memory MiB for both programs")
    parser.add_argument("--handoff-memory", type=int, default=512,
                        help="save-test memory MiB for both programs")
    parser.add_argument("--timeout", type=float, default=1200,
                        help="seconds for each native process")
    parser.add_argument("--repeats", type=int, default=1,
                        help="performance pairs per case")
    return parser.parse_args(argv)


def validate(args):
    if os.name != "nt":
        raise ValueError("the P-1 suite requires Windows Prime95 and a native stop event")
    for path, label in ((args.prime95_exe, "--prime95-exe"), (args.ecm_exe, "--ecm-exe")):
        if not path.is_file():
            raise ValueError(f"{label} must be an existing file")
    if args.output.exists():
        raise ValueError("--output must not exist")
    if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("invalid repeat or timeout")
    if not 0 < args.memory < 2**31 or not 0 < args.handoff_memory < 2**31:
        raise ValueError("invalid memory size")
    try:
        cpus = tuple(map(int, args.cpus.split(",")))
    except ValueError as error:
        raise ValueError("invalid --cpus") from error
    if len(cpus) != len(set(cpus)) or min(cpus) < 0 or max(cpus) >= 64:
        raise ValueError("invalid or duplicate logical CPU")
    return cpus


def main(argv=None):
    args = arguments(argv)
    cpus = validate(args)
    args.cpu_list = cpus
    args.prime95_exe = args.prime95_exe.resolve(strict=True)
    args.ecm_exe = args.ecm_exe.resolve(strict=True)
    args.output = args.output.resolve()
    perf_cases = load_perf_cases(args.perf_worktodo) if args.mode in ("perf", "all") else []
    save_cases = load_save_cases() if args.mode in ("save", "all") else []
    if args.cases:
        if args.mode == "save":
            save_cases = select_cases(save_cases, args.cases)
        elif args.mode == "perf":
            perf_cases = select_cases(perf_cases, args.cases)
        else:
            save_cases = select_cases(save_cases, args.cases, strict=False)
            perf_cases = select_cases(perf_cases, args.cases, strict=False)
            if not save_cases and not perf_cases:
                raise ValueError(f"no case matches: {args.cases}")
    args.output.mkdir(parents=True)
    suite = {
        "mode": args.mode,
        "prime95_exe": str(args.prime95_exe),
        "prime95_sha256": sha256(args.prime95_exe),
        "ecm_exe": str(args.ecm_exe),
        "ecm_sha256": sha256(args.ecm_exe),
        "cpus": list(cpus), "memory": args.memory, "handoff_memory": args.handoff_memory,
        "timeout": args.timeout, "repeats": args.repeats,
        "perf_worktodo": str(args.perf_worktodo) if args.mode in ("perf", "all") else None,
        "save": {}, "perf": {},
    }
    if args.mode in ("save", "all"):
        root = args.output / "save"
        root.mkdir()
        for case in save_cases:
            suite["save"][case["name"]] = save_case(args, case, root)
    if args.mode in ("perf", "all"):
        root = args.output / "perf"
        root.mkdir()
        for case in perf_cases:
            suite["perf"][case["name"]] = perf_case(args, case, root)
    suite["summary"] = summarize(suite)
    write_json(args.output / "suite.json", suite)
    print_summary(suite)
    passed = all(suite["summary"].values()) if suite["summary"] else True
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"P-1 suite: {error}")
