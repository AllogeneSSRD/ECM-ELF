"""Read one native Prime95 or mprime experiment, without launching anything."""
from dataclasses import dataclass
import errno
import hashlib
import json
import math
from pathlib import Path
import re
import struct


@dataclass(frozen=True)
class Task:
    p: int
    b1: int
    b2: int
    sigma: int | None = None
    known: tuple = ()
    pminus1: bool = False


def pm1_save_name(p):
    """Prime95's P-1 save basename (commonc.c tempFileName with 'm')."""
    if p < 10_000_000:
        return "m" + f"{p:07d}"
    if p >= 80_000_000:
        return "m" + str(p)
    digits = f"{p % 1_000_000:06d}"
    pos = 2 if p >= 61_000_000 else 1 if p >= 35_000_000 else 0
    letter = chr(ord("A") + p // 1_000_000 - 10 - 25 * pos)
    return "m" + digits[:pos] + letter + digits[pos:]


def pm1_header(data):
    """Common Prime95 P-1 v7/v8 header. Later fields depend on the save state."""
    if len(data) < 72:
        raise ValueError("truncated Prime95 P-1 save")
    magic, version, k, base, p, c = struct.unpack_from("<IIdIIi", data)
    if (magic, k, base, c) != (0x317A394B, 1, 2, -1) or version not in (7, 8):
        raise ValueError("unsupported Prime95 P-1 save")
    state, b1, c_done = struct.unpack_from("<IQQ", data, 52)
    return dict(version=version, p=p, state=state, b1=b1, c_done=c_done, size=len(data),
                stage_label=data[28:38].split(b"\0", 1)[0].decode("ascii", "replace"))


def pm1_checkpoint(data, task, *, stage1=False):
    info = pm1_header(data)
    state, done = info["state"], info["c_done"]
    if (info["p"], info["b1"]) != (task.p, task.b1):
        raise ValueError("P-1 save exponent or B1 differs from the task")
    if stage1 and (state != 5 or done != task.b1):
        raise ValueError("expected a completed P-1 Stage1 save")
    if state not in (2, 3, 5) or len(data) < 84:
        raise ValueError("P-1 save is truncated or not ready for Stage2")
    if state == 5:
        if done < task.b1 or (not stage1 and done >= task.b2):
            raise ValueError("P-1 save has an incompatible completed range")
        # DONE contains a single giant. Prime95 adds its length twice to the checksum.
        present, count = struct.unpack_from("<II", data, 72)
        end = 80 + count * 4
        if present != 1 or not 0 < count <= (task.p + 31) // 32 or end > len(data):
            raise ValueError("invalid P-1 DONE save length")
        checksum, = struct.unpack_from("<I", data, 48)
        words = struct.iter_unpack("<I", memoryview(data)[52:end])
        if ((sum(word for word, in words) + count) & 0xFFFFFFFF) != checksum:
            raise ValueError("P-1 DONE save checksum mismatch")
        if end < len(data) and (len(data) < end + 28 or data[end:end + 16] != b"MOREINFOJSONDATA"
                                or struct.unpack_from("<I", data, end + 16)[0] != len(data) - end - 20):
            raise ValueError("invalid P-1 DONE save footer")
    elif state == 3 and len(data) < (136 if info["version"] == 8 else 132):
        raise ValueError("truncated P-1 Stage2 header")
    return info | {"sha256": hashlib.sha256(data).hexdigest()}


PM1_LINE = re.compile(
    r'Pminus1=(?:(?:N/A|[0-9A-Fa-f]{32}),)?1,2,(?P<p>[1-9]\d*),-1,'
    r'(?P<b1>[1-9]\d*),(?P<b2>\d+)(?:,(?P<depth>(?:\d+(?:\.\d+)?)?))?'
    r'(?:,(?P<start>\d+))?(?:,"(?P<known>[1-9]\d*(?:,[1-9]\d*)*)")?',
    re.ASCII | re.IGNORECASE)


def pm1_fields(line):
    match = PM1_LINE.fullmatch(line)
    if not match:
        raise ValueError("expected one Pminus1 Mersenne task")
    p, b1, b2 = map(int, match.groups()[:3])
    if not 2 <= p < 2**31 or b1 < 2 or max(b1, b2) >= 2**63:
        raise ValueError("task value out of range")
    if match["depth"] == "" and match["start"] is None:
        raise ValueError("missing Pminus1 trial depth")
    if match["depth"] and float(match["depth"]) > 300:
        raise ValueError("invalid trial depth; quote the known factors in the work line")
    if match["start"] and int(match["start"]) > b2:
        raise ValueError("Pminus1 B2_start exceeds B2")
    return match


def stage_line(line, mode):
    """Select Stage1 from a full Pminus1 work line without editing its source."""
    if mode != "stage1" or not line.lower().startswith("pminus1="):
        return line
    match = pm1_fields(line)
    # Strip the optional Stage2 start while keeping the assignment and known factors.
    depth = "," + match["depth"] if match["depth"] else ""
    known = f',"{match["known"]}"' if match["known"] else ""
    return line[:match.start("b2")] + match["b1"] + depth + known


def parse_task(line, mode):
    # The ECM lines are the single-curve work lines used by the archived native probes.
    if line.lower().startswith("pminus1="):
        match = pm1_fields(line)
        p, b1, b2 = map(int, match.groups()[:3])
        factors = match["known"].split(",") if match["known"] else []
        task = Task(p=p, b1=b1, b2=b2, known=tuple(factors), pminus1=True)
        check_mode(task, mode)
        return task
    match = re.fullmatch(
        r'ECM2?=1,2,([1-9]\d*),-1,([1-9]\d*),(\d+),1,([1-9]\d*)(?:,"([1-9]\d*(?:,[1-9]\d*)*)")?',
        line, re.ASCII)
    if not match:
        raise ValueError("expected one ECM or ECM2 Mersenne task with an explicit sigma, "
                         "or one Pminus1 Mersenne task")
    task = Task(*map(int, match.groups()[:4]), tuple(match[5].split(",")) if match[5] else ())
    if task.p < 2 or task.p >= 2**31 or max(task.b1, task.b2, task.sigma) >= 2**63:
        raise ValueError("task value out of range")
    check_mode(task, mode)
    return task


def check_mode(task, mode):
    if task.pminus1:
        if mode not in ("stage1", "stage2"):
            raise ValueError("Pminus1 supports stage1 and stage2")
    if mode in ("stage1", "point") and task.b2 != task.b1:
        raise ValueError("stage1 and point require B2 = B1")
    if mode == "stage2" and task.b2 <= task.b1:
        raise ValueError("stage2 requires B2 > B1")
    if mode == "plan" and task.b2 != 0:
        raise ValueError("plan requires B2 = 0")


def read(path):
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as error:
        # WSL can report ENODATA while the first log write is pending.
        if error.errno not in (errno.ENOENT, getattr(errno, "ENODATA", -1)):
            raise
        return ""


def one(pattern, text):
    found = re.findall(pattern, text, re.M)
    if len(found) != 1:
        raise ValueError(f"expected one match for {pattern!r}, found {len(found)}")
    return found[0]


def verify_point(text, task, save):
    n, x, sigma = one(r"N=(0x[\da-fA-F]+);\s*QX=(0x[\da-fA-F]+);\s*SIGMA=(\d+)\b", text)
    if int(sigma) != task.sigma:
        raise ValueError("point sigma differs from the logged task")
    row = {"point_exported": True}
    if save:
        raw = save.read_bytes()
        values = dict(token.strip().split("=", 1) for token in raw.decode("ascii").split(";")
                      if token.strip())
        if (int(values["N"], 0), int(values["X"], 0), int(values["SIGMA"]), int(values["B1"])) != (
                int(n, 0), int(x, 0), task.sigma, task.b1):
            raise ValueError("Prime95 point differs from the reference save")
        row.update(stage1_point_matches=True, save_sha256=hashlib.sha256(raw).hexdigest())
    return row


def native_method(log):
    if "EDS stage 2." in log:
        return "eds"
    if "Ftree polys in memory:" in log or re.search(r"degree-\d+ polynomials\.", log):
        return "tree"
    if "pair%=" in log or "FFTs per prime pair" in log:
        return "pairing"
    return None


def stage2_times(log, record):
    init, total, gcd = (float(one(label + r"[^\n]*?([0-9.]+) sec\.", log)) for label in
                        ("Stage 2 init complete", r"Stage 2 complete\.", "Stage 2 GCD complete"))
    # The reference EDS timer includes initialization. The tree timer starts after it.
    method = native_method(log)
    main = total - init if method == "eds" else total
    if main < 0 or total <= 0 or not all(map(math.isfinite, (init, total, gcd))):
        raise ValueError("invalid Stage2 timers")
    actual = int(one(r"Actual B2 will be (\d+)", log))
    if record["b2"] != actual:
        raise ValueError("B2 differs between screen.log and results.json.txt")
    return dict(actual=actual, init=init, main=main, gcd=gcd, seconds=init + main + gcd,
                fft=record.get("stage2-fft-length"), d=record.get("d"), method=method)


def pm1_method(log):
    if "polynomial multiplication" in log or re.search(r"\bpoly: \d+x\d+\b", log):
        return "polymult"
    if "pair%=" in log or "FFTs per prime pair" in log:
        return "pairing"
    return None


def pm1_measurement(folder: Path, mode, expected, log, *, resume=False):
    """Measure one isolated Pminus1 run. Return None until the stage is complete."""
    if mode not in ("stage1", "stage2"):
        raise ValueError("Pminus1 supports stage1 and stage2")
    error = re.search(
        r"^.*(?:Illegal line|Skipping stage 2|insufficient memory|"
        r"cannot be used at any FFT length|Estimating.*torture|Worktodo\.txt file has|"
        r"Error setting affinity|P-1 save file incompatible|Cannot continue stage 2|"
        r"Restarting (?:P-1|stage [12]) from).*$",
        log, re.I | re.M)
    if error:
        raise ValueError(error[0])
    ran_stage1 = bool(re.search(r"\bstage 1 (?:at |is \d|complete\.)", log, re.I))
    if resume and ran_stage1:
        raise ValueError("Prime95 restarted Stage1 instead of using the P-1 save")
    if mode == "stage1" and re.search(r"\bStage 2 (?:init|at |complete\.)", log, re.I):
        raise ValueError("Prime95 entered Stage2 during a Stage1-only run")
    report = read(folder / "results.json.txt")
    if not report.endswith("\n"):
        return None
    record = json.loads(report)
    if not isinstance(record, dict) or record.get("status") not in ("NF", "F"):
        raise ValueError("unexpected native result status")
    if "P-1 on M" not in log:
        return None
    header = one(r"P-1 on M(\d+) with B1=(\d+)(?:, B2=(\d+))?", log)
    p, b1 = int(header[0]), int(header[1])
    b2_text = header[2]
    if mode == "stage2" and not b2_text:
        raise ValueError("P-1 stage2 log has no B2")
    task_b2 = b1 if not b2_text else int(b2_text)
    task = Task(p=p, b1=b1, b2=task_b2, sigma=None, pminus1=True)
    check_mode(task, mode)
    if expected and (p, b1, task_b2) != (expected.p, expected.b1, expected.b2):
        raise ValueError("native P-1 log differs from the requested task")
    if (record.get("worktype"), record.get("exponent"), record.get("b1")) != ("P-1", p, b1):
        raise ValueError("native P-1 result differs from the logged task")
    if expected and tuple(record.get("known-factors", [])) != expected.known:
        raise ValueError("known factors differ from the requested task")
    row = dict(mode=mode, worktype="P-1", p=p, b1=b1, requested=task_b2,
               known=list(record.get("known-factors", [])),
               program=record["program"], status=record["status"])
    if mode == "stage2":
        row["stage1_ran"] = ran_stage1
        row["resume_requested"] = resume
    if "factors" in record:
        row["factors"] = list(record["factors"])
    complete = r"stage 1 complete\." if mode == "stage1" else r"stage 2 complete\."
    if record["status"] == "F" and not re.search(complete, log, re.I):
        if "has a factor:" not in log:
            return None
        return row | {"early": True}
    if mode == "stage1":
        if record.get("b2", 0) not in (0, b1):
            raise ValueError("unexpected B2 in Stage1-only P-1 result")
        if "Stage 1 GCD complete." not in log:
            return None
        seconds = float(one(
            r"(?i)\bstage 1 complete\.[^\n]*?Total time: ([\d.]+) sec\.", log))
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid Stage1 timer")
        return row | dict(seconds=seconds, timer="Prime95 P-1 Stage 1 complete before GCD")
    if "Stage 2 GCD complete." not in log:
        return None
    actual = record.get("b2")
    if not isinstance(actual, int) or actual <= b1:
        raise ValueError("native P-1 result has no Stage2 bound")
    if actual < task_b2:
        raise ValueError("native result ends before the requested B2")
    init = float(one(r"(?i)Stage 2 init complete\.[^\n]*?Time: ([\d.]+) sec\.", log))
    main = float(one(r"(?i)\bstage 2 complete\.[^\n]*?Total time: ([\d.]+) sec\.", log))
    gcd = float(one(r"(?i)Stage 2 GCD complete\. Time: ([\d.]+) sec\.", log))
    if not all(map(math.isfinite, (init, main, gcd))) or init < 0 or main <= 0 or gcd < 0:
        raise ValueError("invalid Stage2 timers")
    row |= dict(actual=actual, init=init, main=main, gcd=gcd,
                seconds=init + main + gcd, fft=record.get("stage2-fft-length"),
                d=record.get("d"), poly1_size=record.get("poly1-size"),
                poly2_size=record.get("poly2-size"), method=pm1_method(log))
    inversion = re.search(r"(?i)Inversion of stage 1 result complete\.[^\n]*?Time: ([\d.]+) sec\.", log)
    if inversion:
        row["inversion"] = float(inversion[1])
    row["resume_messages"] = re.findall(
        r"(?i)(?:Resuming P-1 in stage 2 with B2 from \d+ to \d+|"
        r"Ignoring suggested B[12] value, using B[12]=\d+ from the save file)", log)
    return row


def measurement(folder: Path, mode, expected=None, save=None, *, resume=False):
    """Return None while files are incomplete. Reject ambiguous and mismatched runs."""
    log = read(folder / "screen.log") or read(folder / "stdout.log")
    if (expected is not None and expected.pminus1) or \
            (expected is None and "P-1 on M" in log):
        return pm1_measurement(folder, mode, expected, log, resume=resume)
    if mode == "plan" and log.count("Starting worker.") > 1:
        # A paused run can append another header before its only completed plan.
        previous, _, log = log.rpartition("Starting worker.")
        if "Actual B2 will be" in previous:
            raise ValueError("multiple plans in the same log")
    error = re.search(r"^.*(?:Illegal line|Skipping stage 2|insufficient memory|"
                      r"cannot be used at any FFT length|Estimating.*torture).*$", log, re.I | re.M)
    if error:
        raise ValueError(error[0])
    if mode != "stage1" and "Error setting affinity" in log:
        raise ValueError("Prime95 could not set worker affinity")
    if mode == "plan":
        if not re.search(r"Using \d+MB of memory[^\n]*\n", log) or "Actual B2 will be" not in log:
            return None
    elif mode == "point":
        point = read(folder / "results.txt")
        if not re.search(r"QX=.*;\s*SIGMA=\d+\s*\n", point):
            return None
    else:
        report = read(folder / "results.json.txt")
        if not report.endswith("\n"):
            return None
        record = json.loads(report)
        if not isinstance(record, dict) or record.get("status") not in ("NF", "F"):
            raise ValueError("unexpected native result status")
    if "ECM on M" not in log:
        return None
    p, sigma, b1, b2 = one(r"ECM on M(\d+): Edwards curve #1 with s=(\d+), B1=(\d+), B2=(\d+|TBD)\b", log)
    task = Task(int(p), int(b1), 0 if b2 == "TBD" else int(b2), int(sigma))
    check_mode(task, mode)
    if expected and (task.p, task.b1, task.b2, task.sigma) != (
            expected.p, expected.b1, expected.b2, expected.sigma):
        raise ValueError("native log differs from the requested task")
    row = dict(mode=mode, p=task.p, b1=task.b1, requested=task.b2, sigma=task.sigma)
    if mode == "plan":
        row["method"] = native_method(log)
        if row["method"] is None:
            return None  # Pairing is identified on the line following the memory report.
        row["prime_actual"] = one(r"Actual B2 will be (\d+)", log)
        row["prime_plan"] = one(r"Using \d+MB of memory[^\n]*", log)
        for key, pattern in {
            "prime_selected": r"Optimal B2 is \d+\*B1 = (\d+)",
            "prime_algorithms": r"Optimal B2 by stage 2 type \(efficiency\):([^\n]+)",
            "prime_available": r"Available memory is (\d+)MB",
            "prime_t2_t1": r"Estimated stage 2 vs\. stage 1 runtime ratio: ([\d.]+)",
        }.items():
            match = re.search(pattern, log)
            row[key] = match[1].strip() if match else ""
        return row
    if mode == "point":
        return row | verify_point(point, task, save)
    if (record["worktype"], record["exponent"], record["b1"], record["curves"]) != (
            "ECM", task.p, task.b1, 1) or "Edwards" not in record:
        raise ValueError("native result differs from the logged task")
    if not isinstance(record["Edwards"], dict) or record["Edwards"].get("sigma", task.sigma) != task.sigma:
        raise ValueError("native result sigma differs from the logged task")
    if expected and tuple(record.get("known-factors", [])) != expected.known:
        raise ValueError("known factors differ from the requested task")
    row.update(program=record["program"], status=record["status"])
    stage = "Stage 1" if mode == "stage1" else "Stage 2"
    if record["status"] == "F" and f"{stage} complete." not in log:
        if "has a factor:" not in log:
            return None
        return row | {"early": True}
    if f"{stage} GCD complete." not in log:
        return None
    if mode == "stage1":
        seconds = float(one(r"Stage 1 complete\..*Total time: ([\d.]+) sec\.", log))
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid Stage1 timer")
        return row | dict(seconds=seconds, timer="Prime95 Stage 1 complete before GCD")
    if record["b2"] < task.b2:
        raise ValueError("native result ends before the requested B2")
    return row | stage2_times(log, record)
