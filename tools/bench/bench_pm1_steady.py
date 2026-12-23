"""Measure a single long P-1 Stage1 assignment, then stop at a verified save."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage1'))

import argparse
from contextlib import contextmanager
import hashlib
import json
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
import zlib

from test_stage1_ntt_task_batches import pausable_process


ECM_PROGRESS = re.compile(rb"pm1_stage1_progress: iter=(\d+)/(\d+) .*iter_per_s=([\d.]+)")
OWL_PROGRESS = re.compile(rb"^\d{8} \d\d:\d\d:\d\d\s+(\d+)\s+(\d+)\s+[0-9a-f]{16}\s+([\d.]+) ETA")
OWL_HEADER = re.compile(rb"OWL P1 2 N=1\*2\^(\d+)-1 B1=(\d+) B2=0 k=(\d+) bits=(\d+) err=(\d+) time=([\d.]+)\r?\n")


@contextmanager
def prpll_process(command, case, timeout):
    with (case / "stdout.log").open("wb") as log, subprocess.Popen(
            command, cwd=case, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as worker:
        def stop():
            (case / "stop").touch()
        try:
            yield worker, stop
        finally:
            if worker.poll() is None:
                stop()
                try:
                    worker.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()


@contextmanager
def telemetry(case, device):
    executable = shutil.which("nvidia-smi")
    if not executable:
        yield
        return
    with (case / "gpu.csv").open("wb") as out, subprocess.Popen(
            [executable, "-i", str(device), "--format=csv", "-lms", "500",
             "--query-gpu=timestamp,name,power.draw,clocks.sm,temperature.gpu,utilization.gpu"],
            stdout=out, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as monitor:
        try:
            yield
        finally:
            if monitor.poll() is None:
                monitor.terminate()
                monitor.wait()


def steady_window(samples, args):
    if len(samples) <= args.intervals:
        return None
    end = samples[-1]["t"]
    first = len(samples)-1-args.intervals
    while first > 0 and end-samples[first]["t"] < args.seconds:
        first -= 1
    window = samples[first:]
    if end-window[0]["t"] < args.seconds:
        return None
    pairs = list(zip(window, window[1:]))
    if any(b["t"] <= a["t"] for a,b in pairs):
        return None
    rates = [(b["iter"]-a["iter"])/(b["t"]-a["t"]) for a,b in pairs]
    if (max(rates)-min(rates))/statistics.median(rates) <= args.spread / 100:
        return window,rates
    return None


def watch(log, args, worker, stop):
    samples = []
    offset = 0
    deadline = time.monotonic() + args.timeout
    first = None
    while time.monotonic() < deadline and worker.poll() is None:
        if log.exists():
            with log.open("rb") as file:
                file.seek(offset)
                while raw := file.readline():
                    if not raw.endswith(b"\n"):
                        break
                    offset = file.tell()
                    match = (ECM_PROGRESS.search(raw) if args.engine == "ecm" else OWL_PROGRESS.match(raw))
                    if not match:
                        continue
                    if args.engine == "ecm":
                        k, total = map(int, match.group(1, 2))
                        rate = float(match[3])
                        if not 0 < k < total:
                            continue
                    else:
                        if int(match[1]) != args.p or not float(match[3]):
                            continue
                        k, rate = int(match[2]) - 1, 1e6 / float(match[3])
                    now = time.monotonic()
                    if first is None:
                        first = now
                    if not samples or k > samples[-1]["iter"]:
                        samples.append(dict(iter=k, t=now-first, reported_ips=rate))
        eligible = [sample for sample in samples if sample["t"] >= args.warmup]
        if result := steady_window(eligible,args):
            stop()
            return samples,*result
        time.sleep(.04)
    stop()
    raise RuntimeError(f"worker exited or throughput did not stabilize: {log}")


def checkpoint(case, args, cursor):
    root = (case / "pm1" / f"M{args.p}-B1-{args.b1}") if args.engine == "ecm" else case
    valid = []
    for path in (root / f"p1-{args.p}").glob("*.p1"):
        with path.open("rb") as file:
            match = OWL_HEADER.fullmatch(file.readline())
            if not match:
                continue
            p,b1,k,bits,errors = map(int,match.group(1,2,3,4,5))
            time_seconds = float(match[6])
            if (p,b1,errors) != (args.p,args.b1,0) or not cursor < k < bits:
                continue
            encoded_crc = file.read(4)
            payload = file.read()
            if (len(encoded_crc) != 4 or len(payload) != 4*((p+31)//32)
                    or struct.unpack("<I",encoded_crc)[0] != zlib.crc32(payload)):
                raise RuntimeError(f"invalid checkpoint CRC or length: {path}")
            valid.append(dict(k=k,bits=bits,elapsed=time_seconds,path=str(path.relative_to(case)),
                              residue_sha256=hashlib.sha256(payload).hexdigest()))
    if not valid:
        raise RuntimeError(f"no verified stop checkpoint at or beyond iter {cursor}: {case}")
    return sorted(valid, key=lambda item:item["k"])


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    label = f"ecm-{args.type}" if args.engine == "ecm" else "prpll"
    case = Path(tempfile.mkdtemp(prefix=f"{label}-gpu{args.device}-",dir=args.output)).resolve()
    print(case,flush=True)
    exe = args.exe.resolve(strict=True)
    line = f"Pminus1=1,2,{args.p},-1,{args.b1},0\n"
    if args.engine == "ecm":
        (case/"worktodo.txt").write_text(line)
        (case/"ecm.toml").write_text(
            'config_version=4\n[shared]\nlog_file=""\ntune_file=""\nworktodo_file="worktodo.txt"\n'
            '[stage1]\ntarget="gpu"\ncheckpoint_interval_seconds=0\nhandoff_mode_pm1="off"\n'
            f'stage1_gpu_device={args.device}\nntt_type_pm1={args.type}\nntt_length={args.length}\n'
            '[stage2]\nb2_ratio=0\n')
        log = case/"stdout.log"
        process = pausable_process([exe,"--config",case/"ecm.toml"],case,None,log)
    else:
        (case/"worktodo-0.txt").write_text(line)
        shutil.copyfile(args.tune,case/"tune.txt")
        (case/"config.txt").write_text(f"-log {args.log_step}\n" + (f"-use {args.uses}\n" if args.uses else ""))
        log = case/"gpuowl-0.log"
        process = prpll_process([exe,"-d",str(args.device),"-workers","1","-save","32","-noclean"],
                                case,args.stop_timeout)
    with telemetry(case,args.device), process as (worker,stop):
        try:
            samples,tail,rates = watch(log,args,worker,stop)
        except RuntimeError:
            worker.wait(timeout=args.stop_timeout)
            raise
        exit_code = worker.wait(timeout=args.stop_timeout)
    text = log.read_bytes()
    if args.engine == "prpll":
        if exit_code or b"Stop requested by the 'stop' file" not in text:
            raise RuntimeError(f"PRPLL did not acknowledge a safe stop: {log}")
        if args.fft and f" {args.fft} (".encode() not in text:
            raise RuntimeError(f"PRPLL used an unexpected transform: {log}")
    elif b"P-1 verified k=" not in text:
        raise RuntimeError(f"ECM did not write its verified stop: {log}")

    pattern = rb"FFT: ([^\r\n]+)" if args.engine == "prpll" else rb"pm1_stage1_ntt: ([^\r\n]+)"
    plan = re.search(pattern, text)
    if not plan:
        raise RuntimeError(f"no NTT plan was reported: {log}")
    saves = checkpoint(case,args,tail[-1]["iter"])
    result = dict(p=args.p,b1=args.b1,device=args.device,engine=args.engine,plan=plan[1].decode(),
                  exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),pid_exit_code=exit_code,
                  window=tail,reports=samples,interval_ips=rates,
                  wall_ips=(tail[-1]["iter"]-tail[0]["iter"])/(tail[-1]["t"]-tail[0]["t"]),
                  median_reported_ips=statistics.median(sample["reported_ips"] for sample in tail[1:]),
                  checkpoints=saves,stop=saves[-1])
    (case/"measure.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"{result['wall_ips']:.0f} iter/s, stopped at {result['stop']['k']}/{result['stop']['bits']}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine",choices=["ecm","prpll"],default="ecm")
    parser.add_argument("--exe",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--type",type=int,choices=[1,12,71,74],default=12)
    parser.add_argument("--length",type=int,default=0)
    parser.add_argument("--p",type=int,default=20000003)
    parser.add_argument("--b1",type=int,default=3000000)
    parser.add_argument("--warmup",type=float,default=10)
    parser.add_argument("--seconds",type=float,default=15)
    parser.add_argument("--intervals",type=int,default=3)
    parser.add_argument("--spread",type=float,default=8)
    parser.add_argument("--timeout",type=float,default=600)
    parser.add_argument("--stop-timeout",type=float,default=120)
    parser.add_argument("--tune",type=Path)
    parser.add_argument("--fft")
    parser.add_argument("--uses")
    parser.add_argument("--log-step",type=int,default=50000)
    args = parser.parse_args()
    if args.engine == "prpll" and not args.tune:
        parser.error("--engine prpll requires --tune")
    if args.intervals < 2 or args.seconds <= 0 or args.spread <= 0 or args.warmup < 0:
        parser.error("use at least two intervals, a positive duration and spread, and a nonnegative warmup")
    run(args)


if __name__ == "__main__":
    main()
