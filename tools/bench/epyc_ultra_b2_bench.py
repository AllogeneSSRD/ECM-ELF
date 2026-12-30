#!/usr/bin/env python3
"""
Portable click-to-run benchmark & validation suite for ultra-B2 EDS-GW
on high-core / high-memory hosts (e.g. AMD EPYC 7R32 48C / 256 GiB).

Usage:
  Double-click run_epyc_ultra_b2_bench.bat, or run:
    python -B epyc_ultra_b2_bench.py [--quick | --full] [--exe PATH] [--out DIR]
"""

import argparse
import csv
import ctypes
import datetime
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_host_memory_gib():
    if os.name == "nt":
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullTotalPhys / (1024**3), stat.ullAvailPhys / (1024**3)
    return 0.0, 0.0


def get_physical_core_count(logical_cpus: int) -> int:
    """Detect real physical core count so SMT-off hosts (e.g. 48C/48T EPYC) use all cores."""
    if os.name == "nt":
        try:
            proc = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            val = proc.stdout.strip()
            if val.isdigit() and 1 <= int(val) <= logical_cpus:
                return int(val)
        except Exception:
            pass
    return logical_cpus


def find_ecm_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified ecm.exe not found: {p}")
    here = Path(__file__).resolve().parent
    candidates = [
        here / "ecm.exe",
        here.parent / "ecm.exe",
        here / "bin" / "ecm.exe",
        here.parent.parent / "build_local" / "cpu" / "bin" / "ecm.exe",
        Path.cwd() / "ecm.exe",
        Path.cwd() / "build_local" / "cpu" / "bin" / "ecm.exe",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate ecm.exe. Place this script beside ecm.exe + gwnum.dll "
        "or pass --exe <path-to-ecm.exe>."
    )


def run_cmd(cmd, env=None, timeout=None):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, time.perf_counter() - t0


def ensure_save_file(exe: Path, work_dir: Path, exponent: int = 34033) -> Path:
    save = work_dir / f"M{exponent}.save"
    if save.is_file() and save.stat().st_size > 100:
        return save
    inp = work_dir / f"M{exponent}.in"
    inp.write_text(f"(2^{exponent}-1)\n", encoding="ascii")
    with inp.open("rb") as fin:
        proc = subprocess.run(
            [str(exe), "--hardware", "cpu", "--param", "e", "-sigma", "29", "-save", str(save), "100", "0"],
            stdin=fin,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    if proc.returncode != 0 or not save.is_file():
        raise RuntimeError(f"Failed to generate {save}:\n{proc.stdout}")
    return save


def parse_eds_metrics(output: str):
    m = {}
    if g := re.search(r"stage2_execution_plan:.*?D=(\d+)\s+L=(\d+)\s+lanes=(\d+).*?threads=(\d+)", output):
        m["D"], m["L"], m["lanes"], m["threads"] = map(int, g.groups())
    if g := re.search(r"EDS stage 2: D=(\d+), phi\(D\)=(\d+), giant steps m=(\d+)\.\.(\d+) \(K=(\d+)\)", output):
        m["D"], m["phi"], m["m0"], m["m1"], m["K"] = map(int, g.groups())
    if g := re.search(r"planned memory ([0-9.]+) MiB", output):
        m["planned_mib"] = float(g.group(1))
    if g := re.search(r'fft_description="([^"]+)"', output):
        m["fft"] = g.group(1)
    if g := re.search(r"home window took (\d+)ms", output):
        m["home_ms"] = int(g.group(1))
    if g := re.search(r"final shift took (\d+)ms \(sequences and products (\d+)ms, polymult (\d+)ms\)", output):
        m["final_ms"], m["seq_ms"], m["pm_ms"] = map(int, g.groups())
    if g := re.search(r"completed save-line=\d+ sigma=\d+ status=(\w+) seconds=([0-9.]+)", output):
        m["status"] = g.group(1)
        m["wall_s"] = float(g.group(2))
    if g := re.search(r"EDS GWNUM accumulator ([0-9a-fA-F]+)", output):
        m["acc"] = g.group(1)
    if g := re.search(r"spectrum-reuses\":(\d+)", output):
        m["reuses"] = int(g.group(1))
    if g := re.search(r"eds-cache\":(\d+)", output):
        m["cache"] = int(g.group(1))
    return m


def suite_a_plans(exe: Path, work_dir: Path, total_gib: float, threads: int, exponent: int):
    print("\n[Suite A] Ultra-B2 (2e16) memory planning sweep...")
    mem_grid = [m for m in (16384, 32768, 65536, 131072, 204800, 245760) if m <= max(16384, int(total_gib * 1024))]
    if not mem_grid:
        mem_grid = [4096]
    rows = []
    dummy_tune = work_dir / "dummy_tune.toml"
    for mem in mem_grid:
        spec = f"cpu_polymult,bits={exponent},threads={threads},b1=20000000000,b2=20000000000000000,backend=eds-gw,preview=1,memory_mib={mem}"
        rc, out, _ = run_cmd([str(exe), "stage2", "--tune-profile", str(dummy_tune), "-tune", spec], timeout=120)
        plan = re.search(
            r"polymult_plan: backend=eds-gw.*?D=(\d+)\s+phi=(\d+)\s+L=(\d+)\s+lanes=(\d+)\s+cache=(\d+)\s+terms=(\d+)\s+fft=(\d+)\s+MiB=([0-9.]+)",
            out,
        )
        if plan:
            d, phi, l, lanes, cache, terms, fft, mib = plan.groups()
            row = {
                "budget_mib": mem,
                "threads": threads,
                "D": int(d),
                "phi": int(phi),
                "L": int(l),
                "lanes": int(lanes),
                "cache": int(cache),
                "terms": int(terms),
                "fft": int(fft),
                "planned_mib": float(mib),
            }
            rows.append(row)
            print(f"  budget={mem:>6d} MiB -> D={int(d):>10,d} phi={int(phi):>9,d} L={int(l):>9,d} lanes={lanes} cache={cache} MiB={mib}")
        else:
            print(f"  budget={mem:>6d} MiB -> FAILED (rc={rc})")
            (work_dir / f"suite_a_{mem}.log").write_text(out, encoding="utf-8")
    return rows


def suite_b_lanes(exe: Path, save: Path, work_dir: Path, threads: int, mem_mib: int, exponent: int, delta: int):
    print(f"\n[Suite B] Interleave lanes sweep at {threads}T, {mem_mib} MiB (Delta={delta:.1e})...")
    b1 = 20_000_000_000
    b2 = b1 + delta
    lane_list = [256, 512, 1024, 2048] if threads >= 16 else [128, 256, 512, 1024]
    rows = []
    for lanes in lane_list:
        res_file = work_dir / f"suite_b_l{lanes}.jsonl"
        cmd = [
            str(exe), "stage2",
            "--save", str(save),
            "--exponent", str(exponent),
            "--b2", f"{b1}-{b2}",
            "--backend", "eds-gw",
            "--eds-interleave", str(lanes),
            "--threads", str(threads),
            "--memory-mib", str(mem_mib),
            "--b2-round-chain", "0",
            "--tune-runtime", "0",
            "--results", str(res_file),
        ]
        rc, out, wall = run_cmd(cmd, timeout=900)
        (work_dir / f"suite_b_l{lanes}.log").write_text(out, encoding="utf-8")
        m = parse_eds_metrics(out)
        m["requested_lanes"] = lanes
        m["rc"] = rc
        m["proc_wall_s"] = wall
        rows.append(m)
        print(
            f"  lanes={lanes:>4d} -> wall={m.get('wall_s', wall):>6.2f}s "
            f"(home={m.get('home_ms',0)/1000:.2f}s seq={m.get('seq_ms',0)/1000:.2f}s pm={m.get('pm_ms',0)/1000:.2f}s) "
            f"D={m.get('D',0)} L={m.get('L',0)} cache={m.get('cache','?')}"
        )
    return rows


def suite_c_topology(exe: Path, save: Path, work_dir: Path, total_threads: int, avail_gib: float, exponent: int, delta: int):
    print(f"\n[Suite C] Multi-curve topology sweep (total_threads={total_threads}, avail_ram={avail_gib:.1f} GiB, Delta={delta:.1e})...")
    b1 = 20_000_000_000
    b2 = b1 + delta
    usable_mib = max(2048, int(avail_gib * 1024 * 0.80))
    topos = []
    for conc in (1, 2, 4):
        if total_threads >= conc * 4 and usable_mib // conc >= 2048:
            topos.append((conc, total_threads // conc, usable_mib // conc))
    if not topos:
        topos.append((1, max(1, total_threads), usable_mib))

    rows = []
    for conc, tpc, mpc in topos:
        print(f"  Running topology {conc}x{tpc}T ({mpc} MiB/curve, disjoint CPU ranges)...")
        def run_slot(slot_idx: int):
            slot_save = work_dir / f"topo_{conc}x{tpc}_s{slot_idx}.save"
            if not slot_save.exists():
                shutil.copyfile(save, slot_save)
            res_file = work_dir / f"topo_{conc}x{tpc}_s{slot_idx}.jsonl"
            cpu_lo = slot_idx * tpc
            cpu_hi = cpu_lo + tpc - 1
            slot_cfg = work_dir / f"topo_{conc}x{tpc}_s{slot_idx}.toml"
            slot_cfg.write_text(f'config_version = 4\n[worker.1]\ncpu_affinity = "{cpu_lo}-{cpu_hi}"\n', encoding="utf-8")
            cmd = [
                str(exe), "stage2",
                "--config", str(slot_cfg),
                "--save", str(slot_save),
                "--exponent", str(exponent),
                "--b2", f"{b1}-{b2}",
                "--backend", "eds-gw",
                "--threads", str(tpc),
                "--memory-mib", str(mpc),
                "--b2-round-chain", "0",
                "--tune-runtime", "0",
                "--results", str(res_file),
            ]
            return run_cmd(cmd, timeout=1800)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(run_slot, i) for i in range(conc)]
            results = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        m0 = parse_eds_metrics(results[0][1])
        (work_dir / f"suite_c_{conc}x{tpc}.log").write_text(results[0][1], encoding="utf-8")
        sec_per_curve = wall / conc
        # Extrapolate to B2=5e15 and B2=2e16 using measured steady final_ms (excluding home_ms)
        final_s = m0.get("final_ms", wall * 1000.0) / 1000.0
        eff_final_per_curve = (wall / conc) * (final_s / max(m0.get("wall_s", wall), 0.1))
        h_5e15 = (eff_final_per_curve * (5e15 / delta)) / 3600.0
        h_2e16 = (eff_final_per_curve * (2e16 / delta)) / 3600.0
        row = {
            "topology": f"{conc}x{tpc}T",
            "conc": conc,
            "tpc": tpc,
            "mem_per_curve_mib": mpc,
            "D": m0.get("D", 0),
            "phi": m0.get("phi", 0),
            "L": m0.get("L", 0),
            "lanes": m0.get("lanes", 0),
            "cache": m0.get("cache", 0),
            "planned_mib": m0.get("planned_mib", 0.0),
            "batch_wall_s": wall,
            "sec_per_curve": sec_per_curve,
            "est_h_5e15_same_D": h_5e15,
            "est_h_2e16_same_D": h_2e16,
        }
        rows.append(row)
        print(
            f"    -> batch={wall:.2f}s | eff={sec_per_curve:.2f} s/curve | "
            f"D={row['D']:,d} L={row['L']:,d} lanes={row['lanes']} planned={row['planned_mib']:.0f} MiB"
        )
    return rows


def suite_d_checkpoint(exe: Path, save: Path, work_dir: Path, exponent: int):
    print("\n[Suite D] Mid-curve checkpoint bit-exact resume check...")
    b1 = 20_000_000_000
    b2 = b1 + 30_000_000_000
    test_save = work_dir / "ckpt_test.save"
    shutil.copyfile(save, test_save)
    ckpt = Path(str(test_save) + ".eds_r1.ckpt")
    if ckpt.exists():
        ckpt.unlink()

    base_cmd = [
        str(exe), "stage2",
        "--save", str(test_save),
        "--exponent", str(exponent),
        "--b2", f"{b1}-{b2}",
        "--backend", "eds-gw",
        "--gw-check",
        "--threads", "4",
        "--memory-mib", "2048",
        "--b2-round-chain", "0",
        "--tune-runtime", "0",
        "--results", str(work_dir / "ckpt_base.jsonl"),
    ]
    env_base = os.environ.copy()
    env_base["ECM_EDS_CHECKPOINT_SECONDS"] = "600"
    rc1, out1, _ = run_cmd(base_cmd, env=env_base, timeout=300)
    m1 = parse_eds_metrics(out1)

    env_part = os.environ.copy()
    env_part["ECM_EDS_CHECKPOINT_SECONDS"] = "0"
    proc = subprocess.Popen(base_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_part)
    killed = False
    for _ in range(300):
        if proc.poll() is not None:
            break
        if ckpt.is_file():
            time.sleep(0.3)
            if proc.poll() is None:
                proc.kill()
                killed = True
            break
        time.sleep(0.1)
    proc.wait()

    rc2, out2, _ = run_cmd(base_cmd, env=env_part, timeout=300)
    m2 = parse_eds_metrics(out2)
    resumed = "EDS GWNUM checkpoint: resumed" in out2
    cleaned = not ckpt.exists()
    ok = (rc1 == 0 and rc2 == 0 and killed and resumed and cleaned and m1.get("acc") and m1.get("acc") == m2.get("acc"))
    print(f"  base_acc={m1.get('acc')} resumed_acc={m2.get('acc')} resumed={resumed} cleaned={cleaned} -> {'PASS' if ok else 'FAIL'}")
    return {"pass": ok, "base_acc": m1.get("acc"), "resumed_acc": m2.get("acc"), "resumed": resumed, "cleaned": cleaned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=None, help="Path to ecm.exe")
    ap.add_argument("--out", default=None, help="Output directory")
    ap.add_argument("--exponent", type=int, default=34033, help="Mersenne exponent (default 34033)")
    ap.add_argument("--threads", type=int, default=0, help="Override total physical core count (0=auto)")
    ap.add_argument("--quick", action="store_true", help="Short delta for fast check (~2-4 min)")
    ap.add_argument("--full", action="store_true", help="Longer delta for EPYC high-core accuracy (~8-15 min)")
    args = ap.parse_args()

    exe = find_ecm_exe(args.exe)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else (Path(__file__).resolve().parent / f"epyc_ultra_b2_results_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    _, ver_out, _ = run_cmd([str(exe), "stage2", "--version"])
    total_gib, avail_gib = get_host_memory_gib()
    logical_cpus = os.cpu_count() or 4
    phys_target = args.threads if args.threads > 0 else get_physical_core_count(logical_cpus)

    print(f"Executable : {exe}")
    print(f"Version    : {ver_out.strip().splitlines()[0] if ver_out.strip() else 'unknown'}")
    print(f"Host       : {platform.processor()} | logical={logical_cpus} | target_cores={phys_target} | RAM={total_gib:.1f} GiB (avail {avail_gib:.1f} GiB)")
    print(f"Output dir : {out_dir}")

    save = ensure_save_file(exe, out_dir, args.exponent)
    delta_b = 100_000_000_000 if args.quick else (400_000_000_000 if args.full else 200_000_000_000)
    delta_c = 500_000_000_000 if args.quick else (4_000_000_000_000 if args.full else 2_000_000_000_000)

    a_rows = suite_a_plans(exe, out_dir, total_gib, phys_target, args.exponent)
    b_mem = min(65536, max(4096, int(avail_gib * 1024 * 0.5)))
    b_rows = suite_b_lanes(exe, save, out_dir, phys_target, b_mem, args.exponent, delta_b)
    c_rows = suite_c_topology(exe, save, out_dir, phys_target, avail_gib, args.exponent, delta_c)
    d_res = suite_d_checkpoint(exe, save, out_dir, args.exponent)

    # Write summary.md
    lines = [
        f"# ECM-ELF Ultra-B2 EDS-GW Host Report ({ts})",
        "",
        f"- **Binary**: `{exe}`",
        f"- **Version**: `{ver_out.strip().replace(chr(10), ' | ')}`",
        f"- **Host**: `{platform.processor()}` | Logical CPUs: `{logical_cpus}` | Target Cores: `{phys_target}` | RAM: `{total_gib:.1f} GiB` (avail `{avail_gib:.1f} GiB`)",
        f"- **Target**: `M{args.exponent}`",
        "",
        "## Suite A: Ultra-B2 (2e16) Memory Planning",
        "",
        "| Budget (MiB) | Threads | D | phi(D) | L | Lanes | Cache | FFT | Planned (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in a_rows:
        lines.append(
            f"| {r['budget_mib']} | {r['threads']} | {r['D']:,d} | {r['phi']:,d} | {r['L']:,d} | {r['lanes']} | {r['cache']} | {r['fft']} | {r['planned_mib']:.1f} |"
        )

    lines += [
        "",
        f"## Suite B: Interleave Lanes Sweep ({phys_target}T, Delta={delta_b:.1e})",
        "",
        "| Lanes | Wall (s) | Home (s) | Seq (s) | Polymult (s) | D | L | Cache |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in b_rows:
        lines.append(
            f"| {r.get('requested_lanes')} | {r.get('wall_s', r.get('proc_wall_s', 0)):.2f} | "
            f"{r.get('home_ms',0)/1000:.2f} | {r.get('seq_ms',0)/1000:.2f} | {r.get('pm_ms',0)/1000:.2f} | "
            f"{r.get('D',0):,d} | {r.get('L',0):,d} | {r.get('cache','?')} |"
        )

    lines += [
        "",
        f"## Suite C: Multi-Curve Topology Sweep (Delta={delta_c:.1e})",
        "",
        "| Topology | Mem/Curve (MiB) | D | L | Lanes | Planned (MiB) | Batch Wall (s) | Eff (s/curve) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in c_rows:
        lines.append(
            f"| {r['topology']} | {r['mem_per_curve_mib']} | {r['D']:,d} | {r['L']:,d} | {r['lanes']} | "
            f"{r['planned_mib']:.1f} | {r['batch_wall_s']:.2f} | {r['sec_per_curve']:.2f} |"
        )

    lines += [
        "",
        "## Suite D: Mid-Curve Checkpoint Resume",
        "",
        f"- Result: **{'PASS' if d_res['pass'] else 'FAIL'}** | `base_acc={d_res['base_acc']}` | `resumed_acc={d_res['resumed_acc']}` | `resumed={d_res['resumed']}` | `cleaned={d_res['cleaned']}`",
        "",
    ]

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSummary written to: {summary_path}")

    if c_rows:
        with (out_dir / "topology.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(c_rows[0].keys()))
            w.writeheader()
            w.writerows(c_rows)

    return 0 if d_res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
