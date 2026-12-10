#!/usr/bin/env python3
"""Trace each worker of one CRT768 ladder segment and check its result."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

from aie.utils.trace import TraceConfig

from iron_crt768_segment import (
    CRT_TRACE_REGIONS, LENGTH, Crt768SegmentBatch, MODULUS, SEGMENT_KERNELS, SEGMENT_NTTS, STATE_WORDS,
    dispatch_segment, segment_rows,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.xdna.stage1.montgomery import param3_512 as param3


WORKERS = ("q0", "q1", "crt", "state")
REGIONS = ("whole", "weight", "forward", "pointwise", "inverse", "reorder", "breakdown")
CRT_REGIONS = ("garner", "signed_carry", "fold_pack")


def intervals(events):
    start = None
    pairs = []
    for item in events:
        if item["ph"] != "B":
            continue
        if item["name"] == "INSTR_EVENT_0":
            if start is not None:
                raise ValueError("new kernel marker before its preceding end")
            start = item["ts"]
        elif item["name"] == "INSTR_EVENT_1":
            end = item["ts"]
            if start is None or end <= start:
                raise ValueError("unexpected kernel end marker")
            pairs.append((start, end))
            start = None
    return pairs


def lock_cycles(events, start, stop):
    active = None
    total = 0
    for item in events:
        if item["name"] != "LOCK_STALL":
            continue
        if item["ph"] == "B":
            active = item["ts"]
        elif item["ph"] == "E" and active is not None:
            total += max(0, min(stop, item["ts"]) - max(start, active))
            active = None
    if active is not None and active < stop:
        total += stop - max(start, active)
    return total


def profile(steps, worker, output, common, slots, variant, region, segment_ntt, groups):
    sigma = 20261203
    n = MODULUS
    parameters = param3.curve_parameters(n, sigma, slots * groups)
    initial = [((2, 1), (9, (64 * a24 + 8) % n)) for a24 in parameters]
    bits = param3.stage1_segments(64, steps)[0]
    expected = initial.copy()
    param3.cpu_segment(expected, parameters, n, bits)
    device = Crt768SegmentBatch(initial, sigma, common=common, slots=slots, kernel_variant=variant,
                                segment_ntt=segment_ntt, groups=groups)
    device.source.numpy_view()[:] = device.initial.ravel()
    device.source.numpy_view().reshape(device.padded, STATE_WORDS)[:, 1] = sum(bit << i for i, bit in enumerate(bits))
    name = worker if region == "whole" else f"{worker}-{region}"
    trace_size = {"whole": 524288, "crt-breakdown": 2097152}.get(region, 1048576)
    trace = TraceConfig(trace_size, trace_file=str(output / f"{name}.trace"))
    row = segment_rows(slots)[WORKERS.index(worker)]
    trace_region = CRT_TRACE_REGIONS if region == "crt-breakdown" else REGIONS.index(region)
    dispatch_segment(device.source, device.target, steps=steps, curves=device.padded,
                     common=common, slots=slots, trace_row=row, trace_config=trace, kernel_variant=variant,
                     trace_region=trace_region, segment_ntt=segment_ntt, groups=groups)
    if device.decode(device.target) != expected:
        raise ValueError(f"{worker}: traced computation differs from the CPU reference")
    path = output / f"{name}.json"
    trace.trace_to_json(trace.physical_mlir_path, str(path))
    events = json.loads(path.read_text(encoding="utf-8"))
    pairs = intervals(events)
    expected_intervals = (4 * steps + 1) * groups + groups - 1 if worker == "state" else 3 * steps * groups
    if region == "breakdown":
        expected_intervals *= 5
    elif region == "crt-breakdown":
        blocks_per_plane = LENGTH * slots // 8
        plane_regions = CRT_REGIONS[:2] * blocks_per_plane + CRT_REGIONS[2:]
        bit_regions = plane_regions * (4 + 3 + 1)
        expected_intervals = steps * len(bit_regions)
    # The trace DMA may drop the final partially filled packet.
    if not (3 * expected_intervals + 3) // 4 <= len(pairs) <= expected_intervals:
        raise ValueError(f"{worker}: captured {len(pairs)} of {expected_intervals} expected intervals")
    phases = ["first", "second", "third"]
    if worker == "state":
        phases.append("update")
    durations = [end - start for start, end in pairs]
    measured = durations[1:] if worker == "state" else durations
    start, end = pairs[0][0], pairs[-1][1]
    report = dict(worker=worker, row=row, steps=steps, slots=slots, groups=groups, common=common,
                  variant=variant, region=region, segment_ntt=segment_ntt,
                  captured=len(pairs), expected=expected_intervals,
                  kernel_cycles=sum(durations), span_cycles=end - start,
                  between_calls_cycles=end - start - sum(durations),
                  lock_stall_cycles=lock_cycles(events, start, end))
    if region == "breakdown":
        per_bit = 5 * len(phases) * groups
        complete_bits = len(durations) // per_bit
        complete = durations[:complete_bits * per_bit]
        report["complete_bits"] = complete_bits
        report["region_cycles_per_bit"] = {
            name: sum(complete[i::5]) / complete_bits for i, name in enumerate(REGIONS[1:6])
        }
    elif region == "crt-breakdown":
        complete_bits = len(durations) // len(bit_regions)
        totals = dict.fromkeys(CRT_REGIONS, 0)
        for i, cycles in enumerate(durations[:complete_bits * len(bit_regions)]):
            totals[bit_regions[i % len(bit_regions)]] += cycles
        report["complete_bits"] = complete_bits
        report["region_cycles_per_bit"] = {name: cycles / complete_bits for name, cycles in totals.items()}
    elif worker != "state" or groups == 1:
        report["phase_median_cycles"] = {
            name: median(cycles for j, cycles in enumerate(measured) if j // groups % len(phases) == i)
            for i, name in enumerate(phases)
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=(8, 16), default=8)
    parser.add_argument("--workers", nargs="+", choices=WORKERS, default=WORKERS)
    parser.add_argument("--common", action="store_true")
    parser.add_argument("--slots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--groups", type=int, choices=(1, 2), default=1)
    parser.add_argument("--kernel", choices=SEGMENT_KERNELS, default="standard")
    parser.add_argument("--ntt", choices=SEGMENT_NTTS, default="standard")
    parser.add_argument("--regions", nargs="+", choices=(*REGIONS, "crt-breakdown"), default=("whole",))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(region not in ("whole", "crt-breakdown") for region in args.regions) and (
        any(worker not in ("q0", "q1") for worker in args.workers) or not args.common
        or args.kernel != "good-thomas-vector-crt"
    ):
        parser.error("region profiling requires q0/q1 with the combined Good–Thomas kernel")
    if "crt-breakdown" in args.regions and (
        args.workers != ["crt"] or args.kernel != "good-thomas-vector-crt" or args.groups != 1
    ):
        parser.error("CRT breakdown requires --workers crt --kernel good-thomas-vector-crt --groups 1")
    args.output.mkdir(parents=True, exist_ok=True)
    for worker in args.workers:
        for region in args.regions:
            print(json.dumps(profile(args.steps, worker, args.output, args.common, args.slots,
                                     args.kernel, region, args.ntt, args.groups)),
                  flush=True)


if __name__ == "__main__":
    main()
