#!/usr/bin/env python3
"""Measure single-tile CRT768 kernels with separate host and core timing."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from aie.utils.trace import TraceConfig

from iron_ntt12289 import COPY32, FUSED_LADDER, MUL32, TileBatch, cpu_reference


LENGTH = 768
MODULUS = 1509359617
OPERATIONS = (COPY32, MUL32, "forward", "inverse", "convolution", FUSED_LADDER)


def reference(operation, data):
    if operation == COPY32:
        return data[:, 0]
    if operation == MUL32:
        product = data[:, 0].astype(np.uint64) * data[:, 1]
        return (product ^ (product >> 32)).astype(np.uint32)
    if operation == FUSED_LADDER:
        aa = cpu_reference("square", data[:, :1], MODULUS)
        bb = cpu_reference("square", data[:, 1:2], MODULUS)
        u = cpu_reference("convolution", data[:, (0, 3)], MODULUS)
        v = cpu_reference("convolution", data[:, (1, 2)], MODULUS)
        return np.stack((aa, bb, (u + v) % MODULUS, (u - v) % MODULUS), axis=1)
    return cpu_reference(operation, data, MODULUS)


def read_cycles(path, expected):
    events = json.loads(path.read_text(encoding="utf-8"))
    starts, cycles = {}, []
    for event in events:
        if event["ph"] != "B":
            continue
        core = event["pid"]
        if event["name"] == "INSTR_EVENT_0":
            if core in starts:
                raise ValueError("overlapping start events on one tile")
            starts[core] = event["ts"]
        elif event["name"] == "INSTR_EVENT_1":
            cycles.append(event["ts"] - starts.pop(core))
    # DMA can leave the final partial trace packet unwritten. Keep only complete,
    # ordered intervals, and require at least half of the known worker calls.
    if not (max(1, (expected + 1) // 2) <= len(cycles) <= expected) or min(cycles) <= 0:
        raise ValueError(f"{path}: got {len(cycles)} complete intervals for {expected} calls")
    return cycles


def profile(operation, batch, samples, output, dense):
    operands = {MUL32: 2, "convolution": 2, FUSED_LADDER: 4}.get(operation, 1)
    data = np.random.default_rng(16384).integers(
        0, 1 << 32 if operation in (COPY32, MUL32) else MODULUS,
        (batch, operands, LENGTH), dtype=np.uint32,
    )
    expected = reference(operation, data)
    device = TileBatch(data, operation, 1, MODULUS, simd32=True, dense=dense)
    device.launch()
    np.testing.assert_array_equal(device.result(), expected)
    times = []
    for _ in range(samples):
        start = perf_counter_ns()
        device.launch()
        times.append(perf_counter_ns() - start)
    trace = TraceConfig(32768, trace_file=str(output / f"{operation}-b{batch}.trace"))
    device.launch(trace)
    np.testing.assert_array_equal(device.result(), expected)
    json_path = output / f"{operation}-b{batch}.json"
    trace.trace_to_json(trace.physical_mlir_path, str(json_path))
    cycles = read_cycles(json_path, device.rounds)
    return dict(operation=operation, length=LENGTH, tiles=1, modulus=MODULUS, batch=batch, dense=dense,
                lanes=device.lanes, rounds=device.rounds, checked=int(expected.size),
                dispatch_times_ns=times, dispatch_p50_ns=median(times), core_cycles=cycles, traced_calls=len(cycles),
                core_p50_cycles=median(cycles), core_cycles_per_row=median(cycles) / device.lanes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS)
    parser.add_argument("--batches", nargs="+", type=int, default=(16, 64))
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--dense", action="store_true", help="pack independent butterflies into one vector")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or any(not 1 <= batch <= 64 for batch in args.batches):
        parser.error("require positive samples and batch in [1, 64]")
    args.output.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        for operation in args.operations:
            print(json.dumps(profile(operation, batch, args.samples, args.output, args.dense)), flush=True)


if __name__ == "__main__":
    main()
