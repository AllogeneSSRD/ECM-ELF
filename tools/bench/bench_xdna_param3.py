#!/usr/bin/env python3
"""Measure complete XDNA PARAM3 Stage1 main loops and preserve each sample."""

import argparse
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
from math import gcd
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.xdna.stage1.montgomery import param3_512 as stage1


def parse_case(value):
    try:
        tiles, curves = map(int, value.split("/"))
        if 1 <= tiles <= stage1.MAX_TILES and 1 <= curves <= stage1.MAX_CURVES_PER_TILE:
            return tiles, curves
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected tiles/curves-per-tile in 1..32/1..256")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def cpu_reference(n, parameters, segments):
    points = [((2 % n, 1), stage1.cpu_double((2, 1), a24, n)) for a24 in parameters]
    reference = []
    for segment in segments:
        stage1.cpu_segment(points, parameters, n, segment)
        reference.append(np.array([[stage1.words(coord * stage1.BASELINE_LAYOUT.radix % n)
                                    for point in pair for coord in point] for pair in points], dtype=np.int16))
    return reference, [gcd(a[1], n) for a, _ in points]


def measure(tiles, curves, segments, n, parameters, reference, cpu_gcds, samples, warmups):
    batch = tiles * curves
    device = stage1.Stage1Batch(n, parameters[:batch], tiles, curves)
    padded = np.ones(device.blocks * device.layout.lanes, dtype=bool)
    padded[device.slots] = False

    def check_segment(index, output):
        states = stage1.lane_states(output)
        if not np.array_equal(states[device.slots], reference[index][:batch]) or np.any(states[padded]):
            raise ValueError(f"CPU X:Z or padded lane disagrees at segment {index + 1}")

    def check_final():
        output = device.target.numpy()
        check_segment(len(segments) - 1, output)
        final = stage1.lane_states(output)[device.slots, 1]
        inverse = pow(device.layout.radix, -1, n)
        gcds = [gcd(sum(int(word) << (j * stage1.LIMB_BITS) for j, word in enumerate(row)) * inverse % n, n)
                for row in final]
        if gcds != cpu_gcds[:batch]:
            raise ValueError("CPU final GCD or factor disagrees")
        return gcds

    device.advance(segments, check_segment)
    for _ in range(warmups):
        device.advance(segments)
    times = [device.advance(segments) for _ in range(samples)]
    gcds = check_final()
    bits = sum(map(len, segments))
    return dict(tiles=tiles, columns=(tiles + stage1.TILES_PER_COLUMN - 1) // stage1.TILES_PER_COLUMN,
                curves_per_tile=curves, batch=batch, rounds=device.rounds, padded_batch=device.blocks * device.layout.lanes,
                checked_coordinates=4 * batch * len(segments), checked_final_gcds=batch,
                factors=sum(1 < value < n for value in gcds), gcd_modulus=gcds.count(n), ladder_bits=bits,
                p50_ns=median(times), iter_per_second=batch * bits * len(times) * 1e9 / sum(times), times_ns=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", type=parse_case, action="append", help="explicit tiles/curves-per-tile pair")
    parser.add_argument("--tiles", type=int, nargs="+", default=list(range(1, stage1.MAX_TILES + 1)))
    parser.add_argument("--curves", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--b1", type=int, default=128)
    parser.add_argument("--segment-bits", type=int, default=32)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if not 2 <= args.b1 <= 10000 or not 1 <= args.segment_bits <= stage1.MAX_SEGMENT:
        parser.error("require B1 2..10000 and segment-bits 1..128")
    if args.samples < 1 or args.warmups < 1:
        parser.error("require at least one warmup and one sample")
    cases = args.case or [parse_case(f"{tiles}/{curves}") for tiles in args.tiles for curves in args.curves]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as log:
        def emit(event, **fields):
            line = json.dumps(dict(event=event, time=datetime.now().astimezone().isoformat(), **fields))
            print(line, flush=True)
            print(line, file=log, flush=True)

        n, sigma = stage1.DEFAULT_MODULUS, stage1.DEFAULT_SIGMA
        emit("start", b1=args.b1, segment_bits=args.segment_bits, n=hex(n), sigma=sigma,
             samples=args.samples, warmups=args.warmups, cases=cases, timing="stage1_main_loop",
             tools={package: version(package) for package in ("llvm-aie", "mlir-aie", "numpy")},
             sources={path.name: sha(path) for path in (Path(__file__), Path(stage1.__file__), stage1.KERNEL,
                                                        stage1.ARITHMETIC / "montgomery.h")})
        segments = stage1.stage1_segments(args.b1, args.segment_bits)
        parameters = stage1.curve_parameters(n, sigma, max(tiles * curves for tiles, curves in cases))
        reference, gcds = cpu_reference(n, parameters, segments)
        for tiles, curves in cases:
            emit("case", tiles=tiles, curves_per_tile=curves)
            emit("result", **measure(tiles, curves, segments, n, parameters, reference, gcds,
                                     args.samples, args.warmups))
        emit("finished", cases=len(cases))


if __name__ == "__main__":
    main()
