#!/usr/bin/env python3
"""Collect full-Mersenne XDNA PARAM3 Stage1 main-loop samples for the comparison plot."""

import argparse
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.xdna.stage1.montgomery import param3_512 as stage1


CASES = [(61, 32768), *((p, 2048) for p in (127, 251, 503, 521, 1009, 1279, 2003))]


def width_case(value):
    try:
        p, b1 = map(int, value.split(":"))
        if 2 <= p <= 2048 and b1 >= 2:
            return p, b1
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected exponent:B1 with exponent 2..2048 and B1 at least 2")


def measure(p, b1, sigma, samples):
    n = (1 << p) - 1
    tiles = stage1.DEFAULT_TILES
    curves = stage1.DEFAULT_CURVES_PER_TILE
    batch = tiles * curves
    parameters = stage1.curve_parameters(n, sigma, batch)
    segments = stage1.stage1_segments(b1, stage1.MAX_SEGMENT)
    device = stage1.Stage1Batch(n, parameters, tiles, curves)
    device.advance(segments[:1])

    times = []
    first = None
    for _ in range(samples):
        times.append(device.advance(segments))
        output = device.target.numpy()
        if first is None:
            first = output.copy()
        elif not np.array_equal(first, output):
            raise ValueError(f"M{p}: final state differs between timed samples")

    entries = stage1.decode(first, n, device.slots, device.layout)
    chosen = sorted({0, 1, curves - 1, curves, batch // 2, batch - 1})
    selected = [parameters[i] for i in chosen]
    points = [((2, 1), stage1.cpu_double((2, 1), a24, n)) for a24 in selected]
    for segment in segments:
        stage1.cpu_segment(points, selected, n, segment)
    gcds = [gcd(pair[0][1], n) for pair in entries]
    for i, expected in zip(chosen, points, strict=True):
        if entries[i] != expected or gcds[i] != gcd(expected[0][1], n):
            raise ValueError(f"M{p}: CPU endpoint or GCD mismatch at sigma {sigma + i}")

    return dict(event="result", p=p, arithmetic_bits=n.bit_length(), b1=b1, batch=batch,
                tiles=tiles, curves_per_tile=curves, lanes=device.layout.lanes, container_bits=device.layout.bits,
                times_ns=times, ladder_bits=sum(map(len, segments)), sigma=sigma,
                factor_count=sum(1 < d < n for d in gcds), gcd_n=gcds.count(n),
                cpu_endpoints_checked=len(chosen), median_batch_seconds=median(times) / 1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", type=width_case, action="append", metavar="EXPONENT:B1",
                        help="replace the default comparison widths, may be repeated")
    parser.add_argument("--sigma", type=int, default=20260922)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    cases = args.case or CASES
    batch = stage1.DEFAULT_TILES * stage1.DEFAULT_CURVES_PER_TILE
    if args.samples < 1 or not 1 <= args.sigma <= (1 << 32) - batch:
        parser.error("require positive samples and consecutive nonzero 32-bit sigmas")
    if len({p for p, _ in cases}) != len(cases):
        parser.error("each comparison exponent must be distinct")

    paths = (Path(__file__), Path(stage1.__file__), stage1.KERNEL, stage1.ARITHMETIC / "montgomery.h")
    sources = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps(dict(event="start", cases=cases, samples=args.samples, source_hashes=sources)),
              file=output, flush=True)
        for p, b1 in cases:
            row = json.dumps(measure(p, b1, args.sigma, args.samples))
            print(row, file=output, flush=True)
            print(row, flush=True)


if __name__ == "__main__":
    main()
