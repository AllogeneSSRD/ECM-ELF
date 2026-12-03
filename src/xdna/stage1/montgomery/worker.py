"""Endpoint worker for the Windows ECM Stage1 task. GMP owns scalar construction and publication."""

import argparse
from pathlib import Path
from time import monotonic

import aie.iron as iron

from param3_512 import (DEFAULT_CURVES_PER_TILE, DEFAULT_TILES, MAX_SEGMENT,
                        Stage1Batch, decode, degenerate, select_layout)


def scalar_segments(value):
    if not value or not value[0]:
        raise ValueError("noncanonical Stage1 scalar")
    first = 9 - value[0].bit_length()
    total = len(value) * 8
    for start in range(first, total, MAX_SEGMENT):
        end = min(start + MAX_SEGMENT, total)
        chunk = int.from_bytes(value[start // 8:(end + 7) // 8], "big") >> (-end % 8)
        yield tuple((chunk >> shift) & 1 for shift in range(end - start - 1, -1, -1))


def process(n, scalar, first_sigma, count, output):
    layout = select_layout(n)
    if not 0 < count < 1 << 32 or not 0 < first_sigma <= (1 << 32) - count:
        raise ValueError("PARAM3 needs a consecutive nonzero uint32 sigma range")
    if not scalar or not scalar[0]:
        raise ValueError("noncanonical Stage1 scalar")
    if iron.get_current_device() is None:
        raise RuntimeError("IRON did not find an attached AMD NPU")
    inverse = pow(1 << 32, -1, n)
    capacity = DEFAULT_TILES * DEFAULT_CURVES_PER_TILE
    bit_count = (len(scalar) - 1) * 8 + scalar[0].bit_length() - 1
    output.write("ECM-XDNA-ENDPOINTS-1\n")
    for start in range(0, count, capacity):
        size = min(capacity, count - start)
        sigmas = range(first_sigma + start, first_sigma + start + size)
        parameters = [sigma * inverse % n for sigma in sigmas]
        if bit_count:
            curves_per_tile = (size + DEFAULT_TILES - 1) // DEFAULT_TILES
            batch = Stage1Batch(n, parameters, DEFAULT_TILES, curves_per_tile)
            last_update = monotonic()

            def segments():
                nonlocal last_update
                steps = 0
                for segment in scalar_segments(scalar):
                    yield segment
                    steps += len(segment)
                    now = monotonic()
                    if now - last_update >= 5:
                        print(f"XDNA Stage1: curves {start + 1}–{start + size}/{count}, "
                              f"ladder {steps}/{bit_count} bits", flush=True)
                        last_update = now

            batch.advance(segments())
            endpoints = decode(batch.target.numpy(), n, batch.slots, layout, final_only=True)
        else:
            endpoints = [(2 % n, 1)] * size
        for sigma, a24, (x, z) in zip(sigmas, parameters, endpoints, strict=True):
            if degenerate(a24, n):
                output.write(f"{sigma} - -\n")
            else:
                output.write(f"{sigma} {x:x} {z:x}\n")
        print(f"XDNA Stage1: completed {start + size}/{count} curves, {layout.bits}-bit container", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modulus", type=lambda value: int(value, 16))
    parser.add_argument("sigma", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("scalar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="ascii", newline="\n") as output:
        process(args.modulus, args.scalar.read_bytes(), args.sigma, args.count, output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
