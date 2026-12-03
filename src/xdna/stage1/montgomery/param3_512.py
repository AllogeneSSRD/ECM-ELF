#!/usr/bin/env python3
"""512-bit PARAM3 Stage1 on Strix AIE2P, with a standard-domain CPU oracle."""

import argparse
import json
from math import gcd, lcm
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile, from_name
from aie.iron.runtime.taskgroup import TaskGroup
from aie.utils.config import cxx_header_path


LIMBS = 35
LANES = 32
LIMB_BITS = 15
LIMB_BASE = 1 << LIMB_BITS
RADIX = 1 << (LIMBS * LIMB_BITS)
HEADER_WORDS = 192
STATE_WORDS = 4 * LIMBS * LANES
INPUT_WORDS = HEADER_WORDS + 5 * LIMBS * LANES
MAX_SEGMENT = 128
TILES_PER_COLUMN = 4
MAX_TILES = 32
MAX_CURVES_PER_TILE = 256
FIXTURE_FACTOR = 65537
DEFAULT_MODULUS = FIXTURE_FACTOR * ((1 << 495) - 31)
DEFAULT_SIGMA = 20261203
KERNEL = Path(__file__).with_suffix(".cc")
ARITHMETIC = KERNEL.resolve().parents[2] / "arithmetic"


@iron.jit
def dispatch(source: In, target: Out, *, tiles: CompileTime[int], rounds: CompileTime[int]):
    tile_in = np.ndarray[(INPUT_WORDS,), np.dtype[np.int16]]
    tile_out = np.ndarray[(STATE_WORDS,), np.dtype[np.int16]]
    in_words = INPUT_WORDS * tiles * rounds
    out_words = STATE_WORDS * tiles * rounds
    host_in = np.ndarray[(in_words,), np.dtype[np.int16]]
    host_out = np.ndarray[(out_words,), np.dtype[np.int16]]
    kernel = ExternalFunction(
        "param3_ladder_512", source_file=KERNEL, arg_types=[tile_in, tile_out],
        include_dirs=[cxx_header_path(), ARITHMETIC],
    )

    def calculate(inbox, outbox, advance):
        src = inbox.acquire(1)
        dst = outbox.acquire(1)
        advance(src, dst)
        inbox.release(1)
        outbox.release(1)

    workers = []
    producers, consumers = [], []
    in_taps, out_taps = [], []
    for col, start in enumerate(range(0, tiles, TILES_PER_COLUMN)):
        count = min(tiles - start, TILES_PER_COLUMN)
        shim, memory = Tile(col, 0), Tile(col, 1)
        ingress = ObjectFifo(np.ndarray[(INPUT_WORDS * count,), np.dtype[np.int16]],
                             name=f"inputs{col}", depth=1)
        egress = ObjectFifo(np.ndarray[(STATE_WORDS * count,), np.dtype[np.int16]],
                            name=f"states{col}", depth=1)
        if count == 1:
            inputs, outputs = [ingress], [egress]
        else:
            inputs = ingress.cons().split([i * INPUT_WORDS for i in range(count)], tile=memory,
                                          obj_types=[tile_in] * count)
            outputs = egress.prod().join([i * STATE_WORDS for i in range(count)], tile=memory,
                                         obj_types=[tile_out] * count)
        for row, (src, dst) in enumerate(zip(inputs, outputs, strict=True), start=2):
            workers.append(Worker(calculate, fn_args=[src.cons(), dst.prod(), kernel], tile=Tile(col, row)))
        producers.append(ingress.prod(tile=shim))
        consumers.append(egress.cons(tile=shim))
        in_taps.append(TensorAccessPattern((1, in_words), start * rounds * INPUT_WORDS,
                                          [1, 1, 1, count * rounds * INPUT_WORDS], [0, 0, 0, 1]))
        out_taps.append(TensorAccessPattern((1, out_words), start * rounds * STATE_WORDS,
                                           [1, 1, 1, count * rounds * STATE_WORDS], [0, 0, 0, 1]))

    def transfer(src, dst, inputs, outputs):
        group = TaskGroup()
        for producer, tap in zip(inputs, in_taps, strict=True):
            producer.fill(src, tap=tap, group=group)
        for consumer, tap in zip(outputs, out_taps, strict=True):
            consumer.drain(dst, tap=tap, wait=True, group=group)
        group.finish()

    runtime = Runtime(transfer, [host_in, host_out, producers, consumers])
    return Program(from_name("npu2", n_cols=len(producers)), runtime, workers=workers).resolve_program()


def cpu_double(point, a24, n):
    x, z = point
    plus_sq = pow(x + z, 2, n)
    minus_sq = pow(x - z, 2, n)
    delta = (plus_sq - minus_sq) % n
    return plus_sq * minus_sq % n, delta * (minus_sq + a24 * delta) % n


def cpu_add(a, b, n):
    x, z = a
    y, w = b
    u = (x - z) * (y + w) % n
    v = (x + z) * (y - w) % n
    return pow(u + v, 2, n), 2 * pow(u - v, 2, n) % n


def cpu_segment(state, parameters, n, bits):
    for i, a24 in enumerate(parameters):
        a, b = state[i]
        for bit in bits:
            total = cpu_add(a, b, n)
            if bit:
                a, b = total, cpu_double(b, a24, n)
            else:
                a, b = cpu_double(a, a24, n), total
        state[i] = a, b


def words(value):
    return [(value >> (i * LIMB_BITS)) & (LIMB_BASE - 1) for i in range(LIMBS)]


def prepare(n, parameters, blocks, slots):
    packets = np.zeros((blocks, INPUT_WORDS), dtype=np.int16)
    packets[:, :LIMBS] = words(n)
    packets[:, LIMBS] = -pow(n, -1, LIMB_BASE) % LIMB_BASE
    body = packets[:, HEADER_WORDS:].reshape(blocks, 5, LIMBS, LANES)
    for slot, a24 in zip(slots, parameters, strict=True):
        block, lane = divmod(slot, LANES)
        # The fixed PARAM3 start is P=(2:1), 2P=(9:64a24+8).
        body[block, :, :, lane] = [words(value * RADIX % n) for value in (a24, 2, 1, 9, 64 * a24 + 8)]
    return packets


def lane_states(output):
    states = output.reshape(-1, 4, LIMBS, LANES)
    return states.transpose(0, 3, 1, 2).reshape(-1, 4, LIMBS)


def decode(output, n, slots):
    states = lane_states(output)
    if np.any(states < 0) or np.any(states >= LIMB_BASE):
        raise ValueError("NPU returned a noncanonical radix digit")
    padding = np.ones(len(states), dtype=bool)
    padding[slots] = False
    if np.any(states[padding]):
        raise ValueError("NPU returned a nonzero padded lane")
    inverse = pow(RADIX, -1, n)
    decoded = []
    for state in states[slots]:
        residues = [sum(int(word) << (j * LIMB_BITS) for j, word in enumerate(row))
                    for row in state]
        if any(value >= n for value in residues):
            raise ValueError("NPU returned a noncanonical Montgomery residue")
        ax, az, bx, bz = (value * inverse % n for value in residues)
        decoded.append(((ax, az), (bx, bz)))
    return decoded


def verify_points(actual, expected, sigma, stop):
    for i, (points, reference) in enumerate(zip(actual, expected, strict=True)):
        if points != reference:
            raise ValueError(f"sigma={sigma+i}, consumed_bits={stop}: X:Z {points} != CPU {reference}")


def stage1_segments(b1, segment_bits):
    bits = tuple(int(bit) for bit in bin(lcm(*range(1, b1 + 1)))[3:])
    return tuple(bits[start:start + segment_bits] for start in range(0, len(bits), segment_bits))


def curve_parameters(n, sigma, batch):
    inv32 = pow(1 << 32, -1, n)
    parameters = [(sigma + i) * inv32 % n for i in range(batch)]
    for i, a24 in enumerate(parameters):
        if a24 in (0, 1) or (8 * a24 + 1) % n == 0:
            raise ValueError(f"degenerate PARAM3 sigma={sigma+i} for this modulus")
    return parameters


class Stage1Batch:
    def __init__(self, n, parameters, tiles, curves_per_tile=None):
        batch = len(parameters)
        if curves_per_tile is None:
            self.rounds = (batch + tiles * LANES - 1) // (tiles * LANES)
            self.slots = np.arange(batch)
        else:
            if batch != tiles * curves_per_tile:
                raise ValueError("uniform tile batches require exactly tiles × curves_per_tile curves")
            self.rounds = (curves_per_tile + LANES - 1) // LANES
            # A final partial round has the same lane count on each tile.
            active = np.minimum(LANES, curves_per_tile - LANES * np.arange(self.rounds))
            lane_counts = np.concatenate([np.repeat(active, min(TILES_PER_COLUMN, tiles - start))
                                          for start in range(0, tiles, TILES_PER_COLUMN)])
            self.slots = np.flatnonzero((np.arange(LANES) < lane_counts[:, None]).ravel())
        self.tiles = tiles
        self.blocks = self.rounds * tiles
        self.initial = prepare(n, parameters, self.blocks, self.slots)
        self.source = iron.zeros(self.blocks * INPUT_WORDS, dtype=np.int16, device="npu")
        self.target = iron.zeros(self.blocks * STATE_WORDS, dtype=np.int16, device="npu")

    def advance(self, segments, check=None):
        packets = self.source.numpy_view().reshape(self.blocks, INPUT_WORDS)
        np.copyto(packets, self.initial)
        start = perf_counter_ns()
        for index, segment in enumerate(segments):
            if index:
                packets = self.source.numpy_view().reshape(self.blocks, INPUT_WORDS)
                packets[:, -STATE_WORDS:] = self.target.numpy().reshape(self.blocks, STATE_WORDS)
            packets[:, LIMBS + 1] = len(segment)
            packets[:, LIMBS + 2:LIMBS + 2 + len(segment)] = segment
            dispatch(self.source, self.target, tiles=self.tiles, rounds=self.rounds)
            if check is not None:
                check(index, self.target.numpy())
        return perf_counter_ns() - start


def run(n, sigma, batch, b1, segment_bits, tiles, samples, curves_per_tile=None):
    segments = stage1_segments(b1, segment_bits)
    ladder_bits = sum(map(len, segments))
    parameters = curve_parameters(n, sigma, batch)
    points = [((2 % n, 1), cpu_double((2, 1), a24, n)) for a24 in parameters]
    device = Stage1Batch(n, parameters, tiles, curves_per_tile)
    print(json.dumps(dict(param=3, modulus=hex(n), sigma=sigma, b1=b1, scalar="lcm",
                          batch=batch, padded_batch=device.blocks * LANES, tiles=tiles,
                          columns=(tiles + TILES_PER_COLUMN - 1) // TILES_PER_COLUMN,
                          curves_per_tile=curves_per_tile, ladder_bits=ladder_bits, segment_bits=segment_bits)),
          flush=True)

    stop = 0
    def check_segment(index, output):
        nonlocal stop
        segment = segments[index]
        stop += len(segment)
        cpu_segment(points, parameters, n, segment)
        verify_points(decode(output, n, device.slots), points, sigma, stop)
        print(json.dumps(dict(checked_coordinates=batch * 4, stop_bit=stop)), flush=True)

    device.advance(segments, check_segment)
    actual = decode(device.target.numpy(), n, device.slots)
    gcds = [gcd(a[1], n) for a, _ in actual]
    cpu_gcds = [gcd(a[1], n) for a, _ in points]
    if gcds != cpu_gcds:
        raise ValueError("NPU and CPU final denominators give different GCDs")
    factors = {sigma + i: f for i, f in enumerate(gcds) if 1 < f < n}
    if any(n % f for f in factors.values()):
        raise ValueError("reported factor is not a divisor of the input")
    print(json.dumps(dict(checked_final_gcds=batch, gcd_one=gcds.count(1),
                          gcd_modulus=gcds.count(n), factors=factors)), flush=True)

    if samples:
        for _ in range(5):
            device.advance(segments)
        times = [device.advance(segments) for _ in range(samples)]
        verify_points(decode(device.target.numpy(), n, device.slots), points, sigma, ladder_bits)
        p50 = median(times)
        p95 = quantiles(times, n=100, method="inclusive")[94] if samples > 1 else p50
        print(json.dumps(dict(tiles=tiles, batch=batch, measured_steps=ladder_bits, timing="stage1_main_loop",
                              p50_us=p50 / 1000, p95_us=p95 / 1000,
                              iter_per_second=batch * ladder_bits * 1e9 / p50, times_ns=times)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modulus", type=lambda value: int(value, 0), default=DEFAULT_MODULUS)
    parser.add_argument("--sigma", type=int, default=DEFAULT_SIGMA)
    batching = parser.add_mutually_exclusive_group()
    batching.add_argument("--batch", type=int)
    batching.add_argument("--curves-per-tile", type=int)
    parser.add_argument("--b1", type=int, default=128)
    parser.add_argument("--segment-bits", type=int, default=32)
    parser.add_argument("--tiles", type=int, default=1)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.tiles <= MAX_TILES:
        parser.error(f"tiles must be in 1..{MAX_TILES}")
    if args.curves_per_tile is not None and not 1 <= args.curves_per_tile <= MAX_CURVES_PER_TILE:
        parser.error(f"curves-per-tile must be in 1..{MAX_CURVES_PER_TILE}")
    batch = args.tiles * args.curves_per_tile if args.curves_per_tile is not None else args.batch
    if batch is None:
        batch = 128
    if not 3 <= args.modulus < 1 << 512 or args.modulus % 2 == 0:
        parser.error("modulus must be an odd integer in [3, 2^512)")
    if not 1 <= batch <= args.tiles * MAX_CURVES_PER_TILE or not 1 <= args.sigma <= (1 << 32) - batch:
        parser.error("require 1..256 curves per tile and consecutive nonzero uint32 sigma values")
    if not 2 <= args.b1 <= 10000 or not 1 <= args.segment_bits <= MAX_SEGMENT or args.samples < 0:
        parser.error("require B1 2..10000, segment-bits 1..128 and nonnegative samples")
    if iron.get_current_device() is None:
        raise RuntimeError("IRON did not find an attached NPU")
    run(args.modulus, args.sigma, batch, args.b1, args.segment_bits, args.tiles, args.samples, args.curves_per_tile)


if __name__ == "__main__":
    main()
