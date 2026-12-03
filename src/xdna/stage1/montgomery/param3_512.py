#!/usr/bin/env python3
"""PARAM3 Stage1 on Strix AIE2P, with a standard-domain CPU oracle."""

import argparse
from dataclasses import dataclass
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


LIMB_BITS = 15
LIMB_BASE = 1 << LIMB_BITS
MAX_SEGMENT = 128
TILES_PER_COLUMN = 4
MAX_TILES = 32
MAX_CURVES_PER_TILE = 256
DEFAULT_TILES = 32
DEFAULT_CURVES_PER_TILE = 32
FIXTURE_FACTOR = 65537
DEFAULT_MODULUS = FIXTURE_FACTOR * ((1 << 495) - 31)
DEFAULT_SIGMA = 20261203
KERNEL = Path(__file__).with_suffix(".cc")
ARITHMETIC = KERNEL.resolve().parents[2] / "arithmetic"


@dataclass(frozen=True)
class Layout:
    bits: int
    lanes: int

    @property
    def limbs(self):
        return (self.bits + LIMB_BITS - 1) // LIMB_BITS

    @property
    def radix(self):
        return 1 << (self.limbs * LIMB_BITS)

    @property
    def header_words(self):
        return ((self.limbs + 2 + MAX_SEGMENT + 31) // 32) * 32

    @property
    def state_words(self):
        return 4 * self.limbs * self.lanes

    @property
    def input_words(self):
        return self.header_words + 5 * self.limbs * self.lanes


LAYOUTS = tuple(Layout(bits, lanes) for bits, lanes in
                ((128, 32), (256, 32), (384, 32), (512, 32), (768, 32),
                 (1024, 16), (1536, 16), (2048, 16)))
BASELINE_LAYOUT = LAYOUTS[3]
MAX_BITS = LAYOUTS[-1].bits


def select_layout(n):
    if n < 3 or n % 2 == 0 or n.bit_length() > MAX_BITS:
        raise ValueError(f"modulus must be odd and in [3, 2^{MAX_BITS})")
    return next(layout for layout in LAYOUTS if n.bit_length() <= layout.bits)


@iron.jit
def dispatch(source: In, target: Out, *, tiles: CompileTime[int], rounds: CompileTime[int],
             bits: CompileTime[int]):
    layout = next(layout for layout in LAYOUTS if layout.bits == bits)
    in_size, out_size = layout.input_words, layout.state_words
    tile_in = np.ndarray[(in_size,), np.dtype[np.int16]]
    tile_out = np.ndarray[(out_size,), np.dtype[np.int16]]
    in_words = in_size * tiles * rounds
    out_words = out_size * tiles * rounds
    host_in = np.ndarray[(in_words,), np.dtype[np.int16]]
    host_out = np.ndarray[(out_words,), np.dtype[np.int16]]
    kernel = ExternalFunction(
        "param3_ladder_512", source_file=KERNEL, arg_types=[tile_in, tile_out],
        include_dirs=[cxx_header_path(), ARITHMETIC],
        compile_flags=[f"-DXDNA_MONT_LIMBS={layout.limbs}", f"-DXDNA_MONT_LANES={layout.lanes}"],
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
        ingress = ObjectFifo(np.ndarray[(in_size * count,), np.dtype[np.int16]],
                             name=f"inputs{col}", depth=1)
        egress = ObjectFifo(np.ndarray[(out_size * count,), np.dtype[np.int16]],
                            name=f"states{col}", depth=1)
        if count == 1:
            inputs, outputs = [ingress], [egress]
        else:
            inputs = ingress.cons().split([i * in_size for i in range(count)], tile=memory,
                                          obj_types=[tile_in] * count)
            outputs = egress.prod().join([i * out_size for i in range(count)], tile=memory,
                                         obj_types=[tile_out] * count)
        for row, (src, dst) in enumerate(zip(inputs, outputs, strict=True), start=2):
            workers.append(Worker(calculate, fn_args=[src.cons(), dst.prod(), kernel], tile=Tile(col, row)))
        producers.append(ingress.prod(tile=shim))
        consumers.append(egress.cons(tile=shim))
        in_taps.append(TensorAccessPattern((1, in_words), start * rounds * in_size,
                                          [1, 1, 1, count * rounds * in_size], [0, 0, 0, 1]))
        out_taps.append(TensorAccessPattern((1, out_words), start * rounds * out_size,
                                           [1, 1, 1, count * rounds * out_size], [0, 0, 0, 1]))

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


def words(value, layout=BASELINE_LAYOUT):
    return [(value >> (i * LIMB_BITS)) & (LIMB_BASE - 1) for i in range(layout.limbs)]


def prepare(n, parameters, blocks, slots, layout):
    packets = np.zeros((blocks, layout.input_words), dtype=np.int16)
    packets[:, :layout.limbs] = words(n, layout)
    packets[:, layout.limbs] = -pow(n, -1, LIMB_BASE) % LIMB_BASE
    body = packets[:, layout.header_words:].reshape(blocks, 5, layout.limbs, layout.lanes)
    radix = layout.radix
    for slot, a24 in zip(slots, parameters, strict=True):
        block, lane = divmod(slot, layout.lanes)
        # The fixed PARAM3 start is P=(2:1), 2P=(9:64a24+8).
        body[block, :, :, lane] = [words(value * radix % n, layout) for value in (a24, 2, 1, 9, 64 * a24 + 8)]
    return packets


def lane_states(output, layout=BASELINE_LAYOUT):
    states = output.reshape(-1, 4, layout.limbs, layout.lanes)
    return states.transpose(0, 3, 1, 2).reshape(-1, 4, layout.limbs)


def decode(output, n, slots, layout=BASELINE_LAYOUT, final_only=False):
    states = lane_states(output, layout)
    if np.any(states < 0) or np.any(states >= LIMB_BASE):
        raise ValueError("NPU returned a noncanonical radix digit")
    padding = np.ones(len(states), dtype=bool)
    padding[slots] = False
    if np.any(states[padding]):
        raise ValueError("NPU returned a nonzero padded lane")
    inverse = pow(layout.radix, -1, n)
    decoded = []
    for state in states[slots]:
        residues = [sum(int(word) << (j * LIMB_BITS) for j, word in enumerate(row))
                    for row in (state[:2] if final_only else state)]
        if any(value >= n for value in residues):
            raise ValueError("NPU returned a noncanonical Montgomery residue")
        values = tuple(value * inverse % n for value in residues)
        decoded.append(values if final_only else (values[:2], values[2:]))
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
        if degenerate(a24, n):
            raise ValueError(f"degenerate PARAM3 sigma={sigma+i} for this modulus")
    return parameters


def degenerate(a24, n):
    return a24 in (0, 1) or (8 * a24 + 1) % n == 0


class Stage1Batch:
    def __init__(self, n, parameters, tiles, curves_per_tile=None):
        batch = len(parameters)
        self.layout = select_layout(n)
        lanes = self.layout.lanes
        if curves_per_tile is None:
            self.rounds = (batch + tiles * lanes - 1) // (tiles * lanes)
            self.slots = np.arange(batch)
        else:
            if not 0 < batch <= tiles * curves_per_tile:
                raise ValueError("batch exceeds uniform tile capacity")
            self.rounds = (curves_per_tile + lanes - 1) // lanes
            # A final partial round has the same lane count on each tile.
            active = np.minimum(lanes, curves_per_tile - lanes * np.arange(self.rounds))
            lane_counts = np.concatenate([np.repeat(active, min(TILES_PER_COLUMN, tiles - start))
                                          for start in range(0, tiles, TILES_PER_COLUMN)])
            self.slots = np.flatnonzero((np.arange(lanes) < lane_counts[:, None]).ravel())[:batch]
        self.tiles = tiles
        self.blocks = self.rounds * tiles
        self.initial = prepare(n, parameters, self.blocks, self.slots, self.layout)
        self.source = iron.zeros(self.blocks * self.layout.input_words, dtype=np.int16, device="npu")
        self.target = iron.zeros(self.blocks * self.layout.state_words, dtype=np.int16, device="npu")

    def advance(self, segments, check=None):
        layout = self.layout
        packets = self.source.numpy_view().reshape(self.blocks, layout.input_words)
        np.copyto(packets, self.initial)
        start = perf_counter_ns()
        for index, segment in enumerate(segments):
            if index:
                packets = self.source.numpy_view().reshape(self.blocks, layout.input_words)
                packets[:, -layout.state_words:] = self.target.numpy().reshape(self.blocks, layout.state_words)
            packets[:, layout.limbs + 1] = len(segment)
            packets[:, layout.limbs + 2:layout.limbs + 2 + len(segment)] = segment
            dispatch(self.source, self.target, tiles=self.tiles, rounds=self.rounds, bits=layout.bits)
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
                          batch=batch, padded_batch=device.blocks * device.layout.lanes, tiles=tiles,
                          width=device.layout.bits, lanes=device.layout.lanes,
                          columns=(tiles + TILES_PER_COLUMN - 1) // TILES_PER_COLUMN,
                          curves_per_tile=curves_per_tile, ladder_bits=ladder_bits, segment_bits=segment_bits)),
          flush=True)

    stop = 0
    def check_segment(index, output):
        nonlocal stop
        segment = segments[index]
        stop += len(segment)
        cpu_segment(points, parameters, n, segment)
        verify_points(decode(output, n, device.slots, device.layout), points, sigma, stop)
        print(json.dumps(dict(checked_coordinates=batch * 4, stop_bit=stop)), flush=True)

    device.advance(segments, check_segment)
    actual = decode(device.target.numpy(), n, device.slots, device.layout)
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
        verify_points(decode(device.target.numpy(), n, device.slots, device.layout), points, sigma, ladder_bits)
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
    parser.add_argument("--tiles", type=int, default=DEFAULT_TILES)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.tiles <= MAX_TILES:
        parser.error(f"tiles must be in 1..{MAX_TILES}")
    if args.curves_per_tile is not None and not 1 <= args.curves_per_tile <= MAX_CURVES_PER_TILE:
        parser.error(f"curves-per-tile must be in 1..{MAX_CURVES_PER_TILE}")
    if args.batch is None and args.curves_per_tile is None:
        args.curves_per_tile = DEFAULT_CURVES_PER_TILE
    batch = args.tiles * args.curves_per_tile if args.curves_per_tile is not None else args.batch
    try:
        select_layout(args.modulus)
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= batch <= args.tiles * MAX_CURVES_PER_TILE or not 1 <= args.sigma <= (1 << 32) - batch:
        parser.error("require 1..256 curves per tile and consecutive nonzero uint32 sigma values")
    if not 2 <= args.b1 <= 10000 or not 1 <= args.segment_bits <= MAX_SEGMENT or args.samples < 0:
        parser.error("require B1 2..10000, segment-bits 1..128 and nonnegative samples")
    if iron.get_current_device() is None:
        raise RuntimeError("IRON did not find an attached NPU")
    run(args.modulus, args.sigma, batch, args.b1, args.segment_bits, args.tiles, args.samples, args.curves_per_tile)


if __name__ == "__main__":
    main()
