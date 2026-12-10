#!/usr/bin/env python3
"""Batched NTT and exact unsigned multiplication on Strix AIE2P."""

import argparse
import json
from math import prod
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import aie.iron as iron
import numpy as np
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.dialects.aie import WireBundle
from aie.iron.device import NPU2Col1
from aie.utils.config import cxx_header_path
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent, PortEvent


MODULUS = 12289
GENERATORS = {12289: 11, 15361: 7, 13313: 3, 18433: 5, 40961: 3, 2013265921: 31,
              65537: 3, 536903681: 7, 1509359617: 7, 1727594497: 11}
LEGACY_CRT = (12289, 15361, 13313)
LENGTHS = (32, 64, 128, 256, 512, 768, 1024, 2048, 4096, 8192)
OPERATIONS = {"forward": 0, "inverse": 1, "convolution": 2, "square": 3}
FUSED_LADDER = "fused_ladder"
MIXED_PRODUCTS = "mixed_products"
COPY32 = "copy32"
MUL32 = "mul32"
SEGMENT_LADDER = "segment_ladder"
SEGMENT_COMMON = "segment_common"
KERNEL_OPERATIONS = {**OPERATIONS, FUSED_LADDER: 4, MIXED_PRODUCTS: 5, COPY32: 6, MUL32: 7,
                     SEGMENT_LADDER: 8, SEGMENT_COMMON: 9}
KERNEL = Path(__file__).with_suffix(".cc")


def residue_type(modulus):
    if modulus < 1 << 15:
        return np.int16
    if modulus < 1 << 16:
        return np.uint16
    return np.uint32


def supported_length(length, modulus):
    return (modulus - 1) % length == 0 and length * np.dtype(residue_type(modulus)).itemsize <= 16384


def ntt_kernel(entry, operation, length, modulus, lanes, tile_in, tile_out, *,
               trace=False, dense=False, pfa=False, natural_crt=False, trace_region=0, segment_ntt="standard"):
    arg_types = [tile_in, tile_out]
    if operation in (SEGMENT_LADDER, SEGMENT_COMMON):
        arg_types.append(np.int32)
    return ExternalFunction(
        entry, source_file=KERNEL, arg_types=arg_types, include_dirs=[cxx_header_path()],
        compile_flags=[f"-DNTT_LENGTH={length}", f"-DNTT_OPERATION={KERNEL_OPERATIONS[operation]}",
                       f"-DNTT_MODULUS={modulus}", f"-DNTT_GENERATOR={GENERATORS[modulus]}",
                       f"-DNTT_LANES={lanes}", f"-DNTT_ENTRY={entry}", f"-DNTT_TRACE={int(trace)}",
                       f"-DNTT_DENSE={int(dense)}", *(["-DNTT_GOOD_THOMAS=1"] if pfa else []),
                       *(["-DNTT_SEGMENT_NATURAL=1"] if natural_crt else []),
                       *([f"-DNTT_TRACE_REGION={trace_region}"] if trace_region else []),
                       *(["-DNTT_RADIX4=1"] if "radix4" in segment_ntt else []),
                       *(["-DNTT_VECTOR_WEIGHT=1"] if "vector-weight" in segment_ntt else []),
                       *(["-DNTT_DENSE_PLANES=1"] if "-dense" in segment_ntt else []),
                       *(["-DNTT_SHOUP_ROOTS=1"] if segment_ntt.endswith("-shoup") else [])],
    )


@iron.jit
def dispatch(source: In, target: Out, *, length: CompileTime[int],
             operation: CompileTime[str], tiles: CompileTime[int], rounds: CompileTime[int],
             modulus: CompileTime[int], lanes: CompileTime[int],
             dense: CompileTime[bool] = False,
             trace_config: CompileTime[TraceConfig | None] = None):
    block = lanes * length
    fused = operation == FUSED_LADDER
    input_block = block * (4 if fused else 2 if operation in ("convolution", MIXED_PRODUCTS, MUL32) else 1)
    output_block = block * (4 if fused else 1)
    dtype = np.dtype[residue_type(modulus)]
    host_in = np.ndarray[(input_block * tiles * rounds,), dtype]
    host_out = np.ndarray[(output_block * tiles * rounds,), dtype]
    tile_in = np.ndarray[(input_block,), dtype]
    tile_out = np.ndarray[(output_block,), dtype]
    ingress = ObjectFifo(np.ndarray[(input_block * tiles,), dtype], name="inputs", depth=1)
    egress = ObjectFifo(np.ndarray[(output_block * tiles,), dtype], name="outputs", depth=1)

    if tiles == 1:
        inputs, outputs = [ingress], [egress]
    else:
        inputs = ingress.cons().split(
            [i * input_block for i in range(tiles)], depths=[1] * tiles, obj_types=[tile_in] * tiles
        )
        outputs = egress.prod().join(
            [i * output_block for i in range(tiles)], depths=[1] * tiles, obj_types=[tile_out] * tiles
        )

    kernel = ntt_kernel("ntt_prime", operation, length, modulus, lanes, tile_in, tile_out,
                        trace=trace_config is not None, dense=dense)

    def compute(inbox, outbox, transform):
        src = inbox.acquire(1)
        dst = outbox.acquire(1)
        transform(src, dst)
        inbox.release(1)
        outbox.release(1)

    workers = [Worker(compute, fn_args=[src.cons(), dst.prod(), kernel])
               for src, dst in zip(inputs, outputs, strict=True)]

    def transfer(src, dst, producer, consumer):
        producer.fill(src)
        consumer.drain(dst, wait=True)

    runtime = Runtime(transfer, [host_in, host_out, ingress.prod(), egress.cons()])
    program = Program(NPU2Col1(), runtime, workers=workers)
    if trace_config is not None:
        program.enable_trace(trace_config.trace_size, workers=workers,
                             coretile_events=[
                                 CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1,
                                 PortEvent(CoreEvent.PORT_RUNNING_0, WireBundle.DMA, 0, True),
                                 PortEvent(CoreEvent.PORT_RUNNING_1, WireBundle.DMA, 0, False),
                             ])
    return program.resolve_program()


def make_inputs(operation, batch, length, seed, modulus):
    """Use fixed patterns and deterministic random inputs, kept canonical modulo q."""
    count = 2 if operation == "convolution" else 1
    values = np.random.default_rng(seed).integers(0, modulus, (batch, count, length), dtype=residue_type(modulus))
    if operation in ("convolution", "square"):
        # Odd rows are zero-padded for linear convolution. Even rows exercise wraparound.
        values[1::2, :, length // 2:] = 0
    if batch >= 4:
        values[0, 0] = 0
        values[1, 0] = 0
        values[1, 0, 1] = modulus - 1
        values[2, 0] = modulus - 1
        if operation == "convolution":
            values[2, 1] = modulus - 1
        values[3, :, :length // 2] = modulus - 1
    return values


def cpu_reference(operation, values, modulus):
    """Direct DFT and linear convolution oracles, independent of the tile butterflies."""
    length = values.shape[-1]
    values = values.astype(np.int64)
    # For the 31-bit prime, split one input of each dot product so the full sum fits in int64.
    split = length * (modulus - 1) ** 2 > np.iinfo(np.int64).max
    low = values[:, 0] & 0xffff if split else values[:, 0]
    high = values[:, 0] >> 16 if split else None
    if operation in ("convolution", "square"):
        def cyclic(a, b):
            row = np.convolve(a, b)
            row[:length - 1] += row[length:]
            return row[:length] % modulus

        rhs = values[:, -1]
        expected = np.asarray([cyclic(a, b) for a, b in zip(low, rhs, strict=True)])
        if split:
            upper = np.asarray([cyclic(a, b) for a, b in zip(high, rhs, strict=True)])
            expected = (expected + (upper << 16)) % modulus
        return expected

    root = pow(GENERATORS[modulus], (modulus - 1) // length, modulus)
    if operation == "inverse":
        root = pow(root, -1, modulus)
    powers = np.fromiter((pow(root, k, modulus) for k in range(length)), np.int64, count=length)
    index = np.arange(length, dtype=np.int64)
    expected = np.empty((len(values), length), dtype=np.int64)
    for start in range(0, length, 256):
        span = slice(start, start + 256)
        dft = powers[index[:, None] * index[None, span] % length]
        block = low @ dft % modulus
        if split:
            block = (block + ((high @ dft % modulus) << 16)) % modulus
        expected[:, span] = block
    if operation == "inverse":
        expected = expected * pow(length, -1, modulus) % modulus
    return expected


def pack(values, tiles, rounds, lanes):
    batch, operands, length = values.shape
    padded = np.zeros((rounds * tiles * lanes, operands, length), dtype=values.dtype)
    padded[:batch] = values
    return padded.reshape(rounds, tiles, lanes, operands, length).transpose(0, 1, 3, 4, 2).flatten()


def unpack(result, batch, length, tiles, rounds, lanes, outputs):
    actual = (result.numpy().reshape(rounds, tiles, outputs, length, lanes)
              .transpose(0, 1, 4, 2, 3).reshape(-1, outputs, length))
    if np.any(actual[batch:]):
        raise ValueError("NPU returned a nonzero padded lane")
    return actual[:batch, 0] if outputs == 1 else actual[:batch]


def verify(actual, expected):
    mismatch = np.argwhere(actual != expected)
    if mismatch.size:
        row, i = mismatch[0]
        raise ValueError(f"case {row}, coefficient {i}: got {actual[row, i]}, expected {expected[row, i]}")


class TileBatch:
    def __init__(self, values, operation, tiles, modulus, *, simd32=False, dense=False):
        self.batch, _, self.length = values.shape
        self.tiles = tiles
        dtype = residue_type(modulus)
        self.outputs = 4 if operation == FUSED_LADDER else 1
        plane_lanes = 16384 // (self.length * np.dtype(dtype).itemsize)
        self.lanes = min(8, 1 << (plane_lanes.bit_length() - 1)) if dtype != np.uint32 or simd32 else 1
        if self.outputs == 4:
            self.lanes = min(self.lanes, 2)
        self.rounds = (self.batch + tiles * self.lanes - 1) // (tiles * self.lanes)
        self.padded_batch = self.rounds * tiles * self.lanes
        self.source = iron.tensor(pack(values, tiles, self.rounds, self.lanes), device="npu")
        self.target = iron.zeros(self.padded_batch * self.outputs * self.length, dtype=dtype, device="npu")
        self.config = dict(length=self.length, operation=operation,
                           tiles=tiles, rounds=self.rounds, modulus=modulus, lanes=self.lanes, dense=dense)

    def launch(self, trace_config=None):
        dispatch(self.source, self.target, **self.config, trace_config=trace_config)

    def set_values(self, values):
        np.copyto(self.source.numpy_view(), pack(values, self.tiles, self.rounds, self.lanes))

    def result(self):
        return unpack(self.target, self.batch, self.length, self.tiles, self.rounds, self.lanes, self.outputs)


def measure(launch, collect, validate, samples, record, *, time_collection=False):
    launch()
    validate(collect())
    if samples:
        for _ in range(5):
            launch()
        times_ns = []
        total_times_ns = []
        for _ in range(samples):
            start = perf_counter_ns()
            launch()
            times_ns.append(perf_counter_ns() - start)
            if time_collection:
                result = collect()
                total_times_ns.append(perf_counter_ns() - start)
        validate(result if time_collection else collect())
        p50 = median(times_ns)
        p95 = quantiles(times_ns, n=100, method="inclusive")[94] if samples > 1 else p50
        record.update(p50_us=p50 / 1000, p95_us=p95 / 1000,
                      operations_per_second=record["batch"] * 1e9 / p50, times_ns=times_ns)
        if total_times_ns:
            record.update(total_p50_us=median(total_times_ns) / 1000, total_times_ns=total_times_ns)
    print(json.dumps(record), flush=True)


def run(length, operation, tiles, batch, samples, seed, modulus, *, simd32=False):
    values = make_inputs(operation, batch, length, seed, modulus)
    expected = cpu_reference(operation, values, modulus)
    device = TileBatch(values, operation, tiles, modulus, simd32=simd32)
    record = dict(length=length, operation=operation, modulus=modulus, tiles=tiles, lanes=device.lanes,
                  batch=batch, padded_batch=device.padded_batch, seed=seed, checked=batch * length)
    measure(device.launch, device.result, lambda actual: verify(actual, expected), samples, record)


def integer_capacity(length, moduli):
    """Return the best fixed radix and the guaranteed equal-input width."""
    modulus = prod(moduli)
    return max((digits * min((length + 1) // 2, (modulus - 1) // ((1 << digits) - 1) ** 2), digits)
               for digits in range(1, modulus.bit_length()))


def run_integer_product(length, tiles, batch, samples, seed, moduli, bits, *, simd32=False):
    max_bits, digit_bits = integer_capacity(length, moduli)
    bits = max_bits if bits is None else bits
    if not 1 <= bits <= max_bits:
        raise ValueError(f"for length {length} and moduli {moduli}, unsigned input width must be 1..{max_bits}")
    count = (bits + digit_bits - 1) // digit_bits
    mask = (1 << digit_bits) - 1
    rng = Random(seed)
    maximum = (1 << bits) - 1
    pairs = [(maximum, maximum), (0, maximum), (1, maximum)][:batch]
    pairs += [(rng.getrandbits(bits), rng.getrandbits(bits)) for _ in range(batch - len(pairs))]
    values = np.zeros((batch, 2, length), dtype=np.int64)
    for i, pair in enumerate(pairs):
        for operand, value in enumerate(pair):
            for j in range(count):
                values[i, operand, j] = (value >> (j * digit_bits)) & mask
    devices = [TileBatch((values % p).astype(residue_type(p)), "convolution", tiles, p, simd32=simd32) for p in moduli]

    def launch():
        for device in devices:
            device.launch()

    def reconstruct():
        residues = [device.result().astype(np.int64) for device in devices]
        for residue, p in zip(residues, moduli, strict=True):
            if np.any((residue < 0) | (residue >= p)):
                raise ValueError(f"modulo {p}: noncanonical residue")
        coefficients = residues[0]
        combined_modulus = moduli[0]
        for residue, p in zip(residues[1:], moduli[1:], strict=True):
            correction = (residue - coefficients % p) * pow(combined_modulus, -1, p) % p
            coefficients = coefficients + combined_modulus * correction
            combined_modulus *= p
        if np.any(coefficients[:, 2 * count - 1:]):
            raise ValueError("nonzero coefficients beyond the linear convolution")
        products = []
        for row in coefficients:
            actual = 0
            for coefficient in reversed(row[:2 * count - 1]):
                actual = (actual << digit_bits) + int(coefficient)
            products.append(actual)
        return products

    def validate(products):
        for i, (actual, (a, b)) in enumerate(zip(products, pairs, strict=True)):
            if actual != a * b:
                raise ValueError(f"case {i}: exact integer product differs from the CPU reference")

    record = dict(length=length, operation="integer_product", moduli=moduli, tiles=tiles, lanes=devices[0].lanes,
                  batch=batch, padded_batch=devices[0].padded_batch, seed=seed, checked=batch,
                  bits=bits, max_bits=max_bits, digit_bits=digit_bits, digit_count=count)
    measure(launch, reconstruct, validate, samples, record, time_collection=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=LENGTHS, required=True)
    parser.add_argument("--operation", choices=(*OPERATIONS, "all", "integer_product"), default="all")
    field = parser.add_mutually_exclusive_group()
    field.add_argument("--modulus", type=int, choices=GENERATORS, default=MODULUS)
    field.add_argument("--crt", type=int, nargs="?", const=2, choices=(2, 3),
                       help="use two or three of the original primes for an exact integer product")
    field.add_argument("--crt-moduli", type=int, nargs="+", choices=GENERATORS,
                       help="choose the primes for an exact integer product")
    parser.add_argument("--bits", type=int, help="unsigned input width for integer_product, default is the guaranteed maximum")
    parser.add_argument("--simd32", action="store_true", help="use vectorized 31-bit-field butterflies")
    parser.add_argument("--tiles", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--batch", type=int, default=64, help="independent transforms or operand pairs")
    parser.add_argument("--samples", type=int, default=0, help="warm synchronous dispatch samples")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if not 1 <= args.batch <= 256 or args.samples < 0 or args.seed < 0:
        parser.error("require batch 1..256 and nonnegative samples and seed")
    if args.operation != "integer_product" and (args.crt or args.crt_moduli or args.bits is not None):
        parser.error("--crt, --crt-moduli and --bits require integer_product")
    moduli = tuple(args.crt_moduli) if args.crt_moduli else LEGACY_CRT[:args.crt] if args.crt else (args.modulus,)
    if len(set(moduli)) != len(moduli) or prod(moduli) > np.iinfo(np.int64).max:
        parser.error("CRT requires distinct primes and a product that fits in signed 64 bits")
    if any(not supported_length(args.length, p) for p in moduli):
        parser.error(f"length {args.length} requires a root and must fit one tile's buffers for every modulus {moduli}")
    if args.simd32 and (not any(p >= 1 << 16 for p in moduli) or args.length > 2048):
        parser.error("--simd32 requires a 32-bit storage modulus and length at most 2048")
    if args.bits is not None:
        max_bits, _ = integer_capacity(args.length, moduli)
        if not 1 <= args.bits <= max_bits:
            parser.error(f"--bits must be 1..{max_bits} for the selected length and moduli")
    if iron.get_current_device() is None:
        raise RuntimeError("IRON did not find an attached NPU")

    if args.operation == "integer_product":
        run_integer_product(args.length, args.tiles, args.batch, args.samples, args.seed, moduli, args.bits,
                            simd32=args.simd32)
        return
    operations = ("forward", "inverse", "convolution") if args.operation == "all" else (args.operation,)
    for operation in operations:
        run(args.length, operation, args.tiles, args.batch, args.samples, args.seed, args.modulus, simd32=args.simd32)


if __name__ == "__main__":
    main()
