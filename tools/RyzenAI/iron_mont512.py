#!/usr/bin/env python3
"""512-bit Montgomery multiplication on a Strix (AIE2P) compute tile."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter

import aie.iron as iron
import numpy as np
from aie.iron import (
    CompileTime,
    ExternalFunction,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    Worker,
)
from aie.iron.device import NPU2Col1
from aie.utils.config import cxx_header_path


BITS = 512
INPUT_LIMIT = 1 << BITS
DEFAULT_MODULUS = INPUT_LIMIT - 1
XDNA_ARITHMETIC = Path(__file__).resolve().parents[2] / "src" / "xdna" / "arithmetic"


@dataclass(frozen=True)
class Layout:
    source: str
    symbol: str
    limb_bits: int
    lanes: int
    dtype: type

    @property
    def limbs(self):
        return (BITS + self.limb_bits - 1) // self.limb_bits

    @property
    def header_words(self):
        return 128 // np.dtype(self.dtype).itemsize

    def blocks(self, count):
        return (count + self.lanes - 1) // self.lanes

    def words(self, value):
        mask = (1 << self.limb_bits) - 1
        return [(value >> (i * self.limb_bits)) & mask for i in range(self.limbs)]


LAYOUTS = {
    "scalar32": Layout("iron_mont512.cc", "montgomery_512", 32, 1, np.uint32),
    "simd15": Layout("iron_mont512_simd.cc", "montgomery_512_simd", 15, 32, np.int16),
}


@iron.jit
def dispatch(source: In, result: Out, *, variant: CompileTime[str], blocks: CompileTime[int]):
    layout = LAYOUTS[variant]
    output_words = blocks * layout.lanes * layout.limbs
    input_type = np.ndarray[(layout.header_words + 2 * output_words,), np.dtype[layout.dtype]]
    output_type = np.ndarray[(output_words,), np.dtype[layout.dtype]]
    inbox = ObjectFifo(input_type, name="operands")
    outbox = ObjectFifo(output_type, name="residues")
    kernel = ExternalFunction(
        layout.symbol,
        source_file=Path(__file__).with_name(layout.source),
        arg_types=[input_type, output_type],
        include_dirs=[cxx_header_path(), XDNA_ARITHMETIC],
    )

    def calculate(operands, residues, multiply):
        src = operands.acquire(1)
        dst = residues.acquire(1)
        multiply(src, dst)
        operands.release(1)
        residues.release(1)

    worker = Worker(calculate, fn_args=[inbox.cons(), outbox.prod(), kernel])

    def transfer(host_in, host_out, producer, consumer):
        producer.fill(host_in)
        consumer.drain(host_out, wait=True)

    runtime = Runtime(transfer, [input_type, output_type, inbox.prod(), outbox.cons()])
    return Program(NPU2Col1(), runtime, workers=[worker]).resolve_program()


def case_batches(modulus, count, seed):
    """Cover edge cases and at least two full batches with one seed."""
    rng = Random(seed)
    high = modulus - 1
    small_boundary = min((1 << 15) - 1, high)
    large_boundary = min((1 << 32) - 1, high)
    cases = [
        (0, high), (high, 0), (1, 1), (high, high), (high, high - 1), (1, high),
        (small_boundary, high), (high, small_boundary),
        (large_boundary, high), (high, large_boundary),
    ]
    for offset in range(0, max(2 * count, len(cases)), count):
        pairs = cases[offset:offset + count]
        pairs.extend((rng.randrange(modulus), rng.randrange(modulus)) for _ in range(count - len(pairs)))
        yield pairs


def pack(layout, pairs, modulus, steps):
    blocks = layout.blocks(len(pairs))
    radix = 1 << layout.limb_bits
    inverse = -pow(modulus, -1, radix) % radix
    words = np.zeros(layout.header_words + 2 * blocks * layout.limbs * layout.lanes, dtype=layout.dtype)
    words[:layout.limbs] = layout.words(modulus)
    words[layout.limbs:layout.limbs + 3] = inverse, steps, blocks
    operands = words[layout.header_words:].reshape(blocks, 2, layout.limbs, layout.lanes)
    for index, (a, b) in enumerate(pairs):
        block, lane = divmod(index, layout.lanes)
        operands[block, :, :, lane] = layout.words(a), layout.words(b)
    return words


def verify(layout, result, pairs, modulus, steps):
    values = result.numpy().reshape(-1, layout.limbs, layout.lanes)
    limb_limit = 1 << layout.limb_bits
    if np.any(values < 0) or np.any(values >= limb_limit):
        raise ValueError("NPU returned a word outside the limb base")
    remaining = len(pairs) % layout.lanes
    if remaining and np.any(values[-1, :, remaining:]):
        raise ValueError("NPU returned a nonzero padded lane")
    radix_inverse = pow(1 << (layout.limbs * layout.limb_bits), -1, modulus)
    for index, (a, b) in enumerate(pairs):
        block, lane = divmod(index, layout.lanes)
        row = values[block, :, lane]
        actual = sum(int(word) << (layout.limb_bits * i) for i, word in enumerate(row))
        expected = a * pow(b * radix_inverse % modulus, steps, modulus) % modulus
        if actual != expected:
            raise ValueError(
                f"instance {index}, modulus {modulus:#x}, a={a:#x}, b={b:#x}, steps={steps}: "
                f"got {actual:#x}, expected {expected:#x}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=LAYOUTS, default="scalar32")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1, help="dependent products per instance per submit")
    parser.add_argument("--samples", type=int, default=0, help="warm timing samples after correctness checks")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--modulus", type=lambda text: int(text, 0), default=DEFAULT_MODULUS)
    args = parser.parse_args()
    if not 1 <= args.batch <= 128 or not 1 <= args.steps <= 256 or args.samples < 0:
        parser.error("require batch 1..128, steps 1..256 and nonnegative samples")
    if not 3 <= args.modulus < INPUT_LIMIT or args.modulus % 2 == 0:
        parser.error("modulus must be an odd integer in [3, 2^512)")

    device = iron.get_current_device()
    if device is None:
        raise RuntimeError("IRON did not find an attached NPU")
    layout = LAYOUTS[args.kernel]
    blocks = layout.blocks(args.batch)
    print(f"device={device} partition=NPU2Col1 workers=1 kernel={args.kernel} "
          f"batch={args.batch} padded={blocks * layout.lanes} steps={args.steps} seed={args.seed}", flush=True)
    print(f"timing_modulus={args.modulus:#x}")
    result = iron.zeros(blocks * layout.lanes * layout.limbs, dtype=layout.dtype, device="npu")
    moduli = dict.fromkeys((args.modulus, (INPUT_LIMIT >> 1) + 1, 9))
    checked = 0
    for modulus in moduli:
        for pairs in case_batches(modulus, args.batch, args.seed):
            source = iron.tensor(pack(layout, pairs, modulus, args.steps), device="npu")
            dispatch(source, result, variant=args.kernel, blocks=blocks)
            verify(layout, result, pairs, modulus, args.steps)
            checked += len(pairs)
    print(f"PASS: {checked} results across {len(moduli)} odd moduli")

    if args.samples:
        pairs = list(case_batches(args.modulus, args.batch, args.seed))[-1]
        source = iron.tensor(pack(layout, pairs, args.modulus, args.steps), device="npu")
        dispatch(source, result, variant=args.kernel, blocks=blocks)
        durations = []
        for _ in range(args.samples):
            start = perf_counter()
            dispatch(source, result, variant=args.kernel, blocks=blocks)
            durations.append(perf_counter() - start)
        verify(layout, result, pairs, args.modulus, args.steps)
        p50 = median(durations)
        p95 = quantiles(durations, n=100, method="inclusive")[94] if args.samples > 1 else p50
        print(f"warm IRON wall, prepacked buffers, n={args.samples}: p50={p50*1e6:.1f} us "
              f"p95={p95*1e6:.1f} us, {args.batch * args.steps / p50:.0f} modmul/s at p50")


if __name__ == "__main__":
    main()
