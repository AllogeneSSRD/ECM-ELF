#!/usr/bin/env python3
"""Exact batched NTT and cyclic convolution modulo 12289 on Strix AIE2P."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import aie.iron as iron
import numpy as np
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import NPU2Col1
from aie.utils.config import cxx_header_path


MODULUS = 12289
GENERATOR = 11
LANES = 8
OPERATIONS = {"forward": 0, "inverse": 1, "convolution": 2}
KERNEL = Path(__file__).with_suffix(".cc")


@iron.jit
def dispatch(source: In, target: Out, *, log_length: CompileTime[int],
             operation: CompileTime[str], tiles: CompileTime[int], rounds: CompileTime[int]):
    block = LANES << log_length
    input_block = block * (2 if operation == "convolution" else 1)
    host_in = np.ndarray[(input_block * tiles * rounds,), np.dtype[np.int16]]
    host_out = np.ndarray[(block * tiles * rounds,), np.dtype[np.int16]]
    tile_in = np.ndarray[(input_block,), np.dtype[np.int16]]
    tile_out = np.ndarray[(block,), np.dtype[np.int16]]
    ingress = ObjectFifo(np.ndarray[(input_block * tiles,), np.dtype[np.int16]], name="inputs", depth=1)
    egress = ObjectFifo(np.ndarray[(block * tiles,), np.dtype[np.int16]], name="outputs", depth=1)

    if tiles == 1:
        inputs, outputs = [ingress], [egress]
    else:
        inputs = ingress.cons().split(
            [i * input_block for i in range(tiles)], depths=[1] * tiles, obj_types=[tile_in] * tiles
        )
        outputs = egress.prod().join(
            [i * block for i in range(tiles)], depths=[1] * tiles, obj_types=[tile_out] * tiles
        )

    kernel = ExternalFunction(
        "ntt_12289", source_file=KERNEL, arg_types=[tile_in, tile_out],
        include_dirs=[cxx_header_path()],
        compile_flags=[f"-DNTT_LOG_LENGTH={log_length}", f"-DNTT_OPERATION={OPERATIONS[operation]}"],
    )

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
    return Program(NPU2Col1(), runtime, workers=workers).resolve_program()


def make_inputs(operation, batch, length, seed):
    """Use fixed patterns and deterministic random inputs, kept canonical modulo q."""
    count = 2 if operation == "convolution" else 1
    values = np.random.default_rng(seed).integers(0, MODULUS, (batch, count, length), dtype=np.int16)
    if operation == "convolution":
        # Odd rows are zero-padded for linear convolution. Even rows exercise wraparound.
        values[1::2, :, length // 2:] = 0
    if batch >= 4:
        values[0, 0] = 0
        values[1, 0] = 0
        values[1, 0, 1] = MODULUS - 1
        values[2, 0] = MODULUS - 1
        if operation == "convolution":
            values[2, 1] = MODULUS - 1
        values[3, :, :length // 2] = MODULUS - 1
    return values


def cpu_reference(operation, values):
    """Direct DFT and linear convolution oracles, independent of the tile butterflies."""
    length = values.shape[-1]
    values = values.astype(np.int64)
    if operation == "convolution":
        expected = []
        for a, b in values:
            row = np.convolve(a, b)
            row[:length - 1] += row[length:]
            expected.append(row[:length] % MODULUS)
        return np.asarray(expected)

    root = pow(GENERATOR, (MODULUS - 1) // length, MODULUS)
    if operation == "inverse":
        root = pow(root, -1, MODULUS)
    powers = np.fromiter((pow(root, k, MODULUS) for k in range(length)), np.int64, count=length)
    index = np.arange(length, dtype=np.int64)
    dft = powers[index[:, None] * index[None, :] % length]
    expected = (values[:, 0] @ dft) % MODULUS
    if operation == "inverse":
        expected = expected * pow(length, -1, MODULUS) % MODULUS
    return expected


def pack(values, tiles, rounds):
    batch, operands, length = values.shape
    padded = np.zeros((rounds * tiles * LANES, operands, length), dtype=np.int16)
    padded[:batch] = values
    return padded.reshape(rounds, tiles, LANES, operands, length).transpose(0, 1, 3, 4, 2).flatten()


def verify(result, expected, tiles, rounds):
    batch, length = expected.shape
    actual = result.numpy().reshape(rounds, tiles, length, LANES).transpose(0, 1, 3, 2).reshape(-1, length)
    mismatch = np.argwhere(actual[:batch] != expected)
    if mismatch.size:
        row, i = mismatch[0]
        raise ValueError(f"case {row}, coefficient {i}: got {actual[row, i]}, expected {expected[row, i]}")
    if np.any(actual[batch:]):
        raise ValueError("NPU returned a nonzero padded lane")


def run(length, operation, tiles, batch, samples, seed):
    values = make_inputs(operation, batch, length, seed)
    expected = cpu_reference(operation, values)
    rounds = (batch + tiles * LANES - 1) // (tiles * LANES)
    source = iron.tensor(pack(values, tiles, rounds), device="npu")
    result = iron.zeros(rounds * tiles * LANES * length, dtype=np.int16, device="npu")
    launch_config = dict(log_length=length.bit_length() - 1, operation=operation, tiles=tiles, rounds=rounds)
    dispatch(source, result, **launch_config)
    verify(result, expected, tiles, rounds)

    record = dict(length=length, operation=operation, tiles=tiles, batch=batch,
                  padded_batch=rounds * tiles * LANES, seed=seed, checked=batch * length)
    if samples:
        for _ in range(5):
            dispatch(source, result, **launch_config)
        times_ns = []
        for _ in range(samples):
            start = perf_counter_ns()
            dispatch(source, result, **launch_config)
            times_ns.append(perf_counter_ns() - start)
        verify(result, expected, tiles, rounds)
        p50 = median(times_ns)
        p95 = quantiles(times_ns, n=100, method="inclusive")[94] if samples > 1 else p50
        record.update(p50_us=p50 / 1000, p95_us=p95 / 1000,
                      operations_per_second=batch * 1e9 / p50, times_ns=times_ns)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=(256, 512, 1024), required=True)
    parser.add_argument("--operation", choices=(*OPERATIONS, "all"), default="all")
    parser.add_argument("--tiles", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--batch", type=int, default=64, help="independent transforms or operand pairs")
    parser.add_argument("--samples", type=int, default=0, help="warm synchronous dispatch samples")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if not 1 <= args.batch <= 256 or args.samples < 0 or args.seed < 0:
        parser.error("require batch 1..256 and nonnegative samples and seed")
    if iron.get_current_device() is None:
        raise RuntimeError("IRON did not find an attached NPU")

    operations = OPERATIONS if args.operation == "all" else (args.operation,)
    for operation in operations:
        run(args.length, operation, args.tiles, args.batch, args.samples, args.seed)


if __name__ == "__main__":
    main()
