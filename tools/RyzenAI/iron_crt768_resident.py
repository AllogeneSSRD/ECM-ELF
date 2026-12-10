"""Run both CRT768 domains and exact Mersenne reconstruction in one NPU graph."""

from pathlib import Path

import aie.iron as iron
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import Tile, from_name
from aie.iron.runtime.taskgroup import TaskGroup

from iron_ntt12289 import FUSED_LADDER, ntt_kernel, pack


LENGTH = 768
MODULI = (1509359617, 1727594497)
RECONSTRUCTION = Path(__file__).with_name("iron_crt768_reconstruct.cc")


@iron.jit
def dispatch_crt768(source: In, target: Out, *, operation: CompileTime[str],
                    lanes: CompileTime[int], rounds: CompileTime[int],
                    exponent: CompileTime[int], bound: CompileTime[int], columns: CompileTime[int]):
    fused = operation == FUSED_LADDER
    planes = 4 if fused else 1
    input_block = (4 if fused else 2) * LENGTH * lanes
    coefficient_block = planes * LENGTH * lanes
    output_block = planes * lanes * (((exponent + 31) // 32 + 4) & ~3)
    dtype = np.dtype[np.uint32]
    vector_in = np.ndarray[(input_block,), dtype]
    vector_out = np.ndarray[(coefficient_block,), dtype]
    words_out = np.ndarray[(output_block,), dtype]
    column_in, column_out = 2 * input_block * rounds, output_block * rounds
    host_in = np.ndarray[(column_in * columns,), dtype]
    host_out = np.ndarray[(column_out * columns,), dtype]
    ntts = [ntt_kernel(f"ntt_domain_{i}", operation, LENGTH, q, lanes, vector_in, vector_out, dense=True)
            for i, q in enumerate(MODULI)]
    reconstruct = ExternalFunction(
        "crt768_reconstruct", source_file=RECONSTRUCTION, arg_types=[vector_out, vector_out, words_out],
        compile_flags=[f"-DCRT_EXPONENT={exponent}", f"-DCRT_LANES={lanes}",
                       f"-DCRT_PLANES={planes}", f"-DCRT_BOUND={bound}LL"],
    )

    def transform(source, target, ntt):
        operand = source.acquire(1)
        result = target.acquire(1)
        ntt(operand, result)
        source.release(1)
        target.release(1)

    def rebuild(first, second, target, recover):
        a = first.acquire(1)
        b = second.acquire(1)
        result = target.acquire(1)
        recover(a, b, result)
        first.release(1)
        second.release(1)
        target.release(1)

    workers, producers, consumers = [], [], []
    input_taps, output_taps = [], []
    for col in range(columns):
        shim, memory = Tile(col, 0), Tile(col, 1)
        ingress = ObjectFifo(np.ndarray[(2 * input_block,), dtype], name=f"weighted_inputs_{col}", depth=1)
        inputs = ingress.cons().split([0, input_block], tile=memory, obj_types=[vector_in] * 2, depths=[1] * 2)
        fields = [ObjectFifo(vector_out, name=f"ntt_output_{col}_{i}", depth=1) for i in range(2)]
        products = ObjectFifo(words_out, name=f"canonical_products_{col}", depth=1)
        field_tiles = (Tile(col, 2), Tile(col, 4))
        for src, out, ntt, tile in zip(inputs, fields, ntts, field_tiles, strict=True):
            workers.append(Worker(transform, [src.cons(), out.prod(tile=tile), ntt], tile=tile))
        workers.append(Worker(rebuild, [fields[0].cons(), fields[1].cons(), products.prod(), reconstruct],
                              tile=Tile(col, 3)))
        producers.append(ingress.prod(tile=shim))
        consumers.append(products.cons(tile=shim))
        input_taps.append(TensorAccessPattern((1, column_in * columns), col * column_in,
                                               [1, 1, 1, column_in], [0, 0, 0, 1]))
        output_taps.append(TensorAccessPattern((1, column_out * columns), col * column_out,
                                                [1, 1, 1, column_out], [0, 0, 0, 1]))

    def transfer(src, dst, inputs, outputs):
        group = TaskGroup()
        for producer, tap in zip(inputs, input_taps, strict=True):
            producer.fill(src, tap=tap, group=group)
        for consumer, tap in zip(outputs, output_taps, strict=True):
            consumer.drain(dst, tap=tap, wait=True, group=group)
        group.finish()

    runtime = Runtime(transfer, [host_in, host_out, producers, consumers])
    return Program(from_name("npu2", n_cols=columns), runtime, workers=workers).resolve_program()


class Crt768Batch:
    def __init__(self, operation, exponent, bound, batch, columns):
        self.batch = batch
        self.modulus = (1 << exponent) - 1
        self.planes = 4 if operation == FUSED_LADDER else 1
        self.lanes = 2 if self.planes == 4 else 4
        self.columns = columns
        self.rounds = (batch + self.lanes * columns - 1) // (self.lanes * columns)
        self.words = (exponent + 31) // 32
        self.stride = (self.words + 4) & ~3
        operands = 4 if self.planes == 4 else 2
        self.source = iron.zeros((columns * self.rounds * 2 * operands * LENGTH * self.lanes,),
                                 dtype=np.uint32, device="npu")
        self.target = iron.zeros((columns * self.rounds * self.lanes * self.planes * self.stride,),
                                 dtype=np.uint32, device="npu")
        self.config = dict(operation=operation, lanes=self.lanes, rounds=self.rounds,
                           exponent=exponent, bound=bound, columns=columns)

    def set_values(self, first, second):
        blocks = self.source.numpy_view().reshape(self.columns, self.rounds, 2, -1)
        for i, field in enumerate((first, second)):
            packed = pack(field, self.columns, self.rounds, self.lanes)
            blocks[:, :, i] = packed.reshape(self.rounds, self.columns, -1).transpose(1, 0, 2)

    def launch(self):
        dispatch_crt768(self.source, self.target, **self.config)

    def result(self):
        raw = (self.target.numpy().reshape(self.columns, self.rounds, self.lanes, self.planes, self.stride)
               .transpose(1, 0, 2, 3, 4).reshape(-1, self.planes, self.stride))
        if np.any(raw[..., self.words]) or np.any(raw[self.batch:]):
            raise ValueError("tile reconstruction reported an invalid coefficient or nonzero padding")
        results = [tuple(int.from_bytes(plane[:self.words].tobytes(), "little") for plane in row)
                   for row in raw[:self.batch]]
        if any(value >= self.modulus for row in results for value in row):
            raise ValueError("tile reconstruction returned a noncanonical product")
        return [row[0] for row in results] if self.planes == 1 else results
