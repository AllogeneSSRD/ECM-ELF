"""Run a PARAM3 ladder segment inside a single four-worker XDNA2 column."""

from pathlib import Path
from time import perf_counter_ns

import aie.iron as iron
import numpy as np
from aie import ir
from aie.dialects import arith
from aie.dialects.aie import WireBundle
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile, from_name
from aie.iron.runtime.taskgroup import TaskGroup
from aie.utils.config import cxx_header_path
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent, PortEvent

from iron_crt768_resident import LENGTH, MODULI, RECONSTRUCTION
from iron_ntt12289 import SEGMENT_COMMON, SEGMENT_LADDER, ntt_kernel


EXPONENT = 16384
MODULUS = (1 << EXPONENT) - 1
BOUND = 9007192812291328
SEGMENT_KERNELS = ("standard", "vector-crt", "good-thomas", "good-thomas-vector-crt")
SEGMENT_NTTS = ("standard", "radix4", "vector-weight", "radix4-vector-weight", "radix4-vector-weight-dense",
                "radix4-vector-weight-dense-shoup")
CRT_TRACE_REGIONS = 7
STATE_HEADER = 4
WORDS = EXPONENT // 32
STATE_WORDS = 4 * ((WORDS + 4) & ~3)
COORDINATOR = Path(__file__).with_suffix(".cc")


def phase_value(value):
    i32 = ir.IntegerType.get_signless(32)
    return arith.ConstantOp(i32, ir.IntegerAttr.get(i32, value)).result


def segment_rows(slots):
    return (2, 3, 4, 5) if slots == 2 else (2, 4, 3, 5)


@iron.jit
def dispatch_segment(source: In, target: Out, *, steps: CompileTime[int], curves: CompileTime[int],
                     common: CompileTime[bool] = False, slots: CompileTime[int] = 1,
                     columns: CompileTime[int] = 1, groups: CompileTime[int] = 1,
                     kernel_variant: CompileTime[str] = "standard",
                     segment_ntt: CompileTime[str] = "standard",
                     trace_region: CompileTime[int] = 0,
                     trace_row: CompileTime[int] = 0,
                     trace_config: CompileTime[TraceConfig | None] = None):
    dtype = np.dtype[np.uint32]
    field_ty = np.ndarray[(slots * 4 * LENGTH,), dtype]
    input_ty = np.ndarray[(slots * 4 * WORDS,), dtype] if common else field_ty
    state_ty = np.ndarray[(slots * STATE_WORDS,), dtype]
    batch_ty = np.ndarray[(curves * STATE_WORDS,), dtype]
    rows = segment_rows(slots)
    operation = SEGMENT_COMMON if common else SEGMENT_LADDER
    natural_crt = kernel_variant == "good-thomas-vector-crt"
    field_stack = (9216 if segment_ntt.endswith("-shoup") else 8192) if natural_crt else None
    transform = [ntt_kernel(f"segment_domain_{i}", operation, LENGTH, q, slots, input_ty, field_ty,
                            dense=True, trace=trace_row == rows[i],
                            pfa=kernel_variant == "good-thomas" or natural_crt, natural_crt=natural_crt,
                            trace_region=trace_region if trace_row == rows[i] else 0, segment_ntt=segment_ntt)
                 for i, q in enumerate(MODULI)]
    crt_flags = ["-DCRT_SEGMENT_TRACE=1"] if trace_row == rows[2] else []
    if trace_row == rows[2] and trace_region == CRT_TRACE_REGIONS:
        crt_flags.append("-DCRT_SEGMENT_TRACE_REGIONS=1")
    if kernel_variant == "vector-crt" or natural_crt:
        crt_flags.append("-DCRT_SEGMENT_VECTOR=1")
        if natural_crt:
            crt_flags.append("-DCRT_SEGMENT_UNNORMALIZED=1")
    elif kernel_variant == "good-thomas":
        crt_flags.append("-DCRT_GOOD_THOMAS=1")
    state_flags = [f"-DSEGMENT_SLOTS={slots}"]
    if common:
        state_flags.append("-DSEGMENT_COMMON=1")
    if trace_row == 5:
        state_flags.append("-DSEGMENT_TRACE=1")
    reconstruct = ExternalFunction(
        "crt768_segment_reconstruct", source_file=RECONSTRUCTION, arg_types=[field_ty, field_ty, state_ty, np.int32],
        include_dirs=[cxx_header_path()],
        compile_flags=[f"-DCRT_EXPONENT={EXPONENT}", f"-DCRT_LANES={slots}", "-DCRT_PLANES=4",
                       f"-DCRT_BOUND={BOUND}LL", "-DCRT_SEGMENT=1", *crt_flags],
    )
    prepare = ExternalFunction("crt768_segment_prepare", source_file=COORDINATOR,
                               arg_types=[state_ty, state_ty, input_ty, input_ty, np.int32],
                               include_dirs=[cxx_header_path()], compile_flags=["-DSEGMENT_PREPARE=1", *state_flags])
    update = ExternalFunction("crt768_segment_state", source_file=COORDINATOR,
                              arg_types=[state_ty, state_ty, np.int32],
                              include_dirs=[cxx_header_path()], compile_flags=state_flags)

    def field_worker(source, target, kernel):
        for _ in range_(steps):
            for phase in range(3):
                for _ in range(groups):
                    inputs = source.acquire(1)
                    output = target.acquire(1)
                    kernel(inputs, output, phase_value(phase))
                    source.release(1)
                    target.release(1)

    def recovery_worker(first, second, target, kernel):
        for _ in range_(steps):
            for phase in range(3):
                for _ in range(groups):
                    a, b = first.acquire(1), second.acquire(1)
                    output = target.acquire(1)
                    kernel(a, b, output, phase_value(phase))
                    first.release(1)
                    second.release(1)
                    target.release(1)

    def state_worker(source, target, first, second, recovered, prepare_phase, update_state):
        initial = source.acquire(1)
        state = target.acquire(1)
        update_state(state, initial, phase_value(0))
        source.release(1)
        for _ in range_(steps):
            for phase in range(3):
                previous = state if phase == 0 else recovered.acquire(1)
                a = first.acquire(1)
                b = a if common else second.acquire(1)
                prepare_phase(state, previous, a, b, phase_value(phase))
                first.release(1)
                if not common:
                    second.release(1)
                if phase:
                    recovered.release(1)
            final = recovered.acquire(1)
            update_state(state, final, phase_value(1))
            recovered.release(1)
        target.release(1)

    def interleaved_state_worker(source, target, first, recovered, prepare_phase, update_state, scratch):
        state_a = target.acquire(1)
        state_b = scratch.op
        for state in (state_a, state_b):
            initial = source.acquire(1)
            update_state(state, initial, phase_value(0))
            source.release(1)

        def submit(state, phase):
            previous = recovered.acquire(1) if phase else state
            inputs = first.acquire(1)
            prepare_phase(state, previous, inputs, inputs, phase_value(phase))
            first.release(1)
            if phase:
                recovered.release(1)

        def finish(state):
            final = recovered.acquire(1)
            update_state(state, final, phase_value(1))
            recovered.release(1)

        for state in (state_a, state_b):
            submit(state, 0)
        for _ in range_(steps - 1):
            for phase in (1, 2):
                for state in (state_a, state_b):
                    submit(state, phase)
            for state in (state_a, state_b):
                finish(state)
                submit(state, 0)
        for phase in (1, 2):
            for state in (state_a, state_b):
                submit(state, phase)
        finish(state_a)
        finish(state_b)
        target.release(1)
        output_b = target.acquire(1)
        update_state(output_b, state_b, phase_value(0))
        target.release(1)

    workers, producers, consumers, taps = [], [], [], []
    column_words = (curves // columns) * STATE_WORDS
    for col in range(columns):
        shim = Tile(col, 0)
        tiles = [Tile(col, row) for row in rows]
        source_state = ObjectFifo(state_ty, name=f"state_in_{col}", depth=1)
        target_state = ObjectFifo(state_ty, name=f"state_out_{col}", depth=1)
        if common:
            operand_fifo = ObjectFifo(input_ty, name=f"common_operands_{col}", depth=1)
            field_inputs = [operand_fifo.cons(), operand_fifo.cons()]
            first_input, second_input = operand_fifo.prod(), None
        else:
            weighted = [ObjectFifo(field_ty, name=f"weighted_{col}_{i}", depth=1) for i in range(2)]
            field_inputs = [fifo.cons() for fifo in weighted]
            first_input, second_input = (fifo.prod() for fifo in weighted)
        residues = [ObjectFifo(field_ty, name=f"residues_{col}_{i}", depth=1) for i in range(2)]
        recovery_tile = tiles[2]
        # Keep the two-slot reconstruction buffer beside the coordinator.
        products = ObjectFifo(state_ty, name=f"products_{col}", depth=1,
                              delegate_tile=recovery_tile if slots == 2 else None)
        workers.extend(Worker(field_worker, [src, out.prod(tile=tile), kernel], tile=tile, stack_size=field_stack)
                       for tile, src, out, kernel in zip(tiles[:2], field_inputs, residues, transform, strict=True))
        workers.append(Worker(recovery_worker,
                              [residues[0].cons(), residues[1].cons(), products.prod(), reconstruct],
                              tile=recovery_tile))
        if groups == 2:
            scratch = Buffer(state_ty, tile=recovery_tile, name=f"second_state_{col}")
            workers.append(Worker(interleaved_state_worker, [source_state.cons(), target_state.prod(), first_input,
                                                            products.cons(), prepare, update, scratch],
                                  tile=tiles[3], stack_size=4096))
        else:
            workers.append(Worker(state_worker, [source_state.cons(), target_state.prod(), first_input,
                                                second_input, products.cons(), prepare, update],
                                  tile=tiles[3], stack_size=4096))
        producers.append(source_state.prod(tile=shim))
        consumers.append(target_state.cons(tile=shim))
        taps.append(TensorAccessPattern((1, curves * STATE_WORDS), col * column_words,
                                        [1, 1, 1, column_words], [0, 0, 0, 1]))

    def transfer(src, dst, inputs, outputs):
        group = TaskGroup()
        for producer, tap in zip(inputs, taps, strict=True):
            producer.fill(src, tap=tap, group=group)
        for consumer, tap in zip(outputs, taps, strict=True):
            consumer.drain(dst, tap=tap, wait=True, group=group)
        group.finish()

    runtime = Runtime(transfer, [batch_ty, batch_ty, producers, consumers])
    program = Program(from_name("npu2", n_cols=columns), runtime, workers=workers)
    if trace_config is not None:
        program.enable_trace(trace_config.trace_size, workers=[workers[rows.index(trace_row)]], coretile_events=[
            CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1, CoreEvent.LOCK_STALL,
            PortEvent(CoreEvent.PORT_RUNNING_0, WireBundle.DMA, 0, True),
            PortEvent(CoreEvent.PORT_RUNNING_1, WireBundle.DMA, 0, False),
        ])
    return program.resolve_program()


class Crt768SegmentBatch:
    def __init__(self, initial, sigma, *, common=False, slots=1, columns=1, kernel_variant="standard",
                 segment_ntt="standard", groups=1):
        if slots not in (1, 2) or (slots == 2 and not common):
            raise ValueError("two segment slots require common operands")
        self.curves = len(initial)
        self.common = common
        self.slots = slots
        self.columns = columns
        if kernel_variant not in SEGMENT_KERNELS or (kernel_variant != "standard" and not common):
            raise ValueError("alternate segment kernels require common operands")
        self.kernel_variant = kernel_variant
        if segment_ntt not in SEGMENT_NTTS or (segment_ntt != "standard" and kernel_variant != "good-thomas-vector-crt"):
            raise ValueError("alternate segment NTTs require the combined Good–Thomas kernel")
        if groups not in (1, 2) or (groups == 2 and (slots != 2 or kernel_variant != "good-thomas-vector-crt")):
            raise ValueError("interleaving requires two slots and the combined Good–Thomas kernel")
        self.segment_ntt = segment_ntt
        self.groups = groups
        # Round up to a complete group at every column. The host buffer is column-major.
        group = columns * slots * groups
        self.padded = (self.curves + group - 1) // group * group
        self.initial = np.zeros((self.padded, STATE_WORDS), dtype=np.uint32)
        self.initial[:self.curves, 0] = np.arange(sigma, sigma + self.curves, dtype=np.uint32)
        for packet, pairs in zip(self.initial[:self.curves], initial, strict=True):
            words = b"".join(value.to_bytes(WORDS * 4, "little") for point in pairs for value in point)
            packet[STATE_HEADER:STATE_HEADER + 4 * WORDS] = np.frombuffer(words, dtype="<u4")
        self.source = iron.zeros(self.initial.size, dtype=np.uint32, device="npu")
        self.target = iron.zeros(self.initial.size, dtype=np.uint32, device="npu")

    def decode(self, buffer):
        packets = buffer.numpy().reshape(self.padded, STATE_WORDS)
        if np.any(packets[:, 1:3]):
            raise ValueError("segment left unconsumed bits or reported an invalid CRT coefficient")
        if not np.array_equal(packets[:, 0], self.initial[:, 0]):
            raise ValueError("segment changed the curve identifiers")
        coords = packets[:, STATE_HEADER:STATE_HEADER + 4 * WORDS].reshape(self.padded, 4, WORDS)
        if np.any(coords[self.curves:]):
            raise ValueError("segment returned nonzero coordinates in a padded slot")
        result = []
        for row in coords[:self.curves]:
            values = tuple(int.from_bytes(words.tobytes(), "little") for words in row)
            if any(value >= MODULUS for value in values):
                raise ValueError("segment returned a noncanonical coordinate")
            result.append((values[:2], values[2:]))
        return result

    def advance(self, segments, check=None):
        source, target = self.source, self.target
        np.copyto(source.numpy_view(), self.initial.ravel())
        start = perf_counter_ns()
        for index, segment in enumerate(segments):
            if not 1 <= len(segment) <= 16:
                raise ValueError("each resident ladder segment requires 1–16 bits")
            packets = source.numpy_view().reshape(self.padded, STATE_WORDS)
            packets[:, 1] = sum(bit << i for i, bit in enumerate(segment))
            dispatch_segment(source, target, steps=len(segment), curves=self.padded, common=self.common,
                             slots=self.slots, columns=self.columns, kernel_variant=self.kernel_variant,
                             segment_ntt=self.segment_ntt, groups=self.groups)
            if check is not None:
                check(index, self.decode(target))
            source, target = target, source
        return perf_counter_ns() - start, source
