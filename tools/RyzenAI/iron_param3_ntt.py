#!/usr/bin/env python3
"""Run PARAM3 Stage1 with XDNA NTT products and host-side ladder scheduling."""

import argparse
from dataclasses import dataclass
import json
from math import gcd, prod
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

from iron_ntt12289 import FUSED_LADDER, LENGTHS, MIXED_PRODUCTS, TileBatch, residue_type, supported_length
from iron_crt768_segment import Crt768SegmentBatch, MODULUS as SEGMENT_MODULUS, SEGMENT_KERNELS, SEGMENT_NTTS, STATE_WORDS
from iron_weighted16k import PLANS, ModularBatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.xdna.stage1.montgomery import param3_512 as param3


FORMATS = {"simd16-crt": (12289, 18433), "scalar31": (2013265921,), "simd32": (2013265921,)}
SEGMENT_FORMATS = ("crt768-segment", "crt768-segment-common")
WEIGHTED_FORMATS = ("crt768", "crt768-separate", "crt768-device-crt", *SEGMENT_FORMATS)


@dataclass(frozen=True)
class ProductPlan:
    length: int
    digit_bits: int
    digits: int
    moduli: tuple[int, ...]

    @classmethod
    def choose(cls, bits, moduli):
        coefficient_modulus = prod(moduli)
        for length in LENGTHS:
            if not all(supported_length(length, p) for p in moduli):
                continue
            for width in range((coefficient_modulus.bit_length() - 1) // 2, 0, -1):
                digits = (bits + width - 1) // width
                if 2 * digits - 1 <= length and digits * ((1 << width) - 1) ** 2 < coefficient_modulus:
                    return cls(length, width, digits, moduli)
        raise ValueError(f"no exact convolution plan for {bits} bits and {moduli}")


class NttProducts:
    def __init__(self, modulus, moduli, curves, tiles, *, simd32=False):
        self.modulus = modulus
        self.product_limit = modulus * modulus
        self.bits = modulus.bit_length()
        self.mersenne = modulus == (1 << self.bits) - 1
        self.plan = ProductPlan.choose(self.bits, moduli)
        self.devices = {}
        for operation, size in (("convolution", 2 * curves), ("square", 4 * curves), ("convolution", curves)):
            operands = 1 if operation == "square" else 2
            self.devices[operation, size] = [
                TileBatch(np.zeros((size, operands, self.plan.length), dtype=residue_type(p)), operation, tiles, p,
                          simd32=simd32)
                for p in moduli
            ]
        self.crt_inverse = pow(moduli[0], -1, moduli[1]) if len(moduli) == 2 else None
        self.reset_timing()

    def reset_timing(self):
        self.dispatch_ns = self.pack_ns = self.reconstruct_ns = self.submissions = 0

    def reduce(self, value):
        if self.mersenne:
            # A product of canonical residues is below M^2, so one fold and subtraction suffice.
            folded = (value & self.modulus) + (value >> self.bits)
            return folded - self.modulus if folded >= self.modulus else folded
        return value % self.modulus

    def evaluate(self, operation, operands):
        plan = self.plan
        start = perf_counter_ns()
        values = np.zeros((len(operands), len(operands[0]), plan.length), dtype=np.int64)
        mask = (1 << plan.digit_bits) - 1
        for i, row in enumerate(operands):
            for j, value in enumerate(row):
                values[i, j, :plan.digits] = [
                    (value >> (k * plan.digit_bits)) & mask for k in range(plan.digits)
                ]
        self.pack_ns += perf_counter_ns() - start
        residues = []
        for p, device in zip(plan.moduli, self.devices[operation, len(operands)], strict=True):
            start = perf_counter_ns()
            device.set_values((values % p).astype(residue_type(p)))
            self.pack_ns += perf_counter_ns() - start
            start = perf_counter_ns()
            device.launch()
            self.dispatch_ns += perf_counter_ns() - start
            self.submissions += 1
            start = perf_counter_ns()
            residue = device.result().astype(np.int64)
            if np.any((residue < 0) | (residue >= p)):
                raise ValueError(f"noncanonical convolution coefficient modulo {p}")
            residues.append(residue)
            self.reconstruct_ns += perf_counter_ns() - start

        start = perf_counter_ns()
        coefficients = residues[0]
        if len(residues) == 2:
            p, q = plan.moduli
            coefficients = coefficients + p * ((residues[1] - coefficients) * self.crt_inverse % q)
        used = 2 * plan.digits - 1
        if np.any(coefficients[:, used:]) or np.any(coefficients[:, :used] > plan.digits * mask**2):
            raise ValueError("convolution violated the zero padding or coefficient bound")
        products = []
        for row in coefficients:
            product = 0
            for digit in reversed(row[:used]):
                product = (product << plan.digit_bits) + int(digit)
            if product >= self.product_limit:
                raise ValueError("convolution reconstructed a product outside the residue range")
            products.append(self.reduce(product))
        self.reconstruct_ns += perf_counter_ns() - start
        return products


class WeightedProducts:
    def __init__(self, modulus, curves, tiles, fused, *, device_sigma=None):
        self.modulus = modulus
        self.device_sigma = device_sigma
        resident = device_sigma is not None
        operations = [("convolution", curves)]
        if fused:
            operations += [(FUSED_LADDER, curves), (MIXED_PRODUCTS, (3 if resident else 4) * curves)]
        else:
            operations += [("convolution", 2 * curves), ("square", 4 * curves)]
        self.batch = ModularBatch(PLANS["crt768"], modulus, curves, tiles, operations=operations, resident=resident)
        self.submissions_per_batch = 1 if resident else len(self.batch.plan.fields)
        self.reset_timing()

    def reset_timing(self):
        self.dispatch_ns = self.pack_ns = self.reconstruct_ns = self.submissions = 0

    def evaluate(self, operation, operands):
        results, (pack, dispatch, reconstruct) = self.batch.evaluate(operation, operands)
        self.pack_ns += pack
        self.dispatch_ns += dispatch
        self.reconstruct_ns += reconstruct
        self.submissions += self.submissions_per_batch
        return results


def ladder_bit(state, a24, bit, products):
    n = products.modulus
    curves = len(state)
    plus_minus = []
    cross = []
    for pair in state:
        x, z = pair[bit]
        y, w = pair[1 - bit]
        ap, am = (x + z) % n, (x - z) % n
        bp, bm = (y + w) % n, (y - w) % n
        plus_minus.extend(((ap,), (am,)))
        cross.extend(((ap, bm), (am, bp)))
    cross_products = products.evaluate("convolution", cross)
    uv = tuple(zip(cross_products[::2], cross_products[1::2], strict=True))
    add = [((u + v) % n,) for u, v in uv]
    diff = [((u - v) % n,) for u, v in uv]
    squares = products.evaluate("square", plus_minus + add + diff)
    aa_bb = tuple(zip(squares[:2 * curves:2], squares[1:2 * curves:2], strict=True))
    delta = [(aa - bb) % n for aa, bb in aa_bb]
    work = aa_bb + tuple(zip(a24, delta, strict=True))
    second_products = products.evaluate("convolution", work)
    mul_x, a24_delta = second_products[:curves], second_products[curves:]
    mul_z = products.evaluate("convolution", [
        (e, (bb + d) % n) for e, (_, bb), d in zip(delta, aa_bb, a24_delta, strict=True)
    ])
    added = zip(squares[2 * curves:3 * curves], (2 * x % n for x in squares[3 * curves:]), strict=True)
    doubled = zip(mul_x, mul_z, strict=True)
    return list(zip(added, doubled, strict=True) if bit else zip(doubled, added, strict=True))


def scale_param3_delta(value, sigma, modulus):
    # a24 = sigma / 2^32. Rotate the low word around the Mersenne boundary.
    scaled = value * sigma
    folded = (scaled >> 32) + ((scaled & 0xffffffff) << (modulus.bit_length() - 32))
    return folded - modulus if folded >= modulus else folded


def fused_ladder_bit(state, a24, bit, products):
    n = products.modulus
    rows = []
    for pair in state:
        x, z = pair[bit]
        y, w = pair[1 - bit]
        rows.append(((x + z) % n, (x - z) % n, (y + w) % n, (y - w) % n))
    first = products.evaluate(FUSED_LADDER, rows)

    delta = []
    squares, multiplications = [], []
    for (aa, bb, plus, minus), constant in zip(first, a24, strict=True):
        e = (aa - bb) % n
        delta.append(e)
        squares.extend(((plus, plus), (minus, minus)))
        multiplications.append((aa, bb))
        if products.device_sigma is None:
            multiplications.append((constant, e))
    second = products.evaluate(MIXED_PRODUCTS, squares + multiplications)
    split = len(squares)
    square_results, product_results = second[:split], second[split:]
    add_x, add_z_half = square_results[::2], square_results[1::2]
    if products.device_sigma is None:
        double_x, scaled_delta = product_results[::2], product_results[1::2]
    else:
        double_x = product_results
        scaled_delta = [scale_param3_delta(e, sigma, n)
                        for e, sigma in zip(delta, products.device_sigma, strict=True)]
    double_z = products.evaluate("convolution", [
        (e, (bb + d) % n) for e, (_, bb, _, _), d in zip(delta, first, scaled_delta, strict=True)
    ])
    added = zip(add_x, (2 * x % n for x in add_z_half), strict=True)
    doubled = zip(double_x, double_z, strict=True)
    return list(zip(added, doubled, strict=True) if bit else zip(doubled, added, strict=True))


def check_fused_edges(device, curves):
    n = device.modulus
    edge = n - 1
    checked = 0
    for operands in ((edge, edge, edge, edge), (0, edge, edge, 0), (edge, 0, 0, edge), (0, 0, 1, 1)):
        a, b, c, d = operands
        expected = (a * a % n, b * b % n, (a * d + b * c) % n, (a * d - b * c) % n)
        if device.evaluate(FUSED_LADDER, [operands] * curves) != [expected] * curves:
            raise ValueError("boundary fused products disagree with CPU integers")
        checked += 4 * curves
    return checked


def run_case(name, n, sigma, parameters, segments, tiles, samples, *, segment_slots=1, segment_kernel="standard",
             segment_ntt="standard", segment_groups=1):
    initial = [((2 % n, 1), (9 % n, (64 * a + 8) % n)) for a in parameters]
    curves = len(parameters)
    bits = sum(map(len, segments))
    record = dict(format=name, modulus=hex(n), modulus_bits=n.bit_length(), tiles=tiles, curves=curves,
                  ladder_bits=bits, segments=len(segments), sigma=sigma)
    expected = initial.copy()
    num_bits = 0

    def check(index, points):
        nonlocal num_bits
        segment = segments[index]
        param3.cpu_segment(expected, parameters, n, segment)
        num_bits += len(segment)
        param3.verify_points(points, expected, sigma, num_bits)

    if name in SEGMENT_FORMATS:
        common = name == "crt768-segment-common"
        device = Crt768SegmentBatch(initial, sigma, common=common, slots=segment_slots, columns=tiles // 4,
                                    kernel_variant=segment_kernel, segment_ntt=segment_ntt, groups=segment_groups)
        device.advance(segments, check)
        times = []
        for _ in range(samples):
            elapsed, output = device.advance(segments)
            times.append(elapsed)
        actual = device.decode(output)
        record.update(length=768, primes=[q for q, _ in PLANS["crt768"].fields], active_tiles=tiles,
                      timing="device_resident_ladder_segments", submissions_per_run=len(segments),
                      segment_slots=segment_slots, padded_curves=device.padded, common_operands=common,
                      segment_kernel=segment_kernel, segment_ntt=segment_ntt, segment_groups=segment_groups,
                      shim_payload_bytes_per_run=2 * STATE_WORDS * 4 * len(segments) * device.padded)
    elif name == "cios":
        device = param3.Stage1Batch(n, parameters, tiles, (curves + tiles - 1) // tiles)

        def decode(output):
            return param3.decode(output, n, device.slots, device.layout)

        device.advance(segments, lambda i, out: check(i, decode(out)))
        times = [device.advance(segments) for _ in range(samples)]
        actual = decode(device.target.numpy())
        record.update(lanes=device.layout.lanes, timing="cios_segmented_sync")
    else:
        weighted = name in WEIGHTED_FORMATS
        fused = weighted and name != "crt768-separate"
        if weighted:
            resident = name == "crt768-device-crt"
            device_sigma = range(sigma, sigma + curves) if resident else None
            device = WeightedProducts(n, curves, tiles, fused, device_sigma=device_sigma)
            plan = device.batch.plan
            selected = FUSED_LADDER if fused else "convolution"
            record.update(length=plan.length, primes=[q for q, _ in plan.fields],
                          coefficient_bound=device.batch.bound,
                          lanes=device.batch.tile_lanes("convolution", curves),
                          first_batch_lanes=device.batch.tile_lanes(selected, curves if fused else 2 * curves),
                          device_crt=resident,
                          active_tiles=3 * (tiles // 4) if resident else tiles,
                          small_word_a24=resident,
                          checked_fused_edges=check_fused_edges(device, curves) if fused else 0)
        else:
            device = NttProducts(n, FORMATS[name], curves, tiles, simd32=name == "simd32")
            record.update(length=device.plan.length, digit_bits=device.plan.digit_bits, primes=device.plan.moduli,
                          lanes=device.devices["convolution", curves][0].lanes)
        edges = ((n - 1, n - 1), (n - 1, n - 2), (0, n - 1), (1, n - 1))
        pairs = [edges[i % len(edges)] for i in range(curves if fused else 2 * curves)]
        if device.evaluate("convolution", pairs) != [a * b % n for a, b in pairs]:
            raise ValueError("boundary modular products disagree with CPU integers")

        step = fused_ladder_bit if fused else ladder_bit

        def advance(verify_segments=False):
            state = initial
            for i, segment in enumerate(segments):
                for bit in segment:
                    state = step(state, parameters, bit, device)
                if verify_segments:
                    check(i, state)
            return state

        advance(verify_segments=True)
        times, phases = [], []
        for _ in range(samples):
            device.reset_timing()
            start = perf_counter_ns()
            actual = advance()
            times.append(perf_counter_ns() - start)
            phases.append(dict(dispatch_ns=device.dispatch_ns, pack_ns=device.pack_ns,
                               reconstruct_ns=device.reconstruct_ns, submissions=device.submissions))
        record.update(checked_product_edges=len(pairs), timing="ntt_modular_ladder_host_and_device", phases=phases)

    param3.verify_points(actual, expected, sigma, bits)
    gcds = [gcd(a[1], n) for a, _ in actual]
    reference_gcds = [gcd(a[1], n) for a, _ in expected]
    if gcds != reference_gcds:
        raise ValueError("final GCD differs from the CPU reference")
    factors = {sigma + i: g for i, g in enumerate(gcds) if 1 < g < n}
    reference_factors = {sigma + i: g for i, g in enumerate(reference_gcds) if 1 < g < n}
    if factors != reference_factors or any(n % factor for factor in factors.values()):
        raise ValueError("Stage1 factors differ from the CPU reference")
    if name in WEIGHTED_FORMATS:
        factors = {index: hex(factor) for index, factor in factors.items()}
        record.update(factor_encoding="hex", gcd_one=gcds.count(1))
    p50 = median(times)
    record.update(checked_coordinates=4 * curves * len(segments), checked_final_gcds=curves,
                  factors=factors, gcd_modulus=gcds.count(n), times_ns=times, p50_ns=p50,
                  iterations_per_second=bits * curves * 1e9 / p50,
                  mean_iterations_per_second=bits * curves * samples * 1e9 / sum(times))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modulus = parser.add_mutually_exclusive_group(required=True)
    modulus.add_argument("--modulus", type=lambda value: int(value, 0))
    modulus.add_argument("--mersenne", type=int, metavar="P")
    parser.add_argument("--format", choices=(*FORMATS, *WEIGHTED_FORMATS, "cios", "all"), default="all")
    parser.add_argument("--b1", type=int, default=7)
    parser.add_argument("--segment-bits", type=int, default=8)
    parser.add_argument("--segment-slots", type=int, choices=(1, 2), default=1,
                        help="curves in each shared-operand segment packet")
    parser.add_argument("--segment-kernel", choices=SEGMENT_KERNELS, default="standard")
    parser.add_argument("--segment-ntt", choices=SEGMENT_NTTS, default="standard")
    parser.add_argument("--segment-groups", type=int, choices=(1, 2), default=1,
                        help="resident slot groups per column, interleaved by ladder phase")
    parser.add_argument("--tiles", type=int, choices=(1, 2, 4, 8, 16, 32), default=4)
    parser.add_argument("--curves", type=int, default=16)
    parser.add_argument("--sigma", type=int, default=20261203)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    weighted = args.format in WEIGHTED_FORMATS
    if args.segment_slots == 2 and args.format != "crt768-segment-common":
        parser.error("--segment-slots 2 requires --format crt768-segment-common")
    if args.segment_kernel != "standard" and args.format != "crt768-segment-common":
        parser.error("alternate kernels require --format crt768-segment-common")
    if args.segment_ntt != "standard" and args.segment_kernel != "good-thomas-vector-crt":
        parser.error("--segment-ntt requires --segment-kernel good-thomas-vector-crt")
    if args.segment_groups == 2 and (args.segment_slots != 2 or args.segment_kernel != "good-thomas-vector-crt"):
        parser.error("--segment-groups 2 requires --segment-slots 2 and --segment-kernel good-thomas-vector-crt")
    if args.tiles > 4 and args.format not in ("crt768-device-crt", "crt768-segment-common"):
        parser.error("multicolumn NTT execution requires crt768-device-crt or crt768-segment-common")
    max_bits = 20480 if weighted else param3.MAX_BITS
    if args.mersenne is not None and not 2 <= args.mersenne <= max_bits:
        parser.error(f"--mersenne must be 2..{max_bits}")
    n = (1 << args.mersenne) - 1 if args.mersenne is not None else args.modulus
    if not (1 <= args.curves <= 64 and 1 <= args.sigma <= (1 << 32) - args.curves
            and args.samples >= 1 and 2 <= args.b1 <= 10000 and 1 <= args.segment_bits <= param3.MAX_SEGMENT):
        parser.error("invalid curve count, sigma range, samples, B1 or segment length")
    try:
        if weighted:
            p = n.bit_length()
            if not 768 <= p <= max_bits or n != (1 << p) - 1:
                raise ValueError("crt768 Stage1 requires a complete Mersenne modulus")
            if args.format in SEGMENT_FORMATS and (n != SEGMENT_MODULUS or args.tiles < 4 or args.segment_bits > 16):
                raise ValueError("segment layouts require M16384, four tiles per column and 1–16 bits per segment")
        else:
            param3.select_layout(n)
        parameters = param3.curve_parameters(n, args.sigma, args.curves)
    except ValueError as error:
        parser.error(str(error))
    segments = param3.stage1_segments(args.b1, args.segment_bits)
    formats = (*FORMATS, "cios") if args.format == "all" else (args.format,)
    for name in formats:
        try:
            record = run_case(name, n, args.sigma, parameters, segments, args.tiles, args.samples,
                              segment_slots=args.segment_slots, segment_kernel=args.segment_kernel,
                              segment_ntt=args.segment_ntt, segment_groups=args.segment_groups)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(dict(b1=args.b1, **record)), flush=True)


if __name__ == "__main__":
    main()
