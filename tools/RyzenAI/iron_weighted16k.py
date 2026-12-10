#!/usr/bin/env python3
"""Compare exact weighted Mersenne products and a linear 16k-bit baseline on XDNA."""

import argparse
from dataclasses import dataclass
import json
from math import gcd, prod
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np

from iron_crt768_resident import Crt768Batch
from iron_ntt12289 import FUSED_LADDER, MIXED_PRODUCTS, TileBatch, residue_type


@dataclass(frozen=True)
class Plan:
    length: int
    fields: tuple[tuple[int, int], ...]
    linear_bits: int = 0


PLANS = {
    "single2048": Plan(2048, ((536903681, 271923900),)),
    "asymmetric1024": Plan(1024, ((536903681, 501499808), (65537, 62736))),
    "crt768": Plan(768, ((1509359617, 1252887849), (1727594497, 1154132678))),
    "linear4096": Plan(4096, ((2013265921, 0),), linear_bits=10),
}
CARRY_BLOCK_DIGITS = 64


def weighted_bound(p, length):
    """Maximum unweighted coefficient, matching the CUDA weighted envelope."""
    g = gcd(p, length)
    period = length // g
    wide = (p % length) // g
    has_wide = int(wide != 0)
    step = 1 << (p // length)
    pairs = has_wide + 2 * max(0, 2 * wide - period - 1)
    return g * ((2 * period - 1) * (step - 1) ** 2 +
                (2 * wide - has_wide) * 2 * (step - 1) * step + pairs * step**2)


class ModularBatch:
    def __init__(self, plan, modulus, batch, tiles, *, operations=None, resident=False):
        self.plan = plan
        self.modulus = modulus
        self.p = modulus.bit_length()
        self.mersenne = modulus == (1 << self.p) - 1
        self.q_product = prod(q for q, _ in plan.fields)
        if plan.linear_bits:
            digit_bits = plan.linear_bits
            digits = (self.p + digit_bits - 1) // digit_bits
            self.used = 2 * digits - 1
            if self.used > plan.length:
                raise ValueError("linear convolution would wrap")
            positions = [digit_bits * i for i in range(digits + 1)]
            self.shifts = [digit_bits] * self.used
            self.bound = digits * ((1 << digit_bits) - 1)**2
        else:
            if not self.mersenne or self.p < plan.length:
                raise ValueError("weighted plans require a complete Mersenne modulus")
            self.used = plan.length
            positions = [(i * self.p + plan.length - 1) // plan.length for i in range(plan.length + 1)]
            self.shifts = [hi - lo for lo, hi in zip(positions[:-1], positions[1:], strict=True)]
            self.bound = weighted_bound(self.p, plan.length)
        if self.bound >= self.q_product:
            raise ValueError("chosen fields cannot recover all coefficients")

        self.carry_blocks = []
        for start in reversed(range(0, self.used, CARRY_BLOCK_DIGITS)):
            end = min(start + CARRY_BLOCK_DIGITS, self.used)
            shifts = self.shifts[start:end]
            self.carry_blocks.append((start, end, tuple(reversed(shifts)), sum(shifts)))

        self.digits = len(positions) - 1
        self.word_bytes = 4 * ((self.p + 31) // 32 + 1)
        starts = np.asarray(positions[:-1], dtype=np.int64)
        self.indices = starts // 32
        self.offsets = (starts % 32).astype(np.uint64)
        self.masks = np.asarray([(1 << (hi - lo)) - 1 for lo, hi in zip(positions[:-1], positions[1:], strict=True)],
                                dtype=np.uint64)
        self.default_batch = batch
        operations = (("convolution", batch),) if operations is None else operations
        if resident and (plan != PLANS["crt768"] or tiles not in (4, 8, 16, 32)):
            raise ValueError("on-device CRT requires crt768 and a partition of 4, 8, 16 or 32 tiles")
        if any(operation == FUSED_LADDER for operation, _ in operations):
            if plan.linear_bits or 4 * self.bound >= self.q_product:
                raise ValueError("fused ladder requires a weighted plan with 4U < Q")
        self.devices = {key: [] for key in operations}
        self.resident_devices = {
            (op, rows): Crt768Batch(op, self.p, self.bound, rows, tiles // 4) for op, rows in operations
        } if resident else {}
        for q, root in plan.fields:
            if (q - 1) % plan.length:
                raise ValueError(f"{q} has no NTT root of length {plan.length}")
            weights = inverse = None
            if root:
                if pow(root, plan.length, q) != 2:
                    raise ValueError(f"invalid weight root modulo {q}")
                rho = pow(root, self.p, q)
                weights = np.asarray([pow(2, bit, q) * pow(rho, -i, q) % q
                                      for i, bit in enumerate(positions[:-1])], dtype=np.int64)
                inverse = np.asarray([pow(int(x), -1, q) for x in weights], dtype=np.int64)
            for (operation, rows), domains in self.devices.items():
                operands = {FUSED_LADDER: 4, MIXED_PRODUCTS: 2, "convolution": 2, "square": 1}[operation]
                values = np.zeros((rows, operands, plan.length), dtype=residue_type(q))
                device = None if resident else TileBatch(values, operation, tiles, q, simd32=True)
                domains.append((q, weights, inverse, values, device))
        self.crt_inverse = (pow(plan.fields[0][0], -1, plan.fields[1][0]) if len(plan.fields) == 2 else None)

    def multiply(self, pairs):
        if len(pairs) != self.default_batch:
            raise ValueError("unexpected number of input rows")
        return self.evaluate("convolution", pairs)

    def tile_lanes(self, operation, batch):
        key = operation, batch
        resident = self.resident_devices.get(key)
        return resident.lanes if resident else self.devices[key][0][-1].lanes

    def evaluate(self, operation, operands):
        start = perf_counter_ns()
        key = operation, len(operands)
        domains = self.devices[key]
        resident = self.resident_devices.get(key)
        # Vectorized extraction across machine-word boundaries. The last word pads the high read.
        payload = b"".join(v.to_bytes(self.word_bytes, "little") for row in operands for v in row)
        words = np.frombuffer(payload, dtype="<u4").reshape(len(operands), len(operands[0]), -1)
        low = words[..., self.indices].astype(np.uint64)
        high = words[..., self.indices + 1].astype(np.uint64)
        digits = (((low | (high << 32)) >> self.offsets) & self.masks).astype(np.int64)
        for q, weights, _, values, device in domains:
            values[..., :self.digits] = digits if weights is None else (digits * weights) % q
            if device is not None:
                device.set_values(values)
        if resident:
            resident.set_values(*(values for _, _, _, values, _ in domains))
        packed = perf_counter_ns()
        if resident:
            resident.launch()
            dispatched = perf_counter_ns()
            products = resident.result()
            return products, (packed - start, dispatched - packed, perf_counter_ns() - dispatched)
        for _, _, _, _, device in domains:
            device.launch()
        dispatched = perf_counter_ns()

        coefficients = []
        for q, _, inverse, _, device in domains:
            residues = device.result().astype(np.int64)
            if np.any(residues >= q) or np.any(residues[..., self.used:]):
                raise ValueError(f"invalid output coefficients modulo {q}")
            residues = residues[..., :self.used]
            coefficients.append(residues if inverse is None else residues * inverse % q)
        result = coefficients[0]
        if len(coefficients) == 2:
            a, b = self.plan.fields[0][0], self.plan.fields[1][0]
            result = result + a * ((coefficients[1] - result) * self.crt_inverse % b)
        fused = operation == FUSED_LADDER
        if fused:
            # AA, BB and U+V are unsigned; U-V uses centered CRT.
            difference = result[:, 3]
            difference[difference > self.q_product // 2] -= self.q_product
            if (np.any(result[:, :2] > self.bound) or np.any(result[:, 2] > 2 * self.bound)
                    or np.any(np.abs(difference) > self.bound)):
                raise ValueError("fused coefficient exceeds the precision bound")
        elif np.any(result > self.bound):
            raise ValueError("reconstructed coefficient exceeds the precision bound")

        # Local Horner accumulation keeps most shifts short. Adding each complete block
        # carries into the higher block, including where a coefficient crosses a block edge.
        products = []
        for row in result.reshape(-1, self.used).tolist():
            value = 0
            for first, last, shifts, width in self.carry_blocks:
                chunk = 0
                for coefficient, bits in zip(reversed(row[first:last]), shifts, strict=True):
                    chunk = (chunk << bits) + coefficient
                value = (value << width) + chunk
            if self.mersenne:
                value = (value & self.modulus) + (value >> self.p)
                if value >= self.modulus:
                    value -= self.modulus
                elif fused and value < 0:
                    value += self.modulus
            else:
                value %= self.modulus
            products.append(value)
        end = perf_counter_ns()
        if fused:
            products = [tuple(products[i:i + 4]) for i in range(0, len(products), 4)]
        return products, (packed - start, dispatched - packed, end - dispatched)


def benchmark(name, modulus, tiles, pairs, samples, warmups, *, resident=False):
    plan = PLANS[name]
    device = ModularBatch(plan, modulus, len(pairs), tiles, resident=resident)
    expected = [a * b % modulus for a, b in pairs]

    def check(actual):
        for i, (value, reference) in enumerate(zip(actual, expected, strict=True)):
            if value != reference:
                raise ValueError(f"{name}: modular product mismatch at row {i}")

    check(device.multiply(pairs)[0])
    for _ in range(warmups):
        device.multiply(pairs)
    phases = []
    for _ in range(samples):
        actual, times = device.multiply(pairs)
        phases.append(times)
    check(actual)
    totals = [sum(times) for times in phases]
    p50 = median(totals)
    p95 = quantiles(totals, n=100, method="inclusive")[94] if samples > 1 else p50
    return dict(plan=name, modulus_bits=device.p, mersenne=device.mersenne, length=plan.length,
                fields=[q for q, _ in plan.fields],
                lanes=[device.tile_lanes("convolution", len(pairs))] * len(plan.fields), device_crt=resident,
                digits=device.digits, coefficient_bound=device.bound, carry_block_digits=CARRY_BLOCK_DIGITS,
                fits_four_terms=4 * device.bound < device.q_product, tiles=tiles, batch=len(pairs),
                checked=len(pairs), warmups=warmups, samples=samples, p50_ms=p50 / 1e6, p95_ms=p95 / 1e6,
                products_per_second=len(pairs) * 1e9 / p50,
                pack_p50_ms=median(row[0] for row in phases) / 1e6,
                dispatch_p50_ms=median(row[1] for row in phases) / 1e6,
                reconstruct_p50_ms=median(row[2] for row in phases) / 1e6, phases_ns=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--mersenne", type=int, metavar="P")
    target.add_argument("--modulus", type=lambda word: int(word, 0), help="odd modulus for linear4096")
    parser.add_argument("--plans", nargs="+", choices=PLANS)
    parser.add_argument("--tiles", type=int, choices=(1, 2, 4, 8, 16, 32), default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--seed", type=int, default=16384)
    parser.add_argument("--device-crt", action="store_true", help="reconstruct crt768 products in the NPU graph")
    args = parser.parse_args()
    p = 16384 if args.mersenne is None else args.mersenne
    if not 2 <= p <= 20480 or not 1 <= args.batch <= 64 or args.samples < 1 or args.warmups < 0:
        parser.error("invalid exponent, batch, or sample count")
    modulus = (1 << p) - 1 if args.modulus is None else args.modulus
    if modulus < 3 or modulus % 2 == 0 or modulus.bit_length() > 20480:
        parser.error("require an odd modulus of 2..20480 bits")
    if args.tiles > 4 and not args.device_crt:
        parser.error("multicolumn execution requires --device-crt")
    plans = args.plans or (("crt768",) if args.device_crt else tuple(PLANS) if args.modulus is None else ("linear4096",))
    rng = Random(args.seed)
    edge = modulus - 1
    pairs = [(edge, edge), (edge, edge - 1), (0, edge), (1, edge)][:args.batch]
    pairs += [(rng.randrange(modulus), rng.randrange(modulus)) for _ in range(args.batch - len(pairs))]
    for name in plans:
        print(json.dumps(dict(seed=args.seed, **benchmark(name, modulus, args.tiles, pairs, args.samples, args.warmups,
                                                        resident=args.device_crt))),
              flush=True)


if __name__ == "__main__":
    main()
