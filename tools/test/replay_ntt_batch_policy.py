"""Replay a complete, isolated CUDA NTT sweep through the C++ batch selector."""
import argparse
import math
from pathlib import Path
import statistics
import subprocess
import tomllib


def replay(exe, profile):
    header, *rows = tomllib.loads(profile.read_text(encoding="utf-8"))["ntt"]["matrix"]
    rates = {}
    workloads = set()
    for row in rows:
        sample = dict(zip(header, row, strict=True))
        if sample.get("quality", "fine") != "fine":
            continue
        workloads.add(tuple(sample.get(k) for k in (
            "condition", "reference_bits", "b1", "curve", "naf_window", "ntt_type", "length")))
        b, rate = sample["batch"], sample["iter_per_s"]
        if not isinstance(b, int) or not 1 <= b <= 512 or not math.isfinite(rate) or rate <= 0:
            raise ValueError("invalid width or throughput")
        rates[b] = max(rates.get(b, 0), rate)
    if len(workloads) != 1 or len(rates) != max(rates):
        raise ValueError("expected one workload with measurements at every width starting at 1")

    table = "".join(f"{b} {rate}\n" for b, rate in sorted(rates.items()))
    widths, anchors, adaptive = [], [], []
    for i in range(21):
        beta = i / 20
        for cap in (0, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5):
            result = subprocess.check_output([exe, str(beta), str(cap)], text=True, input=table)
            fields = dict(item.split("=") for item in result.split())
            a, d, b, n = (int(fields[k]) for k in ("anchors", "adaptive", "best", "widths"))
            scores = {k: r / k**beta for k, r in rates.items() if not cap or k*rates[1]/r <= cap}
            assert b == max(scores, key=lambda k: (scores[k], rates[k], -k))
            assert scores[d] >= scores[a] and n <= min(len(rates), (len(rates)-1).bit_length()+13)
            widths.append(n)
            anchors.append(scores[a]/scores[b])
            adaptive.append(scores[d]/scores[b])
            print(f"beta={beta} cap={cap} {result.strip()}")
    for name, values in (("anchors", anchors), ("adaptive", adaptive)):
        print(f"{name} optimal={values.count(1.)}/{len(values)} "
              f"mean={statistics.mean(values):.4%} worst={min(values):.4%}")
    print(f"widths min={min(widths)} mean={statistics.mean(widths):.2f} max={max(widths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True, help="ntt_batch_policy_test executable")
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    replay(args.exe.resolve(strict=True), args.profile)
