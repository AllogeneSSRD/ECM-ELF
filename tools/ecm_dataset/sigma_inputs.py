"""Read production ECM hits without copying identity fields or modifying results."""
import json
import math
import sys

from dataset import ROOT

sys.path.insert(0, str(ROOT / "tools" / "ecm_report"))
from result_format import decimal_integer


# GP model ID, minimum, maximum. Use the production 32-bit batch range for PARAM2.
MODELS = {
    "am": (-1, 1, 2**64-1),
    "param0": (0, 6, 2**64-1),
    "param1": (1, 1, 2**32-1),
    "param2": (2, 2, 2**32-1),
    "param3": (3, 1, 2**32-1),
}


def natural(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return decimal_integer(value)
    raise ValueError("expected a nonnegative decimal integer")


def files(paths):
    found = set()
    for path in paths:
        if path.is_dir():
            matches = [p for p in path.iterdir() if p.is_file() and
                       (p.name.lower() in ("result", "results") or
                        ("result" in p.name.lower() and p.suffix.lower() in (".txt", ".jsonl", ".json")))]
            if not matches:
                raise ValueError(f"no result files in {path}")
            found.update(p.resolve() for p in matches)
        else:
            found.add(path.resolve(strict=True))
    return sorted(found)


def identity(row):
    ed = "Edwards" in row or row.get("curve") in ("ed", "edwards")
    p3 = "GMP-ECM-param3" in row
    param = row.get("param")
    if ed and (p3 or param is not None or row.get("curve") == "mont"):
        raise ValueError("conflicting Edwards/Montgomery identity")
    if p3 and param is not None and natural(param) != 3:
        raise ValueError("conflicting PARAM3 identity")
    model = "am" if ed else "param3" if p3 else f"param{natural(0 if param is None else param)}"
    if model not in MODELS:
        raise ValueError(f"unknown model {model}")
    info = row.get("Edwards", row.get("GMP-ECM-param3", {}))
    sigma = info.get("sigma", row.get("sigma"))
    if sigma is not None:
        sigma = natural(sigma)
        if "sigma" in row and natural(row["sigma"]) != sigma:
            raise ValueError("conflicting sigma fields")
        _, lo, hi = MODELS[model]
        if not lo <= sigma <= hi:
            raise ValueError(f"invalid {model} sigma")
    return model, sigma


def parse(row):
    if not isinstance(row, dict):
        raise ValueError("expected JSON object")
    if str(row.get("worktype", "ECM")).upper() != "ECM":
        return
    if row.get("status") == "NF" or ("status" not in row and not row.get("factors")):
        return
    if row.get("status", "F") != "F":
        return
    if row.get("bad_factors") or not isinstance(row.get("factors"), list) or not row["factors"]:
        raise ValueError("invalid factor result")
    model, sigma = identity(row)
    exponent = natural(row.get("exponent") or row.get("mersenne_exponent") or 0)
    known = row.get("known-factors", [])
    if not isinstance(known, list) or any(natural(v) < 2 for v in known):
        raise ValueError("invalid known-factors")
    removed = math.prod(map(natural, known))
    for raw in row["factors"]:
        factor = natural(raw)
        if factor < 2:
            raise ValueError("invalid factor")
        # Check against the cofactor without materializing a many-million-bit M_p.
        divisor = removed*factor
        if exponent:
            whole = exponent == divisor.bit_length() and divisor & (divisor+1) == 0
            valid = not whole and pow(2, exponent, divisor) == 1
            if "N_hex" in row:
                n = int(row["N_hex"], 16)
                valid = valid and n > factor and n % factor == 0 and pow(2, exponent, n) == 1
        elif "N_hex" in row:
            n = int(row["N_hex"], 16)
            valid = n > factor and n % factor == 0
        elif "N" in row:
            # src/io/results.cpp writes the current modulus directly in N.
            n = natural(row["N"])
            valid = n > factor and n % factor == 0
        elif all(k in row for k in ("k", "b", "n", "c")):
            k, b, power = (natural(row[v]) for v in ("k", "b", "n"))
            c = row["c"]
            if type(c) is not int:
                raise ValueError("expected integer c")
            valid = k > 0 and b > 1 and (k*pow(b, power, divisor)+c) % divisor == 0
            if valid and power <= (divisor+abs(c)).bit_length():
                valid = k*b**power+c > divisor
        else:
            raise ValueError("missing target identity (exponent, N, N_hex, k/b/n/c)")
        if not valid:
            raise ValueError("factor does not divide the stated target cofactor")
        yield factor, model, sigma, exponent


def inputs(args):
    raw = {(n, "am", None, 0) for n in args.factor}
    for path in files(args.results):
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    raw.update(parse(json.loads(line, parse_int=decimal_integer)))
                except (ValueError, AttributeError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not raw:
        raise ValueError("no ECM factors found")
    return raw
