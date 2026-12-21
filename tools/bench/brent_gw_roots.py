"""Run brent_gw_roots.cpp on synthetic points or the M10267 AM archive."""
import argparse
import csv
import ctypes
import math
from pathlib import Path
from statistics import median
import subprocess
import sys


def lift_am(n, path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecm_prob"))
    from friendly_curves import atkin_morain

    line = path.read_text().splitlines()[0]
    fields = dict(part.strip().split("=", 1) for part in line.split(";") if part.strip())
    if (fields["METHOD"] != "ECM-EDWARDS-AM" or fields["STATUS"] != "POINT"
            or fields["B1"] != "50000" or fields["SIGMA"] != "26"
            or int(fields["N"], 0)*35491478951 != n):
        raise ValueError("expected M10267 AM sigma=26 B1=50000 archive")
    u = int(fields["X"], 0)
    curve_d = atkin_morain(26).d
    d = curve_d.numerator*pow(curve_d.denominator, -1, n) % n
    y = (u-1)*pow(u+1, -1, n) % n
    a = (1-y*y)*pow(1-d*y*y, -1, n) % n
    if math.gcd(a*d*(1-d), n) != 1:
        raise ValueError("non-unit coefficient in AM fixture")
    return d, a, u, (1, y, 1, y)


def fixture(bits, save, count):
    n = 2**bits - 1
    # (2,3) lies on x²+y²=1+d x²y². Its Montgomery u is -2.
    d, scale, u0, base = lift_am(n, save) if save else (pow(3, -1, n), 1, -2, (2, 3, 1, 6))
    a24 = pow(1-d, -1, n)
    d = d*scale % n
    start, step = 555 * 13860, 13860

    def add(p, q):
        x, y, z, t = p
        u, v, w, s = q
        e, h = (x*v+y*u) % n, (y*v-scale*x*u) % n
        c = d*t % n*s % n
        f, g = (z*w-c) % n, (z*w+c) % n
        return e*f % n, h*g % n, f*g % n, e*h % n

    def edwards(k):
        p = (0, 1, 1, 0)
        for bit in bin(k)[2:]:
            p = add(p, p)
            if bit == '1':
                p = add(p, base)
        return p

    def montgomery(k):
        x, z, u, v = 1, 0, u0, 1
        for bit in bin(k)[2:]:
            if bit == '1':
                x, z, u, v = u, v, x, z
            u, v = ((x*u-z*v) % n)**2 % n, u0*((x*v-z*u) % n)**2 % n
            a, b = (x+z)**2 % n, (x-z)**2 % n
            x, z = a*b % n, (a-b)*(b+a24*(a-b) % n) % n
            if bit == '1':
                x, z, u, v = u, v, x, z
        return x, z

    def dickson3(x):
        return x**3+3*x

    yield d
    if save:
        yield scale
    for degree, f in [(1, lambda x: x), (2, lambda x: x*x),
                      (3, dickson3), (6, lambda x: dickson3(x)**2+2)]:
        values = [f(start+i*step) for i in range(degree+1)]
        points = []
        if degree == 1:
            for k in (start, step, start-step):
                x, z = montgomery(k)
                points.append((x, 0, z, 0))
        else:
            while values:
                points.append(edwards(values[0]))
                values = [b-a for a, b in zip(values, values[1:])]
        for p in points+[(0,)*4]*(7-len(points)):
            yield from p
        yield from montgomery(f(start+count*step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--am-save", type=Path, help="first POINT row of the 10232-bit AM fixture")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1):
        raise ctypes.WinError(ctypes.get_last_error())
    count = 7215-555 if args.am_save else 12288
    cases = [(10267, 640)] if args.am_save else [(5003, 256), (10267, 640), (16319, 896)]
    for bits, fft in cases:
        path = args.output / f"m{bits}.bin"
        data = fixture(bits, args.am_save, count)
        with path.open("xb") as stream:
            stream.write(b"".join(x.to_bytes(4*((bits+31)//32), "little") for x in data))
        cmd = [args.exe, path, str(bits), str(fft)]
        if args.am_save:
            cmd.append(str(count))
        result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
        (args.output / f"m{bits}.csv").write_text(result.stdout, encoding="ascii")
        records = list(csv.DictReader(result.stdout.splitlines()))
        for degree in (1, 2, 3, 6):
            rows = [r for r in records if int(r['degree']) == degree and int(r['rep'])]
            us = median(float(r['seconds'])*1e6/int(r['steps']) for r in rows)
            transforms = median(int(r['fft_count'])/int(r['steps']) for r in rows)
            print(bits, degree, f"{us:.4f} us/root, {transforms:.3f} FFT/root", flush=True)


if __name__ == "__main__":
    main()
