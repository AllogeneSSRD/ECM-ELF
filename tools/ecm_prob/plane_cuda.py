"""Build a scratch copy of the type20 kernel and verify the CUDA zero-column probe."""

from pathlib import Path
from hashlib import sha256
from statistics import median
from datetime import datetime
import argparse
import os
import subprocess
from plane_isogeny import models
from plane_polar import BASIS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NTT = ROOT / "src/cuda/stage1/ntt"
HEADER = NTT / "crt32.cuh"
BASE = ROOT / "data/experiments/plane_isogeny"
BUILD = BASE / "cuda_build"
EXE = BUILD / "probe.exe"

PACK = """
            if constexpr (Balanced) {
                const auto digit=tables.digits[j];
                const auto v=read_digit(row,digit);
                const auto bit=digit.bit?digit.bit-1:shape.p-1;
                const auto hi=(row[bit/32]>>(bit%32))&1u;
                const auto correction=(v>>(digit.width-1))<<digit.width;
                return F::mul(F::sub(F::input(v+hi),F::input(correction)),tables.forward_weight[j]);
            }
"""

PRODUCT = """
        if constexpr (Plane) {
            const auto X=x[j], Y=y[j], Z=y[size_t(shape.curves)*shape.length+j];
            const auto scale=[](V v,unsigned m) {
                return F::mul(v,V{unsigned((U(m)<<32)%q1),unsigned((U(m)<<32)%q2)});
            };
            const auto k=bias[j];
            const auto offset=[&](unsigned m) {return scale(k,Plane>2?4:m);};
            if constexpr (Plane==1 || Plane==3) {
                if(blockIdx.y==1)
                    return F::add(offset(0),F::mul(Y,F::add(scale(X,9),scale(Z,6))));
                const auto a=F::mul(X,F::sub(X,scale(Z,3)));
                const auto b=F::mul(Z,F::sub(scale(Z,3),F::add(X,X)));
                const auto c=F::mul(Y,Y);
                if(blockIdx.y==0)
                    return F::sub(F::add(offset(11),a),F::add(scale(b,3),F::add(c,c)));
                return F::add(F::sub(F::add(a,a),b),F::add(scale(c,6),offset(7)));
            } else {
                if(blockIdx.y==1)
                    return F::add(offset(6),F::mul(Y,F::sub(scale(Z,3),scale(X,6))));
                const auto a=F::mul(X,F::sub(scale(Z,3),scale(X,5)));
                const auto c=F::mul(Y,Y);
                const auto v=F::sub(a,F::add(c,c));
                if(blockIdx.y==2)return F::add(v,offset(7));
                const auto b=F::mul(F::add(F::add(X,X),scale(Z,3)),F::sub(X,scale(Z,3)));
                return F::add(F::add(v,b),offset(14));
            }
        }
"""


def build(naf=False):
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / ".gitignore").write_text("*\n")
    src = HEADER.read_text(encoding="utf8")

    def update(needle, new):
        nonlocal src
        if src.count(needle) != 1:
            raise ValueError("kernel signature changed: " + needle)
        src = src.replace(needle, new)

    update(
        "unsigned BlockThreads = threads>\n__global__ void forward(",
        "unsigned BlockThreads = threads, bool Balanced=false>\n__global__ void forward(",
    )
    update(
        "bool Mixed = false>\n__global__ void inverse(",
        "bool Mixed = false, unsigned Plane=0>\n__global__ void inverse(",
    )
    mark = "            return F::mul(F::input(read_digit(row,tables.digits[j])),tables.forward_weight[j]);"
    update(mark, PACK + mark)
    mark = "    const auto product = [&](unsigned j) -> V {"
    if naf:
        update(
            "struct MixedInput {",
            "struct PlaneInput { const uint2 *entry,*fixed; bool negative; uint2 offset[5]; };\nstruct MixedInput {",
        )
        update(
            "std::conditional_t<Mixed,MixedInput,DoubleInput> input",
            "std::conditional_t<(Plane>=5),PlaneInput,std::conditional_t<Mixed,MixedInput,DoubleInput>> input",
        )
        update(
            mark,
            mark
            + "\n"
            + (HERE / "plane_products.cuh").read_text(encoding="utf8")
            + "\n"
            + PRODUCT.replace("if constexpr (Plane)", "if constexpr (Plane && Plane<5)"),
        )
    else:
        update(mark, mark + PRODUCT)
    (BUILD / "plane_probe.cuh").write_text(src, encoding="utf8")
    vc = next(
        Path("C:/Program Files/Microsoft Visual Studio").glob(
            "*/Community/VC/Auxiliary/Build/vcvars64.bat"
        )
    )
    nv = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe")
    cmd = 'call "' + str(vc) + '" -vcvars_ver=14.38 >nul'
    # Use the complete compiler path. Let vcvars select the host compiler.
    cmd += (
        ' && "'
        + str(nv)
        + '" --std=c++17 -O3 -arch=sm_89 --extended-lambda -Xcompiler=/utf-8 -I. -I"'
        + str(NTT)
        + '" -I"'
        + str(ROOT / "include")
        + '" -o probe.exe "'
        + str(HERE / "plane_cuda.cu")
        + '"'
    )
    if naf:
        cmd = cmd.replace("-o probe.exe", "-DPROBE_NAF -o naf_probe.exe")
    (BUILD / "probe_build.cmd").write_text("@echo off\n" + cmd + "\n")
    # Keep nvcc's generated include paths short and free of shell metacharacters.
    subprocess.run(
        ["cmd.exe", "/d", "/c", "probe_build.cmd"],
        cwd=BUILD,
        check=True,
        env=dict(os.environ, TMP=str(BUILD), TEMP=str(BUILD)),
    )


def verify(dest, p, batch, modes):
    n = 2**p - 1
    size = ((p + 31) // 32) * 4

    def load(name):
        data = (dest / name).read_bytes()
        assert len(data) == size * batch * 3
        flat = [int.from_bytes(data[i : i + size], "little") for i in range(0, len(data), size)]
        return list(zip(flat[:batch], flat[batch : 2 * batch], flat[2 * batch :]))

    c = models()[-1]
    c.configure(c.k, BASIS)
    initial = load("input.bin")
    for mode in modes:
        got = load(mode)
        for idx in sorted({0, 1, batch // 2, batch - 1}):
            xyz = initial[idx]
            for _ in range(8):
                if mode == "am":
                    x, y, z = xyz
                    a, b, c2 = x * x % n, y * y % n, z * z % n
                    e, f, g, h = 2 * x * y % n, a + b - 2 * c2, a + b, a - b
                    xyz = e * f % n, g * h % n, f * g % n
                else:
                    xyz = c.double(xyz, n)
            assert tuple(u % n for u in got[idx]) == xyz, (mode, p, idx)
    if "unsigned" in modes:
        assert load("signed") == load("unsigned")


def bench(gpu, batch):
    directory = BASE / ("gpu_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    directory.mkdir()

    def smi():
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=name,driver_version,power.limit,power.draw,temperature.gpu,clocks.sm,utilization.gpu",
                "--format=csv",
            ],
            text=True,
        )

    log = directory / "identity.txt"
    log.write_text(
        smi()
        + "\n"
        + "\n".join(
            f"{f.name} {sha256(f.read_bytes()).hexdigest()}"
            for f in (EXE, HEADER, BUILD / "plane_probe.cuh", HERE / "plane_cuda.cu")
        )
        + "\n"
    )
    print(directory, flush=True)
    for p, length in ((5231, 256), (15889, 768), (18313, 768), (18899, 768)):
        result = subprocess.run(
            [str(EXE), str(gpu), str(p), str(length), str(batch)],
            cwd=BUILD,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        (directory / f"{p}.csv").write_text("p,length,batch,round,mode,ms\n" + result.stdout)
        with log.open("a") as stream:
            stream.write(smi())
        samples = {}
        for line in result.stdout.splitlines():
            _, _, _, r, mode, t = line.split(",")
            samples.setdefault(mode, []).append(float(t))
        assert set(samples) == ({"am", "signed"} if p == 18899 else {"am", "signed", "unsigned"})
        assert all(len(v) == 24 for v in samples.values())
        verify(BUILD, p, batch, samples)
        for mode, times in samples.items():
            ratios = [(a / b - 1) * 100 for a, b in zip(times, samples["am"])]
            print(p, mode, round(median(times), 5), round(median(ratios), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        build()
    bench(args.gpu, args.batch)
