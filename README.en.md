# ECM-ELF

[中文](README.md) | English

ECM-ELF is a cross-platform toolkit for integer factorization with the Elliptic Curve Method (ECM). 
It supports Edwards curves with Z₂ × Z₈ torsion and Montgomery curves with `param 0`, `2`, and `3`, as well as Pollard's P−1 Stage 1 for Mersenne numbers. It runs on Windows, Linux, and Android, with CPU and GPU backends and an AMD XDNA 2 NPU backend.

- **Stage 1** can select a backend by modulus bit width. GPU backends include CUDA CGBN, CUDA NTT, and OpenCL. CPU backends include GMP, AVX-512 IFMA, and optional GWNUM. Eligible jobs can write saves that GMP-ECM or Prime95/Mprime can use to continue the computation. 
- **Stage 2** uses fast polynomial algorithms on CPU, CUDA, or OpenCL. It can use available RAM or VRAM to process larger blocks and improve throughput. 

ECM-ELF integrates third-party implementations where they can accelerate individual operations within the existing queue and save workflow.

- **libecm from GMP-ECM** provides a correctness reference and an Edwards CPU Stage 2 backend. 
- **GWNUM from Prime95/Mprime** is available as an optional plugin for curve initialization. Together with polymult, it also accelerates Edwards CPU Stage 2. 
- **PRPLL (GpuOwl)** provides CUDA modular multiplication for multi-million-bit Mersenne moduli in wide Edwards ECM and P−1 jobs. 

These are the main GPU Stage 1 arithmetic implementations. The reference bit width indicates the optimal performance within this range. [Stage 1 benchmarks](docs/performance/STAGE1.md) · [NTT architecture](docs/architecture/NTT.md)

| Backend | Type | Reference range (bits) | Limit (bits or Mersenne exponent) | Implementation |
| --- | ---: | --- | --- | --- |
| CIOS / FIPS | — | Below 768 | 8,186 | One thread handles the limbs of one curve |
| CUDA CGBN | — | 512–8,192 | Edwards 17,407 and Montgomery 16,378 | Multiple threads cooperate on one curve |
| CUDA NTT | 0 | — | 5,242,880 | Goldilocks linear convolution |
| CUDA NTT | 1 | Approx. 50,000–5,242,880 | 5,242,880 | Goldilocks weighted convolution |
| CUDA NTT | 13 | — | 51,200 | KoalaBear + Teddy Bear linear CRT |
| CUDA NTT | 20 | Approx. 8,000–50,000 | 52,073 | Weighted CRT with two 32-bit primes |
| CUDA PRPLL | 71 | Wide Edwards, approx. 5.24 million and above | 20,971,520 | FFT3161 (M31 + M61) |
| CUDA PRPLL | 74 | — | 20,971,520 | Guarded FFT323161 (FP32 + M31 + M61) |

For configuration defaults and accepted values, see the [TOML reference (English)](docs/ECM_TOML_REFERENCE.en.md) · [TOML 参考（中文）](docs/ECM_TOML_REFERENCE.zh-CN.md).

![Language: C](https://img.shields.io/badge/language-C-blue)
![GitHub License](https://img.shields.io/github/license/AllogeneSSRD/ECM-ELF)
![GitHub commit activity](https://img.shields.io/github/commit-activity/t/AllogeneSSRD/ECM-ELF)
![GitHub last commit](https://img.shields.io/github/last-commit/AllogeneSSRD/ECM-ELF)


## Contents

| Section | Scope |
| --- | --- |
| [Compared with established ECM tools](#comparison) | Edwards Stage1 and Stage2 timings against Prime95 |
| [Programs and capabilities](#programs) · [Quick start](#quick-start) | Choosing a program, runnable commands and common options |
| [CPU Stage1 configuration](#cpu-stage1) · [Queues and handoff](#queues) | Recipes, thread batches, workers, saves and checkpoints |
| [Stage2 resuming and tuning](#stage2) · [Building and releasing](#build) | Stage2 resuming, tuning, and build entry points |
| [Android, GUI and bundled tools](#android-tools) | Mobile builds, graphical frontend and helper tools |
| [Documentation and repository layout](#docs-layout) · [Dependencies and license](#license) | Topic guides, source entry points and licenses |

<a id="comparison"></a>
## Compared with established ECM tools

Timing charts report seconds per curve. Lower is faster. The logarithmic and linear charts use the same data.

### Edwards Stage1

The charts compare ECM-ELF CUDA NTT and CGBN on the RTX 4070 Ti and RTX 4060 Laptop, GMP-ECM CGBN PARAM3, and single-core Prime95 at 4.0 GHz. The main NTT series for both GPUs use production measurements from 0.76.9 and cover 107–5,242,877 bits. Times are scaled to B1 = 1,000,000. [Inputs, samples, and timing scopes](docs/performance/STAGE1.md#stage1-ntt-与-cgbn-和-prime95-对比)

![Edwards Stage1 seconds per curve, logarithmic chart](docs/performance/attachments/stage1-ed-4070ti-measured-log.png)

![Edwards Stage1 seconds per curve, linear chart](docs/performance/attachments/stage1-ed-4070ti-measured-linear.png)

#### RTX 4070 Ti equivalent CPU cores

For each Mersenne exponent and curve family, the chart compares the fastest measured CGBN or NTT main-loop time on the RTX 4070 Ti with single-core Prime95 at 4.0 GHz. Both Edwards and Montgomery PARAM0 cover up to 262,139 bits. [How equivalent CPU cores are calculated](docs/performance/STAGE1.md#gpu-型号与-cpu-等效核心数)

![RTX 4070 Ti Stage1 equivalent CPU cores, logarithmic chart](docs/performance/attachments/stage1-edwards-mont0-rtx4070ti-cpu-cores-log.png)

### Edwards Stage2

The charts compare ECM-ELF CPU runs with one and four threads, CUDA runs, and four-thread Prime95. The main comparison includes CPU 0.69.9 and CUDA 0.73.16 on the RTX 4060 Laptop, with 13 Edwards cofactor widths from 318 to 16,272 bits. B1 is 50,000 and the actual B2 is about 27 billion. [Devices, versions, and timing scopes for each series](docs/performance/STAGE2.md#edwards-全位宽对照)

![Edwards Stage2 seconds per curve, logarithmic chart](docs/performance/attachments/stage2-edwards-cpu-gpu-full-cuda-0.73.16-log.png)

![Edwards Stage2 seconds per curve, linear chart](docs/performance/attachments/stage2-edwards-cpu-gpu-full-cuda-0.73.16-linear.png)

Use `ecm_gui_v2.exe` to manage Stage1 and Stage2 workers, queues, progress, and results. See the [GUI v2 guide](docs/usage/GUI_V2.md).

![GUI v2 worker management](docs/image/GUIv2-workers.png)

<a id="programs"></a>
## Programs and capabilities

Local Windows builds use `ecm.exe` for both stages. The host runs the CPU implementations directly. Select a GPU backend with `--target gpu --gpu-backend cuda` or `--target gpu --gpu-backend opencl`. The host loads `ecm_cuda.dll` or `ecm_opencl.dll` as needed. Both modules provide Stage1 and Stage2. [Local builds](docs/usage/BUILD.md#构建入口) · [Module architecture](docs/architecture/OVERVIEW.md#windows-本机两阶段-dll)

| Entry point | Supported jobs | Input and output |
| --- | --- | --- |
| `ecm.exe stage1` | ECM Stage1 on CPU, CUDA, OpenCL, or AMD XDNA 2 NPU. CUDA also runs Mersenne P−1 Stage1 | Reads an integer, expression, or worktodo queue. Writes saves and checkpoints |
| `ecm.exe stage2` | CPU resumes Edwards AM with libecm or GWNUM/polymult. CUDA and OpenCL support Edwards AM and normalized Montgomery PARAM0 | Reads Stage1 saves directly or processes `ECMSTAGE2`, `ECMSTAGE2N`, and `ECMSTAGE2PART` queue assignments |
| `ecm_gui_v2.exe` | Windows graphical frontend | Manages workers, queues, progress, logs, and results for both stages |

Windows local builds and release packages use `ecm.exe stage1` and `ecm.exe stage2`. The host loads the adjacent CUDA, OpenCL, or GWNUM DLL when the selected backend needs it. Stage2 selects a backend by saved modulus width, curve, and backend availability. For Edwards, it tries GWNUM/polymult first from 4,096 bits and GPU first below that threshold. [Stage1 commands](docs/usage/STAGE1.md#程序与输入) · [Stage2 commands and backend selection](docs/usage/STAGE2.md#选择运行设备)

### Stage1 backends

The default CUDA rule is `gpu_algorithm = "ntt[8192:], cgbn[]"`. The worker tries available backends from left to right at the actual modulus width after removing known factors. [GPU algorithm selection](docs/usage/STAGE1.md#gpu-算法选择)

- **CUDA CGBN** supports Edwards and Montgomery PARAM0, 2, and 3 at the widths included in the build. PARAM0 uses Suyama curves with the ladder by default and optional PRAC. [Stage1 implementation](docs/architecture/STAGE1.md)
- **CUDA NTT** supports Edwards and Montgomery PARAM0 on full Mersenne numbers and eligible cofactors that retain the original Mersenne exponent. Cofactor jobs use the full Mersenne number for multiplication and the actual cofactor for factor checks and saves. CUDA also runs `Pminus1` queue assignments and can hand off the saves to Prime95/Mprime. [Full-width CUDA NTT](docs/usage/STAGE1.md#cuda-全宽-ntt) · [P−1 Stage1](docs/usage/STAGE1.md#pm1-stage1)
- **CUDA one thread per curve** supports Edwards NAF through 1,024 bits. Select it with `--gpu-algorithm thread`. [CUDA thread backend](docs/usage/STAGE1.md#cuda-edwards-一线程一曲线)
- **OpenCL** supports Montgomery PARAM3 and Edwards NAF through 1,024 bits. Edwards uses one work-item per curve and builds its NAF dictionary on the device. [OpenCL Stage1](docs/usage/STAGE1.md#opencl-edwards) · [OpenCL architecture](docs/architecture/OPENCL.md#stage1-曲线执行)
- **CPU** runs Edwards and Suyama-Montgomery with scalar GMP or AVX-512 IFMA in batches of eight curves. Windows x64 can select `gwnum.dll` for Montgomery PARAM0 with `--impl gwnum`. [CPU Stage1](docs/usage/STAGE1.md#程序与输入)
- **AMD XDNA 2 NPU** runs Montgomery PARAM3 Stage1 on Windows. Use `--target npu --param m3` with IRON, Peano, and XRT configured. [NPU Stage1](docs/usage/STAGE1.md#amd-xdna-npu-montgomery-param3)

`gpucurves` is the number of curves requested for the job. Actual GPU batch size depends on modulus width, device resources, and kernel selection. Use `--gpu-info` to inspect CUDA tiers and suggested batch sizes. CPU IFMA uses up to `ceil(curves/8)` parallel batches, while the scalar path assigns tasks per curve. With a fixed σ, curve `i` uses `sigma+i`.

<a id="quick-start"></a>
## Quick start

After a full local Windows build, enter `build_local/bin/` from the repository root. It contains `ecm.exe`, the GPU modules, and GUI v2. For a release package, run from the extracted program directory. [Build entry points](#build)

```powershell
Set-Location .\build_local\bin
.\ecm.exe stage1 --help
.\ecm.exe stage2 --help
```

### Run both stages from a queue

Create `quickstart/` in the program directory and save the following as `quickstart/ecm.toml`. The example runs one Edwards curve on the CPU.

```toml
config_version = 4

[shared]
worktodo_file = "worktodo.txt"

[stage1]
target = "cpu"
param = "e"
sigma = 17
stage1_save_dir = "quickstart"
handoff_mode = "ecm-elf"

[stage2]
device = "cpu"
cpu_backend = "plain"
stage2_save_dir = "."
```

Save this assignment as `quickstart/worktodo.txt`. Stage 1 reads B1 from the `_1000.save` suffix. Stage 2 uses B2 = 40,000.

```text
[Worker #1]
ECMSTAGE1=1,2,127,-1,"quickstart/e_m127_1000.save",40000,0,1
```

```powershell
.\ecm.exe stage1 --config .\quickstart\ecm.toml --worker 1
.\ecm.exe stage2 --config .\quickstart\ecm.toml --worker 1 --once
```

Stage 1 writes `quickstart/e_m127_1000.save` and appends an `ECMSTAGE2` assignment to the same queue. Stage 2 processes one assignment. Both stages record completion in `quickstart/worktodo.finished.txt`. [Assignment formats and path rules](#queues)

### Run Stage 1 on a single integer

Pass a decimal integer or an integer expression on standard input. The positional arguments are B1 and optional B2. This example runs Stage 1 once. In a full local build, select a GPU module with `--gpu-backend cuda` or `--gpu-backend opencl`. [Stage 1 commands and backend options](docs/usage/STAGE1.md#程序与输入)

```powershell
'(2^127-1)' | .\ecm.exe stage1 --config .\quickstart\ecm.toml --target cpu --param e -gpucurves 1 -save .\quickstart\direct.save 1000 0
```

Use `ecm.exe stage1 --target gpu --gpu-backend cuda --gpu-info --bits 5240` to inspect CUDA tiers and suggested batch sizes. See [OpenCL Stage 1](docs/usage/STAGE1.md#opencl-edwards) for runtime and operator options and the [OpenCL tools build script](tools/build/internal/build_opencl_tools.ps1) for microbenchmarks.

<a id="cpu-stage1"></a>
## CPU Stage1 configuration

Set `target = "cpu"` in `[stage1]` and choose the curve and scalar for your assignment. To compare the Stage 1 endpoint with another implementation, use the same N, B1, σ, parametrization, and scalar. [CPU Stage 1 usage](docs/usage/STAGE1.md#程序与输入)

| Use | Settings |
| --- | --- |
| GMP-ECM Suyama PARAM0 comparison | `param = "m0"` and `montgomery_lcm_multiplier = "1"` |
| Prime95 Suyama handoff | `param = "m0"` and `montgomery_lcm_multiplier = "12"` |
| Atkin–Morain Edwards | `param = "e"` uses `48·lcm(1…B1)`. Set the window with `edwards_naf_window_bits` |
| IFMA reduction for Edwards with a general modulus | `cpu_implementation = "simd"` and `cpu_simd_reduction = "montgomery"` |

`cpu_implementation = "auto"` selects arithmetic by modulus width, batch size, and hardware support. Explicit `simd` requires AVX-512 IFMA and processes eight curves per batch. `stage1_cpu_threads = 0` selects the thread count automatically. An explicit count is still bounded by the number of curves or batches ready to run. [CPU configuration reference](docs/ECM_TOML_REFERENCE.en.md#cpu_implementation)

<a id="queues"></a>
## Queues, workers and handoff

`--worker N` selects the `[worker.N]` overrides in TOML and the `[Worker #N]` section in worktodo. One process consumes a worker's queue at a time. The base for a relative path depends on where it is set. [Stage 1 TOML and workers](docs/usage/STAGE1.md#共用-toml-与-worker) · [Stage 2 paths](docs/usage/STAGE2.md#toml-与路径)

| Path source | Relative to |
| --- | --- |
| Shared queue, finished records, logs, and Stage 2 paths in TOML | TOML file directory |
| Stage 1 `--config`, TOML `stage1_save_dir`, and save filenames in `ECMSTAGE1` assignments | Stage 1 executable directory |
| Explicit Stage 2 `--config` and one-off save paths such as `--save` | Current working directory |

### Worktodo formats

`ECM`, `ECM2`, and `ECMSTAGE1` go to Stage 1. An `ECMSTAGE1` filename supplies B1. Prefixes `e_`, `m0_`, `m2_`, and `m3_` override the curve in TOML. CUDA Stage 1 handles `Pminus1` using a separate Mersenne assignment format. [P−1 queue format](docs/usage/STAGE1.md#pm1-stage1)

```text
ECM|ECM2=[AID,]k,b,n,c,B1,B2,count[,"factors"]
ECMSTAGE1=[AID,]k,b,n,c,"save",B2,skip,count[,"factors"]
ECMSTAGE2=[AID,]k,b,n,c,"save"[,B2][,skip][,count][,"factors"]
ECMSTAGE2N=[AID,]"save"[,B2][,skip][,count][,"factors"]
ECMSTAGE2PART=[AID,]k,b,n,c,"save",B2,skip,count[,"factors"]
```

AID is optional and uses 32 hexadecimal characters when present. Put known factors in one final quoted, comma-separated field. Stage 2 reads B1 from the save. `ECMSTAGE2` checks the modulus against the original expression and known factors. `ECMSTAGE2N` reads the modulus directly from the save. Regular Stage 2 assignments default to `skip=0` and read all remaining records when `count` is omitted or zero. `ECMSTAGE2PART` requires an explicit `skip` and positive `count`. [Stage 2 queue syntax](docs/usage/STAGE2.md#队列语法) · [Partial handoff](docs/usage/STAGE2.md#分批交接)

### Automatic handoff and recovery

The default `[stage1] handoff_mode = "ecm-elf"` appends a Stage 2 assignment to the same worker's queue with the absolute save path and matching curve range. Use `handoff_workers` or `handoff_worktodo_file` to route it elsewhere. Set `"off"` for a Stage 1 save only or `"prime95"` to deliver eligible jobs to Prime95/Mprime. [Handoff rules](docs/usage/STAGE1.md#自动交接到-stage2)

A completed `.save` contains the point and task fields for Stage 2. During a run, checkpoints hold unfinished point state and the scalar position. After an interruption, rerun the original task with a compatible backend to resume from an available checkpoint. [Save format](docs/architecture/SAVE.md) · [Checkpoint formats](docs/architecture/CHECKPOINT.md)

<a id="stage2"></a>
## Stage2 resuming and tuning

Use `ecm.exe stage2 --config FILE --worker N --once` to process one queued assignment. When reading a save directly, use `--skip-curves` and `--curves` to select records. The following is the direct equivalent of the queued Stage 2 run in Quick start.

```powershell
.\ecm.exe stage2 --config .\quickstart\ecm.toml --target cpu --save .\quickstart\e_m127_1000.save --b2 40000
```

`[stage2] device = "auto"` selects according to `stage2_algorithm`, the saved modulus width, and curve support. Use `--target gpu --gpu-backend cuda` or `--target gpu --gpu-backend opencl` to select a GPU backend. CUDA and OpenCL number devices separately. Check a CUDA index with Stage 1 `--gpu-info -d N`, or list OpenCL devices with `ecm.exe stage2 --target gpu --gpu-backend opencl --list-devices`. [Device selection](docs/usage/STAGE2.md#选择运行设备)

B2 uses the first nonzero value from the command line, assignment, and TOML `b2`, then falls back to `b2_ratio` if set. CUDA Auto B2 also requires automatic bound selection to be enabled and suitable Stage 1 and Stage 2 cost data. On CUDA, use `--tune ntt` to measure NTT arithmetic or `--tune ecm --tune-save FILE --tune-b2 B2` to measure full Stage 2. [B2 precedence](docs/usage/STAGE2.md#队列语法) · [CUDA tuning](docs/usage/STAGE2.md#规划与依据) · [Auto B2](docs/architecture/AUTO_B2.md)

<a id="build"></a>
## Building and releasing

Run the Windows local build scripts from the repository root. Each component has its own runnable output directory. [Build parameters and local dependencies](docs/usage/BUILD.md#构建入口)

| Build entry point | Runnable output |
| --- | --- |
| [Full local build](tools/build/build_local.bat) | `build_local/bin/` |
| [CPU](tools/build/build_cpu_local.bat) | `build_local/cpu/bin/` |
| [CUDA](tools/build/build_cuda_local.bat) | `build_local/cuda/bin/` |
| [OpenCL](tools/build/build_opencl_local.bat) | `build_local/opencl/bin/` |
| [GUI v2](tools/build/build_gui_v2_local.bat) | `build_local/gui-v2/bin/` |

For Windows x64, use the [cu11.8 release script](tools/build/build_release_cu11.8.bat) for Maxwell, Pascal, and Volta and the [cu12.6 release script](tools/build/build_release_cu12.6.bat) for Turing and newer GPUs. The default build cache is `build_dev/` and packages go to `release/`. Linux x86-64 releases use [build_release_linux.sh](tools/build/build_release_linux.sh). [GPU and package selection](docs/usage/BUILD.md#gpu-型号与发布包选择) · [Windows releases](docs/usage/BUILD.md#完整发布与按需加载) · [Linux releases](docs/usage/BUILD.md#linux-x86-64-发布)

<a id="android-tools"></a>
## Android, GUI and bundled tools

Open [Android/ECM](Android/ECM) in Android Studio to run OpenCL Stage 1, device detection, and operator microbenchmarks on supported devices. Native factorization uses GMP, and the device provides the OpenCL runtime. [Android builds and 16 KB page support](Android/README.md) · [Android ECM usage](Android/ECM/README_ECM_FACTORIZATION.md)

GUI v2 on Windows uses DX11 by default. It can use the same `ecm.toml` to manage workers, queues, progress, and results for both stages. [GUI v2 build and configuration](docs/usage/GUI_V2.md#构建与启动)

- [ecm_dataset](tools/ecm_dataset/README.md) manages Mersenne exponents, factors, and σ data.
- [ecm_report](tools/ecm_report/README.md) summarizes PrimeNet ECM progress and results.
- [ecm_prob](tools/ecm_prob/README.md) models success rates and effective divisors.
- The [tools index](tools/README.md) lists benchmarks, diagnostics, and regression checks.

![Example PrimeNet ECM progress for exponents 1–20,000](docs/image/ecm_progress_1-20000_factored_overlay.png)

The plots show example effective divisors and success rates. [Model and assumptions](tools/ecm_prob/README.md)

![Effective divisor against factor size](docs/image/emp_d_eff_vs_bit.png)

| Success rate by factor size | Success rate by B1 |
| --- | --- |
| ![Measured success rate versus factor size](docs/image/emp_success_vs_bit.png) | ![Measured and predicted success rate versus B1](docs/image/success_vs_B1.png) |

<a id="docs-layout"></a>
## Documentation and repository layout

- The [test guide](test/README.md) explains how to run `python -B test/run.py quick` from the repository root, select tests by area, and inspect individual logs.
- The [documentation index](docs/README.md) covers usage, architecture, and performance. [Configuration maintenance](docs/architecture/CONFIGURATION.md) explains how templates and references are generated from the [configuration definition](config/ecm_options.json).
- The [architecture overview](docs/architecture/OVERVIEW.md) follows the [command-line entry point](src/main.cpp) through [shared stage logic](src/common) to the [CPU](src/cpu), [CUDA](src/cuda), [OpenCL](src/opencl), and [XDNA](src/xdna) backends.
- [Mathematical and third-party references](docs/reference/README.md) and the [NPU architecture guide](docs/architecture/NPU/README.md) cover derivations and research. Local papers and translations are kept under `docs/paper/`.
- Local experiment logs, benchmark summaries, and generated figures go to `data/experiments/`, `data/benchmarks/`, and `data/figures/` respectively. External source checkouts go under `.refactor/`.

<a id="license"></a>
## Dependencies and license

The project builds on [GMP-ECM](https://gitlab.inria.fr/zimmerma/ecm), uses CGBN for CUDA multi-precision arithmetic, and uses Dear ImGui for the Windows frontend. See the [build guide](docs/usage/BUILD.md) for platform dependencies and [LICENSE](LICENSE) for the project license.

- **GWNUM / polymult** comes from Prime95/Mprime and is used for curve initialization, CPU Montgomery PARAM0 Stage 1, and Edwards CPU Stage 2. Standard release packages provide the loading interface. Windows users can build the optional `gwnum.dll` locally from the upstream Prime95 31.6 source archive. GWNUM is subject to its upstream license terms. [Local build](docs/usage/BUILD.md#cpu-stage1-本地-gwnum-316) · [License and distribution](docs/reference/GWNUM_LICENSE.md)
- **PRPLL (GpuOwl)** CUDA planning and kernel sources are included for wide Edwards ECM and Pollard P−1 Stage 1. The repository retains the upstream GPL-3.0 license and source notices. [Source notes](third_party/prpll/README.md) · [PRPLL license](third_party/prpll/LICENSE)
