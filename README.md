# ECM-ELF

[English](README.en.md) | 中文

ECM-ELF 是一套跨平台的椭圆曲线因子分解（ECM）工具。
支持 具有 Z₂ × Z₈ 挠子群的 Edwards 曲线和 Montgomery 曲线的 `param 0`、`2`、`3`，也支持梅森数的 Pollard P−1 Stage 1。项目可在 Windows、Linux 和 Android 上运行，计算后端包括 CPU、GPU 以及 AMD XDNA 2 NPU。

- **Stage 1** 可按模数位宽选择后端。GPU 支持 CUDA CGBN、CUDA NTT 和 OpenCL，CPU 支持 GMP、AVX-512 IFMA 和可选的 GWNUM。受支持的任务可生成兼容 GMP-ECM 或 Prime95/Mprime 的存档，供其他程序继续计算。 [Stage 1 用法](docs/usage/STAGE1.md)
- **Stage 2** 在 CPU 和 GPU 上使用快速多项式算法，可利用可用的内存或显存扩大计算批量，提升吞吐。 [Stage 2 用法](docs/usage/STAGE2.md)

ECM-ELF 可在现有流程中按需接入第三方实现，在保留任务队列和存档工作流的同时加速特定计算。

- **GMP-ECM 的 libecm** 用于正确性对照，也提供 Edwards CPU Stage 2 后端。 [Edwards CPU Stage 2](docs/usage/EDWARDS_CPU_STAGE2.md)
- **Prime95/Mprime 的 GWNUM** 通过可选插件接入，用于加速曲线初始化，以及配合 polymult 加速 Edwards CPU Stage 2。 [GWNUM 插件](docs/architecture/GWNUM.md)
- **PRPLL（GpuOwl）** 提供数百万位梅森模数的 CUDA 模乘实现，适用于宽位 Edwards ECM 和 P−1。 [宽位 Stage 1](docs/performance/STAGE1_MERSENNE_NTT.md)

下表列出主要 GPU Stage 1 算术实现。参考位宽标注此范围内性能最佳实现。

| 后端 | 类型 | 参考位宽（bit） | 上限（bit 或梅森指数） | 实现 |
| --- | ---: | --- | --- | --- |
| CIOS / FIPS | — | 低于 768 | 8,186 | 单线程处理一条曲线的多个 limb |
| CUDA CGBN | — | 512–8,192 | Edwards 17,407，Montgomery 16,378 | 多线程协作处理一条曲线 |
| CUDA NTT | 0 | — | 5,242,880 | Goldilocks 线性卷积 |
| CUDA NTT | 1 | 约 50,000–5,242,880 | 5,242,880 | Goldilocks 加权卷积 |
| CUDA NTT | 13 | — | 51,200 | KoalaBear + Teddy Bear 线性 CRT |
| CUDA NTT | 20 | 约 8,000–50,000 | 52,073 | 双 32 位素数加权 CRT |
| CUDA PRPLL | 71 | Edwards 宽位段，约 524 万位以上 | 20,971,520 | FFT3161（M31 + M61） |
| CUDA PRPLL | 74 | — | 20,971,520 | FFT323161（FP32 + M31 + M61，带数值保护） |

配置默认值及取值范围见 [TOML 参考（中文）](docs/ECM_TOML_REFERENCE.zh-CN.md) · [TOML reference (English)](docs/ECM_TOML_REFERENCE.en.md)。

![Language: C](https://img.shields.io/badge/language-C-blue)
![GitHub License](https://img.shields.io/github/license/AllogeneSSRD/ECM-ELF)
![GitHub commit activity](https://img.shields.io/github/commit-activity/t/AllogeneSSRD/ECM-ELF)
![GitHub last commit](https://img.shields.io/github/last-commit/AllogeneSSRD/ECM-ELF)

## 目录

| 章节 | 内容 |
| --- | --- |
| [与现有主流工具相比](#comparison) | Edwards Stage1 和 Stage2 与 Prime95 的耗时对比 |
| [程序与能力](#programs) · [快速开始](#quick-start) | 程序选择、实际命令与常用选项 |
| [CPU Stage1 配置教程](#cpu-stage1) · [队列与交接](#queues) | 配方、线程批数、worker、save 与 checkpoint |
| [Stage2 续算与调优](#stage2) · [构建与发布](#build) | Stage2 续算与调优、构建入口 |
| [Android、GUI 与附带工具](#android-tools) | 移动端、图形前端及辅助工具 |
| [文档与仓库布局](#docs-layout) · [依赖与许可](#license) | 专题文档、源码入口和许可 |

<a id="comparison"></a>
## 与现有主流工具相比

耗时图以秒／曲线为单位，纵轴越低表示越快。对数图和线性图使用同一组数据。

### Edwards Stage1

对比 RTX 4070 Ti 和 RTX 4060 Laptop 上的 ECM-ELF CUDA NTT 与 CGBN、GMP-ECM CGBN PARAM3，以及 4.0 GHz 单核 Prime95。两张卡的 NTT 主曲线均来自 0.76.9 生产复测，覆盖 107–5,242,877 位。耗时折算到 B1 = 1,000,000。 [输入、样本和计时口径](docs/performance/STAGE1.md#stage1-ntt-与-cgbn-和-prime95-对比)

![Edwards Stage1 每曲线耗时，对数图](docs/performance/attachments/stage1-ed-4070ti-measured-log.png)

![Edwards Stage1 每曲线耗时，线性图](docs/performance/attachments/stage1-ed-4070ti-measured-linear.png)

#### RTX 4070 Ti 等效 CPU 核心数

按梅森指数和曲线族配对，将 RTX 4070 Ti 在 CGBN 和 NTT 中最快的实测主循环耗时与 4.0 GHz 单核 Prime95 比较。Edwards 和 Montgomery PARAM0 均覆盖至 262,139 位。 [等效核心数的计算口径](docs/performance/STAGE1.md#gpu-型号与-cpu-等效核心数)

![RTX 4070 Ti Stage1 等效 CPU 核心数，对数图](docs/performance/attachments/stage1-edwards-mont0-rtx4070ti-cpu-cores-log.png)

### Edwards Stage2

在原 CPU、CUDA 和 Prime95 的全位宽图上加入 ECM-ELF 0.85.4 的 CPU 4T GWNUM 和 EDS-GW，覆盖 318–32,560 位。共有位宽沿用原来的实际 B2。M6011 使用 27,567,389,850，其余档位使用 27,015,978,990。 [输入、样本和计时口径](docs/performance/STAGE2.md#edwards-全位宽对照)

![Edwards Stage2 历史与新版 CPU 4T 每曲线耗时，对数图](docs/performance/attachments/stage2-edwards-cpu-gpu-full-0854-overlay-log.png)

![Edwards Stage2 历史与新版 CPU 4T 每曲线耗时，线性图](docs/performance/attachments/stage2-edwards-cpu-gpu-full-0854-overlay-linear.png)

使用 `ecm_gui_v2.exe` 管理 Stage1 和 Stage2 worker、队列、进度和结果。见 [GUI v2 指南](docs/usage/GUI_V2.md)。

![GUI v2 worker 管理界面](docs/image/GUIv2-workers.png)

<a id="programs"></a>
## 程序与能力

Windows 本机构建统一使用 `ecm.exe`。CPU 两阶段由宿主直接执行。GPU 可通过 `--hardware gpu --gpu-backend cuda` 或 `--hardware gpu --gpu-backend opencl` 选择，宿主按需加载 `ecm_cuda.dll` 或 `ecm_opencl.dll`，两个模块都包含 Stage1 和 Stage2。 [本机构建](docs/usage/BUILD.md#构建入口) · [模块架构](docs/architecture/OVERVIEW.md#windows-本机两阶段-dll)

| 入口 | 支持的任务 | 输入与输出 |
| --- | --- | --- |
| `ecm.exe stage1` | CPU、CUDA、OpenCL 或 AMD XDNA 2 NPU 的 ECM Stage1。CUDA 另支持梅森数 P−1 Stage1 | 读取整数、表达式或 worktodo 队列，写入存档和检查点 |
| `ecm.exe stage2` | CPU 使用 libecm 或 GWNUM/polymult 续算 Edwards AM。CUDA 和 OpenCL 支持 Edwards AM 与归一化 Montgomery PARAM0 | 直接读取 Stage1 存档，或处理 `ECMSTAGE2`、`ECMSTAGE2N` 和 `ECMSTAGE2PART` 队列任务 |
| `ecm_gui_v2.exe` | Windows 图形界面 | 管理两阶段的 worker、队列、进度、日志和结果 |

Windows 本机构建和发布包均由 `ecm.exe stage1`、`ecm.exe stage2` 进入计算，按需加载同目录的 CUDA、OpenCL 或 GWNUM DLL。Stage2 默认按存档模数的位宽、曲线及可用后端选型。Edwards 从 4,096 位起优先尝试 GWNUM/polymult，较窄的 Edwards 优先尝试 GPU。 [Stage1 命令](docs/usage/STAGE1.md#程序与输入) · [Stage2 命令与选型](docs/usage/STAGE2.md#选择运行设备)

### 各 Stage1 后端

CUDA 的默认规则是 `gpu_algorithm = "ntt[8192:], cgbn[]"`。程序按剥除已知因子后的实际模数位宽，从左到右尝试可用后端。 [GPU 算法选择](docs/usage/STAGE1.md#gpu-算法选择)

- **CUDA CGBN** 支持 Edwards 和 Montgomery PARAM0、2、3，实际可用位宽由构建档位决定。PARAM0 使用 Suyama 曲线，默认走 ladder，可选 PRAC。 [Stage1 实现](docs/architecture/STAGE1.md)
- **CUDA NTT** 支持 Edwards 和 Montgomery PARAM0 的完整梅森数，以及保留原始梅森指数的合格余因子。余因子任务用完整梅森数做乘法，因子检查和存档使用实际余因子。CUDA 也可执行队列中的 `Pminus1` 任务，并按配置把存档交给 Prime95/Mprime。 [CUDA 全宽 NTT](docs/usage/STAGE1.md#cuda-全宽-ntt) · [P−1 Stage1](docs/usage/STAGE1.md#pm1-stage1)
- **CUDA 一线程一曲线** 支持最高 1,024 位的 Edwards NAF，通过 `--gpu-algorithm thread` 选择。 [CUDA 线程后端](docs/usage/STAGE1.md#cuda-edwards-一线程一曲线)
- **OpenCL** 支持 Montgomery PARAM3 和最高 1,024 位的 Edwards NAF。Edwards 每个工作项处理一条曲线，在设备上构建 NAF 字典。 [OpenCL Stage1](docs/usage/STAGE1.md#opencl-edwards) · [OpenCL 架构](docs/architecture/OPENCL.md#stage1-曲线执行)
- **CPU** 使用 GMP 标量或 AVX-512 IFMA 运行 Edwards 和 Suyama-Montgomery。IFMA 每批处理 8 条曲线。Windows x64 的 Montgomery PARAM0 可用 `--impl gwnum` 选择 `gwnum.dll`。 [CPU Stage1](docs/usage/STAGE1.md#程序与输入)
- **AMD XDNA 2 NPU** 在 Windows 上运行 Montgomery PARAM3 Stage1。使用 `--hardware npu --param m3`，并配置 IRON、Peano 和 XRT。 [NPU Stage1](docs/usage/STAGE1.md#amd-xdna-npu-montgomery-param3)

`gpucurves` 指任务请求的曲线数。GPU 实际运行批量取决于位宽、设备资源和所选内核，可用 `--gpu-info` 查看 CUDA 档位及建议批量。CPU IFMA 的并行批数最多为 `ceil(曲线数/8)`，标量路径按曲线分配任务。固定 σ 时，第 `i` 条曲线使用 `sigma+i`。

<a id="quick-start"></a>
## 快速开始

Windows 完整本机构建完成后，从仓库根目录进入 `build_local/bin/`。该目录包含 `ecm.exe`、GPU 模块和 GUI v2。使用发布包时，从解压后的程序目录运行。 [构建入口](#build)

```powershell
Set-Location .\build_local\bin
.\ecm.exe stage1 --help
.\ecm.exe stage2 --help
```

### 用队列跑通两个阶段

在程序目录下新建 `quickstart/`，将以下内容保存为 `quickstart/ecm.toml`。示例使用单条 CPU Edwards 曲线。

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

将以下任务保存为 `quickstart/worktodo.txt`。Stage 1 从文件名末尾的 `_1000.save` 读取 B1，Stage 2 的 B2 为 40,000。

```text
[Worker #1]
ECMSTAGE1=1,2,127,-1,"quickstart/e_m127_1000.save",40000,0,1
```

```powershell
.\ecm.exe stage1 --config .\quickstart\ecm.toml --worker 1
.\ecm.exe stage2 --config .\quickstart\ecm.toml --worker 1 --once
```

Stage 1 生成 `quickstart/e_m127_1000.save`，并把 `ECMSTAGE2` 任务追加到同一队列。Stage 2 处理一项任务，两阶段的完成记录写入 `quickstart/worktodo.finished.txt`。 [任务格式与路径规则](#queues)

### 直接提交 Stage 1 整数

用标准输入传入十进制整数或整数表达式，位置参数为 B1 和可选的 B2。下面是运行单次 Stage 1 的示例。完整本机构建可用 `--gpu-backend cuda` 或 `--gpu-backend opencl` 选择 GPU 模块。 [Stage 1 命令与后端选项](docs/usage/STAGE1.md#程序与输入)

```powershell
'(2^127-1)' | .\ecm.exe stage1 --config .\quickstart\ecm.toml --hardware cpu --param e -gpucurves 1 -save .\quickstart\direct.save 1000 0
```

CUDA 可用 `ecm.exe stage1 --hardware gpu --gpu-backend cuda --gpu-info --bits 5240` 查询档位和建议批量。OpenCL 算子和运行时选项见 [OpenCL Stage 1](docs/usage/STAGE1.md#opencl-edwards)，微基准构建入口见 [OpenCL 工具脚本](tools/build/internal/build_opencl_tools.ps1)。

<a id="cpu-stage1"></a>
## CPU Stage1 配置教程

在 `[stage1]` 设置 `target = "cpu"`，并按任务选择曲线和标量。固定 N、B1、σ、参数化和标量约定后，可与其他实现对照 Stage 1 最终点。 [CPU Stage 1 用法](docs/usage/STAGE1.md#程序与输入)

| 用途 | 配置 |
| --- | --- |
| GMP-ECM Suyama PARAM0 对照 | `param = "m0"`，`montgomery_lcm_multiplier = "1"` |
| Prime95 Suyama 交接 | `param = "m0"`，`montgomery_lcm_multiplier = "12"` |
| Atkin–Morain Edwards | `param = "e"`，固定使用 `48·lcm(1…B1)`，窗口由 `edwards_naf_window_bits` 控制 |
| Edwards 通用模数的 IFMA 归约 | `cpu_implementation = "simd"`，`cpu_simd_reduction = "montgomery"` |

`cpu_implementation = "auto"` 按位宽、批量和硬件能力选择算术。显式选 `simd` 需要 AVX-512 IFMA，每批处理 8 条曲线。`stage1_cpu_threads = 0` 自动选择线程数，显式线程数仍受待运行曲线或批数限制。 [CPU 配置键](docs/ECM_TOML_REFERENCE.zh-CN.md#cpu_implementation)

<a id="queues"></a>
## 队列、worker 与交接

`--worker N` 同时选择 TOML 的 `[worker.N]` 覆盖和 worktodo 的 `[Worker #N]` 分区。同一 worker 同时由一个进程消费。相对路径的基准取决于设置入口。 [Stage 1 TOML 与 worker](docs/usage/STAGE1.md#共用-toml-与-worker) · [Stage 2 路径规则](docs/usage/STAGE2.md#toml-与路径)

| 路径来源 | 相对路径基准 |
| --- | --- |
| TOML 的共用队列、完成记录、日志及 Stage 2 路径 | TOML 所在目录 |
| Stage 1 的 `--config`、TOML 的 `stage1_save_dir`、`ECMSTAGE1` 中的存档文件名 | Stage 1 程序所在目录 |
| Stage 2 的显式 `--config`、单次运行的存档路径（如 `--save`） | 当前工作目录 |

### Worktodo 格式

`ECM`、`ECM2` 和 `ECMSTAGE1` 交给 Stage 1。`ECMSTAGE1` 的文件名提供 B1，`e_`、`m0_`、`m2_`、`m3_` 前缀覆盖 TOML 的曲线设置。`Pminus1` 由 CUDA Stage 1 处理，使用独立的梅森数任务格式。 [P−1 队列格式](docs/usage/STAGE1.md#pm1-stage1)

```text
ECM|ECM2=[AID,]k,b,n,c,B1,B2,count[,"factors"]
ECMSTAGE1=[AID,]k,b,n,c,"save",B2,skip,count[,"factors"]
ECMSTAGE2=[AID,]k,b,n,c,"save"[,B2][,skip][,count][,"factors"]
ECMSTAGE2N=[AID,]"save"[,B2][,skip][,count][,"factors"]
ECMSTAGE2PART=[AID,]k,b,n,c,"save",B2,skip,count[,"factors"]
```

AID 可省略。填写时使用 32 位十六进制字符。多个已知因子用逗号分隔，并作为最后一个双引号字段。Stage 2 的 B1 从存档读取。`ECMSTAGE2` 用原始表达式和已知因子核对模数，`ECMSTAGE2N` 直接使用存档中的模数。普通 Stage 2 任务的 `skip` 默认为 0，`count` 省略或为 0 时读完剩余记录。`ECMSTAGE2PART` 要求显式 `skip` 和正数 `count`。 [Stage 2 队列语法](docs/usage/STAGE2.md#队列语法) · [分批交接](docs/usage/STAGE2.md#分批交接)

### 自动交接与恢复

`[stage1] handoff_mode = "ecm-elf"` 默认在当前 worker 的队列末尾追加 Stage 2 任务，引用实际存档的绝对路径和对应的曲线范围。`handoff_workers` 和 `handoff_worktodo_file` 可改投其他 worker 或队列。设为 `"off"` 时只保存 Stage 1，设为 `"prime95"` 时按配置向 Prime95/Mprime 交付兼容任务。 [交接规则](docs/usage/STAGE1.md#自动交接到-stage2)

完成的 `.save` 保存供 Stage 2 使用的点和任务字段。运行中的 checkpoint 保存未完成的点状态和标量游标。中断后在兼容后端重跑原任务即可尝试恢复。各曲线和参数化的兼容条件见 [存档格式](docs/architecture/SAVE.md) 和 [检查点格式](docs/architecture/CHECKPOINT.md)。

<a id="stage2"></a>
## Stage2 续算与调优

按队列运行时用 `ecm.exe stage2 --config FILE --worker N --once` 处理一项任务。直接读档时，可用 `--skip-curves` 和 `--curves` 选取记录。以下直接读档与快速开始里的队列续算是同一条曲线的两种入口。

```powershell
.\ecm.exe stage2 --config .\quickstart\ecm.toml --hardware cpu --save .\quickstart\e_m127_1000.save --b2 40000
```

`[stage2] hardware = "auto"` 按 `stage2_algorithm`、存档位宽和曲线能力选择后端。可用 `--hardware gpu --gpu-backend cuda` 或 `--hardware gpu --gpu-backend opencl` 固定 GPU 后端。CUDA 和 OpenCL 分别编号。CUDA 可用 Stage 1 的 `--gpu-info -d N` 核对设备，OpenCL 可用 `ecm.exe stage2 --hardware gpu --gpu-backend opencl --list-devices` 列出设备。 [设备选择](docs/usage/STAGE2.md#选择运行设备)

B2 依次取非零的命令行值、任务值和 TOML `b2`，然后才应用 `b2_ratio`。CUDA 的 Auto B2 还要求启用自动选界，并有适用的 Stage 1 成本和 Stage 2 成本数据。CUDA 可用 `--tune ntt` 测量 NTT 算子，或用 `--tune ecm --tune-save FILE --tune-b2 B2` 测量完整 Stage 2。 [B2 优先级](docs/usage/STAGE2.md#队列语法) · [CUDA 调优](docs/usage/STAGE2.md#规划与依据) · [Auto B2](docs/architecture/AUTO_B2.md)

<a id="build"></a>
## 构建与发布

Windows 本机构建脚本从仓库根目录运行，产物按组件放在以下目录。 [构建参数与本机依赖](docs/usage/BUILD.md#构建入口)

| 构建入口 | 可运行目录 |
| --- | --- |
| [完整本机构建](tools/build/build_local.bat) | `build_local/bin/` |
| [CPU](tools/build/build_cpu_local.bat) | `build_local/cpu/bin/` |
| [CUDA](tools/build/build_cuda_local.bat) | `build_local/cuda/bin/` |
| [OpenCL](tools/build/build_opencl_local.bat) | `build_local/opencl/bin/` |
| [GUI v2](tools/build/build_gui_v2_local.bat) | `build_local/gui-v2/bin/` |

Windows x64 的 [cu11.8 发布脚本](tools/build/build_release_cu11.8.bat) 用于 Maxwell、Pascal 和 Volta，[cu12.6 发布脚本](tools/build/build_release_cu12.6.bat) 用于 Turing 及更新显卡。默认构建缓存位于 `build_dev/`，发行包位于 `release/`。Linux x86-64 发布使用 [build_release_linux.sh](tools/build/build_release_linux.sh)。 [显卡与选包](docs/usage/BUILD.md#gpu-型号与发布包选择) · [Windows 发布](docs/usage/BUILD.md#完整发布与按需加载) · [Linux 发布](docs/usage/BUILD.md#linux-x86-64-发布)

<a id="android-tools"></a>
## Android、GUI 与附带工具

Android 工程位于 [Android/ECM](Android/ECM)。在 Android Studio 打开后，可在兼容设备上运行 OpenCL Stage 1、设备探测和算子微基准。原生分解使用 GMP，OpenCL 运行库由系统提供。 [Android 构建与 16 KB 页支持](Android/README.md) · [Android ECM 用法](Android/ECM/README_ECM_FACTORIZATION.md)

Windows 的 GUI v2 默认使用 DX11，可用同一份 `ecm.toml` 管理两阶段 worker、队列、进度和结果。 [GUI v2 构建与配置](docs/usage/GUI_V2.md#构建与启动)

- [ecm_dataset](tools/ecm_dataset/README.md) 管理梅森数、因子和 σ 数据。
- [ecm_report](tools/ecm_report/README.md) 汇总 PrimeNet ECM 进度与结果。
- [ecm_prob](tools/ecm_prob/README.md) 提供成功率和有效除子模型。
- [工具目录](tools/README.md) 索引基准、诊断和回归验证入口。

![指数 1–20,000 的 PrimeNet ECM 进度示例](docs/image/ecm_progress_1-20000_factored_overlay.png)

以下为有效除子与成功率的示例。 [模型和适用条件](tools/ecm_prob/README.md)

![有效除子与因子位宽](docs/image/emp_d_eff_vs_bit.png)

| 成功率与因子位宽 | 成功率与 B1 |
| --- | --- |
| ![实测成功率与因子位宽](docs/image/emp_success_vs_bit.png) | ![实测及预测成功率与 B1](docs/image/success_vs_B1.png) |

<a id="docs-layout"></a>
## 文档与仓库布局

- [测试指南](test/README.md) 说明如何从仓库根目录运行 `python -B test/run.py quick`，按领域选取回归测试，以及查看单项日志。
- [文档目录](docs/README.md) 汇总用法、架构与性能依据。[配置维护](docs/architecture/CONFIGURATION.md) 说明如何从 [配置定义](config/ecm_options.json) 生成模板和参考文档。
- [架构总览](docs/architecture/OVERVIEW.md) 从 [命令行入口](src/main.cpp) 追踪到 [共用阶段逻辑](src/common)，以及 [CPU](src/cpu)、[CUDA](src/cuda)、[OpenCL](src/opencl) 和 [XDNA](src/xdna) 后端。
- [数学与第三方参考](docs/reference/README.md)和 [NPU 架构](docs/architecture/NPU/README.md) 提供推导和研究资料。本机的论文与译述位于 `docs/paper/`。
- 实验日志、汇总数据与生成图表分别位于本机的 `data/experiments/`、`data/benchmarks/` 和 `data/figures/`。外部源码检出放在 `.refactor/`。

<a id="license"></a>
## 依赖与许可

项目基于 [GMP-ECM](https://gitlab.inria.fr/zimmerma/ecm)，CUDA 多精度算术使用 CGBN，Windows 图形界面使用 Dear ImGui。各平台依赖见 [构建与发布](docs/usage/BUILD.md)，项目许可见 [LICENSE](LICENSE)。

- **GWNUM / polymult** 来自 Prime95/Mprime，用于曲线初始化、CPU Montgomery PARAM0 Stage 1 和 Edwards CPU Stage 2。常规发布包提供加载接口，Windows 用户可从上游 Prime95 31.6 源码归档在本地构建可选的 `gwnum.dll`。GWNUM 适用上游专用许可条款。 [本地构建](docs/usage/BUILD.md#cpu-stage1-本地-gwnum-316) · [许可与分发](docs/reference/GWNUM_LICENSE.md)
- **PRPLL（GpuOwl）** 的 CUDA 规划与内核源码随仓库提供，用于宽位 Edwards ECM 和 Pollard P−1 的 Stage 1。仓库保留上游 GPL-3.0 许可证和源码声明。 [源码说明](third_party/prpll/README.md) · [PRPLL 许可证](third_party/prpll/LICENSE)
