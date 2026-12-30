# 构建与发布

工具位于 `tools/build/`。Windows 从任意目录调用 PS1，或双击 BAT；BAT 转交参数，无参数运行结束后暂停。默认值由 PS1 维护；两个按 CUDA 版本命名的 release BAT 固定传入对应 profile 与 `-Jobs 16`。

工具链查找、依赖路径和测试开关见 [构建与辅助工具环境变量](ENVIRONMENT_TOOLS.md)。

Stage1 CUDA 所需 CGBN 头文件位于 `third_party/cgbn/include`；CMake 通过 `CGBN_INCLUDE_DIR` 指向该目录，需要其他安装位置时可在配置时覆盖。

## 构建入口

Windows 本机构建按后端组织。入口均使用同一个 CMake 宿主和 GWNUM 缓存。

- `tools/build/build_cpu_local.bat` 生成 `build_local/cpu/bin/`，包含 CPU 两阶段宿主和 `gwnum.dll`。
- `tools/build/build_opencl_local.bat` 生成 `build_local/opencl/bin/`，在 `ecm.exe` 同目录部署 `ecm_opencl.dll` 和 `resource/opencl/`。
- `tools/build/build_cuda_local.bat` 生成 `build_local/cuda/bin/`，在 `ecm.exe` 同目录部署 `ecm_cuda.dll`。默认 `-Arch 89`，可指定其他工具链支持的架构。
- `tools/build/build_gui_v2_local.bat` 生成 `build_local/gui-v2/bin/`，包含宿主、GUI v2、资源和 TLS 依赖。
- `tools/build/build_gui_v3_local.bat` 生成 `build_local/gui-v3/bin/`，包含宿主、GUI v3、WebView2Loader、资源和 TLS 依赖。
- `tools/build/build_local.bat` 生成完整的 `build_local/bin/`。`ecm.exe`、两份 GPU DLL、`gwnum.dll`、`ecm_gui_v2.exe` 和 `ecm_gui_v3.exe` 位于同一目录。构建结束时打印已部署的 GPU DLL 路径。

直接调用 PowerShell 时，使用 `tools/build/build_local.ps1 -Component All|Cpu|OpenCl|Cuda|GuiV2|GuiV3` 选择同样的组合。CUDA 使用 `-CudaRoot`，OpenCL 使用 `-OpenClRoot`，两个 GUI 使用 `-OpenSslRoot`。包含 GUI v3 的构建还需解压的 WebView2 SDK，按 `-WebViewSdk`、`WEBVIEW2_SDK`、`.refactor/WebView2` 顺序查找。宿主构建需要 MSVC x64、GMP-ECM 源码、OpenMP 和本地 GMP。GWNUM 使用 `.refactor/p95v3106b01.source/gwnum` 中的厂家头文件与库，本地完整诊断需要 PARI 运行时。 [GWNUM 构建](#cpu-stage1-本地-gwnum-316) · [PARI 依赖](#共享-pari-诊断依赖)

重复运行同一 local 入口时，若 Git 版本、源码、资源、生成脚本、依赖与工具链配置的摘要均未变，脚本会检查上次成功构建的记录、组件输出及每个已安装文件。全部匹配时只输出一条校验汇总，跳过 CMake 配置、编译和部署。修改已有的 `ecm.toml` 或 `worktodo.txt` 不影响复用。需要重新执行常规增量构建和部署检查时使用 `-NoReuse`，已有对象仍可复用。

各 local 入口在 `build_local/runtime-staging/<组合>/reuse.json` 分别记录成功构建。首次运行、记录缺失或校验失败时执行常规流程。实际编译结束后、部署前，脚本将源码、头文件和生成资源输入的内容与构建前的摘要逐项比较。命中完整复用时跳过这一步。

构建期间检测到文件新增、删除或内容变化时，脚本按 NMake 或 Ninja 的依赖记录使相关对象失效，并自动重跑一次所选组合的增量构建。即使首次编译或链接失败，也会执行检查。未发生变化的编译错误直接报告。重试期间输入再次变化时，脚本使受影响的缓存失效并停止部署，待编辑结束后再运行原入口即可。重试前的组件日志保存在 `build_local/logs/<组件>.log.first`。依赖记录只在检测到变化时读取，未列在记录中的依赖由构建工具在重新配置时处理。两次检查之间修改又恢复原内容的短暂变化无法由摘要识别。

部署时先静默检查暂存文件，再并行核对安装目录，只替换缺失或内容变化的文件。默认使用 8 个检查线程，每检查 10 个文件输出一次进度。各输出目录的 `build-manifest.json` 记录部署摘要，完整构建另写 `build_local/local-build.json`。部署期间输入再次变化时，本轮不保存复用记录。

组件对象保存在 `build_local/<组件>/objects/<profile>/`。profile 由工具链、GMP 和该后端的编译参数决定。Ninja 可用时主机及 GPU 模块使用 Ninja，其他情况使用 NMake。完整入口和子入口共用组件对象。调整 `-Jobs`、`-VerifyJobs` 或 `-OutputInterval` 不影响复用。使用 `-Verbose` 可查看对象目录。本机构建按 UTF-8 读取编译器输出，组件日志位于 `build_local/logs/`。

[PRP-CF](PRP_CF.md) 随 Stage1 构建。各 local 入口部署前都用暂存的 `ecm.exe prpcf --check` 预检固定的 Type 5 任务。开发验证直接使用同一目录下的宿主、后端模块和运行时资源。

### 初始工作流

首次部署时，根目录的 `ecm.toml` 只写配置版本、`worker_count = 1` 和两阶段的 `hardware`，行末标出可选值。程序默认从配置目录的 `worktodo.txt` 读取任务。重复 local 构建保留这两个文件。新发布包请解压到新目录，升级时保留自己的配置和队列。

以 Windows 统一包为例，以下两种用法都无需指定配置路径、Worker 或设备。

- **队列运行**。将任务写入 `worktodo.txt` 后执行 `.\ecm.exe`。Stage1 自动读取 Worker 1 的任务，队列为空时正常退出。需要继续处理交接的 `ECMSTAGE2` 行时，运行 `.\ecm.exe stage2`。
- **单次运行**。在 PowerShell 执行 `'2^127-1' | .\ecm.exe 20`。数字从标准输入读取，`20` 是必填的 B1。CPU 和 GPU 默认运行 1 条曲线，单次命令不消费队列。

| 构建或包型 | 初始 `ecm.toml` |
|---|---|
| Windows 完整 local、CPU local、GUI v2 local、统一 DLL 发布包 | [CPU 版](../../config/ecm.cpu.default)，两阶段均使用 CPU |
| Windows CUDA local、OpenCL local、独立 CUDA 阶段包和分离式 CUDA 发布包 | [GPU 版](../../config/ecm.gpu.default)，两阶段均使用 GPU，默认选择设备 0，后端自动选择 |
| Linux 完整包 | CPU 版。随包的 `ecm_stage2` 是 CPU 程序 |
| 仅含 GUI v2 的独立包 | 提供两版模板，不创建工作流或安装计算程序 |

CPU 和 GPU 模板均使用相对路径，默认关闭 PrimeNet 和 GUI 的 Worker 自动启动。构建时会刷新以下参考文件和示例，请把自己的配置和队列保存在根目录的 `ecm.toml` 和 `worktodo.txt` 中。

| 包内路径 | 用途 |
|---|---|
| [`ecm.readme.toml`](../../config/ecm.readme.toml) | 列出全部公开配置项。每项行末标明类型、取值范围和内置默认值，下方依次为英文和中文说明。建议按需复制单项，整份替换会把原本隐式的选项设为显式值 |
| [`example/ecm.example.toml`](../../config/ecm.toml.example) | 通用示例，可选键已注释，按需取消注释 |
| [`example/ecm.cpu.toml`](../../config/ecm.cpu.toml)、[`example/ecm.gpu.toml`](../../config/ecm.gpu.toml) | 单 Worker 的常用配置 |
| [`example/worktodo.txt`](../../config/worktodo.example.txt) | 供挑选的示例任务，不会自动加入工作队列 |

逐项说明见[配置参考](../ECM_TOML_REFERENCE.zh-CN.md)。

**试用队列**时，打开随包的 [`example/worktodo.txt`](../../config/worktodo.example.txt)，挑选需要的任务行复制到包根的 `worktodo.txt`。已有队列请将任务行放入相应的 Worker 分区。首次部署不会自动加入示例任务。

示例使用 `[Worker #1]`，每组按梅森指数由小到大排列。三种 ECM 格式各 5 条，合计覆盖 1,511～479,971 位。`Pminus1=`（PM1）另有 6 条，覆盖 2,003～19,590,839 位，需要 GPU。三种 ECM 格式均写明 B2，便于 OpenCL Stage2 直接读取。建议先选一条较小的任务。大指数样本的运行时间和内存需求因设备而异。

指数和部分已知因子来自[本地测试数据集](../../tools/ecm_dataset/README.md)、[任务样本](../../tools/ecm_worktodo/assignment_sample.csv)、[Prime95 基准](../../tools/benchmarks/prime95/)、[Stage1 基准日志](../performance/STAGE1.md#按版本比较-gpu-stage1-吞吐)和[完整梅森数测试记录](../performance/STAGE1_MERSENNE_NTT.md)。其中 14 条任务附有已核对的因子，7 条使用完整梅森数。示例统一采用小批量参数，不含分配 ID。行末的引号字段可列出一个或多个已知因子。省略该字段仅表示本行没有提供因子。

**切换模板**时先停止 Worker。全新工作流可将 `example/ecm.cpu.toml` 或 `example/ecm.gpu.toml` 复制为程序目录的 `ecm.toml`。已有工作流要保留其他设置时，只修改 `[stage1]` 和 `[stage2]` 下的 `hardware`，并检查现有 Worker 的覆盖项。构建会刷新 `example/` 下的配置和队列示例，请把自己的设置和任务保存在包根目录。GPU 版需要相应的模块、驱动和设备。仅有 CPU 程序时不能通过换模板获得 GPU 支持。

### 本机后端与开发入口

Windows 的 `build_local.bat` 和 `build_cuda_local.bat` 只编译 **不超过 10240 位** 的 CUDA Stage1 CGBN 内核，包括 Edwards、Montgomery PARAM0/2/3 和 PARAM0 PRAC。位数指内核容器档位，具体任务仍需满足对应档位的容量要求。需要更大档位时使用 Release 构建。Local 从 `src/cuda/dispatch/tiers.def` 选出档位并写入缓存标识，首次切换时会重新编译 CUDA 模块。

此限制不影响 Edwards thread、CUDA NTT 或 Stage2。随包部署 FFT3161 需要的 NVRTC 运行库。OpenCL DLL 支持原生 Edwards 和 Montgomery PARAM3。两份 DLL 均可执行 Stage1 直接任务、队列和续算，也包含对应的 Stage2 引擎。CPU、CUDA 和 OpenCL 均从 `ecm.exe` 进入，GPU 使用 `--hardware gpu --gpu-backend cuda|opencl`。 [模块边界](../architecture/OVERVIEW.md#windows-本机两阶段-dll) · [Stage1 使用](STAGE1.md) · [Stage2 使用](STAGE2.md)

独立开发和发布仍有 `build_stage1_dev.ps1/.bat`、`build_stage2_dev.ps1/.bat`、`build_stage1_release.ps1/.bat`、`build_stage2_release.ps1/.bat`。完整发布用 `build_release_cu11.8.bat`、`build_release_cu12.6.bat` 或双包入口 `build_release.ps1/.bat`。两阶段发布子入口均构建共用的 CUDA DLL。独立 worker 的构建实现位于 `tools/build/internal/`，供开发和专项诊断使用。

## 应用与界面构建边界

命令行、后端 DLL 和独立工作程序使用 `src/application/` 下的阶段驱动。两版界面分别从 `src/gui/legacy/`、`src/gui/v2/` 构建，共用 `src/gui/shared/`。PrimeNet 与 GUI 直接编译 `src/io/toml_file.cpp`。配置生成头在 `src/io/generated/`，从 `config/ecm_options.json` 更新。

变更入口或编译清单后，先运行 `python -B test/architecture/test_main_flow_boundaries.py --output data/experiments/<新目录>` 检查私有头依赖，再分别构建受影响的宿主、模块和独立界面。已有 CMake 缓存绑定其他源码目录时选用新的输出目录。目录职责详见[架构说明](../architecture/OVERVIEW.md#源码归属与维护)。

## 桌面资源目录

桌面程序按安装位置查找资源。移动安装包时保留相对目录。包型只携带自身需要的成员，目录约定见 [resource_layout.json](../../config/resource_layout.json)。

| 目录 | 用途 |
| --- | --- |
| `example/` | [CPU 和 GPU 单 Worker 配置与示例队列](#初始工作流)。实际配置和工作队列保留在包根目录。 |
| `resource/opencl/` | OpenCL 内核。Stage1 支持 `--kernel-root`。独立 Stage2 只需对应子集。 |
| `resource/xdna/` | worker、相邻脚本和算术头文件，保留内部相对路径。 |
| `resource/pari/` | `libpari.dll`、`provenance.json` 和 `data/seadata/`。仅使用 SEA 表的模式无需 DLL。 |
| `resource/gui/assets/` | GUI 皮肤和随附说明。 |
| `localization/v2/` | 可编辑语言文件，沿用包根目录与原有重载方式。 |

安装根存在 `resource/` 时使用新布局，缺失的成员不会从旧布局补入。旧安装仍可读取原有资源目录。后端 DLL 位于 `backends/` 时，优先以安装根查找新布局。主程序、直接依赖库、配置与工作文件维持原有位置。Android 继续使用 `assets/kernels/opencl`，生产内核仍由 `src/opencl/resources/` 提供。

### 运行测试

从仓库根目录运行 `python -B test/run.py quick`。构建宿主后，用 `--bin` 指向实际部署目录，例如 `python -B test/run.py standard --bin build_local/cpu/bin`。各集合的覆盖、运行条件和失败排查见[测试指南](../../test/README.md)。

`ECM_BUILD_TESTS` 控制 [test/CMakeLists.txt](../../test/CMakeLists.txt) 中的原生目标及 OpenCL PRPLL 探针。首次配置时默认跟随 `ECM_BUILD_TOOLS`，复用构建目录时可分别显式指定。独立 GUI 与 PrimeNet 夹具需显式构建，见[编译原生测试程序](../../test/README.md#编译原生测试程序)。

修改打包脚本可运行 `python -B test/run.py packaging.contracts`。生成正式包后，按[发布包验证](../../test/README.md#发布包验证)核对实际目录、ZIP 和配套清单。

## WSL 2 本机构建

在 Windows 双击 `tools\build\build_linux_local.bat` 即可启动完整 Linux local 构建。它使用默认 WSL 发行版，也可从环境变量 `ECM_WSL_DISTRO` 指定，例如 `Ubuntu`。双击构建结束后暂停，带参数运行时直接返回退出码。也可以直接在 Ubuntu WSL 2 或 Linux x86-64 运行同一个 Bash 入口。

```powershell
.\tools\build\build_linux_local.bat --arch 89 --jobs 6
```

```bash
bash tools/build/build_linux_local.sh --arch 89 --jobs 6
```

默认输出在 `build_local/linux/sm89-ntt/`。同目录的 `ecm` 提供 CPU 和 OpenCL Stage1，`ecm_cuda` 提供 CUDA NTT 和 Edwards thread Stage1，`ecm_stage2` 提供 CPU Stage2。CUDA 保留 PRPLL 和 CGBN 辅助求逆，省去独立 CGBN 和 PARAM0 PRAC/resident 主循环。程序可以通过 `./ecm stage2` 或 `./ecm stage1 --hardware gpu --gpu-backend cuda` 切换至相邻的工作程序。OpenCL GPU 需要 WSL 能枚举的 ICD。

Stage1 可从队列运行普通 `PRP=`、带已知因子的 PRP-CF，以及相应的 `PRPDC=` 任务。可用 `./ecm prpcf --check worktodo.txt` 预检，直接命令见 [PRP-CF](PRP_CF.md)。构建结束时两个 Stage1 程序都检查固定的普通 PRP 和 PRP-CF 样例。首次运行脚本会预置 CPU 版 `ecm.toml` 和空队列，已有配置、队列和计算数据继续保留。

本机构建使用 Linux CMake、GNU Make 和 GCC。CUDA 默认从 `/usr/local/cuda/bin/nvcc` 取工具链，可用 `ECM_NVCC` 指定。默认架构为 `sm_89`，并行数默认为 6；也可用 `ECM_BUILD_JOBS` 指定默认并行数。`--build-dir` 可选独立输出目录。CUDA Stage1 需要 Linux CUDA Toolkit 和 `third_party/cgbn/include`。WSL 从 Windows 驱动获取 CUDA 设备。在 WSL 安装 Toolkit 时选择仅含工具链的包。 [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#installing-the-cuda-toolkit)

Ubuntu 依赖包括 `build-essential cmake git python3 util-linux libgmp-dev libssl-dev ocl-icd-opencl-dev`。CPU Stage2 另需 `autoconf automake libtool` 和 [GMP-ECM 源码](EDWARDS_CPU_STAGE2.md#构建与运行)的 Git checkout。脚本从 `.refactor/gmp-ecm` 的 HEAD 提取源码，可用 `--libecm-source` 指向其他 checkout。GMP-ECM 通过 Autotools 生成 Linux 配置并启用 OpenMP，CMake 链接 Ubuntu 的 GMP 与生成的 `libecm.a`。CPU Stage2 支持 `auto`、`plain` 和 `ntt`。如需在 `ecm` 中启用 PrimeNet HTTPS，构建前安装 `libcurl4-openssl-dev`。

可用 `--component stage1` 构建两份 Stage1 程序，或使用 `--component stage2` 单独构建 CPU Stage2。原 `build_stage1_wsl_local.sh 89` 和 `build_stage2_wsl_local.sh` 继续可用，输出目录分别为 `build_local/linux/stage1-sm89/` 和 `build_local/linux/stage2-cpu/`。

CUDA Stage2 的完整 CLI 移植涉及曲线子进程的清理和输出捕获、GPU 队列的跨进程同步，以及调优文件和环境变量读取。探针直接调用同一个生产算术入口，用于独立检查 WSL 上的 CUDA 计算。 [子进程](../../src/application/stage2/process.cpp) · [任务调度](../../src/application/stage2/task.cpp) · [规划与调优](../../src/application/stage2/gpu_planning.cpp)

```bash
mkdir -p build_stage2_wsl_cuda_probe
printf '*\n' > build_stage2_wsl_cuda_probe/.gitignore
cmake -S . -B build_stage2_wsl_cuda_probe -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="${ECM_NVCC:-/usr/local/cuda/bin/nvcc}" \
    -DECM_CUDA_ARCHITECTURES=89-real -DECM_ENABLE_CUDA=ON \
    -DECM_BUILD_CUDA_STAGE2_PROBE=ON -DECM_BUILD_TOOLS=OFF
cmake --build build_stage2_wsl_cuda_probe --target relocation_probe --parallel 4
```

从计算目录读取已有 Edwards 存档时，可以用同目录的 local 程序启动 CPU Stage2。

```bash
./build_local/linux/sm89-ntt/ecm stage2 --config ecm.toml \
    --save stage1.save --b2 40000 --backend plain
```

## Linux x86-64 发布

从 Ubuntu WSL 2 或同工具链的 Linux x86-64 环境调用以下入口。除了本机构建依赖，发布还使用 Python 3.11+、GNU binutils 的 `readelf` 和 util-linux 的 `flock`。默认配置为 `sm_75` SASS、`compute_75` PTX 和 8 个并行任务。脚本检测实际安装的 Linux CUDA 工具链，通过 `--arch` 和 `--ptx-arch` 选择它支持的目标。`--ptx-arch none` 只生成 SASS。

```bash
bash tools/build/build_release_linux.sh
bash tools/build/build_release_linux.sh --skip-build --skip-package
bash tools/build/build_release_linux.sh --backends all --arch 89 --ptx-arch 89
```

第一条命令构建并打包默认的 `--backends ntt`，第二条复核该配置的现有组件，第三条构建 CUDA Stage1 全后端包。构建目录默认为 `build_dev/linux/<profile>/`，包目录、`.tar.gz` 和摘要默认为 `release/ecm-elf-<版本>-<profile>-linux-x64*`。NTT 配置的 `<profile>` 以 `-ntt` 结尾。使用 `--build-root`、`--out` 指定独立目录。相同名称的发布产物保留原样，重新打包使用新的输出目录。可使用 `--skip-package` 只构建和验证组件。

- `--backends ntt` 的运行包和解包目录各只有一个可执行文件 `ecm`。将它放进有 `ecm.toml` 和 `worktodo.txt` 的工作目录即可运行 `./ecm`。它提供 CUDA NTT Stage1 和 CPU Stage1。CUDA NTT ECM 覆盖 Edwards 和 Montgomery PARAM0，保留 Edwards 初始化需要的 CGBN 辅助求逆。直接调用 CMake 可给 CUDA worker 设置 `-DECM_CUDA_STAGE1_BACKENDS=ntt`。对应源码、许可和构建清单随同名 `.sources.tar.gz` 发布。
- `--backends all` 使用 CUDA Stage1 模块生成器和 GNU Make 并行编译各曲线、param 和容器单元，启用 PARAM0 PRAC。全后端包包含 CUDA Stage1 `ecm_cuda`、OpenCL/CPU Stage1 `ecm`、CPU Edwards Stage2 `ecm_stage2`、OpenCL 资源、配置模板和对应源码。完整的 CUDA Stage2 worker 使用 Win32 宿主层，Linux 可用单曲线探针检查计算引擎。
- Linux 本机脚本按 CMake/Make 依赖和时间戳增量构建。Linux 发布先按编译命令、编译器依赖文件、源码和对象的 SHA-256 核验，再交给 Make。命令或内容改变的单元重编。新增输入路径时，保守地重新验证依赖选路。各阶段构建完毕后重新核对输入，构建目录保留 `verified-build.json`。Windows 的严格 `HostOnly` 入口由 PowerShell 提供。
- 打包核验 ELF、版本和 CUDA 镜像。NTT 配置核对已编译源文件清单，全后端配置逐个核对分档模块的镜像。`release-manifest.json` 记录后端配置、SONAME 和构建机 glibc 版本。用于其他发行版或显卡时按实际依赖和运行资格验收。

0.85.21 单文件包在 Ubuntu 24.04 WSL 2 以 CUDA 12.9 构建。镜像检查确认 `sm_75` SASS 和 `compute_75` PTX。RTX 4060 Laptop 以强制 PTX JIT 运行 `./ecm`，完成一条 M12011、B1=1000 的 Edwards NTT Stage1 队列任务并生成 `.save`。记录位于 `data/experiments/linux_release_single_ecm.log` 和 `data/experiments/linux_release_single_ecm_smoke.log`。该单文件包的 T4 原生运行待验证。

## 默认策略

GUI v3 通过 `tools/build/build_gui_v3.ps1` 单独构建。桌面端直接加载工作流，浏览器入口按需开启。所需 SDK 和独立 ZIP 的生成方式见 [GUI v3](GUI_V3.md#预览和构建)。

GUI v2 使用独立入口`tools/build/build_gui_v2.bat`，默认生成`build_local/gui-v2`。常规目标包含群阶分析助手及匹配的GMP DLL，无需CUDA；依赖准备方式见 [GMP 与打包](#gmp-与打包)。`tools/build/package_gui_v2.ps1`是独立GUI候选打包入口，会附带对应GMP源码/许可；与下文计算worker的release策略分开，详见[GUI v2](GUI_V2.md#构建与启动)。

Worker HTTPS 服务链接 vcpkg 的 x64-windows OpenSSL 3。通过 `-OpenSslRoot` 指定安装前缀，本机构建默认使用 `D:/code/vcpkg/installed/x64-windows`。输出和独立 GUI 包带有两个 OpenSSL DLL 及许可。完整发布包的 GUI 和 OpenCL 组件共用同一套 OpenSSL 运行库，打包时核对摘要。各工作流的证书和私钥由部署者配置。 [Worker 网页服务](GUI_V2.md#worker-网页服务)

Stage1 本机、开发与发布构建使用完整位宽和曲线族、通用 Montgomery、TPB128 及分档寄存器策略，并默认编译 PARAM0 PRAC 和 resident ladder。直接调用 CMake 时 `ECM_CUDA_ENABLE_PRAC` 也默认为 ON。本机及开发可通过 `-EnablePrac:$false` 省去两者，`-Tiers` 可限制容器档位。运行时默认使用 ladder，可在 TOML 中为 PARAM0 启用 PRAC。见 [Stage1 设置](STAGE1.md#cuda-cgbn-montgomery-param0)。

PRAC 的标准实例按受支持的 PARAM0 容器位宽与 TPI 生成，每档编译域导入、域导出、resident ladder 和 PRAC 等模式。搜索级别只改变主机生成的链计划，切片深度只改变这些内核的提交方式。Stage1 默认 local 在固定目录内切换 PRAC。普通 PARAM0/2/3 和 Edwards 的编译命令与依赖保持一致，经正常预检可直接复用。开启时编译缺失或失效的 PRAC 模块并链接，关闭时链接提示实现。实验变体的裁剪方案见 [PRAC 构建拆分计划](../development/GPU_STAGE1_PRAC_BUILD_DRAFT.md)。

独立 Stage1 worker 的开发与发布构建使用构建生成的实例入口。`-KernelLayout isolated` 为兼容写法。入口显式传入 `ECM_CUDA_ISOLATE_TIERS=ON` 并纳入 profile 身份。已有缓存按 profile、编译命令、依赖和对象内容核对。

位宽唯一清单为 `src/cuda/dispatch/tiers.def`。`-Tiers` 在构建身份和 CMake 选档前通过同一归一化器处理：去除空白、去重、按清单排序；空字符串为全档，未知位宽、空列表项和分号分隔会报错。`"1024, 384,384"` 与 `"384,1024"` 产生相同选档身份。Edwards binary/NAF 共用32个容器入口，Montgomery PARAM0/2/3 各31个，共125个基础模块。容器边界仍按 Edwards 一位余量、Montgomery 六位余量判断，见 [位宽与资源](../architecture/STAGE1.md#位宽与资源)。

实例入口、PRAC 工厂表和 `cuda_modules/stage1/modules.json` 由 `tools/build/internal/cuda_modules.cmake` 在构建目录生成，内容不变时不更新时间戳。PRAC 全档生成 31 个标准几何及 5 个稀疏候选模块，链接到 `ecm_cuda_prac` 对象目标。标准/alternate、single、constants 分别包含自己的设备模板，候选头变化不会进入标准核的依赖闭包。独立 Edwards 与主机等待探针共用这个生成器。

Montgomery 普通核保留原有分档寄存器策略，旧 NVCC 的独立编译单元继续使用56/128/255预算；PRAC 保留原有每核属性及旧工具链行为，不额外增加 TU 上限。已无作用的 grouped 专用 `ECM_MAXRREG_SMALL` / `ECM_MAXRREG_SUYAMA` 非零设置会报错；统一上限和算术环境策略保持原规则。

新功能构建入口 `test/build/native/build_edwards_gpu_workers.ps1` 可用 `-Stage stage1 -Tiers '' -Jobs 8` 编译完整三曲线族。该 worker 测试入口默认仅1024；检查其他位宽前需显式选档或使用空列表编全档。

`build_edwards_gpu_stage1_probe.ps1` 默认8路并行；`-WorkerBuild <stage1构建目录>` 在源文件、命令、架构及对象摘要全部匹配时，复用该worker的Edwards对象，只编译探针和CPU参考，再链接独立验证程序。构建日志 `par_nvcc/timings.json` 区分队列实际墙钟和各TU同时运行的时间之和，后者不作为串行构建实测或加速比。

Stage1 并行构建在最终 CMake 构建的控制台输出及失败摘要中隐藏 CUDA SDK 头文件的 MSVC C4819 编码警告，以及 `/showIncludes` 的头文件列表。包含列表支持中英文前缀，也识别中文 UTF-8 被按 CP936 解码后出现的 `娉ㄦ剰: 鍖呭惈鏂囦欢:`。过滤在输出显示时进行，CMake 仍可生成头文件依赖记录。项目源码的同号警告和其他诊断照常显示。完整的最终构建输出保存在 `<BuildDir>/par_nvcc/cmake-build.log`，各 CUDA 编译单元的原始输出仍保存在同目录的 `.log` 和 `.err.log` 中。

独立探针默认编全档，可用 `-Tiers 384` 构建单档；验证时执行 `edwards_gpu_stage1_probe.exe 1 <新输出目录> 384` 检查回退、上限和三种执行模式。多档受限构建使用末尾参数 `--compiled-tiers`，全档完整用例则省略最后参数。探针编译和链接均显式使用 `/MD` 与 worker 一致。短标量 CPU 参考使用 w2，边界输入仅按奇数模数和有效曲线构造筛选，避免把大素数搜索或大 CPU 字典作为算术验收的前置工作；末点、GCD、点不变量和恢复比较均保留。

Stage2：独立生产 CUDA 引擎，固定 Goldilocks PTX 后端、canonical 减法、`AddSubMask=1`、`OuterUnrollU=0`。这里“PTX 后端”是内联模算术，不表示一定携带驱动 JIT 的 compute PTX。开发引擎由独立 wrapper 选择。

两阶段 CUDA DLL 使用聚合 Stage2 设备模块。CUDA 12.6 发布构建启用 `--split-compile=8`，CUDA 11.8 使用工具链默认的单线程设备编译。独立 Stage2 开发入口另提供 `-KernelLayout isolated`。

本机Windows CUDA13.3.73的ptxas在严格句柄检查环境中使用文件内部并行可能报`0xC0000008 / INVALID_HANDLE`。保持`SplitCompile=8`时从沙盒外运行正式脚本；沙盒内可显式使用`-SplitCompile 1`，并选择独立构建目录。不要为这一已确认的环境问题改动算术或关闭系统检查；具体证据见[诊断资料](../development/PTXAS_SANDBOX_DIAGNOSIS_DRAFT.md)。

## 工具链与架构

完整发布默认生成两个 CUDA profile；PTX 与 SASS 独立指定，公开 release 入口不再接收旧 `Archs/PtxArch` 参数。

| 分发目录 | CUDA | 唯一 PTX | 唯一 SASS |
| --- | --- | --- | --- |
| ecm-elf-&lt;版本&gt;-cu11.8 | 11.8 | compute_50 | sm_60 |
| ecm-elf-&lt;版本&gt;-cu12.6 | 12.6 | compute_75 | sm_80 |

需要安装所选 CUDA、相容的 Visual Studio x64 C++ 工具集、Git、CMake、Python、PowerShell 5.1+ 和 GMP。完整发布用 `-Cuda118Root`、`-Cuda126Root`、`-VcVars`、`-Gmp` 覆盖安装入口。脚本在构建前核对 CUDA 版本、虚拟和原生目标及 MSVC 支持范围。Stage1 的 PRPLL 宿主代码需要 C++20 标准库，因此带 Stage1 的发布还要求 MSVC 14.30 或更新工具集。MSVC 14.38 同时满足这两套 CUDA 的要求。local/dev 保留各自的 `-CudaRoot` 参数。

两阶段直接生成对应 profile 的双目标镜像，不经过六架构裁剪。`tools/build/internal/release_profiles.ps1` 是发布目标的唯一配置。不同 CUDA/MSVC/profile 的缓存目录分离；最终 CUDA DLL 的 cuobjdump 镜像检查和逐模块 PTX 清单留在构建目录。构建、兼容 SASS、强制 PTX JIT 和目标实体 GPU 运行是不同的验证条件。

Windows 旧包面向 Maxwell/Pascal：sm50/52 需要 PTX50 JIT；sm61 可使用 sm60 同大版本相容 SASS。452.39 是 CUDA11.x 小版本兼容条件，不能当成11.8 PTX 的最低驱动；522.06是11.8对应的Windows驱动，作为候选测试基线。实际旧卡、旧驱动尚须分别验证，显式加载不能修复不支持的 PTX ISA。[NVIDIA 11.8发布说明](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html)、[小版本兼容限制](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

### GPU 型号与发布包选择

通用的 GPU 微架构、芯片、计算能力（CC）和 CUDA 原生目标见 [NVIDIA GPU 速查表](../hardware/NVIDIA_GPU_FAMILY.md)。选包时以 `nvidia-smi --query-gpu=name,compute_cap --format=csv` 读取的设备 CC 为准。

下表的选路由当前发布目标与 NVIDIA 镜像兼容规则推导，前提是操作系统、驱动和运行库均兼容；它不表示这些实体显卡都已完成本项目验收。已测设备、驱动与待验证范围见[发布/JIT验证](../performance/RELEASE_JIT.md#兼容性边界与待验条件)。

| 微架构 | 代表芯片 / 产品 | CC / 本机目标 | 对应发布包及默认镜像路径 |
| --- | --- | --- | --- |
| Maxwell | GM107；GTX 750 / 750 Ti | 5.0 / `sm_50` | cu11.8，PTX50 JIT |
| Maxwell | GM200 / GM204 / GM206；桌面 GTX 950–980 Ti | 5.2 / `sm_52` | cu11.8，PTX50 JIT |
| Pascal | GP100；Tesla P100 | 6.0 / `sm_60` | cu11.8，SASS60 |
| Pascal | GP102 / GP104 / GP106 / GP107 / GP108；GTX 10系、GT 1030 | 6.1 / `sm_61` | cu11.8，兼容 SASS60 |
| Volta | GV100；V100 / Titan V | 7.0 / `sm_70` | cu11.8，PTX50 JIT |
| Turing | TU10x / TU11x；RTX 20系、GTX 16系、T4 | 7.5 / `sm_75` | cu12.6，PTX75 JIT |
| Ampere | GA100；A100 / A30 | 8.0 / `sm_80` | cu12.6，SASS80 |
| Ampere | GA10x；RTX 30系、A40 / A10 | 8.6 / `sm_86` | cu12.6，兼容 SASS80 |
| Ada Lovelace | AD10x；RTX 40系、L4 / L40 / L40S | 8.9 / `sm_89` | cu12.6，兼容 SASS80 |
| Hopper | GH100；H100 / H200 | 9.0 / `sm_90` | cu12.6，PTX75 JIT |
| Blackwell 数据中心 | B200 / GB200 | 10.0 / `sm_100` | cu12.6，PTX75 JIT |
| Blackwell Ultra | B300 / GB300 | 10.3 / `sm_103` | cu12.6，PTX75 JIT |
| Blackwell 图形 / 工作站 | GB20x；RTX 50系、RTX PRO Blackwell | 12.0 / `sm_120` | cu12.6，PTX75 JIT |

Kepler（CC 3.x）及更早设备低于两个包的 PTX 下限，当前 CUDA 包不提供对应镜像。Turing及更新设备优先选择现代包；旧包即使可通过 PTX 在新卡运行，也保留旧虚拟目标选出的算术路径，JIT 不会重新进行 C++ 条件编译。已有 sm89 上的性能原因与对照见[旧包算术后端](../performance/RELEASE_JIT.md#旧目标-ptx-在-ada-上的持续吞吐)。

Jetson / ARM 平台单独选型：Orin 为 CC 8.7（`sm_87`），Jetson Thor 的 T4000/T5000 为 CC 11.0（`sm_110`），DGX Spark / GB10 为 CC 12.1（`sm_121`）。这些 CC 对照不意味着 Windows x64 发布包可以在 ARM/Jetson 上运行，也不将其纳入上表的 SASS 兼容推导。[NVIDIA GPU 表](https://developer.nvidia.com/cuda/gpus)

### 原生编译、PTX 与驱动边界

- CUDA13.0已移除 Maxwell、Pascal、Volta 的离线编译及库支持；为这些设备重新编译需使用仍支持对应目标的12.x或更早工具链。本项目保留 cu11.8 旧包，现代包最低虚拟目标为 compute75。[CUDA13.0发布说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures)
- Ada `sm_89` 与 Hopper `sm_90` 的原生编译从 CUDA11.8 开始；Blackwell `sm_100` / `sm_120` 从 CUDA12.8 开始；`sm_103` / `sm_103a` 和 `sm_121` 从 CUDA12.9 开始。这里是工具链接受目标的下限，不是旧 PTX 在新硬件上 JIT 的下限，也不是本项目所有依赖的最低版本。构建时仍由工具链解析器核对实际 nvcc 目标列表。[Ada兼容指南](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html)、[Hopper兼容指南](https://docs.nvidia.com/cuda/archive/11.8.0/hopper-compatibility-guide/index.html)、[CUDA12.8说明](https://developer.nvidia.com/blog/cuda-toolkit-12-8-delivers-nvidia-blackwell-support/)、[CUDA12.9发布说明](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html)
- `compute_XX` 是虚拟编译目标，保留为 PTX 后由驱动 JIT；`sm_XX` 是原生 cubin/SASS 目标。普通 cubin 可在相同 CC 主版本、相同或更高次版本上使用，例如 sm80 → sm86/89；不能跨主版本推导到 sm90或sm120。普通 PTX可向更高 CC 前向编译，仍要求驱动识别编译器生成的 PTX ISA。[Blackwell兼容指南](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture)
- `-gencode arch=compute_90,code=sm_90` 只保留 SASS。若要同时保留 PTX，须另外指定 `code=compute_90` 或在 `code` 列表中包含它；本项目发布脚本分别显式指定唯一 PTX 和唯一 SASS。`sm_90a` / `compute_90a` 等带 `a` 的架构专用目标不具有普通 PTX 的跨代前向兼容保证，不能替代当前发布回退目标。[NVCC目标保留规则与架构专用限制](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

设备 CC、编译 Toolkit、驱动支持的 CUDA/PTX 能力需要分别检查。`nvidia-smi` 显示的是驱动支持的 CUDA 版本。CUDA 12.x 的小版本兼容条件不涵盖新版 PTX 的 JIT，现代包走 `compute_75` 回退时仍需驱动识别 CUDA 12.6 生成的 PTX。OpenCL 模块单独检查其后端和驱动能力。 [CUDA 小版本兼容条件](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) · [发布/JIT 实测边界](../performance/RELEASE_JIT.md#兼容性边界与待验条件)

## 完整发布与按需加载

Windows 发布与本机构建共用 CMake 后端目标。两份包均包含统一的计算主程序 `ecm.exe`、CUDA 两阶段后端 `ecm_cuda.dll`、OpenCL 两阶段后端 `ecm_opencl.dll`、GWNUM 两阶段插件 `gwnum.dll` 和 `ecm_gui_v2.exe`。CPU Stage1/Stage2 在宿主内运行，GPU 由宿主按需加载对应 DLL。GUI 自动使用同目录的统一宿主。以下命令分别进入两阶段。

```powershell
.\ecm.exe stage1 --hardware gpu --gpu-backend cuda --gpu-info
.\ecm.exe stage2 --hardware cpu --version
```

运行 `tools\build\build_release_cu11.8.bat` 或 `build_release_cu12.6.bat` 可构建单包。`build_release.ps1/.bat` 默认构建双包，编译并行数默认 16。`-VerifyJobs` 控制发布组件文件并行计算摘要的线程数，默认 8。`-OpenClRoot` 指定 OpenCL 头文件和导入库，`-OpenSslRoot` 指定 GUI TLS 依赖。`build_stage1_release.ps1` 与 `build_stage2_release.ps1` 均构建包含两个阶段的 CUDA DLL，适合单独检查 GPU 后端。

组件缓存位于 `<BuildRoot>/unified-release/`。默认 `-BuildRoot build_dev`，组件使用各自的工具链和 profile 目录。发布入口同步配置和 GUI 派生文件，构建前后检查输入内容，核对宿主与 DLL 的导出接口、运行库和 CUDA 镜像。`-SkipBuild` 使用此前验证的同 profile 组件，核对已记录的输入和载荷摘要。`-SkipPackage` 只构建和验证。CUDA 镜像检查按对象或 DLL、检查脚本及工具的哈希缓存，`-ReinspectCuda` 强制重新提取。

`-OutDir` 默认是 `release`。每个包的解包目录、`ecm-elf-<版本>-<profile>-win-x64.zip` 和 `.zip.sha256` 位于同一层。已存在的分发目录及归档受到保护，重新生成同版本时指定新 `-OutDir`。构建日志位于 `<OutDir>/release-v<版本>-<profile>.log`，组件和包清单位于 `<BuildRoot>/unified-release/components/`。

包内还包含通用 GMP、PARI 和诊断助手、GUI TLS 依赖、`resource/opencl/`、基础宠物和语言资源、TOML 模板、空队列及对应源码。`licenses/` 放有随附依赖的许可文件，包括 `GWNUM-GIMPS.txt` 和 `PRPLL-GPL-3.0.txt`。OpenCL 加载器由显卡驱动提供。

### NVRTC 和驱动

现代包随附来自 CUDA 12.6 的 `nvrtc64_120_0.dll` 和 `nvrtc-builtins64_126.dll`。两者必须来自同一工具链，主 DLL 文件名在 CUDA 12.x 系列中保持一致。兼容包以同样方式附带 CUDA 11.8 的 NVRTC 对。支持 CUDA 12.8 或 13.0 的较新 NVIDIA 驱动可运行 CUDA 12.6 构建的应用，用户可直接使用包内的 12.6 NVRTC。较旧驱动使用 CUDA 12.x 小版本兼容时，仍须分别核对驱动能否 JIT 运行时生成的 PTX。 [NVIDIA 驱动兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 12.6 NVRTC 库版本规则](https://docs.nvidia.com/cuda/archive/12.6.1/nvrtc/index.html#nvrtc-shared-library-versioning)

Stage2 的聚合模块可包含多个容量和变体，实际按需加载范围用运行测试观测。`test/packaging/test_release_bundle.py` 检查 ZIP 成员、依赖和便携启动。`test/packaging/test_release_nvrtc.py` 可在指定显卡上用包内 NVRTC 编译最小内核，并通过当前驱动加载执行。


## nvcc 编译计时

正式 CMake、独立 Stage2 和维护中的探针构建在实际 nvcc 编译/链接命令附加 `--time`。每次执行写入独立 `<build>/timing/<唯一ID>/nvcc.csv` 及命令/退出码/外层经过时间记录，避免并发追加同一文件；计时路径不进入语义编译指纹。无改动复用不生成虚构耗时，失败记录保留，成功但缺少非空 CSV 会报错。CXX 编译只保留主机/队列计时。并发单元耗时之和不等于队列墙钟，nvcc 内部阶段与外层时间不能重复相加。

上述样本覆盖项目目标的编译和链接；版本查询及CMake内部编译器识别/能力探测不计入目标编译样本。

`test/build/native/build_cuda_jit_trace.ps1` 编译测试专用 CUPTI 观察 DLL；`test/packaging/test_release_runtime.py --help` 指定冻结基线、观察器、设备和证据目录，分别验证数学结果、实际模块及冷/热独立缓存。观察器不随发布包分发。JIT 编译、缓存加载/存储活动与进程墙钟分别记录；缺少独立 JIT 记录不能填零或把完整启动时间称为纯 JIT 时间。强制PTX变量不能替代实际镜像观测；本机现代包的PTX验证方法、对应测试副本及覆盖限制见[发布/JIT验证](../performance/RELEASE_JIT.md)。

发布对象的独立数学探针由 `test/build/native/build_release_probes.ps1 -Profile cu11.8/cu12.6 -Stage stage1/stage2` 构建。`build_release_ptx_fixture.ps1` 只在独立目录制作并核对 PTX 测试副本，不覆盖发布 EXE。混合队列范围与完整包验证分别使用 `test/packaging/test_release_switching.py`、`test_release_bundle.py`；输入和新证据目录须显式指定。

## CPU Stage1 本地 GWNUM 31.6

Windows x64 的 `ecm.exe` 与 `ecm_cuda.exe` 默认包含 GWNUM 加载接口。安装 Visual Studio C++ x64 工具和 CMake 3.20 或以上版本。下载并解压完整的 Prime95 31.6 build 1 源码归档以保留 GWNUM 的相邻依赖。 [Prime95 31.6 build 1 源码归档](https://www.mersenne.org/download/software/v31/31.06/p95v3106b01.source.zip)

在 Visual Studio x64 Native Tools 命令提示符中打开 PowerShell，然后从仓库根目录运行构建脚本。

```powershell
.\tools\build\build_gwnum_local.ps1 -GwNumRoot 'D:\src\p95v3106b01.source\gwnum'
```

省略 `-GwNumRoot` 时使用 `.refactor/p95v3106b01.source/gwnum`。脚本优先复用已有的 `gwnum64.lib`，缺失时在上游目录执行 `nmake /f compil64 gwnum64.lib`。若上游构建还需重编汇编对象，按其 makefile 将 `uasm64` 和 `strip` 加入 PATH。

本机 CPU 构建可直接使用 `build_local/cpu/bin/ecm.exe` 和同目录的 `gwnum.dll`。如果只编译了插件，将其放在 worker 旁。TOML v4 的 `[stage1]` 使用 `hardware = "cpu"`、`param = "e"` 或 `"m0"`、`cpu_implementation = "gwnum"`。也可使用 `--target cpu --param e --impl gwnum`。单值 `auto` 仍按 GMP 和 IFMA 规则选择。

插件分别协商 Montgomery ladder、Edwards 初始化和 Edwards NAF 主循环接口。只提供初始化接口的旧插件无法执行 Edwards NAF。显式选择时缺库或接口不兼容会报错，位宽列表可继续尝试后续候选。见 [GWNUM 算术与 ABI](../architecture/GWNUM.md#cpu-stage1-算术与结果边界) 与 [许可及分发边界](../reference/GWNUM_LICENSE.md)。

独立 CPU Stage2 的 GWNUM／polymult 构建入口见 [Edwards CPU Stage2](EDWARDS_CPU_STAGE2.md)。

## 本地 GWNUM 部署

Windows 本机入口自动构建带两阶段接口的 `gwnum.dll`，并放在统一 `ecm.exe` 旁。可运行 `ecm.exe stage2 --hardware cpu --version` 核对 GWNUM 版本和 ABI。旧 worker 和算法专项构建可继续显式使用 `tools/build/build_gwnum_local.ps1 -Stage2`。

## GMP 与打包

Windows x64 的 Local、Release、GUI、诊断程序和 GWNUM 共用 `third_party/gmp-fat/dist`。使用 GMP 6.3.0、MSVC `/O2 /MD`、Clang 汇编和 GMP Fat 运行时分派。默认构建只准备一次 SDK。Linux 和 Android 继续使用原平台的依赖方式。

### 准备 Fat GMP

首次构建需要 Python 3.12+、Git、Visual Studio 的 x64 C++ 工具和 LLVM、MSYS2 的 Bash、Make、M4、Autoconf 2.71、Automake 1.16 与 Libtool。构建使用本地归档，默认不联网。

1. 准备 [GMP 6.3.0 原始归档](https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz)。构建器按顺序检查源码包中的 `third_party/gmp/gmp-6.3.0.tar.xz`、已安装前缀保存的归档和 vcpkg 的 `downloads`。脚本在解压前检查固定 SHA-512。
2. 可通过 `VCPKG_ROOT`、`VCPKG_INSTALLATION_ROOT` 或与仓库同级的 `vcpkg` 目录提供下载缓存。支持从 `downloads/tools/msys2` 发现工具，也可设置 `MSYS_ROOT`。OpenSSL 单独解析，必要时传入 `-OpenSslRoot`。
3. 默认前缀不存在时，正常 Local 和 Release 构建会准备 SDK。首次从根 CMake 独立构建时，先在 x64 Native Tools 终端运行下列第一条命令。

```powershell
python -B tools/build/gmp/build.py
python -B tools/build/gmp/build.py --verify
python -B tools/build/gmp/build.py --rebuild --archive D:/deps/gmp-6.3.0.tar.xz --msys D:/msys64
```

第三条用于显式重建，请替换示例路径。构建在新的私有目录完成，成功后切换前缀，旧 SDK 留在该工作目录的 `previous` 中。切勿在其他构建正在使用 SDK 时重建。发布的 `-SkipBuild` 模式只检查已有依赖。

### 使用与分发

- `share/gmp/fat.json` 记录源码、构建配方、许可证、`include/gmp.h`、`lib/gmp.lib` 和 `bin/gmp-10.dll` 的摘要。输入缺失、文件混用或配方变化时停止构建。Release 的 `-Gmp` 可指向按同一配方准备的完整前缀。直接运行 CMake 时，`-DECM_WINDOWS_GMP_ROOT` 可显式指定单独的三件套前缀。
- 运行时根据 CPUID 和特性位选择库内实现。Haswell 级处理器可在有 BMI2、无 ADX 时使用相应路径。Zen 5 复用库内已有的 Zen 3 实现。特性屏蔽时进行保守回退。应用配置中的 ISA 开关不控制 GMP 内部的选择。无 ADX 的检查使用 Intel SDE，尚无该类物理机的测量。
- 源码包包含原始归档、`tools/build/gmp/` 下的构建器、补丁、汇编导出表和许可材料，以及 `build-dependencies/gmp/fat.json`。Windows 构建适配包含来自 Microsoft vcpkg GMP 端口的修改，许可见 `VCPKG-LICENSE.txt`。运行包使用独立可替换的 DLL。ZIP 从干净暂存目录生成，不收录用户队列内容、日志和运行数据。
- 完整包的源码快照来自当前 Git 检出根，包含未提交的新源码，排除忽略的测试输出。解压后在源码根执行 `git init`，并准备工具链、OpenSSL 和 PARI 材料。打包拒绝借用父层仓库。用 `tools/build/build_local.ps1 -BuildRoot build_local_check` 可独立验证本机构建，默认输出保持在 `build_local`。

发布统一输出到 `release/ecm-elf-<版本>-cu<CUDA版本>/`；分阶段入口只生成构建组件记录。`components/package-manifest.json` 保存本次所选包的目录名、ZIP 名、包内文件、EXE、ZIP及模块报告摘要；它只证明构建和静态镜像/载荷检查，不自动获得运行时资格。`test/packaging/test_release_bundle.py --release release --manifest <构建目录>/components/package-manifest.json --output <新证据目录>` 验证当前布局，也保留对已有 schema 1 冻结包的检查能力。

打包首先通过真实生成器读取Stage2只读入口清单，接口检查在耗时的CUDA镜像提取之前完成；只读模式不生成隔离源码。后续输出当前profile、阶段及PTX模块检查进度，区分组件身份验证与cuobjdump镜像检查。

### Local 验证范围

在 Ryzen AI 9 HX 370 上，Fat GMP 的单线程整数乘法相对 vcpkg 通用版耗时降低 2.01%–8.42%。相对 Zen 3 专用版，六组中有五组稍慢，最大增幅 3.66%。这些数据只适用于下表的 `mpz_mul` 热循环。

| 逻辑处理器 | 位数 | Fat GMP 用时（ns/次） | 相对 Zen 3 专用版 | 相对 vcpkg 通用版 | 相对 stock 试构建 |
|---|---:|---:|---:|---:|---:|
| 7 | 1,024 | 111.44 | +2.62% | −2.01% | −0.23% |
| 7 | 8,192 | 3,429.36 | −0.19% | −7.66% | −1.50% |
| 7 | 65,536 | 69,505.25 | +0.29% | −8.42% | −0.37% |
| 15 | 1,024 | 177.81 | +2.26% | −4.91% | +2.28% |
| 15 | 8,192 | 5,762.04 | +3.66% | −5.36% | +0.36% |
| 15 | 65,536 | 113,862.75 | +2.41% | −5.21% | +0.73% |

使用 0.103.2 Local 的 DLL（SHA-256 前缀 `2c5c1640fbbe1afb`），同一探针分别绑定逻辑处理器 7 和 15，使用固定种子生成等长操作数。每组交替顺序测 16 轮，每轮预热后取 5 次样本的中位数，三档每次分别调用 120,000、6,000 和 200 次。表中用时取轮次中位数，百分比取同轮「新版耗时 ÷ 对照耗时 − 1」的中位数，负值表示更快。测试期间暂停 CPU 生产任务，GPU 负载保留，未锁频或记录功耗。小幅差异有波动，不能外推为整项任务收益。

本机通过 384 个算术与转换用例、19 项上游测试和 2,560 个底层接口对照。19 组 CPU 模拟覆盖无 ADX、特性屏蔽和未知型号回退。未做无 ADX 实机测速。原始证据在 `data/experiments/tests/gmp-integration/`，其中 `quiet-local/` 保存样本和各版本摘要，`verified/`、`cpu/` 和 `build_fat_local-audit.json` 保存正确性、分派与导入检查。

## 复用构建

Windows 两阶段本机入口通过 CMake 的编译器依赖增量构建，按 profile 共享宿主与后端对象。下述逐单元内容验证描述独立开发和发布使用的旧 worker 构建。

旧 Stage1 worker 默认启用增量复用，按编译命令、响应文件、递归依赖内容与对象 SHA256 判断 CUDA 对象是否可复用，保留时间戳也不能绕过内容校验。`-Incremental` 保留为兼容参数，缺少当前依赖记录的旧对象会重编一次。`-FullRebuild` 删除 CUDA 对象后重编，内部并行编译器的 `-Rebuild` 强制编译选中的单元。主机 CXX 文件由 CMake/NMake 管理。主程序、结果输出和 NTT 调优显式依赖公共版本头，local 构建核对产物的 `--version`。`-HostOnly` 要求已配置的同 profile 目录，在配置和主机编译前验证所有 CUDA 对象及原生依赖时间戳，任一失效即拒绝。`-HostOnly` 与强制重建互斥。旧 `-RelinkOnly` 会明确报错，主机修改使用正常增量或 `-HostOnly`。

Stage1 在 CMake 配置前批量读取 Git HEAD 中的源码 BOM 基准，检查 `kernels/` 和 `src/` 中对应该版本的工作区文件。BOM 不一致时只修正文件开头，保留正文。独立诊断入口 `tools/diag/ensure_bom.ps1 -NoFix` 可只报告差异。

并行预检同时检查 NMake 的依赖时间戳。CUDA 对象即使通过内容校验，只要其依赖、目标的 `flags.make` 或 `compiler_depend.ts` 更新，普通构建仍将该对象交给并行队列编译。每个单元成功后立即保存 `.ecm-state.json`。中断后，以相同配置重跑时，已写完记录且再次通过预检的对象可以复用，缺少记录或校验不通过的对象重新编译。

复查通过后，并行驱动将每个 CUDA 对象对应的 NVCC 依赖记录（`.obj.ecm.d`）同步到 CMake 使用的 `.obj.d`。CMake 据此刷新 NMake 的依赖规则，替换旧路径并保留真实依赖。内容相同的依赖文件保留时间戳。这一步也覆盖本次复用的对象。如果 Windows 拒绝替换文件，脚本会尝试原位写入，并在同步成功后启动 NMake。

Windows 上使用 MSVC 和 NMake 构建时，按主机编译实际使用的 `/utf-8` 选项重新探测 `/showIncludes` 前缀。既有构建目录首次启用这条规则时会重编 Stage1 主机对象，重新生成含头文件的 `.obj.d`。之后的增量构建沿用这些依赖。可在 MSVC x64 开发者终端运行 [依赖回归](../../test/build/test_nmake_host_dependencies.py)，验证旧构建迁移和后续仅改头文件的情况。Stage2 的专用构建入口继续校验编译器依赖清单，新 MSVC 用 `/sourceDependencies`，14.16 用 `/showIncludes`。

配置读写、sigma 生成、曲线 CPU 参数化、运行选择、逐曲线结果、checkpoint/save、data/result/tune.toml/屏幕的主机实现正文使用普通 CXX。`test/build/test_host_incremental_boundaries.py` 通过独立 worker 构建验证这些正文修改只重编译主机单元，随后恢复源文件；不会改写对象或清单强行复用。接口、CUDA runtime 或其实际依赖的修改仍可能重编译 CU。验收证据与适用构建见 [统一 Stage1 实施记录](../development/CUDA_STAGE1_UNIFICATION_DRAFT.md#p5-完成完整档位兼容编译边界与固定条件对照)。

Stage2 默认逐编译单元复用，整体源码/构建签名变化不会直接触发整组重编；每个失效单元打印重编原因。主机 `.cpp` 使用选定 MSVC 的普通 C++ 编译，保留原有 `/MT`、C++17、`/O2`、`/EHsc` 和 NTT 宏；CUDA `.cu` 与链接仍使用 nvcc，真实 runtime 调用仍需 CUDA SDK。MSVC的编译器依赖记录将实际 SDK/STL/宏包含纳入同一内容与对象身份校验，不以本地正则扫描替代编译器依赖。链接命令、GMP 导入库、对象摘要和程序摘要全部匹配时跳过链接；旧清单首次建立链接输入记录可能需要一次链接。

Stage2 的 `-HostOnly` 在任何编译前核对完整清单，只复用身份一致的 CUDA 对象，主机部分仍按需编译；架构、后端、工具链、GMP 头、CUDA 依赖或任一 CUDA 对象改变时拒绝。`-HostOnly` 与强制重建的 `-Rebuild` 互斥。普通复用和发布 `-SkipBuild` 同时核对程序、编译单元、依赖和对象；旧 manifest 缺少身份记录时须正常重建。保留构建目录中的 `.ecm.d`、`.ecm-state.json`、源清单和 manifest；不能修改清单或替换 DLL 来绕过核对。

## 用途与 profile 目录

dev、local、release 和测试构建入口在写入产物前，为输出目录创建或补齐内部 `.gitignore`，内容为一行 `*`；该文件自身也被忽略，不提交占位文件。构建根目录及实际叶目录分别初始化，嵌套的 `build` / `build_*` 容器也补齐规则；显式指定其他目录名称时沿用同样行为，无须向仓库根 `.gitignore` 登记路径。发布包的分发目录不添加该构建标记。

共享入口为 `tools/build/internal/build_directory.ps1` 的 `Initialize-EcmBuildDirectory`；部分测试入口直接写入同一规则。已有正确标记不必重写，缺失或含其他规则的构建标记会补为 `*`。该操作不清空目录，也不修改 `profile.json`、对象、可执行文件或依赖身份记录。仓库根及源码目录不能作为忽略全部内容的构建输出。只有 `.gitignore` 的目录可用于首次正式构建；已有其他产物时仍须通过旧目录身份核对，`-SkipBuild` 仍要求已有匹配的 `profile.json`，要求新目录的测试仍拒绝复用。

用 `python -B test/run.py build.directories` 检查目录保护和真实 Git 忽略行为，包括补齐标记时保持 profile 与 `SkipBuild` 校验。用 `build.local.reuse` 检查本地构建复用和部署。

测试与实验构建默认放在 `build_dev/` 下，例如 `build_dev/build_cuda_cmake/`；正式 local/release 目录保留各自入口。`test/build/native/move_root_test_builds.ps1` 默认只生成迁移计划，传 `-Apply` 后按绝对路径逐目录移动，保留已跟踪脚本与正式目录。`-PromoteStage2 <明确的旧后缀目录>` 可验证 profile 和 EXE 摘要后将指定本机产物提升至固定 Stage2 目录，原固定目录先归档；不按时间戳自动选程序。迁移清单保存在忽略的 `build_dev/migrations/`。缓存内的原绝对路径保留作证据，重新编译时须通过正常依赖／对象／链接校验；CMake 缓存可能需要重新配置。迁移、忽略及路径边界由 `test/build/test_build_migration.ps1` 验证。

`profile.json` 保存完整 SHA256 及字段。Windows 本机构建使用 `build_local/<组件>/objects/<profile>`。独立 worker 的私有构建脚本可使用原有阶段目录。dev/release 及显式 Stage2 `-BuildRoot` 的 profile 目录使用前 16 位 key。字段包含 role、stage、engine、架构、编译和链接策略、工具链和 GMP 内容身份。Stage1 还记录 CMake 身份、tiers、PRAC 和额外选项。源码变化由逐 TU 身份处理。

旧 Stage1 worker 的固定本机目录仅切换 PRAC 时在原目录刷新 profile，普通 CUDA 对象仍需逐个通过预检。相同源码根、用途和阶段下，其他有效但不兼容的 profile 整目录归档到 `build_dev/stage1_local_profiles/` 或 `build_dev/stage2_local_profiles/`，随后在固定目录配置。旧 Stage1 grouped 目录也按此规则归档。原有后缀目录可保留作历史产物，其 CMake 缓存和对象记录含原路径。`-HostOnly` 要求已有匹配的 profile。

显式 `-BuildDir` / `-Build` 仍是最终叶目录，不会自动改选；与该目录配置不匹配时拒绝，并报告目录和变化字段。标记损坏、跨用途/阶段或来源根不符时，不通过自动改选隐藏问题。显式目录不会改写另一份 profile 或清空目录；GUI、运行命令和后续测试应使用本次输出的实际 exe 路径。需要自定义并存位置时，为 Stage1 指定 `-BuildDir`、为 Stage2 指定 `-Build`；Stage2 也可用 `-BuildRoot` 选择带 profile 层级的根。

旧 worker 和开发入口的 Stage1 `-BuildDir`、Stage2 `-Build` 是最终叶目录，不额外拼层；Stage2 内部 `-BuildRoot` 才表示根。公开 release 统一只接收 `-BuildRoot` 根目录，叶目录由完整 profile 派生。不能把 local/dev/release 目录互作输出，也不能让包目录与 build 目录相同或互相嵌套。

显式指定旧目录时，仅对已有正式清单且工具链、GMP、架构及策略相符的目录原位核对并建立 marker。未知非空目录拒绝。`-SkipBuild` 要求已有正确 marker，仍需通过构建和打包身份检查。路径消费者使用入口打印的叶目录或显式配置。

CPU-only 身份检查入口为 `test_cuda_build_profile.ps1`、`test_cuda_build_profile_paths.py`；双 profile/生成边界/计时合同使用 `test_release_build_contracts.py`。`test_cuda_p5_release.py`、`test_cuda_p5_images.py`保留为原六架构阶段的显式冻结验收工具，不用于认定当前双 CUDA 完整包。路径检查不等于运行资格。

## CUDA 源清单与依赖身份

翻译单元唯一清单为 `tools/build/internal/sources.cmake`：分别维护 Stage1 共用源、CUDA 源、可选 PRAC、Stage2 驱动源、生产主机引擎、算术、NTT 和开发 wrapper。Stage2 的 `STAGE2_ENGINE` 包含18个主机 CPP，其中常量快照和模块调度只在隔离宏下提供实现；默认使用算术/NTT两个聚合CU，显式隔离时由设备生成器替换为176个细分单元。实际编译成员以构建目录内 `cuda_sources.json`、模块清单和编译记录为准。生产源码闭包拒绝包含 `tools/bench/`、`test/`、`tools/experiments/` 和 `.refactor/`，包括编译器补齐的依赖；开发 wrapper 使用单独源组。实验树、BSGS、独立 NTT、cuFFT 和 giant 变体另有显式实验源组，不加入生产目标。模块职责以 [Stage2 模块边界](../architecture/STAGE2.md#cuda-模块边界) 为准。

CMake 同时导出 `cuda_target_graph.json`，收集目标及其链接的项目对象库/静态库；条件目标按保守全集收集，导入库由工具链与依赖清单另行记录。对象枚举和 CUDA 完全重编按该目标闭包执行。`cuda_build_state.ps1` 扫描本地递归包含，包括 `.inc/.inl/.def`，并用 NVCC 依赖文件补齐宏包含及 SDK 头。每个对象的 `.ecm-state.json` 记录命令、依赖内容指纹与对象摘要；摘要编码在 Windows PowerShell 5.1 和 PowerShell 7 间一致。

用 `python -B test/run.py architecture.cuda` 检查 CUDA 的模块清单、主机与设备依赖方向、实验代码隔离和探针接口。检查在临时目录通过 CMake 生成模块清单，无需 CUDA 设备或历史 Git 提交。用 `--match test_stage1_modules` 可单独检查生成的实例。

`test/build/native/build_cuda_p0.ps1` 用 `-Stage stage1/stage2/development` 选择构建。CPU 故障注入由 `test/build/test_cuda_build_identity.ps1` 验证，双版本运行对照使用 `test/backend/cuda/test_cuda_p0_runtime.py`。`test/build/native/build_cuda_p1.ps1 -Stage tiers` 编译 16 种筛选与几何配置，选择 `-Stage stage1` 或 `-Stage stage2` 则构建指定程序。实际注册、跨组曲线与可选运行时分别用 `test_cuda_p1_registry.py`、`test_cuda_p1_curves.py`、`test_cuda_p1_prac.py` 验证。完整位宽、多架构及性能需要另行验收。

GUI 只有一个 BAT 入口：`tools/build/build_gui.bat`，不分 dev/local/release，默认输出 `build_local/gui/ecm_gui.exe`。参数原样传给现有 `tools/build/internal/build_gui.ps1`；例如 `tools\build\build_gui.bat -Selftest` 构建并自检。无参数调用结束暂停，有参数调用返回实际退出码。

`tools/build/dev/` 保留本机开发与性能实验入口，正式构建不依赖此目录。受版本控制的共享诊断、GUI 和 OpenCL 构建依赖位于 `tools/build/internal/`。测试专用脚本位于 `test/build/native/`。参阅[构建工具](../../tools/build/README.md)与[配置维护](../architecture/CONFIGURATION.md)。

`build_cuda_p2_arithmetic_probe.ps1 -WorkerBuild <生产目录>` 将独立 GMP 检查器链接到经过身份验证的生产对象。`build_ntt_graph_probe.ps1 -WorkerBuild <生产目录>` 同样复用真实 NTT 对象。`test/build/native/` 下使用 `-Target` 的脚本及可选目标见[构建探针](../../test/README.md#构建探针)。

Stage2 的 CPU 分配、事件核对和主机夹具均可独立编译。可选场景、输入和 `--vcvars` 用法见[阶段专项入口](../../test/README.md#stage1-与-stage2-专项入口)。

`test_cuda_p3_runtime.py` 继续消费冻结旧程序、独立验证的存档和新程序，比较完整叶指纹、稳定结果字段、计划查询、分配/预算回退及各日志级别的损坏拒绝。资源测试通过 `stage2_native_source.py` 读取实际模块的声明和方法，不使用另一份手写资源实现。依赖关系收缩后，构建可能因旧编译依赖记录拒绝收缩后的依赖；保留该记录，使用新构建目录完整编译，再验证复用。

实验完整模块由 `internal/cuda_experiment_probe.ps1` 构建，记录递归源码闭包、命令、对象和程序摘要；入口不再截取 `.cu` 正文。GMP/测试夹具仍位于 `test/`。pack 探针以原 per-thread ABI 独立编译同一生产模块；常规生产对象为 legacy，复用时会拒绝该差异。giant 可通过 `-WorkerBuild` 链接验证过的生产算术对象，其旋转及未注册容量单独编译。host-wait 探针通过显式适配编译真实 Edwards 运行时和设备模块。`build_stage2_d_model_probe.ps1` 默认保留旧实验表，`-Profiles frozen-production` 显式测试冻结的生产候选表。`build_cufft_probe.ps1` 从实验源组构建完整 cuFFT 候选并记录源码、命令、库和对象身份。冻结源码审计由 `internal/cuda_frozen_ntt_probe.ps1` 保留旧快照身份及其完整实现，不能用历史实验脚本的路径推断当前生产闭包。

Stage1 单任务和队列测试复用正式工作程序的 MSVC 与 GMP 构建身份，独立编译时检查依赖记录中未引入 CUDA SDK 头。构建选项与运行参数见[任务与队列夹具](../../test/README.md#任务与队列夹具)。

`test/build/test_cuda_target_graph.ps1 -WorkerBuild <Stage1生产目录> -Output <证据目录>` 使用真实 CMake 目标收集器做五项 configure 检查，覆盖源目录与目标同名、显式对象库、直接/条件静态链接及 imported 排除。只有链接属性中的目标引用参与依赖图；普通源码路径的目录名不视为目标。

用 `python -B test/run.py architecture` 检查当前源码的包含关系、应用边界、公开接口和 GUI 测试目标隔离，再按影响范围编译并验证运行入口。少数专项测试仍需冻结的路径清单和 Git 历史。编译器依赖记录因路径变化拒绝复用时，保留记录并选用新的构建目录。

## OpenCL 本地模块

`tools/build/build_opencl_local.bat` 使用 MSVC 和 OpenCL SDK 构建 `ecm_opencl.dll`，CPU 宿主通过自己的缓存构建。`-OpenClRoot` 指向包含 `include/CL/cl.h` 和 `OpenCL.lib` 的 SDK 根。可运行目录为 `build_local/opencl/bin/`，包含 `ecm.exe`、`ecm_opencl.dll` 和 `resource/opencl/`。 [OpenCL 资源与本机构建](../architecture/OPENCL.md#资源与-local-构建)

### 编译期间输入稳定性

构建前后核对已知依赖内容。成功编译发现新的系统/宏 include 时纳入新指纹；旧 include 退出新 compiler 清单时，按 live 源根重新读取旧文件哈希，而不是将缺少清单键当作内容变化。旧文件在编译期间被修改或删除、或无法验证仍失败。持久对象记录 schema、命令/工具链/对象哈希和 HostOnly 检查不变。

`test/build/test_cuda_build_identity.ps1` 覆盖身份变异与跨 PowerShell 指纹；`test/build/test_cuda_parallel_verify.ps1 -Output <新目录>` 在1/4/8路下核对结果顺序、相同指纹、保留时间戳的内容修改、命令/setup、对象篡改、新增/删除依赖以及阶段失败阻断。`test/build/test_msvc_header_retirement.ps1` 使用正式主机编译器产生真实旧/新依赖并核对退役行为。这些测试输出到显式隔离目录，不改生产对象缓存。


## 共享 PARI 诊断依赖

Stage1、Stage2 与 GUI v2 默认采用 PARI DLL → 外部 GP 的诊断顺序。命令行可显式选择 GMP，GUI v2 可显式选择 Elkies。实际 ECM 运算后端不变。完整本机构建需要准备 `third_party/pari-2.17.3/`；准备命令为 `python tools/build/internal/prepare_gui_v2_pari.py --installed <PARI-2.17.3目录> --archive <原始源码tar.gz>`，版本和文件摘要由 provenance 校验。

共享助手的 CMake 入口为 `src/diagnostics/`，生成 `ecm_diagnostics_host.exe`。主工程 Stage1/OpenCL/CMake Stage2 的目标自动依赖它；独立 Stage2 队列构建调用同一目标，使用与 worker 一致的 GMP 安装前缀。测试入口为 `tools/build/internal/build_diagnostics.ps1 -Build <独立目录>`；可显式构建 `ecm_diagnostics_probe` 进行协议与故障验收。GUI v2 将合数输入协调和同一 PARI 请求实现编入 `ecm_gui_v2.exe`，使用自身的子进程入口执行分析。GUI 构建和完整发布仍提供计算程序使用的共享诊断助手。内置 Elkies 与独立工具共享计数源码。默认包已包含其所需的 GMP 和模方程表。无 PARI 构建若要使用 Elkies，须另外提供完整的 `resource/pari/data/seadata/` 及其 README，无需安装 PARI DLL。

本地输出附带助手、GMP、PARI DLL、`resource/pari/data/seadata`、许可证和 `diagnostics-source.zip`，并生成逐文件及源码摘要的 `diagnostics_build_manifest.json`。Stage1/Stage2 发布打包核对该冻结身份，再将完整依赖纳入 ZIP，支持受限的相对目录路径；不打包用户配置、队列或日志。PARI 原始源码、配置头文件及 SEA 数据声明随包保留；没有 gp.exe。只复制计算 EXE 不构成完整的 DLL 诊断部署。

`-WithoutLocalPari`（共享助手/GUI 测试构建）或 `ECM_DIAGNOSTICS_LOCAL_PARI=OFF` 用于明确的无 DLL 测试，要求新目录；它不启用自动 GMP。Windows 发布候选要求完整 PARI 依赖。运行时 DLL 缺失时 Auto 可尝试用户配置的 GP。当前 Win64 ABI、预算与证明语义见[共享诊断层](../architecture/GROUP_ORDER.md#共享后端选择与进程隔离)。

从 `diagnostics-source.zip` 独立重建时按包内 `SOURCE-BUILD.txt` 设置 `ECM_DIAGNOSTICS_LOCAL_PARI=OFF` 和 `ECM_DIAGNOSTICS_PACKAGE_RUNTIME=OFF`。该模式使用包内 GMP 构建并复制其运行库，无需再次生成分发包。GUI v2 和诊断源码包都按现行 `src/io/` 依赖冻结输入。
