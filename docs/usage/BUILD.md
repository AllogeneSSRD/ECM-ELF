# 构建与发布

工具位于 `tools/build/`。Windows 从任意目录调用 PS1，或双击 BAT；BAT 转交参数，无参数运行结束后暂停。默认值由 PS1 维护；两个按 CUDA 版本命名的 release BAT 固定传入对应 profile 与 `-Jobs 16`。

工具链查找、依赖路径和测试开关见 [构建与辅助工具环境变量](ENVIRONMENT_TOOLS.md)。

Stage1 CUDA 所需 CGBN 头文件位于 `third_party/cgbn/include`；CMake 通过 `CGBN_INCLUDE_DIR` 指向该目录，需要其他安装位置时可在配置时覆盖。

## 构建入口

在仓库根目录运行完整 Windows 本地构建。

```powershell
.\tools\build\build_local.bat
```

命令编译全位宽 CUDA Stage1、CUDA/CPU Stage2、两个 OpenCL worker 和 GUI v2，并将程序、GWNUM 和诊断运行时部署到 `build_local/bin/`。可直接启动该目录的 `ecm_gui_v2.exe`，或执行 `ecm.exe stage1`、`ecm.exe stage2`。首次部署会创建 `ecm.toml`、`worktodo.txt`，重建时保留已有文件。组件日志位于 `build_local/logs/`，启动检查通过后生成 `build_local/local-build.json`。

原生 OpenCL Stage2 本机入口为 `tools/build/build_stage2_opencl_local.ps1/.bat`，生成 `build_local/stage2-opencl/ecm_opencl_stage2.exe`、GMP DLL 与 `opencl_resources/{ntt,stage2}`。依赖 C++、OpenCL 头／导入库和 GMP，可指定 `-Build`、`-OpenClRoot`、`-Gmp`、`-VcVars`。根 CMake 另提供 `ECM_BUILD_OPENCL_STAGE2=ON`。完整发布入口随两套 CUDA 包分发 OpenCL 程序和资源。

Stage2 本机与发布入口生成统一的 `ecm_stage2.exe`，链接 CPU Edwards 与 CUDA 后端。Windows 构建另需 Ninja 和 `.refactor/gmp-ecm` 源码，运行需安装 MSVC x64 Redistributable（含 OpenMP 运行时）。发布包附 GMP-ECM 源码与许可。CPU 专用本机构建及自编 `gwnum.dll` 见 [CPU Stage2](EDWARDS_CPU_STAGE2.md#构建与运行)。

完整包中的 `ecm` 和 `ecm_cuda` 均支持 `stage1`、`stage2` 子命令。分别本机构建时，将入口和 Stage2 worker 放在同一目录即可使用 `ecm stage2`；运行所需 DLL 和内核资源随各自 worker 部署。 [Stage2 程序查找顺序](STAGE2.md)

GUI 和工作程序共用 v4 `ecm.toml`。更新已有 v3 工作目录时，先保留旧配置，再导出 v4 文件验证。可一并导入原 GUI 偏好。[配置迁移](../architecture/CONFIGURATION.md#升级旧配置)

| 程序 | 开发 | 本机生产 | 发布生产 |
| --- | --- | --- | --- |
| Stage1 | `build_stage1_dev.ps1` | `build_stage1_local.ps1` | `build_stage1_release.ps1` |
| Stage2 | `build_stage2_dev.ps1` | `build_stage2_local.ps1` | `build_stage2_release.ps1` |

每项均有 `.ps1` 与 `.bat`。完整发布可分别使用 `tools/build/build_release_cu11.8.bat`、`build_release_cu13.3.bat`；`build_release.ps1/.bat` 保留双包总入口。两项阶段 release 入口只重建并验证相应阶段，不生成完整包。Stage1 本机/开发默认8路独立 CUDA TU 并行；Stage2 local 默认 `SplitCompile=8`。发布两阶段默认 `Jobs=16`，Stage2 cu13.3 聚合模式使用 `SplitCompile=8`，cu11.8及隔离备选使用1。构建入口不自动运行数学、GPU 或性能测试。

本机和开发默认构建 sm89。完整本地入口与 Stage1 接受 `-Arch 86`，Stage2 单独构建接受 `-Arch sm_86`。CUDA 组件分别保留在 `build_local/stage1/` 和 `build_local/stage2/`，OpenCL 按 profile 写到 `build_local/opencl/`，GUI v2 写到 `build_local/gui-v2/`。开发入口使用 `build_cuda_dev/`，Stage2 dev 默认使用实验引擎。Windows 发布缓存使用 `build_dev/stageN/cuda<版本>/sm<架构组>/<key>`，分发包写到 `release/ecm-elf-<版本>-cu<CUDA版本>/`。 [配置切换与归档](#用途与-profile-目录)

## WSL 2 本机构建

在 Ubuntu WSL 2 中使用 Linux CMake、GNU Make 和 GCC，输出 x86-64 ELF。CUDA Stage1 需要 Linux CUDA Toolkit 和 `third_party/cgbn/include`。WSL 从 Windows 驱动获取 CUDA 设备。在 WSL 安装 Toolkit 时选择仅含工具链的包。用 `nvidia-smi` 核对设备，再用实际的 Linux `nvcc --version` 核对编译器。 [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#installing-the-cuda-toolkit)

Ubuntu 依赖包括 `build-essential cmake git python3 libgmp-dev libssl-dev ocl-icd-opencl-dev`。CPU Stage2 另需 `autoconf automake libtool` 和 [GMP-ECM 源码](EDWARDS_CPU_STAGE2.md#构建与运行)的 Git checkout。已有的 Windows checkout 可以直接从 `/mnt/d/code/MPA-OpenCl` 构建。

```bash
cd /mnt/d/code/MPA-OpenCl
bash tools/build/build_stage1_wsl_local.sh 89
bash tools/build/build_stage2_wsl_local.sh
```

- Stage1 输出 `build_local/linux/stage1-sm89/ecm_cuda`，使用全档位、PARAM0 PRAC 和 resident 内核。默认从 `/usr/local/cuda/bin/nvcc` 取工具链，`ECM_NVCC` 可指定绝对路径。架构参数默认 89。两条脚本均可通过 `ECM_BUILD_JOBS` 调整并行数，默认 6。
- Stage2 输出 `build_local/linux/stage2-cpu/ecm_stage2`，支持直接读取 Edwards 存档和处理 worktodo。脚本默认从 `.refactor/gmp-ecm` 的 HEAD 提取源码到构建目录，也可传入另一处 GMP-ECM Git checkout。GMP-ECM 通过 Autotools 生成 Linux 配置并启用 OpenMP，CMake 链接 Ubuntu 的 GMP 与生成的 `libecm.a`。Linux CPU worker 支持 `auto`、`plain` 和 `ntt`。
- Windows CUDA/OpenCL Stage2 CLI 的进程隔离、队列调度与信号由 Win32 实现。CUDA 算术引擎可单独在 Linux 编译和调用。`relocation_probe` 读取单条曲线，参数顺序为 `Nhex Xhex a24hex B1 B2 D device relocation carrier`。

CUDA Stage2 的完整 CLI 移植涉及曲线子进程的清理和输出捕获、GPU 队列的跨进程同步，以及调优文件和环境变量读取。探针直接调用同一个生产算术入口，用于独立检查 WSL 上的 CUDA 计算。 [子进程](../../src/ecm/stage2/process.cpp) · [任务调度](../../src/ecm/stage2/task.cpp) · [规划与调优](../../src/ecm/stage2/planning/planning.cpp)

```bash
mkdir -p build_stage2_wsl_cuda_probe
printf '*\n' > build_stage2_wsl_cuda_probe/.gitignore
cmake -S . -B build_stage2_wsl_cuda_probe -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="${ECM_NVCC:-/usr/local/cuda/bin/nvcc}" \
    -DECM_CUDA_ARCHITECTURES=89-real -DECM_ENABLE_CUDA=ON \
    -DECM_BUILD_CUDA_STAGE2_PROBE=ON -DECM_BUILD_TOOLS=OFF
cmake --build build_stage2_wsl_cuda_probe --target relocation_probe --parallel 4
```

在独立目录运行 Edwards 交接样例。输入为 `10007 × (2^127−1)`，sigma 17、B1=20，Stage2 的 B2=40000 可找到 10007。`-d 0` 选择 WSL 的 CUDA 设备 0。

```bash
repo=$PWD
cd "$(mktemp -d)"
printf 'config_version = 4\n' > ecm.toml
printf '%s\n' '10007*(2^127-1)' |
    "$repo/build_local/linux/stage1-sm89/ecm_cuda" --config "$PWD/ecm.toml" \
        --curve ed --target gpu --gpu-algorithm cgbn -d 0 \
        -sigma 17 -gpucurves 1 -save stage1.save 20 0
"$repo/build_local/linux/stage2-cpu/ecm_stage2" --config ecm.toml \
    --save stage1.save --b2 40000 --backend plain \
    --results stage2.jsonl --submission stage2.json.txt
```

Stage1 的 `ecm` 目标也可在 Linux 构建。其 OpenCL GPU 路径需要能在 WSL 枚举平台的 ICD。本机 `clinfo -l` 未枚举到平台。可用 `ecm --target cpu` 走 CPU 路径，或使用 `ecm_cuda` 走 NVIDIA CUDA 路径。

## Linux x86-64 发布

从 Ubuntu WSL 2 或同工具链的 Linux x86-64 环境调用以下入口。除了本机构建依赖，发布还使用 Python 3.11+、GNU binutils 的 `readelf` 和 util-linux 的 `flock`。默认配置为 `sm_89` SASS、`compute_89` PTX 和 8 个并行任务。脚本检测实际安装的 Linux CUDA 工具链，通过 `--arch` 和 `--ptx-arch` 选择它支持的目标。`--ptx-arch none` 只生成 SASS。

```bash
bash tools/build/build_release_linux.sh
bash tools/build/build_release_linux.sh --skip-build --skip-package
```

第一条命令构建并打包。第二条只对现有组件做内容验证。构建目录默认为 `build_dev/linux/<profile>/`，包目录、`.tar.gz` 和摘要默认为 `release/ecm-elf-<版本>-<profile>-linux-x64*`。使用 `--build-root`、`--out` 指定独立目录。相同名称的发布产物保留原样，重新打包使用新的输出目录。可使用 `--skip-package` 只构建和验证组件。

- Linux 本机 Stage1 与发布共用分档模块生成器。两者均用 GNU Make 并行编译独立的曲线／param／容器单元。发布启用全档及 PARAM0 PRAC。
- Linux 本机脚本按 CMake/Make 依赖和时间戳增量构建。Linux 发布先按编译命令、编译器依赖文件、源码和对象的 SHA-256 核验，再交给 Make。命令或内容改变的单元重编。新增输入路径时，保守地重新验证依赖选路。各阶段构建完毕后重新核对输入，构建目录保留 `verified-build.json`。Windows 的严格 `HostOnly` 入口由 PowerShell 提供。
- 发布包含 CUDA Stage1 `ecm_cuda`、OpenCL/CPU Stage1 `ecm`、CPU Edwards Stage2 `ecm_stage2`、随程序查找的 OpenCL 资源、配置模板、所用源码和摘要。完整的 CUDA Stage2 worker 使用 Win32 宿主层，Linux 可用单曲线探针检查计算引擎。探针与 Windows GUI 属于独立构建。
- 打包核验 ELF、版本、最终程序及全档 Stage1 模块的 CUDA 镜像。运行依赖由目标系统提供，SONAME 和构建机 glibc 版本记录于 `release-manifest.json`。用于其他发行版或显卡时按实际依赖和运行资格验收。

0.69.9 的 `cu12.9-sm89-ptx89` 已在 Ubuntu WSL 2 验证。完整增量重跑复用 301 个单元，三个 ELF 的 SHA-256 一致。解包搬移后，RTX 4070 Ti 和 RTX 4060 Laptop 均通过 SASS 与强制 PTX JIT 用例，CPU Stage1 也通过同一 Edwards 存档用例。包内 CPU Stage2 从这些存档得到因子 10007。记录位于 `data/experiments/linux_release_20261119/`。

## 默认策略

GUI v2 使用独立入口`tools/build/build_gui_v2.bat`，默认生成`build_local/gui-v2`。常规目标包含群阶分析助手及匹配的GMP DLL，无需CUDA；本机候选继续使用本地Zen3/BMI2依赖，未声明通用x64发布资格。`tools/build/package_gui_v2.ps1`是独立GUI候选打包入口，会附带对应GMP源码/许可；与下文计算worker的release策略分开，详见[GUI v2](GUI_V2.md#构建与启动)。

Worker HTTPS 服务链接 vcpkg 的 x64-windows OpenSSL 3。通过 `-OpenSslRoot` 指定安装前缀，本机构建默认使用 `D:/code/vcpkg/installed/x64-windows`。输出和独立 GUI 包带有两个 OpenSSL DLL 及许可。完整发布包的 GUI 和 OpenCL 组件共用同一套 OpenSSL 运行库，打包时核对摘要。各工作流的证书和私钥由部署者配置。 [Worker 网页服务](GUI_V2.md#worker-网页服务)

Stage1 本机、开发与发布构建使用完整位宽和曲线族、通用 Montgomery、TPB128 及分档寄存器策略，并默认编译 PARAM0 PRAC 和 resident ladder。直接调用 CMake 时 `ECM_CUDA_ENABLE_PRAC` 也默认为 ON。本机及开发可通过 `-EnablePrac:$false` 省去两者，`-Tiers` 可限制容器档位。运行时默认使用 ladder，可在 TOML 中为 PARAM0 启用 PRAC。见 [Stage1 设置](STAGE1.md#cuda-cgbn-montgomery-param0)。

PRAC 的标准实例按受支持的 PARAM0 容器位宽与 TPI 生成，每档编译域导入、域导出、resident ladder 和 PRAC 等模式。搜索级别只改变主机生成的链计划，切片深度只改变这些内核的提交方式。Stage1 默认 local 在固定目录内切换 PRAC。普通 PARAM0/2/3 和 Edwards 的编译命令与依赖保持一致，经正常预检可直接复用。开启时编译缺失或失效的 PRAC 模块并链接，关闭时链接提示实现。实验变体的裁剪方案见 [PRAC 构建拆分计划](../development/GPU_STAGE1_PRAC_BUILD_DRAFT.md)。

Stage1 local/dev/release 统一使用构建生成的实例入口。`-KernelLayout isolated` 为兼容写法。正式 Stage1 入口显式传入 `ECM_CUDA_ISOLATE_TIERS=ON` 并纳入 profile 身份。local 保持单架构、压缩、无 PTX。已有缓存必须通过 profile、编译命令、依赖和对象内容核对。

位宽唯一清单为 `src/cuda/dispatch/tiers.def`。`-Tiers` 在构建身份和 CMake 选档前通过同一归一化器处理：去除空白、去重、按清单排序；空字符串为全档，未知位宽、空列表项和分号分隔会报错。`"1024, 384,384"` 与 `"384,1024"` 产生相同选档身份。Edwards binary/NAF 共用32个容器入口，Montgomery PARAM0/2/3 各31个，共125个基础模块。容器边界仍按 Edwards 一位余量、Montgomery 六位余量判断，见 [位宽与资源](../architecture/STAGE1.md#位宽与资源)。

实例入口、PRAC 工厂表和 `cuda_modules/stage1/modules.json` 由 `tools/build/internal/cuda_modules.cmake` 在构建目录生成，内容不变时不更新时间戳。PRAC 全档生成 31 个标准几何及 5 个稀疏候选模块，链接到 `ecm_cuda_prac` 对象目标。标准/alternate、single、constants 分别包含自己的设备模板，候选头变化不会进入标准核的依赖闭包。独立 Edwards 与主机等待探针共用这个生成器。

Montgomery 普通核保留原有分档寄存器策略，旧 NVCC 的独立编译单元继续使用56/128/255预算；PRAC 保留原有每核属性及旧工具链行为，不额外增加 TU 上限。已无作用的 grouped 专用 `ECM_MAXRREG_SMALL` / `ECM_MAXRREG_SUYAMA` 非零设置会报错；统一上限和算术环境策略保持原规则。

新功能构建入口 `tools/build/test/build_edwards_gpu_workers.ps1` 可用 `-Stage stage1 -Tiers '' -Jobs 8` 编译完整三曲线族。该 worker 测试入口默认仅1024；检查其他位宽前需显式选档或使用空列表编全档。

`build_edwards_gpu_stage1_probe.ps1` 默认8路并行；`-WorkerBuild <stage1构建目录>` 在源文件、命令、架构及对象摘要全部匹配时，复用该worker的Edwards对象，只编译探针和CPU参考，再链接独立验证程序。构建日志 `par_nvcc/timings.json` 区分队列实际墙钟和各TU同时运行的时间之和，后者不作为串行构建实测或加速比。

Stage1 并行构建在最终 CMake 构建的控制台输出及失败摘要中隐藏 CUDA SDK 头文件的 MSVC C4819 编码警告，以及 `/showIncludes` 的头文件列表。包含列表支持中英文前缀，也识别中文 UTF-8 被按 CP936 解码后出现的 `娉ㄦ剰: 鍖呭惈鏂囦欢:`。过滤在输出显示时进行，CMake 仍可生成头文件依赖记录。项目源码的同号警告和其他诊断照常显示。完整的最终构建输出保存在 `<BuildDir>/par_nvcc/cmake-build.log`，各 CUDA 编译单元的原始输出仍保存在同目录的 `.log` 和 `.err.log` 中。

独立探针默认编全档，可用 `-Tiers 384` 构建单档；验证时执行 `edwards_gpu_stage1_probe.exe 1 <新输出目录> 384` 检查回退、上限和三种执行模式。多档受限构建使用末尾参数 `--compiled-tiers`，全档完整用例则省略最后参数。探针编译和链接均显式使用 `/MD` 与 worker 一致。短标量 CPU 参考使用 w2，边界输入仅按奇数模数和有效曲线构造筛选，避免把大素数搜索或大 CPU 字典作为算术验收的前置工作；末点、GCD、点不变量和恢复比较均保留。

Stage2：独立生产 CUDA 引擎，固定 Goldilocks PTX 后端、canonical 减法、`AddSubMask=1`、`OuterUnrollU=0`。这里“PTX 后端”是内联模算术，不表示一定携带驱动 JIT 的 compute PTX。开发引擎由独立 wrapper 选择。

Stage2 local/release 默认 `-KernelLayout grouped`：设备实现使用算术和NTT两个聚合CU，支持的工具链通过 `SplitCompile` 在单次nvcc内并行优化。完整发布使用 `-Stage2KernelLayout isolated`、阶段发布使用 `-KernelLayout isolated` 可启用176模块隔离备选；该备选仅适用于生产引擎。聚合与隔离使用不同profile和清单，`-SkipBuild` 不接受布局混用。CUDA11.8没有 `--split-compile`，旧包固定1，不传入不支持的选项。

本机Windows CUDA13.3.73的ptxas在严格句柄检查环境中使用文件内部并行可能报`0xC0000008 / INVALID_HANDLE`。保持`SplitCompile=8`时从沙盒外运行正式脚本；沙盒内可显式使用`-SplitCompile 1`，并选择独立构建目录。不要为这一已确认的环境问题改动算术或关闭系统检查；具体证据见[诊断资料](../development/PTXAS_SANDBOX_DIAGNOSIS_DRAFT.md)。

## 工具链与架构

完整发布默认生成两个 CUDA profile；PTX 与 SASS 独立指定，公开 release 入口不再接收旧 `Archs/PtxArch` 参数。

| 分发目录 | CUDA | 唯一 PTX | 唯一 SASS |
| --- | --- | --- | --- |
| ecm-elf-&lt;版本&gt;-cu11.8 | 11.8 | compute_50 | sm_60 |
| ecm-elf-&lt;版本&gt;-cu13.3 | 13.3 | compute_75 | sm_80 |

需要安装所选 CUDA、相容的 Visual Studio x64 C++ 工具集、Git、CMake、Python、PowerShell 5.1+ 和 GMP。完整发布用 `-Cuda118Root`、`-Cuda133Root`、`-VcVars`、`-Gmp` 覆盖安装入口。脚本在构建前核对所有请求工具链的真实版本、虚拟/原生目标及 MSVC 支持范围；缺少任一默认工具链即失败。local/dev 保留各自 `-CudaRoot` 参数。

两阶段直接生成对应 profile 的双目标镜像，不经过六架构裁剪。`tools/build/internal/release_profiles.ps1` 是发布目标的唯一配置。不同 CUDA/MSVC/profile 的缓存目录分离；最终 EXE 的 cuobjdump 镜像检查和逐模块 PTX 清单留在构建目录。构建、兼容 SASS、强制 PTX JIT 和目标实体 GPU 运行是不同的验证条件。

Windows 旧包面向 Maxwell/Pascal：sm50/52 需要 PTX50 JIT；sm61 可使用 sm60 同大版本相容 SASS。452.39 是 CUDA11.x 小版本兼容条件，不能当成11.8 PTX 的最低驱动；522.06是11.8对应的Windows驱动，作为候选测试基线。实际旧卡、旧驱动尚须分别验证，显式加载不能修复不支持的 PTX ISA。[NVIDIA 11.8发布说明](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html)、[小版本兼容限制](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

### GPU 型号与发布包选择

Family 是微架构，Chip 是芯片代号，Compute Capability（CC）是设备计算能力。例如 RTX 4070 Ti 使用 AD104、CC 8.9，对应本机编译目标 `sm_89`；CC 数字与 CUDA Toolkit 版本号相互独立。型号、芯片及 SM 信息从本地 `.refactor/NVIDIA GPU Family_Chip_SM_CUDA速查表.html`（[上游速查表](https://jacocheung.github.io/visualization/cheatsheets/nv-gpu-family/)）提取，并于2026-10-25对照 [NVIDIA 当前 GPU 表](https://developer.nvidia.com/cuda/gpus)和[旧 GPU 表](https://developer.nvidia.com/cuda/gpus/legacy)核对。只保留构建选型需要的代表型号，移动版、OEM及同名不同芯片产品应按实际设备 CC 确认。

下表的选路由当前发布目标与 NVIDIA 镜像兼容规则推导，前提是操作系统、驱动和运行库均兼容；它不表示这些实体显卡都已完成本项目验收。已测设备、驱动与待验证范围见[发布/JIT验证](../performance/RELEASE_JIT.md#兼容性边界与待验条件)。

| 微架构 | 代表芯片 / 产品 | CC / 本机目标 | 对应发布包及默认镜像路径 |
| --- | --- | --- | --- |
| Maxwell | GM107；GTX 750 / 750 Ti | 5.0 / `sm_50` | cu11.8，PTX50 JIT |
| Maxwell | GM200 / GM204 / GM206；桌面 GTX 950–980 Ti | 5.2 / `sm_52` | cu11.8，PTX50 JIT |
| Pascal | GP100；Tesla P100 | 6.0 / `sm_60` | cu11.8，SASS60 |
| Pascal | GP102 / GP104 / GP106 / GP107 / GP108；GTX 10系、GT 1030 | 6.1 / `sm_61` | cu11.8，兼容 SASS60 |
| Volta | GV100；V100 / Titan V | 7.0 / `sm_70` | cu11.8，PTX50 JIT |
| Turing | TU10x / TU11x；RTX 20系、GTX 16系、T4 | 7.5 / `sm_75` | cu13.3，PTX75 JIT |
| Ampere | GA100；A100 / A30 | 8.0 / `sm_80` | cu13.3，SASS80 |
| Ampere | GA10x；RTX 30系、A40 / A10 | 8.6 / `sm_86` | cu13.3，兼容 SASS80 |
| Ada Lovelace | AD10x；RTX 40系、L4 / L40 / L40S | 8.9 / `sm_89` | cu13.3，兼容 SASS80 |
| Hopper | GH100；H100 / H200 | 9.0 / `sm_90` | cu13.3，PTX75 JIT |
| Blackwell 数据中心 | B200 / GB200 | 10.0 / `sm_100` | cu13.3，PTX75 JIT |
| Blackwell Ultra | B300 / GB300 | 10.3 / `sm_103` | cu13.3，PTX75 JIT |
| Blackwell 图形 / 工作站 | GB20x；RTX 50系、RTX PRO Blackwell | 12.0 / `sm_120` | cu13.3，PTX75 JIT |

Kepler（CC 3.x）及更早设备低于两个包的 PTX 下限，当前 CUDA 包不提供对应镜像。Turing及更新设备优先选择现代包；旧包即使可通过 PTX 在新卡运行，也保留旧虚拟目标选出的算术路径，JIT 不会重新进行 C++ 条件编译。已有 sm89 上的性能原因与对照见[旧包算术后端](../performance/RELEASE_JIT.md#旧目标-ptx-在-ada-上的持续吞吐)。

Jetson / ARM 平台单独选型：Orin 为 CC 8.7（`sm_87`），Jetson Thor 的 T4000/T5000 为 CC 11.0（`sm_110`），DGX Spark / GB10 为 CC 12.1（`sm_121`）。这些 CC 对照不意味着 Windows x64 发布包可以在 ARM/Jetson 上运行，也不将其纳入上表的 SASS 兼容推导。[NVIDIA GPU 表](https://developer.nvidia.com/cuda/gpus)

### 原生编译、PTX 与驱动边界

- CUDA13.0已移除 Maxwell、Pascal、Volta 的离线编译及库支持；为这些设备重新编译需使用仍支持对应目标的12.x或更早工具链。本项目保留 cu11.8 旧包，现代包最低虚拟目标为 compute75。[CUDA13.0发布说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures)
- Ada `sm_89` 与 Hopper `sm_90` 的原生编译从 CUDA11.8 开始；Blackwell `sm_100` / `sm_120` 从 CUDA12.8 开始；`sm_103` / `sm_103a` 和 `sm_121` 从 CUDA12.9 开始。这里是工具链接受目标的下限，不是旧 PTX 在新硬件上 JIT 的下限，也不是本项目所有依赖的最低版本。构建时仍由工具链解析器核对实际 nvcc 目标列表。[Ada兼容指南](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html)、[Hopper兼容指南](https://docs.nvidia.com/cuda/archive/11.8.0/hopper-compatibility-guide/index.html)、[CUDA12.8说明](https://developer.nvidia.com/blog/cuda-toolkit-12-8-delivers-nvidia-blackwell-support/)、[CUDA12.9发布说明](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html)
- `compute_XX` 是虚拟编译目标，保留为 PTX 后由驱动 JIT；`sm_XX` 是原生 cubin/SASS 目标。普通 cubin 可在相同 CC 主版本、相同或更高次版本上使用，例如 sm80 → sm86/89；不能跨主版本推导到 sm90或sm120。普通 PTX可向更高 CC 前向编译，仍要求驱动识别编译器生成的 PTX ISA。[Blackwell兼容指南](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html#application-compatibility-on-blackwell-architecture)
- `-gencode arch=compute_90,code=sm_90` 只保留 SASS。若要同时保留 PTX，须另外指定 `code=compute_90` 或在 `code` 列表中包含它；本项目发布脚本分别显式指定唯一 PTX 和唯一 SASS。`sm_90a` / `compute_90a` 等带 `a` 的架构专用目标不具有普通 PTX 的跨代前向兼容保证，不能替代当前发布回退目标。[NVCC目标保留规则与架构专用限制](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

设备 CC、编译 Toolkit、驱动支持的 CUDA/PTX 能力需要分别检查。`nvidia-smi` 显示的 CUDA Version 不等于已安装的 Toolkit；本机 Toolkit 版本也不能单独判断某个发布 EXE 是否可运行。旧驱动、13.x小版本兼容及本项目实测边界统一见[发布/JIT验证](../performance/RELEASE_JIT.md#兼容性边界与待验条件)。OpenCL `ecm.exe` 使用另一套后端和驱动能力检查，CUDA SM 表不作为其支持列表。

## 完整发布与按需加载

release入口先自动同步业务配置和GUI v2派生文件，再解析依赖和构建组件；任一生成步骤失败即停止。`-SkipBuild` 仅检查生成物，不自动更新它们；过期时需先正常构建。无内容变化的生成物不改时间戳。

运行 `tools\build\build_release_cu11.8.bat` 或 `build_release_cu13.3.bat`，分别构建对应 CUDA 的完整包；两者均传入 `-Jobs 16`，并只预检所选 CUDA 工具链。BAT 可继续传入 `-OutDir`、`-SkipBuild` 等参数；需要调整 profile 或并行数时，直接使用 `build_release.ps1 -Profile cu11.8 -Jobs <数量>`。`build_release.ps1/.bat` 默认构建 GUI v2、共享 OpenCL worker 和两套 CUDA Stage1/Stage2，默认并行数也是16。

发布入口将整次控制台输出同时写到 `<OutDir>/release-v<主程序版本>-<profile>.log`，默认例如 `D:\code\MPA-OpenCl\release\release-v0.52.3-cu11.8.log`；双包总入口使用 `release-v0.52.3-all.log`。日志包含配置同步、原生构建输出、验证、打包、错误及最终退出码，运行中持续刷新。相同版本/profile 再次执行会覆盖上次日志，需要保留多次记录时先复制日志或指定其他 `-OutDir`；组件入口也遵循这一命名。

`-VerifyJobs` 默认4，控制CUDA逐单元的复用预检、构建后复查和最终身份核对内部并行数，与编译的 `-Jobs 16` 独立；可经BAT传入 `-VerifyJobs 8`。预检全部成功后才进入编译，编译完成后复查，再进行最终核对和打包，阶段间保持顺序。每阶段创建独立工作池，重新读取依赖、命令和对象内容；不跨阶段缓存内容摘要，不以时间戳代替内容检查。失败会终止该阶段并释放其工作池。

完整包生成到 `release/ecm-elf-<主程序版本>-cu11.8/`、`release/ecm-elf-<主程序版本>-cu13.3/`，ZIP/SHA256 同层存放，ZIP 名为 `ecm-elf-<主程序版本>-cu<CUDA版本>-win-x64.zip`。ZIP 内的唯一顶层目录保留完整包名，例如 `ecm-elf-0.52.1-cu11.8/`。两个 CUDA 包可先后发布到同一个 `-OutDir`。

`-SkipBuild` 仍核对源码、profile、工具链、依赖、对象和程序身份。`-SkipPackage` 只构建/验证。`-BuildRoot` 默认 `build_dev`；`-OutDir` 默认 `release`，必须与构建目录分离。每个阶段的精确叶目录记录在 `<BuildRoot>/components/cu<版本>.stageN.json`，不按时间扫描“最新程序”。所选包的目录、ZIP 或 SHA256 已存在时均拒绝覆盖，重打包使用新的 `-OutDir`，以保留用户配置和队列。

每个 CUDA 目录内同层包含 OpenCL `ecm.exe`、`ecm_cuda.exe`、`ecm_stage2.exe`、`ecm_gui_v2.exe`、群阶/诊断助手、唯一通用 `gmp-10.dll`、TOML模板、空队列、语言资源、基础 ELY 四个资源/声明文件、PARI诊断依赖及许可/对应源码。OpenCL附带 `opencl_resources/`、OpenSSL运行库及许可；两套CUDA包共用相同OpenCL产物，OpenCL内核统一由驱动JIT，不按CUDA版本区分。GUI 使用独立版本号；版本文件夹取计算主程序版本。完整包不附原 GUI 或额外宠物皮肤。构建/测试 manifest、验证缓存、原始日志和计时不进入分发目录。

完整入口通过 `build_opencl_local.ps1 -BuildRole release` 在 `<BuildRoot>/opencl-release` 构建独立发布用途的OpenCL worker，使用通用vcpkg GMP并关闭CUDA编译器。可用 `-OpenClRoot`、`-OpenSslRoot` 覆盖头文件/导入库及OpenSSL安装位置。构建前后核对保守源码集合、工具链、依赖和资源身份；`-SkipBuild` 只核对已有产物，不为缺失组件补建。发布程序默认从自身目录查找OpenCL资源，显式 `--kernel-root` 仍优先。OpenCL加载器由用户安装的显卡驱动提供，包内不附厂商驱动。

OpenCL入口输出依赖/编译器、源输入快照、CMake配置、编译链接、依赖部署及最终核对阶段；原生构建输出实时显示，并保存在叶目录的 `build.log`。Stage1在CMake输出设备架构后报告配置耗时和源码扫描，再逐批汇报CUDA复用预检与构建后复查的进度。`par_nvcc/timings.json` 单独记录 `verify_jobs`、`reuse_preflight_seconds` 和 `reuse_postcheck_seconds`；这些是内容身份检查耗时，不算入nvcc编译时间。无须重编CUDA时仍执行内容核验。Stage2的预检、复查和最终逐单元身份核对同样使用 `VerifyJobs`；源码集合、工具链/profile和整程序摘要核对保留原有顺序。

无改动验证样本（2026-10-24）：0.52.3、CUDA 11.8/MSVC 14.16、Stage1全128个CUDA单元，`-Component stage1 -SkipPackage -VerifyJobs 8` 整个入口墙钟119.830秒，其中预检18.959秒、复查18.859秒，最终逐单元核对约19.7秒；128个单元全部复用，无C++编译或链接，EXE及构建manifest前后SHA256相同。设备为Ryzen AI 9 HX 370（12核/24线程），暖文件缓存，未锁定CPU功耗/时钟，存在桌面活动，不运行GPU计算，样本数1。计时从调用release入口到退出，不包含外部取证；输入、二进制/manifest摘要、逐TU计时及原始日志见 `data/experiments/release_parallel_verify_20261024/unchanged8_verified.json`、同名 `.manifest.json` 和 `.log`。这不是完整双包或打包耗时，也不作为稳定加速比。

cuobjdump提取结果保存在 `<BuildRoot>/components/cuobjdump-cache/`，按对象或EXE内容SHA256、工具路径/摘要以及验证脚本身份区分。未变输入复用提取结果；对象、EXE、工具或验证脚本变化时重新检查相应输入。缓存损坏/缺失自动重建，失败的工具调用不写入缓存；成功条目逐个原子落盘，中断后可复用已完成条目。每次打包仍核对源码、profile、依赖、对象/EXE身份、当前模块成员及PTX/SASS目标，不因缓存命中跳过这些门禁。日志汇报复用和实际检查数量；完整入口加 `-ReinspectCuda` 可强制重新提取所有请求组件的CUDA镜像。

Stage1 local/dev/release默认由 `tiers.def` 派生125个曲线/param/容器模块，另保留3个常规 CUDA 单元；Edwards binary/NAF 共用对应容器。Stage2默认使用两个聚合设备单元，共享原有设备常量；隔离备选由原始显式实例和薄发射器派生176个设备模块，主机常量快照只同步到被调用的模块。生成文件保留于构建目录，其原始源码/生成器均参与身份验证。

CUDA worker 在首次 CUDA 调用前将未设置的 `CUDA_MODULE_LOADING` 默认设为 `LAZY`；用户显式值保留。Stage1 全档枚举使用纯元数据，Montgomery全档`--gpu-info`的`blocks_per_sm=0`表示尚未查询occupancy；指定实际输入位宽后只取得选中档位的内核/occupancy。懒加载需要驱动支持；旧驱动或显式 EAGER 下的加载范围不据此获证。按需 JIT 的最终资格以实际加载模块观察为准，不能只凭 TU 拆分宣布通过。

Stage2聚合模式不提供按容量隔离JIT的保证：算术或NTT镜像可能包含未选容量/变体。静态打包仍检查两个对象、完整设备入口/实例成员及PTX/SASS目标，不再将176个独立镜像作为默认条件。隔离备选继续验证逐模块成员。`test_release_runtime.py` 默认保持原隔离范围门禁；聚合模式必须显式传入 `--allow-grouped-stage2`，报告记录布局，数学及镜像选路验证保留，结果不声明逐容量隔离通过。0.52.1隔离构建的已有JIT数据不能作为聚合模式的运行资格。

## nvcc 编译计时

正式 CMake、独立 Stage2 和维护中的探针构建在实际 nvcc 编译/链接命令附加 `--time`。每次执行写入独立 `<build>/timing/<唯一ID>/nvcc.csv` 及命令/退出码/外层经过时间记录，避免并发追加同一文件；计时路径不进入语义编译指纹。无改动复用不生成虚构耗时，失败记录保留，成功但缺少非空 CSV 会报错。CXX 编译只保留主机/队列计时。并发单元耗时之和不等于队列墙钟，nvcc 内部阶段与外层时间不能重复相加。

上述样本覆盖项目目标的编译和链接；版本查询及CMake内部编译器识别/能力探测不计入目标编译样本。

`tools/build/test/build_cuda_jit_trace.ps1` 编译测试专用 CUPTI 观察 DLL；`tools/test/test_release_runtime.py --help` 指定冻结基线、观察器、设备和证据目录，分别验证数学结果、实际模块及冷/热独立缓存。观察器不随发布包分发。JIT 编译、缓存加载/存储活动与进程墙钟分别记录；缺少独立 JIT 记录不能填零或把完整启动时间称为纯 JIT 时间。强制PTX变量不能替代实际镜像观测；本机现代包的PTX验证方法、对应测试副本及覆盖限制见[发布/JIT验证](../performance/RELEASE_JIT.md)。

发布对象的独立数学探针由 `tools/build/test/build_release_probes.ps1 -Profile cu11.8/cu13.3 -Stage stage1/stage2` 构建。`build_release_ptx_fixture.ps1` 只在独立目录制作并核对 PTX 测试副本，不覆盖发布 EXE。混合队列范围与完整包验证分别使用 `tools/test/test_release_switching.py`、`test_release_bundle.py`；输入和新证据目录须显式指定。

## CPU Stage1 本地 GWNUM 31.6

Windows x64 的 `ecm.exe` 与 `ecm_cuda.exe` 默认包含 GWNUM 加载接口。安装 Visual Studio C++ x64 工具和 CMake 3.20 或以上版本。下载并解压完整的 Prime95 31.6 build 1 源码归档以保留 GWNUM 的相邻依赖。 [Prime95 31.6 build 1 源码归档](https://www.mersenne.org/download/software/v31/31.06/p95v3106b01.source.zip)

在 Visual Studio x64 Native Tools 命令提示符中打开 PowerShell，然后从仓库根目录运行构建脚本。

```powershell
.\tools\build\build_gwnum_local.ps1 -GwNumRoot 'D:\src\p95v3106b01.source\gwnum'
```

省略 `-GwNumRoot` 时使用 `.refactor/p95v3106b01.source/gwnum`。脚本优先复用已有的 `gwnum64.lib`，缺失时在上游目录执行 `nmake /f compil64 gwnum64.lib`。若上游构建还需重编汇编对象，按其 makefile 将 `uasm64` 和 `strip` 加入 PATH。

将 `build_local/gwnum/gwnum.dll` 复制到 `ecm.exe` 或 `ecm_cuda.exe` 所在目录，再执行 `'2^991-1' | .\ecm.exe --target cpu --curve mont --impl gwnum -sigma 26 -gpucurves 1 1000 1000`。TOML v2 可在 `[stage1]` 设置 `target = "cpu"`、`curve = "mont"` 和 `cpu_implementation = "gwnum"`。v1 使用 `impl = "gwnum"`。GWNUM 支持 Montgomery PARAM0 的二进制 ladder。显式选择时，DLL 缺失或 ABI 不匹配会报错。自动选型仍使用 GMP 或 IFMA。

该 DLL 只导出 ECM-ELF 的 `ecm_gwnum_get_api`，通过版本化接口执行 Stage1 ladder。它静态链接 GWNUM 的算术、FFT 计划和内核，链接器会拉入这些例程的传递依赖。当前 Windows x64 构建约 23 MiB，链接映射中包含上游 `gwnum64.lib` 的 68 个对象成员中的 66 个。它不链接 Stage2 所用的 `polymult64.lib`。

0.63.0 的 Windows x64 验证覆盖缺库诊断、队列保留、36 条曲线对拍及检查点恢复。构建脚本分别验证了复用静态库和用归档内汇编对象重建静态库。记录在 `data/experiments/cpu_stage1_gwnum_0630/gwnum-rename-final/` 和 `build_dev/gwnum_rename_checks/from-source.log`。

常规发布包提供加载接口，本地 DLL 由使用者从官方 GWNUM 31.6 归档构建。上游条款及公开分发组合所需的许可依据见 [GWNUM 31.6 许可与分发边界](../reference/GWNUM_LICENSE.md)。

独立 CPU Stage2 的 GWNUM／polymult 构建入口见 [Edwards CPU Stage2](EDWARDS_CPU_STAGE2.md)。

## Stage2 本地构建与 GWNUM

统一版 Stage2 构建到 `build_local/stage2` 时，默认从当前源码一并构建 `gwnum.dll`，放在 `ecm_stage2.exe` 旁。

```powershell
.\tools\build\build_stage2_local.bat
```

插件使用与 Stage2 相同的 MSVC 和 GMP，默认读取 `.refactor/p95v3106b01.source/gwnum` 并复用已有的 GWNUM／polymult 静态库。构建会验证 `ecm_stage2.exe` 能加载相邻 DLL。CUDA 对象通过复用检查时，`-HostOnly` 也会更新插件。其他自定义构建目录可用 `-WithGwDll` 启用，发布角色不接受该选项。

## GMP 与打包

本机/开发默认使用本地 Zen3 GMP；发布默认使用 vcpkg 通用 x64 GMP，缺失时明确报错，不自动回退到 Zen3。自定义 `-Gmp <prefix>` 必须提供匹配的头文件、导入库、DLL 和许可证。Zen3 库使用 BMI2/ADX 等指令，其 CPU 兼容范围由实际构建决定。

完整包的载荷见上节。GMP 发布依赖要求可验证的 vcpkg `share/gmp/vcpkg.spdx.json`、匹配的头文件/导入库/DLL、配方与上游源码；缺少对应材料会在构建前失败。Zen3 不作为发布回退。ZIP 从干净暂存目录生成，不收录 save、日志和运行数据。

对应源码快照从当前Git检出根枚举源码，包含未提交的新源码，排除被忽略的测试输出；固定第三方源码和许可另按明确目录纳入。解压源码重建完整包时，先在解压根执行`git init`，并准备上述工具链、vcpkg GMP和PARI材料；打包拒绝借用解压目录父层的另一个仓库。

发布统一输出到 `release/ecm-elf-<版本>-cu<CUDA版本>/`；分阶段入口只生成构建组件记录。`components/package-manifest.json` 保存本次所选包的目录名、ZIP 名、包内文件、EXE、ZIP及模块报告摘要；它只证明构建和静态镜像/载荷检查，不自动获得运行时资格。`tools/test/test_release_bundle.py --release release --manifest <构建目录>/components/package-manifest.json --output <新证据目录>` 验证当前布局，也保留对已有 schema 1 冻结包的检查能力。

打包首先通过真实生成器读取Stage2只读入口清单，接口检查在耗时的CUDA镜像提取之前完成；只读模式不生成隔离源码。后续输出当前profile、阶段及PTX模块检查进度，区分组件身份验证与cuobjdump镜像检查。

## 复用构建

Stage1 默认启用增量复用，按编译命令、响应文件、递归依赖内容与对象 SHA256 判断 CUDA 对象是否可复用，保留时间戳也不能绕过内容校验。`-Incremental` 保留为兼容参数，缺少当前依赖记录的旧对象会重编一次。`-FullRebuild` 删除 CUDA 对象后重编，内部并行编译器的 `-Rebuild` 强制编译选中的单元。主机 CXX 文件由 CMake/NMake 管理。主程序、结果输出和 NTT 调优显式依赖公共版本头，local 构建核对产物的 `--version`。`-HostOnly` 要求已配置的同 profile 目录，在配置和主机编译前验证所有 CUDA 对象及原生依赖时间戳，任一失效即拒绝。`-HostOnly` 与强制重建互斥。旧 `-RelinkOnly` 会明确报错，主机修改使用正常增量或 `-HostOnly`。

Stage1 在 CMake 配置前批量读取 Git HEAD 中的源码 BOM 基准，检查 `kernels/` 和 `src/` 中对应该版本的工作区文件。BOM 不一致时只修正文件开头，保留正文。独立诊断入口 `tools/diag/ensure_bom.ps1 -NoFix` 可只报告差异。

并行预检同时检查 NMake 的依赖时间戳。CUDA 对象即使通过内容校验，只要其依赖、目标的 `flags.make` 或 `compiler_depend.ts` 更新，普通构建仍将该对象交给并行队列编译。每个单元成功后立即保存 `.ecm-state.json`。中断后，以相同配置重跑时，已写完记录且再次通过预检的对象可以复用，缺少记录或校验不通过的对象重新编译。

复查通过后，并行驱动将每个 CUDA 对象对应的 NVCC 依赖记录（`.obj.ecm.d`）同步到 CMake 使用的 `.obj.d`。CMake 据此刷新 NMake 的依赖规则，替换旧路径并保留真实依赖。内容相同的依赖文件保留时间戳。这一步也覆盖本次复用的对象。如果 Windows 拒绝替换文件，脚本会尝试原位写入，并在同步成功后启动 NMake。

Windows 上使用 MSVC 和 NMake 构建时，按主机编译实际使用的 `/utf-8` 选项重新探测 `/showIncludes` 前缀。既有构建目录首次启用这条规则时会重编 Stage1 主机对象，重新生成含头文件的 `.obj.d`。之后的增量构建沿用这些依赖。可在 MSVC x64 开发者终端运行 [依赖回归](../../tools/build/test/test_nmake_host_dependencies.py)，验证旧构建迁移和后续仅改头文件的情况。Stage2 的专用构建入口继续校验编译器依赖清单，新 MSVC 用 `/sourceDependencies`，14.16 用 `/showIncludes`。

配置读写、sigma 生成、曲线 CPU 参数化、运行选择、逐曲线结果、checkpoint/save、data/result/tune.toml/屏幕的主机实现正文使用普通 CXX。`tools/test/test_host_incremental_boundaries.py` 通过正式 local 脚本验证这些正文修改只重编译主机单元，随后恢复源文件；不会改写对象或清单强行复用。接口、CUDA runtime 或其实际依赖的修改仍可能重编译 CU。验收证据与适用构建见 [统一 Stage1 实施记录](../development/CUDA_STAGE1_UNIFICATION_DRAFT.md#p5-完成完整档位兼容编译边界与固定条件对照)。

Stage2 默认逐编译单元复用，整体源码/构建签名变化不会直接触发整组重编；每个失效单元打印重编原因。主机 `.cpp` 使用选定 MSVC 的普通 C++ 编译，保留原有 `/MT`、C++17、`/O2`、`/EHsc` 和 NTT 宏；CUDA `.cu` 与链接仍使用 nvcc，真实 runtime 调用仍需 CUDA SDK。MSVC的编译器依赖记录将实际 SDK/STL/宏包含纳入同一内容与对象身份校验，不以本地正则扫描替代编译器依赖。链接命令、GMP 导入库、对象摘要和程序摘要全部匹配时跳过链接；旧清单首次建立链接输入记录可能需要一次链接。

Stage2 的 `-HostOnly` 在任何编译前核对完整清单，只复用身份一致的 CUDA 对象，主机部分仍按需编译；架构、后端、工具链、GMP 头、CUDA 依赖或任一 CUDA 对象改变时拒绝。`-HostOnly` 与强制重建的 `-Rebuild` 互斥。普通复用和发布 `-SkipBuild` 同时核对程序、编译单元、依赖和对象；旧 manifest 缺少身份记录时须正常重建。保留构建目录中的 `.ecm.d`、`.ecm-state.json`、源清单和 manifest；不能修改清单或替换 DLL 来绕过核对。

## 用途与 profile 目录

dev、local、release 和测试构建入口在写入产物前，为输出目录创建或补齐内部 `.gitignore`，内容为一行 `*`；该文件自身也被忽略，不提交占位文件。构建根目录及实际叶目录分别初始化，嵌套的 `build` / `build_*` 容器也补齐规则；显式指定其他目录名称时沿用同样行为，无须向仓库根 `.gitignore` 登记路径。发布包的分发目录不添加该构建标记。

共享入口为 `tools/build/internal/build_directory.ps1` 的 `Initialize-EcmBuildDirectory`；部分测试入口直接写入同一规则。已有正确标记不必重写，缺失或含其他规则的构建标记会补为 `*`。该操作不清空目录，也不修改 `profile.json`、对象、可执行文件或依赖身份记录。仓库根及源码目录不能作为忽略全部内容的构建输出。只有 `.gitignore` 的目录可用于首次正式构建；已有其他产物时仍须通过旧目录身份核对，`-SkipBuild` 仍要求已有匹配的 `profile.json`，要求新目录的测试仍拒绝复用。

目录行为与真实 Git 忽略检查使用 `tools/test/test_build_directory.ps1 -Output <新证据目录>`；它也检查补齐标记不会放宽 profile / SkipBuild 门禁。

测试与实验构建默认放在 `build_dev/` 下，例如 `build_dev/build_cuda_cmake/`；正式 local/release 目录保留各自入口。`tools/build/test/move_root_test_builds.ps1` 默认只生成迁移计划，传 `-Apply` 后按绝对路径逐目录移动，保留已跟踪脚本与正式目录。`-PromoteStage2 <明确的旧后缀目录>` 可验证 profile 和 EXE 摘要后将指定本机产物提升至固定 Stage2 目录，原固定目录先归档；不按时间戳自动选程序。迁移清单保存在忽略的 `build_dev/migrations/`。缓存内的原绝对路径保留作证据，重新编译时须通过正常依赖／对象／链接校验；CMake 缓存可能需要重新配置。迁移、忽略及路径边界由 `tools/test/test_build_migration.ps1` 验证。

`profile.json` 保存完整 SHA256 及字段。默认 Stage1 和 Stage2 local 分别使用 `build_local/stage1` 和 `build_local/stage2`。dev/release 及显式 Stage2 `-BuildRoot` 的 profile 目录使用前 16 位 key。字段包含 role、stage、engine、架构、编译和链接策略、工具链和 GMP 内容身份。Stage1 还记录 CMake 身份、tiers、PRAC 和额外选项。源码变化由逐 TU 身份处理。

Stage1 默认 local 仅切换 PRAC 时在原目录刷新 profile，普通 CUDA 对象仍需逐个通过预检。相同源码根、用途和阶段下，其他有效但不兼容的 profile 整目录归档到 `build_dev/stage1_local_profiles/` 或 `build_dev/stage2_local_profiles/`，随后在固定目录配置。旧 Stage1 grouped 目录也按此规则归档。原有后缀目录可保留作历史产物，其 CMake 缓存和对象记录含原路径。`-HostOnly` 要求已有匹配的 profile。

显式 `-BuildDir` / `-Build` 仍是最终叶目录，不会自动改选；与该目录配置不匹配时拒绝，并报告目录和变化字段。标记损坏、跨用途/阶段或来源根不符时，不通过自动改选隐藏问题。显式目录不会改写另一份 profile 或清空目录；GUI、运行命令和后续测试应使用本次输出的实际 exe 路径。需要自定义并存位置时，为 Stage1 指定 `-BuildDir`、为 Stage2 指定 `-Build`；Stage2 也可用 `-BuildRoot` 选择带 profile 层级的根。

本机/开发 Stage1 的 `-BuildDir`、Stage2 的 `-Build` 是最终叶目录，不额外拼层；Stage2 内部 `-BuildRoot` 才表示根。公开 release 统一只接收 `-BuildRoot` 根目录，叶目录由完整 profile 派生。不能把 local/dev/release 目录互作输出，也不能让包目录与 build 目录相同或互相嵌套。

显式指定旧目录时，仅对已有正式清单且工具链、GMP、架构及策略相符的目录原位核对并建立 marker。未知非空目录拒绝。`-SkipBuild` 要求已有正确 marker，仍需通过构建和打包身份检查。路径消费者使用入口打印的叶目录或显式配置。

CPU-only 身份检查入口为 `test_cuda_build_profile.ps1`、`test_cuda_build_profile_paths.py`；双 profile/生成边界/计时合同使用 `test_release_build_contracts.py`。`test_cuda_p5_release.py`、`test_cuda_p5_images.py`保留为原六架构阶段的显式冻结验收工具，不用于认定当前双 CUDA 完整包。路径检查不等于运行资格。

## CUDA 源清单与依赖身份

翻译单元唯一清单为 `tools/build/internal/cuda_sources.cmake`：分别维护 Stage1 共用源、CUDA 源、可选 PRAC、Stage2 驱动源、生产主机引擎、算术、NTT 和开发 wrapper。Stage2 的 `STAGE2_ENGINE` 包含18个主机 CPP，其中常量快照和模块调度只在隔离宏下提供实现；默认使用算术/NTT两个聚合CU，显式隔离时由设备生成器替换为176个细分单元。实际编译成员以构建目录内 `cuda_sources.json`、模块清单和编译记录为准。生产源码闭包拒绝包含 `tools/bench/`、`tools/test/`、`tools/experiments/` 和 `.refactor/`，包括编译器补齐的依赖；开发 wrapper 使用单独源组。实验树、BSGS、独立 NTT、cuFFT 和 giant 变体另有显式实验源组，不加入生产目标。模块职责以 [Stage2 模块边界](../architecture/STAGE2.md#cuda-模块边界) 为准。

CMake 同时导出 `cuda_target_graph.json`，收集目标及其链接的项目对象库/静态库；条件目标按保守全集收集，导入库由工具链与依赖清单另行记录。对象枚举和 CUDA 完全重编按该目标闭包执行。`cuda_build_state.ps1` 扫描本地递归包含，包括 `.inc/.inl/.def`，并用 NVCC 依赖文件补齐宏包含及 SDK 头。每个对象的 `.ecm-state.json` 记录命令、依赖内容指纹与对象摘要；摘要编码在 Windows PowerShell 5.1 和 PowerShell 7 间一致。

源身份验证入口为 `tools/build/test/build_cuda_p0.ps1`，用 `-Stage stage1/stage2/development` 选择构建；CPU 故障注入为 `tools/test/test_cuda_build_identity.ps1`，短曲线双版本对照为 `tools/test/test_cuda_p0_runtime.py`。`tools/build/test/build_cuda_p1.ps1 -Stage tiers` 编译清单的16种筛选/几何配置，`-Stage stage1/stage2` 构建迁移后的程序。结构与冻结算术正文校验使用 `test_cuda_p1_structure.py`；实际注册、跨组曲线与可选运行时分别使用 `test_cuda_p1_registry.py`、`test_cuda_p1_curves.py`、`test_cuda_p1_prac.py`。这些入口不替代完整位宽、多架构或性能验收，证据写入 `data/experiments/`。

GUI 只有一个 BAT 入口：`tools/build/build_gui.bat`，不分 dev/local/release，默认输出 `build_local/gui/ecm_gui.exe`。参数原样传给现有 `tools/build/internal/build_gui.ps1`；例如 `tools\build\build_gui.bat -Selftest` 构建并自检。无参数调用结束暂停，有参数调用返回实际退出码。

`tools/build/dev/` 为本机开发与性能实验入口，由 `tools/build/.gitignore` 排除；文件保留在本机，新克隆不附带这些实验脚本。`test/` 保留受版本控制的数学、构建身份、发布资格和主机合同测试，以及共享诊断、GUI v2 和 OpenCL 等正式构建依赖，不忽略。GUI 的正式 PowerShell 包装在 `internal/`，与配置检查、并行编译、拆分和打包助手一起跟踪；正式入口不得依赖忽略的 `dev/`。详细参数入口见 [构建工具](../../tools/build/README.md)；配置生成合同见 [配置维护](../architecture/CONFIGURATION.md)。

P2 结构验证使用 `test_cuda_p2_structure.py` 对照冻结 Git 基线的设备算术正文并检查模块依赖方向。`build_cuda_p2_arithmetic_probe.ps1 -WorkerBuild <生产目录>` 将独立 GMP 检查器链接到经过身份验证的生产算术对象；`build_ntt_graph_probe.ps1 -WorkerBuild <生产目录>` 同样复用真实 NTT 对象。其他使用生产 NTT 的探针通过 `internal/cuda_ntt_probe.ps1` 消费同一源清单，所有单元保持探针指定的 legacy/per-thread 默认流设置；不再通过实现头或截取生产源码构建。

当前主机清理门禁为 `test_cuda_p4_cleanup.py`，对照 P3 基线核对32个生产模块，只允许有调用点、恒值和作用域证明的有限删除。`test_cuda_p4_isolation.py` 核对实验迁移正文、入口默认值及包含边界，`test_cuda_p4_probe_contracts.py` 核对有限探针接口及独立 oracle。P3 的完整搬迁等价脚本是该阶段的冻结门禁；当前删除后的代码使用 P4 门禁。

`test_cuda_p3_runtime.py` 继续消费冻结旧程序、独立验证的存档和新程序，比较完整叶指纹、稳定结果字段、计划查询、分配/预算回退及各日志级别的损坏拒绝。资源测试通过 `stage2_native_source.py` 读取实际模块的声明和方法，不使用另一份手写资源实现。依赖关系收缩后，构建可能因旧编译依赖记录拒绝收缩后的依赖；保留该记录，使用新构建目录完整编译，再验证复用。

实验完整模块由 `internal/cuda_experiment_probe.ps1` 构建，记录递归源码闭包、命令、对象和程序摘要；入口不再截取 `.cu` 正文。GMP/测试夹具仍位于 `tools/test/`。pack 探针以原 per-thread ABI 独立编译同一生产模块；常规生产对象为 legacy，复用时会拒绝该差异。giant 可通过 `-WorkerBuild` 链接验证过的生产算术对象，其旋转及未注册容量单独编译。host-wait 探针通过显式适配编译真实 Edwards 运行时和设备模块。`build_stage2_d_model_probe.ps1` 默认保留旧实验表，`-Profiles frozen-production` 显式测试冻结的生产候选表。`build_cufft_probe.ps1` 从实验源组构建完整 cuFFT 候选并记录源码、命令、库和对象身份。冻结源码审计由 `internal/cuda_frozen_ntt_probe.ps1` 保留旧快照身份及其完整实现，不能用历史实验脚本的路径推断当前生产闭包。

单任务合同验证入口为 `tools/build/test/build_stage1_task_contract.ps1 -WorkerBuild <Stage1生产目录>`，然后由 `tools/test/test_stage1_task_contract.py --help` 查看运行参数。它以生产清单中的实际任务、checkpoint、日志和运行配置模块构建，读取正式 MSVC/GMP 身份，使用普通 CXX，不调用 nvcc、不添加 CUDA SDK include；编译器依赖记录同时确认未使用 CUDA SDK 头。测试仅替换计算回调，覆盖 22 种拥有权、停止、错误、发布与锁释放场景，不代替 GPU 运算资格或性能验收，也不表示整个生产程序无需 CUDA。

`tools/test/test_cuda_target_graph.ps1 -WorkerBuild <Stage1生产目录> -Output <证据目录>` 使用真实 CMake 目标收集器做五项 configure 检查，覆盖源目录与目标同名、显式对象库、直接/条件静态链接及 imported 排除。只有链接属性中的目标引用参与依赖图；普通源码路径的目录名不视为目标。

当前包含边界检查为 `tools/test/test_main_flow_boundaries.py --output <新证据目录>`，配合实际编译和运行验证。测试专用 `main_flow_layout.json` 保留历史路径与当前位置的明确映射，生产不读取它；`test_main_flow_layout.py` 是原目录搬迁阶段的冻结对照，不能把后续实现一律按该旧正文验收。本轮目录精简的当前正文、直接相对 include、TU 顺序和 CMake 属性对照及证据见[目录精简草稿](../development/DIRECTORY_LAYOUT_SIMPLIFICATION_DRAFT.md)。旧编译器依赖记录若因搬迁拒绝复用，应保留记录并使用新 local 目录重建，不修改 sidecar 伪装复用。

## OpenCL local

使用 tools/build/build_opencl_local.ps1 构建 ecm.exe，默认叶目录为 build_local/opencl/&lt;profile-key&gt;。可用 -BuildDir 指定最终叶目录，-OpenClRoot 指定含 include/CL/cl.h 与 OpenCL.lib 的 SDK 根；-Gmp、-OpenSslRoot、-VcVars 可覆盖主机依赖。入口不启用 CUDA 编译器，沿用普通 CXX 的 /MD 优化配置。

输出包含程序、GMP/OpenSSL 运行库、profile.json、build_manifest.json 和 opencl_resources。原有环境或命令选择、PARAM3 支持范围和生产自检保持；资源查找和部署限制见 [OpenCL](../architecture/OPENCL.md#资源与-local-构建)。该入口默认仍为local；完整发布入口用独立release身份调用它并打包，无单独OpenCL dev/release BAT族。

### 编译期间输入稳定性

构建前后核对已知依赖内容。成功编译发现新的系统/宏 include 时纳入新指纹；旧 include 退出新 compiler 清单时，按 live 源根重新读取旧文件哈希，而不是将缺少清单键当作内容变化。旧文件在编译期间被修改或删除、或无法验证仍失败。持久对象记录 schema、命令/工具链/对象哈希和 HostOnly 检查不变。

`tools/test/test_cuda_build_identity.ps1` 覆盖身份变异与跨 PowerShell 指纹；`tools/test/test_cuda_parallel_verify.ps1 -Output <新目录>` 在1/4/8路下核对结果顺序、相同指纹、保留时间戳的内容修改、命令/setup、对象篡改、新增/删除依赖以及阶段失败阻断。`tools/build/test/test_msvc_header_retirement.ps1` 使用正式主机编译器产生真实旧/新依赖并核对退役行为。这些测试输出到显式隔离目录，不改生产对象缓存。


## 共享 PARI 诊断依赖

Stage1、Stage2 与 GUI v2 默认采用 PARI DLL → 外部 GP 的诊断顺序；GMP 分析仅显式选择。实际 ECM 运算后端不变。完整本机构建需要准备 `third_party/pari-2.17.3/`；准备命令为 `python tools/build/test/prepare_gui_v2_pari.py --installed <PARI-2.17.3目录> --archive <原始源码tar.gz>`，版本和文件摘要由 provenance 校验。

共享助手的 CMake 入口为 `src/diagnostics/`，生成 `ecm_diagnostics_host.exe`。主工程 Stage1/OpenCL/CMake Stage2 的目标自动依赖它；独立 Stage2 队列构建调用同一目标，使用与 worker 一致的 GMP 安装前缀。测试入口为 `tools/build/test/build_diagnostics.ps1 -Build <独立目录>`；可显式构建 `ecm_diagnostics_probe` 进行协议与故障验收。GUI v2 将合数输入协调和同一 PARI 请求实现编入 `ecm_gui_v2.exe`，使用自身的子进程入口执行分析。GUI 构建和完整发布仍提供计算程序使用的共享诊断助手。

本地输出附带助手、GMP、PARI DLL、`pari-data/seadata`、许可证和 `diagnostics-source.zip`，并生成逐文件及源码摘要的 `diagnostics_build_manifest.json`。Stage1/Stage2 发布打包核对该冻结身份，再将完整依赖纳入 ZIP，支持受限的相对目录路径；不打包用户配置、队列或日志。PARI 原始源码、配置头文件及 SEA 数据声明随包保留；没有 gp.exe。只复制计算 EXE 不构成完整的 DLL 诊断部署。

`-WithoutLocalPari`（共享助手/GUI 测试构建）或 `ECM_DIAGNOSTICS_LOCAL_PARI=OFF` 用于明确的无 DLL 测试，要求新目录；它不启用自动 GMP。Windows 发布候选要求完整 PARI 依赖。运行时 DLL 缺失时 Auto 可尝试用户配置的 GP。当前 Win64 ABI、预算与证明语义见[共享诊断层](../architecture/GROUP_ORDER.md#共享后端选择与进程隔离)。

从 `diagnostics-source.zip` 独立重建时按包内 `SOURCE-BUILD.txt` 设置 `ECM_DIAGNOSTICS_LOCAL_PARI=OFF` 和 `ECM_DIAGNOSTICS_PACKAGE_RUNTIME=OFF`。该模式使用包内 GMP 构建并复制其运行库，无需再次生成分发包。GUI v2 和诊断源码包都按现行 `src/io/` 依赖冻结输入。
