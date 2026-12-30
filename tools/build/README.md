# 构建工具

用户流程、默认策略、工具链和分发内容以 [构建与发布](../../docs/usage/BUILD.md) 为准。

双击 `build_linux_local.bat` 可在 WSL 构建 Linux local，也可在 WSL 或 Linux 直接运行 `build_linux_local.sh`。同目录部署 CPU/OpenCL Stage1、CUDA NTT 和 Edwards thread Stage1、CPU Stage2，并检查 PRP 与 PRP-CF 入口。依赖、参数和分阶段入口见 [WSL 2 本机构建](../../docs/usage/BUILD.md#wsl-2-本机构建)。

`build_release_linux.sh` 在 Linux x86-64 上构建并核验发布组件，生成带 SHA-256 的 `.tar.gz`。默认 CUDA Stage1 仅编译 NTT 主循环，目标为 `sm_75` 与 `compute_75`。可用 `--backends all` 选全后端，并用 `--arch` 和 `--ptx-arch` 选择镜像架构。 [Linux x86-64 发布](../../docs/usage/BUILD.md#linux-x86-64-发布)

所有构建用途的输出目录在写入产物前创建内部 `.gitignore`（一行 `*`），复用时自动补齐。PowerShell 入口使用 `internal/build_directory.ps1` 初始化目录。profile、SkipBuild 和测试的新目录限制仍独立校验，详见[用途与 profile 目录](../../docs/usage/BUILD.md#用途与-profile-目录)。

## Windows 本机构建

- `build_local.bat` 编译统一 `ecm.exe`、GWNUM、OpenCL、CUDA、GUI v2 和 GUI v3，部署到 `build_local/bin/`。GPU DLL 与 `ecm.exe` 同目录。
- PRP-CF 使用同一个 `ecm.exe`。`ecm prpcf --check worktodo.txt` 只读检查任务，`ecm prpcf --help` 列出直接计算选项。local 部署前使用宿主检查固定的 Type 5 输入。计算和队列回归见 [PRP-CF](../../docs/usage/PRP_CF.md#测试)。
- `build_cpu_local.bat`、`build_opencl_local.bat`、`build_cuda_local.bat`、`build_gui_v2_local.bat`、`build_gui_v3_local.bat` 各自生成 `build_local/<组件>/bin/`。每个包都含 CPU 两阶段宿主和 GWNUM，并按入口加入对应模块或 GUI。
- 使用 `tools/build/build_gui_v3.ps1 -WebViewSdk <WebView2 SDK 解包目录> -OpenSslRoot <OpenSSL 3 目录> -Preview -Output <新目录>` 构建 Windows x64 独立桌面端、离线预览和 ZIP。直接启动 `ecm_gui_v3.exe`，可选 `--config <工作流路径>`。桌面端与可选网页服务使用相同的内嵌资源，包中不含计算程序。详见 [GUI v3 说明](../../docs/usage/GUI_V3.md)。
- Windows Local 的 `All` 和 `Cuda` 只编译 10240 位及以下的 CUDA Stage1 CGBN 档位。Release 保留完整档位。
- BAT 共用 `build_local.ps1`。对象按工具链和编译参数保存在 `build_local/<组件>/objects/<profile>/`，完整构建和子入口复用同一缓存。`-Jobs` 默认 8，`-VerifyJobs` 默认 8，`-OutputInterval` 默认每 10 个检查文件。部署前后核对载荷，保留已有配置和队列。 [本地构建用法](../../docs/usage/BUILD.md#构建入口)
- Local Build 在实际编译后检查源码变化。检测到变化时按依赖使相关对象失效，自动增量重试一次。再次变化则停止部署，首次日志保存在 `build_local/logs/*.log.first`。

## Windows x64 Fat GMP

Local 和 Release 共用 `third_party/gmp-fat/dist`。默认前缀缺失时自动构建。首次准备、显式重建和发布材料见 [GMP 与打包](../../docs/usage/BUILD.md#gmp-与打包)。单独校验可运行 `python -B tools/build/gmp/build.py --verify`。

## 独立开发与发布

开发入口为 `build_stage1_dev.ps1/.bat` 与 `build_stage2_dev.ps1/.bat`，使用 `build_cuda_dev/`。独立 worker 编译实现位于 `internal/build_legacy_*.ps1`，供开发和专项诊断使用。Windows 发布复用本机构建的统一宿主及 DLL 目标，默认缓存位于 `build_dev/unified-release/`。

`build_release_cu11.8.bat`、`build_release_cu12.6.bat` 固定传入 CUDA profile 和 `-Jobs 16`，`build_release.ps1/.bat` 支持双包。`build_stage1_release.ps1/.bat` 和 `build_stage2_release.ps1/.bat` 均构建并验证两阶段共用的 CUDA DLL。发布 `-VerifyJobs` 默认 8，用于并行核对发行载荷的摘要。`-SkipBuild` 核对已验证组件的输入、清单和文件摘要。 [发布参数与验证](../../docs/usage/BUILD.md#完整发布与按需加载)

## 子目录

- `dev/`：本机开发与性能实验辅助，包括 NTT 变体、cuFFT、独立 Stage2 树原型和冻结算法基准构建。由本目录的 `.gitignore` 排除，已有脚本保留在本机；新克隆不附带这些入口。正式入口不得依赖这里的文件。
- [仓库测试](../../test/README.md) 集中在根目录 `test/`。构建系统的检查在 `test/build/`，独立的测试编译脚本在 `test/build/native/`。
- `internal/` 维护 GUI、共享诊断及其他正式构建依赖，包括源清单、依赖身份、配置一致性、工具链、并行编译和打包。

CUDA 源组在 `internal/sources.cmake` 维护，构建目录中的 JSON 由它生成；不要在脚本中另抄源文件列表。递归包含、编译命令和对象身份由 `internal/cuda_build_state.ps1` 校验；复用规则和测试入口见 [CUDA 源清单与依赖身份](../../docs/usage/BUILD.md#cuda-源清单与依赖身份)。

`build_gwnum_local.ps1` 单独生成 Windows x64 的 `gwnum.dll`，可用 `-GwNumRoot` 指定上游 31.6 的 `gwnum` 目录。构建完成后手动复制到 worker 目录。见 [CPU Stage1 本地 GWNUM](../../docs/usage/BUILD.md#cpu-stage1-本地-gwnum-316)。

Stage1 的位宽与实例分组由 `src/cuda/dispatch/tiers.def` 统一维护；主机驱动和设备实例职责见 [CUDA 模块边界](../../docs/architecture/STAGE1.md#cuda-模块边界)。`test/build/native/build_cuda_p1.ps1` 提供清单配置、Stage1 和 Stage2 的分步构建入口。

Stage2 算术和 NTT 的职责见 [Stage2 模块边界](../../docs/architecture/STAGE2.md#cuda-模块边界)。`test/build/native/build_cuda_p2_arithmetic_probe.ps1` 与本机实验入口 `dev/build_ntt_graph_probe.ps1` 可复用通过身份校验的生产对象；使用生产 NTT 的其他探针统一通过 `internal/cuda_ntt_probe.ps1` 编译显式源清单，并保留各自的默认流模式。

独立 CUDA worker 的完整位宽验收入口为 `test/backend/cuda/test_cuda_p5_native.py`。双 CUDA 发布使用 `test/packaging/test_release_build_contracts.py` 和 `test/packaging/test_release_runtime.py`，后者显式指定基线、CUPTI 观察器、设备与证据目录。`test/build/native/build_cuda_jit_trace.ps1` 构建发布验证用观察器。原 `test_cuda_p5_release.py` 和 `test_cuda_p5_images.py` 保留六架构阶段的冻结检查。测试和性能入口须显式运行，实际覆盖以对应证据为准。

`test/build/native/build_release_probes.ps1` 将独立 GMP 点/算术参考链接到经过身份核对的发布对象；`test/build/native/build_release_ptx_fixture.ps1` 从冻结对象生成 PTX 字节相同的独立测试副本。`test/packaging/test_release_switching.py` 验证同进程切换与重复任务，`test_release_bundle.py` 验证完整包、搬移目录和精简 PATH。方法、限制与证据见[发布/JIT验证](../../docs/performance/RELEASE_JIT.md)。

`dev/build_stage2_tree_gpu.ps1` 的原型驱动与根目录 Stage2 生产/开发队列程序不同。实际生产算术和当前限制见 [NTT](../../docs/architecture/NTT.md)、[Stage2使用](../../docs/usage/STAGE2.md)。

GUI 统一使用 `build_gui.bat`，不区分 dev/local/release；它把参数和退出码交给现有 `internal/build_gui.ps1`，后者仍是默认参数来源。无参数双击构建完成后暂停；有参数调用直接返回。默认输出 `build_local/gui/`，只构建 `ecm_gui`，可传 `-Selftest` 构建后自检。测试 helper 在 `test/gui/legacy/`，必须显式指定 `-Targets`，不会进入默认构建；详见 [GUI 构建与验证](../../docs/usage/GUI.md#构建与独立验证)。

GUI v3 本机入口 `build_gui_v3_local.bat` 生成 `build_local/gui-v3/bin/ecm_gui_v3.exe`，完整 local 构建也部署此程序。两者需提供解压的 WebView2 SDK，优先使用 `-WebViewSdk`、`WEBVIEW2_SDK`，最后查找 `.refactor/WebView2`。运行条件和仅构建界面的方式见 [GUI v3](../../docs/usage/GUI_V3.md)。

GUI v2 本机入口 `build_gui_v2_local.bat` 生成 `build_local/gui-v2/bin/ecm_gui_v2.exe`，默认使用DX11，`--renderer vulkan`保留诊断路径，不修改原GUI。共用测试构建入口在冻结输入摘要前自动同步业务配置和GUI派生文件；生成失败时停止，CMake过期检查继续保留。`package_gui_v2.ps1 -Output <新目录>`创建GUI-only候选包及校验清单，不附计算worker。要求构建输出的源目录身份清单与exe哈希相符。当前运行条件和待验门禁见 [GUI v2](../../docs/usage/GUI_V2.md)。

共享 PARI 诊断的构建入口为 `tools/build/internal/build_diagnostics.ps1`；正式 Stage1/Stage2 和 GUI v2 自动附带同一助手目标及完整依赖，默认 DLL → GP，GMP 仅显式选择。构建前后的源码/依赖冻结及分发要求见[共享 PARI 诊断依赖](../../docs/usage/BUILD.md#共享-pari-诊断依赖)。

GUI v2 的 `-OpenSslRoot` 接受 vcpkg x64-windows OpenSSL 3 安装前缀。构建和打包保留 Worker HTTPS 所需的两个 DLL 及许可。完整发布入口为 GUI 和 OpenCL 使用同一前缀，并在打包时校验负载一致。

## OpenCL PARAM3 验证

启用 `ECM_BUILD_TOOLS` 时 CMake 需要 Python 3。桌面工具在构建目录的 `resource/opencl/bench/mp_addsub/generated` 生成两份手工展开的加减基准。关闭工具时生产程序仍直接使用 `src/opencl/resources`。固定宽度定义由 [widths.def](../../src/opencl/arithmetic/widths.def) 维护。

在仓库根目录执行以下检查。示例中的 `<build>` 指启用了工具的构建目录，`<device>` 是 OpenCL 设备编号，整曲线检查每次使用新的输出目录。

- `python -B tools/gen/generate_opencl.py --check` 在临时目录重建生产展开文件并检查完整性。更新生成物时去掉 `--check`。旧的 `gen_all.py` 只维护独立加减汇编基准。
- `cmake --build <build> --target opencl_param3_check opencl_ecm_addsub ecm` 构建算子验证、基准和程序。
- `python -B test/packaging/test_opencl_param3_resources.py --build <build>` 同时检查生产文件、异常清单和桌面生成物。可加 `--apk <新包> --baseline-apk <基线包>` 逐项比对资源。
- `<build>/opencl_param3_check` 在主机检查选型和源码。追加设备编号时执行 GMP 对照。运行 `<build>/opencl_ecm_addsub -d <device> 256 3 17 2 --fixed` 验证固定加减，成功返回 0，无该位宽返回 77，执行失败返回 1。
- `python -B test/backend/opencl/test_opencl_param3.py --exe <build>/ecm.exe --device <device> --out data/experiments/<新目录> --resume --cache --queue` 验证整曲线、主备恢复、跨进程缓存与队列切换。缓存检查要求驱动可导出二进制。将 `--resume --cache --queue` 换成 `--resume-only --resume-source <旧版程序>` 可单独复测旧版生成的中间检查点。

[PARAM3 调优回归](../../test/backend/opencl/test_opencl_param3_tune.py)需要 Python 3.11 或更高版本。在空闲设备上运行，输出目录应为新目录。覆盖网格检查、保留其他表、复用与强制重测、生产读取、显式覆盖、批量隔离、身份失配和损坏文件拒绝。独立程序和 DLL 宿主可使用同一命令。

```powershell
python -B test/backend/opencl/test_opencl_param3_tune.py --exe <ecm.exe> --device 1 --out data/experiments/<新目录>
```

[PARAM3 配对基准](../bench/bench_opencl_param3.py)可比较两个独立程序及各自的生产内核目录，也可在一个程序内比较多组算子。为避免 DLL 资源根覆盖命令行选择，基准会拒绝旁边存在 `ecm_opencl.dll` 的宿主。下面的例子使用 4060 Laptop，运行前按本机枚举核实编号。OpenCL 设备编号与 NVIDIA 遥测编号可以不同。

```powershell
python -B tools/bench/bench_opencl_param3.py --device 1 --expect "4060 Laptop" --smi 1 `
    --before <旧版程序> <旧版内核目录> --after <新版程序> src/opencl/resources `
    --bits 127 224 378 506 521 1018 1530 2042 --curves 1024 --b1 2000 --samples 3 `
    --out data/experiments/<新目录>
```

每档先分别启动一次，再交替运行配对样本。程序记录可执行文件和内核 SHA-256、命令、缓存命中数、编译或加载时间、设备事件、主循环和进程耗时，检查每条曲线的 sigma 和 X。省略 `--smi` 可以在没有 NVIDIA 工具的设备上运行。比较热缓存时先核实每次实测的命中数，口径见 [低位宽性能](../../docs/performance/STAGE1.md#opencl-param3-低位宽性能)。

比较算子时，两侧可以使用同一独立程序和同一内核目录。将上例的模数和批量改为 `--bits 127 224 378 506 --curves 4096`，再加 `--before-ops auto auto --after-ops fips_ptx fips_ptx`。两个参数依次为模乘和模平方的注册 ID，显式 ID 与实际执行不符时基准会报错，避免把回退路径当成候选。便携版改用 `--after-ops fips fips`，仅换 NVIDIA 对称平方用 `--after-ops auto fips_ptx`。每组输出到新目录。整曲线回归在桌面 NVIDIA 可加 `--fips-ptx --resume` 验证混合选型和从默认路径切换到 FIOS、FIPS 续跑。

长标量对照可将同一独立程序和内核目录传给 `--before` 和 `--after`，再使用以下参数。基准使用逐次模加减和额外规范化检查作对照，`--after-normalize 0` 只去掉额外检查。也可省略 `--after` 及其相关选项。每个 `--candidate 名称 模乘 平方` 使用自动范围策略。多组候选轮换运行顺序，`fastest_loop` 按预热后的主循环中位数选择。检查 `*_operators`、`*_reductions` 和 `*_wide_inputs` 确认实际执行路径。跨版本比较时，旧程序需要能读取 `[stage1] hardware`。

```powershell
--bits 127 224 378 506 --curves 1024 --b1 20000 --samples 3 `
    --before-ops auto auto --before-normalize 1 --after-ops auto auto --after-normalize 0 `
    --candidate cios auto auto `
    --candidate hybrid fios fips_ptx --candidate ptx fips_ptx fips_ptx --candidate fios fios fios
```

只比较附加归一化时，两侧指定相同算子，追加 `--before-normalize 1 --after-normalize 0`。脚本还会核对每个标量位实际启用的附加归一化次数。比较大批量结果写出时，用两个独立构建，指定 `--before-ops fips_ptx fips_ptx --after-ops fips_ptx fips_ptx --bits 224 --curves 32768`，保持附加归一化默认值。
