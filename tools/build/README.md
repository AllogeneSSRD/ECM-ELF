# 构建工具

用户流程、默认策略、工具链和分发内容以 [构建与发布](../../docs/usage/BUILD.md) 为准。

Ubuntu WSL 2 入口为 `build_stage1_wsl_local.sh` 和 `build_stage2_wsl_local.sh`。使用 Bash 启动，依赖和运行示例见 [WSL 2 本机构建](../../docs/usage/BUILD.md#wsl-2-本机构建)。

`build_release_linux.sh` 在 Linux x86-64 上构建并核验发布组件，生成带 SHA-256 的 `.tar.gz`。支持 `--arch`、`--ptx-arch`、`--jobs`、`--build-root`、`--out`、`--skip-build` 和 `--skip-package`。 [Linux x86-64 发布](../../docs/usage/BUILD.md#linux-x86-64-发布)

所有构建用途的输出目录在写入产物前创建内部 `.gitignore`（一行 `*`），复用时自动补齐。PowerShell 入口使用 `internal/build_directory.ps1` 初始化目录。profile、SkipBuild 和测试的新目录限制仍独立校验，详见[用途与 profile 目录](../../docs/usage/BUILD.md#用途与-profile-目录)。

## 一键入口

| 程序 | 开发 | 本机生产 | 发布生产 |
| --- | --- | --- | --- |
| Stage1 | `build_stage1_dev.ps1/.bat` | `build_stage1_local.ps1/.bat` | `build_stage1_release.ps1/.bat` |
| Stage2 | `build_stage2_dev.ps1/.bat` | `build_stage2_local.ps1/.bat` | `build_stage2_release.ps1/.bat` |

完整发布分别使用 `build_release_cu11.8.bat`、`build_release_cu13.3.bat`，固定传入所选 CUDA profile 和 `-Jobs 16`；`build_release.ps1/.bat` 保留默认双包总入口。表中的 release 入口只构建/验证相应阶段。Stage1 本机/开发默认 `Jobs=8`，按曲线/param/容器独立编译；Stage2 local 默认 `SplitCompile=8`。发布两阶段默认 `Jobs=16`，Stage2默认聚合：cu13.3使用 `SplitCompile=8`，cu11.8及隔离备选使用1。PS1 为默认参数来源；单 CUDA BAT 已传入 profile/Jobs，调整这两项时直接调用 PS1。无参数 BAT 结束暂停，有参数返回退出码。入口不自动运行测试。

## 参数定位

- Stage1 本机／开发构建支持 `-Arch`、`-BuildDir`、`-Jobs`、`-Tiers`、`-KernelLayout isolated`、`-EnablePrac`、`-HostOnly`、`-FullRebuild` 和 `-Extra`。本机、开发与发布都包含 resident／PRAC。本机／开发可用 `-EnablePrac:$false` 省去这些内核。构建验证和复用同一配置下的 CUDA 对象。变更构建配置时可省略 `-BuildDir`，由脚本自动选择对应目录。显式指定的目录须匹配构建配置。
- Stage2 本机/开发：`-Arch`、`-Build`、`-SplitCompile`、`-KernelLayout grouped/isolated`、`-GlBackend`、`-AddSubMask`、`-OuterUnrollU`、`-HostOnly`、`-Rebuild`。默认grouped，隔离备选仅支持生产引擎。默认逐单元复用；HostOnly 在编译前验证 CUDA 对象/参数和源身份，与 Rebuild 互斥。
- 发布：`-Profile all/cu11.8/cu13.3`、`-BuildRoot`、`-OutDir`、`-Jobs`、`-VerifyJobs`（默认4）、`-Stage2KernelLayout grouped/isolated`；固定 PTX50/SASS60 与 PTX75/SASS80。完整入口还支持 `-Component all/stage1/stage2`；Stage2阶段包装使用 `-KernelLayout` 选择布局。
- 发布工具链：`-Cuda118Root`、`-Cuda133Root`、`-VcVars`、`-Gmp`；发布要求同一 vcpkg 通用 GMP，缺失或身份变化即失败。local/dev 保留 `-CudaRoot` 和各自依赖参数。
- 复用/打包：`-SkipBuild` 仍核对冻结身份；`-SkipPackage` 构建组件后停止。cuobjdump按文件内容、工具和验证器身份缓存，`-ReinspectCuda` 强制复查。输出为 `release/ecm-elf-<版本>-cu11.8/`、`ecm-elf-<版本>-cu13.3/`，ZIP 内保留同名完整目录。所选包已有目录、ZIP 或 SHA256 时不覆盖，重打包指定新的 `-OutDir`；另一个 CUDA 包可发布到同一输出根。

local BAT/PowerShell 输出为 `build_stage1_local/ecm_cuda.exe`、固定的 `build_stage2_local/ecm_stage2.exe`，GUI 为 `build_gui_local/ecm_gui.exe`。dev/release 仍按用途/profile 隔离在 `build_cuda_dev/release`；测试／实验默认输出到 `build_dev/`。显式本机/开发目录是最终叶目录。Stage1 和 Stage2 默认 local 使用固定目录。Stage1 仅切换 PRAC 时原地更新配置，普通 CUDA 对象继续按原规则核对复用。其他有效但不兼容的旧 profile 归档到 `build_dev/stage1_local_profiles/` 或 `build_dev/stage2_local_profiles/`。显式 `-BuildDir`/`-Build` 仍拒绝不兼容配置，损坏标记及跨用途/阶段目录不能通过归档跳过验证。旧缓存仅经正式清单核对后原位接纳。Stage1 的 `RelinkOnly` 绕过入口已关闭，主机修改使用正常增量或严格 `HostOnly`。目录字段和发布参数的根/叶语义见 [用途与 profile 目录](../../docs/usage/BUILD.md#用途与-profile-目录)。

完整参数以各 PS1 的 param 与帮助为准。发布包附英文 `ECM_TOML_REFERENCE.en.md` 和简体中文 `ECM_TOML_REFERENCE.zh-CN.md`。源码、构建、拆分和打包清单保留在构建目录，ZIP 旁保留 SHA256。

完整输出默认实时保存到 `release/release-v<主程序版本>-<profile>.log`，例如 `release-v0.52.3-cu11.8.log`；双包入口为 `release-v0.52.3-all.log`，可通过 `-OutDir` 调整位置。同版本/profile 重跑覆盖上次日志。`VerifyJobs` 控制预检、复查和最终身份核对各自内部并行，阶段间保持顺序；不跨阶段复用文件摘要。日志、并行语义与验证记录以[构建与发布](../../docs/usage/BUILD.md#完整发布与按需加载)为准。

## 子目录

- `dev/`：本机开发与性能实验辅助，包括 NTT 变体、cuFFT、独立 Stage2 树原型和冻结算法基准构建。由本目录的 `.gitignore` 排除，已有脚本保留在本机；新克隆不附带这些入口。正式入口不得依赖这里的文件。
- `test/`：受版本控制的数学正确性、构建身份、发布资格、主机合同测试，以及共享 PARI 诊断、GUI v2、OpenCL 等正式构建依赖；此目录不忽略。
- `internal/`：原 GUI 与 GUI v2 的正式 PowerShell 包装、CUDA 权威源清单与依赖身份、并行 nvcc、配置一致性、工具链选择、Stage1 拆分及两阶段打包。

CUDA 源组在 `internal/cuda_sources.cmake` 维护，构建目录中的 JSON 由它生成；不要在脚本中另抄源文件列表。递归包含、编译命令和对象身份由 `internal/cuda_build_state.ps1` 校验；复用规则和测试入口见 [CUDA 源清单与依赖身份](../../docs/usage/BUILD.md#cuda-源清单与依赖身份)。

`build_gwnum_local.ps1` 单独生成 Windows x64 的 `gwnum.dll`，可用 `-GwNumRoot` 指定上游 31.6 的 `gwnum` 目录。构建完成后手动复制到 worker 目录。见 [CPU Stage1 本地 GWNUM](../../docs/usage/BUILD.md#cpu-stage1-本地-gwnum-316)。

Stage1 的位宽与实例分组由 `src/ecm/cuda/dispatch/tiers.def` 统一维护；主机驱动和设备实例职责见 [CUDA 模块边界](../../docs/architecture/STAGE1.md#cuda-模块边界)。`test/build_cuda_p1.ps1` 提供清单配置、Stage1 和 Stage2 的分步构建入口。

Stage2 算术和 NTT 的职责见 [Stage2 模块边界](../../docs/architecture/STAGE2.md#cuda-模块边界)。`test/build_cuda_p2_arithmetic_probe.ps1` 与本机实验入口 `dev/build_ntt_graph_probe.ps1` 可复用通过身份校验的生产对象；使用生产 NTT 的其他探针统一通过 `internal/cuda_ntt_probe.ps1` 编译显式源清单，并保留各自的默认流模式。

本机完整位宽验收入口为 `tools/test/test_cuda_p5_native.py`。双 CUDA 发布使用 `tools/test/test_release_build_contracts.py`、`tools/test/test_release_runtime.py`；后者显式指定基线、CUPTI观察器、设备及证据目录。`test/build_cuda_jit_trace.ps1` 构建观察器，不随发布分发。原 `test_cuda_p5_release.py` 和 `test_cuda_p5_images.py` 保留六架构阶段的冻结检查，不能替代当前矩阵。所有测试和性能入口须显式运行，实际覆盖以对应证据为准。

`test/build_release_probes.ps1` 将独立 GMP 点/算术参考链接到经过身份核对的发布对象；`test/build_release_ptx_fixture.ps1` 从冻结对象生成 PTX 字节相同的独立测试副本。`tools/test/test_release_switching.py` 验证同进程切换与重复任务，`test_release_bundle.py` 验证完整包、搬移目录和精简 PATH。方法、限制与证据见[发布/JIT验证](../../docs/performance/RELEASE_JIT.md)。

`dev/build_stage2_tree_gpu.ps1` 的原型驱动与根目录 Stage2 生产/开发队列程序不同。实际生产算术和当前限制见 [NTT](../../docs/architecture/NTT.md)、[Stage2使用](../../docs/usage/STAGE2.md)。

Stage2 CUDA 构建生成统一 `ecm_stage2.exe`，内含 CPU Edwards Stage2。CPU 专用版及本地 GWNUM DLL 仍可用 `build_stage2_cpu_local.ps1` 构建，静态 GW 对照版使用 `test/build_cpu_stage2.ps1 -GwPoly`。依赖及运行参数见 [CPU Stage2](../../docs/usage/EDWARDS_CPU_STAGE2.md)。

OpenCL Stage1 的本机入口为 build_opencl_local.ps1；默认使用隔离的 build_opencl_local/stage1/&lt;key&gt; 叶目录、普通 CXX 及随附生产资源，不启用 CUDA。支持 -BuildDir、-Gmp、-OpenSslRoot、-OpenClRoot、-VcVars。完整发布入口以 `-BuildRole release` 调用它，构建 `<BuildRoot>/opencl-release/ecm.exe`，附带资源、OpenSSL及许可，并与其他组件共用通用vcpkg GMP。两套CUDA包均包含相同OpenCL程序；其内核统一JIT。完整入口也接收 `-OpenSslRoot`、`-OpenClRoot`。资源与加载合同见 [OpenCL](../../docs/architecture/OPENCL.md#资源与-local-构建)。

GUI 统一使用 `build_gui.bat`，不区分 dev/local/release；它把参数和退出码交给现有 `internal/build_gui.ps1`，后者仍是默认参数来源。无参数双击构建完成后暂停；有参数调用直接返回。默认输出 `build_gui_local/`，只构建 `ecm_gui`，可传 `-Selftest` 构建后自检。测试 helper 在 `tools/test/gui/`，必须显式指定 `-Targets`，不会进入默认构建；详见 [GUI 构建与验证](../../docs/usage/GUI.md#构建与独立验证)。

GUI v2 独立入口 `build_gui_v2.bat` 默认生成 `build_gui_v2_local/ecm_gui_v2.exe`，默认使用DX11，`--renderer vulkan`保留诊断路径，不修改原GUI。共用测试构建入口在冻结输入摘要前自动同步业务配置和GUI派生文件；生成失败时停止，CMake过期检查继续保留。`package_gui_v2.ps1 -BuildDir build_gui_v2_local -Output <新目录>`创建GUI-only候选包及校验清单，不附计算worker。要求构建输出的源目录身份清单与exe哈希相符。当前运行条件和待验门禁见 [GUI v2](../../docs/usage/GUI_V2.md)。

共享 PARI 诊断的构建入口为 `test/build_diagnostics.ps1`；正式 Stage1/Stage2 和 GUI v2 自动附带同一助手目标及完整依赖，默认 DLL → GP，GMP 仅显式选择。构建前后的源码/依赖冻结及分发要求见[共享 PARI 诊断依赖](../../docs/usage/BUILD.md#共享-pari-诊断依赖)。

GUI v2 的 `-OpenSslRoot` 接受 vcpkg x64-windows OpenSSL 3 安装前缀。构建和打包保留 Worker HTTPS 所需的两个 DLL 及许可。完整发布入口为 GUI 和 OpenCL 使用同一前缀，并在打包时校验负载一致。
