# 本机 NPU 性能监控

[GUI v3](../../usage/GUI_V3.md) 的性能栏和「设备监控」沿用下述 DXCore 与 XRT 采样口径。桌面和浏览器订阅同一服务的设备数据时共用采样器。GUI v2 网页服务复用窗口已有的 NPU 采样器，GUI v3 由自身宿主采集。构建时分别由 `ECM_GUI_V2_XRT_ROOT`、`ECM_GUI_V3_XRT_ROOT` 指定 XRT SDK。缺少可用的 XRT 支持时，界面保留 DXCore 能读到的利用率和常驻内存。

GUI v2 的 **GPU** 页在检测到支持的 AMD NPU 后显示独立卡片，复用 GPU 图表的样式及 15、30、60、120 秒时间范围。后台在该页显示时约每秒采样一次。引擎使用率与常驻内存由 Windows DXCore 采集，共用一张图和时间轴。左轴使用百分比，右轴、图例和悬停使用实际 MiB，右轴随时间窗内的有效内存样本调整。第二张图显示 AMD XRT 估算功耗。缺失读数显示 `--`，曲线断开。`--no-nvml` 只关闭 NVIDIA 监控。当前适配经验证的 `1022:17f0` 单 NPU、单 Windows 引擎配置。[采样实现](../../../src/gui/shared/npu_monitor.cpp) · [GPU 页实现](../../../src/gui/v2/views/pages.cpp)

后台线程通过公开的 `xrt::device::get_info<xrt::info::device::platform>()` 查询同一个 XRT 设备对象。型号与总列数在 GUI 启动时读取一次，悬停标题可查看，本机为 `NPU Strix`、8 列。功耗图使用同一 API 返回的 `electrical.power_consumption_watts`。[XRT C++ API](https://xilinx.github.io/XRT/master/html/xrt_native.main.html#info-apis) · [本机 DLL 查询证据](../../../data/experiments/xdna2_xrt_api_20261203/README.md)

常驻内存读取 `AdapterMemoryUsageBytes` 的专用段与共享段 `resident` 字节数并求和，两个分段的查询都成功才发布读数。它的口径是 Windows 管理的适配器常驻内存。AMD 的 `aie-partitions` 报告另有 XRT 总内存字段，数值可不同。[DXCore 内存接口](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ns-dxcore_interface-dxcorememoryusage) · [探针源码](../../../data/experiments/xdna2_gui_memory_20261203/probe_memory.cpp) · [DXCore 原始字节数](../../../data/experiments/xdna2_gui_memory_20261203/dxcore-memory.csv) · [XRT 对照](../../../data/experiments/xdna2_gui_memory_20261203/xrt-power.csv)

本机 XRT 未报告温度。DXCore `AdapterTemperatureCelsius` 返回 `0x887A0004`，D3DKMT 温度字段实测仅返回零，卡片省略温度。[探针源码](../../../data/experiments/xdna2_gui_telemetry_20261203/device-info/npu_temperature.cpp) · [探针输出](../../../data/experiments/xdna2_gui_telemetry_20261203/device-info/npu-temperature.log) · [DXCore 温度接口](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ne-dxcore_interface-dxcoreadapterstate)

DXCore 采样依赖 Windows SDK 10.0.26100.0 的接口声明和系统提供的 `D3DKMTEnumAdapters3`。构建时以 `XRT_ROOT` 或 CMake 参数 `ECM_GUI_V2_XRT_ROOT` 指定 Windows XRT SDK 的 `xrt` 目录后，可启用 XRT 字段。GUI 在后台从系统目录延迟加载 AMD 驱动安装的 `xrt_coreutil.dll`。SDK 未配置，或运行时 DLL、导出函数及设备不可用时，图表继续显示 DXCore 使用率和常驻内存，XRT 字段显示 `--`。原始数据、截图及一次性探针保存在本机 Git 忽略的 `data/experiments/`。

## 实测结果

2026-12-03，本机 ASUS TUF Gaming A14 FA401WV、Ryzen AI 9 HX 370（Strix）、Windows 11 25H2 build `26200.9974`，接通交流电，Windows 电源方案为平衡。XRT `2.21.0`、NPU 驱动 `32.0.20102.4480`、固件 `1.1.2.64`。负载为三次 `xrt-smi validate --run gemm` 内置 INT8 GEMM，均通过并报告 `51.3 TOPS`。此数字对应内置校验负载。[采样环境](../../../data/experiments/xdna2_telemetry_20261203/power-environment.log) · [GEMM 1](../../../data/experiments/xdna2_telemetry_20261203/gemm-1.log) · [GEMM 2](../../../data/experiments/xdna2_telemetry_20261203/gemm-2.log) · [GEMM 3](../../../data/experiments/xdna2_telemetry_20261203/gemm-3.log) · [进程时间区间](../../../data/experiments/xdna2_telemetry_20261203/gemm-windows.csv)

| 指标 | 采集口径与结果 |
| --- | --- |
| Windows 引擎使用率 | `D3DKMTEnumAdapters3` 包含 compute-only 设备，以 LUID 打开 DXCore 适配器，核对 PCI ID `1022:17f0` 后读取 `AdapterEngineRunningTimeMicroseconds`。相邻累计微秒差除以实际经过微秒，再乘 100。约 250 ms 间隔取得 108 条读数。按 GEMM 进程区间划分，空闲 12 个有效区间均为 0%，负载 37 个有效区间峰值为 99.66%。负载进程区间包含启动和收尾，峰值代表短时 Windows 引擎忙碌率。各 tile 的计算与等待由 AIE Trace 观察。[原始 CSV](../../../data/experiments/xdna2_telemetry_20261203/dxcore.csv) · [设备身份](../../../data/experiments/xdna2_telemetry_20261203/dxcore-device.log) · [DXCore 状态接口](https://learn.microsoft.com/en-us/windows/win32/api/dxcore_interface/ne-dxcore_interface-dxcoreadapterstate) |
| Windows 常驻内存 | 同一 NPU 以约 200 ms 间隔取得 125 个样本，专用和共享查询全部成功。按 GEMM 进程区间划分，首轮前的 17 个点均为 523.7 MiB，落在负载进程区间的 106 个点最高为 846.3 MiB。[原始 CSV](../../../data/experiments/xdna2_gui_memory_20261203/dxcore-memory.csv) · [GEMM 进程区间](../../../data/experiments/xdna2_gui_memory_20261203/gemm-windows.csv) |
| NPU 估算功耗 | `xrt-smi examine --report platform` 的 `Estimated Power`，单位 W。共 39 点，按 CLI 查询起止时间归档。空闲 6 点中 5 点有效，为 0.001–0.003 W。负载的 Performance 模式 21 点，平均 1.097 W，峰值 2.343 W。另有 4 个负载点处于 Default 模式，恢复 8 点为 0.003–0.048 W。该估值用于观察 NPU 负载变化，整机能量需另测。[功耗 CSV](../../../data/experiments/xdna2_telemetry_20261203/xrt-power.csv) · [采样摘要](../../../data/experiments/xdna2_telemetry_20261203/power-summary.log) · [AMD 管理接口](https://ryzenai.docs.amd.com/en/1.4/xrt_smi.html) |
| 分区与提交 | XRT `aie-partitions` 列出列分区、PID、硬件上下文、提交和完成计数。列分配表示可用资源范围，实际活动由引擎时间或硬件事件衡量。[XRT 命令参考](https://xilinx.github.io/XRT/master/html/xrt-smi-npu.html) |
| 频率字段 | DXCore 和 D3DKMT 在 108 点均报告 `1.000 GHz`，空闲和负载相同。HWiNFO 现有实例未提供可访问的传感器读数。待验证驱动字段能否反映动态时钟后，再考虑接入频率图。[原始 CSV](../../../data/experiments/xdna2_telemetry_20261203/dxcore.csv) |

本机 PDH `GPU Engine` 有相同 LUID 的实例，但采样时 `CookedValue` 全为 0。D3DKMT 适配器功耗也未提供有效瓦数。GUI 分别使用上表的 DXCore 累计时间与 XRT 估算功耗。[PDH 对照](../../../data/experiments/xdna2_telemetry_20261203/pdh-npu.csv)

### GUI 实机验收

同一台机器使用启用了 Windows XRT SDK 2.21.75 的 DX11 Release 构建，每种模式运行三次内置 INT8 GEMM。引擎使用率覆盖相邻 GUI 查询间隔，常驻内存与功耗是该轮查询的读数。各项峰值独立统计。两种模式的常驻内存均从 523.7 MiB 升至 587.8 MiB，负载结束后回到 523.7 MiB。

- 关闭 NVML 时取得 13 个历史点，使用率峰值 **94.325%**，估算功耗峰值 **1.808 W**，恢复后使用率回到 0%。[合并图悬停截图](../../../data/experiments/xdna2_gui_memory_20261203/dx11-no-nvml/chart-tooltip.png) · [GUI 审计日志](../../../data/experiments/xdna2_gui_memory_20261203/dx11-no-nvml/gui.log)
- 启用 NVML 时，两张 NVIDIA GPU 卡片和 NPU 卡片同时显示。NPU 取得 11 个历史点，使用率峰值 **98.234%**，估算功耗峰值 **1.465 W**，恢复后使用率回到 0%。[界面截图](../../../data/experiments/xdna2_gui_memory_20261203/dx11-with-nvml/charts.png) · [GUI 审计日志](../../../data/experiments/xdna2_gui_memory_20261203/dx11-with-nvml/gui.log)

两轮中，GUI 进程均加载了系统的 `xrt_coreutil.dll`，从启动到退出的 Windows Job Object 累计进程数均为 1。GEMM 从测试进程启动。审计字段 `resident_bytes` 记录原始字节数，`-1` 表示该值缺失。`samples` 为当时保留的历史点数，可用来去除同一采样点的重复帧记录。[NVML 关闭时的进程统计](../../../data/experiments/xdna2_gui_memory_20261203/dx11-no-nvml/process-check.txt) · [NVML 开启时的进程统计](../../../data/experiments/xdna2_gui_memory_20261203/dx11-with-nvml/process-check.txt) · [界面验收脚本](../../../data/experiments/xdna2_gui_memory_20261203/smoke_memory.py) · [GUI 二进制 SHA-256](../../../data/experiments/xdna2_gui_memory_20261203/gui-binary.log)

## 复现命令

可在不同终端查询和施加负载。`validate` 在测试期间切换到 Performance，完成后恢复原模式。

```powershell
$smi = "$env:WINDIR\System32\AMD\xrt-smi.exe"
& $smi --version
& $smi examine --batch --report platform aie-partitions
& $smi validate --batch --run gemm
```

在 x64 Developer PowerShell 从仓库根目录构建并运行界面验收。示例依赖本机安装的 Windows XRT SDK 和 Python Pillow。输出路径须为新目录，默认关闭 NVML，加 `--nvml` 验证 NVIDIA GPU 图表与 NPU 图表共存。

```powershell
$sdk = 'D:/AppData/RyzenAI-Dev/XRT-2.21.75/xrt_sdk/xrt'
$build = 'build_gui_v2_local'
New-Item -ItemType Directory -Path $build -Force | Out-Null
if (-not (Test-Path "$build/.gitignore")) { Set-Content "$build/.gitignore" '*' }
cmake -S src/gui/v2 -B $build -G 'NMake Makefiles' -DCMAKE_BUILD_TYPE=Release "-DECM_GUI_V2_XRT_ROOT=$sdk"
cmake --build $build --target ecm_gui_v2
$guiEvidence = 'data/experiments/xdna2_gui_memory_20261203'
$output = Join-Path $guiEvidence ('verify-' + (Get-Date -Format yyyyMMdd_HHmmss))
python "$guiEvidence/smoke_memory.py" "$build/ecm_gui_v2.exe" $output
python "$guiEvidence/smoke_memory.py" "$build/ecm_gui_v2.exe" "${output}-nvml" --nvml
```

原始证据及探针保存在本机 Git 忽略目录 `data/experiments/xdna2_telemetry_20261203/`。在仓库根目录的 x64 Developer PowerShell 运行以下命令，复测结果写入新目录。探针使用 Windows SDK `10.0.26100.0`。启动 DXCore 采集后，在另一终端用该次输出目录执行 `sample_xrt.ps1`。脚本记录空闲、三轮 GEMM 和恢复功耗，以及每轮进程区间，用于和 DXCore 时间对齐。[探针源码](../../../data/experiments/xdna2_telemetry_20261203/npu_dxcore.cpp) · [功耗采样脚本](../../../data/experiments/xdna2_telemetry_20261203/sample_xrt.ps1)

```powershell
$evidence = Resolve-Path data/experiments/xdna2_telemetry_20261203
$run = Join-Path (Get-Location) ('data/experiments/xdna2_telemetry_' + (Get-Date -Format yyyyMMdd_HHmmss))
New-Item -ItemType Directory -Path $run | Out-Null
Set-Content -LiteralPath (Join-Path $run '.gitignore') -Value '*'
Copy-Item (Join-Path $evidence 'npu_dxcore.cpp'), (Join-Path $evidence 'sample_xrt.ps1') -Destination $run
Write-Output $run
Push-Location $run
cl.exe /nologo /EHsc /O2 /std:c++17 npu_dxcore.cpp /link dxcore.lib gdi32.lib
.\npu_dxcore.exe 108 250 | Set-Content -Encoding utf8 dxcore.csv
Pop-Location
```

第一终端启动探针后，在另一终端使用上面打印的目录运行功耗和负载采集。

```powershell
$run = '<第一终端打印的目录>'
& (Join-Path $run 'sample_xrt.ps1')
```

### Windows WPR / WPA

在管理员终端用 `NeuralProcessing` profile 采集进程、上下文和引擎调度，在 WPA 打开 ETL。已保存的 ETL 统计为 0 个丢失缓冲区、0 个丢失事件。[原始 ETL，约 687 MiB](../../../data/experiments/xdna2_telemetry_20261203/npu-activity.etl) · [保存日志](../../../data/experiments/xdna2_telemetry_20261203/wpr.log) · [Microsoft 跟踪指南](https://learn.microsoft.com/en-us/windows-hardware/test/wpt/whats-new-in-the-windows-performance-toolkit-v11)

```powershell
wpr.exe -profiledetails NeuralProcessing
wpr.exe -start NeuralProcessing -filemode
& "$env:WINDIR\System32\AMD\xrt-smi.exe" validate --batch --run gemm
wpr.exe -stop (Join-Path $run 'npu-activity.etl') -compress
```

### IRON AIE Trace / Perfetto

`Program.enable_trace` 可以选择 compute、memory、shim tile 的事件。本机 `vector_scalar_mul.py` 单列 INT32 样例返回 `PASS!`，解码后可见 `INSTR_EVENT_0/1`、端口活动、`LOCK_STALL` 和 `MEMORY_STALL`。Perfetto 可打开输出的 `trace.json`。[样例日志](../../../data/experiments/xdna2_telemetry_20261203/aie-trace/sample.log) · [原始事件](../../../data/experiments/xdna2_telemetry_20261203/aie-trace/trace.txt) · [波形 JSON](../../../data/experiments/xdna2_telemetry_20261203/aie-trace/trace.json) · [IRON 1.4.5 Trace 指南](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4b/)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
$iron = 'D:\AppData\RyzenAI-Dev\mlir-aie'
$traceRun = Join-Path $run 'aie-trace'
New-Item -ItemType Directory -Path $traceRun | Out-Null
Set-Content -LiteralPath (Join-Path $traceRun '.gitignore') -Value '*'
$env:NPU_CACHE_HOME = Join-Path $traceRun 'cache'
Push-Location $traceRun
python (Join-Path $iron 'programming_guide/section-4/section-4b/vector_scalar_mul.py') -d npu2 --trace_size 8192
$mlir = Get-ChildItem $env:NPU_CACHE_HOME -Recurse -Filter 'input_with_addresses.mlir' -File | Select-Object -First 1
python (Join-Path $iron 'python/utils/trace/parse.py') --input trace.txt --mlir $mlir.FullName --output trace.json
Pop-Location
```
