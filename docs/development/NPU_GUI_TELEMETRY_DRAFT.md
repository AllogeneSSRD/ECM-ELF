# GUI v2 NPU 监控开发草稿

GPU 页复用现有折线图和历史时间范围。NPU 引擎负载用 Windows 累计运行时间差，功耗用系统 AMD XRT 的估算功耗。两个指标允许独立缺失。型号与总列数在 GUI 启动时异步缓存，进入 GPU 页后由后台采样线程更新图表和 XRT 内存用量。

正式说明及原始证据入口见 [NPU 性能监控](../architecture/NPU/TELEMETRY.md)。

Release 构建验证了 DX11 GUI 与应用回归测试。实机验收在 NVML 启用和关闭时分别执行三次 XRT GEMM，确认 NPU 使用率从 0% 升高后回落，估算功耗能独立读出。NVML 启用时两张 NVIDIA GPU 卡片仍各有三张图。保留 GUI 审计日志与截图供复查。[应用回归日志](../../data/experiments/xdna2_gui_telemetry_20261203/gui-app-test.log) · [实机验收脚本](../../data/experiments/xdna2_gui_telemetry_20261203/smoke_gui.py)

设备信息验收确认标题悬停显示 `NPU Strix` 与 8 列，内存用量在 `523 MB` 和 `587 MB` 之间变化。温度探针确认本机的 DXCore、D3DKMT 和 XRT 未提供可用温度。[验收脚本](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/smoke_device_info.py) · [GUI 截图](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/rebuilt-npu-only/device-tooltip.png)

NMake 为共享 `App` 布局的源码显式跟踪 `app.h` 与 `npu_monitor.h`，避免本地化 MSVC 的包含扫描漏掉头文件并链接旧对象。GPU 锁频测试夹具迁移为 v4 工作流，重新验证独立保存锁频设置时，未保存的 `b2_ratio` 仍保留在内存中。GUI 应用回归和模拟 NVML 的锁频回归均通过。[GUI 应用回归](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/app-regression.log) · [GPU 锁频回归](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/gpu-v4-binding-regression.log)

XRT DLL 路径复用后台线程上的同一个设备对象，通过公开 `get_info<platform>()` 读取型号、列数和估算功耗。公开接口缺少设备总内存用量。SDK 配置为可选依赖，系统 DLL 延迟加载并在查询前解析导出。NVML 开启及关闭时分别运行三轮 GEMM，验证功耗图和标题信息，GUI 均未创建子进程。未配置 SDK 的构建仍能记录 DXCore 使用率。[独立 DLL 探针](../../data/experiments/xdna2_xrt_api_20261203/README.md) · [GUI 进程统计](../../data/experiments/xdna2_gui_xrt_public_20261203/dx11-final/process-check.txt) · [仅 DXCore 模式验收](../../data/experiments/xdna2_gui_xrt_public_20261203/dxcore-only/summary.txt)

常驻内存由公开 DXCore 接口提供，以绝对 MiB 与使用率共享时间轴。图例布局验收通过 28,440 个用例，包含窄窗口、两种字号、MiB 读数变化与缺失值。实机在 NVML 开启和关闭时均用三轮 GEMM 验证了共图显示，GUI 的子进程数为零。[图例验收](../../data/experiments/xdna2_gui_memory_20261203/chart-legend/result.json) · [DXCore 原始采样](../../data/experiments/xdna2_gui_memory_20261203/dxcore-memory.csv) · [合并图悬停截图](../../data/experiments/xdna2_gui_memory_20261203/dx11-no-nvml/chart-tooltip.png)
