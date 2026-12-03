# GUI v2 NPU 监控开发草稿

GPU 页复用现有折线图和历史时间范围。NPU 引擎负载用 Windows 累计运行时间差，功耗用系统 AMD XRT 的估算功耗。两个指标允许独立缺失。型号与总列数在 GUI 启动时异步缓存，进入 GPU 页后由后台采样线程更新图表和 XRT 内存用量。

正式说明及原始证据入口见 [NPU 性能监控](../architecture/NPU/TELEMETRY.md)。

Release 构建验证了 DX11 GUI 与应用回归测试。实机验收在 NVML 启用和关闭时分别执行三次 XRT GEMM，确认 NPU 使用率从 0% 升高后回落，估算功耗能独立读出。NVML 启用时两张 NVIDIA GPU 卡片仍各有三张图。保留 GUI 审计日志与截图供复查。[应用回归日志](../../data/experiments/xdna2_gui_telemetry_20261203/gui-app-test.log) · [实机验收脚本](../../data/experiments/xdna2_gui_telemetry_20261203/smoke_gui.py)

设备信息验收确认标题悬停显示 `NPU Strix` 与 8 列，内存用量在 `523 MB` 和 `587 MB` 之间变化。温度探针确认本机的 DXCore、D3DKMT 和 XRT 未提供可用温度。[验收脚本](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/smoke_device_info.py) · [GUI 截图](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/rebuilt-npu-only/device-tooltip.png)

NMake 为共享 `App` 布局的源码显式跟踪 `app.h` 与 `npu_monitor.h`，避免本地化 MSVC 的包含扫描漏掉头文件并链接旧对象。GPU 锁频测试夹具迁移为 v4 工作流，重新验证独立保存锁频设置时，未保存的 `b2_ratio` 仍保留在内存中。GUI 应用回归和模拟 NVML 的锁频回归均通过。[GUI 应用回归](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/app-regression.log) · [GPU 锁频回归](../../data/experiments/xdna2_gui_telemetry_20261203/device-info/gpu-v4-binding-regression.log)
