# Stage2 预规划开发草稿

- 用户指定终端上半部保持 CUDA Montgomery PARAM0 的计划摘要。下半部改为一档一行的 Edwards AM 表，以 GWNUM 为基准，最右侧显示相同保障区间的 EDS GPU 单曲线耗时比。
- 上半部直接复用生产 Auto B2；下半部复用 CPU 原生预检和 `[cpu_stage2]` 的时间样本。显式冷校准只用于上半部的 Stage1。当前使用外部已验证 EDS GPU 聚合计时。
- B1/B2 参考档来自需求示例。内存为原生计划值，曲线数用现有半光滑模型和 AM 有效因子近似。边界情况和口径见[预规划说明](../usage/STAGE2.md#曲线开始前预规划)。

## 验证记录

- Windows x64 CPU 宿主和 CUDA 模块 0.86.0 完成编译和链接。CUDA 设备 1 为 RTX 4060 Laptop。`tools/test/stage2/test_stage2_auto_b2_native.py` 确认 M521、B1=1000 的预规划和带保存点的生产 `--plan-only` 同选 B2=115000000、D=30030；验证显存显示、bit/digit 档、70-digit 上限和预规划禁止消费队列。日志为 `data/experiments/stage2_preplan_final_check/`。
- `test_stage2_portable.py` 通过。用同一 M521 和 B1，在设备 1 通过正常 Edwards NTT 批处理写入两批各两条曲线的生产吞吐。GWNUM 原生预检使用 B2=50000000000，GWNUM 和 EDS GPU 阶段耗时使用受控样本 2.0 和 1.2 秒。匹配行输出 `0.60x`，错误设备、模数、区间和不足样本数被排除。去掉 EDS 计时文件后倍数显示 `-`，GWNUM 的 ET 保留。该组用于功能验证，电源状态与设备负载未固定。日志为 `data/experiments/auto_b2_ratio_compile/preplan_comparison/`。

## 0.87.0 曲线选择与缺样回退

- 用户的 `tune-4070ti.toml` 格式 23 只有 Edwards Stage1 计时，设备 0 来源由 worker 1 配置。预规划跟随 worker 曲线配置并允许有条件的 Edwards 邻近位宽和 B1 换算。用原配置和 tune 的只读副本复跑 M12037（B1=3000000、Stage2 设备 1、40 digits），使用设备 0 上 12899 位、B1=44000000、batch=300 的 NTT 生产样本。摘要为 B2=162961260、D=16170，Stage1 约 1.62 s/curve，Stage2 约 1.86 s/curve，保护比 1.72x，处于 0.50x–2.00x。日志位于 `data/experiments/auto_b2_ratio_compile/preplan87_tune4070ti/preplan.log`。
- `tools/test/stage2/test_stage2_auto_b2_native.py` 和 `test_stage2_portable.py` 在 0.87.0 通过。新增验证包含缺 Stage1 时的暂定计划、预算比例外的最近准入候选、Edwards 档位、PARAM1/2/3 预览、跨设备及跨曲线的样本隔离、格式 25 的参数化行往返。生产 Auto B2 继续拒绝缺样和违反比例上限的任务。证据在 `data/experiments/stage2_preplan87_native/`、`data/experiments/stage2_preplan87_portable/`。
- CUDA 设备 1 上以 M521、B1=1000 补测了 Edwards 精确位宽 NTT 和 PARAM2/3 CGBN，PARAM2/3 在关闭短测后分别复用了各自的吞吐记录。PARAM1 用几何预览覆盖。日志位于 `data/experiments/auto_b2_ratio_compile/preplan87_probes/`。这些是功能验证，非不同参数化的性能对比。

## 0.85.0 正式运行摘要

- 按用户要求，程序公开版本恢复为 0.85.0。CUDA 和 OpenCL 从本次执行的原生计划回调输出几何，GWNUM 从实际计划进度事件输出。Auto B2 在同一份选择结果里提供阶段耗时和时间保护值，生产准入继续严格执行时间范围。
- Windows 0.85.0 CPU 宿主、CUDA 和 OpenCL 模块完成编译链接。M521、B1=1000 验证了三种后端的直接读档与 worktodo 正式执行，摘要早于曲线完成。CUDA 另验证了原生自动 D、Auto B2 估时、请求 B2 与凑整后 B2 同时显示，以及 quiet 和 GUI 事件的可见性。日志见 `data/experiments/stage2_execution_plan_native/` 和 `data/experiments/stage2_execution_plan_backends/`。Stage2 子进程合同 48 项通过。
