# Auto B2 耗时范围开发草稿

当前接口与计时合同见[自动 B2 架构](../architecture/AUTO_B2.md#收益比例与搜索)和[Stage2 使用](../usage/STAGE2.md)。本草稿保留开发验证记录。

- 采用 Prime95 按当前内存比较执行计划、用实测修正预测的做法。沿用 ECM-ELF 的半光滑概率评分，并把时间范围设为候选的独立准入条件。
- CUDA 的整块凑整和原生显存预检先于最终排名。候选不足时保留队列，并记录评估到的最近时间边界。当前曲线冻结执行计划，完成且通过算术检查的无因子样本可用于后续曲线。
- Stage1 读取同设备、同算术位宽的 NTT 吞吐。现有 NTT 调优网格会先访问邻近位宽，短调优使用精确位宽入口。普通模数可用隔离的 CUDA CGBN 批量短测。格式 24 保存这些 CGBN 吞吐行。
- 配置和 GUI 由 `config/ecm_options.json` 生成。旧手填时间、CSV 和旧组件成本配置已退出生产 Auto B2。

## 验证记录

- `test_ecm_toml.ps1`、`test_stage2_portable.py` 和 `build_stage2_process_contract.ps1` 验证配置、吞吐量换算与复用、上下限以及子进程参数转发。
- `test_stage2_auto_b2_native.py` 使用 CUDA 设备 1 实际预检、合成的 Stage1 吞吐行和 M521 保存点格式测试。通过比例准入、过紧上限退出、对齐后不可越过 B2 上限、队列保留和旧参数拒绝。原始日志位于 `data/experiments/auto_b2_native_exact_final/`。
- Windows 私有构建 0.85.0 在 CUDA 设备 1（RTX 4060 Laptop）以 B1=1000 实测 NTT 精确位宽 521，测试调优预算 8 秒。复读同一 TOML 时关闭短调优，仍可使用吞吐。独立普通 521 位模数从空 Stage1 tune 生成 CGBN 吞吐行。短调优与复读日志位于 `data/experiments/auto_b2_hardware_exact/`。
- 同一私有构建执行一条 M521 Stage2 曲线，B1=1000、B2=115000000、D=30030。以引擎加必要点检查为计时范围，下一次原生查询使用该无因子实测，`auto_runtime_shape_mean` 的耗时为 0.231341 秒。相同比例上限 800 和 B2 搜索范围 90000000…140000000，纯模型拒绝，实测文件允许 B2=115000000。对照见 `cap_cold.log` 和 `cap_warm.log`。电源与设备负载未固定，本次用于功能验证。
