# PRPLL P−1 生产批量草稿

## 设计

- 将 FFT3161 和 FFT323161 接到现有 P−1 任务池。选批使用同设备的批量实测，按配置目标选择达到吞吐门槛的最小批量。首次准入和补位核对配方、可用指数范围和显存。各指数的计划缓存标识独立生成。
- 调优格式 27 表示存在多任务 PRPLL 记录。两种类型、测量指数、FFT 长度和批量各自保留数据。旧单任务记录可以作为配方复测的起点。
- 每任务的余数、校验和、FP32 保护标志通过同流的页锁定缓冲传输。Gerbicz 与保存点推进属于各任务。
- [探针测量与性能路线](../web/pm1-19m-4070ti-batch-scaling-20261210.html)给出 type 74／384K 的批量拐点。生产复测包含计划选择、真实指数步骤、Gerbicz 和存档。

## 验证

- 71 和 74 各用三个不同 128K 指数实测批量 1–3，检查格式 27、数值类型和 `batch=3` 更新后同表其他档位的保留。两个后端的生产队列均完成，每条 Prime95 存档与加权 Goldilocks 对照一致。[批量回归](../../data/experiments/pm1-prpll-production-batch-08519/regression-verified.log)
- M19561309 上分别在 71 和 74 完成首个已验证断点后，用另一类型续算。两种切换方向和 B1 7→9 扩展均匹配精确结果。含一条人工触发 74 数值保护的双任务队列中，只有该任务切到 Goldilocks，两条存档均与精确对照相同。[恢复和保护验证](../../data/experiments/pm1-prpll-production-batch-08519/guarded.log)
- [生产短队列测速](../performance/STAGE1_MERSENNE_NTT.md#prpll-p1-生产队列并行)记录三档各三轮墙钟及逐指数存档校验。完整调优文件在默认 95% 阈值下自动选择 batch 3 并补位完成全部六条任务。[实际选批](../../data/experiments/pm1-prpll-production-batch-08519/production/auto-selection-verified/run.log)
- GF61 middle 与融合进位的三项寄存器设置在 Type 74／384K 的 batch 3 上联合提高设备吞吐 3.19%，三条真实任务的生产存档复核一致。获选配方保存在本机单独的调优文件中。待用长 B1 稳态采样核对这一配方的端到端收益。[验证和调优文件](../../data/experiments/pm1-prpll-production-batch-08519/use-ab/)
