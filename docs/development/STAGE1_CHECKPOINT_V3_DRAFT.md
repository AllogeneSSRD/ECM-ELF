# Stage1 检查点 V3 开发草稿

**先解决多核同时完成曲线时的重复写盘。** 一个任务仍只有一个主 `.ckpt`。正常运行和备份策略见[检查点](../architecture/CHECKPOINT.md)，字节布局见[格式](../architecture/CHECKPOINT_FORMAT.md)。

## 已实现

- V1、V2 可读。下一次提交生成 V3 完整快照。旧程序不能直接恢复已经升级的主文件。
- 共享头记录身份和种子规则。每条曲线另存完整 sigma。CPU Montgomery 的新随机任务沿用 Edwards 的 53 位排列，已分配的 sigma 不变。
- CPU 每条曲线独立提交。计算线程等写入确认，管理器把等待中的更新合并到一次同步。没有刻意延迟完成记录。快照轮换与周期保存分开。
- 拆批 NTT 按曲线存放完成结果。当前批仍共享游标，换设备或改批宽都要先恢复这个批。
- 校验覆盖共享头、事务头和每条更新。文件整体不重复校验。旧格式和原生 GPU 快照保留各自的内部验证。

## 验证

证据目录为 `data/experiments/cpu_ckpt_089/`。性能口径和结果见 [CPU GWNUM 多核实测](../performance/CPU_GWNUM_SCALING.md#单批-576-条的检查点成本)。

| 场景 | 结果 | 证据 |
|---|---|---|
| 容器 | V1 迁移、并发合并、逐字节截断、损坏回退、失败回滚通过 | `probet2.log` |
| CPU 队列 | 8 组通过，含 V2 恢复、固定与随机任务、GMP scalar 和 GWNUM 互换。新档由 1 线程 3 条扩到 2 线程 5 条，按 sigma 对照单独运行 | `cross4/` |
| GWNUM | 15 项回归通过 | `final3/` |
| 拆批 NTT | M4423，B1=1024，65 条。CUDA 第 2 批第 1424 列转 OpenCL，后续批宽 16 改 8，最终 save 与 CUDA 续算逐字节一致。另有 9 项调整和拒绝用例 | `nttlimit7/summary.json` |
| GPU Montgomery | CUDA PARAM0 和 OpenCL PARAM3 的随机起点、8 条连续 sigma、暂停续算 | `gpu_seeds/` |
| OpenCL | Edwards 正确性、恢复及 NTT 调优检查通过 | `ocl_ed/`、`ocl_ntt/` |

## 待验证和后续工作

1. 将其他 GPU 整批载荷拆到曲线粒度。先验证完成结果跨 CPU 和 GPU 复用，再对齐 NAF 编码、坐标域和游标。PRAC 仍需计划匹配。
2. 对不同 B1、位宽、磁盘和备份数量交错复测，记录同步次数、追加字节、最长等待和恢复内存，评估快照阈值。
3. CPU 缩量时明确已完成尾部和在途曲线的处理规则。缺少生成规则的旧随机档不自动扩量。
4. Stage2 单独设计。本轮保持 `.save`、发布回执和 Stage2 队列格式不变。
