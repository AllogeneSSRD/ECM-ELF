# CUDA Edwards CRT 调优表重构验证草稿

0.91.0 的生产表可独立使用，调优历史按生产文件分开保存。用法和区间规则见 [Edwards 同批量记录如何选优](../usage/TUNE.md#edwards-同批量记录如何选优)。

## 迁移检查

使用本地 sm89 构建和两个旧文件副本，执行两次 `-tune ntt,reselect`。重复写回结果逐字节一致。其他后端的 NTT 行逐字段相同，其他业务表经 TOML 解析后相同。

| 副本 | CRT 调优行 | 其他 NTT 行 | 生产文件字节数 |
| --- | ---: | ---: | ---: |
| `tune-4060lp.toml` | 37 → 35 | 2 | 317366 → 299738 |
| `tune-4070ti.toml` | 141 → 140 | 661 | 1099361 → 660281 |

文件大小只计生产文件。混合表主要节省了后端专用列的对齐空格。历史库和首次迁移备份会另外占用磁盘。

## 4060 Laptop 实际运行

设备 1，type20，768 点，128 条曲线，NAF 12，B1 和 B2 均为 128，首个 sigma 为 26。旧表与新表各执行一次，核对四组 `out.save`，每组逐字节相同。未测持续吞吐和功耗。

| 输入 | 新表选型 |
| --- | --- |
| M17669 | 三频谱，四路融合，Graph 64 |
| M19403 | 三频谱，双路共享，Graph 64 |
| M19937 | 四频谱，分离倍点，Graph 64 |
| M17669 固定 Graph 16 | 旧短测缺少固定标记，合并后按固定步数走默认路径 |

证据在 `data/experiments/ntt_publish_091/`。`migrate2/` 和 `migrate3/` 保存两次构建的迁移样本，`original_*/` 和 `migrated_*/` 保存运行日志与末点，`force2/` 保存重复强制调优结果，`partial/` 保存限时中断和续跑日志。

最终构建的 `ecm_cuda.dll` SHA-256 为 `8E11A3C4371EF2293E80E8034087BD85A8EE2E66FBB71D2756A2296831BACE61`。在 `tools/test/test_stage1_ntt_production.py` 中使用 `--device 1`，分别运行 `--ntt-range-only`、`--ntt-b1-only`、`--ntt-bpw-only` 和 `--edwards-crt-tune-only`。对应日志为 `range3.log`、`ntt-b13.log`、`ntt-bpw3.log` 和 `crt3.log`。

## 0.91.0 的边界和后续验证

- 矩阵沿用共享文件的 64 MiB 上限。历史库合并同一测量条件下的重复样本，尚未评估长期跨版本累积后的容量。
- 生产合并按字典频谱数保留小字典备选。实际准入还会重算临时和固定缓冲。待测仅相差一张奇偶表的极限显存条件。
- Goldilocks、PRPLL、OpenCL 和 Stage2 暂未拆分历史库。4070 Ti 只验证文件迁移。

## 0.91.0 的条件复用验证

Goldilocks 和 CRT 共用 Edwards 历史库。Stage2 保留原有统计表，独立卷积按设备和卷积条件复用。规则和命令见[预算与条件复用](../usage/TUNE.md#预算与条件复用)。

使用生产文件及已有历史库副本，两次执行 `-tune ntt,reselect`。两个生产表第二次写回均逐字节相同。条件字段数是所有条件节的键值对总数。

| 副本 | 条件组 | 条件字段数 | Edwards 生产行 | Stage2 宽度表实测行 |
|---|---:|---:|---:|---:|
| 4060 Laptop | 10 → 5 | 419 → 36 | 37 → 37 | 277 → 257 |
| 4070 Ti | 3 → 3 | 98 → 20 | 773 → 724 | 218 → 218 |

4060 文件含两个 GPU 的记录。多余条件来自 arena 预算、默认环境项及已记入实测行的路径设置。合并同一条件、同一执行形状的重复快照时不累加旧样本数。点平方、常驻策略等不同条件仍分开。4070 Ti 只验证了文件迁移。

RTX 4060 Laptop 用 `tools/test/test_stage2_tune_conditions.py`，设备编号 1。严格匹配下每组命令各运行两次。

- 独立卷积测 256、512 点，批量 1、2，要求 2 次重复。S4 从 64 调到 128 MiB，owner 从 960 调到 720 MiB。第二次复用 4/4，文件不变。替换为其他 GPU 的 UUID 后，即使估算允许忽略 GPU，仍重新实测 4 组。
- ECM 指数 512、D=210、B2=60000，owner 从 960 调到 720 MiB。第二次复用 2/2，实测行完全一致。估算行重新生成，时间戳可更新。
- 只含 Stage2 卷积的文件可离线精简，首次备份与原文件相同。

验证时使用标记为 0.92.0 的临时 sm89 构建，提交版本为 0.91.0。临时构建的 `ecm_cuda.dll` SHA-256 为 `6D5E2C2B1F150A41D35E581618154F17B63E0B776B3A7BE891CB2D913056486B`。证据在 `data/experiments/tune_conditions_092/` 的 `migration_final/`、`probe8000/absolute.log`、`conditions1/`、`port4.log`、`prov4.log`、`runtime4.log`、`grid7.log`、`crt1.log` 和 `range2.log`。本轮验证数据复用与执行正确性，未测功耗或持续吞吐。

提交版 0.91.0 在 sm89 重新构建，`ecm_cuda.dll` SHA-256 为 `9FB53541D611C624FE410E9A292CE2609C43A1BECA9E2B0605F5BF6DC58289ED`。同一证据目录的 `migration091/` 记录两份生产副本的重复迁移，行数与上表一致。`conditions091.log` 验证 Stage2 复用，`range091.log` 验证区间选型和异步进度计时，`crt091.log` 记录 CRT 调优与 Graph 分表检查。
