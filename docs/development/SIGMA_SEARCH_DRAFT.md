# 已知因子的 sigma 搜索验收草稿

多核遍历、随机抽样、生产结果导入与有界预筛已完成。本页保留开发验收记录。使用方法、范围、性能和证据索引见[多核 sigma 搜索](../usage/DATASET.md#多核-sigma-搜索)。

## 实现核对

- [输入读取](../../tools/ecm_dataset/sigma_inputs.py)对照 [生产结果写入](../../src/io/results.cpp) 区分提交文件和内部文件中的模型标记。按素因子和模型去重，原始 sigma 用于对照。
- [搜索入口](../../tools/ecm_dataset/search_sigma.py)按因子独立分批。单线程 GP 进程并行启动，主线程提交 SQLite 检查点。合并每批的非支配组合后再按权重排名，保留改权重重排的能力。
- [有限域计算](../../tools/ecm_dataset/search_sigma.gp)增加有界预筛。对剩余阶的检查允许多保留候选，最终排名仍以完整点阶为准。预筛检查点锁定两项上限，以免遗漏之前排除的候选。
- [共享界限计算](../../tools/ecm_dataset/dataset.py)一次扫描求最大的两项素数幂。若最大项为 qᵉ 且 e 大于 1，去掉一个 q 后 B1 至少为 q，无法满足 Stage2 要求的 q 大于 B1。只有最大项是单次素数时才可能降低 B1。

## 验收

在仓库根目录运行 `python -B -m unittest -v tools.test.test_search_sigma tools.test.test_ecm_dataset`，20 项通过。覆盖五种模型、边界和退化构造、全量与预筛、原始记录重复、随机种子、缺批续跑及重排。界限另用 81 种素数幂组合和两种倍率逐个 B1 对照。

将 `data/experiments/ada-ntt-20261208/stage1/gl512-timing4/` 传入 `--results`，遍历 1…10000。两个素因子的 12 条前沿记录交由 [C++ 探针](../../tools/test/group_order_probe.cpp) 的 ANALYZE 独立求阶，未提供消去倍数。群阶、点阶及逐因子最小性均通过。另取 p = 39752927，每种模型的前 20 个合法 sigma 和末两个 sigma，110 组与探针一致。

验收产物位于 `data/experiments/sigma_search/perf-03/`。后续若需确认生产端实际命中，还需在原模数上运行完整曲线，检查其他因子的影响和后端允许的界限。
