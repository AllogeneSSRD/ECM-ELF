# CUDA Stage2 宽位与 Type 20 验证草稿

旧版 0.81.0 的 CUDA worker 读取同一份 M50021 Edwards 存档时报告 `N must be odd, >3 and at most 16384 bits`。宽位改动同时覆盖队列原指数、存档模数、显式梅森承载、32K／64K CUDA 算术容器和贯穿校验、规划、运行的容量检查。正式接口和使用范围见 [Stage2 使用](../usage/STAGE2.md#cuda-入口)与 [Stage2 架构](../architecture/STAGE2.md#输入与表示)。

## 进一步优化

1. **先测 giant 点和 baby 梯形。** 按同一 Edwards 存档、B2 和 D/P 拆分 [阶段计时](../usage/STAGE2.md#日志与内存摘要)，把 giant 的种子、递推和分段积分别归因。标量宽位点乘使用二次复杂度的多字运算，且一个线程保存整点。先在 32K／50K／64K 比较现有标量、GMP 点生成加 GPU 多项式，以及 Type 20 批量点乘原型。
2. **把批量 Type 20 扩到种子和递推链。** 独立梯形已接入批量 xDBL／xADD6。种子和各条链可同时推进，下一步复用公用 `[2]Q`、平方输入及 `X+Z`、`X−Z` 的正变换，并在长链上测 CUDA Graph 能省下多少提交时间。若合并多个乘积，按实际加减式重做有符号系数界，GMP 校验覆盖临界值、非单位 Z、种子回退和 GCD 命中。
3. **再测 baby 逆传播和 giant 分段积。** 末尾叶值块积已使用 Type 20 配对树，保留 64 叶分组、奇数尾项和串行 Montgomery 尺度。后续比较保留在 GPU 的区段时，同时记录 P、giant 点数、最大 NTT 长度、峰值驻留和完成结果。对无命中且块数较大的形状，可单独比较逐块 GCD 与分组筛选。
4. **按系数重叠重新评估多项式后端。** 当前 Type 20 的最短长度只证明单次域乘积精确。F/G 树、折叠和下降还要乘上多项式轴的最大系数重叠，按相位、截取窗口和实际长度决定能否用双素数。对照 [已有双轴 Goldilocks 路径](../architecture/STAGE2.md#多项式与-scaled-下降)。超出 Type 20 合格长度的梅森指数可先评估更长的加权形状，普通模数则单独评估宽位乘法与归约。

## 验证记录

可复现入口为 [GPU 宽位验收](../../tools/test/test_edwards_stage2_cuda_wide.py)。覆盖 16,381／16,385 位边界、32,749 位混合基数变换、M50021、梅森承载余因子、50,035 位普通模数找到 10067、65,536 位完整曲线及拒绝 65,537 位。独立算术夹具对 32,749／49,152／52,073 位各比较 258 对 GMP 乘积，含跨批、奇数尾项、零和 N−1。还验证 52,074 位和零工作区预算的 Type 20 准入回退。[宽位任务](../../data/experiments/stage2_wide_cuda/validation04/summary.json) · [独立算术核对](../../data/experiments/stage2_wide_cuda/type20_reference.log)

默认 D 路径在改动中发现两处独立问题。宽度判定曾构造尚未选 D 的形状，使巨步批量估算除以零，现改为在构造形状前检查位宽。旧默认 B2 凑整对 50,021 位的自动 D 短区间无法准入，宽位现在默认采用请求的 B2，显式凑整仍按原有规则准入。M50021 的队列计划选择 D=420，保留 B2=13230。[队列计划](../../data/experiments/stage2_wide_cuda/wide_queue_final/plan.log)

配对计时使用固定 D 和 B2，分母乘积树的中位耗时从 353.2 ms 降为 2.0 ms，整曲线中位耗时从 25.882 s 降为 25.541 s。[计时口径与功耗](../performance/STAGE2.md#50021-位-cuda-type-20-分母乘积)

后续 Type 20 梯形参照独立 GMP 点乘，对拍 32,749／49,152／50,021 位共 536 对完整 X/Z 坐标，覆盖普通域、Montgomery 域、混合标量位数、跨批及二阶点。完整 Stage2 用 M50021、σ=8、B1=20、B2=9450、D=210 找到 5502311，完整梅森数和承载余因子均通过独立下降叶值核对。[坐标核对](../../data/experiments/stage2_type20_ladder/reference.log) · [整曲线回归](../../data/experiments/stage2_type20_ladder/validation/summary.json) · [梯形性能](../performance/STAGE2.md#50021-位-cuda-type-20-梯形点乘)

尾块验证覆盖 1,027 叶跨批、64／128 叶分组、部分末块、含零块和 52,073 位边界。真实 M50021 命中案例的 24 个叶 GCD 使用块 GCD 作除数，结果与完整模数对拍一致。TOML 回归对比了相反的旧环境值，确认 worker 显式配置的优先级。 [块积对拍](../../data/experiments/stage2_type20_tail/reference.log) · [CUDA 回归](../../data/experiments/stage2_type20_tail/validation/summary.json) · [尾块与 GCD 性能](../performance/STAGE2.md#50021-位-cuda-尾块乘积与-gcd)

驻留 giant 点链复用输出槽作为前两点，Type 20 每层用三组模乘生成新点，保留既有种子和 xADD6 尺度。正常递推按实际 seed 分配坐标，回退按需扩展索引。G 循环结束后释放点专用工作区。固定 D/P=6,006/720 的账本与配对覆盖点链、梯形尾和独立梯形。32,749 位的 32,833 点回归覆盖 513 条完整链及一个单点尾链，两种后端的叶值一致。非单位基点回归在同一个复合模数上触发 8,192 点回退，两版因子及叶值一致。 [性能与显存](../performance/STAGE2.md#cuda-giant-点链与工作区释放) · [原生规划](../../data/experiments/stage2_giant_gwnum_20261206/native-plans/) · [单点尾链](../../data/experiments/stage2_giant_gwnum_20261206/chain-regression/summary.json) · [非单位基点](../../data/experiments/stage2_giant_gwnum_20261206/nonunit-fallback/summary.json)
