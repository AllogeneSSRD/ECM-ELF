# XDNA 2 Montgomery 模乘原型草稿

## 原型入口

[iron_mont512.py](../../tools/RyzenAI/iron_mont512.py) 在 `NPU2Col1` 分区中安排一个 IRON Worker。一次提交携带同一奇数模数和一批规范 Montgomery 余数。tile 完成 CIOS 的乘积、进位、约简及末尾条件减法。如果 `--steps` 大于 1，同一 lane 以上一步结果为左操作数、以原右操作数为乘数继续计算，中间结果留在 tile 的输出缓冲内。

| 内核 | limb 表示 | 每组实例数 | Montgomery 基数 |
| --- | --- | ---: | --- |
| [scalar32](../../tools/RyzenAI/iron_mont512.cc) | 16 个 32 位 limb，逐实例计算 | 1 | $2^{512}$ |
| [simd15](../../tools/RyzenAI/iron_mont512_simd.cc) | 35 个 15 位 limb，按 `[块][操作数][limb][lane]` 排列 | 32 | $2^{525}$ |

SIMD CIOS 的实现位于 [montgomery512.h](../../src/xdna/arithmetic/montgomery512.h)，微基准与 [PARAM3 Stage1 原型](XDNA_PARAM3_STAGE1_DRAFT.md) 共用。

SIMD 将有符号 16 位向量作为非负 limb 的存储，用 `acc32` 得到乘积后在 32 位向量内加上当前字和进位。该步骤的上界为 $2^{30}-1$。条件减法逐 lane 传播借位，取低 15 位前的有符号差处于 $[-32768,32767]$。未满 32 lane 时末块补零。对拍检查所有 limb 的范围和补零 lane，再验证每个有效结果。

## 本机复现

在仓库根目录的 PowerShell 中使用已配置的 Windows IRON 环境。

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_mont512.py --kernel scalar32 --batch 32 --samples 30
python -B .\tools\RyzenAI\iron_mont512.py --kernel simd15 --batch 33 --steps 8 --samples 30
```

测试输入包含 `0`、`1`、`M−1`、15 位与 32 位边界、平方样本及固定种子的随机输入。每批共享同一模数，依次覆盖三个奇数模数。对拍按 `a·(b·R⁻¹)^steps mod M` 计算两种布局各自的原始域结果。`--samples` 计暖态同步 IRON 调用墙钟，缓冲区已经分配并打包。计时之后回读数组并验证，主机打包、验证和初次编译单列。当前原型用于测单 tile 整批开销，后续需要用 trace 分离主机提交、DMA 和内核周期。

## 本机上板结果

两种内核在 `(批量, 步数)` 为 `(1,1)`、`(32,1)`、`(33,8)` 和 `(128,2)` 的试验中共对拍 **2,376 个有效结果**。批量 1 和 33 覆盖 SIMD 尾块，批量 128 覆盖两个内核的最大支持批量。测试按形状使用 `2^512−1` 或 `2^512−569`，并加入 `2^511+1` 和 `9`。种子为 `20261203`。

批量 1、256 步、种子 17 的补测覆盖最小支持模数 `3` 和最长单提交计算链，两种内核另通过 60 个结果。[边界补测日志](../../data/experiments/xdna2_mont512_20261203/boundary-steps256-modulus3.log)

设备为 Ryzen AI 9 HX 370 的 Strix NPU，单 Worker、单列分区，Windows 平衡电源方案，XRT 的设备功耗模式为 Default。驱动为 `32.0.20102.4480`，XRT 为 `2.21.0`，MLIR-AIE 为 `1.4.5`，Peano 为 `22.0.0.2026102001+4f5df13d`。未连续采集功耗、温度或频率。每行采 30 个暖调用样本。吞吐按有效实例数乘步数除以 p50 计算，SIMD 填充 lane 排除在有效工作量之外。两种布局对同一批原始整数分别使用自己的 Montgomery 基数。当前结果用于比较此单 tile 原型的两个映射。[原始日志与完整产物哈希](../../data/experiments/xdna2_mont512_20261203/prototype-validation-184849.log)

| 批量 × 步数 | 内核 | p50 / p95 墙钟 | 有效模乘/秒 | `final.xclbin` SHA-256 前缀 |
| --- | --- | ---: | ---: | --- |
| 32 × 1 | scalar32 | 1,293.9 / 1,820.5 µs | 24,732 | `09dcf6aa99a9` |
| 32 × 1 | simd15 | 523.4 / 756.1 µs | 61,139 | `4024743984ef` |
| 33 × 8 | scalar32 | 4,332.9 / 4,614.1 µs | 60,929 | `6cfc8b40fcbc` |
| 33 × 8 | simd15 | 1,822.0 / 2,166.6 µs | 144,896 | `d0c8b17a56bf` |
