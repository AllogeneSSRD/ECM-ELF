# XDNA PARAM3 Stage1 原型与生产接入

## 原型范围

[对拍入口](../../src/xdna/stage1/montgomery/param3_512.py) 计算同一奇数模数下的连续 PARAM3 sigma 曲线，支持至 2,048 位。对拍脚本接受整数 `B1=2…10000` 和每段 1 至 128 位，标量为 `lcm(1,…,B1)`。主机生成 `a24 = σ·2⁻³² mod N`、`P=(2:1)` 和 `2P=(9:64a24+8)`。首个有效标量位对应初始相邻点，交给设备的位流从下一位起始。一个 `iter` 是一条曲线推进一位并更新两组 `X:Z`。

[设备 ladder](../../src/xdna/stage1/montgomery/param3_512.cc) 在 1 至 32 个计算 tile 上执行，使用 `ceil(tiles/4)` 列。图按列放置 Worker，每列有自己的 shim DMA 和独立的 FIFO。列内多 tile 时，内存 tile 将曲线块分发至各 Worker 并收集结果。每个 shim 的输出排入同一任务组，提交后统一等待。宿主缓冲按 `[列][轮][列内 tile]` 排列曲线块。每块按 limb-major 布局组织 16 或 32 条曲线，所有 lane 读同一段位流。`--curves-per-tile` 可在每个 tile 上均匀分配 1 至 256 条有效曲线，超过向量宽度的部分分多轮，同一段的各轮使用一次提交。默认使用 32 tile × 32 条曲线。

设备每位做一次倍点和一次固定差点的差分加点，对应五次模乘、四次模平方和模加减。乘 `a24` 走通用 CIOS，固定差点乘 2 用模加。段内的两个相邻点留在输出缓冲区，主机回读后作为下一段输入。

[共享 SIMD CIOS](../../src/xdna/arithmetic/montgomery.h) 用 15 位 limb，按位宽选择最小容器。128、256、384、512、768 位使用 32 lane，1,024、1,536、2,048 位使用 16 lane。模乘末尾借用输出缓冲保存候选约简结果。2,048 位的模加通过两趟借位传播完成原位约简，使工作区与两侧 FIFO 都能驻留。对拍脚本核对分段状态及末点 GCD。GCD 为 1 记为无因子，严格介于 1 和 `N` 之间才记为因子，等于 `N` 单独计数。

## ECM 生产入口

[Stage1 工作流](../../src/xdna/stage1/montgomery/workflow.cpp) 接入 `ecm stage1 --target npu` 的直跑与 worktodo。宿主复用 GMP 标量缓存及连续 PARAM3 sigma，受监管的 [IRON 子进程](../../src/xdna/stage1/montgomery/worker.py) 按 1,024 条切批，每次向设备下发最多 128 个标量位。宿主收到规范 `X:Z` 后求 GCD 或仿射化，并交给共用任务层写入结果和 `PARAM=3` 存档。ECM-ELF 的 Montgomery Stage2 当前接受 PARAM0，面向本机 Stage2 的配置保留 NPU 存档。检查点保存 sigma，重试由第一段重新计算。已用 Windows 停止事件中止运行中的设备批次，重试读回检查点并发布 8 条记录。设备坐标快照和长时间生产负载的资格测试仍待完成。[命令与环境](../usage/STAGE1.md#amd-xdna-npu-montgomery-param3) · [停止日志](../../data/experiments/xdna2_param3_production_20261203/stop-retry/stop.log) · [重试日志](../../data/experiments/xdna2_param3_production_20261203/stop-retry/retry-unique-exchange.log)

## 正确性口径

CPU 参考使用 Python 整数标准域，倍点与差分加点分别计算。CPU 与 NPU 各自从 `P,2P` 起步，在每个分段边界将两组设备 `X:Z` 从 Montgomery 域解码，四个坐标逐项对拍。末点分别计算 GCD，再检查所有报告的真因子均整除 `N`。

默认 512 位测试模数为 `65537·(2^495−31)`。批量 sigma 从 `20261203` 起始。单 tile、批量 7、`B1=32` 的上板试验推进 47 位，分为六段。六段共对拍 168 个坐标，末点 6 个 GCD 为 1，`sigma=20261203` 得到 65537。[上板日志](../../data/experiments/xdna2_param3_stage1_20261203/smoke-one-tile.log)

在 1、2、4 tile 上，`B1=128`、批量 128 的完整计算均推进 183 位。每次运行在位边界 32、64、96、128、160、183 共核对 3,072 个坐标，并核对 128 个末点 GCD。三个配置在相同的 36 个 sigma 上得到因子 65537，其余 92 个 GCD 为 1。[完整对拍与计时样本](../../data/experiments/xdna2_param3_stage1_20261203/benchmark.log)

补测用 2 tile、33 条曲线覆盖 128 位和 55 位两个分段及 31 个填充 lane。用 4 tile、7 条曲线、`N=35`、`B1=16` 覆盖一位一段和 121 个填充 lane，7 个末点 GCD 均为 35，真因子列表为空。共享 SIMD CIOS 微基准在三个奇数模数上通过 198 个结果的回归验证。[边界与回归日志](../../data/experiments/xdna2_param3_stage1_20261203/edge-and-cios.log)

多列实现通过了上述整批和 `GCD=N` 边界的回归复测。另以 7 tile、每 tile 65 条曲线核对两列的分段交接及每个 tile 的第三块填充，共比对 455 个末点 GCD。[多列回归日志](../../data/experiments/xdna2_param3_multicol_20261203/final-regression.log)

八个容器分别以对应位宽的奇数合数测试 `B1=16`、32 tile × 32 条、8 位分段。2,048 位容器在缩减模加工作区后通过，和其他宽度一样核对每次运行的 12,288 个坐标及 1,024 个末点 GCD。生产回归另逐条比对了默认 1,024 条的 512 位存档、`--lcm 12` 的 2,048 位存档、1,031 条的尾批，以及含退化 sigma 和 GCD 等于模数的小合数。worktodo 测试核对 PARAM3 存档、完成队列和 Stage2 路由，输入检查覆盖错误参数化和越界位宽。[宽位初筛](../../data/experiments/xdna2_param3_production_20261203/widths.log) · [容器上界复测](../../data/experiments/xdna2_param3_production_20261203/width-tier-maxima.log) · [2,048 位复测](../../data/experiments/xdna2_param3_production_20261203/width-2048-low-stack.log) · [生产入队与存档验证](../../data/experiments/xdna2_param3_production_20261203/native-verification-final.log) · [共享 CIOS 回归](../../data/experiments/xdna2_param3_production_20261203/cios-regression.log)

## 32 tile × 32 条基准

Ryzen AI 9 HX 370 上用同一 512 位测试模数、`B1=128`、1,024 条曲线和 183 位 ladder，对比两种分段。每组预热两次，记录九个样本，按有效曲线步数之和除以完整主循环时间之和。Windows 使用平衡电源方案，测后 XRT 模式为 Default。未连续采集功耗、温度或频率。原始日志含 XDNA 源文件 SHA-256 与工具版本。[环境](../../data/experiments/xdna2_param3_production_20261203/environment.log)

| 段长上限 | 分段数 | 主循环 iter/s | 整批 p50 |
| ---: | ---: | ---: | ---: |
| 32 位 | 6 | 1,658,289 | 112.880 ms |
| 128 位 | 2 | 1,738,649 | 107.843 ms |

128 位分段减少四次段间回装，本轮比 32 位分段高 4.85%。生产 Worker 使用 128 位分段。[32 位样本](../../data/experiments/xdna2_param3_production_20261203/baseline-32x32.jsonl) · [128 位样本](../../data/experiments/xdna2_param3_production_20261203/baseline-32x32-segment128.jsonl)

## 2,048 位以内的 Stage1 对照

用相同的 32 tile × 32 曲线和 128 位分段测八个完整梅森模数，指数为 61、127、251、503、521、1009、1279 和 2003。61 位实测 `B1=32,768`，其他档用 `B1=2,048`。起始 `sigma=20260922`，每档记三个完整主循环样本。每次同步计时包含分段搬运及交接，排除暖机、标量准备、最终读回和 GCD。三次设备末点一致，每档抽六条曲线逐项对拍 CPU `X:Z` 和 GCD。设备为 Ryzen AI 9 HX 370，Windows 电源方案为平衡，XRT 功耗模式为 Default，未连续采功耗。设备版本和内核 SHA-256 随原始样本归档。[环境](../../data/experiments/stage1_u2048_compare_20261203/npu-environment.log) · [原始样本](../../data/experiments/stage1_u2048_compare_20261203/npu-plot-input.jsonl)

按主循环秒数除以活跃曲线数再乘 `1,000,000 / B1`，61、503 和 2003 位分别得到 0.077、0.822 和 17.877 秒／曲线。2003 位的实测整批中位数为 37.490 秒。对照图沿用性能文档的 CUDA、GMP-ECM 和 Prime95 数据。部分 CGBN 基线使用余因子，横轴以各自的实际算术位宽定位。[基线来源](../performance/STAGE1.md#stage1-ntt-与-cgbn-和-prime95-对比) · [对照图与 CSV](../../data/figures/stage1_u2048_compare_20261203/mont0/)

在已激活的 IRON 环境中采集后，用具备 Matplotlib 的 Python 环境执行原对照图入口。`-OutputDirectory` 指定独立目录，省略 `-Publish` 时只生成本地预览。

```powershell
$run = 'data/experiments/xdna2_param3_widths'
python -B .\tools\bench\bench_xdna_param3_widths.py --output "$run/samples.jsonl"
.\tools\bench\stage1\plot_ntt_cgbn_prime95.ps1 -XdnaStage1 "$run/samples.jsonl" `
    -Python 'C:/Python314/python.exe' `
    -GmpEcmCgbn 'data/experiments/stage1_gmp_ecm_cgbn_wsl/local_706/summary.json' `
    -OutputDirectory 'data/figures/xdna2_param3_widths'
```

## 单列首段基线

2026-12-03 在 Ryzen AI 9 HX 370 的 Strix NPU 上测量，使用 Windows 平衡电源方案。测后 XRT 报告设备功耗模式为 `Default`。本次未连续采集功耗、温度或频率。设备使用 XRT `2.21.0`、NPU 固件 `1.1.2.64`，编译环境为 Python `3.13.17`、MLIR-AIE `1.4.5` 与 Peano `22.0.0.2026102001+4f5df13d`。[设备与工具](../../data/experiments/xdna2_param3_stage1_20261203/environment.log) · [源文件与设备产物 SHA-256](../../data/experiments/xdna2_param3_stage1_20261203/build-identity.log)

每次计时处理相同的 128 条曲线及首段 32 位，共 4,096 iter。每个配置各运行两轮，每轮先暖机 5 次，再记录 15 次同步调用。运行顺序为 `1 → 2 → 4 → 4 → 2 → 1`。下表按每配置合并后的 30 个样本计算，p95 使用线性插值。[原始样本](../../data/experiments/xdna2_param3_stage1_20261203/benchmark.log)

| 同列计算 tile | 每 tile 批块数 | p50 / p95 墙钟 | 有效 iter/s | 相对单 tile | `final.xclbin` SHA-256 前缀 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 74.604 / 74.837 ms | 54,903 | 1.00× | `b6658702cfc1` |
| 2 | 2 | 37.852 / 38.079 ms | 108,212 | 1.97× | `e2b2f412c428` |
| 4 | 1 | 19.444 / 19.660 ms | 210,653 | 3.84× | `cee9d20b0c75` |

## 重现

在仓库根目录的 PowerShell 中使用本机 IRON 环境。

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
$run = 'data/experiments/xdna2_param3_repeat'
$cache = New-Item -ItemType Directory -Force -Path "$run/npu-cache"
Set-Content -LiteralPath (Join-Path $cache.FullName '.gitignore') -Value '*' -Encoding ascii
$env:NPU_CACHE_HOME = $cache.FullName
python -B .\src\xdna\stage1\montgomery\param3_512.py --b1 128 --tiles 32 --curves-per-tile 32 --segment-bits 32 --samples 5
python -B .\tools\bench\bench_xdna_param3.py --output "$run/matrix.jsonl"
C:/Python314/python.exe -B .\tools\bench\stage1\plot_xdna_param3.py --input "$run/matrix.jsonl"
```

当前主机入口的 `--samples` 先对拍完整 Stage1 并暖机五次，再计完整分段主循环。上表的首段基线保留早期单提交的计时口径。多列矩阵采用完整主循环内的有效曲线步数之和除以计时之和。[多列主循环实测](../performance/STAGE1.md#xdna-2-param3-多列主循环吞吐)
