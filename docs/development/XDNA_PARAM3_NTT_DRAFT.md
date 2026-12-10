# XDNA PARAM3 NTT Stage1 原型

## 与 CUDA Stage1 的对应关系

CUDA Montgomery 的 x-only 路径将每步点更新拆成三批频域乘积。第一批把曲线的和与差打包，计算 `AA`、`BB` 及两个交叉积。第二批消费它们生成的平方项和 `E=AA−BB`。第三批产生末端 `Z` 坐标。`mul` 根据输入映射复用频谱，平方共用同一个正变换，逆变换后在设备上完成 limb 汇集、模数折叠及进位。加权计划以可变位宽 digit 和权重实现模 `2^p−1` 的循环卷积。[CUDA x-only 阶梯](../../src/cuda/stage1/ntt/ladder.cu#L2027) · [CUDA NTT 数据流](../architecture/NTT.md#写回与下一批打包)

XDNA 原型复用已有 NTT 内核和 PARAM3 曲线构造。每个 scalar bit 对两组 `X:Z` 执行一次倍点和一次固定差分点 `(2:1)` 的加点。线性路径将每步的五次模乘和四次模平方整理为四批，依次计算交叉积、四个平方、`AA·BB` 与 `a24·E`、`E·(BB+a24·E)`。同一批里的曲线和乘积相互独立。主机从逆变换系数做精确 CRT 和进位，完整梅森模数用 `2^p≡1 (mod M)` 折叠，其他奇数用整数余数。`X:Z` 在主机跨批保留，设备与主机之间每步需同步四次单模或八次双模。[Stage1 原型](../../tools/RyzenAI/iron_param3_ntt.py) · [设备平方及卷积](../../tools/RyzenAI/iron_ntt12289.cc)

线性路径的选长同时满足 `2d−1≤L` 和 `d(2^b−1)^2<Q`，其中 `b` 是 digit 位宽，`d` 是 digit 数，`Q` 是 NTT 素数之积。优先选择可精确重建的最短变换，再选该长度下能覆盖输入的最大 `b`。

## 16k 位 crt768 加权四路融合

`--format crt768` 处理完整梅森模数。使用素数 1,509,359,617 和 1,727,594,497，在每个域执行 768 点 `3×256` 加权循环卷积。每次 ladder 位更新分三批。

1. 主机准备倍点一侧的 `A+=X+Z`、`A−=X−Z`，以及另一侧的 `B+=Y+W`、`B−=Y−W`。设备对这四路各做一次正变换，复用频谱构造 `AA=A+²`、`BB=A−²`、`U+V`、`U−V`，其中 `U=A+·B−`，`V=A−·B+`。四路各做一次逆变换，交叉积在频域完成加减。
2. 去权、CRT 和进位后，主机由 `E=AA−BB` 打包四个乘积。设备计算 `(U+V)²`、`(U−V)²`、`AA·BB`、`a24·E`。平方集中排在该批前部。tile 检测完整 SIMD 组的两个输入相等时，共用一次正变换。混合的尾组按双输入变换执行。
3. 设备计算倍点的 `Z=E·(BB+a24·E)`。主机把第二批加点的 `Z` 乘以固定差分点的 `X=2`，按 scalar bit 交换两组点，供下一位继续使用。

主机重建时 `AA`、`BB` 用无符号系数，界为 `U(p,L)`。交叉积之和的界为 `2U(p,L)`，差用中心 CRT 恢复负系数，绝对值界为 `U(p,L)`。计划逐指数检查 `4U(p,L)<Q`，从 768 位连续覆盖至 18,628 位，另覆盖 18,688 和 18,816 位。有符号进位最后按梅森模数折叠到 `[0,M)`。当前双模顺序提交，第一批每 tile 同时装 2 条曲线，后两批每 tile 装 4 个乘积。两种加权路径分别每位提交 6 次和 8 次。[`crt768` 选模与边界](XDNA_WEIGHTED16K_DRAFT.md) · [设备首批](../../tools/RyzenAI/iron_ntt12289.cc) · [主机阶梯](../../tools/RyzenAI/iron_param3_ntt.py)

## 比较的数据格式

- `simd16-crt` 用模 12,289 和 18,433，系数存于 `int16`。每个 tile 一组最多 8 个独立乘积，域乘法以 32 位中间量约简。两个顺序提交的域由主机重建系数。
- `scalar31` 用模 2,013,265,921，系数存于 `uint32`，每组只有一个乘积，模乘用标量 64 位中间量。
- `simd32` 复用同一个 31 位素数、相同 digit 和点数。每个 lane 用 `uint32`，蝶形在短计划里批处理 8 条独立序列。模乘使用 `aie::mul<acc64>`，把累加器拆成两个 32 位字。Montgomery 校正低字与乘积低字恰好抵消，低字非零时高字和补一个进位。这一步保持精确整数结果。[32 位 SIMD 内核](../../tools/RyzenAI/iron_ntt12289.cc#L81) · [AMD AIE 向量及累加器](https://download.amd.com/docnav/aiengine/xilinx2026_2/aiengine_api/aie_api/doc/group__group__basic__types.html)
- `crt768` 为 768 点加权融合路径，`crt768-separate` 用相同素数、权重和主机重建，按四批分开归约，作为 16k 位的配对对照。
- `cios` 是现有 NPU PARAM3 的对照，使用 15 位 limb，并在一个设备段里连续推进多个 scalar bit。

32 位存储会增加每个 NTT 槽的字节数，域变大则可能缩短变换或省掉 CRT。相同变换长度、曲线数量与素数的 `scalar31` 和 `simd32` 可直接比较向量化的收益。用相同实际 ECM 模数比较不同域的主循环，才能计入选长、搬运和主机重建的影响。

## 复现

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_param3_ntt.py --mersenne 2003 --b1 7 --segment-bits 4 --tiles 4 --curves 16 --samples 5
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768 --mersenne 16384 --b1 19 --segment-bits 8 --tiles 4 --curves 16 --samples 5
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-separate --mersenne 16384 --b1 19 --segment-bits 8 --tiles 4 --curves 16 --samples 5
python -B .\tools\RyzenAI\iron_ntt12289.py --modulus 2013265921 --length 512 --operation convolution --simd32 --tiles 4 --batch 32 --samples 12
```

原型先对拍边界模乘，并逐段核对双方的四个规范坐标。四路融合额外检查最大规范输入、零和交叉积前后差为负的情形。暖态计时结束后重新核对末点、`gcd(Z,N)` 和因子，并验证每个返回因子整除输入。

## 本机实测

Ryzen AI 9 HX 370，Windows 平衡电源方案，XRT 功耗模式 Default。本轮没有连续采集频率和功耗。Stage1 每项为四 tile、16 条曲线，初次对拍后采 5 批暖态完整主循环。三个梅森输入取 `B1=7`，推进 8 位，按每段 4 位对拍。512 位合数 `65537·(2^495−31)` 取 `B1=19`，推进 27 位，按每段最多 8 位对拍。四种格式在合数上都检出因子 65,537，对应 sigma `20261203` 和 `20261211`。NTT 计时含主机打包、提交、回读、重建及模数约简。CIOS 取分段同步主循环，含段间回装。两者均排除初始化、JIT、CPU 验算及末端 GCD。[运行环境](../../data/experiments/xdna2_param3_ntt_20261210/environment.log) · [源码身份](../../data/experiments/xdna2_param3_ntt_20261210/final-identity.json) · [原始样本](../../data/experiments/xdna2_param3_ntt_20261210/) · [主循环汇总](../../data/benchmarks/xdna2_param3_ntt_20261210/stage1.csv)

| 模数位宽 | NTT 点数 | 16 位双模，ms/批 | 31 位标量，ms/批 | 32 位 SIMD，ms/批 | CIOS，ms/批 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 32 | 100.66 | 54.28 | 43.37 | 1.74 |
| 512 | 128 | 382.59 | 260.98 | 206.98 | 18.19 |
| 1,009 | 256 | 169.44 | 163.09 | 97.94 | 15.12 |
| 2,003 | 512 | 253.16 | 270.75 | 193.22 | 52.79 |

以上为 p50，不同 `B1` 的整批时间只用于同一行比较。512 位行的 32 位 SIMD 样本范围为 185.06–579.53 ms，波动保留于原始记录。补充的 512 点单域卷积使用四 tile、32 对输入、5 次暖机和 12 个正式样本。模 12,289 的 16 位 SIMD 为 1.14 ms/批。模 2,013,265,921 的 32 位 SIMD 和标量分别为 1.04 和 4.75 ms/批。同素数、同变换长度下使用 SIMD 把卷积时间降到约 22%。16 位单域和 32 位 SIMD 的两组样本范围重叠。[单域卷积汇总](../../data/benchmarks/xdna2_param3_ntt_20261210/field.csv)

32 位 SIMD 在四档线性 NTT 主循环中均取得最低 p50。在 2,003 位上，32 位 SIMD 每批的同步提交、打包、回读及重建分别按各段样本取中位数，约为 47.89、49.35 和 94.19 ms。回读及重建包括 carry 和梅森折叠。各段中位数独立计算，整批按单次墙钟另取中位数。现有 CIOS 在这档仍约快 3.66 倍。2,048 点 32 位 SIMD 的两 lane 驻留布局另用尾批核对正、逆和卷积。

### 16k 位加权主循环

Ryzen AI 9 HX 370、Windows 平衡电源、XRT Default，未采集连续功耗。所有曲线从 `sigma=20261203` 开始。以初始 `P,2P` 推进完整的 `lcm(1,…,B1)`，最高位已经反映在起始状态中。`B1=19` 实际推进 27 位，按 8、8、8、3 位逐段对拍。`B1=64` 推进 89 位，按五段 16 位和末段 9 位对拍。随后计时运行完整主循环，包含全部位的打包、NPU 同步提交和搬运、回读、CRT、进位、约简与点状态更新。排除曲线构造、标量准备、JIT、对拍及末点 GCD。按性能文档的口径，`iter/s = Σ(有效曲线数 × 实际推进位数) / Σ(主循环秒数)`，一个 iter 是一条曲线的一次 ladder 位更新。[计时口径](../performance/STAGE1.md#样本与计时) · [运行环境](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/environment.log) · [源码指纹](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/identity.json) · [设备二进制指纹](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/xclbin-sha256.csv)

| 梅森指数 | `B1` | 方案 | tile | 曲线 | 样本 | 整批 p50 | 主循环 iter/s |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 19 | `crt768` | 1 | 16 | 5 | 2.922 s | 147.80 |
| 16,384 | 19 | `crt768` | 4 | 16 | 5 | 1.686 s | 261.52 |
| 16,384 | 19 | `crt768-separate` | 4 | 16 | 5 | 1.624 s | 270.68 |
| 16,384 | 19 | `crt768` | 4 | 32 | 5 | 2.963 s | 292.59 |
| 16,383 | 19 | `crt768` | 4 | 16 | 3 | 1.631 s | 266.61 |
| 16,384 | 64 | `crt768` | 4 | 16 | 3 | 5.234 s | 269.51 |
| 16,384 | 64 | `crt768-separate` | 4 | 16 | 3 | 5.145 s | 275.67 |

相同 16 条曲线下，从 1 tile 到 4 tile，融合吞吐提升 1.77 倍。4 tile、16 曲线时，融合把每位同步提交数从 8 次减到 6 次，整批吞吐比同配置分开归约低 2.2%–3.4%。`B1=19` 融合批的主机重建分段 p50 为 736.6 ms，同步提交 p50 为 677.6 ms。独立的分段中位数用于定位开销。CSV 同时记录两轮整批样本范围、分段 p50 和实际曲线位吞吐。[原始日志](../../data/experiments/xdna2_param3_crt768_20261210/) · [两轮性能 CSV](../../data/benchmarks/xdna2_param3_crt768_20261210/stage1.csv)

16,384 位、`B1=19`、16 条曲线的融合和分开归约均逐项核对了 256 个段末坐标分量、16 个末点 GCD 及对应的 16 个非平凡因子。起始曲线的 GCD 为 `0x280fffffd7f`，与 CPU 一致并整除 `2^16384−1`。32 条曲线的融合批次核对 512 个坐标分量和 32 个 GCD。`B1=64` 两条路径各核对 384 个坐标分量、16 个 GCD 及 16 个非平凡因子。另用 7 条曲线覆盖填充尾部、混合卷积 SIMD 组及负交叉积。[B1=19 融合日志](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/m16384-t4-c16-fused.log) · [B1=64 融合日志](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/m16384-t4-c16-b64-fused.log) · [7 条曲线检查](../../data/experiments/xdna2_param3_crt768_20261210/shared-squares/16k-smoke.log)

## NPU 周期标定与片上 CRT

### 标定方法

单 tile 标定覆盖同尺寸复制、完整 `uint32×uint32` 乘积、768 点正变换、逆变换、卷积和四路融合。乘法将 64 位结果的高、低 32 位异或写出，CPU 逐项核对。对每种批量，先用无 trace 的图采集同步提交墙钟，再用带标记的图读取 AIE `event0/event1` 间的周期。trace 同时获取 DMA 端口事件以形成完整数据包。解析只接受顺序正确的完整区间，同时保留完整区间数和已执行 worker 次数供检查。[标定入口](../../tools/RyzenAI/iron_crt768_profile.py) · [IRON 硬件 trace](https://xilinx.github.io/mlir-aie/latest/programming_guide/section-4/section-4b/) · [原始 trace](../../data/experiments/xdna2_crt768_resident_20261210/profile-final/)

以下为单 tile、模 1,509,359,617、批量 16 的单次 worker 调用周期中位数。复制和乘法每次处理 3,072 个元素。正逆变换与卷积每次处理四条序列，四路融合每次处理两条曲线。紧凑布局在每层仍有足够独立蝶形时沿相邻系数装载，使用 `4 曲线 × 2 蝶形` 或 `2 曲线 × 4 蝶形` 填满 8 元素向量。小层保留原有布局。每个对照采集 9 个墙钟样本和 3–8 个完整 worker 周期区间。

| 内核 | 原布局，cycles | 紧凑布局，cycles | 紧凑布局降幅 |
| --- | ---: | ---: | ---: |
| 同尺寸复制 | 1,538 | | |
| 32×32 乘法及高低字折叠 | 6,531 | | |
| 768 点正变换 | 373,356 | 224,825 | 39.8% |
| 768 点逆变换 | 438,667 | 299,249 | 31.8% |
| 768 点卷积 | 1,225,478 | 794,126 | 35.2% |
| 768 点四路融合 | 3,021,868 | 1,842,984 | 39.0% |

乘法标定折合 0.470 个完整乘积/周期，约为 16 个/周期预算的 2.94%，包含输入加载和输出存储。批量 16 的回环同步提交 p50 为 0.462 ms。0.462 ms 是主机墙钟，表中周期来自核内事件，便于分别追踪固定提交和计算开销。[两种布局周期原始记录](../../data/experiments/xdna2_crt768_resident_20261210/) · [标定汇总](../../data/benchmarks/xdna2_crt768_resident_20261210/profile.csv)

### 片上重建图

`--format crt768-device-crt` 为每个 NPU 列分配三个 worker。两个 worker 并行计算两个素数域，居中的 worker 接收两条片上 FIFO，计算逆权、精确 CRT、有符号循环进位和规范化。去权表按 digit 宽度周期生成。16,384 位时只需要三个逆权值。重建 worker 检查每个系数的允许范围，并在结果的状态字中记录错误。尾批必须全零。每列的 DDR 切片按轮次连续，主机按原曲线顺序重排输出。

图对三批分别做一次同步提交，每位共三次。主机仍生成加权输入并在批次间更新 `X:Z`，NPU 返还规范整数。片上 CRT 路径对应的 PARAM3 标量为 `a24=σ·2^(−32) mod M`。设 `T=σE`，主机用 `floor(T/2^32) + (T mod 2^32)·2^(p−32)` 折叠，再规范化，省掉一次加权 NTT 模乘。每列可同时容纳两条四路融合曲线或四个通用卷积。命令的 `--tiles 4/8/16/32` 表示预留的分区，分别有 `3/6/12/24` 个 worker。[分列与 FIFO](../../tools/RyzenAI/iron_crt768_resident.py) · [CRT 和循环进位](../../tools/RyzenAI/iron_crt768_reconstruct.cc) · [PARAM3 小乘数](../../tools/RyzenAI/iron_param3_ntt.py)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_crt768_profile.py --output data/experiments/crt768-profile
python -B .\tools\RyzenAI\iron_crt768_profile.py --dense --operations forward inverse convolution fused_ladder --batches 16 --output data/experiments/crt768-dense
python -B .\tools\RyzenAI\iron_weighted16k.py --device-crt --mersenne 16384 --tiles 4 --batch 7
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-device-crt --mersenne 16384 --tiles 16 --curves 32 --b1 19 --segment-bits 8 --samples 5
```

### 片上图的完整 Stage1 实测

测试采用与上文相同的 HX 370、Windows 平衡方案、XRT Default 和起始 sigma。用带紧凑蝶形和 PARAM3 小乘数的图，按完整主循环累计曲线位吞吐。每个组合先完整对拍一轮，再进行计时。

| 梅森指数 | `B1` | 预留 tile / active worker | 曲线数 | 样本 | 整批 p50 | 主循环 iter/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 19 | 4 / 3 | 16 | 5 | 1.801 s | 239.79 |
| 16,384 | 19 | 8 / 6 | 32 | 5 | 2.136 s | 401.16 |
| 16,384 | 19 | 16 / 12 | 32 | 5 | 1.310 s | 658.49 |
| 16,384 | 19 | 32 / 24 | 32 | 5 | 0.963 s | 878.27 |
| 16,384 | 19 | 32 / 24 | 64 | 5 | 1.930 s | 899.22 |
| 16,384 | 64 | 32 / 24 | 32 | 3 | 3.284 s | 866.57 |
| 16,383 | 7 | 16 / 12 | 17 | 3 | 0.272 s | 499.25 |

16,384 位、32 条曲线、`B1=64` 的完整运行推进 89 位，逐段核对了 768 个坐标分量、32 个末点 GCD 及对应因子。16,383 位和 17 条曲线覆盖非整齐 digit 周期和多列尾批。4 tile、7 条曲线核对 112 个四路边界输出，覆盖负交叉积及规范零。32 条曲线、32 tile 的 `B1=19` 样本中，主机打包、同步提交和主机输出解码的分段 p50 分别为 329.89、536.23、48.23 ms。第三项只含规范输出的回读和解码，片上重建成本已进入同步提交段。[分段样本和初始片上图对照](../../data/benchmarks/xdna2_crt768_resident_20261210/stage1.csv) · [源码指纹](../../data/experiments/xdna2_crt768_resident_20261210/packed-graph/identity.json) · [本机配置](../../data/experiments/xdna2_crt768_resident_20261210/packed-graph/environment.log)

在同轮 4 tile、16 条曲线对照中，主机 CRT 路径为 263.66 iter/s，片上 CRT 路径为 239.79 iter/s。前者的 4 个 worker 都参与单域 NTT，后者在每列分配 2 个 NTT worker 和 1 个重建 worker。片上图从 2 列增至 8 列时，同一批 32 条曲线的吞吐从 401.16 增至 878.27 iter/s。

## 16,384 位单列段驻留

`--format crt768-segment` 把完整的 8 或 16 位梯形段放进一次提交。列内的物理行 2 和 4 分别执行两个素数域的 NTT，行 3 做有符号 CRT、进位和规范化，行 5 持有两组 `X:Z`，负责加权打包、PARAM3 小乘数和位间更新。重建 tile 从两侧计算 tile 的邻接 SRAM 读取系数。状态 tile 与行 4 共享第二域的输入 FIFO，本地只有两路 MM2S 要配置，分别送第一域和回写段末状态。[IRON 图](../../tools/RyzenAI/iron_crt768_segment.py) · [tile 点状态及加权打包](../../tools/RyzenAI/iron_crt768_segment.cc)

每条曲线每位在图内依次走三个阶段。首阶段融合 `AA`、`BB` 与交叉积和、差。第二阶段一次计算两路加点平方和倍点的 `X=AA·BB`。第三阶段计算倍点的 `Z=E·(BB+a24·E)`，状态 tile 按当前 scalar bit 写回两组点。段头传入 sigma、打包的 scalar bits 和四个规范坐标，段尾返回四个规范坐标及 CRT 状态字。位间中间量经片上 FIFO 交接。主机在两块 XRT 缓冲之间交替提交，只改下一段 bitmask。尾段的图按实际位数执行。

当前布局每列每轮一条曲线，支持完整梅森模数 `2^16384−1`。段边界单向每曲线 DMA 正好是 `2,064×4=8,256` 字节，含对齐和状态字。原路径每曲线每位上传两域共 24 个 768 点系数平面，回读八个 516 字规范结果，共 90,240 字节。驻留图每个完整 8 位或 16 位段摊销为 2,064 或 1,032 字节/曲线位，分别缩小 43.7 和 87.4 倍。计数以 shim 的有效载荷为边界，列内 FIFO 流量另外计算。[原逐位提交图](../../tools/RyzenAI/iron_crt768_resident.py) · [主循环入口](../../tools/RyzenAI/iron_param3_ntt.py)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-segment --mersenne 16384 --b1 64 --segment-bits 8 --tiles 4 --curves 16 --samples 3
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-segment --mersenne 16384 --b1 64 --segment-bits 16 --tiles 4 --curves 16 --samples 3
```

### 完整主循环配对

Ryzen AI 9 HX 370、Windows 平衡方案、XRT Default。同批 16 条曲线从 `sigma=20261203` 开始，`B1=64` 共推进 89 位。每种配置先在 NPU 上跑完整段检查，再采三个完整主循环样本。计时包含每段处理与同步提交，排除初始状态构造、JIT、CPU 对拍及末点 GCD。吞吐为所有样本累计曲线位数除以累计主循环墙钟。

| 段配置 | 原逐位图 iter/s | 段驻留图 iter/s | 段驻留 p50 | 原图 / 驻留提交数 | 原图 / 驻留 Shim 有效载荷 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 位，尾段 1 位 | 254.49 | 174.40 | 8.165 s | 267 / 12 | 122.55 / 3.02 MiB |
| 16 位，尾段 9 位 | 253.12 | 174.61 | 8.156 s | 267 / 6 | 122.55 / 1.51 MiB |

8 位段检查 768 个段末坐标分量，16 位段检查 384 个，均覆盖两组 `X:Z`。两种段长的末点 GCD 和 16 个非平凡因子逐项一致，首条曲线的因子为 `0xbe86a46458a16b9ae8d7f`。另用接近 32 位上限的 sigma 及坐标和恰好等于模数的输入对拍，核对乘法高字和循环折叠。16 位段的整批 Shim 字节数降约 81 倍，完整循环吞吐约为原图的 69%。当前每次片上计算只装一条曲线，后续需要区分 NTT 的单曲线工作量、状态 worker 的权重计算和列内 FIFO 等待各占多少。[环境及源码指纹](../../data/experiments/xdna2_crt768_segment_20261210/baseline/) · [跑分汇总](../../data/benchmarks/xdna2_crt768_segment_20261210/stage1.csv) · [循环进位边界](../../data/experiments/xdna2_crt768_segment_20261210/edge_coordinates.log)

## 共享操作数和双槽驻留

`crt768-segment-common` 将同一批未加权的 32 位 limb 通过一个广播 FIFO 交给两个素数域。两个域各自读取输入，写入已分配的结果平面，再在该平面完成 NTT 和逐点运算。每阶段每曲线由状态 worker 产生的有效载荷从两份 768 点域数组减为一份 512 字 limb 数组，即每曲线位从 72 KiB 降到 24 KiB。广播会将同一生产端的数据复制到不同消费端。生产端字节数和各链路的累计字节数分别计量。

`--segment-slots 2` 在每列每次处理两条曲线，NTT 使用系数优先的双 lane 布局，段初和段末保持每曲线一组规范 limb。两槽把求值域安排在行 2、3，CRT 放在行 4，状态放在行 5。CRT 输出池分配在行 4，使状态 worker 能通过邻接 SRAM 读取。主机将输入划分为每列的完整槽组，在末尾补零并检查填充槽。段尾每曲线的 shim 数据量与单槽图一致。[多列图](../../tools/RyzenAI/iron_crt768_segment.py) · [IRON 广播](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-2/section-2b/02_Broadcast/)

### Worker 周期与锁等待

8 位段逐个 worker 采集 AIE 的 `event0/event1` 和 `LOCK_STALL`。计算周期求各算子括号之和，等待只统计首个括号开始到末个完整括号结束之间的锁 stall。每行来自一条独立 trace，整批墙钟由端到端计时测量。双槽状态 worker 记录到 32/33 对括号，最后的 trace 数据包不完整。

| Worker | 原单槽计算 / 锁等待，百万周期 | 共享双槽计算 / 锁等待，百万周期 |
| --- | ---: | ---: |
| 第一素数域 | 33.18 / 30.60 | 41.74 / 46.95 |
| 第二素数域 | 33.18 / 30.60 | 41.74 / 46.95 |
| CRT | 22.90 / 39.35 | 45.61 / 41.48 |
| 状态 | 8.42 / 56.15 | 2.05 / 85.87 |

双槽完成的曲线位是单槽的两倍。状态 worker 移出加权后的核内工作大幅缩短，CRT 的每曲线位成本基本持平。域 worker 和 CRT worker 均有大量锁等待。[标定入口](../../tools/RyzenAI/iron_crt768_segment_profile.py) · [原单槽 trace](../../data/experiments/xdna2_crt768_followup_20261210/original-trace/) · [共享双槽 trace](../../data/experiments/xdna2_crt768_followup_20261210/common-trace/)

### 向量 CRT 和 Good–Thomas 768 点

- `vector-crt` 对 8 个系数并行求逆权和 Garner 重建，保存 64 位系数的高、低字。中心化、范围检查、有符号循环进位依照原顺序处理。每组三个 22/21/21 位 digit 直接输出两个 32 位字。
- `good-thomas` 把自然序下标 `n` 映射到 `n≡256·arm+3·column (mod 768)`，在加权读入时直接置换，以 3 点和 256 点子变换消掉原有跨臂旋转。CRT 用逆映射逐系数重建。
- `good-thomas-vector-crt` 在各域逆变换后恢复自然序，使 CRT worker 能连续读入向量。逆变换的长度缩放和乘积的 Montgomery 修正合入 CRT 逆权表，省掉逆向末尾逐系数缩放。域 worker 的临时系数平面用于恢复自然序。

三条候选沿用同一组 CRT 素数、已检查的权重和 64 位系数界。共享双槽的标准图保留为配对基线。[NTT 变换和置换](../../tools/RyzenAI/iron_ntt12289.cc) · [向量 CRT、归一化和进位](../../tools/RyzenAI/iron_crt768_reconstruct.cc)

### 多列与内核配对

本机 HX 370、Windows 平衡方案、XRT Default。完整 `2^16384−1`，`B1=19` 共推进 27 位，按 8 位分段，起始 sigma 为 20,261,203。跑完一轮 CPU 对拍后采三个完整主循环样本。吞吐用累计有效曲线位除以累计主循环墙钟。

共享双槽标准图在相同 32 曲线下，2、4、8 列测得 502.24、1,000.65、1,974.15 iter/s。8 列扩到 64 条曲线为 1,995.28 iter/s。4 列、17 条曲线会补齐到 24 槽，已逐段核对规范坐标和填充零。下表为最终源码下重测的内核配对。

| 配置 | 单列 16 曲线 iter/s | 八列 64 曲线 iter/s |
| --- | ---: | ---: |
| 双槽标准核 | 250.97 | 1,994.54 |
| 向量 CRT | 427.92 | 3,385.58 |
| Good–Thomas | 269.04 | 2,137.08 |
| Good–Thomas 加向量 CRT、合并逆向缩放 | 499.35 | 3,940.98 |

同一八列输入上，向量 CRT 单独提高约 69.7%，Good–Thomas 单独提高约 7.1%，合并配置提高约 97.6%。八列、64 曲线的组合版每个样本中有四次段提交，p50 为 438.35 ms。写回仍以段边界为单位，每段仅交换两组规范坐标及头部。测量采样点与编译源码身份均保留。[完整 CSV](../../data/benchmarks/xdna2_crt768_followup_20261210/stage1.csv) · [最终源码指纹](../../data/experiments/xdna2_crt768_followup_20261210/kernels-final/identity.json) · [本机配置](../../data/experiments/xdna2_crt768_followup_20261210/kernels-final/environment.log)

`B1=64` 的 89 位完整运行取 16 位段，八列、32 曲线为 **3,965.34 iter/s**，整批 p50 为 718.25 ms。逐项核对 768 个段末坐标分量、32 个 GCD 和 32 个非平凡因子。独立的高 sigma 检查使用 4 列、17 曲线，起始值 4,294,967,279，最后一条曲线的 sigma 是 32 位无符号上限。补齐到 24 槽后对拍 136 个坐标分量和 17 个末点 GCD。[89 位运行日志](../../data/experiments/xdna2_crt768_followup_20261210/kernels-final/good-thomas-vector-crt-t32-c32-b64-s16-sigma20261203.log) · [高 sigma 尾批](../../data/experiments/xdna2_crt768_followup_20261210/kernels-final/good-thomas-vector-crt-t16-c17-b19-s16-sigma4294967279.log)

合并配置的两槽 8 位 trace 中，每个 NTT worker 的计算从 41.74 降至 34.71 百万周期，CRT 从 45.61 降至 8.61 百万周期，分别下降约 16.8% 和 81.1%。第一素数域在 45.24 百万周期的记录窗口内计算占 76.7%，其余约 10.53 百万周期主要为锁等待。[合并配置 trace](../../data/experiments/xdna2_crt768_followup_20261210/combined-trace/) · [周期汇总](../../data/benchmarks/xdna2_crt768_followup_20261210/worker_cycles.csv)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-segment-common --segment-slots 2 --segment-kernel good-thomas-vector-crt --mersenne 16384 --b1 64 --segment-bits 16 --tiles 32 --curves 32 --samples 3
```

## 768 点域内优化

对双槽 8 位段，用 `event0/event1` 分开标定同一个域的加权、正变换、逐点乘、逆变换和恢复自然序。Good–Thomas 加向量 CRT 基线累计约 3,471 万计算周期，其中正逆变换 2,239 万周期（64.5%），加权 851 万周期（24.5%），逐点乘 287 万周期（8.3%），恢复自然序 42 万周期（1.2%）。各区间在独立 trace 中采集，每项均有 24 个完整相位并核对段末状态。[基线 trace](../../data/experiments/xdna2_crt768_radix4_20261210/baseline-trace/) · [AIE event 标定](https://xilinx.github.io/mlir-aie/dev/programming_guide/section-4/section-4b/)

`--segment-ntt` 在 `good-thomas-vector-crt` 图内选择变换和加权算式。所有配置复用原有双槽帧、两个素数域、域外向量 CRT 和主机入口。

- `radix4` 每个 256 点平面用四次 radix-4 pass，保留原来两层 radix-2 DIF/DIT 的频谱顺序。两层合并消除中间写回，提前按连续蝶形和 lane 排列旋转表，避免热循环逐 lane 组装。末层单位旋转直接略过。
- `vector-weight` 沿 Good–Thomas 的输出列读取并拆分 22/21/21 位 digit，以 8 元素向量做 Montgomery 加权。每个发生环绕的旋转平面只在跨边界的组使用短标量循环，组内符号和位置与先前标量打包一致。
- `radix4-vector-weight-dense` 合并以上两项，并把 radix-3 和逐点乘填满 8 元素向量。前者的域旋转在 Good–Thomas 下已吸收到置换中，三个系数平面可连续读写。[实现](../../tools/RyzenAI/iron_ntt12289.cc) · [AIE 向量重排与对齐](https://download.amd.com/docnav/aiengine/xilinx2026_2/aiengine_api/aie_api/doc/group__group__memory.html)

### 完整 Stage1 吞吐

设备为 Ryzen AI 9 HX 370（Strix），Windows 平衡计划，XRT 2.21.0，NPU 功耗模式为 Default。使用完整的 `2^16384−1` 和起始 sigma 20,261,203。`B1=19` 的梯形共 27 位，每次提交最多推进 8 位。每个配置先逐段对拍 CPU，再采 3 个完整主循环。吞吐以累计有效曲线位除以累计墙钟。计时包含段间交换、DMA 同步和提交，排除 JIT、初始曲线构造、CPU 对拍及末点 GCD。实验未采集功耗读数。[设备和驱动](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/environment.log) · [源码指纹](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/identity.json)

| `--segment-ntt` | 单列 16 曲线 iter/s | 八列 64 曲线 iter/s | 八列 p50 |
| --- | ---: | ---: | ---: |
| `standard` | 499.10 | 3,921.98 | 439.96 ms |
| `radix4` | 646.52 | 5,070.91 | 341.28 ms |
| `vector-weight` | 579.93 | 4,572.02 | 377.80 ms |
| `radix4-vector-weight` | 805.58 | 6,307.78 | 273.73 ms |
| `radix4-vector-weight-dense` | **989.05** | **7,668.44** | **225.08 ms** |

八列测试中，radix-4 和向量加权各自提高 29.3% 和 16.6%。在两项组合的基础上，填满 radix-3 和逐点乘的向量再提高 21.6%，整体吞吐约为基线的 1.96 倍。八列配置逐一对拍 1,024 个段末坐标分量、64 个 GCD 和 64 个非平凡因子。每个样本提交 4 次，所有配置的 Shim 有效载荷均为 4,227,072 字节。[批量汇总 CSV](../../data/benchmarks/xdna2_crt768_radix4_20261210/stage1.csv) · [原始日志](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/)

`B1=64` 时改为八列、32 条曲线和六次提交，共 89 位，每段最多推进 16 位。三次测量中，基线为 3,959.26 iter/s，p50 为 718.65 ms。组合版达到 **7,799.96 iter/s**，p50 为 **365.10 ms**，吞吐提高 **97.0%**。每样本的段边界有效载荷为 3,170,304 字节。两条路径均逐项核对 768 个段末坐标分量、32 个末点 GCD 和 32 个非平凡因子，其中首条曲线的因子为 `0xbe86a46458a16b9ae8d7f`。[89 位基线](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/standard-t32-c32-b64-s16-slots2-sigma20261203.log) · [89 位组合版](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/radix4-vector-weight-dense-t32-c32-b64-s16-slots2-sigma20261203.log)

另测一个槽的单列三曲线图，以及四列十七条曲线从 sigma 4,294,967,279 推进到 `UINT32_MAX` 的双槽尾批。高 sigma 批补齐至 24 槽，非有效槽也逐段校验。两项分别对拍 48 和 136 个段末坐标分量、3 和 17 个末点 GCD，并核对各自的非平凡因子。[单槽日志](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/radix4-vector-weight-dense-t4-c3-b19-s8-slots1-sigma20261203.log) · [双槽尾批日志](../../data/experiments/xdna2_crt768_radix4_20261210/matrix/radix4-vector-weight-dense-t16-c17-b19-s16-slots2-sigma4294967279.log)

兼容性回归覆盖 `crt768-device-crt` 在 `2^16383−1` 上的 7 条曲线，以及模 1,509,359,617 的独立 768 点正变换、逆变换和卷积。前者对拍 56 个坐标分量、7 个末点 GCD 和 5 个非平凡因子。后三项各与 CPU 参考比较 5,376 个系数。[逐位 Stage1](../../data/experiments/xdna2_crt768_radix4_20261210/legacy-stage1.log) · [独立变换](../../data/experiments/xdna2_crt768_radix4_20261210/legacy-ntt.log)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-segment-common --segment-slots 2 --segment-kernel good-thomas-vector-crt --segment-ntt radix4-vector-weight-dense --mersenne 16384 --b1 64 --segment-bits 16 --tiles 32 --curves 32 --samples 3
```

### 域内阶段配对

同一个第一素数域 worker 在双槽 8 位段内推进 16 个曲线位。每个配置在一次运行里记录五组区域，五个配置均完整采集到 120 组 `event0/event1`，并核对 trace 运行的段末坐标。下表是每个梯形位的双槽合计，跨三个相位求和后除以 8 位。运行 trace 时的周期与上表的不带 trace 墙钟分开计量。[阶段 CSV](../../data/benchmarks/xdna2_crt768_radix4_20261210/regions.csv) · [记录入口](../../tools/RyzenAI/iron_crt768_segment_profile.py)

| 配置 | 加权 | 正变换 | 点乘 | 逆变换 | 自然序 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `standard` | 1,063,138 | 1,532,096 | 364,059 | 1,336,225 | 53,060 | 4,348,578 |
| `radix4` | 1,065,697 | 832,529 | 361,737 | 673,713 | 53,057 | 2,986,733 |
| `vector-weight` | 210,135 | 1,532,123 | 364,059 | 1,336,225 | 53,057 | 3,495,599 |
| `radix4-vector-weight` | 210,148 | 832,811 | 358,668 | 677,425 | 53,057 | 2,132,109 |
| `radix4-vector-weight-dense` | 210,148 | 625,415 | 84,879 | 510,369 | 53,057 | **1,483,868** |

仅换 radix-4 将正逆变换合计周期削减 47.5%。向量加权将该阶段周期削减 80.2%。组合版每个域的计算从约 217 万降到约 74.2 万周期/曲线位，其中正逆变换仍占 76.5%。自然序恢复占约 3.6%。独立采集整段的第一素数域 trace 得到 1,187 万计算周期和 1,053 万锁等待周期，锁等待约占观察跨度的 47.0%。[整段 worker trace](../../data/experiments/xdna2_crt768_radix4_20261210/trace-winner-workers/)

| Worker | 计算，百万周期 | 锁等待，百万周期 | 记录区间 |
| --- | ---: | ---: | ---: |
| 第一素数域 | 11.87 | 10.53 | 24/24 |
| 第二素数域 | 11.87 | 10.53 | 24/24 |
| CRT | 8.61 | 13.26 | 24/24 |
| 状态 | 2.05 | 20.61 | 33/33 |

每行来自各自的一次 trace。两个域并行，且各 worker 的观察窗口不同。段内三个相位以 `状态 → 域 → CRT → 状态` 交接，同一批的后续相位依赖 CRT 的规范结果。增加 FIFO 深度可供独立曲线组交错使用，同一批的位间依赖仍需保留。两个域 worker 的计算约为 74.2 万周期/曲线位，CRT 约为 53.8 万周期/曲线位。以 1.25 GHz 和八列估算，50,000 iter/s 要求每列达到约 20 万周期/曲线位；即使省去全部锁等待，按域核现有计算量的乐观上限也只有约 13,500 iter/s。

## Shoup 固定根和双组交错

`--segment-ntt radix4-vector-weight-dense-shoup` 在 radix-4 的固定旋转和 radix-3 的固定根上使用 Shoup 归约。对标准域旋转因子 `w`，表内同时存 `w` 和 `⌊w·2^32/q⌋`。用 `x` 与后者的乘积高字估计商，再用 64 位乘减求余数。对于 `0≤x,w<q<2^31`，估计商比整数真商最多小 1，因此余数落在 `[0,2q)`，一次条件减法即可规范化。加权和数据之间的点乘沿用 Montgomery 算式，CRT 的逆权缩放随之沿用原值。独立整数验证遍历两个域的全部 768 个根和每根 70 个边界与随机输入，共对拍 107,520 次乘法。[固定根实现](../../tools/RyzenAI/iron_ntt12289.cc) · [David Harvey，Faster arithmetic for number-theoretic transforms](https://arxiv.org/abs/1205.2926)

`--segment-groups 2` 在每列交错调度两组双槽帧。每组仍按三个相位更新，两组按相位交替投入同一条域和 CRT 流水线。每位结束后，A 组得到末相位结果即可提交下一位的首相位，B 组随后推进。主机按 `列数×4` 补齐曲线，按原来的曲线 ID 顺序收回两帧段末状态。在实测单列布局中，B 组的 16,512 字节状态从行 5 通过邻接 SRAM 访问，存于行 4，起始地址 `0xA600`。第一域到 CRT 经 DMA，第二域和 CRT 共享一份结果 FIFO。深度为 1 的第二域结果缓冲要等 CRT 释放，限制了域和 CRT 的重叠。[控制流与 FIFO](../../tools/RyzenAI/iron_crt768_segment.py) · [编译后的单列 SRAM 布局](../../data/experiments/xdna2_crt768_shoup_20261210/interleave-single-column-memory.mlir)

### CRT 重建与进位标定

标定用单列、双槽、起始 sigma 20,261,203，取 `B1=64` 的首 8 位。每个卷积结果平面按 8 个元素标记向量逆权和 Garner 重建，再标记同一块的有符号中心化、检查及进位，最后标记循环折叠和输出打包。一次 trace 记录 24,640 个完整区间，段末状态与 CPU 一致。每行以单条曲线推进一位统计。[原始 trace](../../data/experiments/xdna2_crt768_shoup_20261210/trace-crt/) · [采样日志](../../data/experiments/xdna2_crt768_shoup_20261210/trace-crt.log)

| 阶段 | 周期/曲线位 | 标记区间占比 |
| --- | ---: | ---: |
| 向量逆权、Garner、拆高低字 | 215,808 | 40.4% |
| 有符号中心化、边界检查、主进位链 | 262,656 | 49.2% |
| 循环折叠、打包和规范零 | 55,104 | 10.3% |

分区 trace 合计约 53.36 万周期/曲线位，独立的整核 trace 为 53.84 万周期/曲线位。细粒度标记会影响编译器排程，各项用于定位开销。这里的循环折叠包括检测规范零和回写 limb，进位链的主要成本落在前一行。

### 完整主循环配对

本机 Ryzen AI 9 HX 370，Windows 平衡电源方案，NPU 功耗模式 Default。各配置用同一完整 `2^16384−1`、32 条曲线、起始 sigma 20,261,203、`B1=64`。每批共 89 位，按 16+16+16+16+16+9 位分成六次提交。先逐段与 CPU 对拍，再采三个暖态主循环。吞吐为累计有效曲线位除以累计墙钟，包含 DMA、提交、同步与主机更新段 bitmask，排除初始化、JIT、CPU 验算及末点 GCD。实验未采集功耗读数。[环境](../../data/experiments/xdna2_crt768_shoup_20261210/matrix/environment.log) · [源码指纹](../../data/experiments/xdna2_crt768_shoup_20261210/matrix/identity.json)

| 固定根及调度 | 4 tile、单列 iter/s | 单列 p50 | 32 tile、八列 iter/s | 八列 p50 |
| --- | ---: | ---: | ---: | ---: |
| Montgomery，一组双槽 | 1,002.64 | 2,840.47 ms | 7,820.06 | 364.22 ms |
| Shoup，一组双槽 | 1,137.48 | 2,503.62 ms | 8,805.00 | 322.97 ms |
| Montgomery，两组双槽交错 | 1,106.33 | 2,574.38 ms | 8,542.58 | 333.62 ms |
| Shoup，两组双槽交错 | **1,271.86** | **2,239.43 ms** | **9,799.09** | **290.73 ms** |

八列下，Shoup 快 12.6%，单独交错快 9.2%，两项合用快 25.3%。各配置每批均交换 3,170,304 字节 Shim 有效载荷，逐项对拍 768 个段末坐标分量和 32 个末点 GCD，并核对同一组 32 个非平凡因子。首条曲线检出的因子为 `0xbe86a46458a16b9ae8d7f`。[主循环汇总 CSV](../../data/benchmarks/xdna2_crt768_shoup_20261210/stage1.csv) · [原始样本](../../data/experiments/xdna2_crt768_shoup_20261210/matrix/)

另外用八列交错图验证 31 条曲线补到 32 槽，起始 sigma 为 4,294,967,265，末条达到 `UINT32_MAX`。沿用 `B1=64`，改为每段最多 8 位，覆盖 1 位尾段。1,488 个坐标分量、31 个末点 GCD 及其因子均通过，补齐槽为零。单槽 Shoup 的 3 曲线、`B1=7` 测试同样覆盖 1 位尾段，对拍 24 个坐标分量和 3 个末点 GCD。[八列尾批日志](../../data/experiments/xdna2_crt768_shoup_20261210/edge-eight-cols.log) · [单槽日志](../../data/experiments/xdna2_crt768_shoup_20261210/edge-one-slot.log)

```powershell
. 'D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1'
python -B .\tools\RyzenAI\iron_param3_ntt.py --format crt768-segment-common --segment-slots 2 --segment-groups 2 --segment-kernel good-thomas-vector-crt --segment-ntt radix4-vector-weight-dense-shoup --mersenne 16384 --b1 64 --segment-bits 16 --tiles 32 --curves 32 --samples 3
python -B .\tools\RyzenAI\iron_crt768_segment_profile.py --steps 8 --common --slots 2 --kernel good-thomas-vector-crt --ntt radix4-vector-weight-dense --workers crt --regions whole crt-breakdown --output data/experiments/xdna2_crt768_crt_trace
```

### 域核和交错周期

用相同 sigma 和 `B1=64` 的首 8 位标定第一素数域，并按有效曲线位归一化。每个配置均对拍段末状态。单组包含 16 个曲线位，双组包含 32 个。计算和锁等待取整核 trace，正逆变换取分区 trace。各配置的整核与分区标记全部采齐。[域核周期 CSV](../../data/benchmarks/xdna2_crt768_shoup_20261210/domain-cycles.csv) · [CRT 周期 CSV](../../data/benchmarks/xdna2_crt768_shoup_20261210/crt-cycles.csv)

| 固定根及调度 | 域核计算周期/曲线位 | 其中正逆变换 | 锁等待周期/曲线位 |
| --- | ---: | ---: | ---: |
| Montgomery，单组 | 741,942 | 567,892 | 657,889 |
| Shoup，单组 | 575,743 | 401,438 | 657,890 |
| Montgomery，双组交错 | 741,942 | 567,892 | 530,461 |
| Shoup，双组交错 | 575,743 | 401,438 | 530,460 |

Shoup 将正逆变换周期削减 29.3%，单个域的核内周期下降 22.4%。双组交错使第一素数域每曲线位锁等待下降 19.4%。第二域计算与第一域基本相同。两组交错时 CRT 仍需约 53.84 万计算周期/曲线位，状态 worker 约需 12.96 万。各 worker 的 trace 观察窗口有重叠。[双组 q1、CRT、状态 trace](../../data/experiments/xdna2_crt768_shoup_20261210/trace-interleave-other-workers.log)

当前整批吞吐距 50,000 iter/s 约 5.1 倍。按 1.25 GHz、八列、完全隐藏等待估算，现有域核的计算量对应约 17,400 iter/s，CRT 也高于 20 万周期/曲线位的目标预算。下一项 CRT 实验可优先验证分块进位，在每块内部独立形成局部结果，随后合并块间进位和首尾折叠。需要覆盖有符号交叉项、全宽进借位和全 1 规范零。域核侧可针对剩余的短跨度蝶形和旋转表加载做配对测试。
