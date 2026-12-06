# CUDA 双模 NTT 原型验证

加权 Stage1 的 $2143469569$＋$3984986113$ 原型在同形状的 2048 点对照中获益。RTX 4070 Ti 的 Edwards 第一层四路融合耗时下降 15.7%–16.6%。普通线性卷积中，KoalaBear＋Teddy Bear 在 26,000 bit 使用 2048 点，BabyBear＋KoalaBear 使用 4096 点。素数分解、加权根和选长公式见 [模素数参考](../architecture/NTT_PRIME_SELECTION.md)。

## 原型与正确性

设备端打包将两个域的残数放在同一个 8 字节频点内，模乘使用 32 位 Montgomery 表示。第二个素数超过 $2^{31}$，规范加法处理回绕，乘法使用减法形式的 Montgomery 归约。逆变换后在同一个 CTA 内去权、CRT、汇集 limb、处理回卷并写出规范结果。二次幂变换比较共享内存 radix-2、warp 尾部和 radix-4。短混合长度使用基域 radix-3。普通线性卷积复用 CRT 和蝶形，按无符号系数界选择固定 digit 位宽，进位后写出完整整数乘积。

Goldilocks 对照调用仓库的 warp/radix-4 tile，两边共用探针的 Graph、limb 汇集和最终进位。公共权表头提供与域无关的 digit、limb 和回卷几何，Goldilocks 在同一几何上构造权表。 [设备算术](../../src/cuda/stage1/ntt/crt32.cuh) · [共用几何](../../src/cuda/stage1/ntt/weighted.cuh) · [探针](../../tools/test/weighted_crt_probe.cu)

截至 2026-12-04，两张设备各通过 1,080 路 GMP 对拍，覆盖 5,000–50,000 bit、256–4096 点、384 和 1536 点混合长度，以及稠密、近模数、零和小整数输入。加权路径核对普通模乘和 Edwards 的 $2XY$、$X^2+Y^2-2Z^2$、$X^2+Y^2$、$X^2-Y^2$。线性路径核对完整整数乘积。三个负例分别检查融合系数超界、digit 宽度超界和线性填充不足。$1\times2$ 回归覆盖早期普通模乘逆变换入口的错误。 [回归入口](../../tools/test/test_weighted_crt_probe.py)

常规权限的 Compute Sanitizer 未能附加，改用已授权的管理员运行后，49999／2048 双模四路与 50,000／4096 KoalaBear＋Teddy Bear 线性乘积通过 memcheck。9689／384 双模四路和 50,000／4096 Goldilocks 线性乘积通过 synccheck。每档五行输入、一轮八次算子回放，均报告 0 错误。 [加权 memcheck](../../data/experiments/weighted_crt_20261204/admin_memcheck_49999_crt-radix4.log) · [加权 synccheck](../../data/experiments/weighted_crt_20261204/admin_synccheck_9689_crt-radix4.log) · [线性 memcheck](../../data/experiments/weighted_crt_20261204/admin_memcheck_50000_koala-teddy.log) · [线性 synccheck](../../data/experiments/weighted_crt_20261204/admin_synccheck_50000_gold.log)

追加回归在两卡各通过 1,197 路 GMP 核验和五个负例。管理员 memcheck 覆盖了 49,999／12288 单模四路、44,497／2048 M61 四路及 50,000／16384 BabyBear 线性乘积。管理员 synccheck 覆盖了 9,689／384 双模完整 NAF。四项均报告 0 错误。 [单模 memcheck](../../data/experiments/weighted_crt_20261204/admin_followup_memcheck_49999_q1.log) · [M61 memcheck](../../data/experiments/weighted_crt_20261204/admin_followup_memcheck_44497_m61.log) · [BabyBear memcheck](../../data/experiments/weighted_crt_20261204/admin_followup_memcheck_50000_baby.log) · [完整 NAF synccheck](../../data/experiments/weighted_crt_20261204/admin_followup_synccheck_9689_crt-radix4.log)

## 测量条件

最终矩阵使用同一探针 SHA-256 前缀 `A79DAB16CC6A`，CUDA 13.3.73、sm89、驱动 610.88。每格每种实现跑五个独立进程，按轮反转实现顺序。每次 Graph 包含 8 个算子。4070 Ti 每进程回放 160 次，4060 Laptop 回放 48 次。CUDA event 覆盖设备驻留输入的打包、正变换、逐点运算、逆变换、去权、CRT、进位和写回。建表、Graph 捕获、预热、读回和 GMP 在计时外。Edwards 行只计第一层四路组合，每次算子使用相同设备输入。完整 NAF 链、字典、曲线收尾和普通奇模数 REDC 需要另测。 [构建身份与 ptxas 输出](../../data/experiments/weighted_crt_20261204/linear_build/) · [基准入口](../../tools/bench/bench_weighted_crt.py)

整卡遥测间隔为 150 ms。功耗汇总使用利用率至少 30% 的采样点。RTX 4070 Ti 的功率上限为 285 W，加权和线性矩阵的整卡功耗中位数分别为 59.65 W（51 点）和 65.62 W（76 点），SM 时钟中位数 2610 MHz。RTX 4060 Laptop 另有 GPU 负载，采样利用率中位数 100%，SM 时钟中位数 1500 MHz。两矩阵的整卡功耗中位数为 40.70 W（187 点）和 39.80 W（155 点）。4060 数字反映共享设备时的配对表现。 [4070 Ti 加权遥测](../../data/experiments/weighted_crt_20261204/weighted_final_gpu0/telemetry.csv) · [4060 Laptop 加权遥测](../../data/experiments/weighted_crt_20261204/weighted_final_gpu1_busy/telemetry.csv) · [4070 Ti 线性遥测](../../data/experiments/weighted_crt_20261204/linear_gpu0/telemetry.csv) · [4060 Laptop 线性遥测](../../data/experiments/weighted_crt_20261204/linear_gpu1_busy/telemetry.csv)

## 2048 点加权卷积

数值是每批微秒的中位数，左为 Goldilocks，右为双模 radix-4。最终矩阵两卡各核对 21,680 路输出。耗时降幅按逐轮配对的比值计算。

| 指数 | 算子 | 批量 | RTX 4070 Ti | RTX 4060 Laptop，共享设备 |
| ---: | --- | ---: | ---: | ---: |
| 44,497 | Edwards 四路 | 1 | 21.734 → 18.341 | 58.168 → 48.744 |
| 44,497 | Edwards 四路 | 216 | 140.317 → 117.121 | 940.267 → 763.493 |
| 49,999 | Edwards 四路 | 1 | 22.718 → 19.084 | 61.408 → 50.259 |
| 49,999 | Edwards 四路 | 216 | 149.430 → 125.743 | 1005.712 → 840.096 |
| 44,497 | 模乘 | 216 | 61.003 → 50.422 | 350.709 → 279.091 |
| 49,999 | 模乘 | 216 | 64.058 → 54.146 | 372.787 → 298.099 |

4070 Ti 的 216 批四路形状上，双模 radix-2 比 Goldilocks 快约 4%，单曲线略慢。末五层逐 lane 的 warp shuffle 比双模 radix-2 慢。共享内存 radix-4 在单曲线和批量都降低耗时。另测 11,213／512 点及 19,937／1024 点的 216 批，Goldilocks → 双模 radix-4 分别为 33.680 → 27.948 µs、61.202 → 52.275 µs。该轮二进制前缀 `35DEA965C47F`，GPU0 取五组独立配对、每进程 256 次 Graph 回放，活跃样本整卡功耗中位数 76.63 W（135 点）。 [最终 4070 Ti 数据](../../data/experiments/weighted_crt_20261204/weighted_final_gpu0/summary.csv) · [最终 4060 数据](../../data/experiments/weighted_crt_20261204/weighted_final_gpu1_busy/summary.csv) · [radix-2／radix-4 消融](../../data/experiments/weighted_crt_20261204/radix4_gpu0/) · [warp 尾部消融](../../data/experiments/weighted_crt_20261204/warp_gpu0/)

同一最终二进制在 4070 Ti 上对 9,689 位比较 Goldilocks 512 点和双模 384 点。单曲线由 8.311 降至 7.423 µs，216 批由 33.350 降至 24.929 µs。五组配对沿用相同计时边界和 Graph 回放数。整卡功耗中位数 43.80 W（6 点），时钟 2610 MHz。这组结果包含变换长度缩短的收益。 [混合长度样本及遥测](../../data/experiments/weighted_crt_20261204/mixed_gpu0/)

## 线性整数乘积

时延单位为 µs/批。三组对照使用同一计时与输出方式，按各自模数容量选长。表中每批 216 个独立乘积。

| 操作数位宽 | 设备 | Goldilocks | BabyBear＋KoalaBear | KoalaBear＋Teddy Bear |
| ---: | --- | ---: | ---: | ---: |
| 5,000 | RTX 4070 Ti | 14.654 | 12.223 | 12.271 |
| 5,000 | RTX 4060 Laptop，共享设备 | 79.571 | 62.960 | 63.091 |
| 26,000 | RTX 4070 Ti | 60.482 | 90.110 | 50.690 |
| 26,000 | RTX 4060 Laptop，共享设备 | 347.008 | 555.723 | 280.043 |
| 50,000 | RTX 4070 Ti | 157.094 | 136.338 | 136.648 |
| 50,000 | RTX 4060 Laptop，共享设备 | 988.040 | 833.280 | 833.096 |

26,000 bit 时，KoalaBear＋Teddy Bear 的 26 bit/digit 计划为 2048 点，BabyBear＋KoalaBear 的 25 bit/digit 计划为 4096 点。两组在 5,000 bit 同用 512 点、50,000 bit 同用 4096 点，耗时接近。26,000 bit 的 4070 Ti 单乘积结果分别为 20.178、26.884、16.999 µs。两卡线性性能矩阵共核对 19,500 路完整乘积。 [4070 Ti 线性数据](../../data/experiments/weighted_crt_20261204/linear_gpu0/summary.csv) · [4060 Laptop 线性数据](../../data/experiments/weighted_crt_20261204/linear_gpu1_busy/summary.csv)

## 单模对照

单个 30–31 位素数通过减小 digit 位宽可以精确完成 50,000 bit 乘法，代价是选长。下表是 RTX 4070 Ti、批量 216 的同设备配对时间，单位 µs/批。每格五个独立进程，每进程 80 次 Graph 回放，计时包含打包至进位写回。

| 算子 | 位宽 | 双模点数／耗时 | 单模点数／耗时 |
| --- | ---: | ---: | ---: |
| 加权四路 | 44,497 | 2048／116.829 | `q1` 6144／271.917 |
| 加权四路 | 49,999 | 2048／125.469 | `q1` 12288／802.366 |
| 加权模乘 | 49,999 | 2048／53.496 | `q1` 6144／107.760 |
| 线性乘积 | 5,000 | 512／12.338 | BabyBear 1024／15.397 |
| 线性乘积 | 26,000 | 2048／50.718 | BabyBear 8192／122.566 |
| 线性乘积 | 50,000 | 4096／137.296 | BabyBear 16384／392.914 |

表中加权双模为 $2143469569$＋$3984986113$，线性双模为 KoalaBear＋Teddy Bear。两组单模对照的探针 SHA-256 前缀为 `B4AD8DFB5441`。按 150 ms 遥测中利用率至少 30% 的样本统计，加权和线性整卡功耗中位数分别为 75.39 W（41 点）和 57.53 W（16 点），SM 时钟中位数均为 2610 MHz。 [单模加权样本](../../data/experiments/weighted_crt_20261204/single_weighted_gpu0/) · [单模线性样本](../../data/experiments/weighted_crt_20261204/single_linear_gpu0/)

M61 对照复用生产 P−1 的偶奇打包、共轭频点乘法和模约减原语。44,497／2048 四路融合在 216 批下为 198.975 µs，同轮 Goldilocks 139.772 µs、双模 116.837 µs。49,999／2048 的 M61 普通模乘为 84.320 µs，同轮 Goldilocks 64.445 µs、双模 53.708 µs。M61 在该位宽的 2048 点四路融合因系数界拒绝。5,003、9,689、11,213 和 19,937 位的同长度四路对照中，M61 也慢于双模。该轮同为 4070 Ti，二进制前缀 `BE9BC2072A1D`，五对进程各回放 100 次 Graph，整卡功耗中位数 59.75 W（50 点）、SM 时钟 2610 MHz。生产 Goldilocks＋M61 P−1 探针在拆出共享原语后重建，普通平方与乘 3 的回归通过。 [M61 样本](../../data/experiments/weighted_crt_20261204/m61_gpu0/) · [P−1 构建身份](../../data/experiments/weighted_crt_20261204/pm1_shared_m61/manifest.json)

## 完整 Edwards NAF 的中短位宽结果

原型接通 Atkin–Morain 曲线构造、窗口编码、含正负项的仿射字典、2XY 倍点、非零列混合加点和规范末点核验。Goldilocks 控制与双模采用同一原型调度，Goldilocks 变换调用生产 tile。测试固定 $B_1=256$、48 倍 LCM 标量、窗口 6 和连续 sigma 起点 26，共 367 列，其中 50 列加点。独立 GMP 使用二进制扩展点加法验证每条曲线的归一化 $X,Y$。另将双模末点映射到 Montgomery $X$，在 9,689、11,213、19,937、44,497 和 49,999 位上与 ECM-ELF 的生产 Stage1 保存点逐值一致，均为 sigma 26。 [生产保存点和二进制身份](../../data/experiments/weighted_crt_20261204/production_endpoint/)

表中数值为 µs/NAF 列/批，左为 Goldilocks，右为双模 radix-4。RTX 4070 Ti 的四组 5–20 Kbit、16 曲线样本按逐轮配对耗时下降 8.9%–10.3%。9,689 位在 384 点保住四路融合，11,213 与 19,937 位在相同长度下仍有收益。

| 位宽 | Goldilocks／双模点数 | 批量 | RTX 4070 Ti | RTX 4060 Laptop，共享设备 |
| ---: | ---: | ---: | ---: | ---: |
| 5,003 | 256／192 | 1 | 15.613 → 14.864 | — |
| 5,003 | 256／192 | 16 | 17.045 → 15.526 | 44.363 → 41.326 |
| 9,689 | 512／384 | 1 | 19.937 → 17.853 | — |
| 9,689 | 512／384 | 16 | 21.842 → 19.470 | 62.372 → 53.386 |
| 11,213 | 512／512 | 16 | 21.856 → 19.715 | 62.557 → 55.367 |
| 19,937 | 1024／1024 | 16 | 31.560 → 28.559 | 169.320 → 148.844 |
| 44,497 | 2048／2048 | 8 | 52.158 → 43.687 | 254.750 → 212.922 |
| 49,999 | 2048／2048 | 8 | 54.660 → 45.887 | 268.656 → 224.548 |

两卡使用探针 SHA-256 前缀 `2B8029A658AF`。4070 Ti 每格五对，每进程重放完整 NAF Graph 三次，共核对 820 个末点。4060 Laptop 每格三对，每进程回放两次，共核对 480 个末点。CUDA event 区间包含 Graph 内初始点重置和完整 NAF 主循环，排除主机造曲线、标量编码、字典准备、坐标归一化和 GMP 核验。按利用率至少 30% 的 150 ms 遥测汇总，4070 Ti 整卡功耗中位数 16.99 W（34 点）、SM 时钟中位数 2610 MHz。4060 Laptop 另有负载，整卡功耗中位数 44.07 W（1,408 点）、SM 时钟 1500 MHz、整体利用率中位数 100%。 [4070 Ti NAF 样本及遥测](../../data/experiments/weighted_crt_20261204/naf_mid_gpu0/) · [4060 Laptop NAF 样本及遥测](../../data/experiments/weighted_crt_20261204/naf_mid_gpu1_busy/)

原型的 16 曲线字典把正负项都驻留在频域。相同长度时两种域使用相同字典字节数。5,003 位随长度缩短从 4 MiB 降至 3 MiB，9,689 位从 8 MiB 降至 6 MiB。4070 Ti 两档的字典变换 CUDA event 中位数分别是 4.273 → 4.613 ms 和 4.624 → 4.469 ms，区间包含表项和模数偏置的前向 NTT、偏置平方。生产字典调度的内存与初始化成本还需单独测量。 [字典原始计时](../../data/experiments/weighted_crt_20261204/naf_mid_gpu0/samples.jsonl)

### RTX 4060 Laptop 空闲后复测

开测前 GPU 1 利用率为 0%，专用显存占用 0 MiB。继续使用探针 `2B8029A658AF`、驱动 610.88、$B_1=256$、NAF w6 和 sigma 26 起始，五轮配对、每进程回放三次。表中时间为每批曲线每 NAF 列的 CUDA event 中位数，耗时变化按配对比值计算。对八档共核对 820 个末点的 $X,Y$。 [开测快照](../../data/experiments/weighted_crt_20261204/idle_gpu1_before.csv) · [配对样本与遥测](../../data/experiments/weighted_crt_20261204/naf_gpu1_idle/)

| 梅森指数 | Goldilocks／双模点数 | 曲线数 | Goldilocks（µs） | 双模（µs） | 双模耗时变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5,003 | 256／192 | 1 | 23.852 | 22.159 | −7.1% |
| 5,003 | 256／192 | 16 | 26.911 | 25.041 | −7.0% |
| 9,689 | 512／384 | 1 | 31.012 | 27.627 | −11.0% |
| 9,689 | 512／384 | 16 | 37.440 | 32.401 | −13.4% |
| 11,213 | 512／512 | 16 | 37.752 | 33.791 | −10.6% |
| 19,937 | 1024／1024 | 16 | 61.871 | 54.291 | −12.3% |

5–20 Kbit 的六档结果均复现收益，单档同实现的各轮耗时跨度低于 1%。44,497 和 49,999 位短回放轮次波动较大，Goldilocks 的极值跨度分别为 93.5–169.2 µs 和 98.6–192.1 µs。用同一探针另跑三轮配对、每进程 16 次回放，两档均为 8 曲线、2048 点。44,497 位从 93.488 变为 95.501 µs，配对耗时增加 2.2%；49,999 位从 102.128 降为 91.937 µs，配对耗时降低 12.0%。两档共核对 96 个末点。利用率至少 30% 的整卡读数中位数为 4.46 W（69 点），SM 时钟中位数为 1500 MHz。较长回放仍有轮次差异，暂未建立覆盖整个 44–50 Kbit 区间的准入数据。 [16 次回放样本](../../data/experiments/weighted_crt_20261204/naf_gpu1_recheck16/)

同一探针补测如下。各算子时间为 CUDA event 的每批中位数，计时边界与前文算子矩阵相同。NVML 每 150 ms 采样，按利用率至少 30% 汇总，以下功耗为整卡读数，三轮矩阵的采样 SM 时钟中位数均为 1500 MHz。短 NAF 轮次的同口径功耗读数中位数为 3.03 W（100 点），采样会落在短回放附近的主机间隔内。

- 加权四路算子每格五对，每进程回放 128 次。216 批在 5,003、9,689、11,213、19,937 位分别降低 12.5%、27.7%、20.4%、18.3%。44,497 和 49,999 位同用 2048 点，四路算子在单曲线和 216 批降低 15.8%–18.9%，普通模乘在 216 批降低 19.5%–20.2%。活跃读数中位数 19.23 W（154 点），共核对 56,240 个输出。 [加权补测](../../data/experiments/weighted_crt_20261204/kernels_gpu1_idle/)
- 线性乘积每格五轮，每进程回放 96 次。216 批下，KoalaBear＋Teddy Bear 在 5,000、10,000、16,000、20,000、50,000 位较 Goldilocks 探针降低 14.2%–22.3%。26,000 位在 216 批为 164.120 µs，Goldilocks 为 202.927 µs，BabyBear＋KoalaBear 为 325.512 µs。单任务分别为 27.829、33.156、43.997 µs。活跃读数中位数 16.46 W（120 点），共核对 19,455 个完整乘积。 [线性补测](../../data/experiments/weighted_crt_20261204/linear_gpu1_idle/)
- 同长度 M61 对照每格三轮，每进程回放 96 次。216 批在 9,689、19,937、44,497 位测四路，49,999 位测普通模乘。M61 比 Goldilocks 多耗时 35%–79%，这四档由双模最快。活跃读数中位数 19.55 W（56 点），共核对 25,272 个输出。 [M61 补测](../../data/experiments/weighted_crt_20261204/m61_gpu1_idle/)

### RTX 4060 Laptop 的生产基线

用 ECM-ELF 0.81.2（EXE `b28dc0d4d4df`，CUDA DLL `7b8b41c000ba`）运行本地线性 0 和加权 1。固定 16 曲线、Edwards param e、sigma 起点 26、$B_1=256$、NAF w6 和 16 列／Graph，每格三个独立进程并交替反转顺序。下表采用生产 `stage1_ntt_timing` 的 `device_ms` 除以 367 列，排除准备、读回和曲线收尾。240 个保存点按各指数和 sigma 比对，$X$ 一致。利用率至少 30% 的整卡功耗中位数为 14.38 W（84 点），SM 时钟中位数为 1500 MHz。 [生产配置、日志和计时](../../data/experiments/weighted_crt_20261204/production_gpu1_idle/) · [功耗采样](../../data/experiments/weighted_crt_20261204/production_gpu1_idle.telemetry.csv)

| 梅森指数 | 线性 0 点数 | 线性 0（µs／列） | 加权 1 点数 | 加权 1（µs／列） |
| --- | ---: | ---: | ---: | ---: |
| 9,689 | 1024 | 107.499 | 512 | 64.063 |
| 19,937 | 2048 | 164.038 | 768 | 79.575 |
| 19,937 | 2048 | 164.038 | 1024 | 87.937 |

19,937 位的生产加权 768 点比 1024 点降低 9.5% 主循环时间。双模 768 点通过单乘积界，超出四路融合界。接入后的双模 1024 点应与两种 Goldilocks 计划在同一调度下比较。这张表给出生产路径和选长基线，上一节的相对收益仅适用于共用探针调度的对照。

## 8–16 Kbit 的普通奇模数 REDC

交叉点探针的后端 3 使用 KoalaBear＋Teddy Bear。它将完整卷积产物交给同一个 CGBN REDC 原语，可与生产 Goldilocks NTT＋REDC 和原生 CGBN Montgomery 乘法比较。每个实现读取相同的随机输入与模数 $2^{\mathrm{Bits}-6}-189$，每轮的输出进入下一轮。按 CUDA event 时间除以依赖链步数，单位为 µs/批。NTT 每步重算两个前向频谱，测量包含完整乘积、REDC 和写回。表列出 4070 Ti 的模乘数据。

| 模数位宽／容器 | 每整数线程 | 批量 | 原生 CGBN | Goldilocks＋REDC | 双模＋REDC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,186／8192 | 16 | 1 | 20.192 | 27.328 | 24.608 |
| 8,186／8192 | 16 | 192 | 22.400 | 56.448 | 42.112 |
| 16,378／16384 | 16 | 1 | 77.344 | 63.648 | 62.208 |
| 16,378／16384 | 16 | 192 | 81.792 | 127.104 | 103.040 |
| 16,378／16384 | 32 | 1 | 39.360 | 45.248 | 43.872 |
| 16,378／16384 | 32 | 192 | 41.856 | 101.888 | 78.848 |

16,378 位单任务的双模在固定 TPI16 有收益。改用 TPI32 后，原生 CGBN 在已测普通模乘各档最快。双模仍缩短了相对于 Goldilocks 的 NTT＋REDC 路径。每格五轮配对，每轮五个 event 样本，GMP 核对依赖链末值及完整乘积，并检查设备缓冲区保护字。批量 1 执行 32 步，批量 192 执行 8 步。三个二进制 SHA-256 前缀分别为 `825597DF3C36`、`FC1545A842ED`、`98DA2C2028BD`，CUDA 13.3.73、sm89。150 ms 遥测未采到利用率至少 30% 的点，两轮整卡读数中位数 34.63 W（237 点）和 34.78 W（125 点），包含两次算子之间的主机准备和核验间隔。 [TPI16 原始样本](../../data/experiments/weighted_crt_20261204/redc_compare_gpu0/) · [TPI32 原始样本](../../data/experiments/weighted_crt_20261204/redc_compare_tpi32_gpu0/) · [交叉点探针](../../tools/test/cgbn_ntt_multiply_probe.cu)

16,384 容器、TPI32 的双模 REDC 另以 33 路边界输入连续执行三步，GMP、设备保护字与管理员 memcheck 均通过。同一后端的故障注入被 GMP 对拍拒绝。 [REDC memcheck](../../data/experiments/weighted_crt_20261204/admin_redc_16384_tpi32.log)

RTX 4060 Laptop 用同一 8192／TPI16、16384／TPI32 的二进制补测。每格五轮并反转顺序，每进程采五个 CUDA event 样本，首个作预热，其余 20 个取中位数。各轮输入哈希一致、GMP 和保护字均通过。NVML 116 个采样点无利用率达到 30% 的点，整卡功耗中位数 8.76 W，SM 时钟中位数 1500 MHz，主要涵盖算子间隔。原生 CGBN 在四档均最快。 [REDC 补测样本](../../data/experiments/weighted_crt_20261204/redc_gpu1_idle/) · [功耗采样](../../data/experiments/weighted_crt_20261204/redc_gpu1_idle.telemetry.csv)

| 模数位宽／容器 | 每整数线程 | 批量 | 原生 CGBN | Goldilocks＋REDC | 双模＋REDC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,186／8192 | 16 | 1 | 34.944 | 43.328 | 39.968 |
| 8,186／8192 | 16 | 192 | 38.272 | 145.408 | 99.328 |
| 16,378／16384 | 32 | 1 | 68.064 | 74.208 | 73.184 |
| 16,378／16384 | 32 | 192 | 101.184 | 297.216 | 210.304 |

## 生产接入顺序

已登记的后端编号及保留区间见 [NTT 类型编号](../architecture/NTT.md#ntt-类型编号)。以下为接入前的设计分析。

首选 **2143469569＋3984986113 加权 CRT**。先给 CUDA 原生 Edwards 2XY NAF 的完整梅森模数增加显式选项，沿用已有 Goldilocks 线性 0、加权 1 作为对照和自动模式的备选。首批验证 5,003／192、9,689／384 的缩点收益及 11,213／512 的同长收益，再用 19,937／1024 与 Goldilocks 768 点竞争。纳入候选时按实际梅森指数、系数界、点数、批量和设备选型。44–50 Kbit 需用生产调度复测后再扩展。开启自动选型前，用相同曲线、sigma、B1、窗口和批量比较完整 Stage1。 [生产长度表](../../include/ecm/stage1/ntt_sizes.h) · [调优入口](../usage/TUNE.md)

第二候选是 **KoalaBear＋Teddy Bear 线性 CRT**。它与首选共用 32 位域和 CRT 的实现框架，补零台阶可能带来更大的结构性收益。先保留为完整线性乘积入口，等实际 0 路径或 Stage2 的调用场景测得端到端收益，再决定接入点。BabyBear＋KoalaBear 保留为对照。单模 30–31 位可用更多点处理目标位宽；已测 q1 单模的 49,999 位四路需 12,288 点，双模用 2048 点。M61 和普通奇模数 NTT＋REDC 的已测结果支持沿用现有生产分派。

### 可复用的生产层

- `workflow.cpp` 的任务分批、曲线与 sigma、NAF 编码、正奇数倍字典及符号路由、进度、停机和结果分类。沿用 `Control` 的检查点回调和规范点状态，恢复时由所选后端重建频域字典。首版使用现有主机构造的字典和曲线，设备造曲线、普通奇模数、梅森载体余因子和其他工作流分别验证。 [主工作流](../../src/cuda/stage1/ntt/workflow.cpp) · [执行接口](../../src/cuda/stage1/ntt/ladder.h)
- 线性／加权的 digit 和 limb 几何、回卷窗口、规范 limb 的进位与模数折叠；加权使用 `weighted_geometry`，进位用 `gather_carry_limb` 的系数读取接口。可把 `weighted_unsigned_bound` 的整型推导复用到双模容量检查。生产进位入口中包含 `gl_mul` 的部分需要另接双模去权与 CRT。 [加权几何](../../src/cuda/stage1/ntt/weighted.cuh) · [limb 汇集](../../kernels/cuda/stage1_ntt_segments.cuh)
- `edwards_double`、`edwards_step` 的点运算顺序、坐标路由和 Graph 分段生命周期。可在计划级分派 `forward_inputs`、逐点组合与逆变换写回的具体实现。批量显存预算仍需按实际 scratch、字典、权表和 Graph 切分核算，同点数的两个 32 位残数仍占 8 字节／频点。 [设备调度](../../src/cuda/stage1/ntt/ladder.cu)

### 需要补齐的算术和接口

- 为两对素数实例化 Montgomery32、CRT、权表和 twiddle。加权使用原型的 radix-4 和素数域 radix-3，Goldilocks 的三平面扩域和 radix-5 表各自保留。逆变换在寄存器或 CTA 共享内存内去权并重构为规范整型系数，交给原有 limb 进位。Goldilocks 的 `U64` 频域 API 直接执行该域算术，双模频谱需要有自己的类型和 kernel 入口。 [双模算术](../../src/cuda/stage1/ntt/crt32.cuh) · [Goldilocks 运行时](../../src/cuda/ntt/runtime.h)
- 计划按各自的根阶、点数、最大 digit 宽度和容量筛选。加权双模的 $Q=8,541,696,466,103,095,297$，普通乘积须满足 $U<Q$，原型四路组合用 $U\le\lfloor(Q-1)/4\rfloor$。5,003／192 的 $Q/(4U)$ 约为 1.113，49,999／2048 约为 1.014。显式复核频域偏置、松散差和 FMA 的界，首版只开启已证实的组合。线性则另验乘积系数界和生产 padding 规则。对上界、超界一个单位及跨 digit 进位做回归。
- 在生产 `Plan`、调优键、缓存和日志中记录域、卷积形状及实际内核。旧记录按 Goldilocks 解析，P−1 既有类型 12 继续表示 Goldilocks＋M61。首版从计划级显式选择双模，自动比较须等到生产精测。进入有效列之前可按既有策略改选 Goldilocks，运行中切换依赖已验证的规范坐标检查点。 [配置接口](../../include/ecm/stage1/ntt_options.h) · [调优与缓存](../../src/cuda/stage1/ntt/tune.cpp)

## Edwards Stage1 接入

`type13` 和 `type20` 由 `[stage1] ntt_convolution` 显式选择。两种实现使用同一生产曲线构造、sigma、NAF 编码、活跃曲线掩码、检查点和保存点。生产路径只保留正奇数倍字典，负项通过坐标路由计算。`type13` 首层的融合系数可代表最高接近 $4M^2$ 的整数，线性进位保留 $2p+2$ 位，再把最高两位按梅森同余折叠。`type20` 的 192 和 384 点可在配置中显式固定。 [架构](../architecture/NTT.md#edwards-stage1-的-crt-后端) · [生产回归入口](../../tools/test/test_stage1_ntt_production.py)

最终构建在 4060 Laptop 完成七种形状共 14 条曲线的独立 Montgomery 梯子核验，覆盖融合与分开归约、混合长度、4096 点、禁用 Graph 和因子输出。真实续算在 M9689 的第 512／5929 和 336／5929 列分别从 20 切换到 13、从 13 切换到 20，沿用保存的窗口 6，并生成一致的保存点和 Stage2 队列任务。两种类型各在 M5003 去除 10007 后以 2＋1 曲线分批，保存点独立核验通过。M9689 的两套保存点分别在 CPU libecm 和 CUDA Stage2 完成两条曲线，B1 为 64，B2 为 256。 [生产正确性](../../data/experiments/edwards_crt_production_20261204/accept_gpu1_release/) · [分批余因子 13](../../data/experiments/edwards_crt_production_20261204/carrier_split_final_13/) · [分批余因子 20](../../data/experiments/edwards_crt_production_20261204/carrier_split_final_20/) · [CPU Stage2](../../data/experiments/edwards_crt_production_20261204/stage2_from_crt20/stage2.log) · [CUDA Stage2 13](../../data/experiments/edwards_crt_production_20261204/cuda_stage2_from_crt13/stage2.log) · [CUDA Stage2 20](../../data/experiments/edwards_crt_production_20261204/cuda_stage2_from_crt20/stage2.log)

最终 CUDA DLL 的管理员 Compute Sanitizer 检查覆盖 M9689、B1 20、w4、2 条曲线。13 使用 1024 点，20 使用 384 点，两个后端的 memcheck 和 synccheck 均报告 0 错误。共用设备算术的独立探针重建后通过 1,197 项 GMP 核验及五个拒绝用例。 [Sanitizer 汇总](../../data/experiments/edwards_crt_production_20261204/sanitizer_final.log) · [探针回归](../../data/experiments/edwards_crt_production_20261204/probe_final/checks.log)

### 4060 Laptop 生产计时

ECM-ELF 0.82.0 本地构建，EXE `4be4c2abcc78`，CUDA DLL `ec0dbe30b56d`，CUDA 13.3.73、sm89、驱动 610.88。每格三个独立进程，按轮反转后端顺序。固定 16 曲线、sigma 从 26 起、$B_1=256$、NAF w6、Graph 上限 16 列及主机构造与字典。时间取 `stage1_ntt_timing.device_ms` 除以 367 列的中位数。它覆盖标量主循环，排除建图、字典、回读和结果归一化。降时比例取配对中位数，共 576 行保存点按指数和 sigma 核对。150 ms 遥测中利用率至少 30% 的 137 个样本，整卡功耗中位数 13.49 W，SM 时钟中位数 1500 MHz。 [计时与二进制身份](../../data/experiments/edwards_crt_production_20261204/gpu1_production_ab_final/)

| 梅森指数 | 对照 → CRT | 变换点数 | 对照（µs／列） | CRT（µs／列） | 降时 |
| ---: | --- | --- | ---: | ---: | ---: |
| 5,003 | 1 → 20 | 256 → 192 | 57.033 | 36.422 | 36.7% |
| 9,689 | 1 → 20 | 512 → 384 | 56.948 | 42.330 | 24.2% |
| 11,213 | 1 → 20 | 512 → 512 | 55.965 | 45.335 | 19.0% |
| 19,937 | 1 → 20 | 768 → 1024 | 79.049 | 61.215 | 22.6% |
| 9,689 | 0 → 13 | 1024 → 1024 | 103.185 | 61.902 | 40.4% |
| 26,003 | 0 → 13 | 2048 → 2048 | 171.567 | 128.117 | 25.0% |

9,689 位同时跑过四个后端。该档已有加权 1 比线性 13 快，因此线性路径相对 0 的降时不能直接作为全局选型依据。自动选型需要更长的 B1、不同 NAF 窗口和占用率的整批对照。

### 按长度推导的连续准入

两种 CRT 后端按变换长度推导指数上限。加权分别取单乘积和四路融合的连续范围，首个越界指数后的零散允许值不参与计划。主机测试逐个核验所有加权长度的连续范围。CUDA DLL `c7153b6d12b1` 在 4060 Laptop 通过 12 档共 24 条曲线的独立末点核验和双向跨类型续算。新覆盖的低位宽包括 `13` 的 M521 和 `20` 的 M4253。上沿用例包括 `13` 的 M51199，以及 `20` 的 M50023 四路融合与 M52069 分开归约。4096 点的 `13` 拒绝 M51201，2048 点的 `20` 拒绝 M52074 和 M52224。M51199 和 M52069 另分别通过管理员 memcheck 和 synccheck。M9689 的 Goldilocks 线性 1024 点与加权 512 点输出也逐值一致。 [长度表](../architecture/NTT.md#crt-长度与最大指数) · [主机容量验证](../../data/experiments/edwards_crt_continuous_20261204/test_capacity.log) · [CUDA 边界与续算](../../data/experiments/edwards_crt_continuous_20261204/accept_gpu1.log) · [Sanitizer](../../data/experiments/edwards_crt_continuous_20261204/sanitizer_bounds.log)

### GPU 直接生成 CRT 字典验证

RTX 4060 Laptop 使用本地 0.82.0 CUDA DLL，SHA-256 前缀 `fd69df17ec57`。GPU 起测前空闲，驱动未报告该卡的功耗上限，运行中未采集功耗。固定 type20、NAF10、连续 sigma 从 26 开始、`B1=32`，每种输入新启动一次。`device_dictionary_ms` 计入设备建表、主机根求逆和 CRT 前向变换。`stage1_ntt_naf_init` 还包含 NAF 编码、曲线准备和其余 CUDA 初始化。

- M18959，768 点、511 条曲线，设备建表 1.026 秒，NAF 初始化 1.872 秒，主机字典种子 3.47 MiB。 [运行日志](../../data/experiments/crt_dictionary_gpu_20261204/large_M18959_511_gpu1/run.log#L19)
- M25841，1024 点、300 条曲线，设备建表 0.727 秒，NAF 初始化 1.469 秒，主机字典种子 2.77 MiB。 [运行日志](../../data/experiments/crt_dictionary_gpu_20261204/large_M25841_300_gpu1/run.log#L19)

两批的 `host_points_ms` 均为 0。另测 type13、type20 的主机与 GPU 构表保存点对照、显存受限时的 GMP 回退与停止、承载余因子的因子分类，以及异常分母的 x-only 重放。两种类型均通过管理员 memcheck 和 synccheck。当前实现见 [NTT 架构](../architecture/NTT.md#edwards-stage1-的-crt-后端)。 [回归入口](../../tools/test/test_stage1_ntt_production.py#L135) · [Sanitizer 记录](../../data/experiments/crt_dictionary_gpu_20261204/sanitizer.log)

### Type13 线性打包与 CRT 重构

RTX 4060 Laptop、CUDA 13.3、驱动 610.88。冻结基线为 0.82.0 CUDA DLL `5a27f444e373`，优化版为 0.82.1 CUDA DLL `01fdbcd1e450`。均固定 type13、NAF6、Graph 16、sigma 从 26 开始，使用 GMP 建表。每档五组独立进程配对，交替运行顺序。`stage1_ntt_timing.device_ms` 只测 NAF 主循环，降时比例取配对中位数，每对比对全部保存点。 [主矩阵样本](../../data/experiments/crt13_linear_optimization_20261204/ab_gpu1/samples.csv) · [功耗与时钟](../../data/experiments/crt13_linear_optimization_20261204/ab_gpu1/telemetry.csv)

`B1=512`、128 曲线时，M5003／512、M9689／1024、M26003／2048、M49999／4096 分别降时 3.13%、5.78%、5.15%、10.75%。16 曲线时，M9689 降时 3.32%，M5003 增时 2.14%。`B1=2048` 的 M5003／512 补测中，1、8、16 曲线的变化均在 1% 内，32 曲线降时 2.27%。150 ms 遥测中利用率至少 30% 的采样分别为 168 和 44 点，功耗中位数为 11.43 W 和 10.50 W，SM 时钟中位数均为 1500 MHz。 [主矩阵汇总](../../data/experiments/crt13_linear_optimization_20261204/ab_gpu1/summary.csv) · [短档复测](../../data/experiments/crt13_linear_optimization_20261204/short_gpu1/summary.csv)

独立探针通过 1,197 个 GMP 输出核对和五项越界拒绝。M9689／1024、NAF4、两条曲线 GPU 建表通过管理员 memcheck、synccheck 和共享内存 initcheck。 [GMP 对照](../../data/experiments/crt13_linear_optimization_20261204/probe_checks.log) · [Sanitizer 记录](../../data/experiments/crt13_linear_optimization_20261204/sanitizer.log)

### Type20 加权变换边界融合

正向首层合并 digit 读取、加权与蝶形。逆向尾层直接完成去权和 CRT 重构，把系数交给块内 limb 汇集与循环进位。二次幂长度使用 radix-4，混合长度使用 radix-3。算术路径见 [NTT 架构](../architecture/NTT.md#edwards-stage1-的-crt-后端)。

2026-12-04 在 RTX 4060 Laptop 用 CUDA 13.3、驱动 610.88，配对比较 RTX 4070 Ti 位宽矩阵使用过的 CUDA DLL `01fdbcd1e450`、仅正向首层融合的 `d3e05a568e88` 和正逆两端融合的 `1a0b4094b3d7`。固定 type20、NAF8、64 列／Graph、sigma 从 26 开始，各档选定同一 B1、长度和批量。192–2048 点共 10 个条件，每个条件五对独立进程并交替顺序。按设备主循环 CUDA event 计算每列耗时，初始化、字典与结果回读另计。配对样本复核执行形状、融合模式及每条曲线保存点。[正向试验](../../data/experiments/crt20_weighted_optimization_20261204/ab_forward/summary.csv) · [正逆融合汇总](../../data/experiments/crt20_weighted_optimization_20261204/summary.csv) · [采集脚本和原始日志](../../data/experiments/crt20_weighted_optimization_20261204/)

128 曲线时，仅正向首层融合的配对降时为 1.6%–3.1%。正逆两端融合的九档降时为 1.7%–5.6%，中位数 4.1%。M9689／384 点从 127.89 降至 121.05 µs／列，M49999／2048 点从 630.71 降至 595.29 µs／列。M51199／2048 点使用分开归约，从 706.86 降至 671.53 µs／列。M5003／192 点的 16 曲线档配对降时 1.3%。150 ms 遥测中使用率至少 30% 的 329 个样本均为 1500 MHz，板功耗为 4.85–24.81 W，中位数 13.50 W。49,999 位的一次主机内存预检失败后，2048 点两档重新配对采样。[初轮日志](../../data/experiments/crt20_weighted_optimization_20261204/ab_combined.log) · [2048 点复测](../../data/experiments/crt20_weighted_optimization_20261204/ab_combined_high.log) · [遥测汇总](../../data/experiments/crt20_weighted_optimization_20261204/summary.log)

512 曲线每档另测三对。M9689／384 点以 B1=768 测得 450.14 → 426.48 µs／列，配对降时 5.25%。M49999／2048 点以 B1=256 测得 2399.35 → 2263.13 µs／列，配对降时 5.69%。使用率至少 30% 的 86 个样本均为 1500 MHz，板功耗为 3.36–41.58 W，中位数 18.57 W。[512 曲线对照](../../data/experiments/crt20_weighted_optimization_20261204/ab_large/summary.csv) · [512 曲线遥测](../../data/experiments/crt20_weighted_optimization_20261204/ab_large/telemetry.csv)

独立探针通过 1,197 个 GMP 输出和五项非法形状核对。生产回归覆盖 type20 的 M50023 四路融合上沿、M52069 分开归约、type13 与 type20 双向续算和 Stage2 交接。GPU 构表与主机字典的末点一致，显存受限回退、实际余因子检查和 x-only 重放均通过。管理员 Compute Sanitizer 在 M19937／768 点单乘积和 M49999／2048 点四路组合上通过 memcheck、synccheck 和共享内存 initcheck。[GMP 核对](../../data/experiments/crt20_weighted_optimization_20261204/probe_combined_checks.log) · [生产回归](../../data/experiments/crt20_weighted_optimization_20261204/production.log) · [建表回归](../../data/experiments/crt20_weighted_optimization_20261204/dictionary.log) · [Sanitizer 记录](../../data/experiments/crt20_weighted_optimization_20261204/sanitizer.log)

### Type20 短变换线程块

按正向和逆向独立筛选 64／128／256 线程。逆向块必须容纳当前全部 limb，carry scan 按实际线程数实例化。生产选型使用两卡都受益的组合。192／256 点在至少 128 条活跃曲线时使用 64／128，384／512 点使用 128／128。192 点的小批量使用 64／256。768／1024 点的筛选收益较小，保留 256／256。[线程选择](../architecture/NTT.md#edwards-stage1-的-crt-后端)

2026-12-04 使用 RTX 4070 Ti 和 RTX 4060 Laptop，CUDA 13.3、驱动 610.88。筛选版 DLL 为 `9ed9bed8bcc8`。最终版 `353f6bceb156` 与上一轮正逆融合版 `1a0b4094b3d7` 配对复测。每档固定指数、长度、批量、B1、NAF6、64 列／Graph 和 sigma 起点 26，交替启动三对独立生产进程。共复测 23 档、138 批，核对实际线程数、变换计划及每条保存点。耗时取主循环 CUDA event，排除曲线与字典准备、Graph 构建和结果回读。[4070 Ti 筛选](../../data/experiments/crt20_short_blocks_20261204/gpu0_screen/summary.csv) · [4060 Laptop 筛选](../../data/experiments/crt20_short_blocks_20261204/gpu1_screen/summary.csv) · [配对运行与原始日志](../../data/experiments/crt20_short_blocks_20261204/)

192–512 点、128／512 曲线时，4070 Ti 的七档配对降时为 5.6%–13.8%。4060 Laptop 的五个 128 曲线档降时为 7.9%–16.8%。4060 Laptop 的 192／256 点筛选中，128 曲线使用 64／64 约可降时 19%，但 192 点 16 曲线退化约 6%。最终版 192 点的 64 曲线档在 4070 Ti 增时 1.2%，在 4060 Laptop 降时 6.5%。复测中的 768／1024 点变化在 1% 内。150 ms 遥测中，利用率至少 30% 的样本在 4070 Ti 为 83 个，2610 MHz、22.73–58.72 W，在 4060 Laptop 为 102 个，1500 MHz、2.72–16.62 W。[4070 Ti 复测](../../data/experiments/crt20_short_blocks_20261204/gpu0_final/summary.csv) · [4060 Laptop 复测](../../data/experiments/crt20_short_blocks_20261204/gpu1_final/summary.csv) · [4070 Ti 遥测](../../data/experiments/crt20_short_blocks_20261204/gpu0_final/telemetry.csv) · [4060 Laptop 遥测](../../data/experiments/crt20_short_blocks_20261204/gpu1_final/telemetry.csv)

管理员 Compute Sanitizer 在 4070 Ti 上以 128 条曲线分别覆盖 192 点的 64／128 和 384 点的 128／128，memcheck、synccheck 和共享内存 initcheck 均通过。4060 Laptop 的 CRT 生产回归通过位宽边界、跨类型双向续算和 Stage2 交接。[Sanitizer](../../data/experiments/crt20_short_blocks_20261204/sanitizer.log) · [生产回归](../../data/experiments/crt20_short_blocks_20261204/production.log)

#### 剩余瓶颈

管理员 Nsight Systems 2026.1.3 在 RTX 4060 Laptop 上各采一次 M5003／192 点和 M19937／768 点的 CUDA Graph 节点时间线。使用线程块优化前的 CUDA DLL `1a0b4094b3d7`，固定 128 曲线、B1=256、NAF6、Graph 64。统计主循环所在流中的 834 次正变换和 834 次逆变换，另计点加减与坐标组合。192 点的逆向及进位、正向、点组合分别占 kernel 累计时间的 64.0%、33.3%、2.7%。768 点分开归约的对应占比分别为 59.3%、30.3%、10.4%。初始字典和 bias 构建在统计区间外。剖析用于定位耗时，不进入吞吐样本。[节点计时与核对](../../data/experiments/crt20_short_blocks_20261204/trace_summary.csv) · [192 点时间线](../../data/experiments/crt20_short_blocks_20261204/trace_5003_192/) · [768 点时间线](../../data/experiments/crt20_short_blocks_20261204/trace_19937_768/)

同为 M19937、128 曲线和 B1=1024，最终版的 768 点分开归约与 1024 点四路融合在 4070 Ti 分别用时 133.40 和 123.40 ms，在 4060 Laptop 分别用时 361.77 和 385.78 ms。点组合优化可用这两个计划检验是否改变设备各自的选长结果。[4070 Ti 复测](../../data/experiments/crt20_short_blocks_20261204/gpu0_final/summary.csv) · [4060 Laptop 复测](../../data/experiments/crt20_short_blocks_20261204/gpu1_final/summary.csv)

- TODO 将逆向主体和 CRT 后的 limb 汇集／循环进位分开测，确认瓶颈后对照固定点数的 digit 位移计算和现有 span 表读取。验证首尾回卷、最窄尾 limb 和进位全传播。[limb 汇集](../../kernels/cuda/stage1_ntt_segments.cuh#L203)
- TODO 把分开归约后的三次坐标组合压缩成较少的 kernel。合并多项求和前先核对 carry 范围和规范化结果。用 M19937／768 点确认可减少的点组合耗时，并与同输入的 1024 点四路路径比较。[分开归约](../../src/cuda/stage1/ntt/crt_edwards.cu#L320)

### Type20 逆变换入口融合

分开归约的计划由逆向首蝶形直接读取频点乘积，省掉一次共享内存写读和块同步。偶数层的首个 radix-4 蝶形省去三个单位旋转因子。实验版曾把同一做法用于四路组合，4070 Ti 的 M19937／1024 点配对增时 8.04%，M11213／512 点增时 3.27%。生产候选的入口融合限定在分开归约计划。[选型与发射](../../src/cuda/stage1/ntt/crt_edwards.cu#L310) · [首蝶形](../../src/cuda/stage1/ntt/crt32.cuh#L590)

RTX 4060 Laptop 使用管理员 Nsight Systems 2026.1.3，对上轮线程块版 `353f6bceb156` 和全量入口融合版 `ee73a68f6b29` 各采一次 M5003／192、M9689／384、M19937／768 点。固定 128 曲线、B1=256、NAF6、Graph 64。每次主循环均统计 834 个逆向节点。768 点分开归约的逆向累计时间从 51.94 降到 48.88 ms，降幅 5.9%，正向及坐标组合累计时间变化均不足 0.1 ms。192 点逆向为 16.91 → 16.49 ms，384 点为 26.20 → 26.58 ms。三个形状的逆向寄存器均为每线程 40 个，编译报告无溢出。剖析耗时单列。[节点时间线汇总](../../data/experiments/crt20_inverse_entry_20261204/trace_summary.log) · [4070 Ti 全量试验](../../data/experiments/crt20_inverse_entry_20261204/gpu0_candidate/summary.csv) · [4060 Laptop 全量试验](../../data/experiments/crt20_inverse_entry_20261204/gpu1_candidate/summary.csv)

2026-12-04 的最终生产候选 `5b3c93773e9f` 与 `353f6bceb156` 配对比较。使用 RTX 4070 Ti 和 RTX 4060 Laptop、CUDA 13.3、驱动 610.88。每档固定指数、长度、128 曲线、B1、NAF6、Graph 64 和 sigma 起点 26，五对独立进程交替顺序。17 档共 170 批，检查实际布局、点乘方式及全部保存点。计时取主循环 CUDA event，准备和回读另计。三档分开归约按 4070 Ti／4060 Laptop 排列的降时为 M6653／256 点 0.93%／1.43%，M19937／768 点 2.95%／3.41%，M51199／2048 点 2.11%／2.45%。四路计划复测的变化在 1.2% 内。150 ms 遥测中，利用率至少 30% 的样本在 4070 Ti 为 99 个，2610 MHz、29.46–59.53 W，在 4060 Laptop 为 198 个，1500 MHz、8.78–21.41 W。[4070 Ti 复测](../../data/experiments/crt20_inverse_entry_20261204/gpu0_selected/summary.csv) · [4060 Laptop 复测](../../data/experiments/crt20_inverse_entry_20261204/gpu1_selected/summary.csv) · [原始日志和遥测](../../data/experiments/crt20_inverse_entry_20261204/)

4060 Laptop 通过 CRT 生产回归，覆盖独立末点核验、容量边界、双向续算和 Stage2 交接。4070 Ti 的管理员 Compute Sanitizer 在 M6653／256 点、M19937／768 点和 M51199／2048 点分开归约路径通过 memcheck、synccheck 和共享内存 initcheck。[生产回归](../../data/experiments/crt20_inverse_entry_20261204/production.log) · [Sanitizer](../../data/experiments/crt20_inverse_entry_20261204/sanitizer.log)

### Type20 奇偶提升与双路共享原型

设 \(Q=2143469569\times3984986113\)，\(U\) 为单个加权卷积的非负系数上界，\(M=2^p-1\)。奇偶提升把原有的四路频域公式保留在同一个变换长度。对每个逆变换后的 CRT 代表元 \(r\in[0,Q)\)，若它的奇偶性与真系数不同，则加一次 \(Q\)。只要真系数小于 \(2Q\)，这一步就能恢复整数系数。由于四项式的最大上界为 \(4U\)，该路径要求 \(2U<Q\)。Type20 的 \(2Q\) 装得进无符号 64 位整数。

设第 \(i\) 个 digit 的起始位为 \(b_i=\lceil ip/L\rceil\)。平方的非对角项成对出现，在模 2 下消失。偶数下标 \(j\) 的系数只需查 \(i=j/2\) 和 \(i=j/2+L/2\) 两个可能的对角 digit。仅在 \(2b_i=b_j\) 或 \(2b_i=b_j+p\) 对应成立时，该 digit 的最低位参与异或。奇数下标的平方系数为偶数。\(2XY\) 的系数也恒为偶数。

双路共享在频域形成 \(E=2XY\)、\(G=X^2+Y^2\)、\(H=X^2+M^2-Y^2\) 以及 \(Z^2\)。这四个逆变换的系数上界至多 \(2U\)，所以这条路径可覆盖 \(U<Q\) 的分别归约容量。其中 \(2U<Q\) 时可以省掉奇偶校正。逆变换后，额外的 CUDA kernel 对已经归约的 \(Z^2\) 做 \(p\) 位循环左移一位，再从 \(G\) 中减去，得到 \(F\)。它将原来分别归约后构造四个中间量的三次点组合缩为一次。

| NTT 点数 | 原四路上限 | 奇偶提升上限 | 双路共享上限 |
|---:|---:|---:|---:|
| 192 | 5016 | 5112 | 5208 |
| 256 | 6638 | 6766 | 6894 |
| 384 | 9838 | 10030 | 10222 |
| 512 | 13018 | 13274 | 13530 |
| 768 | 19290 | 19674 | 20058 |
| 1024 | 25524 | 26036 | 26548 |
| 1536 | 37812 | 38580 | 39348 |
| 2048 | 50025 | 51049 | 52073 |

原型验证阶段以显式固定长度的 Type20 隔离测试。测试模块的两个模式分别用实验环境变量 `ECM_EXPERIMENT_EDWARDS_CRT_FUSION=parity` 或 `shared` 启用。基准用独立工作目录并关闭运行时调优。正式双路共享通过 `CRT_DOUBLE_SHARED` 调优配方启用。[正式准入](../performance/tune_NTt_uses.md#crt_double_shared) · [逆变换和奇偶重建](../../src/cuda/stage1/ntt/crt32.cuh) · [整数对拍](../../data/experiments/edwards_crt_fusion_prototype_20261206/coefficient-check.log)

主矩阵在 RTX 4060 Laptop 运行。主机为生产 0.82.5，CUDA 模块为基于 0.82.6 编译的原型，SHA-256 前缀为 `a6206bf39f33`。固定 128 条曲线、NAF6、Graph 64、\(B_1=B_2=1024\)，每个计划交错执行三次，仅计设备迭代。GPU 利用率至少 30% 的 192 个遥测样本为 1500 MHz、9.85–26.69 W。87 次执行核对了 11,136 个 Stage1 保存点，每个输入另用独立的 CPU Edwards 计算检查 sigma 26。独立 CUDA 算术探针以接近模数和零坐标构造 CRT 回卷，在奇、偶指数上完成 96 项 GMP 对拍。[主矩阵与二进制摘要](../../data/experiments/edwards_crt_fusion_prototype_20261206/fixed_length_matrix/) · [GPU 算术对拍](../../data/experiments/edwards_crt_fusion_prototype_20261206/alias_correctness.log)

同点数分别归约为基准，M6653 的 256 点奇偶提升吞吐高 15.7%，M13033 的 512 点双路共享高 8.1%，M19373 和 M19937 的 768 点双路共享分别高 4.7% 和 1.6%，M25841 的 1024 点双路共享高 3.7%。M5119 的 192 点双路共享比 192 点分别归约快 17.0%，与现有 256 点融合接近。M19937 的 768 点由于超过 19,674 bit，拒绝使用奇偶提升的四项式。[吞吐对照](../../data/experiments/edwards_crt_fusion_prototype_20261206/fixed_length_matrix/summary.csv) · [越界拒绝](../../data/experiments/edwards_crt_fusion_prototype_20261206/smoke/overbound/run.log)

同一二进制补测了 16 和 511 条曲线，固定 NAF6、Graph 64、\(B_1=B_2=512\)，保持三次交错采样和设备计时。90 次执行的 23,715 个保存点一致，4060 Laptop 活跃样本为 1500 MHz、9.24–40.62 W。M6653 在 16 条时原 384 点四路融合仍最快，在 511 条时 256 点双路共享胜出。M19937 的双路共享收益从 16 条的 14.2% 降到 511 条的 0.5%。另用两份模块同输入配对测试把频点组合并入首蝶形，六组吞吐均下降 0.4%–4.0%，保留独立的入口。[批量扫描](../../data/experiments/edwards_crt_fusion_prototype_20261206/batch_sweep/) · [首蝶形配对](../../data/experiments/edwards_crt_fusion_prototype_20261206/paired_inverse_entry/)

Windows CUDA 13.3 在并行 split 模式下编译该 CRT 单元时复现了 `ptxas` 内部错误。默认构建对该源文件单独使用串行 split 编译。构造输入的 Compute Sanitizer memcheck 报告零错误。最终 CUDA 模块 `e584d4e21b2d` 通过两种实验模式的独立末点检查，以及现有 Type13、20、21 的容量、续算和 Stage2 交接回归。[构建日志](../../data/experiments/edwards_crt_fusion_prototype_20261206/build-source-split.log) · [memcheck](../../data/experiments/edwards_crt_fusion_prototype_20261206/alias_memcheck_host.log) · [现有路径回归](../../data/experiments/edwards_crt_fusion_prototype_20261206/default_crt_regression.log)

#### 原四路融合容量内的同点数对照

RTX 4060 Laptop 使用同一个 CUDA 模块 `e584d4e21b2d`，覆盖 M5003 至 M49999 的八种 Type20 点数。每组固定指数、长度、批量、NAF6、Graph 64 和 \(B_1=B_2=1024\)，批量取 1、16、128、511，原四路和双路共享交错各跑三次，只计设备迭代时间。96 次配对均由原四路领先，双路共享各组的配对吞吐中位数低 1.3%–11.5%。192 次执行共核对 31,488 个 Stage1 保存点，末点和因子状态一致。GPU 利用率至少 30% 的 644 个样本为 1500 MHz、8.66–44.45 W。[主矩阵](../../data/experiments/edwards_crt_fusion_prototype_20261206/existing_fusion_matrix/summary.csv) · [原始采样与二进制摘要](../../data/experiments/edwards_crt_fusion_prototype_20261206/existing_fusion_matrix/)

同条件补测 M8191、M16319、M32003 和 M44497，批量取 16、128。24 次配对也均由原四路领先，双路共享各组的配对吞吐中位数低 2.1%–7.5%。48 次执行的 3,456 个保存点全部一致。活跃遥测有 104 个样本，均为 1500 MHz，功耗为 9.51–28.09 W。4060 Laptop 的实测支持在原四路容量内继续选择原四路，双路共享的调优价值集中在原四路到不了的位宽区间。[区间内部补测](../../data/experiments/edwards_crt_fusion_prototype_20261206/existing_fusion_midpoints/summary.csv)

#### 正式 uses 配方与 type21 对照

命令调优完成原有扫描后，对选出的四种批量角色按需测试 `CRT_DOUBLE_SHARED`。正式表只留下同批较快的配方及吞吐。M6653／256 点的回归中，`Max`、`Best` 和 `find` 同为 6 条，只测一次，加上 `Single` 共扫描两档。1 条和 6 条的双路共享均胜出，回归核对了获选表行、重跑复用、生产选型和原四路容量内的缓存拒绝。[命令调优日志](../../data/experiments/edwards_crt_double_shared_tune_20261206/tune_regression_final/crt20_double_shared/run.log) · [回归汇总](../../data/experiments/edwards_crt_double_shared_tune_20261206/tune_regression_final.log)

RTX 4060 Laptop 使用 0.82.6 主机及 CUDA 模块 `32f9e77689f6`，固定 NAF6、Graph 64、\(B_1=B_2=512\)。每档以独立进程交错运行三次并使用 CUDA Event 的设备迭代时间。type21 在同点数可以四路融合的 19 组中，15 组吞吐中位数领先，包括所有 16 条曲线的样本。type20 双路共享在 M19373／768 点 511 条时领先 1.2%，在 M25579／1024 点 128、511 条时领先 2.4%、3.6%。M50101／2048 点 128 条仅相差 0.2%。该矩阵的 163 个活跃遥测样本均为 1500 MHz、9.66–26.97 W。[同点数对照](../../data/experiments/edwards_crt_double_shared_tune_20261206/overlap/summary.csv)

type21 也超过短形状的四路上限时，另用四组指数对照下一档的 type20、type21 四路融合，批量取 16 和 128，其他计时条件相同。128 条时，M19937／768 点、M25841／1024 点、M38603／1536 点的双路共享比升档 type21 分别快 15.4%、41.5%、23.6%，比相同升档点数的 type20 分别快 12.4%、40.3%、21.2%。M5119 的 256 点 type20 四路融合在两个批量领先于 192 点双路共享。该矩阵 86 个活跃遥测为 1500 MHz、9.75–18.59 W。两张矩阵共 186 次执行，核对了 21,294 个 Stage1 保存点，末点和因子状态一致。[升档对照](../../data/experiments/edwards_crt_double_shared_tune_20261206/above_type21_same_length/summary.csv)

## 复现

在仓库根目录运行。每次计时使用一个新的输出目录，保留每轮结果、二进制摘要和整卡遥测。

~~~powershell
& ./tools/build/test/build_weighted_crt_probe.ps1
$exe = 'data/experiments/weighted_crt_probe/build/weighted_crt_probe.exe'
python tools/test/test_weighted_crt_probe.py --exe $exe --device 0 --linear --follow-up
python tools/bench/bench_weighted_crt.py --exe $exe --out data/experiments/weighted_crt_20261204/repro_weighted --device 0 --modes gold,crt-radix4 --rounds 5 --replays 160 --case 44497,2048,1,edwards --case 49999,2048,216,edwards
python tools/bench/bench_weighted_crt.py --exe $exe --out data/experiments/weighted_crt_20261204/repro_linear --device 0 --modes gold,baby-koala,koala-teddy --rounds 5 --replays 160 --case 26000,0,216,linear
python tools/bench/bench_weighted_crt.py --exe $exe --out data/experiments/weighted_crt_20261204/repro_naf --device 0 --modes gold,crt-radix4 --rounds 5 --replays 3 --case 5003,256/192,16,naf --case 9689,512/384,16,naf --case 19937,1024,16,naf
python tools/test/test_stage1_ntt_production.py --exe build_local/cuda/bin/ecm.exe --output data/experiments/edwards_crt_production_20261204/repro --device 1 --edwards-crt-only
~~~

## 待验证

- 比较单曲线和高占用批量，覆盖更长的生产 B1 以及窗口 8–12。分开记录主循环、字典、读回、曲线收尾和显存，评估何时让自动选型考虑双模。
- 复测 44–50 Kbit 的生产主循环。补充设备仿射字典、触发异常 x-only 重放的双模样本，以及更多窄显存预算下的拆批数据。
