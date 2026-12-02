# CPU GW 多项式 Stage2 性能

## 系数 FFT 基准

Prime95 的 `Options → Benchmark → Throughput` 可以在同一系数 FFT 长度上比较多种实现。`AllBench=1` 逐个通过 `bench_pick_nth_fft` 选中跳转表中的实现。`gwnum.txt` 记录 FFT 长度、核数、worker 数、SMT、实现 ID、采样时长和吞吐。1152K 点的 AVX-512 循环 FFT 表含 9216、6144、1024、768、512、384 点的 Pass2，部分布局有多个缓存行倍数。[枚举与计时](../../.refactor/prime95/commonb.c#L9358) · [FFT 表](../../.refactor/prime95/gwnum/mult.asm#L5492) · [文件格式](../../.refactor/prime95/gwnum/gwbench.c#L276)

Windows 的 `prime.txt` 可预填 `MinBenchFFT=1152`、`MaxBenchFFT=1152`、`AllBench=1` 和 `BenchTime=5`。仍需从 Benchmark 对话框启动，选择 4、8 核、1 个 worker、关闭 SMT 并开启舍入检查。`BenchCores` 是核数，Prime95 默认优先用 P 核。单测 E 核时用独立实例、进程绑核和 `EnableSetAffinity=0`，并以实际绑核为准。Windows 31.6 的命令行无 Benchmark 开关。Linux/macOS 的 `-b` 是预设扫描，会重写范围并关闭 `AllBench`。[Windows 对话框](../../.refactor/p95v3106b01.source/prime95/Prime95Doc.cpp#L784) · [Windows 命令行](../../.refactor/p95v3106b01.source/prime95/Prime95.cpp#L162) · [Linux 预设](../../.refactor/p95v3106b01.source/linux64/prime.c#L347)

本项目的 CPU Stage2 对每个系数 GWNUM FFT 使用一个线程，对不同点、树节点或 polymult 的系数 FFT 数据行分工。显式 `-tune gwnum` 分别测单个 GWNUM 值的多线程变换和独立系数的并发变换。后者给出候选 FFT 布局，`[cpu_stage2]` 用整曲线计时比较实际计划。生产继续按 GWNUM 安全余量和内存预算准入。[GWNUM 初始化与树分工](../../src/ecm/stage2/cpu/gwpoly.cpp) · [调优选择](../../src/ecm/stage2/cpu/runtime_tune.cpp)

Prime95 31.7 在 HX 370 上对 1152K 循环 FFT 记录了 12 个布局，每个布局一轮 15 秒，4 核、1 worker、无 SMT。`128×9216 clm=1` 最快，为 1527.01 iter/s。`192×6144 clm=4` 为 1462.35 iter/s，差 4.4%。最慢的 `3072×384 clm=1` 为 1354.10 iter/s，最快比它高约 12.8%。该轮使用 Prime95 基准自己的核分配，未按外部 Affinity 实现纯 E 核控制，未记录功耗与频率。数值按 Prime95 的迭代口径计。[Prime95 原始结果](../../data/experiments/gwpoly_hx370_scaling/prime95-throughput/results.bench.txt) · [GWNUM 显式基准](../usage/TUNE.md#gwnum-系数-fft-调优)

ECM-ELF 0.80.0 使用 GWNUM 31.6 库 `4287d02fe0a30dbc` 测同一 1152K 长度和 12 个布局，梅森承载指数 20,054,017。绑定逻辑 CPU 9、11、13、15、17、19、21、23 的前 1、2、4、8 个 E 核，无 SMT。每个布局、线程数和模式各测两次，每次 0.25 秒，避开编译，未采频率和功耗。吞吐计每秒前向与逆向变换数。4E 到 8E 的最佳单路协作吞吐为 **1034.8 → 1419.5**，多路系数合计为 **1024.1 → 1121.2**。两种模式的首选布局也不同。4E、8E 的最快多路布局分别是 `128×9216 clm=4` 和 `3072×384 clm=1`，各比默认 `192×6144 clm=4` 快约 0.4% 和 0.5%。差距较小，整曲线选择保留默认布局作对照。[本地矩阵与日志](../../data/experiments/gwnum_fft_tune/hx370-1152k/)

### 系数 FFT 工作集的计算

以实际 `gwsetup` 得到的 ISA、FFT 长度、Pass1、Pass2、clm、原位标志和模数形式为准。原生循环 FFT 的有效数据为 `8 × FFTLEN` 字节。GWNUM 用最后一个逻辑字的字节偏移加 8 得到 `gwnum_datasize()`，其中含布局填充。`gwnum_size()` 再计入头部、指针、对齐和分配器估计。Stage2 的系数行由 `gwalloc_array` 分配，以每个槽的对齐步距、指针表和周期性填充计实际分配。规划器用 `gwnum_size()+64` 作单槽预算，并另计阶段内同时存活的槽、打包行、polymult 工作区和裕量。[GWNUM 31.6 布局](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L1649) · [系数数组分配](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L7072) · [Stage2 预算](../../src/ecm/stage2/cpu/gwpoly.cpp#L999)

单次或并发变换的主要缓冲字节数为 `N × gwnum_size() + (gwmemused() − S) + T × (S + C)`。`N` 是同时使用的独立系数槽数，`S` 为 `SCRATCH_SIZE`，`C` 为每线程进位区，`T` 是同时分配工作区的 FFT 执行上下文数。共享变换表计一次。单个 FFT 的多个 helper 共用输入和输出，多路系数各用独立槽。Stage2 的 `parallel_points` 多路执行时保留根上下文，再为参与任务的 worker 各建一个 `gwclone`，根 scratch 与克隆 scratch 都计入分配。当估计实际峰值时还要计入 `gwasm_data`、其他常驻 GWNUM 值和阶段专用数组。[GWNUM 31.6 克隆](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L2952) · [固定内存口径](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L7965) · [Stage2 并行入口](../../src/ecm/stage2/cpu/gwpoly.cpp#L588)

用生产链接的 GWNUM 31.6 静态库和 M19100069 枚举 1152K 循环 AVX-512 布局。`3072×384 clm=1` 的有效数据为 9 MiB，含布局间隙为 9.094 MiB，`gwnum_size()` 为 9,536,504 B。共享表 1,051,904 B，scratch 为 199,552 B，进位区为 24,576 B。`128×9216 clm=4` 的单值为 9.138 MiB，共享表 2,600,064 B，每线程 scratch 为 33,216 B，进位区为 1,024 B。布局字节在 1、4、8 个 FFT helper 设置下相同。按上述公式算 `-tune gwnum` 两槽往返的主要缓冲，`3072×384 clm=1` 的 4T/8T 单路协作约 20.05/20.90 MiB，四路/八路独立系数约 74.62/148.23 MiB。[尺寸探针](../../data/experiments/gwpoly_bw_20261202/fft_memory.csv) · [基准分配](../../src/ecm/stage1/montgomery/cpu/gwnum_fft_bench.cpp#L23)

## HX 370 的 2P 内存预算

ECM-ELF 0.80.3、GWNUM 31.6 DLL `29d2cce93b2fcf0c` 在 Windows 上运行 M19100069 的同一条 Edwards 曲线，σ=7258478289376812，B1=50,000，1152K 系数 FFT 使用 `3072×384 clm=1`。两个配置分别绑定逻辑 CPU 5、7 和 1、3，均无 SMT。每档一次完整 NF，峰值取 Windows Job 的单进程提交高水位。两次运行部分重叠，未采集功耗和频率。

- 实际 B2=500,000，规划预算和进程提交硬限均为 6144 MiB。自动选 D/P=840/96，规划量为 6083.54 MiB，峰值为 5781.84 MiB。实验调优表中同一方案的 7626.01 MiB 旧估值被新记录替换。[峰值](../../data/experiments/gwpoly_commit_20261201/new-2p-migrate-6144/summary.json) · [写回调优表](../../data/experiments/gwpoly_commit_20261201/new-2p-migrate-6144/fft.toml)
- 请求 B2=5,000,000，规划预算和进程提交硬限均为 8192 MiB。自动选 D/P=1050/120，实际 B2=5,127,674，完成 37 个整批，规划量为 7404.39 MiB，峰值为 7037.88 MiB。[整批日志](../../data/experiments/gwpoly_commit_20261201/new-2p-auto-5m/worker.log) · [峰值](../../data/experiments/gwpoly_commit_20261201/new-2p-auto-5m/summary.json)

### 投影 G 树与分母工作区复用

上述 37 批样本的 G 树、折叠和 giant 点生成分别占 126.45、85.39 和 71.71 秒。宽系数的投影 G 树在每个片内复用 GWNUM 上下文和多项式计划，完成底层配对及相邻合并后再接回树顶。D1050/P120 的满批使用 32、32、32、24 根的四个片，底部五次分工合为一次。投影分母行从逐批申请改为整曲线工作区，短批只取对应长度，下降前释放。[实现](../../src/ecm/stage2/cpu/gwpoly.cpp#L620)

同一保存点固定 B2=500,000、D/P=1050/120、1152K `3072×384 clm=1` 和 8192 MiB 规划及 Windows Job 硬限。HX 370 绑定逻辑 CPU 1、3，无 SMT，Windows 平衡电源方案。0.80.3（GWNUM DLL `29d2cce93b2fcf0c`）与 0.80.4（`f6591ba45783d698`）各跑两条，均返回 NF，没有记录频率和功耗。整曲线计时包含曲线重建与引擎清理，排除存档读取和结果发布。整曲线均值从 66.33 降到 56.99 秒，G 树从 11.10 降到 9.74 秒，Windows Job 的进程内核 CPU 时间从 6.89 降到 4.83 秒。四条的进程提交峰值均约 7034 MiB。[基线 A](../../data/experiments/gwpoly_perf_20261202/base-a/) · [基线 B](../../data/experiments/gwpoly_perf_20261202/base-b/) · [新版 A](../../data/experiments/gwpoly_perf_20261202/final-a/) · [新版 B](../../data/experiments/gwpoly_perf_20261202/final-b/)

## 19.1M 位的线程扩展与硬件计数

HX 370 上固定 M19100069 余因子、Edwards σ=7258478289376812、B1=50,000、B2=291,059、D/P=840/96、紧凑整批和 1152K `3072×384 clm=1`。所有样本处理三个满批、288 个 giant，关闭凑整和运行时调优。P 核运行使用逻辑 CPU 1、3、5、7 的前 1、2 或 4 个。E 核运行使用 9、11、13、15、17、19、21、23 的前 4、6 或 8 个。各档均无 SMT。Windows 平衡电源方案，未采集功耗或温度。8192 MiB 同时用于规划和 Windows Job 提交硬限。构建为 0.80.4，GWNUM DLL `f6591ba45783d698` 启用了阶段时间窗，文件 SHA-256 前缀为 `DB088FBB1111AA71`。下表每档一次 NF，整曲线时间从曲线重建至引擎清理，排除读档及发布。[输入、命令、硬件与进程原始记录](../../data/experiments/gwpoly_hw_20261202/)

uProf PCM 6.0.1520 在 Hyper-V 根分区暴露 2 个 Core PMC、4 个 L3 PMC、4 个 DF PMC，UMC 为 0。P 核 CCX 共享 16 MiB L3，E 核 CCX 共享 8 MiB，单个 GWNUM 系数约 9.10 MiB。核心事件成对采集。按 QPC 对齐原始计数器和 Windows PDH，只纳入完整落在阶段窗内的采样区间。IPC 来自绑定逻辑 CPU 的退休指令数与活跃周期数，L3 事件覆盖整个对应 CCX。有效频率由 PDH 按核心活跃时间加权估计。G 树窗口也包含投影首项分母积的更新。[平台探测](../../data/experiments/gwpoly_hw_20261202/pcm-system.txt) · [缓存拓扑](../../data/experiments/gwpoly_hx370_scaling/cache-topology.json) · [对齐与计数](../../data/experiments/gwpoly_hw_20261202/analysis.json) · [AMD PMC 定义](https://docs.amd.com/r/en-US/57368-uProf-user-guide/4.2.-Performance-Monitoring-Counters-PMC)

| 绑核 | 整曲线 s | Job CPU s | giant s | G 树 s | 折叠 s | 主循环活跃核 | 主循环 MHz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1P | 61.17 | 56.59 | 6.99 | 10.14 | 6.06 | 1.00 | 3995 |
| 2P | 45.63 | 60.62 | 4.36 | 6.84 | 4.05 | 1.89 | 3990 |
| 4P | 41.63 | 70.17 | 4.25 | 4.73 | 3.20 | 3.67 | 3994 |
| 4E | 50.79 | 100.97 | 4.42 | 5.05 | 3.17 | 3.40 | 2971 |
| 6E | 51.09 | 129.98 | 4.59 | 4.67 | 2.81 | 5.08 | 2947 |
| 8E | 53.24 | 147.86 | 5.12 | 4.64 | 2.44 | 6.13 | 2938 |

2P→4P 的频率基本持平。giant 的平均活跃核从 2.00 升至 3.68，IPC 从 1.51 降至 1.06，每批退休指令增加 26%，L3 未命中增加 34%。后两批的续算点链从 2.31 降到 2.08 秒，首批每条点链另做独立梯形。G 树仍能利用更多线程，墙钟缩短约 31%，每批 L3 未命中规模近似持平。1–2T 的折叠采用低半部延迟归一化，4T 及以上样本走常规分支，跨此边界的折叠耗时包含算法分支差异。[giant 点链与折叠源码](../../src/ecm/stage2/cpu/gwpoly.cpp#L1585)

6E 和 8E 都运行六条 giant 续算链。首轮 8E 比 6E 多耗 17.88 CPU 秒，折叠缩短 0.37 秒，giant 增加 0.53 秒，G 树差异约 0.03 秒，三个主循环窗口总和接近。6E 的首次 Core 数据未覆盖完整主循环，250 ms 间隔补测得到 55.67 秒及主循环 IPC 1.03。4E、8E 的主循环 IPC 分别为 1.59 和 1.00。不同采集轮次有波动，6E 与 8E 的整曲线排序需复测。[6E 补测](../../data/experiments/gwpoly_hw_20261202/6e-ipc-slow/analyzed.json) · [递推链数量约束](../../src/ecm/stage2/cpu/gwpoly.cpp#L953)

保持 4P 的 Stage2 条件不变，在另一 CCX 的逻辑 CPU 17、19 分别加入两路复制。源和目标各 128 KiB 的复制用作 L2 内对照，另测源和目标各 64 MiB 的流式复制。按两种顺序各做一组，每组的 L2 对照、流式复制主循环分别为 11.81、14.36 秒与 10.11、21.18 秒。两组 4P 有效频率均约 4.0 GHz，每批核心内存或 I/O 来源填充均增加约 20%。流式复制下两组均减速，幅度差异较大，支持共享访存路径是扩展制约之一。核心填充事件覆盖回到这些核的缓存行，DRAM 控制器总读写带宽缺测。[正序 L2](../../data/experiments/gwpoly_hw_20261202/4p-fills-local/analyzed.json) · [正序流式](../../data/experiments/gwpoly_hw_20261202/4p-fills-stream/analyzed.json) · [反序 L2](../../data/experiments/gwpoly_hw_20261202/4p-fills-local-reverse/analyzed.json) · [反序流式](../../data/experiments/gwpoly_hw_20261202/4p-fills-stream-reverse/analyzed.json)

4P、8E 无复制压力的独立采样各一次，使用 uProf 对 Family 1Ah Model 24h 所属配置的后端停顿事件对 `0x43a2d6` 和 `0x4302d6`。主循环中，内存类事件占所测后端停顿事件分别约 73% 和 83%。4P 的 giant、G 树、折叠分别为 76%、70%、69%，8E 为 85%、81%、81%。该比例以所测后端停顿事件为分母。另采核心填充事件时，4P 和 8E 每批分别约有 8.50 亿和 11.88 亿次内存或 I/O 来源填充。单独的 SIMD/FMA 执行单元占用率仍待采集。[4P 停顿采样](../../data/experiments/gwpoly_hw_20261202/4p-backend/analyzed.json) · [8E 停顿采样](../../data/experiments/gwpoly_hw_20261202/8e-backend/analyzed.json) · [4P 填充](../../data/experiments/gwpoly_hw_20261202/4p-fills/analyzed.json) · [8E 填充](../../data/experiments/gwpoly_hw_20261202/8e-fills/analyzed.json) · [AMD 流水线指标定义](https://docs.amd.com/r/en-US/57368-uProf-user-guide/Pipeline-Utilization)

### 分阶段并行度与宽位工作区

沿用上述存档和 8192 MiB 双限。线程扫描使用 D840/P96、B2=291,059 和 DLL `d93830224dc789ae`。4P 的 4 条链与 3 条链各按正反顺序跑两次，giant 均值为 3.88 和 3.33 秒，首批均值为 2.20 和 1.75 秒。2 条链的单次结果为 3.93 秒，其中续算两批需 2.05 秒。8E 固定其他阶段后，G 树用 8、6、4 个 worker 各测一次，分别为 4.77、4.66、5.21 秒。折叠用 8、6、4 个线程分别为 2.77、2.93、3.43 秒。保留原阶段并行度，并将不超过六条 giant 链的首批种子改为一次带后继的梯形加相邻点差分加法。续算复用同一批槽位。[线程对照与 QPC 窗口](../../data/experiments/gwpoly_phase_20261202/)

G 树配对在片内轮换已用完的线性系数槽。投影紧凑整批至少四批且双副本超预算时，先预转置 R 并释放倒数原行，首批折叠完成后释放 Z 行，再预转置 F 并释放原 F，随后复建 Z 行。下降用预转置 R 对满行 H 做高半积。备有短尾时继续使用现有折叠路径。[G 树源码](../../src/ecm/stage2/cpu/gwpoly.cpp#L620) · [Prime95 F/R 预处理](../../.refactor/prime95/ecm.cpp#L9318)

4P 对照固定 D1050/P120、B2=552,824、1152K `3072×384 clm=1`，共四个满批。实验 DLL `bdb9a239b712acb7` 在同一程序中逐项启用改动，每档一次 NF。Windows 平衡电源计划，未测功耗或频率，整曲线计时包含重建和引擎清理、排除存档读取和发布。G 树轮换使 G 树时间从 7.28 降到 7.08 秒，加入共享种子后首批 giant 从 2.23 降到 1.41 秒。加入 F/R 替换后，三次续算折叠合计从 3.85 降到 3.77 秒，整曲线由 45.28 增至 46.10 秒，提交峰值从 7440.45 降到 7399.50 MiB。[基线](../../data/experiments/gwpoly_phase_20261202/short-control/summary.json) · [G 树轮换](../../data/experiments/gwpoly_phase_20261202/short-rotate/summary.json) · [共享种子](../../data/experiments/gwpoly_phase_20261202/short-seed/summary.json) · [F/R 替换](../../data/experiments/gwpoly_phase_20261202/short-replace/summary.json)

长测沿用上述 4P、D/P、FFT 布局和 8192 MiB 双限。请求 B2=5,000,000，实际凑整到 5,127,674，共 37 个满批。0.80.4（DLL `f6591ba45783d698`）和 0.80.5（DLL `31593ab44ddb58b9`）串行各测一次，均返回 NF。整曲线从 182.14 降到 178.89 秒（−1.8%），giant 从 39.49 降到 36.99 秒，G 树从 67.71 降到 67.66 秒，折叠从 45.64 降到 44.64 秒。Windows Job 提交峰值从 7445.02 降到 7404.51 MiB。这组长测包含三项改动的合计影响。[长测基线](../../data/experiments/gwpoly_phase_20261202/long-base/summary.json) · [长测新版](../../data/experiments/gwpoly_phase_20261202/long-final/summary.json)

实验 DLL `bdb9a239b712acb7` 在 D240/P32 的四满批样本中启用 F/R 替换，三个 GMP 叶值投影一致。M19116463 的合成保存点在射影分母出现非单位时回退到仿射，验证返回 Stage2 因子 10007。正式 0.80.5 在 8E、D840/P96 的 13 点短批上使用六条共享种子链和现有折叠路径，三个 GMP 叶值投影一致。[GMP 满批复核](../../data/experiments/gwpoly_phase_20261202/gmp-replace/summary.json) · [宽位因子回退](../../data/experiments/gwpoly_phase_20261202/factor-replay-verified/summary.json) · [GMP 短批复核](../../data/experiments/gwpoly_phase_20261202/tail-check/summary.json)

### 0.80.5 的流水线与 G 树分项

沿用 M19100069 存档、HX 370 Windows 平衡电源和 8192 MiB 双限，固定 D840/P96、实际 B2=291,059 及 1152K FFT。关闭运行时调优和 B2 凑整，4P、8E 各绑定同组逻辑核、关闭 SMT。0.80.5 GWNUM 31.6 DLL `31593ab44ddb58b9` 启用阶段窗，SHA-256 前缀 `CB63926226AAB2E8`。AMD uProf 6.0.1520 的 `pipeline_util` 以流水线槽为分母，按 QPC 汇总完整落在主循环内的多路计数。`3072×384 clm=1` 每组一次 NF。4P 内存类与计算类后端停顿分别占总槽的 46.5% 与 15.8%，8E 分别为 56.5% 与 15.1%。主循环平均活跃核为 3.47、5.65，有效频率约 4002、2944 MHz。4P G 树内存类后端停顿占总槽 45.0%，8E 的 1250 ms 采样只用于整段比较，G 树和折叠分别缺少完整阶段区间。未采功耗。该指标可定位停顿类型，无法由它换算 DRAM 总带宽。[阶段窗和计数](../../data/experiments/gwpoly_bw_20261202/analysis.json) · [AMD 指标说明](https://docs.amd.com/r/en-US/57368-uProf-user-guide/Pipeline-Utilization)

G 树细分使用同版插桩 DLL，SHA-256 前缀 `CEEE70BC74BD676F`，固定 `3072×384 clm=1`，每档一次 NF。4P、D1050/P120、实际 B2=552,824 的四个满批中，G 树合计 7.75 秒，片内分支 3.99 秒，片以上合并 3.74 秒，首项分母累乘及其他开销合计约 0.01 秒。8E、D840/P96、实际 B2=291,059 的三个满批中，三项分别为 1.85、2.20、0.01 秒，G 树合计 4.07 秒。该版本在上层任务减到两个时仍按节点分工，单任务才落到可用多线程 polymult 的根 context。每片底层配对约占片内累计 worker 时间的 27%–33%。[G 树数据](../../data/experiments/gwpoly_bw_20261202/analysis.json)

关闭 uProf 采集，使用同一阶段窗 DLL、D840/P96 和 B2=291,059 比较布局。4P 的 `3072×384 clm=1`、`192×6144 clm=4`、`128×9216 clm=4` 各一次，整曲线分别为 39.00、39.66、40.07 秒。8E 的前两种布局各一次，为 43.48、45.74 秒，`128×9216 clm=4` 两次为 44.14、43.75 秒。此次短区间的两个候选布局均未跑赢 `3072×384 clm=1`。4P 和 8E 在该布局上的主循环分别为 9.83、9.04 秒，整曲线仍以 4P 较快。[布局复测](../../data/experiments/gwpoly_bw_20261202/analysis.json)

SMBIOS 报告四个 32 位通道、配置速度 7500 MT/s，理论总带宽 120 GB/s。按上述绑核配置，用每线程独占的 64 MiB 源和 64 MiB 目标连续复制约 2 秒，按有效读取加写入统计。1P 为 71.42 GB/s，2P 为 79.79 GB/s，4P 两次为 78.14、78.15 GB/s，8E 两次为 73.40、74.78 GB/s。该数据是可达到的顺序复制吞吐，和 Stage2 的访存模式及计数口径不同。uProf 在此机仍无 UMC PMCs，DF 的 `memory` 指标不可用，HWiNFO 探针未取得共享读数。本轮 Stage2 的 DRAM 总读写带宽缺测。[内存配置](../../data/experiments/gwpoly_bw_20261202/memory-inventory.json) · [绑核复制](../../data/experiments/gwpoly_bw_20261202/stream_calibration.json) · [uProf 能力](../../data/experiments/gwpoly_bw_20261202/pcm-system-authorized.txt) · [AMD 带宽指标口径](https://docs.amd.com/r/en-US/57368-uProf-user-guide/4.5.-AMDuProfPcm-Command-Line-Options)

## 5M–19.1M 位 G 树上层分工

在系数 FFT 长度至少 256K、半节点宽度至少 16 的层，若有多个乘积且个数小于可用线程数，节点数至多为三个或至多为线程数的一半时，仿射和射影 G 树改用根 context 的 polymult 线程池逐节点处理。每次乘积内部按系数 FFT 数据行并行，短侧不满的节点也使用该线程池。系数存储和舍入门限沿用原规则。[分工与节点合并](../../src/ecm/stage2/cpu/gwpoly.cpp#L619)

HX 370 上用 σ=26 的 Edwards 保存点测 M5000011 和 M10000019，B1 分别为 8192、4096。固定 D1260/P144、紧凑整批布局和 8192 MiB 规划与进程提交硬限，关闭运行时调优及 B2 凑整。AVX-512 FFT 分别为 288K `768×384 clm=2`、560K `896×640 clm=1`，均走仿射 G 树。4P 绑逻辑 CPU 1、3、5、7，8E 绑 9、11、13、15、17、19、21、23，无 SMT。Windows 为平衡电源，未测频率或功耗。各次均为单曲线，用曲线重建至引擎清理的计时。

在 B2=500,000 的调度扫描中，0.80.6 基线 DLL `31593ab44ddb58b9` 与试验 DLL `05d6641938159395` 各一次 NF。4P 的 G 树分别由 1.52 降到 1.31 秒、3.17 降到 2.87 秒，基线与另一核池的试验构建部分重叠。8E 的两个位宽分别由 1.78 降到 1.28 秒、3.89 降到 2.84 秒，提交峰值各自处于 2213、4296 MiB 附近。[短程对照](../../data/experiments/gwpoly_gtree_20261202/analysis.json)

4P 的正式比较固定 B2=1,500,000，两个位宽均为八批。0.80.6 与 0.80.7（DLL `a1253e3d4be41330`）每档各一次 NF，交替新旧顺序。5M 位整曲线由 25.44 降到 24.97 秒，G 树由 3.76 降到 3.62 秒。10M 位整曲线为 55.56、55.57 秒，G 树为 7.56、7.65 秒。10M 样本的七个整批中，多数受影响的上层乘积在基线就能用满 polymult 线程池。两档的提交峰值均与基线相差不到 1 MiB。[正式对照](../../data/experiments/gwpoly_gtree_20261202/analysis.json)

10M 位另外在 8E、B2=500,000 上比较两次正式构建。两个版本均为两次 NF。G 树均值从 3.96 降到 3.71 秒，提交峰值均约 4296 MiB。整曲线的两组对照分别为 37.47 对 39.71 秒及 40.13 对 39.12 秒，两个样本组的整曲线变化方向不同。[8E 正式复测](../../data/experiments/gwpoly_gtree_20261202/analysis.json)

宽位回归沿用 M19100069 余因子保存点，4P、D1050/P120、B2=552,824、1152K `3072×384 clm=1`，共四个射影满批。相同版本各一次 NF。G 树由 7.90 降到 7.34 秒，整曲线由 50.79 降到 50.15 秒，进程提交峰值约 7400 MiB。[宽位回归](../../data/experiments/gwpoly_gtree_20261202/analysis.json)

0.80.7 的 GWNUM `composite-ring` 和 `M697` 自测通过。5M、10M、19.1M 位各验证一个短尾批，分别含 104、108、105 个 giant 点。每档启用 `--gw-check`，三个 GMP 叶值投影均匹配。[GMP 与性能结果](../../data/experiments/gwpoly_gtree_20261202/analysis.json) · [GWNUM 自测](../../data/experiments/gwpoly_gtree_20261202/selftest-final.log)

## HX 370 的 4E 与 8E

用生产 M19100069 余因子存档的首条 Edwards 曲线，σ=8223236764220426，B1=50,000，实际 B2=500,000。4E 绑定逻辑 CPU 9、11、13、15，8E 加上 17、19、21、23，均无 SMT。Windows 为平衡电源方案，未采有效频率及功耗。关闭 B2 凑整、运行时调优，串行测量。每个配置一条完整 NF。所有进程均受 8192 MiB Windows Job 提交硬限。对照版本 0.79.18 的 worker SHA-256 前缀为 `59a8d3a4c6e3139a`，GWNUM 31.6 DLL 标识为 `878233d1eb0a2741`。整曲线以内部结果记录的时间为准，包含曲线重建和引擎清理，排除读档和发布。[命令、日志和结果](../../data/experiments/gwpoly_hx370_scaling/)

0.79.18 在 8192 MiB 规划预算下，4E 自动选 D/P=630/72、10 个 G 块、64.98 秒，8E 自动选 D/P=420/48、23 个 G 块、82.50 秒。8E 固定 D/P=660/80 的紧凑整块用 12,288 MiB 规划预算通过准入，实际提交峰值为 7005.7 MiB。两种 8E 布局使用相同的 1152K AVX-512 系数 FFT。固定几何减少 G 块，将 G 树墙钟从 28.95 秒降到 12.08 秒，giant 从 12.35 降到 8.17 秒。固定 D/P=660/80 时，4E 和 8E 分别用时 73.94 和 66.15 秒，进程 CPU 时间则从 166.25 增至 203.94 秒。短区间的曲线重建、baby 共用求逆和叶积合并仍有串行部分。[自动选型](../../data/experiments/gwpoly_hx370_scaling/e-auto-baseline/) · [固定 D/P 对照](../../data/experiments/gwpoly_hx370_scaling/e-fixed-baseline/)

0.79.19 的 worker SHA-256 前缀 `89bfb8493ef779c9`、GWNUM DLL 标识 `fc604fbf50339832`。8 GiB 规划预算下，4E 自动用 D/P=630/72，整曲线 64.36 秒。8E 自动用 D/P=840/96、6 个 G 块和 6 条续算点链，整曲线 57.43 秒，峰值为 6635.1 MiB。相对旧版 8E 用时缩短 30.4%，相对新版 4E 缩短 10.8%。旧版到新版 8E 的 giant、G 树、折叠分别由 12.35、28.95、8.68 秒变为 6.75、8.85、4.84 秒，曲线重建仍约 11–12 秒。树层按任务量安排并行度。Baby 点链以一次梯形和一次差分加法生成相邻种子。评分对能容纳更多续算点链的整块布局计入一部分点步进收益。[最终自动对照](../../data/experiments/gwpoly_hx370_scaling/e-auto-delivery/) · [60 项正确性回归](../../data/experiments/gwpoly_hx370_scaling/regression-delivery/summary.json)

Windows 缓存拓扑显示这八个 E 核共享 8 MiB L3，单个 1152K GWNUM 系数槽约 9.14 MiB。uProf 驱动在本次会话返回拒绝访问，未采到当前样本的 L3 事件或 DRAM 带宽。[本机缓存拓扑](../../data/experiments/gwpoly_hx370_scaling/cache-topology.json) · [既有 3M 样本的 L3 实测](#uprof-60-的-l3-实测与线程分工)

## 19.56M 位原生梅森模数，4T / 8 GiB

M19561309 原模数，Edwards σ=26，B1=4096，所有对照读取同一个 Stage1 保存点。Ryzen AI 9 HX 370，Windows，4T 绑定逻辑 CPU 1、3、5、7，规划预算 8192 MiB，Windows Job 单进程提交硬限 8192 MiB，关闭 B2 凑整和运行时调优。整曲线计时包含曲线重建和引擎清理，排除读档及结果发布。每档一次，未采集功耗与频率。[输入与命令](../../data/experiments/gwpoly_195m/rank_5m/command.json)

固定实际 B2=44,000、D/P=330/40、1,179,648 点系数 FFT，0.79.15 `29420437a6988615` / GWNUM DLL `b3d816101e6fd0fc` 与 0.79.16 开发构建 `1433d2c607cb460b` / DLL `e935b40bb0516cc6` 均返回 NF。整曲线从 31.68 秒降到 24.70 秒。Giant 墙钟从 14.40 秒降到 2.02 秒，主循环 GMP 求逆从 3 次降到 0 次，峰值提交内存从 4202.60 降到 2861.44 MiB。布局也从分段树切换为紧凑整块，故整曲线差值含布局收益和开销。新版短程样本与另一核心池的检查有重叠。[仿射基线](../../data/experiments/gwpoly_195m/affine_44000/) · [射影版](../../data/experiments/gwpoly_195m/interleaved_measured_44000/)

中间开发构建 `ac09367e4577dccc` / DLL `7a9e3607a83013b0` 在实际 B2=5,000,000 下自动选 D/P=660/80、紧凑整块和 1,179,648 点 FFT，共处理 82 个 G 块和 6495 个 giant 点。完整 NF 用时 435.42 秒，峰值提交内存 5454.66 MiB。引擎分项为 giant 167.95 秒、G 树 160.80 秒、折叠 75.83 秒，主循环 GMP 求逆为零。该次长跑与另一核心池上的部分构建及正确性测试有重叠。[完整样本](../../data/experiments/gwpoly_195m/rank_5m/)

采用四条交错点链的 0.79.16 开发构建 `1433d2c607cb460b` / DLL `e935b40bb0516cc6` 保持相同 D/P、FFT 和覆盖范围，完整 NF 用时 365.65 秒，峰值提交内存 5381.27 MiB。Giant 墙钟为 76.58 秒，G 树为 172.13 秒，折叠为 84.42 秒，其余阶段合计约 32.53 秒。工作线程累计步进时间从 531.13 降到 263.59 秒。两次长跑均与另一核心池的检查有重叠，样本仅各一次。[四点链完整样本](../../data/experiments/gwpoly_195m/interleaved_5m/)

在固定 B2=500,000、D/P=660/80 和紧凑整块的对照中，按顺序各跑一条曲线，均返回 NF。将 G 树中层的独立卷积分给多个线程后，构建 `5959e21068ca68e4` / DLL `bc059586c87f2f62` 的 G 树用时从 15.66 降至 12.16 秒，整曲线从 58.02 降至 55.32 秒，进程提交峰值基本相同，均约 5381 MiB。两次运行期间，另一核心池也在执行正确性检查。[四点链版](../../data/experiments/gwpoly_195m/ab_500k_interleaved/) · [G 树并行版](../../data/experiments/gwpoly_195m/ab_500k_parallel/)

四点链构建 `1433d2c607cb460b` 在逻辑 CPU 9、11、13、15 上分别做一次 B2=650,000 的紧凑整块内存探针。临时将规划预算设为 10,240 MiB，进程仍受 8192 MiB 提交硬限。D/P=840/96、1050/120 均完整返回 NF，规划量分别为 8680.66 和 10010.80 MiB，实测峰值为 6225.08 和 7490.75 MiB。这为进一步缩小规划余量提供了依据，仍需验证更长区间和其他布局的峰值。[D840](../../data/experiments/gwpoly_195m/memory_probe_d840/) · [D1050](../../data/experiments/gwpoly_195m/memory_probe_d1050/)

G 树并行版在同一组 4P 核上另跑一次 B2=500,000、D/P=1050/120，沿用 10,240 MiB 规划预算和 8192 MiB 进程提交硬限，峰值为 7545.88 MiB。相对 D660，G 块从 9 降为 4，giant、G 树和折叠合计从 28.59 降至 22.98 秒，初始化却从 14.69 增至 21.40 秒，整曲线从 55.32 增至 60.08 秒。这个区间的 D1050 起点较早，未启用跨块种子。更大 D 是否有利取决于区间长度和布局，默认内存配置保留 D660。[强制 D1050 对照](../../data/experiments/gwpoly_195m/ab_500k_d1050/)

G 树并行版的 60 项 CPU Stage2 回归通过。M19561309 用 B2=36,000、D/P=480/64 另做一条带 `--gw-check` 的正确性验证，四条点链续算跨越满块及四根短尾，直接梯形对照和三处 GMP 叶值投影均通过。该验证在逻辑 CPU 17、19、21、23 上运行，其耗时不计入性能对照。[CPU 回归](../../data/experiments/gwpoly_195m/regression_parallel/summary.json) · [四点链 GMP 验证](../../data/experiments/gwpoly_195m/parallel_checked_four_tail/)

所给 Prime95 日志中的 19.1M 样本使用配对 Stage2，实际 B2=500,220，初始化、主计算及最终 GCD 合计 48.35 秒。对应的 B2≈5M 多项式样本来自 3.03M 位输入。19.56M 位的多项式性能仍待同输入 Prime95 样本验证。[Prime95 日志](../../tools/benchmarks/prime95_stage2/screen.log)

### 固定开销与整块预转置

同一输入及绑核重跑提交版 0.79.16，CPU worker `5959e21068ca68e4`、DLL `bc059586c87f2f62`。实际 B2=5,000,000、D/P=660/80，82 块，完整 NF 用时 282.17 秒。按阶段约每 40 毫秒采样进程私有提交量。Baby、建 F 树、求倒数、主循环和下降的采样峰值分别为 2905、2940、3338、5381 和 3267 MiB。Windows Job 记录的整进程峰值为 5381.45 MiB。采样峰值可能漏过持续时间短于采样周期的分配。长跑与另一核心池的部分构建和检查有重叠。[基线及阶段内存](../../data/experiments/gwpoly_195m/rev17_baseline_5m/)

同条件下，0.79.17 开发构建 `49880f5c4c22f9f3` / DLL `be4ed9064ee85fe8` 自动选择 D/P=1050/120。规划 8151.43 MiB，实测整进程峰值 7491.71 MiB。实际处理 37 个 G 块、4330 个 giant 点，完整 NF 用时 231.95 秒，单次对照缩短 17.8%。Giant、G 树和折叠分别从 66.13、114.24、74.66 秒降到 50.22、90.41、58.11 秒。扩大 D 后其余阶段合计从 27.15 增至 33.20 秒。Baby、建 F 树、求倒数、主循环和下降的采样峰值分别为 3638、4263、4717、7492 和 4480 MiB。长档规划余量不足以同时保留 F/R 预转置副本。此样本与另一核心池的检查有重叠。[新版全程和阶段内存](../../data/experiments/gwpoly_195m/rev17_auto_5m/) · [预算和自动选型预检](../../data/experiments/gwpoly_195m/rev17_plans.json)

在实际 B2=500,000、固定 D/P=660/80 的同核串行对照中，两版各跑一条，均返回 NF。0.79.17 的两份开发 DLL `f7a2624ebf0ff1db` 与 `7db4a16c4fab1417` 分别关闭、开启整块 F/R 预转置，CPU worker 均为 `49880f5c4c22f9f3`。规划预算 10,240 MiB，进程硬限仍为 8192 MiB。预转置耗时 0.24 秒，折叠合计从 7.84 降到 7.24 秒，整曲线从 52.79 降到 51.30 秒，提交峰值从 5380.65 增到 6815.32 MiB。短尾沿用原系数，两条都包含短尾。[关闭预转置](../../data/experiments/gwpoly_195m/rev17_core_500k/) · [开启预转置](../../data/experiments/gwpoly_195m/rev17_pre_500k/)

8 GiB 默认规划下，实际 B2=500,000 的最终候选与 0.79.16 串行各跑一条，都自动选择 D/P=660/80 并返回 NF。整曲线从 52.02 降到 49.77 秒，扣除 giant、G 树和折叠后的耗时从 25.39 降到 23.15 秒。F 树打包和解包累计从 3.96 降到 2.16 秒，下降从 6.75 降到 5.10 秒。新版因保留 F/R 预转置副本，提交峰值为 6814.77 MiB。这个配对的折叠耗时约为 7.3 秒，预转置的单项收益见上面的独立对照。[提交版](../../data/experiments/gwpoly_195m/rev17_baseline_500k/) · [最终候选](../../data/experiments/gwpoly_195m/rev17_auto_500k/)

同一 0.79.17 开发构建在相同 4T 和 8 GiB 条件下，另以实际 B2=500,000 各跑一条强制计划。D/P=1050/120 整块用时 46.99 秒，D/P=840/96 半块用时 120.09 秒，其中 12 次 GMP 求逆合计 50.07 秒。相对自动 D660，静态评分将 D1050 排得更慢，这组单次实测顺序相反。半块计划按实际布局复评分后从这组运行时调优候选中移除。[D1050 整块](../../data/experiments/gwpoly_195m/audit_short_1050_full/) · [D840 半块](../../data/experiments/gwpoly_195m/audit_short_840_half/)

最终候选通过 60 项 CPU Stage2 回归。M19561309 的 B2=65,670 实测用 D/P=330/40，F/R 预转置启用，覆盖四个满块和 29 根短尾，直接梯形和三处 GMP 叶值投影通过。[回归报告](../../data/experiments/gwpoly_195m/rev17_regression/summary.json) · [宽位 GMP 复核](../../data/experiments/gwpoly_195m/rev17_pre_checked_65k/)

## 3.03M 位短区间多项式

Ryzen AI 9 HX 370 上用逻辑 CPU 1、3、5、7，4T、8192 MiB 规划预算。M3033533 去掉已知因子 97073057、527834743、1838320999，Edwards σ=8473112679700775，B1=120。ECM-ELF 0.79.14 的 CPU worker SHA-256 前缀 `475a7bc218227a9b`，GWNUM 31.6 DLL 前缀 `37277df133458ca5`。计时从曲线重建到引擎清理，排除读档及结果发布。未采集功耗与频率。

实际 B2=5,000,000 时，本地 CPU/GPU 合并版 `c63111179fcaf696` 搭配 DLL `b3d816101e6fd0fc` 自动选择 D/P=3990/432、196608 点系数 FFT 和保留两层的分段树，规划内存为 7710.4 MiB。三次完整 NF 分别为 19.17、18.50、18.72 秒，中位数 18.72 秒。该次样本的曲线重建和引擎初始化合计 4.95 秒，giant、G 树及折叠合计 8.89 秒，缩放、下降与叶值 GCD 合计 4.80 秒。紧凑整块对照的规划内存为 4676.5 MiB，独立 CPU 版三次完整 NF 为 18.21、18.39、22.15 秒。[逐次日志](../../data/experiments/gwpoly_wide_dec1/)

固定同一个 D/P、FFT、紧凑整块布局及 B2=5,685,750，基线 CPU worker `f233bbd6ec3ad36e`、DLL `75810278868b00c3` 与 0.79.14 各跑一次，整曲线分别为 28.06 和 19.27 秒，均为 NF。提供的 Prime95 多项式样本在这个实际 B2 下为 4.008 秒初始化、10.785 秒主阶段和 0.263 秒 GCD，合计 15.056 秒。[配对基线](../../data/experiments/gwpoly_wide_dec1/matched_base.log) · [当前样本](../../data/experiments/gwpoly_wide_dec1/current_equal_b2.log)

同台机器、同 4T 绑核和预算下，M19100069 余因子（已知因子 512243489409844207）用 σ=8223236764220426、B1=50,000、B2=50,500 做阶段隔离。基线和开发构建分别各取一次，GMP 曲线重建 44.69 秒，GWNUM 重建 7.74 秒。两条都完成该短区间并返回 NF。[基线](../../data/experiments/gwpoly_wide_dec1/wide_base_4p.log) · [重建对照](../../data/experiments/gwpoly_wide_dec1/verified_wide_init.log)

同一 19.1M 存档用最终开发构建和实际 B2=5,000,000 做一次限时探针。自动选 D/P=330/40，需要 325 个 G 块，60 秒内完成 6 块。该探针与回归和构建有重叠，只用来确认完整曲线尚未达到 20 秒。[限时探针](../../data/experiments/gwpoly_wide_dec1/current_19m_prefix.log)

## 2T 宽系数分工

Ryzen AI 9 HX 370 上，M3033533 在实际 B2=800 万时，原实现 2T 整曲线用 40.73 秒，4T 用 34.65 秒。2T 和 4T 的 giant 分别为 10.63 和 9.55 秒，12 次 GMP 求逆合计均约 4.2 秒。G 树从 7.10 降至 4.98 秒，H 折叠从 5.42 降至 3.62 秒。两个线程档的 P=384 均低于原 baby 并行门槛，baby 分别耗时 3.26 和 3.23 秒。这里的 4T 总收益主要来自多项式阶段。使用 0.72.22 的 GWNUM 31.6 DLL `b41acdc523576065`，每档一次，2T 绑逻辑 CPU 1、3，4T 绑 1、3、5、7。[2T 原始记录](../../data/experiments/cpu_stage2_2t/baseline_3m_8m_2t/summary.json) · [4T 原始记录](../../data/experiments/cpu_stage2_2t/baseline_3m_8m_4t/summary.json)

2T 且系数 FFT 长至少 65536 时，baby 分段门槛降至 128 根，让 P=384 的两段各自步进、归一化。在同样的线程和 FFT 条件下，紧凑布局可沿用单线程 H 折叠的延后归一化路径。低项仍需通过 AVX-512、环形载体及安全余量检查。延后归一化避免低项从 FFT 域往返一次，高项仍先归一化并参与商多项式计算。[阈值与折叠条件](../../src/ecm/stage2/cpu/gwpoly.cpp)

在相同实验 DLL `854e5f485daed747` 上单独切换四个候选。实际 B2=360 万时，第二次基线的 baby 是 3.26 秒，减小分段门槛后为 1.98 秒。两档 B2 下，H 延后归一化将折叠从 2.19 缩至 2.00 秒，以及从 5.41–5.59 缩至 5.06 秒。跨批复用上一批末尾两点在 800 万档将步进线程秒从 8.66–9.12 降至 7.51，giant 墙钟只从 10.39–10.82 降至 10.18 秒。另一段仍需走种子梯形，GMP 求逆次数也保持 12 次。将 G 树分片从 32 根改为 64 根，360 万档的 G 树约 3.12 秒。跨批种子和大分片均未接入。360 万档第一次基线用 33.40 秒，多个阶段同时变慢，其余对照约 27–28 秒，避免用这次偏慢的基线估计收益。[单项筛选、重复基线和命令](../../data/experiments/cpu_stage2_2t/)

下表合并两项优化，基线使用实验 DLL 的默认路径，优化使用半块对照 DLL `8b5e84f6405aa114`。M3033533 余因子为 3033447 位，B1=50000、σ=85473165105590。M2813323 余因子为 2813251 位，B1=250000，沿用 [4E 分项实验的存档](../../data/experiments/cpu_stage2_f_conversion/e4_1_mode0/command.json)。固定 D/P=3570/384、AVX-512 系数 FFT 196608、紧凑半块、2T 绑定逻辑 CPU 1、3、4096 MiB 规划预算及 Windows Job 进程提交硬限。关闭 B2 凑整和调优，串行测量并避开编译，未采频率和功耗。整曲线从重构到引擎清理，分项用引擎阶段墙钟，均返回 NF。[配置、命令和逐样本结果](../../data/experiments/cpu_stage2_2t/)

| 输入 · 实际 B2 | 配对 | Baby 秒，原 → 优化 | H 折叠秒，原 → 优化 | 整曲线秒，原 → 优化 |
|---|---|---:|---:|---:|
| M3033533 · 8,000,000 | 先优化 | 3.22 → 2.07 | 7.13 → 5.30 | 45.95 → 40.66 |
| M3033533 · 8,000,000 | 先原版 | 3.05 → 2.08 | 5.31 → 5.50 | 39.56 → 40.21 |
| M3033533 · 19,602,870 | 先原版 | 3.30 → 2.07 | 13.72 → 12.69 | 73.69 → 73.07 |
| M2813323 · 3,600,000 | 先优化 | 3.02 → 1.91 | 2.12 → 1.97 | 26.39 → 25.25 |

四个配对的 baby 都缩短约 32%–37%，进程提交峰值相差不到 2 MiB。800 万档两组的整曲线变化方向不同，G 树和 giant 也有波动。长档仍有约 25 秒 giant 时间，累计 27 次求逆。两项优化对长档的整曲线收益约 0.9%，M2813323 短档约 4.3%。

半块对照 DLL 在 M3033533／B2=245 万和 M2813323／B2=360 万上分别用 `--gw-check` 验证。两档都启用延后折叠，覆盖满块和分别为 290、172 根的短尾。baby 和 giant 抽样与直接梯形一致，三个 GMP 叶值投影通过，返回 NF。[M3033533 正确性](../../data/experiments/cpu_stage2_2t/check_3m/summary.json) · [M2813323 正确性](../../data/experiments/cpu_stage2_2t/check_m281/summary.json)

### 2T 紧凑整块分母

沿用前述绑核、输入、D/P、FFT 和 4 GiB 硬限，用同一 GWNUM 31.6 DLL `8b5e84f6405aa114` 每档先跑整块再跑半块，均返回 NF。这个对照的延后折叠仅在半块启用。整块把两个半批合成一个分母批，两段各只需一次种子梯形，再共用一次 GMP 求逆。

| 输入 · 实际 B2 | 求逆次数，半块 → 整块 | Giant 秒，半块 → 整块 | 整曲线秒，半块 → 整块 | 进程提交峰值 MiB，半块 → 整块 |
|---|---:|---:|---:|---:|
| M3033533 · 19,602,870 | 27 → 14 | 26.22 → 19.29 | 73.45 → 65.99 | 3319.5 → 3625.6 |
| M2813323 · 3,600,000 | 6 → 3 | 4.71 → 3.54 | 26.80 → 25.32 | 3288.4 → 3594.0 |

长档 giant 缩短 26.4%，其中 GMP 求逆合计从 9.61 降至 5.09 秒，步进从 23.37 降至 18.73 线程秒。长短两组整曲线分别缩短 10.2% 和 5.5%，进程提交峰值各增加约 306 MiB。[M3033533 半块](../../data/experiments/cpu_stage2_2t/layout_3m_compact/summary.json) · [M3033533 整块](../../data/experiments/cpu_stage2_2t/layout_3m_compact-full/summary.json) · [M2813323 半块](../../data/experiments/cpu_stage2_2t/layout_m281_compact/summary.json) · [M2813323 整块](../../data/experiments/cpu_stage2_2t/layout_m281_compact-full/summary.json)

自动规划在进入紧凑布局后，允许 GW 系数槽至少 512 KiB 的 2T 先尝试整块分母。正式 DLL `1fc48eb4758f1d7e` 用 M3033533 验证 4096 MiB 下自动选择整块，规划量为 4055.3 MiB。固定同一 D 并收紧至 3900 MiB 时，自动选择半块，规划量为 3730.7 MiB，显式指定整块时拒绝该计划。[自动选型与预算预检](../../data/experiments/cpu_stage2_2t/plans.log)

正式 DLL 的整块同样启用符合安全余量的延后折叠。长档自动布局复核一条曲线，整曲线为 63.09 秒，giant 为 18.18 秒，H 折叠为 12.03 秒，进程提交峰值为 3625.9 MiB，仍执行 14 次求逆。B2=245 万的自动整块 `--gw-check` 覆盖 384 根满块和 290 根短尾，baby、giant 和三个 GMP 叶值投影均一致，结果为 NF。55 项 CPU Stage2 回归通过。[长档自动布局](../../data/experiments/cpu_stage2_2t/auto_long/summary.json) · [自动整块正确性](../../data/experiments/cpu_stage2_2t/auto_checked/summary.json) · [回归报告](../../data/experiments/cpu_stage2_2t/auto_regression/summary.json)

## uProf 6.0 的 L3 实测与线程分工

Ryzen AI 9 HX 370 在 Hyper-V `hypervisorperfmon=System` 下重启后，AMD uProf 6.0.1520 报告 6 个 Core、4 个 L3、4 个 DF PMC，APERF、MPERF 和 IRPERF 可用。L3 已实际采到访问与未命中。UMC PMC 仍为 0，`memory` 指标未列出，`--config df` 也缺少本机型号的内置配置。因此直接 DRAM 读写带宽缺测。[重启后的能力与采集探测](../../data/experiments/cpu_stage2_bandwidth_uprof6/) · [AMD 的 Windows 采集条件](https://docs.amd.com/r/en-US/57368-uProf-user-guide/4.4.1.-Windows)

沿用下节相同的两个 Edwards 存档、B2、D/P、系数 FFT、物理核和 4 GiB 硬限。DLL `0509b47e1ce2ebad` 使用 GW 共用求逆，4T 紧凑 giant 以四段分工作为基线。每格一次，分时串行测量，避让编译，未采 CPU 功耗。用 uProf 内置 L3 配置的访问、未命中事件和 HX 370 的核心填充事件，每约 100 ms 采样一次。L3 计数覆盖目标所在的大核 CCX，核心计数只汇总绑核列表。将 uProf 原始采样的 QPC 时间戳与引擎阶段窗对齐，只纳入完整落在窗内的区间，并与 CSV 的时间与计数逐行核对。有效频率按 PDH 的活跃时间加权。[命令、原始计数与对齐脚本](../../data/experiments/cpu_stage2_bandwidth_uprof6/)

| 负载 | 线程 | 阶段秒 | GHz | L3 未命中（百万/秒） | L3 未命中率 | 内存或 I/O 来源的核心填充（百万行/秒） | IPC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16k H 折叠 | 1 | 5.602 | 4.004 | 61.88 | 10.0% | 42.74 | 2.02 |
| 16k H 折叠 | 2 | 3.434 | 4.001 | 222.06 | 22.3% | 100.67 | 1.69 |
| 16k H 折叠 | 4 | 3.360 | 4.001 | 371.74 | 35.2% | 169.83 | 1.05 |
| 3M giant | 1 | 32.438 | 4.004 | 55.90 | 22.3% | 9.82 | 2.51 |
| 3M giant | 2 | 22.922 | 3.975 | 118.13 | 31.3% | 27.45 | 2.39 |
| 3M giant | 4 | 21.359 | 3.967 | 235.97 | 46.6% | 75.00 | 1.69 |

16k H 折叠从 2T 到 4T 只缩短 2.2%，L3 未命中速率却增加约 67%，IPC 从 1.69 降至 1.05。3M giant 从 2T 到 4T 缩短 6.8%，L3 未命中速率约翻倍。两档的有效频率变化都小。3M 的三个线程档均执行 27 次求逆，求逆合计约 9.1 秒，步进从 15.96 增到 32.71 线程秒。结合下节的流式压力对照，结果支持缓存和共享内存访问制约扩展。核心填充只记录指定来源返回到核心的缓存行，整机读、写流量及 DRAM 饱和程度仍需对应的控制器或 DF 事件。[16k 4T 对齐数据](../../data/experiments/cpu_stage2_bandwidth_uprof6/16k_4t/aligned.json) · [3M 4T 对齐数据](../../data/experiments/cpu_stage2_bandwidth_uprof6/3m_4t/aligned.json)

### 16k H 折叠的线程分工实验

沿用 16k、实际 B2=440 亿的固定条件，每种策略测两次。全曲线允许 4T，仅修改 H 折叠。2T 限制用 DLL `0e71215e53b369c7` 测试，3T 和 4T 协作由 DLL `331a529703681cb4` 测试。4T 协作时，线程共同处理同一条多项式 FFT 数据行。每组按正反顺序执行，表中为两次均值，与各自同 DLL 的默认路径配对。[两轮 H 分工原始记录](../../data/experiments/cpu_stage2_bandwidth_uprof6/)

| H 折叠策略 | H 折叠秒，默认 → 候选 | H 的 L3 未命中（百万/秒），默认 → 候选 | 整曲线秒，默认 → 候选 | Job CPU 秒，默认 → 候选 |
|---|---:|---:|---:|---:|
| 限 2T | 3.419 → 3.547 | 414.0 → 251.7 | 10.86 → 11.02 | 31.94 → 27.84 |
| 限 3T | 3.779 → 3.705 | 435.5 → 411.6 | 11.13 → 11.04 | 32.84 → 31.47 |
| 4T 协作处理单行 | 3.779 → 4.929 | 435.5 → 124.5 | 11.13 → 12.22 | 32.84 → 27.13 |

限 2T 以约 1.5% 的整曲线时间换来约 13% 的 CPU 时间节省。4T 协作把 H 的 L3 未命中速率降低约 71%，但折叠变慢约 30%，折叠窗口平均只活跃约 1.8 核。限 3T 的整曲线变化小于 1%。默认 H 分工保持不变。[限 2T](../../data/experiments/cpu_stage2_bandwidth_uprof6/h2_44b_r1/summary.json) · [限 3T](../../data/experiments/cpu_stage2_bandwidth_uprof6/hs_three_r1/summary.json) · [4T 协作](../../data/experiments/cpu_stage2_bandwidth_uprof6/hs_coop_r1/summary.json)

### 3M giant 的梯形坐标复用

用 DLL `0e71215e53b369c7` 在同一 M3033533 存档和 4T 条件下比较。候选让差分加法直接写入独立输出，再交换梯形中的坐标引用，省去中间坐标的复制。D/P、FFT、分母槽数与实际 B2 一致，每档一对。目标阶段的有效频率均约 3.95–3.97 GHz。

| 实际 B2 | Giant 秒，原路径 → 复用 | Giant 的 L3 未命中（百万/秒），原路径 → 复用 | 整曲线秒，原路径 → 复用 |
|---:|---:|---:|---:|
| 3,600,000 | 4.282 → 4.525 | 178.00 → 160.26 | 23.69 → 23.82 |
| 8,000,000 | 9.818 → 9.258 | 184.38 → 181.63 | 34.83 → 33.44 |
| 19,602,870 | 22.483 → 22.396 | 218.27 → 183.47 | 57.14 → 57.83 |

三个 B2 档的 L3 未命中速率均下降。长档下降约 16%，giant 墙钟只缩短约 0.4%，整曲线时间增加约 1.2%。梯形保留原实现。[长档原路径](../../data/experiments/cpu_stage2_bandwidth_uprof6/ladderbase_19m/aligned.json) · [长档复用](../../data/experiments/cpu_stage2_bandwidth_uprof6/ladderreuse_19m/aligned.json)

### 4T 紧凑半块的 giant 分工

紧凑半块中，各段需独立生成种子梯形，再在整批共用一次求逆。4T 时将 giant 每批最多分成三段，G 树、H 折叠和其他阶段沿用原线程数。用同一 DLL `465a5fbd68e2a94f` 比较 M3033533 的两档实际 B2，每档先测三段、再测四段，沿用 192 个分母槽。

| 实际 B2 | Giant 秒，四段 → 三段 | 步进线程秒，四段 → 三段 | Giant 的 L3 未命中（百万/秒），四段 → 三段 | 整曲线秒，四段 → 三段 |
|---:|---:|---:|---:|---:|
| 8,000,000 | 9.827 → 9.150 | 14.440 → 10.611 | 189.28 → 170.22 | 33.87 → 33.68 |
| 19,602,870 | 21.905 → 20.682 | 34.030 → 24.747 | 206.05 → 180.54 | 57.35 → 55.59 |

三段分别缩短 giant 6.9% 和 5.6%，求逆次数保持为 12 和 27。长档整曲线缩短 3.1%，Job CPU 时间从 125.45 降至 120.53 秒，进程提交峰值从 3400.4 降至 3360.7 MiB。正式策略仅用于配置 4T 的紧凑半块。[长档四段](../../data/experiments/cpu_stage2_bandwidth_uprof6/giant4_19m/summary.json) · [长档三段](../../data/experiments/cpu_stage2_bandwidth_uprof6/giant3_19m/summary.json) · [逐档硬件样本](../../data/experiments/cpu_stage2_bandwidth_uprof6/)

正式 DLL `b41acdc523576065` 在实际 B2=2,450,000 下覆盖一个 384 根满块和一个 290 根短尾。短尾每半块 145 根，无法均分为三段。各段首尾与直接梯形一致，三个 GMP 叶值投影通过，返回 NF，进程提交峰值为 3300.5 MiB。55 项 CPU Stage2 回归全部通过。[宽位投影](../../data/experiments/cpu_stage2_bandwidth_uprof6/final_projection/summary.json) · [CPU Stage2 回归](../../data/experiments/cpu_stage2_bandwidth_uprof6/regression/summary.json)

## H 折叠的内存压力与 giant 分项

在 Ryzen AI 9 HX 370 上用 GWNUM 31.6、计时 DLL `ddce882d7d8591e1` 逐次运行独立求逆基线。1T 绑逻辑 CPU 1，2T 绑 1、3，4T 绑 1、3、5、7。规划预算和 Windows Job 单进程提交量硬限均为 4096 MiB。关闭 B2 凑整和运行时调优，避让编译。每格一次，整曲线计入重构至引擎清理。未采集 CPU 功耗。[逐次命令与样本](../../data/experiments/cpu_stage2_bandwidth_07221/)

16k 使用 M16319 的 16272 位余因子，B1=1000、σ=26、实际 B2=44,000,000,000、D/P=210210/20160，AVX-512 系数 FFT 长 896，共 10 块，保留完整 F 树。3M 使用 M3033533 的 3033447 位余因子，B1=50000、σ=85473165105590、实际 B2=19,602,870、D/P=3570/384，FFT 长 196608，共 14 块。三个线程档都固定紧凑 F 树和 192 个分母槽。[16k 输入](../../data/experiments/cpu_stage2_bandwidth_07221/base_16k_4t/command.json) · [3M 输入](../../data/experiments/cpu_stage2_bandwidth_07221/base_3m_4t/command.json)

有效频率由 Windows PDH 的 `% Processor Performance` 乘以 2 GHz 标称频率估计。采样约每 100 ms 一次，只汇总完整落在目标阶段时间窗内的区间，按核活跃时间加权。目标阶段各线程档的有效频率估计均约 4.0 GHz。AMD uProf PCM 5.3.521 对本机 Family 1Ah Model 24h 报 `Missing configuration file - unsupported processor model`。直接 DRAM 读写带宽与 L3 未命中暂缺。[采样脚本](../../data/experiments/cpu_stage2_bandwidth_07221/bench.py) · [PCM 能力探测](../../data/experiments/cpu_stage2_bandwidth_07221/uprof-pcm-probe.txt)

计时 DLL 用 `ECM_GWPOLY_TIMELINE` 构建，记录各块的 giant 和 H 折叠时间窗。重启后启用的 L3 计数和 DF 配置探测见 [uProf 6.0 实测](#uprof-60-的-l3-实测与线程分工)。

| 线程 | 16k H 折叠秒（GHz） | 折叠窗口平均活跃核 | 3M giant 墙钟秒（GHz） | 3M 步进线程秒 | 3M 归一化线程秒 | 3M GMP 求逆线程秒（次数） |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.896（4.003） | 1.00 | 38.560（4.006） | 18.824 | 8.285 | 10.808（27） |
| 2 | 3.868（4.000） | 1.99 | 26.002（4.001） | 22.202 | 8.230 | 19.481（53） |
| 4 | 3.755（4.005） | 3.97 | 25.638（3.996） | 37.554 | 8.744 | 42.202（105） |

Giant 的步进含种子梯形，归一化含前缀和反向扫描及进出 GW 格式的转换，求逆只计 `mpz_invert`。三项由各 worker 记录耗时再求和，线程同时执行的时间会重叠。Giant 墙钟还含缓冲分配与线程汇合。[计时实现](../../src/ecm/stage2/cpu/gwpoly.cpp)

4T 另在两个共享独立 L3 的小核（逻辑 CPU 17、19）上用同一复制循环施压。对照每核反复复制 256 KiB，源和目标可留在 1 MiB L2。流式组每核复制 64 MiB。两组的大核有效频率估计均约 4.0 GHz，每种负载各测一次。[16k 缓存对照](../../data/experiments/cpu_stage2_bandwidth_07221/cache_16k_4t/summary.json) · [16k 流式对照](../../data/experiments/cpu_stage2_bandwidth_07221/stream_16k_4t/summary.json) · [3M 缓存对照](../../data/experiments/cpu_stage2_bandwidth_07221/cache_3m_4t/summary.json) · [3M 流式对照](../../data/experiments/cpu_stage2_bandwidth_07221/stream_3m_4t/summary.json)

- 16k 的 H 折叠从 4.046 秒增到 6.034 秒（+49.1%）。无额外负载时从 2T 到 4T 只缩短 2.9%，4T 平均占用 3.97 核。这组对照支持 H 折叠受共享内存吞吐限制。
- 3M 的 giant 墙钟从 26.273 秒增到 33.788 秒（+28.6%）。步进从 38.749 增到 60.637 线程秒（+56.5%），分母归一化从 9.142 增到 11.855 线程秒（+29.7%），求逆从 45.010 增到 46.606 线程秒（+3.5%）。额外流式负载主要拖慢步进和归一化。无额外负载时，2T 到 4T 的求逆次数从 53 增到 105，巨步墙钟只缩短 1.4%。

流式负载的逻辑复制吞吐约 55.5–59.6 GB/s，按每次复制的源读和目标写字节合计。该值描述施加的负载。Stage2 的 DRAM 流量和内存控制器饱和程度仍需硬件计数器确认。

16k 在同一 4T、实际 B2 和硬限下试测更大的 D/P。210210/20160、240240/23040、270270/25920 各一次，G 块为 10、8、6，H 折叠分别为 3.628、4.753、4.097 秒，整曲线为 11.08、12.08、12.30 秒。最大一档把系数 FFT 从 896 推到 1024。两个候选的折叠成本都上升，保留这组样本的 210210/20160。 [原几何](../../data/experiments/cpu_stage2_bandwidth_07221/geometry_16k_4t_D210210/summary.json) · [240240](../../data/experiments/cpu_stage2_bandwidth_07221/geometry_16k_4t_D240240/summary.json) · [270270](../../data/experiments/cpu_stage2_bandwidth_07221/geometry_16k_4t_D270270/summary.json)

### 紧凑 giant 分母共用求逆

紧凑布局中，同一分母批次的 worker 分别计算各自的前缀乘积，再用 GW 格式合并，只把总乘积转换给 GMP。沿批次反向分配各 worker 的负逆元后，各自完成归一化。各段保留原分母供因子恢复，分母槽数与 G 块几何沿用原计划。把每段乘积转换到 GMP 再合并的实验也减少了求逆次数，但 4T 长档 giant 从 25.301 增至 28.796 秒，整曲线从 60.98 增至 64.62 秒。[GMP 合并对照](../../data/experiments/cpu_stage2_bandwidth_07221/shared_3m_4t/summary.json)

用同一 GW 计时 DLL `0509b47e1ce2ebad` 开关共用求逆，沿用上述 3M 存档、绑核、D/P、系数 FFT 和 4 GiB 硬限。每格一对。长档先测共用，800 万档先测独立。引擎计时均从曲线重构至清理，Job CPU 秒包括计算线程与采样进程。六次均返回 NF。

| 实际 B2 · 线程 | G 块 | 求逆次数，独立 → 共用 | Giant 秒 | 整曲线秒 | Job CPU 秒 |
|---|---:|---:|---:|---:|---:|
| 19,602,870 · 4T | 14 | 105 → 27 | 29.135 → 24.452 | 68.90 → 63.47 | 159.77 → 128.89 |
| 8,000,000 · 4T | 6 | 48 → 12 | 11.266 → 9.974 | 36.52 → 35.20 | 80.50 → 68.22 |
| 8,000,000 · 2T | 6 | 24 → 12 | 11.087 → 10.778 | 42.04 → 41.52 | 67.17 → 62.11 |

两组 4T 的 giant 分别缩短 16.1% 和 11.5%，整曲线缩短 7.9% 和 3.6%。同一长档在另一轮独立求逆曾用 61.92 秒，绝对墙钟受运行条件影响。长档的进程提交峰值为 3397.7 → 3400.5 MiB。[长档独立](../../data/experiments/cpu_stage2_bandwidth_07221/gw_independent_3m_4t/summary.json) · [长档共用](../../data/experiments/cpu_stage2_bandwidth_07221/gw_shared_3m_4t/summary.json) · [800 万档](../../data/experiments/cpu_stage2_bandwidth_07221/)

3M／4T 在实际 B2=3,600,000 下覆盖两个 384 根满块和一个 228 根短尾，六次共用求逆后通过各段首尾的直接梯形核对和三个 GMP 叶值投影。结果为 NF，进程提交峰值为 3417.8 MiB。[宽位投影](../../data/experiments/cpu_stage2_bandwidth_07221/gw_shared_projection/summary.json)

正式路径 DLL `292a531c4bdafe6e` 通过 55 项 CPU Stage2 回归，包含总分母乘积模 N 为零时从单个分母恢复真因子的自测。[CPU Stage2 回归](../../data/experiments/cpu_stage2_bandwidth_07221/regression/summary.json)

## 紧凑 F 系数打包与解包

用同一计时 DLL `df9f690de977bb11` 分别运行全串行、仅并行打包、仅并行解包和两项并行。每个输入按正反顺序各测一轮，固定实际 B2=2,000,000、D/P=3570/384、紧凑半块布局及 4096 MiB 规划预算和 Windows Job 进程提交量硬限。两端沿用 GWNUM 31.6、AVX-512 FFT 196608，关闭 tune 和 B2 凑整。Ryzen AI 9 HX 370 的 4P 样本使用 M3033533 余因子（B1=50000，逻辑 CPU 1、3、5、7），4E 样本使用 M2813323 余因子（B1=250000，逻辑 CPU 17、19、21、23）。避让编译，主机另有 RTX 4070 Ti 任务，未采集 CPU 频率和功耗。[逐次命令与数据](../../data/experiments/cpu_stage2_f_conversion/)

打包和解包分别计入 F 树建立和下降，子阶段单独记录系数数组分配、转换和线程分工开销。整曲线计入重构到引擎清理。[计时位置](../../src/ecm/stage2/cpu/gwpoly.cpp)

| 转换模式 | 4P 打包秒 | 4P 解包秒 | 4P 整曲线秒 | 4E 打包秒 | 4E 解包秒 | 4E 整曲线秒 |
|---|---:|---:|---:|---:|---:|---:|
| 串行 | 1.538 | 1.414 | 23.255 | 2.284 | 1.997 | 31.638 |
| 仅打包并行 | 0.516 | 1.426 | 21.958 | 0.651 | 2.005 | 29.084 |
| 仅解包并行 | 1.546 | 0.522 | 22.084 | 2.161 | 0.607 | 28.916 |
| 打包、解包均并行 | 0.593 | 0.551 | 21.324 | 0.643 | 0.621 | 27.648 |

表中每格为两次的均值。只开启一项时，4P 的打包和解包分别缩短约 66% 和 63%，4E 分别缩短约 71% 和 70%。两项均并行后，4P 与 4E 的短边界整曲线分别缩短 8.3% 和 12.6%。同一核组的各模式提交峰值相差不到 4 MiB，所有结果为 NF。[分项汇总与逐样本证据](../../data/experiments/cpu_stage2_f_conversion/ablation.json)

用 M3033533 将实际 B2 扩到 19,602,870，在相同 4P、D/P 和内存设置下各跑一条完整曲线。基线使用计时 DLL 的串行转换，正式路径使用两项并行的 DLL `8fce12e48435bf14`。14 个 G 块均完成，两端都返回 NF。打包从 1.559 秒降至 0.572 秒，解包从 1.452 秒降至 0.551 秒，整曲线从 62.944 秒降至 59.904 秒，本组缩短 4.8%。进程提交峰值为 3396.4 和 3396.2 MiB。[串行转换](../../data/experiments/cpu_stage2_f_conversion/p4_full_base/summary.json) · [并行转换](../../data/experiments/cpu_stage2_f_conversion/p4_full_final/summary.json)

正式 DLL 通过 M3033533、4P、B2=2,000,000 的 `--gw-check` 验证，覆盖 384 根满块和 164 根短尾，三个 GMP 叶值均一致。55 项 CPU Stage2 回归全部通过。[宽位算术校验](../../data/experiments/cpu_stage2_f_conversion/projection/summary.json) · [CPU Stage2 回归](../../data/experiments/cpu_stage2_f_conversion/regression/summary.json)

## 宽位 G 树低层并行

普通逐层合并在每层至少 128 个节点时才把节点分给多个线程。单个首一多项式乘法的次数低于 64 时也只用一个线程。于是 P=384 的 G 树虽然能并行合并最底层的线性因子，次数 4、8、16、32 四层仍在调用线程上串行完成。Prime95 31.6 的 `ECM_POLYG_LEVEL_ZERO` 把相邻的 2–4 个线性因子交给 polymult 助手。ECM-ELF 将这个分工思路用于宽系数的 G 树，用同一个线程合并每片 32 个根的低层，再用原有多项式路径合并片根。[ECM-ELF 的 G 建树](../../src/ecm/stage2/cpu/gwpoly.cpp) · [Prime95 helper 调度](../../.refactor/p95v3106b01.source/ecm.cpp#L9379)

紧凑半块布局的其他串行区仍占可见时间。P=384 时 baby 点的每段 256 根门槛只产生一个线程，下降的小节点依次处理。这组 G 树对照的两端均采用串行 F 系数转换。宽系数的 H 折叠使用 polymult 自身的线程，实际利用率也受内存吞吐影响。切换整段 GWNUM 自带线程前需实测是否与外层系数或节点线程重叠。[曲线流水线](../../src/ecm/stage2/cpu/gwpoly.cpp)

测试使用 Ryzen AI 9 HX 370，4P 绑逻辑 CPU 1、3、5、7，4E 绑 17、19、21、23，均无 SMT 重用。每格一次，旧版按 4P、4E，候选按 4E、4P 串行，编译位于两组之间。固定 D/P=3570/384、紧凑半块布局、4096 MiB 规划预算及 Windows Job 进程提交量硬限，关闭 tune 和 B2 凑整。两端均用 GWNUM 31.6、AVX-512 FFT 196608，DLL 分别为 `bd91318b4b441489`（0.72.19 计时构建）和 `123de8570a8037ac`（0.72.20 开发构建）。主机使用 Windows 平衡电源计划，RTX 4070 Ti 有独立任务，未记录 CPU 功耗和频率。整曲线计入重构到引擎清理，平均占用以 Job CPU 秒除以整曲线秒估算。[命令、阶段与 Job 明细](../../data/experiments/cpu_stage2_parallel_g_tree/)

| Edwards 存档与线程 | B1 | 实际 B2 | G 块 | G 树秒，旧 → 分片 | 整曲线秒，旧 → 分片 | 平均占用核，旧 → 分片 | 峰值提交 MiB，旧 → 分片 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3033533 · 4P | 50000 | 19,602,870 | 14 | 18.292 → 10.851 | 71.100 → 61.581 | 2.19 → 2.50 | 3396.4 → 3396.6 |
| M2813323 · 4E | 250000 | 8,000,000 | 6 | 10.636 → 5.738 | 53.246 → 50.168 | 2.08 → 2.30 | 3366.6 → 3365.3 |

每对使用同一条余因子存档，M3033533 为 σ=85473165105590，M2813323 为生产存档第一条 σ=54255764574711。四次均为 NF。4P 和 4E 的 G 树阶段分别缩短 40.7% 和 46.1%，整曲线缩短 13.4% 和 5.8%。[4P 分片](../../data/experiments/cpu_stage2_parallel_g_tree/p4_tiles/summary.json) · [4E 分片](../../data/experiments/cpu_stage2_parallel_g_tree/e4_tiles/summary.json)

另用 M3033533、4P、B2=2,000,000 验证 384 根满块与 164 根短尾。两块均使用 32 根分片，通过 giant 链首尾和三个 GMP 叶值投影，返回 NF。55 项 CPU Stage2 回归全部通过。[宽位分片校验](../../data/experiments/cpu_stage2_parallel_g_tree/projection/summary.json) · [CPU Stage2 回归](../../data/experiments/cpu_stage2_parallel_g_tree/regression/summary.json)

## 紧凑 F 树的单线程整块归一化

Ryzen AI 9 HX 370，单线程固定逻辑 CPU 1，规划预算与 Windows Job 的单进程提交量硬限均为 4096 MiB。按半块 M3033533、半块 M2813323、整块 M2813323、整块 M3033533 的顺序串行运行，编译位于两组之间。每格一次，计入曲线重构至引擎清理；主机另有 RTX 4070 Ti 在运行，未记录有效频率和功耗。两种布局使用相同存档、D/P=3570/384、GWNUM 31.6 和 AVX-512 系数 FFT 196608，关闭 B2 凑整和调优。半块 DLL 为 `9ac4070641228173`（0.72.18 计时构建），整块 DLL 为 `bd91318b4b441489`（0.72.19 开发构建）。[逐曲线命令、阶段耗时和硬限记录](../../data/experiments/cpu_stage2_compact_denominators/)

| Edwards 余因子 | B1 | 实际 B2 | G 块 | Giant 点秒，半块 → 整块 | 整曲线秒，半块 → 整块 | 进程提交峰值 MiB，半块 → 整块 |
|---|---:|---:|---:|---:|---:|---:|
| M3033533（3033447 位） | 50000 | 19,602,870 | 14 | 34.563 → 27.086 | 110.540 → 101.443 | 3276.1 → 3582.8 |
| M2813323（2813251 位） | 250000 | 8,000,000 | 6 | 13.970 → 11.549 | 56.976 → 54.663 | 3244.8 → 3551.5 |

M3033533 沿用紧凑 F 树对照的存档，σ=85473165105590。M2813323 用生产存档第一条曲线，剥除已知因子 5256544478711003513911，σ=54255764574711。四次均返回 NF。Giant 阶段分别缩短 21.6% 和 17.3%，其中每个根数大于一的 G 块少用一次单线程批量求逆和一次种子梯形。整曲线分别缩短 8.2% 和 4.1%。[M3033533 整块](../../data/experiments/cpu_stage2_compact_denominators/m3033533_full/summary.json) · [M2813323 整块](../../data/experiments/cpu_stage2_compact_denominators/m2813323_full/summary.json)

M3033533 在 4096 MiB 下自动选整块布局，规划估值为 3973.8 MiB。固定同一 D，3900 MiB 时自动回退到半块，强制整块会报预算不足。4T 在 4096 MiB 下继续选半块。两个布局以独立的 tune 标识保存计时。[准入复算](../../data/experiments/cpu_stage2_compact_denominators/plans.log)

M3033533 用实际 B2=1,800,000 进行整块布局的正确性复核，覆盖一个满块及 108 根短尾。两块的 giant 链首尾和三个 GMP 叶值均通过，返回 NF。55 项 CPU Stage2 回归及 CPU runtime tune 回归均通过。[GMP 复核](../../data/experiments/cpu_stage2_compact_denominators/projection_full/summary.json) · [CPU Stage2 回归](../../data/experiments/cpu_stage2_compact_denominators/regression/summary.json) · [Tune 回归](../../data/experiments/cpu_stage2_compact_denominators/tune-regression/summary.json)

## M3033533 的 4 GiB 紧凑 F 树

沿用下面的 M3033533 余因子存档，B1=50000、σ=85473165105590。完整样本固定实际 B2=19,602,870，关闭 B2 凑整和运行时 tune，由各构建按 4096 MiB 自动选择 D/P。另用 Windows Job 对单进程施加 4096 MiB 提交量硬限。1T 绑逻辑 CPU 1，4T 绑 1、3、5、7，避让编译并串行测量，每格一次。计时从曲线重构到引擎清理。设备为 Ryzen AI 9 HX 370，主机另有 RTX 4070 Ti 在运行，未记录 CPU 有效频率和功耗。对照为 0.72.11 计时构建 DLL `584e782b18848f56`，紧凑为基于 0.72.18 的 DLL `9ac4070641228173`。两者均使用 GWNUM 31.6 和 AVX-512 系数 FFT 196608。 [存档来源、命令与原始证据](../../data/experiments/cpu_stage2_compact_f_20261122/)

旧规划在 1T、4T 均选 D/P=1890/216，紧凑布局可选 3570/384，规划估值为 3649、3894 MiB。F 树占用降低后，完整 B2 的计划 G 块数从 44 降至 14，最后一块只有一个根。Prime95 的同 B1/B2 日志为 13 个 PolyG 块，区间边界略有差异。 [准入结果](../../data/experiments/cpu_stage2_compact_f_20261122/plan-final.json)

| 线程 | 布局 | D/P | Giant 点 | G 块 | 整曲线秒 | 进程提交峰值 MiB |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 普通分段 | 1890/216 | 9430 | 44 | 164.541 | 3226.4 |
| 1 | 紧凑 | 3570/384 | 4993 | 14 | 105.144 | 3276.2 |
| 4 | 普通分段 | 1890/216 | 9430 | 44 | 93.821 | 3308.1 |
| 4 | 紧凑 | 3570/384 | 4993 | 14 | 61.783 | 3397.4 |

四个样本均为 NF。整曲线耗时在 1T 和 4T 分别缩短 36.1% 和 34.1%。F 建树与下降合计在 1T 从 3.845 增到 11.341 秒，在 4T 从 2.864 增到 8.718 秒。少做 G 块节省的主循环时间覆盖了 F 系数的打包、解包和重建成本。 [1T 对照](../../data/experiments/cpu_stage2_compact_f_20261122/old_1t_full/summary.json) · [1T 紧凑](../../data/experiments/cpu_stage2_compact_f_20261122/compact_1t_full/summary.json) · [4T 对照](../../data/experiments/cpu_stage2_compact_f_20261122/old_4t_full/summary.json) · [4T 紧凑](../../data/experiments/cpu_stage2_compact_f_20261122/compact_4t_full/summary.json)

紧凑 1T 的 giant 点与 G 树合计 61.441 秒，比 Prime95 的 PolyG 总计多 11.892 秒。H 折叠为 22.627 对 20.602 秒，完整耗时差 22.222 秒。Prime95 的 PolyG 包含 giant 点生成，日志未列出已知因子，G 区间边界也略有差异。紧凑 1T 的两批 giant 归一化和 F 系数解包是后续可单独配对的开销。 [单线程 Prime95 日志](../../tools/benchmarks/prime95/ECM-M3033533_B2=19602870.log)

实际 B2=3,600,000 的 4T 独立校验覆盖两个满块和 228 根短尾。在硬限下完成 996 个 giant 点、逐段首尾的直接梯形校验和三个 GMP 叶投影，结果为 NF，提交峰值 3404.0 MiB。 [第三块短尾校验](../../data/experiments/cpu_stage2_compact_f_20261122/check_final4/summary.json)

CPU 回归 55 项通过，包含 1T 和 4T 下紧凑 F 下降与 GMP Horner 的逐叶对照。实际 B2=8,000,000 的 4T 运行时调优在同一硬限下选中 D/P=3570/384，完成六个 G 块并把紧凑布局标识 63 写入 `tune.toml`。 [回归报告](../../data/experiments/cpu_stage2_compact_f_20261122/regression/summary.json) · [调优记录](../../data/experiments/cpu_stage2_compact_f_20261122/tune4/tune.toml)

## M3033533 的 3033447 位余因子

Prime95 单线程 Edwards 日志给出的 Stage2 总耗时为 82.922 秒，含初始化 6.536 秒、主计算 76.160 秒和最终 GCD 0.226 秒。实际 B2 为 19,602,870，D/P=3570/384，系数 FFT 为 AVX-512 196608，Pass1=3K、Pass2=64。13 次 PolyG 共用 49.549 秒，含 giant 点。12 次 PolyH 共用 20.602 秒。配置预算为 4096 MiB，日志报告使用 3690 MB。[Prime95 原始日志](../../tools/benchmarks/prime95/ECM-M3033533_B2=19602870.log)

ECM-ELF 在 Ryzen AI 9 HX 370 上复跑同一行 Edwards save。N 为 M3033533 去除 97073057、527834743 和 1838320999 的余因子，B1=50000，σ=85473165105590。固定实际 B2、D/P 与 FFT，关闭凑整和 tune，使用三层 F 树分段及 8192 MiB 规划预算。完整 B2 样本均处理 4993 个 giant 点，包含 13 个满块和一个单根尾块。1T 绑逻辑 CPU 1，4T 绑 1、3、5、7，均无 SMT 重用。逐次串行运行，避让编译，使用 Windows 平衡电源计划，主机另有一张 GPU 在运行。未记录有效频率与功耗。ECM-ELF 从曲线重构计至引擎清理，每格一次。Prime95 日志未列出已知因子，两端内存预算及 giant 区间边界也有差异。[存档、命令和运行日志](../../data/experiments/cpu_stage2_3033533_20261121/)

首轮把 giant 相邻种子合并到一次梯形，把宽 FFT 的 giant 分工门槛降至每段 64 点，并用梅森折叠重构曲线。最终构建释放单曲线重构的临时空间后进入引擎，并在校验模式逐段复核 giant 链首尾。下表的计时构建均报告 ECM-ELF 0.72.11 和 GWNUM 31.6，优化随 0.72.12 提交。

| 构建 | 线程 | 整曲线秒 | Giant 点秒 | G 树秒 | H 折叠秒 |
|---|---:|---:|---:|---:|---:|
| 对照 `e42f1487390921d6` | 1 | 109.431 | 27.496 | 29.313 | 22.545 |
| 首轮 `ded27603a9ed9797` | 1 | 98.442 | 27.703 | 30.142 | 22.890 |
| 最终 `584e782b18848f56` | 1 | 130.504 | 39.613 | 38.801 | 31.699 |
| 对照 `e42f1487390921d6` | 4 | 83.060 | 29.961 | 17.887 | 7.498 |
| 首轮 `ded27603a9ed9797` | 4 | 53.627 | 13.854 | 18.049 | 7.378 |
| 最终 `584e782b18848f56` | 4 | 66.170 | 19.174 | 21.560 | 9.237 |

新重构用时为 3.94–4.50 秒。对照版在引擎计时之外用约 16.6–16.8 秒，该差值也含引擎收尾。最终构建的 1T 和 4T 进程提交峰值分别为 5640 和 5761 MiB。最终 1T 的第 8 块用 8.22 秒，第 10 块用 15.81 秒，未改动的 G 树和 H 折叠耗时也同步增加。完整 B2 的单线程整曲线收益仍需稳定负载下复测。[完整分阶段计时、峰值与构建指纹](../../data/experiments/cpu_stage2_3033533_20261121/summary.json)

缩至实际 B2=2,000,000 后，保持存档、D/P、FFT、三层分段和 1T 绑核，按对照、最终、最终、对照的顺序复跑两个 G 块。两对整曲线分别为 42.837 → 34.764 秒和 48.883 → 33.919 秒，缩短 18.8% 和 30.6%。最终构建的重构计时为 4.223 和 4.239 秒。四次均返回 NF，进程提交峰值约 5288 MiB。[交替复测](../../data/experiments/cpu_stage2_3033533_20261121/summary.json)

仿照 Prime95 的单仿射基点差分加法，另测了 DLL `44e734225f0bee34`。完整曲线 1T 为 104.170 秒、4T 为 62.535 秒，giant 点为 29.612 秒、18.424 秒。单独归一化基点会新增一次求逆，而两种融合差分公式在 Prime95 的参考实现中均为 12 次 FFT。生产路径继续使用射影步进。Prime95 的更短链还复用了归一化的前驱点，值得随归一化池一并测量。[Prime95 点加与归一化池](../../.refactor/p95v3106b01.source/ecm.cpp) · [仿射试验](../../data/experiments/cpu_stage2_3033533_20261121/m3033533_final_1t/engine.log)

对照版在 4096 MiB 预算下，1T 和 4T 自动候选均为 D/P=1890/216，规划估值分别为 3841 和 4085 MiB。指定 Prime95 的 D/P=3570/384 无法通过对照版的内存准入。一个 GW 系数的规划大小为 1,672,248 字节，P=384 的一整行约占 612 MiB。[对照版内存规划](../../data/experiments/cpu_stage2_3033533_20261121/plan-release.json) · [紧凑布局实测](#m3033533-的-4-gib-紧凑-f-树)

最终构建在实际 B2=1,800,000 上用 4T 检查 492 个 giant 点组成的满块与短尾，逐段首尾与直接梯形一致，三个 GMP 叶值投影通过，结果为 NF，最大舍入误差为 0.008823。CPU GW 多项式回归共 55 项通过，包含因子、后缀重放、停止及 Stage1 命中记录的跳过行为。[宽位校验](../../data/experiments/cpu_stage2_3033533_20261121/m3033533_release_projection_4t/engine.log) · [回归报告](../../data/experiments/cpu_stage2_3033533_20261121/regression-confirmed/summary.json)

## 0.69.9 H 折叠和 baby 点

同一 Ryzen AI 9 HX 370 的逻辑 CPU 1 上，使用 0.69.8 正式 DLL `7e884d2013e6164c` 对照各单项候选。输入为原 Edwards σ=26、B1=1000 的 Stage1 存档，16k 从 M16319 除去已知因子 270811405193137，262k 使用完整 M262139。两端均为 1T、AVX-512、4096 MiB 规划预算及单进程提交量硬限。同一对固定实际 B2、D/P、FFT、giant 点及块数，轮换前后顺序并避让编译。整曲线计时从重构到引擎清理，GMP 投影单独运行。未锁频或采集功耗。[逐曲线计时、指纹和峰值提交量](../../data/benchmarks/stage2-cpu-hfold-baby.json)

| 单项候选 | 实际位数 · 实际 B2 | D/P · FFT · 满块数 | 对数 | 目标阶段配对变化 | 整曲线配对变化 |
|---|---|---|---:|---:|---:|
| Baby 轮步进 | 16272 · 45,026,876,894 | 210210/20160 · 896 · 10 | 3 | −32.52%（3/3 更快） | −6.83%（3/3） |
| Baby 轮步进 | 262139 · 172,987,814 | 30030/2880 · 15360 · 2 | 3 | −34.35%（3/3 更快） | −3.23%（2/3） |
| HG 低段延后归一化 | 262139 · 459,428,970 | 30030/2880 · 15360 · 5 | 3 | −4.96%（3/3 更快） | −2.07%（2/3） |

Baby 轮步进减少差分加法和点的复制。262139 位例中，扣除初始化梯形后，差分加法从 7507 次降到 3986 次，baby 阶段中位数从 1.570 秒降到 1.032 秒。16k 的整曲线变化还包含 G 树等未改动阶段的运行时波动。百分比先逐对计算再取中位数。

延后归一化使低半段 HG 能直接参与低项乘减。262139 位五块的三个配对中，H 折叠分别快 4.96%、6.82%、0.64%。单独改变写回策略和将延后归一化扩至 16k 的实验波动较大。当前宽系数双线程条件见 [2T 宽系数分工](#2t-宽系数分工)。[候选分支和测量范围](../development/CPU_STAGE2_PLAN_SELECTION.md#基于-0698-的-h-折叠与-baby-点实验)

0.69.9 计时 DLL `be7bb3ee352538e6` 与 0.69.8 各做两对。16k／实际 B2=45,026,876,894 的 baby 时间缩短 33.02%，整曲线缩短 7.05%。262k／实际 B2=459,428,970 的 baby 与 H 阶段分别缩短 34.00% 和 6.26%，两对整曲线分别变化 +1.73%、−2.44%。宽位整曲线收益仍受其他阶段波动影响。262k 峰值提交量约 3741 MiB。对 262k 两块和 16k 精确短尾，动态与静态构建均通过三个独立 GMP 叶值校验，两端最大舍入误差分别一致于 0.0888412 和 0.1716067。[发布前构建配对](../../data/benchmarks/stage2-cpu-hfold-baby.json) · [全位宽及宽位分区](STAGE2.md#edwards-全位宽对照)

最终 DLL `f05b8bfab47674f4` 加入了 GWNUM 小数组融合乘减的规避路径。318、16272 和 262139 位各用最终 DLL 重跑 1T、4T，六格的 D/P、FFT、块数、giant 数及最大舍入误差与矩阵中的计时 DLL 一致。矩阵保留原计时样本。[最终 DLL 匹配复测与回归](../../data/experiments/cpu_stage2_hfold_baby_final/)

## 0.69.8 与 Prime95 的 262139 位对照

![262139 位同工作量三对单线程整曲线的平均阶段秒数](attachments/stage2-cpu-0698-prime-matched.png)

在 Ryzen AI 9 HX 370 的逻辑 CPU 1 上交替运行三对，ECM-ELF 0.69.8 正式 DLL `7e884d2013e6164c` 与 Prime95 31.6 build 1 均使用 AVX-512、一个计算线程、4096 MiB。输入为完整 M262139、Edwards σ=26、B1=1000。Prime95 从请求 B2=450,000,000 选到 459,428,970，ECM-ELF 从 Stage1 存档按该精确界限重放。两端自动选择相同的 D/P=30030/2880、FFT=15360 和五个满块。Prime95 使用 Priority=9，ECM-ELF 使用 Windows Job 约束单进程提交量。测量避让编译，未锁频或采集功耗。[逐次计时、阶段和二进制指纹](../../data/benchmarks/stage2-cpu-0698-prime-matched.json)

整曲线中位数分别为 **29.613 秒和 27.805 秒**。逐对相除，ECM-ELF 耗时多 6.50%，三对范围为 4.40% 至 7.95%。图中堆积三轮的算术平均秒数。ECM-ELF 从重构计到引擎清理，Prime95 加总 Stage 2 init、main 与 GCD。平均差距主要来自 H 折叠（+0.594 秒）、baby 点（+0.571 秒）和下降及其他主循环开销（+0.413 秒）。giant 点与 G 树合计相差 −0.021 秒。Prime95 将 giant 点计入 PolyG，下降使用主阶段扣除可直接计时项目后的余额。PolyF up/down 日志中的分片外推值不参与加总。

## 0.69.6 与 Prime95 的同工作量对照

![单线程 Edwards Stage2，三个输入上 ECM-ELF 和 Prime95 各阶段的平均秒数](attachments/stage2-cpu-0696-prime-matched.png)

Ryzen AI 9 HX 370，逻辑 CPU 1，Edwards σ=26，B1=1000。Prime95 31.6 build 1 先选实际 B2，ECM-ELF 0.69.6 再用同一余因子的 Stage1 存档、精确 B2 和自动 D 重放。三档两端选到相同的 D/P、系数 FFT 和满块数。8k 与 16k 分别从 M8011、M16319 除去已知因子 80111、270811405193137；M262139 使用整个数。Prime95 使用一个 worker、一个计算线程，配置 `Priority=9`。两端的内存配置均为 4096 MiB，ECM-ELF 另通过 Windows Job 将单进程提交量硬限设为 4096 MiB。两端均用 AVX-512。每档三对，交替先后，避让编译，未锁频，未采集功耗或温度。[逐曲线数据与二进制 SHA-256](../../data/benchmarks/stage2-cpu-0696-prime-matched.json) · [原始日志](../../data/experiments/cpu_stage2_tree_geometry/)

| 实际位数 | 实际 B2 | D/P · FFT · 块数 | ECM-ELF 中位秒 | Prime95 中位秒 | 同轮耗时比中位数（范围） |
|---:|---:|---|---:|---:|---:|
| 7995 | 9,189,029,850 | 150150/14400 · 512 · 4 | 5.563 | 4.621 | 1.192（1.068–1.208） |
| 16272 | 9,189,029,850 | 150150/14400 · 896 · 4 | 8.879 | 8.547 | 1.024（1.022–1.202） |
| 262139 | 459,428,970 | 30030/2880 · 15360 · 5 | 30.804 | 27.679 | 1.101（1.100–1.132） |

图按三轮的**算术平均秒数**堆积，使各段之和等于平均整曲线耗时。表中耗时比先逐对相除再取中位数。ECM-ELF 从曲线重构计到引擎清理，Prime95 取 Stage 2 init、main、GCD 三项。Prime95 的 PolyG 包含 giant 点生成；下降采用主阶段扣除可直接计时项后的余额，其中还含其他主循环开销。日志里的 PolyF up/down 是分片外推，未再叠加。

262139 位上，ECM-ELF 的下降与其他主循环开销平均多用 1.455 秒，H 折叠多用 0.635 秒，baby 点多用 0.578 秒，giant 点与 G 树合计多用 0.173 秒。7995、16272 位的 giant 与 G 合计平均差分别只有 0.027 和 0.032 秒。G 树占本端时间较多，但这三组同工作量测试中，缩小两端差距还需看 F 下降和 H。7995 位整曲线的三对差异波动较大，跨版本优劣须另做同场配对。

## 0.69.8 分段 F 树下降

M262139，Edwards σ=26、B1=1000，B2 从 1.2 亿凑整至 172,987,814，D/P=30030/2880、系数 FFT=15360、两个满块。Ryzen AI 9 HX 370 固定逻辑 CPU 1，GWNUM 31.6 和 polymult 均走 AVX-512。各候选沿用 0.69.7 的主程序和存档，和正式 DLL `723a995051934593` 各比较五对，交替顺序并避开编译。规划预算及 Windows Job 单进程提交量硬限均为 4096 MiB。整曲线从重构计至引擎清理，GMP 投影单独运行。未锁频或采集功耗。秒数为各组中位数，百分比为同轮耗时变化的中位数。重建包含在下降中。[逐曲线计时、内存与指纹](../../data/benchmarks/stage2-cpu-hwrite-fdown.json)

| 候选 | 顶部分裂 | 重建秒，原 → 候选 | F 下降秒，原 → 候选 | F 下降变化 | 整曲线变化 | 更快曲线 | 峰值提交 MiB，原 → 候选 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 只复用相邻分段的树行 | 4 | 1.749 → 1.433 | 4.992 → 4.646 | −8.49% | −2.73% | 5/5 | 3399 → 3399 |
| 只在根余式行原地下降 | 4 | 1.746 → 1.767 | 5.033 → 4.886 | −3.76% | −1.17% | 3/5 | 3399 → 3399 |
| 根行原地下降，同时按减少的一行重算预算 | 5 | 1.746 → 1.458 | 5.033 → 4.590 | −9.58% | −4.15% | 4/5 | 3399 → 3741 |
| 根行原地下降、重算预算、复用分段树行 | 5 | 1.746 → 1.208 | 5.033 → 4.366 | −13.76% | −4.69% | 4/5 | 3399 → 3741 |

根余式和最终叶值共用一行，减少约 338 MiB 的下降期活跃系数。固定保留层数时，整曲线进程峰值仍为 3399 MiB。把节省的空间用于多保留一层后，组合候选的 F 初建从 2.274 增至 2.414 秒，重建从 1.746 降至 1.208 秒，整曲线从 18.234 降至 17.407 秒。规划估值由 3876 增至 3993 MiB。候选的 DLL 指纹依表序为 `cfed19196ab64858`、`21294a86fac1efd0`、`732ffeefd777a7ad`、`ffd279e816141536`。[分层计时、子节点公式及写回对照](../development/CPU_STAGE2_PLAN_SELECTION.md#基于-0697-的-h-写回与-f-下降实验)

正式 0.69.8 DLL 指纹为 `7e884d2013e6164c`。在 262139 位两块输入上，1T 动态与静态构建都验证了三个 GMP 叶值，最大舍入误差同为 0.0666011298。4T 使用逻辑 CPU 1、3、5、7，也完成相同的 5760 个 giant 点与三个投影，提交峰值 3752 MiB。16272 位精确 B2=7,100,000,000 的短尾对照中，静态和动态各处理 47286 个 giant，最大误差都为 0.189661264。复合环自测、已知因子 10007、CPU/CUDA 双向整曲线续算和 CPU 运行时 tune 均通过。[算术回归](../../data/experiments/cpu_stage2_hwrite_fdown/official-regression/summary.json) · [跨后端队列](../../data/experiments/cpu_stage2_hwrite_fdown/queue.log) · [tune](../../data/experiments/cpu_stage2_hwrite_fdown/tune.log)

用正式 0.69.7／0.69.8 动态构建重新交替执行，每格两对，几何条件与上方实验相同。六对的整曲线和 F 下降耗时均降低。秒数列为各构建的中位数。262139 位五块的早期组合候选有一对整曲线回退，仍保留在实验记录中。[原始样本及阶段秒数](../../data/benchmarks/stage2-cpu-hwrite-fdown.json)

| 实际位数 · B2 · 预算 | 满块 | F 下降秒，0.69.7 → 0.69.8 | 整曲线秒，0.69.7 → 0.69.8 | 配对变化 |
|---|---:|---:|---:|---:|
| 262139 · 172,987,814 · 4 GiB | 2 | 5.033 → 4.253 | 17.963 → 17.141 | −4.57% |
| 262139 · 459,428,970 · 4 GiB | 5 | 5.211 → 4.247 | 30.435 → 29.510 | −3.04% |
| 16272 · 44,108,003,939 · 1 GiB | 30 | 1.395 → 1.204 | 34.385 → 33.280 | −3.19% |

## 0.69.7 单线程 G 树分片

0.69.7 在单线程的带符号 G 叶上采用连续小片，先在片内完成低层节点乘法与归一化，然后逐层合并片根。片长按 GW 系数大小选择，最高 32 根、目标 256 KiB。适用上限取本轮整曲线验证有收益的最大块长 20160 根。更大的块、两根一片的宽系数和多线程继续逐层合并。

下表记录**选择适用范围的实验**。基线是 0.69.6 正式 DLL `3b916bc25e058b00`，候选 DLL `7f10ea4d8c204284` 对单线程各块长均可分片，两者复用同一 CPU 主程序和存档。设备、计时边界与前节相同，1T 绑逻辑 CPU 1，规划内存和单进程提交量硬限相同，系数 FFT 和 polymult 都使用 AVX-512。各格固定 D/P，开启凑整，按 A/B、B/A 交替执行。G 树和整曲线的百分比取同轮变化的中位数；秒数分别取两组的中位数。[逐条计时、进程提交量与指纹](../../data/benchmarks/stage2-cpu-tree-geometry.json)

| 位数 | 实际 B2 | D/P · FFT · 块数 | MiB | 对数 | G 树变化 | 整曲线秒，原 → 候选 | 配对变化 | 候选更快 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 7995 | 9,189,104,924 | 150150/14400 · 512 · 4 | 4096 | 9 | −6.47% | 4.998 → 4.841 | −2.31% | 7/9 |
| 7995 | 44,475,466,034 | 330330/31680 · 512 · 4 | 4096 | 5 | −3.90% | 12.575 → 13.215 | +0.34% | 2/5 |
| 16272 | 9,189,104,924 | 150150/14400 · 896 · 4 | 4096 | 5 | −10.22% | 9.155 → 8.804 | −4.09% | 5/5 |
| 16272 | 45,026,876,894 | 210210/20160 · 896 · 10 | 4096 | 9 | −7.40% | 25.786 → 24.800 | −4.05% | 8/9 |
| 16272 | 44,108,003,939 | 120120/11520 · 896 · 30 | 1024 | 2 | −9.23% | 36.304 → 35.068 | −3.39% | 2/2 |

31680 根一格的候选整曲线变化介于 −5.18% 到 +42.94%。原始记录保留全部样本；正式版在该格走逐层路径。两个九对主负载的峰值进程提交量中位数分别约 1105、2734 MiB，两端四舍五入到 MiB 相同。1 GiB 格从 889 变为 890 MiB。未锁频，未采集功耗、温度，单条曲线会波动。

262139 位／1.2 亿、1T 的系数约 120 KiB，每片只容纳两根。该格和 16k／440 亿的 4T 对照各两对，均沿用逐层合并。另行允许四线程在每片内部独立完成低层乘法的原型，在该 4T 格两对整曲线分别快 3.3%、19.2%；样本波动大，多线程分片仍待独立复核。[分片、上层均分、F 树预算与 H 折叠实验](../development/CPU_STAGE2_PLAN_SELECTION.md#带符号叶的-g-树复测与-fh-分解)

关闭凑整，7995 位、B2=7,100,000,000、D/P=150150/14400 时生成三个满块和一个 4086 根的尾块。五对中 G 树时间全部降低，中位数 −6.08%；整曲线中位数 −0.81%，三对更快。四个算术原型均在 1T、4T 通过复合环 GMP 自测，并在固定边界恢复已知 Stage2 因子 10007。关闭 AVX-512 的资格构建在 7995 位／90 亿验证了三个 GMP 叶值，系数 FFT 与 polymult 都报告 FMA3；该样本来自同一台处理器的指令集屏蔽测试。

正式 0.69.7 DLL 指纹为 `723a995051934593`。在上述精确短尾上，静态与动态构建均报告 4 个块、47286 个 giant、3 个 GMP 叶值通过，最大舍入误差同为 0.00343864541。正式动态构建在 8k 的 14400 根满块报告片长 32，31680 根满块和 4T 对照报告片长 2。单独验证了 CPU/CUDA 在整曲线边界双向续算、已知因子发布与运行时 tune。[正式构建回归](../../data/experiments/cpu_stage2_tree_geometry/official-regression/summary.json) · [队列对照](../../data/experiments/cpu_stage2_tree_geometry/queue.log) · [tune 对照](../../data/experiments/cpu_stage2_tree_geometry/tune.log)

两个正式版本另做 A/B。8k／90 亿与 16k／440 亿各五对，条件同上。以同轮 0.69.6 为基准，0.69.7 的 G 树配对中位时间分别缩短 **4.50%、6.16%**，整曲线分别缩短 **1.22%、0.90%**，两档均有三对整曲线更快。整曲线变化范围分别是 −6.37% 至 +3.77%、−4.47% 至 +6.12%。尤其 16k 的两组独立中位数是 25.533、26.033 秒，与先逐对相除的统计量方向不同。正式程序能复现阶段收益，整曲线收益较小且受波动影响。走逐层路径的 8k／440 亿另有两对，整曲线一快一慢，中位变化 +0.01%。

**正式版与 Prime95 再配对。** 在 1T／4096 MiB 下重新运行两端，每档三对。沿用同一 Edwards σ=26、B1=1000、已知因子与逻辑 CPU 1，两端都处理实际 B2=9,189,029,850、D/P=150150/14400、57600 个 giant，计时边界同前节。两档的配对中位差都在 1% 以内，每档均有一对 Prime95 更快。两个版本的改进幅度使用各自同场的 A/B 数据计算；两次 Prime95 批次的运行环境有时间波动。[每对的实际秒数](../../data/benchmarks/stage2-cpu-tree-geometry.json)

| 位数 | 系数 FFT | 0.69.7 中位秒 | Prime95 中位秒 | 同轮耗时比中位数（范围） |
|---:|---:|---:|---:|---:|
| 7995 | 512 | 4.670 | 4.682 | 0.997（0.994–1.023） |
| 16272 | 896 | 8.330 | 8.453 | 0.993（0.985–1.026） |

## 0.69.6 G 树与 H 折叠

![8k 与 16k 两种输入的 G 树和 H 折叠子阶段时间占比](attachments/stage2-cpu-0696-hotspots.png)

原算法的两条分层诊断曲线中，G 树上层节点乘法占 G 树子项合计的 77%–80%，单独的整行归一化占 14%–17%，叶配对约占 6%。上层节点时间包含 polymult 内部执行的系数变换。H 的三项耗时接近。7995 位、90 亿在首块之后共折叠三次，HG、求商、低项乘减分别为 0.292、0.238、0.278 秒。16272 位、440 亿共折叠九次，三项分别为 2.259、1.858、2.147 秒。图上的百分比只按各组子项计，排除首块 G−F 和外层开销。分层诊断 DLL 指纹为 `dd13fb8b8408a21d`。每条诊断曲线单独运行一次，以下 A/B 计时关闭这些子项探针。

同一份 Edwards σ=26、B1=1000 存档在每格使用相同的实际 B2、D/P、系数 FFT 和 G 块数。主矩阵是 Ryzen AI 9 HX 370 的单个物理核（逻辑 CPU 1），GWNUM 31.6，系数 FFT 和 polymult 均使用 AVX-512。每个进程的规划预算和 Windows Job 提交量硬限均为 4096 MiB。各候选使用同一份 0.69.5 CPU 主程序，只替换相邻 DLL，基线 DLL 指纹为 `b6552c5605c8dd0f`。关闭 tune 和附加 GMP 校验后，从曲线重构计时到引擎清理。每项按正反次序各测一次，以同轮候选相对基线的时间变化取中位数，负值表示缩短。计时期间避让编译，未锁频，未采集功耗或温度。[逐条阶段、配对与二进制 SHA-256](../../data/benchmarks/stage2-cpu-0696-hotspots.json) · [冻结程序、输入命令和日志](../../data/experiments/cpu_stage2_quartets/)

| 实际位数 | 请求 B2 | 实际 B2 | D/P | FFT | 满块数 | G 四根一组，G 树变化 | 仅预变换 F，H 折叠变化 | H 循环卷积，H 折叠变化 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 7995 | 90 亿 | 9,189,104,924 | 150150/14400 | 512 | 4 | −4.4% | −5.6% | −2.1% |
| 7995 | 440 亿 | 44,475,466,034 | 330330/31680 | 512 | 4 | −1.8% | −6.4% | −1.8% |
| 16272 | 90 亿 | 9,189,104,924 | 150150/14400 | 896 | 4 | +1.6% | −2.1% | +1.9% |
| 16272 | 440 亿 | 45,026,876,894 | 210210/20160 | 896 | 10 | −1.0% | +4.9% | −0.4% |

单独测试带符号叶系数时，DLL 指纹为 `9537afde58298f7b`，正式 0.69.6 DLL 为 `3b916bc25e058b00`。带符号的 G 叶系数在 giant 归一化时生成。每对根直接做一次系数乘法和一次加法。原 16k 位、440 亿的整曲线有 245741 次 polymult 调用，这条路径省去 100800 次一阶多项式相乘。替代它们的系数乘法仍计入 G 树时间。下表是这一项单独与基线的两轮配对。八对 G 树耗时全部降低，四格的进程提交量中位数变化均小于 1 MiB。四舍五入前计算百分比。

| 实际位数 | 请求 B2 | G 树中位秒，原 → 新 | G 树配对变化 | 整曲线中位秒，原 → 新 | 整曲线配对变化 |
|---:|---:|---:|---:|---:|---:|
| 7995 | 90 亿 | 1.631 → 1.548 | −5.0% | 4.830 → 4.650 | −3.7% |
| 7995 | 440 亿 | 4.173 → 3.911 | −6.0% | 12.128 → 11.567 | −4.3% |
| 16272 | 90 亿 | 2.918 → 2.830 | −3.0% | 8.734 → 8.746 | +0.1% |
| 16272 | 440 亿 | 11.178 → 10.615 | −5.0% | 25.087 → 24.241 | −3.4% |

把多层 G 节点合并限制在 256 KiB 的连续小片内，四格的 G 树配对时间分别降低 7.0%、3.1%、7.6%、3.0%。90 亿两格的整曲线分别缩短 4.1%、3.5%，440 亿两格分别多用 0.3%、0.4%。这组数据使用原始叶算法。换用带符号叶后的分片和上层均分已经独立复测。[带符号叶的对照](../development/CPU_STAGE2_PLAN_SELECTION.md#带符号叶的-g-树复测与-fh-分解)

单独预变换 F 在四格分别增加 124、265、214、286 MiB 峰值提交量，包含准备工作的整曲线配对变化为 −3.8%、−0.5%、+0.3%、+5.8%。H 循环卷积使用原有工作区，16k 位、440 亿的折叠中位数由 5.961 秒降至 5.938 秒，两对整曲线分别快 1.8% 和慢 1.4%。四根一组与两种 H 候选还分别做了组合测试，该格整曲线配对变化为 +1.6% 和 +1.8%。这些结果不足以启用 F 缓存或改变 H 的正式折叠算法。[算法与验证方法](../development/CPU_STAGE2_PLAN_SELECTION.md#0696-的-g-树和-h-折叠实验)

### 正式 DLL 的线程与内存对照

正式 0.69.6 与 0.69.5 各测两条完整曲线，第二轮反序，两个版本均按相同实际边界凑整。4T 绑定逻辑 CPU 1、3、5、7。表中秒数为中位数，峰值取该版本在同一格两条曲线中较大的进程提交量。1 GiB 的 16272 位与 4 GiB 的 262139 位均使用分段 F 树，分别保留顶部五次和四次分裂。

| 位数 | 请求 B2 | 实际 B2 | 线程 / MiB | D/P | G 树秒，原 → 新 | 整曲线秒，原 → 新 | 整曲线配对变化 | 峰值 MiB，原 / 新 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 7995 | 9,000,000,000 | 9,189,104,924 | 1 / 4096 | 150150/14400 | 1.633 → 1.554 | 4.809 → 4.694 | -2.4% | 1105 / 1105 |
| 16272 | 44,000,000,000 | 45,026,876,894 | 4 / 4096 | 210210/20160 | 4.241 → 4.060 | 11.618 → 11.324 | -2.5% | 2737 / 2736 |
| 16272 | 44,000,000,000 | 44,108,003,939 | 1 / 1024 | 120120/11520 | 17.133 → 16.721 | 35.720 → 35.269 | -1.3% | 890 / 889 |
| 262139 | 120,000,000 | 172,987,814 | 1 / 4096 | 30030/2880 | 3.915 → 3.764 | 18.107 → 17.800 | -1.7% | 3399 / 3399 |

另取 16272 位、90 亿、4T / 4 GiB，在相同实际 B2=9,189,104,924 和 D/P=150150/14400 下比较两种链接方式。正式 DLL 与静态 gwpoly 的三个 GMP 叶投影均通过核对，FFT 长度均为 896，最大舍入误差同为 0.17540381。关闭额外校验后各做两次反序计时，DLL 中位 3.661 秒，静态 3.690 秒。262139 位的带 GMP 运行使用 15360 点 FFT，两个满块共 5760 个 giant 点，最大舍入误差为 0.06844。同机另编译屏蔽 AVX-512 的资格 DLL，复测 7995 位、90 亿、1T。系数 FFT 报告 FMA3、长度 512，polymult 也报告 FMA3，三个 GMP 叶投影均通过，最大舍入误差为 0.00390625。该次用于验证指令分派。

复测单格可用下文的 `bench_cpu_stage2_blocks.py`。指定 `--baseline` 为 0.69.5 程序，`--exe` 为 0.69.6 程序，固定 `--d`，并将 `--b2` 设为表内实际 B2。该界限已经填满末块，两个版本覆盖相同的点；选择 `--exponents 16319 --d 210210 --b2 45026876894 --cpus 1 --memory-mib 4096` 可复测最后一格。归档的主矩阵仍使用 90 亿和 440 亿的原请求，两个版本均显式开启凑整。

## 0.69.5 整块 B2 的覆盖量和耗时

![两种余因子和两档 B2 的整曲线秒数及单位时间覆盖区间](attachments/stage2-cpu-0695-blocks.png)

Ryzen AI 9 HX 370，Windows x64、GWNUM 31.6，Edwards σ=26、B1=1000。两档输入分别为 M8011 / 80111（7995 位）、M16319 / 270811405193137（16272 位）。同一格的各次运行读取同一份 Stage1 存档。图与主表使用单线程、4 GiB，固定逻辑 CPU 1；2T 和 4T 分别固定 1/3、1/3/5/7。准入预算和 Windows Job 单进程提交量硬限使用同一数值，峰值按进程提交量统计。CPU 避让编译，未锁频或测量温度、功耗。主表和线程／预算对照均关闭额外校验和 tune 采样，使用自动 D 和空剖面。系数 FFT 与外层 polymult 均报告 AVX-512，0.69.4／0.69.5 的 DLL 指纹分别为 cda7116f91262c05、b6552c5605c8dd0f。计时从曲线重构至引擎清理，排除启动进程、读档和发布。

主表每格先用凑整版运行一次带 GMP 叶投影的完整曲线，再轮换 0.69.4、0.69.5 原 B2 和 0.69.5 凑整三种运行，正式计时各三次。秒数为中位数。单位时间覆盖量取 (实际 B2−B1)/秒；同一轮先除以精确请求版的覆盖量，再跨轮取中位数。该指标衡量数值区间，因子命中概率随因子大小和曲线群阶变化。[逐次计时与阶段明细](../../data/benchmarks/stage2-cpu-0695-blocks.json) · [原始日志、构建和哈希](../../data/experiments/cpu_stage2_roundblocks/) · [同请求的 Prime95 工作行](../../tools/benchmarks/prime95/worktodo_ecm2_cpu_stage2_round_b1000.txt)

| 余因子位数 | 请求 B2 | 凑整后实际 B2 | D/P，块数 | 0.69.4 秒 | 0.69.5 原 B2 秒 | 0.69.5 凑整秒 | 凑整后每秒覆盖量变化 |
|---:|---:|---:|---|---:|---:|---:|---:|
| 7995 | 9,000,000,000 | 9,189,104,924 | 150150/14400，4 块 | 4.758 | 4.915 | 4.774 | +5.12% |
| 7995 | 44,000,000,000 | 44,475,466,034 | 330330/31680，4 块 | 11.700 | 11.571 | 11.738 | -0.35% |
| 16272 | 9,000,000,000 | 9,189,104,924 | 150150/14400，4 块 | 8.786 | 8.626 | 8.767 | +1.16% |
| 16272 | 44,000,000,000 | 45,026,876,894 | 210210/20160，10 块 | 28.218 | 25.097 | 25.217 | -0.49% |

两档 90 亿的 giant 点数均为 56415 → 57600。440 亿下，7995 位为 125366 → 126720，16272 位为 197002 → 201600。四格的 G 块数均与原请求相同。

同为 16272 位、请求 B2=440 亿，改变线程数或预算后重新自动选 D。1T／4 GiB 沿用主表三对样本，其余每格两对、次序反转。峰值取同一格计时样本中最大的单进程提交量。

| 线程 | 预算 | D/P，块数 | 凑整后实际 B2 | 原 B2 → 凑整（秒） | 提交峰值（MiB，原 B2／凑整） | 每秒覆盖量变化 |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 4096 MiB | 210210/20160，10 块 | 45,026,876,894 | 25.097 → 25.217 | 2734／2734 | -0.49% |
| 2 | 4096 MiB | 210210/20160，10 块 | 45,026,876,894 | 14.332 → 16.032 | 2735／2735 | -8.46% |
| 4 | 4096 MiB | 210210/20160，10 块 | 45,026,876,894 | 11.586 → 11.618 | 2737／2737 | +2.07% |
| 1 | 1024 MiB | 120120/11520，30 块 | 44,108,003,939 | 35.575 → 35.905 | 889／889 | -0.67% |

两档 90 亿的三对样本均提高了单位时间覆盖量。7995 位样本的增幅从 0.49% 到 13.70%，而同 FFT 的前期独立实验中位数接近零。两档 440 亿的配对结果均跨过零。复测这组固定边界基线时须显式关闭凑整。16272 位、440 亿的精确请求从 0.69.4 的 1024 点 FFT 降到新版的 896 点，两版配对耗时降低 9.86%；同一新版内开关凑整均为 896 点。新版该格的 G 建树与 H 折叠阶段中位耗时之和占整曲线中位耗时的 68.2%，其余三格约 50%–54%。

降至 1 GiB 后，完整 F 树改为保留顶部五次分裂的分段树。凑整只能多覆盖 0.25%，两对样本的每秒覆盖量均略降。4 GiB 的 2T 两对分别下降 6.20%、10.71%，4T 分别变化 +4.42%、−0.27%。同一 1T／4 GiB 条件下另测 262139 位、原 B2=1.2 亿的明显短尾，两块从 3996 点补至 5760 点，一对样本中每秒覆盖量提高 18.73%。单曲线本身仍多用 3.33 秒。[H 缩放、FFT 选型的隔离对照和 262k 位验证](../development/CPU_STAGE2_PLAN_SELECTION.md#0695-整块边界h-缩放和-fft-选型)。

复测可复用已有文件 m8011.save、m16319.save。首次准备时，给 Edwards Stage1 的标准输入分别传入 (2^8011−1)/80111 和 (2^16319−1)/270811405193137，使用 sigma=26、1 条曲线、B1=B2=1000，在同一目录保存这两个文件。下例指定该目录与所用物理核的逻辑线程。默认运行这四个组合，先检查每档的一条完整曲线，再进行无校验的交替计时。可用 `--baseline` 加入旧版，`--exponents`、`--b2`、`--cpus` 和 `--memory-mib` 改变矩阵。输出目录须为新目录。

```powershell
python tools/bench/bench_cpu_stage2_blocks.py --exe build_stage2_local/ecm_stage2.exe --saves data/experiments/cpu_stage2_frows/inputs --cpus 1 --memory-mib 4096 --output data/experiments/stage2-blocks-repeat
```

## 0.69.4 的 8k 至 262k 位 CPU 配对

![五档 Edwards 余因子在 ECM-ELF 和 Prime95 上的单线程 Stage2 分阶段耗时](attachments/stage2-cpu-0694-pairs.png)

| 实际位数（梅森指数） | 实际 B2 | D/P，块数（ECM-ELF ／ Prime95） | 0.69.3 秒 | 0.69.4 秒 | Prime95 秒 | 新版比旧版少用时¹ | 新版／Prime95¹ | 新版快于 Prime95 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 7995（8011） | 9,189,029,850 | 两者 150150/14400，4 | 5.002 | 4.896 | 4.646 | 2.3% | 1.055 | 0/5 |
| 16272（16319） | 9,189,029,850 | 两者 150150/14400，4 | 9.136 | 8.934 | 8.346 | 2.4% | 1.068 | 0/5 |
| 65482（65521） | 8,270,171,910 | 120120/11520，6 ／ 90090/8640，10 | 39.831 | 39.073 | 40.138 | 2.4% | 0.990 | 3/3 |
| 106478（106501） | 459,428,970 | 两者 30030/2880，5 | 11.581 | 11.316 | 10.430 | 2.3% | 1.084 | 0/3 |
| 262139（262139） | 459,428,970 | 两者 30030/2880，5 | 31.445 | 30.496 | 27.655 | 3.0% | 1.107 | 0/3 |

¹ 秒数取各程序的整曲线中位数。改善率和相对 Prime95 的耗时比先在同一轮相除，再跨轮取中位数。0.69.4 在全部 19 组单线程配对中都快于 0.69.3。

| 实际位数 | 4T 旧版中位秒 | 4T 新版中位秒 | 4T 逐对少用时 | 新版快于旧版 | 4T 峰值提交量（旧 → 新，MiB） |
|---|---:|---:|---:|---:|---:|
| 7995 | 2.321 | 2.198 | 3.8% | 3/3 | 1223 → 1107 |
| 16272 | 3.927 | 3.746 | 3.6% | 3/3 | 2106 → 1904 |

7995 位和 16272 位使用相同的四个满 G 块、57600 个 giant 点，系数 FFT 长度分别为 512 和 896。完整 F 树的峰值提交量分别从 1221 降到 1105 MiB、从 2103 降到 1902 MiB。两档的 baby 阶段中位数分别从 0.260 降至 0.209 秒、从 0.504 降至 0.389 秒。两档相对 Prime95 的代表样本差距中，初次 F 建树分别多用 0.177、0.307 秒，H 折叠分别多用 0.109、0.211 秒；这两个位宽的分段重建耗时均为零。

设备为 Ryzen AI 9 HX 370、Windows x64。ECM-ELF 使用 0.69.3 DLL `4cf63ab30cb1971c` 和 0.69.4 DLL `cda7116f91262c05`，两版均为 GWNUM 31.6，系数 FFT 和 polymult 在五档都实际使用 AVX-512。两版从同一 Edwards σ=26、B1=1000 存档运行到 Prime95 日志中的实际 B2；计时包括重构、初始化、主循环、GCD 和清理，排除读档、发布和附加校验。Prime95 31.6 build 1 以相同余因子和曲线起算，取 Stage2 初始化、主循环和 GCD 三项之和。每根堆积柱取该程序按总耗时排序后居中的一条完整曲线；下降与其余主循环按墙钟差额计算。各阶段均互不重叠。

1T 固定逻辑 CPU 1，预热后轮换两个版本和 Prime95 的执行顺序。7995、16272 位各五组三方配对，另三档各三组。1T 使用自动选 D，关闭 tune 采样并使用空剖面。两档 4T 固定相同的 D/P，绑定逻辑 CPU 1、3、5、7，正反顺序交替，各三对。每个 ECM-ELF 进程的规划预算和 Windows Job 提交量硬限均为 4096 MiB；Prime95 的 `Memory=4096` 为配置预算。采集避让编译，未锁频或测量有效频率、温度和功耗。[Prime95 工作行](../../tools/benchmarks/prime95/worktodo_ecm2_cpu_stage2_b1000.txt) · [原始记录及复算脚本](../../data/experiments/cpu_stage2_frows/) · [配对明细与二进制哈希](../../data/benchmarks/stage2-cpu-0694-pairs.json)

65482 位采用分段 F 树。ECM-ELF 选择六个 G 块，Prime95 选择十个。图中 giant 点加 G 树、H 折叠两项，ECM-ELF 分别省 3.65、2.56 秒，末端下降及其余主循环多用 3.36 秒。262139 位两边同为五块；ECM-ELF 的下降阶段中位数从 5.529 降至 4.919 秒，其中重建用去 1.749 秒。与 Prime95 的代表样本相比，余下差距主要在下降及其余主循环（1.16 秒）、H 折叠（0.68 秒）、baby 点（0.57 秒）和 H 缩放（0.48 秒）。两档分段树的进程峰值提交量在新旧版本间基本相同。隔层保留的固定 D 实验及阶段内计时见 [F 树与 baby 差分链实验](../development/CPU_STAGE2_PLAN_SELECTION.md#0694-的-f-树与-baby-差分链)。

五档的 Prime95 输入见工作行文件。复测时在独立目录设置 `AllowLowB1=1`、`MontgSigma=0`、`MontgStage1=0`、`PolyVerbose=1`、`CoresPerWorker=1`。例如 7995 位的 Stage1 标准输入为 `(2^8011-1)/80111`，ECM-ELF 续算参数为 `--exponent 8011 --known-factor 80111 --b2 9189029850 --memory-mib 4096`；16272 位分别换为指数 16319 和已知因子 270811405193137。单线程用 `--threads 1 --d 0`，四线程用 `--threads 4 --d 150150`。[构建和读档用法](../usage/EDWARDS_CPU_STAGE2.md)

## 0.67.1 单线程与 Prime95 配对

![三档 Edwards 曲线的完整 Stage2 分阶段耗时](attachments/stage2-cpu-0671-pairs.png)

| 梅森指数／实际 B2 | ECM-ELF D/P、块数 | Prime95 D/P、块数 | ECM-ELF 中位秒 | Prime95 中位秒 | 逐对耗时比中位数¹ | ECM-ELF 较快 |
|---|---|---|---:|---:|---:|---:|
| 65521／8,270,171,910 | 120120/11520，6 | 90090/8640，10 | 45.277 | 45.372 | 1.016 | 2/5 |
| 106501／459,428,970 | 30030/2880，5 | 30030/2880，5 | 13.253 | 11.605 | 1.118 | 0/5 |
| 262139／459,428,970 | 30030/2880，5 | 30030/2880，5 | 36.072 | 31.200 | 1.143 | 0/5 |

¹ 每对取 ECM-ELF 秒数除以 Prime95 秒数，再取五对中位数。图中每条堆积柱来自该程序整曲线用时居中的一次运行，分项保留同一条曲线的计时边界。“下降及其余主循环”从主循环墙钟扣除 G、折叠、缩放和叶积，避免重复计入 Prime95 的切片外推值。M65521 的差异小于样本波动。该点 ECM-ELF 的 G 和折叠合计约节省 7.22 秒，末端下降及其余主循环多用约 4.83 秒。在 M262139 的 4.87 秒中位耗时差中，下降及其余主循环多 2.12 秒，giant 加 G 树多 1.13 秒，baby 点多 0.95 秒。后续应在相同 D 下比较按行保存 F、降低重建次数与 baby 点的生成成本。[逐对耗时和阶段明细](../../data/benchmarks/stage2-cpu-0671-pairs.json)

Ryzen AI 9 HX 370，Windows x64，两边均使用一个线程，绑定逻辑 CPU 1。Edwards σ=26、B1=1000，M65521 和 M106501 分别剥离已知因子 790298445919、15975151，M262139 取完整梅森数。Prime95 31.6 build 1 从本地工作行运行，配置内存 4096 MB，取日志中的初始化、主循环和 Stage2 GCD 之和。ECM-ELF 0.67.1 通过本地 DLL `0fd8728d57b1b33e`（GWNUM 31.6）从对应存档续算到 Prime95 的实际 B2，使用自动 D、无已学习样本的只读 tune。计时含重构至清理，排除读档、预检与发布。内部预算和 Windows Job 单进程提交量上限均为 4096 MiB，三档最大实测提交量依次为 3402、2526、3399 MiB。Prime95 的 4096 MB 为配置预算。各档先预热一对，再交替先后顺序跑五对完整 NF；采集期间避让编译，未锁频，未采样有效频率、温度或功耗。[工作行](../../tools/benchmarks/prime95/worktodo_ecm2_stage2_wide_b1000.txt) · [原始日志及采集脚本](../../data/experiments/cpu_stage2_four_steps/) · [四项改动的隔离实验及 4 GiB 核验](../development/CPU_STAGE2_PLAN_SELECTION.md#0671-四项改动的隔离测量)

本页记录本地 DLL 与静态 `gwpoly` 的配对测试，以及 0.33.0 的 Prime95 对照。它从 Edwards Stage1 文本 save 直接继续，使用 GWNUM/polymult 的多线程快速多项式算术。使用与构建见 [CPU Stage2](../usage/EDWARDS_CPU_STAGE2.md)，数学见 [多项式 Stage2](../reference/ECM_STAGE2_MATH.md)，保留的开发证据见 [草稿](../development/CPU_GW_POLY_STAGE2_DRAFT.md)。共享底层算术库不等于具有 Prime95 的全部功能或相同性能。

0.66.1 在 Ryzen AI 9 HX 370 上的单线程、四线程实测覆盖 13 个 Edwards 余因子，与两张 GPU 及 Prime95 的逐点结果见 [Stage2 全位宽图表](STAGE2.md#edwards-全位宽对照)。B1 小于 D/2 时的小素数检查优化、新旧 DLL 配对与其余候选见 [CPU/CUDA 小规模对照](STAGE2.md#0661-cpu-与-cuda-小规模对照)。

宽位 CPU 规划新增 D=10920、43890 两个候选，仍按 FFT 安全余量和内存预算复核。4 GiB、固定四个物理核心的 M58631 独立样本，自动 D 从 34650 改为 43890，整曲线 46.958 → 37.717 秒，进程峰值工作集 2435 → 2952 MiB。[选型实验、二进制身份与适用范围](../development/CPU_STAGE2_PLAN_SELECTION.md)

## Giant 点、G 树和 H 折叠

M262139 在 0.66.8、D/P=13860/1440、B2=1.2 亿时生成 8658 个 giant 点，构造 7 个 G 块。1T 诊断中，播种、递推和批归一化分别为 0.058、2.513、1.843 秒。GWNUM 计数分别为 4229、138525、103833 次系数 FFT。主循环的 G 树与 H 折叠另耗 5.412、5.037 秒。播种只占 giant 阶段约 1%，递推和归一化才是这组几何的主要成本。[基线诊断](../../data/experiments/stage2_cpu_hotspots/262139_120000000_13860_1_profile_10/run.log)

- **Giant 点。** 差分链直接写最终坐标槽，后继点复用已经变换的坐标。梅森承载在 AVX-512/FMA3 上用融合乘减计算差分加法。归一化在前向遍历时用前缀分母积乘入分子，逆向遍历使用对应的逆积完成 `X/Z`。每个线程只用一个 GW 数保存当前前缀或逆积，原始分母留给非单位检测。该方法同时用于 baby 点的归一化。[CPU 点算术](../../src/ecm/stage2/cpu/gwpoly.cpp#L317)
- **G 树。** 归一化后的横坐标已在 G 系数区中，叶对用隐含首项 `−1` 的短乘生成首一二次因子，各层原地合并。旧代码的 G 建树在该诊断中记录 183407 次系数 FFT。均匀分组将根乘法从 1024×416 改成 720×720，G 树两对中位数 5.266 → 5.491 秒。强制所有层批归一化的一对为 5.172 → 5.277 秒，两项均保留在实验数据中。[叶对与逐层合并](../../src/ecm/stage2/cpu/gwpoly.cpp#L430) · [孤立对照](../../data/experiments/stage2_cpu_hotspots/summary.json)
- **H 折叠。** 首个满块直接计算低 P 项 `G−F`。之后用 G 工作区和 H 分别存储 `HG` 的低段和高段，商覆盖高段，低半乘减再覆盖 H。输入长度为 1 的尾块可直接将高段当作商。独立一对实验的折叠为 4.983 → 3.580 秒，进程峰值工作集 2041 → 1875 MiB。[CPU 折叠](../../src/ecm/stage2/cpu/gwpoly.cpp#L234) · [Prime95 的分段原地折叠](../../.refactor/p95v3106b01.source/ecm.cpp#L9458)

对同一条 1.2 亿的诊断输入，新的递推和归一化 FFT 分别为 103841 和 60578 次，近似从每点 16、12 次降到 12、7 次。两段耗时为 1.747、0.979 秒。归一化沿用整张前缀表的候选也做了 60578 次 FFT，用时 1.333 秒。单槽方案同时减少前缀数组的读写。G 建树 FFT 为 181784 次。H 折叠做了 69188 次 FFT，比基线的 66321 次多，折叠时间从 5.037 降至 3.566 秒。FFT 计数无法表示外层多项式 FFT、活跃系数数组和访存的总成本。每个诊断构建各跑了一条曲线，整曲线性能另用无探针构建测量。[新诊断日志](../../data/experiments/stage2_cpu_hotspots/262139_120000000_13860_1_finalprobe_40/run.log) · [保留前缀表的候选](../../data/experiments/stage2_cpu_hotspots/262139_120000000_13860_1_fullprofile_30/run.log)

正式配对使用 Ryzen AI 9 HX 370、GWNUM 31.6、4096 MiB 规划预算和之前的 Edwards save，B1=1000、sigma=26。1T 绑定逻辑 CPU 1，4T 绑定 1/3/5/7，采集期间避让编译。两侧固定相同 D/P、FFT、B2、giant 数及块数，分别使用 0.66.8 DLL `0e7b52c2995e0baf` 和 0.66.9 DLL `8465a59a47a965c9`。功耗和有效频率未采集。表内时间取各侧中位数，工作集取各侧进程峰值的最大值。整曲线包含重构、初始化、求因子与清理，排除读档和发布。[逐次数据](../../data/experiments/stage2_cpu_hotspots/summary.json) · [构建哈希](../../data/experiments/stage2_cpu_hotspots/sha256.json)

| 指数、线程、配对数 | B2 | D/P | Giant（秒） | G 树（秒） | H 折叠（秒） | 整曲线（秒） | 进程峰值工作集（MiB） |
|---|---:|---|---:|---:|---:|---:|---:|
| M262139，1T，2 对 | 459428970 | 13860/1440 | 16.956 → 10.593 | 19.944 → 20.090 | 20.105 → 14.545 | 64.215 → 52.420 | 2041 → 1757 |
| M65521，1T，1 对 | 2000000000 | 43890/4320 | 5.098 → 3.113 | 8.632 → 8.373 | 7.243 → 5.593 | 26.603 → 22.604 | 2822 → 2439 |
| M225287，4T，1 对 | 450000000 | 16170/1680 | 4.918 → 3.300 | 6.769 → 6.756 | 5.530 → 3.450 | 22.040 → 17.530 | 1989 → 1716 |

0.66.9 正式构建通过 37 项回归。复合环多项式自检复用生产折叠入口，并核对首满块、后续满块、短块和单根块的完整 GMP 投影。另在 M262139、D=13860、B2=2000 万、4T 上，用独立整数 Montgomery 梯形校验首个满块与 3 根尾块的 19 个坐标，同时校验整条曲线的三处 GMP 投影。[回归记录](../../data/experiments/stage2_cpu_hotspots/regression/summary.json) · [坐标校验脚本](../../data/experiments/stage2_cpu_hotspots/giant/xcheck.py)

M262139 另按 Prime95 的 D/P=30030/2880 和实际 B2=459428970 各测一条完整 NF。1T 绑定逻辑 CPU 1。Windows Job Object 强制执行 4096 MiB 单进程提交量上限，内部规划器参数设为 9200 MiB 以允许该几何。两版均用 AVX-512、FFT 长度 15360，处理 15299 点及 6 块。进程提交量与工作集是两种内存指标。[0.66.8 硬上限记录](../../data/experiments/stage2_cpu_hotspots/cap_30030_baseline_1/cap.json) · [0.66.9 硬上限记录](../../data/experiments/stage2_cpu_hotspots/cap_30030_v0669_1/cap.json)

| 指标 | 0.66.8 | 0.66.9 |
|---|---:|---:|
| Giant 点（秒） | 7.764 | 4.717 |
| G 树（秒） | 10.473 | 10.265 |
| H 折叠（秒） | 8.486 | 6.303 |
| 整曲线（秒） | 42.611 | 37.045 |
| 峰值提交量（MiB） | 4072 | 3545 |
| 峰值工作集（MiB） | 4069 | 3543 |

在相同几何下，0.66.9 的 giant 点加 G 树为 14.982 秒，比历史 Prime95 的 13.668 秒多 1.314 秒。H 折叠多 1.334 秒。整曲线仍相差 9.397 秒，F 初始化、H 缩放和分段下降值得继续分解。两边分别构造 6 块和 5 块，不能从秒数推导相同点集的纯内核差异。0.66.9 在相同系统硬上限下另跑一条开启三点 GMP 投影的全长曲线，三点均通过，峰值提交量为 3546 MiB。该轮 0.66.9 的生产准入使用固定八段估值。[Prime95 阶段表](STAGE2.md#宽位单线程阶段耗时) · [全长 GMP 校验](../../data/experiments/stage2_cpu_hotspots/cap_30030_v0669_1_check/run.log)

## 原地合并 G 树

0.66.8 的 CPU G 树在一个 P+1 槽缓冲区内逐层合并。首一多项式乘法允许输出覆盖输入，各并发任务只写自己节点的区间；奇数尾无需搬运。构建分段 F 树的子树根时也直接转移系数存储。下表比较 0.66.7 DLL `f55b0736116fd2e3` 与 0.66.8 DLL `0e7b52c2995e0baf`。两边固定相同 D/P、FFT、树策略和请求 B2，各两条完整 NF，按 AB/BA 执行。耗时取各侧中位数，工作集取各侧最大进程峰值。[Prime95 原地节点乘法](../../.refactor/p95v3106b01.source/ecm.cpp#L9396) · [逐次用时与峰值](../../data/experiments/stage2_cpu_inplace/ab_summary.json)

| 指数、线程 | B2 | D/P | 整曲线（秒），原 → 新 | 建树（秒），原 → 新 | 峰值工作集（MiB），原 → 新 |
|---|---:|---|---:|---:|---:|
| M65521，1T | 20 亿 | 43890/4320 | 27.598 → 26.685 | 12.000 → 10.942 | 2949 → 2822 |
| M225287，4T | 4.5 亿 | 16170/1680 | 22.361 → 21.266 | 9.141 → 7.725 | 2153 → 1989 |
| M262139，1T | 1.2 亿 | 13860/1440 | 22.718 → 22.681 | 8.254 → 7.599 | 2210 → 2041 |

本机为 Ryzen AI 9 HX 370，GWNUM 31.6，Windows x64。使用宽位矩阵的 Edwards save，B1=1000、sigma=26、4096 MiB，1T 固定逻辑 CPU 1，4T 限于 1/3/5/7，采集避让编译，频率与功耗未采样。整曲线计时包含重构、规划、算术、GCD 和清理。M262139 的两对整曲线一快一慢，中位数接近持平。发布配置通过 37 项回归，包含 1T/4T 的奇数尾、批归一化、已知因子和中断；M262139、D=13860、B2=400 万另以 1T/4T 各验证三处独立 GMP 投影。[发布配置回归](../../data/experiments/stage2_cpu_inplace/regression/summary.json) · [全宽阶段对照](STAGE2.md#宽位单线程阶段耗时)

## 宽位 G 树与固定操作数

Ryzen AI 9 HX 370，GWNUM 31.6，外层 polymult 和系数 FFT 均使用 AVX-512。复用宽位矩阵的 Edwards save 和已知因子，B1=1000、sigma=26、预算 4096 MiB。1T 绑定逻辑 CPU 5，4T 绑定 1/3/5/7，同一时间只跑一条曲线，轮询避让编译。功耗、有效时钟及温度未采样。整曲线秒数取引擎从曲线重构到算术检查及清理的墙钟，排除读档、进程启动和发布。建树与折叠均已计入整曲线。[输入矩阵](STAGE2.md#cpu-宽位分区矩阵)

**0.66.7 紧凑 G 树。** 归一化后，G 的每个节点都是首一多项式。度为 d 的节点只需存低 d 项，所以 n 个真实根在任一中间层都只占 n 个槽。先将叶子两两相乘，层间轮换缓冲区，输出树根时写入最高项 1。两个满块缓冲区从各 2P 个 GW 数降为各 P+1 个。下表比较 0.66.6 基线与正式 DLL `f55b0736116fd2e3` 或候选 DLL `47619578c32b6a68`。每对独立运行，轮换先后，自动 D、FFT、F 树策略和 giant 范围在每对内相同。耗时取各侧中位数，工作集取各侧最大的进程峰值。[逐次配对](../../data/experiments/stage2_cpu_tree_fold/paired_summary.json) · [存档与二进制 SHA-256](../../data/experiments/stage2_cpu_tree_fold/sha256.json)

| 输入、新版、对数 | B2 | D/P · G 块数 | 整曲线（秒），原 → 新 | 建树（秒），原 → 新 | 进程峰值（MiB），原 → 新 |
|---|---:|---|---:|---:|---:|
| M262139，1T 正式，2 对 | 4.5 亿 | 13860/1440 · 23 | 76.511 → 75.260 | 29.937 → 27.122 | 2466 → 2210 |
| M65521，1T 正式，3 对 | 20 亿 | 43890/4320 · 11 | 32.401 → 30.607 | 14.440 → 13.234 | 3148 → 2949 |
| M262139，1T 候选，2 对 | 4.5 亿 | 13860/1440 · 23 | 74.884 → 71.423 | 28.888 → 26.448 | 2466 → 2210 |
| M65521，1T 候选，2 对 | 20 亿 | 43890/4320 · 11 | 32.212 → 31.560 | 14.339 → 13.184 | 3148 → 2949 |
| M225287，4T 候选，2 对 | 4.5 亿 | 16170/1680 · 17 | 23.092 → 22.691 | 10.005 → 8.852 | 2403 → 2153 |

M65521 正式版三对分别快 6.23%、3.64%、6.24%。M262139 的候选两对均快约 4–5%，正式版第一对慢 2.57%，反向顺序第二对快 5.71%。正式版两对的建树和进程峰值都下降，折叠中位数从 22.476 增到 23.489 秒，整曲线加速幅度仍待更多样本确认。M262139 的历史 Prime95 单线程用时 27.648 秒，实际 B2=459428970、D/P=30030/2880，日志报告构造 5 次 PolyG。ECM-ELF 仍需 23 块，正式版整曲线中位用时为其 2.72 倍。两边实际 B2 和绑核不同。[Prime95 日志与计时口径](STAGE2.md#prime95-单线程差距)

正式 DLL `f55b0736116fd2e3` 通过全部 37 项 CPU 回归。1T 和 4T 自检均覆盖 509 根的奇数尾，该形状在下一层恰有 128 个任务，触发批归一化。M262139、D=13860、B2=400 万另以 1T、4T 各核对三处独立 GMP 投影。小位宽另用完整 M127、sigma=17、B1=1000、B2=10 亿、512 MiB、1T 测五对：系数 FFT 为 FMA3 长度 32，外层为 AVX-512，整曲线中位数 0.494 → 0.485 秒，五对均缩短。[发布配置回归](../../data/experiments/stage2_cpu_tree_fold/v0667_regression/summary.json) · [正式版逐次测量](../../data/experiments/stage2_cpu_tree_fold/paired_summary.json)

**G 树逐层计时。** 固定 D 的 1T 诊断 DLL（`a683236a84ec1cc7`）逐层记录节点乘法和该层的批归一化。M262139、B2=4.5 亿、D/P=13860/1440 的 23 个 G 块共用约 25.74 秒完成这些层操作；11 层中单层累计 1.69–3.17 秒，最慢层占约 12%。M65521、B2=20 亿、D/P=60060/5760 的 6 个块，13 层合计约 7.95 秒。两项各测一条，层计时排除了线性叶准备、F 树构造及其他外层开销。结果支持同时减少各层写入量。[原始分层与逐曲线汇总](../../data/experiments/stage2_cpu_tree_fold/summary.json)

**固定 D 的两个独立实验。** 每格三次完整 NF，交替三个 DLL 的运行顺序，取各自中位数。下表中的两个候选都从 0.66.6 基线单独构建。直接叶对候选用 `xy` 与 `−(x+y)` 生成二次多项式的低两项；预变换候选在连续满块复用 F 和倒数的频域表示。[逐次命令与日志](../../data/experiments/stage2_cpu_tree_fold/)

| 指数、B2、D/P（1T） | 基线整曲线（秒） | 直接叶对：整曲线／建树（秒） | 预变换：整曲线／折叠（秒） |
|---|---:|---:|---:|
| M65521，20 亿，34650/3600 | 33.548 | 32.633／13.608 | 32.739／8.474 |
| M262139，1.2 亿，9240/960 | 29.310 | 28.471／10.330 | 29.023／7.168 |

两行基线建树分别为 14.624、11.865 秒，折叠为 9.026、7.489 秒。预变换令进程峰值工作集中位数分别从 2428 增至 2850 MiB、从 2540 增至 2991 MiB。分层诊断所用的两组较大几何各已规划约 3921 MiB，预算余量不足以启用双操作数缓存。该候选保留为实验；可进一步单独计量只缓存 F 或倒数时的准备成本、额外峰值与回本块数。基线、直接叶对、预变换 DLL 标识依次为 `99456e237f73b9b2`、`e8859db9d7d51d6b`、`1be210e814965875`。

## 0.66.6 折叠低半乘减

每个 G 块合入后需要低 P 项余式 `T − QF`。polymult 用一次 FNMADD 生成这些系数；F 的首一项只对 P 次及更高次有贡献，低半乘积只传入 P 个系数。选型、B2 和树策略均沿用 0.66.5。数学自检覆盖整除、非零余式、非满 G 块和独立 GMP Horner。[CPU 求余](../../src/ecm/stage2/cpu/gwpoly.cpp) · [Prime95 对应折叠](../../.refactor/p95v3106b01.source/ecm.cpp#L9474)

同一台 HX 370，GWNUM 31.6，4096 MiB，B1=1000、sigma=26，沿用下节相同绑定、编译避让、时钟及计时口径。基线 DLL 为 9fa1e4b4a573dbb5，融合 DLL 为 99456e237f73b9b2。三个重复的条件交替基线／候选顺序，表取各侧中位数；生产 B2 两行各追加一对，先候选后基线。每对都完成两条 NF。折叠列包含在整曲线计时内。

| 指数、线程 | B2 | 配对轮数 | 整曲线（秒），原 → 新 | 折叠（秒），原 → 新 |
|---|---:|---:|---:|---:|
| M65521，1T | 20 亿 | 3 | 30.312 → 29.829 | 8.210 → 7.623 |
| M262139，1T | 1.2 亿 | 3 | 27.218 → 26.845 | 6.930 → 6.876 |
| M262139，1T | 4.5 亿 | 1 | 72.838 → 71.997 | 21.747 → 20.495 |
| M225287，4T | 4.5 亿 | 1 | 23.657 → 23.051 | 6.051 → 5.275 |

M262139、4.5 亿的单线程持出样本中，建树 28.14 秒、折叠 20.50 秒、点生成 18.96 秒、下降 4.14 秒。对照 Prime95 在上调实际 B2 后的 27.648 秒，仍相差约 2.60 倍。[逐次测量](../../data/experiments/stage2_cpu_fold/summary.json) · [发布配置回归](../../data/experiments/stage2_cpu_fold/v0666_regression/summary.json)

## 0.66.5 分段重建 F 树

Ryzen AI 9 HX 370、GWNUM 31.6、4096 MiB。使用宽位矩阵相同的 Edwards save、B1=1000、sigma=26 和请求 B2，比较 0.66.4 与分段重建候选。每侧两次独立 NF，顺序 AB/BA，取整曲线秒数中位数。1T 固定逻辑线程 5，4T 使用 1/3/5/7，采集期间避让编译。沿用机器时钟设置，未测功耗。基线 DLL 为 aa86c2b2f7acfe76，实验 DLL 为 28dc725818ab0d99；正式 0.66.5 DLL 为 9fa1e4b4a573dbb5，增加布局日志。工作集列是两次中较大的 Windows 进程峰值。

| 指数／线程 | B2 | G 块数 | 原 → 新耗时（秒） | 原 → 新峰值工作集（MiB） |
| --- | ---: | ---: | ---: | ---: |
| M65521／1T | 80 亿 | 43 → 24 | 107.235 → 82.391 | 3148 → 2481 |
| M262139／1T | 4.5 亿 | 36 → 23 | 89.555 → 73.910 | 3086 → 2466 |
| M262139／4T | 4.5 亿 | 36 → 23 | 37.240 → 31.195 | 3089 → 2470 |

M262139 单线程从 D=10920、P=1152 改为 D=13860、P=1440。点计算 23.72 → 19.05 秒、建树 34.89 → 27.88 秒、折叠 28.22 → 22.57 秒、下降 2.49 → 4.15 秒，均为两次中位数。子树重建增加的下降时间小于少建 13 个 G 块带来的收益。M65521 从 43890/4320 改为 60060/5760。两组均保持原 B2，没有凑整。Prime95 在 M262139 上单线程用 27.648 秒，实际 B2 上调到 459428970；当前 ECM-ELF 用时约为其 2.67 倍。[原始测量](../../data/experiments/stage2_cpu_rebuild/summary.json) · [Prime95 日志对照](STAGE2.md#prime95-单线程差距) · [预算算法](../usage/EDWARDS_CPU_STAGE2.md)

正式二进制在独立 M225287 单线程样本（4.5 亿，各一次）由 69.413 降至 56.270 秒。回归共 37 项，包含同一 D 强制预算触发完整／分段树、GMP 三点投影、因子与停止检查；M262139 另以 D=13860、B2=400 万通过三点投影。[回归汇总](../../data/experiments/stage2_cpu_rebuild/v0665_regression/summary.json)

## 0.66.0 指令集与提前初始化

Windows x64，Ryzen AI 9 HX 370，MSVC Release，GWNUM 31.6，本地 DLL 构建 `6bbf348cf243d3a4`。两组输入都是 Edwards AM、sigma=17、B1=1000 的 Stage1 save，4 线程，预算 512 MiB，进程继承亲和性，未锁频或采样功耗。每个输入先对三种构建分别跑一次 GMP 三点校验，再交替测 DLL 和静态版各 5 条完整 NF。下表为中位秒数。整曲线包含曲线重构、GW 初始化、算术和清理，排除进程启动、读档和发布；init 是整曲线中的子区间。

| 输入 | B2 | D | DLL 整曲线 | 静态整曲线 | DLL init | 实际系数 FFT |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| M127 | 10⁹ | 60060 | 0.6562 | 0.6481 | 0.3194 | FMA3，长度 32 |
| M2203 | 10⁸ | 30030 | 0.2281 | 0.2397 | 0.1383 | AVX-512，长度 128 |

两组默认外层 polymult 均为 AVX-512。对静态资格构建设置 `CL=/DECM_GWPOLY_TEST_NO_AVX512` 后，两组的外层 polymult 和系数 FFT 均选 FMA3，原始 save、D、B2 和 GMP 检查均相同。这项测试在同一台机器上限制 GWNUM 和 polymult 可用的指令，没有使用第二台物理 AVX2 主机。原始逐曲线数据、三份 EXE 及 DLL 的 SHA-256 在 `data/experiments/cpu_stage2_queue_066/release_isa/summary.json`。

GPU 队列可在上一条曲线使用设备时，提前在主机验证下一条记录、读取调优信息。CPU 队列在读档时已经重建 Edwards 的 A24，执行时核对记录指纹并复用 A24。上表的 init 还包括依赖当前 Q 的 baby 点、F 树、倒数以及工作区分配，这些都会消耗 CPU 和内存带宽。两组 init 占整曲线时间约 49% 和 61%；这个比例不能直接用作可节省时间。

当前保留串行曲线和曲线内多线程。值得单独试验的是在相同 N、承载形式、D、FFT 安全余量和线程预算下复用只读几何或已验证 FFT 计划。验证用同一多曲线 save，对比整队列吞吐量和单进程峰值内存，并检查逐曲线结果、停止与恢复。双工作区并发预建整个 F 树的收益仍待该对照确认。[GW 初始化边界](../../src/ecm/stage2/cpu/gwpoly.cpp) · [GPU 曲线预取与准入](../../src/ecm/stage2/task.cpp)

## 0.65.0 本地 DLL 与静态链接

同一 Ryzen AI 9 HX 370、Windows x64，MSVC 19.51 Release，亲和性 `0xAA`，单曲线、512 MiB 规划预算。固定输入为完整梅森数、Edwards AM、sigma=17、B1=1000，均从保存的完成点开始。每格先由两个版本各执行一次三点 GMP 乘积校验，再交替执行各 10 次普通完整 NF，保留全部正式样本。下表为单曲线中位秒数，包含曲线重构、GW 初始化、算术、GCD、检查和引擎清理。读档、进程/DLL 加载和发布另属外层。CPU 功耗、有效时钟和温度未采样。

| 输入 | B2 | D / P | 线程 | 静态 / s | DLL / s | DLL / 静态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M127 | 1,000,000,000 | 60060 / 5760 | 1 | 0.6656 | 0.6627 | 0.996 |
| M127 | 1,000,000,000 | 60060 / 5760 | 4 | 0.5367 | 0.5329 | 0.993 |
| M2203 | 100,000,000 | 30030 / 2880 | 1 | 0.2640 | 0.2611 | 0.989 |
| M2203 | 100,000,000 | 30030 / 2880 | 4 | 0.2064 | 0.2047 | 0.992 |

这四格均满足第一阶段 DLL/静态 ≤1.03 的中位耗时目标。小幅差值包含运行波动。M127 的系数 FFT 为 FMA3、长度 32，M2203 为 AVX-512、长度 128，二者的 polymult 均选择 AVX-512。两侧加载相同版本的 GWNUM 31.6，动态版加载的 DLL 构建指纹为 `9bb169d41d5438f0`。每个汇总保存静态 EXE、动态 EXE、GMP DLL、GWNUM DLL、输入 save 的 SHA256 和逐次观测，目录内附冻结二进制。Prime95 同机复测属于下一阶段。[M127 证据](../../data/experiments/cpu_stage2_dll_065/m127_final/summary.json) · [M2203 证据](../../data/experiments/cpu_stage2_dll_065/m2203_final/summary.json) · [配对采集器](../../tools/bench/compare_cpu_stage2_gw.py)

## 0.33.0 与 Prime95 历史对照

正式范围 36/36 次完成，全部为完整 NF；12 个单元各 n=3，没有丢弃首轮。下表为完整 Stage2 的中位秒数，最小/最大值保留在图及 CSV 中。Prime95 每格 n=1。

| M 指数 | N 位数 | 实际 B2 | Prime95 4T / s | GW 1T / s | GW 4T / s | 实测 1T/4T | GW 4T/Prime95 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1009 | 383 | 27,015,978,990 | 2.279 | 4.381 | 2.524 | 1.74× | 1.11× |
| 1009 | 383 | 278,982,814,110 | 6.317 | 18.686 | 11.315 | 1.65× | 1.79× |
| 10267 | 10232 | 27,015,978,990 | 6.460 | 17.577 | 10.060 | 1.75× | 1.56× |
| 10267 | 10232 | 273,142,759,890 | 35.871 | 126.512 | 63.976 | 1.98× | 1.78× |
| 16319 | 16272 | 27,015,978,990 | 11.455 | 29.779 | 14.447 | 2.06× | 1.26× |
| 16319 | 16272 | 264,004,751,010 | 52.502 | 213.929 | 94.962 | 2.25× | 1.81× |

四线程相对本实现单线程的加速为 1.65–2.25 倍；四线程耗时为 Prime95 历史四线程的 1.11–1.81 倍。此范围下已经有实际多线程收益，但仍慢约 10.8%–80.9%，不能宣称达到 Prime95 性能。单次历史对照没有误差估计，不能将这些差距外推到所有 CPU、B1 或 B2。

![完整 Stage2 耗时与实测范围（对数坐标）](attachments/stage2-cpu-gwpoly-0.33.0-log.png)

![完整 Stage2 耗时与实测范围（线性坐标）](attachments/stage2-cpu-gwpoly-0.33.0-linear.png)

GW 单线程 CPU 时间/进程墙钟中位值为 0.978–0.996；四线程为 2.49–3.14。占用比表示使用的 CPU 时间，不等于有效加速。四线程单进程峰值工作集的逐格中位值为 763.7–3287.0 MiB；没有相加组件峰值，也不将 4096 MiB 规划预算当成实测内存。36 次正常误差检查全部通过，记录的最大舍入误差约 0.22175，门限保持 0.40。

![线程加速、CPU 占用和单进程内存](attachments/stage2-cpu-gwpoly-0.33.0-resources.png)

实际几何也不同。下表的低/高仅指前表的两档请求 B2，实际配对仍使用前表精确界限；FFT 是每系数 GW 算术长度，不是外层多项式次数。

| M 指数 | B2 档 | GW D | GW P | GW FFT | Prime95 P | Prime95 FFT |
|---:|:---:|---:|---:|---:|---:|---:|
| 1009 | 低 | 240240 | 23040 | 128 | 20160 | 64 |
| 1009 | 高 | 630630 | 60480 | 128 | 63360 | 64 |
| 10267 | 低 | 240240 | 23040 | 640 | 20160 | 640 |
| 10267 | 高 | 240240 | 23040 | 640 | 46080 | 640 |
| 16319 | 低 | 180180 | 17280 | 896 | 20160 | 896 |
| 16319 | 高 | 180180 | 17280 | 896 | 37440 | 896 |

高档 10232/16272 位输入分别处理 50/85 个 G 块，低档为 5/9 个；原始分项显示 G 树和模 F 折叠是主要优化对象。F 树存储、D/P 选型、固定操作数预变换及下降调度都可能影响完整成本。需要固定几何与预算的独立对照才能归因，不能只按 FFT 长度、线程数或单个算子时间推断全部差距。

汇总为 `data/benchmarks/cpu_gw_poly_stage2_20261017/final_01/summary.json`、`cells.csv`；耗时两坐标图及资源图由[版本化绘图工具](../../tools/bench/README_STAGE2_VERSION.md)重绘为数字版本标注，PNG 副本位于相邻 attachments 目录，另有 SVG；原始图表保留。图表已核对标签、计时边界、样本数及内存口径。

## 输入与环境

输入取自 [Edwards 精确输入基准](EDWARDS_STAGE2.md) 的已独立验证 Stage1 save：M1009/M10267/M16319 对应的实际余因子 N 分别为 383/10232/16272 位，sigma=26、B1=50000。N 由原 M 剥离已知因子精确恢复，不是完整的原梅森数。两档请求 B2 为 2.6×10^10、2.6×10^11；测量采用 Prime95 日志中的实际调整值。CPU 的 1T/4T 条件与 Prime95 匹配相同 N、sigma、B1 和实际 B2，不按近似位宽配对。

CPU 为 Ryzen AI 9 HX 370、Windows 11，用户声明固定 4 GHz，亲和性 `0xAA`（逻辑 CPU 1/3/5/7）。当前 CPU 测量使用 1/4 线程，各格三次，保留首轮并逐轮交替线程顺序；曲线串行。4096 MiB 为规划预算，不是进程内存硬限制。没有固定或采样 CPU 功耗、温度和有效时钟，也没有隔离全部系统后台负载，不能由频率声明推出全部环境严格相同。

Prime95 参考为 31.4b05、4 线程、4 GHz，日志报告可用内存 4096 MB，每格历史样本 n=1。用户确认此前 3.1 GHz 的说明仅影响本轮 ECM-ELF 原型试跑，Prime95 `4Core@4GHz` 历史数据仍按 4 GHz 记录。原型耗时不进入本页统计，不按频率或线程比例换算。旧 libecm 参考矩阵保持停止，不与本页新后端样本混合。

版本为 ECM-ELF 0.33.0，GWNUM 31.6，GMP Zen3 DLL；MSVC 14.51.36231、Release `/O2`、静态 CRT。GWNUM 算术上下文在点任务中逐线程克隆，polymult 对大乘法使用 helper 线程；CPU 时间/墙钟占用与 1T/4T 实际加速分别报告。

## 计时与验证

- 本后端：从重构曲线开始，包含 GW 初始化、FFT/D 规划、点序列、全部多项式、GCD、检查及资源清理结束；不包含读档、进程启动和结果发布。另存进程墙钟与 CPU 时间。
- Prime95：初始化、主计算、最终 GCD 三个互斥计时之和，不能只取 Stage2 complete 的主计算时间。
- inner init/main 和 points/trees/folds/descent 仅用于诊断。它们不包含全部外层设置与清理，不是关闭的总时间账本，不能重复加到 native 时间中。

性能运行关闭额外 `--gw-check`，保留正常 GW 错误和 maxerr≤0.40 检查。每次核对输入元数据、实际后端、完成状态和真因子合法性；提前出因子的调用保留但不混入完整 NF 统计。正确性独立使用复合环 Horner、非零余式、多块 fold、三处 GMP 直接乘积、已知 Stage2 因子与真实停止回归，不把无因子运行本身当成算术正确的充分证据。

## 证据与复现

正式版本为 ECM-ELF **0.33.0**，由冻结源码版本头及运行结果核对。完整依赖与实际调用参数随原始证据保存，不用当前同名程序推定冻结版本。

证据根目录 `data/experiments/cpu_gw_poly_stage2_20261017/`：

- `fixed4g_01/` 保存正式逐调用日志、结果、CPU 占用和单进程峰值工作集，冻结 EXE/DLL、GW 库、链接的 libecm 静态库、项目源码与头文件、原参考计划、save 和收集脚本。依赖清单随冻结研究保存。
- `frequency_clarification.json` 记录用户频率澄清；原型和失败证据保持原文，不覆盖。
- `validation_05/` 有 31 项 GW 后端门禁通过，与正式计时使用同一冻结 EXE，包含 GPU1 save 交接、10232/16272 位实际余因子的完整 GMP 投影，以及 M347、B2=2.6×10^12 的四线程完整投影校验。此大 B2 数学资格不外推到 16272 位性能；10^15 是整数规划参数边界，没有完成同规模实跑。
- `libecm_regression_01/` 有 39 项未启用 GW 的 CPU 流程门禁通过，保留 auto/NTT/plain 路径；同一正式 GW 二进制也在 `legacy_in_gw_build_01/` 通过 NTT/plain 两项续算检查。

复现入口为 [采集与绘图工具](../../tools/bench/README_CPU_GWPOLY_STAGE2.md)。原始研究已核对冻结输入与逐条结果；当前重绘复用已验收汇总，不重跑 CPU。数据和图表在忽略的 data 目录，公共 Git 不包含用户身份、AID 或真实结果校验值。

0.33.0 的对照使用单次读档入口。当前 GUI 与 worktodo 支持整曲线层级恢复；曲线内部恢复与舍入错误后自动扩 FFT 重算仍待实现。上述对照向其他设备、预算、一般模数、生产 B1 与大位宽 B2≥10^12 的外推需要独立验收。[CPU 队列与恢复](../usage/EDWARDS_CPU_STAGE2.md#worktodo停止与跨后端续算)
