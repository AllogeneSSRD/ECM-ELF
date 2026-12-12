# 少曲线全宽 NTT Stage1

CUDA Stage1 的 NTT 后端可对完整梅森模数 `M=2^p−1` 运行 Suyama Montgomery PARAM0 和 Atkin–Morain Edwards。两种曲线共用设备上的 x-only 阶梯，一条曲线也会将同层的独立乘法一起提交。GPU1 RTX 4060 Laptop 上，8191／16001 位的 PARAM0 单曲线设备阶段短于本机 CGBN 对照。该对照的 CGBN 批量提高到 192 条后，CGBN 的吞吐更高。

生产入口接受完整 `2^p−1`，或有原始梅森元数据的已知因子任务，单批最多容纳 512 条曲线。CUDA 默认策略在实际模数位宽达到 16384 且符合 NTT 条件时选择 NTT，也可显式启用。队列会按可用显存和调优结果拆分任务。PARAM0 使用 `lcm(1…B1)` 或 `12·lcm(1…B1)`，Edwards 使用 `48·lcm(1…B1)`，按所选窗口走原生 2XY NAF 或 x-only 阶梯。独立算术探针可输出未归一化的 X/Z 与 GMP 对拍。生产入口复用曲线构造、save、结果账本和 Stage2 交接。配置见 [Stage1 用法](../usage/STAGE1.md#cuda-全宽-ntt)。

调优用法、采样口径和显存准入见 [Stage1 NTT 调优](../usage/TUNE.md)。4070 Ti 上从 107 到 5,242,877 位的完整 Edwards Stage1 曲线成本和并行吞吐见 [全位宽生产复测](STAGE1.md#07313-生产复测)。

AMD NPU 上另有独立的 512 位 PARAM3 SIMD CIOS 原型，按完整 Stage1 主循环统计 1 至 32 tile 的批量吞吐。XDNA 的小域 NTT 则验证了模 12289 的变换和融合卷积。[PARAM3 主循环多列热图](STAGE1.md#xdna-2-param3-多列主循环吞吐) · [小域 NTT 原型](../development/NPU_NTT12289_DRAFT.md)

## P−1 的 128K PRPLL 准入与吞吐

128K 是当前 type 71 和 74 的最小计划长度。PRPLL 原生整数形状允许低至 3 bit/word，但 128K 在 10 bit/word 以下会进入长进位，内建计划使用短进位。因而现有集成的最低指数为 `10 × 131072 = 1310720`，第一个可用的梅森质数指数是 1310723。两张卡都验证了 1310719 导出失败、1310723 导出并执行成功。生产 worker 按设备和指数生成计划。[PRPLL 最低位宽](https://github.com/preda/gpuowl/blob/6dd3d86112bc40f74fb4d280b830eae5c847b07d/src/FFTConfig.h#L56) · [PRPLL 进位选择](https://github.com/preda/gpuowl/blob/6dd3d86112bc40f74fb4d280b830eae5c847b07d/src/Gpu.cpp#L1518) · [计划长度集合](../../include/ecm/stage1/prpll_length.h)

0.79.3 CUDA worker（SHA-256 前缀 `d82790882f2255c7`），驱动 610.88。每设备和配置独立运行一个 B1=3,000,000 单 worker，Graph4。首份非零进度后预热至少 5 秒，取 3–5 个连续进度间隔，跨度 9.8–18.2 秒，计入途中 Gerbicz 校验。区间结束后安全停止并写入已验证断点。下列每组依次为 type 1、71、74，单位是指数位每秒，功耗为 NVML 500 ms 遥测中 GPU 利用率至少 80% 的板功耗中位数。

- **M1310723，4070 Ti**　18,108 / 33,558 / 25,465 iter/s，功耗 62.5 / 123.1 / 118.3 W（49 / 37 / 39 点）。长度为 64K / 128K / 128K。
- **M1310723，4060 Laptop**　10,776 / 14,061 / 11,342 iter/s，功耗 16.7 / 28.4 / 28.0 W（72 / 63 / 67 点）。长度为 64K / 128K / 128K。
- **M1800017，4060 Laptop**　13,937 / 14,074 / 11,339 iter/s，功耗 23.2 / 28.7 / 28.3 W（65 / 63 / 68 点）。加权 Goldilocks 换到 80K 后和 71 的差距约 1%，并超过 74。

同一构建在 4060 Laptop 上用 B1=65,536、每个默认形状三组 100 ms CUDA 事件补扫。74 在 M1885007 仍落后于 80K Goldilocks，到了 M1910009，Goldilocks 换成 128K 后 74 再次领先。初筛仅计生产迭代，功耗未单独采样。交叉区间随设备和选长变化。[边界补扫](../../data/experiments/pm1_prpll_crossover_0793/adaptive-gpu1.log)

这些是 P−1 单任务的结果。ECM 每个标量列有多次不同坐标的平方和通用乘法，其设备吞吐需单独测量。[GPU0 初筛](../../data/experiments/pm1_prpll_crossover_0793/boundary-wide-gpu0.log) · [GPU1 初筛](../../data/experiments/pm1_prpll_crossover_0793/boundary-wide-gpu1.log) · [稳态原始数据和断点](../../data/experiments/pm1_prpll_crossover_0793/steady/)

## PRPLL P−1 生产队列并行

RTX 4070 Ti，驱动 610.88，CUDA 0.85.19（DLL SHA-256 前缀 `97ffe992d8d2`）。Type 74 固定 384K、Graph4、L2 持久化，六个指数为 19561309、19561343、19561351、19561361、19561363 和 19561369。每任务 B1=B2=8192，共推进 11,822 位。缓存预热后每档运行三个交错的独立进程，墙钟从进程启动到队列清空，含 Gerbicz、存档、GCD、补位和队列收尾。六个指数的 Prime95 存档跨三档九次运行逐字节一致，所有末点 `errors=0`。[二进制与输入](../../data/experiments/pm1-prpll-production-batch-08519/production/identity.json) · [逐次计时和哈希](../../data/experiments/pm1-prpll-production-batch-08519/production/results.json)

- Batch 1 为 2,097 已校验 iter/s，整队 33.83 秒，活跃板功耗 88.6 W（92 点）。
- Batch 3 为 4,774 已校验 iter/s，整队 14.86 秒，活跃板功耗 190.8 W（61 点）。吞吐较 batch 1 高 127.67%。
- Batch 4 为 4,958 已校验 iter/s，整队 14.31 秒，活跃板功耗 173.0 W（61 点）。吞吐较 batch 1 高 136.43%。

功耗为每 250 ms 采样中 GPU 利用率至少 50% 的中位数，三档的 SM 时钟中位数均为 2610 MHz。Batch 3 达到 batch 4 整队中位吞吐的 96.29%，两档三次样本范围重叠。初始配方的设备调优以 batch 3 为峰值，达到 20,870 iter/s。生产日志中最后一次验证到完成通知的单任务间隔中位数为 4–5 秒，覆盖最终存档和 GCD。当前端到端数据对应这个短队列。长 B1 的稳态收益待复测。[计时和功耗汇总](../../data/experiments/pm1-prpll-production-batch-08519/production/summary.json) · [设备调优日志](../../data/experiments/pm1-prpll-production-batch-08519/production/tune/tune.log)

同一设备和构建固定 M19561309、B1=8192、batch 3、FFT `4:256:3:256:202` 和 Graph4。五种寄存器配方分别比较 L2 开关，计划预热后各取三轮交错调优，每轮五组聚合 CUDA 事件计时，组目标为 100 ms，开启 L2 时各轮的组时长中位数为 35.8–95.8 ms。L2 开启时，基线 `INPLACE=1` 为 20,891 iter/s，三项分别调整时为 20,897、20,979、20,989 iter/s。联合设置 `REGMI61=40, REGMO61=40, REGCF323161=8` 后为 21,557 iter/s（+3.19%）。三轮联合组的最小值 21,414 高于基线最大值 20,983 iter/s。计时覆盖设备推进。生产另用联合配方完成 M19561309、M19561343、M19561351，三份 Prime95 存档与单任务基线相同。这组未采集连续板功耗。[逐次样本](../../data/experiments/pm1-prpll-production-batch-08519/use-ab/samples.json) · [获选调优文件](../../data/experiments/pm1-prpll-production-batch-08519/use-ab/production-tune.toml) · [生产队列日志](../../data/experiments/pm1-prpll-production-batch-08519/use-ab/production-queue/run.log)

## Edwards PRPLL FFT3161

RTX 4060 Laptop GPU1、驱动 610.88，CUDA 开发构建 0.79.4（SHA-256 前缀 `4a257820d6e7ca24e`）。M5000011 固定 sigma=26、NAF w6、B1=8192、一条曲线。按 Goldilocks、71、71、Goldilocks 的顺序运行四个冷进程，两种后端均用 256K。CUDA event 计 11,800 个生产 NAF 列，计入符号加点，排除曲线构造、字典、回读和发布。四次存档中的结果一致。

- 加权 Goldilocks 为 744.4 / 821.9 列每秒，整进程 19.60 / 18.31 秒。活跃功耗中位数为 36.3 / 37.1 W，分别取 29 / 28 个点。
- FFT3161 为 700.9 / 739.4 列每秒，整进程 27.07 / 26.22 秒。活跃功耗中位数为 38.2 / 38.5 W，分别取 31 / 31 个点。两次主机字典耗时 5.88 / 6.67 秒。

功耗每 500 ms 采样，保留 GPU 利用率至少 80% 的样本。首版在 5M 的主循环约低 8%，冷启动还承担主机仿射字典的成本。[原始计时、功耗和存档](../../data/experiments/edwards_prpll_3161/timing-7cp4uxun/) · [启用方式](../usage/STAGE1.md#edwards-prplltype-7174)

### Edwards FFT323161 双曲线频谱复用

RTX 4070 Ti 上，M20000003、B1=256、NAF w6、Graph、393,216 点、sigma 26–27 的三组配对中，启用三路频谱复用后，双曲线主循环设备时间中位数从 3,762.876 ms 降到 3,065.966 ms，减少 18.5%。六次运算的存档逐字节一致。计时为批量列循环的 CUDA 事件时间，字典构造、建图和末端回读另计。两份 0.86.0 开发版 DLL 的 SHA-256 前缀分别为 `93e9bd386316` 和 `b1b5893f4e2b`。遥测每 200 ms 采样，利用率至少 80% 的 318 个样本中板卡功耗中位数为 123.7 W，SM 频率中位数为 2610 MHz。同一配置三组的时间有波动，保留全部样本。 [原始日志、计时和存档哈希](../../data/experiments/prpll-batch-0860/performance-wide/)

同卡同构建以 B1=4096、sigma=26、w6 各完成一条宽位曲线，计时边界相同。M10000019 用 384K，设备段为 516.6 列每秒，整进程 33.34 秒，活跃功耗 42.9 W（20 点）。M19561309 用 768K，设备段为 261.7 列每秒，整进程 79.75 秒，活跃功耗 47.6 W（44 点）。后一档的主机字典耗时 41.19 秒。M19561309 另以 B1=7 对拍 CPU GMP Edwards，完整存档逐字节一致。[宽位原始数据](../../data/experiments/edwards_prpll_3161/measure.log) · [GMP 对照](../../data/experiments/edwards_prpll_3161/wide-qualification/)

GPU 字典构建使用同卡、同驱动和相同 M19561309 曲线复测一次。CUDA 开发构建 SHA-256 前缀为 `392dcd72a1c60e14`，从 tune 和编译缓存加载 768K `1:256:3:512:202`，整进程 41.93 秒。字典耗时 6.00 秒，其中 GPU 运算约 0.19 秒，GMP 根求逆约 5.81 秒。生产循环为 288.1 列每秒。FFT 形状随调优改变，生产循环差异同时包含选型影响。活跃功耗中位数为 47.7 W（40 点，每 500 ms 采样，GPU 利用率至少 80%）。完整存档与主机字典基线逐字节一致。[新计时与功耗](../../data/experiments/edwards_prpll_device_tune/wide-7q_2fk_3/production/measure.json) · [形状选择](../../data/experiments/edwards_prpll_device_tune/wide-7q_2fk_3/tune/run.log)

### 4070 Ti 同列频谱复用

RTX 4070 Ti、驱动 610.88。M19561309 固定 B1=4096、sigma=26、NAF w6、单曲线、投影字典、768K `1:256:3:512:202`，启用 Graph 并关闭 L2 持久化。0.79.6 与 0.79.8 本机构建各运行三个独立进程，交替执行顺序。二进制 SHA-256 前缀分别为 `a8ed510251909003a`、`98d536a3e12aab8d`。CUDA event 计量 5,929 个 NAF 列，含 848 次加点，排除建表、末点回读及发布。

主循环中位数从 1,343.4 降至 1,189.4 µs/列，吞吐从 744.4 升至 840.7 列/秒。六份存档逐字节一致。后端报告的自有缓冲预算增加约 211 MiB，包含字典频谱和中间频谱缓冲。NVML 每 150 ms 采样，合并两组 GPU 利用率至少 80% 的 276 个样本，板功耗和 SM 时钟中位数分别为 208.0 W 和 2610 MHz。[原始日志、二进制标识和样本](../../data/experiments/edwards_prpll_spectra_0798/compare-baseline-final/summary.json) · [算术与调度](../architecture/NTT.md#edwards-fft3161-的同列频谱)

### FFT3161 零列进位融合

RTX 4070 Ti，驱动 610.88，本地 0.79.12 融合版 SHA-256 前缀 `094c33b48bf8cd47`，同源对照仅关闭零列融合，SHA-256 前缀 `2bdff09cf519feb3`。固定 M19561309、B1=128、Edwards w6、单曲线、768K `1:512:3:256:202` 和相同 USE 配方。两条路径各跑三个独立进程，交替顺序，取 CUDA event 主循环吞吐中位数。复测的每个设置各取两组，目标 200 ms。生产曲线固定 sigma 26，使用投影字典。未采集连续板功耗。

关闭 L2 持久化时，调优采样由 928.4 升到 957.6 列/秒，生产主循环由 905.8 升到 936.1 列/秒。开启持久化的调优采样由 839.0 升到 876.6 列/秒，六次复测均选中关闭。生产六份存档逐字节一致。RTX 4060 Laptop 的 128K M1310723、B1=256、sigma 26、w6、单曲线用相同两份二进制各跑三次，主循环中位数由 1401.0 升到 1431.5 列/秒，存档逐字节一致。 [4070 Ti 样本](../../data/experiments/prpll_edwards_zero_fusion/benchmark-wyktp_0m/results.json) · [4060 Laptop 样本](../../data/experiments/prpll_edwards_zero_fusion/small-ltls2k3p/results.json)

4070 Ti 将 B1 增至 4096 后，以同形状、同配方、L2 持久化关闭各运行两次。生产主循环中位数由 907.4 升到 935.3 列/秒，四份存档逐字节一致。 [长标量样本](../../data/experiments/prpll_edwards_zero_fusion/long-e3f8jd7k/results.json)

同一 4070 Ti 配置的 Nsight Systems 时间线中，正式采样每七列有一个非零列。设备内核从 90.86 降至 84.86 个/列，`fftP` 从 8.14 降到 6.64 个/列，并使用 1.50 个 `carryFused`/列。分别在两种 L2 设置各取两个计时组，内核计数一致。 [内核计数](../../data/experiments/prpll_edwards_zero_fusion/trace-1o2dc4ef/kernel-counts.json)

### FFT3161 倍点逆变换线性组合

RTX 4070 Ti、驱动 610.88、M19561309、B1=4096、sigma 26、Edwards w6、单曲线、投影字典。固定 768K `1:512:3:256:202`、相同 USE 配方、Graph 开启、L2 持久化关闭。0.79.12 对照已含零列进位融合，SHA-256 前缀 `48d8d649bf04cfd54`。逆变换合并探针的前缀为 `83f4015723436ba2e`。两种二进制各跑三个独立进程，交替顺序，取 5,929 个 NAF 列的 CUDA event 生产循环吞吐中位数。由 935.9 升至 1042.1 列/秒（+11.4%），六份存档逐字节一致。未采集连续板功耗。 [长标量样本](../../data/experiments/prpll_edwards_zero_fusion/long-q1vbslvv/results.json)

在相同 4070 Ti 上的 B1=128 Nsight 对照中，每七列有一个非零列，按 CUDA event 端点分别提取两组。关闭 L2 持久化时，内核从 84.86 降至 68.86 个/列，`fftP` 从 6.64 降至 2.64 个/列，融合进位从 1.50 增至 5.50 个/列。线性组合内核约 50 µs/列，替换的整数 `double_sums` 约 95 µs/列。新路径的尾部与中间变换合计约 535 µs/列。 [事件区间与内核计数](../../data/experiments/prpll_edwards_zero_fusion/trace-fma693eb/inverse-sums-profile.json)

RTX 4060 Laptop 的 128K M1310723、B1=256、sigma 26、w6、单曲线用上述两种二进制，各运行三个独立进程并按相同 CUDA event 边界计时。生产循环吞吐中位数从 1431.4 升至 1508.3 列/秒（+5.4%），六份存档逐字节一致。 [4060 Laptop 样本](../../data/experiments/prpll_edwards_zero_fusion/small-209qww03/results.json)

将模域加减进一步并入 `carryFused` 读取的探针，以同一 4070 Ti、M19561309、B1=4096 配置和计时区间各跑两个独立进程。正式构建和探针二进制的 SHA-256 前缀分别为 `f73dd6e6d4614b1b`、`8b0db403f071f321`，吞吐中位数为 1042.5 和 1086.9 列/秒（+4.3%），四份存档逐字节一致。B1=128 的 Nsight 对照显示独立加减原占约 53 µs/列，合入后进位内核合计增加约 18 µs/列，计时组的总耗时减少约 40 µs/列。 [读取融合样本](../../data/experiments/prpll_edwards_zero_fusion/long-cdlrruln/results.json) · [读取融合时间线](../../data/experiments/prpll_edwards_zero_fusion/trace-0islttcv/inverse-sums-profile.json)

### FFT3161 倍点尾部共享

双宽单尾部内核让 `X²`、`Y²`、`XY` 共用 X 和 Y 的高度正变换。对两个域分别使用原有配对公式和三次逆变换，保留 PFA 自配对行的原有处理。768K 与 128K 的随机输入上，三个尾部输出的有效系数与分开执行相同。

RTX 4070 Ti、驱动 610.88、M19561309、B1=4096、sigma 26、Edwards w6、单曲线，使用投影字典、768K `1:512:3:256:202`、同一 USE 配方和 Graph，L2 持久化关闭。在已融合进位读取的探针中，用同一二进制（SHA-256 前缀 `af53abdff9881572`）开关两个域的共享，每个设置交替运行三个独立进程。CUDA event 计量 5,929 个 NAF 列的设备主循环，中位数由 1088.6 升至 1123.9 列/秒（+3.2%）。六份存档逐字节一致。未采集连续板功耗。 [长标量样本](../../data/experiments/prpll_edwards_zero_fusion/long-_ng7n082/results.json)

同形状 B1=128 的 Nsight 对照取两组 CUDA event 区间。两个域各以一个共享内核取代一个尾部乘法和两个尾部平方，每列从 67.86 降至 63.86 个内核，尾部合计由约 332 降至 303 µs/列，其中 GF31 约省 11 µs、GF61 约省 18 µs。GF31 和 GF61 共享内核分别使用 56 和 96 个寄存器，时间线记录的每线程局部内存均为零。RTX 4060 Laptop 在 128K M1310723、B1=256、同样各跑三次，主循环中位数从 1525.2 升至 1583.6 列/秒，六份存档一致。 [GPU 时间线](../../data/experiments/prpll_edwards_zero_fusion/trace-n36_krkc/inverse-sums-profile.json) · [4060 Laptop 样本](../../data/experiments/prpll_edwards_zero_fusion/small-46xs8foj/results.json)

将 `Z²` 和 E/F/G/H 的模域加减加入尾部，可在高度逆变换前生成四个线性组合，随后用普通的 `carryFused`。使用含逐系数核对的同一二进制（SHA-256 前缀 `ff686a52991df46e`），4070 Ti 上同一宽位长标量各交替运行三次，主循环中位数从三路共享的 1127.4 升至 1143.8 列/秒（+1.5%）。每次核对四个输出在两域合计 6,291,456 个系数，六份存档一致。4060 Laptop 的 128K 独立核对覆盖 1,048,576 个系数，三轮对照的另一份同源二进制（前缀 `e032f4a4308ac6ad`）由 1577.9 升至 1605.6 列/秒，六份存档一致。 [4070 Ti 样本](../../data/experiments/prpll_edwards_zero_fusion/long-ysb8k_b0/results.json) · [4060 Laptop 样本](../../data/experiments/prpll_edwards_zero_fusion/small-64qzd49y/results.json)

四路探针的 B1=128 Nsight 对照中，进位合计由约 194 降至 171 µs/列，尾部合计仍约 303 µs/列。GF31 和 GF61 的四路内核分别使用 64 和 126 个寄存器，均未使用线程局部内存。 [四路尾部时间线](../../data/experiments/prpll_edwards_zero_fusion/trace-vuy_lkm7/inverse-sums-profile.json)

同一 4070 Ti 四路探针、相同 B1=4096 输入和配方，NAF w6 和 w8 各交替运行两次。w8 将加点从 848 降至 657，NAF 列数从 5,929 变为 5,931。设备循环中位数从 1143.2 升至 1213.6 列/秒（+6.2%），四份存档一致。CUDA 工作区和字典等程序自有显存从 0.93 增至 3.19 GiB。把曲线准备和最终归一化计入，从曲线准备开始至归一化结束的墙钟中位数从 14.07 增至 14.32 秒。 [NAF 对照](../../data/experiments/prpll_edwards_zero_fusion/long-at7k3tat/results.json)

同一配方把 B1 增至 16,384 后各跑一条曲线。w8 将加点从 3,358 降至 2,633，设备主循环由 20.62 缩至 19.53 秒，从曲线准备至归一化结束由 29.62 缩至 29.04 秒，两份存档一致。该单组结果用于确认更长标量下的收益，精确交叉点仍需分档复测。 [B1=16,384 对照](../../data/experiments/prpll_edwards_zero_fusion/long-262e51x0/results.json)

#### 独立 Z² 对照

拆分探针在指定的素数域独立计算 `Z²`，共享尾部产生 E、G、H，进位读取阶段计算 `F = G - 2Z²`。固定 RTX 4070 Ti、驱动 610.88、M19561309、768K `1:512:3:256:202`、Edwards w6、同一 USE 配方和 Graph，L2 持久化关闭。B1=128 同一二进制（SHA-256 前缀 `b57722f8ca88798`）交替复测三轮，各轮取两个约 200 ms 的 CUDA event 区间。四路融合、仅拆 GF31、仅拆 GF61、两域都拆的中位数分别为 1170.5、1166.7、1169.4、1169.7 列/秒。未采集连续板功耗。 [拆分粗筛](../../data/experiments/prpll_edwards_zero_fusion/split-screen-jjck2xpb/results.json)

同一配方的 B1=128 Nsight 对照，分别从四路和两域拆分各取两组 CUDA event 区间。GF31 尾部从 64 降至 56 个寄存器，GF61 从 126 降至 96，两者的线程局部内存均为零。每列多执行两个独立平方尾部，尾部合计由 304.4 降至 303.1 µs/列，进位合计由 172.6 增至 176.3 µs/列。4060 Laptop 的 128K M1310723、B1=256、w6、单曲线用同一二进制各两次，设备主循环中位数由 1607.7 降至 1588.6 列/秒，四份存档逐字节一致。 [拆分时间线](../../data/experiments/prpll_edwards_zero_fusion/trace-k487p_9y/inverse-sums-profile.json) · [4060 Laptop 对照](../../data/experiments/prpll_edwards_zero_fusion/small-oo0q9uvf/results.json)

4070 Ti 的 B1=4096、sigma 26、w8、单曲线长标量，将同一二进制的四路融合和两域拆分各交替运行三次。按 5,931 个 NAF 列的 CUDA event 主循环计时，中位数由 1214.1 降至 1208.4 列/秒（−0.47%）。每次在两个域逐系数核对共 6,291,456 个尾部输出，六份最终存档逐字节一致。 [拆分长标量对照](../../data/experiments/prpll_edwards_zero_fusion/long-1lulsmka/results.json)

延后读取 Z 的独立探针先将 E 写入先前的 X 频谱缓冲，再在同一 GF61 尾部内读取 Z 并完成四路线性组合。在 4070 Ti 同形状 B1=128、w6 的单组生产主循环对照中，从 1145.7 升至 1159.3 列/秒，两份存档一致。CUDA 内核映像的 GF61 寄存器从 126 增到 128，局部内存为零。4060 Laptop 在同一 128K 配置各跑两次，主循环中位数从 1607.9 变为 1606.6 列/秒，四份存档一致。 [4070 Ti 短样本](../../data/experiments/prpll_edwards_zero_fusion/benchmark-8hlt39fy/results.json) · [4060 Laptop 短样本](../../data/experiments/prpll_edwards_zero_fusion/small-5g6ztj4j/results.json)

4070 Ti 的 B1=4096、sigma 26、w8、单曲线使用延后读取探针的同一二进制（SHA-256 前缀 `1e92f362235ecb5c`）交替开关该调度，各跑两个独立进程。5,931 个 NAF 列的设备循环中位数从 1210.4 升至 1225.4 列/秒（+1.24%），逐系数检查通过，四份最终存档逐字节一致。 [延后读取长标量对照](../../data/experiments/prpll_edwards_zero_fusion/long-ztkz9_8r/results.json)

相同 768K 配方的 B1=128、w6 Nsight 对照，各取两个关闭 L2 持久化的 CUDA event 区间。两条路径均执行 61.86 个内核/列，GF61 四路尾部由 73.6 降至 71.7 µs/列，事件区间的平均单列耗时由 864.4 降至 853.0 µs。 [延后读取时间线](../../data/experiments/prpll_edwards_zero_fusion/trace-mq1o2r9k/inverse-sums-profile.json)

#### 正式路径对照

当前 Edwards 计划在双宽单尾部形状启用四路共享及进位融合，SM89 的 `1:512:3:256:202` 形状启用 GF61 延后读取 Z。独立 `Z²` 方案保留为实验。RTX 4070 Ti、驱动 610.88、M19561309、B1=4096、sigma 26、w6、单曲线，固定该 FFT 形状、同一 USE 配方和 Graph，关闭 L2 持久化。以启用尾部融合前的正式构建（SHA-256 前缀 `f73dd6e6d4614b1b`）对照接入后的正式构建（`ba667ada40d89374`），各交替运行三个独立进程。5,929 个 NAF 列的 CUDA event 设备主循环中位数从 1042.7 升至 1154.3 列/秒（+10.7%），六份存档逐字节一致。未采集连续板功耗。 [正式构建对照](../../data/experiments/prpll_edwards_zero_fusion/long-ekjpm5j0/results.json)

同一配置改用 w8 后各执行一条曲线，CUDA event 计量 5,931 列，吞吐由 1100.3 升至 1222.9 列/秒，两份存档相同。另在 4060 Laptop 的 M1310723、128K、B1=256 上强制选择三路回退，最终存档与接入前的正式构建一致。 [w8 正式构建样本](../../data/experiments/prpll_edwards_zero_fusion/long-hsl31fpb/results.json) · [三路回退对照](../../data/experiments/prpll_edwards_zero_fusion/small-_3gs_p5_/results.json)

### 19M Edwards 初始化

RTX 4070 Ti 与 Ryzen AI 9 HX 370 上，`M19100069` 剥除已知因子 `512243489409844207`，取 sigma `8223236764220426`、B1=50000、w6、单曲线和缓存中的 768K FFT3161 `1:256:3:512:202`。生产日志与独立回放各取一次，均未连续采集功耗。生产 worker SHA-256 前缀为 `119107c8b749`，回放 worker 为 `49cff2cdc155f95b`，GWNUM 插件为 `23a220a8bd87b5d2`。

从 NAF 初始化到首段生产迭代，合计由 68.323 秒降至 14.935 秒。主机曲线准备由 60.932 秒降至 14.239 秒。仿射字典的 4.358 秒根求逆改为投影字典的 3.958 秒精确根 GCD，后者和设备迭代重叠。仓库回放的额外字典坐标占 96 MiB。两次设备事件计时为 97.830 和 100.948 秒，均覆盖 72117 列；写断点频率有差异，进程墙钟不可直接作为吞吐对照。余数、因子状态和存档校验和一致。 [回放日志](../../data/experiments/stage1_init_prime95_0795/production-19m-7uj3lvk8/new/run.log) · [初始化探针](../../data/experiments/stage1_init_prime95_0795/gw-compare.log)

### GMP、GWNUM 与 GPU NTT 曲线构造

RTX 4060 Laptop、Ryzen AI 9 HX 370、驱动 610.88。固定 Edwards w6、B1=128，禁用预构建，用 `ntt_curve_init` 强制三条路径。每组交替运行三个独立进程，取 `stage1_ntt_edwards_setup` 墙钟的中位数。该区间含曲线参数、固定点和主机准备，NAF 字典、主循环和存档各自计时。主机 GMP 和 GWNUM 使用一条构造线程，GPU 设备映射保留宽批的主机根求逆并行。板功耗未连续采样。

加权 Goldilocks 以首个 sigma `8223236764220426` 测得以下区间。单曲线中，GWNUM 在 32,749 至 65,521 位间超过 GMP，GPU 在 65,521 至 131,071 位间超过 GMP，在 262,139 至 393,241 位间超过 GWNUM。393,241 位三路耗时分别为 491.9、151.7、120.0 毫秒。八曲线从 32,749 位的 GMP 领先切到 65,521 位的 GPU 领先，此时三路为 112.6、106.6、83.7 毫秒。单曲线改用 sigma 26 后，GMP 和 GPU 在 524,287 位分别为 70.4 与 70.6 毫秒，在 1,048,583 位分别为 143.5 与 96.4 毫秒。Goldilocks worker 快照 SHA-256 前缀 `b04d3f4faccc591d7`。 [Goldilocks 原始数据](../../data/experiments/stage1_init_gpu_0797/verify4060-gpu1/)

单曲线的大 sigma 在 FFT3161 上，M1310723 的 GMP／GWNUM／GPU 依次为 2.306／0.431／0.597 秒，M5000011 为 15.111／2.005／1.289 秒。M10000019 只测 GWNUM 与 GPU，分别为 6.079 与 3.033 秒。M19100069 去掉已知因子 `512243489409844207` 后，固定为 768K `1:256:6:256:202`，测得 14.543 与 7.807 秒。后者 GPU 辅助点乘、投影映射和归一化的 CUDA event 中位数分别为 396.6、19.0、13.2 毫秒，主机精确求逆为 5.943 秒。异卡后台试验曾与这组运行重叠，共用 CPU。宽位 worker 快照 SHA-256 前缀 `a81101328181b7c2`，两组 GWNUM 插件前缀均为 `23a220a8bd87b5d2`。各路径均比较了所覆盖输入的 sigma、状态、目标模数、保存点与校验和，配对结果一致。 [FFT3161 原始数据](../../data/experiments/stage1_init_gpu_0797/wide-gpu1/)

RTX 4060 Laptop 的整数 divsteps 原型使用每次 30 步的变换矩阵和 Graph64，直接跟踪模目标数的 Bézout 系数。GPU 计时为 CUDA event，仅含设备循环，GMP 计时为 `mpz_invert` 的主机墙钟。随机根用固定种子生成。指数 524288 时对 `M524288/3` 求逆，三个进程的中位数分别为 GPU 235.4 ms、GMP 36.1 ms。M5000011 单样本分别为 10.93 秒和 0.738 秒。逆元对拍一致，宽位初始化继续用 GMP 求逆。探针 SHA-256 前缀 `84e232aad500a189`，未采集连续功耗。[原始日志](../../data/experiments/stage1_inverse_0798/divsteps-4060.log)

## 20M 位 PRPLL 长任务稳态吞吐

RTX 4070 Ti，驱动 610.88，PRPLL `7b41a4f`（SHA-256 前缀 `9b54e8e9e877`）。两轮独立单 worker 从头运行 M20000003、B1=3,000,000，安全停在约 900,240 个已验证指数位。两轮实际选用 `4:256:3:256:202`，应用 `NTT_WEIGHT_TABLE=3,L2PERSIST=1,REGCF323161=8,REGTS31=72`。Gerbicz 的完整块为 216,225 位。NVML 每 500 ms 采样，筛选利用率至少 80% 的样本，每轮 116 点。活跃功耗中位数为 180.4 与 178.6 W，SM 时钟中位数均为 2610 MHz。

- **计算段约 15,319 iter/s。** 截取 280,000–850,000 位范围内的完整日志间隔，以各段的指数位数加权。PRPLL 在块末最终校验、余数回读和存盘前采样计时器，完成这些工作后重置计时器。两轮分别为 15,322 和 15,316 iter/s。
- **已校验稳态墙钟约 14,996 iter/s。** 两轮都用 432,450→864,900 位的原生检查点 elapsed 差作分母。此区间包含两次完整 Gerbicz 块的计算与途中存盘成本。实时轮询已经写出的日志另得 15,253 和 15,055 iter/s。两轮分别观察 700,000→850,000 和 300,000→850,000 位，排除启动和停止段。原生进程标准流有集中刷新行为，采样以已经写出的日志文件为准。

B1=8192 的端到端验证每 576 位检查并写一份约 2.5 MB 的存档，其墙钟吞吐适合衡量该短任务的交接流程。长任务的稳态基准使用本节数据。[第 1 轮](../../data/experiments/pm1_crt_followup/prpll-4070ti-long-r1/measure.json) · [第 2 轮](../../data/experiments/pm1_crt_followup/prpll-4070ti-long-r2/measure.json)

### 纯整数与混合路线对照

同一 RTX 4070 Ti、M20000003、B1=3,000,000 和单 worker，按稳态脚本检查后安全停止。0.78.1 的 Goldilocks 与类型 12 分别为 5,320 和 4,483 iter/s，两者在 k=262145 的断点余数相同。PRPLL `7b41a4f` 的纯整数 `1:256:4:256:202`（512K）为 14,535 iter/s，混合 `4:256:3:256:202`（384K）为 15,112 iter/s。两条 PRPLL 路线在 k=216226 和 k=432451 的断点余数均逐字节一致。0.78.1 二进制 SHA-256 前缀 `96349589dcf1`。四个进程的活跃功耗分别约为 168.8、155.9、197.6 和 178.5 W，以 500 ms 采样并筛选利用率至少 80% 的数据。[计划、样本与断点](../../data/experiments/pm1_paths_0781/comparison.json)

393,216 点类型 12 的独立 Graph4 探针以同一个二进制交替测量五轮。对 Goldilocks 频谱、M61 输入、M61 输出和 digit 表分别设置持久 L2 窗口，各组中位数为 220.6–221.1 µs/iter。关闭窗口为 220.6 µs/iter，余数均相同。PRPLL `3161` 的长进位仅作诊断，两个检查点间约 3,138 iter/s，达到设定时限后安全停止。该开关改变部分变换状态与 Graph 路径。[L2 对照](../../data/experiments/pm1_paths_0781/l2/measure/measure.json) · [长进位诊断](../../data/experiments/pm1_paths_0781/pure-3161-long-carry/prpll-gpu0-zbd9g87o/diagnostic.json)

### 稳态测试入口

`tools/bench/bench_pm1_steady.py` 默认从头运行 M20000003、B1=3,000,000 的单 worker。它按进度日志到达的单调时钟计算各区间吞吐。默认等待首个非零进度后 10 秒，取至少三个连续区间，按需增加区间数，直到总时长达到 15 秒，区间吞吐极差不超过中位数的 8%。稳定后，ECM 使用 worker 停止句柄，PRPLL 使用其原生 `stop` 文件。脚本等待正常保存，核对停止点位于采样窗口之后并通过保存点 CRC，输出 `measure.json`、日志及 GPU 遥测。该口径计入采样期间正常发生的校验和保存，采样窗口在停机请求前结束。

```powershell
python tools/bench/bench_pm1_steady.py --exe build_stage1_local/ecm_cuda.exe --device 0 --output data/experiments/pm1_steady
python tools/bench/bench_pm1_steady.py --engine prpll --exe D:/code/GIMPS/PRPLL/cuda_4070ti/prpll.exe --tune D:/code/GIMPS/PRPLL/cuda_4070ti/tune.txt --fft 4:256:3:256:202 --uses INPLACE=1,LOADS=34003,STORES=2,TAIL_TRIGS32=2,TABMUL_CHAIN32=1,CMUL61WHERE=110,256RADIX8_W=0,L1CUDA=0 --device 0 --output data/experiments/pm1_steady
```

## 20M 位 P−1 类型 12 端到端对照

在 RTX 4070 Ti 和 RTX 4060 Laptop 上，各以三个独立单 worker 进程跑完 M20000003 的 B1=8192、B2=16384。两种整数后端使用 0.78.0（SHA-256 前缀 `6bff1bc594ca`）和 CUDA 13.3.73、sm89、驱动 610.88。类型 1 用 1,048,576 点，类型 12 用 393,216 点，两者均用四位 Graph。PRPLL 用 `7b41a4f`（`9b54e8e9e877`）与 `4:256:3:256:202`，启用 `NTT_WEIGHT_TABLE=3,L2PERSIST=1,REGCF323161=8,REGTS31=72`。

这里的存盘墙钟吞吐以活跃中段的已校验指数位计数，从第一个到最后一个落在 1800–9600 位内的检查点，取每种设备和后端的三轮中位数。ECM 每个 Gerbicz 检查点写档，以日志到达的高精度主机时钟计时。PRPLL 用等价检查点的档头 elapsed。该区间含 Gerbicz 和途中存盘，排除启动、最终 GCD 和交接。NVML 每 200 ms 采样，功耗按 GPU 利用率至少 25% 的样本统计，各轮活跃功耗取中位数，再取三轮中位数。

- RTX 4070 Ti 的存盘墙钟吞吐为类型 1 **2,871**、类型 12 **2,346**、PRPLL **3,189 iter/s**。活跃功耗中位数依次为 108.6、109.6、48.5 W，样本数为 55、61、32。
- RTX 4060 Laptop 的存盘墙钟吞吐为类型 1 **1,142**、类型 12 **1,044**、PRPLL **2,352 iter/s**。活跃功耗中位数依次为 30.3、28.7、18.7 W，样本数为 119、151、46。

独立查看程序的计算进度，ECM 在 4070 Ti 上报告类型 1 约 **4,615**、类型 12 约 **3,456 iter/s**，在 4060 Laptop 上分别约 **1,406** 和 **1,259 iter/s**。ECM 进度计入 Gerbicz，计时排除存盘。PRPLL 在块末最终校验和存盘前采样，4070 Ti 三轮为 51.1、60.9、60.6 µs/iter，其中首轮接近调优表的 53.4 µs/iter。4060 Laptop 三轮中位数为 114.9 µs/iter。两种程序的计算进度边界各自沿用其实现。频繁检查点的墙钟数据应按本段给定 B1 解读。

18 轮均输出相同的 Prime95 v8 完成档 `mK000003`（SHA-256 前缀 `13fc761e23a1`）。两卡均从自身和 PRPLL 检查点恢复到同一结果。B1=7→9 的三平面及二次幂通用模乘均通过独立整数对拍。Prime95 31.6 build 1 从生成的端点进入 Stage 2，报告实际覆盖至 B2=17910。[数据和计时边界](../../data/experiments/pm1_crt_0780/summary.json) · [Prime95 结果](../../data/experiments/pm1_crt_0780/prime95-accept-final/results.json.txt) · [验证脚本](../../tools/test/test_pm1_stage1_crt.py)

## M61 频域配对与宽位 tile

类型 12 以同一线程处理共轭频点，将 M61 模加简化为至多一次条件减法。半长变换达到 65,536 点后使用 8 层共享内存 tile。两卡都用 M20000003、393,216 点和 Graph4 对比 8–11 层，8 层的平方耗时最低。CUDA event 平方探针执行同一稠密余数的连续平方乘 3，每种形状和参数交替运行四轮。

生产 A/B 使用 M20000003、B1=8192 和 393,216 点单路 Graph4，0.78.0 二进制的 SHA-256 前缀为 `6bff1bc594ca` 与 `b960f0dc2444`。每卡每个二进制三轮，交替运行顺序。生产计算速度取 1800–9600 位范围内的已校验进度中位数，包含 Gerbicz，排除存盘、建图、GCD 与交接。两卡各六轮的完整 Prime95 存档相同。功耗遥测每 200 ms 采样，以利用率至少 25% 筛选两个二进制的活跃样本。

- RTX 4070 Ti 的生产计算从 **3,465** 提升到 **3,724 iter/s**（+7.5%）。平方 Graph4 从 244.7 降至 226.2 µs/iter。合并采样的活跃功耗中位数为 145.0 W（101 点），SM 时钟中位数为 2610 MHz。
- RTX 4060 Laptop 的生产计算从 **1,260** 提升到 **1,329 iter/s**（+5.5%）。平方 Graph4 从 705.4 降至 669.5 µs/iter。合并采样的活跃功耗中位数为 32.2 W（268 点），SM 时钟中位数为 1500 MHz。

带事件 Graph 的分段诊断中，M61 前后向和频域乘法合计占约 42–43%，CRT 与进位占约 16–22%。分段探针的事件节点改变了执行时间，阶段占比用于定位开销，总吞吐采用独立的 Graph4 和生产 A/B 测量。后续融合实验优先核对 M61 逆变换末趟、去权和 CRT 之间的全量中间写回。[双卡汇总](../../data/experiments/pm1_crt_followup/optimization-summary.json) · [4070 Ti 分段诊断](../../data/experiments/pm1_crt_followup/section-graph-0.log) · [4060 Laptop 分段诊断](../../data/experiments/pm1_crt_followup/section-graph-1.log)

## M61 打包权值压缩

M61 打包以 61 位循环移位代替乘二次幂的通用模乘，digit 表项由 24 字节降至 16 字节。单路 Graph4 的 393,216 点模平方与乘 3，以同一稠密余数交替测量六轮。RTX 4070 Ti 从 226.2 降至 219.8 µs/iter，RTX 4060 Laptop 从 669.6 降至 648.3 µs/iter。二次幂及三平面的余数均一致。

使用稳态脚本在 RTX 4070 Ti 上各运行一次 M20000003、B1=3,000,000、393,216 点单 worker。0.78.0（`b960f0dc2444`）与 0.78.1（`96349589dcf1`）均采两个完整进度区间，取样结束后安全停于 k=262,145，保存的校验余数逐字节相同。采样窗口的墙钟吞吐由 **4,361** 提升至 **4,483 iter/s**（+2.8%）。NVML 每 500 ms 采样，利用率至少 80% 的活跃功耗中位数分别为 157.1 和 155.9 W（117 和 115 点），SM 时钟中位数均为 2610 MHz。

相同的稳态脚本和输入用于 PRPLL `4:256:3:256:202`，采用默认的至少三个、至少 15 秒的稳态窗口。录得 **15,112 iter/s**，自动停于 k=700,756。活跃功耗中位数 178.5 W（89 点），SM 时钟中位数 2610 MHz。[基线](../../data/experiments/pm1_steady_0780/ecm-12-gpu0-skx41jp6/measure.json) · [优化版](../../data/experiments/pm1_steady_0780/ecm-12-gpu0-880t_4e1/measure.json) · [PRPLL](../../data/experiments/pm1_steady_0780/prpll-gpu0-501xuda6/measure.json) · [双卡探针及汇总](../../data/experiments/pm1_steady_0780/packing-summary.json)

## RTX 4070 Ti 四路 P−1 Stage1

P−1 可在一次 CUDA Graph 提交中推进最多四个指数位。设四位对应整数为 `q`，底数为 3 时，这组迭代的结果是 `x^16·3^q`。对满足系数位宽界且使用分段加权进位的 NTT，将乘 `3^q` 并入最后一次平方的进位归约。B1 扩展使用旧存档余数 `b` 作底数，以 `x^16·b^q` 推进四位。显存足够时，每个 CUDA stream 预计算 `b^1` 至 `b^15` 的 NTT 频谱，非零窗口只需一次模乘，且只需对当前余数做正变换。预算不足时可只缓存原底数的频谱，或使用通用模乘。Gerbicz 校验在原有分块边界进行。[Graph 与进位实现](../../src/cuda/stage1/ntt/ladder.cu) · [调优](../usage/TUNE.md#pm1-stage1-tune)

四路基准使用 `p=1242107,1242167,1242191,1242221`，`B1=50000`，加权长度 65536 点，`bpw=19`，NTT 形状 `1:12:4+12:12+4:0`。设备为 RTX 4070 Ti，驱动 610.88，CUDA 13.3，功耗上限 285 W，SM 时钟中位数 2610 MHz。0.76.4 和 0.76.5 的二进制 SHA-256 前缀分别为 `32811089a9d1` 和 `b44fff8a9dfc`。每个版本各运行三个独立进程。每轮推进共 288,540 个已校验指数位，时间从首任务就绪到末任务完成校验，包含 Gerbicz 开销，排除启动前段和交接。吞吐中位数从 41,817 提升至 47,302 iter/s（+13.1%）。以 150 ms 周期采样整卡遥测，并筛选利用率大于 45% 的活跃样本，两版分别保留 135 和 116 个样本。各轮功耗中位数的中位值从 106.57 W 升至 114.96 W。四个任务的 Prime95 完成档在六轮中逐字节一致。[基准结果](../../data/experiments/pm1_graph_0765/summary.json)

Nsight Systems 2026.1.3 使用相同四路输入和 `B1=4096`，每版采一条 CUDA 节点轨迹。CUDA Graph 启动从 25,476 次降至 7,644 次，内核从 319,752 次降至 243,456 次。GPU0 首末内核间隔从 790.6 ms 缩短至 708.8 ms，其间没有 CUDA 内核执行的时间占比从 7.58% 降至 6.75%。[基线轨迹](../../data/experiments/pm1_graph_0765/base_nsys_1) · [优化后轨迹](../../data/experiments/pm1_graph_0765/candidate_nsys_1)

### P−1 B1 扩展四路复测

从生产的 M1242271、M1242317、M1242359、M1242379 的 `B1=10000000` 完成端点复制底数，在隔离目录扩至 `B1=10100000`。两版共用 65536 点加权 NTT、`bpw=19`、形状 `1:12:2+2+12:12+2+2:0` 和 Graph4。设备为 RTX 4070 Ti，驱动 610.88，CUDA 13.3，功耗上限 285 W，SM 时钟中位数 2610 MHz。0.76.5 和 0.76.6 的二进制 SHA-256 前缀为 `b44fff8a9dfc` 和 `e734b34ba6b5`。三对独立进程交替运行顺序，每轮共推进 580,816 个已验证指数位。计时从首路登记进度到最后一路完成校验，包含建表、建图和 Gerbicz 校验。吞吐中位数从 31,227 提升至 35,201 iter/s（+12.7%）。以 150 ms 周期采样并筛选利用率大于 45% 的样本，分别保留 355 和 312 点。各轮功耗中位数的中位值从 124.75 W 降至 106.84 W。四份 Prime95 完成档在六轮中逐字节一致。[基准结果](../../data/experiments/pm1_extend_0766/summary.json)

### P−1 宽 radix-3 单路对照

在 RTX 4070 Ti、驱动 610.88、CUDA 13.3 上，用 0.76.8（SHA-256 前缀 `d61ac3ab1e7d`）固定加权 NTT 长度与 Graph4。每个输入、每种长度各测三个独立进程，轮换运行顺序，另一张 GPU 同期执行独立回归。吞吐按已验证指数位计数，时间从任务登记进度到最后一个 Gerbicz 块通过。各输入在两种长度下的 Prime95 完成档逐字节一致。活跃功耗以 150 ms 周期遥测并筛选利用率大于 45% 的样本，共 168 点，SM 时钟中位数为 2610 MHz。下列吞吐与功耗均取各轮中位值。[原始样本](../../data/experiments/radix3_wide_0768/bench_samples.json)

- M148021，B1=32768。由 8192 点到 6144 点，吞吐为 28,844 → 38,759 iter/s（+34.4%），功耗为 41.67 → 41.92 W。
- M2100011，B1=8192。由 131072 点到 98304 点，吞吐为 11,586 → 14,153 iter/s（+22.2%），功耗为 51.57 → 61.65 W。
- M4456433，B1=8192。由 262144 点到 196608 点，吞吐为 9,263 → 10,215 iter/s（+10.3%），功耗为 73.50 → 73.34 W。
- M5242877，B1=8192。由 262144 点到 393216 点，吞吐为 9,134 → 6,747 iter/s（−26.1%），功耗为 82.77 → 109.78 W。

### P−1 20M 位与 GpuOwl 单路对照

此前的对照使用未调优的 PRPLL OpenCL 构建。4070 Ti 的生产版本是 CUDA 构建 `7b41a4f`，19.57M 位选择 `4:256:3:256:202`，工作配置包括 `INPLACE=1`，并从本机 `tune.txt` 加载 `NTT_WEIGHT_TABLE=3`、`L2PERSIST=1`、`REGCF323161=8` 和 `REGTS31=72`。生产双 worker 日志各约 95–97 µs/iter，合计约 20.6–21.1k iter/s。生产日志中另有约 60–65 µs/iter 的单路活跃区间，约 15.4–16.7k iter/s。以下未调优数据仅记录该历史环境中的行为，生产交叉位宽以调优后复测为准。[生产参数和隔离复测](../../data/experiments/pm1_ntt_5m_20m/)

#### 生产 CUDA 调优配置复测

从桌面 `_pm1.bat` 快捷方式定位生产目录，使用原二进制、`tune.txt` 和 `-use` 参数，在独立目录运行。生产二进制 SHA-256 前缀为 `9b54e8e9e877`，调优文件为 `55eddba2bfd5`。二进制依赖 `nvrtc64_130_0.dll`，历史对照构建依赖 `OpenCL.dll`。设备仍为 RTX 4070 Ti、驱动 610.88，SM 时钟中位数为 2610 MHz，功率上限 285 W。PRPLL 使用 `B1=262144`，ECM-ELF 使用 `B1=8192`。表中 PRPLL 每档运行一次，计时从第 37,538 至 75,076 个已校验指数位，包含短任务的 Gerbicz 与周期写盘，排除首次编译和末尾交接。日志列换算自相同区间的迭代微秒数。ECM-ELF 使用下节的默认存档频率测量。[基线复测记录](../../data/experiments/pm1_ntt_5m_20m/)

| p | PRPLL 调优配置 | PRPLL 已验证 / 日志 iter/s | ECM-ELF 已验证 iter/s |
| ---: | --- | ---: | ---: |
| 5,200,007 | `1:256:2:256:202` | 18,854 / 20,877 | 10,644 |
| 8,388,617 | `1:256:2:256:202` | 19,247 / 21,575 | 7,882–8,001 |
| 11,534,351 | `2:256:3:256:202` | 16,719 / 19,194 | 4,648–4,650 |
| 15,000,017 | `2:256:4:256:202` | 14,410 / 16,570 | 4,908 |
| 20,000,003 | `4:256:3:256:202` | 12,587 / 14,306 | 3,991 |

调优 CUDA 版在这五个样本中均领先，未观察到生产交叉位宽。靠近生产输入的 M19574987 单路短任务测得约 12,810 已验证 iter/s，日志口径约 14,900 iter/s。并行运行 M19574987 和 M19574881 时，已验证吞吐合计约 18,684 iter/s，稳态日志约 21,109 iter/s。隔离短任务的整卡活跃功耗中位数约为单路 154 W、双路 202 W。记录按 GPU 利用率至少 40% 筛选，两个样本分别保留 23、43 点。[生产日志摘录](../../data/experiments/pm1_ntt_5m_20m/production-195-log-samples.json) · [隔离计时复核](../../data/experiments/pm1_ntt_5m_20m/prpll-195-timing-audit.json)

#### 未调优 OpenCL 对照

两者在同一张 RTX 4070 Ti 上串行运行单任务，驱动 610.88，GPU 功率上限 285 W，活跃 SM 时钟 2610 MHz。输入为 `B1=8192, B2=0` 的相同 `Pminus1` 任务。ECM-ELF 使用 0.76.15 开发构建、CUDA 13.3、Graph4。固定长度与最终默认选长使用相同内核，两个构建的 SHA-256 前缀分别为 `033f88e3fb3f` 和 `d69c41957c41`。GpuOwl 使用参考源码中的 PRPLL `6dd6dd5`、NVIDIA OpenCL、默认变换选择，二进制 SHA-256 前缀为 `eed2cdac4d69`。一个 iter 对应一次模平方，当前指数位为 1 时再乘 3。两边都执行 Gerbicz 校验。[PRPLL 的 P−1 实现](https://github.com/preda/gpuowl/blob/6dd6dd5/docs/pm1.md#stage-1) · [原始日志、测量和构建记录](../../data/experiments/pm1_wide_20m/)

等频存档实验在两边的第 2,304 至 7,488 个已验证指数位之间计时，共九个 576 位区间。两边均每次校验后写存档，计时含校验和存档，排除初始化及末尾 GCD。0.4M、1M、2M、3.5M 四个样本约为 16,969／5,056、11,013／5,378、8,838／8,376、10,145／6,965 iter/s（ECM-ELF／GpuOwl，每个样本一轮）。5.2M 的两轮复测仍是 ECM-ELF 较快。固定 393,216 点时，M8388617 约 5,315 iter/s，落在 GpuOwl 两轮的 5,084–6,303 iter/s 内。M20000003 的首轮结果为 2,635／4,315 iter/s。[等频存档样本](../../data/experiments/pm1_wide_20m/runs/)

保留两边各自的默认存档频率后，ECM-ELF 的稳态区间包含校验，600 秒周期存档未落入区间。短样本按实测进度点取中段，排除启动、末尾 GCD 和交接。GpuOwl 继续每次校验后存档。下表每档取一至两轮，区间列出了同档复测的最低和最高吞吐。活跃功耗是 NVML 读数在 GPU 利用率至少 25% 的采样中取平均，采样间隔约 300 ms。[汇总 CSV](../../data/experiments/pm1_wide_20m/comparison.csv)

| p | ECM-ELF 加权长度 | ECM-ELF iter/s | GpuOwl iter/s |
| ---: | ---: | ---: | ---: |
| 5,200,007 | 262,144 | 10,644 | 6,188–6,442 |
| 5,767,169 | 393,216 | 7,577–7,594 | 3,714–5,191 |
| 8,388,617 | 393,216 | 7,882–8,001 | 5,084–6,303 |
| 9,999,991 | 524,288 | 7,115 | 5,229 |
| 11,534,329 | 524,288 | 7,065 | 2,665 |
| 11,534,351 | 786,432 | 4,648–4,650 | 4,120–4,588 |
| 15,000,017 | 786,432 | 4,908 | 5,430–5,649 |
| 20,000,003 | 1,048,576 | 3,991 | 3,691–4,315 |

在这个未调优 OpenCL 配置中，使用各自默认存档频率的样本在约 11.53M 位接近，等频存档的样本在约 8.4M 位出现重叠。到 M20000003，使用默认存档频率的实测范围重叠，ECM-ELF 和未调优 OpenCL 构建的活跃功耗分别约为 139–146 W 和 51–52 W。

默认选长的两个宽位台阶纳入 radix-3。M5767169 用 393,216 点比 524,288 点快约 11%，M15000017 用 786,432 点比 1,048,576 点快约 29%，以上对照均使用默认存档频率。超过 11,534,336 位时，ECM-ELF 从 524,288 点换到 786,432 点，相邻两个素数样本的最短 digit 从 21 位降至 14 位，暂时低于四位窗口中融合乘 `3^q` 的 16 位门槛。M20000003 的 digit 平均宽度为 19.07 位，GpuOwl 此例使用 FP32、M31 和 M61 混合的 393,216 点变换，报告 50.86 bits/word。两种实现的变换点数差约 2.67 倍，每点的运算和访存成本各自取决于所用算术。[选长与归约实现](../../src/cuda/stage1/ntt/ladder.cu) · [PRPLL 变换类型](https://github.com/preda/gpuowl/blob/6dd6dd5/src/FFTConfig.h)

### 5–20M 位 NTT 内核与乘 3 融合

RTX 4070 Ti、驱动 610.88、CUDA 13.3、功率上限 285 W。ECM-ELF 0.77.1 使用单 worker、tile12、outer radix 上限 4 和 Graph4。Nsight Systems 2026.1.3 对每档 `B1=2048` 采一条 CUDA 节点轨迹。时间占比按中间 80% 的 kernel 记录计算，设备空档用同区间墙钟计算。M20000003 的正逆变换占内核时间 70.6%，其中四个 outer pass 合计 39.3%。去权和进位占 23.9%，pack 占 5.5%，设备空档约 12.1%。M11534351 的 786,432 点路径中，三平面点乘单独占 11.7%，pack 占 9.9%。独立模加约占 3.1%，还会增加进位收尾和 Graph 内核节点。[CUDA 节点轨迹及汇总](../../data/experiments/pm1_ntt_5m_20m/)

对宽位余数，间距至少 11 位的 digit 在任何 32 位 limb 中至多贡献 9 个片段。64 位系数的起始位可落在宽 95 位的窗口，跨越模数末端时仍按循环间距计数。进位前把 limb 和乘以 `3^15` 后，上界小于 `129,140,163 × 2^32`。低 limb 从尾 limb 接收的多位进位以及补偿项之和小于 `1.5 × 129,140,163 + 1`，仍可由现有一位进位扫描完成。这个界允许在宽位实验中把融合乘 3 的最小间距从 16 降至 11，例如 786,432 点在 11.53M 位处的最短 digit 为 14 位。[宽位 limb 归约](../../src/cuda/stage1/ntt/weighted.cuh) · [当前融合条件](../../src/cuda/stage1/ntt/ladder.cu)

以下比较使用 `B1=8192`，每个生产进程取已通过 Gerbicz 的中段吞吐，排除初始化、末尾 GCD 和交接。基线和隔离原型二进制的 SHA-256 前缀分别为 `d0a1f2199ae7` 和 `4e2a73326218`。每个比较交替运行，每档取 1–3 轮的中位数。同一 p 的 Prime95 完成档逐字节相同。遥测按 GPU 利用率至少 25% 筛选，约每 300 ms 采一读数。M11534351 的单独门槛实验与组合实验功耗分别约 150 W 和 126 W，统计为各轮活跃均值的中位数。[乘 3 融合实验](../../data/experiments/pm1_ntt_5m_20m/scale-summary.json) · [形状扫描](../../data/experiments/pm1_ntt_5m_20m/shape-summary.json) · [组合实验](../../data/experiments/pm1_ntt_5m_20m/combined-summary.json)

| p | 加权长度 | 基线 iter/s | 门槛降至 11 位 iter/s | 门槛降至 11 位并使用 tile10 iter/s |
| ---: | ---: | ---: | ---: | ---: |
| 5,767,169 | 393,216 | 7,590 | 8,287 | 8,784 |
| 11,534,351 | 786,432 | 4,661 | 5,049 | 5,625 |
| 16,515,073 | 1,048,576 | 3,741 | 4,086 | — |
| 20,000,003 | 1,048,576 | 3,976 | 3,984 | — |

radix-3 使用 tile10 时，点乘与逆向 tile 直接融合，省去一轮三平面频谱写入和读回。单独调 tile 时，M11534351 和 M15000017 分别提高约 10% 和 11%。M11534351 的组合原型轨迹显示，独立的三平面点乘与逆向 tile 合并成一个内核，独立模加节点消失。在 M20000003 的 1,048,576 点二次幂路径，tile10、tile11 和 outer radix 上限 3 均低于原默认配置，且基线已使用乘 3 融合。这个宽度的后续优化可集中在减少 outer pass 的全局读写、将 pack 与前向首趟合并，以及让逆向去权与进位共享同一块数据。[组合原型轨迹摘要](../../data/experiments/pm1_ntt_5m_20m/profile-combined-11534351-786432/profile.json) · [三平面乘积与 inverse tile 调度](../../src/cuda/stage1/ntt/ladder.cu)

### 宽位 P−1 局部 NTT 融合

0.77.2 的 P−1 二次幂路径把 pack 与首趟 DIF outer 合并。使用 4096 点 tile 和 warp 尾层时，还把末段 DIF、频域平方、首段 DIT 合并在一个 CTA 内。每处融合省去一次中间频谱写出及读回，两个融合在 1,048,576 点每次生产平方合计省去 32 MiB 的逻辑访问。此数按中间数组大小计算，Nsight Systems 记录 kernel 和时间边界，实际 DRAM 字节数尚未测量。

同一实验二进制用独立开关交替运行各方案，SHA-256 前缀为 `528990cc0679`，正式本机构建为 `8970491016d3`。每格两轮，`B1=8192`、单 worker、Graph4、tile12、outer 上限 4。取活跃中段的已验证 iter/s 中位数，包含 Gerbicz 校验，排除初始化、末尾 GCD 和交接。每组 Prime95 完成档逐字节相同。设备为 RTX 4070 Ti 与 RTX 4060 Laptop，驱动 610.88、CUDA 13.3。M20000003 两处融合均开启时，两卡活跃功耗约 138 W 和 36 W，GPU 利用率至少 25% 的遥测参与计算，采样间隔约 300 ms。[4070 Ti A/B](../../data/experiments/pm1_ntt_fusion_0772/comparison.json) · [4060 Laptop A/B](../../data/experiments/pm1_ntt_fusion_0772/comparison-device-1.json)

| GPU | p | 原路径 iter/s | 仅 pack 融合 | 仅平方 tile 融合 | 两处融合 iter/s | 提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti | 9,999,991 | 7,151 | 7,582 | 7,302 | 7,742 | 8.3% |
| RTX 4070 Ti | 20,000,003 | 3,988 | 4,166 | 4,042 | 4,212 | 5.6% |
| RTX 4060 Laptop | 9,999,991 | 2,650 | — | — | 2,783 | 5.0% |
| RTX 4060 Laptop | 20,000,003 | 1,186 | — | — | 1,264 | 6.6% |

M20000003、`B1=2048` 的 Nsight Systems 2026.1.3 各采一条节点轨迹。用相同的中段记录，kernel 累计时间从 636.4 ms 降至 597.3 ms，kernel 记录从 31,319 减到 25,858。融合后独立正向 tile 和逆向乘积 tile 仍处理通用乘法，生产平方走合并内核。[原路径轨迹](../../data/experiments/pm1_ntt_fusion_0772/profile-separate-20000003-1048576/profile.json) · [融合轨迹](../../data/experiments/pm1_ntt_fusion_0772/profile-fused-20000003-1048576/profile.json)

当前实现复用已有的 tile、根表和加权归约，局部融合有稳定收益。1,048,576 点变换的一份 64 位频谱占 8 MiB，远大于 4,096 点 tile 的 32 KiB。跨 tile 的蝶形及模数回卷仍需交换数据。完整平方合进一个 kernel 会引入跨块同步和全局缓冲布局约束，这轮数据支持优先做相邻阶段融合。可继续测最后一趟逆向 outer 与去权、limb 汇集是否能合并。若目标是追近 20M 位调优 PRPLL，仍需降低变换点数或每点的算术成本，生产 PRPLL 对照为约 12.6k 已验证 iter/s。[调优 PRPLL 对照](#生产-cuda-调优配置复测)

### RTX 4060 Laptop 的 5–20M 位单路对照

GPU1 RTX 4060 Laptop 8 GiB，驱动 610.88，CUDA 13.3、sm89。ECM-ELF 0.77.5 和 0.77.6 的本地构建分别为 `5ae1abb11b83` 和 `2d7a4629b615`（SHA-256 前缀），每档各启动三个单任务进程，交替先后顺序。两版使用相同的 `B1=8192` 与自动选长。吞吐按已验证指数位的中段墙钟计算，包含 Gerbicz 校验，排除初始化、末尾 GCD 和交接。ECM-ELF 的周期存档未落入采样区间，各对的 Prime95 完成档逐字节一致。

同卡 PRPLL `7b41a4f`（`9b54e8e9e877`）从生产目录复制 `tune.txt` 和 `-use` 参数，保留原配置的变换和内核设置。这些设置的来源是 RTX 4070 Ti。每个指数单路运行两次，使用相同 B1，并从第 2,304 至 8,640 个已验证指数位的存档时间差计算吞吐，包含周期存档。NVML 以约 200 ms 间隔采样，活跃样本使用至少 25% 的 GPU 利用率。20M 位档的各次活跃功耗中位数再取中位数，ECM-ELF 为 36.9 → 35.3 W，PRPLL 为 21.1 W。[逐次日志、遥测、存档和汇总](../../data/experiments/pm1_4060_0776/summary.json)

| p | ECM-ELF 点数 | 0.77.5 → 0.77.6，iter/s | 增幅 | PRPLL，iter/s |
| ---: | ---: | ---: | ---: | ---: |
| 5,200,007 | 262,144 | 5,094 → 5,231 | +2.7% | 4,241 |
| 6,000,011 | 393,216 → 327,680 | 3,564 → 4,201 | +17.9% | — |
| 8,388,617 | 393,216 | 3,433 → 3,551 | +3.4% | 3,976 |
| 11,534,351 | 786,432 → 655,360 | 1,848 → 2,286 | +23.7% | 3,162 |
| 15,000,017 | 786,432 | 1,776 → 1,844 | +3.9% | 2,454 |
| 20,000,003 | 1,048,576 | 1,263 → 1,406 | +11.3% | 2,321 |

M20000003、B1=2048 的 Nsight Systems 2026.1.3 各取一条生产轨迹。中间 80% 的内核记录中，独立进位收尾从 2,848 次减至 910 次。去权与段内进位由两类内核合为一类。优化版在所选区间的内核执行时间覆盖率为 96.8%。融合平方 tile、逆向 outer 和正向 outer 分别占内核累计时间的 32.4%、16.7% 和 8.8%。PRPLL 对这个指数使用 393,216 点混合算术变换。现有局部融合把单路吞吐推进至对照的 60.6%，最大差距仍出现在 20M 位档。[基线时间线](../../data/experiments/pm1_4060_0776/profile-baseline4060-20000003-1048576/profile.json) · [优化时间线](../../data/experiments/pm1_4060_0776/profile-candidate4060-20000003-1048576/profile.json)

同卡用 B1=8192 交替测量逆向 outer 分解，各两轮。M20000003 从 `12+4+4` 改为协作式 `12+8` 后为 1,405 → 1,402 iter/s。M15000017 的三平面路径做同样的改动后为 1,846 → 1,813 iter/s。20M 位档保留原分解。[协作式逆向 outer 对照](../../data/experiments/pm1_4060_0776/inverse-coop.log)

## RTX 4060 Laptop 多曲线瓶颈与 512 点归约

RTX 4060 Laptop 8 GiB，GPU1，CUDA 13.3、sm89。固定 weighted、Edwards w6、Graph16、sigma 从 26 起，关闭周期检查点。每档批量各启动三个独立进程，交替扫描方向。吞吐取主循环 CUDA event 中位数，单位为曲线·NAF 列/s，排除曲线准备、字典和结果回读。基线二进制为 0.73.19，SHA-256 前缀 `6db3aeffb95a`。活跃样本按 GPU 利用率至少 50% 筛选，SM 时钟 1500 MHz，整卡遥测功耗 8.59–45.56 W（71 点）。

| 输入 | 加权长度 | B1 | 批量和吞吐（iter/s） |
| --- | ---: | ---: | --- |
| M9689 | 512 | 512 | 1 条 17,594 / 128 条 626,038 / 512 条 714,493 |
| M104729 | 8192 | 256 | 1 条 6,630 / 32 条 37,868 / 64 条 39,125 / 128 条 35,884 |
| M500009 | 32768 | 128 | 1 条 4,212 / 8 条 8,276 / 16 条 8,562 / 32 条 8,303 |

Nsight Systems 2026.1.3 每格采一条 CUDA 节点轨迹。分析范围从首个执行的 Graph 节点到最后一个 Graph 节点完成。下表的内核占比按累计内核时间计算，空档按该区间的墙钟时间计算。归约列包含去权、limb 汇集与进位，也包含点公式的模加减。tile 列包含 32768 点字典乘法的正逆 tile 融合。空档随 512 点批量增加而缩小，在两档较宽的多曲线配置中约为 1%。此时主循环耗时主要由变换和模算术决定。Nsight Compute 返回 `ERR_NVGPUCTRPERM`，缺少硬件计数器的 DRAM 带宽实测。

| 长度与批量 | 前向和逆向 tile | 归约与进位 | 设备空档 |
| --- | ---: | ---: | ---: |
| 512，1 条 | 57.8% | 42.2% | 35.2% |
| 512，64 条 | 64.9% | 35.1% | 16.6% |
| 8192，64 条 | 55.9% | 27.3% | 1.0% |
| 32768，16 条 | 50.2% | 27.4% | 0.9% |

0.73.22 对 512 点原生 Edwards 的多曲线批次启用 [块内融合归约](../architecture/NTT.md#原生-edwards-块内加权归约)。表中每格取三对独立进程的主循环结果，相邻两对交换基线与候选顺序。吞吐增幅是三对比值的中位数。基线与仅替换 ladder 编译单元的对照版本 SHA-256 前缀为 `6db3aeffb95a` 和 `054d8550ff84`。各对保存点逐条一致。融合内核每线程 45 个寄存器、无溢出，每块 10,272 B 共享内存。A/B 活跃遥测为 1500 MHz、8.35–26.89 W（68 点）。8192 点 64 条以及 32768 点 16 条使用原归约，配对吞吐变化为 +0.03% 和 −0.04%。

| M9689 批量 | 基线 → 融合（iter/s） | 配对增幅 | 主机 → GPU NAF 初始化 |
| ---: | ---: | ---: | ---: |
| 32 | 364,693 → 420,325 | +15.52% | 134.6 → 32.3 ms |
| 128 | 624,480 → 672,852 | +7.51% | 496.2 → 60.4 ms |
| 256 | 685,264 → 727,467 | +6.17% | 976.2 → 100.0 ms |
| 512 | 714,489 → 754,353 | +5.56% | 1937.7 → 204.6 ms |

初始化列独立使用基线二进制，强制 GMP 或 GPU 建表，每格交替测三对并逐条核对保存点。时间为 `stage1_ntt_naf_init` 墙钟中位数，包含曲线准备、字典与设备初始化。GPU 活跃样本为 1500 MHz、11.16–20.89 W（28 点）。自动建表现在对 w6 及以上、至少 4096 位且不少于 32 条的批量优先使用 GPU。显式建表门槛仍控制分派。另以基线二进制将 Graph16 换到 Graph64，各档测三对，512 点 256 条和 8192 点 64 条的配对主循环吞吐中位数变化均小于 0.1%。原始配置、计时、遥测、保存点和时间线在 `data/experiments/stage1_ntt_parallel_4060/` 的 `baseline`、`fused_ab`、`builders`、`graph_ab` 与 `profile_final`。

0.73.22 本地生产构建 `58e038732e88` 启用两项优化后，采用同一 M9689 输入、B1=512 和自动建表，各交替测三对。32 条主循环吞吐提高 16.57%，完整进程墙钟中位数由 455.1 ms 降至 342.0 ms。512 条主循环吞吐提高 5.63%，NAF 初始化中位数由 1947.5 ms 降至 178.4 ms，完整进程由 2.922 s 降至 1.129 s。完整进程从启动到退出，包含设备初始化、主循环和写盘。各对保存点一致，活跃样本为 1500 MHz、8.99–20.28 W（18 点）。日志和二进制指纹见同级 `release_ab`。

## 类型 20 的 1024 点融合逆变换

在 RTX 4060 Laptop（GPU1，CUDA 13.3，sm_89）上固定 M19937、Edwards AM、NAF w6、B1=512、Graph16，测量 Stage1 GPU 主循环的 745 个 NAF 列。最终 CUDA 对象与 0.85.6 本机基线使用同一个宿主和其余链接对象。原版及最终 CUDA DLL 的 SHA-256 前缀分别为 `23cfaaccaa9d` 和 `673cc7800b22`。每档按配对顺序交错测量 5 次，256 条中位时间由 366.077 ms 变为 347.845 ms，512 条由 713.143 ms 变为 676.123 ms，吞吐分别提高 5.24% 和 5.48%。独立三路筛选的 GPU 活跃遥测中位数约为 1500 MHz 和 17 W。 [最终计时](../../data/experiments/ada-crt20-shared-20261208/compare-final.json) · [遥测](../../data/experiments/ada-crt20-shared-20261208/telemetry.csv)

消融比较先固定各层的 radix-4 参数，再改变共享索引。512 条时，固定层且用自然顺序的对照已提高约 5% 吞吐。同样固定层数时，按蝶形基址计算重排再提高约 0.3%。倍点组合和坐标乘积两条内核都比较了相同网格下的共享内存计数和时间，核对了同一 sigma 的规范坐标。 [实现](../architecture/NTT.md#edwards-stage1-的-crt-后端) · [消融计时](../../data/experiments/ada-crt20-shared-20261208/compare-affine.json) · [Nsight 样本](../../data/experiments/ada-crt20-shared-20261208/counters.json)

## CUDA radix-4 固定层序

RTX 4060 Laptop（GPU1，CUDA 13.3、sm_89、驱动 610.88）上用 Edwards AM、B1=B2=512、NAF w6、Graph16 比较同一输入和 sigma。计时取 Stage 1 GPU 主循环中位数。基线 CUDA DLL 包含类型 20 的 1024 点共享索引重排，SHA-256 前缀为 `673cc7800b22`，最终 DLL 前缀为 `31c08456c95a`。复测每形状 3 对，上一轮回退筛选记录了 72 个 150 ms 的 GPU 活跃样本，SM 时钟和功耗中位数为 1500 MHz 和 16.61 W。 [最终配对计时](../../data/experiments/ada-ntt-radix4-fixed-20261208/accepted.json) · [遥测](../../data/experiments/ada-ntt-radix4-fixed-20261208/release-telemetry.csv)

类型 13、20、21 共测试 23 个 128 曲线形状，覆盖线性和加权、单平面和三平面、四路融合和分开归约以及奇偶重建。类型 13 的 512 点和 64 条以下使用通用路径。Goldilocks 类型 0、1 在 128 条曲线、512–2048 点的对照中吞吐提高约 3%–5%，小于 32 条继续使用通用 tile 调度。Stage 2 类型 20 乘积覆盖 768、1536、2048 点，三档叶值哈希和结果一致。 [CRT 初筛](../../data/experiments/ada-ntt-radix4-fixed-20261208/screen.json) · [Goldilocks 对照](../../data/experiments/ada-ntt-radix4-fixed-20261208/validation.json) · [Stage 2 对照](../../data/experiments/ada-ntt-radix4-fixed-20261208/stage2-limited.json)

## 12k–24k 位的 512 和 1024 点加权批量

RTX 4060 Laptop GPU1，ECM-ELF 0.73.22，二进制 SHA-256 前缀 `58e038732e88`。固定目标载体、weighted、Edwards w6、B1=512、Graph16、单 tile 和 sigma 26 起。每格三次独立进程，轮换批量扫描方向。吞吐为生产主循环的 CUDA event 计时中位数，按批内总 NAF 列数计算，排除建表和回读。GPU 利用率至少 50% 的遥测为 SM 1500 MHz、显存 7001 或 8001 MHz、6.17–37.78 W（230 点）。以下节选全部 147 批中的 128、216、300 和 512 条，单位为千 iter/s。

| 算术位宽 | NTT 长度 | 128 条 | 216 条 | 300 条 | 512 条 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12277 | 512 | 656.3 | 701.9 | 714.9 | 732.8 |
| 12277 | 1024 | 346.2 | 365.5 | 370.5 | 376.1 |
| 13781 | 512 | 578.4 | 622.5 | 634.4 | 650.8 |
| 13781 | 1024 | 356.7 | 377.2 | 382.4 | 387.9 |
| 16381 | 1024 | 356.8 | 376.5 | 381.6 | 387.6 |
| 19937 | 1024 | 351.5 | 370.7 | 375.7 | 381.2 |
| 23981 | 1024 | 340.5 | 358.6 | 363.3 | 368.2 |

这七个配置中，512 条均达到采样内峰值，216 条是达到对应峰值 95% 的最小已测批量。从 216 增到 512 条，吞吐只增 2.7%–4.6%。这个结果使用 w6。w12 在 1024 点每条曲线仅字典频谱就需 32 MiB，另需 NTT 缓冲和建表工作区，实际可行批量由预算决定。

同配置用 Nsight Systems 2026.1.3 对 300 条各取一次 Graph 节点轨迹。以下内核百分比按累计设备 kernel 时间计算，空档按首末 Graph 节点之间的墙钟计算。归约列含去权与进位，`combine` 还包括独立的模加减。

| 位宽与长度 | 前向／逆向 tile 合计 | 去权归约 | `combine` | 独立 2XY 频谱组合 | 设备空档 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12277，512 点 | 69.8% | 28.6% | 1.7% | 已融合 | 2.0% |
| 13781，512 点 | 59.9% | 29.2% | 10.8% | 走点公式的独立模加减 | 2.1% |
| 12277，1024 点 | 67.5% | 21.2% | 8.3% | 3.0% | 1.5% |
| 19937，1024 点 | 68.2% | 17.8% | 11.0% | 3.0% | 1.5% |
| 23981，1024 点 | 65.9% | 19.7% | 11.5% | 2.9% | 1.5% |

512 点当前支持的原生 Edwards 连续范围上限为 13824 位。频域倍点需要同时满足更紧的 `4U < q`，在 512 点的该区间从 13313 位起越界，因此较接近上限时恢复独立点公式。1024 点在 12k–24k 的系数范围仍满足该边界，当前把频谱组合交给独立 kernel。原始数据与配置位于 `data/experiments/stage1_ntt_512_1024_4060/` 的 `baseline` 和 `nsys`。 [加权长度表](../../include/ecm/stage1/ntt_sizes.h) · [频域倍点分派](../../src/cuda/stage1/ntt/ladder.cu)

### 1024 点优化原型对照

同一 0.73.22 基线分别与三份只重编 ladder 的原型对照。M19937 固定 1024 点、tile10、w6、B1=512 和 Graph16。每格轮换运行顺序，各测三组独立进程。下表为配对主循环吞吐变化的中位数。块内归约、2XY 并入逆变换、逆向 tile 改为 256 线程的原型 SHA-256 前缀依次为 `175487035cf2`、`9142468622e3` 和 `c8bdc6bca89c`。GPU 活跃遥测为 1500 MHz、9.80–38.33 W（111 点）。

| 曲线数 | 块内归约 | 2XY 并入逆变换 | 逆向 tile 256 线程 |
| ---: | ---: | ---: | ---: |
| 32 | +13.05% | +1.93% | +0.00% |
| 128 | +6.47% | −0.48% | +0.90% |
| 300 | +5.73% | −0.94% | +1.12% |
| 512 | +5.64% | −0.91% | +1.24% |

块内归约把 512 点已有的去权、limb 汇集和环形进位扩展到 1024 点。每路输出直接写回规范坐标，消除一组 64 位 limb 和的全局暂存以及一次 kernel 启动。每个块使用 20,512 B 共享内存，每线程 45 个寄存器，`ptxas` 报告无寄存器溢出。M19937 每条曲线每路输出有 624 个 limb，省去的逻辑中间缓冲读写合计为 9,984 B。

独立 2XY kernel 每个频点用 4 次域乘法求三路平方和一路交叉积。合入逆变换的原型按输出坐标重复求 $X^2$、$Y^2$，合计每个频点 8 次域乘法。300 条时原独立 kernel 只占约 3% 内核时间，节省一次中转的收益不足以抵消该原型增加的工作量。 [频域组合实现](../../kernels/cuda/stage1_ntt_dataflow.cuh)

同口径三对复验中，12277 位 216 条提高 10.44%，13781 位 300 条提高 4.18%，16381 位 300 条提高 7.00%，23981 位的 32、216、512 条分别提高 12.71%、7.34%、7.06%。原型比较和复验中各曲线保存点一致。复验活跃遥测为 1500 MHz、9.70–38.86 W（90 点）。原始记录在同级实验目录的 `screen` 和 `confirm`。

M19937 的 300 条 Nsight 对照各取一次轨迹。融合后总节点数由 7829 降至 6135，正逆 tile 合计耗时由 407.432 ms 变为 407.286 ms，去权归约与独立模加减合计由 172.316 ms 降至 138.869 ms。两条轨迹分别见 `nsys` 与 `nsys_carry1024`。这些时间是节点剖析结果，吞吐使用前述未插桩复测。

复用已完成去权的共享内存来缓存进位输入，使归约块的静态共享内存从 20,512 B 降至 16,416 B。在 M19937 的 128／300 条以及 23981 位的 512 条，三对主循环增幅分别为 7.47%、6.84%、7.77%。保留原共享内存布局、将块内归约与 256 线程逆向 tile 组合时，同三格分别提高 7.60%、7.01%、8.40%。两份原型 SHA-256 前缀为 `f999785769af`、`fa0d26bb7bbb`。配对保存点一致，活跃遥测为 1500 MHz、10.94–40.64 W（110 点）。原始记录见同级 `scratch`。

## RTX 4070 Ti 的 512 点批量吞吐与 GPU 利用率

使用 0.73.22 本地生产构建（SHA-256 前缀 `58e038732e88`），RTX 4070 Ti GPU0，Windows WDDM。M12277 余因子沿用生产任务的已知因子，实际目标 12226 位，算术载体 12277 位。固定 weighted 512 点、tile9、w12、B1=32768（47236 列）、Graph8、GPU 建表和 sigma 26 起。总 NTT 预算为 8000 MiB，字典预算为 7500 MB，当前容量为 325 条。队列用隔离的调优表指定每次待测批量，关闭周期检查点。每格三个独立进程，轮换次序，按主循环 CUDA event 计算批内吞吐。

直接用 NVML DLL 每约 100 ms 读取一次利用率、时钟与功耗，按 QPC 时间戳保留主循环开始 1 秒后至结束前 0.2 秒的读数。NVML GPU 利用率表示采样窗口内有 GPU kernel 运行的时间比例。SM 活跃度、warp 占用率和 DRAM 带宽是各自的硬件指标。功率上限 285 W，设备循环稳态 SM 时钟中位数 2610 MHz，显存时钟中位数 10251 MHz。[NVML 指标定义](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlUtilization__t.html)

| 曲线数 | 吞吐（iter/s） | 相对预算内实测峰值 | NVML GPU 中位数（读数范围） | 整卡功耗中位数 | NVML 读取数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 216 | 2,400,012 | 87.40% | 90%（87%–91%） | 167.8 W | 86 |
| 251 | 2,533,818 | 92.27% | 91%（90%–93%） | 174.0 W | 99 |
| 300 | 2,713,326 | 98.81% | 94%（93%–95%） | 186.0 W | 113 |
| 325 | 2,746,104 | 100.00% | 95%（93%–96%） | 187.8 W | 124 |

300 条已经越过 95% 吞吐线，增至 325 条还可提高约 1.2%。NVML 百分比的分母是时间，吞吐百分比的分母是当前 Graph 和预算下的实测峰值。实际可填补的空档用 CUDA 节点时间线检查。证据位于 `data/experiments/stage1_ntt_4070_utilization/production_replay/`。

固定 300 条后，Graph 8／16／32／64 的三次主循环中位数为 2,715,946／2,711,934／2,715,487／2,715,714 iter/s，最大相差 0.15%。四档 NVML 中位数均为 94%，稳态功耗中位数 182.7–184.5 W。每格采样 112–114 个 NVML 读数。原始记录在同级 `graphs`。

Nsight Systems 2026.1.3 另以 B1=4096 对 300 条的 Graph8／16／64 和 325 条的 Graph8 各采一条 CUDA 节点轨迹，其他参数保持一致。每格另运行两次同输入的未插桩对照。300 条 Graph8 的未插桩主循环约 656.0 ms，节点采集时为 677.9 ms，因此绝对空档百分比按插桩区间解释。

300 条 Graph8 的首末 Graph 节点之间共有 39645 个 CUDA kernel，其中 6855 个由非零 NAF 列直接启动。该轨迹内，Graph 内空档占 1.51%，相邻 Graph 的空档占 1.37%，两个直接 kernel 之间占 6.72%，Graph 与直接 kernel 的切换占 1.68%。45 个包含事件同步返回的空档合计 0.83% 区间时间，包含在前述分类中。Graph8 提交 1263 次 Graph，Graph16／64 均提交 1251 次，直接 kernel 数量相同。当前 CUDA 路径只捕获零列的连续倍点，非零列直接提交倍点和字典加点，Graph 步数只改变零列分组。硬件计数器因权限不足未采集。原始 SQLite、两次对照和空档分类见同级 `nsys`。 [Graph 调度](../../src/cuda/stage1/ntt/ladder.cu)

### 4070 Ti 按实际零段长度重放

使用同一 0.73.22 实验二进制，通过开关对比二次幂拆分与实际零段长度重放。两者都按 Graph 上限截断连续零列。精确版本在迭代前捕获本次标量所需的长度，非零列继续直接提交。条件为 RTX 4070 Ti、M12277 余因子、512 点加权、tile9、w12、300 条、GPU 建表，起始 sigma 26。原型及测量记录在 `data/experiments/stage1_exact_zero_graph/`。

CPU 使用生产的 $48\mathrm{LCM}(1,\ldots,B_1)$ 和 w12 编码器，逐列统计以下 Graph 重放数。表中为二次幂 → 实际零段。一百万以上的行是完整标量计数。

| B1 | 上限 8 | 上限 16 | 上限 32 |
| ---: | ---: | ---: | ---: |
| 8,192 | 2,530 → 1,828 | 2,500 → 924 | 2,500 → 904 |
| 32,768 | 10,032 → 7,304 | 9,900 → 3,689 | 9,900 → 3,615 |
| 131,072 | 40,361 → 29,334 | 39,939 → 14,772 | 39,939 → 14,560 |
| 1,000,000 | 307,034 → 223,543 | 303,552 → 112,639 | 303,552 → 110,901 |
| 44,000,000 | 13,518,513 → 9,842,066 | 13,364,867 → 4,959,246 | 13,364,862 → 4,882,498 |

B1 为 8192 和 32768 时每格测三对，131072 时每格测两对，交替运行顺序，共 24 对独立进程。实跑的重放次数逐项与 CPU 计数一致，每对 300 条曲线的保存点、状态和校验一致。实验二进制 SHA-256 前缀为 `f584f60e013b`，驱动 610.88。活跃遥测（GPU 利用率至少 50%）为 SM 2610 MHz、显存 10251 MHz、整卡 33.28–189.38 W（1927 点）。下表为两种调度各自的主循环 CUDA event 中位数及配对吞吐变化中位数。主循环计时含同步和提交空档，字典、建图和结果回读单独计时。

| B1 | Graph 上限 | 主循环，二次幂 → 精确（秒） | 配对吞吐变化 | 建图及上传（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 8192 | 8 | 1.313 → 1.310 | −0.04% | 0.47 → 0.93 |
| 8192 | 16 | 1.306 → 1.312 | −0.80% | 0.75 → 2.86 |
| 8192 | 32 | 1.306 → 1.316 | −1.05% | 1.93 → 5.08 |
| 32768 | 8 | 5.247 → 5.236 | +0.21% | 0.45 → 0.96 |
| 32768 | 16 | 5.222 → 5.253 | −0.61% | 0.72 → 3.39 |
| 32768 | 32 | 5.202 → 5.254 | −0.91% | 2.06 → 6.69 |
| 131072 | 8 | 20.923 → 20.993 | −0.33% | 0.44 → 1.14 |
| 131072 | 16 | 20.906 → 20.955 | −0.23% | 0.82 → 3.87 |
| 131072 | 32 | 20.875 → 21.029 | −0.73% | 2.16 → 6.25 |

B1=131072 从进程启动到退出的中位时间，上限 8／16／32 分别为 22.687 → 22.782、22.727 → 22.752、22.763 → 22.857 秒。B1=32768 时，上限 8 的三对吞吐变化有升有降。B1=131072 时，三档均无稳定吞吐收益。逐对主循环、建图及完整进程记录见 `paired`。

Nsight Systems 2026.1.3 对 B1=8192、上限 16 的两种调度各取一条轨迹。首末 Graph 节点间均有 78885 个 kernel。Graph 提交由 2500 次降到 924 次，Graph 之间的空档由 14.30 ms 降到 0.18 ms，Graph 内节点空档由 19.53 ms 增至 35.95 ms。两次采集中的 `cudaGraphLaunch` API 累计墙钟为 106.82 和 114.40 ms。API 时间含驱动等待，CPU 提交与设备执行重叠。这对轨迹描述空档分布，配对吞吐以上表的未插桩计时为准。原始轨迹和分类见 `nsys`。

### 4070 Ti 的 1024 点原型复测

同卡另以原生 Edwards w6、B1=512、Graph16、单 tile、sigma 26 起测 512 和 1024 点，固定曲线数，每格三次，轮换基线和原型的顺序。吞吐取主循环 CUDA event 中位数。活跃遥测（GPU 利用率至少 50%）为 SM 2610 MHz、32.58–65.61 W（30 点）。在 12277 位、300 条时，512 点为 2,427,923 iter/s，1024 点为 1,300,863 iter/s。1024 点复测采用块内归约与 256 线程逆向 tile 的组合原型（SHA-256 前缀 `fa0d26bb7bbb`），配对保存点逐条一致。

| 算术位宽 | 曲线数 | 基线 → 1024 点原型（iter/s） | 配对增幅 |
| ---: | ---: | ---: | ---: |
| 19937 | 32 | 421,492 → 496,553 | +17.81% |
| 19937 | 300 | 1,323,166 → 1,437,798 | +8.79% |
| 19937 | 512 | 1,429,905 → 1,546,132 | +8.14% |
| 23981 | 216 | 1,167,313 → 1,300,395 | +12.17% |
| 23981 | 512 | 1,397,324 → 1,515,389 | +8.35% |

原始记录位于同级 `cross`。

## 短档与三平面归约的稳态吞吐

以下版本对照覆盖 512 点四路共享逆向、1024 点块内归约和 3072 点共享工作区复用。实测固定同一完整梅森模数、曲线数、sigma 起点 20260922、NAF 窗口、加权长度、满 tile 和 Graph16。两卡各条件跑三个配对独立进程，交替顺序。每个增幅为配对 CUDA event 主循环吞吐比的中位数。主循环区间排除建表、初始化及读回，周期检查点关闭。两版共核对全部规范末点、存档校验及因子。当前默认分派和逐批对照见 [NTT uses](tune_NTt_uses.md#1-24-条曲线的块内归约交叉点)。

| 输入 / 加权点数 | B1 | NAF | 4070 Ti 批量 / 增幅 | 4060 Laptop 批量 / 增幅 |
| --- | ---: | ---: | ---: | ---: |
| M11213 / 512 | 16,384 | w10 | 300 / +4.00% | 216 / +3.80% |
| M19937 / 1024 | 8,192 | w8 | 300 / +10.10% | 216 / +8.26% |
| M70001 / 3072 | 8,192 | w8 | 128 / +4.31% | 64 / +3.62% |

驱动 610.88，CUDA 13.3、sm89，0.81.1 与 0.81.2 的 CUDA DLL SHA-256 前缀为 `6053111cf9ce` 和 `7b8b41c000ba`。GPU 利用率至少 50% 的 NVML 采样中，4070 Ti 为 SM 2610 MHz、35.13–224.21 W（242 点，上限 285 W），4060 Laptop 为 SM 1500 MHz、9.51–36.09 W（588 点）。样本区间为各设备第一轮主循环就绪至最后一轮设备计时输出，包含进程间准备与读回。 [最终配对数据](../../data/experiments/edwards_weighted_tuning_20261203/accept-final-summary.json) · [遥测](../../data/experiments/edwards_weighted_tuning_20261203/accept-final-telemetry.csv)

512 点共享逆向在 M12277、w8、B1=8192 的 216／300／512 条批次中，独立消融提高约 3.5%–3.8%。M9689 的 128 条实验在 4070 Ti 变化 −0.50%，在 4060 Laptop 提高 2.01%，生产准入从 216 条起。1024 点的 256 线程逆向块在 216／300 条的两组独立形状中贡献 0.83%–1.16%。 [四路逆向消融](../../data/experiments/edwards_weighted_tuning_20261203/tile-focus-tile-summary.json) · [1024 点逆向块宽消融](../../data/experiments/edwards_weighted_tuning_20261203/inverse256-inverse256-summary.json)

管理员 Nsight Compute 2026.2.1 在 4060 Laptop 的 M70001、64 条、w8、B1=2048 对两版各采一个实际的 3072 点归约调用。256 线程的 CTA 使用动态 shared 由 42,080 降至 26,720 B，shared 驻留上限从 2 增至 3 CTA/SM，实测活跃 warp 从 31.18% 增至 45.38%，每 scheduler 可发射 warp 从 0.67 增至 1.01。寄存器从 35 增至 56，两个样本的 local sectors 均为零，shared load bank conflicts 均约 18 万。内核重放时间 97.76→86.91 µs，独立于生产性能表。该对照支持把收益主要归于 shared 容量与驻留改善。 [计数器对照](../../data/experiments/edwards_weighted_tuning_20261203/ncu-final-carry3072/comparison.json) · [实现](../architecture/NTT.md#原生-edwards-块内加权归约)

Compute Sanitizer 13.3 对 512 点四路共享逆向、1024 点块归约和 3072 点共享复用各完成一次 `memcheck` 和 `synccheck`，均为零错误。另在 4060 Laptop 对 M11213、216 条、w10 的 0.81.1 生产运行发出停止请求，从第 1040／23673 列用 0.81.2 恢复，启用四路共享逆向，全部规范末点与连续运行一致。 [Sanitizer 记录](../../data/experiments/edwards_weighted_tuning_20261203/admin_sanitizer.log) · [跨版本续算记录](../../data/experiments/edwards_weighted_tuning_20261203/cross_version.log)

## RTX 4060 Laptop 的 768 点加权变换

0.74.1 的 768 点版本使用原生 Edwards w6、B1=B2=512、sigma 26 起测，固定 16 步/Graph。各长度均使用满 tile。每格以独立进程跑三次，轮换长度顺序。每条曲线执行 745 列，以 Stage1 主循环 CUDA event 的设备时间计算聚合吞吐，表中为三次中位数。测试只使用 RTX 4060 Laptop（GPU 1），活跃遥测的 SM 时钟为 1,500 MHz、功耗 12.24–37.30 W（利用率至少 50% 的 140 个样本）。测量二进制 SHA-256 前缀为 `f2ed54ceb8bdb0b0`。[计时与二进制标识](../../data/experiments/stage1_weighted_768/matrix_v2/summary.json) · [功耗采样](../../data/experiments/stage1_weighted_768/matrix_v2/power.csv)

| 算术位宽 | 曲线数 | 512 点（iter/s） | 768 点（iter/s） | 1024 点（iter/s） |
| ---: | ---: | ---: | ---: | ---: |
| 13,781 | 1 | 14,559 | 16,149 | 14,201 |
| 13,781 | 32 | 356,529 | 314,011 | 245,454 |
| 13,781 | 300 | 633,773 | 513,967 | 382,448 |
| 13,781 | 512 | 651,316 | 529,200 | 388,090 |
| 16,381 | 1 | — | 16,394 | 14,700 |
| 16,381 | 32 | — | 312,381 | 249,081 |
| 16,381 | 300 | — | 502,862 | 381,398 |
| 16,381 | 512 | — | 516,225 | 387,352 |
| 19,937 | 1 | — | 15,066 | 14,781 |
| 19,937 | 32 | — | 275,785 | 242,402 |
| 19,937 | 300 | — | 450,202 | 376,014 |
| 19,937 | 512 | — | 461,364 | 380,904 |

各长度的保存点逐条一致。13,781 位、单曲线时，768 点吞吐最高，32 条及以上的三档由 512 点领先。300 和 512 条时，768 点在 16,381 位较 1024 点快 31.8% 和 33.3%，在 19,937 位快 19.7% 和 21.1%。19,937 位的 768 点计划已经越过 $4U<q$ 的倍点频域融合界。[算术探针](../../data/experiments/stage1_weighted_768/arithmetic.log) · [三平面数据流](../architecture/NTT.md#stage1-三平面加权卷积)

## RTX 4060 Laptop 的 1536 和 3072 点加权变换

用 0.74.2 的同一测量二进制比较各长度。固定原生 Edwards w6、B1=B2=512、sigma 26 起测、16 步/Graph 和满 tile。预跑在 32,003 位比较 1536 点的 tile 7–9、2048 点的 tile 9–11，在 70,001 位比较 3072 点的 tile 8–10、4096 点的 tile 9–12。四种长度在 32 和 300 条曲线时均由满 tile 胜出。正式矩阵各格跑三个独立进程并轮换顺序。每条曲线执行 745 列，聚合吞吐为批内总列数除以主循环 CUDA event 时间，表中为中位数。GPU 1 的活跃遥测为 SM 1,500 MHz、8.26–50.36 W（利用率至少 50% 的 419 个样本）。测量二进制 SHA-256 前缀为 `ca3b14a21a1c65c1`。[预跑](../../data/experiments/stage1_weighted_radix3/screen_v1/summary.json) · [正式矩阵](../../data/experiments/stage1_weighted_radix3/matrix/summary.json) · [功耗采样](../../data/experiments/stage1_weighted_radix3/matrix/power.csv)

| 算术位宽 | NTT 长度 | 1 条（iter/s） | 32 条（iter/s） | 300 条（iter/s） |
| ---: | ---: | ---: | ---: | ---: |
| 26,309 | 1024 | 12,792 | 217,779 | 332,814 |
| 26,309 | 1536 | 13,068 | 199,802 | 262,302 |
| 26,309 | 2048 | 11,243 | 146,137 | 184,051 |
| 32,003 | 1536 | 13,013 | 197,555 | 254,773 |
| 32,003 | 2048 | 10,905 | 146,872 | 184,141 |
| 39,659 | 1536 | — | 168,928 | 224,676 |
| 39,659 | 2048 | — | 141,764 | 177,442 |
| 65,521 | 2560 | 9,548 | 91,796 | 105,985 |
| 65,521 | 3072 | 10,291 | 98,946 | 110,054 |
| 65,521 | 4096 | 8,279 | 76,806 | 85,076 |
| 70,001 | 3072 | 10,108 | 97,429 | 108,809 |
| 70,001 | 4096 | 8,129 | 73,609 | 79,266 |
| 78,607 | 3072 | — | 82,449 | 95,043 |
| 78,607 | 4096 | — | 70,843 | 75,742 |

300 条曲线时，1536 点在 32,003 和 39,659 位分别比 2048 点快 38.4% 和 26.6%。3072 点在 70,001 和 78,607 位分别比 4096 点快 37.3% 和 25.5%。39,659 和 78,607 位已经越过对应三平面档的 $4U<q$ 融合界。26,309 位的 1024 点仍适合较大批量。65,521 位的 3072 点较 2560 点 PFA 只快 3.8%，两种都参加选型。114 次正式运行的保存点和报告的因子按相同指数、批量逐条一致。GMP 极值探针通过 40,192 和 78,849 位的上限样本。[算术探针](../../data/experiments/stage1_weighted_radix3/arithmetic.log) · [三平面数据流](../architecture/NTT.md#stage1-三平面加权卷积)

## 300 万位 Edwards 调优的首条结果延迟

RTX 4070 Ti，功率上限 285 W，单进程串行，空调优表，每个版本各运行一次。固定 linear 长度 262144、p=3014633、B1=128、NAF10、batch=1、time=1。按秒级日志从打印 190 列采样信息量到首条结果，0.72.1 约 98 秒，0.72.2 约 2 秒，其中新版初值、曲线和 256 项仿射字典准备共 1.490 秒。全部八个候选的调优墙钟从 103.324 秒降至 6.863 秒。相同首个候选的 GPU 迭代组分别为 76.331 和 76.335 毫秒。二进制 SHA-256 前缀分别为 `d88c145d5e2355b1` 和 `d854b240d150f926`。[0.72.1 日志](../../data/experiments/ntt_naf_setup_0722/before.log) · [0.72.2 日志](../../data/experiments/ntt_naf_setup_0722/release.log)

## 3024653 位载体上的生产初始化

RTX 4070 Ti，功率上限 285 W，未单独采集本轮功耗。生产队列取 M3024653 除以已知因子 264681667435831 和 2465917717729966288153，B1=50000、NAF10、加权长度 163840、Graph=16，起始 sigma=4614709130535588。0.72.2 和 0.72.3 各运行一次单曲线批和一次双曲线批，按对应批次比较。

单曲线主机曲线构造由 20.277 秒降至 6.607 秒，整批 NAF 初始化由 21.254 秒降至 7.689 秒。双曲线旧版使用一个构造线程，新版自动使用两个，曲线构造由 51.118 秒降至 6.718 秒，整批初始化由 52.770 秒降至 8.416 秒。双曲线设备主循环分别用时 26.794 和 26.857 秒。两组配对的保存文件均逐字节一致。[单曲线旧版](../../data/experiments/ntt_carrier_setup/before/run.log) · [单曲线新版](../../data/experiments/ntt_carrier_setup/after/run.log) · [双曲线旧版](../../data/experiments/ntt_carrier_setup/before2/run.log) · [双曲线新版](../../data/experiments/ntt_carrier_setup/after2/run.log)

同一输入、设备和执行形状下，0.72.3（SHA-256 前缀 `aed465353209767d`）与 0.72.4（`70727d35fa5b1cdc`）按旧、新、新、旧顺序各测两次单曲线。完整 NAF 初始化分别为 6.465、5.344、5.314、5.988 秒；单曲线主机构造均值由 5.202 秒降至 4.556 秒。双曲线各一次，完整初始化从 6.368 秒降至 5.724 秒。所有配对保存文件逐字节相同。[原始测量](../../data/experiments/prmers_init/)

PrMers 在同机、同指数、同已知因子和 B1 上使用 Marin、torsion=none、sigma 参数化。独立目录中单曲线启动一次，按输出到达时的墙钟计时：进程启动至基点寄存器就绪 4.082 秒，从打印曲线种子算起 0.998 秒，从打印 Stage1 开始算起 0.129 秒。该次只测启动到就绪。PrMers 可执行文件 SHA-256 前缀为 `72d8eb96771b694e`。该模式用 sigma 的有理式直接构造曲线，ECM-ELF 的 Atkin–Morain 曲线还要求辅助点乘。同名 seed 或相同指数不足以配对两者的保存点。[PrMers 计时](../../data/experiments/prmers_init/prmers/timed.log) · [PrMers 构造](../../.refactor/PrMers/src/modes/RunEcmTwistedEdwards.cpp#L2602)

0.72.5（SHA-256 前缀 `81e61165573bc6e8`）在上述 M3024653 生产队列上将 `[sigma]Q` 移至 GPU。RTX 4070 Ti 功率上限 285 W，本轮未采集板功耗。单曲线和双曲线各测一批，日志中 GPU 辅助点乘的墙钟分别为 151 和 143 毫秒，完整 NAF 初始化分别为 3.078 和 3.363 秒。与上文 0.72.4 单曲线两次均值 5.329 秒、双曲线一次 5.724 秒相比，初始化耗时均减少约 42%。点乘已计入初始化。两批均完成 72,121 列，保存文件与上版逐字节一致。[单曲线日志](../../data/experiments/gpu_sigma_q/new1/run.log) · [双曲线日志](../../data/experiments/gpu_sigma_q/newpair/run.log)

同一 M3024653 单曲线队列、RTX 4070 Ti、285 W 功率上限（未采集板功耗）上，0.72.5 加分段计时的构建（SHA-256 前缀 `f33e86d2bc1d4ecd`）运行一次。曲线构造墙钟 1798 ms，内含 GPU 点乘 179 ms、主机单独检查 Z 的 GCD 209 ms、参数映射 924 ms、Montgomery 坐标转换的模逆 335 ms、其后准备起点和导出 148 ms。0.72.6（`c4479979cb5a50f4`）将 Z 的单位检查与坐标转换分母分别并入已有的两组求逆，并对起点倍点使用梅森折叠。串行运行两次，曲线构造分别为 1162、1128 ms；完整 NAF 初始化从基线 3018 ms 降至 2007、2172 ms，其中设备字典分别用时 788、773 ms。两次均完成 72,121 列，保存点与基线逐字节相同。[分段基线](../../data/experiments/curve_init_0726/baseline/run.log) · [第一次](../../data/experiments/curve_init_0726/after/run.log) · [第二次](../../data/experiments/curve_init_0726/after2/run.log)

同一 M3024653、B1=50000、NAF10、加权长度 163840、Graph16 的四曲线队列，固定最多两条一批。RTX 4070 Ti，功率上限 285 W，本次未采集板功耗。0.72.8 和 0.72.9 各跑一次（SHA-256 前缀分别为 `3b7a78d0396484c7`、`a7e1f2a030f18c90`）。第二批前台 `curve_setup_ms` 从 2223.000 ms 降至 0.160 ms。新版在第一批迭代时完成了第二批的曲线构造，该计时仅覆盖第二批领取结果。预构造的设备缓冲计数为 53,971,224 字节，主机准备预算估算为 104,351,184 字节，其中最终种子和梯形坐标数组共 6,805,512 字节。字典仍在批次切换后单独构造。串行对照期间本机也在编译，不据此次对照推算整队列吞吐增益。[串行日志](../../data/experiments/naf_prefetch/before/run.log) · [双缓冲日志](../../data/experiments/naf_prefetch/after/run.log)

## M3608153 的连续批次间隔

RTX 4070 Ti，已知因子的 M3608153 余因子，B1=10000、NAF8、加权长度 163840、Graph16、初始 sigma=20260922，连续两批各三条曲线。0.73.7 与 0.73.8 各一次，二进制 SHA-256 前缀为 `2342c9eb8a456b97`、`f62859ffd9b8dd07`。采样期间未记录功耗。首批主循环完成到次批 0% 进度行的秒级日志差从约 14 秒降至约 4 秒。次批字典根求逆从 2743 ms 降至 1007 ms，设备主循环分别为 8735、8728 ms。两版的六条曲线保存点逐字节一致。[旧版日志](../../data/experiments/stage1_batch_gap/baseline/run.log) · [新版日志](../../data/experiments/stage1_batch_gap/optimized/run.log)

新版首批末点归一化 1015 ms，与 63 ms 的批内检查点写入重叠；前批生产观测持久化 483 ms，外层完成与预留检查点分别 27、30 ms。次批选批 485 ms，执行计划选择 504 ms，CUDA 初始化 1229 ms，包含字典。用同一生产 tune 快照独立加载 1,577 条 Stage1 行，每端三次，加载中位数从 824 ms 降到 157 ms，序列化结果逐字节相同。[生产 tune 快照](../../data/experiments/stage1_batch_gap/production.toml)

同一设备和参数下，用启用任务内计划复用的 0.73.8（SHA-256 前缀 `c41bb965d11621b9`）跑一次 8 条曲线，批宽依次为 3、3、2。队列选批只运行一次，耗时 296 ms。首批执行计划选择耗时 489 ms，第二批沿用该计划，预算检查耗时 0.098 ms。2 曲线尾批缺少兼容记录，按需补测耗时 5.01 秒。首批主循环结束到第二批开始的秒级日志间隔约 3 秒，前六条保存点与旧版对照逐字节一致。[连续批与尾批日志](../../data/experiments/stage1_batch_gap/reuse_wide/run.log)

![Stage1 NTT 首批与复用批的 CPU、CUDA、预构造和持久化时空图](attachments/stage1-ntt-3curve-pipeline.png)

高分辨率复测使用同一 RTX 4070 Ti 和 3+3+3 曲线，B1=10,000，功率上限 285 W，未采集板功耗。0.73.8 测量构建 SHA-256 前缀为 `b3e68af807a38234`。首批与第二批的主循环间隔为 **2.556 秒**。图 (b) 中第三批预构造历时 **7.741 秒**，在第二批主循环结束前 **1.080 秒**就绪。主循环段以设备工作流开始迭代到返回为边界，含设备末点回读及资源释放。双波浪线折叠主循环中段，轴刻度保留原始时间。前六条曲线保存点与 0.73.7 对照逐字节相同。[微秒级日志](../../data/experiments/stage1_batch_gap/reuse_trace_three/run.log) · [Matplotlib 脚本](../../tools/bench/plot_stage1_batch_pipeline.py)

## 500 万位的生产吞吐与独立模平方

在 RTX 4070 Ti（GPU 0，sm89，功率上限 285 W）上串行运行单个进程。对照构建已具备 5242880 位选长和 640 段进位，两侧采用相同的 Goldilocks 系数界。下表比较相同输入、批量和 Graph 的设备时间。Edwards 的一列按一条曲线计数。SHA-256 前缀分别为扩容基线 `4c7c499768ac94e4`、批量加权融合 `3a9673ed4b790636`、线性直接折回 `87dff3e2b5ca09e1` 和最终 0.72.0 `889dcf6113de799a`。[实验目录](../../data/experiments/stage1_ntt_5m/)

| 输入与计时边界 | 扩容基线 | 优化后 | 吞吐变化 |
| --- | ---: | ---: | ---: |
| p=5242880，262144 点加权，精调 | 2839.88 列/s | 2958.52 列/s | +4.18% |
| p=5242880，524288 点线性，精调 | 1339.10 列/s | 1619.88 列/s | +20.97% |
| p=5000003，262144 点加权，2 条曲线 × 52 列 | 36.600 ms | 35.513 ms | +3.12% |
| p=5000003，262144 点加权，8 条曲线 × 52 列 | 263.242 ms | 231.431 ms | +13.75% |
| p=5000011，524288 点线性，1 条曲线 × 13 列 | 1367.593 ms | 9.176 ms | 149.0 倍 |

精调固定 B1=32、w4、batch=2、Graph=16、tile=12、outer 上限 4，每侧一次独立搜索，粗测 2 组、精测 5 组，目标 100 ms/组。表内为 fine 阶段 CUDA event 的聚合速率。在这个复合指数上，候选曲线构造得到因子，调优器使用四阶校准点 (1,0) 完成计时。生产计时只含主循环，B1 分别为 32 和 7，sigma 从 26 起，表内时间为三次中位数，吞吐变化取三对速率比中位数。8 曲线的一对慢了 4.7%，其余两对加快；三组的保存末点逐条匹配。线性的 13 列输入会在基线产生长串全一 digit，直接折回的收益随输入变化。0.25 秒间隔采集的全程功耗在固定形状 tune 中为 12.5–203.9 W，生产对照为 10.2–82.5 W，包含建表和读回。[精调日志](../../data/experiments/stage1_ntt_5m/qa_tune.log) · [生产配对输入与测量](../../data/experiments/stage1_ntt_5m/bench.py)

在相同指数的 262144 点加权计划上，以 B1=128、w4–6、batch 1–8 搜索，w6、batch=3 的五组精调给出 3122.67 列/s，batch=2 以 2988 列/s 达到该窗口的 95% 档。w4 和 w5 的精调分别为 2908.39 和 3031.57 列/s。全程功耗采样为 10.2–177.0 W。[调优矩阵](../../data/experiments/stage1_ntt_5m/sweep_5m/tune.toml) · [计时与批量选择](../../data/experiments/stage1_ntt_5m/sweep_5m/run.log)

**生产自动选型。** 将上述调优矩阵交给只读选型，去掉显式长度、tile、outer、Graph 和 NAF 窗口。在 p=5000011、B1=128、sigma=26–28 的一个生产批次中，程序自动选中 262144 点、w6、batch=3。186 列主循环用时 179.049 ms，即 3116.5 条曲线列/s，另计 setup 3123.632 ms、读回 2.445 ms。[自动选型配置和日志](../../data/experiments/stage1_ntt_5m/auto_5m/)

**混合长度的同指数对照。** 最终构建、B1=32、w4、batch=2、Graph=16、tile=12；每侧三次生产运行，均为 52 列。p=1800017 时，81920 点和 131072 点的设备中位数分别为 14.376 和 23.001 ms，混合长度的配对吞吐提高 57.2%。p=3500017 时，163840 点和 262144 点分别为 21.942 和 34.132 ms，提高 55.6%。每一对保存的两个末点一致，全程功耗采样为 11.9–38.1 W。[配对数据](../../data/experiments/stage1_ntt_5m/mid_results.json)

**同位宽的模平方。** p=4670003，单条余数链，ECM-ELF 加权长度 262144，Graph=16。预热 100 次，随后计时 1600 次连续设备平方，取三次墙钟中位数，扩容基线为 86.33 µs/平方，最终构建为 82.06 µs/平方。两侧六次的末点哈希一致。相同显卡和指数下，本地 PRPLL `v8.0-683-g481d11ae` 以单 worker、`TUNE_EXP=4670003,GRAPH_BATCH=16` 执行 `2:256:1:256:202`，三次独立 quick=10 调优得到 30.6、25.9、26.8 µs/iter，中位数 26.8。该行的 4672717 为形状支持上限。PRPLL 的 `timePRP` 计时包含平方及块间校验乘法，ECM-ELF 的独立平方计时包含打包、变换、平方和规范归约。此条件下的墙钟比约为 3.06；Edwards 的一列还包含多项坐标运算。两侧全程功耗读数分别为 39.5–65.2 W 和 10.8–39.6 W。平方探针 SHA-256 前缀为 `032151d3d27764e8`，PRPLL 为 `27a65e567515cef1`。[平方计时](../../data/experiments/stage1_ntt_5m/qa_squares.log) · [PRPLL 输入与结果](../../data/experiments/stage1_ntt_5m/square_owl_0/) · [本地 PRPLL 计时实现](../../.refactor/gpuowl/src/Gpu.cpp#L3216)

按实际非零列占比将曲线·列/s 换算为逻辑模运算/s 的方法，以及 M57097 算例，见 [NAF 算术吞吐](../architecture/NAF.md#按-naf-列换算算术吞吐)。

## 混合长度的前向 outer 融合

比较 0.73.12 的 `pfa-coalesced` 与 `pfa-coalesced+outer`。同一组固定指数、曲线数、NAF 窗口、tile、outer 和 Graph。探针从 sigma 26 起取第一个可用的 Edwards 种子并等量填充，使用 B1=128、Graph 上限 16、outer 上限 3。每种路径交替运行三次，每次测四遍主循环 CUDA event，取上中位值。下表为逐对吞吐比的中位数。设备时间覆盖 NAF 列循环，排除建表、初始化与回读。24 曲线样本用主机字典，其余用 GPU 字典。全部融合与分离样本的射影末点逐 limb 一致。

| NTT 长度 | 指数 | 曲线数 | NAF w | 前向层 | RTX 4070 Ti | RTX 4060 Laptop |
|---:|---:|---:|---:|---|---:|---:|
| 5,120 | 90,523 | 3 | 6 | `r5+1+9` | +12.35% | +7.85% |
| 5,120 | 106,531 | 1 | 6 | `r5+1+9` | +5.82% | +17.55% |
| 5,120 | 106,531 | 3 | 6 | `r5+1+9` | +10.96% | +9.23% |
| 5,120 | 106,531 | 24 | 6 | `r5+1+9` | +11.02% | +3.53% |
| 10,240 | 225,287 | 3 | 6 | `r5+2+9` | +11.52% | +11.15% |
| 20,480 | 393,241 | 3 | 6 | `r5+3+9` | +13.29% | +4.39% |
| 40,960 | 900,001 | 3 | 4 | `r5+1+3+9` | +6.66% | +3.27% |
| 40,960 | 900,001 | 3 | 4 | `r5+1+12` | +11.02% | +3.26% |
| 81,920 | 1,800,017 | 3 | 4 | `r5+2+12` | +6.12% | +2.11% |
| 163,840 | 3,107,453 | 3 | 4 | `r5+3+12` | +3.12% | +1.12% |

探针链接生产 ladder 和 NTT 对象（sm89、CUDA 13.3.73、MSVC 14.51.36231），SHA-256 前缀为 `ff5eff337889993f`，驱动为 610.88。同口径复测 163,840 点时以约 250 ms 为间隔采集设备遥测。GPU 利用率至少 50% 的采样中，4070 Ti 为 2610 MHz、29.64–148.05 W（8 点，功率上限 285 W），4060 Laptop 为 1500 MHz、20.28–43.23 W（25 点，驱动未报告上限）。对 5,120 点首趟融合的 12 次 kernel 启动执行 Compute Sanitizer `memcheck` 与 `synccheck`，均报告 0 错误。[原始计时、功耗与验证](../../data/experiments/stage1_radix5_forward_fusion/) · [数据布局](../architecture/NTT.md#radix-5-与首趟二次幂-outer-前向融合)

两卡用 Stage1 开发构建 `1c11a2d251d78734` 调优 5,120 点、p=129,536、B1=128、w6、三曲线。分别只保留融合或分离记录后，以 p=129,533 运行同一任务。实际执行的 `dataflow` 与对应记录一致，每卡分别生成的三条曲线保存点相同。5,120 点的无 Graph 对照、8,192 点原二次幂 pack＋outer 的 GMP 模平方回归也通过。[重放与回归日志](../../data/experiments/stage1_radix5_forward_fusion/)

## 混合长度的逆向写回融合

0.73.3 的混合 NTT 可在同一内核完成五点逆变换、去权与 limb 汇集。Edwards 探针链接生产 ladder 和公共 NTT 对象（sm89、CUDA 13.3.73，探针 SHA-256 前缀 `eae80dc194e8`），以从 sigma 26 起第一个可用的曲线种子等量填充各 lane。每格固定 B1=128、w6、Graph16、pfa-coalesced、outer 上限 4，测 1 或 3 条曲线。两侧交替各跑三次，每次取四次主循环 CUDA event 中排序后的上中位值，统计逐对吞吐变化的中位数。计时排除构造、建字典和回读，全部射影末点逐 limb 相同。

三曲线时，M58631／2560 点与 M106531／5120 点在 4070 Ti 上分别提高 11.36% 和 8.98%，在 4060 Laptop 上提高 7.82% 和 4.63%。M225287／10240 点与 M393241／20480 点在 4070 Ti 上分别提高 3.33% 和 2.90%。M900001／40960 点、M1800017／81920 点在 4060 Laptop 上提高 0.90% 和 1.18%，同组在 4070 Ti 上分别下降 1.96% 和 0.71%。M3107453／163840 点在两卡分别变化 −3.70% 和 +0.19%。收益随批量和设备变化，生产按 tune 测量选择。[调优条件](../usage/TUNE.md#采样与吞吐)

驱动为 610.88。GPU 利用率至少 50% 的采样中，4070 Ti 为 2610 MHz、35.18–95.31 W（43 点，功率上限 285 W），4060 Laptop 为 1305–1500 MHz、9.99–42.98 W（190 点，驱动未报告上限）。七档混合长度分别对三种布局运行 GMP 阶梯与模平方对拍，共 42 格，覆盖 Graph、直接提交和双向跨路径续算。Compute Sanitizer 对 5120 点的融合内核抽查 12 次启动，memcheck 与 synccheck 均通过。[原始对照与验证日志](../../data/experiments/stage1_radix5_inverse_fusion/)

## M900001 双卡调优矩阵

0.70.1 的调优实测使用版本标识为 0.71.0 的开发构建，CUDA 13.3、sm89，Edwards w6、B1=16。两卡均从 128 MiB 预算下的已有行扩展到自动显存预算，字典不限额。对每块 27 个真实 NAF 列用设备事件计时，组内重复，粗测取 3 组中位数，精测取 5 组中位数。下表单曲线列给出默认执行参数的粗测吞吐。并行列写为“批量 / iter/s”，优先列出精测结果；标有“粗”的实现只覆盖了粗测档。[完整矩阵摘要](../../data/benchmarks/stage1_budget_tune/wide_auto.json) · [二进制 SHA-256 和设备](../../data/experiments/stage1_budget_tune/final_identity.txt)

| 实现 | 4070 Ti 单曲线 iter/s | 4070 Ti 并行 | 4060 Laptop 单曲线 iter/s | 4060 Laptop 并行 |
| --- | ---: | ---: | ---: | ---: |
| 131072 点线性二次幂 | 400 | 103 / 578（粗） | 124 | 66 / 148（粗） |
| 65536 点加权二次幂 | 5093 | 128 / 8121（粗） | 2847 | 118 / 3549（粗） |
| 40960 点带 twiddle 的 radix-5 | 6789 | 15 / 23124 | 3806 | 15 / 6177 |
| 40960 点直接 PFA | 6636 | 16 / 19244 | 3429 | 3 / 5144（粗） |
| 40960 点合并访存 PFA | 6909 | 16 / 23522 | 3594 | 15 / 6314 |

两卡都能容纳 128 条混合计划。4070 Ti 的实测峰值在 16 条，达到 95% 的最小实测批量是 12 条（22948 iter/s）；4060 Laptop 的峰值在 15 条，95% 档为 6 条（6102 iter/s）。精调后的单曲线吞吐分别为 7215、4021 iter/s。扩大预算分别新增 138、86 格。相同条件重跑均零新增，调优段墙钟分别为 0.759、0.519 秒。上述结果对应自适应网格中已测到的批量。[4070 Ti 调优日志](../../data/experiments/stage1_budget_tune/final_wide_gpu0/auto.log) · [4060 Laptop 调优日志](../../data/experiments/stage1_budget_tune/final_wide_gpu1/auto.log)

驱动 610.88。按 500 ms 采样、筛选 GPU 利用率 ≥50%，自动预算调优期间 4070 Ti 有 258 点、2610 MHz、31.98–178.33 W；4060 Laptop 有 364 点、1500 MHz、8.11–50.85 W。沿用的 128 MiB 样本功耗和两档限额下的容量见验收记录。[自动预算遥测](../../data/experiments/stage1_budget_tune/auto_telemetry.csv) · [限额与复用验收](../development/GPU_EDWARDS_STAGE1_NTT_WIDTH_BATCH_DRAFT.md#0701-调优验收)

### GPU1 验证

0.64.4 在 RTX 4060 Laptop（GPU1）验证已知因子承载。M15919 剥除 1782929 后为 15899 位，B1=64，每条件两条曲线。Edwards x-only、NAF w6 主机字典、NAF w8 GPU 字典，以及 PARAM0 的线性和加权后端，均与直接在余因子上执行的 CGBN 和独立整数参考一致。M65 剥除 31 后，PARAM0 的 sigma 30、31 均发布新因子 8191。另用 244 位梅森数承载 61 位目标，B1=1024，130 条曲线的中断续跑与连续执行保存点一致。配置开关、调优表双位宽、known-factors 元数据、checksum 和 Stage2 交接也通过回归。每条件一次，原始记录位于 `data/experiments/stage1_ntt_known_factors/final_0644/`，入口为 [已知因子验收](../../tools/test/test_stage1_ntt_known_factors.py)。

2026-11-17 在 RTX 4060 Laptop（GPU1、8 GiB，驱动 610.88，测试前 SM 频率 1500 MHz）验证 0.64.1 开发构建的任务拆批。CUDA 13.3、sm_89、MSVC 14.51。输入为 M4423、Edwards 2XY NAF w6，B1=1024，交接 B2=4096，连续 sigma 从 20260922 开始。每轮用空的 tune 文件起跑整项 1000 条，逐批日志和汇总保存在 `data/experiments/stage1_ntt_task_batches/`。

使用空调优表的一次运行依次执行 `64, 32, 96, 48, 128, 128, 64, 128, 128, 128, 56` 条，进程墙钟为 5.84 秒。五次 128 条批的平均约为 102.5 万曲线步／秒和 369.3 曲线／秒。后续任务从调优表选用 128 条起跑，在完成第一批后中断第二批。以列 262 恢复时，调度按检查点复用偏移 128 和批量 128。改写为 `cgbn[]` 的自动策略仍沿用先前的 NTT 后端。恢复和连续运行保存点逐字节一致，四个代表末点还与独立 CPU 参考一致。两次运行各产生一份 1000 条曲线的 NF 汇总和一条 Stage2 交接。

直接运行 129 条自动拆成 64、64、1。M65 因子夹具发布两条独立的 F 记录。CUDA Stage2 0.64.0 实际消费了 1000 条交接中的最后一条曲线（sigma 20261921）。原始日志和汇总见 `verified/`，回归入口为 [队列验收脚本](../../tools/test/test_stage1_ntt_task_batches.py)。

在同一张 GPU、同一组 M4423 参数和 0.64.1 开发构建上，请求 131 条并打开 `ntt_pad_batch`，调优表选用 128 条，实际完成两个整批共 256 条。`.save`、NF 汇总、`finished` 和 Stage2 交接均记录 256 条。另一轮在补齐后的尾批第 262 列停止，将开关改为 0 后恢复，仍得到相同的 256 条保存记录。CUDA Stage2 实际处理了最后一条新增曲线（sigma 20261177）。各场景运行一次，原始记录位于 `data/experiments/stage1_ntt_task_batches/real_tail_0641/`。

0.62.4 在 RTX 4060 Laptop 上用独立整数阶梯核对了 M4423 的 128 条 Edwards 和 PARAM0。Edwards 覆盖 CGBN、linear、weighted、radix-5 和 `auto`，PARAM0 覆盖 linear 和 weighted。生产验收还对照了 65／128 条中断与不中断的保存点，在 bit 128 切换卷积后续算，并检查 Stage2 队列交接。65 条的短逆变换覆盖尾块仅一条有效曲线的情况。M251 的 Edwards 批次有 126／128 条进入阶梯，跨字的非连续曲线位图也通过恢复对照。调优表可记录并重新加载 128 条的结果，超过 128 条的运行被拒绝。记录位于 `data/stage1/ntt_rtx4070ti_0.62.4/{verify_production,verify_sparse_mask,verify_tune_r2}/`。见 [RTX 4070 Ti 全位宽吞吐](STAGE1.md#rtx-4070-ti-全位宽矩阵)。

历史 0.59.6 本机构建使用 CUDA 13.3 / sm89，计时采用当时的调优流程。GPU1 为 8 GiB RTX 4060 Laptop，驱动 610.88。完整自适应扫描覆盖 61–262139 位的 13 个代表指数。三组对照用相同的点、候选参数和计时口径，分别执行一次自适应搜索和 1–32 穷举。调优中 GPU 利用率至少 50% 的遥测样本为 1500 MHz、3.40–41.62 W、45–60 °C。表中数字依次为自适应／穷举，批量栏为峰值 → 95% 推荐。

| 指数 | 搜索耗时（秒） | linear 批量 | weighted 批量 |
|---:|---:|:---|:---|
| 8191 | 4.10／10.80 | 32 → 24／30 → 24 | 32 → 28／30 → 29 |
| 32749 | 9.33／24.29 | 24 → 23／24 → 23 | 32 → 23／30 → 24 |
| 131071 | 33.25／98.27 | 12 → 12／12 → 12 | 24 → 18／24 → 18 |

自适应使用 48–56 次计划测量，穷举使用 128 次，墙钟时间节省 61.6–66.2%。六组峰值吞吐为独立穷举值的 98.4–100.1%。两个 weighted 推荐比穷举的 95% 档少一条，独立穷举对这两档都测得约 94.8%。推荐阈值以各轮实测峰值为基准。

生产复验使用相同的 13 个指数，PARAM0、B1=64、sigma 从 26 起，每个指数测 1／32 条。复用已生成的 tune，分别与固定 linear 和 weighted 交替对测，每个条件各三次，取 ladder 的 CUDA event 中位数。活跃遥测样本为 1500 MHz、9.09–30.55 W、52–59 °C。26 个条件中 `auto` 选 linear 10 次、weighted 16 次。相对每个条件中较快的固定后端，`auto` 最多慢 3.79%（M127 单曲线）。相对固定 linear，各条件的设备耗时降幅中位数为 10.26%。312 次运行逐条比较保存点、因子和校验和，全部一致。

M4423、B1=32 的 16／32 条 PARAM0 保存点在两个后端均通过独立 Python 验算。M32749、B1=64 的同批量两组 X/Z 也与 GMP 一致。M9689、B1=4096 的两个批次在 bit 128/5924 中断，从 linear 换到 weighted 后续算。最后的 save 与不中断运行一致，Stage2 队列正常生成。M262139 的 16／32 条调优测得 linear 显存增量为 58／114 MiB，weighted 为 36／70 MiB。对应显式分配为 55.66／111.16 MiB 和 34.22／67.72 MiB。将预算设为 96 MiB 后，32 条 linear 被准入检查排除，32 条 weighted 仍成功测量。

原始结果和设备遥测位于 `data/experiments/stage1_ntt_batch_tune_0596/`，其中 `measured/matrix/tune.json` 为历史测量。复测入口见 [CUDA 全宽 NTT](../usage/STAGE1.md#cuda-全宽-ntt)、[设备对测](../../tools/bench/compare_stage1_ntt.py) 和 [生产验收](../../tools/test/test_stage1_ntt_production.py)。

## 最佳配置全位宽矩阵

2026-11-12 使用 ECM-ELF 0.62.2（CUDA 13.3.73、sm89、MSVC 14.51.36231）和 GPU1 RTX 4060 Laptop 8 GiB 测量 PARAM0 和 Edwards。输入为 26 个完整梅森数，覆盖 61–262139 位。其中 13 个沿用历史基准的指数，另外 13 个覆盖 Stage1 NTT 的调优形状。

每个指数从空 tune 对可用的 linear 和 weighted 计划穷举 1–32 条曲线，比较默认 tile 与较小 tile。候选预热 100 步后，按 `iter_per_s` 选择实测吞吐最高的行。PARAM0 和 Edwards 共用设备阶梯，锁定同一组计划，两种曲线各自运行三次真实 Stage1。每次核对实际长度、digit 位宽、tile、pass、warp 和批量。

实测 B1 为 1024（指数小于 128 或大于 20000）或 10000（其余）。sigma 从 20260922 起按批量连续分配，三次运行使用相同输入。`stage1_ntt_timing.device_ms` 取 ladder 的 CUDA event 区间，曲线构造、准备、回读、因子检查和发布另行执行。用 `device_ms / (1000 × 曲线数) × (1,000,000 / B1)` 折算至共同 B1。图中点为三次中位数，阴影覆盖最小至最大样本。折算沿用历史 Stage1 的线性口径。

26 个指数中，22 个选中 weighted，4 个选中 linear。14 档选中 32 条，12 档选中 30 条。M131071 和 M262139 使用分段进位与独立写回。下表所列计划均为 weighted、16-bit digit、warp 尾部、16 步 Graph。耗时以 0.61.3 → 0.62.2 表示，各版本使用自己的实测最优计划与并行数。

| 指数 | 长度 | tile 层数 | 曲线 | PARAM0 秒／曲线（折算） | Edwards 秒／曲线（折算） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16319 | 1024 | 10 | 30 | 7.77 → 6.62 | 7.77 → 6.63 |
| 32749 | 2048 | 11 | 30 | 13.27 → 12.05 | 13.32 → 12.11 |
| 65521 | 4096 | 12 | 30 | 25.92 → 24.30 | 26.06 → 24.42 |
| 131071 | 8192 | 12 | 30 | 57.03 → 53.13 | 57.26 → 53.38 |
| 262139 | 16384 | 12 | 30 | 116.23 → 108.45 | 116.72 → 108.90 |

同一条件三次测量的全幅波动最多为中位数的 0.36%。GPU 利用率至少 50% 的遥测点均为 1500 MHz。PARAM0 调优及实测的板功耗为 9.39–45.11 W，温度为 56–75 °C。Edwards 实测为 11.48–42.29 W、62–68 °C。

156 个批次逐组复核 sigma、保存点或因子及校验值，三次结果一致。日志中的因子均整除对应的完整梅森数。两种曲线各有 777 个与 0.61.3 重合的保存点或因子，均逐条一致。调优表复核了各后端的 1–32 条记录和获选计划。

原始调优表、三轮日志、save、遥测和汇总保存在 `data/stage1/ntt_rtx4060laptop_0.62.2/{mont,ed}/`，逐条复核见同级 `verification.json`。0.61.3 对照在 `data/stage1/ntt_rtx4060laptop_0.61.3/{mont,ed}/`。复测可运行 `python tools/bench/bench_stage1_ntt_best.py --exe <ecm_cuda.exe> --device 1 --exhaustive-batches --output <新实验目录>`。Edwards 传入 `--curve ed --reuse-tune <同一设备的 NTT 汇总>` 复用计划并独立测量。见 [矩阵采集脚本](../../tools/bench/bench_stage1_ntt_best.py)、[绘图脚本](../../tools/bench/stage1/plot_ntt_cgbn_prime95.py) 和 [三后端比较图](STAGE1.md#stage1-ntt-与-cgbn-和-prime95-对比)。

RTX 4070 Ti 的全位宽矩阵、两张卡的批量吞吐和按长度统计见 [Stage1 性能](STAGE1.md#探寻最佳曲线并行数量)。

## 实现与正确性

线性后端对 p 位操作数选择最大整数 digit 宽度 b，令 `c=ceil(p/b)`，要求 `c·(2^b−1)^2 < 2^64−2^32+1`。变换长度 `L=nextpow2(2c+1)`，所以 Goldilocks 单模数足以精确恢复每个卷积系数，不会把线性卷积误做循环卷积。生产 NTT 模块处理 forward、点乘／逆缩放、inverse 和进位；其输入打包是完整整数，独立于 Stage2 的多项式槽宽和 D/P。

进位后的乘积按实际第 p 位拆成低半和高半。用 `2^p≡1 (mod M)` 折叠成一份残数，末 limb 即使不足 32 位也以实际位宽传播。每个 limb 将输入进位映射为 kill、propagate 或 generate；warp 票选加块内前缀求出回卷进位，全 propagate 的和 M 归一为 0。减法复用同一运算：`a−b ≡ a+(M−b)`。整个模乘没有 CGBN REDC，也没有中间值经 PCIe 传给 GMP。

标量按二进制 ladder 扫描，起始寄存 `[1]P` 和 `[2]P`。每位计算一组 xDBL 和 xADD，共四次平方和六次乘法，按依赖拆成三层：第一层同时算平方及交叉项并共享输入频谱，第二层算两平方、倍点的 X 及 `a24·E`，第三层完成两点的 Z。每位实际变换为 11 次 forward、10 次 inverse，分别组织为三层批处理；`a24` 和差点仿射 x 的频谱只生成一次。第二批生成的 `E=AA−BB` 频谱直接供第三批使用。逆向首个 tile 直接读取各乘积的输入频谱，平方复用同一次读取。Graph 可移植配置默认使用 16 位窗口，余数用独立短图；标量索引在设备上更新，无逐位回读。直接提交用相同算法。

默认 Edwards 路径在主机完成构造和映射，设备复用 x-only 阶梯。小长度可减少逆变换同步与块宽，大长度可按 GPU 波次和显存带宽选批量。共享阶梯保持 `[k]P`、`[k+1]P` 的差点为 `P`，每位都更新这对点。`edwards_naf_window_bits = 0` 使用此路径。原生 2XY NAF 需要显式指定窗口，见下节。

实现见 [ladder](../../src/cuda/stage1/ntt/ladder.cu#L159)，其中 [回卷与规范化](../../src/cuda/stage1/ntt/ladder.cu#L96) 与 [独立 GMP 整曲线对照](../../tools/test/stage1_mersenne_ntt.cpp#L27) 分别负责设备归约和验算。显式驻留数组规模为 `11·8·B·L + 23·4·B·ceil(p/32)` 字节，另有标量、缓存表、Graph、CUDA 上下文等；这不是进程峰值。

- 32／33／64／65／8192／8193／262144 位人工状态：覆盖对齐与非对齐边界、全宽进位、减法为零，直接与 Graph 的两组 X/Z 完全一致，并与 GMP 一致。
- 8193 位人工状态的直接与 Graph 路径通过 Compute Sanitizer memcheck 和 synccheck，均为 0 errors，日志见 `sanitizer_local/`。
- `M65`、B1=40：sigma=11 在 Stage1 得到真因子 `253921=31×8191`；sigma=12 构造即得 `31`。探针另查曲线判别式；生产路径沿用 CGBN 的构造检查。两者都会剔除已命中的构造槽并保留其余曲线的 sigma 身份。
- 32749 位，起始 sigma=4294967311，4 条曲线通过 GMP 核对。所有 NTT 计时样本先核对跨样本输出，再核对 GMP 的两个 X/Z 点。8191／16001 位的 1／4 曲线在 CGBN 独立保存点上再做一次归一化 x 核对。

### 逆变换与进位融合

**固定长度后，新版 Goldilocks 在两张卡上都提高了主循环吞吐。** 96 条曲线时，4070 Ti 提高 11.89%～33.58%，4060 Laptop 提高 2.13%～8.24%。type20 在较大批量上仍有优势。[原理与例外](../architecture/NTT.md#逆变换与进位融合) · [调优开关](tune_NTt_uses.md#block_weighted_carry)

#### 相同长度的默认配方

Edwards w6，96 条，Graph 上限 16。固定长度和批量，禁用运行时调优，使用空表。下表为整批 NAF 主循环的 CUDA event 时间中位数，单位 ms。提升为旧版时间除以新版时间再减一。

| GPU | 指数 | 长度 | B1 | Goldilocks 0.90.6 | 0.90.7 | 吞吐提升 | type20 对照 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4070 Ti | 12511 | 512 | 2048 | 185.82 | 139.10 | +33.58% | 148.05 |
| 4070 Ti | 19937 | 1024 | 2048 | 273.01 | 212.19 | +28.66% | 197.58 |
| 4070 Ti | 44497 | 2048 | 1024 | 233.15 | 208.37 | +11.89% | 193.76 |
| 4060 Laptop | 12511 | 512 | 2048 | 429.78 | 397.07 | +8.24% | 333.47 |
| 4060 Laptop | 19937 | 1024 | 2048 | 705.09 | 687.44 | +2.57% | 548.19 |
| 4060 Laptop | 44497 | 2048 | 1024 | 742.66 | 727.17 | +2.13% | 635.98 |

三种长度的变换工作区每批分别少用 1.5、3、6 MiB，与实际分配差额一致。主循环计时排除建表、建图、求逆、保存和启动。小 B1 任务的完整耗时不一定同比改善。

M26597 在 1024 点只能使用两倍界。B1=2048、w6、96 条，4070 Ti 和 4060 Laptop 的吞吐仍提高 16.12% 和 2.33%。M11213 在 512 点、w10、216 条时，旧版默认四路共享，换用融合后分别提高 14.39% 和 1.76%。两组都是三次交替对照。

#### 各自调优后的批量竞争

固定 M19937、1024 点、w6、Graph 16、B1=B2=2048。在同一物理批量下分别调优旧版 Goldilocks、新版 Goldilocks 和 type20。表中正值表示新版 Goldilocks 的主循环吞吐更高。

| 批量 | 4070 Ti 对旧版 | 4070 Ti 对 type20 | 4060 Laptop 对旧版 | 4060 Laptop 对 type20 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | +54.93% | **+17.63%** | +39.56% | **+3.22%** |
| 32 | +44.90% | **+10.73%** | +15.00% | −14.16% |
| 64 | +31.17% | +1.98% | +4.40% | −27.31% |
| 96 | +21.75% | −6.94% | +1.59% | −28.58% |
| 128 | +15.93% | −12.27% | +1.42% | −28.79% |

两卡所有批量的新配方都选择三频谱和融合进位。4060 Laptop 的 type20 从所测的 64 条开始选中异步双流。96 条时，新版 Goldilocks 和 type20 分别用 687.24、490.84 ms。对应的 4070 Ti 为 212.73、197.97 ms。小于几个百分点的差异需要更多样本，不能据此设全局切换阈值。

#### 复现条件

- CUDA sm89，驱动 610.88，sigma 从 26 连续生成，B2=B1。0.90.6 与 0.90.7 的 CUDA DLL SHA-256 前缀分别为 `900af9a1512a1401`、`a86de75861a1a818`。默认对照的 type20 用 0.90.6，独立调优的 type20 用 0.90.7。两版 type20 内核相同。
- 每组按正、逆、正序各启一个独立进程，每个后端共三次。相同输入的 save 逐字节一致。调优使用 `type=1` 或 `type=20`、`exp=19937`、`time=1`、`repeat=2:3`，只统计随后生产执行的时间。结果只适用于所测设备、位宽和配方。
- [原始记录](../../data/experiments/gpu_memory_0907/) 中，`verify0/1` 是空表，`shared0/1` 是两倍界和大批量，`tuned0/1` 是独立调优的 96 条与 B1=4096 的 8 条，`batch0b`、`batch1` 是同 B1 批量扫描。`report.py` 统计耗时并核对保存结果，`check0`～`check4` 为 Compute Sanitizer 日志。
- 每 250 ms 记录一次功耗与图形时钟，取 GPU 利用率不低于 50% 的样本中位数。按上述四组顺序，4070 Ti 为 66.96、83.10、79.83、88.52 W，2610 MHz。4060 Laptop 为 19.99、20.25、21.12、23.43 W，1500 MHz。数据是整组采样，未分摊到各内核。

### 相邻长度与交错复测

**M64553 上，交错复测把 2560 点改选为 3072 点。** 缓存命中后，主循环吞吐提高 6.24%，完整进程提高 6.07%。首次运行多花了 0.13 秒。一次性任务不保证回本。[触发条件与缓存](../usage/TUNE.md#相邻长度与交错复测)

#### 复测成本

RTX 4060 Laptop，CUDA sm89，0.90.6，Edwards 加权 NTT，96 条曲线，sigma 26～121，w6，Graph 上限 16，outer 上限 4，B1=B2=17000。复用同一份分层表，两个长度的估计吞吐只差 0.02%。只读基线不写表。冷启动打开运行时调优，随后交错跑两对基线与缓存命中。五份 save 逐字节一致。

| 选型 | 次数 | 长度 | 主循环 | 完整进程 | 完整进程吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 只读基线 | 2 | 2560 | 21.189 s | 22.571 s | 基准 |
| 首次复测 | 1 | 3072 | 20.241 s | 22.701 s | −0.57% |
| 缓存命中 | 2 | 3072 | 19.944 s | 21.280 s | +6.07% |

- ABBA 四组分别为 111078、118141、118163、111245 曲线列/秒，复测共 0.929 秒，已计入完整进程。20 秒门槛只限制自动补测开销。
- 同设备的较短实验用 B1=B2=9000。首次 13.189 秒，基线中位 12.750 秒，吞吐下降 3.33%。该开发构建允许约 11 秒的任务复测，当前门槛会跳过。基线和命中各三次，首次一次。
- 主循环取每批 CUDA event `device_ms`，完整进程从启动到退出，含建表、归一化和保存。表内取各组中位数，吞吐变化为基线中位时间除以对应中位时间再减一。

#### 更长的候选也可能更慢

M129533，B1=B2=1024，其余设备和批量条件同上。5120 点仍能做普通乘积，6144 点允许倍点融合。只读自动选型一次选中 5120 点。固定两种长度交错跑三对，主循环中位分别为 2862.37、3122.15 ms，6144 点吞吐低 8.32%。任务找到因子 3108793，七份 save 一致。该数据只说明这两份配方的主循环差异。

#### 证据和范围

[原始实验](../../data/experiments/gpu_close_0906/) 中，`runlong` 使用 CUDA DLL SHA-256 前缀 `900af9a1512a1401`，`run1` 和 `runadj1` 使用开发构建 `0060e675d2c16d20`。每 250 ms 采样，GPU 利用率至少 50% 时三组功耗中位分别为 41.23、38.22、43.08 W，图形时钟均为 1500 MHz。统计入口为 `stats.py`，每组同名日志记录进程时间，目录内保存配置、调优表、设备计时和 save。

[回归脚本](../../tools/test/test_stage1_ntt_close.py) 在 RTX 4070 Ti 和 RTX 4060 Laptop 上用受控预测值验证相邻长度、短批、复测与复用。受控预测值不参与上面的性能对照。在 `runauto` 中取消 outer 限制，另跑首次与缓存各一次，均选中 3072 点，保存结果一致。其他设备、窗口和批量的收益待测。

### 算术分层与自动选长

**分层主要改善长度选择。** RTX 4060 Laptop 上，M65521 自动选长后，主循环吞吐提高 7.43%。M64553 用通用表时选型未变，针对实际指数补测后提高 6.24%。固定同一长度时没有稳定加速。[分档和适用条件](tune_NTt_uses.md#按算术能力分层)

#### 自动选长

CUDA sm89，Edwards 加权 NTT，w6，Graph 上限 16，B1=B2=2048，96 条曲线，sigma 26～121。每行交替启动 5 对独立进程。主循环是 CUDA event 的 `device_ms`，完整进程含启动、曲线构造、建表、归一化和保存。时间取中位数，吞吐增幅取配对时间比减一的中位数。每对 save 均逐字节一致。

| 梅森指数与对照 | 选中长度 | 主循环，ms | 吞吐 | 完整进程，s | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 65521，旧表 → 分层表 | 2560 → 3072 | 2599.13 → 2419.61 | **+7.43%** | 4.010 → 3.813 | +4.68% |
| 64553，旧表 → 分层表 | 2560 → 2560 | 2546.65 → 2546.72 | −0.002% | 4.026 → 3.947 | +0.83% |
| 64553，分层表 → 按指数补测 | 2560 → 3072 | 2546.79 → 2397.22 | **+6.24%** | 3.888 → 3.702 | +2.84% |

- **M65521** 在 2560 点只满足单乘积界。3072 点满足四倍界，使用三频谱加点与倍点融合，驻留字典从 120 MiB 减到 108 MiB。
- **M64553** 在 2560 点满足两倍界。通用表中 2560 和 3072 点分别为 110544 和 110521 曲线·列/s，差约 0.02%。按指数补测后选 3072 点，驻留字典从 90 MiB 增到 108 MiB。显存紧张时要重新核对批量。
- **计时范围** 关闭周期检查点、指数缓存、运行时调优和 Stage2 交接。调优时间不计入生产。通用表分别合并同一版本实测的 2560 和 3072 点记录，未修改测量值。第二次 M64553 对照使用同一 0.90.5 程序与独立调优文件，指定 `exp=64553`，同时将 `time=0.7,repeat=2:3` 改为 `time=1,repeat=2:4` 并放开 tile，单次调优耗时 10.15 s。此收益包含测量强度和形状搜索的差异。

#### 固定长度与调优成本

固定 512、768、1024、1536、2560、3072 点，分别按长度调优，固定最大单 tile 的层数。相同设备、曲线、窗口和 Graph，sigma 从 26 起。8 条时 B1=B2=10000，每个长度 5 对，`time=0.5,repeat=2:3`。96 条时 B1=B2=2048，每个长度 4 对，`time=0.7,repeat=2:3`。共 54 对，保存点均一致。

| 批量 | 按上述长度顺序的指数 | 主循环吞吐增幅范围 | 六个长度首次调优合计 |
| ---: | --- | ---: | ---: |
| 8 | 13463、19937、26597、32003、64553、65521 | −0.54%～+0.28% | 9.69 → 22.39 s |
| 96 | 12511、16381、19937、32749、64553、65521 | −0.41%～+0.23% | 13.34 → 30.45 s |

完整长度扫描从 8 个参考点增加到 18 个，首次调优耗时约为原来的 2.3 倍。每个配置只计一次冷启动墙钟。已知任务位宽时优先使用 `exp`，反复处理不同位宽时可先建通用表。未验证其他设备、生产级 B1 和更大窗口下的收益。

**复现。** 证据在 `data/experiments/gpu_tiers_0905/`。主程序和 CUDA 模块 SHA-256 前缀依次为 0.90.4 的 `60561310/6adb94a5`、0.90.5 分层开发构建的 `8fae9db4/672113b8`、0.90.5 最终构建的 `8fae9db4/b8eb41e3`。固定长度与通用表使用前两个构建。自动选长使用 0.90.4 和最终构建。按指数补测使用最终构建。

| 原始记录 | 内容 | GPU 功耗范围 |
| --- | --- | ---: |
| `prev`、`test1` | 固定长度，8 条 | 13.67～24.32 W |
| `old96`、`test96` | 固定长度，96 条 | 14.18～42.26 W |
| `auto1` | 两种通用表自动选长 | 12.48～41.72 W |
| `exact2` | 分层表与按指数补测 | 14.63～42.12 W |

同名 `.log` 记录实测序列，各测试目录的 `power.csv` 每 250 ms 采集一次。表中为生产对照期间利用率至少 50% 的样本，图形频率均为 1500 MHz。冷调优未单独采集功耗。

### 三频谱字典与工作区复用

**固定批量时，三频谱降低非零列成本。显存紧张时，省掉一次拆批的收益更大。** 两项收益有重叠，不能相加。三频谱只用于满足 $2U<q$ 等条件的 CUDA Goldilocks 加权 Edwards。四频谱也能借用建表空间。[公式与适用条件](../architecture/NTT.md#edwards-三频谱混合加点)

#### 固定批量的主循环

RTX 4060 Laptop，CUDA sm89，0.90.4。每行 5 组交错配对。表中是 `device_ms` 中位数，覆盖整批全部 NAF 列，排除初始化、建表、回读和归一化。吞吐增幅取每对时间比减一的中位数。所有配对的 save 逐字节相同。

| 梅森指数 | 长度 | w6 四→三，ms | 吞吐 | w8 四→三，ms | 吞吐 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12511 | 512 | 727.35 → 680.91 | +5.80% | 123.48 → 118.59 | +3.77% |
| 19937 | 1024 | 932.74 → 910.44 | +2.45% | — | — |
| 26597 | 1024 | 1034.39 → 1004.69 | +2.28% | 208.92 → 198.69 | +4.81% |
| 32003 | 1536 | 1139.72 → 1099.45 | +3.10% | — | — |
| 32749 | 1536 | — | — | 262.73 → 260.37 | +0.97% |
| 64553 | 2560 | — | — | 562.68 → 551.29 | +2.07% |
| 65521 | 3072 | 1724.00 → 1665.83 | +3.29% | 526.60 → 516.20 | +2.05% |

- **w6** 用 8 条曲线，B1=B2=10000，sigma 26～33。固定同一二进制和调优行，仅切换 `EDWARDS_MIXED_3`。逐对核对实际分派，其余内核参数一致。M26597 只满足加点界，测试配方省略不适用的 `EDWARDS_2XY_SHARED_INVERSE`。该行日志的系数上界随加点选择从单乘积界变为两倍。
- **w8** 用 32 条曲线，B1=B2=1200，sigma 26～57，GPU 建表。基线为已复用工作区的四频谱构建，CUDA 模块 SHA-256 前缀 `3640a20e`。最终构建为 `6adb94a5`，两者主程序均为 `60561310`。
- 两组配对均未观察到主循环退化。样本仅覆盖所列形状。M65521 在 3072 点可使用三频谱，在 2560 点只能用四频谱。不能仅凭位宽、B1 或窗口判定。32768 和 262144 点有专用四频谱 tile，尚无足够对照改变默认值。

#### 显存受限的整批任务

M64553，2560 点，w10，32 条，B1=B2=1200，sigma 26～57，`naf_memory_mb=510`。相同 RTX 4060 Laptop 上交错运行 5 对独立进程。关闭周期检查点、指数缓存、运行时调优和 Stage2 交接。每次排序后的 32 条 save 均相同。

| 指标 | 0.89.0 | 0.90.4 | 配对吞吐增幅 |
| --- | ---: | ---: | ---: |
| 实际发射 | 17 + 15 | 32 | — |
| 进程启动至退出，含建表和保存 | 1.847 s | 1.484 s | +24.89% |
| 各批设备主循环合计 | 691.72 ms | 539.87 ms | +28.13% |

这里的基线是本机留存的 0.89.0，主程序和 CUDA 模块 SHA-256 前缀为 `64129b67`、`5c119cbc`。结果包含版本差异、批量变化和公式收益。它不能代表相邻补丁的单项增幅。

证据在 `data/experiments/gpu_dict_0904/`。w6 见 `same1/12511_*`、`same2/`、`same3/` 和各自的 `power.csv`。w8 见 `final1.log`、`final1_*`，整批见 `finalq.jsonl`、`finalq*_*`。`nvidia-smi` 每 250 ms 采样，利用率至少 50% 时图形频率均为 1500 MHz，w6 三次采集的功耗范围为 5.87～15.39 W、4.80～24.12 W、4.36～16.39 W，w8 与整批合并采集为 8.55～23.03 W，见根目录 `power.csv`。采样范围包含启动和收尾。

### 原生 Edwards NAF 的参考数据流

以下按四频谱、首层乘积分别归约的路径计数。2XY 倍点用 X、Y、Z 的三份频谱生成 `X²、Y²、Z²、XY`，零列累计 7F+7I。非零列再计算 `T=E·H` 和混合加点，增加 8F+8I。三频谱路径将增量降至 7F+7I。两者都保存规范整数 X/Y/Z，完成后映射为 Edwards save 的 `(Z+Y)/(Z−Y)`。

参考探针以精确整数验证原生 Edwards 的 signed-window 公式、暂存 `(X,Y,Z)` 后的续算、最终 Montgomery x 坐标及 GCD。零列仅运行两层 HWCD 倍点，共 `4S+3M`。非零列先补算 `T=E·H`，随后从仿射字典取点。归一化后固定点 `Zq=1`，省去一个坐标乘法。加点输出仅保留 `X,Y,Z`，下一列倍点用不到旧 `T`，因此再省一个乘法。每个非零列增加 `8M`，含加点前的 `T`。`S`、`M` 分别为模平方和模乘。

四频谱路径的每个字典项存 `xq`、`yq`、`d·xq·yq`、`xq+yq` 四份频谱。设 `A=X·xq`、`B=Y·yq`、`C=T·d·xq·yq`，正数字用 `S=(X+Y)·(xq+yq)`，从 `S−A−B`、`Z−C`、`Z+C`、`B−A` 组合输出。负数字用 `S=(Y−X)·(xq+yq)`，改用 `B−A−S`、`Z+C`、`Z−C`、`B+A`。两种符号共用同一份字典频谱，符号处理留在模数域的加减层。

`F`、`I` 分别为单次前向和逆向变换。四频谱 2XY 主循环每列平均各需 `7+8ρ` 次，三频谱各需 `7+7ρ` 次，`ρ` 是非零列占比，长标量约为 `1/(w+1)`。当前 x-only 的松弛差值路径每位 `10F+10I`。下表按四频谱和 `B1=12000` 的真实标量计数。

| 窗口 | 非零列／总列 | 模平方与模乘合计／列 | 前向／列 | 逆向／列 |
|---:|---:|---:|---:|---:|
| 6 | 2479／17285 | 8.15 | 8.15 | 8.15 |
| 8 | 1908／17285 | 7.88 | 7.88 | 7.88 |
| 10 | 1576／17278 | 7.73 | 7.73 | 7.73 |
| 12 | 1334／17285 | 7.62 | 7.62 | 7.62 |

#### 奇数倍点字典与显存

驻留字典按 `8 × 频谱数 × NTT 长度 × 每曲线表项数 × 批量` 字节计算。GPU 建表上传 `x,y,d`，在设备端生成奇数倍点并建立分母树，主机对实际模数求根逆。设备端归一化后从前向后写入最终字典。只有无法[复用目标表](../architecture/NTT.md#字典与建表工作区复用)的临时区才另计显存。`naf_memory_mb` 限制字典，整个 NTT 还要通过总显存检查。

下表是 32 条曲线、w10 的字典显存，单位 MiB。每格为驻留频谱加额外工作区，不代表进程峰值。四频谱降到三频谱单独节省驻留区的 25%。

| 指数 / 长度 | 0.89.0 | 0.90.4 开发构建 | 合计降低 |
| --- | ---: | ---: | ---: |
| 32749 / 1536 | 384 + 128 | 288 + 0 | 43.8% |
| 64553 / 2560 | 640 + 252.25 | 480 + 0 | 46.2% |
| 65521 / 2560 | 640 + 256 | 640 + 0 | 28.6% |

RTX 4070 Ti，B1=B2=128，sigma 26～57，加权 GPU 建表，各一次，未采功耗。开发构建主程序和模块 SHA-256 前缀为 `60561310`、`7c1aa7b1`。基线同上。见 `data/experiments/gpu_dict_0904/capacity*{base,run}/log.txt`。CRT 20 的 M18959、768 点、8 条、w10 回归保留 48 MiB 四频谱和 384 KiB 生成器频谱，见 `crt-dictionary2/crt_20_dictionary_gpu/run.log`。

根积的 GCD 若为真因子，直接登记。若 GCD 等于整个模数，只回读异常曲线的叶节点逐项检查。仍无法分出真因子时，该曲线交给 x-only 重放。字典后端不进入检查点标识，检查点记录 NAF 列游标及规范整数点，续跑重新建表。若 GPU 临时缓冲超出字典或总显存预算，而字典频谱和基础缓冲仍能容纳，自动模式改由主机构建并保持原有发射曲线布局。

若基线每位平均耗时为 `t_binary`，原生 Edwards 的两种列分别为 `t_zero` 和 `t_add`，建表为 `T_dict`，则需满足 `L × [t_binary − ((1−ρ)t_zero + ρ t_add)] > T_dict` 才有整批收益。这里 `L` 为标量位数，忽略最高位的常数差。依赖层的 GPU 利用率和字典访存会改变实际交叉点。

`python tools/test/test_edwards_ntt_naf_reference.py` 在窗口 3／6／8／10／12 上核对 30 个普通末点、17 个末点 GCD 因子、3 个字典归一化因子和 5 个整模退化样本。字典归一化遇到整模 GCD 时逐项拆查，无法分离真因子则将该曲线交给 x-only。见 [原生 Edwards NAF 参考探针](../../tools/test/test_edwards_ntt_naf_reference.py)。

#### GMP 与 GPU 建表交叉点

下表给出相同输入下主机建表 → GPU 建表的整批 NAF 初始化中位数，单位为秒。B1=4096，起始 sigma 为 26。每个条件和后端在两卡各测三批，每批启动新进程，固定加权 NTT 长度、Graph 上限 16 和曲线数，轮换测试顺序。计时口径、时钟和工具链见 [窗口矩阵](#原生-edwards-ntt-窗口矩阵)。

| 输入 | 窗口 | 曲线数 | RTX 4070 Ti，秒 | RTX 4060 Laptop，秒 |
|---|---:|---:|---:|---:|
| M521 | 12 | 16 | 0.288 → 0.753 | 0.260 → 0.620 |
| M2003 | 12 | 16 | 0.540 → 0.737 | 0.498 → 0.638 |
| M2003 | 12 | 64 | 1.605 → 0.791 | 1.571 → 0.692 |
| M3001 | 12 | 64 | 2.877 → 0.707 | 2.825 → 0.738 |
| M4001 | 8 | 1 | 0.155 → 0.190 | 0.127 → 0.156 |
| M4001 | 8 | 32 | 0.298 → 0.204 | 0.273 → 0.244 |
| M24593 | 12 | 1 | 1.212 → 0.747 | 1.174 → 0.658 |
| M32749 | 12 | 4 | 7.468 → 0.744 | 7.644 → 0.713 |

窄模数或单曲线时，GMP 较短的整数模乘抵得过串行建表，GPU 则仍有变换和提交开销。并行曲线增加后，GPU 能把同一步的点运算摊到更多曲线上。22 个条件的强制 GPU 配对样本中，0.63.16 合并坐标搬运后，CUDA 字典阶段的耗时降幅中位数为 16.31%／15.49%。原始样本保存在 `data/experiments/stage1_ntt_naf_init_06316/paired/gpu{0,1}/`。

RTX 4070 Ti（285 W 功率上限），B1=128、sigma 从 26 起、加权变换、Graph=16。每后端三次新进程，交替测量整批 `stage1_ntt_naf_init` 墙钟，逐次比较保存点，二进制 SHA-256 前缀为 `88c3f7db7d17c211`。w10 单曲线在 p=16001 时 GMP/GPU 中位数为 144.630/145.163 ms，p=19997 为 201.431/144.935 ms，p=24593 为 350.738/148.347 ms。w6 单曲线在 p=16001 为 20.592/21.478 ms，p=19997 为 24.241/22.444 ms。w8 的 32 曲线在 p=4001 已为 137.904/58.939 ms。单曲线 w6、w10 的交叉区间约在 1.6 万至 2 万位之间，多曲线可以更早摊薄 GPU 提交开销。[生产对照](../../data/experiments/ntt_naf_setup_0722/cross.log) · [边界样本](../../data/experiments/ntt_naf_setup_0722/cross2.log)

默认 `auto` 在 p ≥ 32768 时让全部窗口优先 GPU，w6 及以上从 20000 位起优先 GPU，或在 p ≥ 4096 且至少 32 条时优先 GPU。对 w8 及以上的批量，达到以下任一条件也优先 GPU：p ≥ 6144 且至少 8 条，p ≥ 3500 且至少 32 条（w10–12 为至少 16 条），或 p ≥ 2000 且至少 64 条。其余形状使用 GMP。显式正整数门槛按 p 覆盖以上分档。GPU 工作区超过显存预算时仍可回退 GMP。[配置说明](../usage/STAGE1.md#cuda-全宽-ntt)

M65521 在 2560 点、w6、两条曲线时只需 2621440 字节，3 MB 可直接在 GPU 建表。w3、六条曲线的驻留频谱为 983040 字节，仍需 393216 字节独立工作区。1 MB 预算下，自动模式回退主机，强制 GPU 则拒绝。见 [原生 NAF 生产回归](../../tools/test/test_stage1_ntt_production.py)。

#### 两卡字典矩阵

同一 0.63.8 开发构建（CUDA 13.3.73、sm89、MSVC 19.51.36260、驱动 610.88）在 RTX 4070 Ti 与 RTX 4060 Laptop 上测量 x-only、2XY w6 和 2XY w8。每卡按 1／8／30 条曲线对照 GMP 和 GPU 字典。M4423／M16381 使用 B1=512，M65521／M262139 使用 B1=256。sigma 从 26 起，固定 weighted、Graph 上限 16，关闭指数缓存、周期检查点及 Stage2 交接。每格交替三批，取中位数。两卡采集有重叠。

建表时间为主机曲线准备和字典打包，加上设备字典阶段墙钟近似值。设备区间用 CUDA event 计量，包含上传、频谱生成及等待 GMP 根逆的时间，日志中的根逆耗时为该区间的子项。主循环时间单独取 CUDA event，冷进程吞吐为批量除以从进程创建到正常退出的墙钟。显存取运行记录的显式分配和观测增量中的较大值。

30 条曲线批次的建表中位数如下。表中的 GMP 路径也在 GPU 生成字典频谱。

| 指数 | 4070 Ti w6，秒 | 4070 Ti w8，秒 | 4060 Laptop w6，秒 | 4060 Laptop w8，秒 |
|---:|---:|---:|---:|---:|
| 4423 | 0.050 → 0.026 | 0.153 → 0.058 | 0.049 → 0.026 | 0.150 → 0.056 |
| 16381 | 0.335 → 0.110 | 1.072 → 0.140 | 0.334 → 0.110 | 1.064 → 0.144 |
| 65521 | 2.399 → 0.564 | 10.673 → 0.600 | 2.376 → 0.566 | 10.732 → 0.626 |
| 262139 | 17.437 → 2.188 | 63.470 → 2.324 | 18.175 → 2.320 | 62.887 → 2.671 |

两卡在 65521／262139 位的全部窗口和批量中，GPU 的字典阶段均较短。M262139 的 30 条 w8 约快 27.3／23.5 倍，各批的 GMP 根逆约 0.31 秒。冷进程吞吐由 0.46／0.46 提高到 7.29／6.96 曲线／秒，x-only 为 8.43／7.73 曲线／秒。该条件的主循环分别从 x-only 的 220／830 ms 缩短到 w8 的 176／641 ms。字典构建期间的显存峰值估计由 1026 MiB 增至 1260 MiB，临时缓冲在进入主循环前释放。4423／16381 位的小批量有 GPU 建表退化。

![Edwards NTT 两卡字典构建时间对比](attachments/stage1-edwards-ntt-dictionary-log.png)

![Edwards NTT 两卡冷进程吞吐，线性坐标](attachments/stage1-edwards-ntt-throughput-linear.png)

![Edwards NTT 两卡冷进程吞吐，对数坐标](attachments/stage1-edwards-ntt-throughput-log.png)

360 个批次共校验 4680 条保存记录。两种窗口和字典后端均与 x-only 逐条一致，两卡间的 180 对存档也逐条一致。GPU 利用率至少 50% 的遥测中，4070 Ti 为 2610 MHz、16.82–68.79 W（18 点），4060 Laptop 为 1500 MHz、8.21–32.95 W（81 点）。

M262139、30 条另测 B1=4096，按相同配置在每卡交替跑 x-only、GPU 字典 w6 和 w8 各两批。4070 Ti 的冷进程墙钟依次为 6.53／6.23／6.36 秒，w6 较 x-only 吞吐高 4.85%。4060 Laptop 为 16.58／14.51／14.19 秒，w8 吞吐高 16.85%。w8 的主循环分别缩短 18.30% 和 21.36%。12 批末点全部与各卡 x-only 一致，补测未单独记录遥测。见 `data/experiments/edwards_ntt_2xy/dictionary-b1-4096/`。

GPU1 正确性覆盖 w2、w6、w8，linear／weighted 及 radix-5。M55 建表得到因子 881，M65 末点得到 31，M35 的 x-only 重放确认恒等结果。M4253、B1=4096、四曲线在第 130 列停止，改用 weighted 续算后与完整运行的末点和 Stage2 交接一致，错误窗口及 x-only 恢复被拒绝。证据见 `data/experiments/edwards_ntt_2xy/gpu-dictionary-check-final/`。

原始日志、存档、汇总及遥测位于 `data/experiments/edwards_ntt_2xy/dictionary-matrix-final/`。复测用 [字典矩阵采集器](../../tools/bench/bench_stage1_ntt_dictionary.py)，指定 `--exe` 与 `--output`。汇总目录传入 [绘图工具](../../tools/bench/plot_stage1_ntt_dictionary.py) 的 `--input`。

## 加权循环卷积

`ntt_convolution = "weighted"` 复用同一个 Goldilocks 域和点公式。对于受支持的长度 `L`，整数的第 j 个 digit 从 `e_j=ceil(p·j/L)` 位开始。域内取 `ρ^L=2^p`，打包时乘权 `2^e_j/ρ^j`。当 `i+j=k+mL`，循环卷积逆权重后的指数差为 `e_i+e_j−e_k−mp`，取值为 0 或 1。因此在无符号 digit 下，以 `2L·(2^ceil(p/L)−1)^2 < Q` 保证每个整数系数可由一个域余数精确恢复。

每个块将所需的系数逆权重后暂存在共享内存，并按原位偏移汇入 32 位 limb。利用 `2^p≡1` 汇入越过模数位宽的部分。先转移多位进位，再归一化窄顶 limb 并回卷，最后复用一位进位扫描。对最短的模数，64 位系数可能跨越两次边界，汇入时覆盖对应的三个区间。保存点和检查点的 X/Z 仍为规范整数。实现见 [权重与系数汇入](../../src/cuda/stage1/ntt/weighted.cuh)。

0.59.3 在 RTX 4060 Laptop GPU1（CUDA 13.3 / sm89，驱动 610.88）使用两种后端的自动档对测。输入为完整梅森模数、PARAM0、LCM、sigma 从 11 起。每条件交替运行三次，取设备 event 中位数。计时含阶梯和提交间隔，排除曲线与指数准备、Graph 构建、末点回读和结果发布。B1=256 的设备活跃样本均为 1500 MHz、7.48–18.72 W、64–70 °C，未调频或设定功耗上限。

| 位宽 | 线性 → 加权长度 | 1 条 ms | 4 条 ms | 8 条 ms |
|---:|---:|---:|---:|---:|
| 4003 | 512 → 256 | 21.27 → 21.93 | 22.55 → 22.73 | 25.47 → 24.48 |
| 8191 | 1024 → 512 | 25.27 → 23.80 | 27.48 → 24.89 | 33.92 → 27.59 |
| 16001 | 2048 → 1024 | 33.79 → 28.07 | 40.24 → 29.67 | 53.63 → 35.22 |
| 32749 | 4096 → 2048 | 49.43 → 37.27 | 68.37 → 40.30 | 95.69 → 52.53 |
| 65521 | 8192 → 4096 | 77.79 → 58.52 | 125.04 → 66.07 | 187.39 → 91.37 |
| 131071 | 16384 → 8192 | 143.64 → 84.62 | 262.45 → 115.22 | 418.27 → 176.01 |

在 B1=4096 的 32749、65521 位各 1、4 条曲线复测中，加权后端的设备耗时降低 13.5–39.4%。该组活跃样本为 1500 MHz、10.52–20.56 W、66–69 °C。加权后端在 4003 位的单曲线和四曲线分别慢约 3.1% 和 0.8%。原始记录在 `data/experiments/stage1_ntt_weighted_0593/`，复测使用 [compare_stage1_ntt.py](../../tools/bench/compare_stage1_ntt.py)。

在相同 GPU1、输入和计时口径下，0.59.5 的共享内存归约融合相对 0.59.4 加权后端，在 B1=256 的 18 条件全部缩短设备耗时，改善中位数 2.07%，范围 0.98–3.43%。B1=4096 的四条件改善 0.94–2.67%。另将 9689 位输入显式设为 8192 点以覆盖密集 1–2 bit digit，B1=20 时 1／4 条曲线分别改善 6.08%／15.73%。0.59.5 的加权后端与 0.59.1 的线性后端直接交替对测时，131071 位、B1=256、八曲线从 435.55 ms 降到 171.73 ms。样本和功耗见 [开发记录](../development/STAGE1_NTT_OPTIMIZATION_DRAFT.md#0595-融合加权系数归约)。

### 短加权长度的初测

M65521／2560 点按实际分布的 25／26 位 digit 计数，最坏系数约为 $0.742432q$，统一使用最大 digit 的估计约为 $1.25q$。两臂均用 0.63.13 的同一开发构建、GPU1 RTX 4060 Laptop、CUDA 13.3.73／sm89、驱动 610.88、w8、Graph 上限 16、sigma 从 26 起、GPU 建表。各格交错测三对。两组采样中 GPU 利用率至少 50% 的 92 点均为 1500 MHz，功耗为 2.97–40.17 W。

| 指数 | 长度 | B1 | 曲线数 | 主循环，ms／批 | 主循环变化 | 进程墙钟，s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65521 | 4096 → 2560 | 512 | 1 | 92.362 → 72.479 | −21.53% | 0.392 → 0.358 |
| 65521 | 4096 → 2560 | 512 | 30 | 298.791 → 235.274 | −21.26% | 1.230 → 1.148 |
| 65521 | 4096 → 2560 | 4096 | 1 | 728.160 → 572.831 | −21.33% | 1.004 → 0.839 |
| 65521 | 4096 → 2560 | 4096 | 30 | 2372.129 → 1869.217 | −21.20% | 3.293 → 2.804 |
| 128509 | 8192 → 5120 | 512 | 1 | 117.202 → 77.768 | −33.65% | 0.451 → 0.397 |
| 128509 | 8192 → 5120 | 512 | 30 | 670.375 → 461.699 | −31.13% | 2.355 → 2.102 |
| 248021 | 16384 → 10240 | 512 | 1 | 133.825 → 94.881 | −29.10% | 0.507 → 0.455 |
| 248021 | 16384 → 10240 | 512 | 30 | 1315.729 → 902.729 | −31.39% | 4.694 → 4.191 |

主循环按 CUDA event 计时，排除准备、GPU 建表、回读和发布。进程墙钟包含这些阶段。短形状采用 radix-5 PFA，部分条件也改用已有的分段或融合归约，因此表中是整套形状的收益。48 批的保存点逐条一致。M65521 的 GMP 平方、主机字典直接提交和 GPU 字典 Graph、从线性到 2560 点加权的断点续跑均通过。2560 点通过 Compute Sanitizer 的 `memcheck` 和 `synccheck`。原始记录位于 `data/experiments/stage1_ntt_weighted_bound_06312/`。 [准入与回放](../usage/STAGE1.md#cuda-全宽-ntt) · [逐槽上界](../development/GPU_NTT_NEXT_OPTIMIZATION_DRAFT.md#3-先算能缩多少长度再换算术后端)

### 双卡加权自动选长矩阵

0.63.13 在 GPU0 RTX 4070 Ti 与 GPU1 RTX 4060 Laptop 并行跑同一矩阵。沿用 61–262139 位的 26 个基准指数，补 M128509 和 M248021。均用 B1=512、原生 Edwards 2XY、w8、Graph 上限 16、起始 sigma 26、1／30 条曲线。测试固定 `ntt_convolution = "weighted"`。24 个同长度指数每格运行三次共同计划，另外四个指数在同一二进制上交替对照显式保守长度和自动选出的长度，各三次。共有 384 批、112 个设备／输入／批量组合，保存点、因子和曲线状态逐条相符，包括跨卡对照。活跃遥测按利用率至少 50% 取样，4070 Ti 为 2610 MHz、29.75–105.26 W（16 点），4060 Laptop 为 1500 MHz、3.93–40.84 W（82 点）。

![双卡 Stage1 Edwards 加权 NTT 全位宽矩阵](attachments/stage1-ntt-weighted-two-gpu.png)

图中的圆点为自动长度，方框为四个变更指数的保守长度。单位为主循环 CUDA event 时间除以 NAF 列数及实际活跃曲线数，排除准备、建表、回读和发布。下表为批次主循环耗时减幅，两列数据分别对应 1 条和 30 条曲线。

| 指数 | NTT 长度 | 新最大 bpw | 4070 Ti，1／30 条 | 4060 Laptop，1／30 条 |
| ---: | ---: | ---: | ---: | ---: |
| 7001 | 512 → 256 | 28 | 4.0%／5.6% | 5.0%／18.6% |
| 65521 | 4096 → 2560 | 26 | 6.7%／5.9% | 20.3%／21.4% |
| 128509 | 8192 → 5120 | 26 | 30.3%／27.1% | 32.0%／31.0% |
| 248021 | 16384 → 10240 | 25 | 24.6%／28.0% | 29.0%／31.4% |

两卡的自动分派一致。用 B1=20、单曲线逐条检查以下限界。强制不合格短档均被拒绝且未生成 save，令 `ntt_length = 0` 后，两卡均跳过短档并得到与显式保守长度相同的保存点。每档还测了靠近界内的一个指数。

| 界内指数 | 短长度 | 界内 $U/q$ | 越界指数 | 越界 $U/q$ | 越界时选长／最大 bpw |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 66047 | 2560 | 0.999268 | 66067 | 1.009033 | 4096／17 |
| 129533 | 5120 | 0.999145 | 129539 | 1.000610 | 8192／16 |
| 253951 | 10240 | 0.999817 | 253969 | 1.002014 | 16384／16 |

M262139 强制 10240 点也被拒绝（$U/q=2.997314$），自动选 16384 点。M65521 的 2560 点要求最大 26 bpw，配置上限 25 时自动回到 4096 点，允许 26 时选 2560 点。指定 10 层 tile 也选 4096 点，因为 2560 点中的二次幂子变换只有 9 层。两卡另对 32 和 262144 位支持端点做 GMP 平方对拍，分别用 2 和 16384 点，均通过。矩阵、逐次日志和回退记录在 `data/experiments/stage1_ntt_weighted_matrix_06313/matrix-final/`，逐项报告为 `data/benchmarks/stage1_ntt_weighted_matrix_06313/matrix.csv`。 [系数与进位合同](../architecture/NTT.md#stage1-加权卷积的无符号系数界)

### 原生 Edwards 延迟进位

0.63.14 与 0.63.13 固定同一加权计划对照。使用完整梅森模数、原生 Edwards 2XY、NAF w8、Graph 上限 16 和起始 sigma 26。两卡均为 CUDA 13.3.73／sm89、驱动 610.88。每格三对交替运行并取主循环 CUDA event 中位数，排除字典、Graph 准备及回读。两卡合计 256 批，包含延长 B1、额外复测和 A/A 对照。同一输入的存档点和曲线状态逐条一致。整卡利用率至少 50% 的样本中，4070 Ti 为 2610 MHz、24.79–209.80 W（184 点），4060 Laptop 为 1500 MHz、6.65–40.22 W（343 点）。

表中为批次主循环耗时减幅，正值表示吞吐提高。每格依次给出 B1=512 和 B1=4096。

| 指数／NTT 长度 | 活跃曲线 | 4070 Ti | 4060 Laptop |
| --- | ---: | ---: | ---: |
| 65521／2560 | 1 | 7.56%／5.25% | 8.51%／6.57% |
| 106531／5120 | 1 | 7.59%／6.34% | 4.83%／5.64% |
| 106531／5120 | 8 | 7.79%／7.24% | 3.73%／3.86% |
| 106531／5120 | 30 | 3.44%／4.17% | 1.13%／1.15% |
| 225287／10240 | 1 | 6.51%／7.67% | 4.91%／8.59% |
| 225287／10240 | 30 | 3.00%／1.97% | 1.01%／1.02% |
| 262139／16384 | 1 | 1.46%／3.58% | 1.62%／2.18% |

4070 Ti 的 M106531 长测初轮波动较大，表中对应 1／30 曲线的长测值取五对复测。初轮单曲线样本约 522–861 ms，A/A 两组中位数也相差 1.36%。较短的 512 点对照、2560 点的 30 曲线和 16384 点的 30 曲线均沿用原数据流。原始记录在 `data/experiments/stage1_ntt_edwards_deferred_carry_06314/`。 [进位和打包方式](../architecture/NTT.md#写回与下一批打包)

GPU1 对 M106531／5120 点的 747 列各采一条 Nsight Systems 2026.1.3 轨迹。1／30 曲线的进位写回都从 3403 次降至 2490 次。30 曲线的写回累计耗时从 39.96 ms 降到 31.55 ms，pack 从 46.18 ms 增到 49.72 ms。轨迹用于归因，表中收益取独立的无剖析对测。M65521 单曲线直接提交及 M106531 八曲线 Graph 均通过 `memcheck` 和 `synccheck`。M65521 在第 130／5929 列停止，使用 2560 点延迟进位计划续算，与完整运行的存档一致，Stage2 交接通过。Montgomery PARAM0 的加权与线性样例也分别完成存档对照。

### 原生 Edwards 2XY 第一层频域融合

两张卡同时对照 0.63.14 和 0.63.15。两版使用同一完整梅森模数、固定 weighted 长度、Edwards 2XY NAF w8、Graph 上限 16 和起始 sigma 26。每格两版各三次交替运行，取主循环 CUDA event 中位数，排除准备、字典、Graph 构建、末点回读和发布。环境为 CUDA 13.3.73／sm89、驱动 610.88。

以下为 B1=512 的主循环耗时减幅。同一单元格依曲线数顺序列出，各次运行的存档点和曲线状态逐条一致。

| 指数／NTT 长度 | 曲线数 | RTX 4070 Ti | RTX 4060 Laptop |
| --- | --- | ---: | ---: |
| 4003／256 | 1／30 | 3.68%／7.21% | 10.74%／8.53% |
| 8191／512 | 1／30／128 | 6.71%／6.25%／7.58% | 9.68%／6.78%／6.26% |
| 58631／2560 | 1／30 | 10.57%／6.67% | 9.10%／7.77% |
| 106531／5120 | 1／8／30／128 | 9.86%／9.89%／9.11%／8.58% | 11.39%／9.99%／8.86%／8.68% |
| 225287／10240 | 1／30 | 12.11%／8.30% | 11.54%／8.55% |
| 262139／16384 | 1／30 | 11.18%／5.19% | 8.03%／5.72% |

同为 2560 点，M63487 的 $4U/q=0.999268$，仍可启用，两卡单曲线分别缩短 12.27% 和 12.01%。M63493 的 $4U/q=1.002197$，M65521 的 $4U/q=2.969726$，两卡均保持原长度并回退到分别归约。三个未启用融合的对照格主循环差值在 −1.27% 至 +1.68% 之间。 [系数界和偏置](../architecture/NTT.md#edwards-2xy-第一层频域融合)

B1=4096 在每卡复验八个条件。5120 点的 30／128 曲线批次在 4070 Ti 缩短 9.42%／8.44%，在 4060 Laptop 缩短 8.93%／8.69%。16384 点 30 曲线分别缩短 5.06%／5.71%。256 点 30 曲线的 4070 Ti 初测只减少 1.45%，五对复测减少 6.19%。在 5120 点 128 曲线条件下，包含启动、建表和发布的进程墙钟在两卡分别由 10.287 s 降至 10.027 s、由 20.826 s 降至 19.676 s。

合计 334 批。两卡的对应样本存档逐字节一致。整卡利用率至少 50% 的样本中，4070 Ti 为 2610 MHz、29.51–246.42 W（222 点），4060 Laptop 为 1500 MHz、3.78–45.85 W（782 点）。在 4070 Ti 上，M63487 直接提交和 M106531 八曲线 Graph 通过 `memcheck` 与 `synccheck`。生产回归还在 M63487 的第 130／5929 列停止，切到 2560 点的融合计划续算，存档与完整运行一致并完成 Stage2 交接。明细、长测及工具日志位于 `data/experiments/stage1_ntt_edwards_2xy_frequency_06315/`。

#### 逆变换读入时组合倍点频谱

沿用 0.63.17 的 Stage1 主程序对象，在同一实验程序中比较独立频域组合和逆变换直接读入。两侧固定完整梅森模数、weighted 长度、Graph16、原生 Edwards NAF w8 和起始 sigma 26。标为「补测」的档位各测三对，其余各五对，交替先后顺序。表中减幅取每对主循环 CUDA event 相对减幅的中位数，正数表示直接读入更快。该区间排除曲线构造、NAF 和字典准备、结果回读及发布。

| 指数／NTT 长度 | 曲线数 | B1 | 批次组 | RTX 4070 Ti | RTX 4060 Laptop |
| --- | ---: | ---: | --- | ---: | ---: |
| M2003／128 | 128 | 16384 | 补测 | 5.90% | 1.74% |
| M4003／256 | 1 | 8192 | 补测 | 9.78% | 9.08% |
| M4003／256 | 30 | 16384 | 补测 | 8.49% | 6.03% |
| M4003／256 | 128 | 24576 | 主测 | 6.71% | 1.65% |
| M8191／512 | 1 | 8192 | 补测 | 10.40% | 6.92% |
| M8191／512 | 30 | 16384 | 主测 | 9.35% | 2.16% |
| M8191／512 | 64 | 16384 | 补测 | 6.56% | 2.34% |
| M8191／512 | 128 | 16384 | 主测 | 6.05% | 0.45% |
| M106531／5120 | 30 | 4096 | 主测 | 0.87% | −0.70% |
| M262139／16384 | 1 | 4096 | 主测 | 2.09% | −0.75% |
| M262139／16384 | 30 | 2048 | 主测 | −0.12% | −0.94% |
| M65521／2560，超出组合界 | 30 | 1024 | 主测 | −0.34% | 0.22% |

0.63.19 在 256 和 512 点的单 tile 加权计划中使用直接读入。512 点 128 曲线在 4060 Laptop 上的差异接近采样波动。宽档继续使用独立频域组合，超出 $4U<q$ 的 M65521／2560 对照继续用整数加减。所有 200 批均核对同条件的存档校验值、末点、因子和状态。CUDA 13.3.73／sm89、MSVC 14.51.36231、驱动 610.88。GPU 利用率至少 50% 时，4070 Ti 为 2610 MHz、28.13–238.92 W（307 点），4060 Laptop 为 1500 MHz、2.92–40.91 W（704 点）。原始日志、编译输出和汇总在 `data/experiments/stage1_next_optimization/` 的 `frequency_ab/` 和 `frequency_narrow/`。[数据流及系数界](../architecture/NTT.md#edwards-2xy-第一层频域融合)

##### 128 点的逆向线程块

0.63.20 将直接读入扩展到 128 点的单 tile 加权计划。用基于 0.63.19 的同一 sm89 实验程序跑四组，分别开关直接读入和 32 线程 CTA。固定 weighted 128、w8、Graph16、起始 sigma 26，每格每组运行三批并轮换顺序。下表是相对 64 线程、独立组合基线的配对主循环 CUDA event 减幅的中位数，正数表示更快。计时排除曲线和字典准备、结果回读及发布。

| 指数 | 曲线数 | B1 | 4070 Ti 直接读入 | 4060 Laptop 直接读入 | 4070 Ti 仅改 32 线程 | 4060 Laptop 仅改 32 线程 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2003 | 1 | 8192 | 6.59% | 5.62% | −3.03% | −6.01% |
| M2003 | 30 | 16384 | 7.89% | 6.03% | −1.79% | −4.80% |
| M2003 | 128 | 16384 | 8.09% | 2.80% | −1.73% | −1.22% |
| M1279 | 30 | 16384 | 5.54% | 7.09% | −1.34% | −3.69% |
| M1279 | 128 | 16384 | 10.05% | 1.78% | 0.83% | −1.09% |
| M2539 | 30 | 16384 | 6.67% | 6.30% | −1.67% | −4.03% |
| M2539 | 128 | 16384 | 8.54% | 1.84% | −0.06% | −2.92% |

生产使用 64 线程。直接读入与 32 线程叠加后，4060 Laptop 有两格慢于基线。168 批的 sigma、因子、状态、保存点和校验值在组间一致。实验用 CUDA 13.3.73、MSVC 14.51.36231、驱动 610.88。整卡利用率至少 50% 时，4070 Ti 为 2610 MHz、37.37–70.37 W（218 点），4060 Laptop 为 1500 MHz、3.93–19.63 W（339 点）。日志与汇总在 `data/experiments/stage1_tile_and_spans/ab/gpu{0,1}/short/`。

用独立构建的 0.63.19 与 0.63.20 在 4060 Laptop 上复测 M2003，沿用全位宽矩阵的 128 条曲线、B1=40960、w12 和 128 点计划。三对样本的主循环配对减幅中位数为 3.26%，两侧的主循环中位数分别为 4.697 s 和 4.544 s。保存点、因子及状态一致。两卡另外用 B1=20、sigma 26 验证 M3433 启用 128 点读入融合，M3457 在同长度自动回退。两种分派的保存点都与整数参考一致。复测明细和遥测在 `data/experiments/stage1_tile_and_spans/production_ab/gpu1/`。

### 原生 Edwards NTT 窗口矩阵

0.63.16 在 RTX 4070 Ti 与 RTX 4060 Laptop 上测试 29 个完整梅森模数，覆盖 61–262139 位。每个指数固定加权 NTT 长度、Graph 上限 16 及 8–64 条请求批量，建表后端按当前规则自动选择。B1=4096，起始 sigma 为 26。每个窗口测三批并轮换次序。

B1=4096 时，w8、w10、w12 分别执行 5931、5926、5923 列，非零列为 657、539、458。非零列少了约 18% 和 30%，减少了字典加点和对应的直接提交。零列仍由 Graph 批量执行。三种窗口的字典项数分别为 64、256、1024，构建成本和驻留显存随表项增长。见 [字典显存公式](#奇数倍点字典与显存)。

图的上半部分比较同一 GPU 发射曲线数下，w10／w12 相对 w8 的主循环耗时降幅，取 CUDA event 中位数。M251 的三个窗口分别发射 63／61／55 条，增益图略去这一档，初始化和内存图保留。下半部分给出整批 **NAF 初始化时间**，单位为秒。计时始于已构造 Stage1 标量、进入 NAF 编码准备前，止于 Graph 上传及初始化 stream 同步完成。指数生成、进程启动、主循环、结果回读和存档发布均在区间之外。GPU 字典阶段和其中的 GMP 根逆是子区间。

原始数据将初始化墙钟拆成五项。`encoding_seconds` 包含共享的打包 NAF 准备与展开。`curve_setup_seconds` 是按 sigma 构造曲线和基点。`host_points_seconds` 是 GMP 奇数倍点及归一化。`device_dictionary_seconds` 是设备字典阶段的墙钟，含上传、生成频谱及 GPU 建表所需的根逆往返。`other_seconds` 含显存准入、NTT 选型、缓冲初始化和 Graph 准备。五项相加为初始化时间。`root_inverse_seconds` 是设备字典阶段的子项。主机字典曲线数与设备曲线槽位分别记录，同一条曲线可在两个阶段计数。建表模型使用每曲线的字典项数，主循环模型使用 NAF 总列数与非零列数。

![原生 Edwards NTT 的窗口收益与 NAF 初始化时间](attachments/stage1-edwards-ntt-naf-init-06316.png)

在两卡各 28 个可比位宽上，w10、w12 主循环均快于 w8。4070 Ti 的降幅中位数分别是 **8.81%／15.52%**，4060 Laptop 是 **5.52%／9.61%**。

三个窗口在相同的 22 档使用 GPU，另 7 档用主机。后端切换出现在 M1279 和 M2003 之间，两档都请求 64 条曲线。w12 的 NAF 初始化在 4070 Ti 从 0.976 秒降到 0.741 秒，4060 Laptop 从 0.956 秒降到 0.728 秒。旧图 16K–64K 区间的下降来自原有的 32768 位建表阈值。新矩阵中的 M16319、M32749 和 M58631 都使用 GPU 建表。

以 4070 Ti 的 M2003／w12 初始化中位数对应的样本为例，编码占 0.000084 秒，曲线准备占 0.013266 秒，设备字典阶段占 0.559008 秒，其余准备占 0.168744 秒。主机路径的 M1279／w12 则花了 0.753032 秒在 GMP 构点，另用 0.032136 秒上传并生成频谱。将编码和字典拆开，可在相同 $B_1$ 与窗口下直接比较两种字典的成本。

每个位宽的三根柱依次为 w8、w10、w12，横轴同时标出请求曲线数。柱内分为按曲线存储的驻留频谱、GPU 建表临时缓冲、主机仿射表或种子，以及批内共享的主机 NAF 编码。$B_1=4096$ 时打包和展开的编码合计约 13.0 KiB，与指数、sigma 和曲线数无关。堆叠表示各缓冲的逻辑容量，涵盖主机 RAM、设备 VRAM 及只在建表期间存在的缓冲。进程峰值显存另见原始日志。

例如 M262139 的 8 条曲线使用 16384 点。w8／w10／w12 的常驻频谱分别为 256／1024／4096 MiB，建表临时显存为 64／256／1024 MiB。每加两位窗口，两项均增至四倍，每批共享的 NAF 编码仍约 13.0 KiB。

![完整位宽矩阵的 Edwards NTT NAF 内存分项](attachments/stage1-edwards-ntt-naf-memory-06316.png)

M16319 在 w10、w12 下会在归一化阶段提前发现因子。两窗口在 0.63.16 使用 GPU 建表，字典阶段命中的曲线仍占其原发射槽位。此前主机建表在发射前剔除这些曲线，因此旧矩阵的主循环曲线数和摊销口径不同。见 [M16319 的输入及逐项复算](../architecture/NAF.md#m16319-在字典归一化时检出因子)。

共采集 522 批，两卡的 261 对存档逐字节一致，新旧矩阵的 522 对同条件存档也逐字节一致。构建使用 CUDA 13.3.73／sm89、MSVC 14.51.36231、驱动 610.88。整卡利用率至少 50% 的遥测中，4070 Ti 为 2610 MHz、33.13–138.79 W（296 点），4060 Laptop 为 1500 MHz、9.20–29.33 W（673 点）。逐批日志、遥测和存档保存在 `data/experiments/stage1_ntt_naf_init_06316/matrix/gpu{0,1}/`，按秒记录的 522 行数据在 `matrix/samples.csv`。绘图时将 `matrix` 目录传给 [窗口矩阵绘图脚本](../../tools/bench/plot_stage1_ntt_windows.py)。

0.63.15 的补测可用于观察长 B1 和生产批量的主循环趋势。M4001 用 256 点、128 曲线、B1=10000 和起始 sigma 20260922，每种方案每卡测三批。4070 Ti 的 w12 主循环比 x-only 快 **5.30%**，w10 慢 **2.99%**。4060 Laptop 的 w12 相对 w8 省 **7.29%**。

长 B1 复测每窗口在每卡各测两批。M65521 用 2560 点、16 曲线和 B1=65536。相对 w8，w10 在 4070 Ti 和 4060 Laptop 的冷进程耗时分别降低 **4.70%／2.76%**，w12 分别降低 **2.73%／1.39%**。w12 的主循环更短，w10 较少的建表时间使它在此 B1 下整批更快。

M262139 用 16384 点、B1=8192。30 曲线的 w10 主循环在两卡缩短 **2.84%／2.46%**。按实测 8 曲线显存线性估算，w12 跑 30 条需要约 18.8 GiB，超过两卡容量。将 w12 降到两卡都可运行的 8 条后，主循环按曲线摊销比 30 条的 w8 慢 **55.74%／9.42%**。

### 主机曲线构造与线程数

0.63.17 用 RTX 4060 Laptop 固定上一矩阵的 Edwards 计划、B1、sigma 和批量，交替测 0.63.16 与 0.63.17 的主机构造。每格三批，表中为中位数，单位为整批秒数。旧版为串行。新版计时包括排序、分工与写回。测量止于主机曲线及基点就绪，字典和 GPU 主循环另计。构建使用 CUDA 13.3.73／sm89、MSVC 14.51.36231、驱动 610.88；本项比较未单独采样 CPU 时钟及功耗。

| 输入 | 曲线数 | NAF 窗口 | 0.63.16 | 0.63.17 单线程 | 2 线程 | 4 线程 | 8 线程 | 自动 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4001 | 128 | 12 | 0.156 | 0.060 | 0.031 | 0.017 | 0.013 | 0.060（1） |
| M16319 | 128 | 12 | 1.331 | 0.305 | 0.163 | 0.084 | 0.059 | 0.091（4） |
| M65521 | 128 | 10 | 10.801 | 2.288 | 1.177 | 0.643 | 0.394 | 0.640（4） |
| M262139 | 30 | 10 | 12.381 | 4.155 | 2.065 | 1.203 | 0.787 | 1.224（4） |

每个输入的曲线结果在旧版和新版各线程档间逐条一致。另用 CPU 探针对拍非连续 53 位 sigma。在 M65521、48 曲线下，旧构造一批为 8.105 秒，新版单线程、4 线程、8 线程各三批的中位数为 2.485、0.671、0.416 秒。该条件检验了前缀复用机会较少的情形。原始版本对照在 `data/experiments/stage1_setup_06317/setup-comparison/`，CPU 探针在同级 `cpu_profile/`。见 [初始化流程与分段计时](../architecture/STAGE1.md#cuda-edwards-ntt-主机曲线初始化)。

#### 参数映射的批量求逆

将四次模逆合为一次，并把 $d$ 与 $1-d$ 的单位性检查并入乘积。用 Ryzen AI 9 HX 370 的逻辑 CPU 2 固定单核，对照 0.63.17 原构造和采用同一求逆策略的离线原型。连续 sigma 从 20260922 起，非连续组用同值作固定随机数种子。两侧均开启 sigma 前缀复用和适用的梅森折叠，计时从批次构造到导出 Montgomery 初值和 Edwards 字典种子，排除指数、建表和 GPU 计算。每格三对交替运行，单位为整批秒数。减幅取配对中位数。编译用 MSVC 14.51 `/O2` 和 GMP 6.3.0，CPU 频率及功耗未单独采样。

| 输入 | sigma | 曲线数 | 0.63.17 | 批量求逆原型 | 耗时减少 |
| --- | --- | ---: | ---: | ---: | ---: |
| M4001 | 连续 | 128 | 0.0775 | 0.0645 | 17.41% |
| M16319 | 连续 | 120 | 0.3723 | 0.2754 | 26.04% |
| M65521 | 连续 | 120 | 3.0484 | 2.2049 | 27.84% |
| M262139 | 连续 | 30 | 5.4244 | 3.7798 | 30.32% |
| M65521 | 非连续 53 位 | 16 | 1.4139 | 1.1821 | 10.43% |

原型的 5,148 个小模数样本中有 551 个乘积不可逆，逐项回退后全部与原构造一致。随后用 0.63.19 的实现对拍 5,176 个小模数、宽模数及边界 sigma 样本，状态、因子和导出坐标均一致。原始数据在 `data/experiments/stage1_next_optimization/host_inverses/`。[批量求逆与异常顺序](../architecture/STAGE1.md#cuda-edwards-ntt-主机曲线初始化)

#### 固定生产计划复测

在 RTX 4060 Laptop 上，用 0.63.17 阶梯 B1 矩阵的固定计划和同一批连续 sigma（从 20260922 起）交替复测 0.63.17 和 0.63.19。每档三对，共 24 批，存档逐条一致。主机构造列为 `stage1_ntt_edwards_setup` 的整批时间中位数，GPU 列为 `stage1_ntt_timing.device_ms` 的配对减幅中位数。0.63.19 验证构建只编入 512 位 CGBN 档，测量均走全宽 NTT。进程墙钟另留在原始数据里。

| 输入 | NTT 长度／曲线数／窗口 | B1 | 主机线程 | 构造时间，ms | 构造减幅 | GPU 主循环减幅 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4001 | 256／128／w12 | 32768 | 1 | 78.43 → 64.97 | 17.28% | 1.38% |
| M8191 | 512／128／w12 | 16384 | 4 | 58.88 → 50.25 | 15.16% | 0.25% |
| M65521 | 2560／128／w10 | 3072 | 4 | 782.17 → 585.51 | 25.14% | 0.00% |
| M262139 | 16384／30／w10 | 2048 | 4 | 1478.26 → 1074.87 | 27.75% | −0.02% |

CUDA 13.3.73／sm89、MSVC 14.51.36231、驱动 610.88。GPU 利用率至少 50% 的 392 个遥测点均为 1500 MHz，板功耗为 3.16–40.50 W。两张卡均通过 0.63.19 的生产回归，包括 512 点 Graph 与直接提交的末点一致性、同输入 1024 点参考、独立整数对拍、非安全长度拒绝、字典预算回退、检查点续算和 Stage2 交接。正式样本在 `data/experiments/stage1_next_optimization/production_ab/`，回归日志在同级 `production_final_gpu{0,1}/`。[生产回归脚本](../../tools/test/test_stage1_ntt_production.py)

### 阶梯 B1 的主循环计时

先固定曲线、sigma、批量、NAF 窗口及完整 NTT 计划。由短测的主循环中位数 $t_s$ 和输入 $B_{1,s}$，估算 $B_1^*=5\,\mathrm{s}\cdot B_{1,s}/t_s$。在 $\{1,1.25,1.5,1.75\}\cdot2^k$ 中选择预计时间最接近 5 秒的一档。时间边界仍用 `stage1_ntt_timing.device_ms`。曲线构造、字典和回读另记。常规采集可用 `--target-main-seconds 5`，根据当前固定计划的一批短测选择正式 B1。见 [Stage1 基准采集器](../../tools/bench/bench_stage1_ntt_best.py)。

0.63.17 对照逐卡单独运行。每个条件按短／长、长／短交替测五对，记录实际 B1、设备时间、设备发射曲线数、标量列数、原生 NAF 的非零列数。比较设备时间的变异系数（样本标准差除以均值）以及折算吞吐 $C\,B_1/(10^6 t)$，其中 $C$ 为实际设备曲线数。另以每曲线每列时间检查标量密度与 B1 外推的差异。同一条件同一 B1 的存档要求逐条相同。见 [主机初始化](../architecture/STAGE1.md#cuda-edwards-ntt-主机曲线初始化)。

| GPU | 输入 | 短 → 阶梯 B1 | 主循环中位数，秒 | 耗时 CV | 折算吞吐 CV | 折算吞吐变化 |
| --- | --- | --- | --- | --- | --- | ---: |
| 4070 Ti | M127 | 1024 → 98304 | 0.049 → 4.697 | 2.070% → 0.221% | 2.019% → 0.221% | +1.17% |
| 4070 Ti | M8191 | 10000 → 49152 | 1.056 → 5.164 | 1.543% → 0.830% | 1.534% → 0.829% | +1.23% |
| 4070 Ti | M65521 | 1024 → 10240 | 0.470 → 4.686 | 0.544% → 0.585% | 0.543% → 0.584% | +0.07% |
| 4070 Ti | M262139 | 1024 → 6144 | 0.841 → 5.043 | 0.087% → 0.273% | 0.087% → 0.272% | +0.04% |
| 4060 Laptop | M127 | 1024 → 49152 | 0.099 → 4.704 | 2.224% → 0.489% | 2.190% → 0.489% | +0.99% |
| 4060 Laptop | M8191 | 10000 → 16384 | 2.699 → 4.431 | 0.061% → 0.342% | 0.061% → 0.340% | −0.21% |
| 4060 Laptop | M65521 | 1024 → 3072 | 1.667 → 4.999 | 0.025% → 0.017% | 0.025% → 0.017% | +0.04% |
| 4060 Laptop | M262139 | 1024 → 2048 | 2.400 → 4.786 | 0.028% → 0.018% | 0.028% → 0.018% | +0.27% |

吞吐变化取各对长／短比值的中位数。阶梯组中位时间落在 4.43–5.16 秒，八个条件的耗时 CV 均低于 1%。M127 的短测波动最大，两卡延长后明显收敛。已有较低波动的短测延长后也可能略升，示例见 4060 Laptop 的 M8191。折算吞吐变化在 −0.21% 至 +1.23% 之间，每列成本变化在 −0.99% 至 +0.38% 之间。短测用于估算 B1，正式报告使用阶梯组的五次样本。比较同一输入的多个计划时，固定同一档 B1。

整卡利用率至少 50% 的遥测中，4070 Ti 为 2610 MHz、23.79–246.23 W（349 点），4060 Laptop 为 1500 MHz、4.69–43.08 W（479 点）。80 批原始日志、存档、逐次 CSV 和汇总在 `data/experiments/stage1_setup_06317/b1-comparison/gpu{0,1}/`。

两卡的 Edwards 和 PARAM0 全位宽复测采用同一阶梯 B1 口径。各档沿用实测计划，按卡和曲线分别校准 B1，结果见 [Stage1 NTT 与 CGBN 和 Prime95 对比](STAGE1.md#stage1-ntt-与-cgbn-和-prime95-对比)。

## Stage1 点公式的数据流

Edwards NTT 的 x-only 路径在曲线构造后映射到 Montgomery x 坐标，与 PARAM0 共用阶梯。每步有三批前向 `4+5+2`（复用松弛 `E` 时为 `4+4+2`），三批逆向 `4+4+2`。固定的 `A24` 和 `x(P)` 按曲线保留频谱，第二批的 `E` 跨第三批复用。原生 Edwards NAF 按列执行自身的倍点和查表加点。 [迭代口径与算术计数](../architecture/STAGE1.md#迭代口径与算术计数)

Prime95 31.06b01 的 `ecm.cpp` 约 2020–2160 行在原生 Edwards 公式中使用 `GWMUL_FFT_S*` 保留操作数，`gwmulmuladd5` 和 `gwmulmulsub5` 合并乘积，`GWMUL_STARTNEXTFFT` 让适用的多趟 GWNUM 计划在写出乘法结果时开始下一次 FFT。`gwnum/gwnum.h` 以 FFT 状态和未归一化加法的余量限制这些组合。对于本项目的单域 Goldilocks NTT，可迁移的是操作数生命周期、线性组合和边界融合。将未经进位的乘积频谱继续串乘会扩大整数系数，需重新证明精确性。

本地 gpuowl 的 `src/Gpu.cpp` 中 `Gpu::square` 保留 `LEAD_WIDTH`，让下一次平方从 `fftMidIn` 开始。`carryFused` 执行进位并输出下一轮需要的宽度方向表示。`src/cl/fftp.cl` 把权重、首个宽度方向变换和布局写出放在一起，覆盖浮点和 GF31/GF61 路径。PrMers 内置 Aevum 的 `third_party/aevum/src/Gpu.cpp` 中 `regPrepare` 与 `regMulPreparedStep` 把固定操作数的频谱保留和同一进位交接扩到乘法，当前守卫要求短进位与非 PFA。本项目在宽位宽由 pack 消费段进位摘要，在短变换中把 pack 和单 tile 变换合为一次 kernel。

### 生产数据流

设 \(E=AA-BB\)，且 \(B=2^b-1\) 为 digit 上界。记 \(T\) 为现行系数界里的项数，linear 为输入 digit 数，weighted 为 \(2L\)。日志 `stage1_ntt_plan` 的 `dataflow` 是实际生效项目的位掩码。

- **1 · 融合乘加。** 在点乘之后、缩放和逆变换之前加上第二批已有的 \(\widehat{BB}\)，直接输出 \(BB+A_{24}E\)。启用条件为 \(TB^2+B<Q\)，若同时使用松弛 `E`，则乘积项改用 \(2T\)。
- **2 · 复用松弛差的频谱。** weighted 路径在逆变换的乘积入口生成 \(\widehat{AA}+\widehat M-\widehat{BB}\)，同时保留到第三批。\(M=2^p-1\) 的 digit 全为各自的最大值，因此 \(AA+(M-BB)\) 可逐 digit 表示，每个 digit 非负且至多 \(2B\)。守卫要求 \(2TB^2<Q\)。每步少一次前向变换。整批共用 \(\widehat M\)，增加 \(8L\) bytes，与批量无关。计划预算容不下这张表时使用规范差。
- **4 · 坐标直写。** 第二、三批乘法的进位归约直接写入规范 X/Z 槽。第一批之前已读取旧坐标。每步省掉一次坐标复制 kernel，回读和 checkpoint 继续使用相同的整数槽。
- **8 · 打包融合前向变换。** 当二次幂 NTT 无外层 pass 时，CTA 直接把 digit 打包到共享内存并完成 tile。每步省三次独立 pack 启动和中间 digit 的全局访存。混合 radix-5 的 pack 同时完成五点 DFT 和 [PFA 置换](../architecture/NTT.md#stage1-radix-5-pfa)。
- **16 · 进位缓存。** weighted 且 \(p\le65536\) 时，乘积归约用共享内存保存每个 limb 的低 32 位，并在寄存器中保存进位状态，前缀扫描后直接使用。每 CTA 用 \(1024\lceil\lceil p/32\rceil/256\rceil\) bytes 动态共享内存，生产上限为 8 KiB。更宽时收益随批量和形状波动，共享内存用量也会限制同时驻留的线程块数。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#kernel-launch-and-occupancy)
- **32 · 分段进位。** weighted 且 \(p>114688\) 时启用，模加减和乘积归约按 256 个 limb 分段。5120 点各批量从 \(p=106497\) 起启用，2560／5120 点单曲线从 \(p=53249\) 起可提前启用。4096／8192 点原生 Edwards 批量的提前分段条件见[归约说明](../architecture/NTT.md#写回与下一批打包)。
- **64 · pack 解析进位。** 分段路径在 radix-5 或单曲线、且未使用单 tile pack 融合时启用。部分进位修正由 pack 直接完成。原理及检查点边界见 [NTT 架构](../architecture/NTT.md#stage1-分段进位与-pack-融合)。
- **4096 · 融合去权与段内进位。** 当 2560／5120 点加权变换满足单曲线准入时，乘积归约在同一个 kernel 中生成段内结果和摘要。见 [单曲线融合归约](../architecture/NTT.md#单曲线融合归约)。
- **8192 · 短逆变换。** 无外层 pass 的 2–32 点变换可在 warp 子组内完成逆向。活跃批量达到 64 时，一块处理两个曲线输出。见 [短逆变换实测](#短逆变换)。
- **16384 · 共享去权缓存。** 原生 Edwards 2XY NAF 的加权计划可在段内共享去权系数，并融合 limb 汇集与段内进位。5120 点计划要求 \(p\ge106497\) 且至少 8 条活跃曲线。4096／8192 点满足批量提前分段条件时也可启用。其他形状沿用 \(p>114688\) 的宽位分段入口。共享缓存上限为 16 KiB。此时同时记录位 4096，参见 [实测](#原生-edwards-共享去权缓存)。
- **131072 · 收紧去权系数范围。** 原生 Edwards 加权计划在长度至少 2560 且执行计划的整数系数上界少于 64 位时，按该位数定位 limb 汇集的开始位置。参见 [实测](#宽档去权系数的扫描范围)。
- **262144 · 固定 12 层逆向 tile。** 原生 Edwards 加权计划使用 12 层 warp 输入 tile、NTT 长度至少 8192、批量至少 24 条曲线时启用。参见 [实测](#12-层固定逆向-tile)。
- **524288 · 固定 10 层前向 tile。** 原生 Edwards 加权计划使用独立的 10 层 warp 前向 tile、NTT 长度至少 5120、批量至少 24 条曲线时启用。参见 [实测](#10-层固定前向-tile)。
- **1048576 · 单 warp 加权归约。** 未分段、最多 32 个 limb 且变换最多 64 点时，单个 warp 将乘积直接归约到坐标槽。此时使用该标记代替位 16。见[吞吐实测](#短加权乘积归约)。
- **2097152 · 加权打包与 outer 融合。** 4096／8192／32768／262144 点的合格分块计划将加权 digit 直接送入一次完整的外层 DIF。见[前向调度](../architecture/NTT.md#stage1-前向-tile)。
- **4194304 · 固定长度计算位偏移。** 5120 点共享去权缓存按固定分母计算普通 limb 的 digit 位偏移。见[归约说明](../architecture/NTT.md#原生-edwards-的共享去权缓存)。
- **8388608 · 字典乘法的正逆 tile 融合。** 合格的 32768 或 262144 点 Edwards 计划将四个变量坐标分别与对应的预计算字典频谱相乘。见[实现与适用条件](../architecture/NTT.md#stage1-逐点乘加与逆变换-tile)。

生产和调优共用这些条件。探针的 `--dataflow auto` 使用同一规则，`--dataflow 0` 为控制，数值位掩码可单独对照。见 [阶梯](../../src/cuda/stage1/ntt/ladder.cu)、[分段进位](../../kernels/cuda/stage1_ntt_segments.cuh) 和 [打包融合](../../kernels/cuda/stage1_ntt_dataflow.cuh)。

### 原生 Edwards 共享去权缓存

使用同一 0.63.9 版本的基线和开发构建对测。两者均用 CUDA 13.3.73、sm89、MSVC 19.51.36260、驱动 610.88。两卡以完整梅森模数、B1=512、w8、weighted、Graph 上限 16 和起始 sigma 26，对 1／8／30 曲线各交替运行三批。计时取主循环 CUDA event 区间的中位数，排除建表、Graph 构建和回读。GPU 利用率至少 50% 的采样中，4070 Ti 为 2610 MHz、27.85–68.88 W（24 点），4060 Laptop 为 1500 MHz、9.65–35.28 W（68 点）。两卡采集有重叠。

| 指数 | NTT 长度 | 曲线 | 4070 Ti 主循环，ms | 4060 Laptop 主循环，ms |
|---:|---:|---:|---:|---:|
| 106531 | 5120 | 8 | 88.68 → 84.99 | 164.28 → 155.29 |
| 106531 | 5120 | 30 | 155.10 → 144.16 | 440.18 → 440.43 |
| 131071 | 8192 | 1 | 97.11 → 89.33 | 121.17 → 118.23 |
| 131071 | 8192 | 30 | 211.00 → 202.63 | 663.89 → 664.68 |
| 229003 | 10240 | 1 | 78.97 → 71.45 | 97.72 → 93.81 |
| 229003 | 10240 | 30 | 253.95 → 243.78 | 864.35 → 860.61 |

在相同条件下强制对 M53281／M65521 启用缓存，主循环变慢 1.5%–11.2%，因此最终两个形状沿用原路径。M106531 的单曲线也沿用已有的融合归约。4060 Laptop 的 30 曲线在获选的宽位三档变化均小于 0.5%。补测的 16384 点单曲线在两卡分别缩短 4.86%／8.30%，30 曲线分别缩短 2.26%／增加 0.15%。这些结果反映选定的 NTT 计划和批量。

筛选、边界补测和最终选型共 432 批，配对的保存点和校验值逐条一致。独立 GMP 探针覆盖 32／63 位回卷、8191／8192／8193 位的段边界及 262144 位对齐上限，并验证 65536 点 1-bit digit 在共享缓存超限时能够回退。GPU1 通过原生 NAF 因子、异常重放、线性到加权续跑和 Stage2 交接验证。原始日志和遥测在 `data/experiments/edwards_weighted_carry_0639/{matrix-cache,matrix-wide-boundaries,matrix-final}/`。见 [共享去权缓存原理](../architecture/NTT.md#原生-edwards-的共享去权缓存)。

#### 宽档去权系数的扫描范围

与上面的 128 点实验共用基于 0.63.19 的同一实验程序，固定原生 Edwards weighted、w8、Graph16 和起始 sigma 26。每格基线和候选各三批并轮换顺序。表中取配对主循环 CUDA event 减幅的中位数，正数表示更快。$K$ 是实际执行计划中去权系数的位数上限。

| 指数／NTT 长度 | 曲线数 | B1 | $K$ | RTX 4070 Ti | RTX 4060 Laptop |
| --- | ---: | ---: | ---: | ---: | ---: |
| M58631／2560 | 30 | 6144 | 61 | 1.43% | 0.40% |
| M65521／2560，未启用 | 30 | 2048 | 64 | 0.35% | 0.16% |
| M106531／5120 | 30 | 4096 | 58 | 1.07% | 0.61% |
| M225287／10240 | 30 | 3072 | 61 | 0.45% | 0.17% |
| M262139／16384 | 1 | 8192 | 49 | 0.09% | 1.00% |
| M262139／16384 | 30 | 2048 | 49 | 1.11% | 1.29% |

M262139 的每路输出所需检查的系数项从 47515 项降到 40961 项，减少 13.8%。该计数来自索引表，实际显存流量取决于缓存与复用。64 位控制组的路径相同，约 0.2%–0.4% 的差异提供了本次采样波动的参考。72 批的 sigma、因子、状态、保存点和校验值在组间一致。独立整数检查使用 67 个计划、每个计划三种系数输入，比对每个 limb 的汇集结果及最终模值。整卡利用率至少 50% 时，4070 Ti 为 2610 MHz、34.28–238.84 W（110 点），4060 Laptop 为 1500 MHz、9.26–41.07 W（313 点）。日志与汇总在 `data/experiments/stage1_tile_and_spans/ab/gpu{0,1}/wide/`。[归约索引推导](../architecture/NTT.md#原生-edwards-的共享去权缓存)

4060 Laptop 的 0.63.19／0.63.20 构建复测也覆盖 M262139，沿用 16384 点、30 条曲线、B1=2048、w10。三对样本的主循环配对减幅中位数为 1.33%，两侧的主循环中位数分别为 4.793 s 和 4.730 s，保存点、因子及状态一致。短档与宽档的复测统一使用 Graph16 和起始 sigma 26，活跃遥测为 1500 MHz、2.94–40.63 W（187 点）。两卡的 0.63.20 生产回归还验证了宽档启用条件、NAF 中断续算和 Stage2 交接。复测及回归证据在 `data/experiments/stage1_tile_and_spans/{production_ab,production_final_gpu0,production_final_gpu1}/`。

### 12 层固定逆向 tile

以 0.63.20 同一 sm89 实验程序交替测量固定 12 层和通用内核。使用完整梅森模数、原生 Edwards 2XY NAF w8、weighted、Graph16 和起始 sigma 26。每格三对，取配对主循环 CUDA event 减幅的中位数，正数表示更快。主循环计时排除曲线构造、字典和 Graph 准备以及结果回读。首轮测试用 CUDA 13.3.73、MSVC 14.51.36231、驱动 610.88。GPU 利用率至少 50% 时，4070 Ti 为 2610 MHz、36.12–242.91 W（129 点），4060 Laptop 为 1500 MHz、5.05–40.95 W（365 点）。

| 指数／NTT 长度 | 曲线数 | B1 | RTX 4070 Ti | RTX 4060 Laptop |
| --- | ---: | ---: | ---: | ---: |
| M262139／16384 | 1 | 8192 | −0.75% | 1.28% |
| M262139／16384 | 30 | 2048 | 1.36% | 1.49% |
| M131071／8192 | 30 | 4096 | 0.86% | 1.48% |

RTX 4070 Ti 补测启用边界。M196613／8192 的 24 曲线在 B1=3072 和 12288 时分别缩短 1.26% 和 0.47%，长测主循环约 4.9 s。M250007／16384 的 64 曲线、B1=1536 缩短 1.22%。各三对，沿用首轮配置与配对口径，整卡活跃采样为 2610 MHz、16.02–249.84 W（140 点）。首轮与补测共 90 批，保存点、因子和状态对拍一致。

另用 Nsight Systems 2026.1.3 在 4060 Laptop 上对 M262139／16384、30 曲线、B1=512 每侧采一条。1660 次逆向 tile 累计从 334.013 ms 降至 316.193 ms，缩短 5.34%。同一 CUDA event 区间从 1251.518 ms 降至 1234.204 ms，缩短 1.38%。两份存档逐字节一致。

0.63.21 在 8192 点及以上、12 层 warp 输入、至少 24 条曲线的原生加权 Edwards 计划中启用。编译期固定共享索引和旋转因子偏移，保留末级 radix-4 直写。两卡回归验证 23／24 曲线的分派边界、Graph 和直接提交的整数末点，以及续算与 Stage2 交接。

用 0.63.20 和 0.63.21 独立构建各复测三对，沿用 30 曲线、Graph16、w8 和起始 sigma 26。4060 Laptop 上的 M262139／16384、B1=2048 主循环从 4832.600 ms 降至 4761.153 ms，配对减幅中位数为 1.50%。4070 Ti 上的 M229003／20480 radix-5 混合计划、B1=1024，从 738.934 ms 降至 728.415 ms，配对减幅为 1.40%。存档和因子结果一致。整卡活跃采样在两卡上分别为 1500 MHz、2.19–41.04 W（90 点）和 2610 MHz、23.17–179.38 W（19 点）。实测计划、日志、轨迹及存档在 `data/experiments/stage1_wide_tile_06320/`。[逆向调度](../architecture/NTT.md#edwards-2xy-第一层频域融合)

### 10 层固定前向 tile

0.63.22 在采用独立 10 层 warp 前向 tile、变换长度至少 5120、批量至少 24 条曲线的原生 Edwards 加权计划中启用。sm89 实验构建中，每线程寄存器从 40 降至 38，两侧均无溢出，线程块和动态共享内存配置一致。 [前向调度](../architecture/NTT.md#edwards-2xy-第一层频域融合)

以同一 0.63.21 实验程序做配对对照。固定完整梅森模数、原生 Edwards 2XY NAF w8、weighted、Graph16、30 条曲线和起始 sigma 26。每格每组各三批并轮换顺序，取配对主循环 CUDA event 减幅的中位数，排除曲线构造、字典、Graph 准备和读回。M106531／5120 用 B1=4096，4070 Ti 和 4060 Laptop 的主循环分别缩短 **1.71%** 和 **2.05%**。4070 Ti 补测 M225287／10240、B1=3072，缩短 **1.60%**。实测用 CUDA 13.3.73、MSVC 14.51.36231、驱动 610.88。筛选与补测中，GPU 利用率至少 50% 的样本里，4070 Ti 为 2610 MHz、30.28–248.33 W（312 点），4060 Laptop 为 1500 MHz、5.21–41.68 W（500 点）。

Nsight Systems 2026.1.3 在 4070 Ti 上用 M106531／5120、B1=512 每侧采一条。1660 次前向 tile 的累计时间从 24.742 ms 降至 23.034 ms，缩短 6.90%。同段主循环从 140.414 ms 降至 138.562 ms，缩短 1.32%。两份存档逐字节一致。原始日志、剖析和汇总位于 `data/experiments/stage1_forward_06321/`。

用 0.63.21 和 0.63.22 独立构建各复测三对，固定 10 层、30 条曲线、Graph16、w8 和起始 sigma 26。4070 Ti 的 M122011／8192、B1=4096，主循环中位数从 1593.486 ms 降至 1565.996 ms，配对减幅中位数为 1.51%。4060 Laptop 的 M225287／10240、B1=3072 从 4900.013 ms 降至 4805.409 ms，配对减幅为 1.93%。整卡活跃采样分别为 2610 MHz、41.94–179.06 W（27 点），以及 1500 MHz、8.89–38.68 W（86 点）。两组存档和因子结果一致。双卡回归覆盖 23／24 曲线分派、Graph／直接提交、精确末点、断点续算和 Stage2 交接。

### 逆向 tile 末级直写

0.63.12 的 Stage1 warp 输入路径让 12 层 tile 和至少 24 条活跃曲线的 10 层 tile 直接写出末组 radix-4 DIT。GPU1 RTX 4060 Laptop，完整梅森模数，原生 Edwards 2XY NAF、w8、weighted、Graph 上限 16、起始 sigma 26。与 0.63.11 交替跑，每侧每格三批。主循环 CUDA event 包含 747 列（B1=512），排除字典、Graph 创建、回读和发布。利用率至少 50% 的 38 个采样点均为 1500 MHz，板功耗为 8.48–41.03 W。

| 指数 | NTT／tile 层 | 曲线 | 末级直写 | 0.63.11 → 0.63.12，ms／批 | 耗时变化 |
| ---: | ---: | ---: | :---: | ---: | ---: |
| 8191 | 512／9 | 1 | 关 | 43.868 → 44.316 | +1.02% |
| 8191 | 512／9 | 30 | 关 | 64.053 → 63.273 | −1.22% |
| 106531 | 5120／10 | 1 | 关 | 79.372 → 78.913 | −0.58% |
| 106531 | 5120／10 | 30 | 开 | 439.617 → 435.254 | −0.99% |
| 262139 | 16384／12 | 1 | 开 | 133.822 → 132.441 | −1.03% |
| 262139 | 16384／12 | 30 | 开 | 1325.858 → 1312.603 | −1.00% |

0.63.11 的 16384 点／30 曲线，前逆 tile 合计占 kernel 时间 49.3%，outer 占 12.5%；5120 点单曲线则以 carry 为主，约占 42.9%。两档 30 曲线的独立 Nsight 对照中，5120 点的逆向 tile 从 107.26 降至 103.09 ms（−3.89%），16384 点从 362.84 降至 349.32 ms（−3.73%）。开发期配对、B1=4096 复验及分项计时见 [第一轮剖析](../development/GPU_NTT_NEXT_OPTIMIZATION_DRAFT.md#第一轮-gpu1-剖析与候选筛选)。最终逐次计时与轨迹位于 `data/experiments/stage1_ntt_first_round_06311/{split-ab,systems-split}/`，分项汇总见同目录的 `round1-summary.json`。

六组 Edwards 对测的保存点和校验值逐条一致。独立 Edwards 验证覆盖已知因子、断点从 linear 切到 weighted 续跑及 Stage2 交接。Montgomery PARAM0 在 M106531、M262139 的线性／加权对照中另核对 36 条保存点。两档 Edwards 加权直写通过 Compute Sanitizer 的 `memcheck` 和 `synccheck`。证据位于同目录的 `qualification-split/` 和 `split-06312-variants/`。

### GPU1 宽位宽归约热点

RTX 4060 Laptop（GPU1），CUDA 13.3.73、sm89。0.61.3 开发期间的探针以 0.61.2 生产规则为基线，交替对照分段进位及 pack 融合。24 组位宽／tile／批量各测三次，输入为确定性合成 X/Z、参数和标量，固定加权长度与 16 步 Graph。预热 100 步后重置状态，以 CUDA event 计 256 或 384 步，排除初始化和校验回读。GPU 利用率 ≥50% 的遥测为 1500 MHz、2.00–36.71 W、45–58 °C。

| 指数位宽 | 加权长度 | 曲线 | 0.61.2 | 分段进位 | 分段＋pack |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65537 | 4096 | 24 | 18.657 | 20.196 | 20.265 |
| 115201 | 5120 | 24 | 30.487 | 29.440 | **28.838** |
| 131071 | 8192 | 24 | 43.804 | **40.221** | 40.628 |
| 225287 | 10240 | 1 | 187.924 | 137.732 | **134.584** |
| 225287 | 10240 | 24 | 63.003 | 54.437 | **53.452** |
| 262139 | 16384 | 1 | 350.540 | 205.484 | **204.360** |
| 262139 | 16384 | 24 | 95.347 | **80.890** | 81.834 |

表中为 µs／阶梯步／曲线。生产规则在覆盖的 115201–262139 位省时 **5.41%–41.70%**。相对单独分段，两个混合长度的 pack 融合再省 **1.81%–2.29%**。二次幂批量 8 或 24 时，pack 融合增加 **0.37%–1.17%**。

Nsight Systems 2026.1.3 逐节点追踪只累计计时区间的 kernel。模加减包含其独立写回，乘积进位包含多位进位预处理和段归约。由 pack 解析的修正计入 pack 列。下表用「0.61.2 → 0.61.3」，单位同上。

| 指数位宽 | 曲线 | 模加减 | limb 汇集 | 乘积进位 | pack |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 225287 | 1 | 28.21 → 6.34 | 14.50 → 14.42 | 50.18 → 17.60 | 17.41 → 18.76 |
| 225287 | 24 | 7.03 → 2.84 | 6.83 → 6.81 | 12.54 → 7.11 | 5.55 → 6.27 |
| 262139 | 1 | 68.04 → 6.68 | 18.01 → 17.87 | 106.93 → 18.29 | 10.92 → 14.42 |
| 262139 | 24 | 10.26 → 4.96 | 10.13 → 10.12 | 16.68 → 8.45 | 5.73 → 5.70 |

216 个计时样本的端点逐词与控制一致。另有 45 组独立 GMP 用例，覆盖单段、跨段边界、混合长度、262144 位上限、Graph／直接提交和双向续跑。原始样本与脚本位于 `data/stage1/ntt_rtx4060laptop_0.61.3/`，分项表与消融在 `data/benchmarks/stage1_ntt_segments/`。前一轮短变换、坐标直写和进位缓存的结果见 [0.61.2 开发记录](../development/STAGE1_NTT_OPTIMIZATION_DRAFT.md#0612-归约写回与打包热点)。

### 混合 radix-5 吞吐与寄存器

0.61.5 的 weighted 混合长度默认采用共享内存版 PFA。CUDA 13.3，GPU1 RTX 4060 Laptop 8 GiB，SM 固定 1500 MHz，活跃样本整卡功耗中位数约 31.6 W。固定下列长度与 tile，Graph 每组 16 个阶梯步，预热 100 步，交替测量 3 次并取中位数。计时为 256 或 512 步的 CUDA event 时间除以曲线数和步数，单位 µs／曲线／阶梯步。

| 指数 \(p\) | NTT 长度 | tile bits | 单曲线 旋转因子 → PFA | 12 曲线 旋转因子 → PFA | 30 曲线 旋转因子 → PFA |
|---:|---:|---:|---:|---:|---:|
| 58631 | 2560 | 9 | 95.66 → 92.52 | 19.61 → 19.25 | 16.45 → 16.22 |
| 115201 | 5120 | 10 | 102.82 → 99.52 | 31.36 → 30.74 | 28.28 → 27.71 |
| 225287 | 10240 | 11 | 133.72 → 130.96 | 56.21 → 54.98 | 52.96 → 51.78 |
| 256001 | 20480 | 12 | 194.71 → 190.37 | 97.91 → 95.57 | 96.99 → 95.39 |

8 个多曲线条件的每曲线耗时减少 1.44%–2.39%，对应吞吐提高 1.46%–2.45%。直接在全局地址上置换会使这 8 格慢 3.4%–6.7%。每个条件的阶梯终点摘要一致。GMP 独立检查覆盖卷积系数、模平方及 carry 边界，并验证 Graph、直接启动和跨数据流续跑。原始日志和样本在 `data/experiments/fft_ntt_20261111/pfa_shared/` 与同级 `gmp_*`。

用 NVCC 文件级 `-maxrregcount=32/48` 对同一 ladder 编译单元复测了两个指数的 1／12／30 曲线，每格 3 次。上限 32 使 radix-5 逆核由 40 降至 32 个寄存器，并引入每线程各 8 B 的 spill store 和 load。声明 `__launch_bounds__` 的归约核维持 40 个寄存器。上限 48 的整步中位数改善均不足 0.7%，继续使用编译器默认上限。原始记录见 `data/experiments/fft_ntt_20261111/registers/` 和同级 `resources_*.txt`。[CUDA 编译器寄存器选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#maxrregcount-amount-maxrregcount)

### 逆变换参数栈与批量吞吐

逐点乘加与逆变换 tile 共享的输入指针表改用只读 grid 参数。CUDA 13.3 `sm_89` 的 `ptxas` 报告显示，每线程栈由 96 B 降至 0 B。测试设备、Graph、预热和计时口径同上，每格交替测 3 次。该组未独立采样功耗。混合长度两侧均使用 PFA，共 9 格，阶梯终点一致。

| 指数 \(p\) | NTT 长度 | tile bits | 单曲线 旧 → 新 | 12 曲线 旧 → 新 | 30 曲线 旧 → 新 |
|---:|---:|---:|---:|---:|---:|
| 58631 | 2560 | 9 | 92.76 → 87.96 | 19.27 → 16.29 | 16.22 → 13.61 |
| 225287 | 10240 | 11 | 130.96 → 126.30 | 54.98 → 52.79 | 51.78 → 50.01 |
| 262139 | 16384 | 11 | 205.91 → 198.62 | 87.37 → 84.32 | 83.66 → 80.88 |

30 曲线在三档的吞吐分别提高 19.1%、3.5%、3.4%。计算能力 7.0 及以上的目标启用该参数优化。使用 CUDA 11.8 验证了 `compute_50` PTX、`sm_60` 和 `sm_75` 内核编译，GPU 正确性与吞吐测试在 `sm_89` 上执行。原始样本和编译记录在 `data/experiments/fft_ntt_20261111/grid_const/`、`grid_const_build.log` 和 `cuda118_final.log`。

最终版通过 Montgomery 与 Edwards 的生产入口、tune、16／32 曲线和续跑测试。独立 GMP 对拍覆盖四档混合长度和 16384 点二次幂，2560 点的 Compute Sanitizer `memcheck` 与 `synccheck` 均为零错误。验证日志在 `data/experiments/fft_ntt_20261111/` 下的 `production_final.log`、`tune_final.log`、`gmp_final_*` 和 `*_final.log`。

### Tile 剖析与逆变换缩放

在 GPU1 RTX 4060 Laptop（8 GiB，SM 1500 MHz）对 0.61.5 加权数据流做了 8 组 Nsight Systems CUDA Graph node 剖析。每格一条轨迹，固定 tile、1／30 曲线、128 阶梯步，Graph16。下表是 30 曲线时占已记录 kernel 时间的比例，排除准备、回读和 kernel 之间的空档。`pack + PFA` 包含 pack 和独立五点逆变换，`tile` 包含前向 tile 和融合逐点运算的首段逆变换，carry 包含 limb 汇集和后续进位。

| 指数 \(p\) | NTT 长度 | tile bits | pack + PFA | tile | 外层变换 | carry |
|---:|---:|---:|---:|---:|---:|---:|
| 32749 | 2048 | 10 | 8.4% | 54.1% | 12.5% | 25.0% |
| 58631 | 2560 | 9 | 16.2% | 50.8% | 0.0% | 32.9% |
| 225287 | 10240 | 10 | 15.5% | 45.9% | 8.0% | 30.5% |
| 262139 | 16384 | 11 | 6.9% | 50.0% | 14.6% | 28.5% |

单曲线时热点随形状改变。2560 点的 carry 占 43.8%，16384 点的外层变换占 30.3%。128 步窗口内，四个单曲线条件首末 kernel 之间的累计空档约 0.89–1.30 ms。轨迹未独立采样功耗。原始 SQLite 和汇总在 `data/experiments/fft_ntt_20261112/profile/`。

0.61.6 将 [逆变换的长度缩放并入逆权重表](../architecture/NTT.md#stage1-逐点乘加与逆变换-tile)。同卡、固定长度与 tile、Graph16，预热 100 步，再以 256 或 384 阶梯步交替测 3 次。活跃样本整卡功耗中位数约 33.3 W。以下是 30 曲线的 CUDA event 中位数，单位 µs／曲线／阶梯步。

| 指数 \(p\) | 长度 | tile bits | 0.61.5 算术 | 0.61.6 算术 |
|---:|---:|---:|---:|---:|
| 32749 | 2048 | 10 | 9.827 | 9.664 |
| 58631 | 2560 | 9 | 13.618 | 13.450 |
| 115201 | 5120 | 10 | 25.647 | 25.231 |
| 225287 | 10240 | 10 | 53.097 | 52.288 |
| 262139 | 16384 | 11 | 79.943 | 78.679 |
| 256001 | 20480 | 12 | 93.209 | 91.504 |

12／30 曲线的加权吞吐提高 **0.88%–1.91%**，单曲线提高 **0.12%–1.36%**。两档 linear 的六格对照变化小于 0.18%。全部 24 格的阶梯终点摘要一致。配对数据和遥测在 `data/experiments/fft_ntt_20261112/scale_ab/`。

最终版通过 Montgomery 与 Edwards 生产入口、tune 和 16／32 曲线续跑。GMP 对拍覆盖六档 weighted 的进位与模平方，以及一档 linear 的进位。2560 点的 Compute Sanitizer `memcheck` 和 `synccheck` 均为零错误。CUDA 11.8 编译覆盖 `compute_50` PTX、`sm_60` 和 `sm_75`。验证日志与 `scale_ab/` 同级。

### 逆向 warp 输入融合与块宽

0.61.7 将 Stage1 的逐点乘加与首六层逆变换直接接在寄存器中，并缩小不足 1024 系数的逆向 tile 线程块。对照使用同一二进制关闭该路径，算术为 0.61.6。RTX 4060 Laptop GPU1（8 GiB，SM 1500 MHz），固定长度、tile、Graph16，预热 100 步，计时 256–512 步。每格交替测 3 次并取 CUDA event 中位数。整卡活跃样本功耗中位数为完整扫描 32.7 W、小 tile 扫描 14.7 W。

| 卷积 | 指数 \(p\) | NTT 长度 | tile 层数 | 逆向块线程 | 30 曲线耗时，µs／曲线／阶梯步 | 吞吐增幅 |
|---|---:|---:|---:|---:|---:|---:|
| weighted | 1021 | 64 | 6 | 32 | 1.797 → 1.611 | 11.53% |
| weighted | 4003 | 256 | 8 | 128 | 2.331 → 2.125 | 9.74% |
| weighted | 8191 | 512 | 9 | 256 | 3.024 → 2.920 | 3.56% |
| weighted | 32749 | 2048 | 10 | 512 | 9.662 → 9.503 | 1.68% |
| weighted | 58631 | 2560 | 9 | 256 | 13.484 → 12.854 | 4.90% |
| weighted | 115201 | 5120 | 10 | 512 | 25.255 → 24.840 | 1.67% |
| weighted | 225287 | 10240 | 10 | 512 | 52.339 → 51.501 | 1.63% |
| weighted | 262139 | 16384 | 11 | 512 | 78.776 → 77.617 | 1.49% |
| weighted | 256001 | 20480 | 12 | 512 | 91.666 → 90.463 | 1.33% |
| linear | 32749 | 4096 | 11 | 512 | 21.210 → 20.935 | 1.32% |
| linear | 262139 | 32768 | 12 | 512 | 223.724 → 221.934 | 0.81% |

合计 33 个条件的阶梯终点一致。1／12／30 曲线的吞吐分别提高 **0.35%–3.30%／1.04%–4.24%／0.81%–11.53%**。单独关闭全部 warp 尾段时，2560、10240、16384 点的 30 曲线耗时均较原 warp 路径增加。

Nsight Systems 每格各取一条 Graph node 轨迹。只累计计时段内 128 步的 384 次逆向 tile，1021、58631 和 225287 位的这部分设备时间分别为 **1.90 → 1.18 ms、14.09 → 11.57 ms、49.33 → 46.77 ms**。这些轨迹的逆向 kernel 均为 40 寄存器／线程。驱动拒绝 Nsight Compute 的硬件计数器访问，bank conflict 数未实测。配对样本、SASS、资源清单和时间线在 `data/experiments/fft_ntt_20261112_tile/`。

生产 0.61.6 和 0.61.7 另在同卡以完整梅森模数、连续 sigma 从 26 起、固定 weighted 形状和 Graph16 交替各跑三次。设备时间只计完整阶梯，排除初始化、结果回读与存档。活跃样本整卡功耗中位数为 14.1 W。每条曲线的 Stage1 存档末点一致，校验值通过独立计算。原始记录在同目录的 `production_ab/`。

| 生产曲线 | 指数 \(p\) | B1 | 长度／tile 层数 | 曲线数 | 阶梯步 | 整批设备时间，ms | 吞吐增幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Montgomery PARAM0 | 4003 | 10000 | 256／8 | 30 | 14446 | 1015.065 → 925.437 | 9.68% |
| Edwards | 58631 | 1000 | 2560／9 | 30 | 1443 | 583.947 → 558.330 | 4.59% |
| Montgomery PARAM0 | 225287 | 512 | 10240／10 | 12 | 742 | 496.441 → 489.608 | 1.40% |

生产入口、tune、16／32 曲线续跑均通过。GMP 独立对拍覆盖八档 weighted 的进位和模平方，以及 4096 点 linear 的进位。64 点和 2560 点的 Compute Sanitizer `memcheck`、`synccheck` 均为零错误。CUDA 11.8 的 `compute_50` PTX、`sm_60` 和 `sm_75` 完成内核编译验证。

### 短加权乘积归约

0.71.8 合并了短加权乘积的去权、limb 汇集和循环进位。在 RTX 4070 Ti 上，Nsight Systems 对 M521、128 条 Edwards 曲线、B1=128、w6、32 点、Graph16 的完整生产进程各采一次 CUDA 节点时间线。0.71.7 的 limb 汇集与乘积进位各启动 424 次，合计 1.986 ms，占全部 kernel 累计耗时的 42.8%。0.71.8 用 424 次 warp 归约完成相同工作，累计 0.864 ms。全程 kernel 数从 2164 降到 1740。剩余 kernel 时间中，坐标加减占 28.3%，打包融合前向变换占 27.0%。[归约与适用范围](../architecture/NTT.md#短加权乘积的-warp-归约)

下表为未附加 profiler 的生产 `-tune`。固定加权、单 tile、warp tail、outer 上限 4、Graph16、B1=128，Edwards 使用 w6。每个条件交替启动两个版本，各运行三个独立进程，每进程精测五组、目标 150 ms。吞吐取三个进程的聚合 iter/s 中位数，增幅取三次配对比值的中位数。计时仅含 CUDA event 之间的阶梯或 NAF 列回放。

| 曲线 | 指数／点数 | 批量 | RTX 4070 Ti，iter/s | 配对增幅 | RTX 4060 Laptop，iter/s | 配对增幅 |
|---|---:|---:|---:|---:|---:|---:|
| Edwards | 127／8 | 128 | 2,093,149 → 2,620,510 | +25.7% | 1,559,133 → 2,143,590 | +36.1% |
| Edwards | 521／32 | 1 | 17,353 → 21,687 | +24.2% | 18,034 → 22,658 | +25.4% |
| Edwards | 521／32 | 32 | 547,621 → 685,018 | +24.3% | 521,082 → 674,369 | +29.1% |
| Edwards | 521／32 | 128 | 2,034,052 → 2,632,740 | +29.4% | 1,522,981 → 2,117,462 | +38.5% |
| Edwards | 1021／64 | 128 | 2,133,841 → 2,760,018 | +29.1% | 1,662,948 → 2,494,634 | +49.5% |
| Montgomery PARAM0 | 521／32 | 128 | 3,656,331 → 4,722,269 | +29.5% | 1,759,410 → 2,574,929 | +46.4% |
| Montgomery PARAM0 | 61／2 | 5 | 197,689 → 247,263 | +25.0% | 148,112 → 183,107 | +23.6% |

生产复验采用 M521、B1=1024、sigma 26–153、Edwards w6、相同变换形状，每卡交替运行三对完整批次。1485 列主循环的 CUDA event 中位数在 4070 Ti 上从 90.496 降至 71.716 ms，在 4060 Laptop 上从 120.862 降至 86.044 ms。配对吞吐分别提高 29.7% 和 40.0%。计时排除建曲线、建字典和结果回读。每对的 128 个保存点均一致，两卡均对全部 128 个点做了独立整数阶梯核对。

另用 129 条 Montgomery PARAM0 曲线验证坐标直写和尾块，每条末点均与基线和 Python 整数阶梯相同。13 个指数（32–1024 位）的进位和模平方共 26 组 GMP 对拍全部通过，覆盖直接执行、Graph 和跨路径续算。对 1024 位用例的新内核抽查 12 次启动，Compute Sanitizer 的 memcheck、racecheck 和 synccheck 均通过。

宽档的热点分布不同。同一 4070 Ti 上，以 0.71.7 生产进程对 M131071、8192 点、tile12、64 条 Edwards 曲线、B1=128、w6、Graph16 采一次节点时间线。前向 tile 占全部 kernel 时间的 25.3%，乘积逆向 tile 合计 25.9%，分段去权汇集占 18.2%，前后 outer pass 合计 13.6%，独立 pack 占 8.4%。该形状后续可优先对比 tile 深度对变换与 outer 合计开销的影响。

两程序均为 sm89、CUDA 13.3.73，驱动 610.88；基线与优化版可执行文件 SHA-256 前缀分别为 `b684e7381833` 和 `51b292782a78`。两卡同时扫描，GPU 利用率至少 50% 的 tune 遥测中，4070 Ti 为 2610 MHz、28.27–64.25 W（96 点，上限 285 W），4060 Laptop 为 1500 MHz、8.83–15.98 W（155 点，上限未报告）。生产复验和 Nsight 跟踪没有单独采功耗。原始命令、调优表、遥测、保存点、Nsight 报告与 `summary.json` 在 `data/experiments/stage1_warp_reduce_0718/`。

### 4096 至 8192 点加权变换

RTX 4070 Ti 上以 Edwards w6、B1=128、64 条曲线、tile10、outer 上限 4、Graph16 采集完整生产进程的 Nsight Systems CUDA 节点。每个程序和形状各取一条时间线。0.71.8 的 M81919／4096 点中，pack 与前向 outer 合计占 kernel 累计时间的 15.7%，M131071／8192 点占 18.9%。两种长度各有 562 次坐标打包可直接完成首趟 outer；初始化模数频谱另外执行一次独立 pack 和 outer。两类 kernel 与融合 kernel 的累计时间合计，分别从 9.735 降至 6.020 ms、从 19.752 降至 13.478 ms。M106531／5120 点的五个 1024 点平面直接执行前向 tile；热点包括分段去权汇集（24.2%）、逆向 tile（23.8%）和前向 tile（22.7%）。

固定相同形状，以未插桩的 `-tune` 比较 0.71.8 与各独立候选。B1=128、Edwards w6、Graph16、warp tail，单次精测五组、每组目标 150 ms。两版交替启动三对独立进程。下表吞吐为精测 CUDA event 的聚合 iter/s 中位数，增幅为三次配对比值的中位数。5120 点行固定合并访存 PFA，以相同布局比较位偏移计算。

| 指数／点数 | 前向分解 | 批量 | RTX 4070 Ti，iter/s | 配对增幅 | RTX 4060 Laptop，iter/s | 配对增幅 |
|---|---|---:|---:|---:|---:|---:|
| 81919／4096 | 2+10 | 8 | 65,396 → 72,871 | +11.8% | 40,046 → 44,284 | +9.5% |
| 81919／4096 | 2+10，仅融合前向 | 64 | 212,187 → 227,193 | +6.9% | 66,730 → 69,969 | +4.9% |
| 81919／4096 | 2+10，融合前向与分段归约 | 64 | 209,892 → 247,169 | +16.5% | 66,723 → 71,988 | +7.9% |
| 81919／4096 | 12，分段归约 | 64 | 240,462 → 254,885 | +6.0% | 75,107 → 77,436 | +3.1% |
| 81919／4096 | 12，分段归约 | 256 | 263,730 → 306,406 | +16.1% | 75,796 → 78,579 | +3.7% |
| 106531／5120 | radix-5+10 | 64 | 214,305 → 216,861 | +1.2% | 59,207 → 59,669 | +0.8% |
| 131071／8192 | 3+10 | 8 | 50,076 → 55,550 | +11.3% | 26,499 → 28,368 | +7.5% |
| 131071／8192 | 3+10 | 64 | 134,811 → 142,757 | +6.0% | 36,786 → 38,359 | +4.3% |
| 131071／8192 | 1+12 | 64 | 133,400 → 142,217 | +6.6% | 37,574 → 39,476 | +5.1% |

生产入口以 sigma 26–89 运行相同形状，计时为建字典后至结果回读前的主循环 CUDA event。三对独立批次中，每对的 64 个保存点逐个相同。tile10、B1=256（367 列）下，4096 点同时使用前向融合与分段归约时，生产配对吞吐在 4070 Ti 和 4060 Laptop 上分别提高 11.3% 和 7.8%。8192 点的前向融合分别提高 5.6% 和 4.3%。B1=512（745 列）下，4096 点 tile12 的分段归约分别提高 6.6% 和 3.1%，5120 点的固定位偏移分别提高 1.1% 和 0.8%。5120 点在 8 曲线时的 4070 Ti 调优结果波动较大。

4096 点全 tile 已将打包和前向变换合并，此时分段归约仍可改善吞吐。每批 32 条曲线时，在 M65537 上提前分段使两卡吞吐分别下降 0.8% 和 2.3%，M73729 上分别变化 +0.7% 和 −0.04%。0.71.9 仅在原生 Edwards 加权输入至少有 2560 个 32 位 limb、且每批至少 32 条曲线时为该长度提前分段。

两卡同时测量，驱动 610.88、CUDA 13.3.73、sm89。独立构建的 SHA-256 前缀依次为基线 `51b292782a78`、前向融合 `ef53892d6fb0`、固定位偏移 `8c3a41310381`、分段归约实验 `0d68568360af`。GPU 利用率达到 50% 的外层融合 tune 遥测中，4070 Ti 为 2610 MHz、63.56–226.77 W（177 点，上限 285 W），4060 Laptop 为 1500 MHz、15.51–41.17 W（164 点，上限未报告）。5120 点 tune 两卡分别为 23.48–205.95 W（153 点）和 12.79–38.34 W（156 点），4096 点 tile12 分段调优分别为 58.14–232.52 W（136 点）和 16.70–46.28 W（159 点）。tile10 同时启用两项优化的对照、生产和 Nsight 复验未另采功耗。调优表、时间线、保存点、逐轮时间及程序快照在 `data/experiments/stage1_mid_outer_0719/`。

#### 指定指数时 4096 点的精测覆盖

0.71.9 正式本机构建（SHA-256 前缀 `b56b885939f8`）使用空调优表，在两张卡上固定 Edwards w6、B1=128、64 条曲线、Graph16、outer 上限 4。对相同指数分别运行自动卷积、加权卷积自动选长，以及加权卷积显式定长。自动卷积对每族选择一个生产长度，然后按粗测吞吐筛选精测候选。显式加权卷积自动选长只保留首个可用长度。单指数入口和精测筛选见[调优器](../../src/cuda/stage1/ntt/tune.cpp)。

| 指数 | 自动卷积中加权 4096 点的记录 | 两种长度分别强制精测 | 4070 Ti，短长度 → 4096 点，iter/s | 4060 Laptop，短长度 → 4096 点，iter/s |
|---:|---|---|---:|---:|
| 32749 | 未入候选，线性 4096 点有粗测 | 2048、4096 | 459,378 → 285,771（−37.8%） | 166,981 → 89,314（−46.5%） |
| 65537 | 只有粗测，加权 2560 点有精测 | 2560、4096 | 274,969 → 253,199（−8.0%） | 96,203 → 80,696（−16.1%） |

定长对照按三对交替独立进程取中位数，每个进程使用 `--tune-exhaustive`，每个候选粗测两组、精测五组，每组目标 100 ms，取该长度最快精测计划的 CUDA event 吞吐。两卡的加权自动选长在这两个指数上均只测短长度。自动卷积在 M81919 精测了 4096 点，在 M106531 精测了 5120 点、粗测了 8192 点，在 M131071 精测了 8192 点。GPU 利用率达到 50% 的覆盖实验遥测中，4070 Ti 为 2610 MHz、79.92–207.26 W（152 点），4060 Laptop 为 1500 MHz、15.24–40.30 W（154 点）。原始表、条件和结果在同一证据目录的 `coverage_*`、`coverage-summary.json` 和 `power-coverage.csv`。

另固定 M65537、4096 点、tile12 和 64 条曲线，使用 0.71.8 与 0.71.9 正式本机构建交替测三对，每次精测五组、每组目标 150 ms。4070 Ti 的版本间配对吞吐中位数变化为 −0.32%（三对 −0.55% 至 +0.01%），4060 Laptop 约为 0.00%。该轮未另采功耗，逐对记录在 `backcheck*`。旧表 `data/experiments/stage1_tune_plot/1acab57f3132.toml` 的加权 4096 点有 7 行粗测和 10 行精测，峰值取自 M91291、90 条曲线、w10、B1=3,000,000。旧表的加权 8192 点仅有 5 行粗测。跨长度峰值涉及不同工作量和采样覆盖。

### 短逆变换

0.62.4 的完整 2–32 点逆变换在 warp 子组中融合逐点乘加和全部 DIT 层。128 条批量时每块处理两个曲线输出。原路径每个曲线输出占一个 512 线程块，新路径按长度使用 2–32 个线程且无需共享内存。见 [短逆变换内核与调度](../architecture/NTT.md#stage1-逐点乘加与逆变换-tile)。

RTX 4070 Ti 以同一 0.62.4 探针对 6 个线性和加权形状测试 1、16、32、65、128 条。每格保持相同点、变换参数和 Graph16，先预热 100 步，再以 CUDA event 计 384 步，两条路径交错各测三次。两轮各 30 格，末点均完全一致。32 条批量在两轮中的整段耗时减少 1.23%–7.08%，128 条减少 **10.34%–19.89%**，两轮中位降幅分别为 **14.16%** 和 **15.36%**。单曲线的 16 点加权和 32 点线性对照在两轮之间由慢转快，默认采用共享内存 tile。复测中 GPU 利用率至少 50% 的 11 个遥测样本均为 2610 MHz，板功耗 14.44–46.35 W，功率上限读数 285 W。原始数据和复测遥测位于 `data/stage1/ntt_rtx4070ti_0.62.4/short_inverse_ab*.csv`。

### 前向 tile 与进位

0.62.2 的候选筛选使用标识为 0.62.1 的诊断构建，在 GPU1 RTX 4060 Laptop 固定变换形状和 Graph16。合成输入预热 100 步，计时 128–384 步，每格交替三次，表中取 CUDA event 的中位数。单位为 µs／曲线／阶梯步，排除准备、回读与发布。三组筛选共 948 次计时，利用率至少 50% 的遥测点均为 1500 MHz，板功耗为 8.47–43.86 W。

| 指数 \(p\) | NTT 长度／tile 层数 | 曲线数 | 前向改动 | 每步耗时 | 耗时变化 |
|---:|---:|---:|---|---:|---:|
| 61 | 2／1 | 30 | 打包并直接做两点蝶形 | 1.540 → 1.334 | −13.4% |
| 127 | 8／3 | 30 | 缩小线程块 | 1.754 → 1.536 | −12.4% |
| 1021 | 64／6 | 30 | 打包并在 warp 内完成 | 1.617 → 1.524 | −5.8% |
| 4003 | 256／8 | 30 | 缩小线程块 | 2.147 → 2.041 | −4.9% |
| 8191 | 512／9 | 30 | 缩小线程块 | 2.923 → 2.863 | −2.0% |
| 58631 | 2560／9 | 30 | 读入与首两层 DIF 融合 | 12.860 → 12.244 | −4.8% |
| 262139 | 16384／12 | 1 | 读入与首两层 DIF 融合 | 193.296 → 187.624 | −2.9% |

Nsight Systems 2026.1.3 独立采集 8 条轨迹，每条统计计时区间内 128 步的 CUDA Graph 节点。64、2560 和 16384 点对照的前向 tile 分别为 12.68 → 9.26、95.29 → 75.97、46.24 → 40.66 µs／批／步。前两组各 30 条曲线，最后一组单曲线。16384 点优化后，逆向 tile 和 outer 分别占已记录 kernel 时间的 28.4% 与 18.8%。轨迹用于分项，整步吞吐采用独立 CUDA event 对照。

生产版本 0.61.7 和 0.62.2 在同卡固定长度、tile、Graph16、曲线数和连续 sigma，交替各测三次。七组覆盖 61–262139 位、B1=256 或 1024、单曲线及 27／30 曲线。整条阶梯的设备耗时减少 1.7%–17.5%。例如 30 条 PARAM0 在 M521 从 70.55 降至 62.68 ms，30 条 Edwards 在 M58631 从 142.39 降至 135.33 ms，单曲线 PARAM0 在 M106501 从 40.10 降至 33.08 ms。42 个批次的保存点与校验值逐组一致。GPU 利用率至少 50% 的采样点均为 1500 MHz，板功耗为 9.42–31.14 W。日志、save 和 CSV 在 `production_ab/`。

0.62.2 的五个 2560／5120 点单曲线边界样本在同一前向路径上提前分段进位并让 pack 消费摘要，每步耗时减少 1.8%–16.1%。106497 位、5120 点的轨迹中，carry 从 25.59 降至 15.41 µs／步，模加减从 14.15 降至 5.19 µs／步，pack 与五点变换合计增加 1.65 µs／步。去权与 limb 汇集单独耗时 12.62 µs／步。当前启用范围见下节。

40 项独立 GMP 对拍覆盖线性、二次幂加权和混合变换，并核对 Graph、直接提交和跨路径续跑。64 点和 2560 点的 `memcheck`、`synccheck` 均为零错误。生产入口另校验两类曲线的因子、末点、校验和及 16／32 曲线恢复。原始样本、验证日志与轨迹位于 `data/stage1/ntt_rtx4060laptop_0.62.2/`。默认路径见 [前向 tile 架构](../architecture/NTT.md#stage1-前向-tile)。

## 8192 点 Edwards 批量归约

0.71.7 在原生 Edwards、8192 点加权 NTT、98,305–114,688 位且每批至少 32 条曲线时提前使用分段进位。这段位宽的整数占 13 或 14 个 256-limb 段。每段在一个 CUDA block 内完成去权、limb 汇集和局部进位，再用段摘要完成跨段进位。[归约实现](../../src/cuda/stage1/ntt/ladder.cu)

固定代表指数 104449、B1=128、NAF w6、tile=12、outer=4、Graph=16，比较 0.71.6 与提前分段的 CUDA 构建。每个条件运行三对独立进程，交换前后版本的启动顺序。每进程精测 3 组，每组目标 125 ms。下列吞吐为精测 CUDA event 的聚合 iter/s，取三次运行中位数。增幅取三对吞吐比的中位数。

| 曲线／批 | RTX 4070 Ti 原路径 → 分段 | 配对增幅 | RTX 4060 Laptop 原路径 → 分段 | 配对增幅 |
|---:|---:|---:|---:|---:|
| 32 | 103,732 → 107,338 | +2.6% | 35,543 → 36,772 | +3.5% |
| 64 | 123,830 → 134,941 | +9.0% | 36,590 → 38,084 | +4.1% |
| 128 | 118,294 → 130,177 | +10.0% | 31,978 → 33,278 | +4.1% |
| 512 | 61,505 → 67,034 | +9.0% | 28,367 → 29,048 | +2.4% |

两卡在这些批量中均以 64 条吞吐最高。4070 Ti 在 8 曲线的分段试验下降 2.3%，16 曲线的三对结果有升有降。生产路径对这段位宽从 32 曲线开始启用。同一指数的原始调优表还记录了 5120 点混合加权方案，4070 Ti 在 w10、64 曲线时达到 200,012 iter/s，自动选型仍需比较两种长度。设备利用率至少 50% 的遥测中，4070 Ti 为 2610 MHz、33.8–194.0 W（88 点，功耗上限 285 W），4060 Laptop 为 1500 MHz、9.4–41.4 W（90 点，上限未报告）。

**按目标指数选择长度和批量。** 4070 Ti 的 0.71.6 范围 tune 文件只留存 5 条 8192 点加权行、4 条 16384 点加权行，全部为粗测。在同版本、B1=128、w10、outer=4、Graph=16、显存预算 6144 MiB 下，直接对 M131071 使用 8192 点、tile=10、64 曲线，测得 **142,244 iter/s**；M262139 使用 16384 点、tile=12、32 曲线，测得 **69,021 iter/s**。每个配置精测 3 组，每组目标 100 ms（M262139 为 125 ms），该轮未单独采集功耗。按 w10 在 B1=1,000,000 的 1,442,106 列折算，分别为 **10.14、20.89 秒／曲线**。按代表指数及变换长度取样的原投影为 23.38、51.96 秒／曲线。[原投影与实测图](STAGE1.md#rtx-4070-ti-调优吞吐投影0716)

生产入口另以 M104729、B1=128、sigma 26–89、w6、64 条曲线执行完整的 186 列，固定相同的 NTT 形状。三对独立进程的 CUDA 主循环中位数，4070 Ti 从 **97.418 降至 89.214 ms**，4060 Laptop 从 **325.430 降至 313.018 ms**。配对吞吐分别提高 **8.9%** 和 **4.0%**。该计时排除曲线构造、建字典和写存档，生产复验未另采功耗。每对的 64 个保存点均逐条相同，两卡各抽两条与独立整数阶梯核对。

输入 tune 快照为 `data/experiments/stage1_tune_plot/67c9789fd5e7.toml`。双卡逐次 TOML、配置、日志、三对汇总 `paired_results.csv` 和遥测 `power_{ab,extra}.csv` 在 `data/experiments/stage1_weighted_lengths_0716/`，生产复验使用其中的 `real{0,1,2}_{old,new}_g{0,1}_p104729_b64_B128/`。EXE 的 SHA-256 前缀分别为 `ae294415da25`（0.71.6 基线）、`2396f4d1c568`（分段筛选构建）和 `acfb769cfde8`（0.71.7 生产复验）。

## 加权归约与 16384 点单曲线调优

0.62.3 的专项试验在 GPU1 RTX 4060 Laptop 8 GiB、CUDA 13.3.73、sm89、MSVC 14.51.36231 上执行。归约候选使用标识为 0.62.2 的诊断构建，16384 点布局筛选使用标识为 0.62.1 的诊断构建并显式启用 0.62.2 数据流，Nsight 轨迹用 0.62.3 最终内核复测。诊断采集固定 NTT 形状和 Graph16，用同一组合成点预热 100 步，计时 160–384 步，确认轮交替测三次。单步结果为 CUDA event 中位数，批量样本除以实际曲线数。GPU 活跃时 SM 为 1500 MHz，诊断采集板功耗为 9.50–43.66 W。

### 加权归约

直接融合去权、limb 汇集与段内进位后，2560 点的三个单曲线样本每步耗时减少 3.0%–4.3%，5120 点的三个样本减少 0.8%–1.7%。在 262139 位、16384 点样本上直接融合使单曲线和 30 曲线耗时分别增加 3.9% 和 8.6%。分段共享内存缓存与缩短回卷扫描也做了对照。缓存的收益随形状波动，单独缩短回卷的变化为 −0.25% 至 +0.40%。生产直接融合只用于两档混合长度的合格单曲线。见 [单曲线融合归约](../architecture/NTT.md#单曲线融合归约)。

5120 点另以原先未分段的路径为对照，在 106497–114688 位的 21 个多曲线测试条件中，独立汇集加提前分段进位使每步耗时减少 1.8%–12.4%。106497 位、30 曲线从 25.795 降至 23.988 µs／曲线／步。2560 点、30 曲线提前分段则从 12.226 增至 12.859 µs／曲线／步。

Nsight Systems 2026.1.3 的单曲线轨迹各记录 128 阶梯步，每步少 3 个 Graph kernel 节点。去权、汇集与段内进位的 kernel 时间合计，2560 点从 19.93 降至 17.32 µs／步，5120 点从 21.24 降至 20.68 µs／步。跨段写回单独计时，两档均相差不到 0.06 µs／步。

### 16384 点布局搜索

三个指数各筛 40 种去重后的实际布局，覆盖 tile 层数与外层融合上限。随后以同一基线和入围布局复测，30 曲线对照使用同一组参数。表内单位为 µs／曲线／阶梯步。基线是正向 `2+12`，候选 `2+2+10` 将四个外层拆成两个 2 层 pass。

| 指数 \(p\) | 卷积 | 单曲线 `2+12` → `2+2+10` | 30 曲线 `2+12` → `2+2+10` |
|---:|---|---:|---:|
| 196613 | linear | 326.669 → 325.824 | 109.507 → 116.331 |
| 212993 | weighted | 189.957 → 186.864 | 74.307 → 80.823 |
| 262139 | weighted | 187.912 → 184.755 | 75.103 → 81.764 |

加权单曲线减少 1.6%–1.7%，30 曲线增加约 8.8%。生产的 16384 点加权单曲线自动调优比较这两套布局，按实测用时保存最快计划。批量与 linear 继续走各自的候选搜索。见 [调优与配置](../usage/STAGE1.md#cuda-全宽-ntt)。

262139 位单曲线的 Graph 轨迹显示，正逆 tile 合计从 93.27 降至 55.20 µs／步，outer 从 34.92 增至 69.51 µs／步。两项合计减少 3.48 µs／步。每趟 tile 的动态共享内存从 32 KiB 降至 8 KiB。

### 生产阶梯对照

两版 worker 使用相同的指数、起始 sigma 20260922、加权卷积和 Graph16。归约每组交替测三次，布局两组每套计划测五次。设备时间取完整阶梯 CUDA event 的中位数，曲线构造、变换准备、回读、检查与发布另计。布局两组在 0.62.3 内换计划，同形状的 0.62.2 对照相差小于 0.01%。GPU 利用率至少 50% 的 311 个遥测点均为 1500 MHz，板功耗为 9.90–33.61 W。

| 曲线 | 指数 \(p\) | NTT 长度 | 曲线数 | B1 | 设备耗时（ms／批） | 耗时变化 |
|---|---:|---:|---:|---:|---:|---:|
| Edwards | 58631 | 2560 | 1 | 1024 | 121.940 → 116.895 | −4.14% |
| PARAM0 | 106501 | 5120 | 1 | 1024 | 135.075 → 133.589 | −1.10% |
| PARAM0 | 106501 | 5120 | 4 | 1024 | 250.600 → 227.624 | −9.17% |
| PARAM0 | 106501 | 5120 | 30 | 512 | 574.471 → 534.235 | −7.00% |
| Edwards | 225287 | 16384 | 1 | 2048 | 556.705 → 546.311 | −1.87% |
| PARAM0 | 262139 | 16384 | 1 | 2048 | 554.197 → 544.994 | −1.66% |

8192 点单曲线、10240 点单曲线和 30 曲线、16384 点 30 曲线的同形状对照变化均小于 0.04%。78 次运行的存档末点逐组一致，校验值按各自曲线格式独立重算。另通过 48 项 GMP 对拍、Compute Sanitizer 的 `memcheck`、`synccheck`、`racecheck`，以及生产的因子、16／32 曲线断点续跑和 Stage2 交接测试。`--tune ntt --bits 262139` 在本次 16384 点定长扫描中为单曲线选出 `2+2+10`，为峰值批量 24 条选出 `2+12`。清空 tune 的短调优和后续读取 tune 均选中单曲线计划，显式 `outer_max=4` 选出 `2+12`。

原始证据在 `data/experiments/stage1_gather_outer_0623/`。`gather_candidates/`、`gather_edges/`、`batch_boundaries/`、`wrap_only/` 和 `search_baseline/` 保存筛选数据，`nsight_0623/profile.csv` 保存分项时间，`production_ab/runs.csv` 保存生产对照，`tune_final/` 保存调优表和使用日志，`production_validation.log` 与 `check_gmp_final.log` 保存正确性结果。

## 长度、pass 和 GPUOWL 形状

### 指数位宽与变换长度的阶梯

![最小安全加权 NTT 长度随指数位宽变化，包含 radix-5 长度](attachments/stage1-ntt-length-thresholds.png)

上图保留 0.60.0 矩阵所覆盖的位宽，按 `N≤p` 与保守系数界绘制最短安全加权长度。蓝线允许混合长度，橙线只允许二次幂，散点是当时线性或加权的生产选型。当前支持至 5242880 位，完整区间见[变换尺寸表](../usage/TUNE.md#ntt-and-transform-sizes)，收紧界的设备验证见[双卡加权自动选长矩阵](#双卡加权自动选长矩阵)。

### 加权 radix-5

加权卷积支持 `N=5·2^k`（`9≤k≤13`）。打包与首层 radix-5 融合，再对五段分别做二次幂正变换。逆向完成二次幂 DIT 后合并五点输出，继续执行逆权重与 limb 归约。原生路径可在首尾采用 PFA 置换，五个子变换间的 twiddle 表和乘法随之省去。五个混合档均可自动选长或显式指定。[radix-5 内核](../../kernels/cuda/stage1_ntt_radix5.cuh) · [CUDA 全宽 NTT](../usage/STAGE1.md#cuda-全宽-ntt)

#### 扩宽后的双卡 Edwards NAF 变体

0.70.0 在两个边界附近和混合长度覆盖区各取一个完整梅森数。**524309 位时，两张卡的 1 条和 8 条曲线均以 32768 点加权二次幂最快。900001 位时，40960 点混合长度在全部实测批量上领先。1048573 位时，40960 点过不了系数界，65536 点加权二次幂均快于 131072 点线性卷积。** 对固定 N 继续拆小 outer radix，收益随设备和批量变化。[逐格中位数、范围及实际层序列](../../data/benchmarks/stage1_ntt_128segments/naf.csv)

下表是 M900001 的 **µs／NAF 列／有效曲线**，越低越好。B=1 直接给出单曲线延迟。线性 N=131072；两列加权二次幂均为 N=65536，正向层分别是 `4+12` 和 `2+2+12`；后三列均为 N=40960，正向层为 `r5+1+12`。普通 radix-5 使用 twiddle，直接 PFA 在各线程内按置换读写，合并访存 PFA 使用共享内存排列连续地址。三种五点实现只改变 radix-5 的路径位。

| GPU | B | 线性 | 加权二次幂 | 加权二次幂，小 outer | radix-5 | 直接 PFA | 合并访存 PFA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 4070 Ti | 1 | 606.03 | 199.89 | 195.43 | 156.93 | 156.68 | **149.35** |
| RTX 4070 Ti | 4 | 404.20 | 91.71 | 96.80 | 62.01 | 73.96 | 62.06 |
| RTX 4070 Ti | 8 | 383.82 | 69.89 | 71.63 | 49.95 | 57.66 | **48.11** |
| RTX 4070 Ti | 16 | 511.41 | 66.37 | 71.11 | 44.26 | 52.13 | **42.55** |
| RTX 4060 Laptop | 1 | 1750.59 | 348.67 | 351.31 | 268.33 | 286.86 | **262.35** |
| RTX 4060 Laptop | 4 | 1513.16 | 252.37 | 265.26 | 172.51 | 185.51 | **169.00** |
| RTX 4060 Laptop | 8 | 1543.36 | 245.67 | 257.59 | 163.61 | 175.31 | **160.08** |
| RTX 4060 Laptop | 16 | 1639.00 | 255.77 | 285.04 | 161.27 | 172.20 | **157.70** |

M900001 的合并访存 PFA 从 8 条增至 16 条，4070 Ti 的聚合吞吐提高 13.1%，4060 Laptop 提高 1.5%。以表内实测峰值为分母，4060 Laptop 的 8 条已达 98.5%，4070 Ti 的 8 条为 88.4%。两卡的最高档都在扫描右端，超过 16 条的峰值留待设备批量矩阵验证。4070 Ti 在 B=4 时，普通 radix-5 和合并访存 PFA 的中位数仅差 0.08%。

| 完整梅森指数 | B | 4070 Ti 加权二次幂／最快混合／线性 | 4060 Laptop 加权二次幂／最快混合／线性 |
| ---: | ---: | ---: | ---: |
| 524309 | 1 | 143.36／150.96／340.08 | 232.02／254.49／770.77 |
| 524309 | 8 | 40.31／45.86／156.62 | 123.23／149.64／586.48 |
| 1048573 | 1 | 199.57／—／739.39 | 351.31／—／2086.92 |
| 1048573 | 8 | 71.31／—／459.79 | 252.06／—／1864.92 |

两端表取各组最快的已测中位数，单位与上表相同。524309 位的线性长度为 65536，混合长度为 40960。两个输入的取样 B 均为 1 和 8。

2026-11-20 使用 Windows CUDA 13.3.73、sm89、MSVC 14.51、驱动 610.88。探针 SHA-256 为 `263bc5f4bf7353e3e4478a88e183e51c38de2a3fae9c6bff53d4598ad72c95a9`，链接生产 `edwards_naf`。统一使用 Atkin–Morain Edwards、连续 sigma 从 26 开始、B1=128、48LCM、w6、GPU 建表、tile 12 和 Graph 上限 16。每轮在同一进程换序测量各变体，每次重置起点跑两遍，取第二遍主循环 CUDA event；三轮取中位数。每遍 186 列、26 个非零列，排除构造、字典、Graph 准备、结果归一化与发布。84 个条件共 252 个计时样本，各输入和批量下的三份 XYZ 坐标数组跨实现、跨轮逐 limb 一致。每 250 ms 采样，两卡在各自实验期间利用率至少 50% 的样本分别为 157、530 个。4070 Ti 12 GiB 为 2610 MHz、41.53–146.06 W，4060 Laptop 8 GiB 为 480–1500 MHz、2.87–49.74 W。[探针、采集脚本、各轮日志与遥测](../../data/experiments/stage1_ntt_128segments/)

#### 2560 至 20480 点的参考测量

2026-11-09 在 GPU1 RTX 4060 Laptop（CUDA 13.3、sm89、驱动 610.88）用 0.60.1 对 13 个指数交替比较两种加权长度。每组各三次，PARAM0、B1=256、24 条曲线、Graph 16，取 ladder CUDA event 除以实际步数和批量。GPU 利用率至少 50% 的样本中，SM 为 1500 MHz，功耗 9.83–34.33 W（中位 17.24 W），温度 45–55 °C。78 批次的同输入存档及校验值一致。

| 指数 p | 二次幂 → 混合长度 | µs/iter/曲线 | 耗时下降 |
|---:|---:|---:|---:|
| 58631 | 4096 → 2560 | 20.14 → 17.64 | 12.41% |
| 115201 | 8192 → 5120 | 43.01 → 31.57 | 26.60% |
| 225287 | 16384 → 10240 | 93.06 → 67.63 | 27.33% |

其余九个缩短长度的对照慢 8.93%–135.16%。在 M262139 上显式增至 20480 点作为对照，慢 15.26%。原始数据在 `data/experiments/stage1_ntt_radix5_0601/`，统计表在 `data/benchmarks/stage1_ntt_radix5_0601/radix5-vs-binary.csv`。

### 0.60.2 全位宽复测与精确边界

2026-11-09 在 GPU1 RTX 4060 Laptop 使用 ECM-ELF 0.60.2（CUDA 13.3、sm89、驱动 610.88）复测历史 26 个指数，另加三个混合档的代表指数与 12 个边界点。实际 PARAM0 输入使用 B1=1024 或 10000，批量为 24 或 32。每个混合档分别测起点前一位、起点、终点和终点后一位。精确边界用同版生产选型器与阶梯内核执行 24 条合成状态、1478 步，固定活跃批量，省去生产任务的周期检查。合成样本在图和 CSV 中单独标记。

每个位宽先用 `auto` 生成独立 tune。纯二次幂对照取同批量、同次调优中吞吐最高的线性或加权二次幂计划。完成短测后，交替启动 `auto` 和固定二次幂各三次，确认 `auto` 命中缓存并记录实际长度。指标为 `1000 × ladder device_ms / (steps × 活跃批量)` 的中位数。246 个计时样本的同输入存档或合成末点摘要一致。GPU 利用率至少 50% 的遥测样本中，SM 为 1500 MHz，功耗 6.46–41.91 W（中位数 22.85 W），温度 46–60 °C。

![0.60.2 全位宽 Stage1 NTT auto 与纯二次幂对照](attachments/stage1-ntt-auto-vs-binary.png)

![三个 radix-5 档在精确边界处的每步耗时和实际长度](attachments/stage1-ntt-auto-boundaries.png)

三个混合档的起点和终点都选中混合长度。每个区间前后相邻一位均选回二次幂，与对照的长度相同。

| 边界指数 p | `auto` 长度 | 纯二次幂长度 | `auto` µs/iter/曲线 | 纯二次幂 µs/iter/曲线 | 耗时下降 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 53,249 | 2,560 | 4,096 | 16.65 | 19.59 | 14.98% |
| 64,000 | 2,560 | 4,096 | 18.04 | 20.22 | 10.77% |
| 102,401 | 5,120 | 8,192 | 30.00 | 41.22 | 27.22% |
| 128,000 | 5,120 | 8,192 | 35.26 | 45.81 | 23.03% |
| 204,801 | 10,240 | 16,384 | 64.70 | 89.94 | 28.06% |
| 245,760 | 10,240 | 16,384 | 71.98 | 95.67 | 24.77% |

三个实际 PARAM0 代表指数也选中混合长度。58631、115201 和 225287 位的每步耗时分别由 20.14、43.02、93.05 降至 17.65、31.58、67.61 µs/iter/曲线，节省 12.39%、26.60%、27.33%。其余 32 个条件的两路中位数差在 0.24% 以内。

原始日志、逐位宽 tune 和样本在 `data/experiments/stage1_ntt_auto_matrix_0602/verified/`，统计表在 `data/benchmarks/stage1_ntt_auto_matrix_0602/by-width.csv`。复现入口见 [边界探针构建](../../tools/build/test/build_stage1_ntt_auto_probe.ps1)、[采集脚本](../../tools/bench/bench_stage1_ntt_auto_matrix.py)和 [绘图脚本](../../tools/bench/plot_stage1_ntt_auto_matrix.py)。

### 二次幂内核形状

线性后端的自动计划先从 31 到 16 找满足精确性不等式的最大整数 b，再取最小满足 `L≥2c+1` 的二次幂。两段 c-digit 乘积最多有 `2c−1` 个非零卷积系数；`2c+1` 是实现预留的零尾，供进位与提取。以 8191 位为例，b=27、c=304、`L=1024`。长度只随模数位宽和精确性条件变化；B1、曲线数、Graph 窗口和 tile 都不改变 L。Stage2 多项式 packing 的槽宽模型不用于这里。

设 `k=log2 L`，Goldilocks 域的正向根取 `ω=7^((Q−1)/L) mod Q`；逆根为 `ω⁻¹`。每个频域位置存一个 64 位域元素。每次正向用 DIF，逆向用 DIT，沿同一内部频域排列做点乘，因此不单独做一次全局位倒序。`tile=t` 是最后 t 层的融合尺寸，单块处理 `2^t` 个元素，占 `8·2^t` 字节动态 shared memory；现有实验中 tile block 为 512 线程。此前的 `k−t` 层拆成 outer pass，实验限制每个 outer 最多融合 4 层，radix 最大 16；根表按形状缓存。tile 内用 shared radix-4/2 与 warp shuffle 尾部，逆向 tile 同时完成点乘与 `L⁻¹` 缩放。正向 `outer→tile`，逆向 `tile→outer`；当 `t=k` 时，每个方向只需一个 tile pass。见 [计划](../../src/cuda/ntt/runtime.cpp#L345)、[变换调度](../../src/cuda/ntt/runtime.cpp#L602)及 [tile](../../src/cuda/ntt/device/tile.cuh#L157)。

GPUOWL/PRPLL 以 `W:M:H` 三个维度定义形状。`NWORDS=2WMH` 是整数 word 数，`ND=WMH` 是复数或扩域元素数，每个元素装两个 word。平均 `bpw=p/NWORDS`，实际分为相邻的大小字，IBDWT 权重让卷积在梅森模数上直接循环。`bestFits()` 按 `minBpw` 和 `maxBpw` 筛选形状，再参考 `tune.txt`。最小形状 `256:1:256` 为 131072 个整数 word。各算术类型的最低指数与上下限来源见 [GPUowl NTT](../reference/GPUOWL_NTT.md)。

| 阶段 | ECM-ELF 本实验 | GPUOWL/PRPLL 本地副本 |
|---|---|---|
| 前端 | 定宽补零或变宽加权打包，先做外层 DIF | `fftP` 加大小字权重并做 width 正向 |
| 中端 | 可选 outer pass 融合高位层；shared/warp tile 完成最内层；inverse tile 融合频域乘积与缩放 | `fftMiddleIn` 做中间方向、twiddle 和转置；`tailSquare` / `tailMul` 做 height 正向、配对运算、height 逆向；`fftMiddleOut` 逆中段与转置。本地部分奇数 MIDDLE 可用 PFA |
| 后端 | 逆 outer，线性后端按第 p 位折叠，加权后端逆权重并回卷，最终输出规范整数坐标 | `fftW` 及 carry 路径逆 width、逆权重、按类型做舍入或 CRT、回卷进位。连续平方可用 `carryFused` 输出下一轮已完成 width 正向的状态 |
| 数域 | 单 Goldilocks 素域，按整系数上界保证精确恢复 | 可选 FP64、GF61、GF31/GF61 与浮点混合等；按类型走扩域根、CRT 和/或浮点舍入 |

两者都融合多层 butterfly、缓存 twiddle、尽量减少显存往返，也可以减少提交开销。本实验的 Graph 减少提交，跨点运算依赖层仍回到规范整数；GPUOWL 的 `LEAD_WIDTH`/`LEAD_MIDDLE` 是实际数据状态，能跳过已经计算的变换阶段。不要把两边同名 `tail`、`bpw` 或长度数字当成同一单位。细节与本地源文件索引见 [GPUOWL NTT](../reference/GPUOWL_NTT.md)。

### 同卡完整模平方与 PRPLL

采用相同的完整梅森模数，测一次 `x ← x² mod (2ᵖ−1)` 的墙钟时间，包含打包、变换、逐点平方、逆变换及 carry 归约。GPU1 RTX 4060 Laptop 固定 1500 MHz，活跃样本整卡功耗中位数约 18.6 W。两程序交替，每格 3 次取中位数。ECM-ELF 用包含 0.61.5 加权算术的独立探针和 Graph16，预热 100 次、计时 2000 次。PRPLL `v8.0-683-g481d11ae` 用 CUDA FP32 `53:256:1:256:202`，原生 PRP 计时含 380 次模平方与块间的一次校验乘法。表中 PRPLL 的形状使用 131072 个整数 word。[PRPLL `timePRP` 源码](https://github.com/gwoltman/gpuowl/blob/481d11ae/src/Gpu.cpp)

| 指数 \(p\) | PRPLL FP32 单路，µs／次 | ECM-ELF 长度 | ECM-ELF 单路，µs／次 | ECM-ELF 24 路，µs／次／路 |
|---:|---:|---:|---:|---:|
| 225287 | 88.1 | 10240 | 35.21 | 5.19 |
| 225287 | 88.1 | 16384 | 56.97 | 7.90 |
| 262139 | 86.8 | 16384 | 56.37 | 7.99 |

PRPLL 在两个指数上的样本范围分别为 86.1–89.0 和 86.3–92.9 µs。GPUOwl 类型 1／2／4 的最短形状从 393,216 位起，高于这组实验当时的 ECM-ELF Stage1 上限 262,144 位。表中 24 路列用于读出 ECM-ELF 的批吞吐，点公式的阶梯步另行计时。原始样本、PRPLL 日志及 NVML 数据在 `data/experiments/fft_ntt_20261111/square_grid/`。[GPUOwl 最短原生形状复测](../reference/GPUOWL_NTT.md#最短原生形状复测)

### 约 50 万位的 GPUOwl 混合 NTT 对照

2026-11-19 使用 GPU1 RTX 4060 Laptop（8 GiB，驱动 610.88）交替测量完整梅森模平方。ECM-ELF 探针以 `0.69.11` 和含 64 段扩展的工作区构建，链接生产 `ladder.cu`。每个最终形状测三次，单次预热 100 步后计时 2000 次 `x ← x² mod (2ᵖ−1)`，含打包、正逆变换、频域平方和规范进位。先在 tile 层数 8、10、12 中筛选，再用选定值复测。GPUOwl 使用 CUDA PRPLL `v8.0-683-g481d11ae`，固定 `256:1:256:202`，每种类型独立调优三次。`quick=10` 的计时段包含 380 次平方及一次块间校验乘法，最后一次校验在计时之后。这里各类型都走长进位，逐次提交平方。 [GPUOwl 原生计时](https://github.com/gwoltman/gpuowl/blob/481d11ae/src/Gpu.cpp#L3183-L3278)

下表是单路墙钟中位数，单位为 µs／次。GPUOwl 括号内为三次调优结果的范围。ECM-ELF 使用 Graph16。

| 指数 \(p\) | ECM 加权 20,480 | ECM 加权 32,768 | ECM 线性最短档 | GPUOwl 3261 | GPUOwl 3161 | GPUOwl 323161 | GPUOwl FP32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 393,241 | 42.90 | 62.63 | 63.49（32,768 点） | 207.4（204.0–321.4） | 181.6（170.1–220.3） | 235.0（230.0–238.3） | 98.2（95.6–100.8） |
| 500,009 | 系数越界 | 62.77 | 89.70（65,536 点） | 231.4（178.0–251.2） | 215.6（186.1–282.4） | 235.9（230.0–350.0） | 124.1（98.8–177.6） |
| 524,287 | 系数越界 | 62.48 | 89.70（65,536 点） | 278.5（200.2–325.0） | 334.0（210.7–414.1） | 235.9（226.0–246.9） | 146.6（119.3–195.9） |

500,009 和 524,287 位使用加权卷积比线性最短档少约 30% 墙钟时间。两档在 20,480 点时，即使采用完整梅森余数的收紧无符号界，系数上界也分别为 Goldilocks 模数的 1.143 倍和 5.999 倍。32,768 点将最大 digit 宽度降到 16 位。两档关闭 Graph 后分别为 131.93 和 134.50 µs，交替的 Graph16 控制分别为 62.78 和 62.47 µs。单路差距中有相当一部分来自提交方式。在 524,287 位，24 路加权吞吐为 14.60 µs／次／路，相当于单路的 4.28 倍聚合吞吐。线性和加权的合成末态摘要一致，三个加权档的进位边界分别通过四路 GMP 对拍。 [加权系数界](../../src/cuda/stage1/ntt/weighted.cuh#L30)

GPUOwl 短测排序随样本变化，因此在 524,287 位固定各类型的中位调优行，另跑一轮 8,000 步真实 PRP。每 2,000 步记录一个墙钟区间，剔除首段启动开销，后三段包含运行中的校验累积和进度输出相关开销。`3261`、`3161`、`323161` 的中位数分别为 170.0、169.4、224.2 µs／步，FP32 为 96.1 µs／步。`3261` 三段为 321.9、166.8、170.0 µs／步。四种类型的末步校验均通过，低 64 位余数一致。用稳态 PRP 对照，ECM-ELF Graph16 的单路时间约为三个混合方案的 28%–37%，关闭 Graph 后约为 60%–79%。 [PRP 计时与校验](https://github.com/gwoltman/gpuowl/blob/481d11ae/src/Gpu.cpp#L3457-L3550)

GPUOwl 的最短原生形状有 131,072 个整数 word，每通道有 65,536 个复数或扩域元素。两个 50 万位附近的指数只使用 3.81–4.00 位／word。`3261` 用 FP32 与 GF(M61²) 做重构，`3161` 用 GF(M31²) 和 GF(M61²) 做精确 CRT，`323161` 再用 FP32 扩展双域重构范围。同一形状下，两种双通道方案的合计频谱各约 1.5 MiB，三通道方案约 2 MiB，ECM-ELF 单个 32,768 点 Goldilocks 频谱为 256 KiB。这些是按元素大小计算的频谱体积。由此推断，GPUOwl 的额外精度在这两个指数上缺少足够短的形状来抵消多通道成本。该结果对应冻结的 GPUOwl 构建，后续版本已有 GF61 旋转因子布局调整。 [GPUOwl 类型](https://github.com/gwoltman/gpuowl/blob/481d11ae/src/FFTConfig.h#L26-L57) · [形状限制](https://github.com/gwoltman/gpuowl/blob/481d11ae/src/FFTConfig.cpp#L138-L148) · [后续 GF61 调整](https://github.com/gwoltman/gpuowl/commit/ff9b725)

NVML 以 150 ms 采样，驱动未报告此卡的功耗上限。主测试活跃样本的 SM 频率为 210–1500 MHz。最终测量进程内，筛选频率为 1500 MHz 且利用率至少 50% 的样本，ECM-ELF 的整卡功耗中位数为 13.85 W（14 个点），GPUOwl 为 8.70 W（100 个点），后者覆盖整个调优进程。ECM Graph 对照和 GPUOwl PRP 长跑的活跃样本均为 1500 MHz，整卡功耗中位数分别为 11.81 W（22 个点）和 16.30 W（31 个点）。原始计时、调优行、频率和二进制 SHA-256 位于 `data/experiments/stage1_ntt_500k_gpuowl/` 下的 `matched/`、`controls/`、`prp_control/` 和构建清单中。固定形状探针及运行脚本同目录保留。

### 50 万位 Edwards 列吞吐与 32768 点热点

RTX 4070 Ti，ECM-ELF 0.71.12（本机构建 SHA-256 前缀 `eaa6972bb60e`），固定加权 32768 点、Graph16、Edwards w6、B1=128、起始 sigma 26。生产输入为 M500009，每批运行 186 列。各取三个独立进程主循环 CUDA event 时间的中位数，排除字典准备、建图和回读。1、16、32 条曲线分别为 26.669、98.745、188.717 ms，按批内曲线列数分摊为 143.38、33.18、31.71 µs／列。同期固定长度的 `-tune` 在该档连续上限 p=786432 取样，粗测两组、精测五组、每组目标 100 ms，同三档最快精测分别为 6229、26197、26847 iter/s。

M500009、32 曲线、tile12 的一次 Nsight Systems 全进程 CUDA 节点时间线中，逆向乘积 tile、前向 tile、加权段内归约分别占累计 kernel 时间的 24.14%、22.39%、17.45%。独立 pack 占 9.35%，前向 outer 占 8.54%，各启动 563 次，前向分解为 3+12。采样未记录功耗或锁定频率。配置、调优表、生产日志、时间线在 `data/experiments/stage1_prpll_compare_20261121_150125/`。

**32768 点的打包融合。** 0.71.13 在单趟 radix-8 outer 接 4096 点前向 tile、且打包无需解析延迟进位时，直接在寄存器内变换八个加权 digit。4070 Ti 上复测上述 32 曲线工作负载，562 次坐标 pack 与 562 次 outer 合并为 562 次内核启动。模数初始化另保留一次 pack 和一次 outer。融合内核每线程使用 46 个寄存器，时间线报告每线程 local memory 为 0。按 60,672 个变换各省一次 32768 个 64 位系数的写入和读回，逻辑中间数组访问减少 29.625 GiB。硬件性能计数器未授权，实际 DRAM 字节数待测。

以 0.71.12（`eaa6972bb60e`）和 0.71.13（`43fe75f9b046`）固定相同分解和 Graph16，交替三对独立进程，取配对吞吐比中位数。4070 Ti 生产 M500009、B1=128、w6、16／32 曲线分别提高 **5.17%／6.18%**，32 曲线主循环中位数由 188.558 降至 177.664 ms。单曲线在此输入使用延迟进位，走原路径。以单独空表对档位上限 M786432、相同批量运行 `-tune`（每候选粗测两组、精测五组，每组目标 100 ms），4070 Ti 分别提高 4.33%／6.04%，4060 Laptop 分别提高 2.16%／6.42%。生产对照的所有曲线保存点一致。

4060 Laptop 的生产 M500009、32 曲线批次波动较大，首轮三对中位数为 −10.12%，七对复验为 +14.27%，单对从 −49.8% 到 +191.6%。该设备的生产增幅仍待在稳定负载下确认。部分测量期间利用率至少 50% 的遥测为 4070 Ti 2610 MHz、40.06–174.34 W（18 点），4060 Laptop 1500 MHz、17.32–50.08 W（187 点）。配置、逐轮计时、保存点和 CUDA 时间线见 `data/experiments/stage1_radix8_0713/`。

### 32768 点 Edwards 字典乘法的正逆 tile 融合

在 M500009、32 条曲线、Edwards w6、B1=256、Graph16、前向 3+12 下，对 0.71.13 与 0.71.14 原型各取一条完整 CUDA 节点时间线。两版的 kernel 序列可逐项对应，其中 65 对前向 tile 和逆向乘积 tile 在新版各用一次 `dictionary_product_tile` 完成，总启动数从 6640 降至 6575。4070 Ti 上这 65 对的累计时间由 7.036 + 12.835 ms 降至 15.082 ms。每线程 38 个寄存器，时间线报告每线程 local memory 为零。按 8320 个 32768 点变量频谱各省一次写出及读回计算，逻辑访问减少 4.0625 GiB，未采集实际 DRAM 字节数。4060 Laptop 上同组节点由 36.657 + 37.688 ms 降至 71.694 ms。

未插桩 A/B 使用独立进程和空 tune 表，交替顺序，统计各对吞吐比的中位数。生产以 sigma 26 起算，测五对 M500009、B1=256 的 GPU 主循环，排除字典准备和回读，每对的全部保存点、校验值和因子记录相同。定长 `-tune` 在上限 M786432 测三对，每次两组粗测、五组精测，每组目标 200 ms。

| GPU | 批量、NAF 窗口 | 生产吞吐变化 | 调优吞吐变化 |
|---|---|---:|---:|
| RTX 4070 Ti | 32，w2 | +2.04% | +1.78% |
| RTX 4070 Ti | 32，w6 | +1.07% | +0.76% |
| RTX 4070 Ti | 16，w6 | +0.49% | +0.51% |
| RTX 4060 Laptop | 32，w2 | −7.57% | +0.57% |
| RTX 4060 Laptop | 32，w6 | +1.34% | −0.16% |
| RTX 4060 Laptop | 16，w6 | +0.55% | −0.15% |

4060 Laptop 在本轮独立测试停止后仍观测到 98% GPU 利用率。其 32 曲线 w2 生产配对变化介于 −38.23% 与 +1.41%，该卡的端到端收益需在独占条件下复验。4070 Ti 另测 w6、2 和 8 条曲线，五对中位数分别为 −1.41% 和 +2.31%，默认从 8 条曲线启用。主矩阵二进制 SHA-256 前缀为 `43fe75f9b046` 和 `9eec5dc74842`；利用率至少 50% 时，4070 Ti 为 2610 MHz、33.53–220.97 W（175 点），4060 Laptop 为 1500 MHz、14.50–50.45 W（767 点）。小批量另测未采功耗。收窄批量分派后的最终构建（SHA-256 前缀 `416caea441fb`）在 4070 Ti 的 M500009、32 曲线、w6、B1=256 再测五对，主循环中位数由 348.597 ms 降至 344.663 ms，配对吞吐提高 1.13%，每对的保存点和因子记录均一致。该次复验未另采功耗。逐对计时、配置、保存点及剖析证据在 `data/experiments/stage1_tile_boundary_0714/`。

### 加权归约索引表压缩

RTX 4060 Laptop（8 GiB，驱动 610.88）以 CUDA 13.3、sm_89 的本地生产构建交替对照 0.76.12 与 0.76.13。固定 Edwards NAF6、Graph16、outer radix 上限 4、起始 sigma 26 及各行的长度和 tile。每组配置各测三次，表中取中位数。两个耗时更长的复测各测五次。吞吐量按 `列数 × 曲线数 / CUDA event 设备时间` 计算。计时涵盖 Stage1 阶梯，建表、初始化、读回和存档分别计时。所有配对的曲线保存点及校验值一致。

| 指数 | 长度 | tile 层数 | 曲线 | B1 | 0.76.12 iter/s | 0.76.13 iter/s | 变化 | 计划用量减少（字节） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13,781 | 512 | 9 | 300 | 512 | 640,449 | 646,486 | +0.94% | 6,896 |
| 16,381 | 768 | 8 | 300 | 512 | 516,476 | 519,370 | +0.56% | 8,192 |
| 65,537 | 2,560 | 9 | 1 | 8,192 | 9,383 | 9,075 | −3.28% | 32,784 |
| 70,001 | 3,072 | 10 | 96 | 512 | 107,592 | 109,280 | +1.57% | 35,008 |
| 104,729 | 5,120 | 10 | 64 | 512 | 54,638 | 55,650 | +1.85% | 52,368 |
| 524,287 | 32,768 | 12 | 4 | 4,096 | 7,526 | 7,424 | −1.35% | 262,144 |
| 3,608,153 | 262,144 | 12 | 2 | 256 | 911 | 905 | −0.70% | 1,804,080 |

索引表从 24 降至 8 字节／limb。3.6M 位形状的共享表少占 1.72 MiB，约为该配对计划用量的 0.45%。吞吐收益主要出现在所测的几个短、中档多曲线配置。2560 点单曲线与 32768 点的回退在延长采样后仍存在。

NVML 约每 150 ms 采样。利用率至少 50% 的样本均为 1500 MHz，主矩阵的整卡功耗为 10.37–33.70 W（141 个点），长测为 2.71–28.46 W（288 个点）。驱动未报告功耗上限。两轮二进制 SHA-256、设备计时、保存点和遥测位于 `data/experiments/stage1_gpuowl_reuse/{ab_final,ab_long_final}/`。 [索引表布局](../architecture/NTT.md#加权归约索引表)

## 生产路径选型实测

0.59.1 的 `ecm_cuda` 本地构建使用 CUDA 13.3 / sm_89。测试设备为 GPU1 RTX 4060 Laptop（24 SM、8 GiB，驱动 610.88），未调整频率或功耗上限。200 ms 采样中，利用率至少 20% 的 1795 个样本均为 1500 MHz，设备功耗为 1.78–43.28 W，温度为 62–75 °C。驱动未报告功耗上限。

使用完整 `2^p−1`、B1=256、LCM、连续 sigma 从 11 起，每档测 1、4、8 条曲线。先在固定 Graph 窗口下筛 tile 和外层融合宽度，再用最快两组测试 16／32 位窗口与 warp 尾层。每个进入复测的配置含基线均取 3 个独立进程的设备 event 中位数，共 240 个初筛和 1023 个复测进程。计时从设备缓冲区和 Graph 就绪开始，包含阶梯、变换、归约和提交间隔，排除曲线与标量准备、Graph 构建、末点回读和发布。每个候选的 save 与 CPU 标量或独立 GMP 参考逐条核对 sigma、X 和 checksum。

下表为 ms/批，箭头右侧是自动表实际采用的配置耗时。基线为最多 12 层的 tile、外层上限 4、16 位窗口和启用 warp 尾层。候选中位数至少降低 3% 才替换基线。65536 是同一最大位宽输入的显式补零长度。

| NTT 长度 | p | 1 条 | 4 条 | 8 条 |
|---:|---:|---:|---:|---:|
| 8 | 61 | 18.11 | 18.09 | 18.40 |
| 16 | 127 | 18.54 | 18.67 | 18.89 |
| 32 | 251 | 19.43 | 19.59 | 19.89 |
| 64 | 521 | 19.45 | 19.58 | 20.10 |
| 128 | 1279 | 20.06 | 20.41 | 21.37 |
| 256 | 2539 | 21.36 | 21.61 | 23.08 |
| 512 | 4003 | 23.14 | 24.00 | 26.45 |
| 1024 | 8191 | 27.36 | 29.35 | 35.76 |
| 2048 | 16001 | 38.52 → **34.56** | 43.09 | 56.92 |
| 4096 | 32749 | 61.67 → **48.71** | 72.88 → **69.95** | 102.17 |
| 8192 | 65521 | 89.16 → **79.53** | 132.14 → **127.91** | 196.64 |
| 16384 | 131071 | 148.46 | 271.38 | 440.34 |
| 32768 | 262139 | 329.74 | 633.39 | 1064.08 |
| 65536 | 262139 | 407.77 | 921.39 | 1716.67 |

| NTT 长度 | 活跃曲线 | tile 层数 | outer 上限 | Graph 窗口 | warp 尾层 | 耗时降低 |
|---:|---:|---:|---:|---:|:---:|---:|
| 2048 | 1 | 8 | 4 | 32 | 开 | 10.3% |
| 4096 | 1 | 8 | 4 | 16 | 开 | 21.0% |
| 4096 | 4 | 10 | 4 | 16 | 开 | 4.0% |
| 8192 | 1 | 10 | 2 | 32 | 开 | 10.8% |
| 8192 | 4 | 10 | 4 | 32 | 开 | 3.2% |

这些内置线性档按 RTX 4060 Laptop、NTT 长度和批量使用。2、3、5、6、7 条在有数据时复用下文短标量探针的 tile 选型，其余条件使用便携配置。可固定 `ntt_convolution = "linear"`、`ntt_profile = 1` 比较基线，或显式设置 `ntt_*`。最优项随曲线数和标量规模变化，表内结论限于已测条件和候选。

生产验收覆盖大小写和数字算法选择、Graph／直接提交、64 位 sigma、CGBN 保存点、构造与末点因子、无效形状拒绝、实际中断后换参数恢复，以及无因子任务的 Stage2 交接。命令见 [验收脚本](../../tools/test/test_stage1_ntt_production.py)。运行时档位见 [profiles.h](../../src/cuda/stage1/ntt/profiles.h)。

调参可运行 [bench_stage1_ntt_production.py](../../tools/bench/bench_stage1_ntt_production.py)，指定 `--exe`、独立探针 `--probe` 和新的 `--output`；额外长度可指定 `--length` 并用 `--reuse-oracle` 复用已校验的同输入参考。原始数据位于 `data/experiments/stage1_ntt_production_0591/` 的 `tuning/`、`tuning_wide/`、`tuning_65536/`，汇总在 `data/benchmarks/stage1_ntt_production_0591.json`。

## GPU1 算术探针实测

RTX 4060 Laptop、24 SM、8 GiB、驱动 610.88，NTT 实验源码版本 0.58.11、CUDA 13.3.73／sm89；CGBN 使用本机保留的 0.57.11 worker。GPU0 未参与。没有修改设备频率或功耗设置；主矩阵以 200 ms 间隔记录整卡遥测，利用率≥20% 的 98 个样本为 1500 MHz、2.34–14.71 W、61–68 °C，功耗上限查询 N/A。功耗是设备采样值，不能当作单次曲线功耗。

下表使用完整 `2^p−1`，B1=256、LCM、sigma 从 11 开始；标量去掉最高 1 后有 362 位。NTT 先以单曲线在 B1=41 筛 tile，再对同位宽的 1／4 曲线使用同一 tile。每格 3 个独立进程，NTT 每进程 3 个 event 样本，CGBN 每进程 1 个；不丢弃首样本。表中单位 ms/批，先取每个进程中位数，再取三个进程中位数。

| p | NTT 长度 / digit 位宽 | NTT 1 条 | NTT 4 条 | CGBN 1 条 | CGBN 4 条 | CGBN 192 条 |
|---:|---:|---:|---:|---:|---:|---:|
| 8191 | 1024 / 27 | 27.046 | 29.134 | 106.850 | 101.737 | 145.319 |
| 16001 | 2048 / 27 | 34.360 | 45.864 | 268.389 | 271.823 | 392.180 |
| 32749 | 4096 / 26 | 48.387 | 76.149 | — | — | — |
| 65521 | 8192 / 26 | 80.860 | 127.491 | — | — | — |
| 131071 | 16384 / 25 | 148.197 | 272.128 | — | — | — |

![整曲线设备阶段延迟与吞吐](attachments/stage1-mersenne-ntt-4060.png)

NTT event 包含驻留点乘、打包、变换、进位、折叠及 Graph 窗口之间的空隙；排除初始曲线、CUDA 初始化、频谱／Graph 准备、结果回读和 GMP。CGBN 的 `gputime` 是原 worker 的全局 event，包含设备准备和切片间隔，但不含最终 save。因此两列适合比较各自设备阶段，不能当作纯 kernel 或完整应用墙钟的等边界倍率。原始数据另留 NTT 准备、回读、CPU 验算及两条路径的进程墙钟；GMP 是正确性参考，未作为 CPU 性能基线。

四曲线使 NTT 相对一曲线的摊销吞吐提高约 2.18–3.71 倍，代价是批次延迟增加。8191／16001 位的 CGBN 192 曲线分别约 **0.757／2.043 ms/曲线**，仍低于 NTT 四曲线的 **7.283／11.466 ms/曲线**。直接提交的 8191／32749 位单曲线中位数为 112.380／159.892 ms；相同形状的 Graph 降至 27.046／48.387 ms。32749 位、B1=5000、7210 个 ladder 步的单曲线 event 中位数为 **0.906 s**（一进程、三样本）。以上没有测出 16K 以上的 CGBN 整曲线交叉点。

为减少准备成本在短任务中的权重，另用 B1=5000、sigma=11 复测单曲线。8191 位 NTT／CGBN 为 **0.533／1.737 s**，16001 位为 **0.665／5.139 s**。取样和计时边界与主矩阵相同，各条件的归一化点仍一致。B1=256 观察到的单曲线延迟优势在这组更长标量上仍成立。

## 参考与下一步

- 延迟归一化、频谱保留和后续 pack 融合见 [Stage1 点公式的数据流](#stage1-点公式的数据流)。
- GPUOWL 本地 `.refactor/gpuowl/src/fftbpw.h` 和 `src/cl/carryutil.cl` 用有效位宽、舍入误差门槛和进位来约束 iBDWT。加权循环后端已采用单 Goldilocks 域和整数系数界。可在相同 ECM 输入上继续验证混合 radix 与变换状态复用，再比较其他数域或浮点重构。
- 完整梅森模数可直接按第 p 位回卷。对已剔除因子的余因子，可研究把模余因子构造的值提升到完整梅森承载环，再按实际余因子验证/GCD。通用整数需要独立归约。PRAC 的整曲线成本仍待评估。

## 复现

```powershell
pwsh -NoProfile -File tools/build/test/build_stage1_mersenne_ntt.ps1
build_dev/stage1_mersenne_ntt/stage1_mersenne_ntt.exe 1 32749 5000 11 1 3 8 16 print-x
python tools/bench/bench_stage1_mersenne_ntt.py --probe build_dev/stage1_mersenne_ntt/stage1_mersenne_ntt.exe --output data/experiments/stage1_mersenne_ntt_check
```

参数依次为设备、指数、B1、首 sigma、曲线数、样本数、tile、Graph 窗口；窗口 0 为直接提交，`print-x` 可省略。采集器 `--mode bench --cgbn <worker.exe>` 可复测矩阵。证据目录 `data/experiments/stage1_mersenne_ntt_20261109/`，主矩阵为 `matrix_final/summary.json`，长标量对照为 `long_compare/summary.json`；正确性见 `qualify_final/`，设备遥测见 `gpu1_telemetry_final.csv`。[开发草稿](../development/STAGE1_MERSENNE_NTT_DRAFT.md)保留本轮实现与验证记录。

完整模平方可用 `tools/build/test/build_stage1_ntt_auto_probe.ps1` 构建诊断程序。固定 weighted、10240 点、tile 11、外层宽度 4 和 Graph16 的单路命令如下。输出 `wall_ms` 除以迭代数给出模平方时间，批量测量再除以并行数。可用同一输入运行 `stage1_mersenne_ntt --weighted --length 10240 --dataflow 487 --check-squares 1 225287` 做 GMP 对拍。

```powershell
build_dev/stage1_ntt_auto_probe/stage1_ntt_auto_probe.exe 1 225287 1 2000 data/experiments/unused.toml 1 10240 0 11 4 16 1 --square
```
