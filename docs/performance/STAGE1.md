# Stage1 性能依据

## RTX 4070 Ti 吞吐摘要 / Throughput summary

以下比较均为 Stage 1 吞吐，统一折算到 B1＝100 万。<br>
All comparisons use Stage 1 throughput normalized to B1 = 1,000,000.

- **CGBN e** 在 13 个相同余因子上的吞吐是原版 GMP-ECM 7.0.6 CGBN PARAM3 的 **1.46–5.34 倍**，中位数 **1.94 倍**。<br>
  On the same 13 cofactors, **ECM-ELF Edwards CGBN** delivers **1.46–5.34×** the throughput of the original GMP-ECM 7.0.6 CGBN PARAM3 backend, with a median of **1.94×**. [实测数据 / Measurements](#gmp-ecm-cgbn-参考)
- **加权 NTT type20（10–16K 位）** 在 4 个配对梅森指数上的吞吐是 Edwards CGBN 的 **1.56–2.52 倍**（中位数 **2.03 倍**），是原版 GMP-ECM 7.0.6 CGBN PARAM3 的 **2.28–3.71 倍**（中位数 **3.20 倍**），其中 0.82.1 的 type20 计算完整梅森数，两种 CGBN 均计算余因子。<br>
  Across four matched Mersenne exponents in the **10–16K-bit** range, **weighted NTT type20** in 0.82.1 delivers **1.56–2.52×** the throughput of Edwards CGBN (median **2.03×**) and **2.28–3.71×** that of the original GMP-ECM 7.0.6 CGBN PARAM3 (median **3.20×**), using full Mersenne numbers for NTT and cofactors for both CGBN backends. [NTT 实测 / NTT measurements](#rtx-4070-ti-按-ntt-类型比较) · [GMP-ECM 实测 / GMP-ECM measurements](#gmp-ecm-cgbn-参考)
- **最佳 Edwards 实现** 逐档折合 **19.8–26.9 个 Prime95 4.0 GHz 单核**（10–16K 位的 4 档），13 个共同输入按相同曲线数汇总折合 **26.7 核**。<br>
  The **fastest measured Edwards backend** at each input matches **19.8–26.9 Prime95 cores at 4.0 GHz** across the four 10–16K-bit inputs, or **26.7 cores** across the 13 shared inputs with equal curve counts per input. [等效核心数 / Equivalent cores](#gpu-型号与-cpu-等效核心数)

## 口径与当前策略

CUDA Montgomery 运行时默认 ladder、TPB128、按容器选择 TPI，使用分档寄存器策略。CUDA 构建默认包含 PARAM0 PRAC，可通过 TOML 选择。GPU Edwards 默认使用窗口 NAF。局部最快配置以已测位宽和设备为适用范围。[PARAM0 配置](../usage/STAGE1.md#cuda-cgbn-montgomery-param0)

共享CGBN专用平方和carry-save装配融合均为显式构建实验，默认保持原CGBN。4060 Laptop的三容器、Mont0／Edwards完整B1=5000对照均未获得收益；逐批save、独立CPU验算、算子吞吐与真实点核NCU见[专用平方验证](CGBN_SQUARE.md#平方装配与redc融合的完整stage1资格)。

完整曲线 wall、GPU kernel 时间、批量摊销 s/curve 和短时投影分别报告。生产 B1=10e6…260e6 的短时采样按完整/窗口工作比投影，排除冷准备、最终归一化/save；checkpoint 不算已完成曲线。

重复实验保留完整矩阵、失败样本和原始日志。CGBN 主矩阵通常每个条件测一批，PARAM0 三档复测各三批。Edwards NTT 生产复测每档测两批，0.63.17 NTT 系列每档测五批。管理员 NCU 会重放，采集时间不计作吞吐。Nsight Systems 的自身事件间隙不等于整卡空闲比例。

## RTX 4060 Laptop 的 CUDA／OpenCL Stage1 NTT 对照

CUDA 0.85.20 与 OpenCL 0.86.1 在同一块 RTX 4060 Laptop（PCI `64:00.0`，驱动 610.88）上交替执行，每个案例每端三批。两端使用相同的模数、sigma 序列（从 20260922 开始）、B1、批量和标量链。Edwards 固定 NAF w6，Montgomery PARAM0 使用二进制 ladder。时间为生产标量循环 wall time 的中位数，从首段迭代计至循环完毕。初始化、字典构造、最终回读和保存另计，循环首次触发的驱动 JIT 可能计入。GPU 维持默认功耗与频率管理。150 ms 遥测中 GPU 利用率至少 20% 的样本，板级功耗中位数为 11.97 W，SM 时钟中位数为 1500 MHz。进程总时间与二进制 SHA256 随证据保存。 [逐批结果](../../data/experiments/opencl-stage1-perf-4060/final-4060/summary.json) · [遥测](../../data/experiments/opencl-stage1-perf-4060/final-4060/device.csv)

- Edwards、加权 Goldilocks，B1=1024。M521（32 条）为 CUDA 72.865 ms、OpenCL 168.457 ms。M65537（8 条、2560 点 PFA）为 240.009 ms、414.976 ms。
- Edwards、加权 Goldilocks，M524287（2 条、B1=512）为 233.537 ms、789.698 ms。
- Edwards、CRT20，B1=1024，每批 32 条。M5003 为 66.232 ms、349.111 ms，M19937 为 124.293 ms、263.174 ms。
- Montgomery PARAM0、加权 Goldilocks，B1=1024。M521（32 条）为 53.731 ms、136.096 ms，M5003（16 条）为 80.612 ms、260.090 ms。
- Edwards、PRPLL，M1310723（1 条、B1=256、131072 点）。类型 71 为 228.684 ms、1921.851 ms，类型 74 为 373.217 ms、2849.003 ms。

每组比较逐条核对除 `TIME` 外的全部 save 字段。`--require-gap 10` 用较慢端耗时除以较快端耗时判断验收，超过 1.10 时返回非零状态。九组全部超过上限，最接近的 M65537 相差 72.9%，最大差距出现在 PRPLL 71。 [配对基准入口](../../tools/bench/compare_stage1_opencl_cuda.py)

M5003／CRT20 另用同卡的显式调优生成缓存，生产日志确认命中 192 点、tile 6、计划工作组 256 的记录。其他输入保持一致，两批 CUDA 和 OpenCL 的中位数分别为 63.680 ms 和 266.786 ms，端点一致。 [调优日志](../../data/experiments/opencl-stage1-perf-4060/crt20-tune-4060/tune.log) · [配对复跑](../../data/experiments/opencl-stage1-perf-4060/crt20-tuned-pair/summary.json)

OpenCL 0.86.2 对 M1310723／131072 点的 PRPLL 另做配对复测，GPU、驱动、sigma 和 NAF 沿用上述条件，批量为一条，各后端每项交替两批，设备维持默认功耗与频率管理。类型 71 在 B1=1024 命中四路倍点调优记录并在中间零列保留 XYZ 的变换布局，CUDA 为 923.658 ms，OpenCL 为 2459.203 ms。相同 OpenCL 二进制走默认常驻字路径时为 3300.505 ms，同组 CUDA 为 922.976 ms。调优配对中 GPU 利用率至少 20% 的样本，板功耗中位数为 18.60 W，SM 时钟中位数为 1500 MHz。所有端点一致，调优路径的 CUDA／OpenCL 耗时差距仍超出 10%。 [调优路径](../../data/experiments/opencl-prpll-iteration/zero-runs-4060/summary.json) · [默认路径](../../data/experiments/opencl-prpll-iteration/native-long-4060/summary.json) · [遥测](../../data/experiments/opencl-prpll-iteration/zero-runs-4060/device.csv)

B1=256 的类型 74 连续复跑中，OpenCL 的两批中位数分别为 2012.726 ms、2433.757 ms 和 2928.533 ms，相应 CUDA 中位数为 371.589 ms、372.891 ms 和 373.397 ms。命令跟踪确认误差标志读取由每次乘积一次缩减到每切片一次，所测用例从 2969 次降到 23 次。标量循环中的坐标组回读降到零次。 [配对样本](../../data/experiments/opencl-prpll-iteration/release-4060/summary.json) · [命令统计](../../data/experiments/opencl-prpll-iteration/trace/quad-counts-4060/type74-summary.json)

OpenCL 0.86.3 在同一 4060 对 M1310723／B1=1024／131072 点／NAF w6、单曲线重新调优，选中类型 71 的 `1:256:1:256:101` 四路倍点方案。生产两批均命中字典设备对象复用，标量循环中位数为 OpenCL 1641.666 ms、CUDA 921.764 ms，端点一致，耗时比为 1.781。调优配方与上次 0.86.2 生产记录的 202 不同。复用本身的影响以固定配方的 ABBA 试验为准，标量循环由 2196.138 ms 降至 1785.101 ms，进程总耗时由 20.250 s 降至 19.644 s。 [0.86.3 配对](../../data/experiments/opencl-prpll-profile/release-4060/summary.json) · [GPU 遥测](../../data/experiments/opencl-prpll-profile/release-4060/device.csv) · [固定配方试验](../../data/experiments/opencl-prpll-profile/dictionary-reuse-abba/runs.json)

### PRPLL 热态调优对照

同一块 RTX 4060 Laptop 上，Edwards type 71 固定 M1310723、B1=256、131072 点、NAF w6 和单曲线。CUDA 0.85.20 与 OpenCL 0.86.0 开发构建都重放含 28 列、4 次加点的代表块。每端交替启动三轮，每轮取三组设备事件的中位数，标定目标为每组 100 ms。完整块预热、字典准备、状态恢复和校验均在计时区间外。CUDA 获选组约 98.7 ms，OpenCL 获选组约 24.8–32.8 ms。GPU 使用默认功耗和频率管理。利用率至少 20% 的 176 个 150 ms 遥测样本中，功耗中位数 8.78 W，SM 时钟中位数 1500 MHz。构建哈希、原始时长和每个候选随基准存档。 [配对脚本](../../tools/bench/compare_stage1_prpll_tune.py) · [三轮结果](../../data/experiments/opencl-stage1-warm-tune/pair-4060-type71/summary.json) · [遥测](../../data/experiments/opencl-stage1-warm-tune/pair-4060-type71/device.csv)

三轮吞吐中位数为 CUDA 1701.37、OpenCL 1076.45 列/秒，OpenCL 耗时为 CUDA 的 1.581 倍。调优比较四列、八列、`TILE64=16` 和将 PRPLL 队列阈值提高至 2000 条命令的配方。本次最快配方中，`TILE64=16` 获选两轮，队列阈值变体获选一轮。CUDA 使用同一 FFT 和 USE 配方的 28 列诊断组，两次都关闭 L2 持久化，Graph 开启和关闭时分别为 1693.95、1097.54 列/秒。OpenCL 驱动未暴露 `cl_khr_command_buffer`。独立的 OpenCL 事件抽样中，FFT 中段两次估计约占标量循环的 39%，尾部及乘积、进位是其余主要开销。 [CUDA Graph 对照](../../data/experiments/opencl-stage1-warm-tune/cuda-4060-screen/worker.log) · [OpenCL 扩展查询](../../data/experiments/opencl-stage1-warm-tune/opencl-extensions.txt) · [OpenCL 事件抽样](../../data/experiments/opencl-prpll-profile/sampled71-4060/sample1-breakdown.json)

最终构建使用三次单块探测的中位数标定组长。在同一输入上各测五组，CUDA 重放 6 块，组时长中位数为 98.91 ms，吞吐 1698.51 列/秒。OpenCL 选中八列倍点，重放 2 块，组时长中位数为 51.12 ms，吞吐 1095.40 列/秒。随后用获选配方运行同一条生产曲线，CUDA 与 OpenCL save 的所有计算字段一致。 [最终构建确认](../../data/experiments/opencl-stage1-warm-tune/confirm-4060-type71/summary.json) · [生产末点对拍](../../data/experiments/opencl-stage1-warm-tune/endpoints-4060/summary.json)

同卡同输入的 type 74 初筛各计三组。CUDA 在同一初始 FFT 配方且关闭 L2 持久化时，Graph 开启为 1001.21 列/秒，关闭为 444.56 列/秒。OpenCL 三个 FFT 配方中最快为 287.89 列/秒，组时长中位数 97.26 ms。CUDA 初筛受命令的 75 秒调优时限约束。利用率至少 20% 的 71 个遥测样本中，功耗中位数 8.98 W，SM 时钟中位数 1500 MHz。生产端点一致。 [Type 74 初筛](../../data/experiments/opencl-stage1-warm-tune/screen-4060-type74/summary.json) · [GPU 遥测](../../data/experiments/opencl-stage1-warm-tune/screen-4060-type74/device.csv) · [生产末点对拍](../../data/experiments/opencl-stage1-warm-tune/endpoints-4060-type74/summary.json)

Type 74 的五组设备事件复测，在三个 FFT 配方上分别比较默认参数、`TILE64=16` 和队列阈值 2000。阈值变体将 202 和 212 配方的吞吐分别提高 4.8% 和 4.1%，全组最快仍是默认参数的 101 配方，为 295.20 列/秒，组时长中位数 94.85 ms。利用率至少 20% 的 68 个遥测样本中，功耗中位数 10.77 W，SM 时钟中位数 1500 MHz。两个变体都通过生产末点对拍。该规范坐标构建在同输入的命令跟踪中记录了 20,975 条布局转换命令。 [候选数据](../../data/experiments/opencl-stage1-warm-tune/tuned-4060-type74/summary.json) · [GPU 遥测](../../data/experiments/opencl-stage1-warm-tune/tuned-4060-type74/device.csv) · [变体末点对拍](../../data/experiments/opencl-stage1-warm-tune/endpoints-4060-type74-variants/summary.json) · [布局命令跟踪](../../data/experiments/opencl-prpll-iteration/trace/quad-counts-4060/type74-summary.json)

### Type 74 固定 FFT 热态主循环

在 RTX 4060 Laptop（PCI `64:00.0`，驱动 610.88）上固定 Edwards 单曲线、M1310723、B1=256、NAF w6 和 131072 点 FFT `4:256:1:256:202`，两端均使用 `INPLACE=1`。CUDA 0.85.20 的 Graph 开启和关闭组都关闭 L2 持久化。每次启动用设备事件测量五组，每组重放含 28 列、4 次加点的代表块，标定目标为 100 ms。试跑、内核编译、字典准备、组间重置和末点校验在计时区间外。 [基线参数与二进制身份](../../data/experiments/opencl-prpll74-fixed/baseline/summary.json)

原生字布局基线三轮的吞吐中位数为 OpenCL 497.16 列/秒、CUDA Graph 关闭 474.37 列/秒、CUDA Graph 开启 1004.68 列/秒。独立的事件跟踪在一个 28 列块内记录了 3680 次内核提交，其中 FFT 中段 1536 次，累计设备执行时间 38.65 ms，为最大的内核组。尾端和域乘积累计 30.60 ms，宽向 FFT 累计 29.66 ms，进位累计 12.68 ms。事件跟踪会改变队列开销，吞吐取自独立运行。 [基线逐轮结果](../../data/experiments/opencl-prpll74-fixed/baseline/summary.json) · [事件跟踪](../../data/experiments/opencl-prpll74-fixed/trace/full-summary.json)

批量提交独立坐标的 FFT 中段后，OpenCL 中位数为 518.01 列/秒。将倍点的 X、Y 频谱同时用于平方和交叉乘积后为 660.18 列/秒。宽向 FFT 批量提交后为 814.98 列/秒，尾端批量提交后为 901.13 列/秒。各阶段的配对测量与二进制 SHA256 随实验保存。 [FFT 中段](../../data/experiments/opencl-prpll74-fixed/middle/summary.json) · [复用频谱](../../data/experiments/opencl-prpll74-fixed/quadratics/summary.json) · [宽向 FFT](../../data/experiments/opencl-prpll74-fixed/width/summary.json) · [尾端](../../data/experiments/opencl-prpll74-fixed/tail/summary.json)

加上两步进位的批量提交后，OpenCL 0.86.0 开发构建六轮的中位数为 **1076.52 列/秒（0.929 ms/列）**，同组 CUDA 开启 Graph 为 **1003.96 列/秒（0.996 ms/列）**，关闭 Graph 为 **470.91 列/秒（2.124 ms/列）**。OpenCL 每列比开启 Graph 的 CUDA 少用 6.7% 时间，达成 10% 目标。每轮选中的组时长为 OpenCL 25.1–105.0 ms、CUDA 开 Graph 111.3–111.6 ms、CUDA 关 Graph 115.7–121.1 ms。其中两端均重放四块的首轮为 OpenCL 1066.38、CUDA 开 Graph 1004.14 列/秒。GPU 使用默认功耗和频率管理。利用率至少 20% 的 227 个 150 ms 遥测样本中，功耗中位数为 25.86 W，SM 时钟中位数为 1500 MHz。生产端点逐字段一致，日志确认启用了四个批量阶段。 [六轮结果与二进制身份](../../data/experiments/opencl-prpll74-fixed/carry/summary.json) · [GPU 遥测](../../data/experiments/opencl-prpll74-fixed/carry/device.csv) · [生产末点对拍](../../data/experiments/opencl-prpll74-fixed/carry-endpoints/summary.json)

同样的 28 列事件跟踪中，优化后内核提交从 3680 次降到 1260 次（减少 65.8%），其中 FFT 中段从 1536 次降到 456 次。优化后的事件执行时间仍主要分布在 FFT 中段、尾端和宽向 FFT，分别为 14.19、13.79 和 12.76 ms。该驱动未报告 OpenCL 的 `cl_khr_command_buffer`，以上结果来自普通队列提交。 [优化后计数](../../data/experiments/opencl-prpll74-fixed/post-trace/counts/trace.csv) · [优化后事件跟踪](../../data/experiments/opencl-prpll74-fixed/post-trace/full-summary.json) · [扩展查询](../../data/experiments/opencl-stage1-warm-tune/opencl-extensions.txt)

同卡的正确性复测中，M19561309、B1=16、NAF w4、单曲线使用 393216 点 PFA 配方 `4:256:3:256:202`，OpenCL 与 CUDA 的生产末点一致。OpenCL 批量提交 FFT 中段、宽向 FFT 和进位，尾端逐坐标提交。该配方也通过了批量进位商误差保护测试。 [393216 点生产末点](../../data/experiments/opencl-prpll74-fixed/pfa-endpoints/summary.json) · [商误差测试](../../data/experiments/opencl-prpll74-fixed/verification/guard-384k.log)

### 其余卷积类型的固定形状对照

沿用 4060 Laptop、驱动 610.88 和 100 ms 的软目标。Edwards 固定 B1=256、NAF w6，原生 NTT 和 CRT 各测 32 条曲线，PRPLL 测单曲线，2560 点加测 8 条曲线。CUDA 0.85.20 和 OpenCL 0.86.1 开发构建使用相同指数、NTT 长度和 NAF 样本列，各组先预热再取设备事件中位数。原生 NTT 与 CRT 的 CUDA Graph 上限为 16 列，直接组设为 0。设备沿用默认功耗管理，150 ms 遥测中利用率达到 20% 的基线 488 个样本功耗中位数为 15.99 W，原生 NTT／CRT 配对复测的 506 个样本为 13.99 W，Type 71／13 复测的 227 个样本为 18.73 W。三组的 SM 时钟中位数均为 1500 MHz。 [固定指数基线](../../data/experiments/opencl-ntt-matrix-4060/exact-baseline/summary.json) · [原生 NTT／CRT 复测](../../data/experiments/opencl-ntt-matrix-4060/matrix/summary.json) · [Type 71／13 复测](../../data/experiments/opencl-ntt-matrix-4060/next/summary.json)

- Type 0、M5003、512 点。完整 tile 将变换、逐点乘法和进位留在同一个工作组内。调优可保持长度并缩小 digit 位宽，给 2XY 倍点留出系数余量。对连续零列组内倍点的三轮计时，OpenCL 为 368,684、CUDA 开 Graph 为 312,200、关 Graph 为 184,325 列/秒。配对中 GPU 利用率至少 20% 的 227 个遥测样本功耗中位数为 16.16 W，SM 时钟中位数为 1500 MHz。OpenCL 的 24 位缓存配方和无缓存的生产路径均通过末点对拍。 [三轮计时](../../data/experiments/opencl-ntt-matrix-4060/group13/summary.json) · [24 位配方对拍](../../data/experiments/opencl-ntt-matrix-4060/linear-checked/summary.json) · [无缓存对拍](../../data/experiments/opencl-ntt-matrix-4060/group13-endpoints/summary.json)
- Type 1 的 M5003／256 点常驻 Edwards tile 合并逆变换缩放与去权，OpenCL 三轮中位数为 847,150 列/秒，同组 CUDA 开 Graph 为 465,261 列/秒。M65537／2560 点／8 条曲线使用 256 线程和 PFA，将去权并入五点逆变换后，OpenCL 三轮中位数为 42,018 列/秒，同组 CUDA 开 Graph 为 54,248 列/秒、关 Graph 为 32,989 列/秒。后组利用率至少 20% 的 227 个遥测样本功耗中位数为 18.21 W，SM 时钟中位数为 1500 MHz。 [256 点](../../data/experiments/opencl-ntt-matrix-4060/matrix/summary.json) · [2560 点](../../data/experiments/opencl-ntt-matrix-4060/pfa-inverse/summary.json) · [2560 点末点](../../data/experiments/opencl-ntt-matrix-4060/pfa-inverse-endpoints/summary.json)
- Type 13、M5003、512 点。RTX 4060 的独立事件跟踪中，Edwards 局部融合内核累计执行 29.68 ms，占本次内核执行时间的 75.2%。连续零列共用同一个工作组内核，逆变换最后一层直接写出 CRT 还原系数。三轮中位数为 OpenCL 457,117 列/秒，同组 CUDA 开 Graph 为 565,140 列/秒、关 Graph 为 395,943 列/秒。GPU 利用率至少 20% 的 88 个遥测样本功耗中位数为 13.31 W，SM 时钟中位数为 1500 MHz。生产末点一致。 [事件跟踪](../../data/experiments/opencl-ntt-matrix-4060/event-baseline/type13-0-opencl/-1/trace.csv) · [热态三轮](../../data/experiments/opencl-ntt-matrix-4060/decode/summary.json) · [生产末点](../../data/experiments/opencl-ntt-matrix-4060/decode-endpoints/summary.json)
- Type 20、M5003、192 点。事件跟踪的六次内核提交均为常驻点内核。三点蝶形减少域乘法、逆变换缩放并入去权表，短层变换使用移位寻址。常驻点使用四个 warp 时，三轮 OpenCL 中位数为 883,516 列/秒，同组 CUDA 开 Graph 为 763,408 列/秒。Type 21 的 M6651／256 点三轮中位数为 OpenCL 908,459、CUDA 开 Graph 678,301 列/秒。Type 20 的 M5003 和 Type 21 的 M6659 生产末点与 CUDA 一致。 [热态三轮](../../data/experiments/opencl-ntt-matrix-4060/matrix/summary.json) · [生产末点](../../data/experiments/opencl-ntt-matrix-4060/matrix-endpoints/summary.json)
- Type 71、M1310723，固定 131072 点 `1:256:1:256:202` 与原地变换。OpenCL 用 28 列、4 次加点的代表块，批量提交 FFT、尾端和末段进位，随后的加点复用倍点的七个频谱暂存区。生产默认的八列分组四轮复测中位数为 OpenCL 1554.51、CUDA 开 Graph 1644.47、关 Graph 937.94 列/秒。CUDA 两种模式均关闭 L2 持久化。OpenCL 每列耗时比开启 Graph 的 CUDA 高 5.8%，两端生产末点一致。八列复测中利用率至少 20% 的 208 个遥测样本的功耗和 SM 时钟中位数为 27.11 W、1500 MHz。用于对照的四列分组在同批实验中为 1516.17 列/秒，在独立六轮中为 1474.75 列/秒，后者每列耗时比同组 CUDA Graph 高 11.5%。 [固定配方八列复测](../../data/experiments/opencl-ntt-matrix-4060/verified71-wide/summary.json) · [四列分组六轮](../../data/experiments/opencl-ntt-matrix-4060/verified71/summary.json) · [生产末点](../../data/experiments/opencl-ntt-matrix-4060/verified-endpoints/summary.json)

### P−1 Type 12 热态平方

同一 RTX 4060 Laptop、驱动 610.88，固定每个形状的稠密输入、迭代次数和两端算术长度。各模式交替五轮，预热和恢复输入后以设备事件计时。CUDA 启用模式每次重放四次平方。每组末点余数的 SHA256 一致。GPU 使用默认功耗管理，两组的 SM 时钟中位数均为 1500 MHz。构建身份保存在各组报告中。

- M524287、16384 点、每轮 512 次平方。OpenCL 采用 12 层 tile，耗时 224.48 µs/次。同组 radix-4 全宽 M61 OpenCL 对照为 317.32 µs/次，CUDA 开 Graph 为 110.32 µs/次、关 Graph 为 209.09 µs/次。OpenCL 比 CUDA 直接提交多用 7.4% 时间，比 Graph 多用 103.5%。利用率至少 20% 的 17 个 150 ms 样本功耗中位数为 11.25 W。 [16384 点逐轮结果](../../data/experiments/opencl-ntt-matrix-4060/pm1-square-tile-final/summary.json)
- M4194301、131072 点、每轮 128 次平方。OpenCL 采用 11 层 tile，耗时 389.79 µs/次。同组 radix-4 全宽 M61 OpenCL 对照为 521.11 µs/次，CUDA 开 Graph 为 278.56 µs/次、关 Graph 为 363.67 µs/次。OpenCL 比 CUDA 直接提交多用 7.2% 时间，比 Graph 多用 39.9%。利用率至少 20% 的 6 个 150 ms 样本功耗中位数为 12.55 W。 [131072 点逐轮结果](../../data/experiments/opencl-ntt-matrix-4060/pm1-square-tile-wide/summary.json)

四次平方的 OpenCL 事件跟踪定位到 M61 全局变换。相邻两层使用 radix-4 合并，奇数层使用 radix-2。M61 将奇偶系数装入同一个扩域元素，使变换长度和对应缓冲区减半。固定 tile 的独立 A/B 中，16384 点的耗时持平，131072 点的耗时少 6.8%。生产 P−1 回归覆盖 128、768 和 16384 点，并用整数模幂核对末点。上述吞吐覆盖纯平方，P−1 生产还包括指数位组处理和 Gerbicz 校验。 [事件跟踪](../../data/experiments/opencl-ntt-matrix-4060/profile12-packed/trace.csv) · [16384 点固定 tile](../../data/experiments/opencl-ntt-matrix-4060/pm1-square-packed-ab/summary.json) · [131072 点固定 tile](../../data/experiments/opencl-ntt-matrix-4060/pm1-square-packed-wide/summary.json) · [tile 扫描](../../data/experiments/opencl-ntt-matrix-4060/pm1-tile-grid/summary.json) · [P−1 回归](../../data/experiments/opencl-ntt-matrix-4060/m61-final-smoke)

### Type 74 原生坐标与上游对照

同一 RTX 4060 Laptop 上，原版 PRPLL `6dd3d86112bc` 使用 MSVC 构建 OpenCL 和 CUDA 版本。固定 M1310723 与 `4:256:1:256:202`，固定原地 FFT 和单队列，执行 41,000 次 PRP 迭代。每个配置交替运行两次，取 10,000 至 40,000 期间每 5,000 次迭代的报告值，共 14 组。热态平方中位数为 OpenCL **170.5 µs**、CUDA 默认 Graph **101.3 µs**、CUDA 关闭 Graph **155.9 µs**。关闭 Graph 时差距为 **9.4%**。两端每个采样位置的余数一致。GPU 活跃遥测 256 个样本的功耗中位数为 21.59 W，SM 时钟中位数为 1500 MHz。二进制 SHA256、参数与逐组记录保存在实验目录。 [原版报告](../../data/experiments/opencl-prpll74-layout/stock-pair-4060/summary.json)

ECM OpenCL 的 Type 74 单曲线 2XY 路径将坐标和 NAF 字典留在 PRPLL 的有符号字布局中。守卫切片以设备复制保留已验证的 XYZ，误差超限时导出这份备份，用 Type 71 重放。对于支持的 FFT 布局，E、F、G、H 的四个前向频谱供整个坐标乘积组使用。产生三个坐标时从六次前向变换降至四次，需要 T 时从八次降至四次。 [生产点路径](../../src/opencl/stage1/ntt/point_prpll.cpp) · [频谱复用](../../src/opencl/ntt/prpll_vendor.inc)

同一 Type 74 热态 Edwards 用例在 4060 上各测五组。原生字常驻对照构建为 **469.47 列/秒**。频谱复用构建的两轮最佳原生配方分别为 **476.12**、**481.42 列/秒**，相对各自构建的最佳规范坐标配方提高 **64.1%**、**72.9%**。各轮获选 FFT 配方不同。最终配方相对 CUDA 的初始 Graph 测量耗时约为 **2.08 倍**。最终配方计时组中位数 116.32 ms，GPU 活跃遥测 81 个样本的功耗中位数为 12.41 W，SM 时钟中位数为 1500 MHz。 [原生字常驻](../../data/experiments/opencl-prpll74-layout/resident-4060/summary.json) · [频谱复用初测](../../data/experiments/opencl-prpll74-layout/products-4060/summary.json) · [最终配方](../../data/experiments/opencl-prpll74-layout/production-tune-4060/summary.json)

Type 74 的 128K 非混合长度和 M19561309 的 384K Good–Thomas 形状均通过与 CUDA 的生产末点对拍。4060 的 128K 生产任务命中最终 tune 配方并使用原生频谱复用。四个坐标乘积用 GMP 验证。M19561309 的密集同向 digit 输入触发原生路径的延迟误差保护，随后精确运算成功。 [128K 缓存和末点](../../data/experiments/opencl-prpll74-layout/production-profile-endpoints/summary.json) · [384K 末点](../../data/experiments/opencl-prpll74-layout/products-pfa-endpoints/summary.json) · [坐标乘积](../../data/experiments/opencl-prpll74-layout/probe-products-4070-final.log) · [误差保护](../../data/experiments/opencl-prpll74-layout/probe-native-guard-4070-final.log)

## Stage1 NTT 与 CGBN 和 Prime95 对比

主图图例按 RTX 4070 Ti、RTX 4060 Laptop、Prime95 排列；Edwards 主图另附 Ryzen AI 9 HX 370 单核 CPU `simd_ibdwt`（青绿色实线为 AVX-512 八曲线，虚线为 AVX2 四曲线）。4070 Ti 的 NTT 用绿色，ECM-ELF CGBN 用蓝色。4060 Laptop 的 NTT 实线用红色，历史 NTT 用渐浅的紫色虚线，ECM-ELF CGBN 用橙色。Prime95 为黑色。Edwards 图的两条 NTT 实线均为 0.76.9 生产实测，从 107 位覆盖到 5,242,877 位。Montgomery 图的 NTT 实线取自 0.63.17。两组主图共用同一组 GMP-ECM CGBN PARAM3 参考，以空心三角和点线表示。横轴为实际算术位宽，纵轴为折算到 B1=1,000,000 的秒／曲线。每张图左侧放大 16500 位以内的范围，右侧覆盖该图全部采样位宽。

### Edwards

Edwards 主图的 NTT 图例按版本从新到旧排列。4060 Laptop 的历史系列显示到 0.62.2。CPU `simd_ibdwt` 覆盖 61–19,937 位共 35 个完整梅森指数，单核绑定逻辑 CPU 7，取纯主循环中位数，详表与同核对照组见 [CPU simd_ibdwt 20K 单核基准](#cpu-simd_ibdwt-20k-单核基准)。

![Edwards Stage1 的 NTT、ECM-ELF CGBN、GMP-ECM PARAM3、Prime95 与 CPU simd_ibdwt 秒每曲线对比，对数坐标](attachments/stage1-ed-4070ti-measured-log.png)

![Edwards Stage1 的相同数据，线性坐标](attachments/stage1-ed-4070ti-measured-linear.png)

两张 Edwards 主图共用一份绘图 CSV。0.76.9 的两条实线分别读取 4070 Ti 的 `gpu0/final-summary.json` 和 4060 Laptop 的 `gpu1/summary.json`。4070 Ti 的 0.73.13 虚线读取全位宽生产复测的 `full-matrix/summary.json`。CPU `simd_ibdwt` 读取核心 7 基准的 `summary_combined.json`。其余系列从旧版 Edwards 对比 CSV 读入。 [0.76.9 4070 Ti](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/gpu0/final-summary.json) · [0.76.9 4060 Laptop](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/gpu1/summary.json) · [0.73.13 4070 Ti](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/summary.json) · [CPU simd_ibdwt 核心 7](../../data/experiments/stage1_cpu_simd_ibdwt_20k_core7_opt/summary_combined.json) · [旧版对比 CSV](../../data/figures/stage1_prime95_mont_wide_20261117/ed/comparison.csv) · [当前绘图 CSV](../../data/figures/stage1_dual_production_20261128/comparison.csv) · [双卡 Edwards 绘图入口](../../tools/bench/stage1/plot_ntt_cgbn_prime95_edwards.py)

在 0.63.17 基准中，M16319 的完整模数使用 1024 点加权 NTT 和原生 2XY NAF w12。RTX 4070 Ti 以 120 条曲线测得 **1.20 秒／曲线**，RTX 4060 Laptop 以 128 条测得 **3.78 秒／曲线**。同指数的 16272 位余因子用 0.63.7 CGBN NAF w12 分别为 1.37 和 5.77 秒／曲线，Prime95 单核参考为 11.65 秒／曲线。

0.63.17 的 M262139 在两卡均用 16384 点加权 NTT 和原生 2XY NAF w10。4070 Ti 的 40 曲线批量为 **20.43 秒／曲线**，4060 Laptop 的 30 曲线批量为 **77.94 秒／曲线**。新版同指数的结果见 [RTX 4070 Ti 全位宽矩阵](#rtx-4070-ti-全位宽矩阵)。

0.63.17 在各档沿用之前选出的 Edwards 点乘路径和窗口。w8／w10／w12 的全位宽对照、初始化时间及内存分项见 [原生 Edwards NTT 的窗口矩阵](STAGE1_MERSENNE_NTT.md#原生-edwards-ntt-窗口矩阵)。

#### RTX 4070 Ti 按 NTT 类型比较

两张图分别以对数和线性坐标展示同一批 Edwards 实测。NTT 图例按 type0、type1、type13、type20 排列，均使用完整梅森数 $2^p-1$。type0 和 type1 各测 29 档（107–52,069 位），type13 测 20 档（5,003–51,199 位），type20 测 21 档（5,003–52,069 位）。CGBN 沿用上方 Edwards 主图的 RTX 4070 Ti 历史样本，13 个点按 318–16,272 位余因子的实际位宽定位。

![RTX 4070 Ti Edwards Stage1 的 type0、type1、type13、type20 和历史 CGBN 秒每曲线对比，对数坐标](attachments/stage1-ed-4070ti-ntt-types-log.png)

![RTX 4070 Ti Edwards Stage1 的相同数据，线性坐标](attachments/stage1-ed-4070ti-ntt-types-linear.png)

2026-12-04 使用本地 ECM-ELF 0.82.1 CUDA 13.3 构建，基于 `6d0f13b4` 并包含 type13 内核优化。设备为 RTX 4070 Ti（sm89，驱动 610.88），CUDA DLL 的 SHA-256 前缀为 `01fdbcd1e450`。每档根据固定计划短跑标定阶梯 B1，以相同 B1 起跑两个独立进程，目标主循环约 1 秒。图中取设备主循环 CUDA event 时间，按实际活跃曲线数和 `1,000,000 / B1` 折算为秒／曲线。实线取中位数，阴影取样本最小值和最大值。曲线构造、指数与 NAF 准备、字典、Graph 构建和末点回读均在计时区间之外。[type13 内核补丁](../../data/stage1/ntt_rtx4070ti_0.82.1_types/type13-kernel.patch)

198 批正式样本均通过计划和曲线结果核对。各档主循环中位数为 0.889–1.078 秒，同档两批的最大耗时差为 1.39%（相对较快一批）。全程每约 500 ms 采样，GPU 利用率至少 50% 的 594 个样本均为 2610 MHz，板功耗为 12.97–233.38 W，中位数 92.17 W，功耗上限 285 W。[逐批核对与遥测汇总](../../data/stage1/ntt_rtx4070ti_0.82.1_types/audit.log)

四种类型共同覆盖的 20 档中，type20 有 19 档折算耗时最低，相对 type1 的逐档耗时降幅中位数为 17.4%。M51199 由 type1 领先，type1 和 type20 分别为 1.979 和 2.042 秒／曲线。type13 相对 type0 有 19 档更快，逐档耗时降幅中位数为 33.9%。[逐点耗时](../../data/figures/stage1_4070ti_ntt_types/comparison.csv)

采集器用 `--ntt-type` 限定候选类型，从生产 tune 表的副本按覆盖位宽、8000 MiB 显存预算及实测吞吐选定运行计划。每批复核实际类型、长度、窗口、批量和运行布局。该矩阵的 type13 高位宽候选在副本上补测了 2048 和 4096 点的 w6 计划。补测与矩阵采集使用同一 CUDA 构建。生产快照和矩阵使用的副本 SHA-256 前缀分别为 `6e5c9bec70b6` 和 `dda986952ee1`。[生产 tune 快照](../../data/stage1/ntt_rtx4070ti_0.82.1_types/production-tune-4070ti.toml) · [矩阵使用的 tune 表](../../data/stage1/ntt_rtx4070ti_0.82.1_types/matrix-tune-4070ti.toml) · [type13 补测日志](../../data/stage1/ntt_rtx4070ti_0.82.1_types/supplement-type13-w6.log)

从仓库根目录运行以下命令重绘。`--baseline` 可另行指定旧版 Edwards 主图的 `comparison.csv`。[矩阵采集器](../../tools/bench/bench_stage1_tune_matrix.py) · [位宽清单和采集命令](../../data/stage1/ntt_rtx4070ti_0.82.1_types/run_matrix.py) · [CGBN 来源 CSV](../../data/figures/stage1_dual_production_20261128/comparison.csv)

```powershell
python tools/bench/stage1/plot_ntt_types.py --matrix data/stage1/ntt_rtx4070ti_0.82.1_types
```

<a id="rtx-4070-ti-调优吞吐投影0716"></a>

#### RTX 4070 Ti 调优吞吐投影

紫红色星标从 RTX 4070 Ti 的生产 tune 快照及本轮补测投影，绿色实线来自 0.73.13 完整 Stage1 主循环。投影按每个指数的规划卷积类型和长度，在 8000 MiB 预算内选可覆盖该指数的最高 `iter/s`，再以 B1=1,000,000 的 NAF 列数除以吞吐。多个指数可共用同一条 tune 行。单点和运行计划可在绘图 CSV 中对照。

M5242877 的折算投影为 **441.39 秒／曲线**，完整 Stage1 的主循环实测折算为 **445.15 秒／曲线**。M262139 的两项分别为 **26.65** 和 **21.54 秒／曲线**。

![RTX 4070 Ti Edwards 调优吞吐投影与完整 Stage1 实测，每曲线秒数，对数坐标](attachments/stage1-ed-4070ti-tune-log.png)

![RTX 4070 Ti Edwards 调优吞吐投影与完整 Stage1 实测，线性坐标](attachments/stage1-ed-4070ti-tune-linear.png)

补测后的快照包含 2,116 条可用于 Edwards 图的记录。补测使用 B1=128，两组正式样本。历史行的版本、B1 和计时参数保留在快照中。吞吐取正式组的曲线列数总和除以 CUDA event 总时间，排除曲线和字典准备、Graph 构建、预热及末点回读。tune 记录不含频率和功耗。

星标选中的 tune 记录来自 0.72.13、0.73.12 和 0.73.13，逐点版本见绘图 CSV 的 `program_version`。实测线读取 0.73.13 的 `full-matrix/summary.json`，对照系列读取旧版 Edwards 对比 CSV。 [补测后的 tune 快照](../../data/stage1/ntt_rtx4070ti_0.73.13/extended-tune.toml) · [0.73.13 实测摘要](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/summary.json) · [旧版对比 CSV](../../data/figures/stage1_prime95_mont_wide_20261117/ed/comparison.csv) · [逐点投影与完整实测](../../data/figures/stage1_4070ti_full_5m_07313/stage1-ed-4070ti-tune.csv) · [绘图脚本](../../tools/bench/stage1/plot_ntt_tune.py) · [调优计时口径](../usage/TUNE.md#采样与吞吐)

### Montgomery PARAM0

![Montgomery Stage1 的 NTT、ECM-ELF CGBN、GMP-ECM CGBN 和 Prime95 秒每曲线对比，对数坐标](attachments/stage1-ntt-best-cgbn-prime95-log.png)

![相同数据的线性坐标图](attachments/stage1-ntt-best-cgbn-prime95-linear.png)

两张 Montgomery 主图通过 PowerShell 入口合并各版本的输入，由共用绘图脚本生成图片和 CSV。 [绘图 CSV](../../data/figures/stage1_prime95_mont_wide_20261117/mont0/comparison.csv) · [重绘入口](../../tools/bench/stage1/plot_ntt_cgbn_prime95.ps1) · [共用绘图脚本](../../tools/bench/stage1/plot_ntt_cgbn_prime95.py)

M16319 的完整模数使用 1024 点加权 NTT 和 ladder。RTX 4070 Ti 以 120 条曲线测得 **1.44 秒／曲线**，RTX 4060 Laptop 以 128 条测得 **5.18 秒／曲线**。同指数的 16272 位余因子用 0.63.7 CGBN PRAC 50 分别为 1.57 和 6.74 秒／曲线，Prime95 单核参考为 12.95 秒／曲线。

M262139 的 16384 点加权 ladder 在 4070 Ti 上用 45 条，在 4060 Laptop 上用 30 条，分别为 **27.86** 和 **106.88 秒／曲线**。

### 主图对照系列的数据来源

Stage1 NTT 全位宽矩阵的原始日志、运行配置、调优快照、存档和验证记录集中归档到 `data/stage1/`。归档保留历史版本、未入图的样本、首轮试跑和补测。 [本机矩阵归档](../../data/stage1/)

归档目录采用 `<项目>_<设备>_<版本>[_<说明>]`。项目名用小写 `ntt`、`cgbn` 或 `prime95`，设备名用 `rtx4070ti`、`rtx4060laptop` 等固定写法。多卡以连字符连接，版本按主矩阵报告保留点号，例如 `ntt_rtx4070ti-rtx4060laptop_0.76.9`。`ntt_rtx4060laptop_0.60.0` 中的 `mont_ntt_0599.json` 是该目录随附的 0.59.9 Montgomery 摘要。报告未记录版本时使用 `unknown`。

主图和版本图的绘图入口集中在 `tools/bench/stage1/`，文件名采用 `plot_<项目>[_<图表>].py` 或 `.ps1`。跨项目对照使用 `ntt_cgbn_prime95`，设备和版本从输入路径指定。 [绘图目录](../../tools/bench/stage1/)

- **NTT 0.63.17** 为 Edwards 两卡的历史虚线和 Montgomery 两卡的实线。0.63.17 矩阵按 `gpu0`（4070 Ti）、`gpu1`（4060 Laptop）分目录。 [4070 Ti Edwards](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.63.17/gpu0/ed/summary.json) · [4060 Laptop Edwards](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.63.17/gpu1/ed/summary.json) · [4070 Ti Montgomery](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.63.17/gpu0/mont/summary.json) · [4060 Laptop Montgomery](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.63.17/gpu1/mont/summary.json)
- **NTT 0.62.4 和 0.62.2** 分别是 4070 Ti 和 4060 Laptop 的历史虚线，两种曲线各用自己的摘要。 [0.62.4 Edwards](../../data/stage1/ntt_rtx4070ti_0.62.4/ed128/summary.json) · [0.62.4 Montgomery](../../data/stage1/ntt_rtx4070ti_0.62.4/mont128/summary.json) · [0.62.2 Edwards](../../data/stage1/ntt_rtx4060laptop_0.62.2/ed/summary.json) · [0.62.2 Montgomery](../../data/stage1/ntt_rtx4060laptop_0.62.2/mont/summary.json)
- **NTT 0.61.3 和 0.59.9** 是 Montgomery 图中 4060 Laptop 的两条较早虚线。 [0.61.3 Montgomery](../../data/stage1/ntt_rtx4060laptop_0.61.3/mont/summary.json) · [0.59.9 Montgomery](../../data/stage1/ntt_rtx4060laptop_0.60.0/mont_ntt_0599.json)
- **ECM-ELF CGBN 0.63.7** 的实线按卡读取 `gpu0`、`gpu1` 下的 `ed.json` 和 `mont0.json`。Montgomery 实线还用配对复测中两卡 `comparison.json` 的 PRAC 样本更新三个点。合并时也读取 0.62.3 的 `gpu0_ed_summary.json`、`gpu1_ed_summary.json`、`gpu0_mont0_summary.json` 和 `gpu1_mont0_summary.json`，其中包含早期 GPU 数据和 Prime95 参考。 [0.63.7 摘要目录](../../data/experiments/stage1_slice_baseline_0637/) · [0.62.3 摘要目录](../../data/benchmarks/stage1_cgbn_curve_cost_0623/) · [4070 Ti PRAC 复测](../../data/experiments/stage1_prac_production_0640/paired/gpu0/comparison.json) · [4060 Laptop PRAC 复测](../../data/experiments/stage1_prac_production_0640/paired/gpu1/comparison.json)
- **GMP-ECM CGBN 7.0.6 PARAM3** 的两卡点线共用一份双卡报告。**Prime95 单核**黑线的历史 13 档取自上述 0.62.3 CGBN 汇总里的 `cpu_*` 字段，再并入各曲线的补测日志。 [GMP-ECM 摘要](../../data/experiments/stage1_gmp_ecm_cgbn_wsl/local_706/summary.json) · [Prime95 历史原始日志说明](#prime95-单核基准与-b1-外推) · [补测工作行](../../tools/benchmarks/prime95/worktodo_ecm_stage1_wide.txt) · [Edwards 补测日志](../../tools/benchmarks/prime95/screen_ed_matrix.log) · [Montgomery 补测日志](../../tools/benchmarks/prime95/screen_mont_matrix.log)

绘图 CSV 保留 0.62.3 的 NTT、CGBN 系列和 Montgomery 的配对 ladder 点。主图渲染时隐藏这些系列，版本吞吐图会读取这部分数据。 [版本吞吐图](#按版本比较-gpu-stage1-吞吐)

### 样本与计时

- **Edwards NTT 0.76.9** 于 2026-11-28 用 4070 Ti 和 4060 Laptop 各自的生产 tune 快照固定运行计划。两张卡并行测量相同的 41 个完整梅森模数，每档测两个独立进程。两份 tune 快照的 Stage1 测量均为 Edwards。[本轮口径](#0769-双卡生产复测)
- **RTX 4070 Ti Edwards NTT 0.73.13** 使用补测后的生产 tune 快照选出每档的运行计划，固定配置后用真实 Stage1 进程测两批。采样、设备遥测和复现方式见 [0.73.13 生产复测](#07313-生产复测)。
- **NTT 0.63.17** 2026-11-16 两卡并行采集。每卡分别测试 Edwards 和 Montgomery PARAM0，输入为相同的 29 个完整梅森模数（61–262139 位），只运行 Stage1。固定 0.63.16 对应条件的实测计划。PARAM0 在 0.63.16 缺测的档位使用 0.63.15 的计划。按固定计划的短测时间选择约 5 秒主循环的阶梯 B1，首批偏离 4.25–5.75 秒时允许按档位校准一次。每档最终保留五批同 B1 的正式样本，共 116 个条件、580 批。构建使用 CUDA 13.3.73／sm89、MSVC 14.51.36231、驱动 610.88。见 [阶梯 B1 的主循环计时](STAGE1_MERSENNE_NTT.md#阶梯-b1-的主循环计时)。
- **RTX 4070 Ti 历史 NTT** 在 2610 MHz 上使用相同的 29 个指数。主图的 0.62.4 在 1–128 条范围自适应搜索，使用获选计划实测每种曲线三次。0.62.3 的 1–32 条穷举样本用于版本吞吐对照。各版本使用相同 B1 和阶梯 CUDA event 区间。见 [RTX 4070 Ti 全位宽矩阵](#rtx-4070-ti-全位宽矩阵)。
- **NTT 0.62.2** 使用 GPU1 RTX 4060 Laptop，覆盖 61–262139 位的 26 个完整梅森模数。每个指数重新测量 1–32 条曲线，在调优候选中选实测吞吐最高的计划。两种曲线复用计划，各跑三次真实 Stage1，取 ladder 的 CUDA event，排除准备、回读和发布。
- **RTX 4060 Laptop 历史 NTT** 与本卡 0.62.2 共用 26 个指数、B1 和阶梯计时边界，每指数各测三次。Edwards 最早一版是 0.60.0，Montgomery 是 0.59.9。跨版本曲线体现各版本的实现、计划和并行数。
- **CGBN 0.63.7** 实线为 Edwards NAF w12 和 PARAM0 PRAC 50。两者沿用 0.62.3 的 13 个 318–16272 位余因子与批量，使用三片滚动提交。PARAM0 实线的三个复测点取 PRAC 中位数，误差线表示三批最小至最大值。配对 ladder 与 0.62.3 数据用于版本吞吐对照。见 [优化前基线](#0637-优化前基线)、[配对复测](#param0-prac-50-与-ladder-的配对复测)和 [CGBN 两卡对照](#cgbn-两卡对照)。
- **GMP-ECM 7.0.6** 使用 Montgomery PARAM3，沿用 ECM-ELF CGBN 的余因子和 B1。两组主图将这份数据作为跨实现参考，点乘参数化和设备计时边界随实现而异。见 [GMP-ECM CGBN 参考](#gmp-ecm-cgbn-参考)。
- **Prime95** 使用 4.0 GHz 单核原生 Stage1 计时。Edwards 覆盖 29 个指数，Montgomery 覆盖 28 个指数，两者均测到 M262139，每指数三次。历史数据 B1=1,000,000，补测按各指数的 B1 归一化。图中按完整梅森指数定位，GWNUM 使用原始 `k,b,n,c` 设置。日志未记录精确程序版本。见 [CPU 基准和补测](#prime95-单核基准与-b1-外推)。

GPU 用实际批次时间除以设备计划中的活跃曲线数，再乘 `1,000,000 / B1`。NTT 取主循环的 CUDA event 区间，排除曲线构造、指数和 NAF 准备、字典、Graph 构建、末点回读、GCD 和发布。实线取各条件的样本中位数，阴影为样本的最小至最大值。跨版本结果包含点乘实现、计划、并行数和实测 B1 的影响。固定同一形状的 2XY 融合收益见 [第一层频域融合对照](STAGE1_MERSENNE_NTT.md#原生-edwards-2xy-第一层频域融合)。

PARAM0 的 M61 是 B1 标定的例外。初始 sigma 20260945 的点阶整除两卡试跑的 $operatorname{lcm}(1,ldots,B_1)$，独立 PARI 运算得到无穷远点。0.63.17 在该结果下中止整批。各次失败均保留。正式样本统一以 sigma 20261946 起跑，B1=49152、每批 128 条，主循环中位数为 4070 Ti 的 2.29 秒与 4060 Laptop 的 4.66 秒。验证脚本和试跑日志在本轮实验目录。

除上述 M61 外，115 个条件的主循环中位数为 4.43–5.43 秒。按共同指数逐档计算折算耗时的相对变化，4070 Ti 相对 0.62.4 的 29 档中位数为 −9.4%（Edwards）和 +0.6%（PARAM0）。4060 Laptop 相对 0.62.2 的 26 档中位数分别为 −57.6% 和 −41.3%，该卡矩阵的最大批量从 32 条扩展到 128 条。Edwards 在 4070 Ti 上有 10 档 x-only、7 档 w10、12 档 w12，在 4060 Laptop 上分别为 1、7、21 档。

正式运行区间内，整卡利用率至少 50% 的遥测样本中，4070 Ti 为 2610 MHz、15.02–258.89 W（4230 点，功耗上限 285 W），4060 Laptop 为 1500 MHz、3.77–47.15 W（4379 点）。

0.63.17 的四份 `summary.json`、逐批日志和存档在 `data/stage1/ntt_rtx4070ti-rtx4060laptop_0.63.17/gpu{0,1}/{ed,mont}/`。合并后的绘图 CSV 在 `data/figures/stage1_prime95_mont_wide_20261117/{ed,mont0}/comparison.csv`。历史主图和版本图的重绘命令见 [GMP-ECM CGBN 参考](#gmp-ecm-cgbn-参考)。

按 sigma 核对五批中的 69,000 条曲线结果，校验存档及真因子的整除性。PARAM0 的 M61 两卡 128 条曲线的规范末点逐条一致。CPU 整数参考另对拍 5 个 M61 结果，含一个 Edwards 恒等点。Edwards 的 M251 在主循环前剔除了已得因子的曲线，按实发批量折算。正式样本中 x-only 重放次数为零。详情见实验目录的 `audit.json`。

固定形状对照分别测量短逆变换、前向读入融合、块宽和进位的收益。0.62.3 另有 2560／5120 点归约与 16384 点单曲线调优的专项复测。见 [短逆变换](STAGE1_MERSENNE_NTT.md#短逆变换)、[前向 tile 与进位](STAGE1_MERSENNE_NTT.md#前向-tile-与进位)、[0.62.3 专项复测](STAGE1_MERSENNE_NTT.md#加权归约与-16384-点单曲线调优) 和 [同卡模平方对照](STAGE1_MERSENNE_NTT.md#同卡完整模平方与-prpll)。

#### 0.76.9 双卡生产复测

复用 0.73.13 的 41 个完整梅森模数，从 M107 到 M5242877。两卡共用生产目录中的 Windows CUDA 二进制，驱动为 610.88，二进制的 SHA-256 前缀为 `a92b69e3981f`。4070 Ti 和 4060 Laptop 各自的只读 tune 快照 SHA-256 前缀为 `be7a40b1dc44` 和 `3a6762640373`。在匹配 GPU、覆盖当前指数且满足显存要求的记录中按 `iter_per_s` 降序选择，逐批核对实际长度、NAF、批量、tile、Graph 和 PFA 布局。两卡配置上限为 8000 MiB，分配还受设备实时空闲显存限制。

以 sigma 20260922 起跑，用短跑选择目标约 5 秒主循环的阶梯 B1。各档以同一 B1 测两个独立进程，主图取中位数并标出样本范围。活跃曲线数从主循环计划读取。折算秒／曲线为 `device_ms × 1000 / (活跃曲线数 × B1)`。164 批入图样本含 42,710 条曲线结果，同一设置的两批规范末点、因子和恒等点状态一致。4070 Ti 的 M107 首轮两批耗时差超过 30%，用同一计划复测。M58631、M65521 和 M2399993 使用 tune 文件中吞吐更高的生产观测计划实跑入图。[4070 Ti 计划与逐批计时](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/gpu0/final-summary.json) · [4060 Laptop 计划与逐批计时](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/gpu1/summary.json) · [补测摘要](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/gpu0-runtime/summary.json)

各档设备主循环的中位数为 4070 Ti 的 4.49–5.38 秒、4060 Laptop 的 4.48–5.68 秒。按两卡顺序，M16319 使用 768 点和 512／256 条活跃曲线，折算为 0.67／2.64 秒每条。M262139 使用 12288 点和 52／42 条曲线，折算为 18.44／64.75 秒每条。M5242877 使用 262144 点和 4／2 条曲线，折算为 446.22／1576.88 秒每条。按相同指数比较，4070 Ti 相对 0.73.13 的 41 档折算耗时降幅中位数为 1.1%，4060 Laptop 相对 0.63.17 的 16 个共同采样档为 20.8%。[4070 Ti 逐档数据](../../data/figures/stage1_dual_production_20261128/4070ti-matrix.csv) · [4060 Laptop 逐档数据](../../data/figures/stage1_dual_production_20261128/4060lp-matrix.csv)

全程约每 500 ms 采样，GPU 利用率至少 50% 的样本中，4070 Ti 的 1,028 点为 2610 MHz、12.15–261.68 W，功率上限为 285 W。4060 Laptop 的 1,126 点为 210、825 或 1500 MHz、1.75–45.42 W，驱动未报告功率上限。按逐批高分辨率日志，入图的两卡主循环重叠 120.5 秒。[核对日志](../../data/stage1/ntt_rtx4070ti-rtx4060laptop_0.76.9/audit.log) · [绘图 CSV](../../data/figures/stage1_dual_production_20261128/comparison.csv) · [绘图入口](../../tools/bench/stage1/plot_ntt_cgbn_prime95_edwards.py)

### 0.63.7 优化前基线

2026-11-14 使用 **ECM-ELF 0.63.7** 本地 CUDA 构建，启用 PRAC，CUDA 13.3.73、sm89、MSVC 14.51.36231、驱动 610.88。两张卡沿用 0.62.3 的 13 个余因子、每档 B1 和批量，分别测 CUDA CGBN Edwards NAF 和 Suyama Montgomery PARAM0 PRAC，每卡每种算法每个输入一批。TPB128，每 SM 发射两个 block。每批使用从 20260922 开始的连续 sigma、三片滚动提交和标准等待。关闭周期检查点、指数缓存、PRAC 计划缓存和 Stage2 交接。两卡采集有重叠。

- **Edwards NAF** 使用 `edwards_naf_window_bits = 12`、`edwards_doubling = 1`（2XY），标量为 `48·lcm(1…B1)`。从日志取 `loop_gpu_ms`，字典生成的 `dictionary_gpu_ms` 单独保留。
- **PARAM0 PRAC** 使用 `ECM_GPU_STAGE1_ALGO=prac`、`ECM_PRAC_SEARCH=50`、baseline 内核和默认分档寄存器策略。沿用原矩阵的 `montgomery_lcm_multiplier = "1"`。从 `Stage1 PRAC completed` 取 `kernel`，采用每片 CUDA event 区间的累计值。

0.63.7 的新线只累计每片开始至算术 kernel 完成的 CUDA event，排除切片之间的间隙和错误快照回读。它也排除曲线构造、指数或 NAF 编码、字典生成、PRAC 搜索、上传和域初始化、末点回读、GCD 与存档。每批时间除以实际曲线数，再乘 `1,000,000 / B1`。旧线各自沿用原计时边界。新旧 CGBN 曲线之间同时有算法、窗口或倍点公式及切片策略差异。

主表单位为折算到 B1=1,000,000 的**秒／曲线**。批量按 4070 Ti／4060 Laptop 排列。M1009、M2003 和 M5003 的 PRAC 列取三批复测中位数。

| M 指数 | 余因子位宽 | 实测 B1 | 曲线／批 | 4070 Ti NAF w12 | 4070 Ti PRAC 50 | 4060 Laptop NAF w12 | 4060 Laptop PRAC 50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 503 | 318 | 1,000,000 | 3,840／1,536 | 0.004866 | 0.006327 | 0.020818 | 0.027060 |
| 1009 | 383 | 1,000,000 | 3,840／1,536 | 0.004979 | 0.007773 | 0.021300 | 0.033227 |
| 2003 | 1939 | 200,000 | 1,920／768 | 0.028603 | 0.045888 | 0.121698 | 0.187312 |
| 3001 | 2726 | 50,000 | 960／384 | 0.064918 | 0.079757 | 0.278120 | 0.341357 |
| 4001 | 3600 | 50,000 | 960／384 | 0.101921 | 0.128094 | 0.436576 | 0.547576 |
| 5003 | 4667 | 50,000 | 960／384 | 0.148519 | 0.205569 | 0.635922 | 0.879748 |
| 6011 | 5872 | 50,000 | 960／384 | 0.211184 | 0.246282 | 0.904041 | 1.053699 |
| 7001 | 6797 | 50,000 | 960／384 | 0.279281 | 0.320923 | 1.194978 | 1.372568 |
| 8011 | 7995 | 50,000 | 960／384 | 0.357992 | 0.406095 | 1.532202 | 1.737153 |
| 10267 | 10232 | 10,000 | 480／192 | 0.560487 | 0.664505 | 2.382285 | 2.846106 |
| 12511 | 12285 | 10,000 | 480／192 | 0.796812 | 1.059493 | 3.414993 | 4.509915 |
| 14401 | 14328 | 10,000 | 480／192 | 1.066333 | 1.226756 | 4.505285 | 5.254049 |
| 16319 | 16272 | 10,000 | 480／192 | 1.365004 | 1.572872 | 5.766727 | 6.736118 |

相对 0.62.3，Edwards 新线在 13 档均较快，主循环降幅中位数为 **7.17%（4070 Ti）／9.04%（4060 Laptop）**。PARAM0 PRAC 50 相对旧 ladder 的主循环耗时变化为 **−11.04%～+6.22%／−12.48%～+2.48%**，降幅中位数为 **8.99%／10.58%**。同构建、同口径的差异见下节配对复测。

GPU 利用率至少 50% 的采样中，4070 Ti 的 868 点均为 2610 MHz，板功耗 15.90–192.87 W，中位数 167.26 W，功率上限读数 285 W。4060 Laptop 的 1476 点均为 1500 MHz，板功耗 9.63–26.49 W，中位数 24.91 W，功率上限未报告。52 批的 48,384 条存档全部通过校验并与 0.62.3 的相同输入和 sigma 逐条一致。两卡共同覆盖的 13,824 条存档也一致。本矩阵没有因子命中。原始日志、TOML、运行报告和 `verification.json` 位于 `data/experiments/stage1_slice_baseline_0637/`。

复测用 [主循环矩阵采集器](../../tools/bench/bench_stage1_cgbn_baseline.py)，从仓库根目录运行，`--exe` 指向已启用 PRAC 且覆盖矩阵容器的 0.63.7 Stage1 构建。

```powershell
$out = 'data/experiments/stage1_slice_baseline_0637'
$worker = "$out/build/ecm_cuda.exe"
# 为重测选择尚未创建的输出目录。
python tools/bench/bench_stage1_cgbn_baseline.py --exe $worker --version 0.63.7 --device 0 --output "$out/retest-gpu0"
python tools/bench/bench_stage1_cgbn_baseline.py --exe $worker --version 0.63.7 --device 1 --output "$out/retest-gpu1"
```

0.63.7 对比图的 NTT 数据来自 4060 Laptop 的 0.62.2、0.61.3、0.60.0 归档和 4070 Ti 的 0.62.4、0.62.3 归档。CGBN 数据来自 `data/benchmarks/stage1_cgbn_curve_cost_0623/` 和本轮的 CUDA CGBN 报告。合并后的绘图 CSV 位于 `data/figures/stage1_slice_baseline_0637/{ed,mont0}/comparison.csv`。 [矩阵归档](../../data/stage1/)

### PARAM0 PRAC 50 与 ladder 的配对复测

三档复测归入 **0.63.7 算法基线**。采集时的本机构建日志自报临时版本 0.64.0（sm89、CUDA 13.3.73、MSVC 14.51.36231、驱动 610.88），PRAC 与 ladder 点乘算法沿用 0.63.7。输入、B1、sigma 和批量沿用主矩阵。两种算法都使用 LCM=1、TPB128、每 SM 发射两个 block、三片滚动提交及标准等待。每种条件交错执行三组 PRAC 50／ladder，切片 event 均从发射前计到该 kernel 完成。百分比为每组 `100 × (PRAC / ladder − 1)` 的中位数，正数表示 PRAC 较慢。

| 指数 | 余因子位宽 | CUDA 容器／TPI | 4070 Ti | 4060 Laptop |
|---:|---:|---:|---:|---:|
| M1009 | 383 | 512／4 | +1.29% | +0.89% |
| M2003 | 1939 | 2048／8 | +4.49% | −0.23% |
| M5003 | 4667 | 5120／16 | +2.62% | +2.48% |

4070 Ti 三档的配对变化范围依次为 +1.29%～+1.30%、+4.45%～+4.53%、+2.61%～+2.63%。4060 Laptop 上 M2003 的收益只有 0.23%，另外两档均稳定慢于 ladder。两卡采集有重叠。GPU 利用率至少 50% 的样本中，4070 Ti 频率为 2610 MHz，功耗中位数 100.53 W，范围 37.24～175.10 W，功率上限 285 W。4060 Laptop 为 1500 MHz，功耗中位数 15.91 W，范围 8.80～25.00 W，功率上限未报告。

36 批的 56,448 条存档均通过 checksum 校验，并与 0.63.7 相同 sigma 的归一化末点逐条相同。三档的 PRAC 与 ladder 寄存器数分别为每线程 56、56、128。PRAC 的每线程静态栈相对 ladder 分别由 128、360、104 B 增到 208、504、328 B。PRAC 需要同时维护三个差分点，并读取逐素数描述符。静态栈显示资源成本有差异，动态耗时仍需单独剖析。记录见 `data/experiments/stage1_prac_production_0640/paired/gpu{0,1}/` 和同实验目录的 `resource-usage.txt`。

绘图入口以 `--cgbn-retest <设备号> <comparison.json>` 读取两卡的复测数据。主图用其中的 PRAC 中位数替换对应点，版本比较按实测吞吐从 ladder 和 PRAC 中选择。

### GMP-ECM CGBN 参考

2026-11-16 在 WSL2 上用本地 `D:/code/GIMPS/gmp-ecm/gpu/ecm` 测试。程序自报 **GMP-ECM 7.0.6 / GMP 6.3.0**，设备代码为 `compile_80`，驱动为 610.88。这份构建保留原 CGBN 点乘算术，具有宽位实例和 GPU 检查点支持。测试关闭周期检查点（`-gpuckpt 0`），只运行 Stage1（`B2=0`）。短测中传入 B2=B1 会被向上取整，产生少量 CPU Stage2 工作。

两卡使用同样的 13 个余因子和 B1，覆盖 318～16272 位。每档请求 1024 条，以 `sigma=3:20260922` 开始，连续三批独立进程；两张卡的采集有重叠。曲线数以 GPU 日志实际执行数为准，存档核对 PARAM、B1 和 sigma 范围。比较用 `Computing … Step 1 took … ms of GPU time` 的设备秒数，取三批中位数，除以曲线数后乘 `1,000,000 / B1`。设备事件覆盖标量上传、设备初始化和切片间隔，截至末片同步完成；主机指数准备、最终设备回读、GCD 和存档在计时区间外。主图阴影为三批最小至最大值。

78 批均实际计算 1024 条曲线，79,872 条存档通过数量及身份校验。各档三批耗时的极差除以中位数，最大值为 4070 Ti 的 0.71% 和 4060 Laptop 的 0.33%。利用率至少 50% 的遥测窗口中，4070 Ti 为 2610 MHz，功耗 32.74～142.53 W（1259 点，285 W 上限）。4060 Laptop 为 1500 MHz，功耗 7.73～24.63 W（3547 点，功耗上限未报告）。遥测从基准启动后开始采集。

| M 指数 | 实际位宽 | 实测 B1 | 4070 Ti（秒／曲线，B1=1e6） | 4060 Laptop（秒／曲线，B1=1e6） |
|---:|---:|---:|---:|---:|
| 503 | 318 | 1,000,000 | 0.0260 | 0.0448 |
| 1009 | 383 | 1,000,000 | 0.0259 | 0.0448 |
| 2003 | 1939 | 200,000 | 0.0610 | 0.1757 |
| 3001 | 2726 | 50,000 | 0.1208 | 0.3096 |
| 4001 | 3600 | 50,000 | 0.1938 | 0.4929 |
| 5003 | 4667 | 50,000 | 0.2888 | 0.7396 |
| 6011 | 5872 | 50,000 | 0.4122 | 1.0691 |
| 7001 | 6797 | 50,000 | 0.5445 | 1.4164 |
| 8011 | 7995 | 50,000 | 0.7026 | 1.8308 |
| 10267 | 10232 | 10,000 | 0.8216 | 2.8273 |
| 12511 | 12285 | 10,000 | 1.3411 | 4.6176 |
| 14401 | 14328 | 10,000 | 1.5548 | 5.3540 |
| 16319 | 16272 | 10,000 | 2.0140 | 6.9388 |

原始日志、存档及 `summary.json` 位于 `data/experiments/stage1_gmp_ecm_cgbn_wsl/local_706/`。采集命令在 WSL 中从仓库根目录运行，工作行复用 CUDA CGBN 主矩阵，`--output` 指向新的实验目录。[采集脚本](../../tools/bench/bench_stage1_gmp_ecm_cgbn.py)

```bash
python3 tools/bench/bench_stage1_gmp_ecm_cgbn.py \
  --exe /mnt/d/code/GIMPS/gmp-ecm/gpu/ecm \
  --worktodo tools/benchmarks/stage1/rtx4070ti/worktodo_mont0.txt \
  --output data/experiments/stage1_gmp_ecm_cgbn_wsl/retest \
  --devices 0 1 --curves 1024 --repeats 3
```

在 Windows PowerShell 中，用该报告生成历史 Edwards 和 Montgomery 的线性、对数主图，以及两组版本图。当前 Edwards 主图将这些历史系列与两个 GPU 的生产复测合并。 [历史绘图入口](../../tools/bench/stage1/plot_ntt_cgbn_prime95.ps1) · [当前 Edwards 主图重绘](#0769-双卡生产复测)

```powershell
$report = 'data/experiments/stage1_gmp_ecm_cgbn_wsl/local_706/summary.json'
.\tools\bench\stage1\plot_ntt_cgbn_prime95.ps1 -GmpEcmCgbn $report -Publish
```

#### 绘图数据格式

`-GmpEcmCgbn` 接受 UTF-8 JSON。顶层记录 `version`、`timing` 和 `devices`。每个设备用完整 GPU 名称匹配主图；每档必须使用已有矩阵中的 `exponent` 和对应的余因子 `bits`。`stage1_seconds` 填各次 GPU **整批**的原始秒数，`curves` 填该档每批实际执行的曲线数。以下为实测的一档。

```json
{
  "version": "7.0.6",
  "timing": "GMP-ECM native CUDA Stage1 event",
  "devices": [
    {
      "gpu_model": "NVIDIA GeForce RTX 4070 Ti",
      "rows": [
        {"exponent": 2003, "bits": 1939, "b1": 200000, "curves": 1024,
         "stage1_seconds": [12.534, 12.469, 12.496]}
      ]
    }
  ]
}
```

第二张卡使用另一个设备对象，名称为 `NVIDIA GeForce RTX 4060 Laptop GPU`。主图脚本把这个报告与 ECM-ELF NTT 汇总、CGBN 报告和 Prime95 工作行／日志合并，将中位数及最小／最大值折算到 B1=100 万并输出 `comparison.csv`。当前 Edwards 主图在旧版合并数据的基础上加入生产复测结果。版本图读取旧版合并 CSV、0.63.17 NTT 矩阵和 Git 中的历史表，选择四个指数上各版本的最快已测配置，把折算秒／曲线取倒数，再输出数据明细 `selected.csv`。两组主图和版本图共用同一份 GMP-ECM 输入。[主图脚本](../../tools/bench/stage1/plot_ntt_cgbn_prime95.py) · [版本图脚本](../../tools/bench/stage1/plot_gpu_version_throughput.py)

## XDNA 2 PARAM3 多列主循环吞吐

本机 Ryzen AI 9 HX 370 的 Strix NPU 运行 512 位 Montgomery PARAM3，设备模乘使用 32 lane SIMD CIOS。矩阵横轴扫描 1 至 32 个计算 tile，按每列 4 个依次放置。纵轴为每 tile 的有效曲线数，取 1、2、4、8、16、32、64、128、256。少于 32 条时填充剩余 lane，超过 32 条时每 tile 依次处理多个 32-lane 块。每列有独立 shim，所有列在同一提交内并行计算。[XDNA 实现与复现](../development/XDNA_PARAM3_STAGE1_DRAFT.md)

输入为 `N=65537·(2^495−31)`、起始 `sigma=20261203`、`B1=128` 和 `lcm(1,…,B1)`。从预置的 `P,2P` 推进 183 位，分为五段 32 位和末段 23 位。按[主图的主循环边界](#样本与计时)统计实际进入 ladder 的曲线步数。NPU 用完整分段主循环的同步墙钟，包含提交、搬运、运算和五次跨段状态回装，排除曲线构造、标量准备、首次编译与分配、预热、最终回读、GCD 和发布。每格完成独立 CPU 对拍后预热一次，取三个完整主循环样本。有效 `iter/s = Σ(有效曲线数 × 183) / Σ(主循环秒数)`。一个 iter 对应一条曲线的一次 ladder 位更新。[采集入口](../../tools/bench/bench_xdna_param3.py) · [矩阵原始样本与源码 SHA-256](../../data/experiments/xdna2_param3_multicol_20261203/matrix.jsonl)

测量使用 Windows 平衡电源方案，测前设备模式为 Default。XRT `2.21.0`、NPU 驱动 `32.0.20102.4480`、固件 `1.1.2.64`、MLIR-AIE `1.4.5`、Peano `22.0.0.2026102001+4f5df13d`。本轮未连续采样功耗、频率或温度。[环境与电源状态](../../data/experiments/xdna2_param3_multicol_20261203/environment.log)

![XDNA 2 PARAM3 Stage1 多列吞吐热图，横轴为计算 tile 数，纵轴为每 tile 的曲线数](attachments/xdna2-param3-stage1-throughput.png)

上图绿线为各 tile 数的总吞吐峰值。中图按各 tile 数的峰值归一化，下图保留绝对吞吐。黑叉表示实测峰值批量，红圈表示达到该峰值 95% 的最小档。**从 1 到 32 tile，实测峰值均出现在 256 条/tile，达到各自峰值 95% 的最小档均为 64 条/tile。** 256 条/tile 时，32 tile 相对单 tile 的主循环吞吐为 31.96 倍。[逐格 CSV](../../data/benchmarks/xdna2_param3_multicol_20261203/throughput.csv) · [绘图入口](../../tools/bench/stage1/plot_xdna_param3.py)

| 32 tile 的每 tile 曲线数 | 整批有效曲线 | 主循环 iter/s | 相对矩阵峰值 | 整批 p50 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1,024 | 1,675,383 | 94.96% | 111.75 ms |
| **64** | **2,048** | **1,719,801** | **97.48%** | **217.45 ms** |
| 128 | 4,096 | 1,750,918 | 99.24% | 428.07 ms |
| 256 | 8,192 | 1,764,314 | 100% | 849.84 ms |

对于持续供给的任务，32 tile × 64 条/tile 是矩阵中达到全局峰值 95% 的最小整批，p50 比峰值配置低 74.4%。若每次只有 1,024 条，32 tile × 32 条/tile 的主循环约 112 ms。同样的 1,024 条集中在 4 tile、每 tile 256 条时约为 848 ms。全阵列配置的吞吐为单列配置的 7.59 倍。低于 32 条/tile 时部分 SIMD lane 空置。32 tile 上从 16 增至 32 条/tile，主循环都约 112 ms，有效吞吐从 83.4 万升至 167.5 万 iter/s。

全阵列交错复测 `32 / 64 / 128 / 256` 条/tile，每档 9 个主循环样本。依次得到 166.65、171.91、174.91、176.53 万 iter/s，64 条/tile 为复测峰值的 97.38%。此前一组独立候选复测中，256 条/tile 得到 203.83 万 iter/s，64 条/tile 得到 164.48 万 iter/s。该组波动原因尚待连续频率和功耗记录确认，图表的颜色与选点均取完整矩阵。[交错复测](../../data/experiments/xdna2_param3_multicol_20261203/interleaved-repeat.jsonl) · [测前与测后环境](../../data/experiments/xdna2_param3_multicol_20261203/interleaved-environment.log) · [独立候选复测](../../data/experiments/xdna2_param3_multicol_20261203/candidate-repeat.jsonl)

288 个配置共得到 864 个正式样本。每格核对全部段边界的两组 `X:Z`、填充 lane 和末点 GCD，按格累计核对 6,475,392 个坐标及 269,808 个末点 GCD。生成 IR 核对了各配置的列和计算 tile 放置。[产物 SHA-256 与列布局](../../data/experiments/xdna2_param3_multicol_20261203/device-builds.csv)

## 按版本比较 GPU Stage1 吞吐

四档固定使用 M2003、M4001、M8011、M16319。NTT 计算完整梅森模数，CGBN 计算同一输入剥除已知因子后的 1939、3600、7995、16272 位余因子。柱顶数值为折算到 B1=1,000,000 的曲线／秒，即 `曲线数 × 实测 B1 / (批次秒 × 1,000,000)`。每张卡、每种后端、每个版本各取已测可比配置中吞吐最高的一组，有重复样本时先取每组时间中位数。缺测组合留空。

![Edwards Stage1 四个位宽的 GPU 版本吞吐柱状图](attachments/stage1-ed-version-throughput.png)

![Montgomery PARAM0 Stage1 四个位宽的 GPU 版本吞吐柱状图](attachments/stage1-mont0-version-throughput.png)

GPU 实心柱使用设备主循环计时，斜线柱使用含设备准备的全局计时。黑柱为 4.0 GHz 单核 Prime95，采用各曲线族三次原生 Stage1 计时的中位数，按相同 B1 折算。Prime95 的 GWNUM 使用完整梅森指数设置算术位宽，原日志未记录精确版本。Edwards 和 Montgomery 子图在黑柱右侧均列出同一组 GMP-ECM PARAM3 参考。蓝柱对应 4070 Ti，橙柱对应 4060 Laptop，GMP-ECM 名称标在横轴。见 [Prime95 单核基准与 B1 外推](#prime95-单核基准与-b1-外推)和 [GMP-ECM CGBN 参考](#gmp-ecm-cgbn-参考)。

跨版本使用各轮实测配置。0.63.17 的 16 根 NTT 柱来自本轮两卡矩阵，每档取五批正式样本的中位数，按实测 B1 和进入主循环的曲线数折算。0.62.4 的 RTX 4070 Ti NTT 允许搜索最多 128 条，0.62.3 的上限为 32 条。0.63.7 的 PARAM0 在 M2003 上选取同批复测的获胜路径，4070 Ti 为 ladder，4060 Laptop 为 PRAC 50。更早的折叠测试使用不同原模数或批量。见 [样本与计时](#样本与计时)和[PRAC 配对复测](#param0-prac-50-与-ladder-的配对复测)。

早期 CGBN 数据来自 Git 快照 `2d091243:docs/performance/STAGE1.md` 和 `fed434ef:docs/performance/CGBN_SQUARE.md`。0.57.16 取历史构建的启动版本，三档均选原 CGBN。其余来源为 0.63.17 的四份矩阵 `summary.json`、主图的 `comparison.csv` 及 0.60.2 PARAM0 自动选型复测。逐柱的版本、计时区间和来源记录在 `data/benchmarks/stage1_version_throughput/selected.csv`。0.63.17 样本还记录 NTT 长度、点乘路径、活跃批量和 B1。[版本吞吐绘图脚本](../../tools/bench/stage1/plot_gpu_version_throughput.py) · [早期 4070 Ti 工况](#输入与工况) · [CGBN 历史 A/B](CGBN_SQUARE.md#平方装配与redc融合的完整stage1资格) · [0.60.2 全位宽复测](STAGE1_MERSENNE_NTT.md#0602-全位宽复测与精确边界)

## OpenCL 小位宽对照

### OpenCL PARAM3 与 CUDA CGBN

在 RTX 4060 Laptop 上，6144 条并行时，122、127、224、378、506 位样本由 OpenCL 领先。521 和 762 位接近持平，1018 位起的实测点由 CUDA 领先。减到 1024 条时，506 位已经由 CUDA 领先。两者都跑 Montgomery param 3 阶梯。OpenCL 的 `cgbn` 是同一套 OpenCL 阶梯的兼容入口，跨实现对照必须选择 CUDA 后端的 `cgbn`。

#### 相同批量的设备吞吐

每格均为 OpenCL / CUDA，单位为百万曲线阶梯步每秒。倍率为 OpenCL 除以 CUDA。末列按队列任务完成间隔统计，包含读回、端点处理、写出和队列更新。两种计时有重叠。

| 模数位数 | 容器位数 | 1024 条 | 6144 条 | 6144 条倍率 | 6144 条完整队列 |
|---:|---:|---:|---:|---:|---:|
| 122 | 128 | 222.84 / 45.80 | 1336.94 / 106.40 | 12.57 | 55.63 / 37.78 |
| 127 | 192 | 145.62 / 35.22 | 867.81 / 80.13 | 10.83 | 57.67 / 35.70 |
| 224 | 256 | 94.38 / 42.97 | 557.22 / 106.42 | 5.24 | 47.42 / 34.23 |
| 378 | 384 | 53.93 / 34.44 | 231.45 / 89.50 | 2.59 | 42.15 / 32.23 |
| 506 | 512 | 25.95 / 30.12 | 122.82 / 89.35 | 1.37 | 34.71 / 32.20 |
| 521 | 768 | 11.00 / 31.04 | 54.59 / 53.95 | 1.01 | 27.98 / 26.96 |
| 762 | 768 | 11.04 / 31.05 | 54.38 / 53.94 | 1.01 | 25.04 / 24.75 |
| 1018 | 1024 | 6.96 / 23.44 | 29.20 / 37.29 | 0.78 | 17.63 / 19.67 |

[主测](../../data/experiments/param3_cgbn_bc3fc079/steady/)使用 B1=5000，每条曲线 7210 步，每种组合预热一次再取三次中位数，各组设备时间极差最高为中位数的 1.04%。包含空闲期的功耗采样共 584 点，2.75～30.21 W。[汇总](../../data/experiments/param3_cgbn_bc3fc079/steady-report.log)

521 位为[单独补测](../../data/experiments/param3_cgbn_bc3fc079/m521/)，与主测相同设置，OpenCL 先跑，功耗 109 点，2.73～25.59 W。[汇总](../../data/experiments/param3_cgbn_bc3fc079/m521-report.log)

#### 506～762 位的批量分界

同一 B1=5000，按主测条件[再测三档批量](../../data/experiments/param3_cgbn_bc3fc079/edge/)。设备吞吐单位沿用上表。功耗 625 点，2.75～29.93 W。[汇总](../../data/experiments/param3_cgbn_bc3fc079/edge-report.log)

| 模数位数 | 4096 条 | 5120 条 | 8192 条 | 五档中各自最高的设备吞吐 | 各自最佳批量 |
|---:|---:|---:|---:|---:|---:|
| 506 | 89.70 / 77.12 | 112.16 / 84.29 | 124.87 / 75.94 | 124.87 / 89.35 | 8192 / 6144 |
| 521 | 40.11 / 48.40 | 48.80 / 50.73 | 38.06 / 53.39 | 54.59 / 53.95 | 6144 / 6144 |
| 762 | 40.35 / 48.37 | 49.25 / 50.71 | 37.92 / 53.38 | 54.38 / 53.94 | 6144 / 6144 |

506 位在 8192 条时 OpenCL 领先 64%，按两端各自最佳实测批量则领先 40%。完整队列的五档最高值为 34.95 / 38.45，分别在 8192 / 4096 条。此处 CUDA 的三次队列吞吐为 38.5、38.5、32.3，波动较大。生产选型还需考虑主机和写盘成本。两个 768 位容器样本的 OpenCL 吞吐在 6144 条附近追平 CUDA，升至 8192 条却下降约 30%。该档宜保留实测批量，避免按并行数线性估算。

[补充批量扫描](../../data/experiments/param3_cgbn_bc3fc079/paired/)使用 B1=2000，每条 2877 步，每个任务前额外插入 512 条同模数预热。3072 条时 506 位为 74.94 / 74.87，762 位为 32.06 / 50.98。762 位放大至 6144、12288 条后分别为 54.31 / 53.71、54.24 / 55.98。按各自最佳实测批量比较，762 位和 1018 位的 OpenCL 峰值分别为 54.31、29.17，均在 6144 条。CUDA 对应为 55.98、38.82，均在 12288 条。短任务间隔可使 GPU 降频，额外预热仍有部分组的极差超过 10%，尤其是 122～378 位的大批量。此处仅引用两端极差均未超过 10% 的组。1547 点，2.75～27.53 W。[含全部波动记录的汇总](../../data/experiments/param3_cgbn_bc3fc079/paired-report.log)

[长标量复测](../../data/experiments/param3_cgbn_bc3fc079/long/)固定 6144 条，B1=20000，每条 28820 步。506 位的设备吞吐为 122.90 / 89.92，完整队列为 76.71 / 62.41。762 位的设备吞吐为 54.45 / 54.25，完整队列为 43.51 / 42.11。采样 295 点，5.57～30.93 W。[汇总](../../data/experiments/param3_cgbn_bc3fc079/long-report.log)

#### 低位宽容器收益

[原 OpenCL 构建](../../data/experiments/param3_cgbn_bc3fc079/old122/)使用 0.96.2 `6c3ee6bc78e9`，同一 122 位输入在 192 位容器中使用 PTX FIPS。与主测同一 B1、曲线数、采样方法和设备，自动工作组，核对新旧两侧的全部端点。旧程序先跑 CUDA 再跑 OpenCL，新程序次序相反。旧程序采集 56 点，2.71～13.90 W。[汇总](../../data/experiments/param3_cgbn_bc3fc079/old-report.log)

| 曲线数 | 192 位 PTX FIPS | 128 位 CIOS | 设备吞吐增幅 | 完整队列增幅 |
|---:|---:|---:|---:|---:|
| 1024 | 145.66 | 222.84 | 52.98% | 5.94% |
| 6144 | 867.49 | 1336.94 | 54.12% | 3.86% |

两端同时改变了容器和乘法实现，数据反映实际使用这两种组合的收益。更短的阶梯使读回、保存和队列更新占比增大。不能据此推断端到端耗时按设备吞吐同比例缩短。

#### 1024 位以上的容器

同机使用 B1=500，每条推进 723 步，OpenCL 使用自动注册的固定 CIOS、驱动工作组，CUDA 保留相同 CGBN 构建。输入按表中顺序取 $k=825,1203,1751,1011$，其他采样条件与主测相同。541 点、2.69～29.51 W。[原始输出](../../data/experiments/param3_cgbn_bc3fc079/wide/) · [汇总](../../data/experiments/param3_cgbn_bc3fc079/wide-report.log)

| 模数位数 | OpenCL / CUDA 容器 | 3072 条 | 6144 条 | 6144 条倍率 |
|---:|---:|---:|---:|---:|
| 1274 | 1536 / 1280 | 5.79 / 25.51 | 11.38 / 27.05 | 0.42 |
| 1530 | 1536 / 1536 | 5.94 / 18.92 | 11.67 / 20.03 | 0.58 |
| 1786 | 2048 / 1792 | 2.98 / 14.76 | 5.65 / 15.41 | 0.37 |
| 2042 | 2048 / 2048 | 3.04 / 11.82 | 5.79 / 12.32 | 0.47 |

这四组由 CUDA 领先。OpenCL 的 1280、1792 位档会因为加减算子提升容器。即使双方容器相同，1530 和 2042 位也仍有差距。未测 2042 位以上，未比较其他 GPU 或非默认宽位算子。

#### 对照条件

- Windows，RTX 4060 Laptop，设备 1，驱动 610.88，未锁频。功耗来自 nvidia-smi，约每 200 ms 采一次。OpenCL 0.96.3 独立构建 SHA-256 前缀 `d4bdd6b784b0`，CUDA 0.96.2 `02f0ad461cb4`，CUDA 13.3，SM 89，TPB 128。CUDA 每个大整数使用 4 或 8 个线程，OpenCL 私有阶梯使用一个工作项。
- 输入为 $2^b-k$。按上表顺序，$k$ 分别为 3、1、63、417、45、1、143、57。起始 sigma 20261203，LCM 倍数 1，B2=0，关闭接力和指数缓存。每个位宽各启一个常驻进程，按位宽交替交换两端次序。每个任务固定一批，核对全部 sigma 与 X，另用独立阶梯复核抽样点。
- OpenCL 使用 [指定算子](../../tools/bench/stage1_m3_4060lp.json)。122 位使用固定 CIOS，127、224 位使用 PTX FIPS，三者工作组自动。378、506、521、762 位用 FIOS 和对称平方，1018 位用 FIOS，后五个样本工作组 64。这里测试的是这些具体组合，调优表、驱动和手动选项会影响结果。
- [对照脚本](../../tools/bench/bench_stage1_m3.py)以实际曲线数乘以（标量位数减一），再除以设备事件秒数。OpenCL 累加每个阶梯内核开始到结束的时间，CUDA 累加各切片的事件时间，可能包括切片内等待。两者均排除一次性编译、上传、最终读回及发布。不要用 CUDA 初始化阶段开始记录的 `gputime` 直接对比 OpenCL `active_ns`。
- 分界只适用于实测点。容器每档预留 6 位，不能从单点推断整段模数、其他标量、GPU 或后端的胜负。没有修改跨后端自动路由。

在仓库根目录复跑主测时，选择同一物理 GPU 对应的 CUDA 和 OpenCL 序号，并核对 nvidia-smi 序号。输出目录须为新路径。可用下面的命令建立独立缓存。

```powershell
python -B tools/bench/bench_stage1_m3.py --cuda build_m3cuda/ecm_cuda.exe --opencl build_m3ocl/ecm.exe `
  --device 1 --smi 1 --expect "4060 Laptop" `
  --recipes tools/bench/stage1_m3_4060lp.json `
  --bits 122 127 224 378 506 762 1018 --batch 1024 6144 --b1 5000 --reverse `
  --out data/experiments/m3-steady-replay
```

### OpenCL PARAM3 低位宽性能

RTX 4060 Laptop 上，192 至 512 位容器的 1024 条曲线热循环耗时缩短 14.05% 至 20.63%。384、512 位限制 CIOS 外层展开后，阶梯编译和二进制加载耗时也缩短。这两档热缓存的单进程总耗时分别下降约 43% 和 65%。[选型与调度条件](../architecture/OPENCL.md)限定了适用路径。

下表为 0.93.4 → 0.93.5，时间单位均为 ms。每档、每版先用空应用缓存启动一次，记录阶梯的首次 `clBuildProgram`，未清理驱动缓存。随后交替启动三对独立进程，每次命中两个缓存文件。除首次编译外，各列取这三次的中位数。降幅按两版热循环中位数计算。

| 模数 / 容器位数 | 热循环 | 循环降幅 | 提交次数 | 新版设备执行 | 热缓存进程 | 首次阶梯编译 |
|---:|---:|---:|---:|---:|---:|---:|
| 127 / 192 | 42.545 → 33.766 | 20.63% | 40 → 5 | 31.622 | 2009 → 1962 | 1154 → 1546 |
| 224 / 256 | 57.585 → 49.495 | 14.05% | 40 → 5 | 47.072 | 2018 → 1912 | 1688 → 1649 |
| 378 / 384 | 132.633 → 111.571 | 15.88% | 40 → 6 | 108.750 | 3207 → 1843 | 5089 → 893 |
| 506 / 512 | 220.634 → 186.713 | 15.37% | 40 → 8 | 182.858 | 5871 → 2035 | 9439 → 1152 |
| 521 / 768 | 420.168 → 409.475 | 2.54% | 40 → 11 | 404.593 | 2345 → 2398 | 1862 → 1830 |
| 1018 / 1024 | 677.835 → 663.018 | 2.19% | 40 → 16 | 655.411 | 3023 → 2968 | 3804 → 4424 |
| 1530 / 1536 | 1531.129 → 1522.463 | 0.57% | 42 → 32 | 1498.918 | 4245 → 4927 | 8570 → 8729 |
| 2042 / 2048 | 2903.895 → 2897.146 | 0.23% | 51 → 59 | 2855.249 | 7729 → 7811 | 14684 → 14995 |

热循环是主机测得的 `gputime_ms`，从初始缓冲区就绪起，含设置参数、提交、同步、进度和最终读回。旧版还在此区间转换坐标。设备执行是新版 `--profile-ops` 的事件开始至结束之和，已包含在循环中。进程时间从启动到退出，含驱动初始化、加载、自检、计算、求商、gcd 和写出结果。首次阶梯编译不含自检。

768、1536、2048 位容器的热缓存进程总耗时分别增加约 2.3%、16.1%、1.1%。1536 位两版的阶梯和自检缓存分别逐字节相同，阶梯二进制加载加构建的中位数却从 998 ms 增至 1560 ms。2048 位为接近 50 ms 的切片目标增加了提交次数。两档循环差异均小于 1%。192 和 1024 位首次编译也有变慢。首次只有一个样本，热缓存只有三对，无法断定小差异能稳定复现。

2026-12-14，Windows，MSVC 14.51 Release，关闭 CUDA，独立程序 SHA-256 前缀为 `c7504bfc5a55` 和 `2f36b3e30275`。NVIDIA GeForce RTX 4060 Laptop GPU，驱动 610.88，默认功耗与频率管理，未报告功耗上限。以 200 ms 间隔请求遥测，1438 个样本中 GPU 利用率至少 20% 的 243 个样本功耗中位数为 13.24 W，范围 2.88 至 15.69 W，SM 时钟中位数为 1500 MHz。

Montgomery PARAM3，B1=2000，B2=0，LCM 倍数 1，标量 2878 位，sigma 从 20261203 至 20262226。按表中模数位数 b 依次取 N=2ᵇ−δ，δ 为 1、63、417、45、1、57、1203、1011。64 次进程输出按位宽逐 sigma 比对一致，每档另对首条、中间一条和末条做 CPU 阶梯校验。未测常驻进程吞吐、其他设备或算法交叉点。

[复现命令](../../tools/build/README.md#opencl-param3-验证) · [程序和资源身份](../../data/experiments/opencl_param3_perf_3b68d487/final/builds.json) · [逐进程数据](../../data/experiments/opencl_param3_perf_3b68d487/final/runs.jsonl) · [汇总](../../data/experiments/opencl_param3_perf_3b68d487/final/summary.json) · [遥测](../../data/experiments/opencl_param3_perf_3b68d487/final/gpu.csv)

### OpenCL PARAM3 FIPS

RTX 4060 Laptop 在 B1=2000、4096 条曲线下，192、256 位容器同时换成 PTX FIPS 乘法和对称平方后，主循环耗时降低 13.75% 和 18.02%。384、512 位全换反而慢 5.07% 和 37.89%。这两档保留 CIOS 乘法、只换 PTX 平方能缩短主循环，但独立进程加载和编译开销仍高于默认方案。需要频繁重启进程时应把这项成本计入选型。

[论文图 1](../paper/Revisiting%20ECM%20on%20GPUs_2020-1265.pdf)比较不同架构上的模乘依赖链。下表使用生产 PARAM3 阶梯，包含四次模乘、四次平方、短乘和加减等操作。计时口径沿用[低位宽对照](#opencl-param3-低位宽性能)，单位为 ms，负降幅表示耗时增加。每行每侧各一次空应用缓存启动，再交替三对热缓存进程取中位数，热运行均命中两份程序缓存。未清理驱动缓存。

| 候选 | 模数 / 容器位数 | 热循环 | 循环降幅 | 设备执行 | 热缓存进程 | 首次阶梯编译 |
|---|---:|---:|---:|---:|---:|---:|
| PTX | 127 / 192 | 34.127 → 29.433 | 13.75% | 31.405 → 27.230 | 2349 → 2227 | 1094 → 1688 |
| PTX | 224 / 256 | 49.661 → 40.710 | 18.02% | 47.219 → 38.145 | 2636 → 2448 | 1533 → 2080 |
| PTX | 378 / 384 | 112.548 → 118.249 | -5.07% | 109.409 → 115.102 | 2468 → 4149 | 1015 → 12790 |
| PTX | 506 / 512 | 187.419 → 258.423 | -37.89% | 183.653 → 252.196 | 2599 → 7417 | 1241 → 23588 |
| 便携 | 127 / 192 | 34.088 → 31.332 | 8.08% | 31.654 → 29.105 | 2289 → 2311 | 1139 → 1634 |
| 便携 | 224 / 256 | 50.058 → 44.355 | 11.39% | 47.230 → 41.635 | 2603 → 2545 | 1267 → 4047 |
| 便携 | 378 / 384 | 112.369 → 130.753 | -16.36% | 109.307 → 127.827 | 2399 → 3543 | 806 → 10784 |
| 便携 | 506 / 512 | 187.838 → 279.062 | -48.57% | 183.719 → 270.722 | 2688 → 5459 | 1228 → 21109 |
| 只换平方 | 378 / 384 | 112.686 → 101.665 | 9.78% | 109.457 → 98.604 | 2445 → 2740 | 850 → 3958 |
| 只换平方 | 506 / 512 | 187.409 → 180.977 | 3.43% | 183.646 → 176.658 | 2558 → 3111 | 1415 → 8578 |
| PTX 大批量 | 224 / 256 | 228.429 → 200.881 | 12.06% | 223.444 → 195.500 | 12552 → 12438 | 1456 → 4599 |
| PTX 大批量 | 378 / 384 | 539.648 → 564.732 | -4.65% | 531.013 → 553.655 | 13075 → 15278 | 908 → 12317 |
| 关闭附加归一化 | 224 / 256 | 40.788 → 36.367 | 10.84% | 38.151 → 33.543 | 2704 → 2516 | 5184 → 3012 |

- PTX、便携、只换平方三组均为 4096 条，分别独立对照同一程序的默认 CIOS。PTX 大批量为 32768 条，256 位仍有收益，384 位仍有退化。512 位 PTX 全换时，热缓存阶梯加载加构建中位数为 3761 ms，默认值为 320 ms。仅换平方后这组配对的加载加构建为 873 ms 和 352 ms。
- 最后一行两侧均为 4096 条、PTX FIPS 乘法与平方，只比较 `--force-normalize 1` 和 `0`。FIPS 内部已做条件减法，关闭的是阶梯额外检查。该结果仅覆盖这里的算子组合。当前自动策略及跨位宽对照见[长标量主循环](#opencl-param3-长标量主循环)。[选择入口](../usage/STAGE1.md#opencl-param3-低位宽乘法)
- 2026-12-14，Windows MSVC 14.51 Release，关闭 CUDA，驱动 610.88。前三组独立程序 SHA-256 前缀为 `c6b8395dbb30`，大批量和归一化组为修正操作计数后的 `6bd4e3c4c604`。每对均使用相同二进制和资源。B2=0，LCM 倍数 1，标量 2878 位，sigma 从 20261203 连续递增。按模数位数 b 从小到大取 N=2ᵇ−δ，δ 分别为 1、63、417、45。每组检查实际算子 ID 和所有输出点。
- 默认功耗和频率管理。按表中组别顺序，200 ms 遥测中 GPU 利用率至少 20% 的样本分别为 31、29、15、42、6 个，功耗中位数分别为 11.62、11.53、12.55、13.94、11.01 W。短内核遥测稀疏，不据此推断能效。后两组期间另有 CPU 端测试编译，进程时间只作参考。未测其他设备、长期热稳态及自动 tune 阈值。

[复现命令](../../tools/build/README.md#opencl-param3-验证) · [PTX](../../data/experiments/param3_fips_af28e6e1/ptx/) · [便携](../../data/experiments/param3_fips_af28e6e1/portable/) · [只换平方](../../data/experiments/param3_fips_af28e6e1/square/) · [大批量](../../data/experiments/param3_fips_af28e6e1/batch/) · [归一化](../../data/experiments/param3_fips_af28e6e1/norm/)。各目录含 `runs.jsonl`、`summary.json`、`builds.json` 和 `gpu.csv`。

### Stage1 大批量结果写出

在 4060 Laptop 上用 PARAM3、224 位模数、256 位容器和 32768 条曲线测得，优化 JSON 序列化后，热缓存完整进程中位数从 12799 ms 降到 4319 ms，下降 **66.26%**。设备内核时间从 195.48 ms 变为 195.34 ms，主循环从 200.31 ms 变为 201.18 ms。这一收益来自主机端，不能计入 FIPS 的算术加速。

[JSON 写出](../../src/io/json.h)直接向同一缓冲区追加嵌套对象、数组和字符串，连续无转义字节成段复制。[批次发布](../../src/io/results.cpp)复用已解析和校验的记录重新计算校验和，省去一次序列化再解析。前者适用于共享 JSON 写出，后者限于 Stage1 批次。未改变原子替换、发布游标和失败恢复规则。未测其他后端、带因子的大批次或长期追加大型结果文件。

两侧使用上节同款设备、驱动、日期、构建模式和 B1，N=2²²⁴−63，sigma 从 20261203 连续递增，均用 PTX FIPS 乘法和平方，保留附加归一化。0.93.6 两次构建 SHA-256 前缀为 `6bd4e3c4c604` 和 `9a56c0fcc31c`。每侧先独立冷启动一次，随后三对交替热运行取中位数，均命中两份二进制。计时含启动、计算、保存与完整结果发布。设备默认功耗管理，399 个遥测样本中利用率至少 20% 的 12 个样本功耗中位数 13.05 W。8 次运行的端点一致，262144 条内部记录和 8 条汇总记录 CRC 全部匹配。除时间、构建标识及相关校验和外，输出字段逐项一致。[逐次测量](../../data/experiments/param3_fips_af28e6e1/publish/runs.jsonl) · [身份](../../data/experiments/param3_fips_af28e6e1/publish/builds.json) · [遥测](../../data/experiments/param3_fips_af28e6e1/publish/gpu.csv) · [输出校验](../../data/experiments/param3_fips_af28e6e1/publish/checked-output.json)

### OpenCL PARAM3 长标量主循环

RTX 4060 Laptop 上，1024 条曲线、B1=20000 时，192、256 位容器适合同时使用 PTX FIPS 模乘和平方，384、512 位适合 FIOS 模乘配 PTX FIPS 平方。四档最短循环耗时比保留全部检查的 CIOS 基线缩短 21.2% 至 35.5%。512 位全 PTX 比基线慢 7.1%。[使用方法](../usage/STAGE1.md#opencl-param3-低位宽乘法) · [算子范围](../architecture/OPENCL.md#montgomery-param3)

**主循环中位数，单位 ms**。基线和「去检查」均为固定 CIOS，分别指定 `--force-normalize 1` 和 `0`，两者都使用逐次模加减。其余四列使用自动范围策略。CIOS、FIOS、PTX 分别表示两项均用同一实现，混合表示 `--mul fios --sqr fips_ptx`。降幅相对同一行基线计算。最后两档 B1=5000，超出低位宽 FIPS 范围。

| 模数 / 容器位数 | 基线 | 去检查 | CIOS | FIOS | 混合 | PTX | CIOS 降幅 | 最快降幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 127 / 192 | 319.3 | 258.6 | 240.5 | 293.8 | 244.2 | **206.1** | 24.7% | 35.5% |
| 224 / 256 | 480.6 | 412.8 | 387.6 | 448.4 | 362.8 | **317.8** | 19.4% | 33.9% |
| 378 / 384 | 1097.3 | 1041.3 | 1010.1 | 910.0 | **804.8** | 894.9 | 7.9% | 26.7% |
| 506 / 512 | 1852.3 | 1777.6 | 1730.2 | 1580.4 | **1460.2** | 1983.4 | 6.6% | 21.2% |
| 521 / 768 | 1020.8 | 944.7 | 953.6 | **879.2** | — | — | 6.6% | 13.9% |
| 1018 / 1024 | 1655.3 | 1656.7 | 1658.7 | **1527.2** | — | — | −0.2% | 7.7% |

192 至 512 位，单独去除重复检查节省 4.0% 至 19.0%。在此基础上，延迟加减约减使 CIOS 再缩短 2.7% 至 7.0%。前四档最快组合的设备事件中位数分别为 202.08、312.98、796.41、1445.36 ms，排序与主循环一致。768 位的 CIOS 使用延迟约减比只去检查慢约 0.9%。1024 位的 CIOS 三种策略相差约 0.2%，未见稳定收益。

**4096 条曲线复核，单位 ms**。只测表中列出的组合。各行最快组合与 1024 条曲线的结果一致。两组的 B1 不同，不能直接用两表耗时计算批量扩展比例。

| 模数 / 容器位数 | B1 | 基线 | 去检查 | CIOS | FIOS | 混合 | PTX | 最快降幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 224 / 256 | 10000 | 241.5 | — | 196.2 | — | 185.5 | **161.6** | 33.1% |
| 506 / 512 | 10000 | 932.3 | — | 870.3 | — | **739.6** | 1103.6 | 20.7% |
| 521 / 768 | 2000 | 412.9 | 379.7 | 383.4 | **353.8** | — | — | 14.3% |
| 1018 / 1024 | 2000 | 665.4 | 668.2 | 667.4 | **614.3** | — | — | 7.7% |

512 位全 PTX 比基线慢 18.4%。768 位固定 CIOS 仅去检查仍比延迟约减快约 1%，1024 位自动 CIOS 比基线慢 0.3%。两档优先对照 `--mul fios --sqr fios`。上面是固定分组策略下的对照。生产有匹配记录时按[算子调优矩阵](#opencl-param3-算子调优)选择，否则沿用注册表优先级。

**复现条件**　2026-12-14，Windows，MSVC 14.51 Release，CUDA 关闭，ECM-ELF 0.93.7 独立程序 SHA-256 前缀 `9ca4b936bccf`。NVIDIA GeForce RTX 4060 Laptop GPU，OpenCL 和遥测编号均为 1，驱动 610.88，默认频率和功耗管理，功耗上限未报告。N=2ᵇ−δ，按表中模数位数 b 依次用 δ=1、63、417、45、1、57。Montgomery PARAM3，B2=0，LCM 倍数 1，连续 sigma 从 20261203 开始。B1 为 20000、10000、5000、2000 时标量分别为 28821、14447、7211、2878 位。

每档每个候选先用独立空应用缓存预热一次，未清驱动缓存。随后轮换启动顺序，每组取三次热缓存运行的中位数。每次热运行命中两份缓存。按 `gputime_ms` 排序，含缓冲区就绪后的提交、等待、进度和最终读回。设备事件已含在其中。首次编译、加载、设备自检、仿射恢复、GCD、保存和发布均不在此区间。基线在同一程序内复现逐次约减与额外检查，数据仅适用于实测组合，不用于推断整进程耗时、跨设备阈值或常驻队列吞吐。

每 200 ms 用 `nvidia-smi` 采样。表中给出利用率至少 20% 的样本数、全部采样数及活跃样本功耗中位数，四组活跃样本 SM 频率中位数均为 1500 MHz。每组目录包含 `builds.json`、`runs.jsonl`、`summary.json` 和 `gpu.csv`。每个工作量都逐 sigma 比对末点，另用独立整数阶梯复核首、中、末三条。[复现方法](../../tools/build/README.md#opencl-param3-验证)

| 曲线数 | B1 | 活跃 / 全部 | 功耗 | 数据 |
|---:|---:|---:|---:|---|
| 1024 | 20000 | 413 / 1468 | 11.89 W | [四档六组](../../data/experiments/param3_loop_b93c89ef/long/summary.json) |
| 1024 | 5000 | 211 / 571 | 12.25 W | [两档四组](../../data/experiments/param3_loop_b93c89ef/wide/summary.json) |
| 4096 | 10000 | 104 / 590 | 13.36 W | [低位宽](../../data/experiments/param3_loop_b93c89ef/batch/summary.json) |
| 4096 | 2000 | 91 / 495 | 13.61 W | [宽容器](../../data/experiments/param3_loop_b93c89ef/batchwide/summary.json) |

### OpenCL PARAM3 批量与常驻队列

在这台 RTX 4060 Laptop 上，联合评分选出的批量是 6144 至 24576 条，达到各自实测峰值的 91.94% 至 100%。低位宽的最高吞吐通常需要更大批量。下表按全部 18 档比较，生产只从放得下的实测档中选主批，更大档位可用于估计尾批合并成本。[设置方式与选择规则](../usage/TUNE.md#param3-私有阶梯)

| 模数位数 | 峰值批量 | 峰值百万 IPS | 联合批量 | 联合百万 IPS | 峰值占比 | 相对单曲线的每步耗时 | 再限 1.5 倍的批量 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 127 | 49152 | 1109.70 | 12288 | 1020.31 | 91.94% | 2.07 | 6144 |
| 224 | 49152 | 676.53 | 12288 | 627.07 | 92.69% | 2.34 | 6144 |
| 378 | 49152 | 262.56 | 12288 | 250.94 | 95.57% | 2.54 | 6144 |
| 506 | 49152 | 140.70 | 24576 | 140.14 | 99.60% | 4.38 | 6144 |
| 521 | 6144 | 54.31 | 6144 | 54.31 | 100.00% | 1.21 | 6144 |
| 1018 | 12288 | 28.83 | 6144 | 28.76 | 99.76% | 1.46 | 6144 |

联合评分指数 β=0.1。末列在同一组计时上增加上限后重算。模数为 2ᵇ−159，起始 sigma 20261203，B1=2000，LCM 倍数 1，每条 2877 步。每组先预热一次，再取三次提交至完成的累计时间中位数，不含读回、GCD 和发布。4096 条上比较工作组 0 和 64 以及适用算子，其他档固定该档最快组合。127、224 位选全 PTX FIPS，378、506、521 位选 FIOS 与对称平方，1018 位选 FIOS。仅 127 位用驱动工作组，其余为 64。未穷举各档的算子最优解。

实测环境为 Windows、设备 1、驱动 610.88、ECM-ELF 0.97.0 开发构建。首轮独立程序 SHA-256 前缀 `4e3e0d243fa3`，后用宿主 `7d861260d898` 和模块 `618e51df6eda` 保留 4096 档，重测前四种位宽的全部其他档位。后一轮复用同一参考结果的前缀，连续运行同一内核。两轮完整矩阵中，极差超过中位数 10% 的记录分别有 26/180 和 5/180。约 200 ms 采样且包含空闲期，首轮 3932 点 2.54–36.16 W，复测 294 点 2.65–36.05 W。未锁频。数据见 [首轮](../../data/experiments/param3_batch_3e66af86/matrix/)、[复测](../../data/experiments/param3_batch_3e66af86/stable/)、[核算](../../data/experiments/param3_batch_3e66af86/audit.log) 与[实测构建使用的调优表](../../data/benchmarks/tune-param3-4060lp-0.97.0.toml)。该表绑定测量时的版本，其他版本需重新调优。

#### 长标量生产对照

在 127 位样本中，联合评分将首批主循环时间缩短 44.4%，队列吞吐下降 0.2%。224 位再加 1.5 倍延迟上限，首批缩短 41.0%，队列吞吐下降 8.8%。如果只关心全部曲线何时写出，建议先试 `throughput` 或默认 `target`。拆批时仍在整个任务结束后统一发布。

| 模数和 B1 | 批量方案 | 主循环百万 IPS | 首批主循环秒 | 队列百万 IPS | 每任务秒 |
|---|---|---:|---:|---:|---:|
| 2¹²⁷−1，50000 | 24576 整批 | 957.15 | 1.852 | 387.40 | 4.575 |
| 同上 | 12288 × 2，balanced | 947.46 | 1.030 | 386.72 | 4.583 |
| 2²²⁴−63，100000 | 12288 整批 | 649.44 | 2.731 | 401.17 | 4.421 |
| 同上 | 6144 × 2，balanced，延迟上限 1.5 | 550.41 | 1.611 | 366.05 | 4.846 |

[队列脚本](../../tools/bench/bench_opencl_param3_worker.py)为每种策略各启动一次常驻进程，首项预热，后三项取中位数。两侧均使用上述矩阵、同一位宽的相同算子与工作组，对照仅保留整批档。起始 sigma 20261203，LCM 倍数 1。127 位每条推进 72114 步，先整批后拆批。224 位每条推进 144343 步，先拆批后整批。主循环 IPS 分别下降 1.0% 和 15.2%。队列 IPS 按相邻 `stage1_task_done` 的接收间隔计算，含初始化、读回、GCD、保存和队列更新。首批时间仅计该批主循环。所有正式任务均未重新构建内核。每组仅三个热样本，127 位组间差距小于组内波动，未确认稳定的吞吐差异。

设备和驱动同上，宿主 `7d861260d898`。127 位使用模块 `618e51df6eda`，224 位使用修正尾批进度显示的 `8be6bf0f9a15`。约 200 ms 采样且包含空闲期，分别为 198 点 2.62–35.30 W 和 216 点 2.63–36.76 W。共 16 个任务、294912 个保存点。每个位宽逐项核对全部 sigma 与 X 的摘要，再用独立阶梯核对首尾和分批边界两侧各四点。[127 位原始输出](../../data/experiments/param3_batch_3e66af86/worker127/) · [224 位原始输出](../../data/experiments/param3_batch_3e66af86/worker224/) · [汇总](../../data/experiments/param3_batch_3e66af86/workers.log)

#### 不规则尾批的生产对照

在 RTX 4060 Laptop 的四组长标量任务上，[合并尾批](../architecture/OPENCL.md#不规则尾批)提高了全部曲线的完成速度。收益最大的是 M127 的 10000 条任务，五次完整标量计算合为一次。代价是首批主循环延长 26.3%～68.2%。需要限制首批等待时，保留延迟上限或选 `latency`。

| 模数、曲线数 | 对照拆法 | 主循环 ms，拆分 → 合并 | 主循环 IPS 增幅 | 每任务秒，拆分 → 合并 | 队列 IPS 增幅 | 首批 ms，拆分 → 合并 |
|---|---|---:|---:|---:|---:|---:|
| 2¹²⁷−1，6145 | 6144+1 | 910.6 → 825.6 | 10.31% | 1.708 → 1.569 | 8.85% | 512 → 826 |
| 2¹²⁷−1，10000 | 6144+3072+512+256+16 | 2441.8 → 861.7 | 183.39% | 3.611 → 1.933 | 86.78% | 512 → 862 |
| 2¹²⁷−1，12289 | 12288+1 | 1239.5 → 1202.7 | 3.06% | 2.579 → 2.484 | 3.84% | 841 → 1203 |
| 2²²⁴−63，6145 | 6144+1 | 1387.6 → 1018.1 | 36.29% | 2.280 → 1.881 | 21.23% | 806 → 1018 |

Windows，设备 1，驱动 610.88。两侧是版本标识均为 0.96.2 的独立开发构建，对照 `ae2297ddbae0` 使用 0.96.1 的选批和启动逻辑，实验构建 `0eb4c2aa2d95` 增加合并和自动工作组对齐。两项改动一起比较。生产使用 B1=50000、LCM 倍数 1、72114 步、起始 sigma 20261203，策略为 `balanced`、β=0.1、无上限。共用 [B1=2000 实测矩阵](../../data/experiments/param3_tail_0961/production/)，乘法和平方均为 PTX FIPS。127 位工作组自动，224 位为 64。调优按上文方法预热一次、热测三次，36 个批量点，66 行中 4 行极差超过 10%。两侧各启动一个[常驻进程](../../tools/bench/bench_opencl_param3_worker.py)，第一项预热，随后三项分别取中位数。10000 和 12289 先跑合并，另两组先跑拆分。主循环只计提交至完成的累计时间。任务间隔按相邻 `stage1_task_done` 输出计算，包含保存、结果和队列更新，关闭接力。

每组逐项比较全部 sigma 与 X 的摘要，独立复核 19 个首尾及分界点。约 200 ms 采样含空闲期，调优 216 点、2.73～35.62 W，生产 438 点、2.63～27.60 W，未锁频。不能据此推断其他 GPU、其他位宽或所有余数都能获益。合并估时要求同一主批和上邻内核，未给切换成本定价。[核算](../../data/experiments/param3_tail_0961/audit.log) · [6145](../../data/experiments/param3_tail_0961/w6145/) · [10000](../../data/experiments/param3_tail_0961/w10000/) · [12289](../../data/experiments/param3_tail_0961/w12289/) · [224 位](../../data/experiments/param3_tail_0961/w224/)

最终独立程序 `6c3ee6bc78e9` 增加了余数计时波动检查。用同一矩阵和对照程序反向复跑 M127 的 6145 条任务，先合并再拆分，其余条件相同。主循环 909.5 → 824.8 ms，吞吐提高 10.27%，队列吞吐提高 6.91%。83 点，2.68～20.64 W。[复跑](../../data/experiments/param3_tail_0961/confirm/) · [核算](../../data/experiments/param3_tail_0961/confirm-audit.log)

#### 高分档的工作组复测

在同一台 4060 Laptop 上，127 位与 224 位的 12288、24576 两档均由 PTX FIPS 乘法和平方取得最高的三次热测中位吞吐。224 位的工作组选择随批量变化。下表比较同一轮的两种工作组，其他算子也参加了调优。

| 模数位数 | 曲线数 | 驱动自动，百万 IPS | 工作组 64，百万 IPS |
|---:|---:|---:|---:|
| 127 | 12288 | 984.28 | 981.60 |
| 127 | 24576 | 1056.80 | 1045.35 |
| 224 | 12288 | 651.76 | 628.82 |
| 224 | 24576 | 656.28 | 653.67 |

[显式矩阵](../../data/experiments/param3_tail_0961/race/)使用 0.96.2 独立程序 `6c3ee6bc78e9`，B1=2000，模数、sigma、标量及计时方式同自动扫描。每档比较 16 种组合，64 行中有 10 行极差超过 10%。特别是 127 位的 12288 档，两种工作组的极差都超过 25%，不能据此判断胜负。约 200 ms 采样含空闲期，377 点、2.97～27.22 W。[核算](../../data/experiments/param3_tail_0961/race_check.log)

[长标量复核](../../data/experiments/param3_tail_0961/workgroup/)使用同一程序和 2²²⁴−63、12288 条、B1=50000，队列设置及计时方法同上。先采用自动扫描的工作组 64，再用显式矩阵选出的自动工作组。两侧各一项预热、三项测量，核对全部端点。主循环中位吞吐从 649.32 增至 671.56 百万 IPS（+3.42%），队列从 306.85 降至 301.82 百万 IPS（−1.64%）。154 点、2.66～36.45 W。完整队列包含文件发布等耗时，这一轮无法区分各环节对差值的贡献。只针对主循环选型时，可在常用批量上追加显式网格测量。尚未验证更大容器。

### OpenCL PARAM3 生产 IPS

在 4060 Laptop 的 12 组短任务上，使用实测矩阵选择算子和工作组，1024 条曲线的主循环 IPS 比同程序默认 CIOS 提高 44.2%～81.8%，4096 条提高 11.2%～34.0%。主循环时间分别缩短 30.7%～45.0% 和 10.1%～25.3%。6 组完整进程耗时增加。长时间运行优先看主循环，频繁启动的短任务还需考虑进程与内核加载开销。

表中位宽为实际模数位数。IPS 以百万次曲线阶梯位每秒计。每条曲线执行 2877 步。主循环计时累加提交到等待完成的区间，排除读回和保存。进程时间包含启动、加载、计算、读回、GCD 和写出。两种时间重叠。各列取预热后 3 次生产的中位数，百分比按未舍入的 IPS 计算。每组交替运行，两侧均启用 OpenCL 事件计时。

| 模数位数 | 曲线数 | 调优选中的模乘 / 平方 | CIOS 百万 IPS | 调优后百万 IPS | IPS 增幅 | 主循环 ms，默认 → 调优 | 进程 s，默认 → 调优 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 127 | 1024 | fips_ptx / fips_ptx | 120.66 | 174.56 | 44.7% | 24.42 → 16.88 | 1.563 → 1.490 |
| 127 | 4096 | fips_ptx / fips_ptx | 480.83 | 558.14 | 16.1% | 24.51 → 21.11 | 1.808 → 1.642 |
| 224 | 1024 | unroll_256b / unroll_256b | 75.86 | 109.41 | 44.2% | 38.84 → 26.93 | 1.593 → 1.814 |
| 224 | 4096 | fips_ptx / fips_ptx | 301.73 | 372.25 | 23.4% | 39.05 → 31.66 | 1.886 → 1.812 |
| 378 | 1024 | fios / fios_sym | 29.26 | 53.18 | 81.8% | 100.69 → 55.40 | 1.540 → 1.853 |
| 378 | 4096 | fios / fios_sym | 115.27 | 154.41 | 34.0% | 102.23 → 76.32 | 1.701 → 2.099 |
| 506 | 1024 | fios / fips_ptx | 17.09 | 27.18 | 59.0% | 172.34 → 108.40 | 1.684 → 2.300 |
| 506 | 4096 | fios / fios_sym | 68.26 | 88.94 | 30.3% | 172.64 → 132.50 | 1.819 → 2.478 |
| 521 | 1024 | fios / fios | 7.78 | 11.97 | 53.8% | 378.50 → 246.09 | 1.945 → 1.900 |
| 521 | 4096 | fios / fios_sym | 31.02 | 39.91 | 28.7% | 379.84 → 295.25 | 2.070 → 4.292 |
| 1018 | 1024 | fios / fios | 4.47 | 6.89 | 54.0% | 658.55 → 427.52 | 2.446 → 2.243 |
| 1018 | 4096 | fios / fios | 17.85 | 19.85 | 11.2% | 660.26 → 593.73 | 2.787 → 2.681 |

12 组均选 64 线程工作组，基线工作组由驱动选择。调优前后使用相同的延迟约减规则。不同批量的最优组合会改变，表内优选仅适用于本次候选、设备和采样条件。506 位 1024 路调优侧首次执行主循环耗时 243.84 ms，热测中位数 108.40 ms。521 位 4096 路调优侧第三次热测的两次缓存加载与构建分别占 2394.5 ms 和 94.0 ms。跨进程反复加载的代价不能直接外推给常驻 worker。

**单独核对首段步数。** 在 127 位、1024 路上，两侧都用 `fips_ptx` 乘法和平方、64 线程组及相同内核缓存编码 `97fabf2151344c7c`。手动指定侧从 10 位起步，另一侧使用 B1=2000 的稳定记录估算首段。B1=128 时提交次数从 3 降至 1，主循环中位数从 1.8287 降至 1.6380 ms，IPS 提高 11.6%。B1=2000 时从 5 次降至 2 次，16.9911 降至 16.8416 ms，IPS 提高 0.9%。长标量的这点差距可能受波动影响。两组各 1 次预热和 3 次交替热测，功率分别为 69 点 3.55～10.32 W 和 71 点 5.43～11.11 W。

**复现条件。** Windows、MSVC Release、0.96.0 开发版独立程序 SHA-256 前缀 `c1a3e5c819f3`，RTX 4060 Laptop 设备 1，驱动 610.88，4070 Ti 有独立负载。测量完成后统一了保存点校验和函数。模数为 2ᵇ−δ，按表中位宽顺序 δ 为 1、63、417、45、1、57。起始 sigma 20261203，Montgomery m3，B1=2000、B2=0、LCM 倍数 1。每 200 ms 采整卡功率，含空闲。调优 1349 点 2.76～21.58 W，生产 1183 点 2.62～17.25 W，功率上限未报告。调优矩阵使用 2ᵇ−159，工作组 0 和 64，每行 1 次预热和 3 次热测。

[实验目录](../../data/experiments/param3_stage1_cc805dce/)中的 `matrix/` 保存 156 行调优和复用记录，`paired/` 保存 96 次生产的命令、算子、进程与事件计时、功率及 245760 条保存记录。`audit.py` 按组核对全部端点签名，并抽取每组首、中、末三条曲线用独立整数阶梯复算。`slice128/` 和 `slice2000/` 为同内核对照。[生产对照脚本](../../tools/bench/bench_opencl_param3.py)使用 `--after-tune` 指定调优表，匹配失败或生产改写调优文件时中止。另见[调优说明](../usage/TUNE.md#param3-私有阶梯)。

### OpenCL PARAM3 算子调优

RTX 4060 Laptop 上，按容器、实际批量和工作组选型会改变最快组合。B1=5000 时，六档 1024 条曲线的实测最短时间比默认 CIOS 低 30.1%～45.1%，4096 条曲线低 9.8%～25.1%。生产只读匹配的矩阵，手动算子优先。未调优时仍按注册表运行。[使用命令](../usage/TUNE.md#param3-私有阶梯) · [矩阵列及命中条件](../architecture/OPENCL.md#param3-调优矩阵)

表中单位均为 ms。CIOS 是无对应调优记录时的默认路径，使用驱动自动分组和延迟约减。「自动组最短」只比较工作组 0。最后两列分别对照默认 CIOS 和同轮可选的原有算子中最快的自动分组组合，后一基线排除新平方 `fios_sym`。工作组 0 交给驱动。

| 容器位数 | 曲线数 | CIOS | 自动组最短 | 模乘 | 模平方 | 工作组 | 最短主循环 | 较 CIOS 降幅 | 较原组合降幅 |
|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| 192 | 1024 | 60.6 | 52.1 | fips_ptx | fips_ptx | 64 | 42.4 | 30.1% | 18.7% |
| 192 | 4096 | 61.0 | 53.0 | fips_ptx | fips_ptx | 64 | 52.4 | 14.1% | 1.2% |
| 256 | 1024 | 97.3 | 80.0 | fips_ptx | fips_ptx | 128 | 61.0 | 37.3% | 23.8% |
| 256 | 4096 | 97.1 | 80.9 | fips_ptx | fips_ptx | 64 | 78.8 | 18.9% | 2.6% |
| 384 | 1024 | 252.4 | 193.3 | fios | fios_sym | 64 | 138.5 | 45.1% | 31.2% |
| 384 | 4096 | 256.1 | 196.6 | fios | fios_sym | 64 | 191.8 | 25.1% | 6.7% |
| 512 | 1024 | 432.3 | 362.9 | fios | fips_ptx | 64 | 272.1 | 37.0% | 25.1% |
| 512 | 4096 | 432.5 | 352.6 | fios | fios_sym | 64 | 331.7 | 23.3% | 9.9% |
| 768 | 1024 | 948.6 | 787.1 | fios | fios | 64 | 617.0 | 35.0% | 29.5% |
| 768 | 4096 | 951.0 | 783.1 | fios | fios_sym | 64 | 742.2 | 22.0% | 15.5% |
| 1024 | 1024 | 1638.3 | 1509.9 | fios | fios | 64 | 1064.8 | 35.0% | 29.5% |
| 1024 | 4096 | 1652.5 | 1521.9 | fios | fios | 64 | 1491.1 | 9.8% | 2.0% |

**平方和工作组的影响**

- 固定 FIOS 乘法和自动工作组，只把普通平方换成 `fios_sym`，192、256、384、512、768 位两种批量分别缩短 14.8%～15.2%、14.7%～15.2%、14.7%～15.2%、8.0%～10.7%、10.1%～10.9%。这一收益不能与换工作组的收益相加。1024 位未开放专用平方。
- 256 位、1024 条曲线，全 PTX FIPS 用 64 或 128 线程时分别为 61.03 和 60.99 ms，差异小于 0.1%。矩阵记录更短者，现有样本不足以证明两个工作组有稳定差距。
- 512 位、1024 条曲线，64 线程组的 FIOS 乘法配 PTX 平方用时 272.1 ms，配 `fios_sym` 用时 286.3 ms。4096 条曲线的最短组合改为 FIOS 配 `fios_sym`。全 PTX 和便携 FIPS 在此档均有慢于默认 CIOS 的样本。

**测量条件**　2026-12-14，Windows，MSVC 14.51 Release，关闭 CUDA，NVIDIA GeForce RTX 4060 Laptop GPU，驱动 610.88，设备 1，默认频率和功耗管理，驱动未报告功耗上限。ECM-ELF 0.94.0，Montgomery PARAM3，N=2ᵇ−159，按容器递增取 b=127、224、378、506、521、1018。起始 sigma 20261203，B1=5000，1 倍 LCM，标量 7211 位，无 Stage2。各候选顺序执行，每个候选一次完整预热，三次热循环取中位数。初始缓冲区就绪后开始，含参数绑定、分批提交、等待及最终回读。内核构建和加载、预热、状态校验、GCD、断点和发布均不计入。校验覆盖每条曲线的五个槽位。期间有主机构建工作，未锁频，不将微小差异外推至其他设备或完整任务。

三次命令向[同一份矩阵](../../data/experiments/param3_tune_be7161f2/matrix/tune.toml)合并。记录的程序身份为 SHA-256 前缀。功耗按 200 ms 采样，给出利用率至少 20% 的样本数、全部样本数和活跃功耗中位数。每组同名 JSON、日志及 CSV 分别保留程序身份和命令、逐候选结果与遥测。

| 范围 | 工作组 | 新增行 | 程序 | 活跃 / 全部 | 功耗 | 证据 |
|---|---|---:|---|---:|---:|---|
| 全六档 | 自动 | 78 | `4cd6e5362765` | 694 / 2183 | 13.87 W | [main](../../data/experiments/param3_tune_be7161f2/matrix/main.log) |
| 256、512 位 | 64、128 | 64 | `4cd6e5362765` | 351 / 1531 | 11.82 W | [groups](../../data/experiments/param3_tune_be7161f2/matrix/groups.log) |
| 其余四档 | 64 | 46 | `3a5399716441` | 426 / 1091 | 14.57 W | [extend](../../data/experiments/param3_tune_be7161f2/matrix/extend.log) |

### 并行批量与吞吐平台

2026-11-16 至 17 日对照桌面 OpenCL 0.63.26 开发构建和 CUDA CGBN 0.63.25 本地构建。两卡驱动为 NVIDIA 610.88。RTX 4070 Ti 有 60 个 SM，运行频率为 2610 MHz。RTX 4060 Laptop 有 24 个 SM，运行频率为 1500 MHz。每卡同一时刻执行一个样本，两卡采集时段有重叠。Edwards 两端均用 2XY NAF w6。PARAM3 两端均用 ladder，OpenCL 固定每曲线一个工作项。

主矩阵固定实际奇数模数位宽 127、241、319、421、511、1021。同一位宽使用同一个接近 $2^p$、通过 12 个底数 Miller–Rabin 检验的奇数。每个条件从 sigma 20260922 连续展开，按各候选批量取同一序列前缀。127、241 bit 用 B1=5,000，其余用 B1=1,000。每后端先跑一批预热，再在七个批量上各测两次，取曲线数／耗时的中位数。批量从 768 倍增到 49,152。OpenCL 由驱动选工作组，CUDA 使用 TPB128 和原有 TPI 分派。

Edwards 的内部口径在两端均用设备 event 累计主循环，排除初始化、奇数倍点字典、末点回读与发布。旧 PARAM3 的 OpenCL 循环口径还包含主机提交、等待和末点回读，CUDA 使用设备时间。按各自峰值归一化时，该口径可用于观察单个后端的批量变化。跨后端的 PARAM3 结论取统一的整批墙钟，即进程启动至存档和结果发布后退出。

![两卡 OpenCL 和 CUDA CGBN 的批量吞吐扩展](attachments/stage1-opencl-batch-scaling.png)

| 模数位宽 | 4070 Ti Edwards | 4060 Laptop Edwards | 4070 Ti PARAM3 | 4060 Laptop PARAM3 |
|---:|---:|---:|---:|---:|
| 127 | 24,576／12,288 | 12,288／3,072 | 24,576／24,576 | 24,576／6,144 |
| 241 | 12,288／24,576 | 6,144／6,144 | 24,576／24,576 | 24,576／6,144 |
| 319 | 49,152／24,576 | 6,144／24,576 | 24,576／49,152 | 24,576／12,288 |
| 421 | 24,576／49,152 | 6,144／12,288 | 49,152／49,152 | 12,288／12,288 |
| 511 | 12,288／49,152 | 6,144／12,288 | 24,576／49,152 | 6,144／24,576 |
| 1021 | 12,288／24,576 | 6,144／6,144 | 12,288／24,576 | 6,144／12,288 |

表中为循环口径达到各自实测峰值 95% 的最小已测批量，数字按 **OpenCL／CUDA CGBN** 排列。768 条只提供 24 个有效 OpenCL warp，平均每 SM 为 0.4 个和 1 个。TPI=4 的 CGBN 同批有 96 个有效 warp。实际驻留还受工作组划分和寄存器资源限制。扫描中 768 条只达到 OpenCL 峰值的约 6%–14%。4070 Ti 在多档仍需要扩到扫描上限，例如 CUDA Edwards 的 421、511 bit 从 24,576 到 49,152 条仍各提升约 11%。这些结果以 49,152 条内的实测峰值为基准。

旧 [OpenCL 吞吐工作簿](../paper/OpenCL吞吐量.xlsx) 的 `ecm` 页以曲线数乘标量列数，再除以实测毫秒数。4060 Laptop 的旧 PARAM3 在 M241、M421 最快的记录都使用 12,288 条，M1009 使用 6,144 条。早期对照采用原版 GMP-ECM。本节使用 ECM-ELF 当前 CUDA CGBN 和统一输入重新测量。


### 入选方案与交叉点复测

在 Edwards 的 383／384／385 bit 边界补测 6,144–49,152 条四档批量。在 241 和 421 bit 另用 6,144、12,288 条检查 OpenCL 工作组 32、64、128。每个补测候选测一次。长任务对每个后端复测实测峰值和达到峰值 95% 的最小批量，手动组胜出时保留自动组对照。B1 按短测标定，使两端峰值候选中较短的循环约为一秒，同设备、曲线族和位宽两端共用 B1。每个入选方案交错测三次，取中位数。作图分别取设备时间或整批墙钟的最佳实测候选。

![两卡 OpenCL 对 CGBN 的吞吐比与 384-bit 容器交叉点](attachments/stage1-opencl-crossover.png)

表中均为 OpenCL 吞吐除以 CUDA CGBN 吞吐，大于 1 表示 OpenCL 较快。Edwards 每格按主循环／整批墙钟排列，PARAM3 仅列整批墙钟。

| 模数位宽 | 4070 Ti Edwards | 4060 Laptop Edwards | 4070 Ti PARAM3 | 4060 Laptop PARAM3 |
|---:|---:|---:|---:|---:|
| 127 | 12.15／1.98 | 14.67／2.00 | 1.30 | 1.69 |
| 241 | 2.79／1.37 | 3.53／2.03 | 1.15 | 1.10 |
| 319 | 1.21／0.91 | 1.50／1.23 | 1.02 | 0.90 |
| 383 | 1.24／1.04 | 1.53／1.27 | · | · |
| 384 | 1.37／1.07 | 1.59／1.29 | · | · |
| 385 | 0.73／1.04 | 0.89／0.86 | · | · |
| 421 | 0.76／0.92 | 0.89／1.09 | 0.91 | 0.88 |
| 511 | 0.79／1.00 | 0.92／1.05 | 0.92 | 0.91 |
| 1021 | 0.57／0.95 | 0.68／0.98 | 0.79 | 0.59 |

Edwards 的设备主循环在实测样点 **384→385 bit** 换向。4070 Ti 的 OpenCL／CGBN 吞吐比由 1.37× 降至 0.73×，4060 Laptop 由 1.59× 降至 0.89×。OpenCL 从 385 bit 才将容器由 384 升到 512 bit；CGBN 需要一位余量，在 384 bit 已换成 512-bit 容器。319 bit 若只测 768 条，两卡的 OpenCL 主循环吞吐都约为 CGBN 的 0.6 倍；按各自最优候选复测后，变为 1.21× 和 1.50×。4070 Ti 于 319–385 bit 的整批复测接近持平，三次样本范围在这些位宽均有重叠。

旧 PARAM3 在两卡的 241 bit 档仍有约 10%–15% 的 OpenCL 整批优势。4070 Ti 在 319 bit 持平，421 bit 的三次墙钟结果均支持 CGBN 领先。4060 Laptop 的整批中位数在 241–319 bit 间换向，319、421 和 511 bit 的样本范围有重叠。1021 bit 的两卡整批对照均稳定由 CGBN 领先。旧 PARAM3 的低位宽优势仍可复现，区间会随批量、B1 和硬件变化。

整批墙钟受曲线构造、结果处理和发布影响。以 4070 Ti 的 127-bit Edwards、B1=93,000、49,152 条为例，一个 OpenCL 样本的设备主循环约 1.00 秒，标准 save 写完后的结果发布约 14 秒。对比长任务仍需注明 B1 与输出口径。

四轮采集共完成 1,238 批，读回 22,809,600 个保存点，同一条件按 sigma 核对重叠区间的规范末点。NVML 每 250 ms 采一次。复测期间，利用率至少 50% 的记录中，4070 Ti 有 1,004 点，全部 2610 MHz，板功耗 17.7–221.0 W、36–61 °C。4060 Laptop 有 1,898 点，全部 1500 MHz，板功耗 3.0–29.7 W、51–59 °C。

逐批 TOML、日志、存档与遥测见 `data/experiments/opencl_stage1_scaling/`。绘图数据和各测试方案的吞吐中位数见 `data/benchmarks/opencl_stage1_scaling/`。使用 [采集脚本](../../tools/bench/bench_stage1_opencl_scaling.py) 从不同后端的 Stage1 可执行文件采样，使用 [分析脚本](../../tools/bench/analyze_stage1_opencl_scaling.py) 生成 CSV 和两幅图。两张卡的 OpenCL 和 CUDA 编号在本次环境中一致。

```powershell
$bench = 'tools/bench/bench_stage1_opencl_scaling.py'
$root = 'data/experiments/opencl_stage1_scaling/retest'
$opt = @('--device', '0', '--opencl', 'path/to/ecm.exe', '--cuda', 'path/to/ecm_cuda.exe')
python $bench @opt --out "$root/sweep"
python $bench @opt --out "$root/edge" --models e --widths 383 384 385 --batches 6144 12288 24576 49152 --repeats 1
python $bench @opt --out "$root/wg" --widths 241 421 --batches 6144 12288 --workgroups 32 64 128 --repeats 1
python $bench @opt --out "$root/confirm" --phase confirm --sweep "$root/sweep/summary.json" "$root/edge/summary.json" "$root/wg/summary.json" --widths 127 241 319 383 384 385 421 511 1021 --target 1 --repeats 3
```

## OpenCL Edwards FIPS

[Revisiting ECM on GPUs](../paper/Revisiting%20ECM%20on%20GPUs_2020-1265.pdf) 图 1 比较 192、320、448 bit 的 CUDA PTX Montgomery 模乘。RTX 2080 Ti 的 FIPS／CIOS 吞吐比分别约 1.27×、1.36×、1.50×，Tesla P100 三档均由 CIOS 略快。论文用 32,768 个线程，每线程做一百万次依赖链模乘。这里沿用线程与工作组形状，测 RTX 4060 Laptop 的 OpenCL 设备时间，并用完整 2XY NAF 批次检查收益。

### 模乘与平方探针

2026-11-17，NVIDIA 610.88，0.64.0 开发源码。固定每工作项一条依赖链，32,768 个工作项分成 256 组，每链 1,024 次乘法或平方。预热一次，随后测五次取中位数。输入、输出使用按 limb 交错布局，吞吐只取 kernel event。单位为百万次操作／秒，C、F、P 分别为 CIOS、便携 FIPS、NVIDIA PTX FIPS。F 和 P 的平方使用对称专用核。

| 容器 bit | 模乘 C／F／P | 模平方 C／F／P |
|---:|---:|---:|
| 128 | 16,335／17,264／23,779 | 17,656／18,996／25,481 |
| 192 | 8,198／8,029／11,620 | 8,599／9,413／12,078 |
| 256 | 4,443／4,797／6,923 | 5,171／5,528／7,029 |
| 384 | 2,083／2,218／3,200 | 2,321／2,588／1,989 |
| 512 | 922／1,293／1,870 | 1,340／1,495／1,890 |

PTX 通用模乘在五档都提高吞吐，幅度为 1.42–2.03×。384-bit PTX 专用平方的独立依赖链低于 CIOS，但在完整点算术中启用专用平方再节省约 1.7% 的主循环时间。寄存器、执行依赖和点公式中的算术混合都会影响实测。探针在五档容器每档选四个奇数模数，覆盖满字、接近上界和低有效位宽。边界值和随机数共 245,760 项单步结果对照 Python 大整数，另核对每条长链的抽样结果。可运行 [模算术探针](../../test/backend/opencl/opencl_edwards_field_probe.py)。

### Edwards 批次

使用同一近 $2^p$ 的模数和从 20260922 开始的连续 sigma，固定 2XY、w6、TPI=1。冷批仅作热身，随后相反顺序跑两批，表中取 `loop_gpu_s` 中位数。127 bit 批量 12,288，其余 6,144。241 bit 的工作组为 32，其他档由驱动选择。PTX 列同时启用通用模乘与对称平方。

| 实际位宽 | 容器 bit | B1 | CIOS 主循环 s | PTX FIPS 主循环 s | 主循环吞吐比 |
|---:|---:|---:|---:|---:|---:|
| 127 | 128 | 50,000 | 0.477 | 0.334 | 1.43× |
| 191 | 192 | 40,000 | 0.426 | 0.297 | 1.43× |
| 241 | 256 | 32,000 | 0.597 | 0.395 | 1.51× |
| 319 | 384 | 11,000 | 0.581 | 0.290 | 2.00× |
| 384 | 384 | 10,000 | 0.527 | 0.263 | 2.00× |
| 385 | 512 | 7,500 | 0.704 | 0.333 | 2.12× |
| 511 | 512 | 7,000 | 0.662 | 0.313 | 2.11× |

便携 FIPS 全部采用通用模乘时，127、241 bit 分别增加 5.7% 和 3.0% 的主循环时间。保留 CIOS 模乘只换便携 FIPS 平方，两档分别减少 3.1% 和 4.5%。384 bit 全用便携 FIPS 通用模乘时，主循环从 0.527 秒降至 0.380 秒。对已测试的 4060 Laptop，显式选 `fips_ptx` 可取得更高吞吐；各设备默认仍使用 CIOS。设置入口见 [OpenCL Edwards](../usage/STAGE1.md#opencl-edwards)。

用正式 TOML 入口在 127、241、384、511 bit 各复测三次。主循环吞吐分别为 CIOS 的 1.43×、1.51×、2.00×、2.11×。含初始化、GCD、保存和结果发布的整批墙钟中位数分别从 3.676、2.716、2.782、3.221 秒降到 3.140、2.648、2.595、2.815 秒。选取利用率至少 50% 且频率为 1500 MHz 的 55 个 NVML 样本，板功耗 2.1–16.9 W，温度 55–59 °C。另有四个高利用率样本采到较低频率。

将驱动导出的 PTX 用 CUDA 13.3 `ptxas -v --gpu-name sm_89` 离线汇编，以上四档 `edwards_slice` 的寄存器数按 CIOS／PTX FIPS 分别为 56／54、134／116、168／162、254／250。两端的离线 spill 均为 0，主循环加速也出现在寄存器数接近的档位。512-bit 容器某次首编译的便携 FIPS 与 PTX FIPS 分别耗时 57.3 秒和 23.3 秒，稳态表排除首次编译。

两种 FIPS 都对拍了 128–512 bit 各容器的 CPU 末点，复现了因子 1009，并通过内存降窗和 512-bit 上限检查。两者分别从 CIOS 的中途检查点续算，所得存档与各自无中断运行逐字节一致。

## CUDA 与 OpenCL 一线程一曲线

2026-11-17，用 ECM-ELF 0.64.0 开发构建，在 GPU1 RTX 4060 Laptop 上对照原生 CUDA 与 OpenCL。驱动 610.88，CUDA 13.3 的 `sm_89` 预编译内核。实测主循环的 SM 主频约为 1500 MHz，驱动报告的功耗限制为 55 W。两端都使用 Edwards 2XY、NAF w6 和一线程一曲线，在相同小组大小下运行相同内核算术。512 bit 容器内均为 PTX FIPS 模乘和对称平方，768／1024 bit 容器均为 CIOS。

每档使用同一个接近 $2^p$ 且通过 12 个底数 Miller–Rabin 检验的模数，固定从 sigma 20260922 开始的连续曲线。每后端预热一次，再交错测三次取中位数。主循环是设备 event 时间之和，排除字典、传输和保存。整批墙钟覆盖启动到结果发布退出，OpenCL 使用已生成的二进制缓存。四个主机线程用于曲线构造。每档逐条核对两端 save 的归一化末点。

| 实际位宽 | B1 | 曲线数 | 线程／组 | OpenCL 主循环 s | CUDA 主循环 s | CUDA 吞吐提升 | OpenCL 整批 s | CUDA 整批 s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 100,000 | 12,288 | 128 | 0.696 | 0.685 | 1.5% | 3.450 | 3.562 |
| 191 | 80,000 | 6,144 | 128 | 0.598 | 0.597 | 0.2% | 2.345 | 2.402 |
| 241 | 64,000 | 6,144 | 32 | 0.793 | 0.767 | 3.4% | 2.564 | 2.541 |
| 319 | 22,000 | 6,144 | 128 | 0.591 | 0.563 | 5.0% | 2.437 | 2.180 |
| 384 | 20,000 | 6,144 | 128 | 0.536 | 0.511 | 5.0% | 2.433 | 2.298 |
| 385 | 15,000 | 6,144 | 128 | 0.688 | 0.675 | 1.9% | 2.709 | 2.550 |
| 511 | 14,000 | 6,144 | 128 | 0.643 | 0.631 | 2.0% | 2.694 | 2.643 |
| 767 | 3,500 | 6,144 | 128 | 0.721 | 0.617 | 16.9% | 2.898 | 2.668 |
| 1021 | 2,000 | 6,144 | 128 | 0.658 | 0.639 | 2.9% | 3.010 | 2.991 |

CUDA 吞吐提升按 $T_{\mathrm{OpenCL}}/T_{\mathrm{CUDA}}-1$ 计算。127、191 bit 的主循环差异很小，整批墙钟的三次样本范围重叠。767 bit 的 CIOS 主循环耗时由 0.721 秒降至 0.617 秒。暖缓存短任务的大部分墙钟用于主机流程，整批收益取决于 B1、批量和保存及发布开销。利用率至少 70% 的 NVML 样本中，功耗读数中位数约 12.8 W。

319、385、767、1021 bit 另以 64 线程一组各测两次。两端的主循环中位数相对 128 线程组均变化不到 0.1%。767 bit 对应的 768-bit 容器在两端都达到 255 个寄存器。CUDA 的编译记录和 OpenCL 缓存 PTX 的离线汇编显示，主循环栈帧分别为 400 和 792 字节，spill 的静态报告也不同。该结果表明两端的代码生成有差异，栈帧大小单独无法解释实测时间。

对比同一矩阵的串行准备，四线程将 CUDA 的 `construction_s` 缩短约 2.6–3.7 倍。1021 bit 档 CUDA 构造从 1.517 秒降至 0.414 秒，整批中位数从 4.527 秒降至 2.991 秒。OpenCL 的构造从 1.515 秒降至 0.410 秒。在独立测试目录没有应用内二进制缓存时，385 bit 的首次 OpenCL `clBuildProgram` 耗时 15.4 秒。CUDA 的同一算术随可执行文件预编译，启动时直接加载。缓存缺失的样本不计入上表。

两端均通过七个满宽度容器的 CPU 末点对拍、因子 1009、限额降窗、超宽拒绝和断点续跑。恢复结果与各自无中断的 save 逐字节一致。 [配对采集脚本](../../tools/bench/bench_edwards_cuda_thread.py) · [正确性脚本](../../test/backend/opencl/test_opencl_edwards_stage1.py)

逐次日志、保存点、遥测和汇总见 `data/experiments/edwards_cuda_thread/`。`bench_stream` 为串行准备，`bench_final` 为四线程准备，`bench_block64` 为组宽补测。GPU 运行仅使用 GPU1。

原始 TOML、日志、保存点和 `summary.json` 在 `data/experiments/opencl_edwards_fips/`。便携版和 PTX 初筛分别在 `pilot_a/`、`pilot_ptx/`，使用 0.64.0 worker 的内核源覆盖。`production_ab/` 使用 0.64.0 开发构建的正式配置，`check_portable/`、`check_ptx/` 保存完整流程验收。设备微基准在 `field_probe.json`。

## Edwards 与 Montgomery 的 Stage1 耗时差

同一张卡上，对相同输入、B1 和批量计算 `100 × (Edwards 主循环耗时 / Montgomery PARAM0 主循环耗时 − 1)`。负值表示 Edwards 耗时较少。CGBN 横轴为剥除已知因子后的余因子位宽，NTT 横轴为完整梅森模数的位宽。

### CGBN 两卡对照

![两张 GPU 上 CGBN Edwards 相对 Montgomery PARAM0 的主循环耗时差](attachments/stage1-cgbn-ed-mont-delta.png)

2026-11-12，两卡用同一份 ECM-ELF 0.62.3 测量版（CUDA 13.3.73、sm89、MSVC 14.51.36231、驱动 610.88），各测 13 个 318–16272 位余因子。每张卡先短跑预热两种曲线，再按指数交替安排 Edwards 和 PARAM0，正式测量每种曲线、每个输入一批。两卡均为 TPB128、每 SM 发射两个 block。同一张卡的两种曲线使用相同的 TPI、B1、批量和初始 sigma。按 TPI 4／8／16／32，B1 依次为 1,000,000／200,000／50,000／10,000。4070 Ti 批量为 3840／1920／960／480，4060 Laptop 为 1536／768／384／192。

Edwards 取原有 `loop_gpu_ms`，Montgomery 在测量版中另记每次主循环发射前后的 CUDA event 并求和。两者都排除初始化、Edwards 字典、回读、GCD 和发布。早期 4060 的全局 `gputime` 仍可从 `data/stage1/ntt_rtx4060laptop_0.60.0/cgbn/` 复算。见 [Edwards 计时](../../src/cuda/stage1/edwards/device_loop.inl#L119) 与 [Montgomery 发射位置](../../src/cuda/stage1/montgomery/runtime.cu#L645)。

CGBN 的 Edwards 用 NAF w6 和 HWCD，每列倍点，只在非零列读取预计算字典并做加点。以 B1=1,000,000 为例，1,442,106 列中有 205,953 次加点。PARAM0 运行 Montgomery x-only ladder。M1009 的 Edwards／PARAM0 容器为 384／512 位，M12511 为 12288／13312 位。图中的空心点标记这两个容器不同的输入，耗时差也包含容器宽度的影响。见 [Edwards NAF 主循环](../../src/cuda/stage1/edwards/naf.cuh#L73) 与 [Suyama 阶梯](../../src/cuda/stage1/montgomery/arithmetic.cuh#L1007)。

在全部输入上 Edwards 耗时都较少。4070 Ti 少 **13.0%–28.0%**，中位数少 **17.0%**。4060 Laptop 少 **15.4%–28.0%**，中位数少 **17.1%**。容器位宽相同的 11 组，耗时降幅中位数分别为 17.0% 和 16.7%。

表中耗时为主循环设备时间除以实际批量，再折算到 B1=1,000,000，单位为秒／曲线。

| 指数 | 余因子位宽 | 实测 B1 | 批量 4070 Ti／4060 Laptop | 4070 Ti Edwards／PARAM0 | 4060 Laptop Edwards／PARAM0 |
|---:|---:|---:|---:|---:|---:|
| 503 | 318 | 1,000,000 | 3,840／1,536 | 0.005500／0.006494 | 0.023885／0.028270 |
| 1009 | 383 | 1,000,000 | 3,840／1,536 | 0.005624／0.007562 | 0.024438／0.032930 |
| 2003 | 1939 | 200,000 | 1,920／768 | 0.031725／0.043202 | 0.135139／0.187776 |
| 3001 | 2726 | 50,000 | 960／384 | 0.070295／0.088107 | 0.305214／0.383402 |
| 4001 | 3600 | 50,000 | 960／384 | 0.109791／0.134839 | 0.476803／0.587173 |
| 5003 | 4667 | 50,000 | 960／384 | 0.159605／0.197272 | 0.693136／0.858494 |
| 6011 | 5872 | 50,000 | 960／384 | 0.226654／0.272051 | 0.993936／1.184139 |
| 7001 | 6797 | 50,000 | 960／384 | 0.298918／0.360142 | 1.306516／1.568364 |
| 8011 | 7995 | 50,000 | 960／384 | 0.383124／0.456470 | 1.672664／1.984858 |
| 10267 | 10232 | 10,000 | 480／192 | 0.606120／0.730142 | 2.640145／3.182958 |
| 12511 | 12285 | 10,000 | 480／192 | 0.851749／1.183030 | 3.783275／5.150366 |
| 14401 | 14328 | 10,000 | 480／192 | 1.145714／1.354777 | 4.968195／5.898260 |
| 16319 | 16272 | 10,000 | 480／192 | 1.491098／1.713363 | 6.315766／7.468060 |

每 200 ms 采样，以下统计取 GPU 利用率至少 50% 的样本。4070 Ti 的 1126 个样本均为 2610 MHz，板功耗 19.07–193.31 W，功率上限读数 285 W。4060 Laptop 的 2571 个样本中有 2568 个为 1500 MHz，其余为 225 MHz，板功耗 2.38–26.83 W。52 个批次均完成，48,384 条保存记录的模数、坐标范围及校验值通过检查，两卡重合的 13,824 个保存点逐条一致。运行日志、遥测、测量版及 `verification.json` 位于 `data/experiments/stage1_cgbn_curve_cost_0623/`。

### NTT 两卡对照

![两张 GPU 上 NTT Edwards 相对 Montgomery PARAM0 的主循环耗时差](attachments/stage1-ntt-ed-mont-delta.png)

RTX 4070 Ti 使用 0.62.3 的 29 个指数，RTX 4060 Laptop 使用 0.62.2 的 26 个指数。同卡、同指数的两种曲线复用相同的卷积类型、变换长度、digit 位宽、pass、Graph 参数和批量。每种曲线取三次设备计时的中位数。阴影以 Edwards 最短／Montgomery 最长和 Edwards 最长／Montgomery 最短给出样本比值范围。55 组中有 **54 组的中位耗时差在 ±0.65% 内**。4070 Ti 的 M127 为 −1.61%，样本比值范围为 −4.06% 至 +1.50%。两张卡的有符号差异中位数分别约为 +0.01% 和 −0.05%。

Edwards 仍用 Atkin–Morain 构造曲线与初始点，主机用 `u = (1+y)/(1−y)` 转为 Montgomery x 坐标。Suyama PARAM0 直接准备自己的 Montgomery 初始点和曲线系数。两种初始状态随后都交给同一个 x-only 二进制阶梯。每步的差分加、倍点、NTT 乘法和进位执行同一套设备代码。曲线构造、归一化、因子检查和保存均在图用的阶梯计时之外。见 [Edwards 映射和 NTT 入口](../../src/cuda/stage1/ntt/workflow.cpp#L93) 与 [共享阶梯步](../../src/cuda/stage1/ntt/ladder.cu#L2538)。

本批 Montgomery 使用 `lcm(1…B1)`，Edwards 使用其 48 倍。B1=1024 时两者分别执行 1478 与 1484 步，Edwards 多约 0.41%。B1=10000 时分别为 14446 与 14451 步，多约 0.035%。例如 M262139 的整段 Edwards 耗时在两张卡上分别多约 0.40% 与 0.41%，按各自步数归一化后差异均小于 0.01%。见 [标量构造](../../src/cuda/stage1/ntt/workflow.cpp#L404)。

百分比图的 `--cgbn` 读取 `data/experiments/stage1_cgbn_curve_cost_0623/{gpu0,gpu1}/`。每个 `--ntt-pair` 按 Montgomery、Edwards 顺序传入同卡的两份 `summary.json`，分别使用 4060 的 0.62.2 矩阵、4070 Ti 的 0.62.3 主矩阵和 radix-5 补测。逐点数据 `cgbn_curve_delta.csv` 和 `ntt_curve_delta.csv` 保存在 `data/benchmarks/stage1_cgbn_curve_cost_0623/`。见 [百分比绘图脚本](../../tools/bench/plot_stage1_curve_cost.py) 与 [CGBN 工作行生成器](../../tools/bench/prepare_stage1_gpu_matrix.py)。

## 探寻最佳曲线并行数量

设 `B` 为曲线数，`T(B)` 为固定阶梯步数的整批设备耗时。追求吞吐量时选实测 `B/T(B)` 最大的批量。95% 档取达到峰值吞吐 95% 的最小实测批量。关心单批返回时间时直接比较 `T(B)`。

### RTX 4070 Ti 全位宽矩阵

#### 0.73.13 生产复测

2026-11-25 用 RTX 4070 Ti 12 GiB（sm89，驱动 610.88，板卡功率上限 285 W）测 41 个完整梅森模数，从 M107 到 M5242877。中段覆盖常用长度切换，宽端单独采样约 3.6M、5,000,000 和 5 Mi 位。Stage1 显存预算为 8000 MiB。Windows CUDA 13.3 生产二进制自报 0.73.13，SHA-256 前缀 `ee95c31bb9b1`。

4K–16K 区间补测 M4003、M5003、M6011、M8191、M9239、M10267、M12511、M14401 和 M16001。八个指数取自 0.63.17 矩阵，M9239 填补 M8191 与 M10267 之间的空档。加密后的最大相邻间隔为 1,890 位，出现在 M12511 与 M14401 之间。新增档的主循环中位数为 9.13–10.81 秒。[补测数据](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/supplement-4k-16k/summary.json)

从生产 tune 文件复制出冻结快照，原始与补测后快照的 SHA-256 前缀分别为 `a044c6eed3cc` 和 `8518ffb1e54c`。先为七个 radix-5 长度补测。2560 点在使用的 tile 9 计划下只有 radix-5 outer。5120、10240、20480、40960、81920 和 163840 点在各自指定的 tile、NAF 和批量范围内均由 `pfa-coalesced+outer` 领先。补测用 B1=128、两组 25 ms 目标时间。最宽一档还补测了 262144 点加权与 524288 点线性候选，每组目标 50 ms，同样为两组。生产复测从合并后的结果选计划，最终布局以实际 `dataflow` 为准。[PFA 布局和复用条件](../usage/TUNE.md#生产选型)

每档固定批量、NAF 窗口、变换长度、tile、Graph 和布局，先短跑，以实际主循环时间校准到约 10 秒的阶梯 B1。以同一 B1 和从 20260922 开始的连续 sigma 运行两个独立进程样本。主循环用 `stage1_ntt_timing.device_ms`，吞吐为其间处理的活跃曲线数乘 NAF 列数除以主循环秒数。整批墙钟从进程启动计到退出，包含曲线、字典、Graph 准备和发布。

各档主循环中位数为 **8.93–10.99 秒**，41 档的中位数为 **9.98 秒**，B1 为 5,120–163,840。整批墙钟的各档中位数为 11.14–93.02 秒。M3391、M6011 和 M16319 在保存因子时需要重算余因子端点，整批墙钟中位数分别为 81.42、89.03 和 93.02 秒。

| 位宽 | NTT 长度 | NAF w | 活跃曲线 | B1 | 主循环中位数（秒） | 曲线列/s | B1=1M 秒／曲线 |
| ---: | ----: | ---: | ----: | ---: | ----: | ---: | ----: |
| 107 | 4 | 12 | 511 | 163,840 | 9.91 | 12,191,752 | 0.118 |
| 4,003 | 256 | 12 | 500 | 65,536 | 9.22 | 5,121,847 | 0.281 |
| 12,511 | 512 | 10 | 511 | 32,768 | 9.13 | 2,644,372 | 0.545 |
| 16,319 | 1,024 | 10 | 505 | 20,480 | 9.41 | 1,585,916 | 0.909 |
| 65,521 | 2,560 | 10 | 203 | 14,336 | 10.20 | 410,209 | 3.51 |
| 262,139 | 16,384 | 10 | 32 | 14,336 | 9.88 | 66,779 | 21.54 |
| 900,001 | 40,960 | 10 | 16 | 10,240 | 9.43 | 25,094 | 57.58 |
| 1,800,017 | 81,920 | 8 | 9 | 8,192 | 8.93 | 11,894 | 121.11 |
| 3,608,153 | 163,840 | 8 | 5 | 7,168 | 9.96 | 5,198 | 277.77 |
| 4,999,999 | 262,144 | 8 | 4 | 5,120 | 9.08 | 3,267 | 443.57 |
| 5,242,877 | 262,144 | 8 | 4 | 5,120 | 9.12 | 3,256 | 445.15 |

900,001、1,800,017、3,107,453、3,608,153 位实际使用 `pfa-coalesced+outer`，图中用星标表示。约 4M 起的四档选中 262,144 点加权 NTT 和 4 条曲线。最宽档整批墙钟中位数为 30.40 秒。

<a id="rtx-4070-ti-edwards-ntt-throughput-matrix"></a>

![RTX 4070 Ti Edwards 全位宽生产复测的 NAF 列吞吐与活跃曲线数](attachments/stage1-ed-4070ti-measured-matrix.png)

82 个正式样本核对了 22,454 条曲线结果。同位宽、B1 和 sigma 的两批样本中，正常末点、因子和恒等点状态逐条一致，所有报告因子均通过整除校验。正式主循环内以约 500 ms 间隔采样，剔除秒级日志边界后，GPU 利用率至少 50% 的 1,272 点均为 2610 MHz，板功耗为 36.66–255.47 W，中位数 228.14 W。

短端采用 M107 和 M127。M113 试跑触发多次 x-only 重放，原始试跑另存。M3391 的首轮计时与遗留采集进程重叠，已单独复测。M65521、M1800017、M3107453 的首轮两批主循环差异超过 30%，采用同计划复测样本。根据逐批微秒级日志核对，当前矩阵的正式主循环与其他已记录的 GPU 初始化或主循环均无重叠。[首轮摘要](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/first-pass-summary.json) · [复测记录](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/repair-orphan/summary.json)

每档的计划、设备计时和对应的逐批日志见 `full-matrix/summary.json`。PFA 与宽端补测日志和原始生产快照保存在同一实验目录。 [生产复测摘要](../../data/stage1/ntt_rtx4070ti_0.73.13/full-matrix/summary.json) · [采集脚本](../../tools/bench/bench_stage1_tune_matrix.py) · [补测后的 tune](../../data/stage1/ntt_rtx4070ti_0.73.13/extended-tune.toml)

```powershell
$run = 'data/stage1/ntt_rtx4070ti_0.73.13'
python tools/bench/stage1/plot_ntt_tune.py --tune "$run/extended-tune.toml" `
    --measured "$run/full-matrix/summary.json" --output data/figures/stage1_4070ti_full_5m_07313
```

#### 0.62.4 自适应历史矩阵

524309–1048573 位的原生 Edwards NAF 已另用同批量对测两张卡。M900001 的 8 条曲线达到 4060 Laptop 表内峰值吞吐的 98.5%，在 4070 Ti 上为 88.4%，这组测试最高采到 16 条。卷积、radix、PFA 及各批量的逐列耗时见[扩宽后的双卡 Edwards NAF 变体](STAGE1_MERSENNE_NTT.md#扩宽后的双卡-edwards-naf-变体)。

ECM-ELF 0.62.4 在 RTX 4070 Ti 12 GiB 上重测 29 个 61–262139 位完整梅森数，包含 2560／5120／10240 点的 radix-5。每个指数用原生调优在 1–128 条范围比较线性和加权候选。每个候选先预热 100 步，再取三次 192 步样本的中位数。达到停止倍增的条件时会交替复测。本轮自适应搜索每个指数实际测了 21–34 个不同批量。Edwards 与 PARAM0 各按获选计划运行三次实际 Stage1。M251 的 Edwards 有两条曲线在构造时已找到因子，127 条中有 125 条进入阶梯，图表按 125 条摊销。

构建为 Windows CUDA 13.3.73、sm89、MSVC 14.51.36231。自适应调优和生产矩阵的 2478 个 GPU 利用率至少 50% 的遥测样本均为 2610 MHz，板功耗 17.90–246.19 W，功率上限读数 285 W。174 个生产批次逐组复核 20,676 条曲线结果，两个曲线族各有 898 条与 0.62.3 同 sigma 的记录，均一致。日志中的因子均通过整除检查。生产中显式分配和可用显存差值的较大值最高为 104 MiB，出现在 M131071 的 88 条 Edwards 批次。

![RTX 4070 Ti 的 1–128 曲线归一化吞吐和 95% 批量](attachments/stage1-ntt-4070ti-0624-batches.png)

热图将每个指数的实测峰值设为 1，留白表示未采样。29 个指数中有 18 个在 128 条达到自适应搜索峰值，另 8 个在 119–127 条。M131071、M225287、M262139 的峰值批量依次为 88、60、30 条。相对 0.62.3 在 1–32 条内的实测峰值，阶梯吞吐倍率为 1.003–3.507 倍，中位数 **2.21 倍**。真实 Edwards 的每曲线设备耗时降幅中位数为 **54.7%**。

| 指数 | 峰值卷积／长度／正向层 | 峰值／95% 批量 | 95% 档占峰值 | Edwards µs／条／步 |
|---:|---|---:|---:|---:|
| 61 | weighted／2／`1` | 128／125 | 98.36% | 0.241 |
| 251 | linear／32／`5` | 127／120 | 96.30% | 0.265 |
| 1009 | weighted／64／`6` | 128／119 | 95.06% | 0.284 |
| 7001 | weighted／512／`9` | 128／111 | 95.10% | 0.629 |
| 16319 | weighted／1024／`10` | 120／112 | 95.36% | 1.005 |
| 58631 | weighted／2560／`r5+9` | 128／90 | 95.25% | 3.008 |
| 65521 | weighted／4096／`12` | 120／86 | 95.02% | 4.081 |
| 106501 | weighted／5120／`r5+10` | 120／60 | 95.58% | 5.783 |
| 131071 | weighted／8192／`3+10` | 88／52 | 95.70% | 9.413 |
| 225287 | weighted／10240／`r5+11` | 60／38 | 96.07% | 12.022 |
| 262139 | weighted／16384／`2+12` | 30／22 | 95.89% | 19.653 |

短变换可用更多曲线补足同批独立工作。大变换中单条曲线已有多个 tile 和较多归约工作，继续加曲线的边际收益下降。M106501 的 60 条已达峰值的 95.58%，调优窗口的整批时间比 120 条少 47.7%。M262139 的 30 条已接近饱和，扩大批量范围后，Edwards 的实测摊销耗时仅比 0.62.3 少约 0.1%。

0.62.4 的逐指数和逐批量数据在 `data/benchmarks/stage1_ntt_128_0624/`，原始调优表、生产日志、端点及遥测在 `data/stage1/ntt_rtx4070ti_0.62.4/`。0.62.3 的 1–32 条历史矩阵和固定布局复测仍可从 `data/benchmarks/stage1_4070ti_0623/` 复算。见 [0.62.3 批量图](attachments/stage1-ntt-4070ti-0623-batches.png)、[矩阵采集脚本](../../tools/bench/bench_stage1_ntt_best.py) 和 [设备矩阵分析脚本](../../tools/bench/analyze_stage1_ntt_device_matrix.py)。

#### 代表位宽穷举

0.62.4 在同一 RTX 4070 Ti 对三个指数逐一测量 1–128 条。每个指数的线性和加权后端各有 128 个批量记录，预热、计时与选型口径同主矩阵。每个穷举赢家用真实 Edwards Stage1 跑三次，278 条与自适应批次同 sigma 的保存点逐条一致。GPU 利用率至少 50% 的 5931 个遥测样本均为 2610 MHz，板功耗 21.18–242.44 W，功率上限读数 285 W。宽档调优期间 GPU1 也运行了正确性测试。

| 指数 | 自适应峰值批量 | 穷举峰值／95% 批量 | 穷举峰值（曲线步／秒） | 自适应／穷举吞吐 |
|---:|---:|---:|---:|---:|
| 61 | 128 | 128／121 | 4,197,272 | 100.07% |
| 16319 | 120 | 120／114 | 992,589 | 99.30% |
| 262139 | 30 | 45／26 | 51,678 | 98.62% |

前两档峰值批量相同，生产摊销耗时相差不到 0.12%。M262139 的穷举调优耗时 1532 秒，自适应用 114 秒。45 条的三次真实 Edwards 设备计时折算后为 28.05–28.10 秒／曲线，30 条为 28.46–28.50 秒／曲线。两个获选批量在调优窗口中的显存峰值分别为 102 和 68 MiB。主矩阵和热图采用同一轮自适应结果，三个穷举结果单独保存在 `data/stage1/ntt_rtx4070ti_0.62.4/exhaustive_ed/`。

### RTX 4060 Laptop 固定长度批量扫描

RTX 4060 Laptop GPU1、版本 0.58.11，对每个 `L` 独立扫描 1–8 条曲线。先用 B1=13 从 tile 6／8／10／12（超过 k 时截断、去重）筛每个批量，再用 B1=41、57 个 ladder 步、窗口 16 做复测。复测每格 2 个进程、每进程 3 个设备 event 样本，两轮反向遍历曲线数。176 个筛选进程与 96 个复测进程都与 GMP 核对。200 ms 遥测中利用率至少 20% 的 207 个样本均为 1500 MHz，整卡功耗 1.76–11.59 W、60–67 °C。原始记录在 `data/experiments/stage1_mersenne_ntt_20261109/` 的 `batches_final/summary.json` 和 `batch_gpu1_telemetry.csv`。计时边界见 [GPU1 算术探针实测](STAGE1_MERSENNE_NTT.md#gpu1-算术探针实测)。

这轮历史扫描的六档均是 **1 条最低批次延迟、8 条最高吞吐**。当前生产范围和显存预算见 [批量调优与显存](../usage/TUNE.md#生产选型)。

| L | 模数位宽 | b | 1／4／8 条批次 ms | 8 条吞吐 / 单条 | 达 8 条吞吐 90% 的最小批量 | 延迟不超单条 1.25 倍的最大批量 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4003 | 28 | 3.730／3.873／4.257 | 7.01× | 8 | 8 |
| 1024 | 8191 | 27 | 4.622／4.960／6.174 | 5.99× | 8 | 6 |
| 2048 | 16001 | 27 | 6.420／8.285／10.824 | 4.75× | 8 | 3 |
| 4096 | 32749 | 26 | 10.593／17.018／23.292 | 3.64× | 7 | 2 |
| 8192 | 65521 | 26 | 24.726／38.858／54.472 | 3.63× | 7 | 1 |
| 16384 | 131071 | 25 | 60.960／109.868／165.832 | 2.94× | 6 | 1 |

![不同 NTT 长度下的归一化吞吐，单曲线为 1](attachments/stage1-ntt-batch-sweep-4060.png)

纵轴为归一化吞吐：批次吞吐 `B/T(B)` 除以**同一 NTT 长度**的单曲线吞吐 `1/T(1)`，即 `B·T(1)/T(B)`。各条线在 `B=1` 时均为 1；8 条时 `L=512` 为 7.01，`L=16384` 为 2.94。批次耗时中位数见上表。

曲线数增加的是同一 stream 中每个算术阶段的 `grid.y`。每位的三个 forward 批量是 `4B / 5B / 2B`，inverse 是 `4B / 4B / 2B`。一次 tile pass 的块数等于该次变换数乘 `L/2^t`。例如 `L=512,t=9`，第一层单曲线只有 4 块，8 条可给 32 块，让 24 SM 有更多独立工作；`L=16384,t=12` 时这一层单曲线已经有 16 块。较大的 L 还提高每条曲线的显存流量和归约工作，扩批的边际收益更小。较小 tile 增加块数但可能多一次 outer pass；因此 tile 也需按 `(L,B)` 筛选。比如 `L=2048` 的实测 1 条选 t=8，8 条选 t=11。

对最长的 `L=16384` 另以相同模数、B1=256、362 个 ladder 步复测（各 1 进程、3 样本，均核对 GMP）。1／6／7／8 条的批次为 148.333／346.801／398.682／448.982 ms，吞吐分别为 6.74／17.30／17.56／17.82 条/秒。6 条已达 8 条吞吐的 **97.1%**，批次延迟少 **22.8%**，适合作为该长度的折中；仍要最高吞吐时选 8 条。该复测的 18 个高利用率（≥20%）遥测点为 1500 MHz、3.24–21.69 W、62–66 °C，证据见 `batches_long_l16384/`。

复现批量扫描可用 `tools/bench/bench_stage1_mersenne_ntt.py --mode batches --rounds 2`，同时指定 `--probe` 与新 `--output` 路径。最长档的一曲线平均每步由 B1=41 的约 1.07 ms 变为 B1=256 的约 0.410 ms，两次计时合并了 Graph 尾部和中间操作数等成本。绘图参数 `--input` 指向扫描的 `summary.json`，`--output` 指向 `data/figures/` 下的 PNG。见 [批量吞吐绘图脚本](../../tools/bench/plot_stage1_ntt_batch_throughput.py)。

### RTX 4060 Laptop 各 NTT 长度的每步耗时

![GPU1 上 Stage1 NTT 各长度的单曲线摊销和整批每步耗时](attachments/stage1-ntt-iter-cost-by-length.png)

`iter` 是一次二进制阶梯步，对应一个标量 bit，每条活跃曲线各执行一次。整批每步为 `1000 × device_ms / steps`，再除以实际批量得到单曲线摊销值，单位均为微秒。图用 0.60.0 Edwards 的 26 个完整梅森指数、12 个 NTT 长度，B1 为 1024 或 10000。每个指数的设备 event 先取三次中位数，同一 NTT 长度再对各指数等权取中位数。阴影覆盖该长度的全部实测样本。RTX 4060 Laptop 的 582 个利用率至少 50% 的遥测点均为 1500 MHz，板功耗 2.85–34.76 W。

长度 512 时为 **4.09 µs/iter/曲线**，整批 32 条为 **130.76 µs/iter**。长度 16384 时为 **101.60 µs/iter/曲线**，整批 24 条为 **2.44 ms/iter**。长度 4096 起批量从 32 降至 24，左图的摊销耗时同时反映变换成本和批量变化。

统计表在 `data/benchmarks/stage1_ntt_radix5_0601/by-length.csv`。复现用 `--input` 读取 `data/stage1/ntt_rtx4060laptop_0.60.0/ed_ntt/summary.json`，用 `--figure`、`--steps-figure` 和 `--csv` 指定输出。见 [按长度统计和绘图脚本](../../tools/bench/plot_stage1_ntt_iter_cost.py)。

## RTX4070 Ti 全范围 Stage1 对比

2026-10-24 的测量覆盖同一组 **13 个梅森余因子、318–16272 bits**。GPU Edwards 为 **ECM-ELF 0.52.0**，Montgomery PARAM0 为 **0.52.2**，每模型、每输入各测一批（n=1）；Prime95 两类构造各有 **39 个有效单核样本**（每输入 n=3），CPU 由用户确认固定为 4.0 GHz。

Edwards 继续使用独立的主循环计时。新增 Montgomery 日志只有**包含初始化的全局计时**，因此作为单列参考，保留其真实边界。统一折算至 B1=1e6 后，Edwards 主循环成本为 **0.006198–1.704841 秒/曲线**，Montgomery 含初始化参考为 **0.012868–3.525354 秒/曲线**。两者不是同边界的算法性能比较，也不是端到端时间。

![两类曲线的GPU计时与Prime95单核成本：对数坐标，Montgomery含初始化](attachments/stage1-edwards-mont0-rtx4070ti-times-log.png)

![两类曲线的GPU计时与Prime95单核成本：线性坐标，Montgomery含初始化](attachments/stage1-edwards-mont0-rtx4070ti-times-linear.png)

### 输入与工况

GPU START 工作行中的已知因子逐项通过整除验证，计算出的实际 N 位宽与原生 GPU 输出相符，并与 CPU 原工作行的分解目标一致。本节历史图的横轴使用目标余因子位宽。Prime95 的 ECM 参考源码用 `setN` 剥除已知因子以确定因子检查目标，GWNUM 的主循环仍按原始 `k,b,n,c` 建立 FFT。因此实际算术位宽对比图将 Prime95 放在完整梅森指数处。CPU screen 日志未记录已知因子列表及精确二进制版本。参见本地 Prime95 31.06b01 `ecm.cpp:1199,1220,6885,7208` 和 [按算术位宽对比](#stage1-ntt-与-cgbn-和-prime95-对比)。

两次 GPU 测量均使用 device 0、RTX4070 Ti、60 SM、TPB128、120 个 block，即发射 2 block/SM；实际驻留仍受资源约束。Edwards 为 NAF w6、HWCD 倍点，Montgomery 为 Suyama PARAM0。TPI4/8/16/32 对应 B1=1e6/2e5/5e4/1e4，批量为 3840/1920/960/480。不同构造使用各自的进位余量，容器不强制相同：M1009 的 Edwards/Montgomery 为 **384/512 bits**，M12511 为 **12288/13312 bits**；不能把这些点的差异全部归因于点运算公式。

Montgomery 原生运行日志直接记录卡名和 SM 数；Edwards 的 device 0 由分析时设备枚举对应到同一张 RTX4070 Ti，枚举时驱动为 610.88，完整设备身份保存在忽略的证据目录。**运行时 GPU 频率、功耗及其他并发负载未记录**。另外，Montgomery CPU 日志的执行时段约为 17:33–17:40，GPU 为 17:34–17:40，二者重叠；这是现有工况参考，不宣称隔离运行。精确 CPU 型号和 Prime95 版本未写入这两份 CPU 日志。

### 计时边界与完整矩阵

| 路径 | 采用计时 | 包含与排除 |
| --- | --- | --- |
| GPU Edwards | `loop_gpu_ms` | NAF 主循环每次发射前后 CUDA event 区间累计；排除字典、初始化、切片后坐标回读/导入、主机回调、GCD、save 和结果发布 |
| GPU Montgomery PARAM0 | `gputime` | 从 `global_start` 到末次切片 `stop` 的 CUDA event 区间；包含标量传输、曲线初始化、分配/准备及期间的主机提交间隙，排除末次结果回读、GCD、save 和结果发布 |
| CPU Prime95 | `Stage 1 complete ... Total time` | 原生 Stage1 时间，包含字典等 Stage1 工作；排除 Stage2 及整进程启动 |

实现依据为 Edwards 的 `src/cuda/stage1/edwards/device_loop.inl:96–123`、`workflow.cpp:225`，以及 Montgomery 的 `src/cuda/stage1/montgomery/runtime.cu:194,673–674,763`。`GPU Edwards NAF` 汇总行是在主循环结束后输出，不能用它到 save 行的墙钟间隔代表主循环。CUDA event 区间不称 profiler 的纯 kernel 时间；嵌套的 `api_seconds` 不重复相加。

按实测批量 C、B1 和所选计时 T 计算 `GPU秒/曲线@1e6 = T / C × (1e6/B1)`。后 11 组是线性外推。**Montgomery 的该折算会同时放大固定准备开销**，不是扣除初始化后的主循环成绩，也不是在目标 B1 重测的总时间；没有用日志秒级时间戳估计并扣除准备成本。

| M 指数 | N bits | 实测 B1 | 曲线/批 | Ed 主循环秒/批 | Mont 全局秒/批 | Ed 秒/曲线@1e6 | Mont 秒/曲线@1e6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 503 | 318 | 1,000,000 | 3,840 | 23.802016 | 49.413900 | 0.006198 | 0.012868 |
| 1009 | 383 | 1,000,000 | 3,840 | 24.240707 | 58.623500 | 0.006313 | 0.015267 |
| 2003 | 1939 | 200,000 | 1,920 | 14.076281 | 33.736000 | 0.036657 | 0.087854 |
| 3001 | 2726 | 50,000 | 960 | 3.808978 | 9.331060 | 0.079354 | 0.194397 |
| 4001 | 3600 | 50,000 | 960 | 6.007012 | 13.830800 | 0.125146 | 0.288142 |
| 5003 | 4667 | 50,000 | 960 | 8.648950 | 19.705300 | 0.180186 | 0.410527 |
| 6011 | 5872 | 50,000 | 960 | 12.308746 | 26.525200 | 0.256432 | 0.552608 |
| 7001 | 6797 | 50,000 | 960 | 16.276028 | 35.425700 | 0.339084 | 0.738035 |
| 8011 | 7995 | 50,000 | 960 | 20.898027 | 44.541500 | 0.435376 | 0.927948 |
| 10267 | 10232 | 10,000 | 480 | 3.298233 | 7.962240 | 0.687132 | 1.658800 |
| 12511 | 12285 | 10,000 | 480 | 4.804200 | 12.262400 | 1.000875 | 2.554667 |
| 14401 | 14328 | 10,000 | 480 | 6.415296 | 13.484000 | 1.336520 | 2.809167 |
| 16319 | 16272 | 10,000 | 480 | 8.183239 | 16.921700 | 1.704841 | 3.525354 |

两模型 13 个实测批次的计时之和分别为 **152.767714 秒（Edwards 主循环）**、**341.763300 秒（Montgomery 全局）**，只是不同 B1/批量的事件时间求和。各输入折算至 B1=1e6 后的一曲线成本之和分别为 **6.194114**、**13.775634 秒**。

### GPU 型号与 CPU 等效核心数

![RTX 4070 Ti 等效 CPU 核心数，13 个共同输入和两种曲线的宽位 NTT，对数坐标](attachments/stage1-edwards-mont0-rtx4070ti-cpu-cores-log.png)

![RTX 4070 Ti 等效 CPU 核心数，13 个共同输入和两种曲线的宽位 NTT，线性坐标](attachments/stage1-edwards-mont0-rtx4070ti-cpu-cores-linear.png)

按梅森指数及曲线族配对。每档从 RTX 4070 Ti 的 ECM-ELF CGBN 和 NTT 实测版本中取最短的折算主循环时间，有重复样本时先取该配置的批次中位数。Edwards 候选包括 0.76.9 生产矩阵、历史矩阵及 0.82.1 的 type0／type1／type13／type20 专项实测。Montgomery PARAM0 使用该曲线族自己的实测矩阵。CGBN 计算余因子，NTT 计算完整梅森数。横轴在 13 个共同输入处标注余因子位宽，在 7 个宽位实测点标注完整梅森模数位宽。各曲线使用对应的 Prime95 4.0 GHz 单核中位数，等效核数为 `CPU 秒／曲线 ÷ 最快 GPU 秒／曲线`，两项均折算到 B1=100 万。误差线取三个 CPU 样本的最小值和最大值，GPU 时间固定为所选值。[0.82.1 样本与计时](#rtx-4070-ti-按-ntt-类型比较) · [Prime95 样本与计时](#prime95-单核基准与-b1-外推)

竖虚线标出相邻实测点之间的 CGBN／NTT 切换，两条曲线在同一处切换时用灰色。13 个共同输入中，Edwards 在 M10267、M12511、M14401 和 M16319 选 NTT type20，其余 9 档选 CGBN。Montgomery PARAM0 在 M12511 和 M16319 选 NTT，其余 11 档选 CGBN。图中以洋红色空心圆标出 type20 领先的点。

13 个输入各占相同曲线数时，左图用 CPU 耗时之和除以 GPU 耗时之和，得到 **Edwards 26.69 核**和 **Montgomery PARAM0 16.35 核**。逐输入范围分别为 16.54–699.19 核和 8.99–464.93 核。Edwards 在 10–16K 位的 4 个配对样本中折合 **19.82–26.89 核**。

两条曲线各接续 32,749–262,139 位的 **7 个宽位 NTT 实测点**。Edwards 折合 **11.11–18.31 个 Prime95 单核**，其中 M32749 由 0.82.1 type20 测得 **18.31 核**，M262139 由 0.76.9 测得 **12.05 核**。Montgomery PARAM0 的最快样本来自 0.62.4 或 0.63.17，折合 **10.08–14.35 核**，M262139 为 **10.74 核**。

逐档所选版本、后端、NTT 专项类型及折算耗时见 `selected.csv`。可从仓库根目录重绘。[Edwards 主图数据](../../data/figures/stage1_dual_production_20261128/comparison.csv) · [Edwards NTT 类型矩阵](../../data/figures/stage1_4070ti_ntt_types/comparison.csv) · [Montgomery 主图数据](../../data/figures/stage1_prime95_mont_wide_20261117/mont0/comparison.csv) · [图表逐档结果](../../data/figures/stage1_equivalent_cores_20261204/selected.csv) · [绘图脚本](../../tools/bench/plot_stage1_equivalent_cores.py)

```powershell
python tools/bench/stage1/plot_ntt_types.py --matrix data/stage1/ntt_rtx4070ti_0.82.1_types
python tools/bench/plot_stage1_equivalent_cores.py `
  --comparison-root data/figures/stage1_prime95_mont_wide_20261117 `
  --edwards-comparison data/figures/stage1_dual_production_20261128/comparison.csv `
  --edwards-ntt-types data/figures/stage1_4070ti_ntt_types/comparison.csv `
  --output data/figures/stage1_equivalent_cores_20261204 `
  --attachments docs/performance/attachments
```

### 证据与复现

Edwards 来源为 `tools/benchmarks/stage1/screen_e.log`，Montgomery 为 `screen_m1.log`。后者开头附带同一批旧 Edwards 记录，**只提取后半部 0.52.2 的 13 个 PARAM0 任务**，不重复计数。26 个 GPU 样本均有完整批次 save 和结果发布；Edwards 的队列中断发生于第 13 批发布之后，Montgomery 记录完成 13 个任务。页眉的全局 `param3` 默认值不代替各任务的曲线选择，实际以 typed save、`queue_save` 及原生 GPU 输出核对。

| 数据 | 原始快照、参考快照与设备枚举 | 逐项汇总、来源行号与 CSV |
| --- | --- | --- |
| Edwards 0.52.0 | `data/experiments/stage1_gpu_0_52_0_20261024/ed_4070ti_01/` | `data/benchmarks/stage1_gpu_0_52_0_20261024/ed_4070ti_01/` |
| Montgomery 0.52.2 | `data/experiments/stage1_gpu_0_52_2_20261024/mont0_4070ti_02/` | `data/benchmarks/stage1_gpu_0_52_2_20261024/mont0_4070ti_02/` |

每个汇总目录包含 `summary.json` 和 `comparison.csv`。这两轮基准的计时对比图 PNG/SVG 位于 `data/figures/stage1_gpu_0_52_2_20261024/mont0_4070ti_02/`。核对范围为因子整除、输入身份、容器/进位余量、TPI/批量、计时及完成记录。

[analyze_stage1_gpu.py](../../tools/bench/analyze_stage1_gpu.py) 不启动 GPU 计算。Edwards 复算可使用默认 `screen_e.log` 与旧 CPU 汇总；新增 Montgomery 和两模型对比图从仓库根目录运行：

```powershell
python tools/bench/analyze_stage1_gpu.py --model mont0 `
  --log tools/benchmarks/stage1/screen_m1.log `
  --cpu data/benchmarks/stage1_prime95_mont_20261024/summary.json `
  --device-map data/experiments/stage1_gpu_0_52_0_20261024/ed_4070ti_01/device-map.csv `
  --sm-count 60 `
  --evidence data/experiments/stage1_gpu_0_52_2_20261024/mont0_4070ti_02 `
  --output data/benchmarks/stage1_gpu_0_52_2_20261024/mont0_4070ti_02 `
  --figures data/figures/stage1_gpu_0_52_2_20261024/mont0_4070ti_02 `
  --compare data/benchmarks/stage1_gpu_0_52_0_20261024/ed_4070ti_01/summary.json
```

**待验证**：Montgomery 独立主循环计时、4060 Laptop 全范围测量、隔离运行的重复样本及运行时 GPU 工况。保留当前计时实现，本次仅分析现有日志。

## Prime95 单核基准与 B1 外推

历史 13 档的两类曲线均为 B1=1,000,000、4.0 GHz 单核，每输入 3 个有效计时。日志将 worker 绑定到逻辑 CPU 1，并报告 AMD Zen 架构。精确 CPU 型号、Prime95 版本及 CPU 功耗未记录。Montgomery 是日志中的曲线构造名称，Suyama sigma 与 PARAM0 的对应参照 Prime95 `ecm.cpp:4960–4961,7359`。

Edwards 的 M4001 使用补测 curve 2、3、4，按用户指定排除 curve 1 的 **4.995 秒**预热；原日志中该输入直接恢复 Stage2，没有 Stage1 计时。其余 12 组保留全部三次完成计时，合计 **39 个有效样本、1 个排除预热**。Montgomery 全部 13×3=**39 个有效样本**，不额外丢弃 curve 1。任务完成行中的曲线总数不代替实测样本数。

下表单位为秒/曲线，取原生 Stage1 中位数和实测 min…max；两类曲线的 FFT 档位逐输入一致。其曲线 sigma 不同，不宣称同一条曲线的端点配对。

| M 指数 | 原任务余因子 bits | Stage1 FFT | Ed 中位数 | Ed min…max | Mont 中位数 | Mont min…max |
| ---: | ---: | --- | ---: | --- | ---: | --- |
| 503 | 318 | FMA3 / 32 | 2.164 | 2.089…2.540 | 2.490 | 2.457…2.814 |
| 1009 | 383 | AVX-512 / 128 | 3.481 | 3.480…3.483 | 3.516 | 3.418…3.524 |
| 2003 | 1939 | AVX-512 / 128 | 3.323 | 3.265…3.548 | 3.266 | 3.265…3.288 |
| 3001 | 2726 | AVX-512 / 256 | 4.878 | 4.873…5.062 | 5.651 | 4.863…5.774 |
| 4001 | 3600 | AVX-512 / 256 | 4.474 | 4.405…4.496 | 5.603 | 5.581…5.629 |
| 5003 | 4667 | AVX-512 / 256 | 4.777 | 4.743…4.988 | 5.416 | 5.210…5.504 |
| 6011 | 5872 | AVX-512 / 384 | 5.929 | 5.841…6.278 | 7.253 | 7.253…7.326 |
| 7001 | 6797 | AVX-512 / 384 | 5.971 | 5.918…6.299 | 7.311 | 7.233…7.629 |
| 8011 | 7995 | AVX-512 / 384 | 5.921 | 5.887…5.945 | 7.315 | 7.267…7.421 |
| 10267 | 10232 | AVX-512 / 512 | 7.279 | 7.223…7.562 | 8.856 | 8.842…9.006 |
| 12511 | 12285 | AVX-512 / 640 | 10.146 | 9.346…10.223 | 11.175 | 11.160…11.226 |
| 14401 | 14328 | AVX-512 / 768 | 10.846 | 10.774…11.646 | 12.980 | 12.720…13.003 |
| 16319 | 16272 | AVX-512 / 768 | 11.649 | 10.870…12.115 | 12.949 | 12.742…14.178 |

两组成本随 FFT 档位呈分段变化，不拟合成严格按位宽递增的曲线。Edwards M503 的 max/min−1 为 21.6%，Montgomery M3001 约为 18.7%，均保留原始离散。13 个输入的 CPU 中位数之和为 Edwards **80.838 秒**、Montgomery **93.781 秒**，只描述本次组合，不能排除不同运行时段与并发负载的影响。

B1 按用户指定的线性关系外推，**不是对应 B1 的重新实测，也不是多 B1 拟合**：

\[
T_{\rm CPU}(B_1)=T_{\rm CPU}(10^6)\frac{B_1}{10^6}.
\]

B1=11e6/44e6 分别乘以 11/44；例如 M16319 的 Edwards 为 **128.139/512.556 秒**，Montgomery 为 **142.439/569.756 秒**。完整 13 输入的两档外推均保存在各自 `summary.csv`、`summary.json`；这里只沿 B1 外推，不跨位宽插值，也不按频率修正其他历史 GPU/CPU 样本。

| 曲线 | 原始输入（`tools/benchmarks/prime95/`） | 原始快照 | 统计与外推 |
| --- | --- | --- | --- |
| Edwards | `screen_stage1_1e6.log`、`补充4001移动到原文件忽略curve1预热.log` | `data/experiments/stage1_prime95_20261024/` | `data/benchmarks/stage1_prime95_20261024/` |
| Montgomery | `screen_stage1_mont_1e6.log` | `data/experiments/stage1_prime95_mont_20261024/` | `data/benchmarks/stage1_prime95_mont_20261024/` |

计时读取原生 `Stage 1 complete ... Total time`，排除 Stage2 初始化、主循环及 GCD，也不是整进程墙钟。Prime95 参考源码 `ecm.cpp:7420,7682` 显示其 Stage1 范围覆盖指数/字典处理、主循环、末点检查及向 Montgomery 的转换，曲线初始构造在前。日志显示后续 Stage2 会自动扩大 B2，相关时间不加入本表。

### Edwards 与 Montgomery 扩展矩阵

2026-11-12 的 `tools/benchmarks/prime95/screen_ed_matrix.log` 为 Edwards 提供 16 个新指数、48 次有效计时。2026-11-17 的 `tools/benchmarks/prime95/screen_mont_matrix.log` 为 Montgomery 提供 15 个新指数、45 次有效计时，M61 缺少实测。两份日志均为单 worker 绑定逻辑 CPU 1，沿用 4.0 GHz 单核工况。工作行均为 B2=B1。计时取 `Stage 1 complete`，截止在日志单列的 Stage1 GCD 之前。版本和功耗未记入日志。每个指数按不同 sigma 取三次计时，分别乘 `1000000 / B1` 后用中位数和最小／最大值绘图。两份日志报告的 6 次 Edwards 和 5 次 Montgomery 因子均整除对应梅森数。

| 指数 | B1 | Stage1 FFT | Edwards 实测／折算秒每条 | Montgomery 实测／折算秒每条 |
|---:|---:|---|---:|---:|
| 61 | 5,000,000 | Barrett FMA3／32 | 20.062／4.012 | — |
| 127 | 5,000,000 | Barrett FMA3／32 | 22.629／4.526 | 31.490／6.298 |
| 251 | 5,000,000 | Barrett FMA3／32 | 28.340／5.668 | 34.171／6.834 |
| 521 | 3,000,000 | FMA3／32 | 5.500／1.833 | 8.873／2.958 |
| 1279 | 3,000,000 | AVX-512／128 | 7.908／2.636 | 12.594／4.198 |
| 2539 | 3,000,000 | AVX-512／128 | 7.713／2.571 | 12.698／4.233 |
| 4003 | 2,000,000 | AVX-512／256 | 7.598／3.799 | 15.313／7.657 |
| 8191 | 1,500,000 | AVX-512／384 | 7.888／5.259 | 13.607／9.071 |
| 16001 | 1,000,000 | AVX-512／768 | 9.623／9.623 | 13.922／13.922 |
| 32749 | 400,000 | AVX-512／1536 | 7.908／19.770 | 11.020／27.550 |
| 58631 | 200,000 | AVX-512／3072 | 8.606／43.030 | 12.464／62.320 |
| 65521 | 200,000 | AVX-512／3072 | 8.698／43.490 | 12.683／63.415 |
| 106501 | 100,000 | AVX-512／5120 | 7.586／75.860 | 10.392／103.920 |
| 131071 | 75,000 | AVX-512／7168 | 8.353／111.373 | 10.625／141.667 |
| 225287 | 50,000 | AVX-512／10752 | 9.528／190.560 | 12.237／244.740 |
| 262139 | 50,000 | AVX-512／12800 | 11.108／222.160 | 14.959／299.180 |

两张主图分别将这 16 和 15 个补测点合并到原来的 13 档。合并后的 CSV 在 `data/figures/stage1_prime95_mont_wide_20261117/{ed,mont0}/comparison.csv`。绘图入口通过 `--prime95-stage1 WORKTODO SCREEN_LOG` 读入补测，Montgomery 另传 `--prime95-stage1-missing 61` 以允许 M61 缺测。见 [补测工作行与工况](../../tools/benchmarks/prime95/README.md#stage1-主图补测矩阵)。

复算入口为 [analyze_prime95_stage1.py](../../tools/bench/analyze_prime95_stage1.py)，Edwards 保持原补测及预热排除参数；Montgomery 使用 `--curve-type Montgomery`，指定各自输出目录以保留独立证据：

```powershell
python tools/bench/analyze_prime95_stage1.py --cpu-ghz 4.0 `
  --log tools/benchmarks/prime95/screen_stage1_mont_1e6.log `
  --curve-type Montgomery `
  --evidence-dir data/experiments/stage1_prime95_mont_20261024 `
  --output data/benchmarks/stage1_prime95_mont_20261024 `
  --figures data/figures/stage1_prime95_mont_20261024
```

### 匹配 GPU 工作行

[prepare_stage1_gpu_matrix.py](../../tools/bench/prepare_stage1_gpu_matrix.py) 为每张卡生成两类曲线、每条件一次的 `ECMSTAGE1=` 工作行，保存点前缀 `e_` / `m0_` 选择构造，文件名末尾提供 B1；B2=B1、skip_curves=0，不自动续算 Stage2。分别按实际余因子位宽与设备元数据的进位余量选择最小可用容器，Edwards/Montgomery 为 1/6 bits，不共用容器结果。

TPB128，批量 `C=2×SM数×(TPB/TPI)`：4070 Ti（60 SM）为 3840/1920/960/480，4060 Laptop（24 SM）为 1536/768/384/192，分别对应 TPI4/8/16/32。独立配置、工作行及生成计划位于 `data/experiments/stage1_gpu_tpi_2blocks_sm_20261024/{rtx4070ti,rtx4060_laptop}/`；当前 GPU 测量覆盖与计时限制以[本页完整矩阵](#rtx4070-ti-全范围-stage1-对比)为准。生成只查询程序/设备元数据，不启动 ECM 计算；原始日志与结果不进入公共 Git。

## CPU Stage1 算术对照

### CPU simd_ibdwt 20K 单核基准

在 Ryzen AI 9 HX 370（Windows，单核绑定逻辑 CPU 7）的 35 档 `< 20K` 位完整梅森数 Edwards 基准中，**`simd_ibdwt`（AVX-512，8 曲线/批）纯主循环吞吐在全部 35/35 档全面领先同核 `gwnum` 31.6（全表 1.05×–116.42×，中位数 2.57×；其中 `M10267–M19937` 区间全部领先 1.05×–1.59×，中位数 1.35×），并在 `M503`、`M919` 及 `M1279–M19937` 全面领先同核 `ifma`（1.19×–11.32×，中位数 3.42×）**。同核 `simd_ibdwt` AVX2+FMA（4 曲线/批）耗时为 AVX-512 的 1.13×–1.67×（中位数 1.25×），并在 **33/35 档**快于同核 AVX-512 `gwnum`（仅 `M16001` 与 `M16319` 慢于 `gwnum` 约 9%–12%）。

叠加 IEEE-754 FMA `MAGIC` 偏置进位链、打包 `NormTap` 参数流、零溢出 `fft16`/`radix7`/`radix9`、`ed_madd` $Z_3=Z^2-C^2$ 融合与 BPW 上限校准（`23.18 - 0.25·log2(N)`）后，相对前期 `0.103.0` 细档基线在 `< 20K` 区间再获 **7%–37%** 吞吐提升（如 `M2003` `1.1557→0.7248s`、`M4001` `2.2095→1.6090s`、`M6011` `3.2137→2.5548s`、`M8011` `5.2378→3.6496s`、`M10267` `6.0993→5.0755s`、`M11987` `7.9737→5.7687s`、`M17807` `12.0927→9.7084s`、`M19937` `12.1363→11.0971s`）。

![CPU Edwards 20K 单核 simd_ibdwt、IFMA、GWNUM、GMP 标量与 Prime95／GPU NTT 参考对比，对数坐标](attachments/stage1-ed-cpu-simd-ibdwt-20k-log.png)

![CPU Edwards 20K 单核相同数据的线性坐标对比（纵轴放大至 0–20 秒每曲线）](attachments/stage1-ed-cpu-simd-ibdwt-20k-linear.png)

#### 适用范围与边界

- **实现范围**：仅覆盖无扭曲 Edwards（$a=+1$）Stage 1，支持 13–65536 位的完整梅森数及经验证梅森余因子（$p\le \lfloor 1.5\cdot\mathrm{bitlen}(N)\rfloor$）；需 AVX2+FMA（4 曲线/批）或 AVX-512F/DQ（8 曲线/批）。长度表采用平滑实长度 $N=2m\cdot 2^a$（$m\in\{1,3\}$ 取 $2^a\ge 4$，$m\in\{5,7,9\}$ 取 $2^a\ge 16$；$m\ge 5$ 且 $2^a<16$ 时列开销高于相邻 2 的幂长度，因此排除），运行期舍入误差越界（$\ge 0.25$）时自动升档重试。架构与 `auto` 路由规则见 [Stage1 架构](../architecture/STAGE1.md#cpu-模算术与点运算)。
- **路由验证**：本机核心 7 上 `ifma` 在 `M61–M521`（及刚升入 64 点 FFT 的 `M1009`）领先 `simd_ibdwt` AVX-512，`M919` 与 `M1279` 起由 `simd_ibdwt` 持续领先，与 `auto` 在支持 IFMA 处理器上 `768` 位起切入 `simd_ibdwt` 的策略一致。
- **未验证范围**：20,000–65,536 位实测吞吐、多核并行扩展（4 大核 / SMT / 混合核）、非 Zen 5 处理器（Intel / Zen 3 / Zen 4）及梅森余因子专项吞吐尚未纳入本轮矩阵。

#### 35 档主循环基准（逻辑 CPU 7，折算至 B1 = 1,000,000）

下表各列均为纯 Stage 1 主循环中位数，按活跃曲线数与 `1,000,000 / B1` 折算为秒／曲线（越低越快）。`IFMA`、`GWNUM 31.6` 与 `GMP 标量` 沿用同机核心 7 冻结对照摘要（`M10267` 超过 10240 位固定宽度上限后退回 `mpz` 二进制点乘，表值取缓存后进程墙钟）；`Prime95 4 GHz` 取自上方 Edwards 主图参考 CSV（无样本档位记 `—`）。同档 `simd_ibdwt` 进程端到端墙钟（含曲线构造、字典与存档）另保存在实验 CSV，不与主循环耗时相加。

| 指数 | FFT | w | simd_ibdwt AVX-512 | simd_ibdwt AVX2 | IFMA | GWNUM 31.6 | GMP 标量 | Prime95 4 GHz | 512 vs GWNUM | 512 vs IFMA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M61 | 8 | 10 | 0.0659 | 0.0994 | 0.0336 | 7.6759 | 0.2669 | 4.0124 | 116.42× | 0.51× |
| M107 | 8 | 10 | 0.0632 | 0.0952 | 0.0505 | 6.7481 | 0.2469 | — | 106.79× | 0.80× |
| M127 | 8 | 10 | 0.0633 | 0.0987 | 0.0483 | 6.0311 | 0.2429 | 4.5258 | 95.22× | 0.76× |
| M233 | 16 | 10 | 0.1046 | 0.1537 | 0.0732 | 7.5818 | 0.3947 | — | 72.47× | 0.70× |
| M251 | 16 | 10 | 0.1032 | 0.1499 | 0.0712 | 6.3136 | 0.4070 | 5.6680 | 61.16× | 0.69× |
| M461 | 24 | 10 | 0.1670 | 0.2588 | 0.1556 | 1.8986 | 0.7562 | — | 11.37× | 0.93× |
| M503 | 24 | 10 | 0.1641 | 0.2740 | 0.1848 | 2.0301 | 0.7126 | 2.1640 | 12.37× | 1.13× |
| M521 | 32 | 10 | 0.2093 | 0.2622 | 0.1949 | 1.9368 | 0.8605 | 1.8333 | 9.25× | 0.93× |
| M919 | 48 | 10 | 0.3300 | 0.4872 | 0.3911 | 3.3554 | 1.6030 | — | 10.17× | 1.19× |
| M1009 | 64 | 10 | 0.4683 | 0.6176 | 0.4413 | 3.0663 | 1.9798 | 3.4810 | 6.55× | 0.94× |
| M1279 | 64 | 10 | 0.4718 | 0.6125 | 0.6222 | 2.7357 | 2.6148 | 2.6360 | 5.80× | 1.32× |
| M1789 | 96 | 10 | 0.7312 | 0.8610 | 1.0450 | 2.8031 | 3.9684 | — | 3.83× | 1.43× |
| M2003 | 96 | 10 | 0.7248 | 0.8712 | 1.2898 | 3.2502 | 5.3654 | 3.3230 | 4.48× | 1.78× |
| M2539 | 128 | 10 | 1.0339 | 1.1636 | 1.9206 | 3.2833 | 7.5084 | 2.5710 | 3.18× | 1.86× |
| M3001 | 160 | 10 | 1.3492 | 1.6376 | 2.5281 | 4.4224 | 9.2234 | 4.8780 | 3.28× | 1.87× |
| M3391 | 192 | 10 | 1.6265 | 2.1525 | 3.4713 | 4.4165 | 11.4518 | — | 2.72× | 2.13× |
| M4001 | 192 | 10 | 1.6090 | 2.1415 | 4.5107 | 4.3675 | 15.2414 | 4.4740 | 2.71× | 2.80× |
| M4003 | 192 | 10 | 1.6153 | 2.1503 | 4.0781 | 4.1536 | 16.3198 | 3.7990 | 2.57× | 2.52× |
| M5003 | 256 | 10 | 2.2473 | 2.8148 | 6.3026 | 4.1420 | 22.7795 | 4.7770 | 1.84× | 2.80× |
| M6011 | 288 | 10 | 2.5548 | 3.2099 | 8.9921 | 5.8785 | 29.8657 | 5.9290 | 2.30× | 3.52× |
| M6653 | 320 | 10 | 2.9665 | 4.0393 | 11.0483 | 5.8246 | 33.1605 | — | 1.96× | 3.72× |
| M7001 | 384 | 9 | 3.6333 | 4.2224 | 10.4697 | 5.8480 | 41.2191 | 5.9710 | 1.61× | 2.88× |
| M8011 | 384 | 9 | 3.6496 | 4.1662 | 15.0074 | 5.9550 | 44.7833 | 5.9210 | 1.63× | 4.11× |
| M8191 | 448 | 9 | 4.4197 | 5.5731 | 13.5170 | 5.8617 | 46.5936 | 5.2587 | 1.33× | 3.06× |
| M9239 | 448 | 9 | 4.4143 | 5.5337 | 16.9205 | 7.3333 | 59.3789 | — | 1.66× | 3.83× |
| M9689 | 512 | 9 | 5.0915 | 5.7829 | 16.9109 | 7.3122 | 63.9534 | — | 1.44× | 3.32× |
| M10267 | 512 | 9 | 5.0755 | 5.9392 | 20.2954 | 7.0637 | 553.2510 | 7.2790 | 1.39× | 4.00× |
| M11987 | 576 | 9 | 5.7687 | 7.5130 | 26.9696 | 9.1982 | — | — | 1.59× | 4.68× |
| M12511 | 640 | 9 | 6.6309 | 8.0678 | 26.4648 | 8.9320 | — | 10.1460 | 1.35× | 3.99× |
| M14401 | 768 | 8 | 8.2935 | 9.7636 | 33.6034 | 10.4317 | — | 10.8460 | 1.26× | 4.05× |
| M16001 | 896 | 8 | 9.7405 | 11.5684 | 39.8471 | 10.5954 | — | 9.6230 | 1.09× | 4.09× |
| M16319 | 896 | 8 | 9.7839 | 11.6031 | 41.4612 | 10.3123 | — | 11.6490 | 1.05× | 4.24× |
| M17807 | 896 | 8 | 9.7084 | 11.6306 | 69.6271 | 13.4548 | — | — | 1.39× | 7.17× |
| M18959 | 1024 | 8 | 11.0412 | 13.1863 | 79.0301 | 13.2749 | — | — | 1.20× | 7.16× |
| M19937 | 1024 | 8 | 11.0971 | 13.0402 | 125.5823 | 16.3119 | — | — | 1.47× | 11.32× |

#### 条件、计时口径与复现

- **环境与构建**：Windows x64、AMD Ryzen AI 9 HX 370（默认功耗与频率管理，未独立采样瞬时频率与功耗），单 worker 绑定逻辑 CPU 7（`--cpu-threads 1 --affinity 7`）。本机 CPU Release 构建（ECM-ELF `0.105.0` 开发工作区，MSVC 14.51，GMP 6.3.0 Zen3），`ecm.exe` SHA-256 前缀 `15fc9ffe423e`；同机对照组 `ifma`、`gwnum`（`gwnum.dll` SHA-256 前缀 `d1433199482e`）与 `scalar` 来自冻结目录 `data/experiments/stage1_cpu_simd_ibdwt_20k_core7/`（`ecm.exe` SHA-256 前缀 `f9868284f57e`）。
- **采样点与样本数**：覆盖 Edwards 主图 `Prime95`、`NTT 0.76.9` 与 `0.82.1_types` 在 20,000 位以下的全部 35 个完整梅森指数（`M61–M19937`）。每档每后端起跑 2 个独立进程（`sigma = 20260922`、`20261922`；若建表命中极小因子则递增 1000 重试以保持完整批次测量），关闭周期检查点（`--ckpt 0`），按位宽使用阶梯 $B_1$ 使单批主循环落在约 1–3 秒区间；折线取中位数，阴影为两次样本的最小至最大值。两轮相对偏差中位数：`simd_ibdwt` AVX-512 为 **1.07%**、AVX2 为 **0.93%**；对照组 `gwnum` 为 2.67%、`ifma` 为 3.45%、`scalar` 为 6.75%。
- **计时边界**：`simd_ibdwt`、`ifma` 与 `scalar`（$\le 10240$ 位）通过 `ECM_EDWARDS_NAF_TIMING=1` 采集纯标量乘主循环时间（`cpu_loop_seconds`），`gwnum` 采集日志中的纯主循环 `cpu_stage1_loop` `worker_seconds`；曲线构造、指数与 NAF 准备、字典构建、最终投影 GCD 及存档均排除在主循环外。完整进程端到端墙钟（预热隔离缓存后）单独记录于原始 JSON 与 CSV，不与主循环耗时叠加。
- **证据与脚本**：优化后原始摘要与合并矩阵见 `data/experiments/stage1_cpu_simd_ibdwt_20k_core7_w3/`（`summary.json`、`summary_combined.json`、`matrix_20k_core7.csv`），AMD uProf TBP 热点剖析与单点 `cyc/FFT` 对照见 `data/experiments/ibdwt_opt/`，图表与绘图 CSV 见 `data/figures/stage1_cpu_simd_ibdwt_20k/`。[基准采集脚本](../../tools/bench/stage1/bench_cpu_simd_ibdwt_20k.py) · [绘图脚本](../../tools/bench/stage1/plot_cpu_simd_ibdwt_20k.py)

```powershell
python -B tools/bench/stage1/bench_cpu_simd_ibdwt_20k.py --exe build_local/cpu/bin/ecm.exe --affinity 7 `
  --backends simd_ibdwt_avx512 simd_ibdwt_avx2 `
  --output data/experiments/stage1_cpu_simd_ibdwt_20k_core7_w3
python -B tools/bench/stage1/plot_cpu_simd_ibdwt_20k.py `
  --summary data/experiments/stage1_cpu_simd_ibdwt_20k_core7_w3/summary_combined.json `
  --output data/figures/stage1_cpu_simd_ibdwt_20k
```

### CPU Stage1 后端交叉点与 auto 选型实测（61–65,521 位）

在 Ryzen AI 9 HX 370（Windows x64，单核绑定逻辑 CPU 7）上完成全后端（`simd_ibdwt` AVX-512 / AVX2、`gwnum` AVX-512 / AVX2 / SSE2、`ifma` / `ifma_prac`、`scalar`）跨曲线（Edwards / Montgomery）与跨模数（完整梅森 / 通用奇模数）实测，并叠加 `simd_ibdwt` 三轮内核与字宽优化，结论如下：

- **`simd_ibdwt` 三轮优化收益**：通过 IEEE-754 FMA `MAGIC` 偏置进位链、消除 `radix7`/`radix9` 栈缓冲与 `fft16` ZMM 溢出、打包 `NormTap` 参数流、`ed_madd` 改写 $Z_3=Z^2-C^2$ 与 BPW 校准（`23.18 - 0.25·log2(N)`），同核热态 `cyc/FFT`（`QueryThreadCycleTime`）在 `M14401–M65521` 相对 `0.105.0` 基线下降 **19%–27%**（AVX-512）与 **33%–62%**（AVX2）。优化后 `simd_ibdwt` AVX-512 在 `M919` 及 `M1279–M52069`（除 `M32749`）全面快于同核 `gwnum` AVX-512（最高 **5.7×**，`M10267–M52069` 领先 **1.05×–1.41×**），`simd_ibdwt` AVX2 亦在 `M61–M52069`（除 `M32749`）全面快于 `gwnum` AVX2。
- **从 `auto` 移除无优势区间**：
  - `gwnum` 在有 `gwnum.dll` 时纳入 `auto`：AVX2/AVX-512 上从 **1,792 位**起单曲线即全面超越 `scalar`（1.3×–6×），SSE2 上从 **2,048–3,584 位**起超越 `scalar`，高宽 `scalar` 从 `auto` 移除。
  - `ifma` 在有 `gwnum.dll` 时仅保留于 **Edwards 梅森 `< 768` 位**、**Montgomery 梅森 `< 3,584` 位** 与 **通用奇模数 `< 5,120` 位**；其以上区间被 `simd_ibdwt` 或 `gwnum` 全面超越（最高 7.4×–11×），已从 `auto` 移除（显式 `--impl simd` 保留）。
  - 小批量阈值从旧版 Edwards 8 曲线下调为按实测总耗时选优（`< 1,792` 位 3 曲线切入 SIMD/IBDWT；有 `gwnum` 时 1–2 / 1–5 曲线小批直走单曲线 `gwnum`）。

![CPU Stage1 全后端交叉点矩阵（Edwards 与 Montgomery、梅森与通用模数，含 auto 切换阈值标注）](attachments/stage1-cpu-crossover-all-suites.png)

![CPU Stage1 Edwards 完整梅森数 61–65,521 位优化后全后端对数对比](attachments/stage1-cpu-crossover-ed-mersenne-log.png)

#### simd_ibdwt 热态 `cyc/FFT` 优化对照（逻辑 CPU 7，含建表短链探针）

以下为独立探针 `ibdwt_prof_driver.exe` 在逻辑 CPU 7 实测的 `QueryThreadCycleTime` 周期/FFT 与折算吞吐（`M521–M1279` $B_1=50000$，`M5003–M7001` $B_1=20000$，`M10267` $B_1=15000$，`M14401–M23209` $B_1=10000$，`M32749–M65521` $B_1=5000$）：

| 指数 | 优化后 FFT (m) | AVX-512 cyc/FFT | AVX-512 s/c@1e6 | AVX2 cyc/FFT | AVX2 s/c@1e6 | maxerr |
|---:|---|---:|---:|---:|---:|---:|
| M521 | 32 (m=1) | 151.4 | 0.210 | 104.6 | 0.293 | 0.00002 |
| M1279 | 64 (m=1) | 348.8 | 0.494 | 221.6 | 0.615 | 0.00708 |
| M5003 | 256 (m=1) | 1700.9 | 2.358 | 1043.6 | 2.893 | 0.00977 |
| M6011 | 288 (m=9) | 1901.9 | 2.666 | 1120.1 | 3.134 | 0.07812 |
| M10267 | 512 (m=1) | 3658.2 | 5.191 | 2109.2 | 5.976 | 0.03125 |
| M14401 | 768 (m=3) | 5844.2 | 8.289 | 3536.1 | 10.026 | 0.00684 |
| M16319 | 896 (m=7) | 6902.4 | 9.783 | 4166.2 | 11.807 | 0.00391 |
| M19937 | 1024 (m=1) | 7885.2 | 11.172 | 4749.7 | 13.477 | 0.02734 |
| M23209 | 1152 (m=9) | 8972.6 | 12.722 | 5399.7 | 15.303 | 0.06250 |
| M32749 | 1792 (m=7) | 15627.2 | 22.120 | 9351.8 | 26.503 | 0.00586 |
| M44497 | 2304 (m=9) | 20856.2 | 29.537 | 12160.7 | 34.439 | 0.02734 |
| M52069 | 2560 (m=5) | 23530.6 | 33.326 | 13538.6 | 38.358 | 0.12695 |
| M65521 | 3584 (m=7) | 34438.8 | 48.852 | 20278.8 | 57.444 | 0.00928 |

#### 跨曲线、跨模数与跨 ISA 交叉点汇总（逻辑 CPU 7，秒／曲线 @ B1 = 1,000,000）

- **Edwards 完整梅森（`61–65,521` 位，优化后 2 轮中位数）**：`M10267` 以上连续跑测进入笔记本持续热节流态，同档 `ibdwt` 与 `gwnum` 背靠背同温态采集，比值可横向对照（未节流绝对耗时见上表探针）。

| 位宽 | ibdwt AVX-512 | ibdwt AVX2 | gwnum AVX-512 | gwnum AVX2 | gwnum SSE2 | IFMA | GMP 标量 | AVX-512 满批最优 | AVX2 满批最优 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 127 | 0.0636 | 0.1030 | 4.7005 | 4.6849 | — | **0.0438** | 0.1723 | `ifma` | `simd_ibdwt` |
| 521 | 0.2218 | 0.2859 | 1.7417 | 1.7997 | 2.2040 | **0.1908** | 0.5129 | `ifma` | `simd_ibdwt` |
| 919 | **0.3257** | 0.4727 | 2.8981 | 1.8340 | — | 0.3612 | 1.0207 | `simd_ibdwt` | `simd_ibdwt` |
| 1279 | **0.4670** | 0.6062 | 2.6432 | 1.8517 | 3.1156 | 0.5892 | 1.5918 | `simd_ibdwt` | `simd_ibdwt` |
| 2003 | **0.7204** | 0.8567 | 2.5803 | 1.8888 | 4.0830 | 1.1969 | 3.3168 | `simd_ibdwt` | `simd_ibdwt` |
| 4001 | **1.6005** | 2.1315 | 3.9265 | 3.4158 | 7.4932 | 3.8834 | 10.1133 | `simd_ibdwt` | `simd_ibdwt` |
| 5003 | **2.2212** | 2.7795 | 3.9212 | 4.1921 | — | 5.5332 | 15.0739 | `simd_ibdwt` | `simd_ibdwt` |
| 8191 | **4.3683** | 5.5863 | 5.5636 | 6.2337 | 13.8093 | 12.3698 | 31.1453 | `simd_ibdwt` | `simd_ibdwt` |
| 10267 | **6.2699** | 8.4875 | 8.8219 | 10.2248 | — | 24.2081 | — | `simd_ibdwt` | `simd_ibdwt` |
| 16319 | **12.6083** | 16.5567 | 13.0698 | 16.7571 | 39.7503 | 50.2323 | — | `simd_ibdwt` | `simd_ibdwt` |
| 19937 | **14.1436** | 16.0957 | 15.3651 | 20.3100 | — | 103.1664 | — | `simd_ibdwt` | `simd_ibdwt` |
| 23209 | **15.7183** | 20.1942 | 19.4080 | 28.1959 | — | — | — | `simd_ibdwt` | `simd_ibdwt` |
| 32749 | 28.2137 | 37.2990 | **25.4289** | **35.4546** | 80.4152 | — | — | `gwnum` (FFT 1536 vs 1792) | `gwnum` |
| 44497 | **38.6165** | 50.1447 | 40.5958 | 59.3247 | — | — | — | `simd_ibdwt` | `simd_ibdwt` |
| 52069 | **42.9457** | 53.6945 | 52.2967 | 66.4557 | — | — | — | `simd_ibdwt` | `simd_ibdwt` |
| 65521 | 62.0692 | 80.5954 | **54.9460** | **75.6058** | 210.4809 | — | — | `gwnum` (FFT 3072 vs 3584) | `gwnum` |

- **Edwards 通用奇模数 / Montgomery 梅森与通用（代表交叉位宽）**：

| 套件 | 位宽 | IFMA (8 路) | gwnum AVX-512 | gwnum AVX2 | gwnum SSE2 | GMP 标量 | 实测交叉点（`auto` 阈值） |
|---|---:|---:|---:|---:|---:|---:|---|
| **Edwards 通用** | 1009 | **0.864** | 10.382 | 7.128 | 11.898 | 3.917 | AVX2 `scalar↔gwnum`：`~1792b` |
| Edwards 通用 | 2003 | **2.948** | 9.898 | **8.959** | 21.543 | 10.047 | SSE2 `scalar↔gwnum`：`~3584b` |
| Edwards 通用 | 4001 | **10.088** | 15.398 | 15.377 | **31.512** | 33.809 | AVX-512 `ifma↔gwnum`：`~5120b` |
| Edwards 通用 | 6011 | 23.847 | **22.821** | 30.198 | 64.297 | 65.441 | `≥ 5120b` `gwnum` 全胜（至 32749b 达 7.4×） |
| Edwards 通用 | 16319 | 185.234 | **47.151** | 73.990 | 182.940 | — | |
| **Mont 梅森** | 1279 | **1.300** | 4.471 | 4.358 | 3.890 | 2.900 | AVX2 `scalar↔gwnum`：`~1792b` |
| Mont 梅森 | 2003 | **1.938** | 4.322 | **3.022** | 6.859 | 6.800 | SSE2 `scalar↔gwnum`：`~2048b` |
| Mont 梅森 | 3001 | **3.896** | 8.345 | 4.287 | **10.910** | 11.600 | AVX-512 `ifma↔gwnum`：`~3584b` |
| Mont 梅森 | 4001 | 7.200 | **6.263** | 5.308 | 10.609 | 19.600 | `≥ 3584b` `gwnum` 全胜（至 32749b 达 11×） |
| Mont 梅森 | 16319 | 69.375 | **15.372** | 17.852 | 42.525 | — | |
| **Mont 通用** | 1009 | **1.153** | 13.899 | 8.873 | 17.877 | 4.143 | AVX2 `scalar↔gwnum`：`~1792b` |
| Mont 通用 | 2003 | **4.722** | 11.961 | **12.425** | 25.358 | 16.857 | SSE2 `scalar↔gwnum`：`~3072b` |
| Mont 通用 | 4001 | **16.333** | 19.411 | 16.709 | **40.985** | 53.143 | AVX-512 `ifma↔gwnum`：`~5120b` |
| Mont 通用 | 6011 | 35.000 | **30.788** | 33.104 | 84.312 | 93.333 | `≥ 5120b` `gwnum` 全胜（至 16319b 达 3.9×） |
| Mont 通用 | 16319 | 200.000 | **51.519** | 77.358 | 217.529 | — | |

#### 条件与证据位置

- **环境与二进制**：Windows x64、AMD Ryzen AI 9 HX 370（默认功耗与频率管理），单 worker 绑定逻辑 CPU 7。优化后 `ed_mersenne` 矩阵使用 `build_local/cpu/bin/ecm.exe`（SHA-256 前缀 `b8e30b6aee62`）与 `gwnum.dll`（`e32c9127d23a`），2 轮独立进程中位数；其余三套件（`ed_general`、`mont_mersenne`、`mont_general`）使用同机 `build_local/bin/ecm.exe`（`64cd792bb98a`）与同份 `gwnum.dll`（`e32c9127d23a`），1 轮样本；Montgomery `scalar`/`ifma` 取缓存预热后进程主墙钟，其余取纯主循环计时。
- **未验证范围**：非 Zen 5 架构（Intel AVX-512 / AVX2、Zen 3/4）的交叉点偏移、多核并行共享 L3 缓存下的交叉点变化，以及 `> 65,536` 位大模数跨后端实测。
- **证据目录**：全套原始 JSON、采集与分析脚本位于 `data/experiments/cpu_stage1_crossover_20261227/`（优化后 `ed_mersenne` 在 `post_opt/ed_mersenne.json`）；`simd_ibdwt` 三轮 `cyc/FFT` 探针与 AMD uProf 剖析位于 `data/experiments/ibdwt_opt/`；交叉点图输出位于 `data/figures/stage1_cpu_crossover/`。[交叉点绘图脚本](../../tools/bench/stage1/plot_cpu_stage1_crossover.py)

### CPU simd_ibdwt 多核扩展与 NAF 窗口实测（1P / 4P / 4P+8E）

在 Ryzen AI 9 HX 370（4P+8E，AVX-512，8 曲线/批）上，`simd_ibdwt` 在 **4P 核实现 3.50×–3.70× 扩展，在 12 核（4P+8E）实现 6.41×–6.84× 扩展**；同时实测确认 `ibdwt_edwards_auto_window` 将单 worker `TableArena` 软上限从 16 MiB 放宽至 **64 MiB** 并引入全进程总字典 **224 MiB** 上限后，1P–4P 在 `M14401–M19937` 吃满 $w=10$（相对旧默认 $w=8$ 提速 **3.3%–6.0%**），12 核则自动收紧至 $w=8..9$，避开 432 MiB 级字典造成的 **18%** TLB/带宽退化。

| 指数（FFT） | 1P 最优 `s/c` (w) | 4P `w=8` → `w=10` `s/c` | 4P 扩展比 | 12 核（4P+8E）最优 `s/c` (w) | 12 核退化对比 | 12 核扩展比 | 校准后自动窗口（1P / 4P / 12T） |
|---|---:|---:|---:|---:|---:|---:|---|
| M5003 (256) | 2.384 (`w=10`) | 0.648 → 0.645 (`w=9` 0.638) | 3.70× | 0.345 (`w=9`) | `w=10`: 0.347 | 6.84× | `10 / 10 / 10` |
| M10267 (512) | 5.110 (`w=10`) | 1.469 → 1.506 | 3.50× | 0.759 (`w=10`) | `w=9`: 0.777 | 6.65× | `10 / 10 / 9` |
| M14401 (768) | 8.346 (`w=8`) | 2.427 → **2.289** (+6.0%) | 3.61× | **1.236** (`w=9`, 216 MiB) | `w=10` (432 MiB): 1.447 (−17%) | 6.76× | `10 / 10 / 9` |
| M16319 (896) | 9.773 (`w=10`) | 2.795 → **2.706** (+3.3%) | 3.58× | **1.509** (`w=8`, 126 MiB) | `w=9` (252 MiB): 1.641 (−8.7%) | 6.41× | `10 / 10 / 8` |
| M19937 (1024) | 11.128 (`w=10`) | 3.228 → **3.088** (+4.5%) | 3.62× | 1.727 (`w=10`) / 1.765 (`w=8`) | `w=9`: 1.787 | 6.47× | `10 / 10 / 8` |

- **原理与适用范围**：`ed_madd` 每 $w+1$ 位仅顺序读取 1 项字典（`M19937` 单核读带宽约 `1.7 GB/s`），因此 1–4 核时适当超出 L3 的 $w=9..10$ 依然净赚减法次数收益；当并发核数升高使全进程总字典越过约 `224 MiB` 时，多核并发的 TLB 与 DRAM 争用反超减法收益。双软上限策略适用于 `simd_ibdwt` 全位宽与全指令集（AVX-512 8 通道与 AVX2 4 通道按实际 `lanes` 缩放），显式 `--naf-w` 仍可覆盖。
- **条件与证据**：Windows x64、AMD Ryzen AI 9 HX 370（默认功耗管理，未采集瞬时频率与功耗），ECM-ELF `0.105.1`（`ae2e05e4`），完整梅森数，每组运行 `threads × 8` 条曲线（1P 绑 CPU `7`，4P 绑 `1,3,5,7`，4P+8E 绑 `1,3,5,7,9,11,13,15,17,19,21,23`），表中折算至 `B1=1,000,000` 的纯主循环 `s/curve`（`ECM_EDWARDS_NAF_TIMING=1`；同次端到端进程墙钟与全部窗口样本见 `data/experiments/ibdwt_multicore_p0/p0_results.json`）。单测覆盖 1/4/12 并发窗口断言，见 [cpu_stage1_ibdwt_check.cpp](../../test/backend/cpu/cpu_stage1_ibdwt_check.cpp)。未验证：Intel 多核与双路服务器 NUMA 架构。

### CPU GWNUM Edwards 单核吞吐

多核、SMT、字典项数和进程内存见 [CPU GWNUM 多核与字典实测](CPU_GWNUM_SCALING.md)。

**0.88.2 在 M32749 和 M65521 的五组配对中均快于 0.88.1。** 长链收益约 1%。短链的提升更明显，因为首次建计划耗时下降。

[优化适用条件](../architecture/GWNUM.md#cpu-stage1-算术与结果边界) · [B1 与自动窗口](../architecture/NAF.md#cpu-gwnum-自动窗口) · [开发记录](../development/CPU_STAGE1_MIDWIDTH_DRAFT.md)

#### B1 为 10 万

每格为 5 条完整梅森曲线的中位秒数，每条独立启动。增幅按旧版中位耗时除以新版中位耗时计算。

| 输入 | 0.88.1 | 0.88.2 | 吞吐增幅 | Prime95 31.7 build 1 |
|---|---:|---:|---:|---:|
| M32749 | 2.10312 | **2.07791** | +1.21% | 2.20100 |
| M65521 | 4.64948 | **4.61401** | +0.77% | 4.66100 |

M65521 的新版耗时比本次 Prime95 低约 1%。单机波动足以改变排序。两个程序计时范围不同，不能据此推断其他机器或连续多曲线也有优势。

#### 短链与中等链

每格为 3 条曲线的中位秒数，每条独立启动。下表包含启动阶段的计划创建和自动窗口变化，不能直接用于估计热循环提速。

| 输入 | B1 | 起始窗口 | 0.88.1 | 0.88.2 | 吞吐增幅 |
|---|---:|---:|---:|---:|---:|
| M12511 | 100 | w6 | 0.05174 | 0.03065 | +68.79% |
| M12511 | 10000 | w6 → w8 | 0.14317 | 0.11941 | +19.90% |
| M32749 | 30000 | w6 → w9 | 0.70145 | 0.66837 | +4.95% |
| M65521 | 10000 | w6 → w8 | 0.55073 | 0.51930 | +6.05% |
| M65521 | 30000 | w6 → w9 | 1.47933 | 1.41599 | +4.47% |

**只测首次建计划**时，M65521、w10 从 31.64 ms 降至 12.82 ms。每版分别启动 7 个进程，交错取中位数。仅计 [探针](../../tools/bench/stage1/bench_gwnum_naf.py) 的 NAF `create` 调用，排除 DLL 加载、字典构造及主循环。实际批次还包括辅助计划，不能把两项时间直接相加或相减。

#### 怎样复核

- **环境**为 Windows x64、Ryzen AI 9 HX 370、AVX-512，固定逻辑 CPU 1，单 worker。未独立采集功耗和有效频率。
- **输入**为 Edwards，B2 与 B1 相同。sigma 从 20260922 连续递增，每个输入在相同核心交错执行。ECM-ELF 关闭指数缓存，选 GWNUM 31.6，窗口设为 0。
- **计时**用 `stage1-engine.batch-seconds`，含准备、GCD、保存和校验，排除完整进程启动及最终 JSON 发布。Prime95 用 `Stage 1 complete`，截止于 GCD 前。
- **二进制 SHA-256 前缀**为 0.88.1 宿主 `9d189590`、插件 `e15c4b5c`，0.88.2 宿主 `e35ca210`、插件 `9134bec9`，Prime95 `db0be3f8`。
- **本机证据**在 `data/experiments/cpu_gw_0882/`。`paired/pairs.jsonl` 和 `paired/prime95/` 对应长链，`pairs/measurements.jsonl` 对应短链，`cold.jsonl` 对应首次建计划。`summary.txt` 含完整散列和统计。
- **原生计时复核**使用 [Prime95 实验工具](../../tools/prime95/README.md) 的 `stage1 --inspect` 读取单个工作目录。交错顺序和 ECM-ELF 对照以配对记录为准。

### CPU IFMA 和差复用与 PRAC

ECM-ELF 0.62.15，Windows，Ryzen AI 9 HX 370，MSVC 14.51.36231 和 GMP 6.3.0 Zen3。生产对照固定逻辑 CPU 1，一次八条曲线（sigma=26…33），定期检查点关闭。未独立采样频率和功耗。每格取三次交错运行的中位数，单位为从进程启动至退出的秒／八曲线批。

下表三种运行使用相同的输入与缓存。分开计算和差的 ladder 来自同一版的对照构建。两个 ladder 和 PRAC 都得到相同的归一化末点，54 批的 432 条记录逐条相符。此矩阵无因子和二进制重放。

| 输入 | B1=B2 | 分开计算和差的 ladder | 复用和差的 ladder | PRAC（缓存命中） |
| --- | ---: | ---: | ---: | ---: |
| M521 | 100,000 | 0.341 | 0.306 | 0.305 |
| M1279 | 100,000 | 0.811 | 0.773 | 0.741 |
| M2203 | 50,000 | 0.932 | 0.881 | 0.857 |
| M4253 | 20,000 | 1.087 | 1.046 | 0.992 |
| M11213 | 7,500 | 1.891 | 1.832 | 1.711 |
| M16057 | 4,000 | 1.880 | 1.846 | 1.694 |

复用和差的 ladder 整批耗时降低 1.8%–10.3%。PRAC 在 M521 基本持平，其余五档在此基础上降低 2.7%–8.2%。另一组关闭缓存、`B1=B2=100000` 的对照中，M521 的 PRAC 计算段为 0.22 秒，梯形法为 0.25 秒，计入建计划后整进程为 0.356 对 0.335 秒。M4001 命中因子触发复核，PRAC 加重放约 8.97 秒，对照 ladder 约 4.63 秒。冷启动对照使用分开计算和差的 ladder。默认采用复用和差的 ladder，PRAC 由 `cpu_mont_chain = "prac"` 显式启用。

Edwards 的成对模加减在独立八曲线对照的六档（521–16001 位）降低中位耗时 0.4%–2.7%。这组数据固定逻辑 CPU 6，NAF w8，B1 随位宽为 120000、65000、20000、10000、3000、1100。每条件六个计时样本，含 NAF 编码、点乘和结果导出，曲线与字典预先准备。六档的 54 个对照进程均得到相同的八路投影坐标和 GCD。生产进程对照中，六档变化为约慢 0.9% 至快 3.9%。

生产回归另核对 56 条 Montgomery 记录，覆盖素数幂边界、`lcm=1|12`、梅森折叠、强制 REDC 和命中重放。PRAC 自身中断续跑与旧版 ladder 向新版恢复各通过八条曲线。两线程命中样本的 16 条存档也一致。

原始墙钟与存档见 `data/experiments/cpu_stage1_prac_06215/` 的 `fused-hot/`、`matrix/`、`correctness-final/` 和 `config-final-2/`。Edwards 独立点乘证据见 `data/experiments/cpu_stage1_edwards_addsub/timing.json`。点乘链和恢复格式见 [Stage1 架构](../architecture/STAGE1.md#cpu-执行与共享主机准备)。

### avx-ecm 单核对照

对照 [独立版 avx-ecm `118e015`](../reference/AVX_ECM.md) 与 ECM-ELF 0.62.14。Windows 主机为 Ryzen AI 9 HX 370，两者固定逻辑 CPU 1，本轮未独立采样实际频率或功耗。输入为完整梅森数，十档覆盖 127–4093 位。`B1=B2=100000`，各档每路径运行三次，主矩阵交错运行，32 位掩码修正随后单独补测。52 位与 ECM-ELF IFMA 每批 8 条（sigma=26…33），32 位每批 16 条（sigma=26…41）。Montgomery 对照均使用 Suyama PARAM0 和未乘额外挠子因子的素数幂标量。ECM-ELF Edwards 使用 NAF w8，提供不同曲线构造下的吞吐参考。

avx-ecm 用 GCC 15.2 `-O3 -march=znver5` 构建，链接与 ECM-ELF 相同的 GMP 6.3.0 Zen3 DLL。Windows 构建修改了字符串声明及 64 位 GMP 接口，独立克隆保留原样。两份实验构建另行标记。一份只将 52 位 IFMA 的载体识别上限从 2047 位放宽到 4096 位，另一份只修正 32 位梅森加减的两处掩码。ECM-ELF 使用 MSVC 14.51.36231，关闭指数缓存和周期检查点。

左图使用 avx-ecm 原生日志的 Stage1 时间，从曲线构造完成后开始，至最终 GCD 和 save 写入前结束。右图统一使用进程启动至退出的墙钟。avx-ecm 在启动时筛至 \(10^8\)，与本次 B1 无关，计入右图。两图均按实际曲线数摊销，点为三次中位数，误差线为最小到最大实测值。只绘制通过存档和因子校验的 avx-ecm 档位。

![avx-ecm 与 ECM-ELF 单核 Stage1 4K 吞吐](attachments/stage1-avx-ecm-4k.png)

原版梅森路径中，52 位 IFMA 的 Stage1 循环吞吐是 52 位 FMA 的 1.36–1.75 倍。跨过 2048 位后，原版 IFMA 通用 REDC 未通过校验。M4001 上，通过校验的原版 52 位 FMA REDC 为 2.335 秒／曲线，扩展识别版 52 位 IFMA 折叠为 0.582。后者与 ECM-ELF Montgomery 的 0.580 基本持平。ECM-ELF Edwards 为 0.428，较该扩展版少约 26.5% 墙钟。FMA REDC 与 IFMA 折叠的差值同时含指令路径和归约方式的变化。

扩展识别版与 ECM-ELF Montgomery 在 2053–4093 位的五个墙钟中位数相差不超过 4.1%。修正掩码后，32 位梅森内核仅在 M127 的采样点领先 52 位 IFMA，Stage1 循环为 0.0053 对 0.0075 秒／曲线。在 M521–M2017 的四个采样点，32 位用时为 52 位 IFMA 的约 2.0–2.8 倍。16 lane 的优势在这些档位抵不过 32 位算术的开销。

用 ECM-ELF PARAM0 对拍 1,320 条存档，覆盖 32 位构建的全部 16 条 lane，比较可逆分母的仿射 X、不可逆分母的 GCD 和报告因子。原版 32 位梅森路径有 120 条奇数索引 lane 与参考结果不符，修正掩码后 240 条全部通过。原版 52 位 IFMA REDC 在本次五个 2K 以上输入的 120 条记录均不符。另以独立 Python 整数梯在 `B1=1000` 完成 120 项检查，复现 M991、M4001 在 sigma 26 的已知因子 8218291649、24007。

原始日志、Stage1 存档与验证结果位于 `data/experiments/avx_ecm_4k/`。本地构建脚本、补丁和编译日志位于 `data/experiments/avx_ecm_build_probe/`。单次测试示例为 `avx-ecm-ifma52.exe "2^991-1" 8 100000 1 100000 26`，应在独立目录运行，因为上游以追加方式写 `save_b1.txt`。从仓库根目录用 [绘图脚本](../../tools/bench/plot_avx_ecm_stage1.py) 复现对照图。

```powershell
$bench = 'data/experiments/avx_ecm_4k'
python tools/bench/plot_avx_ecm_stage1.py "$bench/matrix/bench.json" `
  "$bench/matrix/verification.json" --supplement "$bench/maskfix/bench.json"
```

### 单核 Edwards 16K 矩阵

ECM-ELF 0.62.13 与 Prime95 31.7b1 在同一台 Windows 主机上交错运行。Ryzen AI 9 HX 370 固定逻辑 CPU 1，沿用 4.0 GHz 设置，未独立采样频率和功耗。14 档输入均为完整梅森数，指数从 127 到 16319 位。B1=B2=100,000，各档每种路径三次，关闭指数缓存和周期检查点。Prime95 与 GMP 单条均为 sigma=26，IFMA 每批跑 sigma=26…33。ECM-ELF 使用 MSVC 14.51.36231 与 GMP Zen3，固定宽度 GMP 及 IFMA 均用 NAF w8。

图中 Prime95 取原生 Stage1 墙钟，ECM-ELF 取从进程启动到退出的墙钟，含指数生成、曲线构造、GCD 和 save 发布。IFMA 批次耗时除以 8 表示吞吐量对应的秒／曲线。点为中位数，误差线为最小到最大实测值。GMP 的固定宽度上限为 10240 位，之后由 Edwards `mpz` 二进制点乘接管，图中以蓝色虚线单列。两幅图使用同一批数据。

IFMA 实线使用 0.62.13 自动分派，橙色虚线使用同一版直接折叠并关闭 Karatsuba 的本地对照构建。对照仅将共享 IFMA 算术的两处分派深度固定为 0，其余链接对象相同。竖线标出 Karatsuba 模乘从 4213 位启用、平方从 8165 位启用。低于 4213 位时两线复用原实测样本，因此重合。从 M4253 起，两个构建在同一位宽各交错跑三次，逐批比较 save。图中的宽位 GMP 样本来自显式 `scalar`，自 0.62.14 起此模式需显式选择。

![CPU Edwards Stage1 单核对照，Prime95、GMP、IFMA 学校乘法与 Karatsuba，对数坐标](attachments/stage1-edwards-cpu-log.png)

![CPU Edwards Stage1 单核对照，相同数据的线性坐标](attachments/stage1-edwards-cpu-linear.png)

以图中的计时口径计算，GMP 单曲线在 M991 仍为 Prime95 的 1.64 倍，到 M2203 已落后。IFMA 八曲线吞吐在 M3001 约为 Prime95 的 1.50 倍，M4253 降到 0.81 倍。GMP 从 M9689 的 4.254 秒上升到 M10267 的 28.155 秒，两个样本跨过固定宽度 NAF 的上限。最大档 M16319 的 Prime95、GMP、IFMA 分别为 0.983、60.206、4.284 秒／曲线。

Karatsuba 在九档交错对照中将 IFMA 批次墙钟中位数降低 3.5%–27.0%。M4253 仅启用 Karatsuba 模乘，降幅为 3.5%。M8191 同时启用模乘与平方，降幅为 15.8%。M16319 从 5.868 降至 4.284 秒／曲线。

原三路矩阵共采集 126 个计时样本。42 组 sigma=26 的 GMP 与 IFMA 存档一致，三条路径在该 sigma 下的因子结果一致。ECM-ELF 报告的 40 组不同指数、sigma 和因子组合均通过整除核对。Karatsuba 对照另采集 54 批，432 条存档按位宽和 sigma 核对一致。

原始三路矩阵和 IFMA 对照分别位于 `data/experiments/stage1_cpu_16k_06213/matrix/` 与 `data/experiments/stage1_cpu_16k_06213/karatsuba_ab/`。从仓库根目录运行 [绘图脚本](../../tools/bench/plot_stage1_cpu.py) 可复现两图。

```powershell
python tools/bench/plot_stage1_cpu.py data/experiments/stage1_cpu_16k_06213/karatsuba_ab/paired.json `
  --ecm-version 0.62.13 --prime95-version 31.7b1 --output data/figures/stage1_cpu_16k_06213
```

### 0.62.7 的单核 Edwards 对照

Ryzen AI 9 HX 370，Windows，两个程序都固定到逻辑 CPU 1，各用一个 worker。沿用 4.0 GHz 设置，未独立采样频率或功耗。ECM-ELF 0.62.7 使用 MSVC 14.51.36231 本机构建、GMP Zen3、Edwards NAF w8，关闭指数缓存和周期检查点。Prime95 31.7b1 使用 Edwards 与 AVX-512 GWNUM。输入为完整的 M991、M2203、M4253、M8191，B1=B2=100,000。单曲线均固定 sigma=26，IFMA 每批使用 sigma=26…33。每格交错运行三次，取中位数。

Prime95 列取原生日志的 Stage1 墙钟时间。ECM-ELF 列取进程启动到退出的墙钟时间，含指数、字典、GCD 和 save 发布。IFMA 整批耗时除以 8 得到吞吐量对应的秒／曲线，单条曲线随整批完成。相对吞吐以 Prime95 每曲线耗时除以 ECM-ELF 每曲线耗时计算。

| 输入 | Prime95 FFT 长度 | Prime95 Stage1（秒／曲线） | GMP 标量（秒／曲线） | IFMA（秒／8 曲线） | IFMA（秒／曲线） | 相对吞吐 标量／IFMA |
|---|---:|---:|---:|---:|---:|---:|
| M991 | 128 | 0.287 | 0.173 | 0.559 | 0.070 | 1.65×／4.11× |
| M2203 | 128 | 0.269 | 0.466 | 1.513 | 0.189 | 0.58×／1.42× |
| M4253 | 256 | 0.397 | 1.228 | 4.203 | 0.525 | 0.32×／0.76× |
| M8191 | 384 | 0.548 | 3.290 | 14.419 | 1.802 | 0.17×／0.30× |

标量单曲线在 1K 档领先，从 2K 档起 Prime95 更快。IFMA 八曲线吞吐在 1K 和 2K 档领先，从 4K 档起 Prime95 更快。实测只将交叉范围定位在 991–2203 位和 2203–4253 位。在本机 GMP 构建中，M991 的 16 个 64 位 limb 使用基础乘法，较大的三个输入已进入 GMP 的 Toom 分派。因此曲线反映的是 GMP 整数乘法加梅森折叠的整体表现。

将 B1=B2 提高到 300,000 后，2K 和 4K 各复测三次。按三个路径统一的进程 CPU 时间计，M2203 的 Prime95／标量／IFMA 分别为 0.938／1.203／0.529 秒每曲线，M4253 为 1.328／3.594／1.578 秒每曲线。该口径涵盖启动和结果输出，两个位宽的排序与上表相同。原始记录在 `data/experiments/stage1_cpu_0627/paired_b1_300k/`。

同一个 sigma=26 的 ECM-ELF 标量和 IFMA save 记录逐位宽一致。M991 的三个程序路径均在 Stage1 找到同一个因子，已用模幂核对整除。原始工作行、Prime95 日志、ECM-ELF 日志、save 及进程 CPU 时间保存在 `data/experiments/stage1_cpu_0627/paired_final/`。

### 八路 IFMA 的模乘、平方与归约

Ryzen AI 9 HX 370，Windows，固定逻辑 CPU 1，沿用 4.0 GHz 设置，未独立采样频率及功耗。MSVC 14.51.36231 与本机 GMP Zen3。以下微基准以一条向量指令的八个 lane 对应八条曲线，时间为每批一次模运算。阶段探针从共享 IFMA 源码生成带计时点的副本，另计无计时点的原生函数。插桩会改变指令调度，分段值只用于定位热点。探针先将输出与原生函数逐 limb 对拍。复现入口见 [IFMA 分段探针构建脚本](../../test/build/native/build_cpu_stage1_ifma_phases.ps1)。

0.62.12 的梅森折叠路径在 1K 档对归约尾部更敏感，8K 档已主要受乘积累加限制。平方的三角形翻倍、对角项和进位在同一个循环内完成。一般奇数模数走 CIOS，内层乘积与消元融合，标记结果记录融合段总耗时。该路径的平方仍走 CIOS 通用乘法。

每种运算重复 11 组，每组 24,000 次。下表为中位数，单位 µs／八路批。乘积、进位和折叠使用插桩值，原生耗时使用无插桩路径。折叠含高位折回、回卷及规范化。M991 模乘的插桩总时间比原生高约 34%，短算子的分段数字不宜直接作为原生延迟。

| 输入 | 运算 | 原生总耗时 | 乘积累加 | 进位（平方含对角项） | 折叠 |
|---|---|---:|---:|---:|---:|
| M991 | 模乘 | 0.329 | 0.221 | 0.137 | 0.071 |
| M991 | 平方 | 0.273 | 0.135 | 0.067 | 0.071 |
| M2203 | 模乘 | 1.188 | 0.957 | 0.298 | 0.135 |
| M2203 | 平方 | 0.802 | 0.510 | 0.148 | 0.135 |
| M4253 | 模乘 | 3.883 | 3.426 | 0.571 | 0.247 |
| M4253 | 平方 | 2.338 | 1.755 | 0.285 | 0.247 |
| M8191 | 模乘 | 13.534 | 12.629 | 1.106 | 0.471 |
| M8191 | 平方 | 7.477 | 6.369 | 0.554 | 0.468 |

CIOS 对同一批完整梅森输入强制走 Montgomery 归约，原生模乘／平方在四档约为 0.48、2.03、7.12、25.77 µs。带标记的融合段占总计时约 75%–96%。见 `data/experiments/stage1_cpu_ifma_phases/phase_baseline.csv`。

直接折叠 A/B 使用相同学校乘法和平方累加，比较折叠实现。每格预热 300 次，随后 25,000 步依赖链，交错采集七次，核对链末点后取中位数。

| 输入 | 模乘原版 → 直接折叠（µs／批） | 平方原版 → 直接折叠（µs／批） |
|---|---:|---:|
| M991 | 0.347 → 0.297 | 0.291 → 0.232 |
| M2203 | 1.188 → 1.132 | 0.802 → 0.736 |
| M4253 | 3.887 → 3.776 | 2.310 → 2.197 |
| M8191 | 13.517 → 13.298 | 7.457 → 7.240 |

模乘降幅为 1.6%–14.4%，平方为 2.9%–20.2%。另用相同插桩探针按旧／新／新／旧采集，每版共 14 组，每组 5,000 次。模乘归约尾部从四档的 73、137、248、477 ns 降至 40、74、134、251 ns，平方结果相近。新折叠的回卷和全一判断已部分合入同一趟。原始 CSV 为 `data/experiments/stage1_cpu_ifma_phases/phase_{old,new}_ab{1,2}.csv`。

直接折叠经 16 档位宽、12,416 次 lane 模乘／平方与 GMP 对拍，覆盖 52 位边界、全一结果归零、近模数以及 262139 位宽乘积。原始数据在 `data/experiments/stage1_ifma_20261113/` 的 `fold_ab.log` 与 `fold_verify.log`。

### IFMA Karatsuba 的位宽分派

两层 Karatsuba 与学校乘法使用同一版直接折叠。每格预热 100 次，计时 3,500 步依赖链，三种深度轮换顺序采集九次，比较中位数及链末点。输入在八个 lane 独立生成。GMP 对拍覆盖普通满宽、稀疏、近模数、原位操作和全一结果归零。下面的“采用”列为 0.62.13 的分派结果。探针与生产共用 Karatsuba 子乘积实现。见 [Karatsuba 探针](../../tools/bench/mers_karatsuba.cpp) 和 `data/experiments/stage1_ifma_20261113/karatsuba_matrix_direct_fold.log`。

| 输入 | 52 位 limbs | 模乘学校乘法 → 采用（µs／批） | 平方对称累加 → 采用（µs／批） |
|---|---:|---:|---:|
| M991 | 20 | 0.290 → 0.290 | 0.231 → 0.231 |
| M2203 | 43 | 1.131 → 1.131 | 0.735 → 0.735 |
| M4253 | 82 | 3.783 → 3.579 | 2.197 → 2.197 |
| M8191 | 158 | 13.501 → 10.549 | 7.368 → 6.834 |
| M12511 | 241 | 31.516 → 22.252 | 16.328 → 14.093 |
| M16319 | 314 | 51.885 → 35.986 | 26.757 → 21.357 |

乘法从 82 limbs 启用，平方从 158 limbs 启用，两者上限均为 316 limbs。平方原路径已经利用上三角对称性，因此要更宽时才抵消子乘积合成与带符号进位的开销。M4253 与 M8191 的每 context 额外暂存分别为 16,384 与 30,976 字节。最宽分派档增加 61,440 字节。316 limbs 以上使用学校乘法和对称平方，一般奇数模数使用 CIOS。见边界扫描 `data/experiments/stage1_ifma_20261113/karatsuba_sweep.log`。

### 完整 CPU Stage1 八曲线批次

对照本地 0.62.12 与 0.62.13，沿用上述主机和固定核心。Edwards w8 与 Montgomery PARAM0 都执行八曲线、sigma 26…33、B2=B1、单 worker，关闭指数缓存与周期检查点。每格每版五次，交替先后顺序。墙钟从进程启动到退出，含指数准备、曲线构造、GCD 和 save 发布。下表比较直接折叠与 Karatsuba 的合计效果。

| 输入 | B1 | Edwards 秒／批 | 墙钟降幅 | Montgomery 秒／批 | 墙钟降幅 |
|---|---:|---:|---:|---:|---:|
| M991 | 100,000 | 0.541 → 0.475 | 12.2% | 0.698 → 0.626 | 10.4% |
| M2203 | 60,000 | 0.883 → 0.839 | 5.0% | 1.178 → 1.139 | 3.4% |
| M4253 | 24,000 | 1.050 → 1.005 | 4.3% | 1.400 → 1.316 | 6.0% |
| M8191 | 8,000 | 1.193 → 0.997 | 16.4% | 1.532 → 1.277 | 16.7% |

80 批的 save 在各组内一致，Montgomery 比较时忽略时间戳。M8191 的两类八曲线批次均从 0.62.12 检查点恢复，0.62.13 的最终 save 与不中断运行一致。生产分派另通过 13 个 IFMA 位宽、208 项 GMP 对拍，覆盖阈值两侧和宽位回退。原始日志和样本见 `data/experiments/stage1_ifma_20261113/` 下的 `stage1_ab/`、`resume_8191/` 和 `field_check_karatsuba.log`。

### 按需 T 与标量折叠

Ryzen AI 9 HX 370，Windows，单 worker，以进程亲和性固定逻辑 CPU 1，沿用 4.0 GHz 设置。CPU 功耗和实际频率未另行采样。GMP 为本机 Zen3 构建，MSVC 14.51.36231。完整梅森数、sigma 从 26 起，Edwards w8，B2=B1。每格每版三次，以 AB／BA／AB 交错。下表是 Windows 进程 CPU 时间中位数，含建表、GCD 与发布。save 中的曲线身份、坐标和校验值逐组一致。

| 输入 | B1 | CPU 路径／曲线数 | 按需 T 前后 CPU 秒／批 | 降幅 |
|---|---:|---|---:|---:|
| M4423 | 20,000 | Edwards 标量／1 | 0.781 → 0.703 | 10.0% |
| M4423 | 20,000 | Edwards IFMA／8 | 1.125 → 1.047 | 6.9% |
| M9689 | 12,000 | Edwards 标量／1 | 1.641 → 1.453 | 11.4% |
| M9689 | 12,000 | Edwards IFMA／8 | 2.672 → 2.328 | 12.9% |

按需 T 对照使用 ECM-ELF 0.62.4 CUDA worker 的 CPU 路径和 0.62.5 OpenCL worker 的 CPU 路径。两档 IFMA 位宽都在延迟进位的安全范围内。标量折叠使用相同本机构建方式对照 0.62.5 与 0.62.6，每格一条曲线。原始日志和样本在 `data/experiments/stage1_cpu_0625/pinned/`。

| 输入 | B1 | CPU 路径 | 启用折叠前后 CPU 秒／曲线 | 降幅 |
|---|---:|---|---:|---:|
| M4423 | 20,000 | Edwards | 0.703 → 0.297 | 57.8% |
| M4423 | 20,000 | Montgomery PARAM0 | 0.906 → 0.391 | 56.9% |
| M9689 | 12,000 | Edwards | 1.422 → 0.563 | 60.4% |
| M9689 | 12,000 | Montgomery PARAM0 | 1.797 → 0.703 | 60.9% |

在 M61、M127 上另以补测 Prime95 的原 B1=B2=5,000,000 各运行三次 Edwards。0.62.6 完整进程墙钟中位数为 1.217、1.310 秒，包含启动、曲线构造、Stage1 和 save。Prime95 的原生 Stage1 为 20.062、22.629 秒，FFT 均为 Barrett FMA3／32。用这两个较宽的 ECM-ELF 计时分别相除，得到约 16.5、17.3 倍。两边使用各自的 sigma 和点乘调度。这个比值适用于这两个小模数的实测条件。

0.62.7 的独立 [算术回归](../../test/backend/cpu/cpu_stage1_field_check.cpp) 核对了 18 档 2–10240 位的 14,400 次标量模运算，以及 106496–262139 位四档的八路 IFMA 模乘与平方。标量对拍覆盖模加、模减、模乘、平方、原位输出及跨 limb 的进借位。证据见 `data/experiments/stage1_cpu_0627/field_check.log`。M127 的 Edwards 标量、Edwards 八路 IFMA 和 Montgomery 标量均在 0.62.5 写入中断检查点，再由 0.62.6 恢复，save 与不中断运行逐条一致。证据见 `data/experiments/stage1_cpu_0625/verify_resume_r3/`。

### CPU 加权 NTT 算术探针

同核测试单素数域 IFMA 加权循环 NTT。每格预热 100 步，重置后计时 30,000 个有依赖的模运算，三次交错取中位数。NTT 计入逐次打包、乘法或平方、去权、进位和回卷。GWNUM 31.6 以其原生表示完成同一算术链，整数导入导出放在计时窗口外。两边均核对最终余数。另做 512 次独立 GMP 模乘／平方对拍。

| 输入 | NTT／GWNUM 长度 | NTT／GWNUM 模乘（µs） | NTT／GWNUM 模平方（µs） |
|---|---:|---:|---:|
| M6011 | 320／384 | 3.688／0.623 | 2.726／0.435 |
| M12511 | 640／640 | 7.499／1.012 | 5.444／0.687 |

本探针为完整模运算对照。候选的耗时为 GWNUM 的 5.9–7.9 倍。证据为 `data/experiments/stage1_cpu_0625/weighted_ntt_probe.log`。见 [加权 NTT 实验与复现](../development/CPU_STAGE1_NTT_DRAFT.md)。

#### AVX-512 蝶形与布局对照

Windows 上的 Ryzen AI 9 HX 370 固定逻辑 CPU 1。编译使用 MSVC 14.51.36231 和 `/O2`，参考使用 GMP Zen3、GWNUM 31.6 及 ECM-ELF 0.62.15 生产 IFMA 模算术。未独立采样频率与功耗。七档完整梅森数覆盖 4001–65521 位，使用 320–5120 点的 PFA 加权卷积。每档测普通模乘、平方、固定一侧频谱的模乘，各测 1／2／4／8 条独立依赖链。每格预热 100 步并重置输入，交错取三次中位数。16K 以内每链每次测 2000 步，其余测 700 步。整段计时不含计划构建、输入导入、输出导出与固定操作数的预变换，NTT 自身每步的打包、回卷和写回均计入。常规优先级运行有明显波动，整段图采用单独的 `AboveNormal` 复测并保留三次样本范围。分项图来自此前单独采集的原版分项数据。

NTT 的 YMM 与 ZMM 分别在 lane 内处理四个或八个相邻系数。多链测试在同一核上交错执行，各链依次调用同一个计划。GWNUM 同样依次推进各链。生产 IFMA 一次运行八个 SIMD lane，未占用的 lane 填零，吞吐只按活跃链数摊销。IFMA 自动使用实际位宽对应的乘法和平方分派，32K／64K 样本走宽位学校乘法。图中 `µs/op` 为批次时间除以有效操作数，单链点同时给出实际延迟。

![CPU NTT、生产 IFMA 与 GWNUM 的单核模运算对照](attachments/stage1-cpu-ntt-round1.png)

![YMM、ZMM 和短层融合相对原版 ZMM 的单链耗时](attachments/stage1-cpu-ntt-variants.png)

![原版 ZMM 加权 NTT 六阶段单核计时](attachments/stage1-cpu-ntt-phases.png)

复测的 21 个单链条件中，单独启用 lazy 后，ZMM 有 17 格改善、中位降幅 **5.5%**，YMM 有 20 格改善、中位降幅 **8.3%**，分别以各自的逐层规范归约为基线。在 lazy 上叠加 8 点短层融合，中位耗时反而增加 ZMM **3.2%**、YMM **1.7%**。YMM 与 ZMM 的逐层 lazy 互有胜负，个别档的样本重叠或波动较大。8 点路径作为可复测候选保留。

以下是八链吞吐，单位为 µs/op。NTT 取每档实测最快的实现。M32749 只有固定一侧频谱的 NTT 路径快于满八路 IFMA（21.99 对 28.84 µs/op），普通模乘和平方仍由 IFMA 领先。M65521 的三种运算均由 NTT 领先 IFMA。单链 NTT 与 GWNUM 仍有约 5.5–13.5 倍的耗时差距。GWNUM 计数确认普通模乘每次执行三次变换，平方和固定一侧频谱的模乘各执行两次。

| 输入 | 普通模乘 NTT／IFMA／GWNUM | 平方 NTT／IFMA／GWNUM |
| --- | ---: | ---: |
| M6011 | 3.46／0.77／0.64 | 2.49／0.57／0.49 |
| M12511 | 6.80／2.76／1.04 | 5.12／1.68／0.71 |
| M32749 | 32.47／30.17／2.53 | 22.49／14.05／1.75 |
| M65521 | 64.21／118.35／5.88 | 47.09／59.51／3.92 |

分项数据另测，使用原版 ZMM 单链。前向与逆向包含各自的 PFA 五点层，合计占模乘分项耗时的 48%–53%，平方约 44%–49%。M65521 的模乘分项中，两次前向为 22.09 µs，逆向 11.81 µs，打包乘权 12.44 µs，进位与写回 13.42 µs。单次操作内的六个区间分别累计，时钟开销包含在各区间，图中用时不与关闭计时器的整段成绩相加。原始结果保存在 `data/experiments/cpu_stage1_ntt_round1/`。见 [构建、复现与后续工作](../development/CPU_STAGE1_NTT_DRAFT.md#第一轮复现)。

## Edwards NAF 窗口短测

窗口语义、CPU 与 CUDA 的字典布局及当前支持范围见 [Edwards NAF](../architecture/NAF.md)。本节记录各窗口的实测性能。

![Edwards Stage1 各 NAF 窗口的主循环和整批归一化吞吐](attachments/stage1-edwards-naf-throughput.png)

![Edwards Stage1 各 NAF 窗口的启动、初始化、运行和收尾耗时](attachments/stage1-edwards-naf-phases.png)

### 窗口选取

CPU 的六组主循环中位数都以 **w12** 最快。w10 与 w12 的循环吞吐相差约 0.8%–1.8%，字典却只有四分之一。短任务用 **w6–8** 更合适。IFMA 在 M1279、M4253、M8191 的整批最短中位数分别为 w8、w6、w6，其中 M8191 的 w4 与 w6 只差 0.1 ms。GMP 标量分别为 w6、w8、w8。M8191 的 IFMA 从 w12 改到 w6，主循环从 197 ms 升至 213 ms，初始化却从 708 ms 降至 90 ms，整批墙钟从 995 ms 降至 405 ms。更大的 B1 能摊薄准备成本，本轮没有测量生产 B1 的最佳窗口。

两张 GPU 的主循环均由 **w12** 给出最快中位数。w12 的字典是 w6 的 64 倍，短任务的选择以同一批的「字典 CUDA event + 主循环 CUDA event」为依据。单独启动的墙钟还受 WDDM 下的初始化和回读波动影响。表中提升为相对默认 w6 的吞吐提升，两项 CUDA event 先逐批相加再取中位数。

| GPU | 模数 | 最快窗口 | 设备时间 w6 → 最快，ms/批 | 吞吐提升 | 字典 w6 → 最快，MiB |
|---|---|---:|---:|---:|---:|
| RTX 4060 Laptop | M1279 | 10 | 707.4 → 673.8 | 5.0% | 7.5 → 120 |
| RTX 4060 Laptop | M4253 | 10 | 1329.9 → 1290.7 | 3.0% | 13.5 → 216 |
| RTX 4060 Laptop | M8191 | 8 | 1297.8 → 1271.0 | 2.1% | 24 → 96 |
| RTX 4070 Ti | M1279 | 10 | 420.6 → 400.7 | 5.0% | 18.75 → 300 |
| RTX 4070 Ti | M4253 | 8 | 794.7 → 778.7 | 2.0% | 33.75 → 135 |
| RTX 4070 Ti | M8191 | 8 | 775.2 → 756.7 | 2.4% | 60 → 240 |

两卡的 M1279 用 w10 最快，w8 距其约 1%，字典只有 w10 的四分之一。M4253 的 w8／w10 在两卡的样本范围均有重叠。4060 Laptop 在 M8191 改用 w12，主循环约快 8%，设备总时间却从 1.298 秒升至 1.735 秒，字典单独占约 32%。显存宽裕的短任务可用 **w8** 作为通用起点，显存紧张时用 w6。

### 输入与计时

2026-11-14，ECM-ELF 0.63.0 本地测量版，CUDA 13.3、sm89、MSVC 14.51.36231、驱动 610.88。Ryzen AI 9 HX 370 固定逻辑 CPU 1，使用单线程，IFMA 每批 8 条、GMP 标量每批 1 条。GPU0 为 RTX 4070 Ti，GPU1 为 RTX 4060 Laptop。CGBN 使用 HWCD 倍点、TPB128，每 SM 发射两个 block。利用率至少 50% 时，4070 Ti 的 39 个遥测样本为 2610 MHz、17.86–147.22 W，4060 Laptop 的 163 个样本为 1500 MHz、11.11–26.16 W。CPU 实际频率和功耗未采集。

| 完整模数 | B1 | CGBN 容器／TPI | 4070 Ti 曲线／批 | 4060 Laptop 曲线／批 |
|---|---:|---:|---:|---:|
| M1279 | 12,000 | 1280／8 | 1920 | 768 |
| M4253 | 6,000 | 4608／16 | 960 | 384 |
| M8191 | 2,000 | 8192／16 | 960 | 384 |

每组固定 sigma 起点 20260922，扫描 w4、6、8、10、12。每设备、位宽先预跑默认窗口一次，再交错跑三轮，每个窗口各三批。每批启动独立进程，关闭指数缓存和周期检查点，正常发布 Stage1 save。吞吐是曲线数除以耗时，再除以同后端、位宽的默认窗口吞吐。折线取中位耗时，误差线展示三批的实测范围。

- **启动**从创建进程前开始，到采集器读到程序版本行。
- **初始化**从版本行到主循环入口，包含模数、标量、曲线、上下文、NAF 编码及字典。CPU 入口用进程内主循环耗时和结束日志倒推，GPU 入口取字典完成日志。
- **运行**在 CPU 用进程内计时，到最终坐标导出和 GCD 之前。在 GPU 耗时分解图用字典完成至算术 API 返回的墙钟，包含回读和同步。吞吐图的 GPU 主循环用 CUDA event 累计值，排除字典和最终回读。
- **收尾**到进程退出为止，包括主循环边界之后的 GCD、归一化、存档和结果发布，以及进程清理。柱图各阶段独立取中位数，叠加高度可能与整批墙钟中位数略有出入。

共完成 180 个正式样本和 12 个预跑。86,448 条存档记录通过模数、B1、sigma、状态及校验值核对。四条路径按重合的 `(模数, sigma)` 对拍了 3,840 个末点，并用独立 Montgomery x-only 整数梯验算了其中 12 个首尾点。原始 `run.log`、逐行时间、存档、遥测和 `report.json` 位于 `data/experiments/stage1_naf_windows_0630/short_matrix/`。中位数及取值范围在 `data/benchmarks/stage1_naf_windows_0630/window_medians.csv`。

采集和绘图需 Python、psutil 和 matplotlib。从仓库根目录运行，指定尚未创建的采集输出目录。CPU 主循环用本地测量版的 `ECM_EDWARDS_NAF_TIMING=1` 计时，采集器自动设置。

```powershell
python tools/bench/bench_stage1_naf_windows.py --exe build_stage1_local/ecm_cuda.exe `
  --output data/experiments/stage1_naf_windows_0630/retest
python tools/bench/plot_stage1_naf_windows.py `
  --input data/experiments/stage1_naf_windows_0630/short_matrix/report.json `
  --output-dir data/figures/stage1_naf_windows_0630
```

### 常用 B1 的编码开销

在 Ryzen AI 9 HX 370 的逻辑 CPU 1 上直接计时 ECM-ELF 0.63.1 工作区的原编码函数（MSVC 14.51，`/O2`），每格三次取中位数。编码计时包含输出分配，标量构造或加载、GPU 上传和点乘另计。CGBN 的两张位图合计为 `8 × (floor((L+32)/32)+1)` 字节，在主机和设备各有一份。主机编码时还暂存约 `L/8` 字节的标量导出。CPU 原路径每个活跃 IFMA 批次或 GMP 曲线各持一份约 `4L` 字节的 `int` 数组。下表是编码缓冲区大小，进程内存与显存峰值另计。

| B1 | 标量位数 | CGBN 打包 w6／w8／w12（ms） | 打包每份（MiB） | CPU 稠密 w6／w8／w12（ms） | 稠密每份（MiB） |
|---:|---:|---:|---:|---:|---:|
| 11,000,000 | 15,869,679 | 31.6／24.8／18.1 | 3.78 | 113／112／118 | 60.54 |
| 44,000,000 | 63,477,246 | 125.7／99.7／70.2 | 15.13 | 445／480／532 | 242.15 |
| 260,000,000 | 375,102,581 | 726.7／642.2／452.2 | 89.43 | 2844／2785／2713 | 1430.90 |

点字典的成本可用与 B1 无关的固定批量单独测量。8191 位上，CPU IFMA 八路的 w6／w8／w12 准备耗时为 51／102／1161 ms，持久字典占 0.46／1.85／29.63 MiB；GMP 单曲线约 6／11／106 ms，两份点表合计 0.14／0.55／8.75 MiB。CPU 数据每格五次取中位数，IFMA 包含曲线生成、字典及仿射归一化，GMP 包含同样的准备工作和首次点运算。用上面的 GPU 短测，4060 Laptop 的 384 条曲线需要 23／45／555 ms，字典占 24／96／1536 MiB；4070 Ti 的 960 条需要 29／40／344 ms，字典占 60／240／3840 MiB。GPU 用字典 CUDA event，包含准备核内的点坐标转换。

按 w6 的原始打包格式模拟磁盘缓存，三个 B1 的热文件读入加 FNV-1a 扫描分别为 5.2／21.2／116.6 ms，较重新编码少约 26／105／610 ms 每批。探针刚写完文件即读取，冷读和完整格式校验未测。每个窗口覆盖三档 B1 需约 108 MiB 磁盘空间。证据见 `data/experiments/naf_encoding_common_b1/`。

当前 CPU 任务只分配一份序列。w12、B1=11e6／44e6／260e6 时，`int16_t` 稠密序列为 30.27／121.07／715.45 MiB，打包位图为 3.78／15.13／89.43 MiB。相同 Ryzen 逻辑核上各测三次，稠密／打包准备中位数为 0.115／0.113、0.455／0.451、3.496／3.278 秒。最大 B1 的试验与编译并行，耗时波动较大。另用 w8 在 M1279（B1=40000）和 M8191（B1=5000）各测五次完整算术，GMP 和 IFMA 的打包与稠密末点一致，耗时中位数变化在 ±0.5% 内。原始结果位于 `data/experiments/cpu_naf_reuse_direct/bench.csv`。生产选择与内存预算见 [Stage1 架构](../architecture/STAGE1.md#cpu-模算术与点运算)。

用 0.63.1 的 sm89 三容器验证构建在 M8191 上跑固定 sigma 的 16 曲线队列。B1=100 时，`naf_memory_mb = 16` 将 CPU IFMA 从两路 worker、w12 调整为一路 worker、w9，`naf_memory_mb = 1` 将 RTX 4060 Laptop 的 CGBN 从 w12 调整为 w5。两条路径均完成原批量，与 GMP 及独立整数梯对拍一致。B1=10000 的单曲线验证覆盖了降级后的安全停止、内存不足时保留队列和检查点，以及解除限制后按已存窗口继续计算。见 [验收脚本](../../test/stage1/test_edwards_naf_memory.py) 与 `data/experiments/edwards_naf_config_final/`。

### 长任务的窗口选择

点运算公式及常用 B1 的实际列数与非零数见 [Edwards NAF 算术成本](../architecture/NAF.md#点字典与执行成本)。

比较 w10 与 w12 时，用相同位宽和批量的整批主循环时间。设 w12 的循环比 w10 快 `r=1−Tloop12/Tloop10`，多出的字典准备时间为 `ΔD`，则 w10 的主循环超过 `ΔD/r` 后，w12 才预计占优。用本页短测估计，1279／4253／8191 位 CGBN 在两卡的门槛约为 1–2／4–8／14–24 秒每批；CPU IFMA 八路约为 6／19／50 秒每批，GMP 单曲线约为 0.4／1.8／4.5 秒。这些是同形状外推，完整大 B1 未复测。

生产口径是数百条曲线、吞吐折算数十秒／曲线，整批约上万秒。每批只编码一次，点字典一次为所有曲线各建一份。对比窗口时将编码和建表的整批时间差除以曲线数，再和摊销主循环的时间差相加。以 8191 位的 4060 Laptop、384 条曲线、整批 10,000 秒为例，B1=260e6 的 w12 主机编码约 0.45 秒，字典 CUDA event 约 0.56 秒，分别摊销约 1.2／1.4 ms 每曲线。这两项合计约占整批的 0.01%。按短测循环比值估算，w12 对 w10 节省约 1.7% 的整批循环，量级为 170 秒。这是固定批量的估算，完整生产 B1 未复测。

在这个长任务口径下，若 w12 能在原批量下放入预算，CGBN 优先试 w12，再用运行日志对比 w10 的实测主循环吞吐。若 w12 迫使减少批量，比较两个批量的曲线／秒。8191 位上 w12 的字典为 w10 的四倍，4060 Laptop 的 384 曲线约用 1.50 GiB，4070 Ti 的 960 曲线约用 3.75 GiB。预算有限时从 w10 或 w8 开始。GMP 长单曲线可先试 w12，8191 位 IFMA 八路整批的估计门槛约为 50 秒。

以 8191 位、B1=260e6 为例，加上编码和点状态后，4060 Laptop 的 384 曲线在 w10／w12 需要约 502／1710 MB，4070 Ti 的 960 曲线约需 1114／4134 MB。若请求 w12、配置 `naf_memory_mb = 512` 且设备空闲预算充足，前者会选 w10，后者会选 w8。

另用 ECM-ELF 0.63.1 的 sm89 三容器构建在 GPU1 RTX 4060 Laptop 上测实际单曲线。M8191、B1=100000、sigma=20260922、HWCD、8192/TPI16，关闭周期检查点，w8／w10／w12 各交错运行三次，九个存档末点一致。利用率至少 50% 的 124 个遥测点均为 1500 MHz、8.26–9.16 W。CUDA event 字典加主循环的中位数依次为 **43.463／42.490／42.046 秒**。w12 的 4 MiB 字典比 w10 的 1 MiB 多花约 276 ms，主循环省约 720 ms，合计省 444 ms（1.0%）。同形状估算 w10 到 w12 的门槛为约 16 秒主循环，其他位宽或设备需重新测量。证据见 `data/experiments/edwards_naf_config_single_8191/summary.json`。

## CUDA Edwards 倍点 HWCD 与 2XY

![两张 GPU 上 2XY 相对 HWCD 的 GPU 主循环和整批墙钟省时率](attachments/stage1-edwards-hwcd-2xy.png)

2XY 的主循环收益从 347 位的 **5.4%** 降到 8191 位的约 **0.2%**。M12511 上两卡的主循环都约慢 **0.05%**，整批墙钟有快有慢。曲线在 4253 位和 16319 位仍有局部上升，因此单凭位宽无法确定收益。8K 起端到端收益大多落在配对波动内。

M16319 在 4070 Ti 的三对复测中，主循环中位时间从 **36.416 s** 降至 **35.970 s**，配对省时中位数 **1.28%**，范围 **1.22%–1.39%**。4060 Laptop 在同位宽省 **0.16%**。两卡整批墙钟的配对省时中位数分别为 **2.27%** 和 **0.05%**。图中 4070 Ti 该格采用三对复测，初次三对另保留。初次有一批 HWCD 在运行中出现功耗和片长突变，主循环 48.670 s，同轮 2XY 为 35.887 s，表面省时 26.27%。后两对只有 1.35% 和 1.52%。突变来源未确定。

两条路径在同一个 CGBN NAF 核内计算相同的点。2XY 直接求 $E=2XY$，HWCD 用 $(X+Y)^2-X^2-Y^2$ 求 $E$。默认的 CGBN 模平方调用相同的 Montgomery 乘法核心，2XY 在每列省去两次模减。按 32 位 limb 数 $n$ 估算，模加减的工作量随 $n$ 线性增长，CGBN 朴素 Montgomery 模乘约随 $n^2$ 增长。这个量级关系解释了加减节省为何可能被宽位模乘摊薄。实际运行还受容器、TPI、指令安排和寄存器占用影响。见 [NAF 架构](../architecture/NAF.md#点字典与执行成本) 和 [CGBN 模平方与模乘入口](../../third_party/cgbn/include/cgbn/impl_cuda.cu#L1027)。

如果构建启用专用平方，粗略的单次倍点省时为 $T_S-T_M+2T_{\mathrm{sub}}$。平方比乘法快得足以抵消两次模减时，HWCD 也可能更快。该式按算子时间相加，只用于判断量级。

独立算子探针使用相同的 CGBN 域函数、容器和发射几何，在七个位宽上分别测模加、模减、模乘和模平方。每核每条链 10,000 次相依运算，先预跑一轮，再按正反顺序各类交错测五次，取 CUDA event 除以批量操作数的中位数。两卡的模减／模乘成本均从 347 位的 **38% 左右**，降到 8191 位的 **1.3% 左右**、16319 位的 **0.28% 左右**。这与宽位下加减节省被模乘摊薄一致，也说明 4070 Ti 在 M16319 的 1.28% 收益无法由孤立模减成本直接预测。探针记录与源码位于 `data/experiments/stage1_edwards_doubling/field-gpu*-verified.csv` 和 `field_probe.cu`。探针本身未另采功耗。

### 测试条件

使用 ECM-ELF 0.63.0 的全容器本地构建。CUDA 13.3.73、sm89、MSVC 14.51.36231，Windows WDDM 驱动 610.88。该构建与当前工作区的 NAF 倍点、域算术和 CGBN 模算术源码一致。整进程计时适用于该构建的主机切片策略。两张卡独立采集，部分批次同时运行。

| 完整模数 | $B_1$ | 容器／TPI | 4070 Ti 曲线／批 | 4060 Laptop 曲线／批 |
|---|---:|---:|---:|---:|
| M347 | 1,000,000 | 384／4 | 3840 | 1536 |
| M607 | 500,000 | 768／8 | 1920 | 768 |
| M1279 | 250,000 | 1280／8 | 1920 | 768 |
| M2203 | 120,000 | 2560／16 | 960 | 384 |
| M4253 | 80,000 | 4608／16 | 960 | 384 |
| M8191 | 50,000 | 8192／16 | 960 | 384 |
| M10267 | 50,000 | 11264／32 | 480 | 192 |
| M12511 | 50,000 | 13312／32 | 480 | 192 |
| M16319 | 50,000 | 16384／32 | 480 | 192 |

固定 NAF w6、TPB128，每 SM 发射两个 block，sigma 从 20260922 连续取值，关闭周期检查点、指数缓存以及 Stage2 交接。每卡每个输入各跑三对，按 HWCD／2XY 与相反顺序交替，保留首轮。左图取主循环 CUDA event 累计时间，排除字典、最终回读及发布。右图从启动独立进程计至退出，包含初始化、字典、运算和存档。每点先逐对算 $100(1-T_{2XY}/T_{HWCD})$，再取中位数，正值表示 2XY 省时，误差线是三对的全范围。

2026-11-14 采集。主矩阵在 GPU 利用率至少 50% 的遥测点中，4070 Ti 为 2610 MHz、22.26–188.85 W（中位数 178.39 W），4060 Laptop 为 1500 MHz、9.01–26.17 W（中位数 25.50 W）。M16319 复测的 4070 Ti 为 2610 MHz、23.02–181.01 W（中位数 177.15 W）。

两卡共完成 108 批及 6 批复测。103,680 条存档记录通过模数、B₁、sigma、校验值及因子整除核对。按模数和 sigma 对拍的 12,000 个不同结果完全一致，其中 1,064 个为因子记录。另用独立 Montgomery x-only 整数梯验证 16 个归一化末点和 2 个 M16319 因子的分母 GCD。原始日志、存档、遥测、报告和独立验算位于 `data/experiments/stage1_edwards_doubling/`，逐位宽配对统计见 `data/benchmarks/stage1_edwards_doubling/paired.csv`。

采集器和绘图脚本从仓库根目录运行。每张卡的采集需要一个全新的目录。

```powershell
$worker = 'build_stage1_local_c869d1f184d3b595/ecm_cuda.exe'
$out = 'data/experiments/stage1_edwards_doubling_retest'
python tools/bench/bench_stage1_edwards_doubling.py --exe $worker --device 0 --output "$out/run_4070ti"
python tools/bench/bench_stage1_edwards_doubling.py --exe $worker --device 1 --output "$out/run_4060"
python tools/bench/bench_stage1_edwards_doubling.py --exe $worker --device 0 --bits 16319 --output "$out/recheck_4070ti_m16319"
python tools/bench/plot_stage1_edwards_doubling.py --input "$out/run_4070ti/report.json" "$out/run_4060/report.json" `
  --replace "$out/recheck_4070ti_m16319/report.json" `
  --output-dir data/figures/stage1_edwards_doubling_retest `
  --summary data/benchmarks/stage1_edwards_doubling_retest/paired.csv
```

## GPU Edwards NAF 按需导出与字典预乘

0.59.7 的 NAF 只在检查点、安全停止和完成时导出普通坐标。奇倍点字典以 `dT` 替代 `T`，每个非零列少一次模乘，字典大小仍为四个域元素每项。GPU1 RTX 4060 Laptop，驱动 610.88，CUDA 13.3 / sm89，使用仅含 5120 位容器的同配置 0.59.6 和 0.59.7 本机构建。两版均用 TPI16、TPB128、B1=12000、窗口 6、HWCD，从 sigma=20260922 起跑，关闭周期检查点。每条件每版三次，交替启动，取中位数。GPU 利用率至少 50% 的遥测样本为 1500 MHz、7.59–17.21 W、44–52 °C。

| 输入 | 曲线数 | 算术入口 0.59.6 → 0.59.7（秒） | 算术入口降幅 | 进程 wall 降幅 |
|---|---:|---:|---:|---:|
| M1279 | 16 | 2.492 → 2.417 | 2.99% | 1.32% |
| M1279 | 128 | 2.550 → 2.407 | 5.59% | 4.49% |
| M4423 | 128 | 2.497 → 2.412 | 3.44% | 1.26% |

算术入口包含 NAF 编码、字典、切片、坐标导出及进度回调。每组的切片数中位数均为 26，导出从每片一次降至整批一次。18 次运行的 Stage1 save 逐字节一致。该对照同时包含两项优化。原始记录见 `data/experiments/edwards_stage1_snapshot_dt_0597/comparison/`。运行边界见 [Stage1 架构](../architecture/STAGE1.md#gpu-edwards)。

## GPU Edwards 主机等待与自适应切片

Edwards binary/NAF 使用阻塞设备等待，并按约 100 ms 目标调整切片。正数 API 参数允许固定切片。NAF 在检查点、停止和完成边界按需导出坐标。实现、边界和停止语义见 [Stage1 架构](../architecture/STAGE1.md#gpu-edwards)。以下为原等待策略的独立对照。

### 工况与证据

GPU1 RTX4060 Laptop，Windows 11 10.0.26200 / WDDM、驱动 610.88，Ryzen AI 9 HX 370；CUDA 13.3.73、MSVC 14.51.36231、sm89、Zen3 GMP。未调整时钟、功耗或优先级，有效 CPU 频率未独立测量，GPU0 原有工作保留。正式性能采集在全部编译及前置正确性检查结束后进行，GPU1 无其他本轮任务并发。

SM 遥测为 1500 MHz，功率上限查询 N/A。功耗记录有一个 590.01 W 的明显异常值，原样保留，因此本轮不据该接口作功耗或能耗比较，也不声称进程峰值。正常与异常遥测均在原报告中，不能通过删掉异常值来宣称功率预算。

输入固定为完整 M1279 / B1=500000 / 每批64条，及完整 M9689 / B1=10000 / 每批768条，sigma 分别为17…80与17…784，48·lcm、w6、HWCD。仅作本地数学与性能测试，未提交结果。两种输入分别使用 1280/TPI8、10240/TPI32、TPB128。每种模式 3 次，交错顺序且不丢弃首轮；下表各列分别取中位数，吞吐变化按同输入原路径墙钟中位数计算。样本范围不是置信区间，不能扩展为生产 B1=260e6、数小时稳定性或其他设备的性能保证。

原始根目录为 `data/experiments/stage1_host_wait_20261018/`；汇总为 `data/benchmarks/stage1_host_wait_20261018/probe_summary.json` 与 `native_summary.json`。探索校准因与编译重叠不纳入正式结论，保留于 `long_*` 及诊断草稿中。

### 同一模板的等待控制

使用同一实际生产模板，测试包装器仅改变主机等待和切片参数；1280/10240 两个探针的 SHA256 前缀分别为 `7185cf016f3c`、`9c7ab95e1ae8`。原始目录为 `formal_m1279_c64_b5e5/`、`formal_m9689_c768_b1e4/`，完整构建身份在 `formal_sources/`。

计时从生产模板入口到返回，包含分配、字典、主循环和回读，排除上下文、指数/NAF 编码、CPU 曲线构造及最终坐标导出。API 包装器自身有计时成本，结果用于归因，完整程序结论见下一表。原结束事件位置保持不变；CUDA event 区间可能含提交间隙，不视作 profiler 纯核时间。

| 输入 | 等待与切片 | 算术调用秒 | 平均 CPU 核心 | 相对原路径吞吐 |
| --- | --- | ---: | ---: | ---: |
| M1279 | 忙等，固定256 | 25.8760 | 0.9897 | +0.00% |
| M1279 | 阻塞，固定256 | 26.4602 | 0.0566 | -2.21% |
| M1279 | 阻塞，自适应 | 25.1107 | 0.0050 | +3.05% |
| M9689 | 忙等，固定256 | 20.9978 | 0.9878 | +0.00% |
| M9689 | 阻塞，固定256 | 21.0232 | 0.0141 | -0.12% |
| M9689 | 阻塞，自适应 | 21.3272 | 0.0395 | -1.54% |

M1279 的片数由 2819 降至 253；排除首五片和短尾后的片时间中位数约 8.92 → 100.00 ms。M9689 的片数由 57 增至 204，稳态片时间约 366.96 → 99.87 ms。后者增加了普通坐标回读与导入次数，因此自适应响应目标具有实际代价。单独固定片阻塞的 M9689 时间范围与忙等重叠，0.12% 的中位数差不能视为稳定退化。全部18次的四坐标在各输入内部逐字一致，不变量通过。

### 未插桩生产程序完整批次

基线 ECM-ELF 0.38.0 SHA256 前缀 `07a26b7b5d84`，候选 0.38.4 为 `dfa287226ba0`；GMP 相同。候选按正式 local 构建规则编入 512/768/1280/10240 四档，用于本轮验证，不代表全发布架构已验收。每个模式各3次，按 A/B、B/A、A/B 执行。独立目录、空提交身份、禁用定期 checkpoint、每次使用新的指数缓存路径；B2=B1。

墙钟与 CPU 使用 Windows `GetProcessTimes` 的进程创建至退出区间，含启动、曲线/标量准备、回调、完成检查点、GCD/归一化、save 和结果发布。CPU 单位为逻辑核心比例；不与内层模板或 CUDA event 时间相加。全部存档记录经字段、sigma 顺序、checksum、因子整除及跨二进制/重复一致性检查，完整进程测量中不额外运行 CPU 梯形参考。

| 输入 | 原程序秒/批 | 0.38.4秒/批 | CPU核心：原 → 新 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| M1279 | 26.3644 | 25.7695 | 0.9915 → 0.0267 | +2.31% |
| M9689 | 29.4120 | 29.8997 | 0.9377 → 0.2549 | -1.63% |

M1279 墙钟范围：原 26.2329…26.6859 秒，新 25.7328…26.5028 秒。

M9689 墙钟范围：原 28.9426…30.5284 秒，新 29.1763…30.0343 秒。

两组范围均有重叠，三样本中位数只描述本机此次工况；主要收益是释放 GPU 等待期间的 CPU，不能承诺统一加速。万位大批量的 CPU 曲线构造与归一化仍明显，因此全进程平均占用约0.25核，高于该输入GPU模板区间约0.04核。尚未做 CPU 能耗测量。

复现使用 `tools/bench/diagnose_stage1_host_wait.py --primary-only --adaptive-candidate` 进行三路控制，完整程序使用 `tools/bench/bench_stage1_host_wait.py --baseline ... --candidate ... --exponent ... --b1 ... --curves ... --output ...`；两个工具都要求新输出目录，GPU 固定为1。构建、完整命令、恢复门禁和当前限制见[主机等待草稿](../development/GPU_STAGE1_HOST_WAIT_DRAFT.md#0384-等待及切片优化)。临时草稿保留，由用户决定后续处理。

## CUDA CGBN 切片深度与低 CPU 模式

主测使用 M4423、B1=100,000、B2=0、128 条曲线，sigma 从 26 连续取值。两张卡是 RTX 4070 Ti 和 RTX 4060 Laptop，Windows WDDM 驱动 610.88，CUDA 13.3.73，sm_89、4608 位容器、TPI16、TPB128。Edwards 使用 NAF w6 和 HWCD。Montgomery 使用 PARAM0、LCM=12，分别跑 ladder 和 PRAC 7 档，PRAC 寄存器上限 168、目标片长 100 ms。当前默认三片滚动，低 CPU 模式默认关闭。两项的配置方式见 [TOML 配置参考](../ECM_TOML_REFERENCE.zh-CN.md#cuda_slice_depth)。

### 2、3、8 片的提交开销

![两张 GPU 上 2、3、8 片的进程墙钟、P95/P99 片间隔、CPU 核当量和停止延迟](attachments/stage1-cuda-slice-depths.png)

- 八片组尾等待在六组中的片间隔 P99 为 1.041～3.618 ms。两片滚动降至 0.430～0.836 ms，三片为 0.402～0.494 ms。
- 两片和三片的整批墙钟中位数在 Montgomery 各组相差不到 0.06 s。Edwards 在两张卡上用三片比两片少约 0.33～0.37 s，每格两次。
- 停止延迟中位数在六组中均以两片最短，范围为 0.263～0.429 s，三片为 0.356～0.497 s，八片为 0.710～1.121 s。标准等待下，三种深度的整进程 CPU 占用中位数均接近一个逻辑核。

墙钟和 CPU 每格两次，使用无 profiler 的完整进程，CPU 核当量为 Windows 进程 user 与 kernel CPU 时间之和除以启动至退出的墙钟。片间隔每格一次 Nsight Systems GPU 跟踪，按相邻算术切片内核的结束和开始时间计算，P95/P99 采用最近秩。停止每格三次，在进度约 35% 后按不同偏移触发 Windows 停止事件，计到进程退出。八片使用冻结构建 SHA-256 `e2974128cd1369d6734245448135b6f8261ef278e98ae59f5a09240317bba722`，两片和三片共用候选构建 `d2214296248847ea75b83f449dcfd825166ae80198df0a1101dbbfeebdf31460`，算术内核对象哈希一致。跟踪中的负载功耗中位数约为 4070 Ti 58～61 W、4060 Laptop 15～16 W。

### 阻塞等待的 CPU 占用与吞吐

![三片滚动下低 CPU 模式关闭、开启及最终版复测的 CPU 核当量，附短批次结果](attachments/stage1-cuda-low-cpu.png)

每张卡每种算法在三片下各跑一次开关对照，关闭周期检查点。平均 CPU 占用从 **0.969～0.987 核降至 0.022～0.058 核**，六组存档摘要一致。标记为 `0.63.5` 的实验构建每格仅开启低 CPU 模式的复测为 **0.024～0.058 核**。B1=5,000、8 条曲线的短任务开启后整进程仍为 0.23～0.32 核，启动、准备和发布在短批次中的占比更高。

开关对照和 RTX 4070 Ti 短批次使用同一预发布构建 SHA-256 `692419fc1172ca369f7fbcd046c3802c94e5d69f5dbb3ffdc017a5f0a31d7528`。开关对照的负载功耗中位数为 4070 Ti 59.5～61.9 W、4060 Laptop 15.0～16.1 W。标记为 `0.63.5` 的复测构建为 `4aa8ce74f4c9f2a68a0b896839d68c7b623c0466075bb2ee76181403b651fe62`，分别为 59.3～61.2 W、15.0～16.0 W。

#### 同构建交错复测

![同一构建在两张 GPU 上的低 CPU 模式开关整批耗时与配对吞吐变化](attachments/stage1-cuda-low-cpu-throughput.png)

开关两组使用同一冻结构建，实验二进制自报 `0.64.0`，SHA-256 为 `56aaeb8ecf14b1d7586489723e7715e5a052439bc003c9a38dbcbf62259a1bb6`。同卡串行、两卡可并行，采用默认三片，关闭周期检查点。每张卡、每种算法交错开关三对。墙钟从进程启动计到退出。绝对吞吐为 128 除以每种设置的墙钟中位数。相对吞吐先对每对计算 `关时长 / 开时长 − 1`，再取三对中位数。

| GPU | 算法 | 整批秒（关 → 开） | 曲线/秒（关 → 开） | 配对吞吐变化中位数 |
| --- | --- | ---: | ---: | ---: |
| RTX 4070 Ti | Edwards NAF | 10.079 → 10.287 | 12.70 → 12.44 | −2.07% |
| RTX 4070 Ti | Montgomery ladder | 12.564 → 12.558 | 10.19 → 10.19 | +0.07% |
| RTX 4070 Ti | Montgomery PRAC 7 | 12.397 → 12.441 | 10.33 → 10.29 | −0.88% |
| RTX 4060 Laptop | Edwards NAF | 16.752 → 16.802 | 7.64 → 7.62 | −0.29% |
| RTX 4060 Laptop | Montgomery ladder | 20.926 → 20.873 | 6.12 → 6.13 | +0.25% |
| RTX 4060 Laptop | Montgomery PRAC 7 | 20.716 → 20.745 | 6.18 → 6.17 | −0.28% |

RTX 4070 Ti 的 Edwards NAF 三对均变慢，每批多 0.190～0.229 s，吞吐下降 1.85%～2.22%。算术入口的配对耗时增量中位数为 0.173 s，日志中的切片内核累计时间只差 0.2～1.5 ms。主机等待和补片时机可能影响入口墙钟，仍在队列里的切片可以覆盖部分唤醒时间。要量出片间空泡，需要对开关两种模式单独跟踪 GPU 时间戳。

其余五组的吞吐变化中位数均在 1% 以内。4070 Ti 的 PRAC 单对仍在 −1.12% 至 +3.96% 间波动。4060 Laptop 的 Edwards NAF 本次三对墙钟差为 −0.038～+0.097 s，早先单次的 +0.515 s 未复现。36 个纳入对照的样本存档末点逐组一致。CPU 占用由关闭时的 0.959～1.002 核降至 0.020～0.062 核。负载采样功耗中位数为 4070 Ti 57.4～62.1 W、4060 Laptop 15.1～16.4 W，实测 SM 时钟分别为 2610 MHz 和 1500 MHz。

第一轮同一时段有三个关闭模式样本出现主机侧长停顿。4070 Ti PRAC 整批 221.854 s，其中累计内核 11.707 s。4060 Laptop 的 ladder 和 PRAC 分别为 45.528 s 和 177.344 s。停顿期间两张卡的日志均有多秒空档，原因未确认。图表使用这三组的完整补测对。若保留原对，4070 Ti PRAC 的吞吐变化中位数为 +3.96%，4060 Laptop 的 ladder 和 PRAC 四舍五入后的中位数与补测口径相同。原始报告和日志均保留。

原始样本在 `data/experiments/prac-execution-4070ti-20261114/`。绘图读取 `rolling-summary.json`、`configured-{standard,blocking,final}-wall-gpu{0,1}/results.json`、短测的 `configured-{default,legacy}-wall-gpu0/results.json`，以及复测的 `configured-throughput-{paired,supplement}-gpu{0,1}/results.json`。停止恢复、跟踪样本筛选及完整记录见 [开发草稿](../development/GPU_STAGE1_SLICE_PIPELINE_DRAFT.md#两片与三片滚动提交)。图表用下列命令生成，正文引用 PNG 副本。 [绘图脚本](../../tools/bench/plot_stage1_cuda_slices.py)

```powershell
python tools/bench/plot_stage1_cuda_slices.py --input-dir data/experiments/prac-execution-4070ti-20261114 --output-dir data/figures/stage1_cuda_slices_20261114
```

## GPU Edwards 细分实例三曲线族对照

当前Edwards使用[32档最小可用容器](../architecture/STAGE1.md#gpu-edwards)，核函数和七组实例化文件位于 `kernels/cuda/`，保留17408档上限。以下为同一新exe的Edwards NAF、Montgomery PARAM0与PARAM3完整批次成本，不比较曲线族的因子发现概率。

### 条件与计时

GPU1 RTX4060 Laptop、24 SM、UUID `GPU-8a67b1f8-ef1c-3177-a822-813a7ac2224d`，驱动610.88、CUDA13.3、MSVC14.51.36231、sm89、无PTX。exe SHA256=`fa8b903e9186dada7055e61176fff237411b575c4707a04541f5cc50e15ad3eb`，产品源码对应实例扩展提交 `ec47b0c`。构建为通用Montgomery域、TPB128、resident/PRAC关闭，保留当前分档寄存器策略。

输入为完整 `M_p=2^p−1`，B1=10000、每批768条、sigma起点20260922。Edwards采用48·lcm、w6、HWCD；Montgomery采用lcm与ladder。每组排除一次设备预热，再交错/反序采集三次正式样本；每次是新进程，CUDA上下文/模块加载仍计入。完整进程wall包含启动、标量/曲线准备、GPU、GCD/归一化及save，排除独立CPU末点核对。此边界不能与嵌套的算术入口或CUDA event区间相加。

硬件设置保持原值。利用率≥50%的457个离散遥测点中，SM均为1500MHz，观测功耗8.90…26.51W、温度57…68°C，功耗上限查询N/A；不声明锁频或55W。利用率窗口与瞬时功耗不同步；这一批的温度与采样条件不能直接合并到下文冻结参考。

### 完整进程成本

![GPU1细分实例同exe三曲线族完整进程成本](../../data/figures/edwards_fine_tiers_20261016/comparison.png)

左面板为秒/批的对数轴；右面板把每个样本除以同位宽PARAM3的进程中位数，越低表示成本越小。实心点为中位数，空心点保留全部三次正式样本，误差线仅是实测最小值至最大值，不是置信区间。[矢量图](../../data/figures/edwards_fine_tiers_20261016/comparison.svg)。

| 输入 | Edwards NAF 秒/批 | PARAM0 秒/批 | PARAM3 秒/批 | NAF/PARAM3成本比 | Edwards容器/TPI | Montgomery容器/TPI |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| M347 | 0.9537 | 0.6228 | 0.6062 | 1.573 | 384/4 | 384/4 |
| M677 | 1.1098 | 0.6719 | 0.6457 | 1.719 | 768/8 | 768/8 |
| M991 | 1.1686 | 0.8531 | 0.7538 | 1.550 | 1024/8 | 1024/8 |
| M2203 | 2.5931 | 2.6388 | 1.8226 | 1.423 | 2560/16 | 2560/16 |
| M4003 | 5.7542 | 4.6686 | 3.7624 | 1.529 | 4096/16 | 4096/16 |
| M8191 | 16.6265 | 20.3712 | 16.5450 | 1.005 | 8192/16 | 9216/32 |

前五个输入的容器/TPI已经一致；8191位按Edwards一位余量使用8192/TPI16，Montgomery按六位余量使用9216/TPI32。不同曲线构造、状态坐标、切片和准备开销仍存在，不能把整进程比值解释为纯点公式代价。表值除以768仅是批量摊销值，不是单曲线串行耗时。

本矩阵前五个位宽的NAF中位成本为PARAM3的1.423…1.719倍。M8191为1.005倍，NAF范围16.4140…16.7420秒与PARAM3范围16.5397…16.5563秒重叠，所测完整成本接近。M347/M677的NAF范围分别为0.6381…1.0394、0.7084…1.6228秒，新进程离散明显；不把三次中位数视为稳定算法倍数。M2203的NAF与PARAM0范围也重叠，不能据中位数微小差异宣布稳定领先。

本表不与下文不同exe的七档数据相除来宣称细分容器的独立加速比例，也不外推生产B1、常驻队列吞吐、其他设备或全局最优TPI/窗口。

### 验收、证据与复现

完整[验收记录](../development/GPU_EDWARDS_FINE_TIERS_DRAFT.md#2026-10-16完整正确性门禁)覆盖32档、131组探针/537条逻辑曲线组合、70条CLI检查、旧V1/V2跨容器恢复及Stage2交接。正式性能采集还核对每条记录和重复稳定性，首尾曲线用独立整数梯形计算；六个位宽共4608条Edwards归一化记录与冻结七档NAF逐字节一致，汇总为 `data/benchmarks/edwards_fine_tiers_20261016/endpoint_identity_01.json`。

正式采集共72个完整批次：54个正式样本、18个排除的预热。原始证据为 `data/experiments/edwards_fine_tiers_20261016/bench_01/`，审计汇总为 `data/benchmarks/edwards_fine_tiers_20261016/comparison_01/summary.json` 和 `comparison.csv`；汇总SHA256=`158da9ec62537d18a2a59f9fb0ee3c8b2d48e9420d32aad0e961640fdd0f8665`。程序/GMP、源与工具快照、编译命令、设备遥测、日志和save摘要均保留。审计同时核对新Edwards实例清单、实际编入档位及两种Montgomery的原日志几何信息。

采集入口为[批次基准](../../tools/bench/bench_edwards_gpu_stage1.py)，完整参数保存在原始 `summary.json` 的 `command`。审计输出须使用新目录；以下示例重新审计同份原始证据并重绘，不重新运行GPU：

```powershell
python tools/bench/analyze_edwards_gpu_stage1.py `
  --evidence data/experiments/edwards_fine_tiers_20261016 --suite bench_01 `
  --output data/benchmarks/edwards_fine_tiers_20261016/comparison_new
python tools/bench/plot_edwards_gpu_stage1.py --comparison `
  --input data/benchmarks/edwards_fine_tiers_20261016/comparison_new/summary.json `
  --output-dir data/figures/edwards_fine_tiers_20261016 `
  --manifest data/benchmarks/edwards_fine_tiers_20261016/plots_new.json
```

图表以Python/matplotlib生成，输入、脚本和图表摘要记录于 `plots_01.json`。图和汇总按规则保存在Git忽略的 `data/`，新工作区需要取得相同证据后生成；Git维护脚本与文档。

## GPU Edwards 初始基准与 NAF 对照

以下为冻结七档容器版本的初始基准和NAF/窗口对照；当前32档构建及三曲线族成本见上节。它们保留各自构建与计时条件，不表示当前程序的绝对性能。

### 输入、设备与计时

GPU1 RTX4060 Laptop、24 SM、UUID `GPU-8a67b1f8-ef1c-3177-a822-813a7ac2224d`，驱动 610.88、CUDA13.3、MSVC14.51.36231、sm89、无 PTX。输入均为完整 `M_p=2^p−1`，B1=10000、sigma 起点 20260922。主矩阵每批 768 条；窗口/倍点矩阵每批 128 条。Edwards 用 48·lcm，Montgomery PARAM0/3 用 lcm；同 sigma 表示各自曲线族的确定性种子，不表示同一条曲线。这些数据比较实现成本，不比较找到因子的概率或单因子总成本。

每组先运行一次不计入统计的设备预热，再交错/反序运行三次正式样本。每次均为新进程，CUDA 上下文及模块加载仍计入；整批完成后才采样结束。进程 wall 包含进程启动、指数/曲线构造、GPU、GCD/归一化及 save，排除独立 CPU 末点核对。Edwards 的 `arithmetic api_seconds` 另覆盖完整点乘入口，边界见[实现](../architecture/STAGE1.md#gpu-edwards)。CUDA event 区间不是 profiler 的纯 kernel 时间，不能与上述嵌套 wall 相加。

保持原硬件设置。利用率≥50%的 1132 个离散采样点中，SM 均为1500MHz，观测功耗8.71…27.90W、温度70…78°C；功耗上限查询返回 N/A，不声明55W或锁频。利用率采样窗口与瞬时功耗并非严格同步。这批数据不与历史1800MHz/55W样本合并。

### 优化前的三曲线族成本

下表为完整进程秒/批的三次中位数，批量768。每曲线摊销值为表值÷768；不是单曲线串行耗时或峰值吞吐。

![GPU1 三曲线族完整 Stage1 进程耗时与全部样本](../../data/figures/edwards_naf_20261016/initial.png)

图中横轴按输入分组，纵轴为对数秒/批。实心点是中位数，空心点保留三次正式样本，误差线仅表示实测最小值至最大值，不是置信区间；后续耗时图沿用此约定。M8191 灰底组使用独立补建的原算法程序，不能与其他构建拼成优化加速比。[矢量图](../../data/figures/edwards_naf_20261016/initial.svg)。

| 输入 | Edwards 二进制 | Montgomery PARAM0 | Montgomery PARAM3 | Edwards 容器/TPI | Montgomery 容器/TPI |
| --- | ---: | ---: | ---: | --- | --- |
| M347 | 1.0412 | 0.7407 | 0.7488 | 512/4 | 384/4 |
| M677 | 1.2414 | 0.9110 | 0.8507 | 1024/8 | 768/8 |
| M991 | 2.0503 | 1.0725 | 1.0091 | 1024/8 | 1024/8 |
| M2203 | 7.8158 | 2.3166 | 1.9861 | 4096/16 | 2560/16 |
| M4003 | 8.3948 | 4.9636 | 4.0369 | 4096/16 | 4096/16 |
| M8191 | 26.5794 | 20.6843 | 17.4349 | 8192/32 | 9216/32 |

前五行使用优化前 exe SHA256=`3777416c9026027c88d2d56f78e6fbfa28a3886a7d78aa25ce9a500b66a534cb`。M8191 使用同一冻结原算法源码、包含所需9216实例的 exe=`cfa6c4d675a33fddca72797254c02ff2170593c2a7507d1d78c5e8000cbb5dde`。Montgomery 需预留六位进位，8191 位不能使用8192容器。两份构建及样本分别保存在 `bench_initial_01/`、`bench_initial_wide_01/`：前者原报告complete=false，审计明确只采用五个完整范围；8191位的完整资格由后者提供。未完成记录不计正式样本。

容器和 TPI 不同，尤其 M2203 的4096与2560，不能将成本差距全部归因于曲线公式。原算法跨构建/采样批次也存在时间差异，优化比例另用下面的同一 exe 配对数据。

### 同一 exe 的 binary/NAF 配对

exe SHA256=`d853b4ce80c78853a4fdafa5f3ad3abc51cbe267cd5231c64d2a523e299f9a89`，原13个CUDA对象与前五行基线逐字节相同，新增独立NAF模块。仅切换 Edwards binary/NAF，曲线、标量、容器、批量和保存合同相同；NAF 为窗口6、HWCD倍点。每批所有归一化记录在两种模式间相同。计时变化包含稀疏加法、按需生成T、设备算术域跨片保留及只回传四坐标的共同收益。

![同一 exe 的 binary 与 NAF 进程和算术入口耗时比](../../data/figures/edwards_naf_20261016/paired_naf.png)

两面板分别将每个样本除以**同位宽、同一计时边界的 binary 中位数**，虚线为1，越低表示耗时越小；标注为中位数耗时变化。归一化让各位宽的收益与离散可直接比较，绝对秒数见下表。算术入口嵌套在完整进程内，两个面板不能相加；M991 的范围重叠在图中保留。[矢量图](../../data/figures/edwards_naf_20261016/paired_naf.svg)。

| 输入 | binary 秒/批 | NAF 秒/批 | wall 降幅 | 算术入口秒 binary→NAF |
| --- | ---: | ---: | ---: | --- |
| M347 | 1.0060 | 0.8466 | 15.8% | 0.8389→0.6839 |
| M677 | 2.0284 | 1.7999 | 11.3% | 1.7931→1.5595 |
| M991 | 1.9627 | 1.8670 | 4.9% | 1.7031→1.5952 |
| M2203 | 8.3400 | 5.3243 | 36.2% | 7.7581→4.7173 |
| M4003 | 8.3451 | 5.3988 | 35.3% | 7.1778→4.2313 |
| M8191 | 26.2992 | 17.1940 | 34.6% | 23.0279→13.9288 |

这些是三次中位数。M991的binary范围1.2384…2.1979秒、NAF范围1.7704…1.8745秒重叠，微小收益尚未超出实测离散；没有剔除偏快或偏慢样本。M2203/M4003/M8191 的完整批次为1.53…1.57倍、算术入口为1.64…1.70倍；不将两者相乘或相加。

### 窗口与倍点形式

同一新版exe，B1=10000、批量128、HWCD倍点。下表为字典与主循环 CUDA event 区间之和的三次中位数（秒），包含可能的首次加载/发射间隙。不同窗口组分别采集，完整进程排序受准备及冷启动离散影响。

| 输入 | w=6 | w=8 | w=10 | w=12 |
| --- | ---: | ---: | ---: | ---: |
| M347 | 0.4064 | 0.3945 | 0.3901 | 0.4100 |
| M2203 | 1.4017 | 1.3506 | 1.3405 | 1.4018 |
| M8191 | 3.3671 | 3.2583 | 3.2202 | 3.3745 |

![窗口对完整进程、CUDA event 区间及字典分配的影响](../../data/figures/edwards_naf_20261016/windows.png)

左、中面板按同位宽的 w6 中位数归一化，各用独立纵轴；event 面板放大局部差异，完整进程面板显示准备及启动离散。右面板为 M8191、128条曲线的**字典逻辑分配量**，由容器字节数×曲线数×4坐标×2^(w−2) 得到，依据为 [`run_naf`](../../src/cuda/stage1/edwards/device_loop.inl) 第11行起的分配公式，不是进程显存峰值。窗口组分别采集，折线仅连接所测离散配置。[矢量图](../../data/figures/edwards_naf_20261016/windows.svg)。

这批event区间以w10较小，不能据此宣称所有B1/批量的最佳窗口或全局改默认。M8191的w6/w10完整进程中位数为4.7432/4.5841秒，字典从8MiB增长到128MiB；w12为512MiB且完整进程升至5.1838秒。默认仍为6，允许显式2..12；生产B1和更多批次的标定仍待验证。

早期低 $B_1$ 的倍点配对数据保留在原始证据目录。两张卡上更长的完整批次见 [HWCD 与 2XY 配对基准](#cuda-edwards-倍点-hwcd-与-2xy)。

### 证据与复现

原始证据根目录为 `data/experiments/edwards_naf_20261016/`；汇总为 `data/benchmarks/edwards_naf_20261016/final_02/summary.json` 和 `initial.csv`。共192个完整批次：144个正式样本、48个预热；采集器冒烟和缺档失败不计入。每份数据保存exe/GMP摘要、源快照、编译命令、设备信息、遥测、日志及save摘要；采集核对每条记录/重复稳定性，首尾曲线用独立整数梯形核对，同曲线的binary/NAF整批记录逐条相等。审计重查范围、样本数、文件/源身份、几何形状、窗口/倍点选择、原日志计时与嵌套关系；四种私有元数据损坏均拒绝，原始证据未修改。

复现工具为[完整批次采集](../../tools/bench/bench_edwards_gpu_stage1.py)、本机冻结原算法构建脚本 `tools/build/dev/build_edwards_initial_baseline.ps1`（不随仓库分发）及[证据审计](../../tools/bench/analyze_edwards_gpu_stage1.py)。NAF全档、V1/V2恢复、大B1及Stage2交接正确性见[验收记录](../development/GPU_EDWARDS_STAGE1_NAF_DRAFT.md)。B1=1e6/1e7只有正确性验收，本表不外推生产B1、其他设备、连续队列吞吐或Auto B2成本资格。

四组图由[绘图脚本](../../tools/bench/plot_edwards_gpu_stage1.py)直接读取上述审计汇总生成，没有重新采集 GPU 数据。需要 Python 3.10+ 和 matplotlib，从仓库根目录执行：

```powershell
python tools/bench/plot_edwards_gpu_stage1.py `
  --input data/benchmarks/edwards_naf_20261016/final_02/summary.json `
  --output-dir data/figures/edwards_naf_20261016 `
  --manifest data/benchmarks/edwards_naf_20261016/plots_01.json
```

脚本先核对144个正式样本、48个排除的预热、矩阵范围、缓存统计、曲线参数和配对构建身份，再输出4组 PNG/SVG。输入汇总 SHA256=`edcc591d52c683c10447386e5b2a12e8d00cc6249be40d6b7a027f9e49acbe53`；`plots_01.json` 记录完整输入/脚本/图表摘要、各组 exe 身份、环境版本及归一化口径。绘图核对记录 `plot_validation_01.json` 验证全部样本点在坐标范围内、归一化比值与审计一致、36个窗口正式样本的字典分配与原日志一致、7项损坏输入均拒绝，以及8个输出重复生成时摘要相同；四组图均已查看排版。原始证据不作修改。图和汇总位于 Git 忽略的 `data/`；新工作区需取得同份审计汇总后再生成，Git 维护脚本与说明。

## CPU Montgomery 的 GWNUM 31.6 对照

ECM-ELF 0.63.0，GWNUM 31.6 静态链接原型，Windows x64、Ryzen AI 9 HX 370、MSVC 14.51.36231、GMP 6.3.0 Zen3。单 worker 固定逻辑 CPU 1，GWNUM 计划用一个算术线程，频率和功耗未独立采样。输入为完整梅森数，所有后端均用 PARAM0 二进制 ladder、`lcm=1`、从 sigma=26 开始，关闭定时检查点和指数缓存。每格取三次交错运行的中位数。单位为 worker 曲线阶段的秒／批，包含曲线构造及计划初始化，从指数准备完成后计至全部曲线算完，另记录进程端到端墙钟。每次均核对归一化存档和因子。

| 指数 | B1 | 曲线／批 | GMP | IFMA | GWNUM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 521 | 60000 | 1 | 0.05 | 0.13 | 0.19 |
| 521 | 60000 | 8 | 0.42 | 0.17 | 2.15 |
| 2203 | 30000 | 1 | 0.17 | 0.47 | 0.19 |
| 2203 | 30000 | 8 | 1.41 | 0.54 | 1.37 |
| 4253 | 12000 | 1 | 0.19 | 0.57 | 0.10 |
| 4253 | 12000 | 8 | 1.58 | 0.64 | 0.73 |
| 8191 | 8000 | 1 | 0.36 | 1.10 | 0.10 |
| 8191 | 8000 | 8 | 2.77 | 1.13 | 0.62 |
| 12511 | 3000 | 1 | — | 0.84 | 0.07 |
| 12511 | 3000 | 8 | — | 0.89 | 0.43 |
| 65521 | 500 | 1 | — | 5.47 | 0.07 |

单曲线在 4253 位起的已测输入上 GWNUM 更快。八曲线同核运行时，4253 位仍由 IFMA 略领先，8191 和 12511 位的 GWNUM 吞吐分别约为 IFMA 的 1.8 和 2.1 倍。短测不能确定连续位宽的切换点。65521 位是单曲线宽位补测，GWNUM 的 0.07 s 已接近日志的 0.01 s 显示精度，进程墙钟中位数为 0.127 s（IFMA 为 5.539 s）。原始样本及计时口径见 `data/experiments/cpu_stage1_gwnum_0630/single-core-final/bench.json`，正确性与恢复证据见同目录 `correctness-final/report.json`。构建方式见 [本地 GWNUM](../usage/BUILD.md#cpu-stage1-本地-gwnum-316)。

## 已测 PRAC 范围

RTX4060 Laptop、24 SM、sm89、N=2^4423−1、4608/TPI16、lcm、TPB128 的显式实验中，批量1536、cap168、目标切片50ms 为已测有效配置。TPI32/cap128 能改善某些受限批量的资源或局部吞吐，但没有超过该范围最佳吞吐。

在终结规则专用体的冻结对照中，目标50ms、每配置4次短时前缀，得到：

| B1 | 参考 PRAC s/curve | 专用体 s/curve | 时间变化 |
| --- | ---: | ---: | ---: |
| 10e6 | 5.063071 | 5.050395 | −0.250% |
| 260e6 | 132.510655 | 132.178987 | −0.250% |

这是速度投影的中位数，未计完整曲线墙钟。冻结专用二进制 SHA=`464f124878ab755fba5e698f26962c15a1425c7bc0f4de83ed85e8df773d2b88`；108 条采样矩阵完整，GPU 忙时 SM=1800MHz。后续共享 DBL 的配对测试保持 TPI16/cap168/50ms 为最佳范围，不能把此表当作不同二进制的最新完整性能。

当前可复现选项、源码和采样脚本见 [实现](../architecture/STAGE1.md)、[bench_cuda_prac.py](../../tools/bench/bench_cuda_prac.py)、[bench_stage1_tpi_matrix.py](../../tools/bench/bench_stage1_tpi_matrix.py)。证据在 `data/experiments/stage1_rule_sentinel_*`、`stage1_shared_dbl_*`；基准必须同时记录实际 exe SHA、variant、TPI、寄存器、C 和切片策略。

## 资源与瓶颈

4608/TPI16 PRAC 的一个自然分配样本为172 regs、实际176，TPB128 时寄存器最多容纳2 blocks/SM；cap168 可容纳3。强制 TPI32 样本为109/112 regs、4 blocks/SM，但同时减小每 block 曲线数、增加 padding/跨 lane 成本，端到端未因此更快。

已采集的 natural/168/TPI32 achieved occupancy 为16.34%/19.37%/27.12%，issue active约30.60%/30.93%/38.93%。这些 profiler 值说明资源权衡，不能独立证明瓶颈成因或加速比例。DRAM 吞吐很低，主要成本仍在依赖多精度算术、发射与局部存储/调度。

normalized PRAC 按 ADD=A、DBL=D 统计：ADD=4M+2S，DBL=3M+2S；若平方与乘法同价，工作权重为6A+5D。该权重用于投影，不代表固定 GPU 周期。

## 限制与后续

PRAC表对应1800MHz/55W条件；GPU Edwards本轮条件见上文，保持分开记录。不同批次、驱动、采样窗口和构建的点不能直接拼成新的加速比。

对通用默认的改变仍需更多位宽、曲线族、设备和完整 B1 验证；现阶段优化优先级及其他未完成工作见 [TODO](../TODO.md)。

## 收尾与输入归一化

0.53.3 的 Windows 实测 CPU 为 AMD Ryzen AI 9 HX 370 w/ Radeon 890M，GPU 为 RTX 4070 Ti、driver 610.88、285 W power limit；输入 N=2^p−1，p=521/10267，B1=100，1000 曲线，sigma=100000，Montgomery PARAM0 与 Edwards，exp_cache=off、定期 checkpoint 关闭。锁修复阶段构建与完整归一化构建分别每格 2 个新进程样本，采用 ABBA 顺序，共 24 个计时样本；完整二进制 SHA、原始逐进程数据、GPU 时钟/负载/功耗与构建方式见[验收记录](../web/stage1-fourth-refactor-review-20261025.html#implementation-result)及 `data/experiments/stage1_fourth_refactor_20261026/qualification_final/summary.json`。这不是与旧 30 秒问题版本的对照。

父进程收到 save 完成行至 results 行，新结果文件为 0.123–0.257 s；在 10000 行历史、备份及 Montgomery P95 同步配置下为 0.276–0.284 s。results 至 queue done 单独记录；两段相邻，不重复累计内部嵌套计时。候选进程峰值约 136–202 MiB，每 20 ms 读取 Windows PeakWorkingSetSize；长历史组约 143–162 MiB，不与设备 payload 或其他进程相加。这些输入未出现约 30 秒固定收尾等待；小样本不足以证明归一化具有稳定百分比提速。

门禁覆盖实际 worker 的 23 组输入/队列合同、P95 103 项回归、确定性跨进程 writer、两种 CUDA 曲线的停止恢复，以及 CPU/CUDA Stage2 在混合历史上的追加。OpenCL 完整构建及其 CPU/query 路径通过，本轮未测 OpenCL 算术核；POSIX/Android 运行未验收。
