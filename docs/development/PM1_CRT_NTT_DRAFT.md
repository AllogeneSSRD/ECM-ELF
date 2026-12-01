# P−1 的 Goldilocks 与 M61 双路 NTT 原型

本实验验证 20M 位 P−1 能否用两路整数变换精确恢复加权卷积，并测量完整设备模平方的成本。入口是独立 CUDA 探针，输入及输出都是完整梅森模数的规范余数。探针支持模平方和模平方后乘 3。[探针源码](../../tools/test/pm1_crt_square_probe.cu) · [生产参考基线](../performance/STAGE1_MERSENNE_NTT.md#rtx-4060-laptop-的-520m-位单路对照)

## 算术

两路使用相同的加权 digit 边界。Goldilocks 调用现有变换和权表，M61 使用 (i^2=-1) 的二次扩域，打包一对相邻 digit。扩域的 2 次幂根取自范数为 1 的子群，可由正负频率配对分离偶、奇变换。393,216 点时，两路都将 digit 排成三平面。Goldilocks 使用现有三次扭转，M61 在基域执行三点 DFT 和其逆变换。去权后两路恢复同一整数系数的同余值。

设 (G=2^{64}-2^{32}+1)，(M=2^{61}-1)。给定去权后的 (c_G,c_M)，先算 (t=(c_M-c_G)G^{-1}mod M)，再以 128 位整数重构 (c=c_G+Gt)。探针在运行前检查保守上界 (2L(2^{lceil p/L
ceil}-1)^2<GM)，所以每个无符号系数可唯一恢复。CRT 及 limb 分片汇集共用线程块的短共享窗口。窗口边缘和模数回卷按各自的字偏移取片段，跨段进位沿用 Stage1 的传递摘要。

## 构建和验证

```powershell
tools/build/test/build_pm1_crt_square_probe.ps1 -Build data/experiments/pm1_crt_probe
python tools/test/test_pm1_crt_square.py --exe data/experiments/pm1_crt_probe/pm1_crt_square_probe.exe --device 1 --wide
```

小样本由 Python 独立计算，覆盖近模数输入、宽于 64 位的卷积系数和三平面路径。`--wide` 以 GMP 核对 M20000003 的 524,288 和 393,216 点两档。稠密输入执行 9 次平方乘 3，覆盖两次 Graph4 和一次尾步。近模数输入直接提交两次普通平方。两种形状的完整末点逐字节比较。

393,216 点另做了 128 次连续平方乘 3 的 GMP 对拍。长测曾暴露出非阻塞 stream 与默认 stream 的输入上传缺少顺序。修正后，直接提交和 Graph4 各独立运行十次，每次 1024 步，二十份完整末点逐字节一致。单独的输入门禁测试确认 M20000003 的 262,144 点方案会因系数界过大而被拒绝。[宽位测试](../../tools/test/test_pm1_crt_square.py) · [128 步 GMP 对拍](../../data/experiments/pm1_crt_0776/ordered-gmp128.log) · [长测记录](../../data/experiments/pm1_crt_0776/ordered-repeat.log)

## RTX 4060 Laptop 的 20M 位结果

设备为 GPU1 RTX 4060 Laptop 8 GiB，驱动 610.88，CUDA 13.3.73、sm89。最终二进制 SHA-256 前缀为 `701a1bed94e6`。直接提交与 Graph4 交替运行，每侧十个进程，每进程从同一稠密余数出发，执行连续 1024 次平方乘 3。CUDA event 计时包含打包、两路变换、CRT、limb 归约和进位。权表初始化、Graph 构建、预热、GMP 和读盘位于计时区间外。[构建清单](../../data/experiments/pm1_crt_0776/ordered/manifest.json) · [原始计时和遥测](../../data/experiments/pm1_crt_0776/ordered-long-timings.json)

- 393,216 点直接提交的中位数为 **755.6 µs/iter**，范围 754.0–760.8 µs，活跃功耗中位数 25.59 W（62 点）。
- 393,216 点 Graph4 的中位数为 **705.0 µs/iter**，范围 704.9–705.1 µs，活跃功耗中位数 26.06 W（61 点）。
- 100 ms NVML 遥测按至少 25% GPU 利用率筛选，以上活跃样本的 SM 时钟均为 1500 MHz。

同一指数的开发对照中，524,288 点 GF61 从逐层提交改为合并 outer 与共享内存 tile，256 步中位数由 1,435 降至 1,063 µs/iter。393,216 点随后将 M61 三点变换放到频域平方内，并合并 CRT、limb 汇集和段内进位。直接提交从分离内核的约 859 µs 降至约 750 µs。改动前后对照各三轮，所有完整末点一致。较早的分离内核时间线中，GF61 变换与平方占累计内核时间的约 41%，CRT 和 limb 汇集约占 23%。[GF61 分层对照](../../data/experiments/pm1_crt_0776/timings.json) · [CRT 汇集对照](../../data/experiments/pm1_crt_0776/carry-timings.json) · [Nsight 时间线摘要](../../data/experiments/pm1_crt_0776/candidate393-profile.json)

约 705 µs/iter 是隔离设备算子的成本。同卡生产 Goldilocks 约 **711 µs/iter**，PRPLL `323161` 约 **431 µs/iter**，两项都取自已校验 P−1 进度的墙钟。原型已追到当前 Goldilocks 的算子成本量级，和 PRPLL 的生产速度仍有差距。生产接入的验收需要测与两边一致的指数序列，并单独统计 Gerbicz 校验所需的通用模乘与进度时间。[已校验生产对照](../performance/STAGE1_MERSENNE_NTT.md#rtx-4060-laptop-的-520m-位单路对照)

## 类型 12 接入

类型 12 已进入 CUDA P−1 Stage1。原平方探针和生产共用两路变换、CRT 与进位。生产路径加入通用模乘并复用 Gerbicz、检查点和 Prime95 交接。20M 位测试同时修正了 1000 万位以上的 Prime95 文件名。当前布局和双卡实测已纳入正式文档。[架构](../architecture/NTT.md#p1-的-goldilocks--m61-crt) · [结果](../performance/STAGE1_MERSENNE_NTT.md#20m-位-p1-类型-12-端到端对照)

## 20M 位精确整数候选

同机稳态下，PRPLL 的纯整数 M31+M61 已达到 14,535 iter/s，适合作为融合架构的基准。继续验证两种保守系数界成立的形状。

- 589,824 点以 PFA9 组合 9 和 65,536。M20000003 的最大 digit 34 位，系数上界约 88.17 bit，M31·M61 约为 92 bit。沿用该保守界的指数上限为 20,643,840。已验证两个域的根、权值和小样本整数结果。
- 524,288 点的最大 digit 为 39 位，系数上界接近 98 bit。M19 补足 M31·M61 的范围，三个模数的乘积约为 111 bit。已验证 M19 二次扩域的根及 base-field 权值。

候选的 GPU 首轮验收为同一卡上的规范余数、平方乘 3 和连续闭环耗时。先比较完整算子，再决定生产运行和调优入口的接入方式。[模数、根与 CPU 对拍](../../data/experiments/pm1_paths_0781/field-candidates.json)

## PFA9 和 512K 精确整数 CUDA 探针

两个形状共用梅森域蝶形和 Stage1 分段进位。PFA9 在九平面的同一对共轭频点内执行两级 radix-3、频域平方和小维逆变换。512K 用 M19 校正 M31·M61 的 CRT 商。联合打包时，各域共用规范 digit 提取，并在寄存器中执行首三层前向蝶形。连续四轮中，后继的打包读取已解析的进位，Graph 末尾物化规范余数。折入末级逆蝶形的实验重复求值较多，作为探针对照保留。

```powershell
tools/build/test/build_pm1_exact_ntt_probe.ps1 -Build data/experiments/pm1_exact_probe
python tools/test/test_pm1_crt_square.py --exe data/experiments/pm1_exact_probe/pm1_exact_ntt_probe.exe --device 0 --exact-ntt
```

双卡使用 M20000003、单路 Graph4 和同一稠密输入，连续执行 1024 次平方或平方乘 3。NVCC 13.3.73、sm89，驱动 610.88。试验二进制 SHA-256 前缀为 `b02acb2a044c`，0.78.1 类型 12 对照为 `6b0593e64560`。每种布局轮换测四轮，另对胜出布局各测四轮。CUDA event 包含打包、变换、平方、CRT 和进位。遥测每 250 ms 采样，两种形状及对照共用一次采样会话，按利用率至少 25% 筛选。

- RTX 4070 Ti 的 PFA9 **297.8**、512K 三域 **373.1**、当前类型 12 **219.9 µs/iter**。联合打包分别缩短 9.4% 和 7.5% 的时间。活跃功耗中位数 87.6 W，SM 时钟中位数 2610 MHz（124 点）。
- RTX 4060 Laptop 的 PFA9 **915.1**、512K 三域 **1119.2**、当前类型 12 **649.3 µs/iter**。联合打包分别缩短 8.5% 和 4.3% 的时间。活跃功耗中位数 22.2 W，SM 时钟中位数 1500 MHz（309 点）。

各布局与对照的规范余数相同。GMP 对拍覆盖稠密输入、近模数输入和两个形状的指数上限。589,824 点在 20,643,841 位触发系数界拒绝。两种原型当前均落后于类型 12，下一轮可继续测量并减少逐域外层变换和 PFA9 频域块的开销。[CUDA 探针](../../tools/experiments/cuda/pm1_exact_ntt.cu) · [原始计时与汇总](../../data/experiments/pm1_exact_0781/summary.json)

### 成对逆蝶形与 CRT 进位

末级 radix-2 可从同一个旋转乘积求出相加、相减的两个系数。`paired` 将相距约半个模数的两个标准进位段分到同一线程块，复用旋转乘积，分别反加权和 CRT 重建。`paired-wide` 用 512 个线程并行处理两个进位段。`paired-sparse` 只在两个进位窗口重叠时重建一对系数，窗口边缘只重建实际读取的一侧。两项对照共用联合前向打包，`joint` 独立执行末级逆变换，`joint-terminal` 在 CRT 中逐系数求末级逆蝶形。进位段仍输出规范的段头供全局进位扫描处理。

枚举 M20000003 的进位窗口时，两种形状的共享缓存预取均可少求约 35.4% 的末级蝶形；同时，完整求出每对系数会多做约 29% 的 CRT 重建。PFA9 每块的动态共享内存从 3,936 B 增至 10,144 B，512K 从 3,504 B 增至 9,056 B。`paired-sparse` 去掉了边缘的多余重建，仍使用相同尺寸的缓存。[核函数及缓冲区计算](../../tools/experiments/cuda/pm1_exact_ntt.cu)

对照使用单路 M20000003、同一稠密输入和 Graph4。每组配置轮换四次，每次用 CUDA event 测 1024 次平方乘 3，包含打包、变换、频域平方、CRT 和进位。各模式取不同层数配置中耗时中位数最低者。两种形状及所有模式执行 1024 次后的规范余数完全相同，各模式胜出配置也在纯平方下得到相同余数。三种成对模式均在双卡通过 GMP 对拍，涵盖奇数进位段、稠密输入、近模数输入及两个形状的指数上限。NVCC 13.3.73、sm89，驱动 610.88。

| GPU | 长度 | `joint` | `paired` | `paired-sparse` |
|---|---:|---:|---:|---:|
| RTX 4070 Ti | 589,824 | 294.2 | 304.1 | 302.7 |
| RTX 4070 Ti | 524,288 | 372.7 | 380.6 | 382.3 |
| RTX 4060 Laptop | 589,824 | 913.8 | 947.3 | 942.6 |
| RTX 4060 Laptop | 524,288 | 1117.7 | 1159.8 | 1163.7 |

上表单位为 µs/iter，二进制 SHA-256 前缀 `02ff933bfea9`。活跃遥测（GPU 利用率至少 25%，每 250 ms 采样）在 4070 Ti 为 91.6 W、2610 MHz（90 点），在 4060 Laptop 为 22.2 W、1500 MHz（236 点）。在额外的四模式同机对照中，PFA9 的 `paired` 比 `joint-terminal` 快 1.8%（4070 Ti）和 0.3%（4060 Laptop），512K 的 `paired` 更慢。`paired-wide` 在两张卡的两个长度均比 `paired` 慢 1.7% 至 3.8%。这组对照用 `921b4a21358b`，活跃遥测分别为 90.1 W、2610 MHz（179 点）和 21.9 W、1500 MHz（490 点）。[四次样本、遥测与二进制标识](../../data/experiments/pm1_exact_pair_0781/summary.json)

4070 Ti 的 Nsight Systems 追踪使用相同输入、Graph4 和 `02ff933bfea9`，每种布局追踪 128 次迭代。只累计图内 GPU 核函数。PFA9 固定 tile 9，`joint` 到 `paired-sparse` 的 `outer` 由 50.5 降至 49.2 µs/iter，CRT 和进位核由 32.6 升至 44.8 µs/iter。512K 固定 tile 8，`outer` 约 138 µs/iter，CRT 和进位由 27.8 升至 41.4 µs/iter。探针默认选完整迭代最快的 `joint`。PFA9 的 `joint` 中，`tile` 和 `outer` 共占 135.7 µs/iter，频域平方占 75.4 µs/iter，后续可从这两处继续减少变换成本。[Nsight 内核计时与原始追踪](../../data/experiments/pm1_exact_pair_0781/nsys-4070ti/)

## PRPLL 原版 M31+M61 CUDA 对照探针

原生 PRPLL 类型 1 `3161` 由 GF(M31²) 和 GF(M61²) 构成。M20000003 使用 `1:256:4:256:202`，共 524,288 个整数 word。类型 4 `323161` 是另一个对照，额外使用 FP32。探针在忽略目录内构建指定 PRPLL 提交，保留原版运行时内核编译和算子，只加连续平方驱动、二进制余数读写及 CUDA event 计时。它复用 `Gpu::square`、`Graph::prepareRepeated` 和 `Gpu::readData`。从规范余数开始，使用原版块间融合路径，最后一次平方落回整数 word。计时覆盖首尾转换及中间迭代，上传、预热、构图、校验和下载在计时外。[PRPLL 类型](https://github.com/gwoltman/gpuowl/blob/6dd3d86/src/FFTConfig.h) · [宿主探针](../../tools/experiments/cuda/prpll_m31m61_probe.inc)

```powershell
$probe = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_probe.ps1 -Revision 6dd3d86
python tools/bench/run_prpll_m31m61_probe.py --exe $probe --exp 20000003 --device 0 `
    --input data/experiments/prpll_m31m61_probe/bench.bin `
    --output data/experiments/prpll_m31m61_probe/residue.bin `
    --run-dir data/experiments/prpll_m31m61_probe/run --batch 4 --steps 2048 --scale 3
```

输入输出各包含 `ceil(p/8)` 字节，按 little-endian 编码同一个规范余数格式。`--scale 1` 测纯平方。`--batch 1 --uses INPLACE=1,L2PERSIST=1,GRAPHS=0` 关闭 Graph，接着加 `--carry long` 切换为原版的分离进位。4070 Ti 的 `323161` 对照用 `--fft 4:256:3:256:202` 和本机 `tune.txt`，纯整数形状没有启用的调优行。[探针运行参数](../../tools/bench/run_prpll_m31m61_probe.py)

### 双卡计时与正确性

以下每格是同一稠密输入的四次轮换样本中位数，每次连续执行 2048 次 `x ← 3x² mod (2ᵖ−1)`。CUDA 13.3、sm89，驱动 610.88。PRPLL 参考源码 `6dd3d86112bc`，探针 SHA-256 前缀 `b907297d3349`，它与之前 `7b41a4f` 的生产墙钟测量是不同构建。ECM 精确探针 SHA-256 前缀 `02ff933bfea9`。不同配置共用一次遥测，活跃样本的功耗及 SM 时钟中位数分别为 4070 Ti 的 54.3 W、2610 MHz（20 点）和 4060 Laptop 的 21.4 W、1500 MHz（64 点）。采样间隔 500 ms，活跃阈值为 25% GPU 利用率。[4070 Ti 样本](../../data/experiments/prpll_m31m61_probe/compare-gpu0/measure.json) · [4060 Laptop 样本](../../data/experiments/prpll_m31m61_probe/compare-gpu1/measure.json)

| 配置 | 4070 Ti µs/iter | 4060 Laptop µs/iter |
|---|---:|---:|
| PRPLL 3161 512K，Graph4 | 72.8 | 210.1 |
| PRPLL 3161 512K，Graph1 | 77.1 | 211.8 |
| PRPLL 3161 512K，逐内核提交 | 125.8 | 229.8 |
| PRPLL 3161 512K，逐内核提交及长进位 | 177.3 | 266.1 |
| PRPLL 323161 384K，Graph4 | 82.4 | 190.9 |
| ECM 512K 三域，Graph4 | 373.2 | 1117.0 |
| ECM PFA9 589,824 点双域，Graph4 | 293.4 | 913.4 |

PRPLL 3161 在两张 GPU 上通过稠密输入的平方乘 3 和近模数输入的纯平方 GMP 对照。上表模式的 2048 步规范余数逐字节一致，四个 Graph4 主路径的 2048 步纯平方也一致。另用高度相关的输入将 512K 分解中的每个无符号 digit 设为 `2^(b-1)-1`，其中 `b` 为该 word 的动态位宽。该输入在 PRPLL 3161 和 323161 下的第一次纯平方均与 GMP 不同，ECM 两个精确原型均匹配。PRPLL 的 `3161` 使用有符号 digit，其 bpw 准入表由抽样的最大 ROE 给出。ECM 两个原型使用保守的系数上界，同为 512K 时加入 M19 以覆盖系数范围。[位宽表](https://github.com/gwoltman/gpuowl/blob/6dd3d86/src/fftbpw.h) · [相关输入和余数](../../data/experiments/prpll_m31m61_probe/correlated-words-checked/)

4070 Ti 另测每次 32,768 步平方乘 3，每格两次，Graph4 到 Graph64 使 3161 从 76.5 降至 67.7 µs/iter，323161 从 84.8 降至 73.9 µs/iter。该组活跃遥测中位数为 141.8 W、2610 MHz（42 点）。这是固定乘 3 的微基准，实际 P−1 按指数位选择纯平方与平方乘 3。[长样本](../../data/experiments/prpll_m31m61_probe/long-gpu0/timings.json)

### 独立 CUDA 3161 移植探针

导出器用原版 PRPLL 构建指定指数和形状的 CUDA 内核，由隔离的 CUDA shim 记录内核映像、启动尺寸、缓冲绑定和权值表。独立探针只链接 CUDA Driver API。它自己分配缓冲、编解码规范余数、调度首尾迭代和稳态图，并复用原版七核数据流及 `carryFused`。运行探针时无需 PRPLL 进程或 NVRTC。离线 plan 按指数、形状、CUDA 架构和编译参数生成，可用同一 plan 测纯平方、平方乘 3 和重复的混合位序列。原始 plan 与二进制保存在忽略目录。[导出钩子](../../tools/experiments/cuda/prpll_m31m61_plan_capture.inc) · [独立执行器](../../tools/experiments/cuda/prpll_m31m61_native_probe.cpp) · [CUDA Driver Graph API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html)

```powershell
$root = 'data/experiments/prpll_m31m61_probe'
$exporter = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_probe.ps1 `
    -Revision 6dd3d86 -NativePlan -Build "$root/build_export"
$native = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_native_probe.ps1
python tools/bench/run_prpll_m31m61_probe.py --exe $exporter --exp 20000003 --device 0 `
    --input "$root/bench.bin" --output "$root/native-export-gpu0/unused.bin" `
    --run-dir "$root/native-export-gpu0" --export-plan "$root/native-plan-gpu0"
& $native "$root/native-plan-gpu0" "$root/bench.bin" "$root/native-output.bin" 0 32768 3 64
```

末尾参数依次为设备号、迭代数、乘数序列和图批长。`1` 表示纯平方，`3` 表示平方乘 3，`1313` 表示按四位循环。批长须能被序列长度整除。计时采用 CUDA event，从首步开始到末步结束，包含落回整数 word 的末步，上传、下载、转置、构图和预热均在计时外。探针使用原始规范余数文件，不经过 Stage 1 工作队列、Gerbicz、GCD 或 Prime95 存档。

用相同的 M20000003 稠密输入、`1:256:4:256:202`、单 CUDA stream 和 Graph64 轮换测三次，每次 32,768 步。CUDA 13.3、驱动 610.88。独立探针 SHA-256 前缀 `07b00636cc09`，导出器 `9fff3cd4a416`，原版对照 `b907297d3349`。CUDA 分配的 plan 缓冲共 25,172,664 字节。以下为各组三次样本中位数。[计时、余数摘要与遥测](../../data/experiments/prpll_m31m61_probe/native-final/summary.json)

- 4070 Ti 原版平方乘 3 为 66.21 µs/iter，独立探针平方乘 3 为 65.70 µs/iter，循环混合 64 位为 65.26 µs/iter。活跃功耗中位数 196.1 W，SM 时钟 2610 MHz，共 37 点。[原始样本](../../data/experiments/prpll_m31m61_probe/native-final/gpu0/results.json)
- 4060 Laptop 对应为 209.93、209.84 和 209.32 µs/iter。活跃功耗中位数 33.7 W，SM 时钟 1500 MHz，共 121 点。两张卡均每 500 ms 采样，活动样本阈值为 25% GPU 利用率，三种模式合并统计遥测。[原始样本](../../data/experiments/prpll_m31m61_probe/native-final/gpu1/results.json)

两张卡的 32,768 步平方乘 3 余数逐字节匹配原版。单步、稠密、近模数、143 步混合序列和 64+79 步重启均匹配 GMP。已知高度相关输入仍复现原版 3161 的单次纯平方偏差，该位宽下依然需要独立正确性验证才能用于生产。[双卡校验](../../data/experiments/prpll_m31m61_probe/native-final/verify.json) · [相关输入](../../data/experiments/prpll_m31m61_probe/correlated-words-checked/)

### 4070 Ti 内核耗时

Nsight Systems 2026.1.3 使用相同的二进制及输入，统计稳态图内 128 步的 GPU 内核时间。所比较的记录均为单 CUDA stream。PRPLL 3161 每步执行 7 个内核、合计 63.3 µs，其中两个域的 `fftMiddleIn` / `fftMiddleOut` 共 18.5 µs，两个域的 `tailSquare` 共 22.0 µs，`carryFused` 为 22.8 µs。`tailSquare` 在块内完成高度维正变换、频域平方及高度维逆变换。`carryFused` 在宽度维合并逆变换、反加权、CRT、进位和下一步的前向宽度变换。[尾部平方内核](https://github.com/gwoltman/gpuowl/blob/6dd3d86/src/cl/tailsquare.cl) · [双域融合进位](https://github.com/gwoltman/gpuowl/blob/6dd3d86/src/cl/carryfused.cl#L2263)

ECM 512K 每步平均 27.25 个内核、合计 367.8 µs，变换及频域平方合计 318.2 µs，打包和进位合计 49.5 µs。与 PRPLL 3161 相比，约 278 µs 的 GPU 内核差距落在变换和频域平方。双域 PFA9 每步平均 15.25 个内核、合计 290.6 µs，变换与频域平方仍需 213.3 µs。PRPLL 的分离进位对照执行 11 个内核，GPU 内核合计 73.1 µs，逐次提交时的 GPU 时间跨度还包含内核间空隙。后续实现优先验证在同一线程块内闭合一条高度线，将正变换、平方、逆变换留在寄存器和共享内存中，再处理宽度维和 CRT 进位边界。[Nsight 内核汇总与原始追踪](../../data/experiments/prpll_m31m61_probe/nsys-4070ti/)

## 精确整数探针的高度维融合

DIF 布局把频率的低位编码到线号。一个 CUDA 线程块处理一条线及其共轭线，低位余数为零或线数一半的自共轭线只载入一次。共享内存保留高度维正变换、频域平方与高度维逆变换之间的结果，寄存器微块每次执行相邻两层 radix-2。PFA9 把九个平面的 radix-9 正逆变换也留在块内。各域的权值、CRT 系数范围、分段进位和规范余数格式沿用精确探针。[CUDA 融合内核](../../tools/experiments/cuda/pm1_exact_ntt.cu)

`ECM_PM1_EXACT_HEIGHT` 设为正整数时选择融合高度的二进制层数，设为 `0` 使用分离路径。`ECM_PM1_EXACT_HEIGHT_THREADS` 可取 `64`、`128` 或 `256`。探针会检查融合高度和每块共享内存上限。`ECM_PM1_EXACT_TILE` 可独立为分离路径选择 tile。512K 测得的最优高度为 8 层、128 线程，PFA9 为 6 层、64 线程。

两张 GPU 使用同一 M20000003 稠密输入、单路 Graph4，每组四次交替，每次 2048 次 `x ← 3x² mod (2ᵖ−1)`。表中取中位数，计时从打包到规范进位，预热、构图和主机 IO 在计时外。NVCC 13.3.73、sm89，驱动 610.88，SHA-256 前缀 `38b6a84a026e`。活跃遥测按 GPU 利用率至少 25% 筛选，间隔 500 ms，合并配置后的功耗和 SM 时钟中位数为 4070 Ti 的 111.8 W、2610 MHz（21 点）和 4060 Laptop 的 24.3 W、1500 MHz（58 点）。[4070 Ti 原始样本](../../data/experiments/pm1_height_fusion_0781/final-gpu0/measure.json) · [4060 Laptop 原始样本](../../data/experiments/pm1_height_fusion_0781/final-gpu1/measure.json)

| GPU | 形状 | 分离 µs/iter | 融合 µs/iter | 耗时降幅 |
|---|---|---:|---:|---:|
| RTX 4070 Ti | 512K 三域 | 371.9 | 268.7 | 27.8% |
| RTX 4070 Ti | PFA9 双域 | 293.8 | 255.8 | 12.9% |
| RTX 4060 Laptop | 512K 三域 | 1117.9 | 797.8 | 28.6% |
| RTX 4060 Laptop | PFA9 双域 | 915.1 | 719.3 | 21.4% |

Nsight Systems 在 4070 Ti 上追踪每个配置的 128 个图内迭代。512K 把每迭代 27.25 次内核提交减至 21.25 次，`tile` 与 `pointwise_square` 由合计 175.4 µs 降至 `height_square` 的 73.5 µs。PFA9 用更小的高度提高块数，额外的外层变换使总提交数仍为 15.25 次。它的变换和平方内核合计由 213.4 µs 降至 174.5 µs。融合后的外层变换仍分别花 137.7 和 96.2 µs/iter。[Nsight 内核计时](../../data/experiments/pm1_height_fusion_0781/nsys-4070ti/kernel-times.json)

双卡的 GMP 用例覆盖纯平方、平方乘 3、奇数进位段、指数上限、近模数余数和上一节的相关输入。2048 步余数与分离路径逐字节一致。还对拍了不使用 Graph、分配独立频谱缓冲并将末级折入进位的组合。逐层共享内存与 warp shuffle 原型也已测量，两种形状均选用更快的 radix-4 寄存器微块。[双卡 GMP 日志](../../data/experiments/pm1_height_fusion_0781/final-gpu0/gmp.log) · [4060 Laptop GMP 日志](../../data/experiments/pm1_height_fusion_0781/final-gpu1/gmp.log)

## 精确整数探针的打包与外层融合

联合打包共用各域的规范 digit 读取。前三层 DIF 蝶形在寄存器里执行，额外的一至三层通过共享内存重新分配线程，完成后直接写目标位置。512K 在高度维 8 层的配置下，将打包从三层扩到六层后，每个域的独立前向外部通道从两趟减为一趟。PFA9 的最佳配置使用三层打包。由于 PFA 索引会分散源 digit 的位置，只在位窗口跨过前两个 limb 时读取第三个 limb。[联合打包](../../tools/experiments/cuda/pm1_exact_ntt.cu)

五层外部通道复用打包的线程重排。正向先走三层高位蝶形，再通过共享内存交换执行两层低位蝶形，逆向按相反顺序执行。以 M61 逆向核为例，原型的单线程五层路线使用 254 个寄存器。最终的协作式五层核使用 64 个寄存器，每块另用 16 KiB 动态共享内存，`cuobjdump` 未报告本地内存溢出。每列组占 32 列，较短的步幅使用四层或更小的通道。[正逆协作通道](../../tools/experiments/cuda/pm1_exact_ntt.cu) · [最终二进制资源计数](../../data/experiments/pm1_outer_pack_0781/final-build/resources.txt)

用 `ECM_PM1_EXACT_PACK_LAYERS` 在联合打包时选三至六层，用 `ECM_PM1_EXACT_OUTER_MAX=5` 允许协作式五层通道。两个参数独立于高度维层数，探针会检查打包层数和高度层数是否重叠。

最终对照使用同一稠密 M20000003、单路 Graph4 和二进制 `5de72dee5690`，CUDA 13.3.73、sm89，驱动 610.88。同一配置交替测四次，每次 2048 步平方乘 3。计时覆盖打包到规范进位，预热、构图和主机 IO 在计时外。活跃样本按 GPU 利用率至少 25% 筛选，500 ms 采样间隔，功耗和 SM 时钟中位数分别为 4070 Ti 的 92.4 W、2610 MHz（64 点）和 4060 Laptop 的 23.3 W、1500 MHz（161 点）。[4070 Ti 原始样本](../../data/experiments/pm1_outer_pack_0781/final-gpu0/measure.json) · [4060 Laptop 原始样本](../../data/experiments/pm1_outer_pack_0781/final-gpu1/measure.json)

| GPU | 形状 | 三层打包、四层外部通道 µs/iter | 最优打包／外部层数 | 最优 µs/iter |
|---|---|---:|---:|---:|
| RTX 4070 Ti | 512K 三域 | 269.4 | 5／5 | 231.3 |
| RTX 4070 Ti | PFA9 双域 | 249.1 | 3／5 | 236.2 |
| RTX 4060 Laptop | 512K 三域 | 797.6 | 6／5 | 757.9 |
| RTX 4060 Laptop | PFA9 双域 | 702.2 | 3／4 | 702.2 |

PFA9 的源读取调整在独立 A/B 测试中将三层打包、四层外部通道配置的耗时从 257.4 降至 249.5 µs/iter（4070 Ti），从 723.7 降至 702.2 µs/iter（4060 Laptop）。512K 在原布局下的定长读取实测更快，因此采用定长读取。[读取范围对照](../../data/experiments/pm1_outer_pack_0781/narrow-gpu0/measure.json) · [4060 Laptop 读取范围对照](../../data/experiments/pm1_outer_pack_0781/narrow-gpu1/measure.json)

4070 Ti 的 Nsight Systems 追踪统计 128 个图内迭代。512K 的外层核共计由 137.7 降至 93.9 µs/iter，打包由 17.5 增至 27.0 µs/iter，完整迭代的平均内核数从 21.25 变成 15.25。PFA9 的外层核由 94.0 降至 83.4 µs/iter，平均内核数从 15.25 变成 13.25。[Nsight 内核时间](../../data/experiments/pm1_outer_pack_0781/nsys-final-4070ti/kernel-times.json)

双卡在高度 4 和 8、六层打包、最多五层外部通道下通过 GMP 对拍，覆盖低步幅分段、奇数进位段、指数上限、近模数和相关输入。最优配置与对照的 2048 步规范余数逐字节相同，纯平方也通过独立频谱缓冲和进位折叠组合的对拍。[4070 Ti 验证](../../data/experiments/pm1_outer_pack_0781/final-gpu0/) · [4060 Laptop 验证](../../data/experiments/pm1_outer_pack_0781/final-gpu1/)

## 末级逆变换、CRT 进位与下一轮打包

`ECM_PM1_EXACT_CARRY_FUSED=exact` 在 Graph4 的前三步使用一个协作式 CUDA 内核。各块分配到多个进位段，恢复末级逆变换得到的系数并完成局部 CRT 进位。第一次全网格同步保证原地频谱已读完，随后扫描跨段进位。第二次同步后，各块将规范 digit 装入下一轮频谱并执行三层前向蝶形。Graph 边界和尾步由常规路径还原规范余数。协作块数依据当前 GPU 的驻留能力确定。[协作式进位与打包](../../tools/experiments/cuda/pm1_exact_ntt.cu)

`shuttle` 让每段以进位 0 进行局部归一化，将段尾移出的进位作为一位余量插入下一段起始位。最后一段移出的位送回最低位。将局部结果和余量按位权求和，与完全进位的结果模 `2ᵖ−1` 相同。每个 digit 至多含一个这样的位，值小于原基数的 1.5 倍。扩大后的 CRT 保守界为 `2*bpw+3+ceil(log2(length))` 位，超过容量时走精确扫描。20M 的 PFA9 和 512K 满足该界，PFA9 的 35 位 digit 触发精确扫描。[边界位打包](../../tools/experiments/cuda/pm1_exact_ntt.cu)

`split-shuttle` 将移出位策略用于普通 CUDA 内核，各进位段独立调度，下一轮打包读取段头直接加位，可沿用三至六层打包。它用核函数边界保护原地频谱读取，从而提供省去全局进位扫描的拆分对照。

双卡使用同一稠密 M20000003、单路 Graph4，每项四次轮换，各次 2048 步平方乘 3。CUDA event 覆盖完整迭代，预热、构图和主机 IO 在计时外。最终二进制 SHA-256 前缀 `863a60cbed83`，NVCC 13.3.73、sm89，驱动 610.88。500 ms 遥测按至少 25% GPU 利用率筛选，4070 Ti 的中位数为 162.2 W、2820 MHz（39 点），4060 Laptop 为 24.2 W、1500 MHz（126 点）。[4070 Ti 样本](../../data/experiments/pm1_carry_fused_0781/resident-gpu0/measure.json) · [4060 Laptop 样本](../../data/experiments/pm1_carry_fused_0781/resident-gpu1/measure.json)

| GPU | 形状 | 三层分离 | `exact` | `shuttle` | 最快分离 | `split-shuttle` |
|---|---|---:|---:|---:|---:|---:|
| RTX 4070 Ti | 512K 三域 | 224.7 | 260.2 | 258.0 | 218.2 | 217.2 |
| RTX 4070 Ti | PFA9 双域 | 223.7 | 245.2 | 242.7 | 223.7 | 217.7 |
| RTX 4060 Laptop | 512K 三域 | 793.6 | 914.0 | 910.3 | 758.5 | 756.1 |
| RTX 4060 Laptop | PFA9 双域 | 705.6 | 818.5 | 811.9 | 705.6 | 689.6 |

表中单位为 µs/iter。512K 的最快分离和 `split-shuttle` 分别用 4070 Ti 的五层打包、4060 Laptop 的六层打包。PFA9 两张卡使用三层打包。与最快分离路径相比，`split-shuttle` 的 PFA9 耗时分别降 2.7% 和 2.3%，512K 的差值约为 0.4% 和 0.3%。

融合核在 512K 原型中使用 136 个寄存器，限制到 128 个后，按 sm89 的寄存器分配每个 SM 可从一个 256 线程驻留块增加到两个。`shuttle` 的完整迭代时间从 286.2 降到 258.0 µs（4070 Ti），从 1018.9 降到 910.3 µs（4060 Laptop）。4070 Ti 的 Nsight Systems 对照统计每个配置的 128 个图内迭代。最终 512K `shuttle` 将平均内核次数由 18.25 降到 16.75，但融合核每次执行约 84.7 µs，超过分离的 CRT 进位、扫描及三层打包合计的 45.3 µs。布局跨段的打包需要等待整个网格读完原地频谱，工作共享受融合核的寄存器驻留上限约束。[原型资源](../../data/experiments/pm1_carry_fused_0781/cooperative-build/resources.txt) · [最终资源](../../data/experiments/pm1_carry_fused_0781/resident-build/resources.txt) · [Nsight 内核计时](../../data/experiments/pm1_carry_fused_0781/nsys-resident-4070ti/kernel-times.json)

三种模式在双卡上通过 GMP 对拍，包含 1024/1025 个进位段、奇数进位段、指数上限、近模数和相关输入。各模式的 2048 步规范余数逐字节一致。独立频谱缓冲、无 Graph 的 17 步纯平方也与分离路径一致。[4070 Ti 验证](../../data/experiments/pm1_carry_fused_0781/resident-gpu0/) · [4060 Laptop 验证](../../data/experiments/pm1_carry_fused_0781/resident-gpu1/)

## 对齐频谱行的局部进位

`ECM_PM1_EXACT_CARRY_FUSED=rows` 以同一打包块消费的频谱行划分进位工作。512K 沿整数 digit 顺序把连续列划成短段，PFA9 在每块收集同一列区间的九个循环切片，再重排到对应的频谱平面。块内成对恢复末级逆蝶形的两个输出，使用重叠区的系数重算相邻段的进位。旧逆变换频谱和下一轮打包写入不同缓冲，因此每个块只需块内同步。Graph4 的前三步直接从逆频谱生成下一轮的已加权频谱，Graph 边界及尾步输出规范余数。[CUDA 行布局和进位](../../tools/experiments/cuda/pm1_exact_ntt.cu)

令 `Rᵢ` 为按 digit 位窗切开的 CRT 系数之和，已包含乘 3。输出 `Dᵢ = (Rᵢ mod 2ʷⁱ) + ⌊Rᵢ₋₁ / 2ʷⁱ⁻¹⌋`，前一位在首位处环回。段间进位保留在 digit 的冗余表示中，各 `Dᵢ` 的加权和与完整进位后的值模 `2ᵖ−1` 相等。最窄 digit 至少 24 位时，111 位系数最多向后覆盖四个几何位置，重叠区再加一个前驱。20M 位的两个形状实际只读取三个邻接 digit。单个 digit 的冗余加数最多为 14，新的 CRT 上界可用 `3·length·2^(2·bpw)` 保守估计。位宽或系数界不满足时使用常规进位。

PFA9 用三层打包和每块 8 或 16 列。512K 支持三至六层和同样的两种列数。用 `ECM_PM1_EXACT_CARRY_COLUMNS` 选择列数。连续 digit 在 warp 内传递局部进位，每段首位从重叠区求进位。额外的前向蝶形复用块内空间，同一块完成从末级逆变换到下一轮打包。

M20000003 每份规范余数占 2,500,004 B。相对每步写入余数的拆分路径，每个 Graph4 少写三份中间余数，合计约 7.5 MB，并省去下一轮对这三份余数的打包读取。这是按数据表示计算的显式访问量。分开的输入与输出频谱需要额外缓冲，512K 为 8 MiB，PFA9 为 6.75 MiB。

最终二进制 SHA-256 前缀 `edf94038db59`，NVCC 13.3.73、sm89、驱动 610.88。双卡使用同一稠密 M20000003、单路 Graph4，每项交替测四次，各次 2048 步平方乘 3。CUDA event 覆盖完整迭代，预热、构图和主机 IO 在计时外。500 ms 遥测按至少 25% 利用率筛选，活跃功耗与 SM 时钟的中位数分别为 4070 Ti 的 110.5 W、2610 MHz（47 点），4060 Laptop 的 24.9 W、1500 MHz（131 点）。[4070 Ti 样本](../../data/experiments/pm1_row_carry_0781/final-gpu0/measure.json) · [4060 Laptop 样本](../../data/experiments/pm1_row_carry_0781/final-gpu1/measure.json)

| GPU | 形状 | 最快 `split-shuttle` µs/iter | 最快行融合 µs/iter | 行融合列数／打包层数 |
|---|---|---:|---:|---:|
| RTX 4070 Ti | 512K 三域 | 235.0 | 243.2 | 8／5 |
| RTX 4070 Ti | PFA9 双域 | 236.2 | 233.1 | 8／3 |
| RTX 4060 Laptop | 512K 三域 | 756.2 | 791.1 | 16／4 |
| RTX 4060 Laptop | PFA9 双域 | 689.6 | 715.4 | 8／3 |

`split-shuttle` 对照采用原地频谱及各卡已选的打包深度。另测的三层分离路径使用独立频谱缓冲，4070 Ti 的 512K / PFA9 为 241.7 / 236.2 µs，4060 Laptop 为 796.1 / 689.4 µs。行融合在 4070 Ti 的 PFA9 上将完整耗时降低约 1.3%，其余三个组合比最快分离路径慢。

Nsight Systems 在 4070 Ti 上采集每个配置的 128 个图内迭代。两种行融合形状的 `carry_spectral_rows` 各执行 96 次，规范 CRT 和打包边界核各执行 32 次。与最快分离路径相比，512K 每步内核数由 14.50 降至 13.75，PFA9 由 12.50 降至 11.75。GPU 内核资源计数显示，最佳 512K 和 PFA9 行核每线程分别使用 62 和 64 个寄存器。[Nsight 内核计时](../../data/experiments/pm1_row_carry_0781/nsys-final-4070ti/kernel-times.json) · [资源计数](../../data/experiments/pm1_row_carry_0781/final-build/resources.txt)

双卡 GMP 校验覆盖最低 24 位 digit 门槛、指数上限、跨 Graph 尾步、近模数和高度相关输入。512K 的四至六层分别在 8 和 16 列配置下对拍。两张卡所有 2048 步样本的规范余数逐字节一致，无 Graph 的 17 步纯平方也与分离路径一致。[4070 Ti GMP 日志](../../data/experiments/pm1_row_carry_0781/final-gpu0/gmp.log) · [4060 Laptop GMP 日志](../../data/experiments/pm1_row_carry_0781/final-gpu1/gmp.log)

## Type 13 与 M31+M61 的迭代优化

独立探针设置 `ECM_PM1_EXACT_TYPE=13` 选择 M31+Goldilocks。M31 走现有二次扩域 NTT。Goldilocks 路径把同一个偶奇 word 对表示为 `(x+iy,x−iy)`，其中 `i=2^48` 且 `i²=−1`。在这组坐标中，两路频谱可逐分量相乘，共轭交换两路。探针沿用现有 Goldilocks 加权表并在 CRT 前恢复偶奇系数。Goldilocks 模数在 M31 中为 3，因此 CRT 校正只需一次 M31 常数模乘，随后用移位和加减恢复宽系数。[算术与运行入口](../../tools/experiments/cuda/pm1_exact_ntt.cu) · [加权表](../../src/ecm/stage1/cuda/ntt/weighted.cuh)

Type 13 支持 512K 和 1M 点，沿用无符号 digit 的保守上界 `2·length·(2^bpw−1)²`。当前 512K 的准入上限为 19,398,656 位，M20000003 用 1M 点。用 `python tools/test/test_pm1_crt_square.py --exe <probe> --device 0 --type13` 检查准入边界以及两个点长的 GMP 余数。[验证入口](../../tools/test/test_pm1_crt_square.py)

本地 M31+M61 的 PFA9 路径将相邻两级 radix-2 改成三次复数模乘的 radix‑4。四分之一周期旋转通过交换分量和取负完成。频域平方去掉偶奇拆包的四次模除 2，把等效的除 4 并入逆加权，512K 三域与 type 13 共用这项优化。

### 双卡计时与正确性

相同稠密 M20000003 输入，每项轮换三次，每次 2048 步平方乘 3。计时采用 CUDA event，包含首末迭代，主机 IO、预热与构图在计时外。本地探针用 Graph4，PRPLL 3161 原版内核移植探针用 Graph64。CUDA 13.3.73、sm89、驱动 610.88。二进制 SHA-256 前缀依次为本地对照 `edf94038db59`、优化版 `da0753578ed5`、type 13 原始二次坐标对照 `bc609156256a`、PRPLL 对照 `07b00636cc09`。

- 4070 Ti 的 M31+M61 PFA9 为 228.61 → 219.22 µs/iter，同配置对照为 219.52 µs/iter。Type 13 1M 的双求值表示为 373.56 µs/iter，同配置的普通二次坐标为 385.61 µs/iter。PRPLL 3161 512K 为 63.97 µs/iter。合并配置的活跃功耗为 100.9 W、SM 时钟 2610 MHz，共 26 点。[4070 Ti 样本](../../data/experiments/pm1_type13_0781/final-build-gpu0/measure.json)
- 4060 Laptop 的 M31+M61 PFA9 为 689.39 → 660.49 µs/iter，同配置对照为 675.55 µs/iter。Type 13 1M 为 1226.93 µs/iter，普通二次坐标为 1236.80 µs/iter。PRPLL 为 209.94 µs/iter。活跃功耗为 24.8 W、SM 时钟 1500 MHz，共 83 点。活跃遥测每 500 ms 采样，统计 GPU 利用率至少 25% 的样本中位数。[4060 Laptop 样本](../../data/experiments/pm1_type13_0781/final-build-gpu1/measure.json)

双卡的 2048 步规范余数在两种本地双域、旧本地对照和 PRPLL 之间逐字节一致。Type 13 的准入边界、标准和折叠末级逆变换、近模数和高度相关余数均通过 GMP。无 Graph 的高度相关输入也通过。已有 M31+M61 PFA9 双域与 512K 三域回归均通过。[4070 Ti GMP 日志](../../data/experiments/pm1_type13_0781/final-build-gpu0/) · [4060 Laptop GMP 日志](../../data/experiments/pm1_type13_0781/final-build-gpu1/)

### 与 PRPLL 的差距

4070 Ti 的 Nsight Systems 追踪统计 128 个图内迭代，并按 GPU 核函数归类。本地 M31+M61 的 GPU 核函数合计由 224.3 降到 215.1 µs/iter，前后均为 11.75 核/iter。优化后，M31 与 M61 的 `height_square` 合计 73.5 µs/iter，其中 M61 为 53.1。外层通道合计 71.8，CRT、进位和打包合计 69.9。原版 PRPLL 3161 在此前 128 步图内追踪中对应为 22.0、18.5 和 22.8 µs/iter。Type 13 的 365.1 µs/iter GPU 核函数开销中，外层通道占 145.9，尾部变换占 90.2，打包及 CRT 进位占 129.0。[本地 PFA9 节点耗时](../../data/experiments/pm1_type13_0781/nsys-4070ti/tuned.json) · [Type 13 节点耗时](../../data/experiments/pm1_type13_0781/nsys-4070ti/gold.json) · [PRPLL 3161 追踪](../../data/experiments/prpll_m31m61_probe/nsys-4070ti/) · [Nsight Graph 节点采集](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

要接近 70 µs/iter，三个阶段都需向原版预算靠近。优先重排每域的频谱布局，使中间变换正逆各只经过一次全局读写，并让 M61 高度维的行对在同一线程块内完成。PFA9 的三进制变换应在同一阶段按行重排和复用，单独测量它给尾部引入的成本。随后把宽度逆变换、CRT、段间进位和下一轮宽度正变换安排到同一块消费的数据上，减少现有行核重叠区的重复恢复。PRPLL 的 512K `3161` 在同位宽下存在 GMP 反例，本地缩短 NTT 需重新证明系数界或增加校正域。Type 13 的进一步容量与带宽实验可用 786,432 点，Goldilocks 侧复用 type 12 的三次扭转，加上 M31 侧的三点 DFT。

## PFA9 外层变换合并

PFA9 外层通道允许在一个 CUDA 线程块内完成连续 6–9 层变换。每块处理 1024 或 2048 个复数元素，首段从全局缓冲装入寄存器，段间通过共享内存交换，最后一段直接写回全局缓冲。单段使用最多三层寄存器蝶形。`ECM_PM1_EXACT_OUTER_MAX=9` 配合高度 6、三层打包时，每个域的中间正变换与中间逆变换各只提交一次外层核。遇到列跨度不足时，通道调度器缩短该段。独立探针的默认层数仍为 4。[分块内核与调度](../../tools/experiments/cuda/pm1_exact_ntt.cu)

频谱元素按两分量总宽度对齐，M31 是 8 B，M61 是 16 B。以 sm89 的 M61 九层逆变换为例，解汇编中的 61 条静态 64 位全局加载变为 29 条 128 位加载和 3 条 64 位加载，16 条 64 位全局存储变为 8 条 128 位存储。共享内存交换仍使用 128 位加载和存储。[对齐前 SASS](../../data/experiments/pm1_outer_slab_0781/build/outer-m61-inverse9.sass) · [对齐后 SASS](../../data/experiments/pm1_outer_slab_0781/aligned-build/outer-m61-inverse9.sass)

两张卡的最快配置均为 `OUTER_MAX=9`、`HEIGHT=6`、`HEIGHT_THREADS=64`、`PACK_LAYERS=3`、`CARRY_FUSED=split-shuttle`、`FUSION=joint` 和原地频谱。相同稠密 M20000003 输入、Graph4，每项交替测四轮，每轮 4096 步平方乘 3。CUDA event 从首步开始到末步结束，构图、传输和预热在计时外。NVCC 13.3.73、sm89、驱动 610.88。二进制 SHA-256 前缀为上一版 `da0753578ed5`、仅融合 `a80cfa21a7b7` 和融合加对齐 `b95941f199ca`。[样本汇总](../../data/experiments/pm1_outer_slab_0781/summary.json)

- 4070 Ti 完整迭代中位数由 218.94 降到 195.44 µs，耗时降 10.7%。保持旧配置只换对齐版为 206.48 µs，同配置改用九层融合为 196.27 µs。第二轮活跃功耗中位数为 119.6 W，SM 时钟 2610 MHz，共 48 点。[4070 Ti 四轮对照](../../data/experiments/pm1_outer_slab_0781/aligned-build-gpu0/measure.json)
- 4060 Laptop 完整迭代中位数由 660.03 降到 600.20 µs，耗时降 9.1%。保持旧配置只换对齐版为 616.20 µs。第二轮活跃功耗中位数为 27.4 W，SM 时钟 1500 MHz，共 125 点。活跃遥测为 500 ms 采样，利用率至少 25%。[4060 Laptop 四轮对照](../../data/experiments/pm1_outer_slab_0781/aligned-build-gpu1/measure.json)

4070 Ti 的 Nsight Systems 追踪取 128 个图内迭代。保持行进位配置，外层耗时由 71.58 降到 62.77 µs/iter（对齐），再降到 53.86 µs/iter（对齐加融合）。外层提交数由每步 8 次变为 4 次，完整迭代由 11.75 降至 7.75 次内核。按两域频谱大小 6.75 MiB 计算，每步外层对整份频谱的显式读写量由 54 降至 27 MiB。这一计算未计权值表、缓存和实际 DRAM 流量。最快的拆分进位配置中，`height_square` 仍为最大单项，共 72.65 µs/iter。[优化前追踪](../../data/experiments/pm1_outer_slab_0781/nsys-4070ti/build-baseline.json) · [同配置九层追踪](../../data/experiments/pm1_outer_slab_0781/nsys-4070ti/aligned-build-max9.json) · [最快配置追踪](../../data/experiments/pm1_outer_slab_0781/nsys-4070ti/aligned-build-winner.json)

双卡通过 6–9 层的 GMP 对拍，覆盖近模数、高度相关输入、Graph 尾步及无 Graph 路径。所有长跑配置和两张卡的 4096 步规范余数均逐字节一致。原有 PFA9、512K 三域和 type 13 回归也通过。可用 `tools/test/test_pm1_crt_square.py --exe <probe> --device 0 --outer-slab` 运行针对性检查。[验证入口](../../tools/test/test_pm1_crt_square.py)

## PFA9 尾部拆分与 25 µs 阶段预算

`ECM_PM1_EXACT_HEIGHT_RADIX9=split` 将尾部原先每线程完成的双频点九点 DFT 拆成两个三点阶段，在同一 CUDA 线程块中用共享内存交换结果。第二阶段保留转置后的九路谱，每线程只处理一个谱面的共轭频率对，随后按相反顺序执行逆变换。沿用 PFA9 的权值、CRT、逆变换归一化和同一高度核的全局读写边界。`register` 仍为默认。sm89 的 M61 寄存器由 140 降到 52 个/线程，M31 由 80 降到 39，均无本地内存溢出。最优配置为高度 6、128 线程、九层外变换、三层打包和 `split-shuttle`。[尾部内核](../../tools/experiments/cuda/pm1_exact_ntt.cu) · [资源计数](../../data/experiments/pm1_stage_budget_0781/build/radix9-resources.txt)

M20000003 使用同一稠密余数与 Graph4，每项轮换四轮、每轮 4096 步平方乘 3。CUDA event 计时覆盖完整迭代，主机传输、构图和预热在计时外。NVCC 13.3.73、sm89、驱动 610.88。上一版、尾部拆分版和带 L2 对照的二进制 SHA-256 前缀分别为 `b95941f199ca`、`5de08fcf23d9` 和 `6f6485854fda`。拆分版测量的活跃遥测中位数分别为 4070 Ti 的 126.2 W、2610 MHz（34 点），以及 4060 Laptop 的 26.4 W、1500 MHz（96 点）。L2 对照分别为 130.3 W、2610 MHz（57 点）及 29.0 W、1500 MHz（159 点）。每 500 ms 采样，活跃阈值为 25% GPU 利用率。[双卡样本汇总](../../data/experiments/pm1_stage_budget_0781/summary.json)

- 4070 Ti 完整迭代由 196.01 降至 184.45 µs，4060 Laptop 由 600.21 降至 584.65 µs。继续用 64 线程运行拆分版分别为 198.37 和 619.60 µs，表明该布局需要重新选线程数。双卡的正常、近模数和高度相关余数均通过 GMP，含 Graph 尾步和无 Graph 路径。所有 4096 步样本余数逐字节一致。[4070 Ti 样本](../../data/experiments/pm1_stage_budget_0781/build-gpu0/measure.json) · [4060 Laptop 样本](../../data/experiments/pm1_stage_budget_0781/build-gpu1/measure.json)
- 4070 Ti 的 128 步 Nsight 节点样本中，尾部从 75.11 降至 61.34 µs/iter，其中 M61 为 42.00、M31 为 19.34。外层为 55.25，进位与打包为 63.61。PRPLL 3161 512K 的参考阶段为尾部 22.0、外层 18.5、融合进位 22.8 µs/iter。两种形状的系数范围与内部数据流各自见前文。[基线节点](../../data/experiments/pm1_stage_budget_0781/nsys-4070ti/build-baseline.json) · [拆分节点](../../data/experiments/pm1_stage_budget_0781/nsys-4070ti/build-split.json) · [PRPLL 参考](../../data/experiments/prpll_m31m61_probe/nsys-4070ti/kernel-times.json)
- M61 频谱设置 4.5 MiB 的 L2 驻留窗口，4070 Ti 外层为 55.35 → 55.34 µs/iter，未保留这项试验改动。折叠最后一级逆变换后，外层降至 53.24 µs，进位与打包升至 82.32 µs。当前行融合的外层为 53.83 µs，进位与打包为 66.93 µs，完整迭代在两张卡均慢于最快拆分路径。[L2 节点](../../data/experiments/pm1_stage_budget_0781/nsys-4070ti/l2-build-split_l2.json) · [末级折叠节点](../../data/experiments/pm1_stage_budget_0781/nsys-4070ti/l2-build-carry_terminal.json) · [行融合节点](../../data/experiments/pm1_stage_budget_0781/nsys-4070ti/l2-build-carry_rows.json) · [CUDA L2 策略](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)

### 达标所需的数据流

- **尾部 ≤25 µs。** 当前 M61 单域就需 42.00 µs。先用每域 256 或 512 点的行对构建寄存器微块，把二进制蝶形与相邻的三点交换合并，过渡层用 warp 交换，减少目前四次独立的三点共享内存同步。按 M61 约 15 µs、M31 约 10 µs 分配目标。在同样是 512K 的 M20000003 上，合法均衡输入的第零加权系数可达 M31×M61 的 5.18 倍，单靠两个模数的中心 CRT 无法保证正确。要移除 PFA9，须先设计并验证校正域或另一组字段的精确界。[系数计算](../../data/experiments/pm1_stage_budget_0781/crt-capacity.json)
- **外层 ≤25 µs。** 当前每域正逆各一趟，满频谱的显式读写合计 27 MiB。若全部保留，在 25 µs 内需要约 1.13 TB/s 的有效频谱搬运速率，未计权值与算术。优先合并打包与第一段外变换，使首段频谱少一次写和一次读。逆向与进位共用同一行布局，减少尾部到进位间的完整写读。优化按实际字节、显存流量和完整迭代共同比较。
- **进位与打包 ≤25 µs。** 当前 CRT 约 30.80 µs，打包约 29.73 µs。将末级逆蝶形的成对输出、CRT、段内进位与下一轮加权装入放在同一个 CTA 的条带内。跨段只传递进位，规范余数仅在导出或校验边界生成。为冗余 digit 建立系数界，并保留跨段传播与环回的 GMP 对拍。验收时同时看三段和及完整迭代，避免把 CRT 的重复工作转移到其他计时组。

## 768K 3161 的亚 100 µs 探针

独立 CUDA 执行器可以导入 PRPLL 的 768K 3161 计划。它沿用原版 M31 和 M61 内核，以七核图调度稳态迭代，并自行分配数据、转换规范余数、调度纯平方与平方乘 3。768K 形状用 Good–Thomas PFA3，工作组在中间变换中处理奇基数。[PRPLL 形状定义](https://github.com/gwoltman/gpuowl/blob/6dd3d86112bc40f74fb4d280b830eae5c847b07d/src/FFTConfig.h) · [独立执行器](../../tools/experiments/cuda/prpll_m31m61_native_probe.cpp)

`--check-crt-bound` 在提交 CUDA 工作前限制系数上界。令 `b=ceil(p/N)`，给含延后进位的每个 signed digit 留出 `2^(b+1)` 的绝对值范围，以 `2·N` 覆盖系数乘积和对齐，再留乘 3 的空间。执行器要求保守上界小于等于 `2^90`，低于中心 CRT 的一半容量。M20000003 的 768K 计划得到 `crt_bound_bits=77`，512K 计划会被拒绝。运行后还检查读回 digit 的范围。此选项检查几何与读回范围，融合内核的中间表示需要满足同一范围假设。它不逐步读取 GPU digit。[容量检查](../../src/ecm/stage1/cuda/ntt/prpll_plan_runtime.h)

```powershell
$root = 'data/experiments/pm1_3161_under100_0781'
$exporter = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_probe.ps1 `
    -Revision 6dd3d86 -NativePlan -Build "$root/build_export"
$native = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_native_probe.ps1 `
    -Build "$root/build_native"
$seed = 'data/experiments/prpll_m31m61_probe/bench.bin'
python tools/bench/run_prpll_m31m61_probe.py --exe $exporter --exp 20000003 --device 0 `
    --fft '1:512:3:256:202' --uses 'INPLACE=1,L2PERSIST=1' --input $seed `
    --output "$root/export/unused.bin" --run-dir "$root/export" --export-plan "$root/plan"
& $native "$root/plan" $seed "$root/result.bin" 0 32768 3 16 --check-crt-bound
```

两张卡先扫形状与若干寄存器、权值表及条带配置，再给两个胜出计划扫 Graph16/32/64/128/256。最终各条件交错三轮，CUDA event 覆盖首步至末步，排除构图、上传、下载和预热。使用同一稠密 M20000003，CUDA 13.3、sm89、驱动 610.88。独立执行器 SHA-256 前缀为 `56d1a0cd12b5`，原版宿主对照为 `b907297d3349`。

- 4070 Ti 选择 `1:512:3:256:202`、Graph16，每轮 32,768 步。独立图平方乘 3 为 **84.34 µs/iter**，混合为 **84.40 µs/iter**，同形状原版宿主对照为 87.57 µs/iter。活跃遥测中位数为 206.2 W、2610 MHz，共 61 点。[形状扫描](../../data/experiments/pm1_3161_under100_0781/sweep-gpu0/summary.json) · [完整对照](../../data/experiments/pm1_3161_under100_0781/final-gpu0/summary.json)
- 4060 Laptop 选择 `1:256:3:512:202`、`NTT_WEIGHT_TABLE=3,REGCF3161=8`、Graph256，每轮 16,384 步，分别为 **278.23、277.17、278.11 µs/iter**。活跃遥测中位数为 34.9 W、1500 MHz，共 109 点。两卡均每 500 ms 采样，按至少 25% GPU 利用率筛选，合并同轮的三种运行方式。[形状扫描](../../data/experiments/pm1_3161_under100_0781/sweep-gpu1/summary.json) · [完整对照](../../data/experiments/pm1_3161_under100_0781/final-gpu1/summary.json)

双卡均通过单步、稠密、近模数、768K 相关输入、已知 512K 反例、混合序列和拆段重启的 GMP 比较。长样本的固定平方乘 3 余数与本地精确 PFA9 逐字节一致。4070 Ti 的 128 步稳态图节点中，外层、尾部和融合进位分别为 **20.81、30.60、31.15 µs/iter**。[768K 节点计时](../../data/experiments/pm1_3161_under100_0781/nsys-4070ti/bounded-768k.json)

纯本地 PFA9 增加 `ECM_PM1_EXACT_CARRY_FUSED=rows-direct`，让现有外层逆变换完成末级蝶形，再由行进位直接加载系数并进行 CRT 和后续打包。M20000003、Graph4、每轮 4096 步平方乘 3，交错四轮。4070 Ti 的 8 列 `rows-direct` 为 **180.42 µs/iter**，同轮 `split-shuttle` 为 184.58，折叠末级逆变换的 `rows` 为 185.58。4060 Laptop 的 8 列 `rows-direct` 为 596.41，最快为 `split-shuttle` 的 584.59。双卡合并配置的活跃遥测分别为 120.8 W、2610 MHz（25 点）及 27.2 W、1500 MHz（82 点），采样口径同上。纯本地二进制 SHA-256 前缀为 `4b5f216e3d45`，所有长跑余数逐字节一致。4070 Ti 追踪中，采用 `rows-direct` 后，行融合核从 48.77 降至 42.07 µs/iter，外层从 54.29 增至 57.97。新增模式为独立探针选项。[双卡汇总](../../data/experiments/pm1_3161_under100_0781/summary.json) · [本地节点对照](../../data/experiments/pm1_3161_under100_0781/nsys-4070ti/local-rows.json)

<a id="prpll-plan-export"></a>

## P−1 Stage1 的 PRPLL 71 与 74 后端

本节性能数据来自早期导出计划的实验。当前 worker 由内建规划器生成 V4，使用方法见 [调优文档](../usage/TUNE.md)。实验的类型 71 执行 FFT3161，类型 74 执行 FFT323161。实验计划由固定 PRPLL 源码导出，包含 CUDA 映像、权值、各阶段的启动参数和双操作数乘法。worker 在 CUDA 上运行四位 Graph 和 Gerbicz 通用模乘，校验边界把规范余数交给共用存档逻辑。类型 71 和旧版 V2 计划要求 `2*ceil(p/N)+ceil(log2(N))+5 ≤ 90`。类型 74 的 V3 计划记录 `FFTConfig::maxExp()`，并在融合进位及分离进位中检查 FP32 恢复。V2 的宽位任务可以重导出 V3 计划。[执行入口](../../src/ecm/stage1/cuda/ntt/pm1_prpll.cpp) · [计划导出](../../tools/experiments/cuda/prpll_m31m61_probe.inc)

V3 的每个进位核检查 FP32 近似商和舍入残差，残差上限为 `0.375`。商的上限根据最短 digit 位数和是否乘 3 计算，为 signed 22 位恢复与 64 位进位留余量。超限时设置粘滞标志。worker 在发布 Gerbicz 块之前读取标志。触发检查或反复 Gerbicz 失败时丢弃当前块，从最后一个已验证状态回退到 Goldilocks。`maxExp` 和 FP32 检查构成运行时准入，这一路径仍依赖 PRPLL 的经验位宽表及 Gerbicz，尚无对任意输入的 FP32 前向误差证明。[CUDA 检查](../../third_party/prpll/src/cl/ecm_hybrid_guard.cl) · [计划加载与检查](../../src/ecm/stage1/cuda/ntt/prpll_plan_runtime.h)

```powershell
$root = 'data/experiments/prpll_plans'
$exporter = powershell -NoProfile -ExecutionPolicy Bypass -File tools/build/test/build_prpll_m31m61_probe.ps1 `
    -Revision 6dd3d86 -NativePlan -Build "$root/build_export"
python tools/bench/run_prpll_m31m61_probe.py --exe $exporter --exp 19561309 --device 0 `
    --fft '4:256:3:256:202' `
    --run-dir "$root/export-0-74" --export-plan "$root/plans/0/74/19561309"
```

隔离探针导出 71 时用 768K 的 `1:512:3:256:202`，并使用独立目录 `plans/0/71/19561309`。[双卡正确性验证入口](../../tools/test/test_pm1_stage1_prpll.py) · [稳态测量入口](../../tools/bench/bench_pm1_steady.py)

M20000003 的两张卡均以 768K 验证 71 和 74。4070 Ti 使用 `*:512:3:256:202`，4060 Laptop 使用 `*:256:3:512:202`。导出器源自 PRPLL `6dd3d86112bc`，SHA-256 前缀 `73cacec6298e`。隔离探针 `d27d8ee8115c` 用 Graph16 对同一稠密输入执行 8192 步交替的纯平方和平方乘 3，每种卡和类型运行三次。GPU event 覆盖首步至末步，排除建图、初始传输、下载和校验。驱动 610.88、CUDA 13.3.73、sm89。隔离计时未记录独立功耗。

- **4070 Ti** 的单步中位数为 71 的 84.51 µs、74 的 106.02 µs。真实 P−1、B1=3,000,000 的单路稳态墙钟分别为 **10,704、8,653 iter/s**，Goldilocks 类型 1 为 **5,318 iter/s**。三种模式的活跃功耗中位数分别为 210.0、207.7、171.7 W，样本数 48、60、97，SM 时钟为 2610 MHz。[最终复测](../../data/experiments/pm1_prpll_71_74/steady-final/)
- **4060 Laptop** 的单步中位数为 71 的 279.15 µs、74 的 340.09 µs。真实任务分别为 **3,464、2,849 iter/s**，类型 1 为 **1,570 iter/s**。活跃功耗中位数分别为 38.2、38.2、36.7 W，样本数 150、182、330，SM 时钟为 1500 MHz。[最终复测](../../data/experiments/pm1_prpll_71_74/steady-final/)

每个生产条件测一个长任务，在第 65,536 个已验证 iter 之后取连续两个验证间隔，共 131,072 个生产迭代。墙钟包括 Gerbicz 检查和已验证进度报告，排除启动和停止时写存档。遥测每 500 ms 采样，以 ≥25% GPU 利用率为活跃条件。最终复测使用 ECM-ELF `0.79.0`、SHA-256 前缀 `dc050c35ab1b`，类型 1 基准取同版早一轮的 `c937f287fb9d`。两者均为原生 CUDA worker 的 128-tier 开发构建，该 tier 只约束 ECM 内核。六次测试都在 `k=262145/4328111` 安全停止，规范余数 SHA-256 一致，前缀为 `964a1415145b`。[类型 1 基准](../../data/experiments/pm1_prpll_71_74/steady/)

同指数、同 B1 的独立 PRPLL `7b41a4f`（SHA-256 `9b54e8e9e877`）在 4070 Ti 采用调优后的 384K `4:256:3:256:202`，连续四个 50,000 iter 的间隔测得 **15,181 iter/s**，程序报告的速率中位数为 15,198 iter/s。活跃遥测功耗中位数 176.7 W，共 109 点。[PRPLL 生产对照](../../data/experiments/pm1_prpll_71_74/steady-final/prpll-gpu0-tm9gewex/measure.json)

双卡十二份 8192 步隔离结果逐字节一致。两种计划均通过近模数、768K 相关 digit、原 512K 反例三种输入的 GMP 对照。生产测试以 B1=4096 在 `k=579/5950` 停止后交换后端，所得 Prime95 v8 文件在双卡均与 Goldilocks 一致。关闭迭代 Graph 后，B1 从 7 扩到 9 的稠密余数通过独立模幂，覆盖通用模乘。越界的 512K 计划在启动算术前被拒绝。Prime95 31.07b1 导入 `.add` 和 v8 存档副本，以零次 Stage 1 变换直接进入并完成 Stage 2。[正确性日志](../../data/experiments/pm1_prpll_71_74/regression-final/) · [Prime95 接收日志](../../data/experiments/pm1_prpll_71_74/prime95-screenlog/screen.log)

V3 使用 `4:256:3:256:202` 复算生产任务 M19561309、B1=1,500,000。4070 Ti 完成 2,164,262 次迭代，Gerbicz 零错误，Prime95 `mJ561309` 与原始生产存档逐字节相同。整项墙钟 150.89 秒（14,343 iter/s，含初始化、校验、GCD 和存档），已验证进度的报告速率中位数为 14,907 iter/s。CUDA 13.3、驱动 610.88，worker SHA-256 `5eb08e681fc9`，计划导出器 `3e6bc77ad21e`。GPU 利用率至少 25% 的 289 个 500 ms 样本中，功耗和 SM 时钟中位数为 186.6 W 和 2610 MHz。相同存档余数的隔离 Graph16 测试每组 3 次、每次 8192 步混合迭代，CUDA event 中位数由 62.45 变为 62.79 µs/iter。双卡在 M19561309 的相关 digit 输入上均触发回退，并生成与 Goldilocks 相同的 B1 扩展存档。4060 Laptop 的 M20000003 补测也触发回退，结果与精确后端一致。[完整复算](../../data/experiments/pm1_prpll_guard_final_0791/verified/full-production-reference/measure.json) · [隔离计时](../../data/experiments/pm1_prpll_guard_final_0791/verified/isolated.json) · [双卡回归](../../data/experiments/pm1_prpll_guard_final_0791/verified/regression/)
