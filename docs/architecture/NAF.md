# Edwards Stage1 的窗口 NAF

NAF 是 **Non-Adjacent Form**（非相邻形式）。窗口 NAF 把标量的二进制表示重编码为带符号的奇数数字，使大部分列只做倍点。CPU GMP、IFMA、GWNUM 和 CUDA CGBN 均可在 Edwards 点坐标上运行该算法。Edwards CUDA NTT 按 tune 表选取原生 2XY NAF 窗口，也可固定窗口。自动窗没有可用测量时回退至 Montgomery x-only 阶梯。见 [NTT 的原生 Edwards NAF 数据流](../performance/STAGE1_MERSENNE_NTT.md#原生-edwards-naf-的参考数据流)。

## 从标量到点乘

ECM-ELF 对 Edwards 构造同一个整数标量 $s=48\operatorname{lcm}(1,\ldots,B_1)$。实际进 Stage1 的模数 $N$、曲线参数 $d$ 和 sigma 决定基点及点算术，标量和编码可在不同曲线间共用。若 $L=\operatorname{bitlen}(s)$，则 $L\approx B_1/\ln 2$。精确位数由实际 LCM 决定。见 [共用标量入口](../../src/common/stage1/cached_scalar.h#L13)、[CPU Edwards 构造标量](../../src/cpu/stage1/edwards/workflow.cpp#L1476) 和 [CUDA Edwards 构造标量](../../src/cuda/stage1/edwards/workflow.cpp#L226)。

给定宽度 $w$，非零数字 $d_i$ 为满足 $|d_i|<2^{w-1}$ 的奇数，标量值为 $s=\sum_i d_i2^i$。标准窗口编码从低位处理。当前剩余值为奇数时，取模 $2^w$ 的有符号代表，减掉该数字，再除以 2。这个代表的选择使接下来的 $w-1$ 列为零。实际执行从高列向低列扫描，初始点为恒等点，每列先做 $R\gets[2]R$，若 $d_i\ne0$ 再做 $R\gets R+[d_i]P$。例如 $31=2^5-1$，w3 的从高到低数字为 `1,0,0,0,0,-1`，依次得到 $P,2P,4P,8P,16P,31P$。字典只存正奇数倍点，负点在使用时按 Edwards 坐标规则取反。见 [点和坐标公式](../reference/ECM_EDWARDS_MATH.md#3-naf-标量乘法)、[CUDA 编码](../../src/common/stage1/scalar.cpp#L394) 和 [CPU 编码](../../src/cpu/stage1/edwards/ecm_edwards_cpu.cpp#L214)。

最高位进位或高位合并可能改变实际列数 $L_w$。CUDA 使用居中的低位窗口编码。CPU 按源自 Prime95 的逐位构造处理前缀和进位。CPU 稠密与打包表示保留相同的 CPU 数字顺序。记录过的列号始终要和生成它的后端、算法及窗口配套；跨实现验证比较归一化末点和真因子。见 [NAF 单元测试](../../test/stage1/edwards_naf_test.cpp) 和 [CPU 与 CUDA 对拍](../../test/stage1/test_edwards_naf_memory.py)。

## 点字典与执行成本

实际窗口 $w$ 对应 $m=2^{w-2}$ 项 $P,3P,\ldots,[2^{w-1}-1]P$，最大奇数倍点的乘数为 $k_{\max}=2m-1=2^{w-1}-1$。先倍点生成 $2P$，再反复加 $2P$ 生成奇数倍。表索引为 $(|d_i|-1)/2$。CUDA 支持显式窗口 w2–w12，CPU 支持 w3–w12。

| 窗口 $w$ | 字典项数 $m$ | 最大乘数 $k_{\max}$ |
| ---: | ---: | ---: |
| 2 | 1 | 1 |
| 3 | 2 | 3 |
| 4 | 4 | 7 |
| 5 | 8 | 15 |
| 6 | 16 | 31 |
| 7 | 32 | 63 |
| 8 | 64 | 127 |
| 9 | 128 | 255 |
| 10 | 256 | 511 |
| 11 | 512 | 1023 |
| 12 | 1024 | 2047 |

对原生 Edwards NTT，这个范围是建表归一化时检查的正奇数倍点范围。若某一表项的投影分母与模数有真公因子，可在主循环前检出。Stage1 主循环仍计算完整标量的点乘，末点可检出建表阶段未发现的因子。见 [M16319 实例](#m16319-在字典归一化时检出因子)。

各后端的点表和运算边界如下。

| 后端 | 字典布局 | 基本倍点 | 非零列额外成本 |
| --- | --- | ---: | ---: |
| CPU GMP 定长／IFMA | 仿射 $(x,y,dxy)$ | $4S+3M$ | 约 $8M$ |
| CUDA CGBN HWCD | 投影 $(X,Y,Z,dT)$ | $4S+3M$ | $10M$ |
| CUDA CGBN 2XY | 同一投影字典 | $3S+4M$ | $10M$ |
| CUDA NTT 原生 2XY | 仿射 $(x,y,dxy,x+y)$ 的预变换频谱 | $3S+4M$ | $8M$ |

$S$ 和 $M$ 分别代表一次模平方和模乘，表中未计模加减、坐标搬运及设备调度。HWCD 通过平方求 $2XY$。2XY 直接相乘，省掉一次平方及部分加减，多做一次模乘。CPU 和 GPU 在非零列为加点补算倍点的扩展坐标 $T$。CPU 仿射加点通常跳过输出 $T$，收尾或诊断需要完整点时另计。CGBN 每个非零列含补算 $T$ 的一次模乘和投影加点的九次模乘。切片末尾为零列时，CGBN 另补一次 $T$，供写回和快照保持 $XY=ZT$。见 [CPU GMP 点算术](../../src/cpu/stage1/edwards/ecm_edwards_cpu.cpp#L323)、[IFMA 主循环](../../src/cpu/stage1/edwards/simd_edwards.cpp#L908)、[CGBN 倍点](../../src/cuda/stage1/edwards/naf.cuh#L38) 和 [缓存加点](../../src/cuda/stage1/edwards/point.cuh#L70)。

两条 CUDA 路径只在主循环中求 $E$ 时分支。HWCD 的 $(X+Y)^2-X^2-Y^2$ 在已有 $X^2$、$Y^2$ 的基础上执行一次模加、一次模平方和两次模减。2XY 的 $2(XY)$ 执行一次模乘和一次模加。默认 CGBN 模平方和模乘调用同一个 Montgomery 乘法核心，只有平方的两个输入相同。2XY 在源码层面省去两次模减，实际收益还受编译后的关键路径和寄存器分配影响。建字典时两条路径都用 HWCD。见 [CGBN Montgomery 算术](../../third_party/cgbn/include/cgbn/impl_cuda.cu#L1027) 和 [两卡配对基准](../performance/STAGE1.md#cuda-edwards-倍点-hwcd-与-2xy)。

`[stage1] edwards_doubling` 配置新 CUDA CGBN Edwards NAF 批次。0 为 HWCD，日志显示 `doubling=4`。1 为 2XY（默认），日志显示 `doubling=5`。TOML 省略此项时，旧环境变量 `ECM_EDWARDS_DBL_ALGO=4|5` 仍可选用原内部编号。TOML 设置只用于新批次，断点续跑读取已存编号。显式设置旧环境变量时仍会检查它与存档是否匹配。CPU、CUDA NTT 和 Edwards binary 路径不使用此 TOML 键。见 [配置参考](../ECM_TOML_REFERENCE.zh-CN.md#edwards_doubling) 和 [运行时选择](../../src/cuda/stage1/edwards/workflow.cpp#L341)。

CPU 建表做批量模逆以得到仿射项，GMP 每条曲线、IFMA 每个 lane 各处理自身分母，非单位分母需检查因子或走已有回退路径。CGBN 的字典留在投影坐标，预存 $dT$ 使每次加点省掉一乘。对 $m>1$，CGBN 建表中的点算术为一次完整倍点、一次 $2P$ 的 $dT$ 预乘、$m-1$ 次缓存加点及 $m$ 次写入字典前的预乘，合计 $4S+(10m-4)M$，另计 Montgomery 域转换。$w=2$ 只需基点一项，准备核跳过 $2P$ 的构造。见 [CUDA 字典核](../../src/cuda/stage1/edwards/naf.cuh#L6) 和 [CPU IFMA 建表](../../src/cpu/stage1/edwards/simd_edwards.cpp#L767)。

原生 CUDA NTT 的 2XY 倍点先算 $X^2$、$Y^2$、$Z^2$ 和 $XY$，再做三个输出乘法。非零列额外算一个输出乘法以得到 $T$，再做 7 次字典混合加点乘法，其中 4 次使用预计算的字典频谱。字典已把曲线参数 $d$ 乘入，主循环使用该字典项完成乘法。频域融合可改变实际指令数和变换调度，这里按点公式统计逻辑模运算。 [NTT 倍点与加点](../../src/cuda/stage1/ntt/ladder.cu#L2591) · [字典构造](../../src/cuda/stage1/ntt/ladder.cu#L2626)

### 按 NAF 列换算算术吞吐

NAF 从低位编码。写入非零列时，当前奇数 $x$ 减去选出的带符号数字 $d$ 后可被 $2^w$ 整除，因此接下来至少有 $w-1$ 列零。走完这段必然的零列后，若把剩余整数的奇偶近似视为均匀，每多遇到一个偶数就再写一列零。找到下一个奇数前平均还会多写一列零。两个非零列的平均间隔于是约为 $1+(w-1)+1=w+1$ 列，长标量的非零占比近似为 $1/(w+1)$。实际比例取决于标量和窗口。 [CUDA 主机编码器](../../src/common/stage1/scalar.cpp#L394)

模乘 $M$ 和模平方 $S$ 各计作 1 MAD。设 $L_w$ 为实际 NAF 列数，$A_w$ 为非零列数，$\rho=A_w/L_w$。

- **w0 (无 NAF)** 使用 Montgomery x-only 阶梯，每 bit 固定为 $6M+4S=10$ MAD。最高位用于初始化，表中统计其余 bit 及其中的置位数。置位率不影响每 bit 的成本。 [阶梯成本](STAGE1.md#迭代口径与算术计数) · [生产 bit 计数](../../src/cuda/stage1/ntt/workflow.cpp#L411)
- **原生 Edwards NAF** 每 iter 处理一列，平均成本为 $4M+3S+8\rho M$，即 $7+8\rho$ MAD/iter。w8 的 $\rho\approx 1/9$，因此约为 **7.89 MAD/iter**。每曲线主循环共计 $3L_w S+(4L_w+8A_w)M$。 [NTT 倍点与加点](../../src/cuda/stage1/ntt/ladder.cu#L2591)

以 PRP 或 P−1 Stage1 主循环的一次模平方为 1 MAD，排除校验、建表等额外开销，**原生 Edwards NAF w8 每 iter 的逻辑模运算量约为一次模平方的 7.89 倍**。实测耗时还取决于模乘和模平方的相对成本、频谱复用与批量并行。

将聚合的曲线·列/s 乘以平均 MAD/列，可得逻辑模运算/s。完整生产标量从 `stage1_ntt_edwards_naf` 读 `additions / columns`，tune 样本用 `sample_nonzero / block_steps`，组内重复同一块时比例相同。 [生产列统计](../../src/cuda/stage1/ntt/workflow.cpp#L732) · [调优块统计](../../src/cuda/stage1/ntt/tune.cpp#L358)

下表使用 $B_1=1{,}000{,}000$ 的生产 Edwards 标量 $48\operatorname{lcm}(1,\ldots,B_1)$。最后一列以同一标量的 w0 主循环总运算量为 100%，按各窗口的 $7L_w+8A_w$ 除以 w0 总运算量。

| NAF $w$ | 总列数或 bit 数 | 非零列或置位数 | 非零占比 | 平均 MAD/列或 bit | 总运算量（w0 = 100%） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0（无 NAF） | 1,442,104 | 720,672 | 49.9736% | 10.0000 | 100.0000% |
| 2 | 1,442,105 | 480,031 | 33.2868% | 9.6629 | 96.6295% |
| 4 | 1,442,105 | 288,207 | 19.9852% | 8.5988 | 85.9882% |
| 6 | 1,442,106 | 205,953 | 14.2814% | 8.1425 | 81.4252% |
| 8 | 1,442,100 | 160,094 | 11.1014% | 7.8881 | 78.8809% |
| 10 | 1,442,106 | 131,111 | 9.0916% | 7.7273 | 77.2734% |
| 12 | 1,442,096 | 110,901 | 7.6903% | 7.6152 | 76.1518% |

`naf_work` 接收整数 B1 和一个或多个窗口，调用生产标量构造器与 `EcmEdwardsNaf`，输出 CSV。总步数、非零数和总 MAD 以原始整数输出，占比和平均值由这些整数分别计算。工具只使用 CPU 和 GMP。 [计数工具源码](../../tools/stat/naf_work.cpp)

```powershell
cmake --build build_local/stage1 --config Release --target naf_work
.\build_local\stage1\naf_work.exe 1000000 0 2 4 6 8 10 12
```

对比不同窗口时采用各自的实际 $L_w$。CGBN HWCD 循环约为 $4L_wS+(3L_w+10A_w)M$，加上上述片末修正。CPU 对应的乘法项约为 $3L_w+8A_w$。在列数近似不变时，窗口从 $w$ 加一位，预计少做约 $L_w/((w+1)(w+2))$ 次加点，字典增加 $2^{w-2}$ 项。

**M57097 生产算例。** RTX 4070 Ti、ECM-ELF 0.73.14、$B_1=5{,}200{,}000$、w10、2560 点加权 NTT、125 条曲线、Graph64。完整标量有 7,502,263 列，其中 681,864 列非零，占 9.089%。每条曲线共计 57,970,753 次逻辑模运算，平均 7.727 次/列。该批从第 274,578 列恢复，剩余 7,227,685 列的设备时间为 2,502.828 秒，整批约 360,976 曲线·列/s。这是一个恢复样本，设备主循环计时排除准备和读回，未采集功耗。换算该区间的精确逻辑模运算/s 时使用区间内的非零列数。 [生产日志摘录](../../data/experiments/stage1_m57097_iter/production_excerpt.log)

LL 的一次递推以一次模平方为核心。PRP 每步推进一次模平方，另有块间校验。GPUOWL 独立 P−1 Stage1 每个指数位做一次平方，置位时还融合乘以 3，并有分块校验。对照这些程序时，按实际统计对象标明曲线·列/s、曲线·bit/s 或逻辑模运算/s。实测算术速度须核对模数、设备、并行和计时边界。 [GIMPS 的 LL 递推](https://www.mersenne.org/various/math.php) · [GPUOWL PRP 基准](../../.refactor/gpuowl/src/Gpu.cpp#L3221) · [GPUOWL P−1 主循环](../../.refactor/gpuowl/src/Gpu.cpp#L4810) · [同位宽模平方对照](../performance/STAGE1_MERSENNE_NTT.md#500-万位的生产吞吐与独立模平方)

## M16319 在字典归一化时检出因子

0.63.15 的窗口矩阵以完整的 $N=2^{16319}-1$ 运行原生 Edwards 2XY NAF（Atkin–Morain，`param = "e"`）。输入为 $B_1=B_2=4096$，只做 Stage1。每批用固定的连续 sigma 26–41，共 16 条曲线。RTX 4070 Ti 和 RTX 4060 Laptop 各测 w8、w10、w12 三次，均使用主机 GMP 建表、1024 点加权 NTT、最大 digit 宽度 16 bit 和 Graph 上限 16。相同 sigma 对应相同的曲线和基点，各窗口的 NAF 数字都表示 $48\operatorname{lcm}(1,\ldots,4096)$。见 [窗口矩阵](../performance/STAGE1_MERSENNE_NTT.md#原生-edwards-ntt-窗口矩阵)。

字典在 NAF 列扫描前生成全部奇数倍点。记第 $j$ 项 $[(2j+1)]P$ 的投影分母为 $Z_j$。批量仿射化先求 $Q=\prod_{j=0}^{m-1}Z_j\bmod N$ 的逆元。若 $1<\gcd(Q,N)<N$，即可记录真因子。若 $\gcd(Q,N)=N$，代码逐项检查 $\gcd(Z_j,N)$，尝试分离真因子。对某个素因子取模时，只要有一个 $Z_j$ 化为零，便无法对该项做仿射归一化。字典会检查每一项，即使对应的奇数从未出现在本次 NAF 编码中。见 [主机建表与批量求逆](../../src/common/stage1/ntt/dictionary.h#L74)。

逐项复算得到 sigma 36 的首个非单位分母来自 $[455]P$（第 228 项），sigma 35 的来自 $[2035]P$（第 1018 项）。两项的分母与 $N$ 的最大公约数均为 130553。w8、w10、w12 分别覆盖最大奇数 127、511、2047，所以两条曲线会在不同位置检出同一因子。这次复算确定的是投影分母首次失去可逆性。若要求对应有限域上的点阶，还需单独计算。

| 窗口 | sigma 35 的检出阶段 | sigma 36 的检出阶段 | 进入 GPU 主循环的曲线数 |
| --- | --- | --- | ---: |
| w8 | Stage1 末点 | Stage1 末点 | 16 |
| w10 | Stage1 末点 | 字典归一化 | 15 |
| w12 | 字典归一化 | 字典归一化 | 14 |

主机建表命中后，该 sigma 直接进入 Stage1 因子结果。其余曲线运行到末点，计算 Montgomery 映射分母 $Z-Y$ 与 $N$ 的 GCD。18 次运行逐 sigma 一致，sigma 27 和 31 返回 270811405193137，其余 14 条返回 130553，两个数均经整除验证。窗口改变了运行中的分母检查点，三个窗口都在 Stage1 返回同一组结果。比较主循环时须使用实际发射曲线数。见 [建表结果分派](../../src/cuda/stage1/ntt/workflow.cpp#L1013) 和 [末点检查](../../src/cuda/stage1/ntt/workflow.cpp#L1024)。

逐项复算见 `data/experiments/stage1_ntt_naf_windows_06315/verify_m16319.log`。原始运行证据为同目录下 `full/gpu{0,1}/a0-p16319-l1024-c16-w{8,10,12}-s0-r{0,1,2}/` 内的 `driver.log` 和 `point.save`。

## Prime95 对照

本地比较采用 Prime95 v31.06 build 1 的 `ecm.cpp`。其 Edwards Stage1 可拆成若干由 `ecm_calc_exp` 形成的指数块，每块先估字典大小，最高位的第一个奇数倍从字典直接读出作为累加点。编码时把非零位标记写回指数缓冲区，另分配约 $\lceil L/8\rceil$ 字节保存索引和符号。字典项数 $m$ 可为任意有效整数。ECM-ELF 对完整 $s$ 编码，从恒等点逐列扫描，以 $w$ 决定 $m$。两套实现的工作游标和字典配置需分别解释。见 [Prime95 编码](../../.refactor/p95v3106b01.source/ecm.cpp#L4803) 和 [指数分块](../../.refactor/p95v3106b01.source/ecm.cpp#L7546)。

Prime95 估算随字典项数变化的 GWNUM 变换数

$$
F(m)=a\,m+\frac{bL}{\log_2 m+3}.
$$

普通 Edwards 用 $(a,b)=(27,14)$，twisted Edwards 用 $(29,16)$。程序先寻找模型下的较优项数，再按 `DictionaryMemory` 默认 256 MiB 限制到 $\lfloor\mathrm{bytes}/(3\,\mathrm{gwnum\_size})\rfloor$。`DictionarySize` 可覆盖所选项数，源码最后夹到至少 7 项。已进入该指数块的存档沿用原字典项数。ECM-ELF 的 Stage1 总预算以 MiB 计量。两者的设置单位和计量范围不同。见 [成本函数](../../.refactor/p95v3106b01.source/ecm.cpp#L4887)、[内存配置](../../.refactor/p95v3106b01.source/ecm.cpp#L7225) 和 [字典选择](../../.refactor/p95v3106b01.source/ecm.cpp#L7558)。

## 内存、复用与配置

标量的 GMP 对象、NAF 数字编码、奇数倍点字典是三个不同的分配。指数缓存可复用标量。NAF 编码按实际整数 $B_1$ 和窗口选择，CPU worker 保留最近一个不超过 256 MiB 的只读编码。若 `int16_t` 编码预计超过 64 MiB，优先采用打包表示。同一任务的所有 IFMA 批次、GMP 曲线共享一份编码。CGBN 在主机编码后把两份位图各上传一次，批内全部曲线及切片共同读取。不同 sigma 各有点表。固定模数、曲线、sigma 和窗口时，点表与 $B_1$ 无关，但改变 $B_1$ 会改变整个 LCM 数值，不能取旧 NAF 编码的前缀代用。生产目前没有 NAF 磁盘缓存。见 [CPU 编码及缓存](../../src/cpu/stage1/edwards/ecm_edwards_cpu.cpp#L289) 和 [CUDA 设备分配与上传](../../src/cuda/stage1/edwards/device_loop.inl#L119)。

以下均为缓冲区逻辑字节数。设 $C$ 为曲线数，$W$ 为 CUDA 容器的字节数，$n_{52}=\lceil\operatorname{bitlen}(N)/52\rceil$。

| 对象 | 字节数 |
| --- | ---: |
| CPU 稠密编码，每任务一份 | $2(L+1)$ |
| CPU 打包编码，每任务一份 | $8(\lfloor L/32\rfloor+2)$ |
| CUDA 打包编码，主机和设备各一份 | $8(\lfloor(L+32)/32\rfloor+1)$ |
| CUDA 主机编码期间的标量导出缓冲 | $4\lceil L/32\rceil$ |
| CUDA 字典，每批 | $4CWm$ |
| IFMA 持久字典，每个八路 worker 批次 | $3\cdot8\cdot8\cdot n_{52}m$ |
| GMP 定长投影和仿射两表，同时持有 | $7\cdot(10240/8)m$ |

实际 GPU 预算还要计入点状态和快照缓冲。CGBN NAF 的基础设备缓冲为 $CW(14+4m)+8(\lfloor(L+32)/32\rfloor+1)+32$ B，最后的 32 B 为 CGBN 报告；CUDA 上下文、并行切片元数据和分配器消耗由空闲显存与预留覆盖。CPU 预检另为进程内其他批次状态、线程、模逆和域算术工作区留出预算。见 [设备预估](../../src/cuda/stage1/edwards/memory.h#L10) 与 [CPU 工作区预估](../../src/cpu/stage1/edwards/workflow.cpp#L1248)。

### CPU GWNUM 自动窗口

**依次检查存档、手工窗口、调优记录和 B1。** 窗口越大，加点越少，奇数倍点表每升一级扩大一倍。

1. 断点续算保留原窗口。预算不足时不能换窗解释旧游标。
2. 新任务显式配置 `edwards_naf_window_bits` 时，CPU 接受 w3～w12。
3. 设为 0 且 B1 ≥ 50000 时，先查 [CPU Stage1 主循环矩阵](../usage/TUNE.md#cpu-stage1-主循环)。矩阵可选择起始窗口、FFT 长度和实现。若内存预算要求缩窗或减少线程，恢复默认 FFT。
4. 没有匹配调优结果时，只有 [原生字典](GWNUM.md#edwards-点运算和字典) 可用且梅森指数 $10000\le p\le65536$ 才使用下表。其余 GWNUM 任务从 w6 开始。

| B1 | 起始窗口 | 每条曲线的字典项数 |
|---:|---:|---:|
| < 5000 | w6 | 16 |
| 5000～9999 | w7 | 32 |
| 10000～19999 | w8 | 64 |
| 20000～49999 | w9 | 128 |
| ≥ 50000 | w10 | 256 |

这些分界只用于未命中调优矩阵时的默认策略。比如 M12511 的余因子仍按 12511 判断窗口资格。即使同为 3072 点 FFT，M65521 可以自动扩大窗口，M65537 则从 w6 开始。

**非二次幂字典仅供 DLL 调用和实验**。新版 `create` 接受 2～1024 项。调用者给出 $m$ 和高位在前的数字，每列为 0 或绝对值不超过 $2m-1$ 的奇数。旧 DLL 可能拒绝非二次幂。队列、缓存和检查点仍用窗口 $w$ 表示 $2^{w-2}$ 项，不能用同一个 $w$ 解释另一套数字和游标。[编码与耗时](../performance/CPU_GWNUM_SCALING.md#非二次幂字典)

**内存不够时**，GWNUM 自动扩大窗口会优先保住请求的并发数，必要时逐级降至 w6。新任务若连一个 worker 都放不下，继续缩窗。实际结果见日志 `workers=` 和 `window=`。

[CPU 窗口选择](../../src/cpu/stage1/edwards/workflow.cpp) · [内存设置](../ECM_TOML_REFERENCE.zh-CN.md#stage1_cpu_memory_mib) · [测试结果](../performance/STAGE1.md#cpu-gwnum-edwards-单核吞吐)

### 其他路径和内存预算

- CPU GMP 定长和 IFMA 自动从 w12 开始。GMP 定长上限为 10240 位，显式宽位标量使用 GMP `mpz` 二进制点乘。
- CUDA CGBN 自动从 w6 开始，显式窗口为 w2～w12。固定曲线数后从请求窗口往下选择能装下的最大窗口，自动算法必要时可改用 binary。
- `stage1_cpu_memory_mib` 和 `stage1_gpu_memory_mib` 分别限制主机与设备预算，0 使用空闲预算。CPU 预留 `max(20%, 64 MiB)` 主内存，CUDA 预留 `max(20%, 16 MiB)` 设备空闲显存，再与配置上限取较小值。CPU 标量构造和 CUDA 主机准备另查可用内存。

CPU GWNUM 的中等位宽 Edwards 按[实际 FFT 计划](GWNUM.md#字典和线程预算)估算每线程内存。先扣除共享标量和编码，再检查并发数与窗口。切换较长计划重算时也要满足原预算。

### CUDA NTT 缓冲区

CUDA NTT 原生 2XY NAF 使用显式窗口 2–12。主机缓存打包编码，并为提交 CUDA 工作展开一份 `int16_t` 的数字序列。批内所有曲线共享这两份序列。它们占 $8(\lfloor L/32\rfloor+2)+2L_w$ 字节。每条曲线单独存储字典。CUDA Goldilocks 加权 NTT 可用[三频谱加点和建表空间复用](NTT.md#edwards-三频谱混合加点)。字典频谱和设备建表工作区均计入 `stage1_gpu_memory_mib` 限定的总显存预算。自动模式可在临时缓冲超限时改用主机建表。批量超限时可拆批，连单曲线驻留频谱也无法容纳时显式窗口报错。见 [字典、乘积树和两卡实测](../performance/STAGE1_MERSENNE_NTT.md#奇数倍点字典与显存)。

CUDA NTT 的 `stage1_ntt_naf_init_parts` 将初始化墙钟分成共享编码、曲线准备、主机构点、设备字典和其余准备五段。可按 $(B_1,w)$ 估计共享编码，再按模数位宽、NTT 长度、每曲线字典项数和建表曲线数比较两种字典路径。GPU 同时推进整批曲线，选型应使用整批耗时与实际发射数。GMP 根逆包含在设备字典时间中。见 [分阶段计时与原始数据](../performance/STAGE1_MERSENNE_NTT.md#原生-edwards-ntt-窗口矩阵)。

## 检查点与 Stage2 交接

检查点记录的是点状态和当前编码的游标。CPU 保存已处理的 NAF 列数和实际字典项数。CUDA 保存实际窗口、进度、倍点算法、sigma 和普通整数点状态。显式请求因内存缩窗时，CUDA V4 还保存原请求。续跑按记录中的实际窗口重建所需编码和字典。当前预算若容纳不了该窗口，任务和检查点留待重试。快照在安全边界导出。见 [检查点格式与恢复](CHECKPOINT_FORMAT.md#42-gpu-edwards-v3v4) 和 [CUDA Edwards 运行时](STAGE1.md#gpu-edwards)。

最终 Edwards 坐标 $(X:Y:Z)$ 映射到 Montgomery $(Z+Y):(Z-Y)$。$\gcd(Z-Y,N)$ 为 1 时写归一化 Stage2 点，得到真因子时单独记录。GCD 等于 $N$ 的恒等结果可完成曲线但无可交给 Stage2 的点。窗口及编码表示属于 Stage1 执行参数，完成的 save 仍按曲线、sigma、模数、$B_1$ 和点或因子识别。见 [Edwards save](SAVE.md#5-edwards-save-version1)。

## 常用 B₁ 的实际列数与编码时间

在 Ryzen AI 9 HX 370 的逻辑 CPU 1 上直接调用 0.63.4 源码中的 CUDA 主机编码器，MSVC 14.51 `/O2`。每个 $B_1$ 和窗口交错三次，取中位数。计时从已构造或从指数缓存加载的标量开始，含导出整数、分配和打包，排除指数构造或读取、GPU 上传及点乘。CPU 功耗和实际频率未独立采样。表格各组依次为 w6／w8／w10／w12。

| $B_1$ | 实际 NAF 列数 | 非零列 | 编码 ms | 每份位图 MiB |
| ---: | --- | --- | --- | ---: |
| 11,000,000 | 15,869,677／15,869,678／15,869,672／15,869,674 | 2,266,827／1,763,182／1,442,617／1,220,715 | 31.3／25.1／20.9／18.0 | 3.78 |
| 44,000,000 | 63,477,242／63,477,242／63,477,239／63,477,241 | 9,067,032／7,052,119／5,770,384／4,882,496 | 125.4／98.9／82.9／71.5 | 15.13 |
| 260,000,000 | 375,102,582／375,102,581／375,102,577／375,102,581 | 53,587,269／41,679,644／34,101,823／28,855,470 | 735.3／580.1／521.8／445.2 | 89.43 |

$B_1=260$ 百万时，w6 到 w12 每曲线少 24,731,799 次加点，估计少约 2.47 亿次模乘。若平方和模乘权重相同，HWCD 的主循环从约 31.62 亿降到 29.14 亿次模运算，降幅约 7.8%。原始计时、精确字节数和复现探针见 `data/experiments/naf-architecture-0634/counts.csv` 与同目录的 `probe.cpp`。CPU 稠密／打包对照、点字典计时和模拟磁盘缓存见 [常用 B1 的编码开销](../performance/STAGE1.md#常用-b1-的编码开销)。

## 按整批吞吐选择窗口

同一设备、同一输入和批量下，增宽窗口的收益为主循环减少的时间，减去编码和建表增加的时间。记整批准备时间为 $P_w$、主循环为 $T_w$，忽略相同的收尾时间，则 w12 优于 w10 的条件为

$$
T_{10}(1-T_{12}/T_{10})>P_{12}-P_{10}.
$$

两边同时除以曲线数就是摊销秒／曲线。生产中数百条曲线的实际算术可能持续数小时。此前 8191 位、4060 Laptop 384 条曲线的 w10→w12 主循环降幅约 1.7%。若同一批的循环为 10,000 秒，对应约 170 秒节省的量级。该数字由固定负载短测外推，完整生产任务未复测。w12 的字典约 1.50 GiB，比 w10 多约 1.125 GiB。4070 Ti 的 960 曲线下 w12 字典约 3.75 GiB。内存能保住批量时先试 w12，批量受限时比较 w10／w8 的曲线吞吐。CPU 也可按同一不等式估计，IFMA 的仿射字典准备在宽位下更贵。各设备测量条件、短任务的最佳窗口、单曲线验证及证据见 [Stage1 NAF 窗口短测](../performance/STAGE1.md#edwards-naf-窗口短测) 和 [长任务测量](../performance/STAGE1.md#长任务的窗口选择)。

性能日志中的 `columns`、`additions` 对应完整编码，续跑时并不等于本次执行的列数和加点数。`dictionary_gpu_ms`、`loop_gpu_ms` 是本次 CUDA event 计时，`api_seconds` 已包含设备分配、建表、主循环和回读等工作。比较前先统一边界。需要复现实测矩阵时，使用 [NAF 采集脚本](../../tools/bench/bench_stage1_naf_windows.py)；分配失败、降低预算、缓存命中和降级后续跑的验证可用 [NAF 内存回归](../../test/stage1/test_edwards_naf_memory.py)。
