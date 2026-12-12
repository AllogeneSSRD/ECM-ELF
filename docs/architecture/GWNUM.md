# GWNUM FFT 实现

ECM-ELF 的 Windows x64 CPU 插件链接 Prime95 31.6 build 1 的 `gwnum64.lib`。Montgomery 和 Edwards 的 CPU Stage1 可通过 GWNUM 做模算术，CPU Stage2 的 `gwpoly` 使用 GWNUM 处理整数系数，并通过 `polymult64.lib` 处理多项式。两处均将单个 GWNUM handle 配置为一线程，并关闭 GWNUM 的 benchmark 选型。本文的 kernel 指这一库中的 CPU 汇编例程。 [构建入口](../../tools/build/gwnum/CMakeLists.txt#L9) · [Stage1 插件](../../src/cpu/gwnum/gwnum_plugin.cpp#L130) · [Stage2 初始化](../../src/cpu/stage2/gwpoly.cpp#L87) · [上游 31.6 build 1](https://www.mersenne.org/download/software/v31/31.06/)

同一个插件还可提供 Edwards 初始化 ABI，通过独立入口协商版本。Edwards 准备线程各自复用一个单线程 GWNUM 计划执行辅助点乘和宽位映射模乘。Windows worker 优先使用此接口，旧插件仍可按原接口执行 Montgomery 或 Stage2。 [Edwards 初始化接口](../../include/ecm/stage1/gwnum_abi.h) · [曲线构造](STAGE1.md#cuda-edwards-ntt-主机曲线初始化)

## CPU Stage1 算术与结果边界

Windows x64 的两个 CPU 入口均按批次建立 [GwnumTarget](../../src/cpu/gwnum/gwnum_curve.cpp)。设实际任务模数为 $N$，算术模数为 $M$。完整梅森数直接使用 $M=N$。对有已知因子的任务，[公共校验](../../include/ecm/stage1/mersenne_target.h) 要求原始表达式是 $1\cdot2^p-1$，且 $1<N<M_p$、$N\mid M_p$。CPU 还限制 $p\le\lfloor1.5\,\mathrm{bitlen}(N)\rfloor$，避免小余因子分配过大的 FFT。这个上限是保守的资源限制，最优交叉点待测。其他奇数直接用 $N$ 申请通用计划。只给余因子整数时不会推测原指数。GPU 保留各自的长度限制和 `ntt_allow_known_factors` 策略。

宿主在 $N$ 上判定曲线、求逆和 GCD。因为 $N\mid M$，射影公式中加、减、乘的结果在回读时模 $N$ 即可。恢复时重新零扩展这些普通余数。CPU 和 GPU 共享曲线构造、[宿主仿射字典](../../src/common/stage1/ntt/dictionary.h) 与 [任务发布](../../src/common/stage1/task.cpp)，各自保留标量编码和检查点格式。主循环的 GWNUM 错误标志、非有限误差、最大舍入误差超过 0.40 或转换失败都使计算失败。

- **Montgomery PARAM0** 沿用 Suyama 构造和原 ladder ABI。每位差分加点与倍点共用 $X\pm Z$。令 $A=(X+Z)^2$、$B=(X-Z)^2$、$E=A-B$。计算 $AB$ 时保留两侧频谱，若乘法和乘加余量允许，在频域计算 $E$，供 $E(B+A_{24}E)$ 复用。普通循环计划对应每位 20 次变换。余量不足时先归一化差值，再复用 $B,E$ 的频谱，对应 21 次。通用计划的内部变换次数另计。
- **Edwards NAF** 通过独立的 `ecm_gwnum_naf_get_api` 入口检测。每个 worker 在本批复用辅助和主循环计划，逐曲线重置起点及字典。辅助计划在梅森指数至少 10000 时也可加速字典乘法，失败的乘法交给 GMP。字典按目标 $N$ 做批量逆，失败则查找真因子，整模退化且无法分离因子时用 GMP 二进制点乘重算。DLL 预变换 $(x_q,y_q,dx_qy_q)$，按块接收有符号数字。普通倍点用 $E=2XY$ 复用 $X,Y$ 频谱，标准循环计划对应 14 次变换。非零列补算 $T$，负数字通过调整交叉乘积和差的符号实现。融合平方和、差乘及双乘积和差分别受 GWNUM 余量约束。末点沿用 CPU 的 $(Z+Y:Z-Y)$ 映射和结果分类。

[点运算实现](../../src/cpu/gwnum/gwnum_plugin.cpp) · [NAF 编码与内存](NAF.md) · [队列回归](../../tools/test/test_cpu_gwnum_stage1.py)

## FFT 类型和选型

GWNUM 以 `FFTLEN` 个双精度实数槽保存一个变换操作数。复数路径将实部和虚部配对，具体访存顺序、填缝和中间缓冲由计划决定。对形如 \(k b^n+c\) 的模数，IBDWT 将字宽和权重并入 FFT。以 \(b^n+c\) 为例，第 \(j\) 个字从 \(\lceil jn / \mathrm{FFTLEN} \rceil\) 次幂开始。相邻字的起点之差决定 big/little word 的宽度。位宽均匀时可选 rational 分支。\(2^p-1\) 对应循环卷积，\(2^p+1\) 对应负循环卷积。前者的 AVX-512 Pass2 首块走 real 分支，其余走 complex 分支。后者全部走 complex 分支。 [FFT 元数据](../../.refactor/p95v3106b01.source/gwnum/gwnum.h#L974) · [字址与权重](../../.refactor/p95v3106b01.source/gwnum/gwdbldbl.cpp#L1263) · [AVX-512 Pass2 入口](../../.refactor/p95v3106b01.source/gwnum/zmult.mac#L946)

- **Zero padding** 将输入的高半区清零，复用循环表，并在归一化阶段处理 \(k,c\)。对于支持的特殊模数，选型会比较 zero-padded 和 IBDWT 方案。表里的 `max_exp` 是计算安全上限的基准，实际决策还考虑 CPU、最小长度、浮点安全余量、字宽分布和实现可用性。 [选型与长度上限](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L945)
- **一般模数** 先尝试识别可使用特殊形式的数。一般奇模数可选 MMGW Montgomery reduction，建立同长度的循环与负循环子计划。较小、偶数或显式指定的模数可走 Barrett 路径。以本机 3,608,153-bit 一般奇模数样本为例，MMGW 使用两个长度 196,608 的子计划，探针强制 Barrett 时使用长度 368,640，拆分为 960 × 384。 [一般模数入口](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L2526)
- **`FFT_TYPE`** 标记实现族。0 是 Home Grown，1 是 Radix-4，2 是 Radix-4 Delayed，3 是带 partial normalization 的 Radix-4 DWPN。31.6 x64 的六张表实际使用 0、1、3。混合长度会在 Radix-4 族内调用定制蝶形，例如 192K 的 AVX-512 Pass1 同时用到 radix-8、12、16 蝶形。 [类型定义](../../.refactor/p95v3106b01.source/gwnum/gwnum.h#L934) · [3072 点宏](../../.refactor/p95v3106b01.source/gwnum/zr4dwpnpass1sc.mac#L9238)

### 链接后的 x64 选型表

每张表有长度头、零个或多个候选、以及记录终止标记。候选存有入口地址、用量和 CPU/计划标记。共享实现还存第二个入口地址。表格统计链接到本地探针的实际 x64 表，保留空长度头。候选顺序和硬件专用条目可让多个记录指向相同函数。长度上下限及 `max_exp` 均取自编译后的表。 [记录格式](../../.refactor/p95v3106b01.source/gwnum/gwnum.h#L895) · [表遍历](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L729) · [六表地址](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L7545)

| 表 | SIMD / 卷积 | 长度头（空） | FFT 长度范围 | 表中最大 `max_exp` | 候选数 | 不同主入口 | 不同共享 Pass2 |
|---|---|---:|---:|---:|---:|---:|---:|
| [`xjmptable`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L1109) | SSE2 / 循环 | 157（9） | 32–78,643,200 | 1,200,000,000 | 521 | 469 | 0 |
| [`xjmptablep`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L2794) | SSE2 / 负循环 | 93（2） | 32–33,554,432 | 594,800,000 | 335 | 297 | 0 |
| [`yjmptable`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L3840) | AVX/FMA3 / 循环 | 161（0） | 32–52,428,800 | 920,800,000 | 2,390 | 130 | 60 |
| [`yjmptablep`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L4574) | AVX/FMA3 / 负循环 | 110（0） | 32–52,428,800 | 920,000,000 | 1,725 | 105 | 60 |
| [`zjmptable`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L5101) | AVX-512 / 循环 | 241（0） | 128–67,108,864 | 1,169,000,000 | 1,574 | 75 | 44 |
| [`zjmptablep`](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L6307) | AVX-512 / 负循环 | 241（0） | 128–67,108,864 | 1,168,000,000 | 1,583 | 75 | 44 |

全表共 **8,128** 条候选，覆盖 **266** 种有实现的 FFT 长度。跨表按地址去重得到 **1,151** 个主入口和 **104** 个共享 Pass2 入口。8,128 条候选按类型分为 75 条 Home Grown、400 条 Radix-4 和 7,653 条 DWPN。按拆分分为 346 条直接 one-pass、62 条 AVX-512 one-pass 包装器和 7,720 条真正 two-pass。SSE2 的两趟代码合在主入口内，因此共享 Pass2 地址列为 0。两张 x87 表只出现在 32 位构建。 [SSE2/AVX 记录生成](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L196) · [AVX-512 包装器与共享记录生成](../../.refactor/p95v3106b01.source/gwnum/mult.asm#L624)

## Pass 分解与 kernel 调度

| 布局 | 运行时识别 | 数据流及入口 |
|---|---|---|
| 直接 one-pass | `PASS1_SIZE=0`，`PASS2_SIZE=0` | 主入口做首尾级，按运算模式调用或跳入共享的中间蝶形，然后在需要时归一化。 |
| AVX-512 one-pass 包装器 | 表中分解为 `2 × PASS2_SIZE`，运行时将 `PASS1_SIZE` 归零 | 主入口使用一小段专用包装逻辑组织数据，调用标准 DWPN Pass2。12,800 点样本的共享入口是 `zpass2_r4dwpn_6400_SKX`。 |
| 真正 two-pass | `PASS1_SIZE × PASS2_SIZE = FFTLEN`，且 `PASS1_SIZE > 2` | 正向 Pass1 按块做跨距蝶形、权重与重排。Pass2 将块送入末级 FFT，平方或乘法紧接频域点乘和逆变换初段。逆向 Pass1 做其余逆级、写回、归一化与进位。 |

Pass1 的维度按实数槽计，Pass2 的维度按复数值计，列出的分解使用库自己的单位。选型从记录中解码 `PASS1_CACHE_LINES`，AVX-512 用 `8 × clm`，AVX/FMA3 用 `4 × clm`，SSE2 用 `2 × clm`。AVX-512 的 Pass1 以实部与虚部各 64 B 组成的 128 B 双缓存行为布局单位，按计划加入间隔，并用 scratch 做重排。AVX-512 生成器以 1 MiB L2 为设计目标，Pass1 达到 1,024 时省去 `clm=4`，达到 2,048 时也省去 `clm=2`。Pass2 按自己的步长遍历。两趟的 C 回调分配工作块，进位阶段单独处理块边界。 [字段解码](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L1652) · [AVX-512 Pass1 生成与归一化](../../.refactor/p95v3106b01.source/gwnum/zmult.mac#L150) · [Pass1 的块与进位调度](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L5946) · [Pass2 的块调度](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L6423)

主入口从 `GWPROCPTRS[0]` 进入。YMM/ZMM 共享 Pass2 各自通过 `YMM_PASS2_ROUTINE`、`ZMM_PASS2_ROUTINE` 调用。逆向 Pass1 使用选定的归一化例程，再通过 carry 例程处理跨块边界。以 192K 循环 AVX-512 为例，执行的主入口、Pass2、归一化和进位依次对应 `zfft_r4dwpn_3072_1_SKX`、`zpass2_r4dwpn_64_SKX`、`zi3SKX`、`zgw_carries_wpn3`。负循环用 `zfft_r4dwpn_3072_ac_1_SKX`，共享同一个 Pass2 入口。 [汇编入口和共享函数绑定](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L1633) · [归一化派发](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L5115) · [Pass2 64 点 real/complex 分支](../../.refactor/p95v3106b01.source/gwnum/zr4dwpnpass2.mac#L33)

### 同一 FFT 入口的四种运算模式

汇编字段 `ffttype` 按当前操作选择分支，与计划的 `FFT_TYPE` 分开。

| `ffttype` | 入口条件 | 计算范围 |
|---:|---|---|
| 1 | `gwfft` 需要执行正变换 | 正向 Pass1 和 Pass2，或直接 one-pass 正变换。 |
| 2 | 同一操作数平方，输入尚未完整变换 | 完成输入的正变换，频域平方，逆变换与归一化。 |
| 3 | 乘法中一侧已完整变换 | 完成其余一侧的正变换并做频域乘法和逆变换。两个输入均未变换时，C 层可先对一侧另跑一次 type 1。 |
| 4 | 输入均已完整变换，或平方的唯一输入已完整变换 | 从频域点乘或平方进入逆变换与归一化。 |

`GWMUL_STARTNEXTFFT` 可在真正 two-pass 的结果归一化后对同一块启动下一次正向 Pass1，输出为 `PARTIALLY_FFTed`。下游可直接从 Pass2 继续。输入别名、保留源操作数、是否同时保存 FFT 结果，以及模数路径都会影响实际执行的分支。 [输入状态与乘法派发](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L10362) · [正变换 API](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L11497) · [归一化后启动下次 FFT](../../.refactor/p95v3106b01.source/gwnum/gwnum.c#L6050)

### 代表性选型

以下为本机单线程、关闭 GWNUM benchmark 选型的结果。除标明负循环的计划外，模数为 \(2^p-1\)。192K 是 196,608，192K 的三种计划具有相同的 FFT 长度和不同的缓存分块。

| `p` | ISA | FFT 长度 | Pass1 × Pass2 | `clm` | 实现与主入口 |
|---:|---|---:|---|---:|---|
| 3,571 | SSE2 | 160 | 直接 one-pass | — | Home Grown · `xfft_hg_160_op_BLEND` |
| 3,571 | FMA3 | 160 | 直接 one-pass | — | Radix-4 · `yfft_r4_160_op_FMA3` |
| 3,571 | AVX-512 | 256 | 直接 one-pass | — | Radix-4 · `zfft_r4_256_op_SKX` |
| 16,319 | SSE2 / FMA3 / AVX-512 | 768 | 直接 one-pass | — | SSE2 Home Grown，FMA3 和 AVX-512 Radix-4 |
| 262,139 | SSE2 | 14,336 | 56 × 256 | 4 | Home Grown in-place · `xfft_hg_14K_ip_8_4_CORE` |
| 262,139 | FMA3 | 15,360 | 320 × 48 | 2 | DWPN · `yfft_r4dwpn_320_2_FMA3` |
| 262,139 | AVX-512 循环 / 负循环 | 12,800 | 包装器 2 × 6,400 | 1 | DWPN · `zfft_r4dwpn_2_1_SKX` / `zfft_r4dwpn_2_ac_1_SKX` |
| 3,608,153 | SSE2 | 196,608 | 256 × 768 | 4 | DWPN · `xfft_r4dwpn_192K_768_4_CORE`，Pass2 内嵌 |
| 3,608,153 | FMA3 | 196,608 | 768 × 256 | 2 | DWPN · `yfft_r4dwpn_768_2_FMA3` |
| 3,608,153 | AVX-512 | 196,608 | 3,072 × 64 | 1 | DWPN · `zfft_r4dwpn_3072_1_SKX` |

## 指令类型和数量

### 蝶形宏的浮点指令

`zr4_4c_djbfft_cmn` 和 `zr4_4c_djbunfft_cmn` 都是带 twiddle 的 AVX-512 4-complex 蝶形。按一套四个复数向量输入计，展开奇数分支的单次蝶形，或把偶数分支的双展开除以二，得到以下浮点算术计数。每个 512-bit packed-double 算术指令处理 8 个 lane，每 lane 各做同一蝶形。表格只统计浮点 ADD/SUB、MUL 和 FMA。 [正向蝶形](../../.refactor/p95v3106b01.source/gwnum/zr4.mac#L62) · [逆向蝶形](../../.refactor/p95v3106b01.source/gwnum/zr4.mac#L326)

| 4-complex 蝶形 | ADD/SUB | MUL | FMA | 向量算术指令合计 |
|---|---:|---:|---:|---:|
| 正向，带 twiddle | 12 | 4 | 10 | 26 |
| 逆向，带 twiddle | 4 | 0 | 18 | 22 |

论坛的 22 FMA 可用于讨论特定算术调度。上表的逆向合计同为 22，其中有 18 条 FMA 和 4 条 ADD/SUB。评估完整 pass 时还要计入数据搬运、shuffle、预取、循环和进位。 [论坛存档](../paper/FFT/FFT%20Design%20%2B%20Kernels%20-%20mersenneforum.org.html)

### 汇编例程的静态体量

按链接后的函数地址范围反汇编，每条指令计一次，排除 NOP/INT 填充。一个例程的计数包含所有分支，调用到的共享例程另计。 `Move` 是 SIMD move，包含 load、store 和寄存器间 move。`重排` 包含 shuffle、permute、broadcast 和 blend。`其他 SIMD` 包括向量逻辑、比较、舍入与 mask。`控制` 包括跳转、调用和返回。

| 汇编例程 | 合计 | ADD/SUB | MUL | FMA | Move | 重排 | 其他 SIMD | 控制 | 其他标量 | 预取 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xfft_hg_160_op_BLEND` | 571 | 158 | 88 | 0 | 273 | 10 | 0 | 12 | 30 | 0 |
| `yfft_r4_160_op_FMA3` | 970 | 75 | 68 | 281 | 395 | 56 | 2 | 25 | 68 | 0 |
| `zfft_r4_256_op_SKX` | 692 | 68 | 36 | 133 | 275 | 106 | 10 | 8 | 56 | 0 |
| `zreal_onepass_middle` | 2,560 | 485 | 340 | 660 | 839 | 88 | 8 | 50 | 90 | 0 |
| `zcomplex_onepass_middle` | 660 | 242 | 45 | 110 | 205 | 5 | 1 | 20 | 32 | 0 |
| `zfft_r4dwpn_2_1_SKX` | 467 | 0 | 66 | 16 | 94 | 113 | 37 | 13 | 96 | 32 |
| `zpass2_r4dwpn_6400_SKX` | 5,450 | 1,084 | 260 | 1,396 | 1,534 | 626 | 2 | 62 | 189 | 297 |
| `zfft_r4dwpn_3072_1_SKX` | 3,596 | 424 | 252 | 816 | 1,197 | 230 | 62 | 44 | 301 | 270 |
| `zpass2_r4dwpn_64_SKX` | 4,144 | 881 | 383 | 1,030 | 1,071 | 596 | 8 | 57 | 118 | 0 |
| `yfft_r4dwpn_768_2_FMA3` | 2,802 | 171 | 234 | 645 | 1,144 | 168 | 8 | 51 | 268 | 113 |
| `ypass2_r4dwpn_8_levels_FMA3` | 2,358 | 163 | 114 | 634 | 908 | 223 | 2 | 67 | 221 | 26 |
| `zi3SKX` | 211 | 12 | 7 | 46 | 71 | 9 | 13 | 6 | 38 | 9 |
| `zgw_carries_wpn3` | 217 | 45 | 7 | 23 | 44 | 23 | 29 | 9 | 37 | 0 |

### 一次 API 调用的动态指令

在 AMD Ryzen AI 9 HX 370、Windows x64 上，将本地 GWNUM 静态链接进单线程探针。每行是一条指令轨迹。API 入口之前完成 setup、分配、转换以及表中标记的预变换。轨迹从 API 调用前到返回后，只汇总进入 GWNUM 汇编目标文件的指令，循环按执行次数累加。乘法和平方结果用整数乘积核对。 `M0/M1/M2` 分别对应调用前已完整 FFT 的操作数数量为 0、1、2。测试取 123,456,789 和 246,813,579，实际进位路径可随数据变化。 `显式访存` 是有内存操作数的指令数，排除 LEA 和预取，会与其他列重叠。计数单位为 x86 指令，FMA 计一条。

| 样本 | 操作 | 合计 | ADD/SUB | MUL | FMA | Move | 重排 | 其他 SIMD | 控制 | 其他标量 | 预取 | 显式访存 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,571 / SSE2 160 | 正变换 | 2,586 | 750 | 414 | 0 | 1,156 | 112 | 0 | 41 | 113 | 0 | 1,048 |
| 3,571 / SSE2 160 | 平方 | 6,742 | 2,041 | 1,331 | 0 | 2,633 | 232 | 1 | 94 | 410 | 0 | 2,863 |
| 3,571 / FMA3 160 | 正变换 | 1,087 | 121 | 80 | 245 | 417 | 138 | 1 | 19 | 66 | 0 | 337 |
| 3,571 / FMA3 160 | 平方 | 2,984 | 289 | 286 | 653 | 1,041 | 308 | 15 | 63 | 329 | 0 | 1,064 |
| 3,571 / AVX-512 256 | 正变换 | 923 | 138 | 44 | 178 | 372 | 114 | 8 | 12 | 57 | 0 | 304 |
| 3,571 / AVX-512 256 | 平方 | 2,733 | 396 | 104 | 598 | 887 | 378 | 145 | 42 | 183 | 0 | 750 |
| 3,571 / AVX-512 256 | M0 | 3,594 | 539 | 153 | 742 | 1,265 | 476 | 130 | 53 | 236 | 0 | 1,065 |
| 3,571 / AVX-512 256 | M1 | 2,671 | 401 | 109 | 564 | 893 | 362 | 122 | 41 | 179 | 0 | 761 |
| 3,571 / AVX-512 256 | M2 | 1,885 | 264 | 65 | 386 | 606 | 258 | 117 | 37 | 152 | 0 | 550 |
| 3,571-bit 一般奇模数 / AVX-512 MMGW 2 × 256 | 平方 | 9,866 | 1,533 | 362 | 2,110 | 3,118 | 1,340 | 580 | 172 | 651 | 0 | 2,811 |
| 16,319 / SSE2 768 | 平方 | 35,095 | 10,925 | 6,125 | 0 | 14,803 | 1,142 | 1 | 451 | 1,648 | 0 | 14,833 |
| 16,319 / FMA3 768 | 平方 | 16,451 | 1,290 | 1,442 | 4,232 | 6,399 | 1,475 | 15 | 296 | 1,302 | 0 | 5,444 |
| 16,319 / AVX-512 768 | 平方 | 7,554 | 1,078 | 358 | 1,962 | 2,783 | 776 | 188 | 75 | 334 | 0 | 1,971 |
| 262,139 / SSE2 14,336 | 平方 | 1,049,507 | 306,403 | 214,679 | 0 | 438,753 | 256 | 11,252 | 13,840 | 47,684 | 16,640 | 438,075 |
| 262,139 / FMA3 15,360 | 平方 | 527,895 | 29,265 | 38,542 | 130,650 | 207,070 | 34,580 | 281 | 10,261 | 57,289 | 19,957 | 182,353 |
| 262,139 / AVX-512 12,800 循环 | 平方 | 180,722 | 23,057 | 12,675 | 44,605 | 55,482 | 22,161 | 4,989 | 1,389 | 8,188 | 8,176 | 39,246 |
| 262,139 / AVX-512 12,800 负循环 | 平方 | 192,004 | 23,601 | 13,580 | 47,241 | 57,763 | 20,630 | 4,987 | 1,389 | 8,213 | 14,600 | 40,301 |
| 3,608,153 / SSE2 192K | 平方 | 16,610,034 | 4,974,834 | 2,926,384 | 0 | 7,385,381 | 0 | 181,501 | 237,392 | 811,358 | 93,184 | 5,178,355 |
| 3,608,153 / FMA3 192K | 平方 | 7,691,319 | 362,004 | 491,102 | 2,092,315 | 3,077,546 | 541,623 | 773 | 149,336 | 726,413 | 250,207 | 2,677,763 |
| 3,608,153 / AVX-512 192K | 正变换 | 1,523,773 | 265,508 | 106,310 | 282,972 | 468,362 | 151,637 | 26,157 | 25,619 | 110,168 | 87,040 | 368,345 |
| 3,608,153 / AVX-512 192K | 平方 | 3,393,380 | 506,721 | 194,783 | 751,909 | 1,038,390 | 316,754 | 76,472 | 50,857 | 257,814 | 199,680 | 749,821 |
| 3,608,153 / AVX-512 192K | 平方并启动下次 Pass1 | 4,337,585 | 655,513 | 288,799 | 970,357 | 1,327,006 | 393,114 | 101,081 | 44,229 | 270,766 | 286,720 | 959,861 |

AVX-512 256 点平方的 2,733 条指令分布在主入口 1,303 条、real/complex 中间蝶形 429 条、归一化 524 条、carry 和清扫 477 条。大长度下也能看到同类结构。下表列出 192K AVX-512 的主要例程，列内可求和得到对应操作的汇编指令总数。

| 汇编例程 | 正变换 | 平方 | 平方并启动下次 Pass1 |
|---|---:|---:|---:|
| `zfft_r4dwpn_3072_1_SKX`，Pass1 主体及调度 | 1,133,583 | 2,224,310 | 3,168,515 |
| `zpass2_r4dwpn_64_SKX`，末级 FFT、点运算和初段 IFFT | 390,190 | 748,133 | 748,133 |
| `zi3SKX`，局部归一化 | — | 413,514 | 413,514 |
| `zgw_carries_wpn3`，进位 | — | 7,423 | 7,423 |

同一例程可横跨多个阶段。以实际进入和退出 `zpass2_r4dwpn_64_SKX` 的指令地址为界，192K 的 AVX-512 平方可进一步拆为：

| 平方阶段 | 总指令 | ADD/SUB | MUL | FMA | Move | 重排 | 其他 SIMD | 控制 | 其他标量 | 预取 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 进入 Pass2 之前，正向 Pass1 | 1,133,560 | 148,792 | 94,016 | 218,448 | 374,642 | 76,360 | 24,617 | 17,933 | 91,712 | 87,040 |
| 共享 Pass2，正向末级、平方、逆向初级 | 748,133 | 181,232 | 35,343 | 193,556 | 152,103 | 150,549 | 1,539 | 10,756 | 23,055 | 0 |
| Pass2 返回之后，逆向 Pass1 与归一化、进位 | 1,511,687 | 176,697 | 65,424 | 339,905 | 511,645 | 89,845 | 50,316 | 22,168 | 143,047 | 112,640 |

192K AVX-512 平方共执行 751,909 条 FMA，move 与重排合计 1,355,144 条，占 **39.9%**。启动下一次 Pass1 增加的 944,205 条指令全部出现在 Pass2 返回后，共享 Pass2 的轨迹计数相同。评估连续乘法时，应把下一次调用一同计入，因为它消费已经完成的正向 Pass1。

### 复核口径

实验使用本地上游 `gwnum64.lib`，SHA-256 为 `4287d02fe0a30dbc93ebe02a5222ee2fb4fe94978c638f278e90a054cd256eb7`。用 MSVC 14.51 链接探针，依据链接器 MAP 和 PE 的 `_GWDATA` 解析跳表。按 `dumpbin /DISASM:NOBYTES` 的指令地址分类，并用 x86 Trap Flag 的单步回调累计运行次数。路径只在支持 AVX-512 的同一台 CPU 上观测，FMA3 与 SSE2 由探针屏蔽较新的 ISA 选择。单步统计没有耗时或功耗指标。指令条数和显式访存条数也不等于微操作数、缓存流量或周期数。

本机证据目录为 `data/experiments/gwnum_316_inventory/`。其中 `build.cmd`、`probe.cpp`、`run.py` 和 `inventory.py` 可重放实验，`binary-table.tsv` 为逐候选记录，`static-routines.tsv`、`trace-summary.tsv`、`trace-routines.tsv`、`trace-phases.tsv` 保留完整的助记符计数。原始轨迹、MAP 和证据随本地实验目录保存。

## Stage2 的第二层 FFT

Stage2 外层 `polymult` 将 GWNUM 系数按频域 line 读取，再沿多项式的系数索引做另一层 FFT。`polymult_fft_size` 从 \(2^k \times \{40,45,48,50,54,60,64,72,75\}\) 中选够用的长度，跳过需要独立 radix-2 级的偶数长度。`pick_pass_sizes` 根据 L2、向量宽度和分解选择 one-pass 或 two-pass。two-pass 的 Pass2 选接近平方根且受缓存容量约束的二次幂，奇数因子留在 Pass1。该层有 AVX-512、FMA3、AVX、SSE2 和标量版 `fft_line_pass`，包含 radix-3、4、5 蝶形和部分 radix-8 路径。本文的 8,128 条候选与指令表均统计内层整数算术。 [外层 FFT 长度与分解](../../.refactor/p95v3106b01.source/gwnum/polymult.c#L410) · [外层 SIMD 例程](../../.refactor/p95v3106b01.source/gwnum/polymult.c#L170) · [外层 FFT 执行](../../.refactor/p95v3106b01.source/gwnum/polymult.c#L3899) · [polymult 固定参考](../reference/GWNUM_POLYMULT.md)

## 对 GPU NTT 的参考

- 选型时将 **分解方式与中间布局** 当成独立参数。本机 192K 的 256 × 768、768 × 256、3,072 × 64 对应不同缓存与 SIMD 约束。GPU NTT 的候选可按 `length`、分解、共享内存布局和曲线并行度分别记录，观察资源约束如何改变最优点。
- 优先验证 **正变换末级 + 点乘或平方 + 逆变换首级** 的融合。GWNUM 通过这一边界保持局部数据。GPU 上可用成对 kernel 的全局内存读写、寄存器和共享内存占用，以及完整 Stage1 的 `iter/s` 验证收益。
- 分开记录 **模运算与数据移动的代价**。GPU NTT 可分别统计模乘约减、twiddle 访问、搬运、重排和跨块同步，再结合 tune 的单曲线和最佳并行测量。 [GPU NTT 调优口径](../usage/TUNE.md)
