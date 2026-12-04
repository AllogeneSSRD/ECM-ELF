# 消费级 CUDA 的中等位宽 NTT 模素数

范围是每个操作数 5,000–50,000 bit 的精确乘法。完整梅森模数 $M_s=2^s-1$ 的 Stage1 原型中，2143469569 与 3984986113 的加权 NTT＋CRT 已在 5–20 Kbit 的完整 NAF 链上测得收益。线性卷积的模数选择另外取决于补零长度的台阶，26,000 bit 的实测中 Teddy Bear＋KoalaBear 将 BabyBear＋KoalaBear 的 4096 点缩到 2048 点。 [CUDA 原型实测](../development/CUDA_WEIGHTED_CRT_DRAFT.md)

## 普通单位根与梅森加权根

设 $q$ 是 NTT 素数。基域循环 NTT 长度 $L$ 要求 $L\mid q-1$。固定基数的线性卷积把两个输入补零至 $L\ge 2d-1$，其中 $d=\lceil s/b\rceil$，$b$ 是每个无符号 digit 的位宽。用 $Q$ 表示各域模数的乘积，取 $d(2^b-1)^2<Q$ 即可唯一恢复每个非负卷积系数。直接以 $2L$ 阶根实现的负循环变换则要求 $2L\mid q-1$。

完整梅森数的混合位宽打包还需要 $\rho^L=2^s\bmod q$，这样循环卷积回卷一次就对应移去 $s$ 位。给定 $L\mid q-1$，该方程可解当且仅当 $(2^s)^{(q-1)/L}\equiv1\bmod q$。因此对任意指数 $s$ 都可用的基域加权长度是

$$
L\mid \Lambda_q,\qquad \Lambda_q=\frac{q-1}{\operatorname{ord}_q(2)}.
$$

特定指数 $s$ 可将分母换成 $\operatorname{ord}_q(2^s)=\operatorname{ord}_q(2)/\gcd(s,\operatorname{ord}_q(2))$。对于奇指数，二次幂加权长度的上限由 $\Lambda_q$ 的 2-adicity 决定。以下按同一个基域加权公式比较。ECM-ELF 的 Goldilocks 三平面和 M61 二次扩域有各自的构造。 [当前权重与系数界](../architecture/NTT.md#stage1-加权卷积的无符号系数界) · [三平面构造](../architecture/NTT.md#stage1-三平面加权卷积)

| 域 | 模数 $q$ | $q-1$ 的分解 | $\Lambda_q$ |
| --- | ---: | --- | --- |
| BabyBear | 2,013,265,921 | $2^{27}\cdot3\cdot5$ | $2$ |
| KoalaBear | 2,130,706,433 | $2^{24}\cdot127$ | $16$ |
| $q_1$ | 2,143,469,569 | $2^{14}\cdot3\cdot43609$ | $3\cdot4096$ |
| Teddy Bear | 3,221,225,473 | $2^{30}\cdot3$ | $4$ |
| $q_2$ | 3,984,986,113 | $2^{12}\cdot3\cdot324299$ | $3\cdot4096$ |
| Polar Bear | 1,095,216,660,481 | $2^{32}\cdot3\cdot5\cdot17$ | $24$ |
| Goldilocks | 18,446,744,069,414,584,321 | $2^{32}\cdot3\cdot5\cdot17\cdot257\cdot65537$ | $(q-1)/192$ |

各行的基域二次幂 NTT 上限由 $q-1$ 中的 2 的幂给出。BabyBear、KoalaBear、Polar Bear 和 Teddy Bear 虽然都有较大的循环 NTT 上限，基域加权长度对一般梅森指数只有 2、16、24 和 4 的因子。M31 的 $q-1$ 则只有一个因子 2，二次扩域的范数为 1 子群阶为 $q+1=2^{31}$。这是另一种变换构造，仍需按 M31 单域或配对 CRT 的容量检查整数系数。 [NVIDIA 的 BabyBear 与 KoalaBear 常量](https://docs.nvidia.com/cuda/cupqc/libraries/cupqc_ntt/api/prime_fields.html) · [Circle group 论文](https://eprint.iacr.org/2023/824)

## 单个 30–31 位模数的容量

单模只要满足系数界就能精确重构。固定普通线性卷积长度 $L$，按统一上界 $d(2^b-1)^2$ 检查时，对每个正整数 digit 位宽 $b$ 可容纳的最大输入位宽为

$$
s_{\max}(b)=b\min\!\left(\left\lfloor\frac{L+1}{2}\right\rfloor,\left\lfloor\frac{q-1}{(2^b-1)^2}\right\rfloor\right).
$$

对 $b$ 取最大值，2048 点单模的容量为 9,530 bit（$q=998244353$）或 10,240 bit（BabyBear）。它们都能完成 50,000 bit 的线性乘积。前者用 8 bit/digit，后者用 9 bit/digit，两者都要 16,384 点。KoalaBear＋Teddy Bear 在同输入上可用 4096 点。把两路 residue 存入两个 32 位字并做一次 CRT，可省下缩窄 digit 带来的变换工作。

梅森加权循环须另查权重与融合余量。单独用下节的 $q_1$，以完整非负系数检查计算，2048 点支持普通模乘至 20,480 bit，四路频域融合至 18,432 bit。49,999 位时要求 $U<q_1$ 的普通模乘可用 6144 点。要求 $4U<q_1$ 的四路融合需要 12,288 点。双模在同一个 49,999 位样本可用 2048 点完成两种算子。单路 M61 在 49,999／2048 支持普通模乘，四路融合超出容量。 [GMP 对拍与实测](../development/CUDA_WEIGHTED_CRT_DRAFT.md)

## 加权候选 2143469569 与 3984986113

- $q_1=2143469569=\texttt{0x7fc2c001}$，$q_1-1=2143469568=2^{14}\cdot3\cdot43609$。2 的阶是 $174436=2^2\cdot43609$。普通基域二次幂 NTT 上限为 16,384 点，可用的二次幂加权上限为 4,096 点。
- $q_2=3984986113=\texttt{0xed861001}$，$q_2-1=3984986112=2^{12}\cdot3\cdot324299$。2 的阶是 $324299$。普通基域二次幂 NTT 和二次幂加权上限均为 4,096 点。

$43609$ 和 $324299$ 都是素数，两域的一个原根均为 7。两个 $q-1$ 的最大公因数也是 $12288=3\cdot4096$。普通循环变换可取 $\omega_q=7^{(q-1)/L}\bmod q$。分别取 $a_1=387423399$、$a_2=256742910$，满足 $a_i^{12288}=2\bmod q_i$，于是对任意 $L\mid12288$，可用 $\rho_i=a_i^{(12288/L)s}\bmod q_i$ 构造加权根。这组素数可覆盖二次幂和 $3\cdot2^k$ 短变换。基域没有 5 阶单位根，和生产 Goldilocks 的 radix-5 形状对照时需要重新选长。

模数乘积 $Q=8541696466103095297$，约 62.89 bit。将逆变换后的规范余数记为 $c_1,c_2$，整数系数可按下式恢复，重构结果落在 $[0,Q)$，可放入 64 位整数。

$$
c=c_1+q_1\big((c_2-c_1)\cdot2817142117\bmod q_2\big).
$$

### Edwards 融合余量

按仓库的加权无符号系数上界 $U$，单个乘积需要 $U<Q$，第一层四路频域融合需要 $4U<Q$。对 2048 点的三个例子，$Q/(4U)$ 给出剩余容量比例。

| 指数 $s$ | $\log_2(4U)$ | $Q/(4U)$ | 双模四路融合 |
| ---: | ---: | ---: | --- |
| 44,497 | 57.54 | 40.77 | 可用 |
| 49,999 | 62.87 | 1.014 | 可用 |
| 50,000 | 62.86 | 1.017 | 可用 |

49,999 位的余量约为 1.4%，准入应逐形状计算整数上界。长度变短也可能失去融合余量。例如 19,937 位的 768 点可恢复单个乘积，四路融合需切到 1024 点。Python 整数对拍覆盖 5,000/256、9,689/384、19,937/1024、32,003/1536、44,497/2048、49,999/2048 和 50,000/2048，前后两个数分别是位宽和变换点数。每组使用确定性随机、近模数和含零输入各一组，核对规范模乘和融合式 $X^2+Y^2+2(M_s^2-Z^2)$ 的模 $M_s$ 结果，各通过 21 次。 [融合公式与生产边界](../architecture/NTT.md#edwards-2xy-第一层频域融合)

### CUDA 实现的收益条件

两路各用一个 `uint32_t`，在相同 $L$ 时频谱数据本体仍是 8 字节/点。收益取决于两路 32×32 模乘、蝶形和 CRT 的合计成本。$2q_1<2^{32}$，规范输入相加可以在单字内完成。$2q_2>2^{32}$，这一路的加减和延迟约减需要处理进位或借位。逆变换写回可把去权、CRT 和 limb 汇集放在一起，省去重构数组的全局写回与再读。是否能保留现有块内进位布局，要看共享内存和寄存器占用。 [NVIDIA PTX 整数算术](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions) · [现有块内归约对照](../performance/tune_NTt_uses.md)

单路 M61 可用同一 2048 点形状测量。其 $2^{61}\equiv1\bmod(2^{61}-1)$ 允许折叠归约，二次扩域可以使用长二次幂单位根，仓库已有权值移位和偶奇打包原语。44,497 位的四路融合上界装得下单路 M61，49,999 位只能在该长度恢复普通乘积，四路融合需要增大长度或改用分别归约。当前 M31＋M61 的 PRPLL 集成从 128K 点起。 [M61 实现](../../src/cuda/stage1/ntt/pm1_crt.cu) · [PRPLL 的当前长度下限](../performance/STAGE1_MERSENNE_NTT.md#p1-的-128k-prpll-准入与吞吐)

## Polar Bear 和 Teddy Bear 的适用形状

### Polar Bear

Polar Bear 是 $q=2^{40}-2^{32}+1$。可将 80 位乘积拆字，再用 $2^{40}\equiv2^{32}-1\bmod q$ 折叠。以 32 位为边界时，可利用 $2^{64}\equiv2^{32}-2^{24}-2^{16}-2^8-1\bmod q$。论文的 16 位分段与 8 位旋转是另一种计算该约减的安排，需要连同修正和进位测指令成本。在常规 CUDA 布局中每个频点通常用 64 位存储，40×40 乘法也需要跨字处理。单域容量约 39.99 bit，在 50,000 位无符号线性卷积中用 14 bit/digit、8192 点。比下表的双 32 位路径多一倍变换点。基域 $\Lambda_q=24$，因此也无法直接保持 Stage1 的长加权变换。 [Solberg，New Bears at the Bear Market，§2](https://github.com/ingonyama-zk/papers/blob/main/polar_bear_teddy_bear_prime_fields.pdf) · [中文译述](https://blog.csdn.net/mutourend/article/details/144541449)

### Teddy Bear

Teddy Bear 是 $q=3\cdot2^{30}+1$。它的 32 位模乘值得比较两种实现。论文把操作数写作 $3x_1+x_0$，以一项 30×30 位乘法加上小余数的交叉项完成归约。CUDA 的直接对照可保留普通单字域元素，以 $R=2^{32}$ 做 Montgomery 乘法。此时 $q^{-1}\equiv1+2^{30}\pmod R$，倍数可用低字加移位得到。用减法形式时，两个积的低字相消，再用高字差和借位完成修正。是否比论文表示快，要比较生成的指令和完整蝶形。由于 $q>2^{31}$，两种表示都要正确处理规范加减及 $-1$ 边界。它的基域加权长度上限只有 4，适合先做线性卷积。 [Solberg，New Bears at the Bear Market，§3](https://github.com/ingonyama-zk/papers/blob/main/polar_bear_teddy_bear_prime_fields.pdf)

## 普通整数乘法的变换长度

下表用相同的无符号系数界和二次幂补零规则。单元格为 digit 位宽／NTT 点数。超过一个素数的行需要分别变换并在进位前做 CRT。

| 模数 | 容量（bit） | 5,000 bit | 26,000 bit | 50,000 bit |
| --- | ---: | ---: | ---: | ---: |
| Goldilocks | 64.00 | 28／512 | 27／2048 | 26／4096 |
| BabyBear＋KoalaBear | 61.90 | 27／512 | 25／4096 | 25／4096 |
| Teddy Bear＋KoalaBear | 62.57 | 27／512 | 26／2048 | 25／4096 |
| $q_1$＋$q_2$ | 62.89 | 27／512 | 26／2048 | 25／4096 |
| Polar Bear | 39.99 | 15／1024 | 14／4096 | 14／8192 |
| Teddy Bear | 31.58 | 11／1024 | 10／8192 | 9／16384 |

BabyBear＋KoalaBear 可用 NVIDIA cuPQC-NTT 快速建立 32 位对照。Teddy Bear＋KoalaBear 的价值集中在补零台阶附近。26,000 位时，26 bit/digit 恰好需要 1000 个 digit，其系数上界超过 BabyBear＋KoalaBear 的容量，但落在 Teddy Bear＋KoalaBear 的容量内，所以后者可用 2048 点。到 50,000 位，两组仍都需要 4096 点。 [NVIDIA cuPQC-NTT 用法](https://docs.nvidia.com/cuda/cupqc/libraries/cupqc_ntt/cupqc_ntt_usage.html)

普通奇模数乘法还要计入整数乘积后的 REDC。仓库在 RTX 4060 Laptop 上以设备常驻依赖链测过 CGBN 与 Goldilocks NTT，单任务的完整乘积在 16K 采样点首次由 NTT Graph 胜出，普通模乘在 32K 首次胜出。192 和 1536 批量的两类运算都到 128K 采样点才胜出。这组结果只覆盖该探针、容器和批量。Stage2 多项式乘法还要按实际 Kronecker 槽或双轴形状计算长度及系数界。生产 CUDA Stage2 当前支持到 16,384 bit 算术模数。 [CGBN 对照及测量边界](../performance/CGBN_NTT_MULTIPLY.md) · [Stage2 资格](../usage/STAGE2.md)

## CUDA 对照口径

- 同长度对照衡量每点成本，选长对照同时计入少做或多做的变换点数。两种对照均记录 Edwards 四路融合是否启用。
- 线性卷积对照包含打包、正逆变换、逐点乘、CRT 和进位。普通模乘另计 REDC，并用相同输入与 CGBN 直接模乘比较。
- 完整 NAF 链固定曲线构造、sigma、窗口和 $B_1$，计时区间单列字典与主循环，用 GMP 和生产保存点核对规范末点。

以上长度与系数余量来自精确整数计算。双模加权及普通线性卷积的 CUDA 算子实测见[双模 NTT 原型验证](../development/CUDA_WEIGHTED_CRT_DRAFT.md)。
