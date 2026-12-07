# ECM Stage 2 的 Brent–Suyama 扩展

Prime95 的 ECM Stage 2 使用线性点列，通过素数重定位和完整 G 块扩大线性覆盖。GMP-ECM 支持把点列下标映射到幂或 Dickson 多项式，以增加规划上界之外的命中。五组固定覆盖范围的概率计算中，Dickson 使整条曲线的单曲线成功率相对提高 **5.5%–13.1%**。这部分收益要和生成 F/G 根的额外成本一起计算，尤其是批量重放已经完成的 Stage 1 存档时。

源码依据为 Prime95 `c29a8ca1` 和此前性能对照所用的 31.6 b01，以及 GMP-ECM `17b5cdf1`（`7.0.6-dev`）。以下分析限于 ECM。算法和双轮筛的出处见 [Zimmermann 与 Dodson，*20 Years of ECM* §§3.4–3.5](https://members.loria.fr/PZimmermann/papers/ecm.pdf#page=10)。

## 1. 点列变换与额外命中

设 $N$ 是分解目标，$p\mid N$ 是待找素因子，$Q$ 是 Stage 1 结束点。经典半光滑情形下，$Q\bmod p$ 的阶只剩一个素数 $q>B_1$。线性 Stage 2 比较 $[u]Q$、$[v]Q$ 的横坐标。当 $q\mid u\pm v$ 时，两点相等或互为负点，横坐标差在模 $p$ 下为零。多项式 Stage 2 把 baby 点和分块的 giant 点组织为 F/G 根，再用乘积树、余式计算和 GCD 汇总这些比较。

Brent–Suyama 改为比较 $[f(u)]Q$、$[f(v)]Q$。若 $u\equiv\pm v\pmod q$，对这里使用的幂与 Dickson 多项式总有 $f(u)\equiv\pm f(v)\pmod q$，原线性碰撞得以保留。$f(u)\pm f(v)$ 的其他代数因子则增加命中机会。例如

$$
D_3(60)-D_3(7)=(60-7)(60^2+60\cdot 7+7^2+3)=53\cdot8\cdot509.
$$

这对下标在线性情形下命中点阶 53，改成 $D_3$ 后也可命中点阶 509。这里的 509 是模 $p$ 的 **点阶**，$p$ 才是最终通过 GCD 找到的因子。额外命中取决于实际计算的下标对及 $q$ 的同余类，因此依赖轮参数、起点和块数。 [Brent–Suyama 推导](https://members.loria.fr/PZimmermann/papers/ecm.pdf#page=10)

## 2. Prime95 的线性覆盖

Prime95 在 prime pairing 和 `polymult` 间按内存与成本选型。前者按配对表积累横坐标差，后者以 $[j]Q$、$[iD]Q$ 作为 F/G 根。`polymult` 的 baby 点沿以 6 为步长的链产生，giant 点由 `mQ_next_array` 沿固定差点推进，批量归一化后交给 G 树。两份受检源码的 ECM 路径均以这些线性下标生成点。 [Prime95 Stage 2 选型](../../.refactor/prime95/ecm.cpp#L5982) · [配对循环](../../.refactor/prime95/ecm.cpp#L8759) · [baby 点生成](../../.refactor/prime95/ecm.cpp#L9006) · [giant 点生成](../../.refactor/prime95/ecm.cpp#L5367) · [31.6 b01 对应路径](../../.refactor/p95v3106b01.source/ecm.cpp#L5334)

对可重定位的素数 $q$，规划器利用小倍数 $r q$ 仍能消去点阶 $q$，以较高位置的线性下标对覆盖较低端的 $q$。`polymult` 还把 G 块填满，按实际段数重算区间起点和终点。`kruppa_adjust` 使用规划后的 $B_2/B_1$ 给曲线估价，再除以整曲线成本。这些步骤能以同样的块数覆盖更大的线性区间。与其他线性后端做性能和成功率对照时，使用各自规划后的实际 $B_2$。 [重定位与整块补齐](../../.refactor/prime95/ecm.cpp#L5840) · [成本评分](../../.refactor/prime95/ecm.cpp#L5973) · [Prime95 端点复算](PRIME95_STAGE2.md#4-b2-上扩完整-g-多项式与-relocation) · [同实际 B2 性能对照](../performance/STAGE2.md#cpu-gwnum-与-prime95-中档-b2-对照)

## 3. GMP-ECM 的幂、Dickson 与有限差分

`bestD` 先选步长 $d_1$、与其互素的第二轮参数 $d_2$、多项式次数 $d_F$ 和 G 块数 $k$。F/G 根的下标分别为 $j d_2$ 和 $i d_1$，轮筛避开与对应轮参数有公因子的下标。`bestD` 按 $f(x)=x$ 计算覆盖，之后根生成接收同一规划和选定的 $f$。 [覆盖条件](../../.refactor/gmp-ecm/bestd.c#L38) · [F 根](../../.refactor/gmp-ecm/ecm2.c#L423) · [G 根](../../.refactor/gmp-ecm/ecm2.c#L594)

`-power e` 令 `S=e`，使用 $x^e$。`-dickson e` 令 `S=-e`，使用参数 $a=-1$ 的 Dickson 多项式。其递推为 $D_0=2$、$D_1=x$、$D_{e+2}=xD_{e+1}+D_e$。`-power 1` 可作为线性对照。`choose_S` 根据规划区间长度选择默认值。识别为 Fermat 数时默认用一次式。 [多项式实现](../../.refactor/gmp-ecm/stage2.c#L38) · [库参数](../../.refactor/gmp-ecm/README.lib#L71) · [默认选择](../../.refactor/gmp-ecm/ecm.c#L832) · [Fermat 数分支](../../.refactor/gmp-ecm/ecm.c#L1065)

| 规划区间长度 $B_2-B_{2\min}$ | 默认 $f(x)$ |
| --- | --- |
| $<10^7$ | $x$ |
| $[10^7,10^8)$ | $x^2$ |
| $[10^8,10^9)$ | $D_3(x)$ |
| $[10^9,10^{10})$ | $D_6(x)$ |
| $[10^{10},3\times10^{11})$ | $D_{12}(x)$ |
| $\ge 3\times10^{11}$ | $D_{30}(x)$ |

实现先把 Montgomery 横坐标转换到短 Weierstrass 曲线。对每条等差下标序列 $x_i$，先在整数侧计算 $f(x_i)$ 的有限差分初值，再把各阶初值乘到 $Q$ 上。记 $R_j(i)=[\Delta^j f(x_i)]Q$，则 $R_j(i+1)=R_j(i)+R_{j+1}(i)$，最高阶差分恒定。因此每步递推最多约 $e$ 次点加，起点只需构造一次。`addWnm` 将多个进度和差分层的分母合并做批量求逆，求逆失败时用 GCD 查找因子。固定 $d_F,k$ 后，扩展的直接成本主要来自曲线点运算，后续 F/G 乘积树、折叠和求值仍使用同样的多项式规模。 [坐标转换](../../.refactor/gmp-ecm/ecm.c#L81) · [整数有限差分](../../.refactor/gmp-ecm/stage2.c#L94) · [点加与批量求逆](../../.refactor/gmp-ecm/ecm2.c#L259) · [多项式 Stage 2](../../.refactor/gmp-ecm/stage2.c#L555)

## 4. 概率模型与复算

仓库的 `tools/ecm_prob/rho.py` 移植了 GMP-ECM 的 Dickman 半光滑模型。模型先估计 Stage 1 概率 $p_1$ 和线性 Stage 2 的增量，再将 $q>B_2$ 的额外碰撞概率积分进去。对 Dickson 阶数 $e$，按可逆同余类平均 $1-\exp(-c_e(q)n_r/q)$，其中 $c_e(q)=(\gcd(q-1,2e)+\gcd(q+1,2e)-4)/2$。GMP-ECM 用 $n_r=k\,d_F^2$ 近似比较规模。$D_\mathrm{eff}=\exp(3.134)\approx22.97$ 是本次沿用的 Suyama 光滑性修正，Stage 2 轮步长另记为 $D$ 或 $d_1$。 [GMP-ECM 概率入口](../../.refactor/gmp-ecm/ecm.c#L854) · [Dickson 概率项](../../tools/ecm_prob/rho.py#L229) · [自定义有效除子和扩展参数](../../tools/ecm_prob/rho.py#L326)

表中位数为待找素因子的十进制位数 $m$，参考素因子大小取 $10^{m-0.5}$。前两档采用本机试验的规划，后三档采用论文的 $B_1,B_2,d_F,k$，统一用当前 Python 工具计算。线性与 Dickson 每行共享同一规划。对于显式请求 $B_2$ 的 GMP-ECM 日志，`Using` 行打印请求值，表内前两档按 `bestD` 的 $i_1$ 和整块数重算几何上界。期望曲线数为 $1/p_{12}$。 [日志 B2 的恢复](../../.refactor/gmp-ecm/ecm.c#L1258) · [几何上界](../../.refactor/gmp-ecm/bestd.c#L260) · [论文参数表](https://members.loria.fr/PZimmermann/papers/ecm.pdf#page=11) · [原始概率结果](../../data/stage2/brent-suyama/model.json)

| 因子位数 | $B_1$ | 规划 $B_2$ | $d_F$ | $k$ | Dickson 阶数 | 期望曲线数，线性 → Dickson | 相对概率增益 | 补权重后的增益 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 250,000 | 172,047,340 | 2,048 | 4 | 3 | 426 → 404 | 5.50% | 4.70% |
| 35 | 1,000,000 | 1,045,563,762 | 4,096 | 6 | 6 | 986 → 910 | 8.38% | 8.30% |
| 40 | 3,000,000 | 4,592,487,916 | 14,400 | 2 | 6 | 2,658 → 2,462 | 7.96% | 7.54% |
| 50 | 43,000,000 | 198,654,756,318 | 92,160 | 2 | 12 | 8,564 → 7,840 | 9.24% | 8.85% |
| 55 | 110,000,000 | 729,484,405,666 | 181,440 | 2 | 30 | 20,418 → 18,049 | 13.12% | 13.10% |

“补权重”是对数值积分的敏感性复算。上游 `brentsuyama` 和 Python 移植在最后一个不足整步的梯形项上省略了碰撞权重，因此令 $n_r=0$ 时仍可得到小的正增量。复算在该梯形的两个端点都乘回权重，各档增益为 4.70%–13.10%。表中两列均为模型估计，取样测量命中率仍需独立采集曲线和目标素因子。 [上游积分末段](../../.refactor/gmp-ecm/rho.c#L548) · [Python 移植](../../tools/ecm_prob/rho.py#L229) · [本次复算脚本](../../data/stage2/brent-suyama/model.py)

## 5. 固定存档的成本复测

2026-12-06 在 Ryzen AI 9 HX 370、Windows x64 上使用本地 GMP-ECM `7.0.6-dev` Release 静态库。每个模数由探针确定性生成，使用 Suyama `param=0`、$\sigma=26$ 计算一次 Stage 1，再把同一横坐标与完成界限交给各实验组。开启 NTT，固定 4096 MiB 预算、单线程、逻辑 CPU 0。每组预热一次，再交错执行三次并取中位数，各次均返回 NF。原生日志 `Step 2 took` 是进程用户态 CPU 时间，探针另记录了从库调用至返回的墙钟时间，后者还包含该调用的规划和日志输出。功耗、频率及独占 CPU 条件未采集。三路复测的 `probe.exe` SHA-256 为 `4ea6a3aa493f0695c62d1f491809d722b391e47ea2a68776794530bf1f26d0b7`。 [探针源码](../../data/stage2/brent-suyama/probe.c) · [GMP-ECM 在 Windows 的计时定义](../../.refactor/gmp-ecm/auxlib.c#L104)

| 模数位宽 | 请求 $B_2$ | 规划 $B_2$ | $d_1/d_2$ | G 块 | 多项式 | Stage 2 CPU（秒） | 调用墙钟（秒） |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 1,024 | 130,000,000 | 172,047,340 | 19,110 / 11 | 4 | 线性 | 0.735 | 1.283 |
| 1,024 | 130,000,000 | 172,047,340 | 19,110 / 11 | 4 | Dickson(3) | 0.766 | 1.852 |
| 1,024 | 176,064,378 | 215,102,170 | 19,110 / 11 | 5 | 线性 | 0.875 | 1.751 |
| 2,048 | 1,000,000,000 | 1,045,563,762 | 39,270 / 13 | 6 | 线性 | 5.797 | 11.422 |
| 2,048 | 1,000,000,000 | 1,045,563,762 | 39,270 / 13 | 6 | Dickson(6) | 6.641 | 18.339 |

1024 位的三路复测中，固定 4 块时 Dickson(3) 增加约 4.2% CPU 时间。独立的两路复测从 0.516 增至 0.578 秒，增幅约 12%，反映这档的测量波动。2048 位固定 6 块时，Dickson(6) 增加约 15% CPU 时间，差分初始化和 F/G 根生成分项合计的中位数从 0.265 升至 1.484 秒。分项与总计分别取中位数。 [1024 位三路日志](../../data/stage2/brent-suyama/1024-three-way.log) · [1024 位两路日志](../../data/stage2/brent-suyama/1024.log) · [2048 位日志](../../data/stage2/brent-suyama/2048.log)

在 1024 位样本上，以 30 位十进制因子为目标，4 块 Dickson(3) 和 5 块线性规划的期望曲线数分别约为 **404 和 406**。概率接近时，Dickson 少用了约 **12% 的用户态 CPU 时间**，对应少做一个 G 块。墙钟排序在这组有波动的复测中相反。这个样本说明要把扩展与提高 $B_2$ 后的实际块数一起比较。 [三路模型及耗时](../../data/stage2/brent-suyama/model.json)

## 6. 对 ECM-ELF 的适用性

对已有 Stage 1 存档，用 $(p_{12}-p_1)/[(1-p_1)T_2]$ 比较单位时间命中率。新曲线用 $p_{12}/(T_1+T_2)$。例如 2048 位样本中的 35 位十进制因子模型，已有存档的条件成功率相对增加约 9.0%，低于这次 Dickson(6) 增加的用户态 CPU 时间。计入 Stage 1 后，收益取决于该阶段占整曲线的比例。 [条件概率与收益数据](../../data/stage2/brent-suyama/model.json) · [ELF Auto B2 的评分口径](../architecture/AUTO_B2.md#收益比例与搜索)

- **libecm 对照入口。** ECM-ELF `0.84.0`（`a1872172`）向 `ecm_factor` 显式传入 `S=1`。只改变这个参数即可先在相同的模数、曲线、sigma 和存档上比较线性、Dickson 与增大 $B_2$ 三种策略。 [ELF 调用位置](../../src/ecm/stage2/edwards/cpu/main.cpp#L649)
- **GWNUM 或 CUDA 多项式后端。** F/G 乘积树、折叠和下降可复用。新增成本集中在支持完整点加的有限差分根生成器、坐标转换、批量求逆和非单位分母恢复。原有线性横坐标递推按固定差点工作，有限差分各阶的点加需要各自的状态。若在生产路径引入扩展，需验证原区间覆盖、额外命中和异常恢复，再把实际耗时与概率加入规划评分。 [多项式 Stage 2 数学](ECM_STAGE2_MATH.md) · [GMP-ECM 的坐标转换](../../.refactor/gmp-ecm/ecm.c#L81)
- **EDS-BGS。** 现有的 `eds` 和 `eds-gw` 把线性下标的轮筛与平移组织成中间乘积。要获得 Dickson 对应的额外碰撞，需要重新推导其序列和平移关系，GWNUM 多项式支持本身只改变算术后端。 [EDS-BGS 覆盖与适配条件](GMP_ECM_GPU_STAGE1_EDS_STAGE2.md#eds-可以消费现有-stage-1-save)
