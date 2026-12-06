# GMP-ECM 的 CUDA Stage 1 与 EDS-BGS Stage 2

## 源码版本

- MakerOfDopamine `eds-stage2`，`7217f7e9b08a`，对应 [`README.research`](https://github.com/MakerOfDopamine/gmp-ecm/blob/7217f7e9b08a0420964302e01809d6f7fe27cbd4/README.research) 和 [`eds2.c`](https://github.com/MakerOfDopamine/gmp-ecm/blob/7217f7e9b08a0420964302e01809d6f7fe27cbd4/eds2.c)。这是 CPU EDS-BGS 的数学和实现来源。
- MakerOfDopamine `gpu-perf`，`2a8e972759d6`，本机目录 `.refactor/gmp-ecm-MakerOfDopamine`。这里有 Edwards GPU Stage 1 和传统多项式 GPU Stage 2。 [README.gpu](https://github.com/MakerOfDopamine/gmp-ecm/blob/2a8e972759d60018c2655c922d106edea160e4e1/README.gpu)
- gchilders `gpu-stage1-dynamic`，`29c6976926b2`，本机目录 `.refactor/gmp-ecm-gchilders`。这里有自研 Montgomery CUDA Stage 1、传统 GPU Stage 2，以及将 EDS-BGS 移植到 CUDA 的实现。两个 fork 都包含历史上的 [CGBN 移除提交 `47c44fb`](https://github.com/gchilders/gmp-ecm/commit/47c44fb320f670a48d8c0f94cce4048aed0ca3b2)。

## Stage 1 的数学与曲线构造

Stage 1 对基点 $P$ 求 $Q=[s]P$，其中 $s=\operatorname{lcm}(1,\ldots,B_1)$，即每个素数取不超过 $B_1$ 的最大素数幂。若某个未知素因子 $p\mid N$ 上的基点阶整除 $s$，则 $Q\bmod p=O$，可从投影分母和 $N$ 的 GCD 得到因子。普通 GMP-ECM CPU Montgomery 路径逐素数幂推进，使用预编差分链或 PRAC；GPU 批处理先构造大整数 $s$，再共享标量、并行处理曲线。 [CPU 分派与点乘](../../.refactor/gmp-ecm-gchilders/ecm.c#L2259) · [批量指数与增量指数](../../.refactor/gmp-ecm-gchilders/batch.c#L60)

gchilders GPU 使用 Montgomery `PARAM3`，初始 $x=2$，$A_{24}=(A+2)/4=\sigma/2^{32}\bmod N$。倍点中 $A_{24}$ 的乘法只需一次 32 位 Montgomery 消元。MakerOfDopamine `gpu-perf` 另支持 `PARAM1`（$A_{24}=\sigma^2/2^{64}$，两轮消元）和 `PARAM2`（全宽曲线常数），以及默认的 `-param 4`，即带 6 阶有理挠点的 $a=-1$ twisted Edwards 曲线。`-param 4` 的整数编号驱动辅助曲线倍点，再映射到有理 Suyama 参数。它用 w12 NAF 和奇数倍仿射字典做点乘，按需生成扩展坐标 $T$，末点以 $(Z+Y):(Z-Y)$ 送入 Montgomery Stage 2。 [上游 `PARAM3` 点运算](../../.refactor/gmp-ecm-gchilders/gpu_stage1_kernel.cuh#L30) · [多种 Montgomery 常数](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_stage1_kernel.cuh#L44) · [上游 `-param 4` 构造](../../.refactor/gmp-ecm-MakerOfDopamine/edwards.c#L24) · [Edwards CUDA 点内核](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_edw_kernel.cuh#L21)

## CUDA Stage 1 如何移除 CGBN

### 原始替换与后续扩展

`47c44fb` 将 `cgbn_stage1.cu` 替换为 `gpu_stage1.cu` 和自研 `gpu_mont.cuh`，移除 Autoconf/Makefile 的 CGBN 依赖，并增加整数算术、GPU/CPU ladder 对照和吞吐工具。该提交覆盖 `PARAM3`，TPI 最高为 32，Stage 2 当时仍由 CPU 执行。后续提交引入跨 warp schoolbook、NTT、GPU Stage 2 及新的参数化。分析替换成本时，以这个原始范围和各分支的后续能力分别计量。 [原始提交和构建差异](https://github.com/gchilders/gmp-ecm/commit/47c44fb320f670a48d8c0f94cce4048aed0ca3b2) · [后续宽位与 NTT 分派](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L222)

### 32 位 limb、线程分组与进位

每个整数由 $n=\mathrm{TPI}\cdot L$ 个 32 位 limb 构成。线程 $t$ 的寄存器保存连续的 $L$ 个 limb，从 $tL$ 起。`L` 在编译期固定，warp 内 TPI 在运行时选择，内核档位由 `gpu_kset_*.cu` 分组实例化。运行时选型因此可以使用展开过的寄存器运算。

- **TPI=1** 时一条曲线占一个线程。使用独立的 solo 模板，线程本地用 PTX `add.cc/addc`、`sub.cc/subc` 和乘加指令传递进位。
- **TPI=2/4/8/16/32** 时使用 `gm_group`。相邻 lane 交换边界字，低 lane 用 shuffle 广播消元字。每个 lane 完成本地加法后产生 `generate` 和 `propagate`，用两次 warp ballot 得到组内位图 $G,P$。令 $U=(G\ll1)+P$，则 $(U\mathbin{\mathrm{xor}}P)$ 的低 TPI 位是各 lane 的输入进位，$U$ 的第 TPI 位是组输出进位。减法也用这条公式传播借位，只把传播条件换成局部全零。该算术要求参与组的 lane 同步到达，因此尾部用占位曲线补齐。
- **TPI=64/128** 时使用 `gm_wgroup`。warp 内仍用 shuffle，跨 warp 的边界字、广播量和进位摘要走双相位共享内存槽与组内命名屏障。乘法有两类调度，一类由首 warp 提前生成一批消元字，另一类让各 warp 分块齐步推进，按档位选择。

gchilders 快照的默认块为 128 线程。solo 到 $L=28$，奇数 $L$ 只编到 16，其上可测试下一偶数档。分布式和跨 warp 实例的 $L$ 上限为 24，保留 4 位余量时，一个 warp 的普通模数上限为 24,572 位，128 线程的 schoolbook 上限为 98,300 位。MakerOfDopamine 的 solo 档扩到 $L=32$，奇偶档都编译。它们是构建与布局上限，寄存器、共享内存及实际批量决定可用吞吐。 [线程分组与 PTX](../../.refactor/gmp-ecm-gchilders/gpu_mont.cuh#L21) · [跨 warp 调度](../../.refactor/gmp-ecm-gchilders/gpu_mont.cuh#L700) · [实例注册](../../.refactor/gmp-ecm-gchilders/gpu_kernels.h#L21) · [gchilders 几何常量](../../.refactor/gmp-ecm-gchilders/gpu_common.cuh#L28) · [MakerOfDopamine 几何常量](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_common.cuh#L28)

### 融合乘积与 Montgomery REDC

令基数 $\beta=2^{32}$，$R=\beta^n$，$n'_0=-N^{-1}\bmod\beta$。一轮先加一行乘积 $a_iB$，再用低字算出 $q_i=T_0n'_0\bmod\beta$，加 $q_iN$ 消去低字，最后右移一字：

$$
T\gets T+a_iB,\qquad q_i=(T\bmod\beta)n'_0\bmod\beta,\qquad
T\gets (T+q_iN)/\beta.
$$

执行 $n$ 轮后得到 $ABR^{-1}\bmod N$ 的代表元。仍在 Montgomery 域的 `PARAM3` 窄常数乘只做一轮，得到 $K\sigma/\beta\bmod N$。这解释了曲线专用常数和通用全宽乘法在同一套算术中的关系。

- **惰性余数。** $R\ge16N$，输入乘积 $S<16N^2$ 时，REDC 结果 $(S+qN)/R<2N$，因为 $q<R$。因此全乘后无需比较是否大于 $N$。减法在出现借位时加回 $2N$，点公式对中间和、差、平方另有边界。转用 AM、全宽 $A_{24}$ 或不同的 PRAC 公式时，要逐式检查输入范围；4 位余量本身无法推出所有点路径的范围。
- **协作乘法。** `gm_step2` 合并两行。中间累加器按偶、奇位置拆开，让 64 位乘加使用对齐的寄存器对，右移写入下一位置时合并进后续乘加链。跨 lane 只交换本轮越界字，最后统一折叠进位。极小档保留单行路线。
- **solo 与平方。** gchilders 的偶数 solo 档走 even/odd 累加布局，奇数 solo 档用通用行消元。当前偶数 solo 档的默认平方复用 `gm_mul_eo(a,a)`，其余 solo 档可走利用对称交叉项的平方，协作平方使用全乘。MakerOfDopamine 的后续版本补充了奇数 solo 档的对齐累加和专用平方，还按档位比较把 $N,2N$ 放在内核参数区或寄存器中。应以目标分支的实际 dispatch 和 SASS 为准评估收益。

参考入口为 `gm_group::resolve`、`gm_step2`、`gm_mul`、`gm_sqr`、`gm_mul_ui`。乘法在单个整数上仍是 schoolbook，优势来自融合消元、进位交换布局与寄存器使用。 [gchilders 乘法与平方](../../.refactor/gmp-ecm-gchilders/gpu_mont.cuh#L1108) · [点步的惰性上界](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L20) · [MakerOfDopamine 分档优化证据](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_dev/PERF_LOG.md#L60)

### Ladder 状态、运行时选型与宽位路线

主机从 $(P,[2]P)$ 开始，`PARAM3` 新曲线的这两个点为 $(2:1)$ 和 $(9:64A_{24}+8)$。按曲线连续上传四个 Montgomery 大整数 $(X_a,Z_a,X_b,Z_b)$ 和共享标量。每个切片从最高位方向推进，交换相邻点的角色后执行一次 xDBL 和一次 xADD。新曲线每位使用 4 次全乘、4 次平方及 1 次窄常数消元，差分点 $x(P)=2$ 对应左移。续算时从已归一化的 $x_0$ 构造相邻点，差分常数改为 $x_0$，相应位置改用全乘。切片结束把两点写回固定顺序。主机在批结束对 $Z_a$ 做逆或 GCD，成功时输出普通域 $X_a/Z_a$。从较小 $B_1$ 的完成点续算时，标量是新旧光滑指数之商。 [ladder 和状态槽](../../.refactor/gmp-ecm-gchilders/gpu_stage1_kernel.cuh#L86) · [分片与末点](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L636) · [指数续算入口](../../.refactor/gmp-ecm-gchilders/cudawrapper.c#L696)

`gpu_ecm_stage1_plan` 先按位宽加 4 位余量计算最低 limb 数，对每个 TPI 取能装下的最小 $L$，并比较小位宽的相邻偶数 solo 档。未指定批量时用 occupancy 和 SM 数估算填满一轮需要的曲线数。`time_plan` 预热模块，再用固定标量位串、零点数据和 CUDA event 测约 20 ms 以上，按 `秒/(曲线×位)` 选优。生产切片从 16 位起逐步调整到约 100 ms，保留 GPU 数据，主机在切片边界检查停止与进度。零数据适合作为上游固定控制流的候选筛选；ECM-ELF 的入口横跨不同点公式、字典和 checkpoint 口径，因此应再用真实任务测端到端。 [候选计时](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L152) · [候选枚举与缓存](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L280) · [生产分片](../../.refactor/gmp-ecm-gchilders/gpu_stage1.cu#L636)

宽位时 gchilders 在跨 warp schoolbook 和整数 NTT 之间实测选型。`gpu_ntt.cu` 仍执行同一条 `PARAM3` ladder，一块处理一条曲线，曲线状态和临时数在全局内存，单次变换占用块共享内存。MakerOfDopamine 另有窄位 `-param 4` 专用承载分支，在 $F=2^k\pm1$ 上用完整积加封闭式 Montgomery 商，归约主要是移位及加减，无需逐字乘 $N$，最终将结果投影到 $N\mid F$。该承载路径为 solo，编译档至 32 个 limb，覆盖约千位输入。上游这组加速条件与 ECM-ELF 的宽位加权 NTT 条件不同，分别看各自的位宽、曲线和批量。 [NTT 数据流](../../.refactor/gmp-ecm-gchilders/gpu_ntt.cu#L21) · [特殊模数归约](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_sp.cuh#L24) · [特殊模数计时条件](../../.refactor/gmp-ecm-MakerOfDopamine/README.gpu#L175)

## Stage 2 的多项式方法与 EDS-BGS

### 多项式方法

对 Stage 1 点 $Q$，如果 $\operatorname{ord}(Q\bmod p)=q$ 且 $q=iD\pm j$，那么 $[iD]Q=\pm[j]Q\bmod p$，两者有相同的 $x$ 坐标。传统多项式 Stage 2 把 baby $x_j$ 作为 $F$ 的根，逐批从 giant 坐标得到 $G$，将乘积折入模 $F$ 的累计量，再对各 baby 根求值、积累并求 GCD。MakerOfDopamine `gpu-perf` 在 GPU 上保留 GMP-ECM 的多项式参数和 Brent–Suyama 扩展。其 GPU 素数枚举 BSGS 则以区间素数为目标，是另一条 continuation 路径。ECM-ELF 的传统多项式方法使用自身的点生成、NTT 打包、归约和 scaled 下降。 [上游多项式实现](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_s2poly.cu#L21) · [GPU 方法选择](../../.refactor/gmp-ecm-MakerOfDopamine/README.gpu#L82) · [ECM-ELF Stage 2 实施依据](../architecture/STAGE2.md#执行步骤)

### EDS 递推、和集与平移

在有良好约化的短 Weierstrass 模型 $y^2=x^3+ax+b$ 上，设 $\psi_k=\psi_k(Q)$ 为除法多项式的值。$\psi_k\equiv0\bmod p$ 当且仅当 $[k]Q=O\bmod p$。对分母可逆的指标 $m,j$，传统坐标差可写为

$$
x([m]Q)-x([j]Q)=-\frac{\psi_{m+j}\psi_{m-j}}{\psi_m^2\psi_j^2}.
$$

EDS-BGS 直接构造 $\psi$ 值的指标乘积。固定步长 $D$ 后令 $s_j=\psi_{e+jD}$，由四个连续种子和三个步长常数生成整条序列：

$$
s_{j+2}s_{j-2}\psi_D^2=s_{j+1}s_{j-1}\psi_{2D}^2-s_j^2\psi_{3D}\psi_D.
$$

令 $D=2M$，$M$ 为奇数且平方自由，$h=D/2$，giant 中心为 $g_m=(2m+1)h$。取一组偏移 $Z$ 使 $h-Z$ 恰好覆盖全部 $\varphi(D)$ 个可逆剩余类。构造用 $R_f=\{-(f-1),-(f-3),\ldots,f-1\}$ 和恒等式 $R_{fr}=rR_f+R_r$，分解 $Z=\sum_{p\mid M}(D/p)R_{p-1}$。例如 $D=30$ 时，$Z=\{\pm10\}+\{-18,-6,6,18\}$，$15-Z\bmod30=\{1,7,11,13,17,19,23,29\}$。

对一个部分和集 $S$，定义 $\Theta_S(v)=\prod_{z\in S}\psi_{v-z}$。并入新集合 $T$ 时，利用 $\Theta_{S+T}(v)=\prod_{t\in T}\Theta_S(v-t)$ 逐层构造。每次要从已知源序列 $v_j=v_0+jD$ 把 $\Theta_S$ 平移到 $w_i=w_0+iD$。令 $c=\sum S-\sum_jv_j$、$\delta=w_0-v_0$、$a(d)=\psi_{\delta+dD}$、$b(d)=\psi_{\delta-c+dD}$，则椭圆插值可以写成

$$
\Theta_S(w_i)=\left(\prod_j a(i-j)\right)
\sum_k \frac{\Theta_S(v_k)}{R_k\psi_{-c}}\,\frac{b(i-k)}{a(i-k)},\qquad
R_k=\prod_{j\ne k}\psi_{(k-j)D}.
$$

这是两侧对角缩放加上按 $i-k$ 索引的 Toeplitz 卷积。取 NTT 卷积的中间段就能得到所需输出。构造使用轻微偏置的源窗口来避免 $c=0$。最终分块平移到全部 giant 位置，复用源频谱，滑动更新卷积核；末轮省去已知可逆的缩放因子。两侧 giant 范围延伸到足以覆盖请求区间内的可逆剩余类。相同公式也解释了边界外少数指标可能参与积累。 [上游数学 §2.3–2.9](https://github.com/MakerOfDopamine/gmp-ecm/blob/7217f7e9b08a0420964302e01809d6f7fe27cbd4/README.research) · [CPU 平移和阶段入口](https://github.com/MakerOfDopamine/gmp-ecm/blob/7217f7e9b08a0420964302e01809d6f7fe27cbd4/eds2.c#L1154)

### CPU 与 CUDA 实现差异

CPU 让多条递推链同步前进，每步用前缀积批量反演。CPU `inv_robust` 把不可逆项暴露的因子记录下来，在剩余余因子上继续，避免丢掉同一曲线的后续命中。CUDA 使用交错的分子／分母递推，之后统一归一化。积树在 GPU 计算，根交给主机 GMP 求逆，再把逆传播回设备。根不可逆时识别受影响曲线，并由 CPU EDS 重算；其他曲线继续。GPU 使用小素数 RNS/NTT 计算中间乘积。长窗口拆块，避免把最大 $D$ 直接绑定到单次 NTT 的长度上限。该算法仍使用求逆的积树，省去的是传统方法的 $F/G$ 多项式乘积树、模 $F$ 归约和多点评估。 [CPU 多因子求逆](../../.refactor/gmp-ecm-gchilders/eds2.c#L361) · [CUDA 交错递推](../../.refactor/gmp-ecm-gchilders/gpu_eds.cu#L378) · [CUDA 求逆](../../.refactor/gmp-ecm-gchilders/gpu_eds.cu#L1042) · [分块平移](../../.refactor/gmp-ecm-gchilders/gpu_eds.cu#L2057) · [回退入口](../../.refactor/gmp-ecm-gchilders/cudawrapper.c#L798)

## 与 ECM-ELF 的适配

### GPU Stage 1 去 CGBN 的实现边界

1. **先比较同一条 `PARAM3` ladder。** ECM-ELF 已有对 `PARAM3` 的窄常数乘优化。候选实现的差异应集中在自有算术、TPI 与寄存器布局。以现有 Montgomery workflow 供给同一 $N$、$B_1$、固定 sigma 清单和同一标量前缀，复用现有切片完成游标与外层结果发布。设备 ABI 只暴露整数数组、实际 limb 数、算术域、标量和切片区间。小档可用 solo 字段作为对照，再比较实际会上机的 TPI 形状。 [当前后端入口](../../src/cuda/stage1/montgomery/workflow.cpp) · [参数化与现有窄常数乘](../../src/cuda/stage1/montgomery/runtime.cu#L122) · [切片合同](../architecture/STAGE1.md#cuda-cgbn-切片提交)
2. **按曲线和算法逐项覆盖。** `PARAM0/2` 需要全宽 $A_{24}$ 和对应差分点常数。resident 与 PRAC 使用各自的点状态和进度编码，并要验证每种 xDBL/xADD 组合下的惰性边界。Edwards 保留原 AM 的 $a=1$、$48\,\mathrm{lcm}$ 及 NAF 字典合同。ECM-ELF 已有无 CGBN 的一线程一曲线 `thread` 路径，可用现有 FIPS/CIOS 字段直接作窄位基线。宽位已有原生 CUDA NTT。若评估上游 $a=-1$ 的 6 次混合加点，可用已对拍的 AM 2-同源和对偶同源返回原末点，同时保留异常处理与原曲线因子语义。 [既有 thread 路径](../../kernels/cuda/stage1_edwards_thread_variant.cuh) · [FIPS/CIOS 字段](../../src/opencl/resources/edwards/field.clh) · [CUDA 后端分派](../../src/ecm/stage1/execution.cpp#L17) · [AM 2-同源对照](ECM_EDWARDS_MATH.md#22-用-2-同源计算原-am-曲线的末点)
3. **显式处理旧 checkpoint。** CUDA Montgomery ladder V5 和 Edwards CGBN 的算术载荷使用普通整数，可以经旧 codec 验证后用新 radix 重新编码。验证要覆盖普通双点顺序、标量位或 NAF 列游标、固定 sigma、点/常数身份和占位通道。CUDA resident/PRAC 载荷是旧 radix 下的设备 Montgomery 域，须先按原布局和 $R=2^{\text{BITS}}$ 解码，再验证计划和位置、转入新域。应在同一确认完成的切片上比较投影点与因子分类。最终 save 仍以普通 $X/Z$ 及既有曲线身份交给 Stage 2。 [各后端及历史载荷](../architecture/CHECKPOINT.md#4-后端载荷总览) · [Montgomery 旧格式导入](../../src/cuda/stage1/montgomery/checkpoint.cpp) · [Edwards 载荷](../../src/cuda/stage1/edwards/checkpoint.cpp)
4. **以真实依赖闭包衡量移除范围。** CUDA Stage 1 目标还牵涉生成实例、PRAC、诊断、CGBN 算术自检和发布构建。CUDA Stage 2 的协作点链、baby wheel 以及部分子树路径独立引用 CGBN。Stage 1 去依赖时，应逐目标收紧头文件可见性，并用完整 build 检查实际引用。全仓库移除 CGBN 还需要 Stage 2 另行验证。 [CUDA 源文件清单](../../tools/build/internal/cuda_sources.cmake) · [生成实例](../../tools/build/internal/cuda_modules.cmake) · [构建头依赖](../../CMakeLists.txt#L430) · [Stage 2 协作字段](../../src/cuda/stage2/device/point_coop_field.cuh)

算术验收可以先用 GMP 比较普通模数和梅森数下的模加、模减、模乘、平方、窄常数、借位及接近 $2N$ 的代表元，再用差分加法/倍点对拍 0/1 切换、切片恢复和完整末点。曲线级验收需要合数与已知因子，记录真实曲线的因子集合、最小 $B_1$、规范 save、停止及续算。性能需在同卡同频率或同功耗策略下比较相同曲线数，区分单曲线延迟、整批曲线每秒、内核寄存器及 local spill、启动/建表、检查点开销。上游 `time_plan` 可作为筛候选的范例，ECM-ELF 的放行数据应来自真实点状态和完整批次。

上游的 `gpu_arith_test.cu` 对多档 TPI/L（含 64/128 线程）做 GMP 算术对拍。`gpu_compare.sh` 固定 `PARAM3` 的 sigma 序列和 $B_1$，对能运行的档比较新 GPU 与参考 GPU 的归一化存档和返回码。参考程序无法运行时，改用纯整数 Python ladder 对拍。两个工具可用来区分单个模运算、GPU 几何和端点位序的问题。 [GPU 算术测试](../../.refactor/gmp-ecm-gchilders/gpu_dev/gpu_arith_test.cu) · [新旧 GPU 比较](../../.refactor/gmp-ecm-gchilders/gpu_dev/gpu_compare.sh) · [独立 ladder](../../.refactor/gmp-ecm-gchilders/gpu_dev/gpu_ref_ladder.py#L28)

### EDS 可以消费现有 Stage 1 save

AM Edwards 和 Suyama PARAM0 save 都给出归一化 Montgomery 横坐标 $u$ 及重建曲线常数所需的曲线身份。由 $A=4A_{24}-2$ 与 $g=u^3+Au^2+u$ 可在 $g v^2=u^3+Au^2+u$ 上选择 $(u,1)$，再得到短 Weierstrass 坐标和曲线常数

$$
x_W=\frac{3u+A}{3g},\qquad y_W=\frac{1}{g},\qquad a_W=\frac{3-A^2}{3g^2},\qquad b_W=y_W^2-x_W^3-a_Wx_W.
$$

在转换分母可逆时，原 Montgomery 纵坐标可以相对于末点自身的纵坐标缩放，因而只需 $u,A$ 就能保存点阶。$3g^2$ 不可逆时按目标 $N$ 求 GCD。若采用梅森承载 $F$，用 $N\mid F$ 保证加乘结果投影正确，分母单位性、逆元和 GCD 仍按 $N$ 判定。逆元可在目标环算出后提升给承载运算。 [上游转换公式](../../.refactor/gmp-ecm-gchilders/ecm.c#L110) · [本仓库存档解析](../../src/common/stage2/input.cpp#L73) · [本仓库承载合同](../../src/common/stage2/modulus.h#L9)

适配时可复用设备卷积与输出窗、积树归一化、规范余数/GCD、目标环和存档接口。EDS 需要单独的 $D$ 与平移窗口规划，同一个 $D$ 下的源窗口宽度为 $\varphi(D)$，当前多项式方法的 baby 次数为 $\varphi(D)/2$。覆盖需要逐项核对区间内 $q\mid D$ 的小素数、两端补齐、`gcd=N` 的二次判定、非单位分母、余因子续算及额外命中。上游 EDS 缺少 Brent–Suyama 扩展，因此对照要记录实际指标覆盖和扩展资格。两条 Stage 2 路线的原始积可因可逆尺度不同而变化。固定曲线和边界的比较应使用因子集合和最小 $B_2$。 [现有卷积窗口接口](../../src/cuda/stage2/product.h#L226) · [现有范围及小素数路径](../architecture/STAGE2.md#输入与表示) · [上游 EDS 覆盖规划](../../.refactor/gmp-ecm-gchilders/eds2.c#L2057)

## 证据和待验证范围

- **Stage 1 上游测量。** MakerOfDopamine `gpu-perf` 的 RTX 3070 数据在 60–300 位十进制数、$B_1=3\times10^6$ 至 $2.6\times10^8$ 的网格上，`-param 4` 的 GPU Stage 1 每 bit 耗时为 `-param 2` 的 0.83–0.88。这个比值同时涉及曲线模型、点公式和布局。`PERF_LOG` A 中 270/300 位十进制输入从 TPI2 换到 TPI1 后的 Stage 1 比值为 1.20/1.26，来自已去 CGBN 的同一上游路线内的档位实验。具体计时、构建身份和 GPU 条件见各实验节，功耗或样本数未给出时保留上游的证据边界。 [Edwards 数据与输入范围](../../.refactor/gmp-ecm-MakerOfDopamine/README.gpu#L147) · [档位测量](../../.refactor/gmp-ecm-MakerOfDopamine/gpu_dev/PERF_LOG.md#L501)
- **Stage 2 上游测量。** MakerOfDopamine 在 i5-12600KF、GMP 6.3.0、662/997 位 `PARAM3` 同余数、同有效覆盖及单线程条件下，用 3 次中位数得到 EDS Stage 2 比其最快传统配置快 2.72–3.65 倍。gchilders T4 以 $B_1=10^6$ 对应的默认 $B_2$ 作为显式 Stage 2 边界，报告 1.6–3 倍。为隔离 Stage 2，计时使用 $B_1=1000$，从总墙钟扣除相同曲线数的纯 Stage 1 运行。每因子时间进一步使用上游概率模型和 Stage 1 线性估算。GPU EDS 递推档最多为 32 个线程各 12 个 limb，约 12,280 位，ECM-ELF 的生产 CUDA Stage 2 算术可覆盖到 65,536 位，宽位速度需要独立测量。 [CPU 测量 §4–5](https://github.com/MakerOfDopamine/gmp-ecm/blob/7217f7e9b08a0420964302e01809d6f7fe27cbd4/README.research) · [T4 GPU 测量与限制](../../.refactor/gmp-ecm-gchilders/gpu_dev/eds_plan.md#L638) · [ECM-ELF 位宽](../architecture/STAGE2.md#宽位-baby-分母乘积)
- **独立数学核对。** 小素域对照使用素数 101、103、107、109，遍历五个 $A$ 值下可提升到 Montgomery $B=1$ 的非退化点。1,044 个输入点的 52,200 个倍点核对了短 Weierstrass 横坐标和除法多项式零值判据，另核对 3,929 个分母可逆的坐标差。在四个阶约为一千的素域上，以直接乘积核对了 640 个插值输出。去 CGBN 部分以逐 lane 传播核对 9,840 组不超过 8 lane 的穷举掩码和 4,096 组 32 lane 掩码，还用 BigInt 验证了 3,072 组逐字 REDC 及单轮窄常数乘的范围、同余式。上述检查在主机上执行，CUDA 内核吞吐、跨 warp 屏障和旧存档迁移仍需设备或集成实测。
- **适配验证入口。** Stage 1 以固定 `PARAM3` 的 GMP/CGBN 同前缀点对拍起步，随后比较已有 Edwards `thread` 和 NTT。Stage 2 先用当前 save 建立 CPU EDS 对照，再比较 CUDA 单曲线与双曲线。一次对比固定实际覆盖区间，测时间与峰值内存；另一次固定用户输入的 $B_1/B_2$，核对因子和最小命中界限。两组证据各自对应工程吞吐和数学兼容性。
