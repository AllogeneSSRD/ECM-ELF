# 固定数学与第三方源码资料

这里保留数学原理、算法推导和第三方实现研究，允许公式、引用代码、伪代码和数据流图。它们按研究的版本与条件阅读，不随本仓库实现状态删改；错误仍需核对修正。使用方式、当前实现、默认参数与性能资格见[项目文档](../README.md)。

## ECM 数学

- [低成本 ECM 曲线研究](ECM_LOW_COST_CURVES.md)给出二次扭转、平移二同源倍点、换基搜索、加权 NTT 校验和命中率对照。
- [PARAM3 点公式和计算成本](ECM_LOW_COST_CURVES.md#param3-点公式和计算成本)详解 XZ 阶梯、单字特乘、CGBN 与 AM 对照、16 和 17 次变换方案及固定 sigma 的命中相关性。
- [ECM 有理曲线与梅森专用参数化研究](ECM_MERSENNE_PARAMETERIZATION.md)汇总指数匹配、群阶整除性、起点生成限制、真实因子验证与下一步试验。
- [GPU Stage1 数学流程](ECM_STAGE1_GPU_MATH.md)：输入、ladder、因子提取、并行和成本；来自 `ECM_GPU_FLOW.md`。
- [Montgomery / Suyama / Lucas / PRAC](ECM_MONTGOMERY_MATH.md)：差分公式、标量、链复用与 Prime95/GMP-ECM 入口。
- [Edwards 构造与公式](ECM_EDWARDS_MATH.md) 涵盖 Atkin–Morain、扩展坐标、NAF、坐标转换及 Prime95 v6 格式。各倍点分支及配置见 [Prime95 倍点算法](ECM_EDWARDS_MATH.md#21-prime95-倍点算法编号与-fft-条件)。
- [梅森因子同余与曲线命中率](ECM_EDWARDS_MATH.md#42-按梅森因子允许的同余类筛选曲线族)收录随机曲线对照图、2018 年因子快照分析及历史比例重加权。
- [参数化与成功率](../architecture/ECM_PARAMETERIZATIONS.md)：sigma、挠子群、有效除子、Dickman 模型；来自 `ECM_PARAMETERIZATION_ANALYSIS.md`。
- [X-only 标量乘研究](ECM_XONLY_SCALAR.md)：差分信息限制、成本枚举、伪代码与不确定性。
- [Stage2 D参数数学](ECM_STAGE2_D_PARAMETERS.md)：smooth生成、φ/2、D与P非单调、giant/多项式工作量和候选覆盖判断。
- [多项式 Stage2 数学](ECM_STAGE2_MATH.md)：Newton 逆、fold、齐次尺度、scaled 下降及工作量。
- [G 乘积树分块空位布局](ECM_STAGE2_G_TREE_LAYOUT.md)：非满树的高层平衡、常数 1 空位、密集存储与压缩请求形状。

## 第三方实现

- [梅森余因子 PRP-CF](MERSENNE_PRP_CF.md)推导 Type 5 判据，对照 Prime95、PRPLL、PrMers 和 Mlucas，附离线复算与本地接入方案。
- [素性证明工具与 Windows 部署](PRIMALITY_PROVING_WINDOWS.md)比较 Primo、CM fastECPP、PARI/GP 和 FLINT，附 WSL2 构建、续算及证书交叉验证样例。
- [avx-ecm AVX-512](AVX_ECM.md)：Suyama PARAM0、PRAC、52/32 位向量算术和梅森归约分派。
- [mersenne-avx-ecm（Rust SIMD Stage 1 + FLINT EDS-BGS）](MERSENNE_AVX_ECM.md)：跨曲线 `fearless_simd` Edwards `w`-NAF 与 20,000 位内 Zen 5 大核性能矩阵及同风格折线图。
- [BOINC 图形与屏保机制](BOINC_GRAPHICS.html)：独立图形进程、状态通信、按需采样及 SETI/Rosetta/Einstein 的画面语义；固定第三方参考，不表示本项目已实现。
- [ELYTerminal 桌宠行为](ELY_PET_BEHAVIOR.md)：固定版本的情绪、微动作时间表、点击及睡眠条件，区分上游矢量动作与图集适配。
- [GPUOWL NTT](GPUOWL_NTT.md)：保留 `DEV_GPUOWL_NTT_NOTES.md` §§1–10 的域运算、IBDWT、twiddle、CRT、carry 与源码索引。
- [GPUOWL 近期优化](GPUOWL_RECENT_OPTIMIZATIONS.md)：2026-11-02固定快照的scratch消除、地址/根存活期、PFA置换合并、域约减和调优；[HTML阅读版](../web/gpuowl-optimizations-20261102.html)。
- [GPUOWL / PRPLL OpenCL队列](GPUOWL_OPENCL_QUEUE.md)：异步有序提交、两窗口marker背压、查询后休眠、辅助队列、CPU后台任务及驱动边界。
- [GPUOWL CUDA FFT](GPUOWL_FFT.md)：共享内核、浮点/整数/混合路径和权重布局。
- [Prime95 Poly Stage2](PRIME95_STAGE2.md)：D/B2/内存、F/G/倒数、截断 fold、共享变换、scaled 下降与源码行号。
- [Stage 1 中途 GCD](ECM_LOW_COST_CURVES.md#stage-1-中途-gcd-与额外命中)与 [Stage 2 的 Brent–Suyama 扩展](ECM_STAGE2_BRENT_SUYAMA.md)给出前缀命中、点阶碰撞、宽模数同存档计时和开发取舍。
- [GMP-ECM CUDA Stage 1 与 EDS-BGS Stage 2](GMP_ECM_GPU_STAGE1_EDS_STAGE2.md) 记录上游移除 CGBN 的整数算术与内核布局、传统多项式和 EDS-BGS 的区别，以及 ECM-ELF 存档与后端的适配条件。
- [PrMers ECM](PRMERS_ECM.md)：prime plan、所需 baby residue、giant 流、交叉乘积、GCD/恢复及访存。
- [ECM 结果 JSON 与校验](ECM_RESULT_JSON.md)：Prime95 SEC5、PRPLL-NTT 与 PrMers CRC32 的源码事实及离线解析边界。
- [Prime95 Auto B2 / PRPLL tune](PRIME95_AUTO_B2_TUNE.md)：收益公式、成本与内存选择、FFT tune 的实际搜索。
- [gwnum / polymult](GWNUM_POLYMULT.md)：FFT 表示、接口与第三方源码事实。
- [GWNUM 31.6 许可与分发](GWNUM_LICENSE.md)：上游许可、第三方声明及 GPLv3 链接边界。
- [开源 GPU NTT](GPU_NTT_LIBRARIES.md)：GPU-NTT、ICICLE、sppark、TensorFHE 等库的算法与适配条件。

## 整数算术与映射

- [BPW 与浮点 FFT 的精度上限](BPW.md)解释每字位数与变换长度的关系，对照 mersenne-avx-ecm、gwnum 和 PRPLL 的容量与舍入误差检查，附 43 档梅森指数表。
- [Goldilocks 与梅森算术](GOLDILOCKS_ARITHMETIC.md)：任意128-bit归约证明、PTX进位链、逆长度缩放和 Montgomery 旋转。
- [Tensor NTT 数学](TENSOR_NTT_MATH.md)：byte MMA、132-bit重构、算术和容量公式。
- [协作乘法](COOPERATIVE_MULTIPLICATION.md)：Karatsuba 分解、协作布局与算术条数。

来源章节在各页开头列出。第三方代码路径及行号来自原文研究的本地副本；外部库的能力不等于本仓库已有相应实现。引用中的数学模型、样本和推断按各自条件解释，不作为当前默认或通用性能承诺。

原论文与译述保留在 `docs/paper/`，其中 [ECM Stage2 文献综述与关键章节译述](<../paper/Stage2/ECM Stage 2 文献综述与关键章节译述.md>) 提供文献入口。
