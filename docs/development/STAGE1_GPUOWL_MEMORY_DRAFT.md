# GPUOwl 的内存优化在 Edwards Stage1 中的应用

源代码对照固定在 GPUOwl `6dd6dd5a657d2c5d676dec85c5d1a79e4a93f36f` 与 ECM-ELF `bacc45cf`。实验原始数据位于 `data/experiments/stage1_gpuowl_reuse/`。

## INPLACE

GPUOwl 在 `replay_one` 中让中间变换、频域平方和逆向中间变换使用同一块谱缓冲。块内读写顺序、布局和填充一并调整。Edwards 的前向 outer 与逆向 outer 已各自在自己的缓冲内执行，字典乘法也已有一次合并正逆 tile 的路径。生产 Edwards 的主要工作区还包含五个前向和四个逆向谱平面。乘法的一张输入谱可供多个输出使用，GPU 字典谱也跨 NAF 列存活。直接让逆变换覆盖输入，会与仍在读该谱的输出 CTA 竞争。可独立验证的下一步是为确实没有后续消费者的谱平面做生命周期分析，再测量复用的显存收益和合并 CTA 带来的寄存器开销。 [GPUOwl 原地调度](https://github.com/gwoltman/gpuowl/blob/6dd6dd5a657d2c5d676dec85c5d1a79e4a93f36f/src/Gpu.cpp#L2039-L2155) · [Edwards 频谱分区和乘积调度](../../src/ecm/stage1/cuda/ntt/ladder.cu)

## L2_STRIPING

GPUOwl 将 16 列宽的条带成组，连同尾端需要的配对条带依次执行 middle-in、tail 和 middle-out，希望同组工作集留在 L2。上游对 in-place、tile 形状和 PFA 有限制。Edwards 的 outer pass 横跨多个 tile，PFA 还会按 radix-5 列读取相应的平面。可选的独立划分单位是曲线，但缩小同一组活跃曲线数也会降低占用率。若要继续，先在 32768 点以上测量生产 Graph 的 L2 命中、DRAM 吞吐和每个 pass 的时间，再用现有并行数量做对照，判断分组的访存收益能否覆盖额外提交。 [GPUOwl 条带限制](https://github.com/gwoltman/gpuowl/blob/6dd6dd5a657d2c5d676dec85c5d1a79e4a93f36f/src/Gpu.cpp#L680-L725) · [Edwards radix-5 PFA](../architecture/NTT.md#stage1-radix-5-pfa)

## 权重表压缩

GPUOwl 的 `NTT_WEIGHT_TABLE` 把 GF31／GF61 的位移与标志按位装入整数。Edwards 使用 Goldilocks 加权，正权和逆权仍保留完整 64 位。首个实验选择加权归约的 limb 索引。长度不超过 524288 点，20 位足以保存普通区间起点和末端哨兵。因每个 digit 至少一位，最多 64 位的系数与一个至多 32 位的 limb 相交时，区间至多覆盖 95 个 digit 起点。两个回卷区间都以变换长度为终点，可由两个计数还原。表在加权计划中共享，节省 16 字节／limb，与曲线数无关。 [GPUOwl 建表代码](https://github.com/gwoltman/gpuowl/blob/6dd6dd5a657d2c5d676dec85c5d1a79e4a93f36f/src/Gpu.cpp#L97-L158) · [加权表与去权归约](../../src/ecm/stage1/cuda/ntt/weighted.cuh)

先分别编译基线和压缩布局，以固定指数、长度、tile、batch、NAF w 和 B1 交替执行。每次核对输出曲线及显存预算中的表大小。由于 CUDA Stage2 双轴乘积共用加权表，还需通过双轴乘积与 GMP 的对照。

首版将三段范围打包进两个整数。RTX 4060 Laptop 的 5120、32768 点分别回退约 1.8% 和 1.5%–2.0%。改为从每个 limb 的索引表移出回卷区间，普通区间直接保留两个 32 位索引。回卷的四个起始索引随内核参数传入，共享去权缓存仅在首块读取回卷区间，且只读取一次两个回卷区间共用的后缀。

二维参数数组在 Stage1 融合归约中按 lane 索引时，`ptxas` 报告 72 字节局部栈帧。将四个索引改为标量字段、按 limb 选择固定字段后，512 点块归约和 5120 点融合归约的栈帧均降为零。主机的区间查找也用 digit 位偏移的整数逆式代替二分。744 个几何参数配对共核对 7,185,600 个区间，覆盖 $p<64$、最大生产长度、空回卷，以及 1 至 64 位的若干系数界。

Stage2 在 $p=61$ 的 GPU 双轴乘积逐项对照 GMP。独立的 staged API 还覆盖 $p=127,521,2203$ 的三个切片，批量树乘积覆盖二次幂和 radix-3 多项式轴。完整命令和日志与对照数据一并保存在实验目录。

生产版本在内核中分开读取普通区间与稀疏回卷。将两条路径合成同一循环的试验中，2560 点 1c 和 32768 点 4c 仍低于基线，5120 点 64c 的收益也略低。 [生产计时和显存数据](../performance/STAGE1_MERSENNE_NTT.md#加权归约索引表压缩)
