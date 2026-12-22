# Edwards ECM Stage1 PRPLL 开发草稿

首版使用 type 71 FFT3161 精确整数算术。现有 Edwards 任务保留曲线构造、`48 × lcm(1,…,B1)`、NAF 游标、规范整数坐标检查点、因子核验及存档流程。每批一条曲线，主机字典复用现有仿射预计算。设备端使用 FFT3161 计划中的平方和通用模乘，独立的混合基数加减内核传递相邻 word 的进位并处理梅森回卷。

PRPLL 字顺序以导出计划的转置结果为准，兼容二次幂和 PFA 形状。平方和乘法使用计划的首个前向节点读取源坐标，进位直接写目标坐标。倍点、正数字和负数字分别建图，字典位于设备上。当前字典使用 word 表示，后续可测量固定操作数的频谱复用和同层乘积共享变换的收益。

## 验证

- M1310723 的 Graph、直接提交和加权 Goldilocks 存档一致。B1=8192 的 NAF 检查点双向恢复后，曲线、游标、存档和因子 2621447 一致。剥除 2621447 的两曲线任务也与 Goldilocks 对拍，type 71 按两次一曲线批次完成。
- M19561309 的 B1=7 任务与 GMP Edwards 存档逐字节一致。M5000011、M10000019、M19561309 的生产计时和字典成本见 [性能记录](../performance/STAGE1_MERSENNE_NTT.md#edwards-prpll-fft3161)。

## 设备建表与调优配方

type 71 的设备端建表复用已加载的 FFT3161 模乘、Edwards 倍点和加点，以及加权 Goldilocks 的根求逆和因子判断。种子点上传后，GPU 生成奇数倍点和分母乘积树。常规路径回读一个分母根，上传其逆元后在设备上生成全部仿射表项。乘积树的内部节点缓冲在主循环前释放。

调优表按设备、指数、NAF 窗口存放 FFT、PRPLL 编译参数、计划缓存键、Graph 和 L2 设置。worker 由配方定位或生成 native replay 计划。新生成的计划放入通用编译缓存。编码、建表、计划生成和结果回读分别在采样区间外完成。

M1310723 通过 Graph、直接提交、双向恢复、因子和余因子对拍，并从空缓存独立生成、复测、加载和重建同一配方。M19561309、B1=4096、w6、sigma26 使用自动调优的 768K 配方完成生产曲线，存档与旧主机建表逐字节一致。[调优流程回归](../../tools/test/test_stage1_edwards_prpll_tune.py) · [宽位测量](../performance/STAGE1_MERSENNE_NTT.md#edwards-prpll-fft3161)

## 进程内规划与生产自动选型

CUDA Stage1 链接固定版本的 PRPLL 规划源。缓存缺失时在当前进程编译内核并准备常量表，组装 `load`、`single1`、`decode` 和 `multiply` 四个 Edwards 阶段。Windows 包随 worker 提供 NVRTC。生产按任务选择可用的卷积后端，FFT3161 形状的短进位和中心化 CRT 容量决定 tune 配方可复用的指数范围。测量指数只用于对合格配方排序。

M1310723 在 4060 上通过空缓存调优，M1310731 复用该 FFT 配方并与 Goldilocks 存档一致。`M19100069` 队列任务在 4070 Ti 上使用 `p=19150000` 的 768K 配方生成当前指数的计划。B1=7 的单曲线存档与标量 GMP 逐字节一致。[GPU 队列日志](../../data/experiments/edwards_prpll_device_tune/native-production-fm1dcwa9/gpu/run.log) · [GMP 日志](../../data/experiments/edwards_prpll_device_tune/native-production-fm1dcwa9/cpu/run.log)

## 同列中间频谱和字典复用

以 Goldilocks 的 2XY 数据流为对照，FFT3161 在 M31／M61 中间变换后复用倍点输入及输出乘积的频谱。尾部在左操作数用完时原地执行，输出乘积以三份缓冲轮换保存四个中间量。混合基数的倍点和加点组合各用一个内核。NAF 字典缓存四路频谱，主机按带符号数字提交已绑定表项的节点，连续零列按 2、4、8 列分组。投影分母仍保留整数表示，用于根 GCD 和因子分类。

Graph、直接提交、字典显存回退、双向恢复及余因子用例与 Goldilocks 一致。宽位 w2 与独立 GMP 存档逐字节一致，w8 与 Goldilocks 一致。完整尾部频谱和逆变换归约仍按乘积计算。若后续在两域尾部直接构造 E、F、G、H，需要验证中心化 CRT 在有符号组合下的系数界及导出计划的调度开销。[正确性日志](../../data/experiments/edwards_prpll_spectra_0798/final-gold.log) · [宽位与 w8 对照](../../data/experiments/edwards_prpll_spectra_0798/final-wide.log) · [性能记录](../performance/STAGE1_MERSENNE_NTT.md#4070-ti-同列频谱复用)

## 内建编译参数搜索

Edwards 和 P−1 使用同一个内建规划器。FFT 形状筛选完成后，调优逐项改变编译参数，并核对候选的结果余数。获选配方由 FFT 字符串与规范化的 `-use` 参数组成，可在空缓存目录重建。调用序列、内核和常量缓存按当前设备与指数生成。计划从 V4 开始由内建路径写入，P−1 type 74 的 FP32 保护包含在内建进位内核中。 [调优使用](../usage/TUNE.md)

## PRPLL 形状与大指数验证

Edwards、P−1 和 PRP 复用 71/74 的形状枚举和容量判断，测量按工作负载隔离。见[调优边界](../architecture/NTT.md#prpll-的选型与调优边界)。指数上限 260,046,848 属于任务准入条件，具体计划仍要满足变体上限与显存预算。

对照 [PRPLL 源码](https://github.com/gwoltman/gpuowl/compare/6dd3d86112bc40f74fb4d280b830eae5c847b07d...b621749defea43d3c0c1279bd7d5639f1d75994f)，同步权重表和尾部乘数读取。上游 6adfc24 在两域、三域之间复用部分队列和 L2 参数。此处保留本地各计算链的候选评分。第三队列和并行编译会影响捕获期间的流依赖与编译状态，尚未引入。上游的 P−1 调优入口删减不适用于本地 PRP 复用模式。

CUDA Edwards 原有 20 位前驱索引在长度超过 1024K 时截断。M57000011 首轮自动选型与 GMP 的存档 X 字段不同，M150000083 首轮 71 和 74 的 X 字段也不同。现用 24 位存前驱下标、6 位存本字位宽、2 位存相邻位宽差加一。修正适用于三处混合基数进位操作。

本地证据位于 `data/experiments/prpll-edwards-wide/`，使用 `build_local/test/prpll-wide/ecm.exe` 及同目录模块，设备 1 为 RTX 4060 Laptop。以下只验证正确性，不作为性能样本。

- `edwards-prpll-8c3dhsyg` 保留 GMP 参照和首次失败样本，`wave-vwccolji` 保留第二组失败样本。通过 `tools/test/test_stage1_edwards_prpll.py --wide-all` 的用例复测，沿用同一 GMP 存档。M57000011，sigma 26，B1 = B2 = 7，CUDA 与 OpenCL 的 auto、71、74 共六份存档逐字节一致。见 `check-cuda-57000011-ylv7tn1i` 和 `check-opencl-57000011-v1b6kym9`。
- `weights-4fc6ehxk` 在 M1310723、B1 = 64 用合成 P−1 调优行验证 CUDA 71/74 的权重表模式 0、1、2 和兼容值 3，八份端点一致。`isolation-wm9my0k4` 在相同指数上放入带权重表标记的 P−1 行，并设置相反的 P−1 类型。两种 Edwards 类型都按自己的配置运行，未载入该标记。
- `check-cuda-150000083-8w5lfrco` 在 M150000083、sigma 26、B1 = B2 = 7 上比较 CUDA 自动 71（5632K）和显式 74（3072K），两份存档逐字节一致。此处没有 GMP 参照。`direct-5167vvxf` 在 M1310723、B1 = B2 = 256 的 CUDA Graph 和直接执行均与 Goldilocks 端点一致。
- `limit-0.101.0-6ocgv9cx` 使用 0.101.0 在 M260046847（距上限 1）上交叉验证。每组一条 Edwards 曲线，sigma 26，B1 = B2 = 7，NAF 窗口 2，15 列，batch 1，GMP 初始化。关闭调优文件，独立调优表保持不变。CUDA 和 OpenCL 自动选型均为 71（8192K），显式 74 均为 5632K。四份存档逐字节一致，状态为 `POINT`，重算校验和为 `583326848660172978`。目录内 `artifacts.json` 记录二进制指纹，`summary.json` 记录结果，各测试子目录保留日志和存档。
- 复测入口为 `python -B tools/test/test_stage1_edwards_prpll.py --exe build_local/test/prpll-wide/ecm.exe --output data/experiments/prpll-edwards-wide --device 1 --near-limit`。本轮分进程错开运行四组用例，完成后使用同一检查函数核对存档。该入口默认串行执行。
- TODO：用独立 CPU GMP 计算核对 M260046847 端点，并验证更长标量。上述短曲线不代表完整生产任务的用时和稳定性。
