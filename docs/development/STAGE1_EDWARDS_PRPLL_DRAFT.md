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
