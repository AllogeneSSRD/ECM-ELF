# P−1 的 Goldilocks 与 M61 双路 NTT 原型

本实验验证 20M 位 P−1 能否用两路整数变换精确恢复加权卷积，并测量完整设备模平方的成本。入口是独立 CUDA 探针，输入及输出都是完整梅森模数的规范余数。探针支持模平方和模平方后乘 3。[探针源码](../../tools/test/pm1_crt_square_probe.cu) · [生产参考基线](../performance/STAGE1_MERSENNE_NTT.md#rtx-4060-laptop-的-520m-位单路对照)

## 算术

两路使用相同的加权 digit 边界。Goldilocks 调用现有变换和权表，M61 使用 (i^2=-1) 的二次扩域，打包一对相邻 digit。扩域的 2 次幂根取自范数为 1 的子群，可由正负频率配对分离偶、奇变换。393,216 点时，两路都将 digit 排成三平面。Goldilocks 使用现有三次扭转，M61 在基域执行三点 DFT 和其逆变换。去权后两路恢复同一整数系数的同余值。

设 (G=2^{64}-2^{32}+1)，(M=2^{61}-1)。给定去权后的 (c_G,c_M)，先算 (t=(c_M-c_G)G^{-1}mod M)，再以 128 位整数重构 (c=c_G+Gt)。探针在运行前检查保守上界 (2L(2^{lceil p/Lceil}-1)^2<GM)，所以每个无符号系数可唯一恢复。CRT 及 limb 分片汇集共用线程块的短共享窗口。窗口边缘和模数回卷按各自的字偏移取片段，跨段进位沿用 Stage1 的传递摘要。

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
