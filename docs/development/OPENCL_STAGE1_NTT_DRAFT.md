# OpenCL Stage1 NTT 开发草稿

生产边界沿用曲线模型、Montgomery 参数化、sigma、B1 和实际任务模数。OpenCL NTT 以完整梅森数执行设备算术。共用调度负责分批、断点、保存和 Stage2 交接。设备端工作区和调优测量按 OpenCL 的内存上限、命令队列和实际编译形状管理。

迁移覆盖 Goldilocks 0／1、ECM CRT 13／20／21、P−1 CRT 12 及 PRPLL 71／74。CUDA 的 PRPLL 计划包含 CUDA 专用的编译产物。OpenCL 从 FFT 配方和指数编译对应的原生内核，并对类型 74 做数值检查。

实现对照见 [OpenCL 架构](../architecture/OPENCL.md#stage1-ntt) 和 [命令与调优](../usage/TUNE.md#opencl-stage1)。本轮验证证据写入 `data/experiments/opencl-stage1-ntt/`。整数卷积及余数对照使用 `opencl_mersenne_probe`，PRPLL 宽位使用 `opencl_prpll_probe`。生产端检查曲线端点、批次保存、停止恢复、调优复用和 P−1 的 B1 扩展。

Windows MSVC 的本机构建生成了独立 Stage1 和 Stage2 OpenCL worker。NVIDIA RTX 4070 Ti 与 AMD Radeon 890M 均通过精确余数对拍和 CLI 调优复用。两种 curve 在 M65 的固定 sigma 用例找到因子 31。生产端还验证了正游标恢复、2+1 批次拆分、已知因子余因子和 Stage2 交接。证据在 `data/experiments/opencl-ntt-host/`。

1,310,723 位的生产 Edwards 用例取 B1=2 和 sigma=26，Goldilocks、PRPLL 71 和 PRPLL 74 生成字节相同的 save。19,561,309 位的 PRPLL 71 和 74 通过 GMP 模乘对拍，另在 74 上强制触发数值保护并核对目标缓冲。6,000,001 位的三平面算术通过加权 Goldilocks 的 393,216 点和类型 12 的 196,608 点对拍。M4423 的 2,560 点 PFA 从单独保存的实测行选型，生产端点与独立参考一致。

后续同工优化的验证条件是对相同设备、模数、曲线数、标量和预算测量整段 Stage1，再核对规范余数。CUDA 的 Edwards 四路频域组合、type20 奇偶双共享逆变换、radix-5 的合并访存和 outer 融合变体以及命令录制仍需逐项设计及验证 OpenCL 版本。

## RTX 4060 Laptop 优化轮次

配对基准从相同 sigma 按原顺序生成曲线，使用独立工作目录交替运行两个后端。统计生产标量循环 wall time，排除准备和末端回读，同时核对除 `TIME` 之外的所有 save 字段。基线与每轮原始日志、显卡遥测和二进制身份保存在 `data/experiments/opencl-stage1-perf-4060/`。 [复跑工具](../../tools/bench/compare_stage1_opencl_cuda.py)

首轮将调度、频谱和进位开销放到同一规模下对照。短位宽改成完整的工作组点核，再加入 NVIDIA 32 lane 路径后，M521 Edwards 的 OpenCL 标量循环由约 671 ms 降至 187 ms，CUDA 同轮约 80 ms。CRT13 在带正偏置的四路逆变换中可能产生超过 `2p` 位的中间值，新增第二次回卷，并在真实 Edwards 2XY 的生产入口用独立端点复算覆盖该情况。

PRPLL 继续使用已有 OpenCL FFT，去掉逐模乘的同步回读，将校验留在设备端。打包可直接写入 PRPLL 的原生转置布局，合并两输入的提交。RTX 4070 Ti 和 Radeon 890M 用 GMP 覆盖了短 FFT、宽 mixed PFA 和类型 74 的保护；生产吞吐以 4060 的配对测量为准。

最终 4060 主矩阵使用 CUDA 0.85.20 和 OpenCL 0.86.1，每档各三批。M65537 的工作组内 PFA 取得 414.976 ms，M524287 的宽卷积分组取得 789.698 ms。所有配对的 save 端点一致，九档的 10% 性能门槛全部失败。CRT20／192 点的 warp64 实验在 RTX 4070 Ti 输出相同坐标，但慢于便携工作组版本，实验保存在 `data/experiments/opencl-stage1-perf-4060/warp-ptx/`。 [生产矩阵及计时边界](../performance/STAGE1.md#rtx-4060-laptop-的-cudaopencl-stage1-ntt-对照)

M5003／CRT20 的 4060 显式调优记录在生产中命中。两批复跑的 OpenCL 中位数为 266.786 ms，CUDA 为 63.680 ms。32 点路径的另一版 NVIDIA PTX 乘法和 butterfly 指令在相同端点下没有稳定收益，保留当前实现和原始实验数据。 [调优后的配对结果](../../data/experiments/opencl-stage1-perf-4060/crt20-tuned-pair/summary.json)

## PRPLL 布局与队列开销复测

PRPLL 原生的 PRP／P−1 连续平方在中间轮次用 `LEAD_WIDTH` 保留变换状态。旧的 ECM 通用模乘适配在每次运算前打包普通 limb，运算后做进位、逆转置和规范化。CUDA Edwards 生产路径使用 PRPLL 原生字存坐标，并为类型 71 复用中间频谱、融合四路变换尾和录制标量提交。两端执行的 FFT 配方相同，坐标循环的工作量不同。 [原生平方循环](../../third_party/prpll/src/Gpu.cpp) · [旧适配与设备入口](../../src/opencl/ntt/prpll.cpp) · [CUDA 坐标循环](../../src/cuda/stage1/ntt/edwards_prpll.cu)

在 RTX 4060 Laptop 对 M1310723 做 367 列命令跟踪。类型 71 的 2,969 次模乘和平方发出 20,975 次布局转换、31,917 次变换及频域乘积、5,938 次进位内核。转换约占采集到的 GPU 活跃区间的四成。类型 74 另有 2,969 次阻塞式误差标志回读和 48 次坐标回读。事件采集改变了提交开销，记录的墙钟时间只用于这一轮诊断。 [类型 71 命令统计](../../data/experiments/opencl-prpll-iteration/trace/baseline-4060/type71-summary.json) · [类型 74 命令统计](../../data/experiments/opencl-prpll-iteration/trace/baseline-4060/type74-summary.json)

先复用固定乘数频谱，在类型 74 把误差标志积累到切片末尾检查，切片备份驻留设备。相同用例的无跟踪复跑每端两批，类型 71 的 OpenCL 中位数为 1757.711 ms，类型 74 为 2012.726 ms，保存端点一致。 [生产配对样本](../../data/experiments/opencl-prpll-iteration/prepared-deferred-4060/summary.json)

常驻字布局的 71 已在 4060 上用二次幂 131072 点和混合 393216 点跑完生产用例。M4194301、B1=64、NAF w6 的单批 OpenCL 同后端对照中，规范 limb 适配为 1464.906 ms，常驻字为 1223.610 ms。NVIDIA 和 AMD 的 M1310723 常驻版从正游标恢复后，与 CUDA 的仿射端点一致。 [混合长度 4060 对照](../../data/experiments/opencl-prpll-iteration/pfa-native-vs-canonical-4060/summary.json) · [NVIDIA 断点](../../data/experiments/opencl-ntt-host/prpll-host/resident-gpu0/ecm_resume_named/resumed.log) · [AMD 断点](../../data/experiments/opencl-ntt-host/prpll-host/resident-gpu4/ecm_resume_named/resumed.log)

跟踪四路倍点原型时，M1310723／B1=256 的 71 在标量循环发出 24,985 个内核，旧实现为 59,764 个。经过切片保护优化的 74 在同一任务读了 23 次标志，循环内的整组坐标回读降至零次。四路倍点在短任务有额外编译开销，生产普通常驻路径作为默认，四路候选由实测调优选择。 [新命令统计](../../data/experiments/opencl-prpll-iteration/trace/quad-counts-4060/)

最终 0.86.2 在 4060 使用同一 OpenCL 二进制分别验证普通常驻字和含零列分组的调优路径。M1310723／B1=1024 的两批中位数由 3300.505 ms 降至 2459.203 ms，端点与 CUDA 一致，同组 CUDA 为 923.658 ms。P−1 类型 71 和 74 也在 4060 生成相同 Prime95 归档余数，并通过 Gerbicz 检查。短 P−1 用例的日志计时含首轮延迟编译。 [4060 最终配对](../../data/experiments/opencl-prpll-iteration/zero-runs-4060/summary.json) · [P−1 对照](../../data/experiments/opencl-prpll-iteration/pm1-4060/summary.json)

## PRPLL 71 连续倍点计时拆分

在 RTX 4060 Laptop GPU、PCI `64:00.0`、驱动 610.88 上使用诊断构建，固定 M1310723、131072 点、B1=1024、NAF w6、sigma=20260922、单曲线和四路连续倍点调优记录。每次运行均与既有 CUDA 仿射端点比较。全量 OpenCL 事件跟踪的两次标量循环耗时 5.40–6.15 秒，无跟踪对照为 2.25–3.21 秒。全量跟踪改变了提交时序，设备空档只描述该次跟踪。 [全量跟踪及对照](../../data/experiments/opencl-prpll-profile/quad71-4060/runs.json)

抽样间隔为约 31 条命令。两次采集的标量循环 2.37–2.47 秒。按内核名分层外推，FFT middle in/out 约 0.92–0.95 秒，tail 与频域乘积约 0.66–0.70 秒，进位约 0.50–0.56 秒，宽度方向 FFT 约 0.25 秒。仅计主机 API 的一轮耗时 2.264 秒，其中 28.3 万次 `clSetKernelArg` 共 18 ms，28 次 `clFinish` 共 110 ms，约 8.88 万次入队调用共 1395 ms。入队调用可包含驱动等待，主机调用和 GPU 执行不能相加。 [抽样一](../../data/experiments/opencl-prpll-profile/sampled71-4060/sample1-breakdown.json) · [抽样二](../../data/experiments/opencl-prpll-profile/sampled71-4060/sample2-breakdown.json) · [入队计时](../../data/experiments/opencl-prpll-profile/sampled71-4060/counts-breakdown.json)

GF31 的 `TILE32=8` 实验在同一诊断构建上按 ABBA 顺序运行，端点一致。默认 16×16 的两次标量循环为 2.154 秒、2.212 秒，8×8 为 6.697 秒、8.290 秒。当前保留默认值。冷启动分段跟踪同时记录了编译和链接 API 的时间区间并去重。字典阶段 10.827 秒内占 7.125 秒，随后的点准备阶段 5.742 秒内占 5.664 秒。 [tile 配对](../../data/experiments/opencl-prpll-profile/middle-tile32-abba/runs.json) · [冷启动原始跟踪](../../data/experiments/opencl-prpll-profile/jit-baseline-4060/jit-a1.csv)

同一诊断二进制再次按 ABBA 比较字典设备对象复用。两档相同输入的端点均与 CUDA 存档一致。两批标量循环的中位数由 2196.138 ms 降至 1785.101 ms，进程总耗时中位数由 20.250 s 降至 19.644 s。标量循环内的编译和链接 API 区间从 379–402 ms 降至零。点准备阶段仍有三个链接调用。150 ms 遥测中 GPU 利用率至少 20% 的样本板功耗中位数为 15.31 W，SM 时钟为 1500 MHz。 [复用配对](../../data/experiments/opencl-prpll-profile/dictionary-reuse-abba/runs.json) · [JIT 分段](../../data/experiments/opencl-prpll-profile/dictionary-reuse-abba/jit-summary.json) · [遥测](../../data/experiments/opencl-prpll-profile/dictionary-reuse-abba/device.csv)
