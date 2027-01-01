# OpenCL Stage1 与 Stage2

OpenCL 实现 Stage1 曲线批处理，以及独立 `ecm_opencl_stage2.exe` 的精确多项式 Stage2。Stage2 共用现有生产 save/队列/进度/结果流程，在编译和链接时选择原生 OpenCL 引擎；默认 CUDA 程序与算术路径保持独立。两者的设备编号、内存口径、支持范围与基准分别核对。

## Stage1 NTT

Stage1 NTT 以完整梅森数为设备算术模数。存在已知因子时，构造曲线、求逆、GCD 和保存使用实际余因子。Edwards NAF 和 Montgomery PARAM0 共用设备端模乘、平方、加减及规范余数。坐标按槽和曲线排列，在已提交的标量块中保持驻留。共享批调度记录已完成的曲线与当前标量游标，检查点保存 32 位小端规范余数，可重新生成当前设备的频谱。 [生产入口](../../src/opencl/stage1/ntt/workflow.cpp) · [曲线计算](../../src/opencl/stage1/ntt/point.cpp) · [共享批调度](../../src/common/stage1/ntt/batches.cpp)

整数卷积复用 Stage2 的 DIF／DIT 运行时。Stage1 增加不等宽 digit 权重、三平面和五平面布局、双素数 CRT、点乘与逆变换融合，以及短进位和分段进位。P−1 的 12 用 Goldilocks 和 M61，重建宽系数后做梅森回卷。类型 71／74 直接使用 PRPLL 的 OpenCL 内核。74 校验 FP32 近似商和残差，越界时从最近保存的有效状态切换 71。 [精确算术](../../src/opencl/ntt/mersenne.cpp) · [PRPLL 适配](../../src/opencl/ntt/prpll.cpp) · [P−1 校验及恢复](../../src/opencl/stage1/ntt/pm1.cpp)

OpenCL 以变换 tile、工作组和可用本地内存选择内核。全局内存预算默认是设备报告值的一半，还检查单个缓冲的分配上限。设备编译、计划表和工作区都归各自的 OpenCL 上下文所有。 [Stage1 调优](../usage/TUNE.md#opencl-stage1) · [设备预算和命令队列](../../src/opencl/ntt/runtime.cpp)

短位宽 Edwards 2XY 和 Montgomery PARAM0 由单个工作组执行一段标量，保持各坐标常驻。符合条件的 32 点 Goldilocks 形状可以在 NVIDIA 上用 warp shuffle 和 ballot 完成变换及回卷。其余长度使用精确卷积和设备坐标池。可在本地内存完成的 Edwards 倍点共享 E/G/H/F 的频谱，类型 20 在系数范围允许时使用奇偶提升。宽卷积合并相邻坐标槽的打包、变换和进位提交。 [坐标调度](../../src/opencl/stage1/ntt/point.cpp) · [短位宽点核](../../src/opencl/stage1/ntt/point_tile.cpp) · [卷积布局](../../src/opencl/ntt/mersenne.cpp)

支持的短 radix-5 形状可在一次工作组提交内完成卷积，调优比较旋转因子和 Good–Thomas PFA。固定坐标和 P−1 连续幂可以复用频谱。PRPLL 直接将设备 digit 打包到原生转置布局，保留类型 74 的保护与回退。宽形状的阶段仍由顺序 OpenCL 队列提交。RTX 4060 Laptop 的驱动未公布 `cl_khr_command_buffer`，这些形状的实测包含主机提交和全局暂存开销。 [调优](../../src/opencl/stage1/ntt/tune.cpp) · [P−1](../../src/opencl/stage1/ntt/pm1.cpp) · [PRPLL](../../src/opencl/ntt/prpll.cpp) · [4060 实测](../performance/STAGE1.md#rtx-4060-laptop-的-cudaopencl-stage1-ntt-对照)

PRPLL 71 的单曲线 Edwards 2XY 路径让坐标和字典保留在转置后的有符号 digit 缓冲区，字典乘数可复用中间谱。进入标量循环、恢复检查点和保存端点时在两种坐标表示之间转换。类型 74 在每个切片前保留一份设备坐标，切片末读取一次设备误差标志。遇到拒绝时用已验证坐标切换类型 71 并重算该切片。P−1 对连续平方沿用 PRPLL 的变换状态，并在 Gerbicz 验证边界检查 74 的误差标志。 [原生坐标与字典](../../src/opencl/stage1/ntt/point_prpll.cpp) · [ECM 切片保护与恢复](../../src/opencl/stage1/ntt/workflow.cpp) · [P−1 分组](../../src/opencl/stage1/ntt/pm1.cpp)

PRPLL 71 在 GPU 生成字典后，若归一化保留了原批次的全部有效曲线，标量循环复用已经加载内核的点运算对象。归一化缩减批次时，按新批量建立设备对象。`ntt_dictionary_reuse` 记录实际分派。 [字典与标量入口](../../src/opencl/stage1/ntt/workflow.cpp)

对于满足短进位条件的原位 71 配方，调优还会实测 PRPLL 的四路频域倍点内核。该路径复用 E/F/G/H 的中间谱，并可在一个切片内按至多四次倍点成组提交，让中间无加点的 XYZ 留在变换布局中。切片边界仍能导出规范坐标。生产可从有效的调优记录选用这一布局。 [原生倍点](../../src/opencl/ntt/prpll_vendor.inc) · [标量分组](../../src/opencl/stage1/ntt/point_prpll.cpp) · [调优候选](../../src/opencl/stage1/ntt/tune.cpp)

P−1 的队列领取、进度与存档由 [应用层工作流](../../src/application/stage1/pm1_workflow.cpp) 协调。[OpenCL 执行](../../src/opencl/stage1/ntt/pm1.cpp) 与 CUDA 共用 [批量计划](../../src/common/stage1/ntt/pm1.h) 和 [重放规则](../../src/common/stage1/ntt/pm1_replay.h)，单独构建设备程序。

## Stage1 曲线执行

### Montgomery PARAM3

低位宽 Montgomery PARAM3 通过 OpenCL 的 `param3` 或兼容 `cgbn` 入口运行私有 32 位 limb 阶梯。每个工作项维护一条曲线的两组坐标。每位调用 `double_add_v2`，执行四次平方、四次完整模乘和一次 32 位短乘。基点为 (2:1)，A24 为 sigma 除以 2³² 的模值。标量沿用任务指定的 LCM 或 12 倍 LCM。[私有阶梯](../../src/opencl/resources/ecm_stage1.cl) · [工作流](../../src/opencl/stage1/montgomery/workflow.cpp)

[计划解析](../../src/opencl/stage1/montgomery/plan.cpp)不需要 OpenCL 上下文。请求包括模数位数、系统、厂商、五个算子及执行参数。预编译和运行均按同一规则取得最终容器、算子描述符、入口及工作组。

| 条件 | 行为 |
|---|---|
| 模数和曲线身份 | 奇模数大于 1，容器预留 6 位。最小容器 128 位，最大容器 9216 位。连续 sigma 必须全部落在 1 到 2³²−1 |
| 算子 | 注册表按适用范围和优先级选择。已知但不适配的别名按同族自动规则回退，未知名称报错。加减算子扩大容器后重新解析所有算子 |
| 固定展开 | [位宽表](../../src/opencl/arithmetic/widths.def)覆盖 128 至 8192 位的 21 档。2～122 位模数可用四个 32 位字，乘法、平方、加减和短乘共用同一档。自动加减可将 1280 和 1792 位容器分别提升到 1536 和 2048 位。超出固定档的 8704 和 9216 位使用通用路径 |
| CIOS 展开 | Windows NVIDIA 的非 LDS 固定 384、512 位 `unroll` 乘法或平方保留内层展开，外层限制为 1。192、256 位、其他宽度、手动全展开及其他厂商维持各自策略。[4060 Laptop 对照](../performance/STAGE1.md#opencl-param3-低位宽性能) |
| PARAM3 FIOS | 私有阶梯 `fios` 覆盖 128 至 1024 位七档容器，平方复用模乘。仅平方可选 `fios_sym`，覆盖 128 至 768 位六档容器 |
| PARAM3 FIPS | 手动指定 `fips` 或桌面 NVIDIA 的 `fips_ptx`，限定 128、192、256、384、512 位容器，模数不超过 506 位。乘法和平方可独立选择，包括与默认 CIOS 混用。无 LDS 入口，已知但不适配的 ID 仍按注册表回退。[使用方法](../usage/STAGE1.md#opencl-param3-低位宽乘法) |
| 工作组 | 指定工作组时补齐尾部并由入口检查曲线下标。`--local` 要求乘法和平方都有 LDS 版本。校验设备及编译后内核上限。实验选项 `--sliced` 和 `--sliced-t16` 在解析阶段拒绝 |

[低位宽 FIPS](../../src/opencl/resources/mont_mul/mont_mul_fips.cl) 用同一份源码逐列求 $ab+qN$。低半部分逐列选取消去当前低字的 $q_i$，高半部分把已经用完的 $q_i$ 存储改作结果字。平方先累加每对非对角项的一份乘积，每列只对这部分和做一次翻倍，然后加入对角项、进位及约减积。输入均小于 $2N$，保留 6 位余量后结果小于 $2N<R$，至多一次条件减法即可得到规范残基。写回延至所有输入读完，允许阶梯原地更新。

便携版分别累加 32 位乘积的两个半字，最多 32 个等效乘积，64 位和足够。PTX 版用三个 32 位字传递进位。两种实现按算子分别设置编译宏，计划和二进制缓存均区分具体组合。与现有 4096 位专用入口分开选型。[4060 Laptop 实测](../performance/STAGE1.md#opencl-param3-fips)

[FIOS](../../src/opencl/resources/mont_mul/mont_mul_fios.cl) 对每个乘数字 $a_i$ 选出消去最低字的 $m$，用一次内循环同时完成乘加和约减。两条进位链各自最多累加一个 32 位乘积和两个字，恰好落在 64 位内。设 $W=2^{32}$，若 $T<3N$ 且 $b<2N$，则 $(T+a_i b+mN)/W<3N$，每轮结果都能放入容器。外层保留循环，内层展开。

[FIOS 对称平方](../../src/opencl/resources/mont_mul/mont_mul_fios_sym.cl)按行只算上三角。第 $i$ 行保留对角项 $a_i^2$，更高的字使用二倍后缀，低位不再加入乘积，仍要完成整行约减。后缀最低字的移入位为零，避免把对角字的高位重复算入。这样把平方的输入乘积数从 $L^2$ 降至 $L(L+1)/2$，约减乘积数不变。输入小于 $2N$，每行乘数小于 $4N$，所以迭代中 $T<5N<R$。写回在最后一次输入读取之后，允许原地平方。

**阶梯内部的取值范围**　令 $R$ 为容器基数，$N<R/64$。当两个输入都小于 $2N$ 时，Montgomery 约减的结果小于 $N+4N^2/R<2N$，一次条件减法就能得到规范结果。注册表的 `canonical_from_2n` 标记仅授予 128 至 1024 位的固定 CIOS、FIOS 和适用范围内的两种低位宽 FIPS。私有阶梯的模乘和平方都满足此条件时，自动跳过每位八次重复检查。其他实现和 LDS 默认保留检查。

加、减、短乘也都自动选择时，三对 $x+y$ 和 $x+N-y$ 以及 $BB+dK$ 可直接送入下一次乘法或平方。$K=AA-BB$ 在短乘之前仍按模约减。每一位结束时坐标均已规范化，断点与末点格式不变。显式 `--force-normalize 0|1` 使用逐次模加减。计划等价性与编译选项记录有效范围策略，日志给出 `extra_normalize` 和 `wide_inputs`。`mp_add_mod` 与 `mp_sub_mod` 统计逻辑运算数。[长标量实测](../performance/STAGE1.md#opencl-param3-长标量主循环)

[算子注册表](../../src/opencl/arithmetic/path_registry.cpp)按计划去重拼接源码。[程序管理](../../src/opencl/stage1/montgomery/program.cpp)在当前线程按设备、资源根和有效计划复用已编译内核。同一设备上下文、资源根和容器可以复用乘法自检内核，仍用每个新批次自己的 N 做自检。进程内替换同一路径的源码后应重启进程。

[磁盘缓存](../../src/opencl/runtime/cache_path.h)采用 `入口或程序用途-位宽-16位十六进制编码.bin`。无固定位宽的程序可以省略位宽。例如 `kernel_double_add-192b-8d2a01accd345995.bin` 是 192 位全局阶梯，`cgbn_mont_mul-192b-844f120c0a9f82d7.bin` 是对应的乘法自检。编码继续覆盖设备、厂商、OpenCL 版本、驱动、编译选项和源码。新文件不存在时尝试同编码的 `opencl_<编码>.bin`，旧文件原样保留。NTT 运行时的进程内缓存独立管理。

[执行器](../../src/opencl/stage1/montgomery/engine.cpp)让坐标驻留设备。每条曲线按 N、X、Z、相邻点 X、相邻点 Z 排列。新批次直接在 Montgomery 域初始化。前三个坐标相同，第四个按连续 sigma 递增加上 R/2²⁶ 模 N。恢复批次上传已验证且与目标容器同域的载荷。奇模数下 R 可逆，终点的 X/Z 和 gcd(Z,N) 都可直接用域内坐标计算。只有坐标转储需要把读回副本转换成规范坐标。共享任务层负责检查点轮换和最终发布。构造退化时跳过该曲线，终点分母与 N 的最大公因数等于 N 时按无端点保存零值，只有真因子进入因子结果。

[生产选批](../../src/opencl/stage1/montgomery/tune.cpp)在任务开始时读取一次矩阵。按算子组合复用源码摘要，调用[共享评分](../../src/common/stage1/ntt/batch_policy.h)选择实际曲线数和对应的计划。桌面工作流向阶梯返回每批曲线数和连续重复次数。恢复时只执行一次原批量，之后重新选择。Android 直接调用阶梯时无需链接桌面调优器。一次任务只上传一次标量。活动曲线驻留设备，主机保存已完成前缀，按原 sigma 顺序统一归一化和发布。

#### 不规则尾批

对剩余 $N=qB+r$ 条曲线，共享策略先选实测批量 $B$。当 $0<r<B$ 且 $B+r$ 没有实测值时，[调度器](../../src/opencl/stage1/montgomery/tune.cpp)只比较最后 $B+r$ 条。前 $q-1$ 批相同，成本相消。若合并有利，执行器会在最后一整批前再次选型。没有按任务总曲线数展开计划。

令 $t(b)=b/IPS(b)$ 表示批量 $b$ 的每步时间。取不小于 $B+r$ 的最近实测档 $U$。两种估计分别为

| 方案 | 每步时间 $T$ | 最大批量 $M$ |
|---|---|---|
| 分开 | $t(B)+t(r)$，缺少余数样本时只计 $t(B)+t(1)$ | $B$ |
| 合并 | $\max(t(B),t(U))$ | $B+r$ |

用 $(B+r)/T$ 估算这部分工作的总吞吐，`balanced` 再除以 $M^β$。只有严格改善才合并。上邻档用于估计跨过 GPU 并行容量后的时间跳变，不能保证耗时上界。模型忽略切换内核、读回和发布开销。[策略和回退条件](../usage/TUNE.md#param3-私有阶梯)

私有阶梯的自动工作组仍由驱动决定。超过一条曲线时，全局工作项数按内核报告的首选工作组倍数向上对齐，减少质数长度导致工作组过小的风险。查询失败或报告值无效时使用真实曲线数。显式工作组和协作算子按原约束对齐。[内核](../../src/opencl/resources/ecm_stage1.cl)在读写前检查范围，额外线程不占曲线槽、不消耗 sigma，也不计入吞吐。

#### 断点与切片

整批仍写 OpenCL v4 检查点。拆批使用 v6，头部的曲线数和 sigma 对应整个任务，`reserved` 表示已完成的曲线数。载荷为已完成前缀及当前批次的五槽坐标。载荷长度除以每条曲线的字节数，再减去前缀长度，即为当前批量。标量游标只属于当前批次。恢复时核对长度、范围、模数与原任务身份，先完成活动批次，再为剩余工作选批。旧程序不能续算拆批载荷。

对于不超过 122 位的模数，若当前计划使用 128 位容器，允许读取 192 位容器的 v4、v6 断点。先按原宽度检查载荷、TPI 和每行的模数，再把已完成前缀和活动批次中的四个坐标分别乘 $2^{-64}\bmod N$，将 Montgomery 基数从 $2^{192}$ 换为 $2^{128}$。奇模数保证逆元存在。曲线顺序、活动批宽和标量游标不变，下一次保存使用新宽度。其他宽度不匹配时仍跳过该候选。

[切片调度](../../src/opencl/stage1/montgomery/batches.h)默认从 10 个标量位起步。生产命中至少 3 次热测且极差不超过中位数 10% 的调优行时，首段按每步耗时估算 5 ms 的步数，限制在 1～1024 位。更短的断点间隔会缩小该时间目标。后续以实测时间估算下一次提交的位数。目标为 50 ms，启用更短的检查点间隔时按该间隔缩短。目标上下 20% 内保持步长，单次增长最多四倍，范围为 1 至 65,536 位，最后一段按剩余位数截断。时间目标不保证实际调用时长。每次完成后处理停止和保存。同步诊断和坐标转储保留原有步长策略。

`--profile-ops` 会开启 OpenCL 队列计时。设备能提供有效事件时间戳时，日志中的 `device_kernel_ms` 累计内核开始至结束的时间。`gputime_ms` 仍是主机观察的执行循环耗时，含提交、等待和最终读回。两者重叠，不可相加。

### PARAM3 调优矩阵

桌面 OpenCL Stage1 的 Montgomery PARAM3 通过 [tune.cpp](../../src/opencl/stage1/montgomery/tune.cpp) 读写共享文件中的 `[param3.opencl]`，写入格式 3。格式 2 可读，格式 1 未重测行的 `active_ns` 为 0，不能用于选型。其他阶段沿用自己的表。[文件读写](../../src/opencl/stage1/montgomery/tune.cpp)使用共享原子发布机制。锁内重读并合并每个已完成工作量，不在测量时持锁。同一设备、驱动、工作量和方案重测时替换旧内核行。默认优先保留同一内核重复次数更多的记录。

| 列 | 作用 |
|---|---|
| `device_key`、`driver_key` | 厂商、型号及计算单元数的摘要，驱动及设备 OpenCL 版本的摘要 |
| `kernel_key` | 程序版本、计划编译选项及实际拼接的内核源码摘要。生产重新解析算子后核对 |
| `length`、`max_exp`、`iter/s`、`batch` | 容器位宽、扣除 6 位余量的模数位宽上限、总吞吐与实际曲线数。读取时复核上限和三位小数的吞吐，评分用原始时间 |
| `reference_bits` | 采样模数位数。生产按实际容器匹配 |
| `b1`、`scalar_bits`、`scalar_multiplier` | 采样 B1、完整标量位数、LCM 倍数。倍数必须一致。先按 B1 比值接近程度排序，再比较 `active_ns / (scalar_bits − 1)` |
| `mul`、`sqr`、`work_group`、`wide_inputs` | 实选注册 ID、工作组和范围策略。0 工作组由驱动决定。全部候选均省略额外规范化检查 |
| `repeats`、`loop_ns` | 不含预热的奇数样本数、获选轮包含读回的墙钟时间，单位 ns |
| `active_ns`、`spread_ns` | 各轮提交至完成的累计时间中位数与极差，单位 ns。与墙钟时间重叠 |

显式调优使用 $N=2^b-159$、固定起始 sigma 20261203 和任务指定的 1 或 12 倍 LCM。执行器按生产切片策略运行，不启用转储、进度条、断点和结果发布。每个候选先完成一次预热，然后对每次运行的五个槽位逐字与强制规范化的固定 CIOS 对照。相同模数、标量和起始 sigma 下，各条曲线独立，较小批量复用较大参考结果的前缀。完整读回仅计入墙钟，数据比较在两个计时区间外。校验失败或中断不发布当前工作量。生产预检和实际执行传递同一份有效计划，不更改曲线、sigma、标量或断点身份。其他算子回退和手动优先级见[调优入口](../usage/TUNE.md#param3-私有阶梯)。

### Edwards

Edwards 在 [共享主机流程](../../src/common/stage1/edwards/thread_workflow.h) 构造 Atkin–Morain 曲线，为整批生成同一份 `48·lcm(1…B1)` 的 NAF 编码。批次先按队列顺序确定 sigma，再分段并行构造曲线。每个主机线程拥有独立的 GMP 工作区，完整梅森数的构造还会在段内复用相邻 sigma 的公共前缀。结果按原曲线下标写入同一份交错缓冲。OpenCL 的 [设备层](../../src/opencl/stage1/edwards/workflow.cpp) 管理 JIT、命令队列和缓冲。设备代码分三层：

- [field.clh](../../src/opencl/resources/edwards/field.clh) 定义规范 Montgomery 残基。默认 32 位 limb CIOS，支持 128、192、256、384、512、768、1024 bit 容器。512 bit 以内可显式选便携 FIPS 或 NVIDIA PTX FIPS，模数可以占满容器。AMD 在 512 bit 起禁用 limb 循环的全部展开，以避开 gfx1150 PAL 3640.0 的编译器异常退出。启动日志标出 `field_mul`、`field_sqr` 和 `limb_unroll`。
- [point.clh](../../src/opencl/resources/edwards/point.clh) 定义扩展 Edwards 的 2XY／HWCD 倍点和带缓存 `dT` 的加点。普通 NAF 列只更新 XYZ，有加点或切片收尾时才计算 T。
- [stage1.cl](../../src/opencl/resources/edwards/stage1.cl) 通过每工作项一条曲线构建并消费奇数倍点字典。字典和状态按 limb 交错布局，使相邻工作项访问相邻元素。一批曲线共用两份 NAF 位平面。字典保留投影坐标，因此设备建表无需求逆。

设 $L$ 为 32 位 limb 数、$C$ 为曲线数量，则字典占 $16LC\,2^{w-2}$ 字节。OpenCL 以设备全局内存的一半、单对象容量和 `stage1_gpu_memory_mib` 做准入。新任务可降窗。切片按 kernel event 时间朝 50 ms 调整，只有检查点、停止和收尾才读回状态。CPU 核对点方程，再用 $\gcd(Z-Y,N)$ 提取因子，或归一化 $(Z+Y)/(Z-Y)$ 写统一 Edwards save。OpenCL Edwards 使用自己的 NAF 游标和 XYZT 检查点载荷。

默认平方复用通用乘法。常规倍点列有 7 次模域乘积，其中 3 次是平方。非零列多一次倍点 T 和 8 次加点乘法，切片收尾另计。以 NAF 非零密度约 $1/(w+1)$ 估算，主循环每列约 $7+9/(w+1)$ 次模域乘积。两张 NVIDIA 卡的 [配对跑分](../performance/STAGE1.md#opencl-小位宽对照) 分别报告设备主循环和完整批次墙钟。

### Edwards Montgomery 模乘与 FIPS

FIPS 按列累加 $ab+qN$。设基数 $W=2^{32}$，当前列低字为 $c_i$，选择 $q_i=c_i(-N^{-1})\bmod W$ 消去低半部。输出高半部时，旧 $q_i$ 已离开活动列，可原位写入结果。规范输入 $a,b<N$ 给出 $0\le (ab+qN)/W^L<2N$，最后沿用含最高进位字的条件减法。

便携版将各乘积的高、低字累加到独立 64 位和，整列完成时再合并进位。每列至多有 $2L$ 个等效乘积，两个和都在 64 位内。NVIDIA 版用三个 32 位字，通用乘积通过 `mad.lo.cc`、`madc.hi.cc` 和 `addc` 传播进位。两者的通用乘法都执行 $2L^2+L$ 次 limb 乘法。专用平方将对角线以外的对称积乘二，减少 $L(L-1)/2$ 次 limb 乘法。两条 FIPS 路径与 CIOS 使用相同的 Montgomery 基数、规范坐标和检查点布局。论文调度与实测见 [4060 Laptop 的 FIPS 对照](../performance/STAGE1.md#opencl-edwards-fips)。

### CUDA 原生一线程一曲线

CUDA 同样为每条曲线分配一个线程，保留按 limb 交错的曲线状态、只读 NAF 位平面和投影字典。CUDA 的 [内核包装](../../kernels/cuda/stage1_edwards_thread_variant.cuh) 将上述三层算术编译为原生 `__global__` kernel。七个容器分在三个翻译单元，编译时分别实例化 2XY 和 HWCD。128–512 bit 容器使用 PTX FIPS 及其对称平方，768／1024 bit 容器使用 CIOS。

[CUDA 设备层](../../src/cuda/stage1/edwards/thread_workflow.cpp) 为整批复用一个非阻塞 stream 及一对计时 event。上传、计算和回读都在该 stream 排序，主机通过阻塞 event 等待设备完成。显存准入根据当前可用量预留余量，再结合 `stage1_gpu_memory_mib` 校验整批缓冲。主机流程按设备时间调节片长，由两端共用。CUDA 检查点以 `CUDA_ED_THREAD_V1` 标识，保存游标、窗口、倍点公式和 Montgomery 域的 XYZT。恢复时在重新上传前验证曲线身份、游标、规范残基和点方程。两端最终仍写统一文本 save。 [用法](../usage/STAGE1.md#cuda-edwards-一线程一曲线) · [4060 Laptop 对照](../performance/STAGE1.md#cuda-与-opencl-一线程一曲线)

## 原生 Stage2 NTT 与算子层

`src/opencl/ntt/` 提供原生 OpenCL 精确域卷积，`src/opencl/stage2/` 在其上实现整数打包、进位、普通／梅森 S4、驻留树、Newton 逆多项式、fold 和 scaled 下降，以及点算子。域层保留 Goldilocks 素数 q=2⁶⁴−2³²+1、7 生成的单位根、自然序输入的 DIF 正变换和消费位反序频谱的 DIT 逆变换。逆归一化及卷积逐点乘法融合在 inverse tile 的输入处；没有全长排列缓冲。设备算子库不依赖GMP；生产引擎主机侧使用GMP批量归一化、尾部块积/GCD和独立检查，探针另用GMP构造夹具。

设备基线为 OpenCL 1.2 Full Profile、64 位地址和小端缓冲，不要求 FP64、subgroup 或 64 位原子扩展。能力查询的 supported 标志只表示满足这些静态条件，不代表已经通过该设备的数学验收。设备按平台枚举，尚未按物理设备去重或提供稳定 UUID 路由。

- [runtime.h:16](../../src/opencl/ntt/runtime.h#L16)：设备能力、显式 payload 预算与资源根。
- [Runtime / Buffer / Plan / Completion](../../src/opencl/ntt/runtime.h#L46)：缓冲、视图范围、工作组、batch、stride 和 offset；共享状态保留资源至设备真正完成。所有计划使用同一有序队列，由单个主机线程提交；上传和下载为阻塞操作，变换提交无逐层主机等待。
- [Goldilocks 原语](../../src/opencl/resources/ntt/goldilocks.clh)：规范范围的加减乘及任意 128 位输入归约，提供 mul_hi 和显式 32 位部分积两种高半乘法。
- [变换内核](../../src/opencl/resources/ntt/transform.cl)：全局 radix2 passes 与 local tile，第二 NDRange 维表示 batch；offset/stride 是显式的 64 位 word 索引。根表使用低／高指数分解，分别缓存正逆方向，不为每个 batch 复制根表。

API 接受 log2_length=1..29、tile_bits=1..12 的合法计划，仍须通过预算、单对象容量、设备与具体 kernel 的工作组/local-memory 检查；这不是已测范围。当前在 RTX4060 Laptop（驱动610.88）和 AMD gfx1150（驱动3640.0）验证了 k∈{1,2,3,4,5,8,10,12,16,20}、batch=1/3，两种乘法和工作组/tile 组合。每设备84,810项GMP算术对照、44组计划、8,982,512个round-trip word、同量卷积结果word、496个直接DFT结果及229项边界/资源检查通过。Intel与更长NTT尚未验证。

构建入口为 [build_opencl_stage2_ntt.ps1](../../tools/build/internal/build_opencl_stage2_ntt.ps1)，生成 `build_opencl_stage2_ntt/opencl_ntt_probe.exe`。`--list`只查询设备；`--verify --device N --max-log2 20 --output FILE`运行正确性检查，输出路径必须未存在。构建为独立CXX/OpenCL项目，不编译CUDA；OpenCL头与导入库可通过 `-OpenClRoot` 提供。验证探针使用GMP，NTT库本身不依赖GMP或OpenSSL。

当前没有应用层持久程序缓存；初始化、编译和验证时间不能用作稳态吞吐。生产接入使用独立基本D模型，不消费CUDA tune/Auto B2数据，GPU 后端在 worker 启动时按[阶段配置](CONFIGURATION.md#gpu-后端与-worker)选择。数学算子自检与冻结证据见 [基础实施草稿](../web/opencl-stage2-port-plan-20261027.html#ntt-foundation)；完整入口见下文“生产 Stage2 入口”。

### 整数多项式乘法与 S4

[polynomial.h](../../src/opencl/stage2/polynomial.h) 的 `PolynomialPlan` 接收同一模数下的批量多项式，输出普通表示的模系数，不使用 Montgomery 表示。输入系数可以达到 S 位上限，不必已经小于模数。视图的 offset 和 stride 均以 64 位 limb 计；只读 A/B 可以共用 owner，输出必须与两者分离。两个 pack 分别写入不同 digit 缓冲，同源平方不复制系数输入。模数使用最短小端 limb 数组，支持 2≤S≤16384；梅森模式严格要求模数本身等于 2ˢ−1，尚不包含真实 save 的自动承载选择。

形状计算保留 CUDA `ntt_shape_query` 的合同。设 P 为任一输入的最大系数数，b 为 digit 位数，s 为槽的 digit 数：

- 槽有效位数 K=2S+max(1,⌈log₂P⌉)，s=⌈K/b⌉，实际槽间隔为 sb bits。
- L=Ps，精确性要求 L(2ᵇ−1)²&lt;q；采用最大的合格 b，再选满足 n≥2Ps+1 的最小二次幂 n，最大 n=2²⁹。
- OpenCL 形状实现使用等价的整数除法比较，不引入浮点裕量；GMP 探针对照现有 CUDA 公式。CUDA 形状代码仍独立维护，两者尚未提取到共同规划模块。

设备流水线为输入位宽检查／pack → 两次 forward 与融合 inverse → carry → S4。carry 首先进行 R=⌈64/b⌉ 轮局部 cone，得到 0≤x≤2ᵇ；随后以“产生、传播、终止”三种状态做工作组前缀扫描，再由每个 batch 一个工作项扫描工作组摘要。最后写规范 digit，并检查零扩展尾部和输出有效槽之后的非零数据。B 的频谱缓冲在 NTT 完成后借作 carry 临时缓冲，不新增第三份全长数组。不使用 subgroup 或 64 位原子。

普通 S4 采用规范化除数、reciprocal 2-by-1 商估计、长除法乘减和借位校正；梅森 S4 按 2ˢ≡1 折叠，并把模数自身规范为零。除数和 reciprocal 在主机计划建立时计算，不依赖 GMP；每个输出检查槽高位、归约状态及结果范围。各工作项单独写 verdict，主机排空检查后才返回成功。

当前 `multiply` 是同步检查边界：所有设备步骤在同一有序队列提交，步骤间没有主机逐层等待；末尾下载 verdict 和 carry 摘要并等待完成。数值结果保留在设备。任何异常都使该次输出无效，不能用于后续树节点或发布结果。队列错误路径也等待在途命令；尚未注入设备丢失等全部异常情形。

入口依据为 [形状与计划](../../src/opencl/stage2/polynomial.cpp#L38)、[提交与检查](../../src/opencl/stage2/polynomial.cpp#L106)、[pack／carry／S4 内核](../../src/opencl/resources/stage2/polynomial.cl)。原生句柄通过私有 [native.h](../../src/opencl/ntt/native.h) 在设备算子之间共享，任务层不接触 OpenCL 对象。

一次请求所需的临时 payload 为 8B[2n+3(n/g)+(a+c)+(a+c−1)] bytes，其中 B 是 batch，g 是 carry 工作组，a、c 是两个输入的系数数；包含两份 NTT 数组、三个工作组摘要区与逐系数 verdict。另有两份模数数组、NTT 根表和调用者输入／输出。该公式只统计请求的缓冲需求，不包含驱动、program 或 context。`PolynomialWorkspace` 可由同一 Runtime、单个主机提交线程下的多个计划共用；各缓冲保留容量高水位，因此实际拥有量以 Runtime 账本为准。直接构造的乘法计划默认使用请求级缓冲，`Arithmetic` 默认复用共享工作区。明确的 payload 预算不足可回收空闲 scratch 后按原请求重试一次；不驱逐 F/H 或在途结果，尚未根据预算自动缩减 D 或 batch。

构建入口同时生成 `opencl_s4_probe.exe`；`--verify --device N --output FILE` 运行 GMP 闭环检查。2026-10-27 在 RTX4060 Laptop 和 AMD gfx1150 上，2～16384 位网格的普通／梅森路径、134 次乘法、792,836 个主要输出 word、174 个 S4 前完整整数系数和原始 S4 夹具均通过；另含 2²⁰ 长度闭环和原有 NTT 回归。该范围是离散网格，不代表区间内所有组合均已验收，也没有性能资格结论。

详细输入、二进制身份和设备结果见 [S4 实施记录](../web/opencl-stage2-port-plan-20261027.html#s4-closure)。本算子模块不负责worktodo/save解析，生产引擎在其外层编排；原地输出、延迟 verdict 排空与 Intel 实机仍待验证。

### 驻留树、fold 与 scaled 下降

设备代码分层，均不依赖 GMP：域卷积在 `opencl/ntt/`；[Arithmetic](../../src/opencl/stage2/arithmetic.h) 管理规范系数视图、计划缓存、共享工作区和小型系数操作；[tree.h](../../src/opencl/stage2/tree.h) 管理乘积树与 `Resultant` 状态；Points 管理点算术及实验设备GCD。构建生成 `ecm_opencl_ntt`、`ecm_opencl_stage2_ops` 两个库；生产引擎和独立探针在库外引入GMP。

`Arithmetic` 的上传边界要求系数处于 [0,N)。低层 S4 乘法的 S 位输入规则仍保留。多项式窗口保存 buffer、offset、stride、系数数与 batch；不以主机裸指针描述设备对象。规则、互不重叠且来自同一 owner 的切片直接表示为只读 strided batch；不规则切片才在设备内 gather。下降时每个父状态被两个孩子读取，兄弟多项式以相邻互换的次序读取。4060 Laptop 在 P≥32768 时默认把至少 16 行的 gather 按输出奇偶位置分开；同一源缓冲、等步长的连续四行以上用一个复制内核，其余行各自复制。每行的源、目的偏移与 limb 数保持原样，无设备索引表。显式对照使用 `ECM_OPENCL_BATCH_GATHERS=0|1`；`opencl_gathers` 报告内核数、合并行数、剩余单项复制数和总复制字节。末端 strided 叶子先由一个设备 kernel 打包，再一次性回读，避免逐叶阻塞传输。

F/G 树均按实际子树长度分组，同一组中的独立节点一起乘法；不跨依赖层分组。补齐到二次幂的叶子是常数 1，实际次数按非空叶子守恒，不能将补齐叶子当作零根。F 树保留下降所需节点；G 树仅在树结构中保留根。在途 copy 和系数 kernel 的输入／输出另由 lease 保留至乘法检查、阻塞传输或显式 finish 确认真正完成，账本不会提前释放其容量。

设 F(X)=∏(X−bᵢ)，Gₖ(X)=∏(X−gⱼ)。`Resultant` 缓存 reverse(F) 的 P+1 项逆级数，采用 Newton 更新 g←g(2−ag) mod Xᵏ；逆级数常数项必须为 1，所以复合模数下不需要求任意系数的逆。每批执行 H←HGₖ mod F，以最高系数反转、逆级数乘法和 qF 乘减求余；H 保持 P 个系数，尾零不要求传回主机修剪。

只保留根的 G 树可以从二次因子起步。相邻根 a、b 通过交错只读视图交给单系数 NTT/S4 计算 ab，设备再组装系数 [ab, −a−b mod N, 1]。奇数尾根仍使用一次因子，补齐节点仍取常数 1。从这一层向上复用原乘积树和 fold，F 树保留供下降使用的所有一次叶。一次乘法仍有三个变换，底层变换的长度可以缩短。`opencl_g_leaves.quadratic_pairs` 记录实际组合的根对数。[树构造](../../src/opencl/stage2/tree.cpp#L16) · [系数组装](../../src/opencl/resources/stage2/coefficients.cl#L48)

对于同次数 d 的首一 G 节点，写成 A=Xᵈ+a、B=Xᵈ+b，可以只对低 d 项做卷积，再在设备上补回 Xᵈ(a+b) 与 X²ᵈ。重建内核使用带进位的规范模加。当前候选次数为 2、4、8、16，逐个检查实际算术位宽下 d 与 d+1 的 NTT 计划；仅长度确实变短才使用。非对称尾节点沿用通用乘法，F 树与 fold 使用原算子。`opencl_g_monic.pairs` 记录实际处理的节点对数。

G 批可以跨点窗口拼接：已经归一化的根按顺序写入同一个设备缓冲，凑齐 P 点或到达最终尾块才建树、fold。原点窗口大小和取样坐标不变；每个新 G 批额外核对首、中、末三点，与原取样重合时只检查一次。缓冲受 OpenCL arena 的硬上限约束，最后一批按实际点数分配。`real_shape.num_poly_g` 和进度使用实际 G 批数，`opencl_point_window.effective` 仍表示点窗口。

阶段日志中的 `opencl_gtree_wall` 将 G 子树构建、H·G 乘法、单首项多项式求余分开计时。求余内的 `quotient` 包含反转与商乘，`qF` 计回乘；两项都已含在 `remainder` 内。`opencl_gtree_levels` 按自底向上的层级累计，0 为一次叶，1 为相邻根对，均已含在 `build` 内。计时使用主机墙钟和原有乘法校验等待，未增加队列同步，异步尾操作的成本可能记入下一次等待。

下降保持 CUDA 的 scaled remainder 公式：根状态为 lowₚ(reverseₚ₋₁(H)·reverseₚ(F)⁻¹)。次数 a 的子节点、次数 b 的兄弟节点，从 parent·reverseᵦ(F_sibling) 中取第 b 至 b+a−1 项。每层按 (a,b) 分组；不为每个子节点重复求逆或长除多项式。最终叶子给出 H(bᵢ)，等于全部 Gₖ(bᵢ) 的乘积。

实验入口为 `opencl_stage2_probe.exe --verify --device N --output FILE`；`--bench` 使用固定输入比较逐节点、分组批处理、请求级／共享工作区与复制／借用切片。每种设置显式执行一次准备流程，再测三次，所有结果继续对照 GMP；这与生产 tune 的 warmup 配置无关。计时从点已就绪、Arithmetic 已建立后开始，包含 F/逆多项式、G/fold、下降、检查及叶子回读；不含 CPU 点生成、CPU GCD、初始输入传输或队列任务逻辑。首次流程另记计划创建与可能的 JIT，不混入稳态中位数。

当前能力和实验依据见 [树与完整小曲线实施记录](../web/opencl-stage2-port-plan-20261027.html#tree-closure)。生产入口具有基本owned-payload准入，尚无运行中降低D/batch后重启的预算回退；giant chain、更大规模与Intel设备验收仍待完成。小型算子流程的改进不构成生产性能保证。

### 点生成、归一化与 GCD

[Points](../../src/opencl/stage2/points.h) 是独立于多项式树的设备算子；其 [实现](../../src/opencl/stage2/points.cpp) 和 [内核](../../src/opencl/resources/stage2/points.cl) 不依赖 GMP。接受最短小端 limb 表示的奇数目标模数 N≥3，容量上限为 16384 bits；每个 Runtime 由一个主机线程提交。容量不等于全部组合已验收：AMD 当前在构造时拒绝超过 512 位的点算术，包括梅森模数；Intel 未实机验收。该资格门禁只作用于 Points，不限制单独验证的 OpenCL NTT/S4。各方法等待本次 kernel 完成，归一化和 GCD 另排空逐段／逐项 verdict。结果保留设备所有权，跨方法不必下载点或叶子。

默认对每个无符号 64 位标量执行 Montgomery ladder。xDBL 用 5 次模乘，xADD 采用与 CUDA 相同的半和／半差公式：一般差分点用 6 次，固定差分点 Z=1 时用 5 次，投影缩放相同。显式连续巨步模式复用相邻种子，递推中的变化差分点使用完整公式。点乘在真实目标模数上执行 SOS 完整乘积和 Montgomery 消去。输出为规范普通表示的 X/Z，k=0 返回无穷远点 (1:0)。同一 Runtime 下的点坐标／叶子视图支持 offset 和 stride。

每个 Points 实例保存一个基点。主机按全部 limbs 比较普通表示的 (X,Z,A24)，改变时上传三个值，用一次设备命令将它们原地转成 Montgomery 表示。同一基点跨分块、ladder 和 chain 复用。通常 baby 用 Q，giant 用归一化后的 [D]Q，因此一条完整曲线只准备两次。令 W 为真实模数的 64-bit limb 数，每次准备上传 24W bytes、执行三次 Montgomery 乘法；缓存复用时这两项均为零。复用现有设备常量区，主机保留 24W bytes 的有效键数据。日志 `opencl_point_base` 单列准备次数、基点上传量和设备准备耗时，其字节数已计入 `opencl_point_io`，时间包含在坐标生成阶段。[设备接口](../../src/opencl/stage2/points.cpp) · [设备内核](../../src/opencl/resources/stage2/points.cl)

归一化按段计算 Z 的前缀积，每段一次二进制扩展 GCD 求逆，再反向求各 Z 的逆。段积不可逆时逐点重算，以保留不同 Z 上的互补因子。结果同时返回 affine X 和 gcd(Z,N)：单位点的 GCD 为 1；非单位点的 X 占位为 0，调用者必须先处理对应 GCD，不能直接把占位点用于有效曲线。迭代边界或设备错误使整个调用失败；N 本身不是严格因子，也不能作为命中发布。

`products` 对规范的目标剩余类分块相乘，输出仍是普通表示。`gcd` 接受不超过该 limb 宽度的非负整数，包括大于 N 的承载剩余类；零输入返回 N。最终严格因子判定、去重、整除检查与因子分解属于任务层。CUDA 当前对应实现仍是 GPU 块积配合 CPU/GMP GCD，依据为 [factors.cpp](../../src/cuda/stage2/factors.cpp) 和 [batch.cpp](../../src/cuda/stage2/batch.cpp)；设备 GCD 是 OpenCL 实验路径，并未更改 CUDA 默认行为。

梅森承载时，先在真实目标 N 上生成、归一化，再将规范代表元提升至 M，且需证明 N 整除 M。不能要求被剥离因子上的 Z 也可逆。生产引擎按M的limb宽度显式扩宽根，在M中计算，最终向N投影后做块积/GCD；独立算子夹具另覆盖同宽零拷贝提升。自动比较普通/承载路线尚未接入。

构建入口增加 `opencl_points_probe.exe`，`--verify` 检查设备点至树／fold／下降／GCD 的小曲线闭环；`--bench` 比较单线程 GMP 与 OpenCL，附加 `--cuda-dll` 可调用独立的现有 CUDA 内核对照。CUDA DLL 由 [build_cuda_points_reference.ps1](../../test/build/native/build_cuda_points_reference.ps1) 构建；OpenCL 库和默认探针构建不要求 nvcc。计时、操作数、内存／传输公式及资格限制见 [点算子实验记录](../web/opencl-stage2-port-plan-20261027.html#points-closure)。设备GCD不压缩命中结果；生产尾部采用CPU/GMP，不调用该实验设备GCD。

### 程序复用与设备准备

每个Runtime/context维护程序缓存，键为完整源代码和完整编译选项。NTT长度、模数和树节点计划各自保留参数与根表；编译条件相同的计划复用program，每个计划另建独立kernel，避免共享可变参数。缓存不跨context、设备或进程，不写磁盘，也不缓存失败的编译。program和驱动内存不属于owned-buffer账本；`opencl_programs`分别记录实际build、命中与编译API墙钟时间。

设备列表在进程内保持一次枚举快照，稳定编号并减少重复ICD查询。设备热插拔或驱动切换后应重启worker刷新列表；失效设备的context创建、提交、等待错误仍使曲线失败。生产每曲线子进程的资源隔离不变。

依据为 [Runtime与program接口](../../src/opencl/ntt/runtime.cpp)、[私有算子桥接](../../src/opencl/ntt/native.h)。缓存键、禁用开关、context隔离与实际NTT输出由 [NTT探针](../../test/backend/opencl/opencl_ntt_probe.cpp) 检查。

## 生产 Stage2 入口

`ecm_opencl_stage2.exe` 支持归一化PARAM0与Edwards文本save、ECMSTAGE2队列、共用TOML及Worker覆盖、数量夹限、曲线级进度、队列重排续跑、停止策略、结果校验与发布。入口和原CUDA程序共用host sources，使用 `ECM_STAGE2_OPENCL` 编译标志；[gpu_backend.h](../../src/application/stage2/gpu_backend.h) 区分结果身份。既有引擎ABI暂保留CUDA前缀，OpenCL实现不链接CUDA运行库。

[engine.cpp](../../src/opencl/stage2/engine.cpp) 执行以下闭环：

1. 验证target N及可选承载M；读取OpenCL设备与owned-payload预算，固定D或从共享D表按基本模型选型。
2. 创建原生有序队列，执行设备多项式乘法启动检查。
3. 生成baby点，CPU每256个分母一次批量求逆，上传规范根并构造F树与逆多项式。
4. 先用GMP计算一次Qᴅ=[D]Q并检查其分母，再按[i]Qᴅ生成giant点，按相同边界归一化，构造G树并fold。种子出现真因子直接正常发布；饱和且没有真因子则失败。设备ladder每次提交点数独立于多项式batch；尚无逐点差分giant chain。
5. 执行scaled下降并读回叶子；每条曲线选三个baby位置，以全giant范围的独立GMP乘积核对叶子。设备点和重标定后的CPU点另按批取样，始终从原始Q及完整iD标量重新ladder，不能用Qᴅ充当独立oracle。
6. CPU每64叶子归并并做GCD；饱和块继续检查单叶。因子须严格整除target N，设备排空及检查全部成功后才回调生产发布流程。

AMD点模块超过512 bits的资格限制保持不变；生产引擎显式使用CPU点生成，而F/G/NTT/S4/下降仍在OpenCL设备上。不可逆分母逐点定位真因子；仅出现模N饱和、无法形成仿射根且未得到真因子时失败，不用伪造零根发布NF。

NVIDIA生产点ladder显式使用32线程工作组；global范围向上补齐，内核保留真实count边界。初始化chunk为≤512 bits:1024、513～8192 bits:256、更宽:16。其他厂商保留运行时工作组及原有位宽分块。`ECM_OPENCL_POINT_AUTO=1`、`ECM_OPENCL_WIDE_AUTO=1`为默认；NVIDIA的9…128 limbs使用常规反馈，129…256 limbs使用宽位渐进反馈；显式chunk/group锁定手动计划，其他路径维持资格与初始分块。实际命令时长由`opencl_point_command.max_kernel_seconds`记录，chunk字段仍表示初始化值。

[PointPlan](../../src/opencl/stage2/point_plan.h)从有用点命令的事件时间学习，不预热或重复生成校准点。对9…128 limbs，计算单元数来自OpenCL标准设备查询；升档目标为CU×32并限4096，目标不高于seed时保留seed。它以标量位数和估算提交轮数归一化，保留历史最大单位成本，给预测增加15%裕量；预计一轮不超过1秒才升档。迟缓样本会抑制后续升档，每条曲线重新学习。小于一个完整工作组的样本不训练常规模型。该模型只控制升档，首条及回退命令仍用原批量，不承诺1秒硬时限，也设备内部分块反馈独立于上层点来源选择。

`ECM_OPENCL_WIDE_AUTO=1`默认将反馈扩展到NVIDIA的129～256 limbs；设0保留宽位原批量。它从16点尝试完整32工作项组；完整组的单位点／bit成本若超过seed的1.10倍，则退回16点并停止探测。否则按32、64、128、256逐步增加，受CU×工作组及256点上限约束；后续每bit命令耗时超过前一合格档的1.35倍时，拒绝升档或减小已接受档，随后停止增长。尾批和预算裁剪不足请求点数的命令不训练。宽位策略是相对成本控制，没有1秒硬时限；手动chunk/group及CPU／厂商资格仍优先。

### OpenCL 运行时点计划

一次 Stage2 仍由 OpenCL worker 执行。在 `opencl_point_plan="cpu"` 时，CPU/GMP 生成 baby 和 giant，OpenCL 设备负责 F/G 树、求逆、fold、下降及其 NTT 和系数归约；归一化与最后的 GCD 本就由 CPU 执行。`device` 选择已验证的设备点计划，`chain` 请求基于 [D]Q 的连续 giant 种子。`auto` 从本机适用的默认计划开始。AMD 真实目标超过 512 位时仍只能使用 CPU 点，Intel 尚无实机性能资格。

| 项目 | CUDA | 原生 OpenCL |
|---|---|---|
| D、P、显式 B2、承载指数 | 定义相同；CUDA 可探测 D、布局和普通／承载 | 当前在固定的 D/P、目标和算术模数上比较点计划。D=0 仍走 OpenCL 自己的预算模型 |
| 点运算 | scalar、coop16/32、32/64 链及布局 | 比较设备工作项的 ladder、连续 giant 种子、CPU/GMP 点；设备 chunk、group、window 分别限制命令、工作组、坐标暂存 |
| 多项式 | CUDA NTT 长度、tile/radix、Graph、S4 线程块等参与相应 CUDA 策略 | 原生 OpenCL NTT 与归约独立实现。CUDA 的 kernel 编号、FFT/NTT 吞吐表及协作宽度均不参与选型 |
| 内存与计时 | arena 约束 CUDA NTT 工作区，fold 有独立预算 | arena 约束 OpenCL 所有受管缓冲；batch 影响 G 批和窗口。相同 MiB 不表示相同分配 |
| 文件与控制 | `[shared] tune_file`，支持 CUDA 专用离线校准 | `opencl_tune_file`，默认在配置旁的 `stage2_opencl_tune.toml`；生产曲线直接提供样本。两者共用启停、最少重复数与样本预算的 TOML 键 |

自动点计划在两类形状上可以使用本机实测：设备支持的短标量形状（32≤P≤256，D/2<2048，32≤giant≤1152），以及下述通过资格测试的生产形状。CPU/GMP 也从原 Q 取样检查，每个 G 批及整范围的叶校验继续执行。固定点计划、手动点命令参数或设置 `tune_runtime_enabled=false` 均不采集；后者使用免调优默认。

免调优混合路径仅对已测 Ryzen AI 9 HX 370 + RTX 4060 Laptop 组合启用。真实目标 W=31…255 个 64-bit limbs，144≤P≤240，100≤giant≤114，且 D/2<2048 时优先 CPU 点。在同一主机、相同 P 与短标量条件下，716…1127 个 giant 且 W=160…255 时也从 CPU 点起步。其他自动选择继续采用该设备的基线或本机实测。已验证的本机混合默认形状只试 CPU 和设备两路，避免重复试跑已无明显收益的递推；其他可用短形状在 NVIDIA 上可加测连续 giant。其他厂商仅在原有设备点资格内比较 CPU 与设备，实际性能仍需本机验证。

在同一 CPU/GPU 组合上，生产形状按真实目标的 W 与点密度准入。W=31（1921…1984 bits）、51840≤P≤80640、D/2≤6P、3P≤giant≤38P 时，默认先用 CPU/GMP 递推。启用运行时调优后比较 `cpu` 与设备 giant 递推 `chain`，承载与普通分别记录。实测输入为 1939 bits，其他满足边界的位宽沿用同一 limb 数的预测。[生产 B2 实测](../performance/OPENCL_STAGE2.md#生产-b2-的同几何采样)

CPU 路径在上述宽位短形状和较大的密集形状（P≥4096、D/2≤6P、giant≥P）使用差分递推。后者在显式选择 `opencl_point_plan="cpu"` 时也适用。baby 从 Q 沿 [2]Q 遍历奇数索引，只保留与 D 互素的目标；每个 giant 窗口从两个 ladder 种子开始，沿 [D]Q 递推。输出的分母乘积若与真实 N 不互素，则从原 Q 和完整标量重算该窗口，再进入取样核对与归一化。选择 GMP 点后可用 `ECM_OPENCL_CPU_CHAINS=0|1` 对照独立 ladder 与递推；仅开此变量不会强制改选 CPU。

在 HX 370／4060 Laptop 的密集 GMP 点计划上，真实目标 W=31 或 192、窗口至少 4096 个 giant 时，按连续索引分至最多四个 CPU 线程。每段用两个独立 ladder 种子启动，同一段内每 256 点批量求逆；逆存在即证明这批分母全是单位。任一段求逆失败，整个窗口从原 Q、原标量重算后才允许提取因子。每个原始 G 批的首、中、末点仍用原 Q 独立检查。并行只影响 giant，baby 保留原路径。`opencl_cpu_giants.affine_wall` 是包含归一化的主机墙钟，已计入 `opencl_points.coordinates`。

同一身份内先跑默认方案，在**不同的有效任务曲线**之间轮换候选。对于相同 save 的显式重放也可以采样，不能计作更多数学覆盖。每个候选达到 `cpu_tune_repeat_min` 后按完整引擎平均耗时选择，后续直接复用。三个候选放不下时按 `cpu_tune_repeat_max` 剪去尾项；不足两个完整候选时采用默认。只有通过全部检查的完整无因子曲线计入；正因子或提前结束的耗时不参加比较。OpenCL 格式版本 1 以 `[曲线数, 平均秒]` 保存每种计划，身份含设备及驱动、CPU/GMP、程序版本、两个模数的 limb 数、D、giant 数、承载指数、arena/batch 及 program 缓存设置。文件加锁并原子替换；无法识别的文件不会被覆盖。[选型入口](../../src/opencl/stage2/engine.cpp) · [计时文件](../../src/opencl/stage2/engine.cpp)

RTX 4060 Laptop 的短标量计划按真实目标宽度和本条曲线的点数选择。条件为 W=129…160 个 64-bit limbs，32≤P≤256，D/2<2048，32≤giant 点数≤1152，且已启用设备点、宽位自动计划和 [D]Q 重标定。此时 baby 点直接成批做独立 ladder，giant 用相邻种子递推，两者仍按可用预算裁剪。显式指定 chunk、group、point window 或 giant chain 会让手动方案优先。设置 `ECM_OPENCL_SHORT_POINT_BATCH=0` 可单独关闭这项选择；日志 `opencl_point_plan.short_scalar_batch` 表示是否选中，`opencl_giant_chain` 的 launches 和 seed_pairs 记录实际递推工作。计时对照见[性能报告](../performance/OPENCL_STAGE2.md)。

连续巨步使用 `Points::consecutive`，可由短标量计划选择，也可用 `ECM_OPENCL_GIANT_CHAIN=1` 单独开启。仅设备点且复用[D]Q时，对连续巨步标量分段：一次ladder保留相邻两点，段内按xADD递推；标量0种子使用特殊倍点，避免以无穷远差分求倍点。主机对每条命令的Z积求GCD；遇到非单位投影尺度时，从原Q及完整iD重算整条命令，再进入原来的取样、归一化和因子验证。原始链的非单位不直接作为因子发布。点窗口可跨G批，但原G边界、NTT工作、每G批取样和完整叶哨兵保持。

递推提交容量最多4096点，参考CU×工作组×4并受owned余额约束；显式chunk优先。段长按提交点数与CU×工作组选2～32点；底层算子接受2～64，拒绝空区间和uint64越界。段数减少也会减少并行工作项，因此不能仅凭模乘数推断收益。`opencl_giant_chain`单列种子段数、恢复命令、GCD／重算成本、链事件及最长命令；这些计时嵌套于giant及点coordinates。宽位反馈不将链事件作为ladder样本。

升档另外检查实时owned-buffer余额，按scalar索引及X/Z两向量的payload裁剪；不会因升级请求让原批量本可容纳的点分配超出账本预算。此检查不估算驱动私有资源或全卡free memory。手动chunk/group锁定原计划；CPU点、AMD与更宽NVIDIA不应用该模型。`opencl_point_plan`单独汇总反馈、升档、实际最大点数和预算裁剪。

giant坐标窗口可跨越多个G批。自动计划优先选择G批与点上限的最小公倍数，无法容纳时选坐标额度内的整G批；其他路径默认一个G批。显式窗口0锁定原G批，正值按请求裁剪。窗口至多65536点，按已有batch坐标额度准入；设备每条命令仍受独立chunk及实时账本余量限制。随后按原边界构造G树，保留每个G批的首／中／末原始标量GMP样本，以及完整giant范围的叶哨兵。末尾短批和种子非单位路径不跳过验证。入口为[engine.cpp](../../src/opencl/stage2/engine.cpp#L334)，开关见[Stage2使用](../usage/STAGE2.md#opencl-性能对照开关)。

当前生产ABI每次执行一条曲线，主机日志、部分计数及Runtime可变kernel参数不支持对同一引擎直接多线程重入。多曲线吞吐实验使用独立进程、独立save和结果目录，不消费生产队列，也没有新增自动并行调度。每条曲线的owned-buffer预算独立，不能充当多worker的全卡显存总预算。实测版本及共享context批处理的后续要求见[性能报告](../performance/OPENCL_STAGE2.md#cpu分流与多曲线的适用范围)。

诊断细节仅在phases及以上日志级别输出。`opencl_points.coordinates`含点分配、提交、等待、坐标回读与GMP导入；`kernel`是其中嵌套的设备事件总时长。sample_checks、normalize、seed分别计时；这些点明细包含于baby/giant。`opencl_split`区分baby、F/逆、giant、G/fold，`opencl_tail`单列叶子oracle、下降、积/GCD，禁止将嵌套字段重复相加。专家对照开关见 [Stage2使用](../usage/STAGE2.md#opencl-性能对照开关)。

OpenCL使用独立的保守owned-buffer模型与runtime硬预算，不能把设备global memory当作free。arena=0时默认预算为global的一半与1GiB中的较小值；显式arena为payload上限，F树、结果、临时区和根表共同计账。基本准入模型还保留32MiB固定裕量，可能拒绝本可容纳的极小预算。失败不会自动放宽预算，也不推进完成收据。

首版要求显式B2或任务/config中的B2；支持显式 `--carrier-exponent` 并验证整除。CUDA tune/Auto B2、自动承载比较、relocation、Graph和低CPU调度flag不作为OpenCL优化策略消费。使用方法见 [Stage2](../usage/STAGE2.md#原生-opencl-入口)，完整A/B见 [OpenCL Stage2性能](../performance/OPENCL_STAGE2.md)。

## 算子与选择

算子族包含 Montgomery 乘法/平方、模加/减和 special_mult。描述符维护 id、别名、内核文件、函数名、位宽/TPI/容器限制、厂商掩码与 auto 优先级。

固定位宽算子需要精确匹配容器；generic 算子按声明范围使用。手动选择和 auto 都经相同的设备/位宽资格检查，不能让别名绕过约束。`mp_` 前缀区分公共多精度助手与专用算子接口。

## 内核组装

主机根据路径计划确定 limbs、TPI、工作组和算子。组装顺序为配置宏、公共头、算子文件、统一接口和主 kernel；相同算子源只加载一次。内核缓存身份包含选择、源和版本信息，避免配置变更后复用错误程序。

普通、local 和 cooperative 路线有不同私有/LDS/协作状态。某个微基准快不代表完整 ladder 快；厂商汇编和 limb24 路线只有在对应声明与验证范围内使用。

## 算术与资源

通用 CIOS 乘法主项 O(limbs²)，每一步包括乘累加、Montgomery 消去及条件校正。寄存器/private spill、LDS 容量、同步和实际 wave 占用共同影响时间。算子正确性应检查边界/进位/借位、规范范围与 GMP 对照，再进行完整 Stage1 验证。

OpenCL 编译器对整数乘法和内联汇编的生成方式可能随驱动/设备变化，ISA 导出工具用于核对实际指令。环境中的时钟/功率条件不是跨设备性能保证。

## 代码入口

- [opencl_ecm_path_registry.h](../../src/opencl/arithmetic/path_registry.h)、[实现](../../src/opencl/arithmetic/path_registry.cpp)：路径元信息与选择。
- [opencl_ecm_runtime_config.cpp](../../src/common/runtime_config.cpp)：设备和运行配置。
- [opencl_ecm_stage1.cpp](../../src/opencl/stage1/montgomery/engine.cpp)、[impl_opencl.cpp](../../src/opencl/runtime/runtime.cpp)：主机/内核接线。
- [生产资源](../../src/opencl/resources/)：公共原语、算子与 Stage1 kernel；纯工具资源仍在 kernels/opencl/bench。
- [opencl_ecm_selftest.cpp](../../src/opencl/diagnostics/selftest.cpp)、[opencl_mont_isa_export.cpp](../../tools/disasm/opencl_mont_isa_export.cpp)：验证和 ISA 入口。

## 资源与 local 构建

Windows 本机入口生成 `build_local/opencl/bin/`，程序和模块位于根目录，内核位于 `resource/opencl/`。公开 include 只承载共享主机接口，OpenCL 的 context/program/cache、设备枚举和曲线实现均位于 `src/opencl/`。 [build_opencl_local.bat](../../tools/build/build_opencl_local.bat)

本机模块以普通 CXX 编译。CMake 将 `resource/opencl/` 同步到模块所在目录，资源更新独立于 CXX 编译。工具链与编译参数由 profile 区分，部署目录中的 `build-manifest.json` 记录宿主、DLL 和内核资源的摘要。

Stage1 DLL 默认以安装目录的 `resource/opencl` 为资源根，显式 `--kernel-root` 可覆盖。Stage2 DLL 从安装目录的 `resource/opencl/ntt` 和 `resource/opencl/stage2` 读取资源。生产自检源在 diagnostics/mont.cl；旧逻辑名称 bench/mont.cl 先按旧方式查找，缺失时再加载 diagnostics/mont.cl，因此已有自定义根仍可使用原布局。实际算术、源拼装次序和设备/驱动/完整源/编译选项的缓存身份保持。

完整发布入口使用独立release用途构建并分发 `ecm.exe`、`ecm_opencl_stage2.exe`、生产资源及OpenSSL运行库，GMP 固定使用与 GUI 和 CUDA 模块相同的 Windows x64 Fat GMP。该构建启用 `ECM_OPENCL_PORTABLE_RESOURCES`，默认资源根由EXE所在目录派生，显式 `--kernel-root` 仍优先。分发与身份验证以[构建与发布](../usage/BUILD.md#完整发布与按需加载)为准。OpenCL内核由设备驱动统一JIT，两套CUDA包不改变其编译策略。

Android CMake 消费同一主机源码，Gradle 从新生产根和原纯 bench 根组合资源，保留 assets/kernels/opencl 逻辑根。本轮只核对其路径合同，未进行 Android 实体构建或设备验收。
