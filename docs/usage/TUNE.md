# Stage1 调优与共享 tune 文件

| 想测什么 | 表 | 计量单位 |
|---|---|---|
| [CPU GWNUM 点乘](#cpu-stage1-主循环) | `[cpu_stage1]` | NAF 列/秒或 ladder 位/秒 |
| [GWNUM 系数 FFT](#gwnum-系数-fft-调优) | `[cpu_gwnum_fft]` | 正逆变换次数/秒 |
| [CPU Stage2 大型卷积](#cpu-stage2-大型卷积) | `[cpu_polymult]` | 秒/次，预处理单列 |
| [OpenCL PARAM3 私有阶梯](#param3-私有阶梯) | `[param3.opencl]` | 整批曲线阶梯位／秒 |
| GPU Stage1 NTT | `[ntt]`、`[ntt.opencl]` | 设备点乘迭代/秒 |
| [CUDA Stage2](STAGE2.md) | `[ntt]`、`[width.*]`、`[stage2_parallel]` | 域卷积/秒、阶段耗时或并行观测 |

调整显存或批量后可以继续使用原表。见[预算与条件复用](#预算与条件复用)。

## CPU Stage1 主循环

Windows x64 使用同一构建的 `ecm.exe` 和 `gwnum.dll`。独立调优不消费 worktodo，不发布结果或写检查点。

**比较 FFT 实现**。固定指数、曲线、窗口和 CPU 池，先看 `cpu_stage1_fft` 中的 `fft_length, fft_best` 与 `loop_length, loop_best`。实现编号只在同一长度内可比。`candidates` 至少为 2 才能比较。再看 `cpu_stage1_best`，它还包括 GWNUM 默认计划。

```powershell
.\ecm.exe stage1 --config .\ecm.toml --affinity 0 -tune "cpu_stage1,exp=32749,curve=e:m0,b1=1000000,naf=10,iter=4096:32768,repeat=3:7,keep=3,fft=all,fft_ms=150"
```

**比较持续吞吐**。先选生产会用的 CPU 池，再测窗口。`auto` 每个物理核用一个线程。测试 SMT 时用 `--affinity` 或 `[shared] cpu_affinity` 明确允许同核线程。下例适用于逻辑 CPU 编号为 0～23 的机器。

```powershell
.\ecm.exe stage1 --config .\ecm.toml --affinity 0-23 -tune "cpu_stage1,exp=32749,b1=1000000,naf=8:9:10:11,threads=12:16:24,mode=steady,time=0.5:3,warmup=512,repeat=3:5,keep=2"
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `curve`、`exp`、`b1` | `e`、12511、100000 | 完整梅森数。Edwards 用 48 × LCM，`m0` 用 Montgomery PARAM0 ladder 和 LCM |
| `naf` | `8:9:10` | Edwards 窗口 3～12，有 2^(w−2) 个字典项。单测 m0 时省略 |
| `threads` | 1 | 每线程一条曲线，先选不同物理核。限单个 Windows 处理器组 |
| `warmup` | 256 | 每条曲线先跑的列数或位数 |
| `mode=sync`、`iter` | 4096 次 | 每线程做相同工作量，最多测到标量末尾。适合比较点公式 |
| `segments` | 1 | 同步模式采样段数，1～64。总工作量仍由 `iter` 指定，不能超过实测迭代数 |
| `mode=steady`、`time` | 1 秒 | 每线程独立计算到目标时长，每块最多 256 次。适合比较异构核和 SMT |
| `repeat`、`keep` | 3、2 | 每项的重复次数、精测保留的前 K 个组合 |
| `fft`、`fft_ms` | `default`、100 毫秒 | `all` 枚举原生长度的实现，`nearby` 加测相邻较长计划。两者都单独测每个实现的正逆变换 |

前五个输入 `curve,exp,b1,naf,threads` 接受冒号分隔的列表。`iter` 或 `time` 取两个值时，第二个值必须更大，表示精测长度。`repeat=3:5` 指粗测 3 次、精测 5 次。每个入围窗口还会保留默认 FFT 和粗测中独立 FFT 最快的实现。若扫描过生产默认窗口，也保留它的默认计划。

### 计时和结果

- 同组候选逐轮交错，第二轮反向，下一对轮换起点。每次从 sigma 20260922 开始，线程依次加一。构点、建表和预热结束后同步起跑。只计数字读取、点运算、归约和算术检查。末点导出、GCD、校验、存盘和发布在计时外。
- `segments=1` 读取紧随预热段的连续数字。`segments=4` 把实测量分为四段，在预热后的标量上均匀留出三段空隙，覆盖首尾。按原顺序在同一个累加点上执行选中数字。跳过的数字不参与运算，结果只用于计时。建议每段至少 1024 列，避免短段改变块级公式。
- `steady` 到标量末尾后在当前点上循环读取数字，ladder 每遍跳过最高位。它测的是计算线程连续有工作的吞吐。实际队列另有领任务、初始化、检查点和发布开销。
- `fft=all` 和 `fft=nearby` 先逐线程与默认计划核对前 256 次迭代的末点，短标量用全部迭代。独立 FFT 计时和点乘计时交替前后顺序。多线程 FFT 用同一 CPU 池并发处理独立系数，点乘则逐线程绑核。两者的吞吐单位不同，只比较同组排名。
- `cpu_stage1_sample` 是逐次样本。`cpu_stage1_best` 按 `iter_per_s / total_iters` 排名，估算只算主循环时每秒能处理的曲线数。内存不足的组合打印 `cpu_stage1_skip`。构点、算术或校验失败时该组不入表。

### 比较 FFT 长度和点公式

用 `fft=nearby` 检查增加安全余量后，省下的点运算能否抵消更长的 FFT。适用于 Edwards 和 m0，要求配套 DLL 且所有算术指数在 10000～65536。只测原生循环长度及最多两个更长的可用长度，上限为原生的 1.5 倍。点公式由每个计划的安全条件决定。

```powershell
.\ecm.exe stage1 --config .\ecm.toml --affinity 0 -tune "cpu_stage1,exp=32749:33013:33377,b1=1000000,naf=10,iter=4096,warmup=512,repeat=5,fft=nearby,fft_ms=60"
```

精测保留同窗口的默认计划、独立 FFT 冠军，较长计划入围时还保留原生长度的点乘对照。遇到舍入越界，调优中止该组，避免混入另一种长度的计时。短样本通过后仍需核对完整曲线。[实测和例外](../performance/CPU_GWNUM_SCALING.md#加长-fft-能否加快点乘)

### 调优矩阵

`[shared] tune_file` 或 `--tune-file` 指定输出。`[cpu_stage1].matrix` 可读 v1～v4，写回 v4。v1、v2 的 `segments` 视为 1。不同采样段数分别保存。同键重测覆盖旧值，保留其他表。`[cpu_gwnum_fft]` 独立维护。

| 字段 | 如何读 |
|---|---|
| `version, library, loop_build, cpu, logical_cpus` | 软件版本、库和点乘指纹、CPU 型号与特性、实际逻辑 CPU 集合 |
| `threads, p_threads, e_threads, p_smt, e_smt` | 总线程数、两类核心的线程数和额外同核线程数 |
| `curve, reference_bits, length, b1, naf_window, entries` | 曲线、算术指数、实际 FFT 长度、B1、窗口和字典项数 |
| `formula, extra_bits, worker_bytes` | 可用的倍点或 ladder 公式、GWNUM 安全余量、单线程预算估算。缺少公式诊断时为 `unknown`，此时不解读余量。`alternate` 还要求本次至少处理 128 列 |
| `total_iters, warmup, segments, iterations, nonzero` | 完整标量长度、预热量、采样段数、同步模式每线程计时量及所有采样段的非零数。持续模式后两项为 0 |
| `mode, time_ms, sum_iters, min_iters, max_iters` | 模式、目标时长、合计实测量、最慢和最快线程的完成量 |
| `seconds, iter_per_s, us_per_iter` | 最早开始到最晚结束的秒数，合计实测量除以秒数，线程数 × 10⁶ 除以吞吐 |
| `worker_us_per_iter` | 所有线程计算微秒之和除以合计实测量。与生产 `cpu_stage1_loop` 的 `us_per_iter` 对照 |
| `phase, run, repeats, mad_pct, max_roundoff` | 扫描或精测、分组标识、重复数、吞吐的中位绝对偏差占中位数的百分比、最大舍入误差 |
| `fft_impl, fft_type, fft_arch, pass1, pass2, clm, fft_per_s, fft_ms` | 实现编号、类型、架构、两级长度、缓存行倍数、独立变换次数/秒及目标毫秒数。编号 0 表示不指定实现 |

同步模式取用时中位数。持续模式保留吞吐最接近中位数的那次实际观测，避免拼接不同轮的计数与时间。推荐用奇数次重复。

### 比较两个 CPU 构建

用 [交错对照脚本](../../tools/bench/stage1/bench_cpu_stage1_pair.py) 分别启动两个构建，按 AB、BA 轮换顺序。需要 Python 3.11 或更高版本。每个程序旁保留配套的 `gwnum.dll`。输出目录须为新目录。

```powershell
python tools/bench/stage1/bench_cpu_stage1_pair.py --base .\baseline\ecm.exe --candidate .\build_local\cpu\bin\ecm.exe --pairs 7 --spec "exp=12511:32749,b1=1000000,threads=1:12,naf=10,mode=steady,time=0.4,warmup=512,repeat=1" --output data/experiments/cpu_stage1_pair
```

建议指定固定候选，避免两侧精测入围项不同。脚本检查 CPU 池、FFT 布局、工作量和采样条件，未配对时停止汇总。`inputs.json` 记录输入和程序指纹，`summary.json` 保留每对吞吐变化、中位数和绝对偏差中位数，后者以百分点计。每次原始日志和矩阵保留在独立子目录。

### 自动选型

1. B1 ≥ 50000 时，自动窗口 Edwards 和 torsion=1 的 m0 ladder 可复用记录。版本、库、点乘代码、CPU、实际 CPU 集合、线程数、曲线、B1 和算术指数均须匹配。余因子可复用完整梅森载体的测量。
2. 每线程至少预热 64 次、实测 1024 次，至少重复 3 次。只比较同组记录，优先精测，再优先持续模式和更长样本。窗口比较至少需要两个默认 FFT 对照。包含生产默认窗口时，收益须超过 2% 和双方 `mad_pct` 之和。
3. 指定 FFT 实现还要求与同窗口默认计划各测至少 5 次，点乘收益同时超过 3% 和双方 `mad_pct` 之和。只测一个窗口时须为生产默认窗口。独立 FFT 分数不参与生产选择。
4. 线程数由生产配置决定。手工窗口、断点编码和内存预算优先。未命中时按[默认规则](../architecture/NAF.md#cpu-gwnum-自动窗口)选窗。插件重新枚举允许的长度并核对实现布局。校验失败或 Edwards 需要减少线程、缩小窗口时，放弃指定布局，按默认计划重新预算。

[计时实现](../../src/cpu/gwnum/gwnum_curve.cpp) · [调优入口](../../src/cpu/gwnum/stage1_tune.h) · [矩阵和选型](../../src/cpu/gwnum/stage1_profile.h) · [回归测试](../../test/backend/cpu/test_cpu_stage1_tune.py)

## OpenCL Stage1

### PARAM3 私有阶梯

OpenCL 的 `param3` 和兼容入口 `cgbn` 在 m3 上共用 `[param3.opencl]`。先用 `batch=auto` 测量设备的批量曲线，再让生产 worker 读取同一份 `[shared] tune_file`。下例第一条自动扫描，第二条在指定批量逐一比较所有可用算子。首次编译、加载、预热、GCD 和保存时间均不参与评分。

```powershell
.\ecm.exe stage1 --hardware gpu --gpu-backend opencl --param m3 -d 1 -tune "param3,bits=224:378:506:521,batch=auto,policy=balanced,penalty=0.1,repeat=3" 5000
.\ecm.exe stage1 --hardware gpu --gpu-backend opencl -d 1 -tune "param3,bits=224:506,batch=1024:4096,wg=64:128,repeat=3" 5000
```

| 选项 | 含义 |
|---|---|
| `bits` | 实际模数位数，32 至 1018。默认 122、127、224、378、506、521、1018。也可用 `--bits` 指定单值，不与 `bits` 重复 |
| `batch` | 默认 `auto`。也可列出正整数批量，受设备和索引容量限制 |
| `policy`、`penalty`、`latency`、`find` | 本次调优摘要的[评分策略](#ntt-自动选批)、联合评分指数、相对延迟上限和 target 百分比。不会写入 worker 的配置 |
| `wg` | 工作组大小，默认比较 `0:64`。0 交给驱动，另可指定 1 至 1024。受设备和内核上限约束 |
| `repeat` | 每个候选完成一次预热后计时的次数，取 1 至 21 的奇数，默认 3 |
| `force` | 裸选项，强制重测指定范围。默认复用身份匹配且重复次数足够的记录 |
| 位置参数 B1 | 默认 2000，标量倍数取 Stage1 的 `lcm` 配置，命令行 `--lcm 1` 或 `--lcm 12` 可以覆盖。独立调优不读取工作队列，不写曲线存档或任务断点 |

自动扫描在 4096 条曲线上比较算子和工作组，固定最快组合后测量其余各档。完整矩阵包含 1、32、64、128、256、512、1024、2048、3072、4096、6144、8192、12288、16384、24576、32768、49152、65536 条。超过设备单次分配上限的自动档跳过。不同批量的最快算子可能不同，关键档可另用显式列表复核。

`bits`、`batch`、`wg` 的冒号列表按笛卡尔积测量。每个工作量完成后合并写入；中断后可用原命令续测。用 `--tune-file path.toml` 可指定本次调优的输出文件。生产使用时在全局或 worker 里选择对应的 `tune_file`。显式调优固定使用 PARAM3，不接受手动算子、`--local`、`--force-normalize` 或 NTT 专用搜索参数。

候选包括固定 CIOS 的两种加减范围、通用 FIOS、FIOS 搭配专用对称平方、便携 FIPS 和桌面 NVIDIA 的全 PTX FIPS、CIOS 配 PTX 平方、FIOS 配 PTX 平方。按[位宽与设备限制](STAGE1.md#opencl-param3-低位宽乘法)枚举。每组摘要的 `best` 只比较本次指定范围。

每条曲线每推进一个标量位计一次迭代。调优的 `iter_per_s` 和生产摘要的整批 IPS 等于曲线数 × 实际推进位数 × 10⁹ / `active_ns`。新曲线的推进位数等于标量位数减一，最高位已用于初始化。使用主机从提交到等待完成的累计时间，排除读回、输出和断点。调优按各次 `active_ns` 的中位数排名，`spread_pct` 是极差相对中位数的百分比，单样本省略。比较不同算法时应确认一次迭代的工作相同，NAF 列与二进制阶梯位不能直接等同。

表格前四列为 `length`（容器位数）、`max_exp`（最大模数位数）、`iter/s`（整批 IPS）和 `batch`（真实曲线数）。`reference_bits` 是实测位数。读取格式 1、2、3，新增测量后按格式 3 写出。格式 1 缺少主循环计时，需要重测。更新程序版本后需重新调优以匹配内核身份。

生产使用 [NTT 的四种策略和延迟上限](#ntt-自动选批)，沿用 `ntt_batch_*` 键。PARAM3 不使用 NTT 的 512 条上限、填充或运行时短测。设备、驱动、容器、标量倍数和内核须兼容。按 B1 比值选最近的一组，同一批量保留每步耗时最短的组合，主批只在不超过剩余曲线数的实测档位中选择。命中日志 `PARAM3 tune hit` 给出算子和参考计时，`stage1_param3_batch_selection` 给出选批理由。缺失或损坏的表按注册表回退。手动指定算子、工作组、LDS 或规范化策略时使用请求的整批和算子。

- 默认 `target` 无延迟上限时，若仅有一个小于任务的可用档位，维持整批。无上限的 `throughput` 和 `balanced` 仅剩单路样本时也整批运行，避免逐条串行。无可用数据且启用延迟上限时，自动选批回退到 1。
- 对未测过的尾批组合，无延迟上限的 `target`、`throughput` 和 `balanced`（β 小于 1）会比较最后一个完整批次与余数分开或合并的成本。要求有单路基准，主批与合并数量的上邻档用同一内核，估时用到的各行至少热测 3 次，极差不超过中位数的 10%。合并后按真实数量计算，日志标记 `source=estimate reason=merge_tail`，另列 `base_batch` 和 `upper_batch`，估值不写回矩阵。[估时公式](../architecture/OPENCL.md#不规则尾批)
- 条件不满足或合并评分未提高时，重复选中批量，余数重新选型。没有匹配记录的尾批沿用当前内核并重新估计切片步数。合并可能延长首批等待。关注每步延迟时可选 `latency` 或设置倍数上限，两者都关闭估算合并。已恢复的活动批次保持原宽度。整个任务完成后统一发布，延迟倍数无法保证端到端交付时间。

若生产长期集中在少数批量，可在同一份表上追加显式网格，例如 `-tune "param3,bits=224,batch=12288:24576,wg=0:64,repeat=3,policy=balanced" 2000`。这样会在指定的两档比较全部适用算子。工作组的优先次序可能随批量变化，建议再用生产标量复核。[高分档实测](../performance/STAGE1.md#高分档的工作组复测)

[矩阵结构与验证](../architecture/OPENCL.md#param3-调优矩阵) · [4060 Laptop 实测](../performance/STAGE1.md#opencl-param3-算子调优)

### NTT

```powershell
.\ecm.exe stage1 --gpu-backend opencl --param e -d 0 -tune "ntt,type=1:20,exp=5003,naf=6,batch=1-4,time=0.25,repeat=1:3" 128
.\ecm.exe stage1 --gpu-backend opencl -d 0 -tune "pm1,exp=400381,batch=1-4,time=0.25,repeat=1:3" 500
```

OpenCL 调优使用生产的设备端模乘和曲线迭代。Edwards 按 B1 从最高位向最低位抽取 NAF 列。PRPLL 与 CUDA 共用按加点密度选取代表块的规则，以及相同的校准点和初始坐标。每个候选先完整运行一块以预热驱动和内核，之后用探测组确定每个计时组需重放的完整块数。每组从恢复后的状态开始，计时覆盖设备主循环，包括等待后续内核提交的间隔。初始化、字典上传、预热、状态恢复和结果检查在计时区间外。显式 ECM 调优和单任务 P−1 调优用同一条 OpenCL 队列上的两个设备标记计时。生产启动时的短调优与跨独立队列的 P−1 批量使用主机时钟计至设备完成。 [测量和候选生成](../../src/opencl/stage1/ntt/tune.cpp) · [共享 NAF 采样](../../src/common/stage1/ntt/naf_tune.h)

候选包括变换类型、长度、tile、工作组、radix-4、Goldilocks 乘法、打包与进位、宽乘积成组提交、常驻点内核、Edwards 倍点融合和 radix-5 布局。Type 0 的短变换优先尝试完整 tile，调优可在固定长度下尝试较窄的 digit 来保留频域倍点的系数余量。PRPLL 比较合法的 FFT 配方。类型 71 和 74 的单曲线 2XY Edwards 都比较规范坐标与原生字常驻。类型 71 的频域倍点可批量变换独立坐标，并在随后的加点中复用频谱暂存区。类型 74 原生路径为每个已验证切片保留设备备份，复用倍点中 X、Y 的前向频谱，并按配方批量提交不同坐标的 FFT、尾端运算和进位。`--ntt-diagnostics` 中的 `ntt_prpll_batch_middle`、`ntt_prpll_batch_width`、`ntt_prpll_batch_tail`、`ntt_prpll_batch_carry` 分别报告实际启用的阶段。有些配方只启用其中一部分，例如 PFA FFT 的尾端仍逐坐标提交。规范坐标候选也适用于原生布局或暂存显存不足的任务。 [生产点路径](../../src/opencl/stage1/ntt/point.cpp) · [原生 PRPLL 点运算](../../src/opencl/stage1/ntt/point_prpll.cpp)

P−1 Type 12 的 M61 将奇偶系数打包为半长变换。自动调优包含 9 层和 11 层 tile。在 NVIDIA 上，自动配置对单平面 16384 和 131072 点分别优先采用 12 层和 11 层 tile，所选尺寸受设备本地内存限制。 [Type 12 固定形状测量](../performance/STAGE1.md#p1-type-12-热态平方)

`[shared] tune_file` 保存独立的 `[ntt.opencl]` 表。桌面与 Android OpenCL 共用该表的 `format = 1` 和解析器。与 `[ntt].matrix` 一样，`matrix` 首行是列名，后续每行是一条计划的测量记录。同名列沿用相同含义，例如 `reference_bits`、`b1`、`length`、`bpw`、`naf_window`、`batch`、`repeats` 和 `iter_per_s`。变换长度直接写整数点数。 [持久化及生产选型](../../src/opencl/stage1/ntt/tune.cpp)

OpenCL 的 `device_key` 由 OpenCL 厂商 ID、设备型号和计算单元数生成。同型号的机器可以共用调优记录，程序升级、驱动版本和机器可用内存的变化也允许复用。生产按当前设备重新枚举可运行的计划，再匹配精确指数、B1、窗口、批量和计划，并检查当前内存预算。`--ntt-diagnostics` 可查看命中。切换到设备型号键后，原来使用旧指纹的档案仍可读取，首次生成可复用的型号记录需要重新调优。

矩阵的 `chain` 区分 Edwards NAF、Montgomery ladder 和 P−1。行内保留工作组大小、融合选项、计划变体、测量组的目标时间和实测占用字节数。`reference_bits` 是实测指数。没有缓存时，ECM 可在启动前测量合法算术类型。设 `[stage2] tune_runtime_enabled = false` 保留只读复用。P−1 缺少适用样本时逐条运行。`[ntt.opencl]` 可与同一文件中的 CUDA 和 CPU 调优数据共存。

## NTT 自动选批

生产默认沿用 `target`。希望保留大部分吞吐并缩短等待时间时，可以先试 `balanced`，再按实际批量和输出调整指数。以下设置适用于 CUDA、OpenCL 的 Stage1 NTT 曲线和 P−1 任务，也适用于 OpenCL PARAM3，三个键都能在 `[worker.N]` 覆盖。

```toml
[stage1]
hardware = "gpu"
ntt_batch_policy = "balanced"
ntt_batch_penalty = 0.1
ntt_batch_max_latency_factor = 1.5
```

设批量为 C，P 为这 C 路合计的主循环 iter/s，P₁ 为单路的可用吞吐。整批同时前进一步约需 C/P 秒。先按设备、算术、布局、任务和内存预算筛选，再比较同批量可用的配方。

| `ntt_batch_policy` | 选择方法 |
|---|---|
| `target` | 使用 `ntt_batch_target_percent`，默认 95。生产保留对应后端的整批优先规则，拆批时取达标的最小档 |
| `throughput` | 最大化 P。并列时取较小批量 |
| `balanced` | 最大化 P / C^β。β 取 `ntt_batch_penalty`，范围 0–1，默认 0.1。批量翻倍需增加约 7.18% 的吞吐才划算 |
| `latency` | 最小化 C/P。并列时取吞吐更高的批量 |

β 取 0 和 1 分别对应最高吞吐和最低延迟。四种策略都可以加延迟上限。`ntt_batch_max_latency_factor = 0` 关闭限制，启用时须至少为 1。先剔除 C × P₁ / P 超出上限的批次，再在剩余候选中执行策略。恰好达到上限仍可选。没有单路记录时，启用上限会回退到 1，原因是 `missing_single`。关闭上限时评分不依赖 P₁。没有可用记录时遵循后端原有短测或默认批量规则。

### 调优与复用

```text
ecm --param e -tune "ntt,type=1,exp=8191,naf=6,batch=1-16,policy=balanced,penalty=0.1,latency=1.5" 5000
ecm -tune "pm1,length=256,batch=1-8,policy=latency" 5000
```

- `policy`、`penalty`、`latency` 仅覆盖本次调优。单写 `penalty` 会选择 `balanced`，单写 `latency` 会沿用当前策略并设置倍数上限。`policy=latency` 则直接按每步用时排序。
- `find=N` 保留吞吐门槛搜索。与联合评分一起使用时，门槛只影响原搜索及对照档，最终推荐仍按策略和上限选。OpenCL 从已测批次报告门槛档。建议包含批量 1。CUDA 的常规 NTT 搜索即使指定批量区间也可能只采样部分档位。需要逐档比较时，加 `--tune-exhaustive` 并用 `batch=1-128` 等区间限制成本。
- CUDA 在新策略调优时保留精测档位的搜索记录，包括未达标的邻档。旧表可直接读取，调权会重新比较现有记录。不同 NAF、类型或长度的调优摘要只代表各自的候选集。
- 生产使用当前可行的候选。启用上限时，尾批无法补齐就按剩余数量重新选择。预算不足重试时退回单路。恢复检查点时先完成已经保留的批次，后续工作再应用新策略。固定卷积、窗口或长度会缩小候选集。短测、跨指数或跨 B1 复用都会影响排名，尤其是单路样本。正式选型建议在 GPU 稳定负载下增加组时长和重复数。这里的延迟上限约束实测主循环估计值，无法保证整条曲线、排队、检查点或文件发布的耗时。

### 自适应搜索和测量稳定性

希望用少量测量寻找折中批量时，先省略 `batch`，用 `ntt_max_batch` 限定上界。建议包含单路，精测至少 3 组，例如 `repeat=1:3`。原有 `target` 且未设置延迟上限时保留原搜索。

- CUDA 和 OpenCL 对稀疏候选先检查相邻实测点是否分处延迟上限两侧，在这些区间补测中点。允许可行区间不连续。再检查评分接近当前最佳值的宽区间和最佳档附近。这里用当前最佳评分的 95% 判断接近程度，只影响补测顺序和范围。若间距至少为 16 且至少一端满足上限并接近最佳分，会检查靠近中点的 8 的倍数。若两端均满足上限并接近最佳分且间距达到较小档的四分之一，也会考虑补测。每个子问题最多额外尝试 12 个批量。一个批量可以比较多个配方，组数会更多。
- CUDA 常规 NTT 和 CRT、OpenCL、P−1 在各自的搜索范围内补点。新策略的 CUDA 常规 NTT 和 CRT 命中搜索缓存后仍可补测。OpenCL 和 P−1 指定了逐档范围时沿用逐档扫描。指定 `--tune-exhaustive` 可用于核对稀疏搜索遗漏的候选。生产读取现有数据时不会因此启动逐档扫描。
- 复用时区分获选速率的测量来源和已经做过哪些测量。CUDA 的同配方精测优先于粗测。OpenCL 同批量的多组记录优先于单组记录。一次快于精测的粗测不会仅凭速率覆盖同配方精测。
- 对 CUDA 常规 NTT、CRT、P−1 和 OpenCL 的新策略精测，至少 2 组时复测单路基准。其他档位相对标准差超过 5% 时也触发复测。OpenCL 在首轮扫描后复测单路，以覆盖设备刚开始运行时的状态变化。每次复测最多增加两轮，按三轮吞吐中位数保留整轮数据，计时预算用尽或收到停止请求时不再开启下一轮。显式单组仍按单组执行。CUDA Edwards PRPLL 使用自身的计时流程。
- `confidence` 描述样本稳定性。它是经验标记，不能解释为置信区间或达标概率。即使同一轮样本很集中，设备频率变化、其他进程负载和太短的测量窗口仍可能影响排名。延迟接近上限时，建议检查单路基准，延长 `time`、增加 `repeat` 后再比较。

### 阅读选型输出

CUDA 调优看 `stage1_ntt_recommendation`，OpenCL 调优看 `stage1_opencl_ntt_best` 的 `selected_batch`。生产看 `stage1_ntt_batch_selection` 或 `pm1_stage1_batch`。原来的 `Best`、`target_batch`、`95%` 等仍可用来对照。GUI v2 的 worker 日志详情显示本次选择依据。

| 字段 | 含义 |
|---|---|
| `iter_per_s`、`peak_pct` | 推荐档总吞吐及其占本组延迟过滤前峰值的百分比 |
| `step_us`、`latency_factor` | 整批每步微秒数及其相对单路的倍数。没有单路基准时倍数为 `na` |
| `effective_lanes`、`efficiency_pct` | 等效并行数 P/P₁ 和并行效率 100 × P/(C × P₁)。允许超过 100%，可据此检查单路基准和计时波动 |
| `score`、`rejected`、`reason` | 联合评分、被上限过滤的档位数和最终选择原因。只显示适用的字段 |
| `groups`、`rel_sd_pct`、`run_spread_pct` | 获选轮的计时组数、组耗时标准差相对计时基准的百分比、跨轮吞吐极差相对中位数的百分比。单路参照使用 `single_` 前缀 |
| `confidence` | `single` 为单组，`unknown` 为缺少离散度，`noisy` 为相对标准差超过 5% 或已知跨轮极差超过 10%。其余 2 组为 `limited`，至少 3 组为 `stable` |

稳定性字段取决于可用的测量记录。现有 CUDA 精测历史保留组内标准差，精简的生产表省略相关明细。OpenCL 格式 1 只保留组数，缓存复用时不能还原离散度。跨轮极差只在本次测量中可见。

例如单路 1,000 iter/s、512 路合计 300,000 iter/s，相当于 300 路理想并行，效率 58.59%，每步约 1,707 微秒，延迟为单路的 1.707 倍。上限 1.5 会过滤这一档。此处为算例。

[选批实现](../../src/common/stage1/ntt/batch_policy.h) · [拆批、尾批与恢复](STAGE1.md#任务曲线数与设备批量)

## CUDA Stage1

## 配置入口

- 日常运行设定资源预算。用 `ntt_max_batch` 限制并行量，P−1 可用 `ntt_max_batch_pm1` 单独覆盖。`ntt_batch_target_percent` 定义达标吞吐比例，`ntt_memory_mib` 限制显存。多 GPU 可在 `[worker.N]` 分别设置。
- 复现实验时固定约束。ECM 可用 `ntt_convolution` 限定卷积，P−1 可用 `ntt_type_pm1` 固定生产后端。`ntt_length` 以点计，`ntt_bits_per_word` 在线性卷积中指定 digit 位宽，在加权卷积中限制最大 digit 位宽。长度和位宽均须通过各后端对当前指数的检查。
- CUDA Edwards 的 CRT 类型和自动选择条件见 [Edwards CRT](../architecture/NTT.md#edwards-stage1-的-crt-后端)。
- 比较内核布局时，`ntt_profile=0` 允许自动选型。`1` 和 `2` 分别采用至多 12 层和 10 层的 tile 默认值。显式 `ntt_tile`、`ntt_outer_radix_limit`、`ntt_window_bits` 和 `ntt_warp_tail` 可固定对应维度。tile 和 outer 按 radix-2 层数计，窗口按每次 Graph 的迭代位数计。
- `[shared] tune_file` 指向实测缓存。通过 `-tune` 生成结果，生产按设备、任务、约束和预算复用。选择结果从日志核对，完整分派值可用 `--ntt-diagnostics` 查看。

调优文件支持以 `#` 开头的独立注释行，含行首缩进。重写会保留文件开头、表内和文件末尾的注释。表被合并或移除后，无法放回原表的注释放在文件末尾。

多个 worker 可共用 `[shared] tune_file`。读者打开一次并读取完整快照。写者最多等待 5 秒，取得同路径的发布锁后重读、合并并原子替换文件。GPU Stage2 在锁外完成校准，分次合并本轮新增的样本和统计量。Windows 上替换文件遇到暂时占用时最多重试 500 毫秒。运行时观测写入失败会记录警告，已经完成的曲线结果仍然有效。[共享调优文件接口](../../src/io/tune_file.h)

ECM 和 P−1 读取同一份 Stage1 配置。候选先按显式长度、位宽和布局约束筛选。固定 profile 补齐未指定的布局，当前设备和任务再检查候选的算术与显存条件。P−1 Graph 设置至多为 4，并应用 P−1 的批量上限。[布局与 Graph 规则](../../src/cuda/stage1/ntt/profiles.h)

调优重跑按实际分派匹配记录，包括卷积、点数、digit 位宽、前后向分解、tile、outer、Graph、warp 尾和内部融合。生产可把适用于当前指数的历史记录用作布局和批量参考。P−1 同批任务的 digit 位宽随各自指数计算。 [选型与记录匹配](../../src/cuda/stage1/ntt/selection.cpp)

后续设计见 [Stage1 NTT 配置评审](../web/stage1-ntt-config-review.html)。

## Edwards CRT 调优

```powershell
.\build_local\cuda\bin\ecm.exe --param e -d 1 -tune 'ntt,type=13,exp=9689,naf=6,batch=1-16,time=1,repeat=2:4' 256
.\build_local\cuda\bin\ecm.exe --param e -d 1 -tune 'ntt,type=20,exp=19937,naf=6,batch=16,time=1,repeat=2:4' 256
.\build_local\cuda\bin\ecm.exe --param e -d 1 -tune 'ntt,type=21,exp=6653,naf=6,batch=128,time=1,repeat=2:4' 256
```

`type=13`、`type=20` 将命令限定到对应 CRT 后端。给定 `exp` 时比较能覆盖所给指数范围的长度，指定单一指数可生成生产直接复用的记录。也可用 `length` 搜索对应长度的代表指数。设置 `ntt_length` 可进一步固定形状。显式 `batch` 在精调阶段测量范围内每个整数批量，省略时测量倍增批量和容量端点。 [CRT 命令入口](../../src/cuda/stage1/ntt/tune.cpp#L1859) · [CRT 测量](../../src/cuda/stage1/ntt/tune_curves.cpp#L1538)

`type=13:20` 同时调优两种 CRT。ECM 的类型列表用冒号分隔，可用编号见[后端支持矩阵](../architecture/NTT.md#后端支持矩阵)。显式列表覆盖本次命令的 `ntt_convolution` 选择，长度、digit 位宽和内存约束继续参与候选筛选。省略 `type` 时沿用配置。`auto` 默认合并 type0、1、13、20 和满足融合门槛的 type21，宽档使用 FFT3161。混合网格按 `max_exp` 升序调优，`stage1_ntt_entry` 报告类型、长度、表项上限和代表指数。 [候选生成与顺序](../../src/cuda/stage1/ntt/tune_curves.cpp)

对同一长度 $L$，type21 仅在 $p_{20,\mathrm{fused}}(L)<p\le p_{21,\mathrm{fused}}(L)$ 时参加调优。两端都应用配置的 `ntt_bits_per_word`。256 点的默认区间为 6639–6676 bit。区间搜索取落在请求范围内的最高合格指数。即使只写 `type=21,length=256`，也会在同一指数测量 type20 的最短合法方案和首个合法融合长度，后者可超出命令的 `length` 扫描范围。配置的 `ntt_length` 仍同时限制双方。`stage1_ntt_crt21_compare` 报告各自最快的方案，同吞吐时取 type20。 [容量表](../architecture/NTT.md#crt-长度与最大指数) · [候选门槛与对照](../../src/cuda/stage1/ntt/tune_curves.cpp)

同一长度可以有多个 `max_exp`。type20 按连续上界选代表指数。以 768 点为例，普通乘积、三频谱加点、四路倍点融合的上限分别是 20058、19674、19290。记录取启用功能中最低的上限。M18959 的实测 `bpw=25`，三频谱加点配分离倍点时可复用到 19674，配四路融合时到 19290。若配置 `ntt_bits_per_word=25`，两者都降至 19200。`bpw` 是可省略的测量信息，执行时重新计算。 [各长度容量表](../architecture/NTT.md#crt-长度与最大指数)

省略 `naf` 时，CRT 对每个长度和代表指数粗测 w6、w8、w10、w12，沿用最小批量、内部批量和容量端点的少量测量，使用 `repeat=A:B` 中的 `A` 组。按实测通过的最大批量分档，每档选窗口最大的 NAF，各档分别进入精调。未入选窗口只保存用于续跑和选型的代表批量粗测记录。显式 `naf` 范围或 `--tune-exhaustive` 精调所有可运行的窗口。

CRT 批量扫描默认采用合法的四路融合，精测使用 `repeat=A:B` 中的 `B` 组。随后在峰值批量复用 Goldilocks 的 Graph 扫描。自动模式以 16 为基线，比较 0、8、32，视结果加测 4 或 64。固定 `ntt_window_bits` 或 `ntt_profile` 时使用对应配置。显式 `find=N` 复用二分搜索，补测批量以找到超过峰值 N% 的较小档位。省略 `find` 时从实测档位选 95% 档。 [Graph 与批量搜索](../../src/cuda/stage1/ntt/tune_curves.cpp)

type13 和 type20 在最小、最大、峰值和 `find` 命中档比较分离路径，type21 只测四路融合。角色重合时只比较一次。每轮用与 Goldilocks 相同的结果表输出 `Single` 或 `Min`、`Max`、`Best` 和目标百分比。历史库为每个角色批量记录本轮赢家，复跑可直接复用。生产表再按下文的指数区间合并选优。每次精测内部仍试跑短块，以确定正式回放量。 [批量结果与发布](../../src/cuda/stage1/ntt/tune_curves.cpp) · [短块试跑](../../src/cuda/stage1/ntt/crt_edwards.cu)

type20 在已选批量上联合比较加点、倍点和提交方式。`stage1_ntt_crt_joint` 报告三个维度各自的选项数。三频谱界内比较三、四频谱，四路倍点界外还可比较 `CRT_DOUBLE_SHARED`。两条曲线起比较单流、逐窗同步双流和异步双流。每个批量先测最多 12 个合法组合，复用已测基线，预算不足时跳过对应组合。

开启 Graph 时，调优再为每种流模式的最佳组合测试一次 [`CRT_SIGNED_GRAPH`](../performance/TUNE_NTT_uses.md#crt_signed_graph)。窗口 2～6 测整列重放，7～12 测分段重放。单流最多增加 1 个候选，双流可用时最多增加 3 个。非零列 Graph 吞吐比该批量最快的直接提交方案高出 2% 以上才选用。

两张表的 `vs Base` 各有基准。联合扫描表对比 `stage1_ntt_use_scan` 的初始吞吐。Graph 表对比最快的直接提交方案，标题 `stage1_ntt_crt_graph` 标明其名称和吞吐。`3spec+parts+async` 表示三频谱、分段重放和异步双流。

若四频谱各行均显示 `skipped` 并提示批量超出内存预算，三频谱候选仍可正常竞争。要单独比较两种布局，可降低测试批量，或在资源允许时检查并调整 `stage1_gpu_memory_mib`。双流按曲线分组，整批字典仍需同时驻留。

查看 `--ntt-diagnostics` 的 `uses` 确认实际组合。旧 type20 行未写 `EDWARDS_MIXED_3` 时沿用四频谱。要为大批量重新选型，可用 `-tune ntt,type=20,exp=19937,naf=6,batch=256,time=1,repeat=2:3 1024`，并在配置中固定 `ntt_length=1024`。 [调优项](../performance/TUNE_NTT_uses.md#crt_dual_stream) · [实测](../performance/STAGE1_MERSENNE_NTT.md#type20-大批量主循环)

#### Edwards 同批量记录如何选优

生产只需 `[shared] tune_file`。CUDA Edwards 的 Goldilocks（type0、1）和 CRT（type13、20、21） 会把 NAF 调优历史单独保存在该文件旁的 `cache/tune/`。其他后端、完整曲线观测和 Stage2 沿用各自的记录方式。

| 默认文件 | 用途 |
| --- | --- |
| `tune.toml` | 生产选窗、拆批和执行。保存指数区间、配方、吞吐、显存、测量来源及版本 |
| `cache/tune/tune.history.toml` | 调优续测和重新选优。保留候选、计时、搜索范围和批量角色。`history_candidate=1` 表示该测量未获本轮角色 |
| `cache/tune/tune.toml.legacy` | 首次迁移前的原文件副本，只创建一次 |

例如把 `tune_file` 设为 `profiles/tune-4060lp.toml` 后，历史库为 `profiles/cache/tune/tune-4060lp.history.toml`。多卡配置可用 `--tune-file` 明确指定要整理的文件。Stage1 的 `--tune-file` 相对当前工作目录解析。`--config` 的相对路径按程序目录解析。两者不同时建议传入配置文件的绝对路径。

```powershell
.\ecm.exe stage1 --config .\ecm.toml --tune-file .\profiles\tune-4060lp.toml -tune ntt,reselect
```

1. 正常运行可直接读取旧表。首次调优上述 Edwards 后端时自动迁移。只做迁移或按已有结果重新选优，运行 `ecm.exe stage1 --config ecm.toml -tune ntt,reselect`。该命令处理文件内所有设备，无需重新计时。只有 GPU 生产记录时也能精简条件。
2. 继续调优时沿用原命令。加 `,force` 可冷测。历史库按实测指数、B1 和采样条件检查能否复用，同一候选的重复测量会合并。`reselect` 对有历史记录的组重建生产决策，只比较历史库内的搜索结果和短测记录。发布先写历史库，再原子替换生产文件。两次写入之间中断可用 `reselect` 重建 Edwards 决策。
3. 部署时只复制生产文件。需要在另一台机器继续调优时一并复制对应历史库。生产文件丢失时，`reselect` 只能恢复历史库覆盖的 Edwards 部分。0.91.0 及更早的程序不能读取格式 30。需要回退时，先保存原始生产文件和历史库。

**发布规则**

按设备、NTT 类型、NTT 长度、批量和 NAF 窗口分组。`reference_bits` 和 `b1` 仅说明测量来源。每组先看精测或粗测（`quality`），再看吞吐。`origin` 区分自动搜索、固定 Graph 和运行时短测。

- 多条更优记录合起来覆盖某条记录的整个区间时，可以合并。四频谱不能淘汰三频谱。显式锁定 Graph 的记录需要相同步数的替代项。旧短测没有锁定标记，记录中的步数只代表当时的选型。例如自动选优合并掉 Graph 16 后再固定 16，程序会按该限制重新选型或走默认路径。短测间保留不同倍点路径，供运行时判断是否还需补测。
- `min_exp` 和 `max_exp` 是包含端点的连续算术范围。type13 下限为 32，加权卷积下限至少为变换长度。Goldilocks 加权卷积分开比较四路、双路及普通乘积区间，线性卷积按 digit 位宽分别比较。Goldilocks 还保留占用更少 NTT 或 NAF 显存的备选。type20 双路共享和 type21 融合窗口从同长度 type20 四路融合上限的下一位开始。旧表缺少下限时按配方推导。
- 生产在区间内按吞吐检查当前计划、Graph、位宽和实际显存。固定批量只比较该批量。队列可以选较小批量，再按吞吐阈值拆批。无匹配窗口时默认用 6。

以 type20 的 768 点、128 条曲线、窗口 12 为例，下表采用自动位宽。区间可以重叠，M17669 不能使用双路共享，M19937 只能使用表中的四频谱路径。

| 配方 | `min_exp` | `max_exp` |
| --- | ---: | ---: |
| 三频谱、四路融合 | 768 | 19290 |
| 三频谱、分离倍点 | 768 | 19674 |
| 三频谱、双路共享 | 19291 | 19674 |
| 四频谱、分离倍点 | 768 | 20058 |

[生产表与历史库](../../src/cuda/stage1/ntt/edwards_tune_store.h) · [算术界](../../include/ecm/stage1/edwards_crt_sizes.h)

**运行时补测。** 启用 `[stage2] tune_runtime_enabled` 后，type13 和 type20 缺少匹配记录时短测最短合法长度的分离与四路融合，必要时加测首个更长的融合长度。type20 的缓存赢家为分离倍点时，若同长度四路融合合法且缺少记录，沿用其 Graph 和调度配置补测。type21 只在符合门槛时与最快的 type20 比较，缺失的 type20 对照形状会补测。为避免重复测量，可以继续检查低速候选是否已覆盖这些形状。恢复时使用检查点编码的 NAF。

**核对日志。** 开启 `--ntt-diagnostics` 后，同类型有多条候选且命中缓存时，`stage1_ntt_crt_cache` 显示初筛条数 `candidates`、实际准入检查数 `checked` 和缓存赢家的测量来源。`iter_per_s` 来自历史测量。最终执行方案看 `stage1_ntt_selection`、`dataflow` 和 `uses`。[选型与记录匹配](../../src/cuda/stage1/ntt/selection.cpp)

<a id="pm1-stage1-tune"></a>

## P−1 Stage1

`ecm_cuda -tune "pm1,length=2560,batch=1-4,time=1,repeat=2:5" 4096` 实测 P−1 的 NTT，将结果写入共享 `tune_file` 的 `[pm1.stage1]` 矩阵。也可写 `pm1,ntt`。支持下文的 `exp`、`length`、`batch`、`time`、`repeat`、`find` 和 `force`。省略 B1 时取 128。显式批量范围测试其中的每个批量，自动搜索先测试按倍数递增的批量及显存上限，`find` 在已测峰值附近补测较小批量。

[P−1 支持矩阵](../architecture/NTT.md#后端支持矩阵)列出可用类型。CUDA 调优会按任务条件筛选 Goldilocks、CRT 和 PRPLL。OpenCL 的 P−1 自动列表不含 20、21。CUDA 单指数初筛时，每个类型和长度组合先保留最快的有效计划。未显式列出类型时，取前 20% 向上取整，至少保留两项，若不足两项则全部保留。显式列出类型时保留全部有效组合。[初筛实现](../../src/cuda/stage1/ntt/tune_pm1.cpp#L1295)

使用 `pm1,type=71`、`pm1,type=74` 或将 `ntt_type_pm1` 设置为相应的 PRPLL 类型，可将搜索限定在该后端。PRPLL 各批量分别实测 Graph 和 L2，显式长度、位宽和 Graph 设置继续限制选型。自动搜索从默认批量 1 开始时，type 74 连续测试到 6，再测 8 和更大的批量。type 71 测 1、2、3、4、6、8 后继续扩展。显存限制、吞吐回落和配置上限可让自动搜索提前结束。

复测按设备、类型、参考指数、长度、B1 和显式 Graph 约束查表。各批量沿用自己的 FFT 与编译参数，再实测 Graph 和 L2。缺少配方的批量借用最近一档，距离相同时取较小的一档。日志 `pm1_stage1_recipe` 中的 `source_batch` 给出来源。借用的只是编译配置，吞吐由当次测量决定。缓存配方所有候选均失败时，若初筛配方不同，会再试初筛配方。`force` 重新扫描编译参数。

只指定 PRPLL 长度时，调优使用接近 22 位每字的代表指数，并受指数上限约束。例如 `length=384K` 的代表指数是 8,650,751。测量实际任务时可用 `exp` 指定指数，并在配置中用 `ntt_length` 固定长度。

```powershell
.\build_local\cuda\bin\ecm.exe -tune 'pm1,type=74,exp=19590839,batch=1-6,time=2,repeat=2:5' 3000000
```

CUDA type 74 的 `graph_bits` 限制一次 Graph 提交的位数。同一个 Gerbicz 子块内，相邻 Graph 可以直接沿用融合进位输出。子块长度由完整指数的位数决定，最多 256 位。B1 越小，子块通常越短。单个 Graph 就能覆盖的子块、直接提交和 B1 扩展没有跨 Graph 收益。

调优按请求的指数和 B1 计算子块长度，每个计时组独立收尾。CUDA PRPLL 在同一个指数和 B1 下，按窗口位数与任务序号复用 GMP 参考余数。每个候选仍单独读回并比较完整余数。参考余数最多占用 64 MiB 主机内存，超过缓存容量的任务现场计算。

CUDA P−1 调优先用 8 位估算每组步数。取前 3 组的时长中位数，若请求不足 3 组则取全部。低于目标时长的 90% 时，按中位数重新估算步数，丢弃这一批短样本，最多再校准两次。正式采样的各路和各组使用相同步数。校准不计入 `repeat`，实际时长以 `median_ms` 为准。`iter_per_s` 只覆盖迭代，不含 Gerbicz 校验、存档和 GCD。旧配方仍可使用。希望按新路径选择批量时，用生产指数和 B1 复测，比较各档的 `iter_per_s` 与生产日志 `pm1_stage1_progress` 的 `throughput`。生产行中的 `iter_per_s` 表示当前任务的速度，详见[并行进度](GUI_V2.md#pm1-progress)。[19.5M 实测与占用评估](../performance/STAGE1_MERSENNE_NTT.md#pm1-195m)

首次调优或使用 `force` 时，入围形状先比较 Graph 和 L2，再在达到吞吐目标的最小批量上以 `prpll_use_scan` 逐组测试 `-use` 候选。每行显示候选名、吞吐、设备采样时间和实际编译值。`load0` 到 `load5` 改动 `LOADS` 的 FFT 主数据位，`store0` 到 `store3` 改动 `STORES` 的 FFT 主数据位。三角表按十进制位扫描。P−1 融合进位的中转读写联合扫描 `0/0`、`1/1`、`4/2`。每组固定其他编译值和 Graph、L2，`prpll_use_best` 显示获选值和传给下一组的完整配方。最后复测 Graph 和 L2。若编译配方改进，还用该配方复测其他已采样批量，各档保留更快的测量。相同配方沿用本轮测量，标记 `reused`。构建或算术核验失败的候选标记 `skipped`。

Edwards 和 P−1 都比较 `FAST_BARRIER`、`TAIL_TRIGS31/61`、`TABMUL_CHAIN31`、`CMUL61WHERE` 的三个表位、`MODM31`、`UNROLL_W/H`、`ZEROHACK_W/H` 和 `L1CUDA`。宽度或高度为 256 点时比较对应的 `256RADIX8_W/H`。原地布局 `INPLACE=1–3`、`TILE32/64` 和单流 `TAIL_KERNELS=0–3` 在当前形状上实测，取消共享内存填充的方向另测 `LDSSWIZ_W/H`。FFT323161 加测 `TAIL_TRIGS32` 和 `TABMUL_CHAIN32`。P−1 使用融合进位时还比较 `NTT_WEIGHT_TABLE=0–2` 和 `WMUL=1,2,4`，只接受实际能够运行的配置。旧配方的 `NTT_WEIGHT_TABLE=3` 按 2 执行。

寄存器扫描从获选内核映像读取 CUDA 的实际占用率和资源限制，为活跃的 `REGMI*`、`REGMO*`、`REGTS*` 和融合进位 `REGCF*` 生成默认值、附近的每 SM 工作组下限和寄存器数上限。每个取值用完整的 Edwards 列或 P−1 指数位核对余数和计时。当前计划执行器使用单流和原地变换，`MULTI_Q`、`PDL`、独立尾部队列 `TAIL_KERNELS=11/13` 和 `INPLACE=0` 仍需相应的回放支持。

`LOADS` 从个位到万位依次编码 FFT 主数据、进位中转、频繁复用的三角表、少量复用的三角表和仅使用一次的三角表。`STORES` 的个位和十位分别编码 FFT 主数据和进位中转。以 `LOADS=30040` 为例，`load0` 到 `load5` 编译为 `30040` 到 `30045`，保留三角表和进位中转的设置。Edwards 的零列组可以在组内融合进位，进位中转读写的专用扫描轴目前用于 P−1。 [PRPLL 编码](../../third_party/prpll/src/cl/base.cl#L907)

`[pm1.stage1]` 保存可重建的 `fft` 和 `prpll_uses` 配方。`prpll_build_kernel` 标识本次测量指数的缓存产物。多任务 PRPLL 记录支持旧格式 27 和按型号发布的格式 30，`ntt_type` 使用整数。省略 `ntt_type_pm1` 时，按[任务指数与可用测量](../architecture/NTT.md#配置与调优)选择。PRPLL 以各批量最接近当前指数的兼容测量估算吞吐，再按[自动选批策略](#ntt-自动选批)选择并行宽度。固定长度的测量可跨参考指数复用，逐任务检查调优记录的容量、FFT 配方和显存，生成各自的权重与调用序列。缓存默认为 `cache/kernel/prpll-plans`，可用 `ECM_PRPLL_KERNEL_CACHE_DIR` 指定编译缓存。 [选型与日志](../../src/cuda/stage1/ntt/selection.cpp)

### 采样和生产选型

P−1 的 `exp` 可取 32–260,046,848，`length` 可取至 8,388,608 点。超过 20,971,520 位或 1,048,576 点时只使用 [PRPLL 71 和 74](STAGE1.md)。例如 `ecm -tune "pm1,type=71,exp=150000083,batch=1"` 按目标指数调优。要测试指定长度，可改用 `pm1,type=74,length=3072K,batch=1`。按长度生成的 PRPLL 样本约为每点 22 位，实际任务仍按目标指数检查形状和数值界。PRP 可复用符合条件的 P−1 记录。

加权 Goldilocks 的 262,144、327,680、393,216、524,288、655,360、786,432 和 1,048,576 点分别覆盖至 5,767,168、7,208,960、8,650,752、11,534,336、13,762,560、16,515,072 和 20,971,520 位。327,680 和 655,360 点是 P−1 专用的五平面卷积，在 RTX 4060 Laptop 上默认选型分别优先用于 5,767,169–7,208,960 和 11,534,337–13,762,560 位。可用 `-tune "pm1,length=327680-1048576,batch=1-4"` 比较大长度，或通过 `ntt_length` 固定。每种后端按各自的容量和保护约束筛选。[Goldilocks 长度表](../../include/ecm/stage1/ntt_sizes.h)

393,216 和 786,432 点的默认形状使用 tile10，将打包与首趟 outer 合并，并将三平面点乘与逆向 tile 合并。调优会和 tile12 对照。显式 tile、profile 和已选中的调优记录可指定其他形状。至少 262,144 点的二次幂路径可融合 pack 与首趟 outer，采用 4096 点 tile 和 warp 尾变换时还会合并普通平方的正逆 tile。有条件的多步 Graph 将中间进位直接交给下一次 pack，并在 Graph 结束时恢复规范余数。[融合范围和实测](../performance/STAGE1_MERSENNE_NTT.md#宽位-p1-局部-ntt-融合)

每个任务在独立 CUDA stream 上推进指数。一个 iter 对应一个指数位。单个 Graph 可以推进多个位，计时仍按位计数。采样位来自 `2p × lcm(1,…,B1)`，长指数均匀抽取最多 512 位。调优先用 GMP 核对所选窗口的最大乘数，再预热各 stream。所有任务就绪后，以同一个 CUDA 事件为起点，到最后一个 stream 完成本组为止。`iter_per_s = 1000 × batch × timed_steps / median_ms`，其中 `timed_steps` 为每个任务每组推进的位数。建图、Gerbicz 校验、GCD 和存档 I/O 均在计时区间外。PRPLL 精测还检查 FP32 保护状态。PRPLL 行按设备、类型、精确指数、长度和批量记录获选 FFT、编译参数、Graph、L2、吞吐和峰值显存。

混合矩阵采用各行实际字段的并集。某行缺少的字段写作 `""`，读回时按缺省处理。数值 `0` 表示实际取值，例如 `l2_persist=0` 关闭 L2 驻留。旧加权 Goldilocks 行的 `pm1_type` 缺省为 `1`。

入围的 Goldilocks 长度先在最小批量比较 `graph_bits=0、1、2、4`，再粗筛 tile、outer 和适用的 radix-5 布局。批量扫描以胜出形状为起点。初测峰值在其他批量时，复查可变的 tile 和 outer，长变换再检查 Graph。0 表示直接提交，正值是每个 Graph 推进的最大位数，P−1 上限为 4。旧表中符合缩放条件的大长度单比特记录仍可作为布局参考，自动选型使用四位 Graph。相同参考指数、B1 和搜索约束的获选计划达到请求的精测组数与时长时，重复调优复测最快的一项。`force` 重新测量请求范围。

`[pm1.stage1]` 的 Goldilocks 行按设备、指数容量、长度和实测批量保留赢家，固定布局约束的实验单独比较。精测优先，取最高实测 iter/s，平手时取较低显存用量。计时和 `tested_groups` 都属于获选计划。完成一个长度后原子写回，限时结束时保留已经完成的长度。

生产 worker 从当前任务开始检查本 worker 连续的 `Pminus1`。不同 NTT 长度、其他任务、worker 分区或批内重复的 p 会截断候选范围。同一 p 的多条任务按队列顺序执行，后续任务可复用较小 B1 的端点。同长度的不同 p 可有各自的 B1 和断点。选批读取本 GPU、当前执行设置和显存预算允许且经过精测的配置。`[stage1]` 的 `ntt_max_batch_pm1` 可单独设置 P−1 调优和生产批量上限（1–512）。省略或设为 0 时继承当前 worker 的 `ntt_max_batch`，两个键都可在 `[worker.N]` 覆盖。默认门槛策略下，当前连续前缀能填满一个达标的实测批量时优先使用该批量，否则选择达到 `ntt_batch_target_percent` 的最小实测批量。启动时按队列提供的任务数填充。缺少合适的实测记录时执行一条。

每条任务独立校验、保存、求 GCD 和交接。启动时填充空位，交接更新队列后立即尝试补位。仍有活跃任务和空位时，沿用 GUI 任务监听的节奏，每秒查看一次 worktodo 的修改时间和大小，发现变更时重读队列，另每 5 分钟兜底重读一次。新任务沿用该流水线的 NTT 配置，指数须在该配置的实测容量内。安全停止后暂停补位。`pm1_stage1_pool` 和 GUI 显示当前运行数与目标批量，iter 与 ETA 随已进入流水线的任务更新。

P−1 调优沿用 ECM 的终端配色。蓝色的 `pm1_stage1_graph` 给出本长度采用的 Graph 设置，`pm1_stage1_length_done` 给出最快配置的批量、Graph 设置和保留的 iter/s。绿色的 `Single`、`Max`、`Best` 和目标百分比行分别显示单任务、最大可行批量、最快批量和达标的最小批量。仅在测过单任务时显示 `Single`。最后一行列出按目标百分比推荐的批量及实测、复用次数。`pm1_stage1_recheck` 同时列出本次实测和历史速度，黄色表示采纳本次样本，红色表示保留历史样本。重定向输出和镜像日志为纯文本，终端可用 `NO_COLOR` 关闭颜色。

## ECM Stage1

```text
-tune [ntt][,type=T[:T...]][,exp=P|,length=L][,naf=W][,batch=B][,time=N][,repeat=A:B][,find=N][,force] [B1]
```

所有字段均可省略。以下示例中引号把逗号串作为一个参数传给 Windows 程序。省略 `ntt` 时也可直接写第一个字段。末尾的 B1 默认 128，原生 NAF 使用该 B1 的生产标量。

```powershell
.\ecm_cuda.exe -tune
.\ecm_cuda.exe -tune "ntt,exp=65521,repeat=2:5,time=1"
.\ecm_cuda.exe --param e -tune "ntt,type=1:13:20,exp=19937,naf=6,batch=16" 256
.\ecm_cuda.exe --param e -tune "exp=65521,naf=6-8,batch=1-16,time=2" 4096
.\ecm_cuda.exe -tune "ntt,length=2560-4096,batch=8" -d 1
.\ecm_cuda.exe --param m0 -tune "ntt,exp=8191,batch=1"
```

- 以下分档适用于原生 Goldilocks 的 `exp` 范围 32–5,242,880。更大指数见 [Edwards PRPLL 调优](#edwards-prpll-调优)。对区间 `[a,b]`，调优按变换长度的连续容量选择相邻候选，从首个严格大于 `0.8 × a` 的容量扫到首个严格大于 `1.2 × b` 的容量，含端点及同容量条目。单值按 `a=b` 处理。上界超过表尾时取末项。下界超过表尾时没有候选。linear 取容量端点，例如 `exp=3554-3560` 选 256 点的 3556 位和 512 点的 7140 位。
- CUDA Goldilocks 加权 Edwards 开启紧界时，`length` 对每个长度按算术能力选代表指数，`exp` 只测覆盖目标区间的档位。扩展范围内较短的相邻长度保留最高可用档。两种写法互斥。`--tune-exact-width --bits P` 可限定实际位宽。显式 digit 位宽仍限制可测指数。[分档规则](../performance/TUNE_NTT_uses.md#按算术能力分层)
- `length` 按实际点数筛选，支持单值或闭区间。每个端点可写整数点数或加 `K`、`k` 后缀，`1K` 等于 1024 点。`length=384k-768K` 等同于 `length=393216-786432`。例如默认 auto 下 `length=8192` 分别调优 8,192 点 linear 和 IBDWT。省略 `exp` 和 `length` 时遍历整表。这两个字段互斥。各类型的连续上限见下表。[预计算长度表](../../include/ecm/stage1/ntt_sizes.h)
- `naf` 适用于 Edwards，显式取 2–12 内的单值或闭区间，包含奇数。省略或填 0 时筛选 6、8、10、12，即使生产配置固定了窗口也执行该筛选。命令行 `--naf-w W` 可固定一个窗口。Montgomery PARAM0 按 x-only 测量。
- `batch` 是并行曲线数，接受 1–512 内的单值或闭区间。`[stage1] ntt_max_batch` 默认 512，可设为 1–512，限制调优和生产新批次。例如设为 128 后，`batch=64-256` 在 64–128 内测量，`batch=129` 报错。各长度和 NAF 窗口还要满足设备显存、NAF 字典和主机内存预算。省略 `batch` 时自动搜索可容纳的批量；显式单值只测该批量。`--tune-exhaustive` 逐批精测。只有显式给出非空 `batch=` 才保存全部已测批量。
- `find=N` 在 1–99 之间取整数，二分查找吞吐**严格大于**峰值 N% 的较小批量。省略时只报告常规 95% 档。例如 `-tune "ntt,length=4096,naf=6,find=80"`。
- `force` 或 `force=1` 按当前搜索范围从粗测开始重跑。本轮内相同候选仍可复用。发布时按生产可用的批量和约束择优合并。默认 `force=0` 沿用缓存。例如 `-tune "ntt,length=2560,naf=6,find=95,force"`。
- `repeat=A:B` 指定每个候选粗测 A 组、精测 B 组，默认 `2:2`。两项独立取 1–20 的整数。`repeat=3:5` 可按三组粗测、五组精测。
- `time` 是每组时长的正数倍率，默认 1。目标设备时间为 `100 × time` ms，四舍五入到整数毫秒，最少 1 ms。例如 `time=2,repeat=2:5` 时，每个粗测候选测 2 × 200 ms，精测候选测 5 × 200 ms。`--tune-seconds N` 限制整个命令启动新测量的墙钟预算。未完成的 ECM 搜索写入续跑文件，正式表收录完成的搜索。
- `--tune ntt --bits P` 仍可用于单一指数。显式的卷积、长度、tile、outer、Graph 和 profile 设置约束候选。共享表由 `[shared] tune_file` 指定，默认在配置文件旁的 `tune.toml`，支持按 worker 覆盖。

## 采样与吞吐

1. 粗测每个 NAF 窗口和卷积族在最小批量、内部批量、最大批量的吞吐。容量受 NTT 工作区、NAF 字典、主机内存和请求曲线数限制；实际分配失败时，用二分查找缩小上限。radix-5 长度在粗测和精调主循环中固定使用 pfa-coalesced。
2. 自动选窗先汇总 6、8、10、12 的粗测结果。按每个窗口**实际测通的最大批量**分档，每档选在该上限聚合 `iter/s` 最高的窗口，吞吐相同取较小窗口。例如 w12 上限 35、w10 上限 128 时，两者可分别进入精调，搜索范围各自截至 35、128。同一上限的其他窗口保留粗测结果。日志 `stage1_ntt_naf_screen` 给出上限、上限吞吐和是否进入精调。显式 `naf=W`、`naf=A-B` 或 `--tune-exhaustive` 时，精调所有指定且可运行的窗口。
3. 入选窗口比较倍增批量和峰值邻档。tile 与 outer 的替代方案集中在最小批量、粗测峰值和容量上限。达到当前最优吞吐 90% 的替代方案进入精测。`--tune-exhaustive` 可逐批比较。此阶段自动 Graph 使用 16 步，固定设置沿用指定值。
4. 若主循环 Best 使用 radix-5，`stage1_ntt_pfa_scan` 固定其 batch、tile、outer 和 Graph，比较 twiddle、pfa-direct、pfa-coalesced。符合前向融合条件时同时试测 `pfa-coalesced+outer`。若最短 digit 至少为 12 位，再对胜出路径比较五点逆变换与去权汇集的融合。已测的基线可直接参加比较。对已有完整记录的长度，使用 `force` 重新扫描。
5. 对胜出布局比较直接提交、8 步和 32 步 Graph，复用 16 步基线。8 步胜出时再测 4 步，32 步胜出时再测 64 步。日志 `stage1_ntt_graph_scan` 标出该批量。显式 Graph 或固定 profile 直接使用指定步数。
6. 指定 `find=N` 时，按本次精测条件复测单曲线、原 Best 批量和最大可用批量，缓存命中时也实测。同一批量只测一次，`Max` 发布最大批量的复测值。以请求范围内最快的复测结果计算门槛，并以最小的已达标端点为上界二分。中点可复用匹配的精测记录。遇到更高吞吐即更新峰值与门槛。吞吐随批量呈单调趋势时可定位最小达标批量，局部波动时可能跳过孤立的达标批量。显式范围从 2 或更大值开始时，单曲线只作参照。日志 `phase=find_anchors` 标记端点复测，`stage1_ntt_find` 标记搜索开始。
7. 批量选定后，仅对加权 Edwards 的 `Single`、`Best` 和 `find` 命中档逐项扫描 `uses`。未指定 `find` 时使用默认 95% 档。多个角色共用一个批量时只扫描一次。固定批量、形状和 Graph，每轮只改一个参数。CUDA Goldilocks 的 512、1024、2048 点加权单 tile 计划可对比[逆变换与进位融合](../performance/TUNE_NTT_uses.md#block_weighted_carry)。旧表已指定归约方式时，重新调优可引入新候选。调优表保存获选配方和实测吞吐，发布沿用此前选定的批量。各 use 的格式、默认值与长度见 [Edwards Stage1 NTT uses](../performance/TUNE_NTT_uses.md)。

默认搜索结束后，每个 GPU、NAF 窗口和同一组 NTT 候选为本轮最多标记四种并行数。日志中的 `Single` 是单曲线，`Max` 是当前预算下实际通过测量的最大批量，`Best` 是精测吞吐最高的批量，`95%` 是精测中达到该峰值 95% 的最小批量。多个角色落在同一批量时合并。`find=N` 命中的批量也会保留供生产选型使用。其他预算下已发布的批量仍可作为候选。

完成搜索后，ECM 在 `[ntt]` 按设备、卷积、长度、指数容量、NAF 窗口、批量和搜索约束保留获选计划。线性卷积的不同 digit 位宽可独立比较。Graph、tile 和分解参数保存获选值，落选组合在搜索或续跑文件中周转。精测优先，吞吐相同时比较显存。最大批量获选行的 `capacity_iter_per_s` 保存粗筛速率，热跑据此恢复 NAF 的容量分档。共享表的兼容规则见下文。

重复运行显式 `-tune` 时，每个全部命中的精调窗口复测原 `Best` 一次；指定 `find=N` 时改为上述端点复测与搜索。普通 Best 复测沿用其 batch、NTT 形状、Graph 步数、精测组数及原记录的每组目标时长。`find=N` 的端点复测使用本次命令的精测组数和目标时长。一次复测包含正常的预热、正式组和末点核对。同一档位按获选计划的规则合并复测和历史记录。其他容量档位仍可参与生产选型。跨版本的完全相同形状按下文的文件合并规则处理。只通过粗筛的窗口继续复用粗测。生产任务照常直接使用匹配记录。容量变化或计时精度提高时，补测搜索仍缺的候选。限时或中断时，CUDA ECM 批量搜索在 tune 文件旁的 `cache/tune/` 下以文件名加搜索标识及 `.partial` 保存中间测量，已有的同名旧路径仍可续跑，同条件搜索完成后清除临时文件。

粗测、精测、PFA 扫描、Graph 扫描和缓存复测各自在首条实测数据前显示一次普通文本表头。全轮仅复用缓存时省略表头。轮次、计划、NAF 采样与筛选、校准探针和 Graph 扫描的小标题使用亮青色（`#61D6D6`），表头列名使用默认颜色。发布区的 `Single`、`Max`、`Best`、`95%` 四行使用绿色，随后的 `stage1_ntt_length_done` 和 `stage1_ntt_tune` 两行使用蓝色。每轮汇总 `stage1_ntt_tune` 后打印一行 `=` 分隔各轮。各行遵循控制台时间戳设置。蓝色的 `stage1_ntt_length_done` 汇报本轮该长度最高的精测吞吐，只有粗测时标为 `coarse`。复测分两行显示。首行 `stage1_ntt_recheck` 列出参数，次行例如 `258389.438 vs 258160.555 (old)  +0.09%, status=updated`，依次为本次吞吐、历史最优吞吐（均为 iter/s）、相对变化和状态。正号表示超过历史最优，负号表示下降，持平显示 `0.00%`，无有效测量显示 `n/a`。成功写入时以黄色显示 `status=updated`，新增较省显存的候选时显示 `status=retained`，沿用原记录时显示 `status=kept`。有可比的历史 95% 档时，发布区前的 `stage1_ntt_95_compare` 先列参数，再列「本次 batch、吞吐 vs 历史 batch、吞吐 (old)」，百分比按两档吞吐计算。左侧仅从本轮实际精测（含 Best 复测）取数：以本轮实测峰值为基准，选达到 95% 的最小实测 batch；缓存命中不计入。缺少本轮实测或历史基准时省略对比。黄色 `updated` 表示发布的 95% 批量或吞吐已变化，红色 `kept` 表示发布区沿用原记录，即使本轮实测批量或吞吐不同。首次调优直接发布。重定向输出和镜像日志使用纯文本，设置 `NO_COLOR` 可关闭终端强调色。

x-only 的采样池包含 64 个可重现的标量位。原生 Edwards 用指定 B1、w 编码完整 NAF。总长不超过 512 列时，全部列进入采样池。更长时按从高到低的列序等分为 8 段，各取居中连续的 64 列。调优按设备实测速率，从池中选择正式组使用的块长。

一次调优命令仅在首次需要测量时构造 B1 标量。每个 w 编码一次完整 NAF，保留选中的有符号列供整个命令的位宽、变换长度、批量和 Graph 候选复用。日志 `stage1_ntt_naf_sample` 每生成一份采样输出一次。复测使用本次请求的 B1，采样随新纪录一起写入。

Edwards 调优从射影中性点 `(0:u:u)` 开始。u 由固定种子生成，覆盖模数位宽且与模数互素，同一位宽和不同批量共用相同初值。这样首批倍点也处理一般位宽的坐标。代表指数构造曲线时若连续遇因子，调优使用四阶点 (1,0)，按交替出现的 (1,0) 和 (−1,0) 直接填充奇数倍点字典。该输入的吞吐是校准工作量的估计值。

调优器按一条曲线选择 GMP 或 GPU，生成奇数倍点仿射字典，供该轮各批量和 NTT 配置共用。生产与调优共用 `[stage1] ntt_naf_gpu_min_bits`，默认为 `"auto"`。GPU 准备空间超过预算时可改用 GMP。`stage1_ntt_dictionary` 在选择 GPU、大位宽或显式指定门槛时报告条目数、实际构造方式和 `setup_ms`。该耗时包括初值、曲线和字典准备，单独于表中计算 `iter/s` 的 GPU 迭代计时。[生产建表门槛和配置](STAGE1.md#cuda-全宽-ntt)

每个候选先在实际 batch 上试跑最短块。x-only 从 4 位起逐档翻倍。Edwards 的最短块约为池中相邻两次点加的平均间距，包含至少一个真实非零列（池中有非零列时）。更长的块按此长度翻倍，另有完整池可选。短块取连续片段，长块从至多 8 个位置取片段，选择时尽量使累计非零列比例接近整个池。相隔的片段各自结束零列 Graph，点状态沿用。

以试跑设备时间估算目标内能完成的列数，选择能容纳的最长档；最短档已超时就保留最短档。若选中更长档，再单独预热该档。设所选块实测为 t 毫秒，每个正式组连续执行 `max(1, round(100 × time / max(t, 0.001)))` 块，并受计步计数器上限约束。组间重置初始点，全部正式组结束后回放一块核对预热末点。每个正式组用一对 CUDA event 计时，建标量、建字典、建 Graph、短块试跑、预热、重置及末点读回均在吞吐计时区间外。

例如 x-only 选中 64 步、窗口为 16 时，每块启动 4 个 Graph。若该块预热实测 0.8 ms，默认每组回放 125 块，即每曲线 8000 步。窗口是每个 Graph 的步数上限。x-only 的正数尾段可独立建图；所选块短于窗口时，测到的是该尾段。原生 NAF 在窗口内缓存连续零列。type20 的非零列按 `CRT_SIGNED_GRAPH` 选择直接提交、整列重放或分段重放。例如 186 列含 26 个非零列时，最短块约 7 列。若这 7 列耗时 160 ms，默认正式组只执行一块。100 ms 是每个正式组的软目标，调优命令的总耗时还包含初始化、试跑及核对。

调优 `iter/s` 统计整批曲线。原生 Edwards 每步对应一列 NAF，单位是曲线·列/s。x-only 每步对应一个标量位，单位是曲线·bit/s。原生 Edwards 按正式组的总列数与总设备时间计算 `iter_per_s = 1000 × batch × timed_steps × repeats / total_device_ms`。x-only 按每组步数与组时间的中位数计算 `1000 × batch × timed_steps / median_ms`。 [进度与吞吐单位](../architecture/STAGE1.md#迭代口径与算术计数) · [GPU 回放和计时](../../src/cuda/stage1/ntt/ladder.cu)

`sample_pool_steps` 是采样池步数。`block_steps` 是一个回放块的步数，`timed_steps` 是每曲线每个正式组的步数，`repeats` 是正式组数。原生 Edwards 还保存完整标量列数 `naf_columns`、每块的非零列数 `sample_nonzero` 和正式组 CUDA event 总时间 `total_device_ms`。用 `sample_nonzero / block_steps` 可按本次计时的非零列比例换算逻辑算术吞吐。`median_ms` 和标准差可用来观察波动。控制台在 `iter/s` 后依次列出 `graph_steps`、`GPU ms`、`steps`、`steps/block`，最后一列是 `pipeline`。诊断模式在 `pipeline` 前列出 `dataflow`。`GPU ms` 是计算吞吐时使用的每组设备时间，`steps` 和 `steps/block` 分别是每曲线在一组和一个回放块中的步数，两者相除得到每组回放块数。每组目标时长保存在 `sample_target_ms`。 [非零列比例换算](../architecture/NAF.md#点字典与执行成本) · [曲线采样](../../src/cuda/stage1/ntt/tune.cpp#L358) · [P−1 采样](../../src/cuda/stage1/ntt/tune_pm1.cpp#L169)

### NTT 形状编码

调优和生产日志都用 `type:正向分解:pfa`。中间按正向顺序列出实际点数，乘积为 NTT 长度。例如 `1:5x2x512:3` 表示 5,120 点加权变换，分成五点蝶形、2 点 outer 和 512 点 tile。逆向按相反顺序执行。

- Type `0` 为 Goldilocks 线性卷积，`1` 为 Goldilocks 加权卷积。`20:3x256:0` 表示 768 点加权 CRT，使用三点蝶形和 256 点二次幂分组。类型号见 [NTT 类型](../architecture/NTT.md#ntt-类型编号)。
- `3x(4x1024)` 表示三个平面各执行 `4x1024`。括号保留平面内的二次幂分组。
- PFA `0` 表示无 PFA，包含纯二次幂和 radix-5 twiddle。`1` 为 PFA direct，`2` 为 PFA coalesced，`3` 为 PFA coalesced 并融合前向 outer。GUI 对缺少布局信息的旧 radix-5 日志用 `?` 标记。PRPLL 使用 `type:H:M:W:variant`。

调优的 `graph_steps` 显示 Graph 步数上限，`0` 表示直接提交。`pipeline` 显示计划启用的主要融合路径。例子包括 `pack+outer`（打包与首趟 outer）、`square+tiles`（P−1 正逆 tile 与平方）、`inverse+deweight`（五点逆变换与去权汇集）和 `mul3+carry`（P−1 窗口乘数与进位）。`-` 表示没有此列列出的融合。具体迭代仍可能走对应的回退内核。

ECM 和 P−1 的调优明细、批量摘要和生产计划都沿用这些路径名。加上 `--ntt-diagnostics` 可以在同一次运行中查看十进制 `dataflow`。普通详细日志 `-v` 仍使用路径名。

```powershell
.\ecm_cuda.exe --ntt-diagnostics -tune "pm1,length=262144,batch=1"
```

## Tune 文件

### 清空测量记录与排错

**清空 `[ntt]` 时，可以保留列名和结束括号。** 删除整个 `[ntt]` 节也可以。两种做法都会清除该节中的 Stage1 NTT 和 Stage2 卷积测量。只想重测部分长度时，可用 `-tune "ntt,length=256-1024,type=1:20,force"`，保留历史记录参与选优。

- 共享文件的 `[ntt]`、`[width.N]`、`[pm1.stage1]`、`[stage2_parallel]` 和 `[stage1_auto_b2]` 允许有表头、无数据。下次写回时，仍无测量的节会省略。CPU 和 OpenCL 专用节按各自格式处理。
- 保留节名时，`matrix` 仍须包含一行非空、不重复的列名，并以单独一行 `]` 结束。缺少表头、重复列名、列数不符和文件截断仍会报错。`force` 也需要先读入有效文件。
- 例如 `tune-4060lp.toml:808 [ntt]: incomplete tune matrix: missing closing ']'`。先核对 worker 的 `tune_file`。行号从 1 开始。缺少结束括号时定位到 `matrix` 起始行，缺少整个矩阵时定位到节名，列数不符时定位到数据行。

### Edwards PRPLL 调优

`ecm --param e -tune "ntt,type=71:74,exp=19561309,naf=6,batch=1-4,time=1,repeat=2:3" 8192` 分别调优 type 71 和 74。配置已固定一种 PRPLL 后端时可省略 `type`。默认单组目标为 100 ms，`iter_per_s` 以每秒处理的 Edwards NAF 列计，字典与计划准备在计时区间外。先对每个长度筛选最快的 FFT 形状，再在排名前 20% 的长度上精调，至少精调一个长度。按 [P−1 所述的分组格式](#pm1-stage1-tune) 扫描访存、尾部三角表及寄存器参数。相同工作量复测已完成分组扫描的配方。Graph 模式分别实测 L2 持久化关闭和开启，直接提交测关闭，保存本轮最快设置。`force` 重跑形状和参数搜索。

完成 FFT、USE、Graph 和 L2 精调后，复用获选配方扫描 NAF 和批量。默认测 w6、w7、w8 及配置窗口。可用 `naf=8` 测单一窗口，或用 `naf=6-8` 指定范围。默认从单曲线起按 2、4、8 递增测试，受 `ntt_max_batch`、显存和实测吞吐限制。用 `batch=2` 或 `batch=2-4` 可指定发布的批量，单曲线仍用于精调及余数对照。每组的分子是全批曲线处理的 NAF 列总数，分母是所有 stream 完成该组的设备时间。

队列按设备、类型、算术位宽和显存匹配调优记录，并用[自动选批策略](#ntt-自动选批)选择并行条数。启用运行时调优且配置了调优文件时，缺少适用测量的批量可短测并写回。没有可用测量时按当前 NTT 和 NAF 显存预算选取批量。固定的 NAF 窗口继续生效，断点续算沿用存档窗口和批量。

Edwards 使用 `ntt_convolution = "auto"` 时，指数下限超过 5,242,880 或长度下限超过 524,288 点的调优请求直接进入 type 71，例如 `-tune "ntt,exp=150000083,batch=1"`。队列和直接计算超过 Goldilocks 容量时也能自动选择该后端。

Edwards PRPLL 和 P−1 的测量独立，见[各计算链的调优边界](../architecture/NTT.md#prpll-的选型与调优边界)。Edwards 调优表提供 `fft` 和 `prpll_uses`。首次使用该配方会在 Edwards 的计划缓存下编译尾部和进位内核，复测后写入本次的 `prpll_build_kernel`。P−1 继续按其独立缓存标识加载。Edwards 的 `REGTS31/61` 精调依据实际捕获的共享尾部，`REGCF3161` 依据实际进位内核。

Stage1 内建规划器用 NVRTC 编译内核，并按任务指数生成权重和执行序列。CUDA 回放缓存使用 Edwards v2 和 P−1/PRP v5 两种标识，按设备、指数、FFT 形状和完整编译配方缓存。缓存默认为仓库或程序目录下的 `cache/kernel`，可用 `ECM_PRPLL_KERNEL_CACHE_DIR` 指定共享位置。PRPLL 实测按设备、`ntt_type`、测量指数、`naf_window` 和 `batch` 独立保存。每行记录获选的 `fft`、`prpll_uses`、`graph_bits` 和 `l2_persist`。测量指数参与生产选型的邻近排序。后端核对配方的指数范围，按当前指数重新生成常量表。

CUDA 生产表按 GPU 型号写成格式 30，旧档和本机历史库继续支持格式 8～29。`[ntt].matrix` 的 Edwards 和 Montgomery 行以整数写入 `ntt_type`。`[pm1.stage1].matrix` 同样写入整数，与 `pm1_type` 一致。读取旧档时，`stage1_prpll` 对应 71，Goldilocks 和 CRT 的文字名称对应各自的数值。Stage2 的卷积汇总仍用 `stage2_convolution` 标识。

共享调优文件的 `[ntt].matrix` 和 `[pm1.stage1].matrix` 用点数表示 `length`。从格式 21 起，点数是 1024 的整数倍时写成 TOML 字符串，例如 `"128K"` 表示 131,072 点。`2560` 等其他长度仍写为整数。读取接受旧表的整数和小写 `k`。排序和选型统一按点数。配置 `ntt_length` 填整数点数。

Stage1 行按 `max_exp`、`length` 和其余决策条件排序。条件包括 GPU、批量、卷积与执行形状、曲线、NAF 窗口和数据流。`iter_per_s` 记录吞吐。完全相同的决策条件下，显存用量完整的记录优先保留最新数字版本的测量，旧版本的显存和采样覆盖随旧记录一起失效。同版本的测量仍按吞吐、NTT 总显存和 NAF 显存比较。更快但需要更多显存的记录可以与较省显存的记录共存。吞吐与两项用量均相等时沿用先前的测量。

`ntt_memory_bytes` 是该次 NTT 自有设备缓冲总字节数，`naf_memory_bytes` 是其中字典频谱与建表设备工作区的字节数。普通 NTT 复用时检查总显存预算。CRT 的预算准入按当前任务重算容量。`stage1_gpu_memory_mib` 每单位为 1,048,576 字节。选型仍按当前指数检查形状和容量，实际分配超出预算时可缩小批量重试。旧表的总量取自 `owned_bytes`。旧行缺失的字典用量保持未知，与已知用量的行分别保留。生产与调优统一以 `reference_bits` 记录实测算术位宽，已发布的 Edwards 配方要求 `min_exp ≤ p ≤ max_exp`，其余后端分别检查上限和形状。`benchmark_kind` 标识测量方法，不参与决策键或排序。B1、版本和计时也随胜出的测量更新。显式续测仍检查采样协议、已测组数和目标时间。

CUDA Stage1 生产观测（`stage1_runtime`）单独合并。所有 NTT 类型均按各自的配方和容量比较吞吐与显存，允许跨实测指数比较。旧观测的 `bpw` 在读取时清除，实际位宽由当前任务和配置决定。Goldilocks 加权观测按算术区间比较。`reference_bits` 和 `curves_per_s` 随获选观测保留，Auto B2 用它们核对估时样本的适用范围。 [合并与读入](../../src/common/stage2/planning/tune_portable.h) · [Auto B2 估时](../../src/common/stage2/planning/auto_b2.h)

### 预算与条件复用

Stage1 设置 `ntt_memory_mib = 8000` 时，旧表里的 `batch_mb = 64` 是 Stage2 S4 的分块预算。两者独立。排查显存时先看调优日志。

| 在哪里看 | 含义 |
|---|---|
| `stage1_ntt_memory` | `ntt_memory_mib` 是配置上限，0 表示自动。`available_budget_mib` 是本次可用预算，最多约为空闲显存的 80%。日志中的 `naf_memory_mb` 为兼容字段，字典由总显存预算统一管理 |
| `stage2_ntt_tune` | `s4_batch_mib` 是 S4 分块设置。`requested` 和 `reused` 分别表示独立卷积请求数和复用数 |
| `tune.toml` 和历史库 | 单文件读写上限各为 64 MiB，与设备显存无关 |

### 同型号 GPU 共享

一个 CUDA 生产文件对应一个型号。复制生产表到另一台机器即可使用。同型号、同 SM 的 GPU 可以跨 UUID、驱动和 CUDA 运行库复用配方。不同型号即使 SM 相同也要分开保存。笔记本和桌面版按各自的型号匹配。

```toml
[profile]
format = 30
unit = "full_stage2"
device = "NVIDIA GeForce RTX 4060 Laptop GPU"
sm = 89
```

**矩阵记录执行需要满足的条件。** GPU 型号只写在文件头。矩阵省略 `condition` 列，整个文件省略 `[condition.N]`。内存中生产行统一指向 0。`[ntt]` 从首列到末列全部对齐，包含 `uses` 右侧的稀疏列。列顺序见[矩阵列定义](../../src/common/tune/tune_columns.def)。

| 矩阵 | 每次选型检查 |
|---|---|
| CUDA Stage1、P−1、PRPLL、Auto B2 探测 | 算术区间、曲线、长度、窗口、批量、配方能力和当前容量。固定参数继续生效 |
| Stage2 独立 NTT | 变换长度、批量和卷积配方。续测检查重复次数。S4、点运算和树预算变化不分裂独立卷积表 |
| Stage2 完整阶段 | 实际布局、驻留、点与归约后端、S4 算术和分块。资源准入按当前任务重算 |
| Stage2 并行观测 | 工作负载、流水线、工作区共享方式、实际分块、并行度和所需显存。兼容旧的 `scope` |

`point_square` 和 `resident_products` 表示点平方路径和乘积驻留路径。主机回退时省略不适用的乘积驻留条件。`s4_mode` 缺省表示普通算术，1 为加权，2 为加权并使用半长逆变换。`s4_slices` 仅记录偏离标准分块的请求序号和每批切片数。标准分块采用 64 MiB、三缓冲的确定性规划。设置不同但规划结果相同的任务可共用一条记录。无法还原的分块标为 `unknown`，不作精确实测使用。

旧表缺少点平方或乘积驻留证据时，允许在缺少更合适样本、且 `tune_ignore` 含 `environment` 时辅助估算。显式调优和精确命中仍要求执行路径匹配。格式 30 的型号和 SM 检查始终生效。不同功耗、频率或散热条件下，旧表吞吐仅作参考。

**旧表迁移**

1. 只读查询不改文件。用 `-tune ntt,reselect` 可以离线整理现有文件。建议在原机器上整理后再复制。
2. 读取器先还原旧行依赖的执行信息，再根据本机可见 GPU 的 UUID 查询型号。多个 UUID 指向同一型号时可归并。无法确认型号或混有不同型号时，保留旧结构，避免误认设备。
3. 完整阶段的等价快照按重复次数和更新时间选取，保留较大的显存要求。相同表的不同执行路径仍分开。CPU 与 OpenCL 的独立表保持原格式。

Stage1 NTT 未完成的搜索保存在本机 `.partial` 文件中，保留设备标识和原始预算供续测校验。Goldilocks 断点恢复比较多个长度时，其他指数的精测结果不能单独覆盖其中一侧。恢复时优先使用当前指数的短测结果，常规选型仍按指数区间复用。

`cache/tune/<文件名>.history.toml` 保留本机 Edwards 搜索历史。`cache/tune/<文件名>.stage2.sources` 记录本机 Stage2 测量时间和设备来源。常规选型只读生产表。缺少来源证明或换卡后，首次新实测独立开始统计，后续同设备观测再累计。部署时只需带上生产表。

[型号与执行条件](../../src/common/stage2/planning/tune_identity.h) · [分块规划](../../src/cuda/runtime/tune_device.h) · [矩阵读取与发布](../../src/common/stage2/planning/tune_portable.h)

各列仅在表中有值时输出，`log2_length` 由点数推导。旧文件加载时按长度表补齐上限并合并重复决策条件。显式调优在文件锁内原子写回转换结果，生产只读查表在内存中转换。Stage2 卷积与 CPU、并行等独立表保留各自的测量语义。旧版程序需要使用旧文件副本。

<details>
<summary>Stage1 CUDA NTT 掩码诊断参考</summary>

调优矩阵的 `dataflow` 记录执行计划最终选用的标志，整列参与决策键比较。开启诊断后，`dataflow=22112` 表示十进制掩码 22112，用 `(dataflow & 掩码) != 0` 判断某一位。常规 `-tune` 比较完整计划，混合长度还显式比较 radix-5 布局与逆向融合。其他各位随长度、批量和 tile 等条件选择。单独开关某一位的性能差异需要另行对照测量。[标志定义](../../src/cuda/stage1/ntt/ladder.h) · [调优与布局选择](../../src/cuda/stage1/ntt/tune.cpp) · [决策键](../../src/common/tune/tune_rows.def)

以下默认值对应常规生产和调优计划。`p` 是算术指数，`N` 是 NTT 点数，`batch` 是物理曲线数，tile 大小均以点计。“默认请求”表示先将该位加入候选掩码，最终置位还须满足本条的条件。内部实验掩码可替换默认请求；显式 radix-5 布局随后覆盖位 7、8，原生 Edwards NAF 随后清除位 0–2。底层调用未传控制对象时，初始请求掩码为 0。[默认请求与最终分派](../../src/cuda/stage1/ntt/ladder.cu)

#### x-only 阶梯运算

- **位 0 · `FusedMultiplyAdd`（1）**　默认请求。将 BB 并入乘积的逆变换输入，省去单独的 BB + AE 加法。乘积上界加上最大 digit 必须小于 NTT 素数；启用位 1 时按双倍乘积项数检查。
- **位 1 · `LooseDifference`（2）**　默认请求。仅用于加权卷积，在频域构造带模数偏置的 E = AA − BB。双倍项数须通过精确性检查，剩余预算还须容纳 N 个 64 位频谱元素。
- **位 2 · `DirectRoute`（4）**　默认请求。按当前标量位把归约结果直接写入目标 X/Z 槽，省去独立的坐标搬运。

#### 正逆变换与 radix-5 布局

- **位 3 · `PackedForward`（8）**　默认请求。仅在二次幂长度、没有外层 pass 时，将输入打包和整个正变换合在一个 tile 内核中。
- **位 7 · `PfaRadix5`（128）**　默认请求。混合长度使用素因子算法（PFA），通过 CRT 索引连接 radix-5 和二次幂变换。显式选择 twiddle 时清除此位。
- **位 8 · `CoalescedRadix5`（256）**　默认请求。依赖位 7，使用共享内存重排以合并全局访存。混合长度的自动布局默认选 pfa-coalesced；显式选择 pfa-direct 时只保留位 7。
- **位 9 · `InverseWarpInput`（512）**　默认请求。启用 warp 尾层且 tile 至少为 64 点时，在逆变换入口由每个 lane 读取两个系数。
- **位 10 · `ForwardTileInput`（1024）**　按形状自动启用寄存器输入内核。位 3 关闭时要求 tile 至少为 512 点。位 3 开启时要求 batch ≥ 24，同时 tile 为 2 点，或为启用 warp 尾层的 32、64、128 点。
- **位 11 · `ForwardTileCompact`（2048）**　按形状自动限制每块至多 256 个线程。默认要求位 3 开启、batch ≥ 24，且 tile 为 4–16 点或 256–1024 点。紧凑配置生效后，位 10 关闭或 tile 至少为 1024 点时才单独记录位 11。
- **位 13 · `ShortInverseTile`（8192）**　默认请求。使用无需共享内存的短逆 tile，要求二次幂长度、没有外层 pass、启用 warp 尾层且 tile 至多 32 点。多曲线批量均可；单曲线默认只对 N ≤ 8 或加权 N = 32 启用。
- **位 18 · `FixedWideInverse`（262144）**　原生 Edwards NAF 默认请求。加权变换在位 9 开启、tile 为 4096 点、N ≥ 8192 且 batch ≥ 24 时，使用固定大小的逆乘积 tile 内核。
- **位 19 · `FixedWideForward`（524288）**　原生 Edwards NAF 默认请求。加权变换在位 3 关闭、位 10 和 warp 尾层开启、tile 为 1024 点、N ≥ 5120 且 batch ≥ 24 时，使用固定大小的正向 tile 内核。
- **位 21 · `PackedWeightedOuter`（2097152）**　默认请求。加权二次幂变换可将输入打包与首个 radix-2、4 或 8 外层 pass 融合。要求位 10 开启，且满足其一：① N 为 4096、8192 或 32768，恰有一个外层 pass 且位 6 关闭；② N 为 262144，进位段数 > 128 且至少有一个外层 pass。某次输入有待处理段进位时，该次打包走常规路径。
- **位 24 · `Radix5InverseLimbSums`（16777216）**　默认走分离路径。混合长度的最短 digit 至少为 12 位时，精调在 PFA 扫描中试测融合五点逆变换、去权和 limb 汇集。生产可按已有的融合测量选用该路径。融合直接产出 limb 和，后续由现有的进位路径处理，因此替代位 12、14 和 22 所描述的归约。
- **位 25 · `Radix5ForwardOuter`（33554432）**　精调试测。要求原生 Edwards、加权混合长度、`pfa-coalesced`、位 10 开启，且首趟二次幂 outer 为 1–3 层。打包、五点正变换和首趟 outer 共用一块共享内存，支持段进位延迟到 pack。选型按调优记录重放。

#### 归约与进位

实现以 32 位字计数，每 256 个字为一段，末段向上取整。[分段常量](../../kernels/cuda/stage1_ntt_segments.cuh)

- **位 4 · `CachedCarry`（16）**　p ≤ 65536 时默认请求。加权归约在传播进位时缓存 limb 中间值，要求位 5、20 和 26 均关闭，每曲线至多 8192 个 32 位字。
- **位 5 · `SegmentedCarry`（32）**　按规模请求分段传播进位。线性卷积在段数 > 32 时请求。加权卷积满足以下任一条件时请求，最终均须有足够显存保存段头。
  - 宽段条件：段数 > 14；或原生 Edwards NAF 且 batch ≥ 32，并满足 N = 8192 且段数 ≥ 13，或 N = 4096 且字数 ≥ 2560。
  - 提前分段：单曲线、p ≥ 53249 且 N 为 2560 或 5120；或任意批量、N = 5120 且 p ≥ 106497。
- **位 6 · `DeferredPack`（64）**　请求位 5 且为混合长度或单曲线时，默认一并请求。位 5 实际开启且位 3 关闭后，可把中间结果的段进位留给下一次打包处理。
- **位 12 · `FusedWeightedCarry`（4096）**　单曲线且满足 N = 2560、p ≥ 53249，或单曲线且满足 N = 5120、p ≥ 106497 时默认请求。实际要求加权卷积和位 5，在同一内核计算 limb 和与段进位信息。位 14 生效也会一并启用位 12。
- **位 14 · `CachedFusedWeightedCarry`（16384）**　原生 Edwards NAF 按长度请求共享内存缓存。N = 5120 时要求 p ≥ 106497 且 batch ≥ 8；其他长度采用位 5 的“宽段条件”。实际要求加权卷积、位 5 开启，且每块所需系数缓存大于 0、至多 16 KiB。
- **位 17 · `TightCarrySpans`（131072）**　原生 Edwards NAF 默认请求。加权卷积在 N ≥ 2560 且取得无符号系数紧上界时，用该上界缩短每个 limb 的系数读取范围。位 15 开启时按四倍上界计算；最终位宽小于 64 才置位。
- **位 20 · `WarpWeightedCarry`（1048576）**　默认请求。加权卷积在位 5 关闭、每曲线至多 32 个 32 位字且 N ≤ 64 时，用一个 warp 完成短归约与进位。
- **位 22 · `FixedCarryOffsets`（4194304）**　默认请求。仅在 N = 5120 且位 14 实际开启时，为缓存融合归约使用该长度专用的系数偏移计算。
- **位 26 · `BlockWeightedCarry`（67108864）**　原生 Edwards 的适用未分段加权计划从单曲线起默认启用，在每个输出坐标的同一 CUDA block 内完成去权、limb 汇集和环形进位。长度范围和覆盖默认值的方法见 [调优配方](../performance/TUNE_NTT_uses.md#block_weighted_carry)。

#### Edwards 按目标指数补测

候选吞吐接近时，用目标指数和实际批量单独调优。建议先指定独立的 `tune_file`，方便比较两套实测结果。以下命令复现 [M64553 的补测](../performance/STAGE1_MERSENNE_NTT.md#算术分层与自动选长)，配置使用 CUDA、自动卷积和长度、w6、Graph 上限 16。

```powershell
.\ecm.exe --config .\ecm.toml --ntt-diagnostics -tune "ntt,type=1,exp=64553,naf=6,batch=96,time=1,repeat=2:4" 2048
```

核对 `stage1_ntt_entry` 的 `p` 和 `max_exp`。生产日志的 `stage1_ntt_selection` 给出实际选择的长度。若命令只测一个长度，通常无法看到跨长度选型的收益。

#### Edwards 倍点与字典乘法

CUDA 加权 Goldilocks 的加点布局由 `uses` 中的 `EDWARDS_MIXED_3` 记录。`1` 表示三频谱，`0` 表示四频谱。位 15 只控制倍点。旧表缺少新键时自动按实际数值界和长度分派。

例如，在配置已选 CUDA、Edwards 和 weighted 的环境中，运行 `.\ecm.exe --config .\ecm.toml --ntt-diagnostics -tune "ntt,length=512,naf=6,batch=8,time=0.1,repeat=1:2" 128`。检查 `stage1_ntt_use_axis_best` 和生产日志的 `stage1_ntt_plan`。这一短测用于核对分派。正式选型应使用目标 B1、窗口和批量。[候选与兼容性](../performance/TUNE_NTT_uses.md#三频谱混合加点)

- **位 15 · `Edwards2XYFrequency`（32768）**　原生 Edwards NAF 默认请求。在频域组合出 2XY，要求加权卷积、位 9 开启、取得的无符号紧上界不超过 (NTT 素数 − 1) / 4，且预算可容纳 N 个 64 位模数频谱元素。
- **位 16 · `Edwards2XYInverseInput`（65536）**　原生 Edwards NAF 默认请求。位 15 开启时可把 2XY 组合直接并入逆 tile 输入。常规计划还要求二次幂长度、没有外层 pass 且 128 ≤ N ≤ 512。
- **位 23 · `DictionaryProductTile`（8388608）**　batch ≥ 8 时默认请求。原生 Edwards NAF 在位 9、21 均开启、tile 为 4096 点且 N 为 32768 或 262144 时，可融合正向 tile、字典频谱点乘和逆向 tile。仅四频谱路径中没有待处理段进位的字典乘法执行该内核。

**解读 radix-5 布局。** 对混合长度取 `dataflow & 384`，即只看位 7 和位 8。结果 0、128、384 分别对应 PFA 编码 `0`、`1`、`2`。前向融合的位 25 置位时显示 `3`。例如 22112、22240、22496 三条记录的其余位相同，分别对应 `0`、`1`、`2`。[编码与生产解码](../../src/cuda/stage1/ntt/tune.cpp)

#### P−1 宽位融合

- **位 27 · `Pm1WindowScale`（134217728）**　底数 3 的加权分段路径可将窗口乘数并入进位处理，对应 `mul3+carry`。
- **位 28 · `Pm1SquareTile`（268435456）**　至少 262,144 点的二次幂 P−1 路径使用 4096 点 warp tile 时，可融合普通平方的正逆 tile 与频域点乘，对应 `square+tiles`。

</details>

## 生产选型

CUDA 原生 Edwards 在 `ntt_convolution = "auto"`、未固定长度且开启紧界时，允许相邻长度提前竞争。核对同一设备、窗口、批量和预算后，按吞吐选型。

### 相邻长度与交错复测

| 环节 | 条件与行为 |
| --- | --- |
| 长度候选 | 在原有长度族上补齐普通乘积、三频谱加点、倍点融合各自的最短合法长度。32768 和 262144 点另有专用 tile，长度不超过最短候选的 1.5 倍时也纳入。相同长度只比较一次。 |
| 缺测 | 有可用记录时，新增相邻长度只在运行时调优开启、非恢复且预计单批主循环至少 20 秒时补测。无记录时沿用正常调优。 |
| 交错复测 | 当前首选是加权 Goldilocks，且同级第二个加权长度的预测吞吐至少为首选的 94%。满足上述时间、调优和非恢复条件后，按 A、B、B、A 各测一组，目标每组 100 ms。 |
| 换长 | 两轮都由 B 领先，且 B 的调和平均吞吐比 A 高出 1% 以上，才选 B。否则保留 A。 |
| 复用 | `stage1_ntt_selection` 的 `source=paired` 表示刚复测，`paired_cache` 表示读取已有决定。只读模式可命中，不补测。 |

预计秒数为 `1.44 × B1 × 当前批量 / 参考 iter/s`。20 秒、6% 和 1% 都是选型策略。实际用时还包括校准点、字典、预热、建图和回读。四组共享实际指数、NAF 采样块和校准点，逐组核对末点。组内回放次数可以不同，比较每秒完成的曲线列数。

交错决定写在原 tune 矩阵，`batch_scope` 以 `paired-v1/` 开头。按 GPU、实际指数、B1、窗口、批量、程序版本和两份执行配方匹配。保留胜者较慢一组的真实计时作为依据，四组速率见 `stage1_ntt_paired`。该行不参与普通调优、选窗或拆批。固定长度、恢复任务、CRT 与线性卷积不做这项复测。[实测与限制](../performance/STAGE1_MERSENNE_NTT.md#相邻长度与交错复测)

### 选窗与记录复用

Edwards 的 `edwards_naf_window_bits=0` 在当前 GPU 的兼容记录中优先比较精测和生产记录，按聚合 `iter/s` 选窗，再按窗口容量选择批量和 NTT 参数。只读模式缺少这些记录时可用粗测结果。直接指定物理批量时只比较该批量，拆批任务按任务规模和内存比较可行批量，随后按剩余曲线数选批。固定正数窗口只查该窗口。已有快照按保存的窗口和游标恢复。

沿用配置中的 `[stage2] tune_runtime_enabled`（默认 true，支持 worker 覆盖）。首次遇到缺少兼容记录的位宽时，CUDA Stage1 NTT 按当前任务的 B1、窗口和批量范围运行同一粗测与精测流程，再开始计算。关闭后只读选型，无匹配 NAF 时自动窗回退到 x-only。显式 `-tune` 可独立填表。

原生 Edwards 的分段采样行标记为 `stage1_naf_stratified`，其中 `b1` 记录采样来源。显式调优、自动选窗、选型和拆批可跨 B1 及指数复用该类记录。当前指数须在记录的 `max_exp` 以内。CUDA 加权 Edwards 使用紧界时还核对参考指数和实际指数的[算术档位](../performance/TUNE_NTT_uses.md#按算术能力分层)。程序按当前任务校验 GPU、曲线、NAF 窗口、变换长度、digit 位宽上限、执行形状和批量容量。显式调优还检查计时方式、已测组数和目标时间，增大 `time` 只补测精度不足的候选。只读生产优先使用执行形状吻合的测量；仅有同长度记录时，按实际指数重新校验长度、执行形状与预算后才用作估计。x-only 连续回放使用 `stage1_graph_replay`。Stage1 和 Stage2 共用 tune 文件时，两端都需要能读取对应采样字段的版本。

0.72.1 起可直接沿用扩容前的调优表。65,536 点加权和 131,072 点线性或加权的旧记录保留当时的上限 `max_exp=1048576`，包括显式指定的 131,072 点加权计划。格式 17 之前的表若缺少该列，按当时的上限补齐。新位宽的测量使用当前尺寸表的上限，可与旧记录共存。

新采样用 `sample_phase=1` 表示粗测，`sample_phase=2` 表示精测，`repeats` 独立记录组数。共享自适应采样表时，Stage1 和 Stage2 均须支持格式 18（从 0.72.13 起）。生产选型可读取旧版的整块采样记录。显式调优会按当前协议重新测量。0.71.3、0.71.4 和标记为 `0.72.0` 的预览构建写入的兼容旧采样仍可读取，旧行以 3 组识别粗测、5 组识别精测。重跑时匹配阶段和该阶段的组数，例如从 `2:2` 改为 `2:5` 可复用兼容的两组粗测。提高 `ntt_max_batch` 后，容量改变的窗口重新比较，复用仍适用的样本。

跨 B1 复用时，表中吞吐对应来源 B1。目标 B1 的非零列分布和实际访问的字典槽会变化，窗口排名也可能改变。要独立比较指定 B1 的最佳窗口，可将该次显式调优的 `tune_file` 指向单独的空表。

生产选批按当前预算和 NAF 窗口筛选调优与生产实测的 `iter_per_s`。建表在主机执行时，显存估算计入常驻频谱，GPU 建表工作区仅在走设备建表时计入。

默认 `target` 策略且未启用延迟限制时，请求曲线数在容量内会优先判断能否一次完成。即使历史 Best 的批量大于请求值，只要该记录仍满足当前预算，就可作为峰值参考。若请求批量有兼容记录，直接用其实测吞吐判断。缺少记录且开启运行时调优时，每个可行 NTT 类型沿用吞吐最高的已测形状，按请求曲线数短测两组，单组目标 100 ms。原生 Edwards 使用同一组 NAF 样本，计时统计设备迭代，记录写回调优文件供下次使用。

默认策略下，请求批量的吞吐达到可行峰值的 `[stage1] ntt_batch_target_percent`（1–100，默认 95）时，按请求曲线数执行。需要拆批时，在可执行的实测子批中，以子批峰值为基准，取达到相同比例的最小批量。查表无可用记录、已配置调优文件、运行时学习开启且剩余曲线数超过容量时，按当前容量试跑一个真实子批，其完成曲线计入任务。

`stage1_ntt_batch_probe` 记录开始短测的批量和参考 Best，`stage1_ntt_batch_probe_done` 给出实测吞吐。默认策略还报告峰值、门槛和决定。其他策略把短测结果和其余候选一起评分。`stage1_ntt_runtime_tune` 表示位宽补测，`stage1_ntt_naf_selection` 表示自动选窗，`stage1_ntt_batch_selection` 和 `stage1_ntt_selection` 给出批量和卷积来源。生产样本的 `curves_per_s` 包含标量准备至归一化，部分恢复批次不进入完整排名。

恢复原生 Edwards NAF 批次时，保留断点中的曲线、NAF 窗口和游标。自动选型且运行时调优开启时，缺少当前批量实测的 NTT 类型可以从同设备、同窗口和适用指数的邻近批量借用形状。`stage1_ntt_resume_probe` 将这些候选和已有当前批量候选放在一起，按实际批量执行同一份 NAF 片段，两组各以 100 ms 为目标，按设备吞吐选型。测量写回当前批量，后续恢复可直接查表。 [恢复短测的组目标时间](../../src/cuda/stage1/ntt/selection.cpp#L991) · [默认粗测组数](../../include/ecm/stage1/ntt_length.h#L19)

以活跃批量 B、指数 p、NTT 长度 L 计，主数组需要 `88·B·L + 92·B·ceil(p/32)` 字节，此外还有标量、NTT 常量表和加权表。申请前核算显式分配，Graph 上传后及同步执行后用 `cudaMemGetInfo` 采样空闲显存差；两者较大值写为 `peak_bytes`。观测值以 CUDA 上下文就绪后的空闲显存为基准，受同设备其他进程和驱动分配粒度影响。

#### NTT and transform sizes

下表按各长度的连续位宽上限划分区间。x-only 和关闭收紧界的原生 NAF 使用保守界。原生 Edwards 开启收紧界时采用连续的原生区间，自动选型和显式指定长度都检查该上限。例如 20,480 点的上限为 497,665，497,666 位起使用 32,768 点，497,680 位也归入这一档。[生产选长](../../src/cuda/stage1/ntt/ladder.cu) · [连续上限](../../include/ecm/stage1/ntt_sizes.h)

768 至 393216 点之间的 `3×2^k` 使用三平面加权卷积，P−1 还支持 786432 点。可用 `-tune "ntt,length=6144"` 调优 ECM，或用 `-tune "pm1,length=6144"` 调优 P−1，也可设 `ntt_convolution = "weighted"` 和 `ntt_length = 6144` 固定长度。原生 Edwards 自动选型从 13,313、26,113、63,489 位起加入前三档。6144 至 196608 点在前一档 radix-5 超过连续上限后进入常规候选。启用紧界时，[相邻长度竞争](#相邻长度与交错复测)还可提前引入这些长度。393216 点可显式选用或调优。位宽上限由所用系数界决定。[选型](../../src/cuda/stage1/ntt/selection.cpp) · [三平面卷积](../architecture/NTT.md#stage1-三平面加权卷积)

共享调优表含有 6144 点及以上的 radix-3 行时，读取该表的 worker 需支持这些长度。

RTX 4070 Ti 的两列实测峰值按 tune 记录的卷积类型（`stage1_linear` 或 `stage1_weighted`）和实际 NTT 长度分组。每格先列组内最高聚合吞吐 `iter/s`，再列用未舍入吞吐换算的 `µs/iter = 1,000,000 / (iter/s)`。一次迭代指一条曲线的一列 Edwards NAF。换算值是按批内所有曲线的总列数分摊的设备时间。两列各自在全部代表指数、NAF 窗口、批量、Graph 和粗精测记录中取最大值。峰值列的「—」表示文件中没有该组合的实测记录。其中加权 32,768 点只有四条粗测，111.819 µs 来自 p=401409、单曲线、w12。50 万位批量的实际列吞吐见[同卡生产复测](../performance/STAGE1_MERSENNE_NTT.md#50-万位-edwards-列吞吐与-32768-点热点)。

| N（点） | 分解 | linear 的 p | IBDWT 保守界的 p | IBDWT 原生 Edwards 的 p（常规） | linear 峰值（iter/s · µs/iter） | IBDWT 峰值（iter/s · µs/iter） |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 2 | 2^1 | — | 32–62 | 32–62 | — | 12,888,807 · 0.078 |
| 4 | 2^2 | — | 63–120 | 63–122 | — | 13,015,372 · 0.077 |
| 8 | 2^3 | 32–93 | 121–240 | 123–240 | 8,821,291 · 0.113 | 12,368,138 · 0.081 |
| 16 | 2^4 | 94–210 | 241–464 | 241–472 | 8,498,981 · 0.118 | 11,351,310 · 0.088 |
| 32 | 2^5 | 211–450 | 465–928 | 473–928 | 8,559,514 · 0.117 | 12,015,667 · 0.083 |
| 64 | 2^6 | 451–899 | 929–1,792 | 929–1,824 | 7,596,826 · 0.132 | 7,635,692 · 0.131 |
| 128 | 2^7 | 900–1,827 | 1,793–3,584 | 1,825–3,584 | 5,876,876 · 0.170 | 7,494,857 · 0.133 |
| 256 | 2^8 | 1,828–3,556 | 3,585–6,912 | 3,585–7,040 | 4,095,799 · 0.244 | 5,050,935 · 0.198 |
| 512 | 2^9 | 3,557–7,140 | 6,913–13,824 | 7,041–13,824 | 2,403,454 · 0.416 | 2,884,221 · 0.347 |
| 768 | 3 × 2^8 | — | 13,825–19,968 | 13,825–20,481 | — | — |
| 1,024 | 2^10 | 7,141–13,797 | 19,969–26,624 | 20,482–27,136 | 1,321,532 · 0.757 | 1,562,530 · 0.640 |
| 1,536 | 3 × 2^9 | — | 26,625–39,936 | 27,137–40,192 | — | — |
| 2,048 | 2^11 | 13,798–27,621 | 39,937–53,248 | 40,193–53,248 | 631,014 · 1.585 | 733,599 · 1.363 |
| 2,560 | 5 × 2^9 | — | 53,249–64,000 | 53,249–66,048 | — | 475,357 · 2.104 |
| 3,072 | 3 × 2^10 | — | 64,001–76,800 | 66,049–78,849 | — | — |
| 4,096 | 2^12 | 27,622–53,222 | 76,801–102,400 | 78,850–104,448 | 307,007 · 3.257 | 298,160 · 3.354 |
| 5,120 | 5 × 2^10 | — | 102,401–128,000 | 104,449–129,536 | — | 212,293 · 4.710 |
| 8,192 | 2^13 | 53,223–106,470 | 128,001–204,800 | 129,537–204,800 | 122,121 · 8.189 | 124,402 · 8.038 |
| 10,240 | 5 × 2^11 | — | 204,801–245,760 | 204,801–253,952 | — | 115,796 · 8.636 |
| 16,384 | 2^14 | 106,471–204,775 | 245,761–393,216 | 253,953–401,408 | 54,941 · 18.201 | 57,611 · 17.358 |
| 20,480 | 5 × 2^12 | — | 393,217–491,520 | 401,409–497,665 | — | 57,847 · 17.287 |
| 32,768 | 2^15 | 204,776–409,575 | 491,521–786,432 | 497,666–786,432 | 28,371 · 35.248 | 8,943 · 111.819 |
| 40,960 | 5 × 2^13 | — | 786,433–942,080 | 786,433–974,848 | — | 25,305 · 39.518 |
| 65,536 | 2^16 | 409,576–786,408 | 942,081–1,507,328 | 974,849–1,540,096 | 14,718 · 67.946 | 15,861 · 63.049 |
| 81,920 | 5 × 2^14 | — | 1,507,329–1,884,160 | 1,540,097–1,908,736 | — | — |
| 131,072 | 2^17 | 786,409–1,572,840 | 1,884,161–3,014,656 | 1,908,737–3,014,656 | 6,666 · 150.012 | — |
| 163,840 | 5 × 2^15 | — | 3,014,657–3,604,480 | 3,014,657–3,735,552 | — | — |
| 262,144 | 2^18 | 1,572,841–3,014,633 | 3,604,481–5,242,880 | 3,735,553–5,242,880 | — | 3,127 · 319.840 |
| 524,288 | 2^19 | 3,014,634–5,242,880 | — | — | 1,623 · 616.126 | — |

2026-11-21 的 RTX 4070 Ti 生产快照含 2,358 条 Edwards 分段测量记录，覆盖 36 个卷积类型与长度组合。0.71.5、0.71.6、0.71.10、0.71.11、0.71.12 分别贡献 145、1,007、150、871、185 条。B1=128 有 2,346 条，B1=3,000,000 有 12 条。每条记录含 2 个正式组，每组目标 100 ms，吞吐取正式回放的曲线列数总和除以 CUDA event 总时间。快照未记录功耗和时钟。生产快照归档路径 `data/experiments/stage1_tune_plot/f706de3dc1f5.toml` · [采样与吞吐](#采样与吞吐)

262,144 点加权和 524,288 点线性的峰值来自 0.72.0 在同卡上的补测。p=5242880、tile=12、outer 上限 4、Graph=16，单进程，CUDA event 计时，目标 100 ms/组。B1=128 的加权搜索覆盖 w4–6、batch 1–8，表内最高记录为 w6、batch=4 的两组粗测，五组精调中 w6、batch=3 最高，实测 3122.67 iter/s。线性记录来自 B1=32、w4、batch=2 的两组粗测，五组精调为 1619.88 iter/s。二进制身份、功耗和相同输入的优化前后对照见[宽位实测](../performance/STAGE1_MERSENNE_NTT.md#500-万位的生产吞吐与独立模平方)。加权矩阵归档路径 `data/experiments/stage1_ntt_5m/sweep_5m/tune.toml` · 线性矩阵归档路径 `data/experiments/stage1_ntt_5m/tune_full_linear_final/tune.toml`

线性卷积从 31 到 16 选择最大可用 digit 位宽 `b`，令 `c = ceil(p/b)`，要求 `c·(2^b−1)² < q`，再取覆盖 `2c+1` 的最小二次幂。加权卷积依次检查二次幂与表中的七个混合长度，要求 `N ≤ p`、`b = ceil(p/N) ≤ 31`。保守界为 `2N·(2^b−1)² < q`，原生 Edwards 还能使用规范乘积的 `U(p,N) < q`。这里 `q = 2^64−2^32+1`。长短 digit 的周期随 `gcd(p,N)` 变化，因此个别超出连续上限的指数仍可单独通过系数界。涉及 2XY 频域组合时另查 `4U < q`。[整数系数判定](../../src/cuda/ntt/shape.cpp#L2) · [2XY 融合条件](../architecture/NTT.md#edwards-2xy-第一层频域融合)

`ntt_convolution="auto"` 通常还会比较线性、加权二次幂及能缩短变换的加权混合候选。原生 NAF 的最短档若依赖收紧界，仍与其余合法计划按 NAF 列吞吐比较。混合长度均可采用 radix-5 分解，PFA 是同一长度的互素分解实现；可比较传统 twiddle 与 PFA 的置换成本。显式长度、digit 位宽或 tile 会改变准入条件。[生产候选](../../src/cuda/stage1/ntt/selection.cpp) · [radix-5 实现](../../kernels/cuda/stage1_ntt_radix5.cuh)

## CPU Stage2 大型卷积

给出 B1、实际 B2、线程数和单任务内存，程序就能生成 EDS-GW 与 GWNUM 乘积树的调优矩阵。先用 `preview=1` 核对计划和优先级。去掉它后开始实测，重复同一命令可续测。生产 B2 跨越一个数量级时，建议再用区间补测。中间计划的卷积有时比两端都长。[9 点实测](../performance/STAGE2.md#生产计划与递推)

```powershell
$job = "cpu_polymult,bits=17807,known=42681080757353:16604805228353603082215113,b1=44000000,b2=100000000000:1000000000000,threads=4,memory_mib=4060"
.\ecm.exe -tune "$job,preview=1" --tune-file .\tune.toml
.\ecm.exe -tune "$job,time=120" --tune-file .\tune.toml
```

| 自动参数 | 用法 |
|---|---|
| `b1`、`b2` | 两项一起给出。冒号列出确切端点，短横线如 `b2=100000000000-1000000000000` 取含两端的 9 个对数网格点并去重。只对给定区间做初筛，不做链取整、收益搜索或整曲线调优。 |
| `known` | 仅用于单一梅森指数。用冒号分隔十进制已知因子，逐个验证整除。用余因子规划，在完整梅森载体上测算术。省略时使用完整模数。 |
| `backend`、`d` | 默认 `both` 且自动选 D。可限定 `eds-gw` 或 `gwpoly`，也可固定 D。 |
| `preview` | `1` 只打印计划和任务，不跑卷积、不改表。 |
| `time`、`resume` | 默认不计时限。`time` 是预检后的秒数软预算，当前组会测完并保存。默认跳过同键且样本数够的已测组，`resume=0` 强制重测。 |

**读输出。** `polymult_plan` 给出每个端点的默认计划和内存估计。`polymult_job` 按预计调用次数和变换工作量排序，`plans` 是共用同一测项的计划数。`work` 仅用于排序。`polymult_summary` 统计实测、复用、跳过和待测组数。

- EDS-GW 按满块的 L 和 φ 调优。至少有两个满块且预算允许缓存时，加测预处理与复用。`cache=0` 只测原始卷积。尾块和 home 不单独采样。
- 乘积树覆盖整块归约、P 阶低截断及从 1024 起的二次幂节点。非等长合并的工作量只用于排优先级。每次测量都沿用所属计划的系数 FFT 布局和安全余量。预检或探测超预算时跳过该项。

**手动指定形状。** 可单独测某类卷积，不能与自动参数混用。

```powershell
.\ecm.exe -tune "cpu_polymult,bits=17807,threads=4,eds=102400x34560,tree=8192:16384:31680,repeat=5,memory_mib=4060"
.\ecm.exe stage2 --target cpu -tune "cpu_polymult,bits=17807,threads=4,eds=262144x92160,cache=0" --tune-profile .\tune.toml
```

| 通用及手动参数 | 含义和默认值 |
|---|---|
| `bits`、`modulus` | 默认 `17807`、`mersenne`。梅森余因子填完整承载指数。`general` 用指定位宽的确定性奇数，实际任务须匹配系数 FFT 布局。 |
| `threads` | 默认 4。按实际绑核测，线程不足时跳过该档。`bits` 和 `threads` 均支持冒号列表。 |
| `eds` | `Lxφ`，多个形状用冒号分隔。L 须为库支持的循环长度。`cache=0` 只测原始卷积，默认还测准备和复用。 |
| `tree` | 单个操作数的次数，用冒号分隔。测两个同阶首一多项式的乘法、低截断乘法、一次完整非射影归约。 |
| `repeat` | 默认 3，允许 3 到 31 的奇数。预热后交替正反顺序，保存中位数、最小和最大时间。 |
| `memory_mib` | 默认 4060。按单个探测工作区估算，含操作数、辅助线程、频谱和临时空间。手动模式超预算时停止，已完成的组仍保留。 |

手动模式不指定 `eds` 和 `tree` 时测 `102400x34560` 和 `16384`。只给一项就只测该后端。Windows x64 需要配套的 Stage2 版 `gwnum.dll`。顶层命令用 `shared.tune_file` 或 `--tune-file`，Stage2 入口用 Stage2 调优路径或 `--tune-profile`。

**计时边界。** 直接调用生产运算。EDS 原地覆盖核前缀，准备一次频谱的时间单列。乘积树复用计划。生成输入、分配操作数、恢复被覆盖的系数和 GMP 校验都在计时外。每次检查首、中、末三个系数和 GWNUM 错误标志，舍入误差上限 0.40。按操作原子替换同键的一组结果，保留其他表。

**如何选用。** CPU、实际逻辑核及 P/E 和 SMT 分布、DLL 构建、模数类型和位宽、系数 FFT 布局、ISA、操作和尺寸均须匹配。正常执行只读矩阵。缺表、旧 DLL 或不相容时保留默认路径。手动 B2、D 和预算仍有效。

- `toggle_writes` 比较直接写和经缓冲区写回。`shared_fft` 只在至少两线程、单边次数至少 8192、原本按行分工的大树节点比较协作双遍 FFT。替代项须快过默认至少 5%，且自身最慢一次不超过最快一次的 1.25 倍。复用项比较两次满块的摊销成本。
- EDS 只在预算已允许缓存时比较两种做法。若全程按原始卷积最慢值计算仍比一次准备加各满块最快复用值便宜 5% 以上，就放弃缓存。该门限只比较满块。执行时，[固定输入谱路径](EDWARDS_CPU_STAGE2.md)也可复用尾块。乘积树只替换匹配的等长节点和普通整块归约，非等长、射影、预处理或延迟归一化走原路径。
- `cpu-auto-b2` 的 `polymult_hits` 是胜出计划在组件模型里的报价命中数。`probe_overrides` 是短测切换次数。`kernel_overrides` 统计执行期间的切换次数，排除短测。报价命中可以保留默认内核。详见 [Auto B2](../architecture/AUTO_B2.md) 和[性能实测](../performance/STAGE2.md#大型-polymult-调优)。

### EDS-GW 连续工作负载

要比较缓存和卷积长度，使用 `[cpu_stage2]` 的整曲线调优。`cpu_polymult` 只测卷积组件，自动预检仍按每个端点的默认计划生成。整曲线调优在预算内可另选较短的缓存候选，比较包含递推、核生成和归约的实际运行时间。详见[候选和内存条件](EDWARDS_CPU_STAGE2.md)。

用[配对脚本](../../tools/bench/bench_cpu_eds_pairs.py)复测同一个保存点。`--base-plan` 和 `--candidate-plan` 各接受一个 `D:L`，可以只固定一边。指定计划时不支持 `--forecast`。脚本核对实际 D 和 L，按 A/B、B/A 交替顺序采样。

`samples.jsonl` 的 `kernel_ms` 是最终移位中的递推与核准备耗时，`polymult_product_ms` 合并卷积和乘积归约。融合开关会改变输出归一化的计时归属，跨版本请优先比较后一个合计和整曲线 `seconds`。`fused_terms` 记录融合项数。命中建表复用时另有 `skipped_terms`、`seed_rows`、`saved_lag`。旧版日志缺少的字段留空。[触发条件](EDWARDS_CPU_STAGE2.md)

```powershell
python tools/bench/bench_cpu_eds_pairs.py --base .\ecm.exe --candidate .\ecm.exe --case .\point.save 1000000000000 4 4060 --base-plan 510510:262144 --candidate-plan 510510:196608 --pairs 2 --output data/experiments/eds_fixed_pair
```

梅森余因子任务还需传 `--exponent` 和每个 `--known-factor`。如需固定核心，用 `--affinity`。`steady_ns_per_term` 只计连续满块，每项耗时不能代替整曲线秒数。只有首块或短尾时不会生成该字段。

## GWNUM 系数 FFT 调优

Windows x64 worker 可以用 `-tune "gwnum,length=1152K,threads=1:2:4:8,time=0.25,repeat=2"` 显式扫描 GWNUM。`length` 支持点数、`K` 后缀和冒号分隔的长度列表。`threads` 是每轮可用的逻辑线程数，`time` 是每次采样的秒数。未指定 FFT 长度或指数区间时测 `1152K`。可用 `exp` 为单个长度指定梅森承载指数，默认用 `17 × FFT 长度 + 1`。Stage1 和 CPU Stage2 的命令都从程序旁加载带 FFT 基准接口的 `gwnum.dll`。基准按 `shared.cpu_affinity` 的实际 CPU 池运行，自动池优先用每物理核的一个线程。

`exp=A-B` 按当前 `gwnum.dll` 支持的原生循环 FFT 选长度。上界按 `17 × FFT 长度 + 1` 向上取到第一个可用长度，使末档的实测指数至少达到 `B`。例如相邻可用长度为 1280 和 1536 点时，上界 `25000` 对应 1536 点，测试指数为 `26113`。区间模式需要带长度查询接口的 DLL，省略 `length`。用 `--worker` 指定调优记录和绑核配置。建议将整段调优参数用成对引号括起。

```text
ecm -tune "gwnum,length=4K,threads=2:4,time=1,repeat=3" --worker 3
ecm -tune "gwnum,exp=5000-50000,threads=2:4,time=1,repeat=3" --worker 3
```

`single` 用指定线程协作处理一个 GWNUM 值。`coefficients` 用同样数量的单线程 GWNUM 上下文并发处理独立系数，并报告合计吞吐。二者都反复执行前向和逆向 FFT，按每秒变换数计，测量结束检查舍入和余数往返。扫描按同一长度枚举库提供的 Pass1、Pass2、缓存行倍数和实现。结果使用 `[cpu_gwnum_fft]` 的独立 `matrix`，记录库指纹、实际绑核、承载指数、布局、模式、采样数、变换吞吐和舍入误差。Stage1 写入 `shared.tune_file`。Stage2 沿用其调优文件路径及 `--tune-profile` 覆盖。

CPU Stage2 ABI 6 为原生梅森系数 FFT 查找同 CPU 型号、库指纹、FFT 长度及线程拓扑的 `coefficients` 样本。线程拓扑由 `p_threads`、`e_threads`、`p_smt`、`e_smt` 匹配，`logical_cpus` 记录样本的实际绑核。调优写回时，矩阵优先按 `fft_length` 从小到大排列，同一 CPU、库、拓扑、长度、承载指数、实现、模式和线程数只保留吞吐最高的合格样本，并合并旧表中同键的记录。

Stage2 优先试吞吐最高的布局，由 GWNUM 重新检查精确长度、Pass 布局及多项式安全余量。乘积树候选数允许时保留一项默认 FFT 计划，让 `[cpu_stage2]` 用整曲线时间比较 FFT 实现、D/P 和 F 树布局。EDS-GW 另按 D 与 polymult 长度预检，记录独立的整曲线样本。显式 FFT 实现的样本带可选 `fft_impl`。缺少匹配项、旧 DLL 或布局未通过安全检查时使用默认 FFT。[CPU 自动选型与后端调优](EDWARDS_CPU_STAGE2.md#运行时调优)
