# Edwards 统一存档与 CPU Stage2

CPU 与 GPU Edwards Stage1 均生成 `METHOD=ECM-EDWARDS-AM; VERSION=1; SCALAR=48LCM` 多曲线文本 save。统一宿主默认从 4096 bit 起优先选用 GWNUM 系 CPU 后端。CPU 的 `auto` 在乘积树与 EDS-GW 之间学习并择优。可通过 [位宽规则或 worker 配置](STAGE2.md#选择运行设备) 选择 GPU 或 libecm。宽位完成曲线实测见 [CPU Stage2 位宽对照](../performance/STAGE2.md#cpu-宽位分区矩阵)。

## 构建与运行

Windows x64 CPU 本机构建使用 MSVC、CMake、GMP 与本地 GMP-ECM 源码。CPU 包包含 `ecm.exe`、`gwnum.dll` 和 `gmp-10.dll`。

```powershell
.\tools\build\build_cpu_local.bat
.\build_local\cpu\bin\ecm.exe stage2 --hardware cpu --version
```

该命令显示 CPU Stage2 版本、加载的 DLL 构建指纹、Stage2 ABI、GWNUM 版本和 CPU 指令集。计算后的内部 JSONL 中，`fft-description` 和 `polymult-isa` 记录所选系数 FFT 与外层 polymult。静态对照使用 `tools/build/internal/build_cpu_stage2.ps1 -GwPoly -Build build_dev/build_cpu_stage2_static`。

本机依赖为 GMP-ECM `7.0.6-dev`，上游提交 `17b5cdf1536b96fce4a7b92832f57f9028fbe570`。构建使用通用 GMP limb 路径及 OpenMP，不依赖上游 MPIR/YASM 汇编工程。实现入口为 [CPU Stage2](../../src/application/stage2/cpu_driver.cpp)、[严格存档读取](../../include/ecm/io/save.h) 和 [依赖构建](../../tools/build/internal/ecm_libecm.cmake)。

Ubuntu WSL 2 的 CPU 独立版使用 Linux libecm，支持直接读档和 Edwards worktodo；构建入口与交接示例见 [WSL 2 本机构建](BUILD.md#wsl-2-本机构建)。

典型交接：

```powershell
ecm_cuda.exe --curve ed --hardware gpu -d 1 -sigma 17 -gpucurves 4 -save ed.save 1000 1000
ecm_stage2.exe --save ed.save --b2 100000000 --results results.jsonl --submission results.json.txt --exponent 127
```

Stage1 的 N 由标准输入提供；上例的 `--exponent 127` 仅适用于保存的 N 确实等于 2^127−1。一般整数可省略 exponent；梅森余因子必须显式提供 `--exponent P` 和可重复的 `--known-factor DECIMAL`，程序验证 `(2^P−1)/∏known-factors = N`，不会按位宽猜指数。输入存档与结果文件不能指向同一个文件。

`--backend auto|ntt|plain|gwpoly` 默认 auto。静态构建或加载到兼容 Stage2 DLL 时，auto 选择 gwpoly。DLL 缺失或只有 Stage1 导出时，显式 gwpoly 报错，auto 沿用 libecm 的 `NTT_SIZE_THRESHOLD=30`，不超过 30 个 GMP limb 使用 NTT，更宽使用 plain。显式选项可覆盖。GW 后端直接调用算术库，由本项目生成点序列、F/G 产品树、Newton 倒数、模 F 折叠和 scaled 下降，不启动 Prime95。

`--threads` 默认 1。单曲线模式下，gwpoly 在线程间分配点序列与底层产品树并调用 polymult 的多线程乘法；各线程独立持有 GW 上下文及可能被原地变换的点常量。当总线程数 `>= 2`、待执行曲线 `>= 2` 且采用 `eds-gw` 或 `gwpoly` 时，CPU Stage2 支持**同进程多曲线并发**（TOML `[stage2]` / `[worker.N]` 的 `stage2_cpu_curve_workers = "auto"|1..1024`，CLI `--curve-workers auto|1..N` 优先，默认 `auto`）。libecm 的 `--threads` 仅设置 OpenMP 上限：plain 主路径串行，NTT 只有局部表示转换并行，核心 NTT 并行仍关闭，且 libecm 与纯 C `eds` 严格保持单曲线串行。

### 同进程多曲线并发（`stage2_cpu_curve_workers` / `--curve-workers`）

中短位宽与中等 $B_2$ 下，单条曲线开多线程受限于递推同步与缓存行切换，多核扩展效率低于多曲线独立并行。CPU Stage2 在 [cpu_driver.cpp](../../src/application/stage2/cpu_driver.cpp) 提供预算感知的同进程多曲线并发调度，并在 [gwpoly.cpp](../../src/cpu/stage2/gwpoly.cpp) 与 [gwnum_isa_mask.h](../../src/cpu/gwnum/gwnum_isa_mask.h) 串行保护 GWNUM 31.6 生命周期调用（`gwinit`/`gwsetup`/`gwclone`/`gwdone`）。

- **配置与优先级**：在 `[stage2]` 或 `[worker.N]` 设置 `stage2_cpu_curve_workers`（默认 `"auto"`，整数范围 `1..1024`）；命令行 `--curve-workers` 优先于 TOML。
- **自动选型（`auto`，默认）**：按实际总线程数 $T$、待算连续同 $(N, B_1)$ 曲线数 $R$ 与总内存预算 $M$，优先从大到小枚举整除 $T$ 的并发度 $C$（保证 100% 核心利用率；若 $R < T$ 且单波核心利用率 $\ge 75\%$ 则允许 $C=R$），以 $(T/C,\, M/C)$ 做多候选预检（允许 `eds-gw` 产出频谱缓存候选 `eds_cache=1`，并择优对比）并与全预算 $1\times T$ 基线比较：
  - **`eds-gw`**：若切分后保持相同的 $(D, L, \text{eds\_cache})$，或未丢失频谱缓存且预估工作量增幅不超过 25%（$C\ge 4$）/ 18%（$C<4$），或即便丢失缓存但工作量增幅不超过 12%（$C\ge 4$）/ 6%（$C<4$），则采用该并发度 $C$。
  - **`gwpoly`**：若切分后保持相同的 $(D, P, \text{f\_tree\_splits})$，或未从完整 F 树退化为分段树且预估工作量增幅不超过 20%（$C\ge 4$）/ 12%（$C<4$），或分段后增幅不超过 10%（$C\ge 4$）/ 4%（$C<4$），则采用该并发度 $C$。
  - 若所有 $C\ge 2$ 均会导致显著退化（例如宽位深 $B_2$ 吃满总预算），自动回退至 $1\times T$ 串行执行，避免负优化。调度结果通过 `stage2_curve_schedule: backend=... mode=... reason=...` 记入日志，便于排查回退原因（如 `auto_b2_trial`、`reserved_recovery`、`single_curve_remaining`、`split_work_exceeded(...)` 等）。
- **显式控制与回退边界**：`--curve-workers 1` 强制串行；`--curve-workers N` 显式要求最多 $N$ 条并发曲线（每槽分配 $\max(1, T/C)$ 线程与 $\max(1, M/C)$ MiB）。以下场景自动保持 $1\times T$ 串行：`--dry-run`、`--gw-check`、`--selftest-gwpoly`、显式 CLI 调优采集（`--tune-profile` / `--cpu-tune-candidates` 且开启 `tune_runtime`）、`Auto B2` 试探采样曲线、以及历史 checkpoint 遗留的在途 `reserved` 恢复窗口。
- **跨拓扑运行时调优与持续更新（`tune.toml` `format = 5`）**：当 `stage2_cpu_curve_workers = "auto"` 且启用 `tune_runtime_enabled = true` 时，主协调器按各拓扑当前预算下选出的**精确候选计划**查询 `tune.toml`，在所有通过预算预检的拓扑（含 `1×T` 基线及各合法 $C\times t_c$）之间用满载波次（每波 $C$ 条完整 NF 曲线）自动对比实测**等效单曲线时间** $t_{\text{eff}} = t_{\text{slot}} / C$；当提高内存上限解锁了新的每槽计划（如更大 $D$ / 长度或开启 `eds_cache = 1`）时，新计划未在 `tune.toml` 测满 `repeat_min` 次，会自动重新触发探索并更新选型。样本补足并拉开差距后锁定实测最快拓扑（`reason=auto_measured_best`），并在后续满载波次持续刷新最佳耗时。`[cpu_stage2]` 使用 `format = 5`，在 `best_seconds` 后紧接 `curve_workers` 与 `slot_seconds` 两列（`threads` 保持 Worker 总核数，`best_seconds` / `mean_seconds` 存等效时间 $t_{\text{eff}}$，`slot_seconds` 存单槽墙钟），向下兼容只读 `format = 2/3/4` 及旧列序 `format = 5`（旧行默认 `curve_workers = 1`）。
- **绑核、检查点与 GUI 多批次展示**：当配置了 `cpu_affinity` 时，进程逻辑 CPU 池按槽均分并经 `SetThreadGroupAffinity` / `sched_setaffinity` 绑定到各并发工作线程（`T/C=1` 时每曲线独占 1 核零迁移）；各线程独立安装只读 `polymult` 规则，满载稳态观测由主协调器单点原子写回 `tune.toml`。队列模式与带 checkpoint 的 `gwpoly` 支持乱序完成立即提交与断点恢复；无 checkpoint 的 `eds-gw --save` 比较模式在主协调锁内按原始行序缓冲提交，保证 JSONL 与标准输出顺序一致。日志发射 `stage2_curve_schedule:` 与 `stage2_queue: workers=C threads_per_curve=T/C memory_mib_per_curve=M/C`，阶段与批次事件附带 `curve=<ordinal>`；GUI（v2 与 v3）在多曲线并行时使用与 CPU Stage1 一致的多批次聚合进度条与可折叠子曲线列表展示，并按实际剩余并行度修正任务 ETA。实测加速比见 [CPU Stage2 同进程多曲线并发实测](../performance/STAGE2.md#cpu-stage2-同进程多曲线并发实测4k20k-梅森素数4p-核)。

`--b2` 使用精确十进制整数，必须大于所选记录 B1。libecm 入口限制为 10^12，gwpoly 的整数规划范围为 10^15；后者不是最大界限的性能资格，当前实际完成的正确性界限为 B2=2.6×10^12、N=M347。单 worker 主机内存预算由 `stage2_cpu_memory_mib`（兼容旧名 `cpu_memory_mib`，同表共存报错）或 `--memory-mib` 指定，默认 **4096 MiB**；实际执行前额外检测主机剩余可用内存（预留安全余量），取较小值封顶并告警。该预算用于规划工作区，不强制截断进程全部运行时开销。GW 以实际 FFT 布局估计 F 树、G 工作区及临时系数，自动选择平滑 D；`--d D` 可固定偶数 D（6…20,000,000），P=φ(D)/2，预算不足拒绝执行。自动选择是静态成本估计，未保证最快。

自动规划在最终 D 比试探轮更小时，会按最终的 P 重新选取满足 GWNUM 安全余量的 FFT 长度，再按该布局复核内存预算。紧凑布局的评分计入实际 giant 区间和分母批次，普通系数的评分还计入 F 树打包及解包成本。常用 D 全部超预算时，补测 D=18、12、6。估算分别覆盖初始化、G/H 主循环和下降时同时存活的数组，另外计入线程工作区、多项式 FFT 暂存及分配余量，FFT 安全检查换档后重新计算。`gwpoly-plan` 报告完整、分段或紧凑布局、单个系数的估计字节和顶部保留分裂次数，`planned_mib` 为布局估值。调优候选与显式 D 均使用同一准入条件。[CPU 规划源码](../../src/cpu/stage2/gwpoly.cpp)

从至少 1,048,576 位的梅森承载存档恢复时，CPU Stage2 可通过 DLL 的 Edwards 初始化接口重建曲线。求逆与因子检查仍针对实际 N。接口不可用或加速构造失败时，由 GMP 重算并按原顺序分类。调试日志 `cpu_stage2_curve_setup` 中的 `gwnum=1` 表示本曲线使用了加速构造。[曲线恢复](../../src/application/stage2/cpu_driver.cpp#L383)

完整 F 树按层连续保存各首一多项式的低次系数，整棵树的根另存首项 1。分段下降只重建该段根以下的树行。同一父节点下，两个待重建段的根数相等时，右段复用左段的系数行并重新计算系数。Newton 倒数只计算每次扩展的新系数。缩放后的根余式直接作为最终叶数组。每个父节点用一次 polymult 调用共用父变换，两个孩子分别覆盖原行中自己的区间。下降预算计入这一个输出行，并另留两个系数行的 GW 分配余量。最后一对线性因子直接用乘加计算两个叶值。

紧凑布局把 baby 根和 F 树顶端两层的低次系数存为内存中的定长二进制余数。主循环用原生 GW 格式的 F 根。下降时按需解包兄弟多项式，逐段还原 baby 根并重建子树。宽 FFT 的保留子树按层并行下降。自动规划优先检查整块 giant 分母的预算。整块超预算时可采用半块分母，依次生成两个批次并共用完整的 G 根行。若默认选中半块，tune 会优先纳入一个评分接近的整块候选。`gwpoly-giant` 的 `denominator_batch` 报告分母容量。[2T 整块对照](../performance/CPU_GWPOLY_STAGE2.md#2t-紧凑整块分母)

紧凑 F 树打包和解包时，把同一行系数分给多个线程，每个分工线程至少分到 32 个系数，线程数受任务设置约束。`gwpoly-ftree-conversion` 分别报告 `pack_seconds` 和 `unpack_seconds`。这两项分别已计入 F 建树和下降用时。[分项性能对照](../performance/CPU_GWPOLY_STAGE2.md#紧凑-f-系数打包与解包)

紧凑布局的同批 giant 分母在多个线程各自完成前缀乘积后合并，只对总乘积调用一次 GMP 求逆。配置 4T 且使用紧凑半块时，每批 giant 最多分为三段，以减少种子梯形开销。G 树和 H 折叠沿用各自的线程策略。`gwpoly-giant` 报告 `lane_limit`。`gwpoly-giant-timing` 累计步进、归一化和 GMP 求逆的线程秒，并报告求逆次数。各线程耗时可重叠，giant 墙钟见 `gwpoly-phases`。[紧凑半块的分工对照](../performance/CPU_GWPOLY_STAGE2.md#4t-紧凑半块的-giant-分工)

配置 2T 且系数 FFT 长至少 65536 时，baby 点的并行粒度从每段 256 根降至 128 根。满足算术安全余量的 AVX-512 紧凑布局在同样条件下延后 H 折叠低项的归一化，使低项直接进入下一次多项式乘减。[2T 宽系数对照](../performance/CPU_GWPOLY_STAGE2.md#2t-宽系数分工)

在能减少至少一个 G 块时，CPU 只遍历原 giant 网格的高位后缀，保留原终点和小素数检查。日志 `gwpoly-range` 给出原起点、当前起点与终点。后缀发现因子或分母／GCD 饱和时，释放工作区，按完整区间重算后再交付因子或报告错误。中断和舍入错误直接上报。[覆盖与因子恢复](../reference/ECM_STAGE2_RELOCATION.md)

### 将 B2 扩展到整块

`--b2 5000-8000` 和两种 Stage2 队列格式均支持区间。GWNUM 用 5000 规划巨步起点和整块凑整，libecm 把 5000 传给 `B2min`。两者都保留存档的 Stage1 B1 和曲线终点。[区间规则](STAGE2.md)

CPU gwpoly 与 EDS-GW 默认将 B2 扩展到整块。需要精确请求边界时，在 `[stage2]` 中设置 `b2_round_chain = false`，或传入 `--b2-round-chain 0`。CLI 优先于 worker 配置。直接读档和 worktodo 共用预检与执行。gwpoly 需要 Stage2 ABI 4 提供 D/P 预检，EDS-GW 需要 DLL 的 EDS 调优和固定计划接口。libecm 的 plain、NTT、独立 RNS EDS 和缺少预检接口的 DLL 使用精确请求 B2。

EDS-GW 用已选 D 和多项式长度 L 计算尾块。设 `zmax` 为轮表最大偏移，`m₁` 为最后一个 giant 的索引。从 home window 结束或请求区间的起始 giant（取较大者）起，每个中间乘积覆盖 `L−φ(D)+1` 个 giant。补满最后一个已需要的块后，实际 B2 为 `m₁·D+D/2−zmax`，同时受搜索上限与内存预检约束。请求完全落在 home window 内，或完整尾块无法通过上限、内存预检时，沿用请求界限。固定 B2 的自动后端横向比较仍按同一个实际端点执行。

每个已通过内存预检的候选 D 按其 P 和高位后缀单独求实际 B2。若已有 K 个 G 块且尾块不足 P 个点，先将末端向上移尾块缺少的点数，再按新终点复核后缀起点，直到同样的 K 块恰好容纳 K×P 个点。实际 B2 取最后一个中心还能覆盖的最大整数，即 `last×D+D/2−1`，受 CPU 上限 10¹⁵ 和已启用的 AutoB2 上限限制。空网格或原本已满的尾块沿用请求值。显式 D 若无法在上限内补满，会在算术前报错。额外覆盖可以找到请求以外的因子，也会增加 giant 点运算量。CPU 仍需明确的请求 B2，可来自 CLI、配置、工作行或 B2 比率。

日志 `gwpoly-bounds` 记录请求、实际 B2 及 D/P。内部 JSONL 的 `stage2-engine.requested-B2` 和 `actual-B2` 保留二者，顶层 `b2`、公开单曲线结果和完成回执使用实际 B2。队列检查点保留原任务的请求边界。任务末尾的 NF 汇总沿用最后一条计入曲线的实际 B2，逐条界限见内部 JSONL。不同 D 可以得到不同实际界限；tune 每个候选只读取其实际 B2 的样本，兼容已有相同几何的记录。默认凑整与精确界限的性能对照见[四组整块实验](../performance/CPU_GWPOLY_STAGE2.md)。

### 多项式执行与阶段计时

Baby 点按互素剩余类做 Montgomery 差分递推。每线程平均分到至少 512 个根时，步长取 gcd(D, 30)，只启动与该步长互素的剩余类。步长为 2 的布局和较短的切片沿用奇数链。各线程保留自己的种子并把点写到原来的根序位置，随后批量归一化。启用 `--gw-check` 会打印步长，并用独立梯形复核各切片或剩余类的首、中、末三点。

CPU 续算重构大梅森数或显式梅森承载的 Edwards 曲线时，复用 Stage1 的梅森折叠归约。单条存档记录的重构跳过 σ 前缀缓存，求逆和因子判定仍在存档的实际 N 上执行。`--log-level debug` 的 `cpu_stage2_curve_setup` 记录重构用时和实际归约路径。

在单线程 AVX-512 上，系数 FFT 长度达到 15360 且原生循环梅森 FFT 的舍入余量足以容纳两组系数乘积和时，通用 H 折叠只归一化 HG 的高段来求商。低段保留在频域，直接传给低项乘减。其他布局在求商前归一化整个 HG。未使用零填充 FFT 的小数组和受影响的缩放布局使用独立乘法、减法，避开 GWNUM 31.6 融合乘减对数据头的越界读取。`--gw-check` 会通过 `deferred_low` 报告实际分支。[H 折叠和 baby 点实测](../performance/CPU_GWPOLY_STAGE2.md#0699-h-折叠和-baby-点)

H 缩放只计算低段乘积，将输出按下降所需的逆序直接写入系数槽。若仅有一个短 G 块，输入只取 H 的有效长度，缩放余式的其余高次系数补零。

Giant 点直接写入 P+1 槽的 G 缓冲区。每段归一化先取分母乘积的负逆元，输出带符号的横坐标。对相邻两项 a、b，就地写入 ab 和 a+b，得到首一二次因子 (X+a)(X+b)。奇数尾保留最后一项。每个建树线程只需一个临时 GW 数。单线程在实际块长至多 20160 根时，按 GW 系数大小选取 2、4、8、16 或 32 根。当 4 根能放入 256 KiB 时，先在每个连续小片内完成低层乘法与归一化，再逐层合并片根。超出分片范围的块、两根一片以及分段 F 树重建使用逐层合并。启用 `--gw-check` 时，`gwpoly-gtree` 打印实际根数和片长。上层父节点覆盖两个子节点所在区间，单独的尾节点留在原位。首个满块用 `G−F` 初始化 H，后续块在 G 和 H 中复用乘积、商及余式的空间。分段 F 树的子树根也采用原地合并。最后一次折叠后释放 G 缓冲区，准入继续按上述临时空间余量估算。[宽位内存与耗时对照](../performance/CPU_GWPOLY_STAGE2.md#giant-点g-树和-h-折叠)

多线程下，`gwpoly` 在 `Context` 内懒初始化并整条曲线复用常驻 `WorkerPool`（避免每层重复创建 OS 线程与反复 `gwclone`/`polymult_init`/`gwdone`）。F 树构建、G 树构建与 F 树下降在顶层稀疏节点（`< threads`）使用多线程 `polymult`，在到达足够并发的子树层后一次性派发给常驻 worker 执行无层间同步的子树级并行：`retained_ftree` 与 `descend` 按原子抢占执行缓存局部 DFS，G 树在 `fft_length < 65536` 时按 L2/L3 预算动态选择均衡子树块与片长并行建树；`fft_length >= 65536` 且满足宽位分片门槛时继续使用 32 根宽位分片，达到批量归一化门槛的长行沿用逐层处理。[4P 与 4E 对照](../performance/CPU_GWPOLY_STAGE2.md#宽位-g-树低层并行)

完成常规多项式路径时，DLL 的 `gwpoly-phases` 行分别报告 baby 点、F 建树、倒数、giant 点、G 建树、H 折叠、H 缩放、下降和叶积至整体 GCD 的秒数。`gwpoly-descent` 的 `ftree_rebuild_seconds` 是 descent 中用于分段重建的时间，完整 F 树报告零。阶段图使用完整 NF，读档、发布与进程启动在引擎计时之外。[Prime95 阶段对照](../performance/CPU_GWPOLY_STAGE2.md)

Stage2 ABI 3 起会在曲线内输出规划、baby 点、F 树、倒数、giant 循环、下降和 GCD。设置 `log_level = "phases"` 可查看阶段，`"batches"` 另显示 giant 批次和估算剩余时间。GUI 直接消费同一进度事件，队列模式也写入共享日志。批次进度按本次执行范围计数，命中后重放原范围会重新计数。libecm 仍按曲线报告。

梅森承载在 AVX-512 或 FMA3 上对 baby 和 giant 差分链使用融合乘减。开启 `--gw-check` 时，每个点生成线程用独立的标量梯形算法重算本段首、中、末三个 baby 点，以 GMP 核对射影等式。另用 GMP 直接累乘三个 baby 点对应的全部 giant 差值，与最终叶值比较；结果中的 `checked-values` 统计这一组叶投影。默认计时关闭校验。`--d` 和 `--gw-check` 要求显式 `--backend gwpoly`。`--selftest-gwpoly --threads 4` 独立验证复合环上的多项式算法，无需 save。`--dry-run` 只检查文件和目标元数据，不执行完整算术与内存规划。

每段 giant 链用一次梯形同时取得相邻种子。系数 FFT 长度达到 65536 时，每段按至少 64 个点分工，较短 FFT 保持 256 个点的门槛。`--gw-check` 还用原 Stage1 终点直接重算每段 giant 链的首尾点。[宽位对照](../performance/CPU_GWPOLY_STAGE2.md#m3033533-的-3033447-位余因子)

```powershell
ecm_stage2.exe --save ed.save --backend gwpoly --threads 4 --memory-mib 4096 --b2 2600000000000 --exponent 347
```

上例要求保存的 N=M347；余因子须另给实际已知因子。未提供 exponent 时调用 GW 一般模数设置接口；提供并通过目标关系检查时，在原 M=2^p−1（p 为原始梅森指数）上执行 GW 乘法，所有求逆、GCD、直接验证和因子仍针对实际 N。FFT 按最大多项式尺寸预留误差余量，运行检查 GWNUM 错误及最大舍入误差≤0.40；超限报错，不生成当前 NF。当前没有自动换大 FFT 重算或曲线内部检查点。

直接运行 `--save` 时，`--skip N --curves K` 选择有效记录范围。Ctrl+C 或停止事件可中断当前曲线；重新启动时用 `--skip` 指定已完成数。提交账本按数学工作去重，逐曲线 JSONL 可能包含重复运行的记录。

## 运行时调优

默认 `cpu_backend = "auto"` 先预检两个后端，再交替用正常完成的无因子曲线补足计时。每个候选先补足采样门限，再按同一实际 $B_2$ 下的整曲线最短耗时比较。开启 B2 凑整时，用乘积树默认计划的凑整端点作为两边共同的比较端点。两边用同一算术内存预算和线程数。缺少实测时从 GWNUM 乘积树开始，旧 DLL 仍可按现有乘积树方案运行。可显式选 `gwpoly` 或 `eds-gw`，分别只调所选后端。

`cpu_tune_candidates` 可在 `[stage2]` 或 `[worker.N]` 设为 1–16，默认每个后端最多 5 个计划。设为 1 时两个后端各保留一项。`gwpoly` 在实际 FFT 和内存预算下比较 D 与 F 树方案。ABI 5 可给同 D 的低内存分段方案和能减少 G 块的较大 D 分段方案预留名额。`cpu_tune_dense_d` 控制乘积树是否扩展 D 搜索。`eds-gw` 比较 D、polymult 长度和递推路数。每个候选独立预检系数 FFT、实际工作区和频谱缓存。

**EDS-GW 整曲线调优。** 首选计划保持保守的 D 和 L 排序。若交错计划未缓存、L 至少 49152 且能跑两个满块，候选上限至少为 2 时，优先尝试同 D、同路数的较短缓存计划。候选长度从覆盖两倍 φ(D) 的最小受支持长度起。只有满足下方源数组复用条件、估计变换工作量更少且通过精确预检的计划才参与。实际胜负仍由 `[cpu_stage2]` 整曲线样本决定。没有合适候选时继续比较递推路数和其他轮。固定 L 或 `--gw-check` 不主动增加这一项。

**直接复测。** 对 `--backend eds-gw --save` 同时指定 `--d`、`--b2` 和 `--eds-length` 可固定卷积长度。该模式使用给定 B2，不接受显式开启链取整，不训练或选择整曲线记录。仍使用兼容的系数 FFT 和 polymult 调优记录。长度不合法或预算不足时报告错误。

```powershell
.\ecm.exe stage2 --target cpu --backend eds-gw --save point.save --b2 100000000000 --d 163590 --eds-length 102400 --threads 4 --memory-mib 4060
```

`cpu_eds_interleave = "auto"` 是 EDS-GW 的默认递推设置，可在 `[worker.N]` 覆盖。`0` 搜索普通窗口，`1` 仅搜索交错计划并继续调优路数。CLI `--eds-interleave auto|0|1` 优先。EDS-GW 调优、整块取整和回放使用支持指定及报告实际路数的 `gwnum.dll`。程序在记录样本前核对执行的路数和频谱缓存模式。计划日志显示 `lanes=`，JSONL 显示 `eds-lanes` 和 `eds-cache`。

**EDS-GW 的内存预算**覆盖引擎工作区。`planned-bytes` 包含固定开销和 home、最终移位两阶段的较大峰值。进程还会加载程序和库，工作集可能超过这个数。固定 D 和 L 回放时，先核对几何条件，再用实际 FFT 布局检查字节预算。超预算的计划不能执行。

**窗口内乘积。** EDS-GW 只累乘请求区间与 home 窗口的交集。即使请求全部落在窗口内，也会在至少 2 个线程、至少 512 项时分段并行，每段至少 256 项。其余情况串行。窗口乘积、移位中的乘积和卷积输出归约都复用各分段的线程临时区，无需再分配局部积数组。`home product` 记录实际项数和毫秒数，已计入 `final shift took`，不计入首个卷积块。

进入最终移位时，窗口内乘积已经完成。各线程原地缩放成对的反射项，复用 home 输出作为卷积源系数，省去一次整行分配。峰值仍由最大阶段决定。

设 $h=\varphi(D)$，有 $K$ 个最终移位目标，卷积长度为 $L$，则每块最多输出 $M=\min(K,L-h+1)$ 项。下表只列最终移位的主要残基槽，固定开销、频谱和临时区另计。

| 递推 | 残基槽估算 | 复用方式 |
|---|---:|---|
| 普通 | $2M+5h$ | 中间积写回卷积核前部，保留块间重叠项 |
| 交错，路数为 $r$ | $M+3h+12r$ | 同样复用卷积核，下一批的四行空间先存本批前缀积 |
| 交错，源数组复用 | $M+2h+12r$ | 预处理后由原系数数组保存逆元延迟环 |

有至少两个满块且预算允许时，满块可共用输入谱。通常尾块按实际卷积核所需最短长度独立计算。

**源数组复用。** 交错递推、缓存输入谱、$L\ge49152$ 且至少两个满块时，若无尾块、尾块至少占满块的 7/8，或已有至少 12 个满块，就固定使用相同长度的输入谱。预处理后释放源数组或用它保存逆元。尾块缺少的系数指向只读零值，只输出实际需要的中间项。`--gw-check` 保留原数组用于 GMP 校验，按较大工作区重新预检。home 决定峰值时，最终移位省下的内存可能不改变进程峰值。[实测与复现](../performance/STAGE2.md#eds-gw-连续卷积和内存复用)

`EDS GWNUM blocks` 显示首个满块、后续满块总时间和尾块时间。每块包括递推、卷积、乘积归约。首个满块含一次频谱准备和递推种子恢复。若只有短尾，种子恢复计入尾块。直接保留逆元时，复制开销已在建表阶段计入。`fixed spectrum` 中的 `prepare_ms` 已计入首块，`rows_reused` 是预处理后省下的源残基数。

**home 窗口。** 源窗口长度 $n$ 为偶数时，同一递推序列错开 $n$ 项。第 $i$ 个卷积核系数正好等于第 $i+1$ 个输出需要的乘积比。前 $M_{home}-1$ 个系数借用输出行，只为末尾 $n$ 项分配残基。奇数长度仍单独生成两列。

| 最后一级条件 | 主要残基槽 | 执行方式 |
|---|---:|---|
| $h$ 不能被 4 整除 | $7h$ | 奇数源窗口 |
| $h$ 能被 4 整除 | $5h$ | 整行复用 |
| 整行超预算且满足分块条件 | $4.5h$ | 保留完整输出行，两次生成半行 |

分块要求实际模数至少 4,096 位、$h\ge4096$ 且能被 4 整除、$K\ge16h$。这是为摊薄额外递推成本设置的选型条件。规划器还会计入保留槽和固定开销。两半仍放不下时，自动搜索改选其他形状，固定计划按预算拒绝。

**长卷积与跨曲线复用。** GWNUM 31.6 的 AVX-512 多项式内核按缓存字节数选择单遍或两遍 FFT，并决定线程间分配独立数据行还是共同变换一行。EDS-GW 对多线程计划（`threads > 1`）在多项式长度超过 8,192 时提前按 `sizeof(double)` 换算切换阈值并缩放 `max_pass2_size`，使 16K–48K 卷积也能进入缓存友好的两遍与多线程 FFT；单线程计划维持 49,152 保护线以保留单遍低开销。原生梅森模数的 AVX-512/FMA3 缓存计划全位宽启用输出融合归约（`POLYMULT_NO_UNFFT` + `reduce_middle`），并在 `threads > 1 && lanes >= 32` 时启用单趟流式逆元递推。每个工作线程在相同模数、端点、预算与 ISA 条件下跨曲线复用 `eds_plan` 与 `gwhandle`/`pmhandle` 上下文（宿主在线程与进程退出前显式调用 `ecm_gw_eds_clear_thread_cache_v1` 释放），大幅削减连续曲线的重复初始化耗时。[实测数据](../performance/STAGE2.md#eds-gw-并行瓶颈分项优化实测4p-核4k20k-梅森素数)

启用运行时调优时，优先补测记录数低于 `cpu_tune_repeat_min` 的候选。最快结果相差小于 `cpu_tune_time_gap` 时，先补采样较少的竞争方案，直到差距拉开或达到 `cpu_tune_repeat_max`。相同 D 的完整树和分段树各自记录。ABI 6 可用 `[cpu_gwnum_fft]` 中同 CPU、同库和同 P/E、SMT 拓扑的并发样本选出 FFT 布局，候选数允许时保留默认 FFT 计划作整曲线对照。试用候选遇到算术或分配失败时，本进程移除该 D、树布局和 FFT 的组合并重试该条曲线，重试不计入观测。启用 B2 取整时，重试需为当前模数和请求边界选到另一项已通过预检的计划。调优耗用正常的无因子曲线，候选越多，填满各自样本需要的曲线越多。[GWNUM 显式基准](TUNE.md#gwnum-系数-fft-调优)

```toml
config_version = 4

[shared]
tune_file = "tune.toml"

[stage2]
cpu_tune_candidates = 5
cpu_tune_dense_d = true
cpu_tune_repeat_min = 3
cpu_tune_repeat_max = 10
cpu_tune_time_gap = 0.10
tune_runtime_enabled = true
```

路径默认位于 `ecm.toml` 旁，支持 worker 覆盖。CLI `--tune-profile FILE` 优先，相对路径以启动目录为准。`cpu_tune_repeat_min` 同时用于 CPU 后端选型和估时倍率校准，`--tune-min-repeats` 可覆盖下限。`cpu_tune_repeat_max` 限制补测及每个方案的汇总统计，默认保留前 10 次样本的 `mean_seconds`、`repeats` 和 `stddev_seconds`。`--tune-runtime-samples` 可覆盖上限。三项 `cpu_tune_*` 配置均可按 worker 覆盖。相对时间差按较快的候选作分母，`0.10` 表示 10%，`0` 关闭接近时的补测。达到上限后，任何更快的合格样本仍可更新 `best_seconds`。`--tune-runtime 0` 只读复用合格记录。将 `tune_file` 或 `--tune-profile` 显式置空可以停用读写。指定非零 `--d`、`--dry-run` 或 `--gw-check` 时直接走相应执行路径。

命令行可用 `--cpu-tune-candidates N` 和 `--cpu-tune-dense-d 0|1` 覆盖。固定 `--backend gwpoly --d D` 后，ABI 5 支持 `--f-tree-splits 0` 强制完整树、用 1…61 固定顶部分裂次数、用 `segmented` 在分段方案中选择。紧凑布局可以显式指定 `compact`（半块分母）或 `compact-full`（整块分母）。`auto` 先尝试完整树。每个 GW 系数槽至少 512 KiB 且配置至少三个线程时，优先尝试保留两层原生系数的分段树，其次尝试紧凑整块。其他情况在分段树超预算后测试紧凑整块和半块。紧凑布局按原生循环梅森系数的算术兼容性、P 及预算准入。GW 值至少 8 MiB 时 P 下限为 32，其余形状为 128。ABI 和 tune 用 `f_tree_splits=63` 标记半块，`62` 标记整块。[F 树预算与性能对照](../performance/STAGE2.md#cpu-stage2-的-f-树预算与-d-选型)

原生循环梅森系数 FFT 达到 1,048,576 点且预算允许整块分母时，可直接用射影 giant 坐标构造 G 多项式。主循环累计 G 的首项分母积，并在叶值 GCD 时一起检查。遇到非单位时重走仿射路径，沿用其因子定位和饱和处理。预算允许时，各线程交错生成 giant 点，让每条点链用上一块的最后两点续算。调试日志 `gwpoly-giant` 记录实际启用状态。[多项式主循环](../../src/cpu/stage2/gwpoly.cpp)

并行仿射批归一化会检查各线程的算术状态。若某批只能得到整模数而另一批找到真因子，则报告真因子。若出现算术错误或收到停止信号，当前曲线按失败或中断处理。

紧凑整块计划按各阶段同时存活的系数行计算峰值。每个 GW 系数槽为 8–10 MiB 且 P≤120 时，工作区按每线程 32 个槽计算，至少为 64 个槽。射影路径在完整块足够多且预算容许时预转置 F 和倒数多项式。整块折叠复用预转置结果，短尾使用原系数。日志 `gwpoly-fold-preprocess` 记录启用及准备耗时，`planned_mib` 包含预转置副本和跨块点链占用。[宽位对照与内存实测](../performance/CPU_GWPOLY_STAGE2.md#1956m-位原生梅森模数4t--8-gib)

CPU 与 CUDA 可以共用同一个 `tune.toml`。CPU Stage 2 使用 `[cpu_stage2]` 的 `format = 5`（向下兼容 `format = 2/3/4`），附加主机表为 `[cpu_stage2.host.N]`；两种后端均记录等效每曲线最佳耗时 `best_seconds`、单槽墙钟 `slot_seconds`、并发槽数 `curve_workers` 及稳健均值 `mean_seconds` / `stddev_seconds`，Auto B2 与跨拓扑排名默认采信 `mean_seconds`（满 `repeat_max` 后通过抗离群限幅 EMA 持续更新并支持继续重判），同机 CPU Stage 1 + Stage 2 自动按核·秒折算成本。CPU Stage 1 运行时实测记录在 `[cpu_stage1_runtime]` `format = 2`（向下兼容 `format = 1`），按 FFT 档位与支持指数范围合并且不按 B1 分行，供 Auto B2 跨指数、跨 B1 复用。EDS 的长度、路数和缓存列保留在匹配键中。EDS-GW 行的 `p` 为 $\varphi(D)$，`f_tree_splits` 为 0。计时包含 GW 初始化及清理，排除调优预检、读写文件和结果发布。

默认每个物理核只分配一个逻辑 CPU，先选 Windows 报告的性能核，再选能效核。相同的两组双 P 核都记为 `threads = [2, 0]`。显式 `cpu_affinity` 列表用完其中的独立物理核后，才会使用列表内的 SMT 兄弟线程。出现这类样本时，矩阵在末尾增加 `smt_extra` 列。CPU Stage2 设置 `cpu_affinity = "none"` 时由系统调度，暂停调优读写。

**同一执行方案更省内存时，可以直接复用旧计时。** 程序先按当前模数和预算重新预检。FFT 实现、polymult 指令集、线程拓扑、D/P、F 树或 EDS 的 L、路数、谱缓存等必须匹配，当前 FFT 指数不能超过记录的 `max_exponent`。梅森承载时按承载指数检查。

| 当前预检结果 | 是否复用 |
|---|---|
| 用量不超过记录的 `planned_mib`，且满足当前预算 | 可以。即使旧记录大于当前预算也适用 |
| 用量增加，执行几何改变，或超过 FFT 上限 | 不能沿用这条计时 |
| 超过当前预算 | 不执行该方案 |

`planned_mib` 是规划估值。只读选型不改文件。运行时记录合格的无因子曲线时，即使样本数达到上限，也可写回较小的用量和更新实测范围。`tested_min`、`tested_max` 用于离线预检。Auto B2 对相邻端点也逐一复核，最近的样本失效时会继续检查同侧其他样本。

```powershell
.\ecm.exe -tune refresh --config .\ecm.toml --worker 1
.\ecm.exe stage2 --tune refresh --tune-profile .\tune.toml --memory-mib 4096
```

`refresh` 只做预检。它用当前 GWNUM 重放相同 CPU、库版本和梅森模式下的实测范围两端，取两个安全上限的较小值、两个内存用量的较大值。确认方案一致且内存不增加时，更新 `max_exponent` 和 `planned_mib`。未通过验证的行保留原值。

相同方案和用量的重复记录合并，保留最佳耗时、实测范围和样本数最多的一组统计。命令使用所选 worker 的 `stage2_cpu_memory_mib`（兼容旧名 `cpu_memory_mib`），可用 `--memory-mib` 覆盖。其他调优表保持原样。写回前若发现文件已被其他 worker 修改，会中止本次写回。

空调优档案先试自动计划。原生宽位四线程会按最终入场布局重算候选工作量，过滤同长或更长 FFT 上超过自动计划 1.5 倍的备选，并给符合门槛且能减少 G 块的较大整块计划留一个试跑名额。低于最低重复次数的候选继续补测。B2 凑整后按实际界限重新预检，样本记入实际执行的内存方案。

CPU 与 CUDA 使用同一发布锁和原子替换。`format = 2` 和 `format = 3` 在读取时用原有 `mean_seconds` 初始化 `best_seconds`。下一次合格观测会把矩阵转写为新版。更早的 `[[cpu_stage2]]` 样本跳过。联合搜索 D 和 F 树布局需要 ABI 5。ABI 4 仍支持原有的最多 3 个 D 和旧记录复用，ABI 3 支持实时进度。Windows 本机入口会把带 Stage2 ABI 的 `gwnum.dll` 放到 `ecm.exe` 旁。也可单独构建该 DLL，供旧 worker 使用。 [本机构建说明](BUILD.md#本地-gwnum-部署)

## worktodo、停止与跨后端续算

CPU 与 CUDA 构建都生成 `ecm_stage2.exe`。并存时放在不同目录。GUI 的 `[gui] stage2_exe` 可填写其中一个程序的路径；留空会搜索工作流和 GUI 目录中的统一名称、兼容名称和唯一匹配的子包。CPU 版接收与 GPU 相同的 worker 编号、队列事件和停止句柄。命令行也可消费同一份队列。

```powershell
.\cpu-stage2\ecm_stage2.exe --config .\ecm.toml --worker 1 --once
```

以下为 v4 配置示例。CPU 算术参数可按 worker 覆盖，命令行优先。

```toml
config_version = 4

[shared]
cpu_affinity = "0-7"

[stage2]
cpu_backend = "auto"
stage2_cpu_threads = 4
stage2_cpu_curve_workers = "auto"
stage2_cpu_memory_mib = 4096

[worker.2]
cpu_affinity = "8-15"
stage2_cpu_threads = 2
stage2_cpu_curve_workers = 1
```

`stage2_cpu_threads` 控制每条 CPU Stage2 曲线的计算线程数。`cpu_affinity` 划定 worker 的 CPU 集合，也适用于同编号的 Stage1 和 GPU Stage2 worker。见 [亲和性和线程配置](../architecture/CONFIGURATION.md#worker-cpu-资源)。

`ECMSTAGE2=` 从任务校验 N 和已知因子，`ECMSTAGE2N=` 从 save 确定 N。队列按有效 save 记录的 skip 和数量选择曲线，使用共享的 B2 和 b2_ratio 规则。CPU 队列当前支持 Edwards；有效的 Montgomery PARAM0 任务交给 CPU 时会报错并保留队列行。D 的 GPU 配置服务于 GPU 规划，CPU 使用自身规划器，显式固定 D 时使用 `--backend gwpoly --d D`。

两端共用队列锁、输入身份、V5 检查点、finished 回执和发布代码。首次正常停止会让已经开始的曲线完成，提交结果后停止领取。异常终止后从最近一次持久化的完整曲线继续。真因子在曲线提交后发布；任务结束时封存 NF，写 finished、推进 worktodo，最后删除检查点。可选 `results_file` 是逐曲线诊断输出。

### CPU Auto B2

CPU 队列在命令行、任务和配置都没指定 B2 或倍率时自动规划。`B2_source=auto` 表示已启用。直接 `--save` 仍使用命令行或配置的 B2。

1. 先比较已启用后端的合格整曲线实测。只要有可用端点，就不启动组件短测。
2. 缺少合格端点时再搜索网格。EDS-GW 优先用相邻实测推算，仍缺数据时使用算术组件短测。可用[大型 polymult 矩阵](TUNE.md#cpu-stage2-大型卷积)补充长卷积价格并选择内核。
3. 默认搜索 `100×B1` 到 `min(1e14, 1,000,000×B1, 后端上限)`。`auto_min_b2` 和 `auto_max_b2` 可以限定绝对范围。Stage1 优先读 Edwards 吞吐记录，缺样时使用 CPU 短测。

#### 预测耗时与成本权重

自动校正让预测尽量接近实际耗时。手动倍率直接缩放预测。若原预测准确，手动设为 0.5 后，实际耗时约为显示值的两倍。

| 配置 | 组件模型 | 整曲线实测和相邻估算 |
|---|---|---|
| `ecm_stage2_adjust = 1` | 用配置倍率起步，按实测校正 | 直接使用计时或据此推算 |
| `ecm_stage2_adjust = 0` | 乘固定倍率 | 乘同一固定倍率 |

例如让 worker 3 使用固定倍率。原本估计 30 秒的方案将显示 15 秒，时间比限制也按 15 秒检查。调优表仍保存真实计时。

```toml
[worker.3]
ecm_stage2_adjust = 0
ecm_stage2_adjust_ratio = 0.5
```

#### 让 CPU 承担更多 Stage2 工作

想让 CPU 多承担工作且保持正常估时，可单独调低排名权重。

```toml
[worker.3]
ecm_stage2_adjust = 1
ecm_stage2_adjust_ratio = 1.0
cpu_stage2_cost_weight = 0.5
```

`cpu_stage2_cost_weight` 省略或填 0 时按 1 计算。设为 0.5 时，排名只计入预测耗时的一半，GUI 和时间比限制仍使用预测值。两项都手动设为 0.5 时，30 秒的基础估时显示为 15 秒，排名计入 7.5 秒。候选离散，限制绝对范围请使用 B2 上下限。

权重仅影响 CPU Auto B2。CUDA、手动 B2 和固定 B2 下的后端选择不使用这项权重。

`cpu_affinity = "none"` 或无法取得线程拓扑时，Auto B2、B2 取整和实测耗时校正仍可运行。按具体 CPU 拓扑匹配的整曲线调优记录仅在线程拓扑可用时读写。

共享表出现新数据时，程序在曲线之间复选。`cpu-auto-b2-sample` 表示单条补测，`cpu-auto-b2-feedback` 的 `decision=switch` 才表示切换后续任务。切换要求加权预计找因成本下降超过 1%。关闭耗时校正不会禁用实测复选。[实测比较与准入](../architecture/AUTO_B2.md#收益比例与搜索)

首次启动和断点续跑都会先校验 CPU 队列选中的全部存档记录及校验和，再恢复完成位置。每条曲线开跑前复核对应的存档行，随后才用该曲线的 sigma 构造 $A_{24}$。已完成的记录和存档中的因子记录跳过构造。如果当前曲线退化，worker 会报告存档行号并保留队列和此前已提交的进度。

`cpu-auto-b2` 会记录 `cost_weight`、`adjustment_ratio` 和估时来源。`measured` 表示整曲线实测，`tune-nearby` 表示相邻估算，`component-probe` 表示组件模型。某后端未参与本次估价时，对应字段为 0。`stage2_execution_plan` 给出实际 D 及 P 或 L。

同一调优文件下，CPU 型号、线程拓扑、GWNUM 构建、FFT 实现、指令集和探测任务相同的 worker 可在 5 分钟内共享组件价格。文件在 `cache/tune/*.cpu-components.*.cache`。`component_cache_hits` 表示命中数，`component_probe_layouts` 表示本次新测的布局数。只读模式可读缓存但不写入。缓存失效或不可写时允许本地短测。该缓存不保存 B2 选择，也不增加完整曲线的样本数。

换后端时，停止原 worker，保留原 worktodo、完整 save、检查点目录和提交输出，使用相同配置与 worker 编号启动另一版程序。任务身份绑定 AID、实际 N、完整 save 的 SHA-256 和 skip。检查点保存完成位置、已完成的并行槽及待发布结果；下一条曲线按接手后端自己的 D、FFT、树和内存计划计算。GPU 成本调优、显存调度与中途的多项式工作区只属于当前执行进程。[共享队列驱动](../../src/application/stage2/queue.cpp) · [检查点格式](../../src/io/stage2_checkpoint.cpp) · [双向验证](../../test/backend/cpu/test_cpu_stage2_queue.py)

## 存档与数学边界

CPU/GPU Stage1 的默认文件名均为 `ed_m{位数}_{B1}.save`（遵循配置的名称模板），显式 `-save` 覆盖，`-savea` 原子追加。完整文本发布成功后才删除检查点；写入失败保留任务。旧 CPU 单曲线二进制文件仍可作为备选输出，但不是本流程的正确性交接依据。

记录保存 N、完整 64 位 sigma、B1 和数学字段校验。`POINT` 的 X 是已完成 `48·lcm(1…B1)` 的 Montgomery 仿射 x。`FACTOR` 的 X 仍是 N 的真因子，可恢复的投影终点另存为模 `N/X` 的 `QX/QZ`，附独立的 `QCHECKSUM`。构造或准备阶段提前命中时，Stage1 尝试在余因子上补算同一 σ 的终点。无可续算点的完整曲线写为 `IDENTITY`。Stage2 按选中的原始行范围读取，忽略 `FACTOR` 和 `IDENTITY`，余因子续算使用专用投影存档。

读取器校验模型、版本、标量、重复字段、范围和校验和。Stage2 重构 Edwards 参数，并使用

\[
a_{24}=\frac1{1-d},\qquad A=4a_{24}-2\pmod N.
\]

GW 后端直接使用保存的 x 和 a24；libecm 设置 A、保存的 x 和 `B1done=B1`。两者跳过 Stage1，不再次乘 48。运行时核对 libecm 返回的 Stage1 点及完成界限未改变；libecm 使用 S=1。GW baby 集为 1≤j≤D/2 且 gcd(j,D)=1，giant 为 [mD]Q，求 G 在 baby 横坐标处的乘积。主路径均为快速多项式算法。GW 在 baby 批量归一化成功后复用已覆盖小素数的分母检查，对 (B1,min(B2,D/2)] 内整除 D 的不同素数分别补算梯形和 GCD。默认按请求 B2 发布，启用整块扩展的 gwpoly 按实际 B2 发布。公式及环上适用条件见 [多项式 Stage2 数学](../reference/ECM_STAGE2_MATH.md)。

曲线构造、字典批量求逆或恢复归一化失败必须提取真因子或报错，不能使用零化字典继续算术。SIMD 字典不可逆时转入逐曲线的检查路径。所有输出因子都在实际 N 上验证 `1<f<N` 且 `f|N`；饱和 GCD=N 和算术错误不生成 NF。

## EDS-BGS 对照

使用 `ecm.exe stage2 --hardware cpu --backend eds --save ed.save --b2 100000000 --threads 1 --memory-mib 512 --results eds.jsonl` 对已完成的 Edwards 点执行 EDS-BGS。该入口通过 CLI 显式选择，接收直接存档，逐曲线写内部 JSONL。输出用于本地比较，跳过生产队列、checkpoint 和 Prime95 提交。`--d` 可以固定满足 `D=2×奇数平方自由整数` 的轮，省略时在预算内自动规划。JSONL 中的 `eds-padded-wheel` 表示请求端点和 EDS 实际计算范围可能不同。每条完成规划的结果记录所用 D、giant 下标、最大 wheel 偏移、NTT 长度及 RNS 素数数目。短轮直接求精确中间乘积时，NTT 长度和 RNS 素数数目为 0。对照 GWNUM 时对两侧明确传入同一 save、`--b2`、线程数及预算，并对 GWNUM 使用 `--b2-round-chain 0`。 [原理](../reference/GMP_ECM_GPU_STAGE1_EDS_STAGE2.md) · [实测与验证](../development/CPU_EDS_BGS_STAGE2_DRAFT.md)

`--backend eds-gw` 使用同一个 EDS 轮筛，在 GWNUM 工作区完成种子、递推与 `polymult`。同目录的 Windows x64 `gwnum.dll` 提供 EDS-BGS v1 计算入口及 v2 调优入口，可用 `tools/build/build_gwnum_local.ps1 -Stage2` 构建。CPU Stage2 的默认预算统一为 **4096 MiB**，可用 `stage2_cpu_memory_mib`（兼容旧名 `cpu_memory_mib`）或 `--memory-mib` 指定，并受运行时剩余空闲主机内存封顶。它支持 CPU 队列，显式 `--save` 运行保留内部对照输出。`--gw-check` 用 GMP 核对每个中间乘积的保留系数样本。JSONL 记录 `polymult-length`、`fft-length`、`fft-count`、`spectrum-reuses`、`max-roundoff` 与预算估算。该后端的 `ntt-length` 和 `rns-primes` 为 0。[混合后端验证](../development/CPU_EDS_BGS_STAGE2_DRAFT.md)

**复用建表结果。** EDS-GW 在交错递推前用同一条曲线的建表结果填好逆元环和四行起点。设 $h=\varphi(D)$、路数为 $r$。日志 `table seed` 中的 `skipped` 是免去的 $h-1-4r$ 个预热项，`rows` 是直接填入的 $4r$ 个种子项。

适用于最终移位紧接 home 窗口、$h\ge4096$ 且 $h>8r$ 的交错计划。不限系数 FFT 长度、指令集或 B1。起点偏晚的区间和普通窗口仍从原序列启动。

| `table seed` 日志 | 条件 | 如何取得起点 |
|---|---|---|
| `saved=1 copied=0` | 计划峰值能容纳未分块 home 加 $h$ 个残基 | 保留建表时的逆元和末四行原值 |
| `saved=0 copied>0` | 放不下整表，且最终移位不缓存输入谱 | home 只做前半段前缀积。移位前复制 $h/2-4r$ 个逆元到延迟环，再补齐前缀积。仅对其余项做批逆还原 |
| `saved=0 copied=0` | 放不下整表，且缓存输入谱 | 保留源数组复用机会，全部用相邻前缀积还原 |

三条路径都不扩大计划预算。延后计算的前缀积和复制计入首块，比较建表与首块时应合看两段。已发现非单位或批逆还原失败时，沿用常规启动和因子恢复。

**卷积输出归约。** 最终移位可以把每项输出归一化到线程临时区，立即乘入局部积。仅对原生梅森载体、AVX-512、系数 FFT 1024、4 线程、启用输入谱缓存且本块输出至少 1024 项的计划开放。计数门限是选型策略。短块、需保留输出的调用及其他布局仍独立归约。`--gw-check` 保留首尾系数核对。两条路径均检查算术错误和 0.40 舍入误差上限。

`EDS GWNUM reduction` 记录融合项数 `fused_terms` 和全体块归约耗时 `product_ms`。归约已计入 `sequences and products`。比较卷积效率时应看 `polymult + product_ms`，融合路径把输出归一化计入后者。[生产实测](../performance/STAGE2.md#eds-gw-建表复用与输出归约)

**递推与内存访问。** 梅森载体、AVX-512、系数 FFT 长度 1024、4 线程、256 路交错同时满足时，EDS-GW 对连续的完整四行批次尝试反向累积。各线程按递推顺序回代，随即生成下一行和本块核系数，复用已读完的临时槽。所有线程成功后才更新延迟环。日志 `streamed final inversion batches` 记录命中的批次数。

跨块、短尾、延迟槽不足或已记录非单位时走普通路径。遇到不可逆元时按原顺序串行回放。共享求逆和普通窗口维持各自的策略。此优化减少额外遍历，不降低工作区预算。[实测范围](../performance/STAGE2.md#生产计划与递推)

`--threads` 供 `polymult` 和标量 helper 共用。规模合适的锁步链、乘积归约和系数缩放由 helper 执行。长区间的宽位移位在预算内以交错递推连续生成 Toeplitz 核。每次卷积沿用递推状态和尚未用于下一块的逆元。共享求逆成功后，若当前卷积块能容纳该批输出且逆元槽位各不相同，回代、递推和核生成共用一次线程派发。EDS-GW 按计划允许的卷积长度范围估算最大的 polymult 临时区，因为较短的 FFT 可能为每个 helper 单独分配缓冲。512 路计划可写入 CPU Stage2 调优文件并在同条件下复用。日志中的 `EDS GWNUM helpers` 记录并行批次、耗时和非单位触发的串行回放次数。 [宽位性能对照](../performance/STAGE2.md#prime95-乘积树与-eds-至-500k-位)

EDS 和 EDS-GW 报告 home window、giant steps 和最终 GCD。控制台用 `--log-level batches` 显示各阶段的批次、耗时和剩余时间。GUI 自动订阅批次并在 worker 详情第二行显示实际选用的 backend。EDS-GW 的运行中进度由新版 `gwnum.dll` 的 v3 入口提供。

## 两份结果文件

`--results` 保存逐曲线内部 JSONL，包含引擎、后端、时间、save 行号、真实构建身份和公开 CRC32。libecm 的内部 `fft-length=0`；gwpoly 记录实际 GW FFT 长度，并在 `stage2-engine` 中记录 init/main、最大舍入误差和额外 GMP 校验数。实际 D/P 紧随 B2。这些内部记录不能直接作为手工提交文件。

`--submission` 另存 Prime95 ECM 字段结构的 `results.json.txt`，使用正的参考 FFT 长度、数字平台号及真实 ECM-ELF 程序名；gwpoly 另外输出实际 `stage2-fft-length`，NF 曲线合并为不可变批次，按提交字段生成 CRC32，省略内部扩展与 `security-code`。TOML 身份、目标关系检查、账本去重和无算术恢复命令统一见 [ECM 结果输出](ECM_RESULTS.md)。已接受的 Montgomery 批次不等于本后端或 Edwards 的服务器验收，详见结果主题。

这里的实际 Stage2 FFT 长度是 GWNUM 每个系数模运算所用的长度，不是外层多项式次数 P，也不是 GPU 打包多项式的 NTT 长度。

## 验证与实测

0.33.0 的 GW 后端数学、多线程与大 B2 门禁见 [test_cpu_gwpoly_stage2.py](../../test/backend/cpu/test_cpu_gwpoly_stage2.py)。证据 `data/experiments/cpu_gw_poly_stage2_20261017/validation_05/` 包含 CPU/GPU1 save 交接、独立小界限因子 oracle、复合环的 Horner/余式验证、三处完整 GMP 投影（含 10232/16272 位实际余因子）、损坏与元数据拒绝、真实停止不发布 NF，以及双文件 CRC 与批次检查。未启用 GW 的构建另通过原 CPU 流程回归。正式 4 GHz 测量见 [CPU GW 多项式性能](../performance/CPU_GWPOLY_STAGE2.md)；本轮早期 3.1 GHz 探索耗时不参与该结论。

318–16272 位余因子、B1=50000 的完整 GPU 基准与 Prime95 历史参考，统一见 [Edwards Stage2 基准](../performance/EDWARDS_STAGE2.md)。其中 CPU NTT/plain 使用 4096 MiB 规划预算，各保留 16 个单次参考样本，CPU 采集已停止，不代表完整双后端矩阵。本节保留下述小位宽、独立冻结版本的验证及性能数据。

0.66.0 的双向接续测试使用两条 M127 曲线。CPU 与 CUDA 分别在第一条开始后收到 GUI 停止事件，接手端从第二条开始，finished 各写一次，两条 NF 各合并成一条 `curves=2` 的提交。独立 CPU 任务发布 Stage2 因子 10007，并将紧随其后的 Stage1 行留在 worktodo。运行证据在 `data/experiments/cpu_stage2_queue_066/qualified/`。GUI v2 自动发现 CPU 子包及兼容 CUDA 文件名的运行日志位于同级 `gui_cpu/` 和 `gui_cuda_legacy/`。

正确性脚本为 [test_edwards_cpu_pipeline.py](../../test/stage1/test_edwards_cpu_pipeline.py)。冻结证据在 `data/experiments/edwards_full_pipeline_20261016/`：CPU 标量、多线程、AVX512-IFMA 与 GPU1 RTX4060 的 127/347/2203 位保存点对照，独立 Python `48LCM` 点乘，Stage1/Stage2 真因子，已知因子元数据，存档损坏拒绝，默认/追加输出，写入失败队列保持，以及真实 Stage1 停止恢复和 Stage2 中断。GPU 测试仅用设备 1。

结果分离版本的数学回归及双文件验证见 `data/experiments/ecm_submission_20261016/`，范围见 [结果输出验证](ECM_RESULTS.md#验证与边界)。下述性能数据使用独立冻结二进制，不代表新输出与账本的发布开销。

双后端性能由 [bench_edwards_cpu_stage2.py](../../tools/bench/bench_edwards_cpu_stage2.py) 采集。CPU 为 Ryzen AI 9 HX 370，Windows 11，GMP-ECM 7.0.6-dev，单线程、512 MiB 规划预算，输入为 M127/M347/M2203、B1=1000、sigma=17，每格 1 条曲线、1 次预热和 3 个正式样本，交替后端。CPU 功耗、频率和调度未固定或测量。下表为构造曲线至完整 libecm 返回的中位秒数，不包含读档、进程启动及 JSON 发布；完整进程计时另存原始汇总。

| 位宽 | B2 | NTT / s | 非 NTT / s |
| --- | ---: | ---: | ---: |
| 127 | 10^6 | 0.00764 | 0.00705 |
| 127 | 10^8 | 0.07667 | 0.09121 |
| 127 | 10^12 | 16.55754 | 17.83203 |
| 347 | 10^6 | 0.01146 | 0.00893 |
| 347 | 10^8 | 0.14177 | 0.13634 |
| 2203 | 10^6 | 0.07418 | 0.05268 |
| 2203 | 10^8 | 1.24691 | 0.76320 |

证据为 `bench_01/summary.json` 和 `bench_1e12_01/summary.json`，冻结性能二进制 SHA256 为 `a23c83ccb53b62101f7e98b0c8803d274e49a87e2529b77c33156c28029b6222`，保存在 `frozen/`。这是显式 NTT/plain 测量，不包含自动后端选择成本。B2=10^12 的两条路径均完整结束；该界限目前仅对 127 位完成性能资格，不能外推大位宽耗时。此格单进程峰值工作集的中位数分别为 255.85/403.76 MiB，没有相加组件峰值。

![双后端完整曲线时间与进程峰值工作集](../../data/figures/edwards_cpu_stage2_20261016/backends.png)

图由 [plot_edwards_cpu_stage2.py](../../tools/bench/plot_edwards_cpu_stage2.py) 读取上述两份汇总生成；误差线保留三次实测的最小/最大值，不是置信区间。图表、原始实验与汇总均在 Git 忽略的 data 目录，可用脚本再生成。
