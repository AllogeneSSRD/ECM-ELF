# ecm.toml 配置参考

<!-- Generated from config/ecm_options.json. -->

[English](ECM_TOML_REFERENCE.en.md)

在首个表头前写必填的 `config_version = 4`。见[配置迁移](architecture/CONFIGURATION.md#升级旧配置)。

## 分区与优先级

- `[shared]` 存放两阶段共用的设置。
- `[stage1]` 和 `[stage2]` 各自存放本阶段的设置。
- [primenet] 管理通信方式、同步与任务策略。
- `[gui]` 存放 GUI 全局设置，worker 无法覆盖。
- `[worker.N]` 存放第 N 个 worker 的设置，N 为 1–1000000。按各项标注的 worker 键名覆盖。`hardware` 同时设置两阶段，`stage1_hardware`、`stage2_hardware` 优先。未覆盖时继承全局配置，Stage1 默认 GPU，Stage2 默认 CPU。

程序依次应用内置默认值、全局分区、对应 worker 分区和命令行参数，后者优先。重复键或表、未知分区、缺失值及未闭合字符串会报错。`worktodo.txt` 使用独立的 `[Worker #N]` 分区。程序不读取 INI 文件。

worker 校验共享和本阶段设置。GUI 校验共享、GUI 和 worker 设置，并预览能识别的计算参数。见[配置读取职责](architecture/CONFIGURATION.md#按程序职责读取)。

共用 worktodo 与 Stage2 的相对路径基于 TOML 所在目录，其他 Stage1 路径通常基于可执行文件目录。具体规则见[运行时限制](architecture/CONFIGURATION.md#运行时限制)。

## [shared]

### computer

```toml
computer = ""
```

类型 `string` · 范围 `<local-computer-name>` · Worker 覆盖 `[worker.N] computer` · 级别 `常用`。

结果输出的可选本地计算机名；实际配置值及生成结果不得进入公共Git提交。

<a id="shared_cpu_affinity"></a>

### cpu_affinity

```toml
cpu_affinity = ""
```

类型 `string` · 范围 `[none|auto|<n>,...|<a>-<b>]` · Worker 覆盖 `[worker.N] cpu_affinity` · 级别 `高级`。

worker 进程使用的逻辑 CPU，包括 GPU 后端的主机工作。CPU ECM Stage1 按列表顺序逐线程绑定，忽略重复编号，线程较多时循环分配。编号从 0 开始，范围含两端，例如 0,2,4-7。空值或 auto 让 CPU Stage2 每个物理核选一个逻辑 CPU，优先选性能核。显式列表中的不同物理核用完后，可以使用列表内的 SMT 兄弟线程。none 由系统调度，CPU Stage2 停用调优复用和采样。其他后端遇到空值、auto 或 none 时沿用已有亲和性。可按 worker 同时覆盖两阶段。

<a id="shared_cpu_isa"></a>

### cpu_isa

```toml
cpu_isa = "auto"
```

类型 `string` · 范围 `[auto|none|scalar|<[+|-]isa>,...|<isa>=on|off,...]` · Worker 覆盖 `[worker.N] cpu_isa` · 级别 `高级`。

显式启用或关闭 CPU SIMD 指令集，统一作用于所有支持的 CPU 后端（Stage1 IFMA simd、simd_ibdwt、GWNUM Stage1 及 GWNUM/polymult/EDS-GW Stage2）。支持指令集名：auto、none/scalar、sse2、avx、fma/fma3、avx2、avx512、avx512f、avx512dq、avx512vl、avx512ifma/ifma。多个逗号分隔项按从左到右顺序求值：X/+X/X=on 启用（含所需前置指令集），-X/!X/no-X/X=off 关闭（含依赖该指令集的更高层扩展），例如 avx2、-avx512、avx512=on,ifma=off。实际生效指令集始终与宿主 CPU 硬件能力取交集。可按 worker 同时覆盖两阶段，命令行 --cpu-isa 覆盖 TOML 配置。

<a id="shared_finished_file"></a>

### finished_file

```toml
finished_file = "worktodo.finished.txt"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `不支持` · 级别 `常用`。

两阶段共用的完成记录。相对路径基于配置目录。

<a id="shared_log_file"></a>

### log_file

```toml
log_file = "ecm.log"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `不支持` · 级别 `常用`。

共用运行日志。相对路径基于配置目录。空字符串关闭文件日志。

### log_file_max_kb

```toml
log_file_max_kb = 10000
```

类型 `u64` · 范围 `[1000..1000000]` · Worker 覆盖 `不支持` · 级别 `常用`。

共享运行日志超过此上限后归档。1 KB 等于 1000 字节。

<a id="priority"></a>

### queue_order

```toml
queue_order = ["stage2"]
```

类型 `string|string_array` · 范围 `file_order | stage1_first | stage2_first | [prp, prpdc, pminus1, stage1, stage2]` · Worker 覆盖 `[worker.N] queue_order` · 级别 `常用`。

默认 ["stage2"] 优先处理 Stage2（含分段任务），其余任务按文件顺序执行。可选 file_order、stage1_first、stage2_first，也可按优先顺序填写字符串数组。数组中的 stage1 指 ECM Stage1。每种类型只能出现一次，同类和未列出的任务各自保持文件顺序。

<a id="skip"></a>

### queue_skip

```toml
queue_skip = "none"
```

类型 `string` · 范围 `[none|stage1|stage2]` · Worker 覆盖 `[worker.N] queue_skip` · 级别 `常用`。

none 允许两阶段执行。stage1 和 stage2 将对应阶段的任务留在队列中。

<a id="shared_tune_file"></a>

### tune_file

```toml
tune_file = "tune.toml"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] tune_file` · 级别 `常用`。

CUDA Stage1、CUDA Stage2 和 CPU GWNUM Stage2 共用此文件，默认使用 ecm.toml 同目录的 tune.toml。worker 可覆盖路径。显式留空时关闭自动持久化。

### user

```toml
user = ""
```

类型 `string` · 范围 `<local-user-id>` · Worker 覆盖 `[worker.N] user` · 级别 `常用`。

Stage1与Stage2结果的可选本地用户标识；真实账号值不得写入提交的模板或测试样本。

<a id="workflow_worker_count"></a>

### worker_count

```toml
worker_count = 1
```

类型 `int` · 范围 `<x:Z,1..64>` · Worker 覆盖 `不支持` · 级别 `高级`。

供 GUI v2 与同队列 ECM-ELF 自动交接共用的 worker 数量，编号从 1 到该数量。自动交接排除跳过 Stage2 的 worker。

<a id="worktodo"></a>

### worktodo_file

```toml
worktodo_file = "worktodo.txt"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] worktodo_file` · 级别 `常用`。

共用队列。ECM、ECM2 和 ECMSTAGE1 交给 Stage1，Pminus1 交给 CUDA P-1 Stage1，ECMSTAGE2、ECMSTAGE2N 和 ECMSTAGE2PART 交给 Stage2。同一 worker 同时由一个进程消费队列。

## [stage1]

<a id="save_sync_dir_1"></a>

### backup_directory_1

```toml
backup_directory_1 = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] backup_directory_1` · 级别 `高级`。

指定第一个 Stage1 存档同步目录。留空不启用该目标；同步范围和方式由 backup_mode 决定。 仅用于文件备份；此路径不作为 Prime95 任务发布依据。

<a id="save_sync_dir_2"></a>

### backup_directory_2

```toml
backup_directory_2 = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] backup_directory_2` · 级别 `高级`。

指定第二个 Stage1 存档同步目录。可同时向两个目标同步；留空只关闭此目标，不影响第一个目标。 仅用于文件备份；此路径不作为 Prime95 任务发布依据。

<a id="sync_mode"></a>

### backup_mode

```toml
backup_mode = "incremental"
```

类型 `string` · 范围 `[incremental|full]` · Worker 覆盖 `[worker.N] backup_mode` · 级别 `高级`。

控制 Stage1 任务完成后的存档同步。incremental 仅同步本次任务期间更新的文件；full 同步全部符合条件的存档。程序启动时仍执行一次完整同步。

<a id="ckpt_backups"></a>

### checkpoint_backups

```toml
checkpoint_backups = 3
```

类型 `int` · 范围 `<x:Z,0..16>` · Worker 覆盖 `[worker.N] checkpoint_backups` · 级别 `高级`。

Stage1 检查点轮换备份的最大份数，主存档另计，0 表示仅保留主存档。ECM 完成后清理检查点；Pminus1 保留 GpuOwl 终点及其备份供交接。

<a id="ckpt_seconds"></a>

### checkpoint_interval_seconds

```toml
checkpoint_interval_seconds = 600
```

类型 `double` · 范围 `<x:R,finite,x>=0>` · Worker 覆盖 `[worker.N] checkpoint_interval_seconds` · 级别 `高级`。

设置 Stage1 定期写检查点的间隔，单位为秒。0 关闭定期检查点，负数按 0 处理；仍可通过正常停止或 Ctrl+C 请求保存。实际写盘时机受当前计算后端的安全检查点限制。

<a id="impl"></a>

### cpu_implementation

```toml
cpu_implementation = "auto"
```

类型 `string` · 范围 `[auto|simd|scalar|gwnum|simd_ibdwt|slice list|empty]` · Worker 覆盖 `[worker.N] cpu_implementation` · 级别 `常用`。

选中 CPU 时使用的 Stage1 算术策略。单值使用对应后端；auto 或空字符串按 CPU 能力、曲线模型、模数类型与批量自动选择。对于完整梅森数或经验证梅森余因子（13..65536 位）上的 Edwards Stage1，auto 在支持 AVX2+FMA 或 AVX-512F/DQ 的处理器上，于批量达到对应通道数（同时具备 AVX512-IFMA 时从 768 位起，无 IFMA 时全位宽）以及超过 10240 位时自动路由至 simd_ibdwt；非梅森输入或 Montgomery 超过 10240 位时仍要求 AVX512-IFMA。支持 simd_ibdwt[:15000], gwnum[15000:], auto[] 这样的切片列表。位宽按剥除已知因子后的实际模数计算。允许区间重叠，依次选择首个满足位宽且可用的后端。切片含起点、不含终点，省略起点按 1 位处理，省略终点表示无上限，[] 等同于 [:]，忽略空白。可用 auto[] 显式回退到自动选择。simd 要求 AVX512-IFMA。simd_ibdwt 使用批量 f64 IBDWT（AVX2+FMA 每批 4 条曲线，AVX-512F/DQ 每批 8 条曲线），支持完整梅森数或经验证梅森余因子（13..65536 位）上的 Edwards Stage1。scalar 使用 GMP，超过 10240 位时仅支持 Edwards。gwnum 支持 Montgomery PARAM0 和 Edwards，要求 Windows x64 worker 同目录有兼容的本地 gwnum.dll。GPU worker 可继承此 TOML 策略，运行时不启用。

<a id="cpu_mont_chain"></a>

### cpu_montgomery_chain

```toml
cpu_montgomery_chain = "ladder"
```

类型 `string` · 范围 `[ladder|prac]` · Worker 覆盖 `[worker.N] cpu_montgomery_chain` · 级别 `高级`。

Montgomery CPU 点乘。prac 要求 hardware=cpu、curve=mont、impl=simd 和 B1 在 2..4294967295 之间。它与 ladder 使用相同的标量约定及最终 save 格式，各自使用不同的运行中检查点状态。

### cpu_prac_search

```toml
cpu_prac_search = 7
```

类型 `int` · 范围 `[1..50]` · Worker 覆盖 `[worker.N] cpu_prac_search` · 级别 `高级`。

CPU IFMA PRAC 对每个素数尝试的种子数量。恢复 PRAC 检查点时应保持相同搜索宽度。

<a id="reduction"></a>

### cpu_simd_reduction

```toml
cpu_simd_reduction = "auto"
```

类型 `string` · 范围 `[auto|montgomery|mersenne-fold]` · Worker 覆盖 `[worker.N] cpu_simd_reduction` · 级别 `高级`。

CPU SIMD 模约减：auto 按输入数选择；mersenne-fold 要求 N=2^p-1；montgomery 使用通用约减。显式归约要求 impl=simd，避免 auto 选中标量时悄悄忽略设置。

### cuda_low_cpu

```toml
cuda_low_cpu = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] cuda_low_cpu` · 级别 `常用`。

设为 1 或 true 后，CUDA CGBN Stage1 主机线程在等待 GPU 完成时休眠，对所有切片深度优先生效。此模式用于降低 CPU 占用，唤醒可能稍慢。

### cuda_montgomery_chain

```toml
cuda_montgomery_chain = "ladder"
```

类型 `string` · 范围 `[ladder|prac]` · Worker 覆盖 `[worker.N] cuda_montgomery_chain` · 级别 `高级`。

为 CUDA CGBN Montgomery PARAM0 选择点乘链。其他曲线族与后端忽略此项。省略时允许使用旧环境变量 ECM_GPU_STAGE1_ALGO 覆盖。

### cuda_prac_search

```toml
cuda_prac_search = 7
```

类型 `int` · 范围 `[1..50]` · Worker 覆盖 `[worker.N] cuda_prac_search` · 级别 `高级`。

CUDA PRAC 对每个素数尝试的种子数量。恢复 PRAC 检查点时应保持相同搜索宽度。

### cuda_slice_depth

```toml
cuda_slice_depth = 3
```

类型 `int` · 范围 `[2|3|8]` · Worker 覆盖 `[worker.N] cuda_slice_depth` · 级别 `常用`。

CUDA CGBN Stage1 的切片提交方式。2 和 3 分别滚动提交至多两片和三片。8 按最多八片一组等待组尾。

### curve

```toml
curve = ""
```

类型 `string` · 范围 `[mont|ed|empty]` · Worker 覆盖 `[worker.N] curve` · 级别 `高级`。

param 为 auto 时可用此项指定曲线。mont 为 Montgomery，ed 为 Edwards。省略或留空时按运行模式取默认值。桌面 OpenCL 支持 1024 bit 以内的 Edwards 和 Montgomery PARAM3。

### curve_prefetch

```toml
curve_prefetch = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] curve_prefetch` · 级别 `高级`。

Edwards 曲线的 sigma 确定后即可在后台构造，适用于任意位宽和批次大小。

### edwards_doubling

```toml
edwards_doubling = 1
```

类型 `int` · 范围 `[0|1]` · Worker 覆盖 `[worker.N] edwards_doubling` · 级别 `高级`。

新 CUDA CGBN 与 OpenCL Edwards NAF 批次的倍点公式。0 选择 HWCD，1 选择 2XY（默认）。续跑沿用检查点中的公式。省略此键时，CUDA CGBN 还支持 ECM_EDWARDS_DBL_ALGO。

<a id="naf_w"></a>

### edwards_naf_window_bits

```toml
edwards_naf_window_bits = 0
```

类型 `int` · 范围 `[0|2..12]; CPU: [0|3..12]` · Worker 覆盖 `[worker.N] edwards_naf_window_bits` · 级别 `高级`。

Edwards NAF 请求窗口。设为 0（自动）时，CPU 后端在允许的整 worker 与单曲线内存预算内自动选择最优窗口（GWNUM 与 simd_ibdwt 按 B1 从 6～10 起选并受预算约束，其余 CPU 后端从 12 起选）；CUDA CGBN 和 OpenCL 从 6 开始，CUDA NTT 选择兼容的实测窗口（Goldilocks 回退到 x-only，FFT3161 回退到 w6）。显式指定 2～12（CPU 为 3～12）请求固定窗口；新任务若超出内存预算，CPU、CGBN 与 OpenCL 会在允许范围内自动降级窗口并输出警告。

### exp_build_threads

```toml
exp_build_threads = 0
```

类型 `int` · 范围 `[0,256]` · Worker 覆盖 `[worker.N] exp_build_threads` · 级别 `高级`。

构建 Stage1 LCM 指数时使用的 CPU 线程数。0 表示按硬件与内存预算自动选择，1 强制单线程构建，2–256 指定显式上限。

<a id="exp_cache"></a>

### exponent_cache_dir

```toml
exponent_cache_dir = ""
```

类型 `string` · 范围 `[off|none|0|-|<dir>]` · Worker 覆盖 `[worker.N] exponent_cache_dir` · 级别 `高级`。

指定 Stage1 指数及 PRAC 计划缓存目录。留空使用仓库根目录的 cache/，独立部署使用可执行文件同级的 cache/。off、none、0 或 - 关闭缓存。显式相对路径以进程当前工作目录为基准。较小的 B1 可能不写指数缓存。

### gpu_algorithm

```toml
gpu_algorithm = "ntt[8192:], cgbn[]"
```

类型 `int|string` · 范围 `[1|2|3|4|cgbn|ntt|thread|param3|slice list]` · Worker 覆盖 `[worker.N] gpu_algorithm` · 级别 `高级`。

Stage1 GPU 算法，不区分大小写。单值 1/cgbn、2/ntt、3/thread 和 4/param3 显式指定算法。param3 仅支持 OpenCL Montgomery m3，单独指定时自动后端选择 OpenCL。列表在已选后端内匹配。切片列表按实际模数位宽从左到右尝试可用的算法，含下界、不含上界，空括号匹配任意位宽。CUDA 和 OpenCL NTT 支持 Edwards 和 Montgomery PARAM0，使用完整梅森数算术，可承载合格的已知因子任务。CUDA thread 支持最高 1024 bit 的 Edwards。OpenCL worker 的 cgbn 规则使用其原有 OpenCL 算法。

<a id="stage1_gpu_init_threads"></a>

### gpu_init_threads

```toml
gpu_init_threads = 0
```

类型 `u32` · 范围 `<x:Z,0..2^32-1>` · Worker 覆盖 `[worker.N] gpu_init_threads` · 级别 `高级`。

Edwards CUDA CGBN、CUDA NTT 和 CUDA/OpenCL 一线程一曲线 Stage1 的主机构造线程数。0 由后端自动选择。实际线程受可用 CPU、曲线数和适用的内存预算限制。命令行 --gpu-init-threads 可覆盖。

### handoff_mode

```toml
handoff_mode = "ecm-elf"
```

类型 `string` · 范围 `[off|ecm-elf|prime95]` · Worker 覆盖 `[worker.N] handoff_mode` · 级别 `常用`。

Stage1 无因子完成且有可用保存点时，默认在原 worker 队列末尾追加 ECM-ELF Stage2 任务。可配置其他接收方。off 只保留存档，prime95 交给 Prime95。

### handoff_mode_pm1

```toml
handoff_mode_pm1 = "prime95"
```

类型 `string` · 范围 `[off|prime95|ecm-elf]` · Worker 覆盖 `[worker.N] handoff_mode_pm1` · 级别 `常用`。

Pminus1 任务优先使用此设置。prime95 向 Prime95 接收端发布 Stage2 任务；ecm-elf 使用标准 Pminus1= 交接给本机 ECM-ELF Stage2，并允许 CPU Worker 从已有 Stage1 存档（优先 /pm1/M{p}-B1-{max}，其次根目录或 /pm1/）继续完成 Stage2；off 只保留存档且不发布。

### handoff_partial

```toml
handoff_partial = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] handoff_partial` · 级别 `高级`。

CPU 和 GPU NTT 拆批任务可在 Stage1 完成前，将连续保存的记录以 ECMSTAGE2PART 交给 ECM-ELF Stage2。设为 false 时等整项完成后再投递 ECMSTAGE2。

### handoff_rebalance

```toml
handoff_rebalance = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] handoff_rebalance` · 级别 `高级`。

允许空闲 Worker 从同一交接范围内至少有两条 Stage2 任务的 Worker 转入一条等待任务。来源范围不明确时不移动。

### handoff_unsupported

```toml
handoff_unsupported = "ecm-elf"
```

类型 `string` · 范围 `[ecm-elf|keep-save]` · Worker 覆盖 `[worker.N] handoff_unsupported` · 级别 `高级`。

Prime95 协议不支持该存档时使用的后备方式。

<a id="auto_stage2_workers"></a>

### handoff_workers

```toml
handoff_workers = ""
```

类型 `string` · 范围 `[<n>[slice]|<a>-<b>[slice]|comma list|auto]` · Worker 覆盖 `[worker.N] handoff_workers` · 级别 `高级`。

Stage2 接收 worker，可填 1..1000000 内的编号或闭区间。逗号分隔的每项可加位宽切片，如 2[:4096], 3[4096:]。按实际余因子位宽匹配，包含起点、排除终点。省略方括号、[]、[:] 都匹配任意位宽。选匹配候选中任务最少者，并列取较小编号。无匹配时保留源任务。同队列 auto 使用 worker_count 或已有分区，候选须读取该队列并允许 Stage2。外部队列 auto 优先采用已有分区。留空保留当前 worker。目标不可写时保留待投递记录。

<a id="auto_stage2_worktodo"></a>

### handoff_worktodo_file

```toml
handoff_worktodo_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] handoff_worktodo_file` · 级别 `高级`。

auto_stage2=1 时的目标队列。留空使用当前 worker 生效的 shared worktodo_file；可填写绝对文件路径，或相对 ecm.toml 所在目录的文件名/路径。投递行中的 save 使用绝对路径。完成去重读取本 TOML 中接收 worker 的 stage2_finished；worker 分区可覆盖。

<a id="target"></a>

<a id="stage1-hardware"></a>

### hardware

```toml
hardware = "gpu"
```

类型 `string` · 范围 `[cpu|gpu|npu]` · Worker 覆盖 `[worker.N] stage1_hardware` · 级别 `常用`。

选择 CPU、GPU 或 Windows AMD XDNA NPU 执行 Stage1。Worker 优先使用 stage1_hardware，兼容旧键 target，其次使用 hardware。未指定 hardware 时兼容 [stage1] 下的旧键 target。stage1_gpu_backend 选择 CUDA 或桌面 OpenCL。NPU 路线使用 Montgomery PARAM3 和已激活的 IRON 运行环境。命令行使用 --hardware cpu|gpu|npu。

<a id="lcm"></a>

### montgomery_lcm_multiplier

```toml
montgomery_lcm_multiplier = "1"
```

类型 `string` · 范围 `[1|12]` · Worker 覆盖 `[worker.N] montgomery_lcm_multiplier` · 级别 `高级`。

Montgomery Stage1 标量是 montgomery_lcm_multiplier(1..B1) 乘 1 或 12。Edwards 固定使用 48·montgomery_lcm_multiplier，不接受 12。此选择改变输出点，须与 Stage2 存档约定一致。

### naf_memory_mb

```toml
naf_memory_mb = 0
```

类型 `int` · 范围 `[0|1..1048576]` · Worker 覆盖 `[worker.N] naf_memory_mb` · 级别 `旧版`。

旧版内存上限（十进制 MB）。正值只补齐同表缺少的 Stage1 CPU 和 GPU 总预算，向下取整到 MiB，最小为 1。零值沿用默认设置。

### ntt_allow_known_factors

```toml
ntt_allow_known_factors = 1
```

类型 `int` · 范围 `[0|1]` · Worker 覆盖 `[worker.N] ntt_allow_known_factors` · 级别 `高级`。

1 允许带已知因子的梅森任务使用完整 2^p-1 进行 NTT 运算。曲线构造、因子检查和发布存档使用剩余余因子。0 禁用此承载路径。算法切片仍按余因子的位宽匹配。

### ntt_batch_max_latency_factor

```toml
ntt_batch_max_latency_factor = 0
```

类型 `double` · 范围 `<x:R,finite,x=0 or x>=1>` · Worker 覆盖 `[worker.N] ntt_batch_max_latency_factor` · 级别 `高级`。

四种策略均先应用此限制，再选批。0 关闭限制。上限 L ≥ 1 时，只保留 C × P(1) / P(C) ≤ L 的批量。C 为并行路数，P(1) 为单路吞吐，P(C) 为 C 路总吞吐。L = 1.5 表示每步耗时最多比单路增加 50%。启用后若缺少单路实测记录，则回退到 1 路（missing_single）。

### ntt_batch_penalty

```toml
ntt_batch_penalty = 0.1
```

类型 `double` · 范围 `[0,1]` · Worker 覆盖 `[worker.N] ntt_batch_penalty` · 级别 `高级`。

仅 balanced 使用，β 默认 0.1。C 为并行路数，P(C) 为总吞吐，取评分 P(C) / C^β 最高的批量。β = 0 追求最高总吞吐，β = 1 追求最低单步延迟。β 越大，增加并行路数所需的吞吐收益越高。
从 A 路增加到 B 路（B > A）时，两档评分相等的条件是 P(B) / P(A) = (B / A)^β。下表列出此时的总吞吐增幅 ((B / A)^β - 1) × 100%，保留两位小数。

|    β | 1 → 2 路 | 2 → 3 路 | 3 → 4 路 |
|-----:|---------:|---------:|---------:|
|    0 |    0.00% |    0.00% |    0.00% |
| 0.05 |    3.53% |    2.05% |    1.45% |
|  0.1 |    7.18% |    4.14% |    2.92% |
|  0.2 |   14.87% |    8.45% |    5.92% |
|  0.5 |   41.42% |   22.47% |   15.47% |
|    1 |  100.00% |   50.00% |   33.33% |

例如 β = 0.1 时，从 3 路增加到 4 路，总吞吐需提高约 2.92% 才能追平评分。假设吞吐从 21000 增至 21400 iter/s，增幅仅 1.90%，因此 3 路评分更高。

### ntt_batch_policy

```toml
ntt_batch_policy = "target"
```

类型 `string` · 范围 `[target|throughput|balanced|latency]` · Worker 覆盖 `[worker.N] ntt_batch_policy` · 级别 `高级`。

Stage1 NTT、GPU PRP 队列和 OpenCL PARAM3 从实测记录中选批。先按任务、设备、显存和 ntt_batch_max_latency_factor 筛选。C 为并行路数，P(C) 为 C 路合计吞吐（iter/s），整批各路前进一步耗时 C / P(C) 秒。

- target（默认）按 ntt_batch_target_percent 判断是否达标。生产中整批达标时优先整批，拆批时取达标的最小实测批量。
- throughput 取 P(C) 最大的批量。总吞吐相同时取较小批量。
- balanced 取 P(C) / C^β 最大的批量，β 为 ntt_batch_penalty。
- latency 取 C / P(C) 最小的批量。每步耗时相同时取总吞吐较高的批量。这里的延迟不含排队时间。

### ntt_batch_target_percent

```toml
ntt_batch_target_percent = 95
```

类型 `int` · 范围 `[1,100]` · Worker 覆盖 `[worker.N] ntt_batch_target_percent` · 级别 `高级`。

仅 target 使用。达标门槛 = 筛选后的总吞吐峰值 × ntt_batch_target_percent / 100，等于门槛也达标。例如峰值为 21600 iter/s，设为 95 时门槛为 20520 iter/s。生产中整批达标时优先整批。需要拆批时，按可用子批的峰值重新计算门槛，取达标的最小实测批量。

<a id="ntt_bpw"></a>

### ntt_bits_per_word

```toml
ntt_bits_per_word = 0
```

类型 `int` · 范围 `0 or [16,31]` · Worker 覆盖 `[worker.N] ntt_bits_per_word` · 级别 `高级`。

每个数字的位数。0 选择最宽精确线性表示或最短安全加权变换。加权模式下，显式值限制最大 digit 位宽。

### ntt_convolution

```toml
ntt_convolution = "auto"
```

类型 `string` · 范围 `[auto|linear|weighted|13|20|21|prpll-3161|prpll-323161]` · Worker 覆盖 `[worker.N] ntt_convolution` · 级别 `高级`。

CUDA Edwards NAF 的 auto 根据调优记录比较 Goldilocks 和满足条件的 CRT 计划。超出原生 NTT 范围的合格任务使用 FFT3161。linear 或 weighted 固定 Goldilocks 卷积。13 选择 KoalaBear + Teddy Bear 线性 CRT，20 选择 2143469569 + 3984986113 加权 CRT，21 选择 2683625473 + 3984986113 加权 CRT。auto 在同一长度的指数超过 type20 四路融合上限且 type21 可融合时加入 type21。CRT 指数上限取决于变换长度、digit 位宽和系数界。prpll-3161（别名 71）选择精确 FFT3161，prpll-323161（别名 74）选择带数值保护的 FFT323161。两种类型支持最多 260046848 位的梅森承载模数和 8192K 点，具体受计划容量与显存限制。

### ntt_curve_init

```toml
ntt_curve_init = "auto"
```

类型 `string` · 范围 `auto|gmp|gwnum|gpu|backend[lower:upper],...` · Worker 覆盖 `[worker.N] ntt_curve_init` · 级别 `高级`。

选择 CUDA NTT 的 Edwards 曲线初始化。auto 依次尝试 gpu[512K:], gwnum[64K:], gmp。混合规则按顺序跳过区间外或不可用的后端，区间左闭右开，K 表示 1024 位。gpu 在支持的位宽上也使用设备精确求逆。

### ntt_length

```toml
ntt_length = 0
```

类型 `int` · 范围 `0, 2^k in [2,1048576], 192 or 384 (types 20 and 21), 3*2^k in [768,786432] (weighted), 5*2^k in [2560,655360] (weighted), or PRPLL lengths from 131072 to 8388608 (PRPLL)` · Worker 覆盖 `[worker.N] ntt_length` · 级别 `高级`。

变换长度。0 推导安全长度或沿用导出的 PRPLL 形状。超过 524288 点的 Goldilocks 长度用于 P-1。原生 radix-3 和 radix-5 需要加权卷积。Edwards、P-1 和 PRP 类型 71 和 74 支持 128K 乘以 2 的幂再乘以 1、3、7、9 或 11，上限为 8192K。

### ntt_max_batch

```toml
ntt_max_batch = 512
```

类型 `int` · 范围 `[1,512]` · Worker 覆盖 `[worker.N] ntt_max_batch` · 级别 `高级`。

Stage1 NTT 调优和生产的批量上限，按 ECM 曲线数或兼容的队列任务数计算。ntt_max_batch_pm1 为 0 时，Pminus1 和 PRP 继承此上限。实际批量还受可用任务数、显存和 ntt_batch_policy 限制。

### ntt_max_batch_pm1

```toml
ntt_max_batch_pm1 = 0
```

类型 `int` · 范围 `[0,512]` · Worker 覆盖 `[worker.N] ntt_max_batch_pm1` · 级别 `高级`。

覆盖 Pminus1 调优及 Pminus1、PRP 队列的并行上限。0 继承当前 Worker 的 ntt_max_batch，1 禁用任务并行，2–512 指定上限。例如设为 3 时，最多同时执行 3 个任务，实际也可能只运行 1 或 2 个。

### ntt_naf_gpu_min_bits

```toml
ntt_naf_gpu_min_bits = "auto"
```

类型 `int|string` · 范围 `[auto|0..5242881]` · Worker 覆盖 `[worker.N] ntt_naf_gpu_min_bits` · 级别 `高级`。

CUDA NTT 生产和调优使用 GPU 构造 Edwards NAF 字典的最小梅森指数。auto 或 0 使用内置门槛，正整数表示指数达到该值时优先 GPU，仍受内存预算限制。5242881 表示所有支持的指数都用 GMP。调优按一条曲线准备字典。

<a id="ntt_outer_max"></a>

### ntt_outer_radix_limit

```toml
ntt_outer_radix_limit = 0
```

类型 `int` · 范围 `[0,4]` · Worker 覆盖 `[worker.N] ntt_outer_radix_limit` · 级别 `高级`。

每个外部 pass 最多融合的 radix-2 层数。0 使用所选配置。

### ntt_pad_batch

```toml
ntt_pad_batch = 0
```

类型 `int` · 范围 `[0|1]` · Worker 覆盖 `[worker.N] ntt_pad_batch` · 级别 `高级`。

0 按任务请求的曲线数运行 Stage1 NTT。1 在资源允许时用真实曲线把尾批补齐到优选批量。新增曲线使用独立 sigma，计入结果和符合条件的 Stage2 交接。

### ntt_profile

```toml
ntt_profile = 0
```

类型 `int` · 范围 `[0|1|2]` · Worker 覆盖 `[worker.N] ntt_profile` · 级别 `高级`。

按长度选择的变换配置：0 自动，1 大 tile（至多 12 层），2 分块 tile（至多 10 层）。显式 tile 和外层设置优先。

### ntt_tight_weighted_bound

```toml
ntt_tight_weighted_bound = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] ntt_tight_weighted_bound` · 级别 `高级`。

CUDA Stage1 的原生 Edwards NAF 使用更紧的无符号系数界。自动选型将通过该界的短加权计划与其他合法计划一同实测。false 使用保守界。

### ntt_tile

```toml
ntt_tile = 0
```

类型 `int` · 范围 `[0,12]` · Worker 覆盖 `[worker.N] ntt_tile` · 级别 `高级`。

融合 tile 的 radix-2 层数。0 使用所选配置。

### ntt_type_pm1

```toml
ntt_type_pm1 = 1
```

类型 `int` · 范围 `0|1|12|20|21|71|74` · Worker 覆盖 `[worker.N] ntt_type_pm1` · 级别 `高级`。

CUDA 和 OpenCL 的 P-1 Stage1 NTT 类型。0 和 1 分别选择线性、加权 Goldilocks，12 选择加权 Goldilocks + M61 CRT，20 和 21 选择 CUDA 融合加权 32 位 CRT，71 和 74 分别使用原生 PRPLL FFT3161 与带数值保护的 FFT323161 计划。P-1 指数超过 20971520 时，省略此项自动选型，或指定 71 或 74。

### ntt_warp_tail

```toml
ntt_warp_tail = "auto"
```

类型 `bool|string` · 范围 `[auto|false|true|0|1]` · Worker 覆盖 `[worker.N] ntt_warp_tail` · 级别 `高级`。

用 warp shuffle 处理 tile 变换的局部尾部。auto 使用所选配置。

<a id="ntt_window"></a>

### ntt_window_bits

```toml
ntt_window_bits = -1
```

类型 `int` · 范围 `[-1,64]` · Worker 覆盖 `[worker.N] ntt_window_bits` · 级别 `高级`。

每次 CUDA Graph 重放处理的阶梯位数。-1 使用所选配置，0 使用直接启动。

<a id="kernel_add"></a>

### opencl_kernel_add

```toml
opencl_kernel_add = ""
```

类型 `string` · 范围 `[auto|<id>|<alias>]` · Worker 覆盖 `[worker.N] opencl_kernel_add` · 级别 `高级`。

指定 OpenCL 模加内核的标识或别名。空值或 auto 由后端选择；通常保持自动，CUDA 后端忽略此键。

<a id="kernel_mul"></a>

### opencl_kernel_mul

```toml
opencl_kernel_mul = ""
```

类型 `string` · 范围 `[auto|<id>|<alias>]` · Worker 覆盖 `[worker.N] opencl_kernel_mul` · 级别 `高级`。

选择 OpenCL 模乘。PARAM3 接受注册的内核 ID 和别名。Edwards 默认 cios，最高 512 bit 可选 fips 或 NVIDIA 专用的 fips_ptx。CUDA 忽略此键。

<a id="kernel_special_mult"></a>

### opencl_kernel_special_mult

```toml
opencl_kernel_special_mult = ""
```

类型 `string` · 范围 `[auto|<id>|<alias>]` · Worker 覆盖 `[worker.N] opencl_kernel_special_mult` · 级别 `高级`。

指定 OpenCL 特殊乘法内核的标识或别名。空值或 auto 由后端选择；通常保持自动，CUDA 后端忽略此键。

<a id="kernel_sqr"></a>

### opencl_kernel_sqr

```toml
opencl_kernel_sqr = ""
```

类型 `string` · 范围 `[auto|<id>|<alias>]` · Worker 覆盖 `[worker.N] opencl_kernel_sqr` · 级别 `高级`。

选择 OpenCL 模平方。PARAM3 接受注册的内核 ID 和别名。Edwards 的 auto 复用所选模乘，cios 强制使用 CIOS，fips 和 NVIDIA 专用的 fips_ptx 在 512 bit 以内使用对称 FIPS。一个 Edwards 任务使用同一种 FIPS 实现。CUDA 忽略此键。

<a id="kernel_sub"></a>

### opencl_kernel_sub

```toml
opencl_kernel_sub = ""
```

类型 `string` · 范围 `[auto|<id>|<alias>]` · Worker 覆盖 `[worker.N] opencl_kernel_sub` · 级别 `高级`。

指定 OpenCL 模减内核的标识或别名。空值或 auto 由后端选择；通常保持自动，CUDA 后端忽略此键。

<a id="tpi"></a>

### opencl_threads_per_integer

```toml
opencl_threads_per_integer = 8
```

类型 `u32` · 范围 `[1|2|4|8|16|32]` · Worker 覆盖 `[worker.N] opencl_threads_per_integer` · 级别 `高级`。

设置 OpenCL 每个大整数使用的线程数，需满足有效 TPI 与整数 limb 数的布局约束。CUDA 后端自行按位宽选择 TPI，不使用此键；不要用它调整 CUDA 的线程块大小。

<a id="wg_size"></a>

### opencl_workgroup_size

```toml
opencl_workgroup_size = 0
```

类型 `int` · 范围 `<x:Z,x>=0>` · Worker 覆盖 `[worker.N] opencl_workgroup_size` · 级别 `高级`。

设置 OpenCL 工作组大小，0 由后端自动选择。显式值必须满足当前设备和内核的限制；CUDA 后端不使用此设置。

### param

```toml
param = "auto"
```

类型 `string` · 范围 `[auto|e|m0|m2|m3]` · Worker 覆盖 `[worker.N] param` · 级别 `常用`。

Stage1 曲线构造。auto 时，队列任务默认用 Edwards，直接输入在 CPU 上默认用 m0，在 GPU 上默认用 m3。curve 可在 auto 时指定曲线。ECMSTAGE1 的存档类型前缀优先。

### pm1_extension_window_bits

```toml
pm1_extension_window_bits = 0
```

类型 `int` · 范围 `[0,8]` · Worker 覆盖 `[worker.N] pm1_extension_window_bits` · 级别 `高级`。

GPU P-1 任意底数扩展与大 B1 Stage 1 阶段的滑动窗口宽度 w。0（默认）自动选择（CRT32 上结合 L2 容量自动在 w=6..7 间选择，其余后端通常 w=5..6），1 强制普通二进制快速幂，2–8 指定显式窗口宽度。

### pm1_stage0_max_b1

```toml
pm1_stage0_max_b1 = 2000000000
```

类型 `u64` · 范围 `[0,9007199254740992]` · Worker 覆盖 `[worker.N] pm1_stage0_max_b1` · 级别 `高级`。

P-1 Stage 0（单次底数 3 指数构建与磁盘缓存）的最大 B1 阈值，类似 Prime95 的 MaxStage0Prime。默认 2000000000（2e9）；超过该阈值后，剩余大素数透明进入 Stage 1 并使用 GPU 滑动窗口快速幂，使超大 B1（如 2e10–5e10+）在有限主机内存下也能高效运行。设为 0 则禁用两段拆分，强制尝试构建完整大 B1。

### pm1_stage1_cost_budget

```toml
pm1_stage1_cost_budget = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] pm1_stage1_cost_budget` · 级别 `高级`。

启用 CUDA P-1 CRT32 Stage 1 的精确单次发射 NTT 耗时预算切步（按 squares + alpha * window_muls <= 256 动态打包并内联 Product 检查点乘法），消除混跑与全 Stage 1 并行时的尾块等待。设为 false 则退回固定等耗时子块切分。

### pm1_stage_group_batch

```toml
pm1_stage_group_batch = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] pm1_stage_group_batch` · 级别 `高级`。

当队列中存在多个 P-1 待跑任务时，优先将同阶段任务（全为 Stage 0 或全为 Stage 1）聚合成同一并行批次，减少跨阶段 L2 缓存互相挤占。

<a id="p95_keep_aid"></a>

### prime95_keep_aid

```toml
prime95_keep_aid = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prime95_keep_aid` · 级别 `高级`。

控制交接任务是否保留 PrimeNet assignment ID。1 保留未被判定失效的 AID，0 一律去掉；已在 Prime95 日志中确认失效的 AID 会去掉，以免任务再次被丢弃。

<a id="p95_recover_lost"></a>

### prime95_recover_lost

```toml
prime95_recover_lost = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prime95_recover_lost` · 级别 `高级`。

控制是否补投被 Prime95 因失效 AID 删除的交接任务。1 根据交接记录和 Prime95 日志检查并去掉 AID 补投，0 关闭自动补投；只对程序能够确认的已交接任务生效。

<a id="p95_sync_dir"></a>

### prime95_save_dir

```toml
prime95_save_dir = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] prime95_save_dir` · 级别 `高级`。

Prime95 存档目录。Montgomery 交接需与 prime95_worktodo_file 同时设置，已有存档只追加完整记录。Pminus1 将原生 m 文件写入此目录；若仅配置接收队列，则写入队列所在目录。

<a id="p95_add_workers"></a>

### prime95_workers

```toml
prime95_workers = ""
```

类型 `string` · 范围 `[<n>|<n>,...|<a>-<b>|auto]` · Worker 覆盖 `[worker.N] prime95_workers` · 级别 `高级`。

选择接收交接任务的 Prime95 worker，可指定单个编号、编号列表或区间；程序在候选 worker 中选择队列较短者。auto 从同目录 prime.txt 读取 NumWorkers；留空追加时不写 worker 段头，按 Prime95 的默认 worker 处理。

<a id="p95_worktodo_path"></a>

### prime95_worktodo_file

```toml
prime95_worktodo_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] prime95_worktodo_file` · 级别 `高级`。

Montgomery 和 Pminus1 交接使用的 Prime95 接收队列路径。Montgomery 还需配置 prime95_save_dir。Pminus1 先发布原生存档，再通过接收队列对应的 .add 文件交接。Edwards 与 GPU PARAM2 保留本地存档。

### progress_average_seconds

```toml
progress_average_seconds = 0
```

类型 `double` · 范围 `[0..60]` · Worker 覆盖 `[worker.N] progress_average_seconds` · 级别 `高级`。

Stage1 CPU/CUDA 实时 s/curve 与剩余时间估计的平均窗口，单位为秒。0 使用最近一次有效采样，不做平均；正值按采样时长累计已完成工作量，最多 60 秒。CUDA 采样排除准备和 checkpoint 写盘；不改变计算、切片、最终计时或日志刷新频率。

### progress_color

```toml
progress_color = "cyan"
```

类型 `string` · 范围 `[none|red|green|yellow|blue|magenta|cyan|white|grey]` · Worker 覆盖 `[worker.N] progress_color` · 级别 `高级`。

选择 Stage1 控制台进度文字颜色。none 关闭着色；此设置不改变普通文件日志内容或计算方式。

### progress_log_seconds

```toml
progress_log_seconds = 60
```

类型 `double` · 范围 `<x:R,finite>` · Worker 覆盖 `[worker.N] progress_log_seconds` · 级别 `高级`。

控制 Stage1 进度行写入日志文件的间隔，单位为秒。正数按间隔记录，0 不记录中间进度，负数记录每次进度更新；完成时的 100% 行仍会记录。此键不限制控制台刷新频率。

### prp_cf_auto

```toml
prp_cf_auto = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prp_cf_auto` · 级别 `常用`。

ECM 或 P-1 找到梅森数新因子后，自动追加本地 PRP-CF，由 Stage1 worker 按队列顺序执行。

### prp_cf_cache

```toml
prp_cf_cache = "prpcf"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] prp_cf_cache` · 级别 `常用`。

完整余数、证明数据和存档。默认跟随程序旁的 PRP 输出根目录，自定义相对路径以 TOML 所在目录为准。

### prp_cf_cert

```toml
prp_cf_cert = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prp_cf_cert` · 级别 `常用`。

启用 proof 时额外导出本地 Cert 文件和 JSON 验证信息。

### prp_cf_keep_points

```toml
prp_cf_keep_points = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prp_cf_keep_points` · 级别 `常用`。

队列任务完成后保留 PRP 中间证明点和轮换存档。默认仅保留终点、已验证证明缓存和结果文件。

### prp_cf_output

```toml
prp_cf_output = "prpcf"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] prp_cf_output` · 级别 `常用`。

PRP 结果和证明根目录，默认在程序旁的 prpcf，每个指数使用一个 M<p>-3 目录。自定义相对路径以 TOML 所在目录为准。

### prp_cf_power

```toml
prp_cf_power = "auto"
```

类型 `int|string` · 范围 `[auto|1..10|+0..+9|-0..-9]` · Worker 覆盖 `[worker.N] prp_cf_power` · 级别 `常用`。

auto 按 Prime95 指数分档，19.5M 取 8。可指定固定值或用 +1、-1 等相对偏移。调整后限制在 1 到 10，极小指数按可用采样点降低。

### prp_cf_proof

```toml
prp_cf_proof = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] prp_cf_proof` · 级别 `常用`。

生成 PRP proof 文件。缺少证明点时可能需要重算。

<a id="stage1_random_sigma"></a>

### random_sigma

```toml
random_sigma = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] random_sigma` · 级别 `常用`。

未指定 σ 时，支持的路径逐曲线随机取值。false 时随机抽取一个起点，之后每条曲线递增 1。GPU Montgomery 批次本身就使用连续 σ。显式 σ 优先。

### save_name_pattern

```toml
save_name_pattern = "{curve}_{target}_{b1}.save"
```

类型 `string` · 范围 `<pattern>` · Worker 覆盖 `[worker.N] save_name_pattern` · 级别 `高级`。

统一设置 CPU/GPU Stage1 自动 save 文件名。{curve}=e|m0|m2|m3；{target}=梅森任务的 m<指数>，否则为 bit<实际位数>；{n}=原任务指数，无任务元数据时为实际位数；{b1}=紧凑 B1。缺少曲线前缀时自动补充。ECMSTAGE1 队列中，类型前缀覆盖 TOML 曲线/param，末尾文件名字段给出 B1；无类型前缀时沿用 TOML。完成/交接行使用实际带前缀的 save；CLI 显式 save 路径保持原样。留空恢复默认。

### sigma

```toml
sigma = 0
```

类型 `u64` · 范围 `<x:Z,0..2^64-1>` · Worker 覆盖 `[worker.N] sigma` · 级别 `高级`。

曲线起始 sigma；0 表示随机生成，连续曲线使用 sigma+i 且不得在 64 位处回绕。CUDA PARAM0 接受完整 64 位范围，PARAM2/3 批次须位于 2^32 以下。CPU 路径的 sigma 超出 Prime95 有符号读取范围时会警告，这不是 Stage1 的限制。ECM/ECM2 任务行的非零 sigma 覆盖此键。

### stage1_cpu_curve_memory_mib

```toml
stage1_cpu_curve_memory_mib = 0
```

类型 `double` · 范围 `[0|(0..1048576]]` · Worker 覆盖 `[worker.N] stage1_cpu_curve_memory_mib` · 级别 `高级`。

CPU Stage1 每条活动曲线的主机内存上限（MiB，支持小数）。多通道 SIMD 后端自动乘以通道数（如 AVX-512 为 8、AVX2 为 4）。0 使用后端默认自动策略（simd_ibdwt 为 8 MiB/曲线）。超出上限时在允许范围内自动降级 NAF 窗口并告警。命令行 --stage1-cpu-curve-memory-mib 可覆盖。

### stage1_cpu_memory_mib

```toml
stage1_cpu_memory_mib = 512
```

类型 `u64` · 范围 `[0|1..1048576]` · Worker 覆盖 `[worker.N] stage1_cpu_memory_mib` · 级别 `常用`。

单个 CPU Stage1 worker 的总主机内存预算（MiB），默认 512。设为 0 表示不设静态上限，仅按运行时检测到的剩余可用内存约束；正值同时受运行时剩余空闲内存封顶。命令行 --stage1-cpu-memory-mib 可覆盖。

<a id="stage1_cpu_compute_threads"></a>

### stage1_cpu_threads

```toml
stage1_cpu_threads = 0
```

类型 `u32` · 范围 `<x:Z,0..2^32-1>` · Worker 覆盖 `[worker.N] stage1_cpu_threads` · 级别 `高级`。

CPU Stage1 算术与准备线程数。0 由后端自动选择。命令行 --cpu-threads 可覆盖。

<a id="stage1_backend"></a>

### stage1_gpu_backend

```toml
stage1_gpu_backend = "auto"
```

类型 `string` · 范围 `[auto|cuda|opencl]` · Worker 覆盖 `[worker.N] stage1_gpu_backend` · 级别 `常用`。

Windows GPU 工作程序。auto 优先同目录的 CUDA 程序及所选编号可见的 CUDA 设备，其次 OpenCL。显式选择要求安装对应程序。设备编号按选中后端解释。--gpu-backend 优先。

<a id="device"></a>

### stage1_gpu_device

```toml
stage1_gpu_device = 0
```

类型 `int` · 范围 `<x:Z,0..device_count-1>` · Worker 覆盖 `[worker.N] stage1_gpu_device` · 级别 `常用`。

选择 GPU 设备编号，从 0 开始。用于 Stage1；Stage2 未显式指定 stage2_device 时也继承此编号。编号对应各可执行文件实际使用的 GPU 后端设备列表。

<a id="ntt_memory_mib"></a>

### stage1_gpu_memory_mib

```toml
stage1_gpu_memory_mib = 0
```

类型 `int` · 范围 `[0,1048576]` · Worker 覆盖 `[worker.N] stage1_gpu_memory_mib` · 级别 `常用`。

单个 GPU Stage1 worker 的总显存预算（MiB），适用于 CUDA NTT、CUDA CGBN 与 OpenCL。默认 0 不设静态上限，按运行时剩余空闲显存自动规划（CUDA 取空闲显存 80%，OpenCL 取报告全局显存的一半）；正值在此基础上进一步封顶。

### stage1_results_file

```toml
stage1_results_file = "stage1_results.jsonl"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage1_results_file` · 级别 `常用`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

统一格式的逐曲线 Stage1 内部 JSONL，包含 CRC32 与执行元数据，与提交文件分开。

<a id="tmp_dir"></a>

### stage1_save_dir

```toml
stage1_save_dir = "."
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage1_save_dir` · 级别 `常用`。

指定 Stage1 曲线存档的输出目录。Stage2 未设置 stage2_save_dir 时也在此目录查找任务引用的 save；此键不是 Stage2 全部临时显存或内存的预算。

### stage1_submission_file

```toml
stage1_submission_file = "results.json.txt"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage1_submission_file` · 级别 `常用`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

Stage1 提交文件每个已完成的 PRP 或 PRPDC 任务写一行 PRP-3 JSON。ECM 整条任务完成后合并 NF（B2=B1），验证后的因子立即单曲线输出。私有账本位于输出目录的 data/ 下。

<a id="cuda_thread_block_size"></a>

### thread_block_size

```toml
thread_block_size = 128
```

类型 `int` · 范围 `[32|64|128|256]` · Worker 覆盖 `[worker.N] thread_block_size` · 级别 `高级`。

仅用于 CUDA Edwards thread 的线程块大小，可选 32、64、128 或 256。CLI --wg 可覆盖，--wg 0 选择 128。

### verbose

```toml
verbose = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] verbose` · 级别 `常用`。

控制普通控制台输出的详细程度。Stage2 中 true 显示阶段切换，false 保留曲线摘要；调试日志由 debug_log 独立控制。Stage1 按各计算后端的普通详细输出规则处理。

## [stage2]

<a id="stage2_auto_b2"></a>

### auto_b2

```toml
auto_b2 = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] auto_b2` · 级别 `常用`。

所有来源均为零 B2 时自动选择。1 按计入 Stage1 成本的全流程单位时间收益选取；0 关闭。须有可用 Stage2 成本与正的 Stage1 秒/曲线。B1 不作为 tune 复用门槛；其他条件由 tune_ignore 控制。当前输入仍检查显存及承载整除关系；估算保留不确定性标记，旧 .cprof 接口保持原资格检查。

<a id="stage2_auto_carrier"></a>

### auto_carrier

```toml
auto_carrier = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] auto_carrier` · 级别 `高级`。

对有效ECMSTAGE2=1,2,p,-1保存点，验证N整除M=2^p-1且2<=p<=16384后加入承载候选。普通成本按target_bits、梅森成本按arithmetic_bits=p查询，并遵循prediction_policy；完整M_p已使用原生梅森算术，不重复加入相同候选。显式承载选项优先；余因子save须匹配任务才能推断p。

<a id="stage2_auto_max_b2"></a>

### auto_max_b2

```toml
auto_max_b2 = 0
```

类型 `u64` · 范围 `<x:Z,0..2^63-8193>` · Worker 覆盖 `[worker.N] auto_max_b2` · 级别 `高级`。

Auto B2 搜索的绝对上限。0 使用 1e14。实际搜索上限同时受 B1 乘以 b2_ratio 允许最大值的约束。显式任务 B2 优先。

<a id="stage2_auto_min_b2"></a>

### auto_min_b2

```toml
auto_min_b2 = 0
```

类型 `u64` · 范围 `<x:Z,0..2^63-8193>` · Worker 覆盖 `[worker.N] auto_min_b2` · 级别 `高级`。

Auto B2 搜索下界。0 使用 B1 的 100 倍。显式下界也需要保证 B2 大于 B1。显式任务 B2 优先。

<a id="stage2_b2"></a>

### b2

```toml
b2 = 0
```

类型 `u64` · 范围 `<x:Z,x=0|B1<x<=2^63-1-8192>` · Worker 覆盖 `[worker.N] b2` · 级别 `常用`。

设置未在命令行或任务行给出非零 B2 时使用的 Stage2 上界。0 表示继续从其他来源选择；显式 B2 必须大于存档的 B1。增大 B2 通常增加搜索范围、运行时间及显存需求；命令行非零 B2 优先于任务行，任务行优先于此键。

### b2_ratio

```toml
b2_ratio = 0
```

类型 `u64` · 范围 `[0|1..1000000]` · Worker 覆盖 `[worker.N] b2_ratio` · 级别 `常用`。

命令行、任务行和 b2 配置均未提供非零 B2 时，非零比例使用存档 B1 × ratio 作为上界。适用于队列及 GPU 直接读档。Pminus1 交接时，任务 B2 为零则输出 B1 × ratio，比例为零也输出零。乘积超出范围会报错。

<a id="stage2_b2_round_chain"></a>

### b2_round_chain

```toml
b2_round_chain = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] b2_round_chain` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

按候选 D 向上凑整 B2。CPU gwpoly 在确定高位后缀后补满已有的最后一个 P 点 G 块。EDS-GW 在独立规划时补满 home window 后的最后一个中间乘积块。CUDA 要求尾点块能走链。调优按实际 B2 采样，日志与内部结果记录请求和实际界限。CPU gwpoly ABI 4、具备原生计划接口的 EDS-GW 和算术位宽至多 16384 位的 CUDA 完整区间默认开启，设为 false 保留请求界限。整数、内存及启用的 Auto B2 上限仍生效。CPU libecm、旧 DLL、CUDA relocation 和标定默认使用固定界限。CUDA 启动探测使用固定界限，显式 ECM 标定要求关闭凑整。CLI --b2-round-chain 覆盖 worker 配置。

<a id="stage2_baby_backend"></a>

### baby_backend

```toml
baby_backend = "coop32"
```

类型 `string` · 范围 `[auto|scalar|coop32]` · Worker 覆盖 `[worker.N] baby_backend` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

CUDA 默认在实际算术位宽 8193..16384 bits 且设备 baby 生成可用时使用 coop32，其他形状使用标量。显式 auto 从标量起步，依据通过校验的配对 tune 结果选择。CLI --baby-backend 覆盖 TOML。省略此键时优先使用显式 NTT_BABY_COOP。OpenCL 使用标量。

<a id="stage2_progress_dir"></a>

### checkpoint_dir

```toml
checkpoint_dir = ""
```

类型 `string` · 范围 `<dir>` · Worker 覆盖 `[worker.N] checkpoint_dir` · 级别 `高级`。

旧版直接读档 .dat 断点的查找目录。空值使用旧进度路径的父目录或队列目录。新队列和直接读档任务共用存档旁的 <save>.stage2.ckpt。

<a id="stage2_progress_file"></a>

### checkpoint_legacy_file

```toml
checkpoint_legacy_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] checkpoint_legacy_file` · 级别 `旧版`。

旧进度文件路径。checkpoint_dir 为空时，在该路径的父目录查找旧版直接读档 .dat 断点。

<a id="stage2_cpu_backend"></a>

### cpu_backend

```toml
cpu_backend = "auto"
```

类型 `string` · 范围 `[auto|gwpoly|eds-gw|ntt|plain]` · Worker 覆盖 `[worker.N] cpu_backend` · 级别 `高级`。

Edwards CPU 续算的算术后端。auto 在相同 B2 与内存预算下比较 GWNUM 乘积树和 EDS-GW，再按合格的整曲线计时择优。有 GWNUM 时从乘积树开始，没有 GWNUM 时使用 libecm。命令行 --backend 可覆盖。

<a id="stage2_cpu_eds_interleave"></a>

### cpu_eds_interleave

```toml
cpu_eds_interleave = "auto"
```

类型 `int|string` · 范围 `[auto|0|1]` · Worker 覆盖 `[worker.N] cpu_eds_interleave` · 级别 `高级`。

CPU EDS-GW 最终递推模式。auto 调优普通窗口和交错计划，0 使用普通窗口，1 要求交错并继续调优路数。命令行 --eds-interleave 可覆盖。

<a id="stage2_cpu_cost_weight"></a>

### cpu_stage2_cost_weight

```toml
cpu_stage2_cost_weight = 0
```

类型 `double` · 范围 `<x:R,finite,x>=0>` · Worker 覆盖 `[worker.N] cpu_stage2_cost_weight` · 级别 `高级`。

CPU Auto B2 排名时给 Stage2 成本的权重。填 0 时按 1 计算。设为 0.5 倾向让 CPU 多承担工作，不影响预测耗时和时间限制。

<a id="stage2_cpu_tune_candidates"></a>

### cpu_tune_candidates

```toml
cpu_tune_candidates = 5
```

类型 `u64` · 范围 `[1,16]` · Worker 覆盖 `[worker.N] cpu_tune_candidates` · 级别 `高级`。

同一条件下每个 CPU Stage2 后端最多比较的计划数。GWNUM 乘积树比较 D 和 F 树布局，EDS-GW 比较 D 和 polymult 长度。1 表示每个可用后端各保留一个计划。乘积树 ABI 4 最多提供三个 D。命令行 --cpu-tune-candidates 可覆盖。

<a id="stage2_cpu_tune_dense_d"></a>

### cpu_tune_dense_d

```toml
cpu_tune_dense_d = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] cpu_tune_dense_d` · 级别 `高级`。

用 ABI 5 调优 GWNUM Stage2 时枚举更细的 D 档位。关闭后使用原有轮候选。命令行 --cpu-tune-dense-d 0|1 可覆盖。

<a id="stage2_cpu_tune_repeat_max"></a>

### cpu_tune_repeat_max

```toml
cpu_tune_repeat_max = 10
```

类型 `u64` · 范围 `[1..1000]` · Worker 覆盖 `[worker.N] cpu_tune_repeat_max` · 级别 `高级`。

Stage2 共用的采样上限。CPU 限制补测和每个方案的汇总统计，正常曲线的新最短耗时仍可更新 best_seconds。CUDA 和 OpenCL 用于运行时采样和候选搜索预算。命令行使用 --tune-runtime-samples N。

<a id="stage2_cpu_tune_repeat_min"></a>

### cpu_tune_repeat_min

```toml
cpu_tune_repeat_min = 3
```

类型 `u64` · 范围 `[1..1000]` · Worker 覆盖 `[worker.N] cpu_tune_repeat_min` · 级别 `高级`。

Stage2 共用的最少已校验观察数。CPU 用于复用方案的最短耗时和校准估时；CUDA 用于候选选型和校准，OpenCL 用于点计划选型。不得大于 cpu_tune_repeat_max。命令行使用 --tune-min-repeats N。

<a id="stage2_cpu_tune_time_gap"></a>

### cpu_tune_time_gap

```toml
cpu_tune_time_gap = 0.1
```

类型 `double` · 范围 `[0..1]` · Worker 覆盖 `[worker.N] cpu_tune_time_gap` · 级别 `高级`。

CPU Stage2 候选的相对成本差小于此值时继续补测，直到差距拉开或达到采样上限。固定 B2 比较单曲线耗时，Auto B2 比较预计找因时间。设为 0 可关闭接近方案的补测。

<a id="stage2_d"></a>

### d

```toml
d = 0
```

类型 `u64` · 范围 `<x:Z,x=0|x>=6,x%2=0>` · Worker 覆盖 `[worker.N] d` · 级别 `高级`。

手动指定 Stage2 算法步长 D。0 自动选形；非零值除满足偶数且不小于 6 外，还必须满足当前引擎的布局限制。D 会改变树规模、批次数和内存需求，通常保持自动。

<a id="stage2_debug_log"></a>

### debug_log

```toml
debug_log = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] debug_log` · 级别 `高级`。

控制是否将 Stage2 调试细节写入独立日志。true 开启，false 关闭；verbose=true 不会自动开启调试日志，开启本选项也不把全部调试输出刷到控制台。

<a id="stage2_debug_log_file"></a>

### debug_log_file

```toml
debug_log_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] debug_log_file` · 级别 `高级`。

指定 Stage2 独立调试日志文件，仅在 debug_log 开启时写入。留空恢复默认文件名；默认名称按 worker 加后缀，显式指定时按原路径使用。

<a id="stage2_factorize_hits"></a>

### decompose_factors

```toml
decompose_factors = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] decompose_factors` · 级别 `高级`。

控制命中因子的附加分解。1 使用共享诊断层，优先本地 PARI DLL，备选外部 GP，不自动使用 GMP 算法；0 只保留 Stage2 已得到并验证的因子。仅完整且全部已证素的分解标为完成；诊断未完成仍保留原始因子与曲线成功状态。

<a id="stage2_adjust_enabled"></a>

### ecm_stage2_adjust

```toml
ecm_stage2_adjust = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] ecm_stage2_adjust` · 级别 `高级`。

用完整无因子曲线的稳定计时校准 Auto B2 的预计耗时。通过校验的倍率写入当前 worker 的配置。设为 false 时停止学习。CPU 权重见 cpu_stage2_cost_weight。

<a id="stage2_ratio_adjust"></a>

### ecm_stage2_adjust_ratio

```toml
ecm_stage2_adjust_ratio = 1
```

类型 `double` · 范围 `<x:R,finite,x>0>` · Worker 覆盖 `[worker.N] ecm_stage2_adjust_ratio` · 级别 `高级`。

Auto B2 的 Stage2 预测耗时倍率。关闭自动校正时，设为 0.5 会将预测耗时减半，包括根据实测得到的预测。开启时，worker 根据实际耗时校正模型预测并保存倍率。

<a id="stage2_auto_ratio_max"></a>

### ecm_stage2_time_ratio_max

```toml
ecm_stage2_time_ratio_max = 0
```

类型 `double` · 范围 `<x:R,finite,x>=0>` · Worker 覆盖 `[worker.N] ecm_stage2_time_ratio_max` · 级别 `高级`。

Auto B2 带误差余量的 Stage2／Stage1 耗时比上限，0 表示不限。

<a id="stage2_auto_ratio_min"></a>

### ecm_stage2_time_ratio_min

```toml
ecm_stage2_time_ratio_min = 0
```

类型 `double` · 范围 `<x:R,finite,x>=0>` · Worker 覆盖 `[worker.N] ecm_stage2_time_ratio_min` · 级别 `高级`。

Auto B2 预计 Stage2／Stage1 耗时比下限，0 表示不限。

<a id="stage2_factor_timeout"></a>

### factor_timeout_seconds

```toml
factor_timeout_seconds = 30
```

类型 `u64` · 范围 `<x:Z,1..600>` · Worker 覆盖 `[worker.N] factor_timeout_seconds` · 级别 `高级`。

设置备选外部 GP 分解调用的超时秒数。本地 PARI 单次进程限 5 秒、单曲线 worker 会话累计限 10 秒；显式选择 GMP 时单次限 2 秒。附加诊断不改变原始因子或 Stage2 成功状态。

<a id="stage2_giant_backend"></a>

### giant_backend

```toml
giant_backend = "coop32"
```

类型 `string` · 范围 `[auto|scalar|coop16|coop32]` · Worker 覆盖 `[worker.N] giant_backend` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

CUDA 默认在实际算术位宽 8193..16384 bits 且可走递推链时使用 coop32。coop16 使用固定 16384-bit 容器，coop32 按位宽分档。显式 auto 从标量起步，依据通过校验的配对 tune 结果选择。CLI --giant-backend 覆盖 TOML。省略此键时优先使用显式 NTT_GIANT_COOP。OpenCL 使用标量。

<a id="stage2_giant_chain"></a>

### giant_chain

```toml
giant_chain = "64"
```

类型 `string` · 范围 `[64|32|auto]` · Worker 覆盖 `[worker.N] giant_chain` · 级别 `高级`。

每条CUDA线程链连续生成的点数，与CUDA线程块大小无关。64保留基线，32显式使用短链；auto在满足cpu_tune_repeat_min门槛的准入实测支持32前保留64，并进行有界正常曲线探测。各策略具有独立tune身份。命中或非单位时按旧64点链重放完整区间。CLI --giant-chain覆盖当前worker配置。

<a id="stage2_giant_tail_balance"></a>

### giant_tail_balance

```toml
giant_tail_balance = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] giant_tail_balance` · 级别 `高级`。

允许完整giant区间的末两点块借整P批次，使两块均可走chain；不改变B2、容量、覆盖及块数。默认false。未实际借块时沿用原成本及缓存身份，不增加重放或同步；实际借块独立记录tune，命中或非单位时重放原区间，重放可能需要更大工作区。CLI --giant-tail-balance覆盖当前worker配置。

<a id="stage2_gp"></a>

### gp

```toml
gp = ""
```

类型 `string` · 范围 `<exe>` · Worker 覆盖 `[worker.N] gp` · 级别 `高级`。

指定附加因子分解的外部 PARI/GP 备选程序，默认先使用本地 PARI DLL。gp.stage1_exe 按 Windows 程序搜索规则查找，也接受完整路径。GP 失败保留 PARI 部分结果，不自动使用 GMP；数据集脚本继续使用各自的 --gp 路径规则。

<a id="stage2_groot_balanced"></a>

### groot_balanced

```toml
groot_balanced = "auto"
```

类型 `bool|string` · 范围 `[auto|false|true|0|1]` · Worker 覆盖 `[worker.N] groot_balanced` · 级别 `高级`。

G根多项式布局："auto"按已验证的NTT拐点模型及实测tune选型，true强制分块均衡布局，false强制连续布局，默认"auto"。不改变giant点块划分或B2/D/P。仅CUDA支持强制布局，OpenCL接受"auto"。CLI --groot-layout auto|true|false覆盖当前worker配置，并保留CLI 0/1别名；tune行记录实际布局0/1。

<a id="stage2_groot_subtree"></a>

### groot_subtree

```toml
groot_subtree = "1[:3072], 0[8192:], auto[]"
```

类型 `int|string` · 范围 `[auto|-1|0|1|slice list]` · Worker 覆盖 `[worker.N] groot_subtree` · 级别 `高级`。

CUDA Stage2 G 树子树策略。0 关闭，1 对支持的原生或承载梅森算术开启四根子树，auto 或 -1 按匹配的 ECM tune 结果选择。自动模式在两种模式均有合格结果前走原路径。切片按实际余因子位宽依次匹配，含起点、不含终点。命令行 --groot-subtree 优先。其他算术路径沿用原树。

<a id="stage2_execution_device"></a>

<a id="stage2-hardware"></a>

### hardware

```toml
hardware = "cpu"
```

类型 `string` · 范围 `[auto|cpu|gpu]` · Worker 覆盖 `[worker.N] stage2_hardware` · 级别 `常用`。

Worker 优先使用 stage2_hardware，其次使用 hardware，兼容旧键 device。Stage2 执行硬件。auto 按 stage2_algorithm 路由，cpu 和 gpu 明确选择硬件类型。CPU 支持 Edwards 存档。命令行使用 --hardware auto|cpu|gpu。

<a id="stage2_log_level"></a>

### log_level

```toml
log_level = -1
```

类型 `int|string` · 范围 `[quiet|curve|phases|batches|debug|0..4]` · Worker 覆盖 `[worker.N] log_level` · 级别 `高级`。

兼容旧配置的控制台日志等级：quiet、curve、phases、batches、debug 分别对应 0..4。未配置时由 verbose 决定；debug 在生产程序中开启独立调试日志，普通控制台最高保持 batches。一般只需使用 verbose 和 debug_log。

<a id="stage2_low_cpu_wait"></a>

### low_cpu_wait

```toml
low_cpu_wait = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] low_cpu_wait` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

可选低CPU策略：CUDA设备阻塞调度（4）配合事件退避轮询；同步读回保持原路径，可能增加耗时。
默认false：自动调度（0）和原生事件等待。命令行--low-cpu-wait 0|1优先，FIFO回收独立生效。
显式配置设置NTT_CUDA_WAIT_MODE、NTT_HOST_EVENT_WAIT，并关闭NTT_HOST_READBACK_WAIT。
未配置时保留专家环境覆盖；读回前休眠可单独实验。

<a id="stage2_ntt_counts"></a>

### ntt_length_counts

```toml
ntt_length_counts = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] ntt_length_counts` · 级别 `高级`。

生产 Stage2 每条曲线结束时输出 NTT 长度计数表：1 开启，0 关闭采集与输出。统计数学变换次数，每次卷积含两个正向与一个逆向；包含多项式初始化及主计算，不含 Stage1 或底层独立算术自检。Edwards/Montgomery 通用，不增加设备计数或额外同步。CLI --ntt-counts 覆盖选定 worker 的 TOML。

<a id="stage2_ntt_two_axis"></a>

### ntt_two_axis

```toml
ntt_two_axis = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] ntt_two_axis` · 级别 `高级`。

统一控制 CUDA Stage2 的 F 树、G 树、Newton 倒数、H fold 和下降是否使用双轴 NTT。双轴路径要求梅森承载、受支持的形状和可用显存。其余乘积使用单轴。命令行 --two-axis-ntt 0|1 优先。此选项在 OpenCL 上不生效。

<a id="stage2_opencl_point_chunk"></a>

### opencl_point_chunk

```toml
opencl_point_chunk = 0
```

类型 `u64` · 范围 `[0..4096]` · Worker 覆盖 `[worker.N] opencl_point_chunk` · 级别 `高级`。

每条 OpenCL 命令的点数。0 自动；正值锁定分块并关闭运行时计划试探。

<a id="stage2_opencl_point_group"></a>

### opencl_point_group

```toml
opencl_point_group = 0
```

类型 `u64` · 范围 `[0..4096]` · Worker 覆盖 `[worker.N] opencl_point_group` · 级别 `高级`。

OpenCL 点工作组大小。0 使用后端默认；正值必须符合设备与内核上限。

<a id="stage2_opencl_point_plan"></a>

### opencl_point_plan

```toml
opencl_point_plan = "auto"
```

类型 `string` · 范围 `[auto|device|chain|cpu]` · Worker 覆盖 `[worker.N] opencl_point_plan` · 级别 `高级`。

OpenCL 点生成。auto 从已验证的默认计划起步，可用完整曲线继续调优。device 使用设备点计划（含已验证短批次）；chain 选择连续巨步种子；cpu 使用 GMP 点及 OpenCL 树。手动计划跳过运行时探索。

<a id="stage2_opencl_point_window"></a>

### opencl_point_window

```toml
opencl_point_window = 0
```

类型 `u64` · 范围 `[0..65536]` · Worker 覆盖 `[worker.N] opencl_point_window` · 级别 `高级`。

巨步坐标暂存窗口点数。0 由后端选型；正值按预算和 G 批次边界调整。

<a id="stage2_opencl_short_point_batch"></a>

### opencl_short_point_batch

```toml
opencl_short_point_batch = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] opencl_short_point_batch` · 级别 `高级`。

允许已验证的短设备批次。关闭后不使用该策略合并 baby 提交及配对 giant。

<a id="stage2_opencl_tune_profile"></a>

### opencl_tune_file

```toml
opencl_tune_file = "stage2_opencl_tune.toml"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] opencl_tune_file` · 级别 `高级`。

原生 OpenCL 点计划计时文件。相对 ecm.toml，可按 worker 覆盖；空路径关闭学习。共用 tune_runtime_enabled、cpu_tune_repeat_min 和 cpu_tune_repeat_max。

<a id="stage2_pack_zero"></a>

### pack_zero

```toml
pack_zero = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] pack_zero` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

每个操作数用一个 GPU 内核完成 digit 打包和补零，覆盖连续输入、设备驻留 gather 及反向输入。其余形状使用原打包路径。命令行 --pack-zero 优先于本键。旧 .cprof 成本配置默认使用 false，显式配置时也须设为 false。

<a id="stage2_parallel_tune_curves"></a>

### parallel_tune_curves

```toml
parallel_tune_curves = 5
```

类型 `u64` · 范围 `[2..16]` · Worker 覆盖 `[worker.N] parallel_tune_curves` · 级别 `高级`。

CUDA Stage2 每个队列调优窗口的曲线数。2 至 4 条按整窗吞吐比较，5 条及以上还检查中段完成吞吐。

<a id="stage2_prediction_policy"></a>

### prediction_policy

```toml
prediction_policy = "model"
```

类型 `string` · 范围 `[model|paired]` · Worker 覆盖 `[worker.N] prediction_policy` · 级别 `高级`。

model：优先使用精确配对实测；其他输入分别按通用、梅森算术位宽区间预测，满足双侧误差保护及当前显存准入才替换。缺调优资料时使用明确标为估算的4060 Laptop/1800MHz基础模型；未覆盖的NTT/驻留区间保留默认。paired恢复原精确位宽/B2实测收益门禁。B1不作为复用门槛。

<a id="stage2_reduce_backend"></a>

### reduce_backend

```toml
reduce_backend = "auto"
```

类型 `string` · 范围 `[auto|scalar|coop32]` · Worker 覆盖 `[worker.N] reduce_backend` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

普通S4逐系数归约：默认auto，在同形状重复对照合格前保留scalar，再按含点启动检查的实测总耗时选择最快项。每个算术家族固定D／布局／链长／点后端，每次仅增加一个缺少的协作变体（两遍／合并），完成有效对照后再继续D搜索。CUDA实际算术8193..16384 bits可使用共享余数；较小位宽和精确梅森归约保持原内核。实际reduce_coop、线程块与内核身份按ECM每行独立记账，即使忽略environment也不混合，独立NTT表继续复用。CLI --reduce-backend覆盖当前worker；省略时保留显式NTT_S4_COOP_REDUCE=0|32。OpenCL实际为scalar。

<a id="stage2_relocation"></a>

### relocation

```toml
relocation = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] relocation` · 级别 `高级`。

可选的生产 GPU Stage2 保守 relocation。保持 B2 和原 giant 终点，干净 NF 使用较短后缀；命中或出现目标 N 非单位（包括 GCD=N）时重放原区间。短点块按完整 G 边界重分。默认 0 保留原算法，CLI --relocation 覆盖当前 worker 的 TOML。D/AutoB2 和内存准入使用原区间估算；本模式不采集 ECM 调优样本、不执行启动 ECM 标定，并禁用显式 --tune ecm；纯 NTT 样本仍可复用。

<a id="stage2_seed_backend"></a>

### seed_backend

```toml
seed_backend = "coop32"
```

类型 `string` · 范围 `[auto|scalar|coop32]` · Worker 覆盖 `[worker.N] seed_backend` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

CUDA 默认在实际算术位宽 8193..16384 bits 且使用成对种子时，以 coop32 生成种子和设备端 [D]Q。显式 auto 从标量起步，依据通过校验的配对 tune 结果选择。CLI --seed-backend 覆盖 TOML。省略此键时优先使用显式 NTT_GIANT_SEED_COOP。OpenCL 使用标量。

<a id="stage2_short_calibration"></a>

### short_calibration

```toml
short_calibration = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] short_calibration` · 级别 `高级`。

无合适 ECM tune 文件、必要组件缺失或任务位宽完全没有可复用校准覆盖时短校准；部分覆盖允许估算。

<a id="stage2_short_calibration_seconds"></a>

### short_calibration_seconds

```toml
short_calibration_seconds = 10
```

类型 `u64` · 范围 `<x:Z,1..600>` · Worker 覆盖 `[worker.N] short_calibration_seconds` · 级别 `高级`。

短校准测量预算，不含首次 CUDA 初始化；到期完成当前测量后停止。

<a id="stage2_short_ntt_batch_tune"></a>

### short_ntt_batch_tune

```toml
short_ntt_batch_tune = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] short_ntt_batch_tune` · 级别 `高级`。

实验性短 NTT 批量选择：读取 stage2_tune_profile，作用于不超过 2^19 的长度。在当前分块预算内按含尾批的预计卷积总时间选型；至少需要两个实测 batch，预计收益须超过 10%。不改变内核配置。纯 NTT 收益不保证完整 Stage2 更快；完成整机验证前默认 false。

<a id="stage2_factor_only"></a>

### skip_prime_attribution

```toml
skip_prime_attribution = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] skip_prime_attribution` · 级别 `高级`。

控制是否跳过命中结果的素数归因诊断，即查找哪些 Stage2 素数对应此次命中。1 跳过此诊断，仍执行因子提取与验证；0 使用引擎默认诊断策略。此键不表示关闭因子分解，也不改变 decompose_factors。

<a id="stage2_stage1_tune_file"></a>

### stage1_tune_file

```toml
stage1_tune_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage1_tune_file` · 级别 `高级`。

Auto B2 的 Stage1 吞吐量调优文件，留空使用当前 Stage2 调优文件。相对路径以配置目录为基准。

### stage2_after_factored

```toml
stage2_after_factored = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] stage2_after_factored` · 级别 `常用`。

Edwards Stage1 命中后，从可复用的终点生成余因子存档并交接给本地 Stage2。Pminus1 命中后也发布任务行，使用交接 B2 和原已知因子列表。所有完成的 Pminus1 任务均写 Prime95 存档。按产生存档的 worker 读取。默认关闭。

### stage2_algorithm

```toml
stage2_algorithm = "gwnum[4096:], gpu[:16385], cpu[]"
```

类型 `string` · 范围 `[gwnum|cpu-ntt|cpu-plain|cpu|gpu|cuda|opencl|slice list]` · Worker 覆盖 `[worker.N] stage2_algorithm` · 级别 `常用`。

统一 Stage2 在 hardware 为 auto 时按任务选型。按存档实际模数位宽从左到右匹配，含下界、不含上界，[] 匹配任意位宽。CPU 规则要求 Edwards。gwnum 要求 GWNUM DLL，可按 cpu_backend 使用 auto 或 eds-gw，默认计划为 gwpoly。cpu-ntt 和 cpu-plain 使用 libecm，cpu 读取 cpu_backend，gpu 读取 stage2_gpu_backend。CUDA 输入上限为 65536 位，OpenCL 为 16384 位。

### stage2_cpu_curve_workers

```toml
stage2_cpu_curve_workers = "auto"
```

类型 `u64|string` · 范围 `[auto|1..1024]` · Worker 覆盖 `[worker.N] stage2_cpu_curve_workers` · 级别 `常用`。

CPU Stage2 同进程并发曲线槽数。默认 auto 按总线程数与内存预算无退化自动切分，预算紧张时自动回退 1 串行；设为 1 强制单曲线串行；设为 N 请求最多 N 条曲线并发。命令行 --curve-workers 可覆盖。

### stage2_cpu_memory_mib

```toml
stage2_cpu_memory_mib = 4096
```

类型 `u64` · 范围 `[1,1048576]` · Worker 覆盖 `[worker.N] stage2_cpu_memory_mib` · 级别 `常用`。

单个 CPU Stage2 worker 的总主机内存预算（MiB），默认 4096。运行时额外检测系统剩余空闲内存并取较小值封顶。不可与旧键 cpu_memory_mib 在同一表内同时设置。命令行 --memory-mib 可覆盖。

### stage2_cpu_threads

```toml
stage2_cpu_threads = 1
```

类型 `u64` · 范围 `[1,1024]` · Worker 覆盖 `[worker.N] stage2_cpu_threads` · 级别 `高级`。

每个 CPU Stage2 worker 请求的线程数，以所选亲和性范围可用的线程数为上限。命令行 --threads 可覆盖。

<a id="stage2_backend"></a>

### stage2_gpu_backend

```toml
stage2_gpu_backend = "auto"
```

类型 `string` · 范围 `[auto|cuda|opencl]` · Worker 覆盖 `[worker.N] stage2_gpu_backend` · 级别 `常用`。

Windows GPU 工作程序。auto 优先同目录的 CUDA 程序及所选编号可见的 CUDA 设备，其次 OpenCL。显式选择要求安装对应程序。设备编号按选中后端解释。--gpu-backend 优先。

<a id="stage2_parallel"></a>

### stage2_gpu_curve_workers

```toml
stage2_gpu_curve_workers = "serial"
```

类型 `string` · 范围 `[auto|serial|dual]` · Worker 覆盖 `[worker.N] stage2_gpu_curve_workers` · 级别 `高级`。

GPU Stage2（CUDA）曲线并发模式。auto 实测串行与可准入双槽；默认 serial 串行执行；dual 请求双槽并检查显存准入。不可与旧键 curve_concurrency 在同一表内同时设置。命令行使用 --parallel auto|0|1|2。

<a id="stage2_device"></a>

### stage2_gpu_device

```toml
stage2_gpu_device = -1
```

类型 `int` · 范围 `[-1|0..2^31-1]` · Worker 覆盖 `[worker.N] stage2_gpu_device` · 级别 `常用`。

Stage2 CUDA 设备编号。-1 继承 Stage1 的 device；0 及以上显式选择 CUDA 设备。

<a id="stage2_arena_mb"></a>

### stage2_gpu_memory_mib

```toml
stage2_gpu_memory_mib = 0
```

类型 `u64` · 范围 `<x:Z,0..2^20>` · Worker 覆盖 `[worker.N] stage2_gpu_memory_mib` · 级别 `常用`。

单个 GPU Stage2 worker 的总显存工作区预算（MiB）。默认 0 不设静态上限，按运行时检测到的剩余空闲显存自动规划；正值在空闲显存内限制 CUDA NTT 池或 OpenCL Stage2 设备缓冲区。不可与旧键 gpu_workspace_mib 或 arena_mib 在同一表内同时设置。命令行使用 --gpu-workspace-mib N。

### stage2_results_file

```toml
stage2_results_file = ""
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage2_results_file` · 级别 `常用`。

CPU 与 GPU 队列任务的可选逐曲线 JSONL。留空时队列不写，直接运行 save 使用默认文件名。旧 checkpoint 迁移完成前保留原 JSONL。

### stage2_save_dir

```toml
stage2_save_dir = ""
```

类型 `string` · 范围 `<dir>` · Worker 覆盖 `[worker.N] stage2_save_dir` · 级别 `高级`。

指定 Stage2 查找任务所引用 save 的目录。留空继承共享 tmp_dir；任务给出绝对 save 路径时直接使用该路径。程序读取并验证源 save，不修改其内容。

### stage2_submission_file

```toml
stage2_submission_file = "results.json.txt"
```

类型 `string` · 范围 `<path>` · Worker 覆盖 `[worker.N] stage2_submission_file` · 级别 `常用`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

仅含提交字段的ECM JSON行，与内部结果JSONL分开；FFT长度参考Prime95 mult.asm。个人标识与校验值仅保存在本地忽略文件中。

<a id="stage2_target_factor_bits"></a>

### target_factor_bits

```toml
target_factor_bits = 0
```

类型 `u64` · 范围 `<x:Z,0|2..16384>` · Worker 覆盖 `[worker.N] target_factor_bits` · 级别 `高级`。

Dickman 半光滑成功概率的目标素因子位数；0 根据 B1 推荐，与完整模数位宽不同。

<a id="stage2_tune_arithmetic"></a>

### tune_arithmetic

```toml
tune_arithmetic = "both"
```

类型 `string` · 范围 `[both|generic|mersenne]` · Worker 覆盖 `[worker.N] tune_arithmetic` · 级别 `高级`。

显式位宽网格ECM tune的算术家族：both同时测量；generic使用通用可能素数；mersenne使用去除真因子指数继承因子及小因子后的2^p-1承载算术。p为网格要求的算术位宽，实际余因子位宽另行记录。真实worktodo_file/save配对仍遵循auto_carrier；无效或产生因子的合成梅森样本跳过，不写成计时数据。

<a id="stage2_tune_budget_seconds"></a>

### tune_budget_seconds

```toml
tune_budget_seconds = 1800
```

类型 `u64` · 范围 `<x:Z,1..86400>` · Worker 覆盖 `[worker.N] tune_budget_seconds` · 级别 `高级`。

调优预算，包含输入准备、测量及显式开启的预热。每个位宽/B2 从默认模型的 D 开始比较邻档，仅沿超过 2% 且跨过 MAD 噪声界限的实测收益移动。复用已测候选；到期完成正在运行的测量并保留有效摘要。

<a id="stage2_tune_condition_tag"></a>

### tune_condition_tag

```toml
tune_condition_tag = ""
```

类型 `string` · 范围 `<text>` · Worker 覆盖 `[worker.N] tune_condition_tag` · 级别 `高级`。

可选测量条件标签，例如固定频率或功耗。不同标签保留独立最快汇总；忽略 environment 时允许复用。

<a id="stage2_tune_error_limit"></a>

### tune_error_limit

```toml
tune_error_limit = 0.08
```

类型 `double` · 范围 `<x:R,0<x<=1>` · Worker 覆盖 `[worker.N] tune_error_limit` · 级别 `高级`。

非负完整曲线成本模型的留一验证相对误差门限。稀疏估算保留不确定性标记，不能覆盖默认 D；局部下降比较实测中位数与 MAD，不用预测误差决定移动。

<a id="stage2_tune_ignore"></a>

### tune_ignore

```toml
tune_ignore = "gpu,driver,cuda,backend,environment"
```

类型 `string` · 范围 `[gpu|driver|cuda|backend|memory|environment],...` · Worker 覆盖 `[worker.N] tune_ignore` · 级别 `高级`。

逗号分隔的复用忽略项；留空核对全部条件。memory 默认匹配执行路径。算术合法性及当前显存准入始终检查。

<a id="stage2_tune_runtime"></a>

### tune_runtime_enabled

```toml
tune_runtime_enabled = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] tune_runtime_enabled` · 级别 `高级`。

CUDA Stage1 NTT 在生产前补测缺失位宽，关闭时只读选型。Stage2 CUDA 按设备、环境与执行形状累计通过检查的无因子生产计时。完全相同参数合并为一条 matrix 记录，保存 repeats、平均耗时和样本标准差，包含较慢观察。行内版本与 UTC 更新时间仅记录来源，程序升级保留兼容计时。model 选型优先试跑合法梅森承载，再比较普通路径和有希望的 D。达到 cpu_tune_repeat_min 后采用实测最快均值。B1 不限制 CUDA 成本复用。CPU 在 [cpu_stage2] 分别记录乘积树和 EDS-GW 的耗时。固定 B2 时，auto 在满足 CPU 采样条件后按通过检查的最快整曲线耗时比较两个后端。乘积树在预检一致时可跨位宽和预算复用，EDS-GW 按位宽与递推方案匹配。写入使用共享锁和原子替换，缓存失败不影响已完成的曲线。false 关闭单曲线试跑、采集和写回，CPU 仍可只读复用合格记录。双槽队列由 curve_concurrency 控制。OpenCL 固定几何，在 opencl_tune_file 中学习点计划。

<a id="stage2_tune_warmup"></a>

### tune_warmup

```toml
tune_warmup = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] tune_warmup` · 级别 `高级`。

0 表示 ECM/NTT 调优及启动短校准直接开始正式测量，不执行丢弃的预热轮次；1 表示每个形状先运行一轮经过核验的预热，占用相同预算但不计入中位数/MAD。CLI --tune-warmup 0|1 覆盖此键；必要算术检查始终执行。

<a id="stage2_type20_ladder"></a>

### type20_ladder

```toml
type20_ladder = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] type20_ladder` · 级别 `常用`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

在 CUDA 用 Type 20 加权 CRT NTT 计算 baby 和 giant 的独立梯形点乘，以及设备驻留的 giant 点链递推。要求精确梅森算术位宽为 16385..52073 位、形状合格且有可用工作区。显式 TOML 覆盖 NTT_STAGE2_TYPE20_LADDER。此选项在 OpenCL 上不生效。

<a id="stage2_type20_products"></a>

### type20_products

```toml
type20_products = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] type20_products` · 级别 `常用`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

在 CUDA 用 Type 20 加权 CRT NTT 计算 baby 分母树及末尾叶值块积。要求精确梅森算术位宽为 16385..52073 位、形状合格且有可用工作区。显式 TOML 覆盖 NTT_STAGE2_TYPE20。此选项在 OpenCL 上不生效。

<a id="stage2_weighted_ntt"></a>

### weighted_ntt

```toml
weighted_ntt = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] weighted_ntt` · 级别 `高级`。

生产 CUDA 后端可启用的多项式卷积。直接打包时融合首层 DIF，逆变换末层重建高低两半。需启用 pack_zero。没有缓存根表或直接设备打包的调用使用全长路径。OpenCL 不启用该 TOML 预设。命令行 --weighted-ntt 0|1 优先。

<a id="stage2_parallel_workspace"></a>

### workspace_policy

```toml
workspace_policy = "auto"
```

类型 `string` · 范围 `[auto|independent|leased]` · Worker 覆盖 `[worker.N] workspace_policy` · 级别 `高级`。

independent 为两个 CUDA Stage2 槽分别分配工作区。leased 允许下一槽先准备和计算 Baby 点，到 F 树前再租用大工作区。auto 比较两种模式，只有租约可准入时直接使用 leased。

## [primenet]

### assignment_guard

```toml
assignment_guard = "off"
```

类型 `string` · 范围 `[off|normal|strict]` · Worker 覆盖 `[worker.N] assignment_guard` · 级别 `高级`。

新领任务的偏好检查。off 接受所有受支持的任务，normal 要求同属 ECM 或 PRP，strict 还要求有无已知因子及 PRP 首测或复核与偏好一致。

### auto_fetch

```toml
auto_fetch = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `[worker.N] auto_fetch` · 级别 `常用`。

允许 Stage1 worker 自动领取任务。

### auto_upload

```toml
auto_upload = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `常用`。

按选定的通信方式提交符合条件的新 JSON 结果。

### auto_upload_proofs

```toml
auto_upload_proofs = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `高级`。

PRP 结果收到成功回执后自动上传校验通过的 proof，需同时开启 auto_upload 并选择 PRP。上传后保留本地文件。

### checkin_hours

```toml
checkin_hours = 1
```

类型 `int` · 范围 `[1..24]` · Worker 覆盖 `不支持` · 级别 `高级`。

进度上报间隔，单位为小时。

### communication_mode

```toml
communication_mode = "auto"
```

类型 `string` · 范围 `[auto|manual]` · Worker 覆盖 `不支持` · 级别 `常用`。

auto 允许后台通信。manual 继续在本地收集结果，仅在用户主动操作时连接 PrimeNet。

### computer_guid

```toml
computer_guid = ""
```

类型 `string` · 范围 `<string>` · Worker 覆盖 `不支持` · 级别 `高级`。

HTTPS 注册成功后由客户端记录 PrimeNet 确认的电脑 GUID。请勿分享此标识及配套状态目录。

### computer_update_hours

```toml
computer_update_hours = 24
```

类型 `int` · 范围 `[1..168]` · Worker 覆盖 `不支持` · 级别 `高级`。

所有 Worker 共用的电脑资料更新间隔，单位为小时。仅手动通信时等待用户主动操作。

### ecm_b1_fallback

```toml
ecm_b1_fallback = "builtin"
```

类型 `string` · 范围 `[builtin|keep]` · Worker 覆盖 `[worker.N] ecm_b1_fallback` · 级别 `高级`。

手动表未命中时，在相同限制下尝试内置表或保留倍率后的 B1。

### ecm_b1_levels

```toml
ecm_b1_levels = []
```

类型 `u64_array` · 范围 `<positive integers>` · Worker 覆盖 `[worker.N] ecm_b1_levels` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

严格递增的自定义 B1 表。空数组恢复内置档位。

### ecm_b1_map

```toml
ecm_b1_map = "builtin"
```

类型 `string` · 范围 `[builtin|custom|off]` · Worker 覆盖 `[worker.N] ecm_b1_map` · 级别 `高级`。

显式写入此键时，即使数值与内置默认值相同，也可能覆盖 worker 后缀、路径或环境变量的隐式规则。

就近映射至标准档位、自定义档位或只应用倍率。

### ecm_b1_max_ratio

```toml
ecm_b1_max_ratio = 2.0
```

类型 `double` · 范围 `[1..1000]` · Worker 覆盖 `[worker.N] ecm_b1_max_ratio` · 级别 `高级`。

手动档位与倍率后 B1 的最大比值，最多三位小数。

### ecm_b1_min_ratio

```toml
ecm_b1_min_ratio = 0.5
```

类型 `double` · 范围 `[0.001..1]` · Worker 覆盖 `[worker.N] ecm_b1_min_ratio` · 级别 `高级`。

手动档位与倍率后 B1 的最小比值，最多三位小数。

### ecm_bounds_multiplier

```toml
ecm_bounds_multiplier = 1.0
```

类型 `double` · 范围 `[1..20]` · Worker 覆盖 `[worker.N] ecm_bounds_multiplier` · 级别 `高级`。

在映射前乘以此倍率，最多三位小数。任务 B2 写 0，沿用 Stage2 设置。

### ecm_max_curves

```toml
ecm_max_curves = 0
```

类型 `u32` · 范围 `[0..4294967295]` · Worker 覆盖 `[worker.N] ecm_max_curves` · 级别 `高级`。

每份分配曲线数上限，0 表示不限。

### ecm_min_curves

```toml
ecm_min_curves = 0
```

类型 `u32` · 范围 `[0..4294967295]` · Worker 覆盖 `[worker.N] ecm_min_curves` · 级别 `高级`。

每份分配曲线数下限，0 表示不限。

### enabled

```toml
enabled = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `常用`。

启用 PrimeNet 同步。默认使用本地模拟，联网须显式选择 https。

### keep_running

```toml
keep_running = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `高级`。

退出 GUI 后保留同步进程。

### last_sync_utc

```toml
last_sync_utc = ""
```

类型 `string` · 范围 `<string>` · Worker 覆盖 `不支持` · 级别 `高级`。

客户端维护的上次同步成功时间，使用 UTC。

### max_assignments

```toml
max_assignments = 2
```

类型 `int` · 范围 `[1..1000]` · Worker 覆盖 `[worker.N] max_assignments` · 级别 `高级`。

每个领取 worker 的未结任务上限，包括 Stage2 和待提交结果。

### max_exponent

```toml
max_exponent = 0
```

类型 `int` · 范围 `[0..2147483647]` · Worker 覆盖 `[worker.N] max_exponent` · 级别 `高级`。

新任务指数上限，0 表示不限。

### min_exponent

```toml
min_exponent = 0
```

类型 `int` · 范围 `[0..2147483647]` · Worker 覆盖 `[worker.N] min_exponent` · 级别 `高级`。

新任务指数下限，0 表示不限。

### proof_chunk_mib

```toml
proof_chunk_mib = 7
```

类型 `int` · 范围 `[1..8]` · Worker 覆盖 `不支持` · 级别 `高级`。

每个 proof 上传分块的大小上限，单位为 MiB。

### prp_checkin_minutes

```toml
prp_checkin_minutes = 60
```

类型 `int` · 范围 `[5..1440]` · Worker 覆盖 `不支持` · 级别 `高级`。

PRP 有新增进度时的上报间隔，单位为分钟，不超过 checkin_hours。无进展时沿用 checkin_hours。

### stage2_backlog_guard

```toml
stage2_backlog_guard = "off"
```

类型 `string` · 范围 `[off|normal|strict]` · Worker 覆盖 `[worker.N] stage2_backlog_guard` · 级别 `高级`。

领取 ECM 的来源 Worker 执行的 Stage2 积压保护。off 仅检查交接路由，normal 检查实际排队的 Stage2 工作，strict 还预测后续交接和期间消化的工作量。

### stage2_backlog_hours

```toml
stage2_backlog_hours = 24
```

类型 `int` · 范围 `[1..4320]` · Worker 覆盖 `[worker.N] stage2_backlog_hours` · 级别 `高级`。

来源开启积压保护时，接收者的 Stage2 积压工时达到该值即视为已满，降至一半恢复可用。

### transport

```toml
transport = "simulation"
```

类型 `string` · 范围 `[simulation|https]` · Worker 覆盖 `不支持` · 级别 `常用`。

simulation 仅使用本地文件。启用同步并选择 https 后会向 PrimeNet 注册、领取任务、报告进度和提交所选结果。测试与真实工作请使用独立工作流。

### upload_types

```toml
upload_types = ["F", "NF", "PRP"]
```

类型 `string_array` · 范围 `[F,NF,PRP,S1-NF]` · Worker 覆盖 `不支持` · 级别 `常用`。

F 提交两个阶段的因子，NF 仅提交 Stage2 无因子结果，PRP 包括 C 和 P。可选 S1-NF 提交 Stage1 无因子结果。空数组关闭全部类型。

### user_id

```toml
user_id = ""
```

类型 `string` · 范围 `<string>` · Worker 覆盖 `不支持` · 级别 `常用`。

PrimeNet 注册用的登录 ID。留空时沿用 [shared].user。结果 JSON 保留原署名。真实 ID 只填入本地工作流配置。

### work_cache_hours

```toml
work_cache_hours = 12
```

类型 `int` · 范围 `[0..4320]` · Worker 覆盖 `[worker.N] work_cache_hours` · 级别 `高级`。

缓存工时目标，降至一半补领。0 仅按份数补领。

### work_preference

```toml
work_preference = 8
```

类型 `int` · 范围 `[5|8|150|151|160|161]` · Worker 覆盖 `[worker.N] work_preference` · 级别 `高级`。

5、8 分别领取小梅森数和余因子 ECM。150、151 为普通 PRP 首测、复核，160、161 为余因子 PRP 首测、复核。

## [gui]

### body_font_size

```toml
body_font_size = 15
```

类型 `int` · 范围 `[10..30]` · Worker 覆盖 `不支持` · 级别 `高级`。

正文与日志字号（逻辑像素），独立于界面 DPI 比例；主要操作与次要说明使用各自偏移，标题保持相对比例。

### display_language

```toml
display_language = "en"
```

类型 `string` · 范围 `[en|zh]` · Worker 覆盖 `不支持` · 级别 `高级`。

界面语言；中文字体不可用时回退英文。

### dock_layout

```toml
dock_layout = ""
```

类型 `string` · 范围 `<escaped_blob>` · Worker 覆盖 `不支持` · 级别 `旧版`。

保存 GUI 面板停靠布局的转义数据。留空使用默认布局；由 GUI 自动写回，手动修改不完整数据可能使布局无法恢复。

### dock_layout_ver

```toml
dock_layout_ver = 0
```

类型 `int` · 范围 `<x:Z,x>=0>` · Worker 覆盖 `不支持` · 级别 `旧版`。

保存已写入布局的版本编号，由 GUI 管理。版本早于当前默认布局时会重建布局；此键不是用户选择 GUI 功能版本的开关。

### exit_confirm

```toml
exit_confirm = "ask"
```

类型 `string` · 范围 `[ask|stop|kill]` · Worker 覆盖 `不支持` · 级别 `高级`。

控制关闭GUI时如何处理运行中的worker：ask先询问，stop请求安全停止，kill立即终止。Stage1写检查点后退出；Stage2完成当前曲线、记录完成进度后退出。强制终止可能丢失未存的Stage1计算或当前Stage2曲线。

### external_windows

```toml
external_windows = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

重启后允许原生独立面板窗；默认在主窗口内停靠/浮动，以规避已观察到的慢呈现路径。

### follow_log

```toml
follow_log = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

跟随新的 worker 输出。

### font

```toml
font = ""
```

类型 `string` · 范围 `<ttf|ttc>` · Worker 覆盖 `不支持` · 级别 `旧版`。

指定 GUI 使用的 .ttf 或 .ttc 字体文件。留空由程序按界面语言选择系统字体；需要中文界面时应使用包含中文字形的字体。

### font_size

```toml
font_size = 0
```

类型 `float|string` · 范围 `[auto|<x:R,6..96>]` · Worker 覆盖 `不支持` · 级别 `旧版`。

设置 GUI 字号，单位为像素，可使用小数。auto 或空值按 15*DPI 比例自动选择；小于 6 或非有限数恢复自动，大于 96 按 96 处理。手动字号不会再按自动规则选择大小。

### font_snap

```toml
font_snap = true
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `旧版`。

控制字体是否对齐像素网格。1 开启，0 关闭；小数字号或不同 DPI 下可比较显示清晰度。兼容 off、false、no 关闭，其他值按开启处理，字符串区分大小写。

### gpu_clock_ranges

```toml
gpu_clock_ranges = ""
```

类型 `string` · 范围 `<GPU-UUID:minMHz-maxMHz[:auto];...>` · Worker 覆盖 `不支持` · 级别 `高级`。

GUI v2 的 GPU 核心频率草稿：GPU-<UUID>:最小MHz-最大MHz，多卡用分号分隔。可选 :auto 启用启动时一次、每个本地整点、以及每次连续越界 5 秒后的单次自动应用；检测复用监控采样。无 :auto 时载入不修改硬件。保存不应用本次草稿；点击应用才启用本次范围和自动选项。恢复默认关闭本次会话自动应用，不删除保存草稿。空值不保存范围，不改变 worker 计算配置。

### gpu_history_seconds

```toml
gpu_history_seconds = 60
```

类型 `int` · 范围 `[15|30|60|120]` · Worker 覆盖 `不支持` · 级别 `高级`。

GPU 图表时间范围（秒），所有设备共用并随界面偏好保存；不改变 500 ms 采样间隔。

### gpu_poll_ms

```toml
gpu_poll_ms = 500
```

类型 `int` · 范围 `<x:Z,100..2^31-1>` · Worker 覆盖 `不支持` · 级别 `高级`。

设置 GPU 监控查询间隔，单位为毫秒，最小为 100。增大可减少 NVML 查询频率；此键只影响监控数据更新，不控制计算 kernel 的调度。

### graceful_stop_ms

```toml
graceful_stop_ms = 300000
```

类型 `i64` · 范围 `<x:Z,1000..3600000>` · Worker 覆盖 `不支持` · 级别 `高级`。

请求安全停止后等待的最长时间，单位毫秒。进程退出结束等待；到期仍运行的worker强制终止。应为Stage1检查点写入或当前Stage2整条曲线留足时间；Stage2曲线计数不是中间算术存档。

### group_order_gp

```toml
group_order_gp = ""
```

类型 `string` · 范围 `<path-to-gp.exe|empty>` · Worker 覆盖 `不支持` · 级别 `旧版`。

群阶分解界面使用的外部 PARI/GP 备选程序路径。Auto 默认先使用本地 PARI DLL；空值在需要 GP 时从 PATH 查找。此路径仅供 GUI 使用，计算 worker 使用相同诊断层，但 GP 路径独立设置。

### inspector

```toml
inspector = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

宽窗口显示 worker 检查区。

### language

```toml
language = "english"
```

类型 `string` · 范围 `<xml-stem>` · Worker 覆盖 `不支持` · 级别 `高级`。

选择 GUI 界面语言，值为 localization 目录下语言 XML 文件的文件名主体，不带 .xml。找不到所需资源或字体不能显示该语言时，按 GUI 的回退规则使用可显示的界面。

### language_file

```toml
language_file = ""
```

类型 `string` · 范围 `<string, up to 255 bytes>` · Worker 覆盖 `不支持` · 级别 `高级`。

程序旁localization/v2目录中的界面XML文件名；空值按旧en/zh选择迁移。配套options.*.xml不是可选界面文件。

### localization_dir

```toml
localization_dir = ""
```

类型 `string` · 范围 `<dir>` · Worker 覆盖 `不支持` · 级别 `高级`。

指定 GUI 语言 XML 文件目录。留空使用 GUI 可执行文件旁的 localization 目录；从开发构建目录运行时还会尝试源码中的语言资源目录。

### logs

```toml
logs = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

开启Workers管理页日志；其他视图的自动隐藏不改变此保存偏好。

### logs_keep_visible

```toml
logs_keep_visible = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

已开启日志跨页保持可见；关闭时跟随可见的Workers管理页，其他视图可临时手动打开。

### nav_collapsed

```toml
nav_collapsed = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

将左侧导航缩为图标栏。

### nav_expanded_width

```toml
nav_expanded_width = 0
```

类型 `int` · 范围 `[0..16384]` · Worker 覆盖 `不支持` · 级别 `高级`。

上次展开的导航宽度，以逻辑像素计。0 使用默认宽度。

### nav_hide_tab_bar

```toml
nav_hide_tab_bar = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

导航顶部标签栏默认收起，保存的选择在重启及布局重建后保留。

### nav_order

```toml
nav_order = "012374568"
```

类型 `string` · 范围 `<string, up to 9 bytes>` · Worker 覆盖 `不支持` · 级别 `高级`。

稳定页面编号0..8；5打开设置。旧排序追加新页面（含 PrimeNet），不重置布局。

### page

```toml
page = 0
```

类型 `int` · 范围 `[0..8]` · Worker 覆盖 `不支持` · 级别 `高级`。

页面：0任务、1结果、2生成器、3概率、4 GPU、6组件、7群阶分解、8 PrimeNet；5打开设置。

### pause_schedule

```toml
pause_schedule = []
```

类型 `string_array` · 范围 `["application, Worker, weekday, time", ...]` · Worker 覆盖 `不支持` · 级别 `高级`。

GUI v2 暂停规则。每项依次填写应用、Worker、星期、时间。例如 ["foobar, [1,3-5], Mon-Fri, 08:30-17:30"]。应用按运行程序路径的子串匹配，忽略大小写。仅按时间暂停时使用 *。空数组关闭计划。

### pet_animate

```toml
pet_animate = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

按既有 GUI 节奏动画，不另开渲染循环。

### pet_enabled

```toml
pet_enabled = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

显示兼容 ELYTerminal 行为的窗口边缘宠物。

### pet_left

```toml
pet_left = 72
```

类型 `float` · 范围 `[0..16384]` · Worker 覆盖 `不支持` · 级别 `高级`。

宠物相对主窗口左缘的逻辑单位偏移。

### pet_skin

```toml
pet_skin = "classic"
```

类型 `string` · 范围 `[classic|miss_pink_elf|herrscher_of_human_ego|hi_love_elf]` · Worker 覆盖 `不支持` · 级别 `高级`。

ELY 外观，即时切换；选择项使用装甲的完整英文名称。

### primary_font_offset

```toml
primary_font_offset = 1
```

类型 `int` · 范围 `[0..6]` · Worker 覆盖 `不支持` · 级别 `高级`。

主要操作字号相对正文的偏移（逻辑像素）；次要按钮和日志正文保持正文字号。

### probability_auto

```toml
probability_auto = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率页停止编辑 400 毫秒后自动计算。

### probability_chart

```toml
probability_chart = 0
```

类型 `int` · 范围 `[0..2]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率图选择。0 单曲线，1 按因子大小查看累计值，2 按曲线数查看累计值。

### probability_digits

```toml
probability_digits = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率页用十进制位数显示指定因子大小。

### probability_mode

```toml
probability_mode = 0
```

类型 `int` · 范围 `[0..2]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率页计划方式。0 运行曲线，1 达到目标，2 增加深度。

### probability_profile

```toml
probability_profile = 0
```

类型 `int` · 范围 `[0..7]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率页上次选中的内置曲线预设，编号 0 至 7。

### probability_ratio

```toml
probability_ratio = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

概率页按 B2/B1 比例输入 B2。

### probability_t_level_digits

```toml
probability_t_level_digits = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

以十进制位输入和显示 t-level。关闭后使用 bit。TF 深度始终以 bit 表示。

### process_priority

```toml
process_priority = "below_normal"
```

类型 `string` · 范围 `[idle|below_normal|normal|above_normal|high]` · Worker 覆盖 `不支持` · 级别 `高级`。

设置 GUI 启动的 worker 进程优先级。below_normal 为默认，较低优先级便于同时使用电脑；此键不是 GPU 独占或显卡占用率设置。

### raw_log

```toml
raw_log = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

显示原始输出而非分类事件。

### refresh_hz

```toml
refresh_hz = 10
```

类型 `int` · 范围 `<x:Z,1..60>` · Worker 覆盖 `不支持` · 级别 `高级`。

GUI 空闲时绘制帧与 worker 状态处理的目标频率，单位为 Hz。输入消息会及时唤醒界面；提高此值可使图表和状态显示更平滑，但增加界面开销。GPU 指标按 gpu_poll_ms 独立采样，两项设置均不改变计算速度。

### results_last_copy_utc

```toml
results_last_copy_utc = ""
```

类型 `string` · 范围 `<YYYY-MM-DD HH:MM:SS UTC>` · Worker 覆盖 `不支持` · 级别 `高级`。

GUI v2 上次成功复制 JSON 结果的 UTC 时间。留空表示尚未记录复制时间。

### right_hide_tab_bar

```toml
right_hide_tab_bar = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

持久记忆右侧停靠窗Hide tab bar选择；多个原生标签保持可见，恢复单标签时恢复该选择。

### right_page

```toml
right_page = 4
```

类型 `int` · 范围 `[0..8]` · Worker 覆盖 `不支持` · 级别 `高级`。

右侧停靠区最后激活的实际页面；读取旧设置编号5时改选实际页面。

### right_pages

```toml
right_pages = 0
```

类型 `int` · 范围 `[0..510]` · Worker 覆盖 `不支持` · 级别 `高级`。

右侧实际页面共用横排标签，关闭后返回导航，至少保留一个实际中央页面；读取旧侧车时移除设置位5。

### right_visible

```toml
right_visible = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

保留以读取旧侧车的兼容字段；右侧页面直接显示，关闭标签即可回到导航。

### scale

```toml
scale = 0
```

类型 `float` · 范围 `[0..4]` · Worker 覆盖 `不支持` · 级别 `高级`。

零按窗口 DPI 自动计算；正值指定界面比例。

### secondary_font_offset

```toml
secondary_font_offset = -2
```

类型 `int` · 范围 `[-6..0]` · Worker 覆盖 `不支持` · 级别 `高级`。

次要说明字号相对正文的偏移（逻辑像素）；实际字号最小为 8 逻辑像素。

### selected_worker

```toml
selected_worker = 1
```

类型 `int` · 范围 `[1..1024]` · Worker 覆盖 `不支持` · 级别 `高级`。

选中的 worker 分区。

### smooth_scroll

```toml
smooth_scroll = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

主窗口与分离窗口使用平滑滚轮滚动。

<a id="exe"></a>

### stage1_exe

```toml
stage1_exe = ""
```

类型 `string` · 范围 `<exe>` · Worker 覆盖 `不支持` · 级别 `高级`。

Stage1 工作程序。相对路径以 GUI 目录为基准，单独文件名也可经 PATH 查找；留空依次查找 ecm_cuda.stage1_exe、ecm.stage1_exe。每个 worker 根据 worktodo_file 前缀选择此程序或 stage2_exe。

### stage2_exe

```toml
stage2_exe = ""
```

类型 `string` · 范围 `<exe>` · Worker 覆盖 `不支持` · 级别 `高级`。

CPU、CUDA 或 OpenCL 的 Stage2 程序。留空时在工作流和 GUI 目录依次查找 ecm_stage2.stage1_exe、ecm_cuda_stage2.stage1_exe、ecm_cpu_stage2.stage1_exe 和 ecm_opencl_stage2.stage1_exe，也支持唯一匹配的子包。安装多个子包时可用路径指定后端。

### stage2_timing_profile

```toml
stage2_timing_profile = ""
```

类型 `string` · 范围 `<string, up to 4096 bytes>` · Worker 覆盖 `不支持` · 级别 `高级`。

可选的只读Stage2 tune摘要路径。空值使用工作流stage2_tune_profile，再查找工作流/worker旁的tune.toml或stage2_ecm_tune.toml；相对路径基于工作流目录。

### stage2_timing_source

```toml
stage2_timing_source = "auto"
```

类型 `string` · 范围 `[auto|previous|tune]` · Worker 覆盖 `不支持` · 级别 `高级`。

Stage2区段时长来源：auto按上次完成曲线覆盖tune数据；previous或tune仅使用指定来源，缺项明确标为未知。

### start_tab

```toml
start_tab = "workers"
```

类型 `string` · 范围 `[workers|detail|gen|prob]` · Worker 覆盖 `不支持` · 级别 `旧版`。

选择 GUI 启动时优先显示的面板。workers 为 worker 列表，detail 为详情，gen 为任务生成器，prob 为ECM概率计算器；概率面板也可从查看菜单打开。不改变是否自动启动 worker。

### theme

```toml
theme = "dark"
```

类型 `string` · 范围 `[dark|light]` · Worker 覆盖 `不支持` · 级别 `高级`。

外观模式，独立于旧 GUI 设置。

### toasts

```toml
toasts = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

显示不抢焦点的操作轻提示；错误提示仍显示。

### web_autostart

```toml
web_autostart = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `高级`。

载入工作流后自动启动 Worker 网页服务。能够连接的设备均可查看进度，操作需要令牌。

### web_bind

```toml
web_bind = "0.0.0.0"
```

类型 `string` · 范围 `<numeric IPv4 or IPv6>` · Worker 覆盖 `不支持` · 级别 `高级`。

Worker 网页服务监听的 IP。0.0.0.0 监听所有 IPv4 接口；127.0.0.1 仅允许本机连接。

### web_https

```toml
web_https = false
```

类型 `bool` · 范围 `[false|true|0|1]` · Worker 覆盖 `不支持` · 级别 `高级`。

使用配置的证书和私钥启用 Worker HTTPS。默认 HTTP 模式明文传输控制请求和会话，适用于可信网络。

### web_port

```toml
web_port = 32500
```

类型 `int` · 范围 `<x:Z,1..65535>` · Worker 覆盖 `不支持` · 级别 `高级`。

Worker 网页服务的 TCP 端口。

### web_tls_cert

```toml
web_tls_cert = "worker-web.crt"
```

类型 `string` · 范围 `<PEM file>` · Worker 覆盖 `不支持` · 级别 `高级`。

Worker HTTPS 的 PEM 证书链。相对路径按工作流 TOML 所在目录解析，证书须匹配浏览器访问的地址。

### web_tls_key

```toml
web_tls_key = "worker-web.key"
```

类型 `string` · 范围 `<PEM file>` · Worker 覆盖 `不支持` · 级别 `高级`。

Worker HTTPS 对应的未加密 PEM 私钥。相对路径按工作流 TOML 所在目录解析。

### web_token

```toml
web_token = ""
```

类型 `string` · 范围 `<6..128 ASCII letters, digits, hyphens or underscores>` · Worker 覆盖 `不支持` · 级别 `高级`。

Worker 网页操作令牌。服务启用且令牌为空时，GUI 会随机生成并保存到本文件。可修改后重新载入工作流来替换。

### window

```toml
window = [120, 80, 1500, 900]
```

类型 `rect` · 范围 `<x:Z>,<y:Z>,<w:Z>,<h:Z>` · Worker 覆盖 `不支持` · 级别 `旧版`。

保存 GUI 主窗口的位置和大小，依次为 x,y,宽,高。GUI 正常退出时会更新；通常无需手动编辑，宽和高应为正数。

### window_height

```toml
window_height = 850
```

类型 `int` · 范围 `[360..16384]` · Worker 覆盖 `不支持` · 级别 `高级`。

恢复窗口的物理像素高度。

### window_maximized

```toml
window_maximized = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

恢复最大化状态。

### window_title_bar

```toml
window_title_bar = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

显示系统标题栏；默认隐藏，窗口按钮位于应用顶栏；保留显式保存的选择。

### window_width

```toml
window_width = 1280
```

类型 `int` · 范围 `[480..16384]` · Worker 覆盖 `不支持` · 级别 `高级`。

恢复窗口的物理像素宽度。

### window_x

```toml
window_x = -2147483648
```

类型 `int` · 范围 `[-2147483648..2147483647]` · Worker 覆盖 `不支持` · 级别 `高级`。

窗口物理像素 x；INT_MIN 由系统放置。

### window_y

```toml
window_y = -2147483648
```

类型 `int` · 范围 `[-2147483648..2147483647]` · Worker 覆盖 `不支持` · 级别 `高级`。

窗口物理像素 y；INT_MIN 由系统放置。

### worker_chart_auto_y

```toml
worker_chart_auto_y = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

曲线耗时Y轴按当前保留窗口的有效样本自动缩放；关闭时从0开始。

### worker_chart_columns

```toml
worker_chart_columns = 1
```

类型 `int` · 范围 `[1|2]` · Worker 覆盖 `不支持` · 级别 `高级`。

曲线耗时图列数：1为列表，2为每行两图；工作区过窄时临时使用单列，不改变保存的选择。

### workspace_hide_tab_bar

```toml
workspace_hide_tab_bar = true
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `高级`。

工作区顶部标签栏默认收起，保存的选择在重启及布局重建后保留。

### workspace_layout

```toml
workspace_layout = ""
```

类型 `string` · 范围 `<string, up to 524288 bytes>` · Worker 覆盖 `不支持` · 级别 `高级`。

十六进制编码的 ImGui 布局，仅存于本侧车。

## [worker.1]

### autostart

```toml
autostart = false
```

类型 `bool` · 范围 `[false|true]` · Worker 覆盖 `不支持` · 级别 `常用`。

设为 true 时，GUI 打开工作流后自动启动此 worker。

### extra_args

```toml
extra_args = ""
```

类型 `string` · 范围 `<argv>` · Worker 覆盖 `不支持` · 级别 `高级`。

向 GUI 启动的 worker 追加两阶段共用的命令行参数。阶段专用选项使用对应的键。工作流配置、worker 编号和队列路径由 GUI 管理。

### gpucurves

```toml
gpucurves = 0
```

类型 `int` · 范围 `<x:Z,x>=0>` · Worker 覆盖 `不支持` · 级别 `旧版`。

保留旧 GUI 配置的曲线数显示字段，可继承全局同名值。Stage1 队列执行的曲线数由各任务行决定，此键不会覆盖任务；直接单次运行的 -gpucurves 是独立命令行参数。

<a id="worker.1-hardware"></a>

### hardware

```toml
hardware = ""
```

类型 `string` · 范围 `[cpu|gpu|auto|empty]` · Worker 覆盖 `不支持` · 级别 `高级`。

两个阶段共用的 CPU 或 GPU 设置。省略时分别继承各阶段全局配置。旧值 auto 只作用于 Stage2。

### name

```toml
name = "Worker #{N}"
```

类型 `string` · 范围 `<text>` · Worker 覆盖 `不支持` · 级别 `常用`。

设置此 worker 在 GUI 中显示的名称。未填写或内容为空时，GUI v2 打开工作流时把识别到的 CPU 或 GPU 型号写入本项。无法识别设备时显示 Worker #N。

### stage1_extra_args

```toml
stage1_extra_args = ""
```

类型 `string` · 范围 `<argv>` · Worker 覆盖 `不支持` · 级别 `高级`。

Stage1 专用命令行参数，追加在共用 extra_args 之后。参数以空格分隔，含空格的路径使用双引号。

### stage2_extra_args

```toml
stage2_extra_args = ""
```

类型 `string` · 范围 `<argv>` · Worker 覆盖 `不支持` · 级别 `高级`。

Stage2 专用命令行参数，追加在共用 extra_args 之后。参数以空格分隔，含空格的路径使用双引号。

## 维护

修改 `config/ecm_options.json` 后运行 `python tools/gen/generate_ecm_config.py`，并将定义与生成物一同提交。
