# Stage1 算法与数据

## 曲线与标量

Suyama PARAM0 使用 sigma 构造 Montgomery 曲线和初始 X:Z 点。设 u=σ²−5、v=4σ，起点为 u³:v³；曲线参数通过模逆构造。不可逆分母需在目标 N 上求 GCD，不能略过。

光滑标量 s=∏(素数 ℓ≤B1) ℓ^⌊logℓ B1⌋；`lcm=12` 使用 12s。主机分段筛生成素数，分块累乘，用带身份/校验的缓存复用指数；指数缓存与曲线 checkpoint 分离。

指数缓存读入前核对声明位数、字数与已打开文件的实际长度，拒绝损坏长度后再分配载荷。并发写入使用各进程/序号独立的临时文件，再替换最终缓存；缓存校验失败可重建，缓存写失败不影响已经生成的有效指数。

CPU Edwards 路径使用自身曲线构造及扩展坐标公式；CPU Montgomery、CUDA 和 OpenCL 的点表示/算术域不同。只有投影或归一化后的数学点可跨实现对比，不能比较未经解码的字数组。

## CPU 模算术与点运算

Edwards 与 Montgomery 的 CPU 点层共同调用 `src/cpu/arithmetic/`。算术层管理余数表示、模运算和 GMP 转换。Edwards 点层负责扩展坐标、NAF 和仿射字典，Montgomery 点层负责 X:Z 坐标、差分加法和 ladder。各曲线目录的 `workflow.cpp` 负责调用点层执行批次，见 [CPU 执行与共享主机准备](#cpu-执行与共享主机准备)。

GMP 标量使用 64 位 limbs。完整 `2^p−1` 在固定宽度范围内使用普通余数，模乘、平方和加法在第 p 位折叠。回卷先在最低 limb 加入进位，溢出时才继续传播。模减借位时，把差减一并保留低 p 位即得规范余数。其他模数使用 Montgomery REDC。见 [GMP 标量模算术](../../src/cpu/arithmetic/scalar/modular_mpn.h)。

IFMA 使用 52 位 limbs，每个向量 lane 处理一条曲线。两种曲线共用 [IFMA 模加减](../../src/cpu/arithmetic/ifma/modular_ifma_ops.h)。点公式同时需要和与差时，`addsub` 在第一趟共用输入加载并计算进位与借位，在第二趟按 lane 选取规范和并修正负差。

完整梅森数的 IFMA 归约先将乘积列规范化，再按指数 \(p\) 切成低、高两段。对齐高段、相加和进位在同一趟完成，只在有回卷进位的 lane 加一，全一结果映射为零。普通模数使用 CIOS。完整梅森学校乘法和平方超过 2048 个 limbs 时，每累加 1024 行传播一次进位，宽位平方还在对称项翻倍前传播进位。见 [IFMA 模乘与平方](../../src/cpu/arithmetic/ifma/modular_ifma.cpp) 与 [CPU Stage1 算术对照](../performance/STAGE1.md#八路-ifma-的模乘平方与归约)。

完整梅森模数在 82–316 个 limbs 的模乘和 158–316 个 limbs 的平方使用两层 Karatsuba，其他宽度使用学校乘法或对称平方。Karatsuba 的三个子乘积保持带符号的冗余列。合成后以算术右移传播带符号进位，再走同一梅森折叠。每个算术 context 按选中的最大深度一次分配工作区，递归调用复用工作区。见 [IFMA Karatsuba](../../src/cpu/arithmetic/ifma/modular_ifma_karatsuba.h)。

CPU Edwards 的标量和 IFMA NAF 主循环按需生成扩展坐标 T。只有紧随倍点的加点读取 T，倍点与检查点读取 X/Y/Z。标量完整点输出和 SIMD 完整点诊断在需要时计算 T。两条路径都复用倍点中的 \(G=X^2+Y^2\)，计算 \(E=(X+Y)^2-G\) 时只做一次模减。见 [标量倍点](../../src/cpu/stage1/edwards/ecm_edwards_cpu.cpp) 与 [IFMA 倍点](../../src/cpu/stage1/edwards/simd_edwards.cpp)。

CPU Edwards 的 IFMA 批次和 GMP 曲线共享只读标量编码，各曲线有独立点字典。编码格式、worker 缓存和内存选型见 [Edwards NAF](NAF.md#内存复用与配置)。

Montgomery IFMA 二进制 ladder 的每一位同时执行倍点与差分加点。两者共用被倍点的 \(X+Z\) 与 \(X-Z\)，三个同时需要和与差的位置用 `addsub`，省去一对重复模加减。每位仍执行 6 次模乘和 4 次模平方。检查点继续保存两条相邻的 X:Z，恢复后重新算当前位的和差。见 [IFMA Montgomery 点运算](../../src/cpu/stage1/montgomery/simd_mont_curve.cpp)。

GWNUM 31.6 支持 Montgomery PARAM0 二进制 ladder 和 Edwards 分块 NAF。每个 worker 一次处理一条曲线，DLL 使用单线程 FFT。宿主按批次验证梅森载体，按实际目标模数保存检查点和发布结果。见 [CPU Stage1 算术与结果边界](GWNUM.md#cpu-stage1-算术与结果边界) 和 [DLL 接口](../../include/ecm/stage1/gwnum_abi.h)。

`SimdIbdwt` 在 `src/cpu/arithmetic/ibdwt/` 提供与曲线无关的跨曲线 SIMD 实数 IBDWT 算术层，无新增外部依赖。变换采用平滑实长度 $N = 2m\cdot 2^a$（$m\in\{1,3\}$ 覆盖 $2^a\ge 4$，$m\in\{5,7,9\}$ 覆盖 $2^a\ge 16$，总范围 $8\le N\le 262144$），字宽上限按 $\mathrm{clamp}(23.18 - 0.25\log_2 N - \text{margin},\, 13.5,\, 21.0)$ 与单字最大 21 位校准（并满足最坏循环卷积上界 $< 2^{52}$）。通过独立编译单元分别启用 AVX2+FMA（每批 4 曲线 `f64x4`）与 AVX-512F/DQ（每批 8 曲线 `f64x8`），运行时由 [ibdwt_dispatch.cpp](../../src/cpu/arithmetic/ibdwt/ibdwt_dispatch.cpp) 结合 `--cpu-isa`、CPUID 与 OS XCR0 选择最高可用宽度（亦可用环境变量 `ECM_IBDWT_ISA=avx2|avx512` 覆盖）。内层实现采用零溢出 DIF/DIT `fft16`、批量 `fft16_rows`/`fft32_rows` 与展开的 256/512 点基 4 级联，跳过 $j=0$ 单位旋转因子；逆变换将 $m\in\{3,5,7,9\}$ 的素因子短变换（`radix3`、Winograd `radix5`、寄存器驻留 `radix7` 与 $3\times 3$ `radix9`）与按中国剩余定理列重排的单趟 $m$ 带进位归一融合（$m=1$ 为 4 带并行进位），使用 IEEE-754 FMA `MAGIC`（$3\cdot 2^{51}$）偏置进位链与打包 `NormTap` 参数流替代 `vrndscalepd`/`vroundpd`。Edwards 倍点与混合加点直接消费原始频谱，将 `ed_dbl` 的频谱相减融合进 `prepare_sub_into`，并在 `ed_madd` 中以 $Z_3 = Z^2 - C^2$ 融合计算（将动态范围与舍入误差减半）。当前为无扭曲 Edwards（$a=+1$）提供 Stage 1 实现：复用 Atkin–Morain 曲线构造、$48\,\mathrm{lcm}(1\dots B_1)$ 标量与只读 `EdwardsNafPlan`，默认自动窗口由 `ibdwt_edwards_auto_window`（[ibdwt_edwards.cpp](../../src/cpu/stage1/edwards/ibdwt_edwards.cpp#L43-L78)）按 `B1`、FFT 长度、通道数、并发 worker 数与内存预算（[workflow.cpp](../../src/cpu/stage1/edwards/workflow.cpp#L1383-L1398)）共同选型：默认保持单曲线 `≤ 8 MiB`（8 路 AVX-512 为 `64 MiB`，4 路 AVX2 为 `32 MiB`）与全进程字典 `≤ 224 MiB` 的缓存友好软限，同时受 `stage1_cpu_memory_mib`（默认 `512 MiB`，`0` 为不设静态上限仅看运行时剩余空闲内存）和 `stage1_cpu_curve_memory_mib`（单曲线浮点 MiB，多通道自动乘以 `lanes`）硬约束；显式 `naf_w` 与自动窗口超预算时统一降窗（最低至 `w=3`）并输出告警；通过 `mersenne_arithmetic_bits` 支持完整梅森数及经验证梅森余因子（$13\le p\le 65536$，余因子满足 $p\le \lfloor 1.5\cdot\mathrm{bitlen}(N)\rfloor$）；环算术运行在完整 $M_p=2^p-1$ 上，字典分母批量求逆、退化判定及最终 $(Z+Y:Z-Y)$ 投影与 GCD 均在目标 $N$ 上执行。建表分母遇非单位时回退标量逐曲线完成，不丢因子；运行中按步监控舍入误差（单步 `< 0.25`）与有限性，越界时自动沿长度表升档重试（最多 3 档）。底层环乘/平方与 DWT 计划接口与曲线解耦，为后续 Montgomery 或 P−1 扩展预留；性能依据见 [CPU Stage1 后端交叉点与 auto 选型实测](../performance/STAGE1.md#cpu-stage1-后端交叉点与-auto-选型实测6165521-位) 与 [CPU simd_ibdwt 多核扩展与 NAF 窗口实测](../performance/STAGE1.md#cpu-simd_ibdwt-多核扩展与-naf-窗口实测1p--4p--4p8e)。见 [ibdwt_plan.h](../../src/cpu/arithmetic/ibdwt/ibdwt_plan.h)、[ibdwt_plan.cpp](../../src/cpu/arithmetic/ibdwt/ibdwt_plan.cpp)、[ibdwt_kernel_impl.inl](../../src/cpu/arithmetic/ibdwt/ibdwt_kernel_impl.inl) 与 [ibdwt_edwards.cpp](../../src/cpu/stage1/edwards/ibdwt_edwards.cpp)。

## 方法选择与输入校验

Stage1 单次运行和队列模式共用曲线、执行目标和算术设置。默认在 GPU 上计算 Montgomery 曲线。GPU Edwards 需要编入该模块的 CUDA 可执行文件。TOML 和 CLI 共用[配置定义](../../config/ecm_options.json)中的默认值及范围。

CPU `auto` 由 [selection.cpp](../../src/common/stage1/selection.cpp) 与共享能力探测 `probe_cpu_implementation_capabilities`（[cpu_runtime.cpp](../../src/cpu/stage1/cpu_runtime.cpp)）统一决策，按实际模数位宽、曲线模型、梅森载体资格、曲线批量、可用指令集与可选 `gwnum.dll` 懒探测结果直接路由到最优后端，并从 `auto` 中移除无性能优势的区间（显式 `--impl` 与位宽切片规则仍全部保留）。当显式指定 `cpu_simd_reduction != auto` 或 Montgomery `PRAC` 时，固定路由至 `simd`（需 IFMA）。其余常规输入按实测交叉点分派：

| 曲线与模数 | 处理器能力 | 可用 `gwnum.dll` 时的 `auto` 路由 | 无 `gwnum.dll` 时的回退 |
|---|---|---|---|
| **Edwards 梅森/余因子**（13–65536 位） | AVX-512 + IFMA（8 通道） | `< 768` 位：`curves ≥ 3` 走 `simd`，否则 `scalar`；`768–1791` 位：`curves ≥ 3` 走 `simd_ibdwt`，否则 `scalar`；`1792–4095` 位：`curves ≥ 3` 走 `simd_ibdwt`，否则 `gwnum`；`4096–65536` 位：`curves ≥ 6` 走 `simd_ibdwt`，否则 `gwnum` | `> 10240` 位直走 `simd_ibdwt`；`2048–10240` 位 `curves ≥ 2`、`768–2047` 位 `curves ≥ 3` 走 `simd_ibdwt`，其余 `scalar` |
| **Edwards 梅森/余因子**（13–65536 位） | AVX2+FMA / AVX-512 无 IFMA（4/8 通道） | `< 1792` 位：`curves ≥ 3` 走 `simd_ibdwt`，否则 `scalar`；`1792–4095` 位：`curves ≥ 3` 走 `simd_ibdwt`，否则 `gwnum`；`4096–65536` 位：`curves ≥ 4`（AVX2）/ `≥ 6`（AVX-512）走 `simd_ibdwt`，否则 `gwnum` | `> 10240` 位直走 `simd_ibdwt`；`2048–10240` 位 `curves ≥ 2`、`< 2048` 位 `curves ≥ 3` 走 `simd_ibdwt`，其余 `scalar` |
| **Edwards 通用奇模数**（及 `> 65536` 位梅森） | AVX-512 + IFMA | `< 1792` 位：`curves ≥ 3` 走 `simd`，否则 `scalar`；`1792–5119` 位：`curves ≥ 4` 走 `simd`，否则 `gwnum`；**`≥ 5120` 位全批量走 `gwnum`**（移除 `simd`） | `> 10240` 位走 `simd`；`≤ 10240` 位 `curves ≥ 3` 走 `simd`，否则 `scalar` |
| **Edwards 通用奇模数 / SSE2 梅森** | AVX2 / SSE2（无 IFMA） | AVX2 从 `1792` 位、SSE2 从 `2560` 位（梅森）/ `3584` 位（通用）起全批量走 `gwnum`（移除高宽 `scalar`），以下走 `scalar` | `≤ 10240` 位走 `scalar`，`> 10240` 位不可用 |
| **Montgomery PARAM0**（梅森 / 通用） | AVX-512 + IFMA | `< 1792` 位：`curves ≥ 3` 走 `simd`，否则 `scalar`；`1792` 至上限（梅森 `3584` 位、通用 `5120` 位）：`curves ≥ 4` 走 `simd`，否则 `gwnum`；**上限及以上全批量走 `gwnum`**（移除 `simd`） | `> 10240` 位走 `simd`；`≤ 10240` 位 `curves ≥ 3` 走 `simd`，否则 `scalar` |
| **Montgomery PARAM0**（梅森 / 通用） | AVX2 / SSE2（无 IFMA） | AVX2 从 `1792` 位、SSE2 从 `2048` 位（梅森）/ `3072` 位（通用）起全批量走 `gwnum`（移除高宽 `scalar`），以下走 `scalar` | `≤ 10240` 位走 `scalar`，`> 10240` 位不可用 |

窄位宽（`< 1792` 位）不会触发 `gwnum.dll` 加载；当 `--cpu-isa` 禁用 SSE2 或缺少 `gwnum.dll` 时自动退回无 GWNUM 回退列。Edwards 的宽位 GMP 二进制点乘仍需显式指定 `scalar`，Montgomery 的 GMP 标量后端仅支持 10240 位以内的模数。见[本地 GWNUM 31.6](../usage/BUILD.md#cpu-stage1-本地-gwnum-316)。

`curve` 选择 `mont` 或 `ed`，`target` 选择 `cpu`、`gpu` 或 `npu`。`cpu_implementation` 对应 `--impl`，取值 `auto`、`simd`、`scalar`、`gwnum`、`simd_ibdwt` 或位宽切片列表（如 `simd_ibdwt[:15000], gwnum[15000:], auto[]`）。`cpu_simd_reduction` 对应 `--reduction`，设为 `montgomery` 或 `mersenne-fold` 时须同时选择 `simd`。`montgomery_lcm_multiplier` 对应 `--lcm`，取 `"1"` 或 `"12"`。Edwards 固定使用 48·lcm(1…B1)。GPU 执行要求 CPU 专用选项为默认值。CPU Montgomery 点乘方式由 `cpu_montgomery_chain` 或 `--cpu-mont-chain` 选择。

`--gpu-param` 仅适用于 GPU Montgomery。参数化与 sigma 的冲突、后端不支持项在初始化 GPU 前报错。选中的队列任务 sigma 不符合要求时，输出来源、值和范围，标为错误行并继续。队列 I/O 或标错失败时停止。各构造的后端支持、输入格式与范围见 [Stage1 sigma](SIGMA.md#输入与固定范围)。

`ECMSTAGE1` 作为 save 型 Stage1 输入时，文件名前缀决定该任务的曲线构造，末尾字段决定 B1；覆盖 TOML 后再校验后端能力和 sigma 范围。`ECMSTAGE2` 只由独立 Stage2 程序领取。每条 Stage1 任务复制基础选项，防止混合队列之间传播覆盖。Edwards 前缀同时恢复其固定标量约定；执行目标保持 TOML 设置。名称、旧 save 历史复制及交接合同见[队列输入](../usage/STAGE1.md#程序与输入)。

这一步统一的是选择项解析与能力检查。CPU 曲线实现、GPU 内核及各后端 checkpoint 保持各自职责；后端返回拥有的逐曲线结果；task 调用保存模块编码、发布并取得明确区间。入口见 [selection.h](../../include/ecm/stage1/selection.h)、[driver.cpp](../../src/application/stage1/driver.cpp) 和 [gpu_backend.h](../../include/ecm/stage1/gpu_backend.h)。

## 单任务编排与资源拥有权

直接输入和队列调用同一个 [run_stage1_task](../../src/common/stage1/task.cpp)。它依次校验任务元数据和输出路径、打开批次、接纳旧 save 历史、直接调用选定的后端入口、核对逐曲线身份，编码并发布最终 save，再将整批结果交给 publish_stage1_batch。发布器在内存中按 uint64 sigma 排序和聚合，最终内部结果与提交文件均成功后才结束批次。因子在后端安全位置验证，NTT 子批可提前发布。队列完成和跨阶段交接协议在任务之外。批次去重和双文件恢复见[结果输出](../usage/ECM_RESULTS.md#去重批次与恢复)。

[公开请求与结果](../../include/ecm/stage1/task.h)只使用普通 C++ 和 GMP。Stage1Request 在同步调用期间借用模数、命名和已解析选项，选项分为执行偏好、身份和持久化策略三组。TaskResult 独立拥有逐曲线结果，禁止复制并允许移动，通过只读访问器取数；不保留请求引用，不公开原始分配或进度字段。状态区分完成、停止和失败，并记录准备、执行、持久化、发布或设备执行失败。CUDA 明确失败优先于同时收到的停止；CPU/OpenCL 的旧标记仍通过兼容映射接纳。设备执行失败使队列停止并保留原任务，不继续使用可能失效的设备 context。

task 在栈上直接拥有 `ecm_stage1_checkpoint::Context`。Context 实际保存 records、sigma、恢复候选、备份策略与批次独占锁，通过第三个参数借给同步后端；回调只借用本次 Context，没有进程级或 thread_local 的活跃批次。begin 前建立清理责任，部分开始失败也释放锁；成功结束才清除 checkpoint，失败或停止保留恢复材料。计时和总曲线数属于执行副本。目前生产流程仍是单进程单活跃任务。

[Stage1 驱动](../../src/application/stage1/driver.cpp)负责工作模式、进程启动与运行资源。[队列入口](../../src/application/stage1/queue.cpp)负责领取、恢复与交接。归一化当前任务后，通过 [select_stage1_entry](../../src/application/stage1/driver.cpp)选择一个普通函数入口；选择不执行CUDA，不改变任务。task随后直接调用选定入口，不经过另一层执行转发。构建身份、默认NAF和CUDA延迟验证能力仍由应用组装。

[私有计算合同](../../src/common/stage1/execution.h)以 ExecutionOptions 保存执行副本，以 ComputationResult 返回完成/停止/失败及来源、拥有的逐曲线结果。每条结果区分 Factor、Stage2Point、CompletedWithoutPoint、Degenerate、Failed。CPU 与 CUDA workflow 直接构造拥有结果；Montgomery 设备数组仅在该 workflow 内适配并移动 GMP 值，LegacyExecutionResult 留给 OpenCL 兼容边界。task 不从旧返回码、flags 或数组猜测执行状态。TaskResult::State 另保存最终发布状态、明确的 save Range 和队列尚未提交的 checkpoint 责任；计算完成与文件发布完成是两个事实。

任务与真实持久化模块可通过普通 CXX 独立编译验证。25 个任务模式覆盖拥有权、失败／停止优先级、锁释放、资源别名和历史快照；生产程序另有实际后端恢复和发布回归。构建方式见 [构建说明](../usage/BUILD.md)。批次清理见 [stage1_checkpoint.cpp](../../src/io/stage1_checkpoint.cpp)，格式与恢复接纳见 [Checkpoint](CHECKPOINT.md)。

保存命名和历史导入集中在 [save.cpp](../../src/io/save.cpp)。Stage1 通过 `save_naming` 将已归一化选项投影为窄的 `ecm_save::Naming` 数据；IO 只消费曲线前缀、目标身份、模数与 B1，不依赖 Stage1Options。默认和自定义模板的前缀及字节格式保持一致。

接纳旧历史时，IO 读取一次来源字节，在这份快照上检查 METHOD／PARAM，再在目标发布锁内重查目标是否为空并持久写入同一份字节；保留原历史及已经存在的目标。结果输出共用 [write_atomic](../../src/io/files.cpp)：先写临时文件并 flush，再执行有界替换；结果临时后缀仍为 `.new`。双结果的恢复与不确定发布处理见[结果输出](../usage/ECM_RESULTS.md)。

### 批次恢复与交接约定

用户请求、后端批量、完成曲线数和实际保存记录数分别维护。CPU 的 [V3 检查点](CHECKPOINT_FORMAT.md#22-内容身份) 按原曲线编号保留在途和已完成记录。GPU NTT 继续使用原有的活动批次快照。修改数量不能绕过原有的身份、格式和内容检查。

CPU 工作线程在检查点提交后报告本批的原始编号范围。公共任务层串行确认连续完成范围，暂缓有缺口的后续记录。CPU 与 NTT 共用保存、校验、交接责任记录和最终范围检查。任务层按实际存档记录数生成范围，应用层负责投递。最终行覆盖完整范围，Stage2 根据共享检查点去重。交接失败保留待办和恢复材料。参见[阶段交接](../usage/STAGE1.md#自动交接到-stage2)。

长期维护时，新增后端需单独说明其计算批次、可恢复边界和分批交接能力。修改恢复或发布协议时应验证旧格式、数量增减、失败重试、乱序完成和最终行重复领取，禁止以删除有效记录或放宽身份校验换取兼容。

## 应用输入与队列编排

main 按当前任务组装计算入口、身份和默认 NAF 依赖，单次与队列模式共用 task。三个来源的解析、默认与覆盖、拥有的完整输入分别集中在 [io](../../src/io/)；唯一队列循环和完成顺序在 main。解析不改动运行时单例，归一化不写队列/日志/同步文件；完整流程和目录见 [架构与术语](OVERVIEW.md)。

task接收后端的拥有结果，调用纯编码器生成save，在发布后核对本批 N、B1、curve/param、sigma 与 checksum，再发布最终结果。save发布器显式返回Range，没有thread_local Capture。队列随后强制重读 save，核对发布时确认的连续 METHOD 区间。成功后先持久保存 P95/本地 Stage2 待交接责任，再保存完成记录、发布 finished 并按原任务票据原子推进队列，清理完成 checkpoint，最后执行备份与交接重试。计算、准备、设备或发布失败/停止按来源处理；选中的非法输入标错并继续，标错/I/O/锁失败终止。

完成记录保留队列提交前后版本证据，恢复不再执行已经完成的数学工作；若外部编辑使提交状态不可判定，保留结果、checkpoint 和完成记录并停止，不猜测下一条重复任务。未来任务的正常新增、删除、重排在运行期间仍可进行。P95 的文件先就绪、任务后发布及交接消费限制见 [使用说明](../usage/STAGE1.md#prime95-持久交接)。

## 选择词汇与配置依赖

[selection.h](../../include/ecm/stage1/selection.h)公开曲线、目标、CPU 实现、归约、标量构造和 CPU Montgomery 点乘链类型。解析、合法组合和名称声明对应的实现集中在 [selection.cpp](../../src/common/stage1/selection.cpp)。

task 的默认构造从 [生成默认值](../../src/platform/generated/configuration_defaults.h)获取同一 JSON 定义，不包含应用的 TOML 解析/完整绑定。任务准备也只依赖公共选择合同。应用完整生成绑定引用这份默认值，未复制默认值来源或新增配置服务。真实无 SDK 任务编译记录覆盖共享 selection 实现，且不包含 ecm_toml.h/ecm_config_generated.h。

## 标量和进度的实现隔离

[scalar.h](../../include/ecm/stage1/scalar.h)统一声明 LCM 标量与主机 NAF 位图；构造、位读取和 digit 方法全部在现有 [ecm_stage1_exp.cpp](../../src/common/stage1/scalar.cpp)，没有新增标量转发层或第二个实现 TU。NAF 的字段、布局、窗口范围和编码保持，设备只消费已有位图/数据合同。

#### CPU Stage1 并行进度

[CPU 进度统计](../../src/cpu/stage1/cpu_runtime.h)按原始曲线编号记录进度。每次回调只更新当前批的有效通道，累计相对上次位置的正增量。重复和过期样本不增加工作量。成功结束时补齐剩余部分，完整完成数只增加一次。每条曲线贡献至多 1，不能将各线程的最大值当成总进度。计算进度、完整完成数和实际存档分别维护。输出的 `equivalent` 仅用于显示，断点、结果和交接继续依据已验证的记录。

[运行模块](../../src/cpu/stage1/cpu_runtime.cpp)在输出锁内读取一致的统计。任务进度使用恢复量与本次新增量之和。正常测速在活动批次均已更新后，用同一段实际经过时间内的新增量计算综合吞吐，包含该段内的等待与写盘时间。暂停前的计算量和停机时长不计入本次速度。恢复线程减少时，已验证的待执行断点也计入总量。Edwards 混合或游标不齐的批次须等对应执行路径确认可恢复范围。

总 ETA 按剩余等效工作量除以综合吞吐量计算，至少覆盖已知的最长活动 ETA。全部剩余曲线都在运行时改用最长活动 ETA，若有批次缺少估计则先显示未知。每个活动批次按首次采样以来的推进量单独估时。GUI 仅汇总展示活动范围，展开状态不参与任务计算。详见[显示与恢复](../usage/STAGE1.md#cpu-多线程进度)。

[Stage1 速度窗口](../../src/common/stage1/progress.cpp)按新增工作量除以采样时长计算。CPU 与 CUDA 共用窗口。`progress_average_seconds` 默认为 0，取最近一次有效采样。正值最多 60 秒，按实际时长滚动平均，最旧片段跨越边界时按比例截取。窗口忽略无进度、零时长和非有限样本。恢复前完成的工作不计入当前速度。

[CUDA NTT](../../src/cuda/stage1/ntt/workflow.cpp) 从主循环首次轮询开始计时。异步双流以两条流都完成的游标为准。重复轮询同一游标时，等待时间累积到下次推进。保存检查点前，先计入两条流追平时完成的工作，再排除序列化和写盘时间。`stage1_ntt_progress` 的 `iter_per_s` 按每条曲线报告，调优表的 `iter_per_s` 按整批报告。

共享选择、主机准备、CPU/GPU host workflow、Montgomery 构造/codec 和结果发布已提取；队列读写已集中于主机读写 Module；Montgomery 环境策略、私有执行合同和应用 PARI 已收口。实际设备同步、回读、资源管理继续依赖 CUDA。独立主机构建的真实依赖记录同时覆盖 task、标量与进度实现，不包含 CUDA SDK 头。

### 迭代口径与算术计数

`iter` 的单位由标量链决定。记 $M$ 为一次模乘，$S$ 为一次模平方。

- **Edwards NAF** 的 `columns` 每步推进一列。每列先倍点，非零列再查表加点。原生 CUDA NTT 的零列为 $4M+3S$，非零列为 $12M+3S$。CPU 和 CGBN 使用各自的公式与字典，按对应计数换算。 [NAF 点算术与非零列换算](NAF.md#点字典与执行成本)
- **Montgomery ladder／NTT x-only** 的 `bits` 每步推进一个标量位，常规步骤做一次差分加点和一次倍点。固定归一化差点时，逻辑成本为 $6M+4S$，其中曲线常数乘法计作一次 $M$。使用投影差点时为 $7M+4S$。初始化另计。Edwards 映射到 Montgomery x-only 后沿用这一口径。 [Montgomery 公式](../reference/ECM_MONTGOMERY_MATH.md#1-曲线与差分点) · [CUDA NTT 阶梯](../../src/cuda/stage1/ntt/ladder.cu#L2538)
- **Montgomery PRAC** 的 CUDA 进度标为 `M-equiv`，按实际计划累计 $5D+6A$，其中 $D$ 是差分链倍点次数，$A$ 是差分加点次数。这是链计划以模乘和模平方等权计算的代价，单位与标量 bit 及 NAF 列不同。 [PRAC 成本模型](PRAC.md#搜索耗时与执行成本) · [CUDA 进度累计](../../src/cuda/stage1/montgomery/prac/runtime.cu#L326)

CUDA NTT 的 `stage1_ntt_progress` 用共享游标计算单条活动曲线的列/s 或 bit/s。调优表的 `iter/s` 则以整批的曲线列数或曲线位数为分子。完整生产观测用有效曲线数乘已执行步数除以设备时间。比较日志、调优表或性能图时先对齐曲线数、单位和计时区间。 [生产进度](../../src/cuda/stage1/ntt/workflow.cpp#L842) · [生产观测](../../src/cuda/stage1/ntt/selection.cpp#L1546) · [调优采样](../usage/TUNE.md#采样与吞吐)

## CPU 执行与共享主机准备

CPU 的 [Edwards workflow](../../src/cpu/stage1/edwards/workflow.cpp) 和 [Montgomery workflow](../../src/cpu/stage1/montgomery/workflow.cpp) 接收统一 Stage1Request、执行副本及借用的 Context，直接返回 ComputationResult。新计算不先编码 save 文本再解析；Edwards 只在恢复边界解码并校验兼容的 DONE_V1，空点记录转为 CompletedWithoutPoint。Montgomery 在释放局部数组前移动末点。共享 ISA 探测、CPU 绑定和进度显示位于 [cpu_runtime](../../src/cpu/stage1/cpu_runtime.cpp)；线程寿命、GMP 临时量及进度条由作用域管理，工作线程异常传回 workflow。普通基线 CXX 不继承 AVX2/AVX512 编译设置，仅 IFMA 源文件及 `ibdwt_avx2.cpp`、`ibdwt_avx512.cpp` 分别在目标级启用对应指令集。Edwards 的 `SimdIbdwt` 检查点按 `mod N` 的 `(Rx, Ry, Rz)` 写出，与 `GmpScalar` 和 `Gwnum` 互通续算。最终 save 和结果由 task 发布。

Montgomery IFMA 默认对完整标量执行二进制 ladder，可显式选 PRAC。PRAC 计划由 [共享 Montgomery 计划器](../../src/common/stage1/montgomery/prac/ecm_prac_plan.cpp) 生成，每个条目记录素数、链种子及素数幂重复数，所有批次共享。CPU 执行器按条目连续推进八条 lane，检查点保存已消费的条目数、计划身份和当前投影 X:Z。二进制梯保留自己的双点检查点。PRAC 的末点分母与模数不互素时用 ladder 复核。构造遇到不可逆分母或奇异曲线时直接走 ladder。最终 save 使用同一 PARAM0 标量约定和格式。

[cached_scalar.h](../../src/common/stage1/cached_scalar.h) 的 `prepare_cached_scalar` 负责 Stage1 标量准备、缓存调用和状态输出。调优探针可独立使用该入口。[task.cpp](../../src/common/stage1/task.cpp) 保留 `save_naming` 身份投影和任务执行。标量构造归 [scalar.cpp](../../src/common/stage1/scalar.cpp)，缓存读写归 [exponent_cache.cpp](../../src/io/exponent_cache.cpp)，时钟与终端进度归 [progress.cpp](../../src/common/stage1/progress.cpp)。归一化将指数缓存目录固定到任务的 persistence 选项；空目录明确禁用缓存，不在执行时重新套默认值。CLI 或配置的 off/none/0/- 保留禁用语义，PRAC 默认计划目录使用同一显式目录。固定 sigma 的 Prime95 有符号范围提醒是 Montgomery CPU 的局部兼容警告，不是共同拒绝条件。

各工作流负责计算与安全点DONE/checkpoint；任务层负责最终save、结果发布和批次关闭。实际设备同步和回读继续依赖 CUDA。

## Sigma 生成与分配

输入格式、整数范围、随机分配、采种算法与恢复规则见 [Stage1 sigma](SIGMA.md)。

## 唯一执行分派与 GPU 主机流程

[driver.cpp](../../src/application/stage1/driver.cpp)按实际任务的 target、曲线与 GPU 算法选择入口。CGBN Montgomery 各 param 共享同一个 `run_mont_stage1`；全宽 NTT 使用独立适配器。CUDA 由构建显式定义 `ECM_HAS_CUDA_STAGE1`。各 workflow 线性编排准备、恢复候选验证、布局接纳或新曲线构造、设备执行、结果收集；不拥有最终save/results发布或队列。

GPU 切片策略在工作行的曲线类型和实际目标模数确定后依次匹配。CUDA 构建可以检查 CGBN 档位、NTT 梅森模数或已知因子承载资格，以及 thread 的 Edwards 位宽上限；OpenCL 构建按自身曲线和位宽能力执行。自动策略恢复时先检查路径中匹配身份的检查点，固定原算术后端。[归一化](../../src/application/stage1/normalize.cpp) · [梅森承载](NTT.md#stage1-已知因子与梅森承载) · [检查点身份](../../src/common/stage1/task.cpp)

[Montgomery workflow](../../src/cuda/stage1/montgomery/workflow.cpp)直接调用CUDA曲线运行时；factory提供设备准备、查询和兼容入口。param在归一化后固定，新sigma只在没有接纳恢复种子时生成。ladder的[构造描述](../../src/cuda/stage1/montgomery/construction.h)集中param0/2的7-word布局、param3的5-word布局及末点偏移，checkpoint与runtime共用；resident/PRAC仍使用自己的布局合同。不同param不建立完整独立workflow，也不在同一批次混用。

[NTT workflow](../../src/cuda/stage1/ntt/workflow.cpp) 接收 PARAM0 和 Atkin–Morain Edwards。Edwards 使用 `48·lcm(1…B1)`，可运行原生 2XY NAF，也可用 `u=(1+y)/(1−y)` 和 `a24=1/(1−d)` 进入 x-only 阶梯。映射分母的非单位通过 GCD 分类，最终按 Montgomery X/Z 求仿射坐标，与 Edwards save 的约定一致。适配器将剩余活跃曲线转为 slot-major 布局，负责 checkpoint、末点求逆和因子分类。[ladder.cu](../../src/cuda/stage1/ntt/ladder.cu) 负责设备缓冲区、显存准入、正逆变换和 Graph，变换运行时与 CUDA Stage2 共用。[profiles.h](../../src/cuda/stage1/ntt/profiles.h) 提供内置档位，[曲线调优](../../src/cuda/stage1/ntt/tune_curves.cpp) 测量候选计划，[生产选型](../../src/cuda/stage1/ntt/selection.cpp) 按实际请求读取并复用。检查点保存位或 NAF 列游标、活跃曲线掩码和对应算法的规范坐标。卷积后端、tile、pass 和 Graph 配置可在恢复时重新选择。运行范围与用法见 [CUDA 全宽 NTT](../usage/STAGE1.md#cuda-全宽-ntt)。

AM 有一条待接入 CUDA NTT 的 2-同源路线。先用原 σ 构造曲线与起点，映到 `a=−1` 的 Edwards 曲线，使用半标量及三项仿射字典执行 NAF，最后通过对偶同源交回原 AM 的 Montgomery `X:Z`。同一原 AM 曲线的末点和 Stage2 交接合同由 `φ̂φ=[2]` 保持。CUDA 接入仍需处理异常坐标、路径专属检查点和原路线复算。 [构造、算法和宽位对拍](../reference/ECM_EDWARDS_MATH.md#22-用-2-同源计算原-am-曲线的末点)

宽位宽的分段归约可把进位摘要交给下一批打包，设备数据流见 [NTT 架构](NTT.md#stage1-分段进位与-pack-融合)。

### NTT 任务拆批与恢复

NTT 按调优数据和显存预算将一条 worktodo 任务拆成多个子批。所有子批共用一个检查点，恢复时保留已完成结果并继续当前子批。任务身份不绑定请求曲线数；恢复采用 worktodo 的新上限，先完整执行已保存的当前批，再决定直接发布或按新上限规划后续批。没有当前批且已完成数量足够时直接发布。实际完成曲线不会因缩小上限被删除，后续新批仍受当前批量配置、预算和尾批补齐规则约束。见 [拆批、载荷与恢复示例](CHECKPOINT_FORMAT.md#47-ntt-拆批任务载荷)、[Stage1 NTT 批量调优](../usage/TUNE.md#生产选型)。

### CUDA Edwards NTT 主机曲线初始化

1. 调度器确定 sigma，续算沿用算术断点的 sigma。辅助曲线 $t^2=s^3-8s-32$ 上的 $[\sigma](12,40)$ 可由 GMP、GWNUM 或 GPU NTT 构造。GWNUM 每个构造线程在同一批内复用一个计划。GPU 初始化支持 Goldilocks 和 FFT3161，沿用梅森算术载体 $M=2^p-1$。有已知因子积 $F$ 时，实际目标模数为 $N=M/F$。
2. 辅助点保持 Jacobian 形式。Atkin–Morain 有理映射将各项分母与 $Z$、$d$、$1-d$ 的单位检查合并到一个乘积。Goldilocks 在载体不超过 8192 位时直接在 GPU 用 CGBN 精确求逆，并在模 $N$ 下核对乘积为 1。更宽的载体、FFT3161 或 GPU 未通过校验的通道，由主机对模 $N$ 做一次精确求逆。GPU 用逆元归一化 $(x,y,d)$、$A_{24}$ 与 x-only 阶梯所需的起始点。最终坐标归约到 $N$，曲线方程也在模 $N$ 下校验。乘积在模 $N$ 下非单位或曲线方程校验失败时，用相同 sigma 的 GMP 构造重算并按原顺序分类。见 [参数化](ECM_PARAMETERIZATIONS.md) 和 [初始化实测](../performance/STAGE1_MERSENNE_NTT.md#19m-edwards-初始化)。
3. 原生 NAF 保留 $(x,y,d)$ 供奇数倍点建表。x-only 阶梯使用同一曲线的 Montgomery 起点。主机 GMP 构造可按 sigma 排序复用 Jacobian 前缀，并用 $2^p\equiv1\pmod{2^p-1}$ 折叠大乘积。最终曲线槽位仍按任务的 sigma 顺序。

`stage1_ntt_edwards_setup` 分别记录实际由 GWNUM 和 GPU 构造的曲线数。`stage1_ntt_auxiliary` 的 `auxiliary_ms`、`map_projective_ms`、`map_inverse_gpu_ms` 和 `map_normalize_ms` 用 CUDA event 计量。`map_inverse_gpu_curves` 记录 GPU 求逆且通过验证的曲线数。`map_inverse_ms` 是主机求逆墙钟。`ms` 覆盖整次 GPU 构造，包括缓冲、计划和读写。参见 [GPU 精确求逆](../../src/cuda/stage1/ntt/device_edwards_inverse.cuh) 和 [GPU 映射](../../src/cuda/stage1/ntt/device_edwards_map.h)。

回归样本 M77 的已知因子为 23，sigma=26 时分母乘积在模 23 下为零。对实际目标模数求逆后曲线可以正常构造，GPU 和 GMP 都发现新因子 11303，写出的存档一致。见 [已移除因子的回归](../../test/stage1/test_stage1_edwards_prpll.py)。

`curve_prefetch` 默认开启。标量、IFMA、CUDA CGBN 和 CUDA/OpenCL 一线程一曲线路径共用后台准备入口。Edwards NTT 的多批任务在当前批完成曲线准备后启动下一批，涵盖 Goldilocks 和 FFT3161。预测按下一组 sigma 匹配，后端、位宽和批宽均不构成开关。NTT 后台任务只使用主机算术，并计入主机准备预算。预测结果留在任务内存，实际接收后才参与正式计算和发布。

GPU 仿射字典对投影分母建乘积树。宽位且至少八条曲线时，将字典根按组归一，每组共用一次求逆。遇到非单位根则逐条依原顺序核查。FFT3161 在内存充足、剩余符号加点不超过 16384 次的宽位生产任务中可保留投影字典。精确的根 GCD 可和 GPU 标量循环重叠。GCD 完成前暂停算术断点持久化，非单位结果沿用仿射路径的因子分类。长任务和调优样本继续使用仿射字典。

NTT 生产选批按候选批量和 NAF 窗口选择建表方式。GPU 建表的主机准备量按种子、初始坐标和准备缓冲计算。设备工作区不足而改在 CPU 建表时，分配前重新读取可用主机内存，检查完整仿射表、临时工作区及字典配置限额。

`[stage1] gpu_init_threads` 或 `--gpu-init-threads` 控制该主机阶段。0 为自动，至少 8 条曲线且模数不少于 4096 位时最多用 4 个工作线程。对载体指数达到 1048576 的余因子任务，小批次也可按曲线并行，最多用 4 个线程。预算、可用逻辑 CPU 数和曲线数也限制实际线程数。每线程拥有自己的 GMP 工作区，主机字典构造及结果发布仍按原槽位顺序执行。`stage1_ntt_edwards_setup` 记录实际线程数、墙钟时间与归约方式。见 [曲线数学](../../src/common/curve/edwards.h) 和 [NTT 主机工作流](../../src/cuda/stage1/ntt/workflow.cpp)。

### 其他 GPU 工作流

[Edwards workflow](../../src/cuda/stage1/edwards/workflow.cpp)管理Batch、恢复、构造、进度和末点分类；同目录checkpoint.cpp拥有专用codec。两种曲线save_checkpoint均以bool表示持久提交成功；decode解释载荷并返回RestoreResult，候选接纳和布局检查仍留在实际拥有这些约束的位置。中途checkpoint参与安全点，最终发布失败仍可恢复已完成计算。

桌面 OpenCL 编译分别选择 [Edwards workflow](../../src/opencl/stage1/edwards/workflow.cpp) 和 [Montgomery PARAM3 workflow](../../src/opencl/stage1/montgomery/workflow.cpp)。Edwards 使用独立的 NAF 检查点并直接返回计算结果。两者交给同一任务层持久化和发布。CPU／OpenCL PARAM3 的旧状态映射集中在兼容转换。明确失败优先于同时收到的停止信号，任务层按计算或发布阶段归类逃逸异常。

这些主机 CPP 的实际独立编译依赖没有 CUDA SDK 头。CUDA runtime、同步、设备资源与回读实现保留现有 CUDA 依赖；Montgomery 构造、结果及 checkpoint/screen/CSV 实现也已提取到普通 CXX；Edwards 运行入口的校验/选择/错误适配也使用普通 CXX。设备协作继续由 runtime.cu 持有。

## CUDA 故障与构造期结果

[Montgomery runtime](../../src/cuda/stage1/montgomery/runtime.h)返回完成、主动停止、采样截止或失败；[运行结果合同](../../src/cuda/stage1/execution.h)区分实际失败来源。旧 C 入口只负责兼容适配。CUDA/CGBN 检查通过异常返回运行边界，设备缓冲、事件、报告、诊断文件和主机数组由 [资源拥有者](../../src/cuda/stage1/montgomery/resources.cuh)释放。调用方不假定设备错误后的 context 可以继续使用。Edwards 的已有缓冲、报告及事件拥有者禁止复制，设备错误同样回到任务层。

PARAM0/PARAM2 构造遇到模逆失败时计算 GCD：真因子校验后记录为该曲线的factor结果，随整批最终结果发布；GCD=N 作为退化构造拒绝。设备批次不压紧索引：已找到因子的通道使用无害恒等状态，末点处理读取已保存的真因子，不能将该通道当作可用于 Stage2 的点。恢复时重新推导构造期因子元数据；旧载荷格式不变。有效曲线的公式与 sigma 身份不受影响；PARAM2 低层也拒绝 sigma<2，而不改用另一 sigma。

CUDA PARAM0 构造对公共分母 $16u^3v^3$ 做一次求逆，同时求出 $A_{24}$ 和起点的仿射差分坐标 $u^3/v^3$。求逆失败时按 $4u^3v$ 的 GCD 分类，保留因子的重数。CUDA 和 OpenCL 的 Montgomery PARAM3 初始化在同一批曲线中共享 $2^{-26}\bmod N$，用于计算倍点的起始 $Z$ 坐标。

构造布局、主机数组及结果分配检查尺寸；两曲线的结果数组在计算前取得完整所有权，后续失败仍由结果对象清理。临时参数和 GMP 标量也由工作流局部对象持有。共享 storage 和 task 仍拥有最终清理权限；普通成功路径的底层清理请求不会提前删除尚未封存的批次。

## 运行选择与实际布局

任务在建立批次身份前，将 GPU 算法选择保存到私有 ExecutionOptions；CUDA workflow 使用同一值。Montgomery 的 host_policy 在每次运行开始持有本次环境选项和默认计划缓存路径，保留“未设置”与“显式空值”的区别。其后的算法、PRAC 变体、寄存器、TPI、常量、窗口、采样和输出选择只读取该快照，不再重复查询进程环境。它是私有后端输入，不是新的配置系统或 factory。

请求偏好在现有标量/档位阶段校验；存档先核对算法和布局约束，实际可用档位再确定不可变 MontResolvedKernel，直接供设备分配和发射使用。数学身份仍为曲线、参数化和 sigma；bits/TPI/域/PRAC 计划是执行或恢复约束。EdwardsOptions 与恢复后的批次模式决定 binary/NAF、窗口和倍点算法，统一 runtime 一次选择实际档位；完成普通坐标档直接走主机校验路径。参数非法或当前构建缺档明确拒绝，不修改数学身份以继续运行。

## Montgomery 主机数学与存档输出

[host_math.cpp](../../src/cuda/stage1/montgomery/host_math.cpp)集中 param0/2/3 初始状态、param2 Jacobian 辅助计算、标量打包、np0、普通整数解包与最终结果处理。跨设备协作所需入口经私有 host_math.h 声明；内部转换和算术 helper 留在 CPP 内部。输出仍调用同一 factory 中的 outputf/test_verbose，verbose 状态没有复制。FULL_BUILD 条件下的诊断分支和断言语义保持。

[checkpoint.cpp](../../src/cuda/stage1/montgomery/checkpoint.cpp)持有 ladder V5 与 resident/PRAC 的编码、读取、校验及保存路径；[checkpoint.h](../../src/cuda/stage1/montgomery/checkpoint.h)声明接口与载荷布局。[output.cpp](../../src/cuda/stage1/montgomery/output.cpp)持有 TTY/screen、节流显示判断与 CSV，output.h 只声明输出接口。两种曲线的生产恢复使用 Missing、Resumed、AlreadyComputed、Incompatible、Corrupt、IoFailure；离线 decode 不读取文件或发布结果。外层候选通过本后端校验后才提交种子和载荷，详见 [Checkpoint](CHECKPOINT.md)。

Edwards 的 [batch.h](../../src/cuda/stage1/edwards/batch.h) 声明批次状态、构造回调和初始化入口。[batch.cpp](../../src/cuda/stage1/edwards/batch.cpp) 调用共享曲线构造，并按原编号发布构造结果。[checkpoint.cpp](../../src/cuda/stage1/edwards/checkpoint.cpp) 校验二进制与旧文本载荷。GMP 数组与点不变量见 [核心曲线数学](../../src/common/curve/edwards.h)。批次模型不依赖文件与发布实现。

CUDA workflow 按[恢复规则](SIGMA.md#恢复与-android)确定 sigma 后构造曲线。恢复校验所需的基点重建使用存档 sigma，结果、日志和 PARAM2/3 save 使用实际采用的 sigma。

两种 CUDA workflow 均在计算前拥有结果数组。Edwards 末点验证和归一化写入独立结果，不改写用于恢复的原始批次状态；构造期真因子校验后保存在拥有结果中，最终随整批发布。完成状态保存成功后才发布最终 save，任务封存结果后才清除恢复材料。周期保存失败作为持久化失败返回，优先于同时收到的停止；最后一片已完成时继续完成当前批次的结果发布。

磁盘版本、字段顺序和 size_t/time_t 布局保持。runtime.cu 保留 CGBN report、设备分配、上传/回读、事件/同步、计算循环和资源释放；档位注册与实际分派归 registry.cu，resident/PRAC 由独立 prac/runtime.cu 实现。global event 与标量上传继续先于 checkpoint 恢复和 CPU 构造。上述主机 CPP 均以普通 CXX 编译且不包含 CUDA SDK；接口或实际设备协作改动仍会使其真实依赖失效。增量编译最终门禁与当前实施进度见 [实施草稿](../development/CUDA_STAGE1_UNIFICATION_DRAFT.md)。

## GPU 点乘

### CUDA 模块边界

[P−1 工作流](../../src/application/stage1/pm1_workflow.cpp) 读取连续队列、管理进度和存档，按后端调用 [CUDA](../../src/cuda/stage1/ntt/workflow.cpp) 或 [OpenCL](../../src/opencl/stage1/ntt/pm1.cpp)。共享的 [批量计划、进度与窗口边界](../../src/common/stage1/ntt/pm1.h) 和 [重放校验](../../src/common/stage1/ntt/pm1_replay.h) 不依赖 GPU SDK。

CUDA Stage1 NTT 的调优与生产选型由 [`STAGE1_NTT_TUNING`](../../tools/build/internal/sources.cmake) 列出四个主机编译单元。生产模块与独立探针按同一清单链接。

| 入口 | 职责 |
| --- | --- |
| [tune.cpp](../../src/cuda/stage1/ntt/tune.cpp) | 调优命令、通用测量、矩阵与断点读写 |
| [tune_curves.cpp](../../src/cuda/stage1/ntt/tune_curves.cpp) | Montgomery 和 Edwards 的批量、窗口与实现选择 |
| [tune_pm1.cpp](../../src/cuda/stage1/ntt/tune_pm1.cpp) | P−1 的分组计时、采样和调优 |
| [selection.cpp](../../src/cuda/stage1/ntt/selection.cpp) | 生产选型、恢复短测、计划复用和实测回写 |

[tune.h](../../src/cuda/stage1/ntt/tune.h) 提供后端调用入口。[内部声明](../../src/cuda/stage1/ntt/tune_internal.h) 与 [PRPLL 模板](../../src/cuda/stage1/ntt/tune_prpll.h) 限于调优实现共享。设备实例仍由各自的 CUDA 编译单元提供。

Montgomery 的 [PRAC 运行时](../../src/cuda/stage1/montgomery/prac/runtime.cu) 管理常驻资源、窗口执行和恢复。位宽查询与分派位于 `registry.cu`，设备资源由 `resources.cuh` 管理。PRAC 的 `kernel.cuh` 和 `single_add.cuh` 保持独立，单加法模板只编入选用它的实例。

[factory.cpp](../../src/cuda/factory.cpp) 负责 CUDA 设备准备与后端能力查询。Stage1 的 [执行合同](../../src/cuda/stage1/execution.h) 与 [切片控制](../../src/cuda/stage1/slices.h) 供两种曲线使用。Montgomery 驱动在 `montgomery/runtime.cu`。Edwards 的 `api.h` 声明二进制与 NAF 探针入口，`runtime.cpp` 负责档位选择和错误适配，生产流程直接调用 `execute_edwards_batch`。`device.cu` 准备设备，`device_loop.inl` 由生产入口与主机等待探针共用。

两个曲线目录各自以 `instances.cuh` 提供实例模板。`dispatch/tiers.def` 是唯一位宽清单。生成的实例只接收原始缓冲和标量，不持有 GMP 对象、进度回调或检查点。第三方 CGBN 在 NVCC 主机解析阶段所需的 GMP 类型由 [types.cuh](../../src/cuda/arithmetic/cgbn/types.cuh) 按编译条件引入。

本地、开发与发布构建共用实例生成规则，由 `tools/build/internal/cuda_modules.cmake` 从 `tiers.def` 派生 32 个 Edwards 容器模块和 31×3 个 Montgomery 参数化／容器模块。默认编译的 PRAC 目标使用同一生成器，为标准几何及少数候选变体生成独立入口与工厂表。源码只保留实际设备模板，内核及辅助函数在同一编译单元可见，普通 Montgomery 分派直接按 param/容器查找工厂。全档枚举读取纯元数据，任务选定宽度后才调用工厂并查询 occupancy。Edwards binary/NAF 共用容器模块，sigma 仍为运行时参数。旧 NVCC 的普通 Montgomery 编译单元保持 56/128/255 预算。生成清单、PRAC 寄存器预算及按需 JIT 限制见 [构建与发布](../usage/BUILD.md#默认策略)。

依赖方向为：任务/旧执行适配 → CUDA 私有 API → CUDA 主机实现 → 私有发射接口 → 设备实例/算术；主机与设备都可读取 `tiers.def`。实际编译源由 `tools/build/internal/sources.cmake` 维护。PRAC 主机计划和描述符位于 `src/common/stage1/montgomery/prac/`。CUDA PRAC 设备和运行时在 `src/cuda/stage1/montgomery/prac/`，仅在启用 CUDA PRAC 时链接 `ecm_cuda_prac` 对象目标。Stage2 的主机、算术、NTT 及实验边界见 [Stage2 模块职责](STAGE2.md#cuda-模块边界)。主机等待探针通过 `src/cuda/stage1/edwards/host_wait.h` 与唯一测试适配调用真实 Edwards 运行时，探针入口不再包含私有主机实现。生产闭包禁止反向包含工具与实验源码。独立与发布 Edwards 探针从 `STAGE1_EDWARDS_CGBN` 取得运行时、标量和存档依赖。线程工作流及其设备入口由完整 Worker 链接。

Montgomery 默认 ladder 按 s 的比特进行差分加法和倍点，状态由相邻点及固定差点组成。GPU 以切片推进，避免一个超长 kernel 占用整段 B1。每曲线的末点先解码、检查，求 Z 与 N 的 GCD；可逆时归一化 X=X/Z mod N，再输出 save。

桌面 OpenCL 在 `gpu_algorithm = "param3"` 时只接收 Montgomery m3，使用与旧 `cgbn` 入口相同的阶梯任务和断点身份。显式单值会让自动后端选择 OpenCL。位宽规则在已加载的后端内部执行，不改变曲线构造和 sigma。生产阶段只读算子与批量调优记录，见 [OpenCL 阶梯、计时和矩阵](OPENCL.md#montgomery-param3)。

### GPU Edwards

最高 1024 bit 的一线程一曲线路径可用 CUDA 原生内核或 OpenCL 工作项运行。两端共用点算术、标量计划、内存布局和切片流程。CUDA 通过 `gpu_algorithm = "thread"` 显式选用。 [一线程一曲线架构](OPENCL.md#stage1-曲线执行)

[CUDA NAF 批量入口](../../src/cuda/stage1/edwards/runtime.cpp)在 CGBN Montgomery 域推进 Edwards 点。主机负责标量编码和检查点，设备负责点字典、按列点乘及快照。完整数据流、点运算计数和显存公式见 [Edwards NAF](NAF.md)。

容器选择要求 N 至少留一位余量，选择本次构建中最小的可用容器。完整网格为128/192/256/384/512（TPI4）、768..2048间隔256（TPI8）、2560..8192间隔512（TPI16）、9216..17408间隔1024（TPI32），共32档，TPB128。Montgomery仍预留六位，不能把两个模型的边界条件互换。`ECM_TIERS`同时筛选Edwards实例；缺档时使用更大可用档，超过本次构建可用上限时报错。日志的 `GPU Edwards geometry` 给出实际容器、TPI及网格，查询入口为 `ecm_cuda_edwards_tier`。

CUDA CGBN Edwards NAF 主循环默认使用 2XY。用 `[stage1] edwards_doubling = 0` 可以为新批次选择 HWCD。奇倍点字典仍用 HWCD 生成。对照测试可用 `ECM_EDWARDS_STAGE1_ALGO=binary|naf` 选用 [二进制路径](../../src/cuda/stage1/edwards/runtime.cpp)或 NAF。未指定时使用 NAF，检查点恢复沿用已存的模式和倍点公式。算术和选择规则见 [Edwards NAF](NAF.md#点字典与执行成本)。

[曲线构造](../../src/common/curve/edwards.h)先在辅助 Weierstrass 曲线上用 Jacobian 坐标计算 sigma 倍点，再构造 Atkin–Morain 参数。辅助点在无穷远、有理映射分母不可逆，或 `d(1−d)` 不是单位，都可能使构造失败。GCD 在 1 与 N 之间时记录该曲线的真因子。GCD 等于 N 时，该 σ 在目标模数上退化。CPU、CGBN、NTT、CUDA thread 和 OpenCL 都保留该 σ 的批内索引并继续计算其他曲线。CGBN 和逐曲线 GPU 后端使用恒等状态占位，CPU IFMA 以有效通道填充该槽位，NTT 将该通道移出活跃掩码。退化曲线只记日志，其他曲线按正常流程写入存档和发布结果。无效输入或基点方程校验失败仍报错。

末点检查 `XY=ZT` 与 Edwards 方程，用 `(Z+Y):(Z−Y)` 转到 Montgomery，检查分母 GCD 后归一化。真因子单独标记。有效曲线在点乘后得到恒等点时写入 `IDENTITY`，表示该曲线已经算完且没有可用的 Stage2 点。

[worker 接入](../../src/cuda/stage1/edwards/workflow.cpp)支持 CLI 和队列、周期及安全停止检查点。已完成的普通坐标状态通过主机校验后直接补发布。未完成状态使用保存的进度和算法，按 N 选择容器。完整字段、兼容读取和恢复资格见 [Checkpoint](CHECKPOINT_FORMAT.md#42-gpu-edwards-v3v4)。

CPU/GPU Edwards 共用完成点文本，可由 CUDA Stage2 和 [CPU Stage2](../usage/EDWARDS_CPU_STAGE2.md) 消费；sigma 不能按 Suyama PARAM0 解释。字段、状态、校验及外部程序能力统一见 [Save](SAVE.md#5-edwards-save-version1)。

Stage1 的 Edwards 日志和因子行携带 `curve_model=ed`，省略 Montgomery PARAM。Stage2 的曲线开始与结果事件传递相同模型身份；GUI 结果文件按该身份保存，旧版未带模型的 Stage2 日志沿用 Suyama PARAM0 解释。具体字段与管道规则见 [GUI 日志与结果](../usage/GUI.md#日志结果与监控)。完整大界限、随机 sigma 恢复和小素数回退的正确性证据见 [验收记录](../development/GPU_EDWARDS_STAGE1_STAGE2_DRAFT.md#2026-10-16大界限随机恢复与-gui-曲线身份验收)。

`GPU Edwards initialization` 为本次 Edwards 批次从指数准备开始、到设备可进入切片循环为止的墙钟时间，减去单独报告的字典构建墙钟；包括曲线构造/恢复、标量编码、设备分配和上传。`GPU Edwards dictionary` 为设备字典准备的墙钟，同时报告对应的 CUDA event 毫秒；binary 不构建字典，该项为零。两行均在进度条前输出。已完成的 checkpoint 不重建 NAF 设备字典，字典计时也为零。

`arithmetic api_seconds` 覆盖标量编码、设备初始化/分配、字典、切片、快照及进度回调，排除之前的指数/曲线构造和之后的 GCD/归一化/save。`dictionary_gpu_ms` 与 `loop_gpu_ms` 是 CUDA event 区间，可能包含首次模块加载或主机发射间隙，不能当作 profiler 的纯 kernel 时间。`loop_gpu_ms` 排除独立的快照内核。`GPU Edwards NAF snapshots` 记录本次调用实际导出次数。已完成档补发布走主机验证，导出次数为零。这些计时存在嵌套，不能与进程 wall 重复相加。

GPU Edwards 的 live 计时从设备准备回调开始，已恢复的累计位置只作为基准。每个完成切片产生推进量/毫秒样本，取最近最多 50 个样本的速度算术平均。每曲线耗时等于总工作量除以平均速度和曲线数，剩余时间等于未完成工作量除以平均速度。速度样本包含进入进度回调之前的设备工作，排除回调中的周期检查点导出、写入及进度输出。`elapsed` 覆盖准备完成后的完整循环墙钟。NAF 使用列，binary 使用标量位。Montgomery 与 Edwards 共用 [GPU 文本格式](../../include/ecm/stage1/progress.h)。Edwards 的计时和发布入口为 [Progress / prepared / progress](../../src/cuda/stage1/edwards/workflow.cpp)，设备准备边界位于 [binary/NAF 主机循环](../../src/cuda/stage1/edwards/device_loop.inl)。

GPU Edwards 在已完成的提交窗口边界更新进度，GUI 管道可读取百分比。窗口确定后，NAF 与二进制都只在保存检查点、停止或完成时读取点状态。窗口调度与 Montgomery 共用 [CUDA CGBN 切片提交](#cuda-cgbn-切片提交)。当前32档构建的三曲线族同exe数据见[性能依据](../performance/STAGE1.md#gpu-edwards-细分实例三曲线族对照)，32档CPU末点、旧检查点跨容器恢复及Stage2交接见[细分实例验收](../development/GPU_EDWARDS_FINE_TIERS_DRAFT.md#2026-10-16完整正确性门禁)。冻结七档的binary/NAF、窗口/倍点对照及大界限证据分别见[性能参考](../performance/STAGE1.md#gpu-edwards-初始基准与-naf-对照)和[窗口优化草稿](../development/GPU_EDWARDS_STAGE1_NAF_DRAFT.md)。

Edwards binary/NAF 的设备入口设置阻塞设备调度。两种模式都在默认流上记录窗口结束事件，等待结束后检查 CGBN 报告。主机快照游标只在坐标转换、回读和导入成功后推进。

生产调用的切片参数为 0，由共用 `EcmEdwardsSlice` 从 32 列或位起步，按窗口的 CUDA event 平均片时长调整到约 100 ms。范围为 16…4096，单次增减最多 4 倍，末尾按剩余量截断。正数 API 参数指定固定切片。设备负载、切片上下限、主机同步和检查点写入会影响实际响应时间。

切片大小不保存进检查点，恢复后重新采样。检查点保存标量身份、窗口、列位置和普通域累加点。字典随设备状态重建。

### Montgomery resident 与 PRAC

resident 路径将点状态保持在 Montgomery 域，减少切片间往返转换。PRAC 将素数幂标量分解为规则链，以更多活跃点和控制流换取较少点运算；主机离线计划可缓存，并以分片保持检查点和进度语义。

选链规则、Prime95 的 `PracSearch` 与本仓库固定宽度的差异，以及耗时和计划体积见 [PRAC](PRAC.md)。

PRAC 的 `single-compact` 专用体将 xADD 统一到一个调用点，倍点使用紧凑临时状态；终结规则和非终结规则共同维护同一组点角色。此路径仅在已编译的位宽/TPI/寄存器组合可选，缺失实例须报错。它不是发布默认算法。

### CUDA CGBN 切片提交

CUDA CGBN 的 Montgomery ladder、resident、PRAC，以及 Edwards NAF 和 binary，在同一 CUDA stream 上按游标顺序提交。通过 `[stage1] cuda_slice_depth` 选择两片或三片滚动提交，或八片组尾等待。滚动提交回收最旧切片的事件和错误快照后补片，并按已完成片的设备计时调整后续长度。组尾等待按窗口平均时间调整片长。各片原地更新同一份设备点缓冲。worker 的显式值覆盖全局设置，两处均省略时使用默认深度 3。

`[stage1] cuda_low_cpu = 1` 让主机通过阻塞式 CUDA 完成事件等待，在 GPU 执行期间休眠。它适用于各切片深度，也用于 Edwards NAF 字典的完成事件。两项的默认值见 [TOML 配置参考](../ECM_TOML_REFERENCE.zh-CN.md)。

主机确认事件并检查 CGBN 错误后才推进已完成游标。周期检查点到期或收到停止请求后暂停补片，回收在途切片并从已确认的游标读回坐标。滚动槽使用固定页主机内存，后续切片在设备运行时仍可读取最旧切片的错误快照。Montgomery 调试 dump 和 PRAC 限时采样保留单片边界，Edwards 独立算术调用保留逐片回调粒度。

提交实现见 [slices.h](../../src/cuda/stage1/slices.h)，调用点见 [Montgomery ladder](../../src/cuda/stage1/montgomery/runtime.cu)、[Montgomery PRAC 和 resident](../../src/cuda/stage1/montgomery/prac/runtime.cu) 和 [Edwards CUDA](../../src/cuda/stage1/edwards/device_loop.inl)。两张卡的 M4423 对照见 [Stage1 性能依据](../performance/STAGE1.md#cuda-cgbn-切片深度与低-cpu-模式)，停止恢复证据见 [切片提交窗口开发草稿](../development/GPU_STAGE1_SLICE_PIPELINE_DRAFT.md)。

## 位宽与资源

[tiers.def](../../src/cuda/dispatch/tiers.def) 唯一维护位宽、TPI、实例组、Montgomery 支持/dev 标记、旧宏别名及两族 TPB。七组为：128…512、768…2048、2560…4096、4608…6144、6656…8192、9216…12288、13312…17408；17408 仅支持 Edwards。旧 `small` / `medium` 仍对应 512 / 1024，`ECM_TIERS_RESTRICTED` 与 `ECM_NO_PARAM2` 保持原筛选方式。类型兼容别名不代表已注册实例；能力查询以真实工厂返回值为准。

Edwards 选择实际编入的最小严格大于 N bits 的容器；Montgomery 要求容器至少为 N bits+6。受限构建中 PARAM2/3 仍先选择完整网格的首个适配档，该档未编入时会失败；PARAM0 可跳过缺失实例。`--gpu-info` 查询的是实际注册集合。CUDA Stage2 使用同文件中的 NW=4/8/16/32/64/128/256/512/1024 容量表，按实际 64-bit 字数选择。

Montgomery CUDA 容器需覆盖 N bits+6 个进位预留位。默认 2560…8192-bit 容器使用 TPI16，9216…16384 使用 TPI32；更小容器由 TPI4/8 分派。N=4423 bits 使用 4608/TPI16；N=8191 bits 因预留位需要 9216/TPI32，不能按输入是否超过 8192 判断。

默认 TPB128；Edwards 固定 128，Montgomery 保留构建宏 `ECM_TPB`。每 block 曲线数=TPB/TPI，grid=⌈曲线批量/(TPB/TPI)⌉。寄存器上限不改变 TPB；实际 blocks/SM 还受寄存器分配粒度、shared memory 和线程限制影响，由 CUDA occupancy API 查询。

PRAC 可显式比较替代 TPI、寄存器 cap 和切片目标时长。强制 TPI32 会增加某些容器的 CGBN 内部 padding 与跨 lane 通信，不能仅凭每线程 limb 少就推断更快。

## 计算量与存储

设 C 为曲线批量，K 为容器位数，ℓ=K/32，b=bit_length(s)。ladder 计算量为 C·(b−1) 次组合点步骤；通用基数乘法的主项随 ℓ² 增长。PRAC 应分别统计实际 ADD/DBL 数及规则开销，不能用单一“每素数一次”近似。

Suyama CUDA 主状态每曲线包含 N、a24、差点和两相邻点，共 7ℓ 个 32-bit 字，即 28ℓC bytes。其他曲线族的布局由自身入口定义。指数和计划由批量共享，存档/检查点及主机对象另计。一次上传/读回量应按实际切片路线统计，不能把逻辑字节当作全部 PCIe 流量。

checkpoint 外壳、各后端载荷大小、备份和增量写入开销见 [Checkpoint 存储](CHECKPOINT.md#8-存储写入成本和边界)；完成点文本及追加合并成本见 [Save 成本](SAVE.md#63-成本和体积)。指数重建、缓存、NAF 计划和设备字典另计，不能以磁盘文件大小代替进程内存或显存。

## 正确性与持久化

保存点记录规范化普通 X；checkpoint 则记录足以恢复下一切片的数学状态和布局身份。恢复须检查 N/B1/参数化/指数模式和实际 TPI，不能让 checkpoint 的状态域与当前内核失配。

Stage1 各后端共用二进制批次外壳和原子轮换写入，载荷保留各自数学表示及版本；不同层的校验算法和覆盖范围不同。格式、身份、锁、恢复、旧档兼容及完成清理顺序统一见 [Checkpoint](CHECKPOINT.md)，save 的发布和去重见 [Save](SAVE.md#6-写入去重与发布)。操作说明见 [Stage1 使用](../usage/STAGE1.md#检查点与交接)。

跨实现验证应覆盖生成点、分片边界、最终投影/仿射点、有效因子及文件语义。选择不同寄存器预算不改变数学状态；改变 TPI 的恢复资格按当前格式检查。checksum 不替代 CPU/GMP 独立点验证。

## 代码入口

- [ecm_stage1_exp.cpp](../../src/common/stage1/scalar.cpp)：指数生成和缓存。
- [stage1_checkpoint.cpp](../../src/io/stage1_checkpoint.cpp)、[ecm_stage1_binary.h](../../src/io/stage1_binary.h)：二进制外壳、长度边界、CRC32C、锁及轮换恢复。
- [ecm_stage1_legacy_gpu.h](../../src/cuda/stage1/montgomery/checkpoint.cpp)：旧 CUDA ladder V5 导入及逐 lane 模数校验。
- [checkpoint.cpp](../../src/cuda/stage1/edwards/checkpoint.cpp)：GPU Edwards 二进制/旧文本载荷及状态验证。
- [runtime.cu](../../src/cuda/stage1/montgomery/runtime.cu)：设备调度、同步及回读；[host_math.cpp](../../src/cuda/stage1/montgomery/host_math.cpp)负责曲线布局与归一化，[checkpoint.cpp](../../src/cuda/stage1/montgomery/checkpoint.cpp)负责保存点，output.cpp 负责输出。
- [arithmetic.cuh](../../src/cuda/stage1/montgomery/arithmetic.cuh)、[instances.cuh](../../src/cuda/stage1/montgomery/instances.cuh)、[registry.cu](../../src/cuda/stage1/montgomery/registry.cu)：设备 ladder、按组实例及薄发射器。
- [device_loop.inl](../../src/cuda/stage1/edwards/device_loop.inl)、[instances.cuh](../../src/cuda/stage1/edwards/instances.cuh)：Edwards 主机循环与设备实例。
- [PRAC runtime.cu](../../src/cuda/stage1/montgomery/prac/runtime.cu)：计划、策略、切片及恢复。
- [single_add.cuh](../../src/cuda/stage1/montgomery/prac/single_add.cuh)：专用链规则。
- [cgbn_edwards_point.cuh](../../src/cuda/stage1/edwards/point.cuh)：GPU Edwards 扩展坐标算术，由批量 worker 与独立探针共用。
- [ecm_mont_cpu.cpp](../../src/cpu/stage1/montgomery/ecm_mont_cpu.cpp)、[ecm_edwards_cpu.cpp](../../src/cpu/stage1/edwards/ecm_edwards_cpu.cpp)：CPU 实现。

使用和已测最佳范围见 [Stage1 使用](../usage/STAGE1.md)、[性能](../performance/STAGE1.md)。

完整数学见 [Montgomery / Suyama / PRAC](../reference/ECM_MONTGOMERY_MATH.md)、[Edwards](../reference/ECM_EDWARDS_MATH.md) 和[参数化](ECM_PARAMETERIZATIONS.md)。

## Montgomery 环境与诊断策略

[host_policy.cpp](../../src/cuda/stage1/montgomery/host_policy.cpp)在普通 CXX 实现环境选项、PRAC 策略、计划缓存选择、切片目标、采样和窗口解析；读取仍在原执行位置。私有数据声明不包含 SDK，域编号在 [domain.h](../../src/cuda/stage1/montgomery/prac/domain.h)集中维护，与实际设备分派共享。修改解析正文不重新编译 CUDA 协作；修改实际域值/数据合同仍使设备依赖失效。

诊断窗口的 GPU export、同步与回读在 CUDA，CSV 编码在 output.cpp。窗口部分乘积始终失败返回，不提交 NF/save 或内部完成结果。resident/PRAC 的资源、实际 dispatch、事件和定时循环继续属于 CUDA 模块，不要求脱离 CUDA。

## 应用群阶诊断

单次 Stage1 的可选群阶诊断在任务最终 save 和结果发布后，按命中曲线的 family、param 及逐曲线 sigma 重建曲线；诊断失败不会撤销已发布因子。[Stage1 入口](../../src/application/stage1/driver.cpp)负责文本报告，[共同 Session](../../src/common/group_order/backends.cpp)负责隔离 PARI host、外部 GP 及显式 GMP 后端的调用、超时、预算和结果校验。Auto 先尝试 PARI，再回退 GP，不自动改用 GMP；群阶输入须为通过素性检查的 p>3，并满足位数和构造限制。

完整诊断分别保存群阶与实际起始点阶；仅在点阶最小性已校验时输出点阶、分解及考虑固定标量倍数的 `go_point_bounds`，历史群阶 `go_min_bounds` 字段单独保留。[独立 GMP 数学](../../src/common/group_order/group_order.cpp)提供构造、分解、群阶计数和已知倍数下的点阶验证，不依赖 GPU 或应用配置。后端、证明范围与验证说明见 [群阶与点阶模块](GROUP_ORDER.md)。
