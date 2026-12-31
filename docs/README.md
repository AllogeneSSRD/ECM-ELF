# ECM 项目文档

本仓库提供 CUDA/OpenCL GPU Stage1、CPU Stage1、独立 CUDA/OpenCL 多项式 Stage2、GWNUM/polymult 与 libecm CPU Edwards Stage2，以及 Windows 图形前端和数据集工具。文档描述当前源码；本机已有发布包是否包含某功能，应核对其构建身份。

[测试指南](../test/README.md) 按改动类型选择 `quick`、`standard`、`release` 和专项测试，提供任务清单、运行命令、报告位置与重试方法。

CUDA 支持 Atkin–Morain Edwards Stage1 与同曲线的 NTT Stage2 交接；使用、存档身份、检查点和当前限制见 [GPU Edwards](architecture/STAGE1.md#gpu-edwards)。

## 怎样查 CPU Stage1 优化

- [哪些条件会启用优化](architecture/GWNUM.md#cpu-stage1-算术与结果边界) 按曲线、模数和 FFT 计划查找。
- [自动窗口](architecture/NAF.md#cpu-gwnum-自动窗口) 按 B1、内存和存档状态选择。
- [单核实测](performance/STAGE1.md#cpu-gwnum-edwards-单核吞吐) 区分首次建计划和完整曲线。
- [多核与字典实测](performance/CPU_GWNUM_SCALING.md) 比较 SMT、同线程双曲线、峰值内存和非二次幂字典。

## 使用

- [梅森余因子 PRP-CF](usage/PRP_CF.md) 支持 worktodo 和 GUI v2、命中后自动入队、完整余数缓存、Prime95 proof 与离线 Cert。
- [Android](../Android/ECM/README.md) 包含 APK 构建、真机 OpenCL、Edwards NTT Stage 1、tune 和桌面文件互通。
- [Stage1 调优](usage/TUNE.md) 包含 CPU GWNUM 点乘、FFT 和 GPU NTT 的采样与生产选型。
- [CUDA Stage1 NTT 计算器](web/stage1-ntt-calculator.html) 可离线估算 Edwards、Montgomery PARAM0 的批次显存、每列逻辑读写与算术量。
- [Stage1](usage/STAGE1.md)：ECM 曲线计算、指数模式、保存点和 Prime95 交接。[P−1 分解](usage/STAGE1.md#pm1-stage1)包含 CUDA worktodo 语法、GpuOwl 续算和 Prime95 原生完成存档。
- [Stage2](usage/STAGE2.md)：读 Stage1 save、任务字段、数量不足、队列续跑、日志和结果。
- [Edwards CPU Stage2](usage/EDWARDS_CPU_STAGE2.md)：统一文本存档、GW 多线程快速多项式、libecm NTT/plain 续算及大 B2 验证。
- [ECM 结果输出](usage/ECM_RESULTS.md)：内部 JSONL、Prime95 结构提交文件、TOML 身份、参考 FFT 长度、批次去重与本地恢复。
- [PrimeNet 任务领取与结果提交](usage/PRIMENET.md)介绍本地模拟、HTTPS 联网、首次启用、B1 预览、跨 worker 调度、JSON 上报和断网恢复。[开发草稿](development/PRIMENET_DRAFT.md)保留协议分析与验收计划。
- [GUI](usage/GUI.md)：worker、队列生成、监控及结果。
- [GUI v2 候选](usage/GUI_V2.md)：默认DX11、可迁移侧栏、独立分组设置/语言、交互图表、群阶/点阶分解与结果文件导入、[图标图鉴](web/gui-v2-icons.html)、Ely宠物与[三款装甲皮肤预览](web/ely-skins-20261022.html)；Vulkan显式诊断路径及验收限制；[草稿与进度](development/GUI_MODERNIZATION_DRAFT.md)、[HTML 阅读版](web/gui-v2-vulkan-plan-20261021.html)。
- [构建与发布](usage/BUILD.md)：双 CUDA 完整发布入口、分阶段构建、[GPU 型号 / SM 与选包速查](usage/BUILD.md#gpu-型号与发布包选择)、工具链/PTX兼容边界、CUDA/GMP 依赖和发布内容。
- [隐式环境变量](usage/ENVIRONMENT.md)：设置与清除方法，Stage1、Stage2、NTT、GUI 和构建诊断的取值与生效范围。
- [GUI v3 独立桌面与浏览器](usage/GUI_V3.md) 介绍工作流选择、Worker 管理、性能监控、结果档案和配置编辑。[分阶段覆盖清单](development/GUI_V3_DRAFT.md)
- [NPU 性能监控](architecture/NPU/TELEMETRY.md) 记录 GUI v2 与 GUI v3 的 AMD NPU 采样口径、本机实测与复现命令。
- [Release 改造草稿](development/RELEASE_BUILD_REDESIGN_DRAFT.md)：双 CUDA 完整包、GUI v2、统一 vcpkg GMP、nvcc 计时和按需 JIT 的需求与实施验收记录；当前使用方式见[构建与发布](usage/BUILD.md)。
- [ptxas 沙箱编译诊断草稿](development/PTXAS_SANDBOX_DIAGNOSIS_DRAFT.md)：CUDA 13.3.73 单文件并行与严格句柄检查的最小复现、因果对照及已验证的串行编译处理。
- [因子数据集](usage/DATASET.md)介绍 PARAM0 数据库和生产验证。已知因子或持有生产 result 时，可用[多核 sigma 搜索](usage/DATASET.md#多核-sigma-搜索)比较 Edwards 和 Montgomery 的群阶、点阶与 B1/B2。
- [ECM 报告工具](../tools/ecm_report/README.md)：PrimeNet 进度导入、两日变化图和按日期及指数范围统计的增长热度图。
- [配置 v4 与迁移](architecture/CONFIGURATION.md)：GUI 与 worker 共用一份 TOML，worker 覆盖沿用全局键名。逐键参考由配置定义生成。[中文](ECM_TOML_REFERENCE.zh-CN.md) · [English](ECM_TOML_REFERENCE.en.md)

## 实现

- [架构与术语](architecture/OVERVIEW.md)：模块职责、数据表示和入口。
- [NPU 架构与精确整数计算](architecture/NPU/README.md) 介绍各厂商的硬件路线、本机 XDNA 2，以及批量大整数乘法和 NTT 的原型设计与验证口径。
- [GWNUM FFT 实现](architecture/GWNUM.md)：FFT 选型、Pass1/Pass2、汇编 kernel 和静态及动态指令计数。
- [群阶与点阶模块](architecture/GROUP_ORDER.md)：整数分解、BSGS/Mestre、点阶、资源与证明边界，以及 PARI DLL 优先、GP 回退的诊断策略。
- [elkies_count 单线程性能](performance/ELKIES_SINGLE_THREAD.md) 比较已知素域上的曲线点计数与 PARI/GP，列出分阶段计时和复测方法。
- [Application 重构开发草稿](development/APPLICATION_REFACTOR_DRAFT.md)：群阶、Android 标量、Stage2 配置快照、源码包与旧 feeder 的实施和验收记录。
- [目录精简规划草稿](development/DIRECTORY_LAYOUT_SIMPLIFICATION_DRAFT.md)：方案 A 已完成，版本 0.45.28；31 个路径调整、14 个公开头保留，GUI 单一 BAT/local 短默认目录与零 CU 验证通过。[网页阅读版](web/directory-layout-plan-20261021.html)。
- [主流程重构方案草稿](development/MAIN_FLOW_REFACTOR_ANALYSIS_DRAFT.md)：P0–P7已完成，源码/local版本0.45.24；保留设计、分阶段记录和证据，当前目录与职责以正式架构为准。[网页阅读版](web/architecture-review-20261021-ecm-main-flow.html)同步实施状态与源码依据，不替代当前架构与构建规范。
- [CUDA 可视化架构图谱](../web/index.html)：代码分层、编译清单、位宽与运行时流程的离线交互网页；维护入口见 [网页说明](../web/README.md)。
- [Stage1 算法](architecture/STAGE1.md)：曲线、标量、ladder/PRAC、域转换和存档。
- [Stage1 sigma](architecture/SIGMA.md) 说明输入格式、固定范围、随机分配、采种与恢复。
- [Montgomery Stage1 的 PRAC](architecture/PRAC.md) 说明 Lucas 链、Prime95 搜索强度、计划体积和执行成本。
- [Edwards Stage1 的窗口 NAF](architecture/NAF.md) 说明标量编码、点字典、Prime95 的窗口策略和生产批量选型。
- [Stage1 主机重构开发草稿](web/stage1-intake-architecture-20261025.html)：首轮0.53.0提交、第二轮0.53.1输入与执行入口、拥有结果及统一发布；保留讨论和验收证据，待用户决定草稿处理。
- [Stage1 第四轮重构开发草稿](web/stage1-fourth-refactor-review-20261025.html#implementation-result)：0.53.3 共同写锁、竞态复现、输入单次转换与归一化；保留实施合同和验收证据，完成后待用户处理草稿。
- [领域目录重构开发草稿](web/ecm-domain-layout-review-20261026.html#implementation-result)：0.53.4 的完整目录集中、保存／发布合同与必要合并；保留 [逐文件清单](development/ECM_DOMAIN_REFACTOR_MANIFEST.json)、复现和验收证据。当前目录以[架构与术语](architecture/OVERVIEW.md)为准，草稿保留待用户处理；延期候选见 [评估页](web/stage1-fifth-refactor-review-20261026.html)。
- [Stage1 下一轮重构候选](web/stage1-next-refactor-review-20261025.html)：包含 0.53.2 计算结果、checkpoint 拥有权及主机 IO 实施结果，保留后续候选与验收证据。
- [Checkpoint](architecture/CHECKPOINT.md)：Stage1 单文件增量提交、备份恢复及 Stage2 曲线进度。详见[二进制格式](architecture/CHECKPOINT_FORMAT.md)。
- [Stage1 checkpoint 跨后端方案草稿](web/stage1-checkpoint-interop-review-20261026.html)：公共数学状态、计划与游标、CPU/CUDA/OpenCL 能力范围、曲线重组、旧格式导入和验证建议；仅分析，尚未实施。
- [GPU Stage1 数学可视化分析](web/gpu-stage1-visualization-20261026.html)：真实小整数算例的有限域点、ladder 双点、点阶覆盖与因子提取，以及生产数学快照接入建议；尚未连接真实 worker。
- [Stage1 共享文件与sigma优化开发草稿](web/stage1-shared-modules-review-20261026.html#implementation-result)：0.53.5共享文件收口、sigma归一和执行头合并；[阶段目录归位](web/stage1-shared-modules-review-20261026.html#stage-nesting)已完成112文件迁移及CPU/CUDA/OpenCL/Stage2回归及Android NDK构建与导出验证，版本保持0.53.5。[下一轮候选](web/stage1-shared-modules-review-20261026.html#next-candidates)及platform/群阶集中尚未实施。保留讨论与验收证据，checkpoint互通未实施，草稿待用户处理。
- [Stage1 CUDA实例与编译排布草稿](web/stage1-cuda-instance-layout-review-20261026.html#implementation-result)：0.53.6统一构建生成的实施、位宽归一化、PRAC稀疏实例、实时速度窗口及实际验收；保留初始评估和性能测量条件。
- [Save](architecture/SAVE.md)：完成点与因子文本、校验公式、命名前缀、发布去重和消费者/交接边界。
- [Stage2 管线](architecture/STAGE2.md)：每一步的输入、输出、计算量、CPU/GPU 分工及可选 relocation/原区间重放。
- [FFT 与 NTT](architecture/NTT.md)提供[后端支持矩阵](architecture/NTT.md#后端支持矩阵)、[长度与指数范围](architecture/NTT.md#stage1-长度和指数)，并说明 Stage1 进位和 Stage2 系数归约。
- [内存与规划](architecture/MEMORY.md)：容量公式、生命周期模型、准入边界和证据。
- [Auto B2 / tune](architecture/AUTO_B2.md)：收益目标、profile合同、正常运行累计采样、承载优先试跑、实测波动选型与标定资格。
- [配置维护](architecture/CONFIGURATION.md)：定义、生成物、解析器与构建一致性。
- [OpenCL Stage1 与 Stage2](architecture/OPENCL.md)：原生NTT/多项式流水线、生产save/队列接入、CPU尾部及设备资格；[点算子实验](web/opencl-stage2-port-plan-20261027.html#points-closure)。

## 硬件

- [Android 测试机 HUAWEI nova 11](hardware/ANDROID_HUAWEI_NOVA_11.md) 记录 Snapdragon 778G 4G 的 CPU 调频分组、NEON 扩展、系统版本和 Adreno 642L OpenCL 驱动。
- [Android 测试机 Xiaomi 15](hardware/ANDROID_XIAOMI_15.md) 记录骁龙 8 至尊版的 Oryon CPU 拓扑、I8MM/BF16、系统版本和 Adreno 830 OpenCL 3.0 驱动。
- [Android 测试机理论性能对照（本机 HTML）](web/android-test-device-performance.html) 对照小米 15 和华为 nova 11 的 CPU 单核与全核、GPU 算力和 DRAM 带宽。
- [NVIDIA GPU Family / Chip / SM / CUDA 速查表](hardware/NVIDIA_GPU_FAMILY.md) 汇总 GPU 芯片、计算能力、CUDA 原生目标和 Tensor Core 代际。

## 性能与后续工作

- [双 CUDA 发布与 JIT 验证](performance/RELEASE_JIT.md)：0.52.1 发布身份、实际加载模块、数学对照、冷/热 JIT 计时及旧 GPU/驱动的未测边界。

- [本地群阶与点阶分析研究草稿](development/LOCAL_GROUP_ORDER_DRAFT.md)：GP 职责、算法取舍、独立模块数据集验收与主程序回退接入；[HTML 结果](web/cpu-group-order-validation-20261023.html)。

- [主流程重构验收](performance/MAIN_FLOW_QUALIFICATION.md)：0.45.24本机local、完整位宽、非GPU正文零CU、实际恢复/交接与8个代表样例的配对性能范围。

- [GKL family (iv) 曲线实验](performance/ECM_FRIENDLY_IV.md)：有理挠群、约 420 万组独立群阶/点阶、条件 D_eff、GMP NAF 及 GPU Stage2 因子接续与性能边界。
- [Stage1 性能](performance/STAGE1.md)：GPU Edwards细分实例与Montgomery三曲线族同exe成本、冻结初始基准、NAF窗口/倍点图表、PRAC投影和资源约束。
- [少曲线全宽 NTT Stage1](performance/STAGE1_MERSENNE_NTT.md)：CUDA Stage1 NTT 选型、GPU1 全宽梅森数基准、末点与因子验证，以及 CGBN 延迟和吞吐对照。
- [Edwards Stage1 NTT uses](performance/tune_NTt_uses.md) 记录加权 NTT 内核配方、默认分派和适用长度。
- [GPU NTT Stage1 Edwards1 优化草稿](development/GPU_EDWARDS_STAGE1_NTT_WIDTH_BATCH_DRAFT.md) 记录 1048576 位扩宽验收、双卡二次幂与 radix-5／PFA 对照，以及纳入 NAF 字典的后续批量调优计划。
- [CGBN专用平方](performance/CGBN_SQUARE.md)：共享分块原语、装配／REDC融合、4060 Laptop算子吞吐及Mont0／Edwards真实Stage1对照、GMP与点核NCU；默认保持原CGBN。数学和CGBN源码依据见[专用平方资料](reference/CGBN_SQUARE.md)。
- [整数NTT／CGBN交叉点](performance/CGBN_NTT_MULTIPLY.md)：4K～128K完整乘积／普通模乘、单整数和批量吞吐、Graph、指令／local访问及适用范围；不改变生产点算术。
- [Stage2 性能](performance/STAGE2.md)：小B2自动点后端、大B2固定归约对照、布局及阶段占比；Prime95与Montgomery参考。
- [P−1 Stage2 性能](performance/PM1_STAGE2.md)：521–500K 位 × 4 档 $B_2$ 的 GWNUM RLP-Chirp 与 Prime95 31.7 b01 同端点对照及双向存档互通实测。
- [Stage2大B2矩阵](performance/STAGE2_LARGE_B2.md)：13位宽普通/承载、固定几何S4缓存资格、NTT打包与显存拐点、准备阶段及默认保护。
- [Stage2 位宽增长与优化](performance/STAGE2_BIT_SCALING.md)：26格主矩阵及固定D控制的经验指数、各阶段占比、NTT与平方工作量、宽位点核资源；[复杂度推导](reference/ECM_STAGE2_BIT_COMPLEXITY.md)和[离线图表](web/stage2-bit-complexity-20261101.html)。
- [普通S4归约性能](performance/STAGE2_S4_REDUCTION.md)：高位宽长除法的warp协作、GMP资格、NCU、固定D整曲线对照及默认保护。
- [Stage2 精确输入与 Prime95 / CPU 参考](performance/EDWARDS_STAGE2.md)：13 个精确余因子、两档实际 B2、Prime95 两曲线族全范围和保留的 libecm 样本。
- [CPU GW 多项式 Stage2](performance/CPU_GWPOLY_STAGE2.md)：4 GHz、相同精确输入的 Prime95 对照、1/4 线程实测和进程内存。
- [CPU Stage2 实现与优化计划](development/CPU_STAGE2_IMPLEMENTATION_PLAN.md)涵盖 Edwards save 续算、本地 GWNUM DLL、Prime95 对照、Montgomery 接入和后续自研。
- [Tensor NTT 性能](performance/NTT_TENSOR.md)：精确Tensor64/40/N96r64、长度/batch、同卡CUDA/Tensor并发及硬件计数器。
- [短NTT Graph性能](performance/NTT_GRAPH.md)：缓存生命周期、固定D完整曲线、batch吞吐及管理员Nsight分析。
- [NTT outer 性能](performance/NTT_OUTER.md)：自动 radix 表、中段 M6 候选、精确门禁和固定 D 对照。
- [Stage2 主机等待](performance/STAGE2_HOST_WAIT.md)：FIFO 回收、可选低 CPU 模式、固定 D 的耗时与 CPU 对照。
- [Stage2 准备与同步](performance/STAGE2_PREPARATION.md)：CPU范围、GPU空隙、拷贝与等待、pack/补零融合；固定D短尾／宽位链长实验、点核并行度及访存瓶颈。
- [Stage2 G树布局](performance/STAGE2_GTREE_LAYOUT.md)：固定D/P的NTT长度、收益与回退、算术检查及当前自动资格；[实验草稿](development/STAGE2_GTREE_LAYOUT_DRAFT.md)保留实施与失败证据说明。
- [Stage2 CPU尾部成本](performance/STAGE2_CPU_TAIL.md)：CUDA归一化、少量GCD、块乘积的CPU/GPU对照，完整曲线占比及收益上限。
- [OpenCL Stage2性能](performance/OPENCL_STAGE2.md)：13位宽普通／承载与CUDA快速矩阵、0.54.4默认宽位反馈、显式巨步递推的固定D及固定提交对照、阶段成本和未覆盖范围。
- [算法参考](reference/ECM_ALGORITHMS.md)：论文、Prime95、PrMers 和开源 NTT 的适配要点。
- [固定数学与第三方源码资料](reference/README.md)：保留完整推导、引用代码、伪代码及研究条件，独立于本仓库实现状态。
- [ECM 有理曲线与梅森专用参数化研究](reference/ECM_MERSENNE_PARAMETERIZATION.md)汇总曲线与起点构造、命中率对照、适用边界和研究优先级。
- [低成本 ECM 曲线研究](reference/ECM_LOW_COST_CURVES.md)包含 [PARAM3 点公式和计算成本](reference/ECM_LOW_COST_CURVES.md#param3-点公式和计算成本)、AM 基线和二次扭转曲线的实验对照。
- [ECM Stage 2 的 Brent–Suyama 扩展研究报告](reference/ECM_STAGE2_BRENT_SUYAMA.md)比较中途 GCD、幂和 Dickson 扩展与扩大线性区间的覆盖、计时和开发价值。
- [TODO](TODO.md)：尚未完成或需要重新验证的工作。

1094项共享D候选表和跨NTT区间tune已接入源码，当前规则见 [Auto B2 / tune](architecture/AUTO_B2.md)。冻结实验、有限预算查询、379419项参考枚举及未完成边界见 [D候选表草稿](development/STAGE2_D_CATALOG_DRAFT.md)。

候选是否可继续精简、几何包络的局限，以及按P比例跨步与跨区间持续探索，见 [D候选压缩与搜索研究草稿](development/STAGE2_D_SEARCH_DRAFT.md)。0.39.0源码已接入有界搜索，当前验证范围与尚待完成的性能验收见草稿；运行规则以Auto B2 / tune为准。

CUDA 目录与模块重构的冻结实施记录和验证证据见 [CUDA 结构重构草稿](development/GPU_CUDA_STRUCTURE_REFACTOR_DRAFT.md)；当前模块职责以 Stage1/Stage2 架构说明、构建规则以构建与发布说明为准。

## 文档写法

**先说结论，再给条件和证据。** 新建或更新页面时，用短段落说明读者能做什么，用表格对照适用条件，把复现细节放在后面。

- **通用优化**写明适用的后端和计算阶段。
- **有条件的优化**列出真正影响选择的参数、阈值、例外和回退。实测位宽与代码中的硬性限制分开写。
- **性能结果**写清基线、样本和计时范围，同时报告变慢或尚未验证的场景。保留设备、功耗、版本和证据位置。

## 数据位置

原始运行日志、保存点、剖析和冻结证据在 `data/experiments/` 或工具指定的 `data/` 子目录。Stage1 NTT 全位宽矩阵的完整原始数据长期归档在 `data/stage1/`，应从定期实验数据清理中排除。统计结果在 `data/benchmarks/`，图表在 `data/figures/`。这些目录不提交 Git，链接到本机证据的页面不能代替原始证据分发。复用脚本保留在 `tools/`，可按其说明重新生成结果。

Stage1 矩阵按项目、设备和版本命名，对比图入口集中在 `tools/bench/stage1/`。 [命名规则与数据来源](performance/STAGE1.md#主图对照系列的数据来源)

原论文、译述与论文分析保留在 `docs/paper/`；外部源码与上游工程资料在 `.refactor/`。项目的文档维护规则见根目录 [AGENTS.md](../AGENTS.md)。

- 中等位数整数 GPU 加乘论文：[中文译文](paper/GPU%20Implementations%20for%20Midsize%20Integer%20Addition%20and%20Multiplication_中文译文.md)与[技术分析](paper/GPU%20Implementations%20for%20Midsize%20Integer%20Addition%20and%20Multiplication_技术分析.md)。分析包含扫描边界、单素域 FFT 精确恢复条件、A100 性能表的比较范围及 ECM-ELF 适配边界。

- [CUDA Stage1 统一架构实施草稿](development/CUDA_STAGE1_UNIFICATION_DRAFT.md)：获批方案、分阶段状态及验收证据。
