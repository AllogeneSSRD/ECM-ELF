# CUDA 多项式 Stage2 管线

## CPU 与 GPU 的共享队列

组合程序的 `launch.cpp` 先从 TOML 快照 [选择执行设备](CONFIGURATION.md)，再调用 CPU 或 GPU 参数解析器。共享的 `src/application/stage2/queue.cpp` 负责 worktodo 选行、save 校验、任务锁、整曲线检查点的载入与迁移、结果封存和推进队列。同目录的 `queue_paths.h` 从同一份 TOML 投影路径。GPU 程序的 `src/application/stage2/task.cpp` 提供调优、计划预览与子进程执行。CPU worker 在进程内串行领取曲线，使用自己的线程预算和 GWNUM/libecm。两个执行器将验证过的数学结果交给同一个提交入口。换后端流程和支持范围见 [CPU Stage2](../usage/EDWARDS_CPU_STAGE2.md#worktodo停止与跨后端续算)。

## CUDA 模块边界

`src/cuda/stage2/` 是生产 Stage2 的普通 C++ 主机模块，私有头声明模块间合同，不包含整段引擎实现。公共入口仍为 `src/common/stage2/gpu_engine.h`。

- [engine.cpp](../../src/cuda/stage2/engine.cpp) 的 `ecm_gpu_stage2_run` 检查输入并分派到 EDS 或多项式路径。文件内的 `run_polynomial_stage2` 负责初始化、relocation 试算与重放、检查收尾和结果。 [batch.cpp](../../src/cuda/stage2/batch.cpp) 的 `run_giant_batches` 执行单次区间的 giant 批循环、fold、下降和因子扫描。
- `plan.cpp` 维护 D 选择、设备/形状/请求/预算查询及计划报告。执行与查询复用 `prepare_stage2_plan`；查询直接使用模数上下文，不进入曲线入口或算术自检。[plan.h](../../src/cuda/stage2/plan.h) 声明计划查询和主机侧结果；纯 giant 坐标分块公式位于 `src/common/stage2/planning/giant_chunk.h`。D 扫描继续使用 `legacy_56_1` 公式；`NTT_D_MODEL` 的解析及禁用原因输出保留，冻结的候选速率表只供实验使用。规划仍在原边界预热实际 NTT 设备策略缓存。
- [EDS 主机流程](../../src/cuda/stage2/eds/pipeline.cpp) 使用同目录的 `device_context` 与 `middle_product`。`coop_dispatch.cpp` 按字数选择 `coop_tier_low.cu`、`coop_tier_mid.cu` 或 `coop_tier_high.cu`，三组设备实例分别编译。
- `context.h` 维护主机上下文与 NTT 计数。`options.cpp` 的 `stage2_env_flag` 只用于非零整数表示启用的开关。默认开启与只允许 0 或 1 的读法各自保留。
- `points.cpp` 维护 baby/giant 生成、分段与分组逆、单位性恢复及 baby 复用缓存。`tree.cpp` 维护 F/G 树布局、实际次数、空位、根选择和子节点释放。
- `product.cpp` 维护普通/批量多项式乘法、输入打包、输出窗口、驻留输入合同与 NTT/S4 计数；不负责树遍历或 GCD。有限的打包启动帮助函数在 `pack_launch.h`，位索引在 `src/cuda/stage2/device/pack_index.cuh`。`remainder.cpp` 维护 Newton 逆、fold、scaled root/frontier 和下降。
- `s4.cpp` 准备模数/shape 并执行归约 hook；`checks.cpp` 维护必需自检、GMP 抽样、异步快照、carry/归约检查及排空。`factors.cpp` 负责块积读回和目标 N 上的真因子记录。
- `resources.cpp` 实现点、S4、fold/frontier owner 的分配、租约、事件和析构方法；类字段、默认值和接口分别声明在所属模块头中。`context.cpp` 提供共享编码与整数帮助函数。`options.cpp` 在一个翻译单元中先设置生产默认值，再按固定次序构造环境快照及共享状态，保持原来的解析时机。
- `host_wait.cpp` 封装平台休眠资源；`host_wait.h` 统一完成等待和读回前等待，`host_wait_policy.h` 定义可独立验证的有界退避。
- `diagnostics.cpp` 保留可选夹具、GMP 参考、转储、故障注入和崩溃报告；这些诊断仍由现有开关触发。`tune.cpp` 使用生产 NTT 运行时执行校准。

诊断 TODO：`NTT_BABY_DEVICE_TEST` 自建模数的夹具在 M127 的活动梅森点上下文中会报 affine GMP mismatch，通用8193位输入下通过；修复前需核对并验证设备点模数状态的刷新及恢复。正常曲线与必需算术自检不依赖该合成夹具。

主要计算依赖为 engine/batch → points、tree、remainder、factors，tree/remainder → product → NTT/S4 → 中立启动接口。底层模块不包含 `engine.h`，计划模块不依赖曲线执行。资源实现依赖所属 owner 的声明及检查排空接口。可选检查通过有限的 GMP 参考函数调用诊断模块；诊断夹具可调用被测模块，但不能选择或接管生产流程。S4 自检与异步检查通过明确接口复用实际归约和 shape。

`S4ResidentOwner` 持有独立分配，`S4DeviceBatch` 显式携带 owner、范围和元数据，fold/frontier 只借用合同允许的存储。pinned 输入/输出槽及快照事件仍使用原有等待和释放顺序；资源拆分不增加同步。每个成功结果及 relocation 决策前排空检查，reducer 析构时先排空依赖 shape/N 的快照，再释放 shape、设备/主机缓冲和事件。

`src/cuda/stage2/device/arithmetic_kernels.cu` 维护点与系数算术的显式实例清单。[point.cuh](../../src/cuda/stage2/device/point.cuh) 集中点运算、梅森归约和专用平方，`giant_chain.cuh` 处理相邻 seed 和 chain，`baby_giant.cuh` 处理 baby 归一化，`s4_reduce.cuh` 处理系数归约，`pack.cuh` 处理输入打包，`coefficient_ops.cuh` 与 `plain_scale.cuh` 处理系数搬运和缩放；不使用 RDC。

可选协作 giant 链由 `point_coop_kernels.cu` 独立实例化，host 启动接口位于 `src/cuda/stage2/launch.h`。可选 baby ladder 由 `point_coop_ladder_kernels.cu` 实例化，经 `point_coop_ladder_launch.h` 接入。两者共享 `point_coop_field.cuh` 的 CGBN 适配、Montgomery radix 与规范余数合同。[point_capacity.h](../../src/common/stage2/point_capacity.h) 定义容量分档，主机规划、设备实例、执行日志与必需自检共用同一规则。[point_backend.h](../../src/common/stage2/point_backend.h) 负责主机端的名称和配置解析。公共 CGBN 入口为 `include/ecm/cuda/cgbn.h`，第三方实现位于 `third_party/cgbn/`。

位宽清单仍由 `src/cuda/dispatch/tiers.def` 统一维护。标量Stage2容量为4/8/16/32/64/128/256个64-bit字，按实际W选择最小可容纳档；循环、Montgomery radix和梅森尾位使用实际W/S。local/dev/release默认聚合标量算术与NTT，协作点核使用独立翻译单元；支持的工具链通过nvcc内部并行优化。生产引擎可显式选择 `KernelLayout=isolated`，由 `tools/build/internal/generate_cuda_modules.py` 从原显式实例、设备定义和薄启动器派生176个独立模块，不改写算术表达式或另建容量表。两种布局通过编译参数和构建profile隔离。

聚合模式沿用各聚合单元的设备常量，不启用隔离宏及主机快照路径，不保证逐容量隔离JIT。隔离备选的每个算术模块持有自己的设备常量；`constants.cpp` 保存按设备区分的主机快照及修订号，更新快照不访问全部设备模块，被调用的薄启动器在修订号/设备变化时才向所属模块上传。NTT的 `module_dispatch.cpp` 只返回选定tile句柄；固定mode3无需广播归约模式。实际按需JIT资格须观察驱动加载模块，构建策略与旧驱动限制见[构建与发布](../usage/BUILD.md#完整发布与按需加载)。

NTT 主机规划、运行时、Graph 和校验位于 `src/cuda/ntt/`，设备变换和 carry 位于 `src/cuda/ntt/device/`，域原语位于 `src/cuda/arithmetic/goldilocks/`。主机持有缓冲、事件、错误检查和计时，设备模块提供薄启动接口；依赖方向为 ECM 编排 → NTT/算术接口 → 设备原语。NTT 不依赖 ECM 树、fold 或 GCD，详见 [NTT 代码入口](NTT.md#代码入口与依据)。

生产源由 `STAGE2_PRODUCTION` 清单选择，其中 `STAGE2_ENGINE` 显式列出18个主机模块。生产闭包拒绝 `tools/bench/`、`test/`、`tools/experiments/` 和 `.refactor/`；编译器发现的间接依赖也受同一检查。

实验实现集中在 `tools/experiments/cuda/`：`stage2_tree/worker.cu` 是开发 wrapper，`main.cu` 是独立树入口，`engine.cuh` 与 `tune.cuh` 维护实验树和校准；该引擎拥有自己的 plain-scale 主机适配，不包含生产 Stage2 私有流程头。`stage2_bsgs/` 保存旧 CGBN BSGS 候选，`ntt_variants/` 保存独立 NTT/carry/outer/cuFFT 候选，`ntt_tensor/` 保存 Tensor 算法候选。它们通过独立源组显式构建，不进入生产目标。baby payload 的纯尺寸公式位于 `src/common/stage2/planning/initial_memory.h`，JSON 转义及纯设备原语仍可共享。

`test/` 保存 GMP oracle、夹具和诊断适配，`tools/bench/` 保存测量入口。探针直接实例化共享算术头，或通过中立接口链接实际生产算术/NTT对象，不包含 `.cu` 或复制算法正文。协作chain探针直接使用`point_coop_chain.cuh`，每个构建固定一种TPI／容量。另一个giant探针的已注册普通chain使用生产对象；旋转候选及160/192字控制组使用独立`giant_variant.cu`。Edwards host-wait通过`src/cuda/stage1/edwards/host_wait.h`和唯一显式测试适配连接实际Stage1运行时。CPU内存模型测试的源码提取仅用于CUDA测试替身，不参与产品构建。

## 输入与表示

输入为完成的 Suyama PARAM0 或 Atkin–Morain Edwards Stage1 点 Q、目标 N、B1/B2、设备及预算。普通模式在 N 上计算；梅森承载实验在 M=2ᵖ−1 上计算，再在 N 上解释单位性、投影、GCD 和因子。S=bit_length(M)，W=⌈S/64⌉。

### Stage1 save 与承载资格

save 提供目标 N、sigma、B1 和归一化 X，不自动推断承载指数。Montgomery 支持 Suyama PARAM0 和 PARAM3。省略 PARAM 时按 0 处理，Z 必须为 1 或省略，X 须在 [0,N) 内。存在校验和时按 [Montgomery 保存格式](../../src/io/montgomery_checksum.h) 核对 B1 × sigma × N × X × (param + 1) 对 4294967291 的余数。

[读取器](../../src/common/stage2/input.cpp)从 PARAM3 的 1 至 2³²−1 范围内的 sigma 直接重建 A24 = sigma × (2³²)⁻¹ mod N。沿用 Stage1 阶梯的退化判定，拒绝模 N 下 A24 为 0、1 或 8A24+1 为 0 的记录。GPU 点生成器接收归一化 X 和显式 A24。PARAM3 使用独立的记录哈希与无因子回执键，内部结果保留 param 和 sigma，发布使用 `GMP-ECM-param3`。必须给出非零 B2，自动 B2 的 PARAM0 吞吐不用于 PARAM3。

Edwards记录要求方法、版本、48LCM标量约定、状态及校验齐全，禁止PARAM字段；格式统一见 [Stage1 Edwards](STAGE1.md#gpu-edwards)。Edwards在目标N上重构曲线，使用 `(A+2)/4=1/(1-d)` 作为统一 baby/giant 点生成常数；Prime95 的 Ad4 是其倒数。该路径直接复用 NTT 多项式计算，不重跑 Stage1。Edwards当前要求显式B2，实验Stage2引擎不消费这种存档。

承载要求 N 为大于 3 的奇数，CUDA 满足 bit_length(N) ≤ p ≤ 65,536，OpenCL 的上限是 16,384。实际验证 N∣2ᵖ−1，显式 `--carrier-exponent p` 不满足条件时报错。p 可以是合数。自动承载成本比较使用 ECM 调优覆盖的宽度。

完整tune可按成本与联合显存比较普通/合法承载，允许配置跨条件复用及宽度/B2估算，详见[Auto B2/tune](AUTO_B2.md)。合法梅森worktodo结合已知因子和save验证后提供承载指数；仅save不猜指数。显式`--carrier-exponent 0`锁定普通模数。N本身为完整梅森数时，默认归约路径仍可使用梅森快速归约。

承载路径直接接入save的仿射X及Z=1，不重跑Stage1、不再次应用可选的12倍标量。逆元、单位性与最终GCD均针对目标N；承载增加的是Stage2算术位宽，合法性并不保证性能更优。依据：[save解析](../../src/common/stage2/input.cpp)、[承载校验](../../src/common/stage2/modulus.h#L28)、[坐标接入](../../src/cuda/stage2/engine.cpp#L103)。

设备点坐标使用 Montgomery 域，NTT digit 在 Goldilocks 域，多项式系数归约后为普通规范整数。不同表示不能直接相乘或判断数学相等。

D 确定 baby 集 J={1≤j≤D/2:gcd(j,D)=1}，P=φ(D)/2。默认 giant 数 I=⌊B2/D⌋+2，分为 G=⌈I/P⌉ 个 G 树批次；可选后缀范围见下文 relocation。补充小素数路径覆盖主树映射不能直接处理的边界。

## 执行步骤

| 步骤 | 工作与结果 | 主要执行位置 |
| --- | --- | --- |
| 1. 读档与规划 | 验证 Q/N/B1/sigma；选择 D，查询 packing 与组件预算 | CPU、设备查询 |
| 2. baby 点 | 求 [j]Q，得到 X/Z；处理不可逆坐标 | GPU 点算术、CPU GCD/逆 |
| 3. baby 归一化 | 设备积树、主机根逆、设备逆传播，生成普通 xⱼ | GPU 为主 |
| 4. F 乘积树 | 叶 X−xⱼ；逐层相乘，保留 F 与下降所需子树 | GPU NTT/S4，主机编排 |
| 5. Newton 逆 | 预计算反转 F 的截断逆 finv，供多次模 F 归约与根准备复用 | GPU 多项式乘法 |
| 6. giant 点块 | 求 [iD]Q；ladder 或相邻 seed+差分 chain；按坐标预算分块 | GPU 为主 |
| 7. giant 归一化/分组 | 精确 16 点段积、单位性分类、分组逆；形成仿射或齐次叶 | GPU、CPU 目标 N 逆/GCD |
| 8. G 乘积树 | 将本批 giant 叶构成 G，多项式根直接交给 fold | GPU NTT/S4 |
| 9. fold | 累计 H←G·H mod F；使用 finv 与长/短乘法，复用驻留临时槽 | GPU；准入失败有主机路径 |
| 10. 缩放与根准备 | 消除齐次缩放 Γ；驻留 H/finv 形成 scaled 下降根 | GPU；回退时 CPU |
| 11. F 树下降 | scaled remainder/middle-product 传播，最终得到 P 个叶值 | GPU NTT/S4、主机元数据 |
| 12. 累积与 GCD | 设备每 64 叶求块积；CPU GCD 提取真因子；relocation 遇到非平凡 GCD 时重放原区间 | GPU 产品、CPU GMP |
| 13. 验证与结果 | 排空算术检查，验证因子；验证结果持久化；可选命名/GP 分解 | CPU 与检查收尾 |

Giant、G 树和 fold 交织运行；阶段墙钟不能视为独立并行任务。每曲线 init 包括 baby 集合枚举、baby/F 树和引擎内 NTT/S4 检查，main 包括 inverse、批循环、下降、GCD 和检查收尾。日志中的 shape 是 baby 集合枚举，已包含在 init 中，不能再次求和。引擎时间为 init+main；Stage1、外层 D 选型、计时前的点模乘／平方／协作及xADD预检和进程启动另计。性能比较使用相同边界，进程墙钟单独记录。

## 点生成与归一化

差分 xADD 使用 6 次模乘，固定差点保证 chain 中的相邻点关系。相邻 seed 可同时得到 [iD]Q 与 [(i+1)D]Q，避免重复计算两个独立 ladder。短块、容量不足或非单位场景仍需保留正确回退。

宽位 Type 20 递推从已经写入 G 树输入的前两点读取 X/Z，直接把新坐标写入同一批的输出槽，只为当前一层 xADD 分配乘积工作区。Prime95 的 GWNUM 多项式路径也复用多项式输出槽作为递推坐标，并用相同缓冲完成归一化交接。[Type 20 点链](../../src/cuda/stage2/device/type20_baby.cu) · [Prime95 的 `mQ_next_array`](../../.refactor/prime95/ecm.cpp#L5367)

标量 seed 和 chain 宽位核在W>128时使用32线程CUDA块，其他宽度仍为64线程。每条顺序chain默认生成64点，可用`giant_chain=32|64|auto`选择；CUDA线程块大小与chain点数是两个独立参数。auto通过完整Stage2重复观察评估seed成本和实际并行效率，规则见[Auto B2/tune](AUTO_B2.md#点块与有限链长身份)。标量chain核位于`src/cuda/stage2/device/giant_chain.cuh`，正式构建记录其依赖与哈希。

`giant_backend=auto|scalar|coop16|coop32`默认coop32。显式auto先使用标量，再按[配对选型规则](AUTO_B2.md#协作点后端选型)学习。协作仅对128<W≤256、长度2…64的chain分派到64线程块的协作核，每整数分别用16／32线程。16保留固定16384-bit容器；32取覆盖实际W的160／192／224／256词容器。承载时W按p计算。设备坐标仍按实际W存储，适配器校正容器radix，输出保留原Montgomery表示；分段逆与G叶接口不变。种子后端独立选择。短尾路由与非单位回退使用下述规则。资格与边界见[协作链性能](../performance/STAGE2_BIT_SCALING.md#11-可选协作giant链)。

`baby_backend=auto|scalar|coop32`独立控制`device_baby_generate`的ladder，默认coop32。显式auto缺乏合格观察时保留标量，通过有限配对学习选择；coop32显式请求协作。32仅对128<W≤256生效，每点32线程、每块64线程，复用上述四档容量；以现有`g_ladder_cap`分段，在同一输出数组生成相同二进制ladder坐标。模数识别使用点上下文的实际算术模数，承载时不能误用较小的GCD目标N；后续归一化与非单位恢复不变。设备baby路径因预算回退时不启用协作ladder。没有新增坐标缓冲、补齐数组或H2D／D2H。

CLI `--baby-backend`／`--giant-backend`覆盖worker TOML；省略对应键时仍可用`NTT_BABY_COOP=0|32`／`NTT_GIANT_COOP=0|16|32`。实际后端进入tune结构身份，不能由ignore environment抹除；规则见[协作点后端选型](AUTO_B2.md#协作点后端选型)。旧cost-profile仍要求两者均为0。启用协作时，必需自检对每种实际TPI各执行一次64乘＋64平方，复用原有四个设备数组。若giant16／baby32同时启用，则分别检查16和32；同为32时只检查一次。每份协作自检新增两次64W词读回，共1024W bytes；输入复用已有设备数据，不增加该自检的输入上传或分配。这不是baby主路径坐标传输。

生产路径的通用 chain 下限为每个点块 32768 点。成对种子在设备生成、G 叶可驻留且坐标预算至少覆盖 32767 点时，65–128 个 64 位字的算术宽度使用 4096 点下限，129–256 字使用 8192 点下限。承载模式按承载模数计算字数。点数低于有效下限时使用逐点梯形。执行器、原生内存规划和 portable tune 共用阈值函数。[递推阈值](../../src/common/stage2/geometry.h)

阈值下调后可直接递推中等长度点块，保持原有分块及 G 树边界。先验证 `[D]Q` 的单位性。遇到非单位基点则用逐点梯形，遇到非单位分组乘积则恢复此前的逻辑 Gamma，再用同一组坐标和分段缓冲区重做点块。这样可以保留旧路线的因子集合和非仿射占位叶。选用协作递推时，分母分段积及其分组积使用相同大小的 CGBN 协作组，结果沿用相同的 Montgomery 基数和校正表。梅森承载按实际基数一次旋转完成模归约。[Giant 组件](MEMORY.md#giant-组件) · [点算术](../../src/cuda/stage2/points.cpp)

`device_gleaf.chunks` 记录实际准备次数，`retry_chunks` 记录重做次数；分组、检查和传输计数包含重做工作，`coord_peak_bytes`/`group_peak_bytes` 仍为各自同时占用峰。数学上的唯一覆盖由 `real_batched_projective` 的 `leaves=gamma_points` 校验，不能从准备次数推导曲线数。

分块求逆以积换取少量主机逆：可逆集合使用前缀/积树传播，遇到非单位先在目标 N 上判定和求 GCD。不能在承载 M 上的单位性替代 N 上的单位性。Gamma 保存使用齐次叶引入的累计缩放，在最终下降前校正。

### 宽位 baby 分母乘积

CUDA 用按实际 64 位字数选择的算术容器处理最宽 65,536 位的模数，Montgomery 的 R 始终为 2^(64W)。需要协作点和协作 S4 的路径按各自已验证的位宽选择，宽位走标量。CUDA 规划依照实际算术位宽选 NTT 形状和显存预算。[算术容量](../../src/cuda/dispatch/tiers.def) · [CUDA 规划](../../src/cuda/stage2/plan.cpp)

`type20_products` 为 16,384 位以上的精确梅森算术请求双素数加权 NTT。Baby 分母树每层按相邻分母配对，复用 Stage 1 的两个 32 位素数、系数界、共享内存变换与 CRT 进位。它独立选择能容纳单个乘积的最短长度。逆变换输出再右旋 64W−p 位，交回已有 Montgomery 域；奇数尾项直接复制。工作区在 baby 预算的剩余额度内分配，并在各层复用。 [Type 20 乘积](../../src/cuda/stage2/device/type20_baby.cu) · [Baby 归一化](../../src/cuda/stage2/points.cpp)

### 宽位 Type 20 梯形点乘

`type20_ladder` 对符合相同单次乘积系数界的梅森模数或承载按点分批。每一位的 xDBL 与 xADD6 分三批提交模乘，中间用共用点算术做模加、模减和减半。减半保存 xADD6 的投影坐标尺度。处理各标量前导位以上的公共轮次时保留 `(Q,[2]Q)`，标量零输出恒等点。每批最多 64 点，并在各位复用 NTT 表和工作区。Baby 输出 Montgomery 域，giant 在写回时转为普通域，用于已有分段积和 GCD 合同。 [CUDA 梯形调度](../../src/cuda/stage2/device/type20_baby.cu) · [Baby 与 giant 分派](../../src/cuda/stage2/points.cpp)

### 尾块乘积与 GCD

下降输出保持每 64 叶一块。启用 `type20_products` 时，合格形状在各块内做配对树和奇数尾项复制。含 (k) 叶的块经过 (k-1) 次 Montgomery 模乘，输出保留串行块积的尺度。GCD 使用存档目标 (N)。块 GCD 为 1 时整块跳过，其余块以块 GCD 作逐叶 GCD 的第二个参数，所得叶因子与直接对 (N) 求 GCD 相同。块 GCD 等于 (N) 时扫描整块叶值。 [块积入口](../../src/cuda/stage2/factors.cpp) · [末尾 GCD](../../src/cuda/stage2/batch.cpp)

### Baby 点分段递推

CUDA 设备 baby 点在 SM89、算术模数至少 31 个 64 位字并且点数为 17280–103680 时尝试分段递推。规划须找到整除 D 的轮筛步长，默认一段最多 32 个格点，种子数至多为独立点数的四分之一。现有 baby 显存上限和空闲显存检查同时计入缓冲、种子和段积。显式 `NTT_BABY_WHEEL=0` 禁用，`=1` 请求候选并保留形状、预算和数学守卫。

将按 $j\bmod w$ 聚类的点以原有 ladder 初始化，用 $[w]Q$ 为差分步长执行 xADD。输出散射回原升序槽位。公共步点、基点和曲线参数在目标环上检查单位性，失败时整表走原 ladder。每段累乘走过的所有 $Z$，包含未输出的格点。非单位段使用原 ladder 重算其全部输出，恢复原投影坐标后才进入原归一化、因子和小素数缓存路径。重放复用种子缓冲。点后端继续使用当前任务选定的标量或协作算术。 [调度和预算](../../src/cuda/stage2/points.cpp) · [完整曲线验证](../performance/STAGE2_PREPARATION.md#固定-dp-完整曲线与启用范围)

### 完整区间点块策略

CUDA完整索引区间为1…I，I=⌊B2/D⌋+2。`giant_tail_balance` 默认false；开启后保持原坐标容量C、I及G树边界，只在末两块能同时走chain时，从倒数第二块借出整P点。设短尾r=I mod C、有效chain门槛T，借出m=P⌈(T−r)/P⌉，末两块成为C−m、r+m；两者均须在[T,C]内。没有短尾、强制ladder、驻留资格不足或无法借块时保留原划分。未实际借块时，原生计划和新tune观察的tail身份归一为0，保持原成本先验与允许的路由缓存，执行器不因请求开关单独增加同步或命中重放。结果中giant_tail_balance_requested记录许可，giant_tail_balance记录实际借块。压缩调度、工作量和内存生命周期共用 [giant_schedule.h](../../src/common/stage2/giant_schedule.h)，最多三个重复区间，不随巨大B2展开点表。

`b2_round_chain` 在算术位宽至多 16,384 位的 CUDA 完整区间默认开启。更宽的任务、relocation 和显式 ECM 标定默认采用固定 B2。启用凑整时，在选定D后将I补到最小的P整数倍，再使末点块达到T；不补满整个坐标块。实际边界取 max(请求B2,(I′−2)D)，日志 `stage2_bounds` 记录两者，结果与覆盖记录使用实际B2。凑整前后均检查原生显存准入，并受Auto B2上限约束；溢出或无法形成chain块时报错。该开关仅支持完整区间，不能与relocation或正式ECM校准同时开启。B2改变后，G树/fold数可以增加，不能把凑整时间当作相同覆盖量的纯算法对照。

新点策略遇到非单位[D]Q或分组乘积时复用原坐标回退；整段探测遇到因子或非单位时，在发布前关闭平衡、恢复64链并重做原完整区间。已有非单位baby点直接执行原策略。必需算术检查排空后才能发布NF或重放结果。发生point策略重放的时间不进入普通tune观察；point_policy_replayed单独记录该情况。当前重放的完整联合工作区预算仍待扩展，所以尾块平衡保持默认关闭。这里的恢复只覆盖当前策略，不是checkpoint。

## 多项式与 scaled 下降

F(X)=∏ⱼ(X−xⱼ)。giant 叶为齐次形式 ZᵢX−Xᵢ，或等价的已归一化叶；累计 H 与相关缩放共同保持数学结果。G 树非满尾批按真实次数构建，不能用填满后的次数估计所有 NTT。

驻留 G 根树可使用分块空位布局：底部保留密集的二次幂叶块，将最多128个块分散在上层完整树的槽位中，减少非二次幂次数导致的高层输入不平衡。自动选择由 [giant_tree.h](../../src/common/stage2/giant_tree.h) 的 `select_groot_layout` 统一用于执行器、请求规划及调优工作量：保留 W>128 且至少4个完整G批次的宽位资格；其他位宽须同时满足至少4个完整G批次、P非二次幂、根NTT长度下降、完整G树的NTT工作代理减少至少10%、输出系数工作量增幅不超过10%。W按实际算术位宽计算，梅森承载时使用承载指数。未满足条件时保留左侧连续布局；合格实测及显式覆盖的优先级见[布局选型](AUTO_B2.md#g树布局身份与自动选择)。debug日志 `groot_layout` 记录实际选择。

CUDA 固定参数实验可用 `--groot-layout 0|1` 覆盖布局。比较时固定 D 和 B2，关闭自动选型、校准和采样，并隔离已有 tune 数据。窄位宽的NTT长度下降形状已有局部收益，也存在回退，不能全局启用；条件与数据见[G树性能](../performance/STAGE2_GTREE_LAYOUT.md)。

真实叶数组保持原密集顺序，空位代表次数为 0 的常数 1；没有新增 giant 点或根。F 树及其有序下降保持原布局，主机树回退仍产生相同根。布局、压缩请求分组和 raw 缓冲区容量依据见 [G 树固定资料](../reference/ECM_STAGE2_G_TREE_LAYOUT.md)；请求规划与设备每层排序使用同一形状合同。

驻留 G 树在同一曲线的 giant 循环内复用偏移暂存，循环结束时释放。至少四个满批且整棵树的设备偏移表不超过 1 MiB 时，同形状树复用各层乘积分组、单子节点直传区间及已上传的偏移。输入叶数、初始前沿、系数宽度及布局共同确定缓存身份。低位宽高重复率的已有准入继续生效。其余树按层更新暂存。[驻留 G 树](../../src/cuda/stage2/tree.cpp#L358) · [批循环](../../src/cuda/stage2/batch.cpp)

首个驻留 G 根写入 H，后续单轴折叠可从 G 树的 raw 前沿读取当批根。默认流先读取根，再复用树缓冲。规约时从乘积 T 的高段及反序商的现有位置反向 pack，由 S4 先读完输入再写回复用中的商槽。显式缓存 F 频谱时继续用已缓存的乘数路径。双轴折叠及要求核对交接比特的诊断仍经 owner 交接。[设备折叠](../../src/cuda/stage2/remainder.cpp) · [S4 gather](../../src/cuda/stage2/product.cpp) · [GWNUM polyGaux/polyGH](../../.refactor/prime95/ecm.cpp#L9432)

单轴驻留折叠可以试用 `NTT_STAGE2_FOLD_WINDOW=1`。计算反序商时先将 T 的高段打包，再用反序商覆盖这段空间。低段乘积只读取 F 的前 P 项，因为 `F[P]·X^P` 无法影响低于 P 次的系数。S4 按实际操作数总长度为线性卷积保留足够补零，归约只取低 P 项，并直接从归约输出减得 H。若创建 owner 时 H 折叠已经确定走单轴，结果平面只需保留最大 T 的 `2P+1` 个系数，省出 `P+1` 个系数槽。下降迭代的兄弟系数优先放在当前前沿之后，空间不足时放在较大平面的前 P 项之后，和该平面将写入的前沿区间相隔。请求审计、显式 F 频谱缓存及已准入的双轴折叠继续使用原 owner 布局及折叠路径。[设备折叠和下降](../../src/cuda/stage2/remainder.cpp) · [低段输出和求差](../../src/cuda/stage2/product.cpp) · [GWNUM 高段乘积和低段乘加](../../.refactor/prime95/ecm.cpp#L9571)

G 树不会为了填满 P 而扩大已经选定的 B2。若显式比较完整覆盖边界，先取 `I=floor(B2/D)+2`、`G=ceil(I/P)`，最小扩展值为 `B2'=max(B2,(G*P-2)*D)`；这是增加实际覆盖范围，须以新 B2 运行并报告。非满 G 的空位不能作为已经完成的曲线工作量。

多 G 批次复用 F 和反转逆，不逐批重建。scaled 下降采用反转/截断/middle product 的等价表达，将原余式链传播到各子树；非空子节点使用实际 operand 长度，空节点复制或补零。归一化后的叶投影与直接 Horner/CPU 参考一致是正确性门禁。

## 可选 relocation

`relocation=1` 或 `--relocation 1` 启用保守后缀算法，默认0，CLI 覆盖 TOML。Edwards 和 PARAM0 共用该路径。设原 giant 终点 I=⌊B2/D⌋+2，m 为不整除 D 的最小素数，A=max(1,⌊I/m⌋)；试算仅生成 i=A,…,I，共 I−A+1 点。原 B1/B2、baby 集、补充小素数路径和终端 guard 覆盖保持不变。证明与 GCD=N 反例见 [relocation 固定资料](../reference/ECM_STAGE2_RELOCATION.md)。

试算经过既有算术检查排空后，只有没有命中且目标 N 上没有非单位时才允许完成 NF。任何真因子、gcd=N、giant/分组/分段求逆非单位都令试算失效：丢弃其因子结果，重放 i=1,…,I，以原算法结果发布。baby 初始化已发现非单位时直接执行原区间，不先做后缀。F 树与 baby 初始化复用；原区间的 inverse、giant/G/fold、下降及 GCD 重新执行。不同区间的叶指纹通常不同，验收比较各自独立参考；重放完成叶必须匹配原算法。原算法只接收真因子块，gcd=N 本身不会发布成因子。

relocation 的点块末尾不足差分 chain 下限时，在容量允许且两个末块都达到有效下限的条件下，从前一块借取整数个 P 点；点数和点块数不变，局部多项式批次与 giant 绝对索引分别计算。无法满足条件时保留既有 ladder 回退。例如 I=149940、D=180180、m=17，后缀141121点；容量69120、chain 下限8192时分成69120/51840/20161。

选 D、Auto B2 和内存准入继续按原完整区间建模，以保留重放条件。计划输出的 `relocation_estimate_scope=original_replay_range` 明确这个范围；时间预测并非后缀专用成本模型。启用时不做旧 ECM 短标定、不写入旧 ECM 性能样本；完整 ECM tune 显式拒绝，纯 NTT 校准仍可使用。现有实时分配和算术检查继续生效。

内部结果记录 `relocation`、`relocation_replayed`、最终 `giant_first/last/points`、试算 `relocation_points/prime` 和 `relocation_probe_seconds/replay_seconds`。后两者是 main 内的子区间，不能再加到完整耗时。重放后的最终 giant 指标为原区间；NTT 次数包含实际试算和重放。提交文件继续报告原 B1/B2，不发布中间 probe 结果。冻结实测与复现入口见 [relocation 草稿](../development/GPU_STAGE2_RELOCATION_DRAFT.md)。

## 工作量

本节 I 表示单次 pass 的实际 giant 点数：默认取 ⌊B2/D⌋+2，relocation 后缀取 ⌊B2/D⌋+3−A，G=⌈I/P⌉。命中时另加原区间 pass，共用的 baby/F 初始化只计一次。

设 Mpoly(a,b,S) 表示一次系数模 M 的多项式乘法成本。完整 F 树有 P−1 次非空逻辑乘法，G 树总计 I−G 次；这不是 kernel launch 数，多个同形乘法可合并成 batch。

每个树层 h=1,2,4…，满配对数 q=⌊P/(2h)⌋，余数 r=P mod 2h；有 q 个 (h+1,h+1) operand 乘法，若 r>h 再有一个 (r−h+1,h+1) 尾乘法。0<r≤h 时复制，不执行 NTT。真实工作应累加每个形状的 Mpoly，而非只用 P log P。

一般近似：F/下降为 O(Mpoly(P) log P)，所有 G 树为 O(G·Mpoly(P) log P)，fold 为 O((G−1)·Mpoly(P))；giant 为 O(I·W²) 的点算术主项，加 seed 与求逆。每次 NTT 的域运算为 O(L log L)，设备系数归约另计。

## 数据与检查

驻留 G-root、fold、scaled root/frontier 减少主机往返，但 F 子树上传、元数据、最终 P·W 字叶读回及 CPU GCD 仍存在。输入源分别为 host、tree_raw、fold_owner、frontier_owner，借用存储不新计 owner。

必需自检、carry 精确性、系数 GMP 抽样、proper divisor 验证和检查排空属于计算合同；factor-only 只省可选命名。性能测量与额外逐节点/台账诊断分开，不能把诊断曲线当作普通速度样本。

块乘积GCD大于1时检查块内叶，包含块GCD=N的情形；不同叶可能分离出不同真因子。GCD=1才可直接跳过整个块。若某个叶自己的GCD=N，它不直接成为可发布因子；更细的单叶碰撞分离仍属于后续工作。

完整叶比较使用目标环：承载计算先将叶 v 投影为 v mod N，再与普通模数或其他点生成路线比较。Γ 的逆元只需满足目标 N 上的合同，不同投影坐标可产生不同的 M 代表元；原始 M 叶指纹适合检查同一路线的重复一致性。承载正确性仍须独立核对目标环完整叶、点生成、分段/分组与缩放，因子集合或最终 GCD 相同不能替代这些检查。

## 主机等待与提交回收

S4 每个 shape 保留 8 对 GPU 计时事件。按提交顺序查询并回收已完成事件；最旧事件尚未完成时停止查询其后的事件。满环时只等待、累计并释放最旧一槽，保留其他在途工作。收尾仍完整排空，每对事件只累计一次。`NTT_S4_TIMING_FIFO=0` 供同二进制对照恢复满环全排空；生产默认 1。`ring_waits` 记录满环次数，回收粒度改变后不能仅用次数比较等待成本。

`low_cpu_wait` 默认 false，命令行 `--low-cpu-wait 0|1` 可覆盖；配置支持 `[stage2]` 及 `[workers.N.stage2]`。显式开启选择 CUDA 设备阻塞调度（`NTT_CUDA_WAIT_MODE=4`）及事件退避等待（`NTT_HOST_EVENT_WAIT=1`），同步读回保留原生路径（`NTT_HOST_READBACK_WAIT=0`）。显式关闭选择自动调度0及原事件等待。父进程通过环境传给曲线及 ECM tune 子进程；未显式设置时保留专家环境覆盖。事件与读回前等待的环境开关均接受严格0/1，默认0。配置语法和优先级见 [TOML参考](../ECM_TOML_REFERENCE.zh-CN.md#stage2_low_cpu_wait)。

事件退避策略先查询完成事件，已完成直接走原同步边界；只有 NotReady 进入休眠重试，其他 CUDA 错误立即返回。请求休眠按 32、64、128、256 µs 退避并封顶。Windows 使用每线程私有高精度 waitable timer，不更改全局定时器分辨率；创建或使用失败则退回原生 CUDA 等待。请求时长不是唤醒延迟保证，系统抖动可能增加完整耗时，因此该模式保留为可选项。

既有阻塞 D2H 的计算等待也可能消耗 CPU。独立的 `NTT_HOST_READBACK_WAIT=1` 实验让选中的生产点生成、树、fold/下降及 NTT 读回在原读回前检查默认 stream：若尚有工作，记录可复用完成事件并按上述策略等待，之后仍执行原 cudaMemcpy。NTT 只调用可选、每线程的读回前回调，不依赖 Stage2 私有模块；引擎用作用域对象安装并恢复该回调。已有 pinned 双缓冲继续等待对应旧槽，不改成等待默认流最后一项。没有新增 GPU 数据数组、分块或 stream，也没有将等待插入 Graph capture。

事件记录位置、GPU算术、自检、carry、GMP样本选择和最终排空保持原合同。预测与休眠不授权提前消费数据或复用缓冲；检查失败不能发布成功。必需自检中的设备同步、未接入的分配/释放及驱动内部背压仍可能消耗 CPU，低 CPU 模式不承诺进程完全休眠。新增元数据为每个 S4 shape 的 9 个 64-bit 提交序号，以及每线程计数器、一个主机定时器和至多一个完成事件；没有新增传输数据量；事件及驱动内部资源未单独测量容量。

调试日志 `stage2_host_wait_stats` 记录调用、立即完成、待完成、查询、休眠、请求休眠总量、回退次数及各类等待墙钟。墙钟与正常阶段计时嵌套，不能再次相加；它也不是 CPU 时间，不能把 requested_sleep_us 当作实际休眠。NTT 独立 tune 的设备事件计时保持原入口，完整 ECM tune/正常观察将上述四个 NTT 环境开关记录为条件；旧严格 cprof 均要求 0。具体性能与覆盖范围见 [主机等待验证](../performance/STAGE2_HOST_WAIT.md)。

代码入口：[等待策略](../../src/cuda/stage2/host_wait_policy.h)、[完成与读回等待](../../src/cuda/stage2/host_wait.h)、[平台定时器](../../src/cuda/stage2/host_wait.cpp)、[S4计时槽](../../src/cuda/stage2/s4.cpp)、[NTT读回接口](../../src/cuda/ntt/runtime.h)。第三方原理见 [GPUOWL / PRPLL队列](../reference/GPUOWL_OPENCL_QUEUE.md)。

## 当前规划边界

`request_program`预测满次数驻留fold的乘法顺序、形状、来源和树租约。初始化/NTT/S4/owner/giant按同一时间线计算条件峰和free需求，host fold/frontier可使用受限arena的保守上界。驱动以tune实测或估算选择D及合法承载；单G、baby预算回退、诊断及全部分配失败不在统一保证中。引擎保留实时检查，详见[内存](MEMORY.md)与[Auto B2/tune](AUTO_B2.md)。

## 双目标阶段调度

Windows CUDA 父任务用同一进程接口驱动一个或两个 GPU 槽，每个 worker 使用独立 CUDA 上下文。队列预读默认允许单槽和仅报告因子的双槽用到 4096 bit 算术位宽，保留因子归因的双槽用到 2048 bit。预读多保留一个进程，用于准备下一条或让上一条完成发布。准备只做主机工作，包括核对 save 记录、计算保存点 GCD、读取 tune。父进程登记预约并发放 GPU 许可，双槽补位时重查显存。worker 取得许可后按记录号复核保存点及其数学校验值。GPU 完成信号与进度提交分开，曲线结果写入 checkpoint 后才推进持久完成前缀。运行时调优的下一条读取最新已验证观测。观测晚于同形状的磁盘汇总时才临时纳入选型。预读的 tune 文件发生替换时重新读取。

设备按 UUID 使用 Windows 命名互斥对象限制同一 GPU 上由程序管理的双槽队列数。阶段锁和工作区租约也用命名互斥对象，由 Windows 内核维护。队列归属和持久结果发布使用文件锁。标准双槽准入核对两份曲线工作区规划，给每份增加 256 MiB 或估算峰值的 12.5%（取较大值），另保留 256 MiB 设备余量。队列矩阵的 `required_free_bytes` 记录窗口开始时所需的空闲字节数，包含这些余量。空闲量以 CUDA 查询为基础，NVML 可用时按 PCI 地址匹配设备并取两个读数的较小值。实际分配由各曲线引擎验证。

双槽启用 baby、giant、G 树/fold 和下降的共享阶段互斥，掩码为 57。驻留下降结束后，块积直接读取密集设备叶值，输出写入另一块前沿缓冲。主机叶值读回用于核对和定位因子。主机下降继续使用上传路径。预读启用、路线固定、因子仅报告且采用默认点策略时，已读回块积和校验数据的 worker 释放大缓冲，可在 CPU GCD 和发布之前让出 GPU。可能进行见证命名、点策略重放或 relocation 重放的路径持有许可直至引擎返回。

队列可用 `ECM_STAGE2_QUEUE_PHASE_MASK` 覆盖阶段互斥，范围为 0–127。专家实验也可让两个独立 worker 通过相同的 `ECM_STAGE2_PHASE_GATE=<mask>:<group>` 共用一个组名。掩码位值为 baby 1、F 树 2、求逆 4、giant 8、G 树/fold 16、下降 32、GCD 64。掩码 0 允许两个 CUDA 上下文的所有阶段交错，仍受队列显存准入和工作区租约限制。双槽的学习数据写入独立的 `[stage2_parallel]` 矩阵，按掩码匹配。既有单曲线性能行继续服务 D/P、承载和点核选型。

运行时仍在试选算术路线时先串行。自动准入沿用已选中的实测路线，要求单曲线已有 3 次合格观察，受用户设定的观察上限和最低重复数约束。显式固定 D 并关闭单曲线学习时可以直接做队列对照。队列矩阵按实际目标、B1/B2、D、承载、完整路线、设备条件、窗口条数、槽数和阶段掩码匹配。直接读档与持久队列按各自的发布和日志开销分开测量。同条件窗口合并次数、总墙钟均值、中段均值和中段标准差。程序版本与 UTC 时间记录来源。因子命中、恢复跳过、显存导致的串行回退或实际算术路线偏离预期时，该窗口不计入学习。

受控阶段开始前阻塞等待命名互斥锁，完成后记录默认 CUDA stream 的事件，等本进程已提交的设备工作完成才释放锁。默认锁覆盖实际 giant 点块及其非单位回退，G 树及 fold 逐批准入。`ECM_STAGE2_GIANT_GATE=loop` 在掩码同时含 giant 与 G 树/fold 时将交替循环合为一次持锁，仍按原点块生成和消费坐标，保留内部阶段跟踪。未纳入掩码的阶段可继续推进。退出时若 CUDA 围栏失败，当前 worker 返回失败。等待方检测到锁所有者异常退出时也报告失败。

工作区为 auto 且启用双槽调优时，在显存允许的情况下比较两种工作区安排。双工作区预算不足时，直接选用可准入的同 D、实际 B2 和算术路线的 F 树前租约。两种均超预算时，自动 D 还可搜索较小的 D/P。每条路线按自身实际 B2 规划，覆盖至少达到任务请求值。常规比较用串行基线和双槽候选的等长窗口。5 条及以上要求中段吞吐提高至少 3% 且整窗墙钟不增加，2–4 条按整窗吞吐应用 3% 门槛。合格候选按整窗每曲线墙钟择优。

双工作区模式为两个 worker 各保留一份缓冲。默认掩码下两槽在 giant 点块及 G 树/fold 批次之间交接同一阶段锁，一槽的 giant 可以与另一槽未持阶段锁的 F 树、求逆或主机收尾交错。F 树前租约允许另一槽先做引擎准备和 Baby 点。等待工作区前先结束 Baby 的 CUDA 围栏并释放阶段锁。工作区从 F 树持有到引擎释放缓冲，覆盖下降和可能的算术重放。准入为一套完整工作区加一槽的准备/Baby 预算。入口见 [CUDA 双曲线调度](../usage/STAGE2.md#cuda-双曲线调度)。

`ECM_STAGE2_PHASE_TRACE=1` 把阶段起止与准入等待写入调试日志。启用 `NTT_HOST_TRACE=1` 时同一阶段也生成 NVTX 区间。队列调度入口为 [run_curve_queue](../../src/application/stage2/task.cpp)，计算边界见 [阶段围栏](../../src/cuda/stage2/phase_gate.h)，吞吐和显存实测见 [队列预读与工作区交接](../performance/STAGE2.md#队列预读与工作区交接)。

### 并行曲线的计时边界

`stage2_result.seconds`、诊断 JSONL 的 `stage2-engine.seconds` 和 `curve_done.active` 使用同一曲线有效耗时。从曲线规划开始计到校验完成，扣除阶段互斥锁和工作区租约的获取等待，仍计入本曲线 GPU 工作的完成等待。单独记录的 `lock_wait_seconds` 是该区间内扣除的秒数。预读 worker 的 GPU 准入发生在曲线规划之前，阶段进度的 `previous` 和 `elapsed` 也排除这段准入等待。见 [curve_worker](../../src/application/stage2/task.cpp) 和 [阶段锁与工作区租约](../../src/cuda/stage2/phase_gate.h)。

`curve_done.wall`、`queue_s_per_curve` 和 `stage2_full_wall` 保留各自的墙钟口径，用于队列 ETA、吞吐或引擎诊断。GUI 的 s/curve 采用 `curve_done.active`。

## 代码依据

- [生产引擎](../../src/cuda/stage2/engine.cpp)：`run_polynomial_stage2`、relocation 和 [完整计时输出](../../src/cuda/stage2/engine.cpp#L1027)；[批次流程](../../src/cuda/stage2/batch.cpp)：`run_giant_batches`；[规划](../../src/cuda/stage2/plan.cpp)：`prepare_stage2_plan`、`ecm_gpu_stage2_plan`。
- [模数上下文](../../src/common/stage2/modulus.h#L28)：`configure`，目标/承载资格。
- [请求程序](../../src/common/stage2/planning/requests.h#L78)：`request_program`；[F树组](../../src/common/stage2/geometry.h#L147)：`tree_multiply_groups`；[G树布局/分组与选择](../../src/common/stage2/giant_tree.h)：`giant_tree_balanced`、`giant_tree_layout`、`giant_tree_multiply_groups`。
- [点模乘与梅森归约](../../src/cuda/stage2/device/point.cuh)、[NTT](NTT.md)、[内存](MEMORY.md)。
- 固定资料：[多项式数学](../reference/ECM_STAGE2_MATH.md)、[Prime95 Poly](../reference/PRIME95_STAGE2.md)、[PrMers ECM](../reference/PRMERS_ECM.md)。

## 进度与文件机制的接口

[stage2_checkpoint.h](../../include/ecm/io/stage2_checkpoint.h) 定义任务身份、已完成曲线和待发布结果。[stage2_checkpoint.cpp](../../src/io/stage2_checkpoint.cpp) 负责格式校验、原子写入、旧回执导入及 finished 检查。父进程负责接收子进程结果、持久化、发布并推进队列。恢复顺序见 [Stage2 队列进度格式](CHECKPOINT.md#7-stage2-队列进度格式)。

[fingerprint.h](../../include/ecm/platform/fingerprint.h)是 SHA256 的普通 C++ 声明；Windows CNG 的动态库与句柄实现仅在 [fingerprint.cpp](../../src/platform/fingerprint.cpp)。两个模块不依赖 CUDA SDK，构建使用普通主机编译器；实际计算引擎仍保持自己的 CUDA runtime 依赖。

## 主机规划实现

[planning/planning.cpp](../../src/application/stage2/gpu_planning.cpp)独立编译方案选择、校准、测量和 profile 合并；缓存和作用域状态保留在同一编译单元。配置调用方只投影 B2 默认值与控制台预算，规划实现不包含 TOML/完整 Settings 实现头。实际设备选择和显存快照仍使用 CUDA runtime。共享调用类型位于 `src/common/stage2/types.h` 等私有头，不作为外部 API。

[tune_search.h](../../src/common/stage2/planning/tune_search.h) 定义校准候选网格和局部搜索。[tune_portable.h](../../src/common/stage2/planning/tune_portable.h) 管理调优档案的解析和合并，共用的格式与矩阵文本工具位于 [src/common/tune](../../src/common/tune/)。

G树布局由`giant_tree.h::select_groot_layout`统一选择。完整Shape及ECM矩阵记录`groot_balanced`；原生计划、曲线子进程与执行度量必须一致，匹配失败不写入性能行。规划缓存及跨子进程的正/负准入提示按D、算术家族和布局区分；两个布局仍共用本家族的探索与额外时间预算。自动资格、旧行解释及承载优势下的额度收紧见[调优规则](AUTO_B2.md#g树布局身份与自动选择)。

## 父任务与曲线子进程

`src/application/stage2/gpu_driver.cpp` 负责 CLI、配置合并、模式与退出。父任务由共享的 `src/application/stage2/queue.cpp` 管理，依次校验和恢复、持久化 pending、运行曲线、确认 receipt、写入 done 和 seal、复核源行、写入 finished、移除队列行并清理进度。GPU 曲线子进程由 `src/application/stage2/task.cpp` 中的 `curve_worker` 重读 save 并校验身份，然后规划、运行算术、检查因子和持久发布。

GPU 父任务使用 save 的身份、模数和界限做校验及规划。短校准的队列预读只检查存档和模数，用于估计后续任务的位宽覆盖。曲线子进程在确认记录身份后构造 Edwards 参数 $A_{24}$，并在进入设备计算前处理构造期因子和退化。遇到零末点，父任务先检查构造能否得到因子。构造已经发现因子时跳过短校准，否则拒绝零末点。仅规划的入口可独立完成曲线校验。

`src/application/stage2/process.cpp` 管理 Job、管道、进程、停止和 console 投影；Worker/Task 不重复管理这些资源。`src/common/stage2/input.cpp` 集中实际输入校验。父进程从一次 TOML 解析取得启动设置，任务开始时复制有效选项并应用当前行；进程请求传递已解析的发布路径和身份，发布不再读取 TOML。父流程只接受具体路径、队列策略和默认值，不依赖 TOML 的 Settings。私有 Options 属于可执行程序；曲线子进程拥有自己的活跃曲线和引擎状态。

## 曲线进程协议

[curve_process.h](../../include/ecm/stage2/curve_process.h)声明进程请求和同步执行入口。实际协议包含曲线/规划/发布参数、记录位置和 hash、save/日志/结果路径和显示预算。任务和校准共用请求构造。队列在同一父线程轮询各槽管道和进程句柄，校准用同步包装等待同一个进程对象。

输出为退出码（0 成功、3 为不纳入计时的已验证因子、1 失败）、原控制台/日志和可选同步 selection 行回调。回调位于原输出时点、日志写入之前，由任务层验证并接纳 hints；异常按原时点传播。Windows Handle 仅在私有声明中。进程实现可脱离计算引擎、GMP 和 CUDA 独立编译/测试，真实计算仍在独立子进程中完成。
