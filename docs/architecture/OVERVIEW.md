# 架构与术语

## 当前能力与职责

| 模块 | 职责 | 主要入口 |
| --- | --- | --- |
| 阶段命令 | 识别 `stage1` / `stage2` 前缀，定位同目录工作程序，转发 Stage2 参数与退出码 | [主入口](../../src/main.cpp)、[独立程序转发](../../src/application/worker_dispatch.h) |
| Stage1 应用 | 配置合并、输入、模式、依赖组装、展示和退出 | [driver.cpp](../../src/application/stage1/driver.cpp) |
| Stage1 单任务 | 批次寿命、调用执行、逐曲线身份、发布与 seal | [task.cpp](../../src/common/stage1/task.cpp) |
| Stage1 队列 | 领取任务、处理任务状态、finished、源行改写及跨阶段交接 | [queue.cpp](../../src/application/stage1/queue.cpp) |
| CUDA Stage1 | 曲线批处理、CGBN 分档、NTT 点乘与调优 | [NTT](../../src/cuda/stage1/ntt/)、[Montgomery](../../src/cuda/stage1/montgomery/)、[Edwards](../../src/cuda/stage1/edwards/) |
| CPU Stage1 | 曲线点运算、标量乘、曲线批次及检查点 | [Montgomery](../../src/cpu/stage1/montgomery/)、[Edwards](../../src/cpu/stage1/edwards/) |
| CPU 模算术 | 两种曲线共用的 GMP 标量与 AVX512-IFMA 模运算 | [模块职责](STAGE1.md#cpu-模算术与点运算) |
| OpenCL Stage1 | 设备配置、路径注册、动态内核组装 | [Montgomery 引擎](../../src/opencl/stage1/montgomery/engine.cpp)、[Edwards 工作流](../../src/opencl/stage1/edwards/workflow.cpp) |
| Stage2 应用 | 配置、CLI、查询/调优/父任务/子进程模式和退出 | [GPU 入口](../../src/application/stage2/gpu_driver.cpp)、[CPU Edwards 入口](../../src/application/stage2/cpu_driver.cpp) |
| Stage2 任务 | 唯一父任务循环、完整曲线 worker、规划与调优协作 | [task.cpp](../../src/application/stage2/task.cpp)、[planning](../../src/application/stage2/gpu_planning.cpp) |
| 进程适配 | 曲线子进程的启动、pipe、Job、停止与寿命 | [process.cpp](../../src/application/stage2/process.cpp) |
| CUDA Stage2 | 点生成、多项式树、NTT、归约、下降、GCD | [模块职责](STAGE2.md#cuda-模块边界)、[engine.cpp](../../src/cuda/stage2/engine.cpp) |
| OpenCL Stage2 | 原生 OpenCL 点运算、多项式树、NTT 和运行时点计划 | [engine.cpp](../../src/opencl/stage2/engine.cpp) |
| CPU Stage2 | Edwards save 续算，GW 多线程快速多项式或 libecm NTT/plain | [CPU Edwards 入口](../../src/application/stage2/cpu_driver.cpp)、[GW 后端](../../src/cpu/stage2/gwpoly.cpp) |
| GUI | 各前端负责绘制与交互，Controller 编排 Worker，WorkerProc 管理本机进程 | [共享模型](../../src/gui/shared/)、[旧版](../../src/gui/legacy/)、[v2](../../src/gui/v2/)、[v3](../../src/gui/v3/) |
| 工具 | 构建、参考计算、数据集、计时、剖析和图表 | [tools](../../tools/) |

独立 OpenCL 测试、微基准和 ISA 工具分别位于 `test/`、`tools/bench/` 与 `tools/disasm/`。桌面工具和 Android 共用的 manifest 实现在 `tools/bench/`，由各自构建显式链接。生产设备自检归 OpenCL 后端。

生产 Stage2 源码独立于 `tools/experiments/cuda/stage2_tree/` 实验引擎；开发 wrapper 位于该目录的 `worker.cu`。实验树、BSGS、NTT 变体和 Tensor 候选均使用独立源组，生产闭包拒绝实验和测试目录。具体职责及探针接口见 [Stage2 模块边界](STAGE2.md#cuda-模块边界)。

生产 giant chain 核在 `src/cuda/stage2/device/giant_chain.cuh`。G 根树的分块空位布局和压缩请求形状由 `src/common/stage2/giant_tree.h` 定义。两者分别服务点生成和根多项式调度，F 树及其有序下降仍由原布局控制。Stage2 主机流程、算术和 NTT 的依赖方向见 [模块边界](STAGE2.md#cuda-模块边界)。

独立 worker 构建中的 `ecm` 与 `ecm_cuda` 编译同一组 Stage1 驱动、CPU 算术、配置、队列和存档源文件。两者在 `ecm_backend_*` 接口分别接入 OpenCL 与 CUDA，并提供 `stage1` 与 `stage2` 命令。Stage1 由同一程序执行，所选 GPU 后端需要另一套 worker 时按平台转发。Stage2 由同目录的独立程序执行，保存、回执、参数解析、后端选择和 GPU 曲线子进程都由该程序负责。两阶段共用 [整数表达式解析](../../src/io/expression.cpp)和 [worktodo 读写](../../src/io/worktodo.cpp)。队列读取结果区分任务、空队列和 I/O 错误。共用 Stage1 源清单由根 CMake 从 [sources.cmake](../../tools/build/internal/sources.cmake) 读取。

Windows 阶段入口沿用调用者的工作目录、标准输入输出和可继承停止事件，在 Job 中等待 Stage2 worker，并返回其退出码。强停入口会清理该 Job 的进程。Linux 使用 `execv` 将入口进程替换为 Stage2 worker。GUI 通过 PE 导出标记识别支持前缀的已选程序。队列交接和失败恢复由现有工作流处理。 [阶段入口](../../src/main.cpp) · [Windows 进程适配](../../include/ecm/platform/worker_process.h) · [CLI 回归](../../test/application/test_stage_cli.py)

## Windows 本机两阶段 DLL

Windows 发布包与本机构建使用同样的宿主和 DLL 接口。`ecm.exe stage1` 和 `ecm.exe stage2` 在同一可执行文件中提供 CPU 实现。CPU Stage1 的 Montgomery PARAM0 GWNUM 算术以及 CPU Edwards Stage2 的 GWNUM/polymult 从宿主旁的 `gwnum.dll` 取用。CPU Edwards Stage2 的 GMP-ECM 路径与队列由宿主链接。GPU 任务优先加载 `ecm.exe` 同目录的 `ecm_opencl.dll` 或 `ecm_cuda.dll`。同目录缺少所选模块时，兼容 `backends/` 子目录中的同名 DLL。Windows 在模块目录、应用目录和系统目录中解析其依赖。 [宿主适配](../../src/application/module_loader.cpp) · [Windows 发布](../usage/BUILD.md#完整发布与按需加载)

每个 GPU 模块通过[共享导出入口](../../src/application/module_exports.cpp)分别提供 Stage1 ABI v3 和 Stage2 ABI v1。请求校验和可写参数的生命周期由导出入口统一管理。两个阶段保留各自的请求结构、退出码和配置处理。Stage1 宿主根据命令和配置选择模块，将原始参数和启动时的配置快照传给它。模块复用对应后端的生产 Stage1 流程，负责队列、检查点、曲线计算和保存结果。OpenCL 的内核资源位于安装目录的 `resource/opencl/`，Stage1 可用 `--kernel-root` 覆盖。 [Stage1 ABI](../../include/ecm/stage1/module_abi.h) · [构建入口](../usage/BUILD.md#构建入口)

Stage2 宿主解析阶段和后端选择，将冻结的命令参数与 TOML 快照传入模块。各模块从同一套队列驱动源码构建，保留各自的规划和算术入口。曲线子进程由 Job 管理，以 `ecm.exe stage2 --gpu-backend … --curve-worker` 进入父进程指定的模块。GPU 结果以实际模块的 SHA-256 标识计算来源，CUDA 成本档按该模块的二进制指纹核对。 [Stage2 ABI](../../include/ecm/stage2/module_abi.h) · [子进程启动](../../src/application/stage2/process.cpp)

## 目录与依赖

CPU、CUDA、OpenCL 和 XDNA 的实现各归自己的目录。共享曲线、阶段任务和调优格式位于 `src/common/`。公开接口按领域归入 `include/ecm/`，私有协作头、模板、设备实现和 OpenCL 运行资源位于 `src/`。

私有文件按目录内的职责命名，文件与函数用 `snake_case`，类型用 `PascalCase`。同一曲线有多种 CPU 实现时，使用 `scalar_edwards`、`simd_edwards`、`ibdwt_edwards` 等能在独立工具和编译日志中区分的名称。保留 DLL 导出、内核标识、环境键和第三方接口的约定。私有头不向使用方导入整个命名空间。

CUDA 和 OpenCL 的私有源码互不包含。公共头只依赖公共接口与共享规则。例如 [P−1 队列和恢复](../../src/application/stage1/pm1_workflow.cpp) 由应用层协调，两个后端复用 [批量与进度类型](../../src/common/stage1/ntt/pm1.h) 和 [重放规则](../../src/common/stage1/ntt/pm1_replay.h)。主机与设备共用的 [Stage2 容量规则](../../src/common/stage2/point_capacity.h) 不引入环境解析或设备实现。共享标识符避开平台宏，检查时同时覆盖独立编译和生产构建。

两阶段共用的 [设备发现与调优接入](../../src/cuda/runtime/tune_device.h) 和 [NVTX 跟踪](../../src/cuda/runtime/trace.h) 位于 `runtime/`。[Stage1](STAGE1.md#cuda-模块边界) 和 [Stage2](STAGE2.md#cuda-模块边界) 分别说明设备实例与主机职责。

调整 CUDA 目录后，按 [源码清单](../../tools/build/internal/sources.cmake) 核对独立目标、生成模板和编译顺序。比较 [Stage1 生成器](../../tools/build/internal/cuda_modules.cmake) 与 [Stage2/NTT 生成器](../../tools/build/internal/generate_cuda_modules.py) 的模块标识、参数、注册数量与顺序。格式整理时保留宏展开顺序和生成器识别的实例行。运行 [架构与构建检查](../../test/README.md) 中的 `architecture.cuda` 和 `build.cuda.identity`，另用真实 CUDA 构建和设备验证。

```text
include/ecm/
├── integer.h                       共享 GMP 拥有类型
├── stage1/                         请求/拥有结果、选择、标量、进度、链接后端接缝
├── stage2/                         概率模型、曲线进程请求
├── application/configuration/      runtime.h：已解析运行环境
├── io/                             保存范围、恢复容器、结果发布
└── platform/                       日志、停止、指纹和版本
src/
├── main.cpp                        顶层命令分派、独立程序与模块入口
├── cpu/
│   ├── stage1/{edwards,montgomery}/ 曲线点运算与工作流
│   ├── stage2/                     GW 多项式续算及实测调优
│   ├── arithmetic/                 GMP 标量与 IFMA 模算术
│   └── gwnum/                      初始化、算术适配与 FFT 调优
├── cuda/
│   ├── stage1/{edwards,montgomery,ntt}/ 曲线路径、批次与点乘
│   ├── stage2/                     主机计划、执行、device/ 算术和 eds/ 协作实例
│   ├── ntt/                        跨阶段变换与 Graph
│   ├── arithmetic/                 CGBN 类型、Goldilocks 域运算与 tile
│   ├── dispatch/                   设备位宽清单
│   └── runtime/                    共享发射描述、设备发现、内存记录与跟踪
├── opencl/
│   ├── stage1/                     Edwards、Montgomery 与 NTT 的独立流程
│   ├── stage2/                     OpenCL 多项式续算引擎
│   ├── arithmetic/                 整数转换、Montgomery 支持与路径登记
│   ├── ntt/                        跨阶段变换
│   ├── runtime/                    设备枚举和运行支持
│   └── resources/                  已跟踪的内核运行资源
├── xdna/
│   ├── arithmetic/                 设备侧算术接口
│   └── stage1/                     XDNA 任务执行
├── common/
│   ├── curve/                      跨阶段曲线构造
│   ├── group_order/                群阶数学
│   ├── stage1/                     任务、合同、sigma、标量与共享准备
│   ├── stage2/                     输入、几何与共享规划数据
│   └── tune/                       调优格式、注释与矩阵文本
├── io/                             配置与生成默认值、队列格式、存档与检查点
├── sync/                           备份、P95 和 Stage2 持久交接
├── diagnostics/                    独立诊断宿主、通信协议和 PARI 生命周期
├── platform/                       系统能力、停止、指纹和日志
├── primenet/                       注册、请求、调度、计时报告和同步
├── application/
│   ├── module_loader.*             宿主选择后端、冻结配置并加载 DLL
│   ├── module_exports.cpp          GPU 模块的两阶段 ABI 入口
│   ├── worker_dispatch.h           独立工作程序转发
│   ├── stage1/                     参数、归一化、执行驱动与队列
│   └── stage2/                     启动、CPU/GPU 驱动、任务、队列与子进程
└── gui/
    ├── legacy/                     旧版界面与语言文件
    ├── v2/                         原生渲染、交互与语言文件
    ├── v3/                         WebView2 宿主、页面和资源
    └── shared/                     进程监控、配置预览、日志与展示模型
```

### 源码归属与维护

收到命令后，[主入口](../../src/main.cpp) 选择业务流程。应用层组织请求和任务生命周期，领域模块提供模型和规则，具体后端提供执行能力。GUI 通过工作程序协议管理任务。命令行构建无需编译界面代码。

先按职责决定归属，再按阶段或后端划分。多后端共用的业务流程归 `application/`，多后端共享的领域代码归 `common/`。单后端实现由该后端维护。应用层优先用普通函数、显式参数和已有接口，避免只转发参数的包装层。

[测试系统](../../test/README.md) 与正式源码分开维护。测试可以调用公开入口，也可通过独立夹具验证组件。生产代码不得引用 `test/` 私有实现。常规检查直接读取当前源码，无需检出历史版本。

- [Stage1 驱动](../../src/application/stage1/driver.cpp) 组装执行入口，直接任务和[队列](../../src/application/stage1/queue.cpp)共用任务接口。[Stage2 队列](../../src/application/stage2/queue.cpp)协调输入、停止、恢复与发布。独立 CPU 目标只需阶段进程控制，无需链接完整的 GPU 子进程实现。
- [配置编辑器](../../src/io/toml_file.h) 供 PrimeNet 与各版 GUI 共用，保留注释、校验和原子保存。界面预览策略由 [config_preview.h](../../src/gui/shared/config_preview.h) 维护。配置生成定义归 `src/io/generated/`，[运行配置实例](../../src/common/runtime_config.cpp) 保留原公开头路径。
- 非 GUI 目标不得依赖 `src/gui/` 的私有实现。共享模块、后端及基础设施不得反向包含 `src/application/` 的私有头。[依赖检查](../../test/architecture/test_main_flow_boundaries.py) 同时检查这两条边界、包含环和公共头依赖。
- [GPU 主机入口](../../src/application/stage2/gpu_driver.cpp) 由 CUDA 与 OpenCL 共用。[GPU 引擎声明](../../src/common/stage2/gpu_engine.h) 中的 `ecm_gpu_stage2_*` 由构建时选择的后端实现。两阶段 DLL 导出各自独立。
- [档案格式](../../src/common/tune/profile.h) 持有调优档版本、列和行定义、来源记录及合并规则。[表头](../../src/common/tune/table_text.h) 覆盖 CPU、GWNUM 和 OpenCL。阶段校验和执行策略仍由各阶段负责。
- 各版 GUI 直接使用 [Worker 控制](../../src/gui/shared/worker_controller.cpp)、配置读写、日志与结果模型。前端可以依赖 `shared/`，不相互包含私有实现。v2 与 v3 通过[共享构建清单](../../src/gui/shared/workflow.cmake)接入工作流、NPU 监控和诊断宿主。v2 的程序、应用测试和时钟测试共用同一份视图源码列表，测试的断言和编译选项各自设置。
- 只有一个使用方的实现片段优先并入使用方。保留独立编译、生命周期、ABI、生成器和原生测试需要的文件。CPU 的基线探测与 AVX2、AVX-512、IFMA 对象分别编译。OpenCL 的 Montgomery 检查点只进入使用它的 OpenCL 目标和专项测试。
- [PrimeNet 计时](../../src/primenet/timing.cpp)共享日志读取，分别生成 PRP 和 ECM 报告。[诊断宿主](../../src/diagnostics/pari_host.cpp)持有 PARI 会话，独立入口和进程协议可单独编译与验证。
- 工具按任务归组，重复入口优先参数化。路径迁移与行为改动分开提交，逐项核对构建、测试、历史路径和文档。
- 生成物从源定义更新。变更部署方式时核对各包型、运行时定位与来源校验，参见[资源目录](../usage/BUILD.md#桌面资源目录)。

`src/io/` 按文件格式组织，`generated/` 只保存生成定义。[二进制读写](../../src/io/binary.h)提供小端整数、边界检查与校验原语。Stage1 的容器、事务与旧版恢复一起维护在 [stage1_checkpoint.cpp](../../src/io/stage1_checkpoint.cpp)。Stage2 的交接事务在 [stage2_handoff.h](../../src/io/stage2_handoff.h)，曲线进度由 `stage2_checkpoint` 管理。`files` 提供持久写入、短锁与消费租约，`save` 管理最终存档和连续范围，`results` 发布结果。`prime95` 与 `prime95_save` 适配外部队列和二进制格式。可重建的 `exponent_cache` 在读入时校验完整数据和扩展数据，缓存失败由调用方按原有规则处理。

`src/sync` 的 p95 集中冻结 intent、文件交付、AID 处理、worktodo.add 发送及恢复。stage2 管理本地交接 outbox，backup 负责备份。短编辑锁与消费租约各有自己的资源类型和生命周期。各后端持有对应的数学 checkpoint codec。

Stage1 的 `execution.h` 集中私有执行入口与结果合同，`computation.cpp` 实现结果拥有权和验证。[sigma](SIGMA.md) 集中抽样和范围规则，由各后端按 checkpoint 校验结果消费。[libecm_compat](../../src/common/stage1/libecm_compat.cpp) 提供包括 `gpu_compute_batch_d` 在内的 C 兼容接口，供 Android 独立链接。CPU/CUDA 共用的 Montgomery PRAC 描述和规划位于 `src/common/stage1/montgomery/prac/`。

[Edwards GMP 构造](../../src/common/curve/edwards.h) 供 Stage1、Stage2 和群阶计算复用。[共享初始化](../../src/common/curve/edwards_init.h) 供两阶段调用。Stage1 专用主机准备位于 `src/common/stage1/edwards/`，GWNUM 的实现由 `src/cpu/gwnum/` 提供。CUDA NTT 的设备初始化、点布局与字典归 `src/cuda/stage1/ntt/`，各后端拥有自己的设备资源和发射流程。GKL 构造供实验使用。曲线初始化和位宽支持见 [Stage1](STAGE1.md#cuda-模块边界)。

Stage2 的几何、成本模型数据和输入位于 `src/common/stage2/`，实测规划编排位于 `src/application/stage2/gpu_planning.cpp`。CUDA NTT、CPU GWNUM 和 OpenCL 点计划的测量实现由各后端维护，调优文件读写和锁由 `src/io/` 管理。

main → Stage1 驱动 → parse_cli → read_config（一次启动快照）→ normalize_settings → direct / live worktodo → 冻结任务 → driver 选择执行入口 → task 直接调用完整后端流程。`src/application/stage1/arguments.cpp` 生成 `ParsedCli`：每次出现的选项立即转换和校验，保存 canonical presence、原始拼写与 argv 位置，不安装运行时单例或写文件。`config.cpp` 校验所有显式计算值，包括其他 worker 和被覆盖的值；`ParsedConfig` 保留原文位置、已解析的 worker scope、选择枚举和 affinity。生成绑定的 `copy` 投影已解析字段及显式标志，不再解析同一文本。

`normalize_settings()` 从生成默认开始，投影全局与所选 worker，再应用显式 CLI，产生启动时的 `Stage1Settings`（配置、计算选项与运行环境）。main 只安装一次有效 runtime；不把结果回填 `ParsedCli`。`gpu-info` 复用相同投影，只取查询需要的字段，不构造虚拟任务。Stage2 接收端配置与 GUI worker 数使用同一启动快照。共享 TOML 文法位于 `config_format.h`，供 GUI 保真编辑和 Stage2 使用；`worktodo.cpp` 集中实时读取、CSV/worker 解析、选择、短编辑锁、首条同文匹配、原子改写及完成恢复。

队列只有 worktodo 一个来源。main 持有 worker 消费租约，计算期间不持有队列编辑锁；每次完成重新读取文件，按当前 worker 中第一条完全相同的任务匹配，不依赖旧行号。`normalize_direct()`与`normalize_worktodo()`将CLI/stdin和两种worktodo语法收口为拥有N、字符串和选项的`NormalizedStage1Task`；main在归一化后不再补写计算字段。队列票据、原行和交接文本独立保存在`WorktodoStage1Task`，不会进入计算请求。

`Stage1Request` 借用规范化输入至同步调用结束，`TaskResult` 拥有逐曲线结果及实际保存范围。task调用保存Module编码最终批次，并由发布器在短文件锁内显式返回已提交的METHOD记录区间，完成时强制重读；历史追加、去重或恢复不能用“末尾总数减请求数”代替区间证明。队列成功任务保留 checkpoint 至完成记录与源行提交成功；中断的完成记录优先恢复，无法判断队列提交版本时停止并保留证据。

日志镜像的寿命和外部日志逐行读取由日志 Module 管理，P95 业务解释仍由同步代码负责。`save_sync_dir_1/2` 是独立备份；P95 使用 `prime95_save_dir`，先持久记录交接责任，再验证和发布目标 save，最后发布 worktodo.add。跨进程消费确认的限制和恢复方式见 [Stage1 使用说明](../usage/STAGE1.md#prime95-持久交接)。Stage2 的父任务与曲线子进程职责保持，见 [Stage2](STAGE2.md#父任务与曲线子进程)。

[主流程边界检查](../../test/architecture/test_main_flow_boundaries.py)检查项目包含关系、公开与私有依赖方向、GUI 前端隔离、v2 源码包的头文件、主机与 GPU 模块源码清单和唯一入口。独立构建验证实际编译依赖。进程测试验证运行行为。

## 文件并发与持久责任

`src/io/files.cpp` 的 `FileLock` 为合作写入者提供短 gate，覆盖完整读取、合并、替换或 append。worktodo 编辑使用 `<资源>.edit.lock`；save、结果、outbox、P95 pending/ledger 和 worktodo.add 发布使用 `<资源>.publish.lock`。Stage1 与 CPU/CUDA Stage2 的真实结果入口共用这一协议；显式共用 internal JSONL 时保留另一阶段的完整记录，仍严格验证校验和及阶段标记。Stage1 仅对本批按 sigma 排序，Stage2 继续逐条 append。

资源身份解析绝对路径和已有父目录别名，再处理剩余路径。Windows 多资源使用大小写无关的固定顺序。最终文件是符号链接或具有多个硬链接时拒绝写入并提示使用实际路径，避免原子替换使别名与 gate 分离。internal/submission 等不同用途不得解析为同一资源。结果双文件按稳定身份排序取锁。P95 取得源 save 的已提交快照后，仅对目标 save 的发布取锁。本地交接在 queue edit 锁内将目标队列刷盘并原子发布，再确认 outbox 投递。Stage1、Stage2 的 finished 记录共用 queue edit 锁。计算期间不持有这些短 gate。

取得锁使用单调时钟：默认最多等待 5 秒；worktodo.add 发布最多 3 秒，GUI 编辑和低层 P95 pending gate 立即失败。多个资源的等待预算分别计算，不代表一次任务总上限。Windows 的共享冲突、锁定冲突和访问拒绝按预算重试：零访问权限的属性观察句柄可能使已关闭的载体暂时处于待删除状态，此时也返回访问拒绝。真正的权限错误仍有界失败并保留原错误码；其他不可重试的 I/O 错误立即返回。诊断包含资源、等待时间和系统错误码。Windows 短 gate 使用内核独占句柄并在关闭时删除载体；POSIX 使用 flock 并保留稳定载体，禁止 unlink 后重新创建竞争 inode。不能根据 mtime 或年龄抢占仍由活跃进程持有的锁。

### 运行时锁文件

锁文件的时间和长度无法说明是否仍有进程在使用它。队列所有权覆盖整个消费进程，任务独占权只保持到任务退出。独占文件通过 [ExclusiveLease](../../src/io/exclusive_lease.h) 管理。不同对象按实际需要单独取得所有权，程序没有全局锁文件。

| 资源 | 互斥范围 | 文件寿命 |
| --- | --- | --- |
| worktodo | Stage1 和 Stage2 使用相同的 `.owner.lock`。全队列与所有分区互斥，同一 worker 只能有一个消费者。GUI 用 `.gui-control.lock` 独立保护控制权，允许自己的计算进程运行 | 每份队列保留稳定载体，文件数量不随 worker 数量增长 |
| Stage1 批次、旧 Stage2 直接读档 | 独占对应的 `.ckpt.lock` 或 `.dat.lock`，覆盖可替换的 checkpoint 文件 | Windows 随句柄关闭删除，POSIX 保留 |
| Stage2 共享存档 | 执行锁使用 ckpt 内的文件区间，短时写入锁只负责提交。详见 [Stage2 并发与发布](CHECKPOINT.md#72-并发认领及发布) | 运行时区间不增加额外文件 |
| PM1、PrimeNet | 独占对应任务目录内的 `p1-*.owner.lock` 或运行目录内的 `runner.owner.lock` | Windows 随句柄关闭删除，POSIX 保留 |
| PRP-CF | 缓存和输出共用专属目录时，一份 `chain.owner.lock` 覆盖写入与收尾。分离目录各自持锁，多个任务共用的平铺输出目录按输出名持锁。写入与维护使用[同一套路径规则](../../src/common/prpcf/ownership.h) | Windows 随句柄关闭删除，POSIX 保留 |

[平台实现](../../src/io/files.cpp)在 Windows 上独占打开任务锁。新文件创建时即指定关闭删除。复用旧文件时先通过同一个句柄校验它为空、只有一个硬链接且不含重解析点，再设置删除标记。异常终止后由系统关闭句柄。POSIX 保持锁文件身份，任务与队列优先使用 OFD 区间锁，不支持时回退到进程级记录锁。后者要求同进程避免打开后关闭同一载体的其他描述符。批次和旧直接读档继续使用 flock。

### 历史锁检查

在仓库根目录执行 `python tools/maintenance/runtime_locks.py "<运行目录>" --verbose` 可只读预览。工具仅检查默认目录布局中已知的任务锁、PrimeNet 实例锁和旧 Stage2 worker 锁，跳过备份、非标准子目录、链接和非空文件。`candidate` 仅表示符合命名与文件元数据条件。预览不探测是否有持锁进程。

Windows 维护窗口内，停止访问该目录的所有程序后，可在相同命令末尾加 `--apply`。工具只打开已有文件，使用独占句柄复查最终路径、文件身份、长度和链接数，再通过该句柄标记删除。占用、无权限或身份发生变化会保留文件并返回非零退出码。POSIX 只允许预览。工具不会删除队列共享载体、checkpoint 锁、发布锁、任务目录或 P95 的 `worktodo.add.lock`。intent、pending、ready、sending 等业务恢复材料必须保留。

### 发布恢复与升级

P95 发布前持久保存完整 attempted 行集，发布可见但确认失败时保留 `.sending` 和 intent；恢复逐条核对 add/活动队列/发送账本，先补齐 sent/recovered 账本，再写 done。责任文件存在但无法读完必须报错，不能当作空文件覆盖；无法计数的失败日志显示 `lines=unknown`。已经持久接管交付责任后允许源队列按既有合同推进，后续 flush 失败保留 intent，不回滚为重新计算。

这些 gate 只约束参加协议的程序，Prime95 本身不参加，模糊状态仍需保留证据。升级时停止所有共享资源写入者，成组替换 Stage1、Stage2、feeder 与 GUI 后再启动；不支持新旧写入者混跑。save、checkpoint、结果和交接责任文件的读取兼容保留，不需要为本轮迁移业务数据。回归入口为 `test/io/shared_writer_contract.cpp`、`stage1_host_io_contract.cpp`、`file_lock_delete_pending.cpp` 和真实 worker 输入矩阵；共同锁协议的回归证据见[锁实施草稿](../web/stage1-fourth-refactor-review-20261025.html#implementation-result)，当前领域目录、删除待完成竞态与平台验证范围见[领域目录验收](../web/ecm-domain-layout-review-20261026.html#implementation-result)。

## 主要接口的输入与输出

| 入口 | 输入与寿命 | 输出与副作用 |
| --- | --- | --- |
| `run_stage1_task` | Stage1Request借用N、B1/B2、曲线数、save/表达式与已解析选项至同步返回；三个私有依赖回调 | TaskResult独立拥有逐曲线结果和失败来源/旧返回码；任务内发布、seal及批次清理 |
| `select_stage1_entry`（私有） | 当前任务的已归一化Selection | 只返回普通函数入口，无设备操作；task直接调用 |
| `run_mont_stage1` / `run_edwards_stage1`（私有） | 同步Stage1Request与执行副本 | 拥有的ComputationResult；计算与checkpoint安全点，最终文件由task发布 |
| `run_worktodo`（main 私有） | CLI 显式输入、配置快照、唯一 worktodo；逐任务拥有归一化输入 | 唯一任务循环、完成记录、finished、源行推进及交接；没有 source 回调层 |
| `run_tasks` / `curve_worker`（私有） | 已解析Options和窄路径/队列/默认值；worker重读save/hash | 父任务进度、曲线结果、receipt和退出状态；校准共用同一请求投影 |
| `run_curve_process` | 拥有协议字段的CurveProcessRequest；同步selection通知，不保留调用方引用 | 0/3/1退出状态及输出转送；资源/I/O/停止异常向调用方传播，清理本机句柄 |
| `internal_json` / `submission_json` / `publish_*` | 记录、借用N、运行元数据与目标路径 | 文本或durable文件/账本/receipt；存储异常由task/queue解释 |
| `WorkerController` | WorkerSettings、借用TomlFile、启动/停止/tick命令和同步通知接收器 | `workers()`只读借用视图与退出阶段；进程寿命由WorkerProc持有；App拥有显示状态 |

这些接口对应现有完整职责。序列化返回文本，持久发布修改文件，设备协作负责真实同步/回读；三者不通过同参转发层串成另一套任务流水线。

## 数学与数据术语

| 记号 | 含义 |
| --- | --- |
| N | 实际待分解整数；余因子与完整梅森数是不同输入 |
| M | 算术承载模数；普通模式 M=N，承载实验 M=2ᵖ−1 且 N∣M |
| S | 算术模数位数；承载时用 bit_length(M)，另记目标 N bits |
| W | Stage2 每系数的 64-bit 字数，⌈S/64⌉ |
| sigma | 参数化的曲线种子，不能跨参数化解释 |
| B1/B2 | 两阶段的光滑性/单大素数界限 |
| Q | Stage1 完成点；与 N、sigma、B1、指数模式绑定 |
| D | Stage2 baby/giant 间距参数 |
| P | baby 集大小 φ(D)/2，也是 F 的次数 |
| I/G | giant 点数 ⌊B2/D⌋+2，G=⌈I/P⌉ 批 G 树 |
| F/G/H | baby 积树根、当前 giant 多项式、累计模 F 的乘积 |
| L | NTT 长度，取受支持的 2 的幂；与目标整数 N 区分 |
| TPI/TPB | 每实例协作线程数/每 block 线程数；不等于实际驻留数量 |
| save/checkpoint | [完成的 Stage1 点或因子](SAVE.md) / [Stage1 中间状态或 Stage2 曲线进度](CHECKPOINT.md) |
| owner | 有独立分配与释放责任的设备存储；借用/别名不重复计账 |

Montgomery 表示为 xR mod M，乘法返回 abR⁻¹ mod M。普通整数、Montgomery 点坐标、Goldilocks digit 和普通多项式系数必须在入口明确区分。

GCD=1 表示本项未找到因子；GCD=N 是饱和/退化结果，需要细分或恢复处理，不能仅凭等于 N 就判定算术错误。有效输出必须满足 1<f<N 且 f∣N；复合因子仍是有效因子，素性证明另计。

## 证据边界

功能存在、通过构建、算术正确、性能提升和发布资格是不同结论。当前实现以源码与已完成验证为依据；性能数据绑定输入及冻结二进制。规划查询不执行曲线，组件 payload 不代表全进程显存峰。

本机LOCAL完整位宽、可选路径及配对性能的实际覆盖与证据见 [CUDA 模块验收](../performance/CUDA_STRUCTURE_QUALIFICATION.md)。多架构发布暂缓；构建、兼容镜像或PTX JIT结果与目标实体GPU的原生运行分别记录。

模块行为分别见 [Stage1](STAGE1.md)、[Stage2](STAGE2.md)、[NTT](NTT.md)、[内存](MEMORY.md)、[配置](CONFIGURATION.md)。未完成工作集中在 [TODO](../TODO.md)。
