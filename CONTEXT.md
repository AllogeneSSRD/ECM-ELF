# 项目领域与阅读入口

ECM-ELF 提供多后端 Stage1、多项式 Stage2、Windows GUI 和相关工具。`ecm stage1` 和 `ecm stage2` 使用同一个命令入口，Windows 统一宿主可在进程内执行或加载对应后端模块，独立程序布局支持相邻工作程序转发。两阶段共享配置定义，GUI 按 worker 当前的 worktodo 任务选择阶段。

当前领域术语与模块职责以 [架构与术语](docs/architecture/OVERVIEW.md) 为准；功能和限制从 [文档目录](docs/README.md) 查阅，未完成工作见 [TODO](docs/TODO.md)。不要从外部源码或冻结实验记录推断当前生产行为。

文档维护及冲突处理遵循根目录 [AGENTS.md](AGENTS.md)。配置键在 `config/ecm_options.json` 定义，参考说明由生成器维护。

仓库级测试在 `test/` 按领域维护。日常执行 `python -B test/run.py quick`，按需选择 `standard`、原生任务或发布检查。见[测试说明](test/README.md)。正式构建依赖在 `tools/build/internal/`，测试专用构建在 `test/build/native/`。

`src/main.cpp` 分派顶层命令。`src/application/` 组织业务流程，Stage1 参数入口、配置归一化、驱动和队列分别在 `stage1/arguments.cpp`、`normalize.cpp`、`driver.cpp` 和 `queue.cpp`。Stage2 由 `stage2/launch.cpp` 协调 CPU、GPU 和队列入口。应用层优先采用普通函数和已有接口，公共模块不反向引用应用层。

图形界面分为 `src/gui/legacy/`、`src/gui/v2/` 和 `src/gui/v3/`。前端直接使用 `src/gui/shared/` 的模型和控制器，各自维护交互、渲染和本地化。共享层不能依赖某一版界面。PrimeNet 与 GUI 共用 `src/io/toml_file.*`，界面预览策略仅在 GUI 中使用。

`src/io/` 负责配置、worktodo 和文件格式。配置默认值和生成定义都在 `src/io/generated/`，由配置生成器更新。命令行参数逐次解析，TOML 保留启动时的已解析快照，`normalize_settings` 生成有效设置。

当前任务输入冻结，未来任务可编辑。同一 Worker 内第一条完全同文的行是匹配对象。保存范围按存档内连续的 METHOD 记录计算 `skip/count`。完成记录用于恢复队列提交，P95 交接记录保存冻结的文件版本、范围、目标和路由。两者都不会生成新的任务 ID。

Stage1 通过 CLI、标准输入或 worktodo 接收任务，归一化后冻结计算字段，单独保存队列票据与交接元数据。驱动为当前任务选择执行函数，后端返回持有结果的 `ComputationResult`，任务层统一发布存档和结果，向调用方返回实际保存区间。Montgomery 各 param 共用一条流程。param 参与确定构造身份。

CPU、CUDA、OpenCL 和 XDNA 的私有实现归各自后端，跨后端的曲线、群阶、阶段合同与调优格式位于 `src/common/`。CPU GWNUM 支持位于 `src/cpu/gwnum/`。CUDA Stage1 的 NTT 点乘和调优位于 `src/cuda/stage1/ntt/`，跨阶段变换与 Graph 支持位于 `src/cuda/ntt/`。宿主选择、配置快照和 DLL 加载归 `src/application/module_loader.*`，两个阶段的导出在 GPU 模块中编译 `module_exports.cpp`。

Stage1 的 `sigma` 模块负责随机生成、独立或连续分配和整数范围。各后端先校验检查点，再读取已经确定的构造身份。任务层协调共享标量、缓存、日志和存档命名。标量、计算结果、CPU 运行支持和兼容接口可以独立链接。

私有文件和函数用 `snake_case`，类型用 `PascalCase`。仅转发名称的头和只有一个使用方的实现片段优先并入使用方。保留独立编译、生命周期、ABI、探针及生成器所需的边界。调整目录和清单后运行 [主流程边界检查](test/architecture/test_main_flow_boundaries.py)，核对独立目标、GUI 源码包依赖和模块导出。详见[目录与依赖](docs/architecture/OVERVIEW.md#目录与依赖)。
