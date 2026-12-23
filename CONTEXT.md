# 项目领域与阅读入口

ECM-ELF 提供多后端 Stage1、多项式 Stage2、Windows GUI 和相关工具。`ecm stage1` 和 `ecm stage2` 使用同一个命令入口，Windows 统一宿主可在进程内执行或加载对应后端模块，独立程序布局支持相邻工作程序转发。两阶段共享配置定义，GUI 按 worker 当前的 worktodo 任务选择阶段。

当前领域术语与模块职责以 [架构与术语](docs/architecture/OVERVIEW.md) 为准；功能和限制从 [文档目录](docs/README.md) 查阅，未完成工作见 [TODO](docs/TODO.md)。不要从外部源码或冻结实验记录推断当前生产行为。

文档维护及冲突处理遵循根目录 [AGENTS.md](AGENTS.md)。配置键在 `config/ecm_options.json` 定义，参考说明由生成器维护。

仓库级测试在 `test/` 按领域维护。日常执行 `python -B test/run.py quick`，按需选择 `standard`、原生任务或发布检查。见[测试说明](test/README.md)。正式构建依赖在 `tools/build/internal/`，测试专用构建在 `test/build/native/`。

`src/main.cpp` 分派顶层命令。`src/application/` 组织业务流程，Stage1 参数入口、配置归一化、驱动和队列分别在 `stage1/arguments.cpp`、`normalize.cpp`、`driver.cpp` 和 `queue.cpp`。Stage2 由 `stage2/launch.cpp` 协调 CPU、GPU 和队列入口。应用层优先采用普通函数和已有接口，公共模块不反向引用应用层。

两版图形界面位于 `src/gui/legacy/` 和 `src/gui/v2/`，共用模型位于 `src/gui/shared/`。PrimeNet 与 GUI 共用 `src/io/toml_file.*`，界面预览策略仅在 GUI 中使用。`src/io/` 负责配置、worktodo 和文件格式。命令行参数逐次解析，TOML 保留启动时的已解析快照，`normalize_settings` 生成有效设置。
当前任务输入冻结，未来任务可编辑；同一 worker 内第一条完全同文的行是匹配对象。保存范围是 save 中连续 METHOD 记录的 skip/count，不是物理行号。完成记录保存已完成数学工作的队列提交责任；P95 交接记录保存冻结的文件版本、范围、目标和路由，二者不充当新的 worktodo 任务 ID。

Stage1最终输入由CLI/stdin和worktodo两个适配入口产生，归一化后计算字段冻结，队列票据与交接元数据分离。Stage1 驱动按当前任务选择普通执行函数，task直接调用，后端返回拥有的ComputationResult；task统一最终save与结果发布，保存区间显式返回。Montgomery各param共用一条workflow，param是构造身份，算法和设备布局受其约束。

计算后端分别位于 `src/cpu/`、`src/cuda/` 和 `src/opencl/`，各自拥有 Stage1、Stage2 和设备相关实现。共享曲线构造、群阶数学、阶段合同与调优格式位于 `src/common/`。CUDA Stage1 的 NTT 点乘和实测调优位于 `src/cuda/stage1/ntt/`，跨阶段的变换与 Graph 基础设施位于 `src/cuda/ntt/`。CPU GWNUM 支持位于 `src/cpu/gwnum/`。Stage1 的链接分派和 Stage2 的程序入口与子进程编排位于 `src/application/`。目录和入口见 [架构与术语](docs/architecture/OVERVIEW.md)。

Stage1 的 sigma Module 拥有随机生成、独立/连续分配和整数范围；各后端先按原合同验证 checkpoint，再消费确定的构造身份。共同标量/cache/log 编排和保存 Naming 投影归 task；纯 scalar、结果 computation、CPU runtime 与 libecm 兼容实现保持各自可独立链接的职责。
