# 配置定义与解析

## 单一数据源

[config/ecm_options.json](../../config/ecm_options.json) 定义键名、所属表、类型、默认值、取值范围和双语说明。TOML 键名与 C++ 内部绑定名独立。修改定义后，依次运行 `tools/gen/generate_ecm_config.py`、`tools/gen/generate_gui_v2_state.py` 和 `tools/gen/generate_gui_v2_localization.py`。发布构建同步生成物，`-SkipBuild` 检查现有文件。CMake 用一致性清单核对输入和生成物。[业务构建检查](../../tools/build/internal/check_ecm_config.cmake) · [GUI v2 构建检查](../../tools/build/internal/check_gui_v2_config.cmake)

首次部署的根配置由生成器输出为 [CPU 默认配置](../../config/ecm.cpu.default)和 [GPU 默认配置](../../config/ecm.gpu.default)。每份只写 `config_version`、`[shared] worker_count = 1` 和两阶段的 `hardware`。显式指定数量可以把自动交接限定在 Worker 1。省略队列路径时使用配置目录的 `worktodo.txt`。打包和 local 部署分别选择对应文件，已有工作配置不被 local 覆盖。

`example/` 里的 [CPU 模板](../../config/ecm.cpu.toml)和 [GPU 模板](../../config/ecm.gpu.toml)由同一生成器按公开表名和键名生成。两版都使用 `[shared] worker_count = 1` 和唯一的 `[worker.1]`，以 `[stage1] hardware`、`[stage2] hardware` 指定两阶段的设备。部署选择和切换方式见[初始工作流](../usage/BUILD.md#初始工作流)。

独立 Stage1 程序在队列模式下找不到配置时，仍使用[内嵌默认模板](../../config/ecm.toml.default)，保留 Stage1 的 `gpu` 和 Stage2 的 `auto`。这条路径与构建时第一次部署工作目录分开处理。

根目录的 [`ecm.readme.toml`](../../config/ecm.readme.toml) 列出当前配置键，旧版兼容键仅在逐键参考中说明，每项下方依次给出完整的英文和中文说明。[`example/ecm.example.toml`](../../config/ecm.toml.example) 将可选键保留为注释。每个赋值行末尾的 `#` 注释依次标出类型、取值范围和配置项的内置默认值。显式设置优先。例如 CPU 模板写入 `hardware = "cpu"` 时，行末的 `default="gpu"` 说明省略该键时的内置行为。`default=@…` 表示默认值由其他设置决定。双语说明与逐键参考共用 `config/ecm_options.json` 中的描述。

配置定义还用于生成 C++ 绑定、[默认值头](../../src/platform/generated/configuration_defaults.h)、一致性清单和逐键参考。[中文](../ECM_TOML_REFERENCE.zh-CN.md) · [English](../ECM_TOML_REFERENCE.en.md)

## Worker CPU 资源

`[stage1] stage1_cpu_threads` 控制 CPU 算术及其准备工作，`[stage1] gpu_init_threads` 控制 Edwards CUDA NTT 和 CUDA/OpenCL 一线程一曲线路径的 CPU 曲线构造。两项 `0` 均由各后端决定。GPU 构造线程受可用 CPU、曲线数和适用的初始化内存预算约束。`[stage2] stage2_cpu_threads` 只控制 CPU Stage2，默认 1。`[stage2] stage2_cpu_curve_workers` 控制 CPU Stage2 同进程并发曲线槽数，默认 `"auto"`（允许 `auto` 或 `1..1024`，CLI `--curve-workers` 优先）。四项都可独立在 `[worker.N]` 覆盖。

`[shared] cpu_affinity` 或 `[worker.N] cpu_affinity` 为同一 worker 的两个阶段设置公共 CPU 集合，包括 GPU 的主机工作和 Stage2 曲线子进程。写法为逻辑 CPU 编号和闭区间，例如 `"0,2,4-7"`。去重后应用集合，空串、`auto` 或 `none` 按系统现有调度运行。Windows 单处理器组使用进程 affinity mask，多组使用默认 CPU Sets，编号为 `组号 × 64 + 组内编号`。Windows 系统或外部约束的 affinity mask 优先于 CPU Sets。Linux 在创建计算线程前应用调度掩码，由计算线程继承。不可用的 CPU 编号会停止启动。应用的集合写入 `worker_cpu_affinity` 启动输出。见 [Windows CPU Sets](https://learn.microsoft.com/en-us/windows/win32/procthread/cpu-sets)。

`--stage1-threads` 同时覆盖两项 Stage1 线程设置，`--cpu-threads` 和 `--gpu-init-threads` 分别覆盖。Stage1 CLI 可用 `--affinity` 设置旧式逐线程亲和性。

## 内存与显存预算

各阶段与硬件统一以 `<stage>_<hardware>_memory_mib` 按 worker 粒度控制主机内存或显存上限，全局表与 `[worker.N]` 使用相同键名。未显式配置时，CPU 默认限制单 worker 主机内存，GPU 默认不设静态上限，所有后端在运行时额外检测剩余空闲主机内存或显存并取较小值封顶：

| 阶段与硬件 | 公开键名 | 默认值 | 运行时行为与旧键兼容 |
|---|---|---:|---|
| Stage1 CPU | `stage1_cpu_memory_mib` | `512` MiB | 单 worker 主机内存上限；`0` 表示不设静态上限仅按运行时剩余空闲内存封顶。CLI `--stage1-cpu-memory-mib` 优先。 |
| Stage1 CPU（单曲线） | `stage1_cpu_curve_memory_mib` | `0`（自动） | 单条活动曲线数据/表预算（浮点 MiB，SIMD 多通道自动乘以通道数 `lanes`）。`edwards_naf_window_bits = 0`（auto）及显式窗口均在整 worker 与单曲线预算内自动降窗（最低至 `w=3`）并输出警告。CLI `--stage1-cpu-curve-memory-mib` 优先。 |
| Stage1 GPU | `stage1_gpu_memory_mib` | `0`（不限） | 单 worker 总显存上限；`0` 表示按设备实际剩余空闲显存动态规划。兼容旧名 `ntt_memory_mib`；CLI `--stage1-gpu-memory-mib` / `--ntt-memory-mib` 优先。 |
| Stage2 CPU | `stage2_cpu_memory_mib` | `4096` MiB | 单 worker 主机规划内存预算，运行前按主机剩余可用内存（保留安全余量）封顶并告警。兼容旧名 `cpu_memory_mib`；CLI `--memory-mib` 优先。 |
| Stage2 GPU | `stage2_gpu_memory_mib` | `0`（不限） | 单 worker 总显存上限；`0` 表示按运行时剩余空闲显存自动规划。兼容旧名 `gpu_workspace_mib`、`arena_mib`；CLI `--arena-mb` 优先。同阶段并发槽配置为 `stage2_gpu_curve_workers`（默认 `"serial"`，兼容旧名 `curve_concurrency`）。 |

**冲突与兼容规则**：
- 同一张表（如 `[stage1]`、`[stage2]` 或 `[worker.N]`）中同时出现新键与被重命名的旧键（或同一目标的多个旧别名，如 `gpu_workspace_mib` 与 `arena_mib`）时，`read_toml` 直接报配置错误且不修改文件；仅单独使用旧键时保持向后兼容。
- 对于一对一重命名，成功加载配置后，程序默认原地将生效的旧键名替换为规范新键名，仅替换键名 token 本身，严格保留原缩进、空格、值、换行符、BOM 与行尾注释（文件只读或不可写时降级继续启动）。
- 读取旧版 `naf_memory_mb` 时，程序在同一个 `[stage1]` 或 `[worker.N]` 表内补齐缺失的 CPU 和 GPU 总预算，再移除旧键。已有新键（含显式 0）和 GPU 别名 `ntt_memory_mib` 优先，字段顺序不影响结果。正值按十进制 MB 换算为 MiB，向下取整且至少为 1。旧值为 0 时不新增预算。Worker 仍可覆盖全局设置。只读文件在内存中完成转换。
- 例如同表已有 `stage1_cpu_memory_mib = 1024` 和 `stage1_gpu_memory_mib = 8000` 时，旧值 7500 不改变这两项。只有旧值 7500 时，两项均转换为 7152 MiB。GPU 字典和工作区计入同一显存预算。
- 早期 GPU 内部调试参数 `s4_batch_mib` 与 `fold_resident_mib` 已从正式 TOML 规范移除（出现在 TOML 中直接报未知键错误），仅保留内部默认值与底层调试 CLI。

## 配置版本

主配置在首个表头前声明整数 `config_version = 4`。已有配置可按[完整示例](../../config/ecm.toml.example)重新整理。更改版本号的同时须使用 v4 的表和键名。工作程序与 GUI 使用同一份配置。

### 升级旧配置

从仓库根目录用 Python 3.11 或更高版本转换现有 v3 文件。`--gui-state` 可选导入旧 GUI 偏好，原文件位于 Windows 的 `%LOCALAPPDATA%\ECM-ELF\gui-v2\`。主配置已有的显式值优先，包含已指定的程序路径。

```powershell
python tools/refactor/migrate_ecm_config.py ecm.toml --preview
python tools/refactor/migrate_ecm_config.py ecm.toml --gui-state old-gui-state.toml
```

默认在原目录生成 `ecm.v4.toml`，保留相对路径语义。检查 `[gui]` 的程序路径后，可以通过新版 GUI 和 worker 的 `--config ecm.v4.toml` 启动。

## TOML 分区

- `[shared]` 供两阶段共用，`[stage1]` 和 `[stage2]` 各自管理本阶段的设置。
- `[gui]` 存放界面偏好、布局和计算程序路径。`[worker.N]` 存放第 N 个 worker 的启动设置和覆盖值，N 为 1…1000000。
- 键名在所属表中唯一。扁平 `[worker.N]` 通常沿用全局键名，例如 `handoff_mode = "off"`。两个阶段的全局硬件键均为 `hardware`，Worker 的硬件设置见[硬件选择](#worker-硬件选择)。`[stage1]` 未写 `hardware` 时仍接受旧名 `target`。点号只用于写表头中的 worker 编号。
- `[shared]` 的队列、跳过规则和调优文件可按 worker 覆盖，同时作用于两个阶段。工作流 worker 数量、共享日志、滚动上限和完成记录是全局配置。

键名和表名区分大小写。键只能放在所属表及允许的 worker 表。运行选项依次合并内置默认值、全局表、当前 worker 覆盖和允许的命令行选项。曲线构造等任务字段采用任务及存档规则，Stage2 的 [B2 优先级](../usage/STAGE2.md) 单独定义。`worktodo.txt` 中的任务仍按 `[Worker #N]` 分区。

[config_format.h](../../src/io/config_format.h) 提供共享 TOML 文法及标量解析，支持带引号的字符串、布尔值、整数、浮点数及窗口整数数组，允许 `#` 行注释和行尾注释。GUI 的 [TOML 编辑器](../../src/io/toml_file.cpp) 保留未修改行、注释及顺序，改写值时按类型编码，再以临时文件原子替换并保留一份 `.bak`。配置文件默认为程序目录的 `ecm.toml`，显式路径使用 `--config`。不读取旧 `ecm.ini` 格式。

布尔键及其 worker 覆盖接受 `true`、`false`，也接受 `1`、`0`。带自动模式的布尔键还接受 `"auto"`。读取器将数字别名转换为布尔值，同时保留原行以定位错误。GUI 修改布尔键时写入 `true` 或 `false`，未编辑的行保留原来的写法。

## GPU 后端与 worker

### Worker 硬件选择

同一 Worker 的阶段专用键优先于通用键，书写顺序不影响结果。命令行 `--hardware` 优先于 TOML。

| 阶段 | Worker 专用键 | Worker 通用键 | 全局配置 | 省略所有配置 |
|---|---|---|---|---|
| Stage1 | `stage1_hardware` | `hardware` | `[stage1] hardware` | GPU |
| Stage2 | `stage2_hardware` | `hardware` | `[stage2] hardware` | CPU |

```toml
[worker.5]
hardware = "cpu"        # 两阶段使用 CPU
stage2_hardware = "gpu" # 只将 Stage2 改为 GPU
```

**升级注意**：已有 `[worker.N] hardware = "cpu"` 或 `"gpu"` 也会影响 Stage1。若仅指定 Stage2，请使用 `stage2_hardware`。通用键为空时继承全局，旧值 `auto` 只影响 Stage2。旧 `target` 兼容为 Stage1 专用键，旧 `device` 仅在没有 Stage2 专用键和通用键时生效。新阶段键优先于旧别名。

显式设置 `cpu_affinity = "7,5,3,1"` 时，CPU ECM Stage1 前四个计算线程分别固定到逻辑 CPU 7、5、3、1。线程领取后续批次时绑定不变，按首次出现顺序去重，超出列表时循环使用。省略配置或指定 `auto`、`none` 不启用此绑定。旧版逐线程亲和性另按原规则解析。

统一 Stage2 入口读取当前 worker 的 TOML 快照，按生效的硬件设置选择 CPU 或 GPU，再把同一快照交给对应参数解析器。显式设置 `auto` 时按存档位宽与曲线族应用 `stage2_algorithm`。CPU 支持 Edwards，Montgomery 可在配置中指定 GPU。GPU 曲线子进程直接沿用父进程已确定的 GPU 路径。Stage1 可以选择 CPU、GPU 或 NPU。两阶段可用 `--hardware` 覆盖。

Windows 的 GPU 路径读取 `stage1_gpu_backend` 或 `stage2_gpu_backend`。两者均接受 `"auto"`、`"cuda"` 和 `"opencl"`，默认 `"auto"`。Stage1 程序为 `ecm_cuda.exe` 和 `ecm.exe`，Stage2 为统一的 `ecm_stage2.exe` 和 `ecm_opencl_stage2.exe`。两者同目录时，auto 优先使用对驱动可见的 CUDA 设备，否则选 OpenCL。GPU 序号依实际后端解释。可在 `[worker.2]` 写 `stage2_hardware = "gpu"`、`stage2_gpu_backend = "opencl"` 和 `stage2_gpu_device = 1` 仅配置该 worker。跨后端切换保留标准流、工作目录、GUI 停止句柄及退出码，由实际执行程序维护队列和结果。

OpenCL Stage2 支持固定 B2、基本 D 规划和显式梅森承载；CUDA tune、Auto B2 及 CUDA 专用内核参数的支持范围见 [OpenCL 生产入口](OPENCL.md#生产-stage2-入口)。

## 按程序职责读取

程序按键名确定所属表，再应用全局和当前 worker 的设置。覆盖项沿用其所属表的校验规则。

- Stage1 校验本 worker 的 `shared` 和 `stage1`。自动交接可用 `[shared] worker_count` 确定候选范围。
- Stage2 校验 `shared` 和 `stage2`。设备、save 目录、日志级别和标量倍数仍可按既有规则从 Stage1 继承。程序先确定实际需要继承哪些字段，再按 worker 优先级读取并校验。队列模式还检查两阶段的完成记录路径是否冲突。
- GUI 校验 `shared`、`gui` 和 worker 启动设置。能识别的计算项用于预览，其他项保留原文。计算程序启动时读取同一份 TOML，校验自己负责的参数。

Stage1 向 Stage2 移交任务时，从启动快照读取接收队列和共用 `finished_file`。同队列自动交接只选实际读取该队列并允许 Stage2 的 worker。配置给出工作流 worker 数量时，GUI v2 使用相同的数量。

GUI 保存时保留未编辑的行、注释、顺序和未知值。编辑已知键时校验本次修改。预览使用的默认值只用于显示。

全文件检查分区和结构。未知分区、重复分区或键、缺少右值、未闭合字符串和非法行结构仍报错。外阶段及其他 worker 的值可保留原文，业务校验由消费该值的程序负责。选中实际执行后端后再启用该后端的预设；读取任务及存档后校验曲线或参数专用的组合约束。

代码入口：[config_format.h](../../src/io/config_format.h)的`TomlReadMode`／`deferred_toml`决定职责，`selected_entries`仅校验实际继承或移交字段；[config.cpp](../../src/io/config.cpp)分别实现Stage1解析和Stage2继承投影；GUI的[TomlFile](../../src/io/toml_file.h)提供计算预览，[设置编辑](../../src/gui/v2/views/pages.cpp)只检查本次修改。CPU Edwards Stage2与CUDA／OpenCL Stage2均使用Stage2职责。

GUI v2 的配置加载和保存使用主文件中的 `[gui]`。工作程序和界面因此从同一路径读配置，界面保存时保留计算设置、未编辑行和注释。

Stage1 的 [cli.cpp](../../src/application/stage1/arguments.cpp) 一次转换每个显式选项并保留来源；别名按最后出现生效，非法的较早值不会因覆盖而消失。[config.cpp](../../src/io/config.cpp) 一次读取 TOML 并校验Stage1／共享显式值，保留分区、源行与 typed scope，不补任务默认或改变运行时单例。生成绑定同时提供赋值和已解析字段复制，worker 投影不再往返文本。

[normalize.cpp](../../src/application/stage1/normalize.cpp) 的 `normalize_settings()` 从生成默认开始，应用全局、worker 和显式 CLI，生成启动设置；main 安装一次 runtime。`normalize_direct()` 与 `normalize_worktodo()` 分别接收该设置，形成拥有自身数据的冻结任务。启动不回填 CLI，任务循环不重读 TOML；Stage2 接收端投影复用原始启动快照，worktodo 仍每轮重读。Stage2 保留其现有编排。

`checkpoint_backups` 接受 0…16。负数 `checkpoint_interval_seconds` 禁用定期存档。重复指定 sigma 时，后一个值及其可选参数化声明一并生效。独立指定的 `--gpu-param` 仍需与 sigma 一致。

CLI 或当前 worker 配置错误会停止运行。TOML 诊断由 [config_format.h](../../src/io/config_format.h) 的 `config_diagnostic()` 排版，报告路径、行号、worker、键、原始右值及允许值。任务记录本身有误时，队列将该行标为 `# ERROR`。当前配置或后端无法执行合法任务时，队列保留该行，待调整配置后可重试。队列中的任务结构字段由任务提供，sigma 采用单独优先级。见 [Stage1 输入与默认](../usage/STAGE1.md#输入归一化与运行中编辑)。

## 运行时限制

读取配置时检查静态类型和范围。设备、路径冲突、save 与任务是否匹配、D 和 NTT 形状及 Auto B2 的适用条件在实际执行时检查。

- 以 TOML 所在目录为基准解析队列、自动移交目标、结果及提交路径，以及 Stage2 接收端的 `finished_file`。
- 以程序目录为基准解析 Stage1 配置中的 `save_dir`、完成记录、日志、备份及 Prime95 路径，也用于队列行中的相对 save 路径。
- 单次运行的 CLI save 和临时目录以当前工作目录为基准。临时目录省略或留空时使用当前目录。显式的相对 `exponent_cache_dir` 也以当前目录为基准。留空时，仓库内使用根目录的 `cache/`，独立部署使用可执行文件同级的 `cache/`。

Stage1 和 GPU Stage2 按 TOML 目录解析共享的 `log_file`（默认 `ecm.log`）和 `finished_file`（默认 `worktodo.finished.txt`）。每条文件日志以 `[Worker #N] [YYYY-MM-DD HH:MM:SS]` 开头，使用本地时间。活动日志超过 `log_file_max_kb` 后归档，编号取同目录已有归档的最大编号加一。Stage1 的 `--no-log-timestamp` 只关闭控制台时间戳。Stage2 控制台和调优试跑的诊断格式沿用各自的输出协议。

配置路径以程序目录为基准。队列模式缺少配置时创建模板。单次运行缺少默认配置时使用内置默认值，显式指定的文件缺失时报错。`--gpu-info` 缺少配置时沿用查询默认值。各键取值见[配置参考](../ECM_TOML_REFERENCE.zh-CN.md)。
