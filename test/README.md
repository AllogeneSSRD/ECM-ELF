# 测试指南

日常改动先跑 `quick`，再补与改动直接相关的测试。提交前在 Windows 上运行 `standard`，发布时对实际交付包运行 `release`。**三个集合逐级包含。单独运行 `release` 不会执行 `native`、GUI 模拟、桌面、浏览器套件或设备专项。**

从仓库根目录执行以下命令。[调度器](run.py)需要 Python 3.11 或更新版本，只使用标准库。示例使用 PowerShell，保留 Python 断言，避免使用 `-O`。

```powershell
python -B test/run.py --list
python -B test/run.py quick
python -B test/run.py standard --bin build_local/bin
```

第一条只列任务，第二条无需编译，第三条需要已有的 Windows 主程序和编译工具链。第一次运行可先完成前两条。省略目标直接运行 `python -B test/run.py` 等同于 `quick`。

[选测试](#如何选择测试) · [查覆盖](#任务覆盖清单) · [筛选任务](#组合与筛选) · [准备环境](#准备运行环境) · [核验发布包](#发布包验证) · [看报告和重试](#结果与重试) · [专项入口](#专项测试) · [维护测试](#目录与维护)

## 如何选择测试

下表统计**调度任务**。一项任务可能包含多个 unittest 用例、编译步骤或独立进程。任务总数以 [test/run.py 的 CASES](run.py) 和 `--list` 为准，脚本总数不能代表覆盖率。

| 目标 | 当前任务数 | 覆盖范围 | 运行条件 |
|---|---:|---|---|
| `quick` | 8 | 调度器、源码依赖、配置迁移、生成文件一致性 | Python 和完整的仓库源文件 |
| `standard` | 16 | 前 8 项加 8 项，覆盖 CLI、TOML、PrimeNet 模拟、GUI 预构建、CUDA 依赖、构建目录与复用、打包规则 | Windows、主程序目录、Windows PowerShell、Git、CMake、MSVC x64 |
| `release` | 17 | 前 16 项加 `packaging.bundle`，静态核验清单中的实际发布包 | 另需发布目录和同次构建的清单 |
| `native` | 5 | Worktodo 分区与旧 GUI 的原生程序，可与任一集合组合 | Windows 和已编译的五个测试程序 |
| 其他手动任务 | 5 | 构建默认值、CUDA 构建身份、Linux 构建身份、GUI v2 模拟、GUI v2 桌面 | 用完整任务名逐项选择，按平台和环境分别执行 |

`--list` 不带目标会列出全部 29 项。第二列显示任务**首次加入的集合**或 `manual` 标签，后面是依赖标签。`manual` 包括 `native` 五项和另外七项，不能直接执行 `python -B test/run.py manual`。

### 按改动补测

| 改动 | 建议在日常检查之外补充 |
|---|---|
| 配置默认值、迁移、TOML 读写 | `io.toml`，涉及 GUI 配置时加 `gui.v2.prebuild` |
| 模块边界、命令分派 | `architecture.cuda`、`application.cli`，并独立构建受影响的程序或 DLL |
| 队列、旧 GUI、Stage1 生命周期 | `native` 及[任务与队列夹具](#任务与队列夹具)，按需补测恢复与交接 |
| GUI v2 状态与交互 | `gui.v2.simulation`，窗口、输入和渲染变化再跑 `gui.v2.desktop` |
| CPU Worker 执行参数和布局 | `gui.legacy.log` 核对命令行文本解析与后端切换，`gui.v2.simulation` 核对共享快照。离线运行 `node test/gui/v3/browser.cjs preview <独立证据目录> --offline <gui.v3.assets 的 result 目录>` 可验证两种主题的列宽、CPU FFT、阶段进度、多任务通道独立折叠与对齐、总用时位置及详情，无需加载工作流。需要 Playwright 和 Edge。 |
| GUI v3 共用界面和数据 | `gui.v3.assets` 检查资源，`gui.v3.service` 检查浏览器服务，`gui.v3.workflow` 验证桌面工作流，`gui.v3.desktop` 和 `gui.v3.browser` 验证共用界面。具体模式见 [GUI v3 评测](../docs/development/GUI_V3_DRAFT.md) |
| GUI v3 收件箱和 GPU 频率状态 | `node test/gui/v3/browser.cjs --clock-inbox` 覆盖旧快照、事件重放、已读状态、多个 Worker、频率上下限偏差、越界计时和最近应用记录。`gui.v3.service` 使用同次构建的模拟 Worker 复核宿主通知和浏览器收件箱。 |
| GUI v3 桌面窗口 | [`gui.v3.window`](gui/v3/test_window.py) 单独启动临时空工作流，检查物理像素位置、尺寸、标题栏与八向缩放命中、最大化还原、重启恢复和 TOML 窗口设置优先级。需要可交互桌面。`--drag` 验证实际拖动并恢复指针位置，`--popout` 使用真实快捷键检查独立窗口及主窗口最小化、退出联动。 |
| PrimeNet | `primenet.simulation` 验证通信记录、脱敏与日志轮转，涉及 HTTP 适配器时加[模拟 HTTP 验证](#primenet-离线验证)。运行 `node test/gui/v3/primenet_log.cjs` 验证 ECM、Prime95 日志导入和解析。GUI v3 浏览器测试覆盖分组设置、独立对账请求与日志筛选，桌面工作流测试验证本机日志读取。 |
| 构建、工具链、部署或打包 | `build`、`packaging.contracts`，再按平台补充手动任务。对交付件运行 `packaging.bundle` |
| 特定后端、设备、保存点或性能 | 按[专项测试](#专项测试)选择对应程序和输入，另外核验实际设备和性能样本 |

### 按故障查测试

| 现象 | 先检查 | 还需要区分的情况 |
|---|---|---|
| 配置改了，GUI 仍显示旧值 | `gui.v2.state` 核对生成头与选项说明 | 构建时没有同步看 `gui.v2.prebuild`，保存后读回错误看 `io.toml` 和桌面 `state` |
| Worker 读到别人的任务 | `io.worktodo.sections` 核对分区解析 | 多个进程同时占用看桌面 `ownership`，同一任务被推进两次看[队列夹具](#任务与队列夹具) |
| 进度跳变或结果重复 | 旧 GUI 的 `gui.legacy.log`、`gui.legacy.results`，GUI v2 的 `ntt-progress` | 原始文件已有重复记录时，检查[写入和发布](#读写与并发)中的 `result_batch_contract` |
| 断线后重新领取或提交 | `primenet.simulation` 核对恢复与本地状态 | 需要区分拒绝、请求未发出和回执不明时，运行 [HTTP 夹具](#primenet-离线验证) |
| 改完源码仍在运行旧程序 | `build.local.reuse`，再按平台选 `build.cuda.identity` 或 `build.linux.identity` | 先确认 `--bin` 指向预期部署目录。`application.cli` 验证启动和默认 CPU 工作流，无法核实二进制来源 |
| 解包后资源缺失 | `packaging.bundle` 核对本次交付文件 | 要复现打包逻辑的问题，运行 `packaging.contracts`。静态检查后仍需验证实际启动 |

## 任务覆盖清单

点击任务名可查看实际脚本或测试程序。下表的故障是能让现有检查失败的例子。`--match` 列标为“支持”的任务可进一步筛选子用例。要确认 unittest 实际执行了哪些用例，可查看任务目录的 `stderr.log`。

[quick](#quick) · [standard 新增](#standard-新增) · [PrimeNet](#primenet-模拟子项) · [打包规则](#打包规则子项) · [release 新增](#release-新增) · [手动任务](#手动任务) · [桌面子项](#gui-v2-桌面子项)

### quick

| 任务 | 具体检查 | 能发现的问题举例 | `--match` |
|---|---|---|---|
| [`support.runner`](support/test_runner.py) | 任务名和脚本存在性、集合选择、列出任务时不写报告、重试范围、独立目录、环境隔离、日志和超时 | 任务重名或脚本移动后未更新，空清单或零用例误报通过，重试覆盖旧证据，二进制日志损坏或超时丢失输出 | 支持 |
| [`architecture.boundaries`](architecture/test_main_flow_boundaries.py) | 扫描包含关系和循环依赖，核对公共头、主机与 GPU 模块源码清单、桌面与 Android 的 CMake 静态源码路径、阶段入口、GUI 控制器及测试目标隔离 | GPU 专属文件混入主机、前端间私有依赖、v2 源码包遗漏头文件、生产代码引用测试、队列实现回到 `main.cpp` | — |
| [`io.config.metadata`](io/test_ecm_config_bool_domains.py) | 逐表比对 `ecm.readme.toml` 与全部公开键，逐项检查英文、中文说明的完整性及顺序，核对布尔及自动布尔选项的合法值，检查默认值注释，并故意构造误导性的取值范围 | 文档漏写 `0/1` 或 `auto`，内部整数解析导致布尔默认值被写成数字，生成器接受错误的取值声明 | 支持 |
| [`io.config.migration`](io/test_ecm_config_migration.py) | 将旧配置转换为当前格式，检查硬件、业务与 GUI 键的归属、覆盖优先级、引号、注释、重复迁移和导出保护 | Worker 的值迁移到全局，旧别名覆盖显式设置，非法键被接受，第二次迁移又改写内容，预览或导出破坏原文件 | 支持 |
| [`io.generated`](../tools/gen/generate_ecm_config.py) | 根据配置源定义重新计算配置头、默认值、TOML 模板与示例、中英文参考文档及摘要，逐项比对 | 修改默认值却漏更模板，生成头或某一语言文档被手改，已登记的生成文件缺失或过期 | — |
| [`gui.v2.state`](../tools/gen/generate_gui_v2_state.py) | 核对界面状态和业务选项生成头、中英文选项说明 XML 及对应摘要 | 配置新增字段后 GUI 业务选项未同步，选项说明只更新一种语言，生成头仍保留旧定义 | — |
| [`gui.v2.localization`](../tools/gen/generate_gui_v2_localization.py) | 检查默认中英文 XML 的键集合、键名、重复项、旧别名映射、源码中可识别的键引用及生成结果 | 翻译缺键或重键，别名指向不存在的键，源码仍直接引用旧键，字符串含 Unicode 替换字符 `U+FFFD` | — |
| [`gui.v3.assets`](gui/v3/test_assets.py) | 对比 GUI v3 内嵌与离线资源的字节，检查入口依赖、脚本与样式打包、字体授权文件、网页与原生配置字段一致性及凭据排除 | 增加源文件后打包遗漏，资源缺失，离线入口增加外部依赖 | — |

**配置排查顺序**　选项允许的取值范围写错时，先看 `io.config.metadata`。旧配置转换后读到了另一个 Worker 的设置，先看 `io.config.migration`。源定义正确但交付的模板仍是旧值，先看 `io.generated`。需要确认 C++ 实际读写结果时，再运行 `io.toml`。

`quick` 不编译 C++，也不打开界面。静态依赖检查不能证明目标链接成功。生成物一致也不能证明默认值符合业务预期或翻译含义准确。修复生成检查时应先核对源定义，再用对应生成器同步。参见[配置维护](../docs/architecture/CONFIGURATION.md)与 [GUI v2](../docs/usage/GUI_V2.md)。

### standard 新增

| 任务 | 具体检查 | 能发现的问题举例 | `--match` |
|---|---|---|---|
| [`application.cli`](application/test_stage_cli.py) | 复制宿主及运行库到含空格的隔离目录。对宿主、Stage1、CPU Stage2 各执行 `--version`、`--help`、`--gui-queue-protocol`。用精简 CPU 配置验证 M127 的无参数队列、Stage2 接力和直接输入，覆盖省略曲线数、显式指定 2 条和拒绝 0 条 | 默认队列未交接、单次运行误改队列、默认曲线数为零、阶段分派返回非零，帮助输出为空，版本缺少产品标识，队列协议不再精确返回 `ECM_QUEUE_OWNER=1` | — |
| [`gui.v2.prebuild`](gui/v2/test_gui_v2_prebuild.py) | 检查 GUI 偏好和默认值，用模拟生成器验证同步顺序、构建工作目录和异常退出 | 在解析依赖或冻结输入后才生成配置，从构建目录运行时找错文件，生成器失败后仍继续后续步骤 | 支持 |
| [`io.toml`](io/test_ecm_toml.ps1) | 用 MSVC 编译 [C++ 夹具](io/ecm_toml_fixture.cpp)，读取完整参考和注释示例，校验内嵌模板、CPU 和 GPU 根配置与示例模板的单 Worker 默认值和两阶段硬件选择、全局与 Worker 覆盖、两阶段专用硬件键优先级、通用 hardware 回退、阶段隔离、旧键兼容、非法输入及编辑后重读 | Stage2 设置污染 Stage1，同一表中旧键压过新键，小数或空路径丢失，非法 CPU 分片被接受，编辑器覆盖另一处无关修改 | — |
| [`primenet.simulation`](primenet/test_primenet.py) | 用本机宿主和模拟响应验证工作分配、队列、离线状态、回执、重复提交、恢复和积压控制 | 离线模式仍尝试通信，恢复后重复领任务，未完成的曲线计作完成，提交归属冲突，积压保护不能正常解除 | 支持 |
| [`architecture.cuda`](backend/cuda/test_cuda_boundaries.py) | 通过 CMake 生成模块清单，对照 CUDA 目录的编译单元与 PRPLL 独立目标，核对 P−1 共享流程、调优编译单元、Stage1 实例、主机分派、Stage2 依赖、EDS 发射接口和三个编译档、设备头、使用方隔离及探针接口 | 调优清单漏项，P−1 工作流混入单一后端，模块漏注册或重复，主机代码包含设备私有实现，生产目标混入实验代码，探针绕开约定的模块接口 | 支持 |
| [`build.directories`](build/test_build_directory.ps1) | 在独立 Git 仓库创建、复用和修复构建目录，检查忽略行为、源码保护及构建身份校验 | 编译产物出现在 Git 状态中，补写 `.gitignore` 破坏已有文件，脚本允许忽略源码根目录，仅凭忽略文件就接受错误的构建配置 | — |
| [`build.local.reuse`](build/test_local_build_output.py) | 变更输入内容、成员、环境和组件，验证 NMake 与 Ninja 依赖、编译中修改后的单次重试和再次修改时停止部署。模拟记录损坏和部署验证失败，检查空目录并行安装、路径越界拦截、五种 local 入口的精简配置、完整参考和示例模板的部署与缺失检测、示例队列隔离、升级保留、Ninja 查找和诊断输出 | 旧对象比源码更新时漏编，首次安装误报路径越界，文件增删后错误复用，损坏产物被视为有效，校验未完成就替换安装文件，工作数据被覆盖，错误流中的中文诊断丢失 | 支持 |
| [`packaging.contracts`](packaging/) | 通过 unittest 发现 `test/packaging/test_*.py` 中的用例，使用测试输入验证构建约定、资源、包结构与生成顺序 | 遗漏 DLL、许可证或模块，`resource/` 与 `localization/` 放错位置，混用运行库，源码包误收私有测试输出 | 支持 |

`application.cli` 运行 `--smoke` 的 9 组查询和隔离的 CPU 工作流。版本检查只看产品标识，不能据此证明运行的是刚编译的版本。`architecture.cuda` 无需 GPU，不能验证设备计算结果。`primenet.simulation` 不连接真实服务，HTTP 适配器要用[专用夹具](#primenet-离线验证)。

#### PrimeNet 模拟子项

下表按故障现象归纳 47 个用例。最后一列给出一个可以直接接在 `python -B test/run.py primenet.simulation --match` 后的筛选词。每个示例只运行名称匹配的用例。

| 检查范围 | 能发现的问题举例 | 筛选词示例 |
|---|---|---|
| 配置、通信策略和本地预览 | 同一台电脑重复刷新资料，手动模式后台联网，预览改写原队列，重启丢失离线状态 | `profile_refresh` |
| Worker 分区与负载估计 | 共享队列和私有队列重复统计，交错日志串到另一个 Worker，旧任务耗时污染新任务估计 | `interleaved_worker_log` |
| 任务身份、校验和与历史记录 | AID 冲突导致原记录被替换，同一因子被归到错误任务，批次中有不匹配结果仍继续提交 | `conflicting_aid` |
| 分阶段进度和收尾 | 取消后的部分进度被计为完整曲线，缺少可用交接点仍安排后续任务，实际使用的边界与发布值不符 | `after_factored` |
| 任务获取、提交与恢复 | 获取确认或结果回执丢失后发生重复处理，重复 proof 结果移动错误，两个后台实例同时拥有同一状态 | `lost_fetch` |
| 积压保护与工作分派 | 关闭保护后仍阻止领取，普通模式在临界点反复切换，严格模式忽略接收方状态或错误计算尚未产生的任务 | `backlog` |

#### 打包规则子项

当前 `packaging.contracts` 的 34 个用例来自下列四组。目录中其他脚本即使文件名以 `test_` 开头，也可能需要显式传入产物并独立运行。

| 用例来源 | 检查内容与可发现的问题 |
|---|---|
| [OpenCL 载荷](packaging/test_opencl_release_payload.py)（4 项） | 核对冻结前后的源码、头文件、对象、资源和程序，发现输入在构建中变化、资源缺失或身份不一致 |
| [构建契约](packaging/test_release_build_contracts.py)（8 项） | 检查模块生成、编译参数与失败传递、构建配置和源码归档边界，核对 Fat GMP 头文件、导入库、运行库、源码和配方，发现生成不稳定、编译失败被吞掉或私有数据进入源码包 |
| [包布局](packaging/test_release_package_layout.py)（16 项） | 核对模块清单、统一资源、共享依赖、档位和发布保护，发现重复模块、缺成员、错误的解包根目录或覆盖已有交付物 |
| [打包前置步骤](packaging/test_release_prebuild.py)（6 项） | 验证生成顺序、跳过构建时的检查、自定义目录与日志，发现失败后继续打包、未改内容被重写或原始退出码丢失 |

### release 新增

| 任务 | 具体检查 | 能发现的问题举例 | `--match` |
|---|---|---|---|
| [`packaging.bundle`](packaging/test_release_bundle.py) | 用 `--static-only` 对清单列出的每个包逐项检查目录、源码归档、Fat GMP 对应源码与许可摘要、必需成员、ZIP 及校验文件 | 初始配置与所选硬件模板不同，示例任务混入工作队列，实际包缺成员或多出文件，目录与 ZIP 内容不同，归档根目录错误，摘要不符，统一包仍带旧工作程序 | — |

调度器先检查清单版本、非空 `profiles` 和输入路径，再交给脚本核对文件。`packaging.contracts` 通过而此项失败时，先核对实际交付物和清单是否来自同一次构建。若清单只列出一种构建配置，本项不会证明其他配置已通过。详见[发布包验证](#发布包验证)。


### 手动任务

下面 12 项都需要显式选择。其中 Worktodo 和旧 GUI 的 5 个程序可以用 `native` 一次运行。构建方式见[编译原生测试程序](#编译原生测试程序)。

| 任务 | 具体检查 | 能发现的问题举例 | `--match` |
|---|---|---|---|
| [`build.defaults`](build/test_build_output_defaults.ps1) | 用 Windows PowerShell 解析测试脚本、可用的本机开发脚本和构建入口的参数声明，检查默认构建目录 | 脚本语法错误，默认输出落在未允许的构建目录。动态拼出的路径需另查 | — |
| [`build.cuda.identity`](build/test_cuda_build_identity.ps1) | 在 Windows 上用 CMake 和 CPU 夹具比对 Local 与 Release 的 CGBN 模块清单，检查 10240 位边界和缓存标识，模拟增量构建，核对 Stage2 主机、EDS 和 NTT 编译清单，改变源码、间接依赖、响应文件、命令与对象内容 | 时间戳相同就误用旧对象，漏掉间接依赖，对象被改写仍命中缓存，依赖记录不可信时继续复用。此项不运行 GPU | — |
| [`build.linux.identity`](build/test_linux_release_identity.py) | 用 Linux、CMake、Make 和 C 编译器构建小工程，复跑、保留时间戳修改源码、破坏对象并缩减目标 | 未变化时重复编译，改动后漏编或重编无关对象，删减目标后还交付旧文件 | 支持 |
| [`io.worktodo.sections`](io/worktodo_sections_test.cpp) | `worktodo_sections_test.exe` 逐行解析[示例队列](../config/worktodo.example.txt)的四种任务，校验每组指数的数量、范围、重复项和已知因子，检查分区、空行、注释和异常标题，按优先级选取任务，标记或移除指定行 | 任务被分给错误 Worker，空分区读到其他分区的任务，更新一行时误删标题、注释或相邻任务 | — |
| [`gui.legacy.generator`](gui/legacy/gen_test.cpp) | `ecm_gui_gen_test.exe` 用模拟设备资料检查任务生成、选择与覆盖，核对引号、FFT2、AID 和文件名 | 生成重复任务，带引号的字段错位，覆盖选项丢失，空输入或非法设置被接受 | — |
| [`gui.legacy.log`](gui/legacy/log_parse_test.cpp) | `ecm_gui_log_parse_test.exe` 解析 Worker 前缀、时间、换行、PRP 批次和 proof、P-1 进度、NTT 计数与预计用时 | 跨行拼接字段，切换阶段沿用旧进度，溢出数字、截断文本或内嵌空字符被当成有效数据 | — |
| [`gui.legacy.results`](gui/legacy/results_test.cpp) | `ecm_gui_results_test.exe` 只读载入多个结果路径，检查去重、F/NF 筛选、增量刷新和复制的 JSON 顺序 | 同一文件被重复统计，正在写入的尾行提前显示，重新加载后结果丢失或复制顺序错误 | — |
| [`gui.legacy.controller`](gui/legacy/worker_controller_test.cpp) | `ecm_gui_controller_test.exe` 用模拟子进程检查启动参数、运行中保存、同阶段重启、停止、取消退出和进度合并 | 参数传递错误，停机后错误重启，重复进度累计两次，旧阶段的状态覆盖新任务 | — |
| [`gui.v2.simulation`](gui/v2/app_test.cpp) | 应用测试程序配合模拟 Worker 和本机回环连接，检查队列占用、运行中拆分任务、监视分派、定时暂停、重启恢复、日志、结果、配置及 Web 会话 | 不支持所有权协议的程序仍可写同一队列，暂停期误启动，重启后重复派发，日志和进度对应错 Worker，会话访问控制失效 | — |
| [`gui.v2.desktop`](gui/v2/run_all.py) | 在 Windows 交互桌面执行下列 DX11 子项，实际启动并操作窗口 | 状态测试通过但窗口打不开，点击无效，换语言后控件不可见，多视口拖动或退出异常 | — |
| [`gui.v2.web`](gui/v2/app_test.cpp) | 用 GUI v2 辅助程序的 `--worker-web` 模式测试回环服务，检查授权、Worker 字段、通知与空队列去重、硬件采样以及增量读取 | 静态资源缺失、数据越界、会话失效后仍能操作、订阅取不到下一帧 | — |
| [`gui.v3.service`](gui/v3/browser.cjs) | 独立宿主、浏览器及模拟 Worker 联调，检查控制授权、进度、会话注销、档案，以及反复空探测和真实任务完成后的通知计数 | 经典页面误打包、越权、快照丢失、早期命中不可见 | — |
| [`gui.v3.workflow`](gui/v3/browser.cjs) | WebView2 原生消息、新建、另存为与配置往返、队列检查、PrimeNet 一级导航与本地状态、导入、复制与单条或批量导出原始行、日志、运行中编辑与冲突保护、网页开关、退出浮窗与取消退出 | 关闭网页后不可操作、作用域错误、外部编辑被覆盖 | — |
| [桌面退出](gui/v3/test_exit.py) | Windows 下执行 `python -B test/gui/v3/test_exit.py --exe <v3程序> --worker <ecm_gui_v2_fake_worker.exe路径> --output <独立证据目录>`，用独立配置、模拟 Worker 和本机临时端口检查分批退出、超时、等待期间的只读访问、取消退出与原会话恢复 | 关窗卡住、重复关窗延长等待、剩余数量或倒计时停更、等待期间仍能下发命令、取消后无法操作 | — |
| [GUI v3 语言包](gui/v3/browser.cjs) | `node test/gui/v3/browser.cjs <v3程序> <独立证据目录> --languages` 用独立程序副本、WebView2 与 Edge 核对默认中英文 XML 的直接修改与刷新、共享 XML 的增删改、本机导入、模板往返、V2 公共键及刷新 | 改动未生效、损坏文件覆盖译文、语言偏好丢失 | — |
| [`gui.v3.desktop`](gui/v3/browser.cjs) | WebView2 桌面预览、图表、详情和逐层返回 | 桌面资源缺失、详情失去选择 | — |
| [`gui.v3.browser`](gui/v3/browser.cjs) | 用 Node.js、Playwright、Edge 和 GUI v3 宿主在本机运行模拟演示与网络夹具，检查工具表格、组件预览、双主题、多尺寸与交互回读 | 缩放裁切、失联误操作、数据回退或选中项丢失 | — |

#### GUI v3 连续值守

在 Windows 上安装 Node.js、Playwright、Edge 和 WebView2 后，可以用同一份 GUI v3 评测包分别运行浏览器与桌面值守。下面的命令各运行 1 小时，使用新建的回环预览服务、独立配置和 64 个模拟 Worker。只检查界面，不启动计算任务。

```powershell
$app = 'build_dev/gui-v3/ecm_gui_v3.exe'
$out = 'data/experiments/gui-v3-review/browser'
node test/gui/v3/browser.cjs $app $out --soak 3600
node test/gui/v3/browser.cjs $app $out --desktop-soak 3600
```

时长为 30 至 86400 的整数秒。180 秒可快速遍历两轮，1 小时及以上每 5 分钟切换一次，依次检查总览全展开、耗时矩阵、Worker 详情、设备监控、详情侧栏和专业值守。每次打开详情侧栏都切换固定状态，分别检查完整性能栏和窄仪表带。测试同时检查 2560 × 1440 视口、界面时钟、64 行数据、W10 的 CPU 字段、图表数量和页面异常。

桌面测试用隔离的 WebView2 实例模拟前台绘制，避免隐藏宿主触发后台限速。桌面值守通过键盘激活按钮，Edge 值守与独立的 `--desktop` 测试使用鼠标点击。两端各自输出首轮截图、逐次观测 `samples.jsonl` 和结束汇总 `summary.json`。比较脚本堆用量时应按界面分组，使用每个时段切换后请求垃圾回收的首个样本。样本不包含完整进程内存。

#### GUI v2 桌面子项

用 `python -B test/gui/v2/run_all.py --list --no-pause` 列出 19 个子项。下表使用桌面脚本的名称，调度器只记录一个 `gui.v2.desktop` 任务。启动参数见 [GUI v2 模拟与桌面](#gui-v2-模拟与桌面)。

| 子项 | 检查内容与可发现的问题 |
|---|---|
| `state` | 检查默认值、保存与重读，发现偏好丢失、无效皮肤路径未正确处理。与 `quick` 的生成文件检查分开运行 |
| `app` | 运行应用模拟，覆盖上表 `gui.v2.simulation` 的流程。单独排查该项无需操作桌面 |
| `ownership` | 检查等价路径、队列分区的互斥与释放，发现路径别名绕过占用检查、退出后仍无法接管 |
| `startup-dispatch` | 用便携目录和模拟 Worker 检查启动分派，发现漏启动、重复分派或多余的能力探测 |
| `ntt-progress` | 检查恢复任务和批次进度，发现总量、已完成计数或预计剩余时间错位 |
| `dx11-host` | 检查 DX11 宿主创建窗口和退出，发现启动失败、进程异常或无法按时关闭 |
| `pages` | 在不同宽度和语言下渲染页面，检查页面切换和布局状态，发现特定组合下页面无法正常呈现 |
| `interaction` | 发送点击与滚轮输入，核对界面状态和停止请求，发现控件未响应或操作送错目标 |
| `usability` | 检查拖动、语言偏好和重启行为，发现界面操作无效或设置未保留 |
| `shell` | 检查平台窗口、控制器和桌宠窗口协作，发现窗口状态和控制状态不一致 |
| `presentation-zh-dark`、`presentation-zh-light`、`presentation-en-dark`、`presentation-en-light` | 分别验证中文深色、中文浅色、英文深色和英文浅色下的 Worker 标签、日志、设置及界面显隐，定位只在特定语言或主题出现的问题 |
| `pet-runtime` | 只执行 `anchor`，检查桌宠相对主窗口的位置。空闲和贴边悬浮要另选[桌宠专项](#gui-与浏览器专项) |
| `pet-skins` | 检查皮肤切换、七种情绪、热重载和持久化，发现仍显示旧缓存或重启后皮肤回退 |
| `chart-single-viewport`、`chart-multi-viewport` | 分别在单视口和多视口检查图表拖动及边界，定位移出主窗口时的行为差异 |
| `minimized` | 在 NVML 关闭和开启时采集最小化后的各线程 CPU 数据。检查采样流程，没有 CPU 占用率或功耗的数值通过门槛 |

单独复查四种语言与主题组合时，可在交互桌面运行下面的命令。

```powershell
python -B test/gui/v2/run_all.py --exe build_local/app-gui-tests/ecm_gui_v2.exe --only "presentation-*" --no-pause
```

桌面套件不覆盖 Vulkan，也不能证明所有像素、翻译或帧率符合预期。需要对照画面时查看子项保存的截图和日志。

## 组合与筛选

```powershell
python -B test/run.py --list standard
python -B test/run.py --list --requires desktop
python -B test/run.py architecture io.config
python -B test/run.py standard --requires cmake
python -B test/run.py primenet.simulation --match profile_refresh --bin build_local/bin
python -B test/run.py packaging.contracts --match test_source_archive_excludes_private_test_data
python -B test/run.py architecture.cuda --match test_consumer_isolation
```

- **多个目标取并集**，按选择顺序保留第一次出现的任务。`architecture io.config` 选中两个架构任务和两个配置任务。`io.generated` 属于 `io`，不会被 `io.config` 选中。
- **领域前缀按点分段**。执行 `build` 只跑 `build.directories` 和 `build.local.reuse`。`--list build` 还会显示三个手动构建任务。同理，`packaging` 只运行 `packaging.contracts`。需要核验实际包时显式选择 `packaging.bundle`。
- **`--requires` 按单个标签过滤**，如 `windows`、`linux`、`bin`、`native-bin`、`gui-bin`、`gui-v3-bin`、`node`、`desktop`、`package`、`powershell`、`git`、`cmake`、`make`、`msvc`。运行时未给目标仍从 `quick` 筛选。查所有任务用 `--list --requires <标签>`。过滤后没有任务会报参数错误。
- **`--match` 只适用于筛选后恰好一项且支持 unittest 的任务**。遵循 `unittest -k` 的子串或通配符匹配，通配符建议加引号。`--list` 只列任务，无法确认子用例是否命中。实际运行匹配到零项会报 `ERROR`。
- **`--offline` 和 `--headless`** 分别跳过带 `network` 和 `desktop` 标签的已选任务，跳过计入 `SKIP`。当前没有 `network` 任务。这两个选项只影响调度，不会禁用系统网络，也不会隔离桌面。需要单纯缩小范围时使用任务名或 `--requires`。
- **`--timeout`** 是每项任务的超时秒数，默认 `600`，只接受正整数。超时会尝试结束进程树，后续任务继续执行。子脚本自身的超时限制仍然有效。

## 准备运行环境

下表的路径参数中，`--manifest` 接收文件，其余接收目录。显式相对路径以调用命令时的工作目录为准。调度器按路径使用已有程序，修改源码后请先重建受影响的目标，并确认所选目录指向本次构建。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--bin` | `build_local/bin` | `application.cli` 和 `primenet.simulation` 使用的宿主目录。Windows 下需要 `ecm.exe`、`gmp-10.dll`、`gwnum.dll`，其他平台查找 `ecm` |
| `--native-bin` | `build_local/test-system` | `native` 五项已编译程序所在目录，按所选任务逐项检查 |
| `--gui-bin` | 沿用 `--bin` | GUI v2 辅助程序所在目录。`gui.v3.*` 桌面与浏览器测试使用 GUI v3 宿主目录。`gui.v3.service` 和 `gui.v3.workflow` 另用 `--bin` 指定模拟 Worker 所在目录 |
| `--release-dir` | 需指定 | 同时含解包目录、ZIP 和校验文件的发布根目录 |
| `--manifest` | 需指定 | 对应的 `package-manifest.json`，版本必须匹配当前源码 |

### Windows 标准回归

已有完整本机构建时使用 `standard --bin build_local/bin`。只有 CPU 本机构建时可用 `standard --bin build_local/cpu/bin`。没有宿主时先按[构建入口](../docs/usage/BUILD.md#构建入口)准备对应目录。调度器不会替你编译宿主，`io.toml` 会自己编译测试夹具。

Windows 子脚本通过 `powershell.exe` 执行。请确认命令行可找到 Git 和 CMake，Visual Studio 已安装 x64 C++ 工具链。`io.toml` 从系统盘的 Visual Studio 标准安装目录查找 `VC/Auxiliary/Build/vcvars64.bat`。只跑一个任务时按该任务的依赖准备即可。

```powershell
python -B test/run.py build.defaults build.cuda.identity
python -B test/run.py standard native gui.v2.simulation --bin build_local/bin --native-bin build_local/test-system --gui-bin build_local/app-gui-tests --offline --headless
```

第二条需要先准备下面两组测试程序，当前共选中 21 项。Linux 构建身份检查在 Linux 上另行运行 `python3 -B test/run.py build.linux.identity`。

### GPU Stage2 参数解析

`application.cli` 默认验证 CPU 宿主和精简配置。修改 GPU 入口、`--cpu-isa` 或队列参数时，可用下面的命令在 Windows 上单独验证实际 DLL。`--bundle` 指向本次构建的部署目录，输出使用新目录。

```powershell
$cliOut = "data/experiments/tests/stage2-cli-$([guid]::NewGuid().ToString('N'))"
python -B test/application/test_stage_cli.py --smoke --bundle build_local/opencl/bin --gpu-backend opencl --output $cliOut
```

这会先执行原有 9 项查询，再运行 10 项 Stage2 模块检查。检查默认配置缺失、空文件、非法配置、显式指令集开关、队列传参、缺值和未知选项。切换到 CUDA 时将目录改为 `build_local/cuda/bin`，同时传 `--gpu-backend cuda`。测试将宿主、指定 DLL 和相应运行库复制到隔离目录，仅请求帮助或验证参数错误，不运行计算任务。需要本机能够加载对应 DLL。

### 编译原生测试程序

在已配置 MSVC、CMake、OpenCL、OpenSSL、GMP 和旧 GUI 依赖的 Windows 开发环境下执行。根工程通过 `ECM_BUILD_TESTS` 启用 [test/CMakeLists.txt](CMakeLists.txt) 中的目标，旧 GUI 测试目标还要求 `ECM_BUILD_GUI=ON` 和 ImGui 源码。

```powershell
. ./tools/build/internal/build_directory.ps1
Initialize-EcmBuildDirectory build_local/test-system
cmake -S . -B build_local/test-system -DECM_BUILD_TESTS=ON -DECM_BUILD_TOOLS=OFF -DECM_BUILD_GUI=ON
cmake --build build_local/test-system --config Release --target worktodo_sections_test ecm_gui_gen_test ecm_gui_log_parse_test ecm_gui_results_test ecm_gui_controller_test ecm_primenet_fixture
```

前五个目标对应 `native`。最后一个用于下面的模拟 HTTP 验证。多配置生成器通常将程序放在 `Release/` 子目录。可先查找测试程序，再传入它们实际所在的目录。

```powershell
Get-ChildItem build_local/test-system -Recurse -Filter worktodo_sections_test.exe
$native = 'build_local/test-system'
python -B test/run.py native --native-bin $native
python -B test/run.py gui.legacy.controller --native-bin $native
```

### PrimeNet 离线验证

`primenet.simulation` 覆盖[模拟响应下的业务流程](#primenet-模拟子项)。要检查具体请求、异常响应和回执处理，单独运行 [HTTP 测试](primenet/test_primenet_http.py)。这组测试不计入 `standard`，无需真实账号和外部服务。按上一节编译结果调整路径。

```powershell
python -B test/primenet/test_primenet_http.py --fixture "$native/ecm_primenet_fixture.exe"
```

`--fixture` 只接受 `ecm_primenet_fixture`。需要本地工作程序往返时，另加 `--worker-exe build_local/bin/ecm.exe`。省略它时，依赖实际工作程序的用例会跳过。隔离方式与模拟范围见 [PrimeNet 离线验证](../docs/usage/PRIMENET.md#本地状态和离线验证)。

HTTP 夹具使用 unittest 自带的 `-k` 筛选。下表每个筛选词只是该类故障的一个示例。比如只查异常响应是否会被当作回执，可以运行以下命令。

```powershell
python -B test/primenet/test_primenet_http.py --fixture "$native/ecm_primenet_fixture.exe" -v -k http_faults
```

| 检查范围 | 能发现的问题举例 | `-k` 示例 |
|---|---|---|
| 注册、偏好与多 Worker 回执 | 重试时漏传 Worker 数，另一个 Worker 的回显被当成本次确认，冲突被过早清除 | `wrong_worker_echo` |
| 任务领取和恢复 | 收到不符合本地限制的任务后仍写入队列，回执丢失后错误恢复，冲突任务仍补领 | `assignment_guard` |
| 进度和积压控制 | 以错误 Worker 身份上报，进度请求过密，损坏的保存点被解释为零进度 | `progress_uses_original_worker` |
| 结果和 proof | 不同结果共用回执，分块续传重复确认结果，无效响应仍允许上传 | `proof_resume` |
| 通信失败与重试 | 拒绝后仍重放，HTTP 异常被当作提交成功，错误诊断泄露身份信息 | `http_faults` |
| 本地工作程序往返 | 真实工作程序写出的结果和 proof 无法被后续流程接收。此项需要 `--worker-exe` | `native_worker_proof_round_trip` |

### GUI v2 模拟与桌面

常规 GUI 交付目录可能缺少测试程序。先在独立目录构建辅助程序，再把 `--gui-bin` 指向该目录。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/build/internal/build_gui_v2.ps1 -BuildDir build_local/app-gui-tests -TestHelpers
python -B test/run.py gui.v2.simulation --gui-bin build_local/app-gui-tests
```

模拟任务需要 `ecm_gui_v2_app_test.exe` 和 `ecm_gui_v2_fake_worker.exe`。桌面任务额外需要 `ecm_gui_v2.exe`、`ecm_gui_v2_state_test.exe`、`ecm_gui_v2_owner_probe.exe` 及相邻运行资源。先查看子项，确认可占用交互桌面后再运行第二条命令。

```powershell
python -B test/gui/v2/run_all.py --list --no-pause
python -B test/run.py gui.v2.desktop --gui-bin build_local/app-gui-tests --timeout 2400
```

这里的 `2400` 秒限制整个桌面任务。直接运行 [DX11 套件](../docs/usage/GUI_V2.md#一键-dx11-测试)时，其 `--timeout` 按子项计时，`--only` 可筛选窗口场景。旧 GUI、Vulkan 和浏览器素材各有独立入口。

## 发布包验证

先按[完整发布说明](../docs/usage/BUILD.md#完整发布与按需加载)生成交付物。`--release-dir` 指向各包的共同父目录，`--manifest` 指向同次构建的清单。使用自定义 `-BuildRoot` 或 `-OutDir` 时替换下列路径。

```powershell
$packages = 'release'
$manifest = 'build_dev/unified-release/components/package-manifest.json'
python -B test/run.py packaging.bundle --release-dir $packages --manifest $manifest
python -B test/run.py release --bin build_local/bin --release-dir $packages --manifest $manifest
```

第一条只验包。第二条已包含第一条，还会在 `--bin` 指定的宿主上执行标准回归。两条按需要选一条即可。`--bin` 和 `--release-dir` 对应不同输入。

- 清单中的 `profiles` 必须非空，版本需匹配 [program_version.h](../include/ecm/platform/program_version.h)。发布目录应包含解包目录、`ecm-elf-<版本>-<profile>-win-x64.zip` 和相应的 `.zip.sha256`。
- `packaging.contracts` 验证打包规则。`packaging.bundle` 逐个核对清单所列的包、必需成员、资源、源码归档和摘要。单个 profile 通过，只能说明该 profile 已检查。
- 静态检查不会启动包中程序。需要验证在新路径运行时，可直接调用 [test_release_bundle.py](packaging/test_release_bundle.py)，传 `--release`、`--manifest` 和 `--output <新目录>`，省略 `--static-only`。真实硬件、驱动兼容和干净系统验收另行执行。

## 结果与重试

一次执行对应一个 `Report:` 路径，默认在 `data/experiments/tests/<UTC时间>-<随机后缀>/`。用控制台打印的路径定位本次运行。`--list` 不执行任务，也不创建报告。

| 位置 | 内容 |
|---|---|
| `summary.json` | 目标、筛选条件、超时、平台、输入路径、`passed` 和 `total`，以及每项的 `name`、`status`、`seconds`、`detail` |
| `<任务名>/stdout.log` 和 `stderr.log` | 已启动任务的标准输出和错误输出。unittest 的详细用例通常在 `stderr.log` |
| `<任务名>/result/` | 接受独立输出目录的任务生成的报告、日志或截图。发布包明细在 `packaging.bundle/result/result.json` |
| `build_local/tests/<同一运行目录名>/` | `io.toml` 的编译文件、`build.log` 和测试产物，位于报告目录之外 |

用 PowerShell 查看指定报告中所有未通过的任务。把 `$report` 换成控制台打印的实际目录。

```powershell
$report = 'data/experiments/tests/<本次运行目录名>'
$summary = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $report 'summary.json') | ConvertFrom-Json
$summary.results | Where-Object { $_.status -ne 'PASS' } | Format-Table name, status, seconds, detail -Wrap
```

### 状态和退出码

| 状态 | 含义和排查顺序 |
|---|---|
| `PASS` | 该任务通过。核对所选任务、筛选条件和用例数量 |
| `FAIL` | 子进程非零退出，或发布结果不完整。先看 `detail` 和两份日志 |
| `BLOCKED` | 平台、工具、程序或发布输入缺失，或发布清单版本不匹配。先修正环境与路径 |
| `SKIP` | 调度条件排除、桌面任务未显式选择，或 unittest 有子用例跳过。确认所需覆盖是否实际执行 |
| `TIMEOUT` | 超过单任务时限。检查最后的输出、环境与子程序进度 |
| `ERROR` | 未发现 unittest 用例、清单无效、读取失败或进程启动异常等。先核对筛选和文件格式 |

执行完成后，全部任务 `PASS` 返回 `0`，有任一非通过状态返回 `1`。未知目标、空选择、非法超时或不支持的 `--match` 等参数错误返回 `2`。`8/8 passed` 只表示当次所选的 8 项任务全部通过。

### 只重试未通过的任务

```powershell
python -B test/run.py --failed --list
python -B test/run.py --failed --bin build_local/bin --timeout 900
```

- `--failed` 读取 `data/experiments/tests/*/summary.json` 中**修改时间最新**的一份，选择全部非 `PASS` 任务。上次全部通过时直接返回 `0`。执行其他测试后，重试依据可能已改变。
- 不能同时传入目标。默认沿用上次的 `--match`，可显式覆盖。路径、超时、`--requires`、`--offline` 和 `--headless` 按本次参数处理。重试会创建新报告，原始证据保留。
- 带 `desktop` 的任务必须再次以完整任务名称显式调用，例如 `gui.v2.desktop` 或 `gui.v3.browser`。`--failed` 不能代替这次显式选择。需要重跑较早的报告时，读取其中的任务名和路径，用完整任务名重新执行。

## 专项测试

以下入口独立调用，结果不计入 `test/run.py` 的汇总或 `--failed`。按需用 `python -B test/<目录>/<脚本> --help` 或 `Get-Command <脚本路径> -Syntax` 确认参数。每次为每个场景指定独立的新目录，证据保存在 `data/experiments/tests/` 或该专项约定的目录。

可按功能进入 [CPU](backend/cpu/)、[CUDA](backend/cuda/)、[OpenCL](backend/opencl/)、[XDNA](backend/xdna/)、[跨程序交接](sync/)和[诊断](diagnostics/)目录。PRP-CF 队列与提交测试见 [PRP-CF 测试](../docs/usage/PRP_CF.md#测试)，旧 GUI 的自检和模拟工作程序见[构建与独立验证](../docs/usage/GUI.md#构建与独立验证)。

### 任务与队列夹具

CPU Stage1 进度统计与 GPU 速度窗口共用[原生测试](stage1/stage1_gpu_progress_test.cpp)。运行 `powershell -File test/build/native/build_stage1_gpu_progress.ps1 -Build build_dev/build_cpu_progress`，再运行 `build_dev/build_cpu_progress/stage1_gpu_progress_test.exe`。用固定时间和进度值检查四批合计 0.632 条、乱序和重复回调、部分恢复、批次替换、综合速度与尾批 ETA。`gui.v2.simulation` 另验整数完成数、等效进度、未知 ETA 和旧版输出兼容。

用 `python -B test/application/test_worker_cpu_resources.py --binding-only --stage1 build_local/cpu/bin/ecm.exe --cpu-stage2 build_local/cpu/bin/ecm.exe --out <新目录>` 在至少三个连续可用逻辑 CPU 的环境中核对 Stage1 线程池、Worker 通用硬件覆盖和逐线程绑定顺序。该模式只启动 CPU Stage1。`gui.v2.simulation` 还覆盖多个 CPU 批次乱序上报、加权进度、范围缺口、重复编号拒绝和点击箭头展开与收起。

同名队列回归会同时启动两个 CPU Worker，分别暂停后完成无编号任务，检查未关联提示。只保留第二份的 `.2.bak.ckpt`，由第三个 Worker 恢复无 AID 的相同请求。另查编号与整数、科学计数法 B1 的区分、重复 AID 拦截及运行中移除 AID 的最终队列和完成记录。

用 `python -B test/stage1/test_stage1_handoff_modes.py --build build_local/cpu/bin --out <新目录>` 运行 [CPU 交接测试](stage1/test_stage1_handoff_modes.py)。Edwards 与 Montgomery 分别检查分批开关、并发完成、投递失败后增加或减少数量，以及结果发布失败后缩减到已完成数以下。双线程场景在至少两个 PART 发布后发送暂停请求，把目标从 96 改为 1，核对断点保留范围和已发布内容。覆盖固定 sigma 拒绝错配、随机序列保留、连续修改请求和再次启动。逐项核对保存顺序、PART 范围和最终行。并行任务还检查完成进度只输出一次，等效工作量等于总数、ETA 为零且无残留活动批次。Edwards 还运行 CPU Stage2，逐条核对记录编号并再次启动检查重复领取。指定 `--stage2` 另测宽位接收端。GPU NTT 的批次上限和原生快照用[专用测试](stage1/test_stage1_ntt_curve_limit.py)验证。

[Stage1 构建脚本](build/native/build_stage1_task_contract.ps1) 通过 `-WorkerBuild` 读取工作程序的 `stage1_local_manifest.json`，复用主机工具链和 GMP。单任务测试用模拟回调验证真实的任务层。`-QueueWorkflow` 调用[主机 I/O 构建脚本](build/native/build_stage1_host_io.ps1)，直接验证队列、恢复和文件交接。每次用 `-Build` 指定一个新的构建目录。

| 场景 | 构建选项与程序 | [运行脚本](stage1/test_stage1_contract.py)参数 |
|---|---|---|
| 单任务（Windows 27 个场景，其他平台的运行列表有 25 个） | 默认构建 `stage1_task_contract.exe` | `--contract task --exe <夹具> --output <新目录>` |
| 主机队列与文件 I/O | 增加 `-QueueWorkflow`，生成 `stage1_host_io_contract.exe` | `--contract queue --exe <夹具> --output <新目录>` |

两组都使用 `python -B test/stage1/test_stage1_contract.py` 启动，不需要 GPU。单任务用例逐进程运行，每项单独生成日志。队列组运行一次完整的主机 I/O 测试，在 `host_io.log` 中核对 P−1 编辑和主流程两个通过标记。脚本还会核对退出码和可执行文件摘要。`result.json` 只记录已通过的子项，`complete` 表示整组是否完成。

| 组别 | 子项名 | 检查内容与能发现的问题 |
|---|---|---|
| 单任务 | `concurrent_append`、`complete`、`factor` | 正常完成、提前收尾和同时追加任务时，发现更新覆盖新行、结果未正确落盘 |
| 单任务 | `bad_begin`、`prepare`、`legacy_failure`、`throw` | 检查起始状态、准备失败、旧回调失败和异常，发现失败被当成完成或仍推进任务 |
| 单任务 | `publication`、`stop`、`stop_publication`、`save_failure` | 检查停止、保存、发布及其失败顺序，发现未保存便确认进度、停止掩盖写入错误 |
| 单任务 | `execution`、`execution_stop`、`persistence`、`persistence_stop`、`device`、`device_stop` | 核对执行、持久化、设备故障的分类，以及同时收到停止信号时返回的状态 |
| 单任务 | `typed_complete`、`typed_no_point`、`typed_partial_point` | 核对完整结果、没有有效点及混合结果。Edwards 的 `IDENTITY` 与 `POINT` 按原始 sigma 保留，检查记录数量、顺序、状态及校验。 |
| 单任务 | `typed_degenerate`、`typed_invalid` | 合法退化曲线不写记录，下一条仍使用原 sigma。若退化曲线携带非零坐标，任务必须报告执行失败并保留恢复状态。 |
| 单任务 | `selection_snapshot`、`cpu_policy_snapshot`、`cpu_policy_unavailable` | 用检查点读取接口核对完整任务身份和实际选型。环境变化不能改写已冻结选型，不可用的 CPU 策略须在写文件前报错。 |
| 单任务 | `alias_save_internal`、`alias_save_submission` | 在 Windows 上检查大小写不同但指向同一文件的存档与结果路径，必须在计算前拒绝，不能改写输出。 |
| 队列 | [`host_io`](stage1/stage1_host_io_contract.cpp) | 读取 PRP、P−1 和 ECM 队列，验证任务编辑、完成凭据恢复、重复行处理及最后一个同名 Worker 分区的追加位置。错误表现包括错删记录、重放两次、分区空行丢失。 |
| 队列 | 同一 `host_io` 进程的交接检查 | 验证实际保存范围、先交付文件后投递任务、P95 重试与去重、冻结前缀和备份。可发现下游看到不完整文件、修改配置后投递到错误路径、未确认投递丢失。 |

### 读写与并发

[读写与并发测试构建](build/native/build_io_contract.ps1) 用 `-Target` 选择 `file_lock_delete_pending`、`resource_leases`、`shared_writer_contract`、`publication_contract`、`result_batch_contract` 或 `storage_concurrency`，用 `-Build` 指定独立目录。后四项复用 `-WorkerBuild` 对应的工具链和 GMP，`resource_leases` 和 `result_batch_contract` 还需要 `-Evidence`。

| `-Target` | 检查内容与能发现的问题 |
|---|---|
| [`file_lock_delete_pending`](io/file_lock_delete_pending.cpp) | 区分锁文件等待删除与永久权限拒绝，发现短暂冲突导致下一位写入者失败或权限错误无法及时返回 |
| [`resource_leases`](io/test_resource_leases.py) | 检查多个进程争用同一资源及路径别名，发现重复占用、释放后仍被锁定或原文件受损 |
| [`shared_writer_contract`](io/shared_writer_contract.cpp) | 检查多进程写入、标记失败和锁的生命周期，发现写入者重叠或进程退出后锁未释放 |
| [`publication_contract`](io/publication_contract.cpp) | 在文件刷新、替换与确认之间模拟失败，发现旧文件被提前替换、重试时丢失或重复记录 |
| [`result_batch_contract`](io/result_batch_contract.cpp) | 检查结果编码、批量追加、归档和中断后重试，发现重复追加、破坏已有内容或覆盖其他任务的结果 |
| [`storage_concurrency`](io/storage_concurrency_contract.cpp) | `cache-race` 和 `cache-bounds` 核对并发更新、缓存边界和损坏拒绝。`exponent-share` 分别关闭和开启磁盘缓存，检查一个构建者、三个等待者复用同一结果，且各自收到最终进度。`outbox-race` 和 `outbox-failures` 验证交接记录竞争与写入失败恢复。 |

构建成功仅表示已生成夹具。运行时按目标传入独立目录或测试输入，不能用编译结果代替场景结果。

### Stage1 与 Stage2 专项入口

以下入口每次运行一个场景。除表中说明的例外，均需 `--output <新目录>`。主机夹具与 CPU 分配检查可独立运行。设备场景要先准备相应程序、设备和输入。涉及特定硬件或历史输入的检查，不会随常规集合自动启动。

| 目录与入口 | 场景 | 输入与限制 | 检查内容与能发现的问题 |
|---|---|---|---|
| [stage2/test_stage2_memory.py](stage2/test_stage2_memory.py) | `--case` 选 `initial`、`owner`、`workspace` | MSVC，分别验证启动分配、所有权和工作区，可用 `--vcvars` 指定环境脚本 | `initial` 检查启动时的分配与释放，`owner` 检查对象持有的分配，`workspace` 核对临时工作区。用错误尺寸记录验证检查能报错。不能据此估算实机峰值 |
| [stage1/test_pm1_stage1_tune.py](stage1/test_pm1_stage1_tune.py) | `--device 0`，按文件顺序运行 | CUDA 程序和空工作区 | 验证调优表读写、异步补位、独立暂停恢复、交接和队列边界。显式使用 `queue_order="file_order"`，使 Stage2 行成为交接边界 |
| [stage1/test_stage1_ntt_production.py](stage1/test_stage1_ntt_production.py) | `--edwards-naf-only --device 0` | CUDA 程序和空工作区 | 对照主机与 GPU 建表的保存点、三频谱和四频谱布局、旧内存项迁移、整批显存拒绝、主机内存限额下的分批和改变窗口后的断点恢复 |
| [stage1/test_ntt_probe.py](stage1/test_ntt_probe.py) | `--case` 选 `coop-outer`、`small-roots`、`tensor-goldilocks` | 传 `--exe` 指向对应探针。前两项支持 `--short-reduce 0` 或 `1`，后两项读取同目录的 `manifest.json` | `coop-outer` 核对模式和对照日志，`small-roots` 检查分组有无缺失、重复或计数错误，`tensor-goldilocks` 分开检查基础运算和分块日志。三者均检查注入故障能否被识别 |
| [stage1/test_edwards_gpu_checks.py](stage1/test_edwards_gpu_checks.py) | `--case` 选 `boundaries`、`metadata`、`small-primes` | 传 `--stage1` 和 `--stage2`。仅 `metadata` 还需 `--probe` | `boundaries` 检查输入越界及发布失败后的队列，`metadata` 检查保存点与结果中的曲线类型、参数及设备标记，`small-primes` 检查交接、复用与回退计数及非法组合 |
| [stage2/test_stage2_host_fixtures.py](stage2/test_stage2_host_fixtures.py) | `--fixture` 选 `runtime`（默认）、`point-backends`、`bounds`、`phase-model`、`d-search`、`probability`、`tune-format` | MSVC 主机夹具，可指定 `--vcvars`。仅 `phase-model` 可传 `--profile` | `runtime` 检查样本合并和上限，`point-backends` 检查后端记录隔离，`bounds` 检查实际执行边界与记录是否相符。其余四项见下表 |
| [stage2/test_stage2_allocation_events.py](stage2/test_stage2_allocation_events.py) | `--case` 选 `ntt`、`s4`、`giant` | MSVC，CPU 分配事件检查。仅 `giant` 可传 `--ledger-matrix` 和 `--regression-source` | `ntt` 回放分配请求，发现请求遗漏或次序变化。`s4` 检查资源释放顺序和错误模型能否被拒绝。`giant` 检查容量记账、提前释放后再次申请点缓冲、保留数据与重复申请，可另核对外部记录和历史回归样本 |
| [stage2/test_stage2_device_checks.py](stage2/test_stage2_device_checks.py) | `--case` 选 `device_seed`、`mersenne` | 传 `--exe` | `device_seed` 核对开关与实际执行、分段和传输计数。`mersenne` 比较输出，检查不适用时的回退以及注入错误是否被拒绝 |
| [stage2/test_stage2_batch_checks.py](stage2/test_stage2_batch_checks.py) | `--case` 选 `fold_flat`、`gfinv_batch` | 可用 `--exe` 指定程序 | `fold_flat` 核对批处理前后的结果与日志计数，`gfinv_batch` 检查请求数和异常输入的回退。可发现结果不一致或错误注入未触发预期诊断 |
| [stage2/test_stage2_leaf_checks.py](stage2/test_stage2_leaf_checks.py) | `--case` 选 `device_gleaf`、`small_prime` | 传 `--exe` | `device_gleaf` 对照重复执行与缓存变化，发现误用旧结果。`small_prime` 检查结果有效性和重复性，确认故意破坏校验数据时程序报错 |
| [stage2/test_stage2_tree_checks.py](stage2/test_stage2_tree_checks.py) | `--case` 选 `groot_device`、`scaled_gpu` | 可指定 `--exe`。仅 `groot_device` 支持 `--carry-only`。省略输出路径时在 `data/experiments/tests/` 下创建独立目录 | `groot_device` 检查设备路径、回退及相关校验，`scaled_gpu` 对照多个窗口的结果和复用记录。可发现路径未启用、输出不一致或复用计数错误 |
| [stage2/test_stage2_fold_checks.py](stage2/test_stage2_fold_checks.py) | `--case` 选 `fold_device`、`root_fold`、`resident_checks` | 传 `--exe`，运行设备测试。回放已有 CSV 见下方日志回放入口 | `fold_device` 对照主机和设备结果，`root_fold` 检查阶段交接与回退，`resident_checks` 核对常驻模式的抽查和进位记录。可发现漏检、传输异常或残留待处理项 |
| [stage2/test_stage2_fallbacks.py](stage2/test_stage2_fallbacks.py) | `--case` 选 `chunk_budget`、`phase_trim` | 传 `--exe`、`--reference-check`。先校验已有报告、输入和日志摘要，再在新目录重放 | `chunk_budget` 检查预算受限时的分配回退，`phase_trim` 检查阶段回收与分配失败后的行为。发现引用了不同输入、回退后结果变化或错误结果仍被发布 |
| [stage2/test_stage2_tune_profiles.py](stage2/test_stage2_tune_profiles.py) | `--case` 选 `prediction`、`wide` | 传 `--exe`、`--save`、`--profile`、`--device`。前者还需 `--rejected-profile`，后者可传 `--target-bits` 和 `--expect-carrier` | `prediction` 检查实测优先级与无效配置拒绝，`wide` 核对指定规模下的执行记录和预期路径。可发现错误采纳旧记录、实际执行偏离计划或输入文件被改写 |
| [stage2/test_stage2_auto_gpu.py](stage2/test_stage2_auto_gpu.py) | `--case` 选 `seed`、`reduce` | 传 `--exe` 和 `--study`，后者指向完成的矩阵目录。仅 `seed` 支持 `--reduce-backend` | `seed` 检查最低重复次数和只读复用，`reduce` 检查匹配范围和子进程继承。可发现强制运行的样本被误作自动选择依据，或跨范围套用未验证的记录 |

主机夹具中，以下四项可以继续区分模型、输入和文件格式问题。

| `--fixture` | 检查内容与能发现的问题 |
|---|---|
| `phase-model` | 检查预测和实测记录的优先级、缓存一致性与复用条件，发现预测覆盖实测数据或跨不兼容范围复用 |
| `d-search` | 用预设观测值核对搜索方向和候选选择，发现趋势判断颠倒、边界处提前停止或原因记录缺失 |
| `probability` | 用固定样本和边界输入核对返回值，发现偏离参考值、非有限值、超出有效区间或错误接受非法输入 |
| `tune-format` | 将样本写入配置后重新解析，核对设备名、批次分组和级别参数，发现字段丢失、分组错位或非法格式被接受 |

[Stage2 日志回放](stage2/test_stage2_reduce_runner.ps1) 读取既有证据。`-Scenario device_gleaf` 传 `-BaselineLog` 和 `-CandidateLog`，`fold_device`、`root_fold` 或 `resident_checks` 传 `-Results <CSV>`。

回放只测试日志判定逻辑，不会重跑设备。脚本先接受正常样本，再逐项篡改字段，验证判定逻辑能拒绝异常结果。`omitted_fnv` 是允许通过的对照项。

故障注入场景会检查预期的非零退出码和具体错误内容。排查时先看报错中的子项名，再看同名日志和 `summary.json`、`checks.json` 或 `result.json`。部分脚本只在完成后生成报告。保留首次失败目录，重试另选目录。

### Worktodo 生成与读回

在仓库根目录运行 [生成器回归](application/test_worktodo_pipeline.ps1)。使用 Windows PowerShell、Python、本机 MSVC 和 GMP。默认读取仓库内的 [两行样本](../tools/ecm_worktodo/assignment_sample.csv)，无需用户队列或外部服务。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File test/application/test_worktodo_pipeline.ps1 -KeepWork
```

37 项检查覆盖字段解析、去重与冲突、过滤顺序、因子合并、存档命名、排序、编码、开关别名和命令行转义。脚本通过 [原生测试](io/ecm_worktodo_test.cpp) 检查生成的 `ECM2`、`ECMSTAGE1` 和 `ECMSTAGE2` 每行的前缀、数量和解析结果，同时验证畸形行会被拒绝。编译失败或指定的样本缺失会返回非零退出码。

`-KeepWork` 将独立工作区保留在 `data/experiments/tests/` 下，失败目录自动保留。另传 `-FixtureRoot <目录>` 时使用同一组检查验证原有的六行 `sorted.csv` 和对应的 `worktodo_p95_stage2.txt`。历史样本留在原处，不参与默认回归。

### Prime95 实验工具

`python -B test/tools/test_prime95_runner.py -v` 单独检查 [Prime95 实验入口](../tools/prime95/README.md)。模拟日志覆盖提前结束、计时重复、阶段与任务身份不符、端点不匹配和恢复后的规划记录。P−1 用例检查工作行拆分、原存档保护、损坏或错配的 DONE 存档、两种 Stage2 日志和意外重跑 Stage1。用 Python 子进程验证正常采集、异常退出、超时清理和输出目录隔离。测试不需要安装 Prime95，不运行真实计算。

### 构建探针

以下脚本位于 [test/build/native/](build/native/)。每次用 `-Target` 选择一个目标。编译参数只对相应目标有效，使用 `-Build` 指定独立的构建目录。

| 构建入口 | 可选目标 |
|---|---|
| `build_stage2_experiment.ps1` | `baby_device`、`baby_wheel`、`point_coop`、`point_coop_chain`、`point_coop_ladder`、`point_coop_seed`、`point_mersenne`、`point_square`、`s4_warp` |
| `build_ntt_probe.ps1` | `ntt_carry_production`、`pm1_crt_square`、`pm1_exact_ntt`、`stage1_ntt_auto`、`stage2_giant_point`、`stage2_ntt_twist`、`stage2_pack_zero`、`stage2_two_axis`、`stage1_mersenne_ntt` |

`stage1_ntt_auto` 使用 CMake、Ninja 和正式 NTT 源组，独立链接 PRPLL、调优、选型和指数缓存。通过 `-ModuleBuild` 复用同架构的变换对象时，先检查编译选项、依赖与对象摘要。不要与正式工作程序共用构建目录。

`stage1_mersenne_ntt` 的 `--check-dictionary-budgets` 在 CUDA 设备 0 上直接传入字典字节上限，检查 1,000,000 和 2,000,000 字节下的准入、拒绝、额外工作区与主机回退。该入口还检查主机建表的容量边界。命令行参数 `stage1_gpu_memory_mib` 限制整个阶段的显存，包括字典和其他工作区。两类限额分别验证。

```powershell
.\test\build\native\build_ntt_probe.ps1 -Target stage1_mersenne_ntt -Arch sm_89 -Build build_dev/ntt_check
.\build_dev\ntt_check\stage1_mersenne_ntt.exe --check-dictionary-budgets
.\test\build\native\build_ntt_probe.ps1 -Target stage1_ntt_auto -Arch sm_89 -Build build_dev/ntt_auto -ModuleBuild build_dev/ntt_check
.\build_dev\ntt_auto\stage1_ntt_auto_probe.exe --version
```

### GUI 与浏览器专项

| 入口 | 场景与条件 | 检查内容与能发现的问题 |
|---|---|---|
| [test_host.py](gui/v2/test_host.py) | `--case` 选 `dx11`、`vulkan`、`viewport` 或 `failure-shutdown`。传 `--exe` 和 `--out`，后两项需要 `--layers`，关闭失败场景还需 `--worker` | `dx11` 检查实际加载的图形库及不应加载的计算库。`vulkan` 检查交换链重建和验证层报告。`viewport` 检查多视口验证错误。`failure-shutdown` 检查失败退出时的进程收尾和配置保护 |
| [test_pet_runtime.py](gui/v2/test_pet_runtime.py) | `--case` 选 `anchor`、`idle` 或 `edge-float`，传 `--exe` 和 `--out`，需要交互桌面 | `anchor` 检查定位，`idle` 检查空闲时暂停和唤醒后恢复绘制，`edge-float` 检查贴边行为。可发现位置漂移、无法恢复刷新或意外修改配置 |
| [test_web_assets.cjs](gui/v2/test_web_assets.cjs) | 用 Node.js、Playwright 和 Edge 运行。`--case` 选 `icons`、`skin-preview`、`pet-atlas` 或 `skin-assets`，传 `--out`，后两项还要传 `--input` 指定图集 HTML 或皮肤目录 | `icons` 检查图标清单、源码摘要、选择和预览。`skin-preview` 检查皮肤预览交互。`pet-atlas` 检查图集越界和裁剪引用。`skin-assets` 核对 PNG 尺寸、格式、摘要与元数据，发现素材不匹配 |

## 目录与维护

- `architecture/` 检查当前依赖、公开接口与模块职责。CUDA 专项边界检查在 `backend/cuda/`，C++ 源码读取辅助函数在 `support/cpp_source.py`。
- `application/`、`io/`、`sync/` 和 `primenet/` 按用户流程、格式、数据交接和通信归组。
- `stage1/`、`stage2/` 和 `backend/` 保留阶段及后端专项回归。`gui/legacy/` 和 `gui/v2/` 分别维护两个界面的测试。
- `fixtures/` 存放固定输入。`support/` 提供测试基础设施。`build/` 验证构建系统，`packaging/` 负责发布包。`diagnostics/` 和 `tools/` 分别验证诊断与开发工具。

### 新增测试

跨阶段的目录、子进程环境、日志和 JSON 写入复用 [support/stage_cli.py](support/stage_cli.py)。`run_logged` 保留原始返回码，超时也会保存已捕获的输出。各场景自行判断预期退出码、必需日志和断言。

[stage1/stage1_worker.py](stage1/stage1_worker.py) 处理可暂停的工作进程、停止信号和逐项记录。[stage2/stage2_probe.py](stage2/stage2_probe.py) 处理设备探针、运行文件复制和进程核对。需要实时日志的测试直接写入 `console.log`。采集脚本引入新的辅助文件时，同步核对源码包和证据中的来源清单。

优先在对应领域扩展已有用例，使用独立工作区和模拟数据。需要统一调度的任务在 `CASES` 登记稳定名称、参数、集合和运行条件，同时更新本页的任务清单和数量。用 `--list` 核对登记结果，再验证默认参数、显式参数和无效输入。保留原断言和独立失败定位。不要把依赖真实账号、用户文件或桌面交互的脚本放入默认集合。
