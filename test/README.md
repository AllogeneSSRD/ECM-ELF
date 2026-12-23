# 测试入口

从仓库根目录运行 `python test/run.py` 即可检查当前依赖边界、配置和调度器。需要 Python 3.11 或更新版本，入口只依赖标准库。`--list` 只列出已登记的任务，不会编译程序、打开窗口或创建报告。

```powershell
python test/run.py --list
python test/run.py quick
python test/run.py standard --bin build_local/bin
python test/run.py --list --requires desktop
python test/run.py --failed
```

## 选择范围

| 集合 | 检查范围 | 额外要求 |
|---|---|---|
| `quick` | 调度器自测、主流程依赖、配置元数据、旧配置迁移、配置和 GUI v2 状态及本地化生成物检查 | 默认集合，无需编译 |
| `standard` | 包含 quick，增加 CUDA 模块与探针依赖检查、CLI 基础查询、TOML 编译与往返、PrimeNet 离线模拟、GUI v2 预构建、构建目录保护、本地构建复用与部署校验及打包单测 | Windows、PowerShell、Git、CMake、MSVC 和包含 ecm.exe、gmp-10.dll、gwnum.dll 的运行目录 |
| `release` | 包含 standard，增加当前版本正式包的目录、ZIP、成员和摘要检查 | 用 `--release-dir` 和 `--manifest` 提供发布目录及配套清单 |
| `manual` | 手动选择的 Windows 原生测试、GUI 模拟、桌面测试和 Linux 构建标识检查 | 按任务准备原生测试程序或 Linux 编译环境 |

集合只包含 `test/run.py` 中 `CASES` 已登记的任务。需要指定设备、保存点、实验输入的专项脚本继续独立调用。发布集合做静态包检查，完整的发布构建、真实设备和桌面验收仍需按 [构建说明](../docs/usage/BUILD.md) 分别验证。

按领域或完整任务名选择，可同时指定多个。领域默认只包含 quick 和 standard 任务，避免意外启动桌面程序。`--match` 适用于单个 unittest 任务，使用 `unittest -k` 的子串或通配符规则。打包单测按 `packaging/test_*.py` 发现。匹配不到任何用例时报告错误。

```powershell
python test/run.py architecture io.config
python test/run.py primenet.simulation --match profile_refresh
python test/run.py packaging.contracts --match test_source_archive_excludes_private_test_data
python test/run.py native --native-bin build_local/test-system --offline --headless
python test/run.py gui.legacy.controller --native-bin build_local/test-system
python test/run.py gui.v2.simulation --gui-bin build_local/app-gui-tests
python test/run.py gui.v2.desktop --gui-bin build_local/app-gui-tests --timeout 2400
python test/run.py build.defaults build.cuda.identity
python test/run.py build.linux.identity
python test/run.py release --release-dir release --manifest build_dev/unified-release/components/package-manifest.json
```

## 原生与界面测试

`native` 一次执行下表五项，也可以按完整名称单独运行。`--native-bin` 默认为 `build_local/test-system`，指向已经构建完成的测试程序目录。调度器为结果与控制器测试提供新的输出目录。

| 任务 | 可执行文件 |
|---|---|
| `io.worktodo.sections` | `worktodo_sections_test.exe` |
| `gui.legacy.generator` | `ecm_gui_gen_test.exe` |
| `gui.legacy.log` | `ecm_gui_log_parse_test.exe` |
| `gui.legacy.results` | `ecm_gui_results_test.exe` |
| `gui.legacy.controller` | `ecm_gui_controller_test.exe` |

`--bin` 默认为 `build_local/bin`，`--gui-bin` 默认沿用 `--bin`。GUI 模拟需要 `ecm_gui_v2_app_test.exe` 与 `ecm_gui_v2_fake_worker.exe`，会使用本机回环连接。桌面套件还需要 GUI v2 主程序、状态测试、所有权探针及可交互的 Windows 桌面。请用实际测试构建目录替换示例目录。

## 结果与重试

每次执行在 `data/experiments/tests/` 下创建独立目录，`summary.json` 汇总任务与耗时。启动过的任务分别保留 `stdout.log` 和 `stderr.log`。TOML 测试的编译产物位于 `build_local/tests/` 对应运行目录。

- `--timeout` 设置单个任务的超时秒数，默认 600 秒。
- `--offline` 和 `--headless` 分别排除标记为联网、桌面的任务。标签用于调度，不会在操作系统层禁用网络。常规集合不发送真实 PrimeNet 请求。
- `--requires` 按单一依赖过滤任务，可以和 `--list` 一起使用。筛选后的结果只覆盖选择范围。
- `--failed` 重试最近一次报告中未通过的任务，沿用 `--match` 筛选。自定义路径和超时需重新指定。桌面任务须再次显式指定完整名称。
- 所选任务全部 `PASS` 时返回 0。断言失败或程序非零退出为 `FAIL`，缺少依赖为 `BLOCKED`，未执行或子用例跳过为 `SKIP`，超时为 `TIMEOUT`，调度或发现异常为 `ERROR`。任何未通过任务都使本次执行返回非零。

## 编译测试程序

原生测试使用根 CMake 工程。以下命令在已配置编译工具链、OpenCL、OpenSSL、GMP 和 GUI 依赖的 Windows 开发环境下执行。首次创建构建目录时先设置其内部忽略规则。

```powershell
. ./tools/build/internal/build_directory.ps1
Initialize-EcmBuildDirectory build_local/test-system
cmake -S . -B build_local/test-system -DECM_BUILD_TESTS=ON -DECM_BUILD_TOOLS=OFF -DECM_BUILD_GUI=ON
cmake --build build_local/test-system --config Release --target worktodo_sections_test ecm_gui_gen_test ecm_gui_log_parse_test ecm_gui_results_test ecm_gui_controller_test ecm_primenet_fixture
```

将 `--native-bin` 指向可执行文件实际目录。多配置生成器通常还需在目录末尾加 `Release/`。PrimeNet 模拟 HTTP 验证单独运行 `python -B test/primenet/test_primenet_http.py --fixture <模拟程序路径>`，只接受 `ecm_primenet_fixture`。加上 `--worker-exe build_local/bin/ecm.exe` 可验证两个离线工作程序往返场景。

`build/native/build_io_contract.ps1` 用 `-Target` 选择 `file_lock_delete_pending`、`resource_leases`、`shared_writer_contract`、`publication_contract`、`result_batch_contract` 或 `storage_concurrency`。用 `-Build` 传入独立构建目录。后四项要求 `-WorkerBuild` 指向含 `stage1_local_manifest.json` 的工作程序构建目录。`resource_leases` 与 `result_batch_contract` 还要传入 `-Evidence`。

## 专项测试

先按表选择入口和场景，再用 `--help` 或 PowerShell 的 `Get-Command <脚本路径> -Syntax` 查看参数。除 `architecture.cuda` 外，下表各项都需要显式调用。每个原生场景使用单独的新输出目录。

| 用途 | 入口和选择方式 | 运行条件 |
|---|---|---|
| CUDA 模块与依赖 | `python -B test/run.py architecture.cuda`，可加 `--match test_consumer_isolation` | CMake，无需设备或旧 Git 提交 |
| Stage1 队列与任务 | `test/stage1/test_stage1_contract.py --contract queue` 或 `--contract task`，均传 `--exe` 和 `--output` | 各自的主机夹具，构建见[构建说明](../docs/usage/BUILD.md) |
| Stage2 内存 | `test/stage2/test_stage2_memory.py --case initial`，也可选 `owner` 或 `workspace`，均传 `--output` | MSVC，可用 `--vcvars` 指定环境脚本 |
| Stage2 日志回放 | `test/stage2/test_stage2_reduce_runner.ps1 -Scenario device_gleaf`，传 `-BaselineLog` 和 `-CandidateLog`。选择 `fold_device`、`root_fold` 或 `resident_checks` 时传 `-Results <CSV>` | 读取现有日志或表格 |
| GUI v2 宿主 | `test/gui/v2/test_host.py --case` 选择 `dx11`、`vulkan`、`viewport` 或 `failure-shutdown` | 桌面。后两项需 `--layers`，关闭失败场景还需 `--worker` |
| 宠物窗口 | `test/gui/v2/test_pet_runtime.py --case` 选择 `anchor`、`idle` 或 `edge-float` | 桌面，窗口测试均传 `--exe` 和 `--out` |
| 浏览器素材 | `node test/gui/v2/test_web_assets.cjs --case` 选择 `icons`、`skin-preview`、`pet-atlas` 或 `skin-assets` | Playwright 和 Edge。传 `--out`，后两项还需用 `--input` 指定图集 HTML 或皮肤目录 |

### Stage1 与 Stage2 专项入口

下表每次只运行一个场景。用 `python -B test/<目录>/<脚本> --help` 查看参数，运行时用 `--output` 指向独立的新目录。设备测试需显式调用，`quick` 和 `standard` 不会启动这些 GPU 任务。保留 Python 断言，避免使用 `-O`。

| 目录与入口 | 场景 | 输入与限制 |
|---|---|---|
| [stage1/test_ntt_probe.py](stage1/test_ntt_probe.py) | `--case` 选 `coop-outer`、`small-roots`、`tensor-goldilocks` | 传 `--exe` 指向对应探针。前两项支持 `--short-reduce 0` 或 `1`，后两项读取同目录的 `manifest.json` |
| [stage1/test_edwards_gpu_checks.py](stage1/test_edwards_gpu_checks.py) | `--case` 选 `boundaries`、`metadata`、`small-primes` | 传 `--stage1` 和 `--stage2`。仅 `metadata` 还需 `--probe` |
| [stage2/test_stage2_host_fixtures.py](stage2/test_stage2_host_fixtures.py) | `--fixture` 选 `runtime`（默认）、`point-backends`、`bounds`、`phase-model`、`d-search`、`probability`、`tune-format` | MSVC 主机夹具，可指定 `--vcvars`。仅 `phase-model` 可传 `--profile` |
| [stage2/test_stage2_allocation_events.py](stage2/test_stage2_allocation_events.py) | `--case` 选 `ntt`、`s4`、`giant` | MSVC，CPU 分配事件检查。仅 `giant` 可传 `--ledger-matrix` 和 `--regression-source` |
| [stage2/test_stage2_device_checks.py](stage2/test_stage2_device_checks.py) | `--case` 选 `device_seed`、`mersenne` | 传 `--exe` |
| [stage2/test_stage2_batch_checks.py](stage2/test_stage2_batch_checks.py) | `--case` 选 `fold_flat`、`gfinv_batch` | 可用 `--exe` 指定程序 |
| [stage2/test_stage2_leaf_checks.py](stage2/test_stage2_leaf_checks.py) | `--case` 选 `device_gleaf`、`small_prime` | 传 `--exe` |
| [stage2/test_stage2_tree_checks.py](stage2/test_stage2_tree_checks.py) | `--case` 选 `groot_device`、`scaled_gpu` | 可指定 `--exe`。仅 `groot_device` 支持 `--carry-only`。省略输出路径时在 `data/experiments/tests/` 下创建独立目录 |
| [stage2/test_stage2_fold_checks.py](stage2/test_stage2_fold_checks.py) | `--case` 选 `fold_device`、`root_fold`、`resident_checks` | 传 `--exe`，运行设备测试。回放已有 CSV 见上表的 PowerShell 入口 |
| [stage2/test_stage2_fallbacks.py](stage2/test_stage2_fallbacks.py) | `--case` 选 `chunk_budget`、`phase_trim` | 传 `--exe`、`--reference-check`。先校验已有报告、输入和日志摘要，再在新目录重放 |
| [stage2/test_stage2_tune_profiles.py](stage2/test_stage2_tune_profiles.py) | `--case` 选 `prediction`、`wide` | 传 `--exe`、`--save`、`--profile`、`--device`。前者还需 `--rejected-profile`，后者可传 `--target-bits` 和 `--expect-carrier` |
| [stage2/test_stage2_auto_gpu.py](stage2/test_stage2_auto_gpu.py) | `--case` 选 `seed`、`reduce` | 传 `--exe` 和 `--study`，后者指向完成的矩阵目录。仅 `seed` 支持 `--reduce-backend` |

定位失败时，先看进程退出码和报错中的子项名，再查该次输出目录下的同名日志及 `summary.json`、`checks.json` 或 `result.json`。部分脚本只在完成后生成报告。故障注入会检查预期的非零退出码和具体错误内容。重试请另选目录，保留首次失败的证据。

### 构建探针

以下脚本位于 `test/build/native/`。每次用 `-Target` 选择一个目标。编译参数只对相应目标有效，使用 `-Build` 指定独立的构建目录。

| 构建入口 | 可选目标 |
|---|---|
| `build_stage2_experiment.ps1` | `baby_device`、`baby_wheel`、`point_coop`、`point_coop_chain`、`point_coop_ladder`、`point_coop_seed`、`point_mersenne`、`point_square`、`s4_warp` |
| `build_ntt_probe.ps1` | `ntt_carry_production`、`pm1_crt_square`、`pm1_exact_ntt`、`stage1_ntt_auto`、`stage2_giant_point`、`stage2_ntt_twist`、`stage2_pack_zero`、`stage2_two_axis`、`stage1_mersenne_ntt` |

## 测试目录

- `architecture/` 检查当前依赖、公开接口与模块职责。CUDA 专项边界检查在 `backend/cuda/`，C++ 源码读取辅助函数在 `support/cpp_source.py`。
- `application/`、`io/`、`sync/` 和 `primenet/` 按用户流程、格式、数据交接和通信归组。
- `stage1/`、`stage2/` 和 `backend/` 保留阶段及后端专项回归。`gui/legacy/` 和 `gui/v2/` 分别维护两个界面的测试。
- `fixtures/` 存放固定输入。`support/` 提供测试基础设施。`build/` 验证构建系统，`packaging/` 负责发布包。`diagnostics/` 和 `tools/` 分别验证诊断与开发工具。

## 新增测试

跨阶段的目录、子进程环境、日志和 JSON 写入复用 [support/stage_cli.py](support/stage_cli.py)。`run_logged` 保留原始返回码，超时也会保存已捕获的输出。各场景自行判断预期退出码、必需日志和断言。

[stage1/stage1_worker.py](stage1/stage1_worker.py) 处理可暂停的工作进程、停止信号和逐项记录。[stage2/stage2_probe.py](stage2/stage2_probe.py) 处理设备探针、运行文件复制和进程核对。需要实时日志的测试直接写入 `console.log`。采集脚本引入新的辅助文件时，同步核对源码包和证据中的来源清单。

优先在对应领域扩展已有用例，使用独立工作区和模拟数据。需要统一调度的任务在 `CASES` 登记稳定名称、参数、集合和运行条件。保留原断言和独立失败定位。不要把依赖真实账号、用户文件或桌面交互的脚本放入默认集合。
