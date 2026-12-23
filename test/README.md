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
| `standard` | 包含 quick，增加 CLI 基础查询、TOML 编译与往返、PrimeNet 离线模拟、GUI v2 预构建、构建目录保护及打包单测 | Windows、PowerShell、Git、CMake、MSVC 和包含 ecm.exe、gmp-10.dll、gwnum.dll 的运行目录 |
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

## 测试目录

- `architecture/` 检查当前依赖、公开接口与模块职责。保留的历史路径辅助文件仅供少数专项脚本读取。
- `application/`、`io/`、`sync/` 和 `primenet/` 按用户流程、格式、数据交接和通信归组。
- `stage1/`、`stage2/` 和 `backend/` 保留阶段及后端专项回归。`gui/legacy/` 和 `gui/v2/` 分别维护两个界面的测试。
- `fixtures/` 存放固定输入。`support/` 提供测试基础设施。`build/` 验证构建系统，`packaging/` 负责发布包。`diagnostics/` 和 `tools/` 分别验证诊断与开发工具。

## 新增测试

优先在对应领域扩展已有用例，使用独立工作区和模拟数据。需要统一调度的任务在 `CASES` 登记稳定名称、参数、集合和运行条件。保留原断言和独立失败定位。不要把依赖真实账号、用户文件或桌面交互的脚本放入默认集合。
