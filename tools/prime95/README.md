# Prime95 原生实验工具

[run.py](run.py) 统一管理 Windows `prime95.exe` 和 Linux / WSL 中的 `mprime`。一次处理一个 Edwards 单曲线任务或一条梅森数 `Pminus1=` 工作行。可只读复核历史日志、准备独立工作目录，或显式启动一个原生进程。需要 Python 3.11 以上，Linux 实际运行还需要 `taskset`。

仓库不分发 Prime95。工具不搜索本机安装目录，不读取生产配置，不连接已运行的进程。启动时使用新的工作目录、独立的 `prime.txt` 与 `worktodo.txt`，设置 `UsePrimenet=0`。完成、失败、中断或超时时只清理本次创建的进程。正式构建和日常测试均不会启动它。

## 选择模式

| 模式 | 对应历史实验 | 读取的结果 |
|---|---|---|
| `stage1` | ECM 或 P−1 第一阶段 | ECM 要求 B2 等于 B1。P−1 自动将执行副本的 B2 设为 B1。等到 GCD 完成后读取原生 Stage1 计时，计时本身不含 GCD |
| `stage2` | ECM 或 P−1 第二阶段 | B2 大于 B1。P−1 可从已有存档独立执行。分别记录请求值、实际值、初始化、主循环和 GCD。历史 EDS 总计时已含初始化，汇总时只计一次 |
| `point` | 两个程序的端点核对 | B2 等于 B1。检查 `results.txt` 中的端点。指定 `--save` 时核对参考存档的 N、X、sigma、B1 并记录摘要。未提供存档时只报告已导出 |
| `plan` | 原生自动规划采集 | B2 为 0。读到实际范围和内存计划后停止，不作为完整任务计时 |

## 分开运行 P−1 的两个阶段

从仓库根目录执行。两个阶段可以共用一条完整工作行。**只跑 Stage2 时传入 `--resume-save`**，指定 Stage1 输出目录或原生 `m…` 文件。省略时 Prime95 会从头执行，程序仍只将 Stage2 的分段时间计入 `seconds`。P−1 不使用 `point` 和 `plan`。

以下例子使用已验证的 Windows 小样本。先让 `$exe` 指向本机的 Prime95 可执行文件。

```powershell
$exe = 'C:\path\to\prime95.exe'
$task = 'Pminus1=1,2,16001,-1,1000,100000'
$out = 'data/experiments/prime95/pm1-' + [guid]::NewGuid().ToString('N')

python -B tools/prime95/run.py stage1 --task $task --exe $exe --output "$out/stage1"
if ($LASTEXITCODE) { throw 'Stage1 failed' }

python -B tools/prime95/run.py stage2 --task $task --exe $exe --output "$out/stage2" `
    --resume-save "$out/stage1" --cpus 1 --memory 512
```

- **Stage1** 保留输入行的任务标识、试除深度和已知因子，去掉仅对第二阶段有效的起点。若工作行发生变化，`input.worktodo.txt` 保存原文，`requested.worktodo.txt` 保存实际提交给 Prime95 的任务。正常无因子完成后，`measurement.json` 的 `save` 给出文件名、阶段、B1、完成范围和 SHA-256。若已找到因子，先查看结果再决定是否续跑。
- **Stage2** 读取原始完整行。也可以用 `--worktodo "$out/stage1/input.worktodo.txt"` 代替 `--task $task`。不要使用已收窄到 B1 的 Stage1 执行行。存档会复制进新目录，原件保持不变。程序检查 v7/v8 文件头、指数、B1 和状态，额外核验 DONE 存档的长度、校验和与完成范围。MIDSTAGE、STAGE2 存档的内部数据由 Prime95 继续验证。
- **检查是否接续** 查看 `run.json` 的 `resume_save_sha256` 和 `measurement.json` 的 `resume_requested`、`stage1_ran`。指定存档后若日志显示重新执行 Stage1，采集失败。Stage2 的 `seconds` 包含初始化、主循环和 GCD，若有 `inversion` 则单独记录。`wall` 包含进程启动及采集等待。
- **离线复核** 使用 `python -B tools/prime95/run.py stage1 --inspect "$out/stage1"` 或 `python -B tools/prime95/run.py stage2 --inspect "$out/stage2"`。只准备目录时用 `--prepare-only` 替代 `--exe $exe`，不会生成新的计算存档。

上述单任务入口只需 Prime95。Windows 下涉及 ECM-ELF 的存档互读与对照套件另见 [pm1.py](pm1.py)，该套件还需要显式指定 ECM-ELF 程序。P−1 分阶段流程已用 Windows Prime95 31.7 build 1 核验，Linux / WSL 的 P−1 原生执行待验证。

## ECM 示例与通用参数

只复核旧日志时使用 `--inspect`。它只向终端输出 JSON，不创建文件，也不要求安装 Prime95。下面的示例依赖本机保留的实验目录。

```powershell
python -B tools/prime95/run.py stage1 --inspect data/experiments/cpu_gw_0882/paired/prime95/M32749-0
python -B tools/prime95/run.py stage2 --inspect data/stage2/prime95/10232/prime95
python -B tools/prime95/run.py point --inspect data/stage2/prime95-eds-17537963/points/521 --save data/stage2/eds-gw/original/inputs/521.save
python -B tools/prime95/run.py plan --inspect data/stage2/auto-b2-compare-20261207/M110503/prime-selected
```

准备新目录时可以从已跟踪的工作行样本中选一行。以下命令不会启动外部程序。再次执行需选择新的输出目录。

```powershell
$tasks = 'tools/benchmarks/prime95/worktodo_ecm2_cpu_stage2_b1000.txt'
python -B tools/prime95/run.py stage2 --worktodo $tasks --line 1 --prepare-only --output data/experiments/prime95/preview-01
```

实际采集时将 `--prepare-only` 换为 `--exe <程序的完整路径>`，另选尚不存在的 `--output`。Windows 从 PowerShell 指定 `prime95.exe`，WSL 在 Linux 环境内用 Python 指定 `mprime`。按实际可用的逻辑 CPU 设置亲和性。

| 参数 | 约定 |
|---|---|
| `--worktodo FILE`、`--line N` | 只读 UTF-8 输入。多行文件必须指定从 1 开始的物理行号，空行和分区标题也占行号 |
| `--task TEXT` | 直接传入一条梅森数工作行，与文件输入二选一。`ECM=`、`ECM2=` 要求单曲线和显式 sigma。`Pminus1=` 支持可选的 AID 或 N/A、试除深度和第二阶段起点。已知因子列表须用双引号包围，复杂行建议使用文件输入 |
| `--cpus` | 逻辑 CPU 编号，用逗号分隔。历史默认值为 Stage1 的 `1` 和其他模式的 `0,2,4,6`。Windows 限单处理器组 |
| `--timeout` | 等待上限，单位秒。Stage1、Stage2、端点、规划默认分别为 24、1200、240、115 |
| `--memory` | 除 Stage1 外的内存配置，默认 4096 MiB |
| `--method` | ECM Stage2 或规划采集可指定 `pairing`、`tree`、`eds`。省略时使用程序默认值 |
| `--p1-method` | P−1 Stage2 可指定 `pairing` 或 `polymult`。省略时由 Prime95 选择。指定时校验日志中的实际方法 |
| `--resume-save` | 仅 P−1 Stage2。接受原生存档文件或包含该文件的目录 |
| `--variant` | 仅规划采集可选历史变体 `formula` 或 `cap200` |

## 结果与边界

- `run.json` 记录准备、运行、完成或失败状态。实际启动时包含命令、程序 SHA-256、逻辑 CPU 和超时。分享前检查其中的本机路径。
- `requested.prime.txt` 和 `requested.worktodo.txt` 保存原始输入。原生程序运行后可能改写 `prime.txt` 并清空 `worktodo.txt`。
- `measurement.json` 只在成功采集后写入。原生计时与进程启动至采集完成的墙钟 `wall` 分开。提前找到因子且未完成计时的结果标记为 `early`，不赋予正常耗时。完整计时后报告因子时保留原生状态和计时。
- [evidence.py](evidence.py) 优先读取 `screen.log`，缺失时读取 `stdout.log`。有原始工作行时核对任务身份。旧 Stage1 目录缺少该文件时按日志和结果交叉核对。缺失结果、矛盾或不支持的日志格式返回非零退出码。只读复核无法重新取得进程内存峰值或亲和性。
- 日志解析适用于上述实验的英文输出。不同版本的计时边界和原生选项可能不同。完整实验的交错顺序、ECM-ELF 对照及绘图由各自基准负责。

## 历史脚本对照

下列目录相对于 `data/`，均为本机冻结证据。新入口不导入这些脚本，也不依赖其中的程序副本。

| 历史调用位置 | 统一入口 |
|---|---|
| `experiments/cpu_gw_088{,1,2}/prime.py` 和两份 `paired.py` 中的 Prime95 分支 | `stage1` |
| `stage2/prime95/capture.py`、`corrected/replay.py` 和 `stage2/diagnostics/{tray-ab,polyverbose,phase-pairs}/replay.py` | `stage2`、`point` |
| `stage2/prime95-eds-17537963/compare.py`、`prime95-eds-500k/`、`0853/`、`0854/`、`wide-cpu-opt/`、`width-1939-b2-1e11/` 中的 mprime 分支 | `stage2`、`point` |
| `stage2/auto-b2-compare-20261207/measure.py` 中的 mprime 分支 | `plan` |

P−1 原生工作目录见 `experiments/pm1_prime95_probe/`。`experiments/prpcf/` 和第三方 PRPLL 测试快照保留原位。历史多曲线日志汇总仍见 [log_parser](../log_parser/README_PRIME95_ECM_BENCH.md)，基准口径见 [Stage1](../../docs/performance/STAGE1.md#cpu-gwnum-edwards-单核吞吐) 和 [Stage2](../../docs/performance/STAGE2.md#prime95-乘积树与-eds-至-500k-位)。

离线回归运行 `python -B test/tools/test_prime95_runner.py -v`。测试使用模拟日志与短生命周期的 Python 子进程。
