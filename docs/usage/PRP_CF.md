# 本地 PRP-CF

给出梅森指数和已知因子，程序检验剩余的整数。结果 `C` 表示合数，`P` 表示通过底 3 的 Type 5 测试。**新增因子时传入完整的新因子列表，沿用同一缓存目录和 proof power 即可复用结果。** 数学依据见 [Type 5 推导](../reference/MERSENNE_PRP_CF.md)。

## 用主程序运行队列

把一行或多行任务写入目标 worker 的 worktodo，或在 GUI v2 的任务生成器中粘贴、预览、追加。界面按 PRP 和 ECM 分批导入。启动 Stage1 worker 即可执行独立任务，无需启用自动触发。

```text
[Worker #1]
PRP=1,2,29,-1,99,0,"233"
PRP=N/A,1,2,29,-1,99,0,3,5,"233,1103"
```

```toml
config_version = 4
[shared]
worktodo_file = "worktodo.txt"

[stage1]
prp_cf_auto = false
prp_cf_proof = true
prp_cf_power = "auto"
prp_cf_cert = false
ntt_max_batch_pm1 = 6
```

```powershell
.\ecm.exe --config .\ecm.toml --worker 1
```

- 将 `[stage1].prp_cf_auto` 设为 `true` 后，队列中 ECM Stage1、ECM Stage2 或本机 P−1 Stage1 的命中会触发检查。程序按原任务的已知因子和本次有效新因子逐项整除，仍有余因子时向原 worker 追加 `PRP=N/A`。不继承源 AID，不扫描历史结果，也不监视外部 Prime95。不能还原梅森表达式的存档任务不触发。完全相同的本地任务在队列或完成记录中已有时跳过。
- 自动任务按既有优先级执行。Stage2 负责投递，Stage1 负责计算。只运行 Stage2 或跳过 Stage1 时任务留在队列。原 ECM、P−1 交接配置独立生效。
- `[stage1].prp_cf_proof` 同时控制独立任务和自动任务。关闭时只做判定，优先读取完整余数。开启时先找同一 power 的折叠缓存。缺少证明点时即使已有终点也可能重算。power 范围为 1 到 10，极小指数自动降低到采样点不重叠的值。以上设置可按 worker 覆盖。
- 队列和独立命令默认共用程序旁的 `prpcf/M<p>-3/`。文件夹名包含指数和底数，AID 仍写入任务结果和提交记录。JSON 包含判定、余数、缓存命中和主链步数。默认生成 proof 文件和 MD5。仅在启用 proof 并设置 `prp_cf_cert = true` 时额外导出本地 `.cert` 和 JSON 的 `cert` 字段。完成记录保留任务行、判定和 RES64。失败时保留原任务。程序不自动上传或领取任务。
- CPU 走 GMP。GPU worker 使用 Stage1 设备及对应的 CUDA 或 OpenCL PRPLL。`ntt_type_pm1` 为 71 或 74 时固定 PRPLL 类型，其他值允许从该 worker 的 `tune_file` 自动选择，未命中时用 71。指数低于 1310720 时队列改用 CPU。GPU 计划失败保留原任务。不同后端可读取同一缓存，同一指数只允许一个写入者。

### 目录和重算

例如 M19600003 的默认目录如下。只有主动导出 Cert 才会生成 `.cert`。

```text
prpcf/
  M19600003-3/
    X-76563.bin
    X-153126.bin
    ...
    X-19600003.bin
    resume
    backup
    fold-8
    M19600003.json
    M19600003.proof
    M19600003.cert
```

- 默认根目录以可执行文件的位置为准。队列可通过 `prp_cf_output` 修改整个根目录，另设 `prp_cf_cache` 可将余数、折叠数据和存档单独存放。默认值 `prpcf` 指程序旁的目录，自定义相对路径以 TOML 所在目录为准。如需指定配置文件旁的同名目录，写作 `./prpcf`。
- 同一指数新增因子、换 AID 或更改 power 后仍使用同一目录。新生成的同名结果会替换旧文件，未要求生成的 proof 或 Cert 不会清除以前的文件。以本次 JSON 和 proof MD5 为准。若需保留多个提交版本，应指定不同的输出根目录。
- 已有余数目录可直接使用。停止相关 worker 后，把原有的 `M<p>-3` 目录复制到新的根目录，或显式设置 `prp_cf_cache` 指向其父目录。程序不会自动搬移或删除历史文件。

### 同一 worker 并行

`ntt_max_batch_pm1` 同时限制 P−1 和 PRP 队列。1 强制串行，0 继承 `ntt_max_batch`。例如 6 表示最多并行六个指数。日志 `prp_batch` 中的 `batch` 是实际并行数，`available` 是候选数，`limit` 是本轮上限。

- 按文件顺序选择同一 worker 中连续的 PRP 或 PRPDC。跳过注释和空行，遇到另一 worker、非 PRP 行、相同指数或 CPU/GPU 边界时结束选批。已经有完整主链终值的 GPU 任务先单独检查缓存，避免仅为复用余数而编译 GPU 计划。
- GPU 根据 P−1 表、选批策略、变换条件和可用显存决定批量。没有匹配记录时，显式指定的批量上限允许在检查计划和内存后并行。未显式指定时回退到单任务。CPU 默认串行，显式设置上限时最多使用硬件线程数。
- 每条链独立校验、保存及恢复。并行任务分别产生完成回执，主线程逐条写提交文件、完成记录并更新队列。单条失败不会撤销其他已完成的任务。当前批次结束后重新读取队列。进度行中的 `iter` 为全批累计步数，`p` 和 `lane_iter` 对应此次更新的指数和步数。

### 手工提交用的 JSON

**只从 `stage1_submission_file` 或 GUI v2 结果页复制完整的一行 JSON。** 队列中的 PRP 和 PRPDC 由 Stage1 写入同一类 `PRP-3` 结果。默认 worker 1 写 `results.json.txt`，worker 2 写 `results.json_2.txt`。显式配置的文件名不自动加后缀，相对路径从 TOML 目录计算。单次命令 `ecm prpcf p factor ...` 只产生本地文件。

[PrimeNet 本地模拟](PRIMENET.md#提交与历史记录)通过 `upload_types` 中的 `PRP` 选择两种原生状态。提交文件的 `worktype`、`status` 和证明元数据保持不变。

- 核对 `exponent`、`known-factors`、可用的 `aid` 和身份字段。自动投递的本地任务不继承 ECM、P−1 的 AID。没有 AID 的记录不代表已取得服务器授权。
- `C` 行包含 `res64`、`res2048` 和 `residue-type`。有因子时类型为 5，普通 PRP 为 1。`P` 行按 Prime95 的可能素数结果格式省略这三个字段。因子以十进制字符串数组保留，普通 PRP 省略该数组。
- 开启证明时保留 `proof.version`、`power`、`hashsize`、`md5`。提交行只含证明元数据，需另存对应的 `.proof` 文件。请勿粘贴任务目录的本地 JSON 或 Cert。缓存命中、耗时和本地验证信息不进入提交行。
- 结果、时间戳和目标路径先存入完成回执，写入提交文件成功后再完成队列行。异常重启会按原文去重恢复。ECM-ELF 不联网提交。若另有自动提交工具监视该文件，请使用独立的输出路径来保留手工控制。

本地 AutoPrimeNet 验证只覆盖结果解析和请求参数构造。网页的实际受理、账号与分配绑定、重复结果判定及证明上传需由服务器确认。

### 选择 proof power

默认按任务的梅森指数选择 power。M19600003 和 M19600013 均为 **8**。同一个 worker 可以处理不同指数，每条任务分别计算。GUI v2 在工作流配置中搜索 `prp_cf_power`，直接输入 `auto`、`+1`、`-1` 或固定数字。

| TOML 设置 | 直接命令 | 19.5M 的实际 power |
| --- | --- | ---: |
| 省略或 `prp_cf_power = "auto"` | 省略或 `--power auto` | 8 |
| `prp_cf_power = "+1"` | `--power +1` | 9 |
| `prp_cf_power = "-1"` | `--power -1` | 7 |
| `prp_cf_power = 5` | `--power 5` | 5 |
| `prp_cf_proof = false` | `--power 0` | 0 |

旧配置中的固定数字仍生效。TOML 也接受未加引号的 `+1` 和 `-1`，建议把偏移写成字符串以保留正号。偏移量允许正负 0 到 9，调整结果限制在 1 到 10。增加一级会使采样点数量翻倍，验证短链长度约减半。改变 power 可能需要重算缺失的证明点。

当前支持的指数范围内，分档依据为本地 Prime95 `.refactor/prime95/commonb.c` 的 `best_power`，哈希长度 64 位。使用原指数，不用余因子位数。这里未套用 Prime95 的磁盘配额和服务器覆盖规则。为默认生成 proof，指数不超过 105000 时也从 5 开始，极小输入再降至采样点不重叠的层数。

| 指数 p | 默认 power |
| --- | ---: |
| p ≤ 420000 | 5 或极小输入可用的层数 |
| 420000 < p ≤ 1700000 | 6 |
| 1700000 < p ≤ 6700000 | 7 |
| 6700000 < p ≤ 20971520 | 8 |

Proof 自校验始终保留。关闭 Cert 导出时不写新 Cert，已有文件保留。需要补导出时，使用相同的缓存和 power 并开启 `prp_cf_cert` 或传入 `--cert`。已验证的折叠缓存可以直接复用。

### PrimeNet 任务格式

```text
PRP[DC]=[AID,]1,2,p,-1[,sieve_depth,tests_saved[,3,type]][,"factor,..."]
```

`PRP` 和 `PRPDC` 共用计算入口。AID 为 32 位十六进制，也可用 `N/A`、`0` 或直接省略。带引号的十进制因子列表默认使用 Type 5，无因子时执行普通 Type 1。显式底数仅支持 3，类型须与因子列表匹配。兼容 AutoPrimeNet 的小数筛深、tests_saved 和可选的 `B1=…,B2=…;`、`B1=…;`、`B2=…;` 前缀。这些字段仅用于解析，不启动前置分解。末尾单个反斜杠按粘贴标记处理。解析依据为本地 AutoPrimeNet 的 `autoprimenet.py` 中 PRP 正则、读取分支和序列化分支。

## 构建和预检

Windows 开发和运行使用同一个 [local 构建入口](BUILD.md#构建入口)。在仓库根目录运行以下 PowerShell 命令。PRP-CF 和 Stage1 共用宿主、GPU DLL 与资源目录。直接命令的路径相对当前工作目录，默认走 CPU，显式指定 GPU 时由宿主选择模块。

```powershell
.\tools\build\build_local.bat -Component All
$ecm = ".\build_local\bin\ecm.exe"
& $ecm prpcf --help
& $ecm prpcf --check ".\build_local\bin\worktodo.txt"
& $ecm prpcf --check ".\build_local\bin\worktodo.txt" --power +1
```

`--check` 只读检查文件中的 PRP 和 PRPDC 行。省略文件名时从标准输入读取。检查覆盖指数、底数、余数类型及逐项整除，输出指数、因子个数、余因子位宽和预选 power。预检按命令行选项或自动规则显示，不加载 worker 配置。不会领取任务、创建缓存或改写队列。文件没有 PRP 任务、打不开文件或任一 PRP 行无效时返回 1。混合队列的其他行由各自的 worker 负责。

```powershell
'PRP=1,2,29,-1,99,0,"233,1103"' | & $ecm prpcf --check
```

## 先看缓存复算

```powershell
$dir = "data/experiments/prpcf/example"
& $ecm prpcf 29 233 --power 2 --cache "$dir/cache" --out "$dir/first"
& $ecm prpcf 29 233 1103 --power 2 --cache "$dir/cache" --out "$dir/second"
```

第一次检验 2304167，结果为 `C`。第二次检验 2089，结果为 `P`，主链 `squarings=0`。两次 `res64` 均为 `0000000003E258D9`。复用的是完整余数和证明数据，第二次仍会校验整除、计算 Type 5 右端和比较两边。小样本的 power 2 仅用于本地测试。

## 用 GPU 计算和续算

```powershell
$dir = "data/experiments/prpcf/example-gpu"
& $ecm prpcf 1310723 2621447 --gpu-backend opencl --device 0 --type 74 --power 5 --stop-after 40961 --cache "$dir/cache" --out "$dir/result"
& $ecm prpcf 1310723 2621447 --gpu-backend cuda --device 0 --type 74 --power 5 --cache "$dir/cache" --out "$dir/result"
```

第一条命令在已验证点暂停，退出码 3。第二条读取该点并完成剩余平方。也可只用第二条从空目录运行。使用 CUDA 和 OpenCL 分别独立对拍时，给两者指定不同的空缓存目录，以免第二次跳过 GPU。

| 参数 | 规则 |
| --- | --- |
| `p factor [factor ...]` | 标准梅森数，奇素数指数，底 3，Type 5。已知因子用空格分隔的十进制整数，每项大于 1，无前导零，依次精确整除，余因子大于 1 |
| `--gpu-backend` | 可选 `cuda`、`opencl` 或 `auto`。指定 `--device` 或 `--type` 时必须选择 GPU 后端 |
| `--device` | GPU 模块的设备序号，默认 0。两个运行时的编号可能不同 |
| `--type` | 默认 `auto`。可固定 71（FFT3161）或 74（带 guard 的 FFT323161）。固定类型时仅匹配同类型记录 |
| `--tune-file` | 指定只读调优表。独立命令省略此参数时使用内置计划。队列自动读取 worker 的表 |
| `--tune` | 在 GPU 主链开始或恢复时对 71、74 做一次短程实测。仅与自动选型同用，不用于导入 proof。完整缓存命中时跳过 |
| `--timings` | 在标准错误输出每块的回读和存档计时。回读前会同步设备，仅用于诊断 |
| `--power` | 默认 `auto`，也支持 `+1`、`-1` 等偏移。固定值 1 到 10 要求采样位置互异且不越界。0 关闭 proof |
| `--cert` | 额外导出本地 Cert 和 JSON 验证信息，默认关闭。不能与 `--power 0` 同用 |
| `--cache` | 默认在可执行文件旁的 `prpcf` 下按 `M<p>-3` 保存。每个指数和底单独加锁。缓存仅用于受信任的本地数据 |
| `--out` | 默认在可执行文件旁的 `prpcf/M<p>-3`，显式指定时直接写入指定目录。同目录同指数的同名产物会被替换。需保留不同因子集的输出时分目录 |
| `--stop-after` | 达到指定的绝对平方数后，在下一个已验证点暂停。0 表示不中断。已完成时正常输出 |
| `--import-proof` | 校验已有单段 v2 proof 后导入。所选 power 必须与文件一致且非零，不可与暂停请求混用 |

当前程序的指数上限为 20971520。PRPLL 还受 [短进位与变换长度条件](../../include/ecm/stage1/prpll_length.h) 限制，最小候选指数为 1310720，实际可用范围取决于具体计划与设备。小输入用 CPU。退出码 0 包括 `P` 和 `C`，1 表示输入、计划、I/O 或计算失败，3 表示已暂停。失败和暂停不发布新结论。旧目录中可能有上次的文件，先检查本次退出码和 JSON 任务身份。

## GPU 调优

生产队列可直接复用 P−1 表。日志中 `source=pm1` 表示使用表内记录，`source=default` 表示按内置规则选型。查表不会改写原始测量，也不会启动 P−1。两种后端分别读取本后端的 PRPLL 记录。独立命令只匹配单任务数据，队列可复用多任务记录。

- CUDA 用设备标识、指数上限、显存预算及变换条件筛选，再用当前指数验证具体计划。复用 FFT、内核选项、图宽和 L2 设置。跨指数复用要求有实测步数。即使同一设备上多任务的吞吐更高，也不作为单链候选。
- OpenCL 只用同一设备和指数的 OpenCL Stage1 表，核对计划变体、批量和内存，忽略与连续平方无关的 B1。无匹配时采用所选类型的默认计划。
- P−1 表的速度不能直接代表连续平方速度。独立命令可加 `--tune`，对每种可用类型从同一份余数预热 1,024 步，再计时 8,192 步，含 Gerbicz 校验和回读。两个候选都成功时要求完整终值一致。测试链不写入缓存，选型只对本次执行有效。需要复测某一类型时用 `--type`。短程测试有计划初始化开销。
- `read_ms` 包括每块的三次规范余数回读和主机处理，排除读取前等待设备完成计算的时间。`blocking_ms` 是主线程等待上次写入、安排本次快照或执行同步存档的耗时。后台写入时间与计算重叠。

以下命令在独立目录测试。首次达到指定步数后的校验点会暂停，退出码为 3。复测各方案时使用不同的空缓存目录。

```powershell
& $ecm prpcf 19600003 3265870099879 27873281866319 --gpu-backend cuda --device 0 --tune-file .\tune-4070ti.toml --tune --timings --power 8 --stop-after 76563 --cache .\trial-cache --out .\trial-result
```

## 从 Prime95 proof 生成 Cert

```powershell
$dir = "data/experiments/prpcf"
& $ecm prpcf 1310723 2621447 --gpu-backend cuda --power 5 --cert --import-proof "$dir/p95-1310723/p1310723.proof" --cache "$dir/import-example/cache" --out "$dir/import-example"
```

使用本机离线对照留下的 proof，其他环境请替换路径。仅接受 `VERSION=2`、`HASHSIZE=64`、单段 `POWER`、默认底 3、`NUMBER=M指数/因子/因子…` 和 LF 换行。指数、因子及顺序须与输入相同。已有缓存时仍会重新验证导入的 proof。只有哈希折叠、最终短平方链和预期终值全部匹配才导入。随后更换因子列表时去掉 `--import-proof`。

| 文件 | 内容 |
| --- | --- |
| `M<p>.json` | 本地判定、因子列表、完整费马余数低 64/2048 位、本轮主链平方次数、缓存命中标记和可选 Cert 信息 |
| `M<p>.proof` | Prime95 v2 头、完整未模除 9 的平方终值及各层中点，每个整数占 $\lceil p/8\rceil$ 个小端字节 |
| `M<p>.cert` | 从 proof 折叠出的离线验证起始整数，固定长度小端数据，无文件头。配合 JSON 中的 `cert.squarings` 和 `cert.sha3-hash` 使用 |

`squarings` 只统计本次主链推进量，不含校验、重试或短链。Cert 需对起始值模 $2^p-1$ 连续平方 $\lceil p/2^k\rceil$ 次，$k$ 为 power。按相同长度编码终值，计算 SHA3-256，按 PRPLL 的字节逆序十六进制格式与记录比较。程序生成 proof 时已独立执行短链验证。这里的 Cert 对应本地 proof，未向 PrimeNet 请求服务器分配值或提交结果。PRP proof 核验计算过程，不能证明余因子一定是素数。

## 缓存与恢复

[主机代码](../../src/common/prpcf/runner.cpp) 与 [平方链](../../src/common/prpcf/chain.h) 共享 P−1 的 Gerbicz 回放、标准字数组、原子替换、互斥和 CRC32C 基础设施。独立缓存目录 `M<p>-3` 与 P−1 的 OWL、Prime95 存档隔离。记录包含版本、指数、底和文件身份，校验覆盖头及载荷。

- 每块最多 65,536 步，按距下一采样点的步数分块。每个采样点和终点均通过完整 Gerbicz 校验。失败时仍回退到上次通过校验的余数并缩短分块。
- 队列按 `[stage1].checkpoint_interval_seconds` 控制额外的 `resume` 和 `backup` 轮换，独立命令使用 600 秒。0 关闭定时轮换。已保存的采样点重置计时，正常暂停强制保存。进程异常退出时从最后有效记录或连续的完整采样点恢复。无 proof 时，定时轮换决定异常中断后可能损失的进度。
- GPU 主链在计算下一块时可后台写入一份快照，下一次校验结束时检查写入结果。暂停和最终保存同步完成，写入失败不发布结果。
- `X-i.bin` 保存第 $i$ 步的完整规范余数。$i=p$ 即主余数，可无损得到 $V=X_p/9\bmod M$。
- `fold-k` 保存通过验证的 proof 主体、Cert 起点和终点。相同 power 下可复用并更新因子头。更换 power 或从无 proof 的任务补做 proof 时，缺少中点可能需要从较早位置重新平方。
- 完整生成 power 为 $k$ 的 proof 需保留 $2^k$ 个采样点，空间约 $2^k\lceil p/8\rceil$ 字节，另计检查点及证明文件。中点折叠使用 CPU GMP，较大 power 会显著增加时间和存储。

## 测试

```powershell
$ecm = ".\build_local\bin\ecm.exe"
$dir = "data/experiments/prpcf"
python -B tools/test/test_prpcf_queue.py $ecm
python -B tools/test/test_prpcf_submission.py $ecm
python -B tools/test/test_prpcf.py $ecm
python -B tools/test/test_prpcf.py $ecm --compare "$dir/import-example" "$dir/p95-1310723" 1310723
```

GPU 回归可选。在有设备的环境中运行 `python -B tools/test/test_prpcf.py $ecm --gpu-checkpoints cuda`，或把最后一项换成 `opencl`。测试使用设备 0，在临时目录阻止第一个 proof 点的临时文件创建，确认异步写入失败会终止任务，再解除阻塞并检查暂停和余数保存。

提交格式测试读取本地 `.refactor/AutoPrimeNet/autoprimenet.py`，仅提取解析和参数构造部分，不执行通知和网络传输。提供 `--reference` 指向 Prime95 的 M1310723 结果目录并提供 `--cache` 指向已验证的 power 5 缓存子目录 `M1310723-3`，可额外对拍关键字段和 proof 文件。

最后一条命令使用前文导入 proof 的示例产物。`--compare` 后依次传入本程序结果目录、Prime95 离线结果目录、指数。队列测试默认在临时目录运行，可传入 `--output` 和一个尚不存在的目录来保留记录。以下可选回归需要 CUDA 和本机已有的 `wide_auto_b2` 固定存档。两项开关能独立使用。脚本校验存档的 SHA-256 并在副本上运行。

```powershell
python -B tools/test/test_prpcf_queue.py $ecm --cuda-stage1 `
  --stage2-snapshot data/experiments/cpu_b2_0912/eds4/wide_auto_b2/point.save `
  --output "data/experiments/prpcf/local-queue-$([DateTime]::UtcNow.Ticks)"
```

详细输入和记录见[开发草稿](../development/PRP_CF_DRAFT.md)。
