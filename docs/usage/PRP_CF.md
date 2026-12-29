# 本地 PRP-CF

给出梅森指数和已知因子，程序检验剩余的整数。结果 `C` 表示合数，`P` 表示通过底 3 的 Type 5 测试。**新增因子时传入完整的新因子列表，沿用同一缓存目录和 proof power 即可复用结果。** 数学依据见 [Type 5 推导](../reference/MERSENNE_PRP_CF.md)。

## 用主程序运行队列

把一行或多行任务写入目标 worker 的 worktodo，或在 GUI v2 的任务生成器中粘贴、预览、追加。[生成器](GUI_V2.md#worktodo-生成器)分别导入 PRP、ECM 和 P−1。PRP 与 PRPDC 可保留可选的 `FFT=` 或 `FFT2=` 字段，本机执行忽略其内容。启动 Stage1 worker 即可执行独立任务，无需启用自动触发。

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
prp_cf_keep_points = false
ntt_max_batch_pm1 = 6
```

```powershell
.\ecm.exe --config .\ecm.toml --worker 1
```

- 将 `[stage1].prp_cf_auto` 设为 `true` 后，队列中 ECM Stage1、ECM Stage2 或本机 P−1 Stage1 的命中会触发检查。程序按原任务的已知因子和本次有效新因子逐项整除，仍有余因子时向原 worker 追加 `PRP=N/A`。不继承源 AID，不扫描历史结果，也不监视外部 Prime95。不能还原梅森表达式的存档任务不触发。完全相同的本地任务在队列或完成记录中已有时跳过。
- 自动任务按既有优先级执行。Stage2 负责投递，Stage1 负责计算。只运行 Stage2 或跳过 Stage1 时任务留在队列。原 ECM、P−1 交接配置独立生效。
- `[stage1].prp_cf_proof` 同时控制独立任务和自动任务。关闭时只做判定，优先读取完整余数。开启时先找同一 power 的折叠缓存。缺少证明点时即使已有终点也可能重算。power 范围为 1 到 10，极小指数自动降低到采样点不重叠的值。以上设置可按 worker 覆盖。
- 队列和独立命令默认共用程序旁的 `prpcf/M<p>-3/`。文件夹名包含指数和底数，AID 仍写入任务结果和提交记录。JSON 包含判定、余数、缓存命中和主链步数。默认生成 proof 文件和 MD5。仅在启用 proof 并设置 `prp_cf_cert = true` 时额外导出本地 `.cert` 和 JSON 的 `cert` 字段。完成记录保留任务行、判定和 RES64。失败时保留原任务。计算 worker 只读写本地任务和结果。选配的 [PrimeNet 同步器](PRIMENET.md)负责自动领取与提交。
- CPU 走 GMP。GPU worker 使用 Stage1 设备及对应的 CUDA 或 OpenCL PRPLL。`ntt_type_pm1` 为 71 或 74 时固定 PRPLL 类型，其他值允许从该 worker 的 `tune_file` 自动选择，未命中时用 71。指定 71 或 74 时队列沿用 `ntt_length`，超过 1024K 的 PRPLL 专用长度也会沿用。建议保留 0 自动选型。指数低于 1310720 时队列改用 CPU。GPU 计划失败保留原任务。不同后端可读取同一缓存，同一指数只允许一个写入者。

### 目录和重算

**任务成功后默认只保留主链终点、已验证的折叠缓存、计算元数据和结果。** 例如 M19600003 的 power 为 8，计算期间需 256 个采样点，完成后释放其中 255 个，约 596 MiB。下面列出主要文件，省略锁文件。只有主动导出 Cert 才会生成 `.cert`。

```text
prpcf/
  M19600003-3/
    X-19600003.bin
    fft-length
    fold-8
    M19600003.json
    M19600003.proof
    M19600003.cert
```

- 默认根目录以可执行文件的位置为准。队列可通过 `prp_cf_output` 修改整个根目录，另设 `prp_cf_cache` 可将余数、折叠数据和存档单独存放。默认值 `prpcf` 指程序旁的目录，自定义相对路径以 TOML 所在目录为准。如需指定配置文件旁的同名目录，写作 `./prpcf`。
- 同一指数新增因子、换 AID 或更改 power 后仍使用同一目录。新生成的同名结果会替换旧文件，未要求生成的 proof 或 Cert 不会清除以前的文件。以本次 JSON 和 proof MD5 为准。若需保留多个提交版本，应指定不同的输出根目录。
- 已有余数目录可直接使用。停止相关 worker 后，把原有的 `M<p>-3` 目录复制到新的根目录，或显式设置 `prp_cf_cache` 指向其父目录。启动时不会批量清理历史目录。

### 完成后的清理

队列中的 PRP、PRPDC 和 PRP-CF 逐条清理。程序先发布本地结果、写入提交文件和完成记录、更新队列，然后移除本次 power 的中间 `X-*.bin` 和轮换存档 `resume`、`backup`。断电后重放完成回执也遵守这个顺序。独立命令在写入本地 JSON 后清理。导入外部 proof、暂停、计算失败或发布未完成时保留恢复资料。

清理不依赖网络。`.proof`、`.json` 和已有的 `.cert` 会留下，PrimeNet 可以稍后提交或断点续传。复用同一 power 时可以直接读取 `X-<p>.bin` 和 `fold-<k>`，换因子或补导出 Cert 无需重跑主链。改换 power 或折叠缓存损坏后，缺失的采样点可能需要从头重算。需要反复折叠、调试或比较实现时，在 `[stage1]` 或相应的 `[worker.N]` 里设置 `prp_cf_keep_points = true`，独立命令加 `--keep-points`。保留选项只对之后的自动清理生效。

**回收旧任务占用的空间时先预览。** 以下命令面向程序旁的 `prpcf/M<p>-3` 目录，第一条只列出预计回收的文件数和字节数。第二条重新核对后执行。建议在相关 worker 停止时操作。

```powershell
.\ecm.exe prpcf --cleanup
.\ecm.exe prpcf --cleanup --apply
```

要限定清理范围，在预览和执行命令中使用相同的 `--exponent` 列表。例如追加 `--exponent 19600003 --exponent 19600013`，只处理这两个指数。省略时检查整个根目录。

维护命令不加载 TOML。自定义根目录用 `--cache <缓存根目录> --out <结果根目录>`，两者都指向 `M<p>-3` 的父目录。只指定一个目录时两者共用。两处都使用当前命令的工作目录解析相对路径。

[清理逻辑](../../src/common/prpcf/cleanup.cpp)核对本地 JSON、终点以及当前 power 的折叠缓存、proof 正文和 MD5。维护命令逐项校验候选记录的文件头、长度和 CRC32C。发现未完成的分层存档、比结果更新的主链保存点或所需文件不匹配时跳过该目录。实际删除前还要取得写入锁。锁冲突或删除失败时可稍后重试，已写入的结果不受影响。

### 同一 worker 并行

`ntt_max_batch_pm1` 同时限制 P−1 和 PRP 队列。1 强制串行，0 继承 `ntt_max_batch`。例如 6 表示最多并行六个指数。日志 `prp_batch` 中的 `batch` 是实际并行数，`available` 是候选数，`limit` 是本轮上限。

- 按文件顺序选择同一 worker 中连续的 PRP 或 PRPDC。跳过注释和空行，遇到另一 worker、非 PRP 行、相同指数或 CPU/GPU 边界时结束选批。已经有完整主链终值的 GPU 任务先单独检查缓存，避免仅为复用余数而编译 GPU 计划。
- GPU 根据 P−1 表、选批策略、变换条件和可用显存决定批量。没有匹配记录时，显式指定的批量上限允许在检查计划和内存后并行。未显式指定时回退到单任务。CPU 默认串行，显式设置上限时最多使用硬件线程数。
- 每条链独立校验、保存及恢复。并行任务分别产生完成回执，主线程逐条写提交文件、完成记录并更新队列。单条失败不会撤销其他已完成的任务。当前批次结束后重新读取队列。
- `prp_progress` 的 `p`、`lane` 标识指数和槽位。`iter`、`iter_per_s`、`ETA` 分别为这条链的已验证步数与目标、近期速度和主链剩余秒数。`throughput` 是同时推进的主链总速度，`s_per_curve` 为本条任务的目标步数除以总速度。详见[并行显示](GUI_V2.md#pm1-progress)和 [PrimeNet 估时](PRIMENET.md#prpcf-估时与补领)。

### 手工提交用的 JSON

**只从 `stage1_submission_file` 或 GUI v2 结果页复制完整的一行 JSON。** 队列中的 PRP 和 PRPDC 由 Stage1 写入同一类 `PRP-3` 结果。默认 worker 1 写 `results.json.txt`，worker 2 写 `results.json_2.txt`。显式配置的文件名不自动加后缀，相对路径从 TOML 目录计算。单次命令 `ecm prpcf p factor ...` 只产生本地文件。

[PrimeNet 同步器](PRIMENET.md#提交与历史记录)通过 `upload_types` 中的 `PRP` 选择两种原生状态。提交文件的 `worktype`、`status` 和证明元数据保持不变。启用 HTTPS 并打开自动提交后，同步器会发送符合条件的新增结果。PRP-3 结果获接收后，同步器会按[上传设置](PRIMENET.md#自动上传-proof)校验并分块发送对应的 proof 文件。

- 核对 `exponent`、`known-factors`、可用的 `aid` 和身份字段。自动投递的本地任务不继承 ECM、P−1 的 AID。没有 AID 的记录不代表已取得服务器授权。
- `C` 行包含 `res64`、`res2048` 和 `residue-type`。有因子时类型为 5，普通 PRP 为 1。`P` 行按 Prime95 的可能素数结果格式省略这三个字段。因子以十进制字符串数组保留，普通 PRP 省略该数组。
- `fft-length` 取主链实际使用的 CUDA 或 OpenCL 方案长度，提交参数为 `fftlen`。完成时保存到同名缓存记录，后续缓存命中可复用。GMP 路径没有固定变换长度，旧缓存或外部导入也可能没有长度记录，均写为 0。服务器拒绝旧结果时按[单份恢复说明](PRIMENET.md#恢复被拒绝的-prpcf)核对日志。
- 开启证明时保留 `proof.version`、`power`、`hashsize`、`md5`。提交行只含证明元数据，需另存对应的 `.proof` 文件。请勿粘贴任务目录的本地 JSON 或 Cert。缓存命中、耗时和本地验证信息不进入提交行。
- 结果、时间戳和目标路径先存入完成回执，写入提交文件成功后再完成队列行。异常重启会按原文去重恢复。计算 worker 只写本地文件，联网提交由独立的 PrimeNet 同步进程负责。若另有自动提交工具监视该文件，请使用独立的输出路径来保留手工控制。

本地 AutoPrimeNet 验证覆盖结果解析和请求参数构造。内置同步器已在线确认带 AID 的 PRPCF 合数结果及其证明文件可被接收。各类型验收范围见[联网前须知](PRIMENET.md#联网前须知)。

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
| 6700000 < p ≤ 26600000 | 8 |
| 26600000 < p ≤ 106500000 | 9 |
| 106500000 < p ≤ 260046848 | 10 |

为大指数预留 proof 点缓存空间。以 M150000083 为例，power 10 保存 1024 个点，光是完整余数就需要约 17.9 GiB，另需考虑检查点、临时文件和 proof。

Proof 自校验始终保留。关闭 Cert 导出时不写新 Cert，已有文件保留。需要补导出时，使用相同的缓存和 power 并开启 `prp_cf_cert` 或传入 `--cert`。已验证的折叠缓存可以直接复用。

### Proof 生成与进度

**GPU 队列用同一个 CUDA 或 OpenCL 设备实例做余因子判定中的模幂和 proof 折叠。** 沿用主链的设备、类型限制和调优配置，无需新增开关。独立命令用 `--gpu-backend` 选择 GPU。CPU 任务以及低于 PRPLL 短进位最小指数的队列任务用 GMP。主链结束后按阶段分别计数。

| 阶段 | 进度含义 |
| --- | --- |
| 准备证明 `prepare` | 读取终值、初始化设备并判定余因子。计数为已处理的指数位数与总位数。设备就绪后从首位开始，GPU 只在校验块边界更新。普通 PRP 无需做余因子模幂 |
| 折叠证明点 `fold` | `level` 从 1 计到目标 power，`level_done` 为本层计数。第 $j$ 层有 $2^{j-1}+1$ 次幂乘。总进度 `done` 按工作量计，power 为 $k$ 时共 $2^k-1+k$ 次。导入已有 proof 每层只需两次 |
| 校验证明 `verify` | 已校验的短链平方数除以 $\lceil p/2^k\rceil$ |
| 证明已校验 `complete` | 短链终值比对通过。结果提交和文件上传另有[独立回执](PRIMENET.md#自动上传-proof) |

日志 `prp_proof` 按指数区分各路。`prep_eta` 表示仅准备阶段的剩余秒数。`factor_bits` 是已知因子乘积 $F$ 减一后的二进制位数。`test` 是判定模幂所用秒数，已包含在准备总时间 `prep` 内。`chain=1` 表示本次运行实际推进过主链。

例如 `done=115/263 power=8 resumed=6 level=7/8 level_done=46/65` 表示从前六层恢复，正在处理第七层。完成第七层时总计 134 次，第八层还需要 129 次。每层开始和保存后都会输出状态，长层内约每秒刷新。

`fold_eta` 按本次新完成的幂乘估算剩余折叠秒数，排除已恢复的工作。折叠时的 `ETA` 还包括完整短链的预计时间。优先使用本次主链速度，恢复时可使用同一指数、后端、设备编号、类型设置和并行数下七天内保存的速度。缺少验证速度时单独显示折叠估时，整体未知用 `-1`。进入短链后按实际通过校验的平方数更新估时。

设完整梅森数为 $M=2^p-1$，余因子为 $C=M/F$。[判定实现](../../src/common/prpcf/runner.cpp)逐个验证已知因子能精确整除。因为 $C$ 整除 $M$，计算 $3^{F-1}\bmod C$ 时可以先模 $M$，最后再对 $C$ 取余。GPU 用 PRPLL 和 Gerbicz 块校验，CPU 用 GMP 平方和梅森约减。主机把主链终值加上适当倍数的 $M$ 后精确除以 9，保留完整费马余数用于 RES64 和 RES2048，再比较两边模 $C$ 的结果。

CUDA 和 OpenCL 的[折叠实现](../../src/common/prpcf/proof.cpp)复用判定结束后空闲的五个设备寄存器，其中两个保存验证等式。折叠栈最多需要 $k$ 个槽位，按显存预算补足。栈可容纳整层时，第一层直接使用主机保存点，其余各层只读回最终中间余数以计算下一个挑战值。最后再读回两个验证余数。空间不足时按子树折叠，将上层临时余数存回主机，保留原 power 和验证要求。

完成折叠后释放设备资源，独立执行完整的 Gerbicz 短链验证。设备计划、算术检查或终值比对失败时不发布新结果。完整折叠缓存命中时复用已验证证明，使用 CPU 核对当前因子列表，无需打开设备计划。导入 proof 先独立验证文件。关闭 proof 的 GPU 任务仍可用设备进行判定。

`--timings` 的 `prp_fold` 记录栈容量、折叠阶段余数上传和下载次数、主机暂存次数、读点用时 `point_read` 与分层写入用时 `level_save`。读写计时包含在折叠阶段内，可以和异步设备工作重叠。准备和短链校验的传输另计。

独立命令追加 `--timings` 可查看 `prp_prepare`。`read` 为终点读取时间，`divide` 包含主机余数处理和输出锁，`setup` 包含设备准备，`test` 是模幂时间。`total` 从开始读取终点到判定数据就绪，不包含此前扫描采样点和后续折叠。单次初始化可能包括首次编译，比较性能时请分开记录有无设备计划缓存。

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

Linux 使用 [WSL 2 本机构建](BUILD.md#wsl-2-本机构建)生成同目录的 `ecm` 和 `ecm_cuda`。进入 `build_local/linux/sm89-ntt/` 后，用 `./ecm prpcf --check worktodo.txt` 检查队列。`./ecm` 使用初始配置运行 CPU 队列，`./ecm stage1 --hardware gpu --gpu-backend cuda` 交给 CUDA 工作程序。独立 PRP-CF 命令可使用 `./ecm prpcf ... --gpu-backend cuda` 选择同目录的 CUDA 程序。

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
| `--keep-points` | 计算成功后保留中间采样点和轮换存档。需要用这一组点重新生成 proof 时开启 |
| `--cache` | 默认在可执行文件旁的 `prpcf` 下按 `M<p>-3` 保存。每个指数和底单独加锁。缓存仅用于受信任的本地数据 |
| `--out` | 默认在可执行文件旁的 `prpcf/M<p>-3`，显式指定时直接写入指定目录。同目录同指数的同名产物会被替换。需保留不同因子集的输出时分目录 |
| `--stop-after` | 达到指定的绝对平方数后，在下一个已验证点暂停。0 表示不中断。已完成时正常输出 |
| `--stop-after-level` | 指定 1 到目标 power 之间的一层。新生成并保存该层后以退出码 3 暂停。恢复时去掉此参数。已恢复的层和完整缓存命中不会再次触发暂停 |
| `--import-proof` | 校验已有单段 v2 proof 后导入。所选 power 必须与文件一致且非零，不可与暂停请求混用 |

PRP 和 PRP-CF 的指数上限为 260046848，GPU 使用与 [P−1](STAGE1.md) 相同的 128K 至 8192K 候选长度。PRPLL 还受 [短进位与变换长度条件](../../include/ecm/stage1/prpll_length.h) 限制，最小候选指数为 1310720，实际可用范围取决于具体计划与设备。小输入用 CPU。退出码 0 包括 `P` 和 `C`，1 表示输入、计划、I/O 或计算失败，3 表示已暂停。失败和暂停不发布新结论。旧目录中可能有上次的文件，先检查本次退出码和 JSON 任务身份。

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
- `fold-k.level-j` 原子保存第 $j$ 层的中间余数和前一轮摘要，第一层绑定主链终值并携带速度样本。恢复时只采用 CRC32C、摘要和余数范围都有效的连续前缀。缺失或损坏时从断点重算后续层。暂停在一层中间时只损失该层尚未保存的折叠工作。
- 恢复时按已保存的中间余数重新推导挑战值和验证等式。即使所有层都已保存，仍从头执行独立短链校验。终值不符时清理该 power 的分层文件，后续重试重新折叠。完整缓存写入成功后清理分层文件。在支持 SSE4.2 的 Windows x64 MSVC 构建中，PRP 缓存使用硬件 CRC32C，其他平台使用相同格式的软件实现。
- `fold-k` 保存通过验证的 proof 主体、Cert 起点和终点。相同 power 下可复用并更新因子头。更换 power 或从无 proof 的任务补做 proof 时，缺少中点可能需要从较早位置重新平方。
- 完整生成 power 为 $k$ 的 proof 期间需保留 $2^k$ 个采样点，空间约 $2^k\lceil p/8\rceil$ 字节，另计检查点及证明文件。[完成后的清理](#完成后的清理)默认释放其中 $2^k-1$ 个点。增大 power 会加重[折叠](#proof-生成与进度)和存储开销，但会缩短验证链。

## 测试

```powershell
$ecm = ".\build_local\bin\ecm.exe"
$dir = "data/experiments/prpcf"
python -B test/stage1/test_prpcf_queue.py $ecm
python -B test/stage1/test_prpcf_submission.py $ecm
python -B test/stage1/test_prpcf.py $ecm
python -B test/stage1/test_prpcf.py $ecm --compare "$dir/import-example" "$dir/p95-1310723" 1310723
```

可选的 `python -B test/stage1/test_prpcf.py $ecm --refold cuda <参考目录> 74 --device 1` 只把参考目录内的 `X-*.bin` 复制到独立临时缓存，再将新生成的文件与同目录唯一的 `M*.proof` 逐字节比较。存在同名 Cert 时也比较 Cert。power 大于 1 时再从倒数第二层暂停并恢复，检查 GPU 传输次数和完整验证。后端可选 `cuda` 或 `opencl`，类型可选 71 或 74。请使用完整的同一指数、同一 power 保存点，选择显存足以容纳整层的设备。

GPU 回归可选。在有设备的环境中运行 `python -B test/stage1/test_prpcf.py $ecm --gpu-checkpoints cuda`，或把最后一项换成 `opencl`。测试默认使用设备 0，可用 `--device` 指定。测试在临时目录阻止第一个 proof 点的临时文件创建，确认异步写入失败会终止任务，再解除阻塞并检查暂停和余数保存。

提交格式测试读取本地 `.refactor/AutoPrimeNet/autoprimenet.py`，仅提取解析和参数构造部分，不执行通知和网络传输。提供 `--reference` 指向 Prime95 的 M1310723 结果目录并提供 `--cache` 指向已验证的 power 5 缓存子目录 `M1310723-3`，可额外对拍关键字段和 proof 文件。

最后一条命令使用前文导入 proof 的示例产物。`--compare` 后依次传入本程序结果目录、Prime95 离线结果目录、指数。队列测试默认在临时目录运行，可传入 `--output` 和一个尚不存在的目录来保留记录。以下可选回归需要 CUDA 和本机已有的 `wide_auto_b2` 固定存档。两项开关能独立使用。脚本校验存档的 SHA-256 并在副本上运行。

```powershell
python -B test/stage1/test_prpcf_queue.py $ecm --cuda-stage1 `
  --stage2-snapshot data/experiments/cpu_b2_0912/eds4/wide_auto_b2/point.save `
  --output "data/experiments/prpcf/local-queue-$([DateTime]::UtcNow.Ticks)"
```

详细输入和记录见[开发草稿](../development/PRP_CF_DRAFT.md)。
