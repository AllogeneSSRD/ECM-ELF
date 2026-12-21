# PrimeNet 任务领取与结果提交

ECM-ELF 可以通过 PrimeNet v5 注册电脑、同步 worker 偏好、领取 ECM 和 PRPCF 任务、上报进度、提交 JSON 结果和上传 PRP 证明文件。**默认关闭同步，启用后默认仍是本地模拟。** 只有选择 `https` 并启用同步，配套的同步进程才会联系 PrimeNet。

| 模式 | 同步行为 | 配置旁的状态目录 |
| --- | --- | --- |
| `simulation` | 使用本地模拟服务，可在 `mock.json` 预设任务和故障 | `<配置文件>.primenet-sim/` |
| `https` | 使用真实 PrimeNet 服务，忽略模拟服务的场景和回执 | `<配置文件>.primenet/` |

**请为模拟和真实工作使用不同的目录、配置、队列和提交文件。** 两种模式独立保存实例标识、历史基线和回执，但工作流路径由同一份 TOML 决定。模拟任务也会写入工作队列。直接切换模式不会移走测试任务或隔离后续计算产生的结果。

### 联网前须知

- 真实模式按 [PrimeNet v5 Web API](https://v5.mersenne.org/v5design/v5webAPI_0.97.html) 以 ECM-ELF 的真实名称和版本注册，使用 [AutoPrimeNet 普通客户端](https://github.com/tdulcet/AutoPrimeNet/blob/main/autoprimenet.py)的请求格式。在 Windows 上已用 ECM-ELF 0.98.0 验证具名注册、偏好同步、PRPCF 首测领取、手工分配的进度上报、服务器任务枚举、带 AID 的 PRPCF 合数结果提交和对应 proof 上传。ECM 领取与提交、PRPCF 复核、可能素数结果、无 AID 结果和最终计分尚未在线验证。
- `uc` 发送登录 ID、电脑名、软件及系统版本标识、实例和硬件标识、CPU 型号与特性、频率、核心数、缓存和内存等信息。登录 ID 和电脑名均须为 1 到 20 个允许的 ASCII 字符。实例标识随机生成并持久保存，硬件及 Windows 标识由本地信息和实例标识计算。注册不读取 MAC 地址、产品密钥或账户 SID。
- `po` 同步本地 worker 数量及各自的工作偏好。`ga` 申请或枚举任务，`ap` 确认分配并更新进度。`ar` 提交所选 JSON，可能包含结果中的用户及电脑名称。关闭自动提交不影响注册与进度上报。
- Windows 使用 WinHTTP。其他桌面构建通过 CMake 查找 libcurl，缺少该依赖时仍支持本地模拟。v5 请求固定发往 `v5.mersenne.org`。所有 HTTPS 请求均校验服务器证书和主机名，不跟随重定向。真实模式不会记录完整请求 URL。
- `status`、任务 `preview` 和不带确认标识的 `history` 只读本地数据。已经运行的后台同步进程按自己的配置独立工作。

## 从 GUI 启用

将配套的 `ecm.exe` 放在 GUI v2 可执行文件旁，打开一个工作流 TOML，进入 **PrimeNet**。只看任务参数时，展开「任务预览」即可，无需启用同步。

1. 选择「设置 PrimeNet」，填写结果署名、PrimeNet 登录 ID 和电脑名。登录 ID 在界面中遮挡显示，一个工作流共用一个登录 ID。各 worker 仍可使用自己的结果署名。
2. 默认使用本地模拟。需要联网时勾选「使用真实 PrimeNet HTTPS 通信」。选择自动补领、自动提交、结果类型、proof 上传和后台运行方式。展开「领用限制与 B1 映射」可以修改全局策略。需要分别配置时，在 TOML 的 `[worker.N]` 设置同名键。
3. 核对身份、任务和结果范围。真实模式还须勾选联网确认，再点击「连接 PrimeNet」。启用后立即开始同步。同步进程首次扫描时登记已有结果，随后只自动处理符合条件的新增结果。页面显示同步时间、各 worker 的积压、暂停补领的原因、未结 AID 和结果状态。

GUI 使用独立的 `ecm primenet run` 进程。默认随 GUI 退出，可勾选关闭 GUI 后继续运行。已有独立进程持有配置时，第二个常驻进程会退出。停用同步不会删除队列、保存点或待发结果。关闭自动补领仍可报告进度和上报结果。需要切换通信模式时，先停用同步，再重新进入引导。

## 从命令行配置

`setup` 保存身份、启用同步，并立即执行一轮同步。省略 `--transport` 会沿用已有配置，新配置默认模拟。**已有配置若选择了 HTTPS，执行 setup 或启动 GUI 的同步进程可能立刻注册、领取和提交。**

在独立工作流中把下面的选项合并到对应表，可让新的 HTTPS 实例先只注册并同步偏好。准备好工作流后再按需打开自动补领与自动提交。已有实例还会处理未确认的分配和进度。

```toml
[primenet]
enabled = true
transport = "https"
auto_fetch = false
auto_upload = false
```

### 登录 ID 和结果署名

| TOML 配置 | 用途 | AutoPrimeNet 的 prime.ini 对照 |
| --- | --- | --- |
| `[primenet].user_id` | [PrimeNet 登录 ID](https://www.mersenne.org/update/)，用于注册请求的 `u`、回执归属校验和 proof 上传的 `UserID` | `[PrimeNet] username` |
| `[shared].user` | 本地 JSON 结果署名。可使用公开名称，各 worker 可以单独指定 | `[PrimeNet] user_name` 是公开名称 |
| `[shared].computer` | 本实例的电脑名 | `[PrimeNet] ComputerID` |

登录 ID 为空时，客户端沿用 `[shared].user`。若登录 ID 与公开名称不同，请在**本地工作流**填写 `user_id`。只需参考已有配置中的登录 ID，每个计算实例使用自己的电脑名、GUID 和状态目录。请勿把真实登录 ID、GUID 或生产配置提交到仓库。

命令行 `setup` 可用 `--user-id`、`--user` 和 `--computer` 分别指定这三项。交互式引导可按回车保留当前登录 ID。对 `sync`、`run`、`recover` 等命令，`--transport` 用于核对配置，值不一致时命令停止。直接修改 TOML 不会单独创建常驻进程。

### 分步注册和核对分配

需要逐项核对时，先关闭其他常驻同步进程。下列命令使用已经启用 HTTPS 的工作流，会连接真实服务器。它们不会提交结果，普通的 `sync`、`recover` 和 `run` 仍按配置自动领取和提交。

| 命令，在 `ecm primenet` 后使用 | 行为 |
| --- | --- |
| `register` | 只注册或核对本机实例并同步偏好。服务端确认的 GUID 写入 `[primenet].computer_guid`，模拟模式不写此字段 |
| `fetch --worker 1` | 只为指定 worker 申请至多一份任务。若上次领取或确认未完成，先恢复该任务。PRPCF 手动领取允许在估时未知时再申请一份，保留指数、数量上限和无任务退避 |
| `progress --worker 1` | 只上报该 worker 已跟踪且到达上报时间的队列任务 |
| `progress --worker 1 --include-existing prpcf` | 另外上报该 worker 队列中带 AID 的手工分配 PRPCF 或 PRPCF-DC，在服务端确认后纳入本机跟踪 |
| `retry-prp --worker N --exponent P [--fft-length L]` | [单份恢复](#恢复被拒绝的-prpcf)明确被拒绝的 PRPCF，复核分配后提交一条结果，不领取新任务 |
| `proofs` | 只重试[待传 proof 文件](#自动上传-proof)，不注册、领取或提交 JSON |
| `assignments --worker 1` | 从服务器枚举当前未结分配。返回的 `remote` 列表中 `tracked` 表示该 AID 是否在本地账本中，不申请新任务 |

手工分配的任务首次上报时，服务器可能把同账号下的分配转到当前电脑，见 [PrimeNet v5 §5.6.4](https://v5.mersenne.org/v5design/v5webAPI_0.97.html)。只在确实需要接管时使用 `--include-existing prpcf`。此操作不改写原任务行。没有 AID 的本地任务不会自动注册。

### PRPCF 估时与补领

**用已保存的迭代数上报进度，用实测速度估算时间。** 日志中的进度即使领先于保存点，也不会直接提高上报百分比。每次同步按 worker 读取[保存点和日志](PRP_CF.md)，同一指数在一轮内只采样一次。

| 数据来源 | 用法 |
| --- | --- |
| `resume`、`backup` 和 `X-<迭代数>.bin` | 按当前 power 查找连续的证明点，校验末端的文件头、长度、余数范围和 CRC32C，与轮换保存点取最大的可用迭代数。只检查连续序列末端，不能替代计算时的完整校验 |
| `X-<p>.bin` 和 `fold-<k>` | [清理中间点](PRP_CF.md#完成后的清理)后，开启 proof 的任务仍可复用主链。同步器校验终点与当前 power 的完整折叠缓存，两者的终值一致才按主链完成计。缺失或损坏时仍按连续采样点和轮换存档计算 |
| `lane_log` | 优先取同一 worker、同一指数、同一批次宽度下两条 `iter` 的差值除以经过秒数。观察窗口为 5 到 180 秒。只有一个速度样本时可直接读取该任务的 `iter_per_s` |
| `checkpoint`、`batch_log` | 没有可用的单路斜率时，优先取前后保存点的步数差和修改时间差。旧日志仍可读取 `lane_iter`，仅旧格式的批次速度需要除以并行数。只读最近两小时内更新的共享日志末尾 512 KiB |
| `worker` | 新任务可借用本 worker 同一设备配置及缓存目录最近 7 天的速度。按指数计算量归一化后取中位样本，仅在参考指数的一半到两倍内换算。设备负载、批量和 FFT 长度变化会带来误差 |

**主链结束后，查看[证明进度](PRP_CF.md#proof-生成与进度)和预计剩余时间。** 主链在结单前最多上报 99.9999%。折叠、校验有各自的进度计数，只有保存点确认主链到达终点，才会采用当前 proof 阶段和 ETA。进度事件不能代替结果的 `accepted` 或 proof 的 `uploaded` 回执。

- 同步器从对应 worker 的日志读取 `prp_proof`。按指数和 power 匹配，忽略过期、越界和其他 worker 的样本。当前阶段采用最近 30 分钟的有效事件，`proof_phase`、`proof_done`、`proof_total` 分别表示阶段和该阶段计数。变化的 proof 进度可按 PRPCF 上报周期更新 ETA，主链百分比不会随折叠重新从零开始。
- 折叠时本地任务详情还提供 `proof_level`、`proof_power`、`level_done`、`level_total` 和 `resumed_levels`。仅有 `fold_eta` 时，同步器需要另加完整验证估时，优先使用兼容的验证历史，缺少历史时按主链速度估算。恢复过程中只计算剩余折叠量，恢复后完成的短样本不会覆盖正常任务的完整耗时记录。
- `proof_seconds` 包含准备、折叠和验证的预计剩余时间。同步器在同一 worker、设备配置、缓存目录和 power 下，优先选相同并行数、相同主链执行方式的样本。直接从终点恢复可能需要重新编译设备计划。找不到匹配组时使用同 power 的最近有效样本。样本来自最近两小时的完成记录，保存到本地账本，限 7 天内使用，指数换算范围为样本的一半到两倍。
- `prepare_ms` 表示其中准备阶段的预计剩余毫秒数。先从实测时间中分离读盘、设备初始化等开销，再按已知因子乘积减一的位数 `factor_bits` 和梅森指数换算模幂时间。首位用于初始化，换算时只计算余下位数。开始准备后优先采用现场 `prep_eta`，不会把它单独当作整个证明的剩余时间。旧日志缺少拆分数据时沿用整体样本。首次编译、缓存和其他设备负载仍会影响估时。
- 首次运行缺少历史样本时，先按主链估时。主链结束后若仍无可用的 proof 估时，按工时补领的 worker 暂时显示 `prp_sampling`，取得样本后重新评估。只按数量补领时仍执行分配数上限。并行折叠和校验按同一批中最晚完成的任务计算积压。

单条主链剩余秒数为剩余迭代数除以每秒迭代数，向上取整。批次按实际观测到的并行度和配置上限划分，遇到优先级变化、非连续任务或重复指数时分批。当前批次已经推进时，新领任务在后面等待。并行批次取各路最长耗时，串行批次累加。worker 的 `prp_seconds` 表示可估算的 PRP 总工时，分配的 `remaining` 是自身剩余时间，`eta` 还包括前面的 PRP 批次。估时不含将来的停机和网络等待，也不能精确预测混合队列中其他类型工作的插队时间。

- GUI 中，要让指定 worker 在启动时运行，并在队列自然耗尽后继续处理新分配，请设置该 `[worker.N]` 的 `autostart = true` 和 `auto_fetch = true`。有活动的同步进程、状态显示在队且本地有可执行任务时，GUI 才会唤醒因队列清空而退出的 worker。手动停止、计划暂停、启动故障保护以及未保存的配置均会阻止自动唤醒。手动重新启动可恢复此行为。独立的 `primenet run` 只负责同步。
- 默认先领一份。缺少可用速度时显示 `prp_sampling`。有了样本后按 `work_cache_hours` 的半量和满量阈值补领，每轮每个来源最多申请一份。`work_cache_hours = 0` 时允许没有速度样本的 PRPCF 按份数补领。已跟踪和队列中未接管的带 AID 分配都占用 `max_assignments` 名额。
- `unknown_duration` 的 `timing_wait` 会指出原因。检查其他尚无法估时的工作、Stage1 或 Stage2 的耗时记录，或已结束分配的结果回执。损坏且没有可用备份、已确认的进度回退或分配冲突都会暂停相关任务的补领和上报。
- 原生 PRP-3 提交行包含 `fft-length`。同步器按所选方案长度填写 `fftlen`，并为使用 Gerbicz 校验的本程序主链填写 `gbz=1`。不能省略 PRPCF 结果的 `fftlen`。
- `ap` 的 `p` 为有效迭代数除以指数的百分比，结单前最高 99.9999%。`e` 为预计到完成的秒数。无法估算时请求暂用 7 天，本地 `eta = 0` 表示未知，不用这 7 天计算缓存。首次得到估时且距上次上报至少 5 分钟时可提前更新。
- `prp_checkin_minutes` 默认 15，范围 5 到 1440 分钟。首次确认和有新进度时，下一次上报间隔 `d` 取该值与 `checkin_hours` 中较短的一个。到期没有新进度时恢复普通间隔。断网后按最新保存点上报，只有成功回执才更新 `reported_iterations`、`reported_percent`、`reported_eta` 和 `report_interval`。命令 `assignments` 可核对 AID 归属，不能查询服务器记录的进度百分比。

服务器回执的 `u` 必须与有效登录 ID 相符，比较时忽略大小写。如果具名账号收到 `ANONYMOUS` 或其他账号，常驻同步立即停止，不会接管已有任务、领取新分配或发送结果。请在 [PrimeNet 电脑列表](https://www.mersenne.org/cpus/)核对归属，保留本地状态目录，避免重复注册。

首次注册尚未确认且没有任务和结果记录时，可保持原结果署名，更正登录 ID 或电脑名后重试。客户端保留原 GUID 和历史基线。若服务器仍返回匿名归属，参见 [PrimeNet v5 §5.1.4](https://v5.mersenne.org/v5design/v5webAPI_0.97.html)。已绑定匿名账号的实例可能需要管理员处理。请勿删除有任务、结果或未确认请求的状态目录。注册成功后，客户端核对登录 ID 和电脑名，禁止静默换绑账号。

实例标识先保存在状态目录，只有通过归属校验的注册回执才会写入 TOML。重新启动时会核对两处 GUID，请将 TOML 和对应的状态目录一起保管。注册成功与服务器实际发放任务需要分别验证。按公开接口 §5.1.4，新版本字符串可自动登记，获得任务还取决于应用和处理器描述的匹配规则及工作供应。

### 在隔离目录试用模拟服务

下面的示例假设在只有测试文件的新目录中运行，且 `ecm.exe` 可由 PATH 找到。命令显式指定 TOML，省略路径时使用程序目录中的 `ecm.toml`。首次执行 `setup` 可以交互输入两个名称，或加 `--user` 和 `--computer`。

```powershell
ecm primenet setup --transport simulation --config demo.toml --user Example --computer TestPC
'ECM2=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,1,2,127,-1,950000,95000000,4' | ecm primenet preview --config demo.toml --worker 1
```

该行只用于测试格式。预览会返回倍率后的输入、档位来源、相对倍率、最终 B1、曲线数和可执行行。也可加 `--input FILE`，每行一份任务。预览不会改写工作队列。

在 `demo.toml.primenet-sim/mock.json` 中放入以下场景。没有场景文件时，模拟服务器没有新任务。

```json
{
  "assignments": [
    {"worker": 1, "line": "ECM2=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,1,2,127,-1,950000,95000000,4"}
  ],
  "timings": {"1": {"stage1_seconds": 60, "stage2_seconds": 120}}
}
```

```powershell
ecm primenet sync --config demo.toml
ecm primenet status --config demo.toml
ecm primenet recover --config demo.toml
ecm primenet run --config demo.toml --interval 60
```

- `sync` 完成一轮同步。例中的任务以 B1 1000000、B2 0、4 条曲线进入本地队列。模拟列表中每个 AID 只能领取一次。若需测试另一份任务，请换一个 32 位十六进制 AID。
- `status` 读取上一轮的本地摘要。`recover` 按原 worker 枚举未结分配，并查询本地模拟服务保存的接收记录。它也会执行普通同步流程。
- `run` 默认每 60 秒同步一次。自动提交开启时，每秒检查一次提交文件大小和修改时间。完整的新结果会提前触发同步。结果写入时任务可能仍在队列，待发结果存在时也监视队列文件，任务移出后再检查提交。同步失败时指数退避，最长一小时。可用 Ctrl+C 结束。没有可领任务时，单个来源延后 5 分钟再问，模拟任务列表改变时重新检查。
- `timings` 的单位是每条曲线的秒数，供离线场景控制调度。可省略。另可设置 `"offline": true`、`"drop_after": "ga"`、`"drop_after": "ar"` 或 `"errors": {"ap": 30}`，分别观察断网、领取回执丢失、结果回执丢失和明确拒绝。移除对应字段即可结束故障模拟。

## 领取与进度

完整的默认值、范围及 worker 覆盖见 [TOML 参考](../ECM_TOML_REFERENCE.zh-CN.md#primenet)。在 `[primenet]` 设置 `work_preference`，或在 `[worker.N]` 覆盖。只对新请求附带配置的指数上下限。新分配先保存原始参数和本地计划，首次 0% 进度得到确认后，才追加到对应 worker 的队列。已有 AID 保持原计划。

| `work_preference` | 领取类型 | 本地队列 |
| --- | --- | --- |
| `5` | 小梅森数 ECM | `ECM2=` |
| `8` | 余因子 ECM，默认 | `ECM2=` |
| `160` | PRPCF 首测 | `PRP=` |
| `161` | PRPCF-DC 复核 | `PRPDC=` |

PRPCF 使用带已知因子的梅森数任务，保留筛选深度、已节省测试量和因子列表，使用底数 3、余数类型 5。首测和复核都写[原生 PRP-3 结果](PRP_CF.md)。这两类任务由可运行 Stage1 的 worker 接收，不占 ECM Stage2 容量，也不应用 B1 映射或曲线数限制。默认冷启动和补领策略见 [PRPCF 估时与补领](#prpcf-估时与补领)。修改偏好不会改变已领取的任务。

预览和 `mock.json` 的 `line` 也接受以下格式。例子仅用于模拟。

```text
PRP=BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB,1,2,29,-1,99,0,3,5,"233"
PRPDC=CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC,1,2,29,-1,99,0,3,5,"233"
```

`work_preference` 决定领取类型。已在队列中的任务按 [`queue_order`](STAGE1.md#队列优先级) 执行。

### ECM 领取参数

1. 用服务器 B1 乘 `ecm_bounds_multiplier`，小数向上取整为 X。
2. 默认在[共用档位表](../../src/common/stage2/planning/standard_b1.h)内按绝对差取最近档，等距取大。表外保留 X。对应 25 至 75 位、每五位一档的 B1 依次为 50 千、250 千、1 百万、3 百万、11 百万、44 百万、110 百万、260 百万、800 百万、24 亿和 72 亿。
3. 自定义表按升序填写。先筛选满足 `ecm_b1_min_ratio ≤ 档位 / X ≤ ecm_b1_max_ratio` 的档位，再就近选择。未命中时，`builtin` 在同一限幅下重试内置表，`keep` 直接保留 X。仍无合格值也保留 X。关闭映射时只应用倍率。
4. 计划 B2 固定写 0，由现有 Stage2 自动选界或比例策略决定。曲线数应用本地上下限。已经生成的结果始终报告实际参数。

```toml
[primenet]
enabled = true
ecm_bounds_multiplier = 1.25
ecm_min_curves = 64
ecm_max_curves = 128
upload_types = ["F", "NF", "PRP"]

[worker.2]
ecm_b1_map = "custom"
ecm_b1_levels = [44000000, 55000000, 110000000]
ecm_b1_min_ratio = 0.8
ecm_b1_max_ratio = 1.25
ecm_b1_fallback = "builtin"
```

本例中服务器 B1 为 40000000 时，X 为 50000000。worker 2 选 55000000，未覆盖映射策略的 worker 选 44000000。倍率只乘一次。

### 两阶段分开运行

自动领取 ECM 要求来源能执行 Stage1，并通过本地 `ecm-elf` 路由交接到可以执行 Stage2 的已配置 worker。Stage2 可以由另一个 worker 完成。进度始终用领取方的编号上报，本地编号从 1 开始，服务端编号从 0 开始。

| 观察项 | 如何决定是否继续领取 |
| --- | --- |
| 未结份数 | 每个来源默认最多 2 份。交接到 Stage2 后仍占名额，最终结果确认或仅有因子的任务本地结束后释放。每轮每个来源最多新领一份 |
| 本地缓存 | 默认以 12 小时为目标，降至一半开始补，达到目标停止。设为 0 时不设本地工时目标 |
| Stage2 积压 | 按接收 worker 汇总已排队和预计交接的曲线。默认达到 24 小时暂停，降至 12 小时恢复。每次获得新分配后重算 |
| 耗时未知 | 冷启动时同一条共享路由先试一份。可从单一接收者、单份在途工作的阶段切换粗估每曲线耗时，包含等待时间。没有观测依据时不按零工时补满 |
| 进度 | 使用原 AID、队列、finished 和共享检查点。按 save 的记录范围合并 PART 和最终行，避免重复计算。默认每小时报告，待结单进度不超过 99.9999% |

多个可选接收者按所有可能命中的路由预留容量，实际交接后按队列位置计算。路由不完整、非本地交接和无法识别的队列工作会保守暂停补领。当前估算没有按物理设备合并不同 worker 的吞吐，也不探测设备在线状态。工时阈值用于决定是否再领下一份，单个大任务可以超过阈值。

## 提交与历史记录

只读取工作流配置的 [Stage1 和 Stage2 提交文件](ECM_RESULTS.md)。每行是完整的 JSON，内部诊断 JSONL、未写完的行和旧文本不会上报。`ar` 请求在 `m` 中保留 JSON，未分配结果用 `k=0`。内置客户端对各曲线模型和无 AID 结果的真实提交及计分尚未验证。

| `upload_types` | JSON 条件 | 默认 |
| --- | --- | --- |
| `F` | ECM 因子，`stage` 为 1 或 2，按无分配结果上报 | 开 |
| `NF` | ECM 未发现因子，B2 大于 B1 | 开 |
| `PRP` | [原生 PRP-3](PRP_CF.md) 的 C 和 P，两种状态原样保留 | 开 |
| `S1-NF` | ECM 未发现因子，B2 等于 B1 | 关 |

**因子先报，AID 留给后续的 Stage2 NF。** 两个阶段的 F 都在读到完整行后优先发送，使用 `k=0` 和 `d=0`，发送的 JSON 去除 `aid`。源文件和本地记录保留原始 JSON。按目标和因子逐个去重，时间、阶段、曲线、worker 或 AID 不同不会导致重报。同一行包含新旧因子时，只发送新增部分，并同步更新 ECM-ELF 的校验值。若裁剪因子列表需要改写无法验证的第三方校验值，保留该行待核对。

| 产生存档的 worker 设置 | 发现 Stage1 因子后 |
| --- | --- |
| `stage2_after_factored = 0` | 立即报 F。已交接的分段仍按实际状态跟踪 |
| `stage2_after_factored = 1` | 立即报 F。有可用 Edwards 终点时，继续跟踪余因子交接和实际接收者。Stage2 新发现的因子同样立即上报 |

本地领取的任务在 Stage2 完成、队列及交接文件中都没有活动项后，才由最后一条匹配的 Stage2 NF 带原 AID 和 `d=1` 结单。不同曲线的 B2 不一致时，直接使用已发布汇总 JSON 中的 B2，不按逐曲线覆盖暂停提交。启用 `S1-NF` 后，Stage1 NF 始终用 `d=0`。

Stage1 命中后，已取消的分段和零曲线收尾行不计为已完成的 Stage2 曲线。只有因子且本地工作已结束时，任务显示「因子已报，保留 AID」并释放本地名额。同步器不会补造 NF、再次发送 F、自动退回或关闭这份分配。后续若收到合法的 Stage2 NF，仍可结单。PRP 按原始 C、P 状态提交结果和已有证明元数据。证明文件见[自动上传 proof](#自动上传-proof)。

首次扫描将现有合法行登记为历史，包括同秒和时间超前的旧行。后续按启用时间和内容标识去重，已进入待发队列的 JSON 独立保存。成功交换后更新 `[primenet].last_sync_utc`。仅修改这个时间不会触发历史重传。请保留配置旁的状态目录。

### 自动上传 proof

**只有自动收集的 PRP-3 结果收到成功回执后，才会发送对应的证明文件。** 可在 PrimeNet 页单独关闭此功能。设置位于全局 `[primenet]` 表。下列值均为默认值。

```toml
[primenet]
auto_upload_proofs = true
proof_chunk_mib = 7
prp_checkin_minutes = 15
```

1. 需要开启 `auto_upload` 和 `auto_upload_proofs`，并在 `upload_types` 中包含 `PRP`。有无 AID 均可。同步器只跟踪收集时满足上述条件且带 proof 元数据的新增结果。启用前的历史、手工补传的 JSON、关闭 proof 上传时收集的结果和孤立文件不会自动补传。关闭开关会暂停已登记的待传文件。
2. 客户端从对应 worker 的 `prp_cf_output/M<指数>-3/M<指数>.proof` 读取文件，核对 v2 文件头、指数、已知因子、power、长度和整个文件的 MD5。缓存目录 `prp_cf_cache` 不参与查找。请在上传成功前保留原文件，不要用另一组因子或 power 覆盖它。不会发送 `.cert`、保存点或本地诊断 JSON。
3. 真实模式通过 HTTPS 向 `www.mersenne.org/proof_upload/` 发送登录 ID、指数、文件大小和 MD5。仅向服务返回的 `mersenne.org` 或其子域名的 HTTPS 地址发送所需字节。每块包含偏移、长度和内容 MD5。`proof_chunk_mib` 范围为 1 到 8 MiB。每轮先处理任务和结果，再传至多 8 块，运行约 45 秒后在块间让出同步周期。模拟模式只做本地文件检查并产生模拟回执。
4. 只有明确的 `FileUploaded` 或查询该文件时服务器明确返回已存在的 `error_status = 409` 才记为完成。成功后保留本地文件。断线或回执丢失时，下一轮重新查询缺失范围，按服务器记录续传。每次失败从 1 分钟起退避，最长 1 小时。**重试 proof 不会重发已经接收的结果。**

在 GUI 或 `ecm primenet status` 的 `proofs` 中查看进度。`received` 是服务器缺失区间以外的字节数，`bytes` 是总长度。结果已显示 `accepted` 时，文件可能仍在等待。

| 文件状态 | 处理 |
| --- | --- |
| `queued`、`retry` | 等待下一轮上传或重试。恢复联网后会继续 |
| `missing`、`review` | 查看输出目录，恢复与原结果匹配的文件。可用「重试 proof」或 `ecm primenet proofs --config ecm.toml` 跳过退避，单独重试 |
| `uploaded` | 文件已确认，后续同步跳过。模拟回执只在当前模拟目录有效 |

### 手动补传

**不建议补传历史记录。** 本地记录无法判定哪些结果已由其他工具提交。确有需要时，在 GUI 输入起止 UTC，预览后点击「检查补传内容」，再在弹窗核对范围和数量并确认。命令行也要先预览。

```powershell
ecm primenet history --config demo.toml --from 2026-01-01T00:00:00Z --to 2026-01-31T23:59:59Z
```

两端均包含。第二次执行同一命令并加 `--confirm TOKEN`，将 TOKEN 换成刚返回的 `token`。配置路径、模式、身份、范围、结果类型或选集变化时需重新预览。补传遵循结果类型设置，排除已确认和回执不明的记录，不前移自动同步时间。

## 断网与恢复

确认过的缓存任务可离线执行。断网期间保留待发结果。恢复后只报告最新进度。领取回执丢失时，先按原 worker 枚举未结分配。服务端已分配 AID 但任务内容无法安全解析时，保留分配并标为 `blocked`，该 worker 暂停补领。未经确认的任务不会写入队列。

| 结果状态 | 含义和处理 |
| --- | --- |
| `ready` | 尚未发出，或服务端明确返回可重试错误。自动提交开启时会在后续同步继续处理自动收集的记录。手动补传需要重新确认 |
| `accepted` | 已收到成功回执。重启后跳过 |
| `unknown` | 请求可能已发出，回执丢失、截断、身份不匹配或 HTTP 状态异常。保留记录，避免自动重发 |
| `denied` | 服务端明确拒绝该结果，查看 `status` 中的错误码 |
| `review` | 结果与任务不匹配，或无法安全重写校验。请核对原始提交行及分配 |

`recover` 同时执行普通同步流程，仍可能补领和上报。模拟服务能通过自己的接收记录核实丢失的回执。真实模式无法凭未结分配列表证明某条结果已被接收，尤其是无 AID 的 F。此时 `recover` 保留 `unknown`，需另外核对服务端记录。

停用时，已发出的请求可能仍会返回。客户端保存回执，在继续发出请求前检查配置和停止信号。服务端明确拒绝访问、程序或身份等情况会停止本次常驻同步。核对错误和注册信息后再启动。

### 恢复被拒绝的 PRPCF

先用 `status` 区分结果被拒绝和 proof 上传失败。只有结果状态为 `denied`、错误码为 7、且已查明参数问题时，才使用 `retry-prp`。已接收、回执不明、手动补传和无 AID 结果都不能通过此命令重放。

1. 查看 `issues` 内的参数错误。缺少 `fftlen` 时，按计算日志中的实际 PRPLL 方案核对长度。对形如 `类型:宽度:中间维:高度:变体` 的方案，长度等于 2 × 宽度 × 中间维 × 高度。不能用指数、类型编号或估算值代替。
2. 对该 worker 的单个指数执行 `ecm primenet retry-prp --worker N --exponent P --fft-length L --config ecm.toml`。已有 `fft-length` 时省略补充参数。命令核对原始结果、已完成队列和服务器仍持有的同一分配，只补齐明确缺失的字段。不会回写原始结果行。
3. 收到接收回执后，下一轮普通同步或 `primenet proofs` 可传对应文件。其余被拒绝的结果仍须逐条处理。

### 本地状态和离线验证

两种模式各自的 `state.json` 保存实例身份、任务、启用基线和待发结果，`status.json` 提供界面摘要。仅模拟模式使用 `server.json` 保存模拟服务端记录并在 `requests.jsonl` 保存请求参数和编码后的查询串。文件可能含用户名、电脑名和完整结果。请勿公开这些文件或在运行中手动改写账本。换账号应使用独立的配置、队列和状态目录。

用桌面 CMake 工程单独构建 `ecm_primenet_fixture` 目标。在 Windows MSVC 下，该目标编译正式 HTTPS 适配器，链接到[模拟 WinHTTP 函数](../../tools/test/primenet_winhttp_fixture.cpp)。其他构建在 HTTPS 适配器入口替换网络。所有测试都由[本地脚本](../../tools/test/primenet_http_fixture.cpp)提供响应。以下两个测试套件都可以运行在该程序上。第二个套件会检查文件名和测试程序身份，防止把联网请求交给正式程序。可选的 `--worker-exe` 只在独立的禁用同步配置下执行本地 CPU 工作，生成实际 PRP-3 结果和 proof。所有网络请求仍由测试程序截获。

```powershell
$fixture = 'build_local/primenet-test-098/ecm_primenet_fixture.exe'
python -B tools/test/test_primenet.py --exe $fixture
python -B tools/test/test_primenet_http.py --fixture $fixture --worker-exe build_local/bin/ecm.exe
```

协议和架构分析保留在[开发草稿](../development/PRIMENET_DRAFT.md)。
