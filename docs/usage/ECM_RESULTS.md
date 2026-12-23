# ECM 结果输出

默认提交文件为 `results.json.txt`，每行一条结果，可包含 ECM 和 [PRP-3 提交行](PRP_CF.md#手工提交用的-json)。下文说明 ECM 字段和发布方式。Stage1 同时写入内部 JSONL，Stage2 队列可选写入逐曲线诊断 JSONL。Stage2 队列将已完成曲线、因子和待发布的 NF 保存在任务 ckpt。程序在本地生成结果。可选的 [PrimeNet 同步器](PRIMENET.md)从提交文件读取结果，默认跳过历史和 Stage1 NF。PRP 结果获接收后可[上传对应的证明文件](PRIMENET.md#自动上传-proof)。两个阶段的因子均按无分配结果上报。同步默认关闭，启用后默认本地模拟，显式选择 HTTPS 才会联网。

## 共用发布接口与实现

Stage1、OpenCL worker 与 CPU/CUDA Stage2 共用 `internal_json` 和 `submission_json` 生成结果。Stage1 通过 `publish_stage1_batch` 排序并发布整批结果。Stage2 任务从 ckpt 发布因子和汇总 NF。 [结果接口](../../include/ecm/io/results.h) · [发布实现](../../src/io/results.cpp)

## 文件与身份

Stage1 通过 TOML 的 `stage1_results_file`、`stage1_submission_file` 配置两份结果，默认内部文件为 `stage1_results.jsonl`。CPU Edwards Stage2 使用 `--results INTERNAL.jsonl --submission results.json.txt`；CUDA 也支持这两个参数，TOML 对应 `stage2_results_file` 和 `stage2_submission_file`。CPU 直接运行 save 的内部结果路径由 `--results` 设置；队列从 TOML 继承逐曲线输出路径，显式 CLI 优先。提交路径的默认值及范围见生成的 [TOML 参考](../ECM_TOML_REFERENCE.zh-CN.md)。

各程序默认读取 exe 同目录的 `ecm.toml`，`--config FILE` 显式覆盖。身份键为 `user`、`computer`；空值省略对应 JSON 字段。全局值可由 `[worker.N]` 覆盖，启动时通过 `--worker N` 选择。Edwards CPU Stage2 的 `--user`、`--computer` 最后覆盖 TOML，显式空字符串也生效。Stage2 曲线发布使用[任务配置快照](STAGE2.md)，已记录的 checkpoint 发布内容沿用原身份。

本地配置可使用以下空值模板，实际值只填入被忽略的 TOML：

```toml
[shared]
user = ""
computer = ""

[stage2]
stage2_submission_file = "results.json.txt"
```

TOML 相对输出路径基于 TOML 目录，显式 CLI 路径基于当前目录。默认提交文件为 worker 1 的 `results.json.txt`，其他 worker 自动添加后缀。Stage1 与 Stage2 使用同一版本的写入协议时可共享提交路径，发布按路径锁串行执行。输入 save、内部结果与提交文件使用不同路径。GUI 的 Result 面板读取提交文件，提供筛选和原文复制。 [GUI 结果面板](GUI.md#result)

AID 可省略；CPU/CUDA Stage2 直接读档均可用 `--aid`，Stage1 与 CUDA Stage2 队列沿用任务的 AID。没有 AID 时不生成虚构值。程序名和数字版本由 [ecm_program_version.h](../../include/ecm/platform/program_version.h) 统一维护。Windows x64 平台号为数字 4；其他平台不冒用该编号。program.version 使用纯数字点分版本，Git 哈希放在构建身份中。Stage1 的 `source-build` 从链接后生成的 `ecm_stage1_build_identity.txt` 读取入口/共用源码及构建档位指纹；复制程序时可一并保留该文件，缺失时明确使用 development。精确二进制以构建清单中的 SHA256 为准。CPU Stage2 内部结果的 `source-build` 保留 Git/入口源码指纹，GW 构建另含算术模块与 GW 库指纹；CUDA 内部结果的 source-build 直接记录当前可执行文件 SHA256，构建清单另存编译条件。

## 提交字段与参考 FFT

内部 JSONL 的公共顺序为 status、目标、worktype、b1/b2、d/poly-size、curves、曲线/sigma、fft-length、因子、程序/系统/时间与 checksum。CPU libecm 和 CUDA 的实际 fft-length 为 0，gwpoly 记录真实 GW 长度。执行诊断集中于 stage1-engine 或 stage2-engine；CUDA 在需要时记录调优样本 tune_observation，旧队列使用 queue_receipt 对账。调优计划及检查计数保留在 stage2-engine。关闭的 relocation/Auto B2 不生成整组零值。

梅森目标用 exponent 与 known-factors 精确表示，不重复存储 N_hex、参考表名称和模型。一般整数保留必要的完整 N。Python 分析入口通过 tools/ecm_report/result_format.py 在内存中兼容旧的 B1/B2、N_hex 等别名。内部文件不直接粘贴到手工提交页面。

提交文件每行一个 JSON 对象，UTF-8、以换行结束：

- NF：`status=NF`、目标、`worktype=ECM`、B1/B2、曲线数、参考 FFT、程序和 UTC 时间；Edwards 标记为 `Edwards:{}`。
- F：增加十进制字符串因子数组、stage 和原始 sigma，Edwards 使用 `Edwards:{sigma:…}`。Stage1 因子不写 B2。
- user、computer、aid、known-factors 仅在有值时输出。Montgomery 不添加 `Edwards` 字段；不冒用 Prime95 或其他 Stage1 程序名。
- 有实际 Stage2 几何参数时，字段连续排列为 `b2 → d → poly-size`。CUDA 直接使用已完成引擎返回的 D 和 baby 多项式大小，内部 JSONL 也在 b2 后记录这两个字段。Stage1 因子没有这些字段；CPU gwpoly 记录实际 D/P，并在其后输出真实 `stage2-fft-length`；libecm 当前没有导出对应几何参数，保持省略。
- 所有原生提交输出与转换器均附 `checksum:{version:1,checksum:…}` 及规范串需要的 `errors`/`os`。均省略 `security-code`，CRC32 不冒充缺少依据的 Prime95 SEC5。

完整梅森数或带已知因子的目标使用原始 exponent；其他明确的 k·b^n+c 输入写 k/b/n/c 并验证实际模数。其余整数写完整 N；超过 2000 个十进制字符时 N 使用 JSON 字符串。这个长整数扩展保留精确本地结果，不能据此宣称满足 PrimeNet 消息容量或已获手工提交入口认可；梅森数与 k·b^n+c 提交记录仍执行消息容量检查。

每个因子均验证 `1<f<N` 且 `f|N`。失败或未完成的当前曲线不生成 NF。提交 NF 的 B2 只声明已完成的 Stage2 请求界限，不把 libecm 内部可能超出的尾部覆盖算作额外工作。没有执行的 Prime95 D、poly-size 或 Stage2 FFT 参数不补造。Stage1 NF 的 B2=B1 同时用于内部和提交记录，仅表示 Stage1 覆盖。

Stage2 区间结果在内部和提交 JSON 里写入 `b2-min` 作为搜索下界，`b1` 始终取自存档。`b2` 是执行上界，凑整时可高于请求值。Stage1 命中记录省略 Stage2 两个端点。`b2-min` 是 ECM-ELF 扩展字段，现有 CRC32 槽位沿用原格式。

参考 FFT 来自 Prime95 31.6 `gwnum/mult.asm` 的循环 AVX-512 `zjmptable`，生成器 [generate_p95_fft_reference.py](../../tools/gen/generate_p95_fft_reference.py) 固化其中 241 个 `(max_exp, fftlen)` 容量对。选择满足 `max_exp≥P` 的第一项；例如 M127/M347 为 128，M2203 为 128，M11057 为 512。它是按原始梅森指数生成的报告参考值，不代表 CPU/GPU 实际执行了该长度 FFT，也不保证等于任意机器上 GWNUM 的运行时选择。

完整梅森数仅在 `N+1` 恰为 2 的幂时自动识别指数。余因子必须提供原始 `--exponent P` 与可重复的 `--known-factor F`，严格验证 `(2^P−1)/∏F=N`。CUDA 标准梅森队列自动携带这些字段。一般 N 没有原始梅森指数时仍使用 N 字段，FFT 参考按 `2·bitlength(N)+128` 的保守零填充容量选择；它不等同于 PrimeNet 梅森任务。梅森数与 k·b^n+c 提交行要求少于 2000 字节，过长的可选字段会报错；一般 N 的完整本地导出可以超过此长度，不代表服务器接受该扩展。

## checksum 计算方法

`checksum.version=1` 对应 PrMers ECM 规范串的 CRC32。计算对象是按约定提取的字段值，不是 JSON 文本。CPU/CUDA 内部记录、原生提交文件和转换器共用此规则；从最终记录计算，NF 合并修改完成时间后再次计算。所有路径都使用下列 16 个槽位，按次序用 ASCII 分号 `;` 连接，空槽保留，最后一个槽后不加分号：

1. 目标：十进制 exponent。一般整数及非梅森 k·b^n+c 扩展使用 `N=` 加实际模数的完整十进制值；转换器只接受经过目标关系验证的梅森任务。
2. 固定字符串 `ECM`。
3. 本次 factors：按数组原顺序用逗号连接十进制因子，无因子时为空。
4. known-factors：按数组原顺序用逗号连接十进制因子，没有时为空。
5. 十进制 b1。
6. 十进制已完成 b2，仅当 b2>B1 时写入；Stage1 因子没有 b2，仅完成 Stage1 的 NF 使用 B2=B1，两者此槽均为空。
7. 曲线及 sigma 标记，取值规则见下文。
8. 十进制 fft-length，直接采用这份结果实际记录的值。
9. 固定字符串 `invariant:0`，对应已验证成功结果中的 invariant 错误计数。
10. program.name，即 `ECM-ELF`。
11. program.version，即该结果记录的数字版本。
12. program.kernel/subversion 槽，本仓库当前为空。
13. program.details 槽，本仓库当前为空。
14. os.os，即 `Windows`。
15. os.architecture，即 `x86_64`。
16. timestamp，保留结果中的 UTC 字符串 `YYYY-MM-DD HH:MM:SS`。

Stage1、CPU/CUDA Stage2 使用共用 [内部序列化模块](../../src/io/results.cpp)；提交字段和数学一致性验证使用 [公共结果模型](../../src/io/results.cpp)。`stage1-engine.batch-seconds` 是整个批次的引擎及 text-save 发布墙钟时间，包含指数、曲线准备、运行中检查点、算术与因子验证，排除外层批次档案读取、输入预检与最终双 JSON 发布；它在逐曲线记录中重复，不能求和当作总耗时。

Stage1 内部 `fft-length=0` 表示没有 GWNUM 变换长度，提交版本使用正的 Prime95 参考容量；`stage1-engine.coverage=B1` 不表示执行过 Stage2。

第 7 槽：Edwards 先写 `E`，再写存在的十进制 sigma；Montgomery 只写存在的 sigma。逐曲线内部结果始终保留 sigma，故 Edwards NF/F 都为 `E` 加 sigma。转换器当前只处理 NF：Edwards 输出 `Edwards:{}`，此槽为 `E`；Montgomery 没有 Edwards 对象或 sigma，此槽为空。不从原始逐曲线回执额外补入合并结果已省略的 sigma，也不猜测 torsion 后缀。

设规范串为 S，以 UTF-8 编码为字节序列；不包含 BOM、JSON 引号、转义后的 JSON 表达、行尾换行或终止零字节。整数使用普通十进制，无千位分隔符或科学计数法；因子顺序、大小写、空槽和时间空格都参与校验。

CRC 使用标准反射 CRC-32/ISO-HDLC：宽度 32 位，初值 `0xFFFFFFFF`，反射多项式 `0xEDB88320`（正向表示为 `0x04C11DB7`），最终异或 `0xFFFFFFFF`。对每个字节 b，先令 r ← r XOR b，再执行 8 次：若最低位为 1，则 r ← (r >> 1) XOR `0xEDB88320`；否则 r ← r >> 1。全部字节处理后，C = r XOR `0xFFFFFFFF`。将 C 写成大写、左补零至 8 位的十六进制字符串，放入 checksum 对象的 checksum 字段，版本字段为整数 1。Python 的 `zlib.crc32` 对 S 的 UTF-8 字节执行同一计算。

内部结果使用本行的实际 fft-length（libecm 为 0，gwpoly 为真实 GW 长度）和逐曲线 sigma；转换后提交文件使用正的参考 FFT、NF 模型标记和合并后的真实完成时间，必须从最终记录重新计算 CRC，不能拷贝内部旧值。版本、参与计算的字段或其表示改变时也须重算。单纯调整 JSON 键顺序、空格，以及移动 d/poly-size 不改变规范串。

curves、d、poly-size、stage2-fft-length、status、stage、user、computer、aid、program.port 和 source-build 不在这 16 个槽位中；CRC 不保护这些字段。它也不是 Prime95 的 security-code/SEC5。第三方源码依据见 [PrMers CRC32 研究](../reference/ECM_RESULT_JSON.md#prmers-crc32)，本仓库入口为 [转换器 checksum](../../tools/ecm_report/rewrite_stage2_results.py) 与 [CPU result](../../src/application/stage2/cpu_driver.cpp)；[独立按位校验](../../test/stage2/test_stage2_result_rewrite.py) 用于复核库计算结果。真实运行产生的 checksum 值保留在忽略目录。

## 去重、批次与恢复

### 提交文件与归档

提交文件用于手工提交和归档。发布前，任务 ckpt 先保存待追加批次、追加位置和位置前的一小段字节。发布器在路径锁内保留现有字节，用同目录临时文件原子追加。异常重启只检查仍待确认的批次。已经确认的批次即使归档也不会重发。

手动归档前，先停止写入该路径的 worker，并确认当前没有待确认的追加。未完成的任务保留原始 save、worktodo 和 ckpt。程序发布无需 `data/` 下的文件。

### Stage2 发布

CPU、CUDA 和 OpenCL 的队列与新建 `--save` 任务共用 `<save>.stage2.ckpt`。队列按目标和记录位置计数，直接读档在独立请求内按 NF 键去重。恢复需要原始 save 和 ckpt，逐曲线 JSONL 仅供诊断。

通过验证的因子和待发责任一起写入 ckpt，随后单独发布一行 F，固定 `curves=1` 并保留 σ。标量 B2 的 NF 汇总使用存档顺序中最后一条计入的 NF 的实际 B2、D 和 P。显式区间按共同覆盖汇总。每条结果保留实际界限。

发布前冻结目的地和确切字节，随后记录追加位置和锚点。重启时核对已写内容，确认后再推进 finished 与 worktodo。换 worker 不会改变已经冻结的目的地。显式 `--submission` 与队列中的已有发布责任冲突时拒绝改投。归档前应等待写入确认。

队列只重试当前选区已核验的 F。NF 由对应范围的最终行重试，迟到的 PART 不代发 NF。某个输出路径被占用时，等待该路径的 worker 会释放 ckpt 写锁。拿到输出锁后重新检查回执，其他 worker 已确认的批次直接跳过。恢复失败时保留原任务行，修复输出路径后重试该行。

直接任务用相同参数重试会复用完成结果。有意重新执行直接任务时指定新的 `--submission`。移动整个 ckpt 会影响同一 save 上所有队列、直接任务和交接状态。见 [Stage2 恢复与发布](../architecture/CHECKPOINT.md#72-并发认领及发布)。

CPU 队列读档后延迟重建曲线。如果构造曲线时找到 Stage1 因子，账本用 B1 同时记录该条曲线的两个界限，提交行依照 Stage1 格式省略 B2 字段。恢复时沿用已登记的因子结果。

### Stage1 整批发布

Stage1 批次按无符号 64 位 σ 排序。先保存曲线终点，再发布内部 JSONL 和提交行。因子行沿用批次排序，NF 汇总成一行放在因子行之后，B2=B1。NTT 子批可提前发布已验证的因子，整批完成时跳过已发布的因子。

Stage1 保存算术 ckpt 和配套的 `*.publish.ckpt`。后者冻结本批内外两份输出的确切字节和确认状态。发布成功且队列交接完成后清理任务 ckpt。 [Stage1 批次入口](../../src/common/stage1/task.cpp) · [发布实现](../../src/io/results.cpp)

## 隐私与提交检查

真实 user、computer、aid、checksum/security-code 值仅留在本地。提交到 Git 的配置模板使用空身份。原始结果、日志和实验样本保存在仓库忽略目录。

提交 Git 前运行 [check_result_privacy.py](../../test/io/check_result_privacy.py)，通过 `--reference-results` 指定本地正式样本、内部结果，通过可重复的 `--config` 指定实际配置。它检查暂存新增行是否含这些私有值，并拒绝暂存运行时结果文件；只输出通过或失败，不打印匹配值。这个检查依赖提供的本地输入集合，不能替代对新增内容的审阅。

## 历史 CUDA JSONL 转换

[rewrite_stage2_results.py](../../tools/ecm_report/rewrite_stage2_results.py) 将旧的逐曲线 `stage2_completed` NF 回执转换为提交文件。输入始终保留，输出必须使用全新路径；工具没有网络提交功能。使用方法见 [工具说明](../../tools/ecm_report/README.md#历史-stage2-结果转换)。

目标目录必须给出 exponent、N 与 known-factors，工具逐项精确验证 `(2^P−1)/∏f=N`，并要求实际 N 存在 Miller–Rabin 合数见证；找不到见证时停止供人工复核，不将其直接宣判为素数。这可以拦截已知梅森素数及其他疑似素数测试输入，不能代替对 ECM 工作是否有用的人工判断。

相同 N、sigma、B1、曲线和参数化只保留完成 B2 最大的一条；相同 B2 重放只取首次完成。随后只合并源行相邻、save 记录号递增且数学工作、版本和 worker 一致的连续曲线。不同 B2 或中间的重放/覆盖记录会切开批次，不把整份文件按目标无条件累加。合并时间为末条真实完成时间，保留其 UTC 日期，不改成导出时间。原始版本缺失或为哈希时采用显式迁移版本，并在私有审计记录中注明不能重建逐条原始构建。

实际 d/poly-size 来自已完成回执中的实际字段，或完整关联的原日志；整批一致且证据不冲突时才输出，位置紧随 b2。requested_D 不是实际选型证明。GPU 多层 NTT 不提供单一 Prime95 Stage2 FFT 长度，因此不伪填 stage2-fft-length。通用 fft-length 沿用前述正的容量参考。CRC32 按转换后的实际字段重新计算；它不覆盖所有扩展字段，不是整个 JSON 或曲线数的完整性签名。

本地转换证据冻结于 `data/experiments/ecm_submission_rewrite_20261017/`：1056 条 PARAM0 NF 回执，剔除 17 条完全重复和 13 条较小 B2 覆盖记录，得到 1026 条不同曲线、7 个连续批次。M3877/M12011/M12037 的实际余因子分别为 3275/11694/11616 位，已知因子均精确重建目标，合数见证均为基数 3。该冻结输出使用 0.20.0 迁移标签，身份从快照 TOML 读取；原文件不含逐条程序版本。冻结文件保留原版本与原文，已有合法数字版本的回执也不会被转换器改名。所有数据、身份、实际 CRC 和原始日志只保存在忽略目录。

用户于 2026-10-17 提供的服务器回执确认：其中 M3877 的 NF 批次、B1=260,000,000、B2=2,600,000,000,000 已接受 1 行，状态码 0，CPU credit 为 753.2415 GHz-days。该结果使用真实 ECM-ELF 身份、正的参考 fft-length 和 CRC32，省略 security-code。此回执证明这一批提交可用，不扩展为 Edwards 或因子结果的服务器验收结论。已接受批次保持冻结，不能因版本或排版更新再次申报。回执摘要和冻结文件身份保存在 `data/experiments/ecm_submission_v031_20261017/server_acceptance.json`。

## 验证与边界

离线回归覆盖批次顺序、因子与 NF 发布、归档后追加、发布中断重试以及提交字段和 CRC。 [Stage1 批次测试](../../test/io/result_batch_contract.cpp) · [Stage2 队列发布测试](../../test/stage2/test_stage2_checkpoint_publication.py) · [提交字段测试](../../test/primenet/test_ecm_submission.py)

PrimeNet v5 API 0.97 描述了 `ar` 请求字段与结果类型。现代手工提交 JSON 的结构还需对照 Prime95 生成器及正式样本，详见[固定源码与 API 研究](../reference/ECM_RESULT_JSON.md)。上述 Montgomery NF 批次已有用户提供的服务器接受回执。Edwards、因子结果及其他提交入口仍需各自验证。

AutoPrimeNet 2.0.2 会将以 `{` 开头且未列入已发送记录的行作为 JSON 候选。其 ECM 上报函数对 F 和 NF 都请求结单。Stage1 与 Stage2 共享提交文件时，直接逐行上报可能在 Stage1 NF 时提前关闭任务。使用外部工具前应核对同一 AID 的最终完成记录。
