# PRP-CF P1–P5 开发草稿

`ecm.exe` 主程序已能从零计算、从检查点恢复、命中完整余数缓存，默认按指数选择 power 并生成 proof，可按需从缓存或经验证的 Prime95 单段 v2 proof 导出本地 Cert。命令与边界见[使用说明](../usage/PRP_CF.md)，公式及第三方源码见[固定参考](../reference/MERSENNE_PRP_CF.md)。本草稿保留验收过程，待用户决定如何归档。

## 范围

| 阶段 | 实现与依据 |
| --- | --- |
| P1 | `src/common/prpcf/runner.cpp` 逐因子检查当前目标的整除性，GMP 校正逆 9，按 Type 5 比较。CPU 模平方用 GMP 乘法和梅森高低位回卷 |
| P2 | `src/cuda/stage1/ntt/pm1_prpll.cpp` 与 `src/opencl/stage1/ntt/pm1.cpp` 在对应的 Stage1 后端中复用 PrpllLane、NttPm1。零模式走连续平方。OpenCL 不预建乘法幂表 |
| P3 | `src/common/prpcf/chain.h` 调用 `pm1_detail::replay`，首位已消费，每个终点 $i$ 对应 $k=i+1$。分段保留设备计划，连续执行时沿用已验证的设备终值，恢复和重试时载入标准字。P−1 的进度类型、Gerbicz、失败重试、字节编解码、校验和与原子写入机制复用，磁盘身份独立 |
| P4 | `Store` 按指数、底保存完整 $X_p$，并保留 proof 采样点及折叠结果。因子集只影响主机判定和 proof 头。`proof.cpp` 处理 SHA3-256 挑战、64 位截断、奇数跨度补平方、Cert 复算和外部 proof 导入 |

主程序、队列和 GUI 共用 Stage1 的计算实现及 PRP 解析器。公共源文件在 `tools/build/internal/cuda_sources.cmake` 注册。宿主与两种后端共用构建身份，CUDA 和 OpenCL 分别编入各自的 DLL。直接计算、只读检查及 proof 导入使用 `ecm prpcf`。

## 离线对拍

本机 Windows，MSVC 19.51、CUDA 13.3、NVIDIA 驱动 610.88、RTX 4070 Ti 与 RTX 4060 Laptop GPU。参考程序为 Prime95 31.7 build 1，来自 `tools/test/_run/p95_stage2/`。单独复制程序和依赖，禁用 PrimeNet，单 worker，`ProofPower=5`、`ProofPowerMult=1`、`OutputRes2048=1`。每个目录独立保留输入、报告或运行日志。本轮只验算正确性，不作性能结论。

```text
PRP=1,2,400381,-1,99,0,3,5,"671839319"
PRP=1,2,1310723,-1,99,0,3,5,"2621447"
PRP=1,2,7331,-1,99,0,3,5,"458072843161"
```

证据根目录为 `data/experiments/prpcf/`。参考目录为 `p95-400381`、`p95-1310723`，后一份结果也含 M7331。

| 输入 | 本地目录 | 结果 |
| --- | --- | --- |
| M7331 / 458072843161 | `cpu` | P。Prime95 仅报告状态，未生成该小指数的 proof。Python 独立校验本地 power 5 proof 与 Cert |
| M400381 / 671839319 | `cpu400` | 从零完成，C，`685DD2B92AC89E24`。RES2048 与 300353 字节 proof 一致 |
| M1310723 / 2621447 | `cu71`、`final-cu`、`cl71` | CUDA 设备 0 和 OpenCL 设备 1 分别从零完成，C，`275262F39FF4A9C1`。RES2048 与 983110 字节 proof 一致 |
| 同一 M1310723 | `cross` | OpenCL 设备 0 type 74 在第 40961 步按要求暂停。CUDA 设备 0 type 74 从该点继续 1269762 步，结果和 proof 一致 |
| 同一 M1310723 | `cache-cpu` | CPU 读取 `final-cu/cache`，主链新增 0 步，proof 缓存命中 |
| 导入 Prime95 proof | `import-cpu`、`import-cu`、`import-cl` | CPU 验证 M400381，CUDA 71 和 OpenCL 74 验证 M1310723。检查从 proof 推导的 Cert 和短链结果，均未重做主链 |

比对直接检查完整文件。作为证据索引，Prime95 的两份 proof MD5 分别为 `8e8e2548da904ead5c63fa4d5ba3c045` 和 `17db7e2c201f38a703627c9e70e4b23a`。M1310723 各路径的本地 Cert 需 40961 次平方，预期哈希为 `34C777E338255E1238E971B59BC95F90A2330B4DBEC3D1A1191B0044445F757E`。

### 复现

P1–P4 早期验证在 `build_dev/prpcf` 使用 Ninja Release，GMP 前缀为 `third_party/gmp-zen3/dist`，关闭本地 PARI 诊断和 GUI。本机构建配置与日志留在忽略目录。命令见[使用说明](../usage/PRP_CF.md)。用 `tools/test/test_prpcf.py` 的 `--compare` 可重复指定多组目录及指数。

自动测试还覆盖 M29 追加 1103 后判定由 C 变为 P、缓存只损坏 fold、终点损坏、最新检查点损坏、重复因子、无剩余目标、错误指数、错误 proof、错误退出码。短链校验用 Python 的 hashlib 和整数模幂独立复算。缓存的 CRC32C 用于本地意外损坏检测，导入外部数据须走 proof 验证。

### 尚未覆盖

- PrimeNet 在线 Cert 使用服务器分配的起始值。此处仅生成并验证本地折叠起始值，未联网领取或上报。
- 未覆盖多段 proof、其他底数、GPU 算术故障注入、全部合法 FFT 尺寸、非 NVIDIA 设备及断电时的文件系统行为。
- 外部 Prime95 找到因子之后的自动回传不在本地队列事件范围内。

## P5 队列与 GUI

0.97.0 的 Stage1 队列直接调用同一计算入口。解析器在 `src/io/prp_assignment.h`，自动任务生成与去重在 `src/io/worktodo.cpp`，命中接入点在 `src/main.cpp` 和 `src/common/stage2/queue.cpp`。配置见[使用说明](../usage/PRP_CF.md)。GUI v2 可以粘贴、预览、追加，阶段切换继续由原 worker 控制器负责。

两条 M19600003 和 M19600013 样例按 Type 5 解析出 2 个和 1 个因子，已离线检查整除，未启动生产任务。M29 通过独立任务和注入已知命中的方式验证 C 转 P、主链 0 步、完成记录、worker 隔离及关闭 proof。公共入口测试还包含重复投递、已无余因子和错误输入保留。

OpenCL 设备 0 从零完成 M1310723，目录 `data/experiments/prpcf/p5-opencl-639334063293652271`。与 `p95-1310723` 的判定、RES64、RES2048 和完整 proof 一致。较早的 M400381 测试触发 PRPLL 下限拒绝，保留证据 `p5-opencl-639334063172735201`，已按后端的短进位下限选择 CPU。

### P5 早期验证记录

以下目录均位于 `data/experiments/prpcf/`，队列和产物与生产目录隔离。Windows 本机构建使用 Ninja Release、CUDA arch 89、ECM_TIERS=4608、GUI v2，关闭本地 PARI。均为正确性样本。

| 样本 | 证据目录 | 检查结果 |
| --- | --- | --- |
| CUDA 设备 0，M1310723，type 71，power 5 | `p5-cuda-639334066396862495` | 仅复制 OpenCL 的前 31 个证明点，从 1269766 续算 40957 步。下一条 PRPDC 命中完整缓存，主链 0 步。两份结果和 proof 均与 Prime95 一致 |
| OpenCL worker 的小指数回退，M400381 | `p5-short-639334067491491290` | 从 387871 起用 CPU 补完 12510 步，PRPDC 复用缓存。两份结果和 proof 均与 Prime95 一致 |
| CUDA Stage1 已知命中回归 | `p5-events-v0y0ikfi`、`p5-off-0ux7rm3x` | 使用 `test_pm1_stage1_queue.py` 的 M37 和 `test_stage1_ntt_production.py` 的 M16319 固定样本。开启时同一 worker 追加并完成 PRP。前者使用 223 得到 P，后者使用 2074340729 和 130553 得到 C。关闭时两条源任务正常完成，未创建 PRP |
| GUI v2 应用测试 | `gui-639334068562018904` | 无窗口执行 `ecm_gui_v2_app_test`，验证输入计数、预览、保留 AID、追加到 worker 2、配置写回、迭代进度和标题。测试环境按动态字体模式初始化 |

### P5 自动 power 和 Cert 开关

默认值以本地 Prime95 `.refactor/prime95/commonb.c` 12158–12180 行的 64 位哈希分档为依据。19.5M 选择 8。对照 `third_party/prpll/src/Proof.cpp` 的 `ProofSet::bestPower`，相同指数选择 9。当前使用 Prime95 的指数阈值，为小指数保留 proof，根据不重叠的采样点上限调整。允许主动增加或降低 power。详细边界见[选择 proof power](../usage/PRP_CF.md#选择-proof-power)。

正式 local 构建记录在 `data/experiments/prpcf/local-639334089300412049.log`，CPU 和队列验证记录在 `data/experiments/prpcf/power-queue-639334091976904048`。在 M7331 上测试自动、固定、带引号和不带引号的正负偏移。默认生成 proof，无 Cert 文件和 JSON 的 cert 字段。相同缓存显式补导出时主链为 0 步，proof 字节保持一致。M19600003、M19600013 的只读预检在默认、+1 和 -1 时分别取 8、9 和 7。

GUI v2 无窗口回归记录在 `data/experiments/prpcf/local-gui-639334091867865246`。覆盖全局 auto、worker 正负偏移、正号写回、Cert 开关和非法输入拒绝。

正式 GPU 验证记录在 `data/experiments/prpcf/power-gpu-6osn0xca`。M1310723 使用 `--power -1`，从默认 6 调到 5。CUDA 导入 Prime95 proof 并验证，无 Cert 输出。OpenCL 复用同一缓存并开启 `--cert`，主链为 0 步，导出的 Cert 对应 40961 步短链。两次 proof 均与 Prime95 文件逐字节相同，MD5 为 `17db7e2c201f38a703627c9e70e4b23a`。

### P5 提交文件离线验收

Stage1 完成回执版本 4 冻结 PRP-3 的单行 JSON 和发布路径，复用提交文件锁。旧回执版本仍用于各自任务。参数 `prp_cf_auto` 与其他 PRP-CF 配置统一放在 `[stage1]`，可按 worker 覆盖。Stage2 也读取这个开关。`[shared]` 下的同名键报错。

测试脚本 `tools/test/test_prpcf_submission.py` 使用本地 AutoPrimeNet 2.0.2 的 `parse_result` 和 `report_result`，源文件 SHA-256 为 `2742D6F25F852C1166CA1D4952A1B45FCD9E8723ADE2C940A4257DA8956411C6`。只编译必要的类型、格式化函数、通知前的解析代码和网络传输前的参数构造代码。测试采用隔离队列、模拟 AID 及测试身份，样例不可实际提交。

正式构建 `data/experiments/prpcf/local-639334106421392155.log` 完成 281 个载荷文件校验。以下证据目录均在 `data/experiments/prpcf/`。

| 目录 | 验证结果 |
| --- | --- |
| `local-gui-639334108871353763` | GUI v2 无窗口回归通过。混合文件按 C、P 筛选后复制的 JSON 行与原文一致，配置写回到 Stage1 |
| `submit-check-639334108921960683` | C/P 分别映射至 150/151，PRPDC、Type 1/5、AID 和身份覆盖通过。M1310723 的状态、底、指数、余数、类型、已知因子和证明元数据匹配 Prime95，proof 逐字节相同 |
| `local-queue-639334108892262166` | 验证旧表拒绝、P−1 全局开关、ECM worker 反向覆盖及 CPU Stage2 读取 Stage1 开关。对其中 8 条 PRP-3 记录额外执行离线解析及参数检查，全部通过 |

直接从对象目录启动 CPU Stage2 曾因缺少相邻的 `gwnum.dll` 失败，保留记录 `config-stage2-639334107589523143`。使用正式部署目录重跑通过。

主机 I/O 证据为 `data/experiments/prpcf/submission-io-639334107646288254`。负向用例覆盖缺少 RES64、余数类型、proof MD5，提交目录阻塞及完成文件目录阻塞。首次发布失败保留任务，已发布后失败重试不重复写入。服务器实际受理与 proof 上传未测试。

### P5 正式 local 验证

Windows `tools/build/build_local.bat -Component All -Jobs 8 -VerifyJobs 8` 已完成 0.97.0、sm_89 的构建和部署，宿主及两个 GPU 模块来自 `build_local/bin`。构建收据为 `build_local/local-build.json` 和 `build_local/bin/build-manifest.json`。测试数据均在 `data/experiments/prpcf/`。本轮只检查功能和结果。

| 检查 | 证据 | 结果 |
| --- | --- | --- |
| 完整构建与增量构建 | `local-639334075148385852.log`、`local-639334078989549791.log` | 281 个载荷文件通过检查。增量部署前宿主预检 M29。已有 TOML 与 worktodo 的 SHA-256 保持一致 |
| 队列与自动触发 | `local-queue-639334079658183920` | CUDA Stage1 的 M37、M16319 各验证开、关两种配置。CPU Stage2 用 M65521 的固定存档在 worker 2 投递一次，Stage1 读取 790298445919 完成判定 C，RES64 为 `8320377159596181`。自动任务不继承 AID |
| I/O 与 GUI | `local-io-639334079999748033`、`local-gui-639334078058681429` | 主机契约测试覆盖投递去重、已完成和余因子耗尽。GUI v2 无窗口测试通过，含粘贴预览、重复行、混合类型拒绝、配置和进度 |
| 导入 Prime95 单段 proof | `local-gpu-639334077981183602` | CUDA 和 OpenCL 独立使用新缓存，M1310723、power 5、type 71。各执行 40961 步 Cert 验证，哈希一致。判定、RES64、RES2048 和 proof 与 Prime95 一致 |
| 队列生成 proof 与缓存复用 | `local-proof-367g9cmn` | 从早期 OpenCL 样本只复制前 31 个采样点。CUDA worker 从 1269766 补完 40957 步并生成 proof。OpenCL worker 执行 PRPDC 时复用完整余数和折叠缓存，主链为 0 步。两份 M1310723 结果均为 C，RES64 为 `275262F39FF4A9C1`，RES2048 与 Prime95 相同，proof 逐字节一致 |
| 生产指数短程恢复 | `local-resume-4yur9gl2` | M19600003 仅使用指数和已知因子，设备 0，type 71。CUDA 在 30625 暂停，OpenCL 从 30625 恢复到 61250，均返回 3，未生成完成 JSON |

首次受限环境构建的 CUDA 13.3 ptxas 句柄错误保留于 `local-639334073244819726.log`，按[构建说明](../usage/BUILD.md)在沙盒外使用相同并行配置完成。未验证 GPU Stage2 实际投递、两个生产指数完整长跑及桌面手工操作。没有执行在线领取、提交或 proof 上传。

## Worker 1 周期性停顿验证

M19600003 的生产日志中，前 90 个 proof 区间分别以不足 256 步的小块结束。这 90 块共占 13.018 秒，中位数 143 毫秒，范围为 124～209 毫秒。旧版还会在每块结束时回读三个完整值、同步轮换存档，并在采样点重新上传已验证的终值。短块耗时只占日志前 780.875 秒的一部分，不能把调优后的全部收益归因于减少短块。

本次只读复制存档与调优表，在独立目录用 N/A 任务复现。保留 Gerbicz、非零检查、校验和、CRC32C 和原子保存。新分块按距离采样点的剩余步数安排，使用设备上已验证的终值。GPU 主链最多允许一份未完成的后台快照。调优入口及回退规则见[GPU 调优](../usage/PRP_CF.md#gpu-调优)。

### 同一区间对照

RTX 4070 Ti，CUDA 13.3，设备 0，功率上限 285 W。已知因子为 3265870099879 和 27873281866319，power 8，存档起点 6956165。以下按两个完整采样文件 X-6967192、X-7043754 的最后写入时间差计时，覆盖同一段 76562 次主链平方、校验和采样写入间隔，不含启动、恢复、证明折叠或暂停。实际文件写入和计算可以重叠。比较对象为生产 0.97.0 和当前工作树的 0.98.0 测试构建。

| 方案 | 样本 | 间隔耗时 | 相对生产版耗时 |
| --- | --- | --- | --- |
| 生产 71 | 1 | 8.458 秒 | 基准 |
| 测试构建固定 71 | 1 | 7.378 秒 | 减少 12.8% |
| 测试构建自动匹配 74 | 2 | 4.952、4.975 秒 | 减少 41.4%、41.2% |

表内命中 74、FFT `4:256:3:256:101`、graph 4、L2 开启。固定 71 使用 `1:256:6:256:202`。独立短测的 4 个 74 型块每块三次回读合计 26.5～32.2 毫秒，首次后台保存阻塞主线程 4.5 毫秒，最后一次强制暂停同步保存为 53.7 毫秒。未消除校验边界的设备等待。功耗仅有部分测试点，固定 71 的区间内采到 213～223 W，74 采到 180 W 附近的运行点，原版无对应采样。未锁频，样本不足以外推整条链、其他 GPU 或不同指数的收益。

### 证据

- `data/experiments/prpcf/pause-639334138040153955/` 下的 `production-steps.csv`、`hashes.txt`、`gpu.csv`、`intervals.txt` 分别保留生产日志的步差、二进制和表身份、部分功耗读数及对照结果。复现脚本为 `time-queue.py` 与 `bench.py`。队列样本为 `worker-baseline`、`worker-fixed`、`worker-final`、`worker-check`。独立命令样本为 `original`、`late-original` 和 `final`。前两点和恢复后两点分别与原版逐字节一致。
- 同目录 `probe/run.log` 为加入后台写前的独立调优验证。两种类型的测试终值一致，选中 74。`ck-cuda.log` 和 `ck-opencl.log` 为最终构建的后台写入失败、重试和暂停回归。
- `data/experiments/prpcf/pause-finalproof-t_uw9sou/` 中，CUDA 从前 31 个点补完 M1310723 的主链，OpenCL 复用完整缓存。两者与本地 Prime95 结果及 proof 一致。`pause-queue-639334147732450243/` 为 CPU 队列回归。尚未实测 OpenCL 表命中或完成 M19600003 全链。

## 队列并行与统一目录

当前规则见[目录和重算](../usage/PRP_CF.md#目录和重算)及[同一 worker 并行](../usage/PRP_CF.md#同一-worker-并行)。`src/main.cpp` 选择连续前缀、汇总各路进度、分配独立回执并串行发布。CUDA 与 OpenCL 分别在 `pm1_prpll.cpp` 和 `pm1.cpp` 选择批量，PRP 不执行 P−1 任务。每路持有独立的设备状态和存档。默认主链与结果目录为程序旁的 `prpcf/M<p>-3`。同一指数不在一批内重复分配。

离线验证目录为 `data/experiments/prpcf/batch-1797819954878/`，最终测试构建的三个二进制 SHA-256 见 `hashes.txt`。以下为功能验证，未测定最佳并行度。

| 样本 | 结果 |
| --- | --- |
| `cuda-default`、`serial13.log` | 从独立工作目录启动，CUDA 同时运行 M19600003 和 M19600013。power 8，读 4070 Ti 表，74 型。两路从 114754 恢复，暂停到 191317。两个指数各自的前两个采样点均与串行参考逐字节一致 |
| `cuda-final` | 显式上限 6，吞吐策略，四个不同指数，power 10。四路均使用表内 74 型，分别保存 19141 采样点和 28858 暂停存档。启动、计划和暂停日志按指数区分 |
| `opencl`、`opencl-final` | OpenCL 71 型，M1310723 和 M1310741 两路执行。power 5 时分别从 81921 和 61297 恢复，另以 power 10 验证独立保存 |
| `full` | CUDA 71 型双路完整发布。M1310723 从前 31 个点补算 40957 步，结果和 proof 与 Prime95 一致。M1310741 从零执行 1310741 步。两路前两个采样点均与 OpenCL 相同，队列按完成顺序逐行清除 |
| `direct` | 独立命令从其他工作目录启动，M29 结果和完整余数共享程序目录下的 `prpcf/M29-3`。增补因子后主链为 0 步 |

同级 `batch-queue-639334172389454596` 覆盖上限、继承、同指数串行、跨 worker 隔离、失败任务保留及两份完成回执的恢复。另见 `batch-submit-639334172502097191` 的 AutoPrimeNet 离线解析、Prime95 结果与 proof 对拍。生产存档没有搬移。

## PRPLL 大指数验证

PRP 和 P−1 的 CUDA、OpenCL 后端共用 `include/ecm/stage1/prpll_length.h` 的候选长度和分解。形状参考 `third_party/prpll/src/FFTConfig.cpp` 和 `FFTConfig.h`，短进位条件参考 `Gpu.cpp`。71 的保守系数界与 `prpll_plan_runtime.h` 一致。74 仍按变体上限和运行时保护判断。Prime95 文件名对照本地 `.refactor/prime95/commonc.c` 的 `tempFileName`。

本机 RTX 4060 Laptop GPU，设备 1。测试产物在 `build_local/test/frontier-final`，离线证据保留在 `data/experiments/prpll-frontier/`。本轮验证正确性，不比较吞吐。

| 检查 | 结果与范围 |
| --- | --- |
| M150000083 真实主链 | CUDA 71 从 3 开始，首个 Gerbicz 块校验到 65536，暂停并保留 resume。见 `chain-*/test.log` |
| M150000083 合成短段 | CUDA 和 OpenCL 的 71、74 从首个 power 10 采样点前四步恢复。用 7/2 的十六次方核对整个采样文件和 CRC，未产生提交结果 |
| P−1 扩展 | 两个后端都用 B1 从 2 扩展至 3 的合成端点做全宽比对。M150000083 的 71 与 74 分别为 5632K、3072K。M260046847 的 71 固定为 8192K |
| 数值保护 | CUDA 74 的相关数字样本触发商或舍入保护，回退到 71。恢复与直接 71 的 Prime95 端点完全相同，见 `guard-*/*/test.log` |
| 调优 | M150000083、74、3072K、batch 1。OpenCL 写入调优表，PRP 日志命中 `source=pm1`。CUDA 在 24 秒限时下完成两项初筛，未跑完整精测。见 `tune-*/tune.log` 和 `reuse-*/reuse.log` |

复现用 `python -B tools/test/test_prpll_frontier.py <ecm.exe> --backend cuda --device 1`，OpenCL 将后端改为 `opencl`。另用 `ntt_batch_policy_test` 核对 22 档长度、系数界和调优入口。待验证完整波前指数 PRP、proof 生成与第三方验证、正式 B1 以及不同显存条件下的并发运行。
