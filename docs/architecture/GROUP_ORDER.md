# 群阶、点阶与整数分解诊断

Stage1、Stage2 与 GUI v2 助手共享 `src/common/group_order/`。`group_order.cpp/.h` 是独立 GMP 数学模块，负责曲线构造、群阶与点阶分析、分解验证及界限推导；`backends.cpp/.h` 负责后端调度，默认优先本地 PARI DLL，再尝试外部 GP，纯 GMP 为显式选项。隔离宿主在 `src/diagnostics/`；数据集脚本仍独立调用 GP。共享接入的开发与验收记录见[临时草稿](../development/SHARED_PARI_DIAGNOSTICS_DRAFT.md)。

数据集正确性和性能结果另有[HTML 阅读版](../web/cpu-group-order-validation-20261023.html)，数字以草稿中的验收记录和冻结证据为依据。

## 能力与结果语义

本节与下文“完整群阶算法和预算”描述独立的纯 GMP 核心；默认共享 PARI 路线见“共享后端选择与进程隔离”。公共入口为 `group_order.h` 中的 `ecm_group_order` 命名空间：

- `factor_integer`：对正整数执行试除、完全幂拆分与 Pollard–Brent rho 递归分解；1 返回空分解，0 或负数无效。预算不足时返回已找到的因子和剩余 `cofactor`，二者乘积保持等于原输入。
- `construct_curve`：按素因子 p、曲线族、Montgomery param 和完整 uint64 sigma 重建正确模型与初始点。支持 Montgomery param 0/1/2/3 和 Atkin–Morain Edwards。Edwards 要求 param=-1，Montgomery param 0 要求 sigma≥6，其他构造仍需通过分母与退化检查。
- `analyze` / `analyze_curve`：未提供倍数时独立计算群阶，再分解并求原始点阶；提供 `known_multiple` 时只验证和分解该消去倍数，再求点阶，不声明该倍数等于完整群阶。可提供已有分解以隔离整数分解成本，模块重新核对乘积、重复项、指数及因子素性分类。
- `multiply` / `point_on_curve`：用于独立验证的短 Weierstrass 群运算。低层标量乘要求调用方提供合法素域与点；高层分析入口负责检查。

模型内部统一为短 Weierstrass。Montgomery 的 B 系数保留在映射中，避免切换二次扭曲；Edwards 复用 `ecm_edwards_curve.h` 的构造，再映射原始点。点阶不包含 choose12 或 48LCM 的额外标量；调用方若需有效点阶，必须按实际执行标量另行处理。

`group_order_computed=true` 只表示本地完成群阶计数。输入消去倍数保存在 `multiple`，不会填入 `group_order`；后者未计算时为 0。点阶的剥离检查为 `[m]P=O`，并对最终每个不同素因子 q 检查 `[m/q]P≠O`，也支持无穷远点的阶为 1。

### 素性分类与证明范围

`Primality` 区分 `composite`、`probable` 和 `proven`。不超过 uint64 的整数先经 GMP 筛选，再做前 12 个素数底数的强伪素数检验；该范围内通过者标为 proven。所用范围依据为 [Sorenson–Webster 的十二底数结果](https://arxiv.org/abs/1509.00864)。更大整数通过 GMP 概率检验后只标为 probable，当前模块没有大整数素性证明器。

`status=complete` 表示本次数值运算完成，并不等同于全部素性已证明；必须另外读取 `all_proven`。`point_minimality_checked` 表示已执行逐因子最小性检查，当模数或分解因子仅为 probable 时，数学结论也以对应素性成立为条件。已有数据集的 proven 标记和 GP 证据属于验证端的外部依据，不会被模块伪装为本地产生的证明。

群阶计数内部必须用已证明的消去倍数分解来取得点阶除数；发现该分解含仅 probable 的因子时，不据此签发唯一群阶，返回资源限制。模数自身的分类仍单独保留。模块不会把外部声称的 `PrimePower.primality` 直接当作证明。

## 完整群阶算法和预算

小域逐 x 计算 Legendre 符号并加上无穷远点。超过枚举门限后，在精确 Hasse 区间上使用 BSGS 找到点阶倍数，完成分解与精确点阶剥离，累积曲线及二次扭曲两侧的点阶 LCM。结合 `#E+#twist=2p+2` 的整除约束，通过广义 CRT 在 Hasse 区间内唯一确定群阶。它能够从低阶初始点继续抽取点，不以一次随机点消去作为群阶证明。

每次分析共享一个墙钟预算，rho 迭代数也在调用内累计。默认：2000 ms、4000000 次 rho 迭代、200000 个 baby 表项、24 个抽样点、试除到 1000、枚举 p≤4096、输入不超过 4096 bit。实现允许的 baby 表项上限为 10000000、试除门限上限为 1000000、输入 bit 上限为 65536；这些上限不代表已验证的实用范围。baby 表项预算是条目数上限，不是严格字节内存配额。

预算检查是协作式的，不会中断一次 GMP 操作；小量超时偏差属于当前行为。整数分解返回 `partial` 和余因子；高层计数或点阶阶段达到上限返回 `resource_limit`。结果中已经完成的字段可以保留，必须先检查 status 再使用最终点阶。

38～49 位十进制 Edwards 参考未采用本地 BSGS 完整群阶计数，当前 BSGS 表预算会明确拒绝。生产 GMP 后端没有 SEA、p−1/ECM/QS 整数分解补充后端、大整数素性证明或成功 Stage2 剩余阶恢复入口。下节的独立工具用于研究较大素域的点计数，不参与生产调度。

## 独立 Elkies 群阶工具

已知素因子和曲线身份时，可用 [elkies_count](../../tools/ecm_dataset/elkies_count.cpp) 直接计算群阶。输入支持至多 512 bit 的素数。工具使用 C++17、GMP 和仓库自带的 [Kohel 模多项式数据](../../third_party/pari-2.17.3/data/seadata/README)，运行不调用 PARI。它只求群阶，不分解群阶或计算点阶与 B1/B2。[GUI 的 Elkies 选项](#gui-v2-分析入口)与本工具共用计数核心。Stage1、Stage2 和 `search_sigma.py` 保持各自的后端策略。

### 运行

在 Windows 仓库根目录使用 MSVC x64 和本仓库的 GMP 构建。以下示例计算 M18959 的已知 157 bit 素因子在 Edwards AM 曲线上的群阶。

```powershell
./test/build/native/build_elkies_count.ps1
$exe = './build_dev/build_elkies_count/elkies_count.exe'
& $exe --prime 147873006145633188015956264988502440298017742577 --model am --sigma 2561 --threads 1 --profile
```

| 选项 | 行为 |
| --- | --- |
| `--prime`、`--sigma` | 必需。十进制素数 p > 3 和非零起始 sigma |
| `--model` | 默认 `am`。另支持 `param0`～`param3`，曲线构造复用 [construct_curve](../../src/common/group_order/group_order.cpp)。AM 和 PARAM0 使用 uint64，PARAM0 从 6 开始。PARAM1～3 使用 uint32，PARAM2 从 2 开始 |
| `--count` | 默认 1。连续 sigma 顺序处理，共用已解析的模方程。构造异常会中止批次 |
| `--threads` | 默认 1，范围 1～64。并行处理同一条曲线的不同辅助素数，按素数升序合并 |
| `--limit` | 最大辅助素数上限，3～499，默认 499。降低后可能无法完成 |
| `--baby` | 区间搜索预算 B，最大 32768。允许在剩余候选数不超过 B² 时启动 BSGS。设为 0 时一般分支仅靠 CRT 唯一确定群阶。省略时见下表 |
| `--data` | 默认 `third_party/pari-2.17.3/data/seadata`，从其他工作目录运行需指定路径 |
| `--verbose` | 将各辅助素数的模方程根数、特征值、迹余数和累计时间写到标准错误 |
| `--profile` | 限单线程，增加 `profile_ms`，输出代入、首个 Frobenius 模幂、GCD 与分裂、特征值阶段的分项耗时 |

单线程的默认预算按输入位宽选择。较早切换到 BSGS 可以省去部分大辅助素数，但也可能增加点加法成本。下列分档是本机测试后的经验选择，不能保证每条曲线都更快。显式 `--baby` 始终优先。JSON 的 `baby_limit` 为选择的预算，`baby_steps` 为最终使用的表项数。

| 输入条件 | 默认 B |
| --- | ---: |
| 单线程 122～128 bit | 4096 |
| 单线程 129～160 bit | 8192 |
| 单线程 161～192 bit | 16384 |
| 单线程 193～256 bit | 32768 |
| 其他位宽或多线程 | 2048 |

标准输出每行一个 JSON。`status=complete` 表示在素域前提下得到了唯一群阶，`group_order` 为十进制字符串。超过 64 bit 的输入通过 GMP 筛选后仍标记 `primality=probable`。需要形式证明时须另行证素。`residues` 各行依次为辅助素数、找到的有理根个数、特征值、迹余数。特征值为 0 表示该项没有参与 CRT。退出码 0 表示全部完成，2 表示至少一项 `insufficient` 且对应群阶为空，1 表示参数、构造、数据或计算错误。

### 算法和适用范围

1. 24 bit 以内调用已有的 GMP 小域分析。特殊 j 值 0 和 1728 在较大域上走零迹判据或 Cornacchia 候选验证。
2. 一般情形用 [有限域多项式](../../src/common/group_order/elkies/polynomial.h) 的 Kronecker 代入和倒数多项式约减求模方程有理根。通过 [导数和幂和递推](../../src/common/group_order/elkies/isogeny.h) 构造候选同源核。
3. [特征值计算](../../src/common/group_order/elkies/eigen.h) 先验证核整除相应除法多项式，再核对 Frobenius 的横坐标与符号。核次数为奇数时用范数求符号。
4. [群阶恢复](../../src/common/group_order/elkies/count.h) 利用这些模型的群阶可被 4 整除，叠加 CRT 约束。剩余候选足够少时在 Hasse 区间中对原始基点做小步大步搜索。以每块中心为 giant step，查询正负两种符号，m 个 baby 表项覆盖每块 2m−1 个索引。尾块排除越界索引，遇多解继续增加约束。数学推导见[用 Elkies 素数确定群阶](../reference/ECM_ELKIES_POINT_COUNT.md)。

### 单线程算术和测量

MSVC x64 使用 64 bit GMP 字时，工具支持的 1～8 字素数（至多 512 bit）均可走 [打包 Montgomery 模幂](../../src/common/group_order/elkies/packed_power.h)。[分派入口](../../src/common/group_order/elkies/polynomial.h) 对各线程数和曲线模型使用相同条件。Frobenius 在商环模多项式次数大于 1 时把乘 X 合并进平方，普通模幂在底数已约减且指数至少 24 bit 时用四位滑动窗口。其他情况保留通用多项式路径。Montgomery 在这里指系数约减方式，对 Edwards AM 和 Montgomery 曲线均适用。

模幂期间复用乘积、商和约减缓冲区。设素数位数为 b，占 N 个 64 位字。次数 d 在 1～1024 时，保护位数为 ⌈log₂(2d)⌉，范围 1～11。打包步长为 ⌈(2b + ⌈log₂(2d)⌉) / 64⌉，只可能取 2N−1、2N、2N+1。打包对象在构造时校验这个范围。系数约减按实际步长选择三种固定长度复制，末尾系数不会多读相邻字。

两条算术路径的 Kronecker 打包均按多项式次数 d 留出足以容纳 2d 个系数乘积的进位空间。倒数多项式和模多项式校正只需要乘积低半部分。构建脚本核对仓库 GMP DLL 的 SHA256，仅在已核对的版本上使用其内部 `__gmpn_mullo_n` 接口。其他版本使用公开的 `mpn_mul_n` 完整乘法。请将生成的程序与构建时复制的 DLL 配套使用。

`profile_ms` 的四个字段互不重叠。`specialize` 包括 j 不变量及模方程代入，`frobenius` 包括首个商环初始化与 X 的 p 次幂，`gcd_split` 统计其后的求根，`eigen` 包括目标曲线求根、核恢复、验证和特征值搜索。这四项均包含在 `elapsed_ms` 中。其余时间还包括曲线构造、模方程加载、CRT 和 BSGS。实测与复现见[单线程性能与 GP 对照](../performance/ELKIES_SINGLE_THREAD.md)。

512 bit 是输入上限。有限的模方程表不能保证每条曲线都有足够多可用的 Elkies 素数。一般分支跳过无根、分裂失败、根数超过 32、导数奇异或未能确认特征值的情形。未利用 Atkin 素数的迹集合，也没有完整 Schoof 回退。运行没有强制墙钟上限。构建、性能样本与待验证范围见[本地群阶草稿](../development/LOCAL_GROUP_ORDER_DRAFT.md#独立-elkies-工具验收)。

## 共享后端选择与进程隔离

`ecm_diagnostics::Session` 的默认 `Auto` 顺序为 **PARI DLL → 外部 GP**。显式 `pari`（兼容别名 `native`）只运行 DLL，`gp` 只运行外部程序，`gmp` 才运行原有有界 GMP 算法。默认路线不自动选择 GMP；缺失依赖、超时、异常退出、协议错误或超过 2 MiB 输出上限均保留原因。PARI 已得到的群阶、因子和余因子在 GP 不可用时继续保留；不能将未完成结果声明为完整分析。曲线构造错误、合数模数等数学输入错误返回无效，不改变后续合法请求的后端策略。会话记住不可用的 GP，避免后续命中重复等待。

群阶数学及后端选择归 `src/common/group_order/`。GUI、Stage1 和 Stage2 通过有界临时请求与输出文件调用独立的 `ecm_diagnostics_host.exe`。它从安装目录加载 `resource/pari/libpari.dll` 与 `resource/pari/data/seadata`，每个请求单独启动一个 PARI 进程。Windows Job 负责取消、超时及异常回收，并对每个 PARI 进程设置 512 MiB 内存上限。PARI 栈初值为 128 MiB。已验证的 ABI 为 Win64 PARI 2.17.3、64 位字长、单线程版本，其他平台可尝试 GP。 [PARI 适配器](../../src/diagnostics/pari_host.cpp)

曲线及原始点由既有 GMP 构造映射到短 Weierstrass，然后调用 PARI 的 `ellinit`、`ellcard`、`factorint`、`isprime` 和 `ellorder`。因子分解后逐项实际证素；接收方重新检查 Hasse 界、分解乘积、点阶整除、消去与最小性。当前 DLL 群阶分析的素域模数范围为 ≤192 bit，整数分解输入范围为 ≤4096 bit。整数分解先做 50 ms / 8192 次 rho 的便宜预分解；这及 GMP 曲线构造、验证是基础运算，不等于自动切换到 GMP 群阶后端。

PARI 单次进程最多 5 秒，会话的累计本地预算默认 10 秒；GUI 整次本地会话设为 5 秒。输出采用逐行检查点，超时后只接收最后一条完整、校验通过的记录。GP 默认最多 30 秒、128 MiB 栈；它与 DLL 均不经 shell 执行。自动转 GP 的请求可能超过 5 秒；这不是任意 192 bit 输入必然完成的承诺。显式 GMP 沿用每次 2 秒、会话累计 10 秒的协作式预算，不能中断单次 GMP 运算。

### Stage1 与 Stage2

Stage1 `--go` 默认 `--go-backend auto`，可指定 `pari` / `native`、`gp` 或 `gmp`。`--go-gp-timeout 1..600` 仅控制备选 GP 的超时秒数。诊断失败不改变主任务退出码：因子输出、存档、内部结果和提交文件完成后才进入诊断。现有 GPU Edwards 对 `--go` 的限制保留；使用实际曲线族与保存的 uint64 sigma。

`go`、`go_factor` 与 `go_min_bounds` 仍采用群阶口径；`go_point_order`、`go_point_factor` 和 `go_point_bounds` 只在点阶分析完成后输出。点阶界限按实际 1LCM、12LCM 或 48LCM 调整。`go_status` 保留实际后端、状态、证明资格、`pari_failure` 和 `gp_failure`；群阶与点阶字段不能互换。

Stage2 的 `decompose_factors` / `--factorize-hits` 开启后使用相同 Auto 策略执行整数分解，不自动执行整套群阶分析。`gp` / `--gp` 指定备选外部程序，`factor_timeout_seconds` / `--factor-timeout` 只控制 GP 的超时。原始已验证因子先发布，诊断异常不改变原始 `factors`、曲线成功状态和队列回执。内部 `stage2-engine.factor_analysis` 保留 raw、后端、PARI/GP 失败原因、素数幂、证明资格与余因子；仅完整且全部已证素时 `factorization_complete=true`。分量乘积与余因子之积必须等于 raw，诊断日志不可写也不影响发布。

构建、依赖分发和源码许可见[构建说明](../usage/BUILD.md#共享-pari-诊断依赖)。后端协议验收入口为 `test/diagnostics/test_shared_pari.py`；生产调用验证入口为 Stage1 的实际命中及 `test/stage2/test_stage2_factorize_frontend.py`。后者以合成 saved-X 因子进入真实前端和发布流程，不代表额外验证 GPU Stage2 算术。

## GUI v2 分析入口

GUI v2 的“群阶分解”提供 Auto、PARI/GP、本地 PARI DLL 和 Elkies。Auto 与显式本地 PARI 仍用共享 `Session`，PARI 请求由自身的 `--pari-host` 子进程执行。显式 PARI/GP 可直接启动外部 GP。计算程序继续使用共用的 `ecm_diagnostics_host.exe`，命令行的 `gmp` 选项独立于 GUI。

显式 Elkies 在 GUI 的 `--group-order` 分析子进程中直接使用[共享计数核心](../../src/common/group_order/elkies/counter.h)。[协调入口](../../src/gui/shared/group_order_runner.cpp)按曲线身份构造一次，使用单线程默认预算，每个请求复用一份模方程缓存。表路径固定为可执行文件旁的 `resource/pari/data/seadata/`，支持中文路径。需要 GMP DLL 和模方程数据，无需 `elkies_count.exe`、PARI DLL 或 GP。GUI 使用 GMP 公开乘法接口，不依赖独立工具对特定 DLL 启用的私有低半乘积符号。

只有计数核心返回的非零群阶才标为本地计算的 `group_order`。后续调用 `analyze_curve` 的已知倍数模式，沿用 GMP 的有界分解、点阶剥离和最小性验证。整数分解未完成时保留群阶和余因子，不显示未验证的点阶。超过 64 位的概率素数仍标记为 probable。缺表或余数不足返回资源限制，不切换 GP。超过 512 位的素域返回输入错误。

[GUI 任务管理](../../src/gui/shared/group_order_job.cpp)对显式 Elkies 设置整次请求 180 秒和 512 MiB 进程限制，可手动取消。计数后的每次 GMP 分析沿用 2 秒协作预算。其他后端的原有截止时间不变。

合数输入先做有界分解，再按每个不同素因子分析同一曲线身份；幂次只表示输入中重复次数，不声明得到模合数环或扩域的群阶。便宜分解得到的小素分量优先分析，避免难余因子阻塞已有结果；保留各分量完成状态、证明资格及余因子。各后端均要求素数模数 >3，特征 2/3 或退化构造只影响对应分量。

GUI 对本地分析设置累计 5 秒预算，对整个 Auto 异步请求设置 45 秒截止，取消/退出回收整棵子进程。界面与交付文件见[GUI使用说明](../usage/GUI_V2.md#群阶分解--group-order-factor)。当前共享层的 ≤192 bit 验证、实际 worker 身份及限制在[共享接入草稿](../development/SHARED_PARI_DIAGNOSTICS_DRAFT.md)记录；下列旧样本只对应明确冻结的二进制，不能直接充当重构后性能数据。

### GUI本地192 bit扩展的验证范围

冻结证据为`data/experiments/gui_v2/native_order_192_0517_01/qualification-02/`。16组输入包含用户的82 bit因子`3436193553215096358758503`、sigma=1955774944、param0，以及127/160/192 bit各一个素数、sigma=26的五种构造（Montgomery param0/1/2/3、Edwards）。192 bit素数为`6277101735386680763835789423207666416083908700390324961279`。所有组都完成群阶、整数分解、原始点阶、逐因子最小性与素性证明，并与单独运行的GP值逐字段一致；原始输入和响应保留在该目录，不使用已有群阶数据库。

设备AMD Ryzen AI 9 HX 370，Windows x64，PARI 2.17.3 Win64单线程，MSVC测试构建，GMP 6.3.0。测试将本地PATH限制为System32且故意指定不存在的GP路径。计时从助手进程创建到退出，包含初始化、请求读取、计数/分解/证素、GMP点阶复核和检查点写入，不含测试端写请求、解码JSON；串行共享桌面，频率未固定，功耗未测。用户输入重复3次的中位数161.650 ms、最大163.232 ms；上述192 bit素数的param0重复3次中位数806.753 ms、最大811.317 ms。16组各一次中最慢为该192 bit素数的param3，1225.443 ms。没有把超时、部分结果或概率素性作为完成样本；这些结果不代表任意192 bit群阶分解或其他机器的5秒保证。

助手SHA256为`e74bd8f55bbc1b4fc68d75443d71b72322394531e0490071716abaaed7c20dc6`，PARI DLL为`50420f175ce1753870d17188e1330f8a58b5d46ac1468c5d32a6edeb2aa3dccd`；构建输入和GUI身份见同目录根部的构建记录及汇总。GP仅作为功能对照，未据此进行GP/本地性能比较。故意挂起的独立夹具另验证约5秒结束和已完成分量保留；512 MiB为作业限额，不是测得的进程峰值内存。

## 独立构建和验证

Windows 测试构建仅需 MSVC x64 与 GMP，不查找 CUDA：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File test/build/native/build_group_order.ps1
build_cpu_group_order/group_order_probe.exe --self-test
python test/backend/cpu/test_cpu_group_order.py --output data/experiments/cpu_group_order_20261023/new_run
```

构建脚本支持 `-Build` 和 `-GmpRoot`，生成 exe、GMP DLL 和带源码、编译器、构建参数、二进制摘要的 `manifest.json`。验证脚本的输出目录必须不存在；可传入 `--probe`、`--db`、`--reference`、`--gp`、`--factor-budget-ms`、`--count-cases` 和 `--benchmark-repeats`。原始证据在 Git 忽略的 `data/experiments/`，不写工作数据库。

也可直接构建独立静态库与自测，不配置仓库主工程：

```powershell
cmake -S src/common/group_order -B build_cpu_group_order_cmake
cmake --build build_cpu_group_order_cmake --config Release
ctest --test-dir build_cpu_group_order_cmake -C Release --output-on-failure
```

GMP 安装前缀可用 `ECM_GROUP_ORDER_GMP_ROOT` 指定。独立 CMake 输出未生成数据集验证所需的 manifest；需要完整数据集身份记录时使用测试构建脚本。独立入口继续可用；主程序由正式共享源码清单编译核心模块及诊断协调层。

`group_order_probe --stream` 是测试协议：逐行 TSV 输入、逐行 JSON 输出。`FACTOR` 输入整数和预算；`ANALYZE` 输入曲线身份、可选倍数与分解及各预算。字段顺序由 `test/backend/cpu/test_cpu_group_order.py` 的 `command` 和探针 `request` 共同维护；它不作为生产 CLI 合同。

## 验证与性能口径

验证覆盖默认库所有 2671 条已有群阶的 Montgomery 记录，以及 17 条 Edwards 冻结参考：每例独立做有预算整数分解，再用已有完整分解检查原始点阶，防止把因子分解超时误判为点阶错误。完整群阶使用按模数 bit 数分层的子集；超出表预算明确计入未完成。另用 GP 构造的 35 组输入检查四种 Montgomery 参数化、Edwards、不同平方根分支、完整 uint64 sigma 和退化情况。

性能数据必须区分以下边界：

- 单例内部时间：同一常驻测试进程内，从模块入口到返回；输入解析、进程启动和测试端日志不计入。全库数据为每个不同输入测一次的耗时分布，不是同一输入的重复测量。
- 配对批次：冻结相同的 24 条输入，CPU/GMP 和 GP 分别每批启动一个进程，串行执行，交替先后，至少 3 轮；包括启动、输入输出以及该工作负载的运算。分别测完整群阶分析、纯整数分解、提供已知分解的点阶。
- 内部 `construction_ms`、`count_ms`、`factor_ms`、`point_ms` 描述高层阶段；`count_ms` 已包含计数内部对抽样点的分解和阶剥离。`total_ms` 包含这些阶段，不能与其相加。嵌套 `multiple_factorization.statistics` 也不能重复计入总时间。

单线程共享桌面，CPU 频率未固定，功耗未测；结果作为该二进制和输入的基线，不声明普适加速。精确结果和当前性能数据见[实施草稿中的验收记录](../development/LOCAL_GROUP_ORDER_DRAFT.md#cpu-gmp-独立模块实施验收)。
