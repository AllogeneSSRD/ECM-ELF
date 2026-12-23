# Stage1 sigma

曲线构造身份由曲线族、Montgomery 参数化（仅 Montgomery）和 sigma 组成。下文的范围适用于生产 Stage1；sigma 在各参数化中的数学含义见[参数化](ECM_PARAMETERIZATIONS.md#2-σ-的含义逐参数化精确语义)。

## 输入与固定范围

- 桌面命令行的 `-sigma` 和 `--sigma` 接受十进制数字串 `S`，数值须大于 0。单次 Montgomery 任务也接受 `0:S`、`2:S`、`3:S`，前缀须与显式参数化选项一致。CPU Montgomery 仅支持 PARAM0，Edwards 和队列 CLI 只接受无前缀的 `S`。 [CLI 解析](../../src/application/stage1/arguments.cpp#L512) · [组合校验](../../src/application/stage1/normalize.cpp#L482)
- TOML 的 `[stage1].sigma` 和 worktodo `ECM=` / `ECM2=` 的可选 sigma 字段均使用无前缀的无符号 64 位值。TOML 接受结果恰为整数的十进制科学计数写法，例如 `1e6`。worktodo 使用十进制整数文本。配置为 0、worktodo 字段留空或为 0 时，该来源未提供固定值。优先级从高到低为 worktodo 的非零值、CLI、TOML。都未指定时按随机策略分配。 [TOML 数值解析](../../src/io/config_format.h#L778) · [worktodo 解析](../../src/io/worktodo.cpp#L580) · [归一化](../../src/application/stage1/normalize.cpp#L154)

设 `C > 0` 为连续分配的曲线数，`S` 为起点。第 `i` 条取 `S+i`，索引从 0 开始，末条须在相应位宽内。以下区间均含端点。 [批次边界](../../src/common/stage1/sigma.cpp#L35) · [生产入口校验](../../src/application/stage1/normalize.cpp#L711)

| 曲线构造 | Stage1 固定起点 | 执行后端 |
| --- | --- | --- |
| Edwards | 1 … 2⁶⁴−C | CPU、CUDA、OpenCL |
| Montgomery PARAM0 | 1 … 2⁶⁴−C | CPU、CUDA |
| Montgomery PARAM2 | 2 … 2³²−C | 编入 PARAM2 内核的 CUDA 构建 |
| Montgomery PARAM3 | 1 … 2³²−C | OpenCL、支持 PARAM3 的 CUDA 构建 |

这些是整数输入边界，曲线构造仍可能退化。共享 Stage2 的 Suyama 文本读取另要求 sigma ≥ 6，Prime95 交接的读取上限为 2⁶³−1。 [CUDA 能力](../../src/cuda/factory.cpp#L32) · [OpenCL 能力](../../src/opencl/factory.cpp#L23) · [Stage2 输入校验](../../src/common/stage2/input.cpp#L81) · [Prime95 交接校验](../../src/io/save.cpp#L716)

## 随机分配范围

`[stage1].random_sigma` 默认为 `true`。下表适用于未指定固定值、也没有可用恢复记录的新任务。 [配置定义](../../config/ecm_options.json#L1163) · [逐曲线和批次选择](../../src/common/stage1/sigma.cpp#L132)

| 生产路径 | 分配方式 | 抽取或派生范围 |
| --- | --- | --- |
| Edwards CPU、CUDA、OpenCL | 每任务采一次种子。默认按任务内索引派生，任务内互不重复。设为 `false` 时以种子为起点连续递增。 | 种子和默认派生值均在 6 … 2⁵³−1。连续模式的末条可超过 2⁵³−1。 |
| Montgomery PARAM0 CPU | 默认逐曲线调用 `random_sigma53()`，可能重复。设为 `false` 时抽一次起点，连续递增。 | 单次抽值名义范围为 6 … 2⁵³−1，实际位限制见下文。 |
| Montgomery PARAM0 CUDA | ladder、resident/PRAC 和 NTT 都从 `random_sigma53()` 抽起点后连续递增。NTT 拆批沿用同一任务起点。 | 起点范围同 CPU。 |
| Montgomery PARAM2 CUDA | 每批抽一次起点，连续递增。 | 2 … 2³²−C |
| Montgomery PARAM3 CUDA、OpenCL | 每批抽一次起点，连续递增。 | 1 … 2³²−C |

`random_sigma` 对 GPU Montgomery 的连续分配无影响。PARAM0 连续分配的末条可超过抽样器上界。CUDA NTT 拆批在 Edwards 默认模式下沿用同一个任务种子和全局曲线索引。启用尾批补齐时，新增曲线沿用该任务的规则。 [CPU Montgomery](../../src/cpu/stage1/montgomery/workflow.cpp#L293) · [CUDA Montgomery](../../src/cuda/stage1/montgomery/workflow.cpp#L102) · [CUDA PRAC](../../src/cuda/stage1/montgomery/prac/runtime.cu#L139) · [OpenCL Montgomery](../../src/opencl/stage1/montgomery/workflow.cpp#L104) · [NTT 单批](../../src/cuda/stage1/ntt/workflow.cpp#L499) · [NTT 拆批](../../src/common/stage1/ntt/batches.cpp#L181)

## 采种与生成

### PARAM0 的 C 运行库抽样

`random_sigma53()` 首次调用时以秒级 `time(nullptr)` 转成 `unsigned` 后调用 `srand`。每个候选消耗三个 `rand()` 输出。第一项的低 5 位移至第 48 位起，第二项的低 16 位移至第 32 位起，第三项左移 16 位后取低 32 位。MSVC x86/x64 构建还把 `__rdtsc()` 的高、低 32 位异或进候选的低 32 位。候选 ≤ 5 时重抽。CPU 在启动算术工作线程前选定 sigma。 [生成实现](../../src/common/stage1/sigma.cpp#L54) · [CPU 分配](../../src/cpu/stage1/montgomery/workflow.cpp#L293)

按位拼接限制了实际可达值。MSVC 的 `RAND_MAX` 为 32767，因此候选的第 47 位恒为 0，输出至多为 2⁵³−2⁴⁷−1。未启用 `rdtsc` 的构建中，候选的低 16 位恒为 0，输出为 2¹⁶ 的正整数倍，至多为 2⁵³−2¹⁶。 [Microsoft rand](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/rand?view=msvc-170)

### PARAM2/3 的 GMP 有界抽样

`random_sigma32()` 每次初始化一个 GMP 随机状态。种子由秒级时间、PID 乘以 `0x9e3779b9`、高分辨率时钟计数三项异或得到，宽度为平台的 `unsigned long`，Windows 为 32 位。GMP 默认算法为 Mersenne Twister。设最小起点为 `L`，合法起点个数为 `2³²−C−L+1`。用 `mpz_urandomm` 在这些起点的偏移中均匀抽取一个值，加上 `L` 后得到 `S`，随后释放随机状态。 [生成实现](../../src/common/stage1/sigma.cpp#L75) · [GMP 默认算法](https://gmplib.org/manual/Random-State-Initialization) · [GMP 整数抽样](https://gmplib.org/manual/Integer-Random-Numbers)

### Edwards 的任务种子与索引置换

`edwards_task_seed()` 使用高分辨率时钟计数、worker 编号和进程内原子递增计数。worker 与计数经 MurmurHash3 finalizer 混合，再与时间异或并重新混合，最后取模映射到 6 … 2⁵³−1。直接命令的 worker 为保留值 `UINT32_MAX`，队列使用实际 worker 编号。 [种子实现](../../src/common/stage1/sigma.cpp#L24) · [任务种子](../../src/common/stage1/sigma.cpp#L102) · [直接命令默认值](../../include/ecm/stage1/task.h#L44) · [队列 worker](../../src/application/stage1/queue.cpp)

默认用 `edwards_curve_sigma()` 根据种子和任务内索引派生曲线 sigma。先从种子起按索引在 6 … 2⁵³−1 内环绕，再应用固定的 53 位异或移位与奇数乘法置换。结果落在 0 … 5 时继续对结果应用同一置换，直至回到合法区间。这个映射在合法区间内仍为置换，所以新任务内各索引的 sigma 互异。不同任务可以产生重叠。 [派生实现](../../src/common/stage1/sigma.cpp#L110)

#### 五条曲线算例

以 `random_sigma=true` 的 Edwards 新任务为例，曲线数为 5，未指定固定 sigma，也没有可用检查点。取 worker `W = 2`、进程内采种计数 `nonce = 7`，即该进程第 8 次采种。

本机 MSVC 探针调用与生产代码相同的 `std::chrono::high_resolution_clock::now().time_since_epoch().count()`，即时读得 `T = 14409404762900`（`0x00000D1AF373CB14`）。紧接着记录的系统时间为 `2026-12-02T05:03:45.251Z`。本机的高分辨率时钟是单调时钟，每刻度为 1 ns，混合使用它的原始计数 `T`。

**采种。** `mix` 中的乘法按无符号 64 位回绕。先混合 worker 和计数，再将两者与 `T` 异或并进行最终混合。合法区间 6 … 2⁵³−1 有 `D = 2⁵³−6 = 9007199254740986` 个值，取模后加 6 得到任务种子。

```text
mix(W + 0x9E3779B97F4A7C15) = 0xF8F76353B6D877C5
mix(nonce)                  = 0x740729CBE468D1DD
T 与上述两项异或            = 0x8CF04782A1C36D0C
mix(异或结果)               = 0x0511817D8B52E7BB
混合值 % D                  = 4927450812442795
任务种子 = 6 + 余数          = 4927450812442801
```

**派生。** 对每条曲线先计算 `x = 6 + (任务种子 − 6 + i) % D`。本例没有回绕，所以 5 个输入是任务种子加上 0 到 4。令 `M = 2⁵³−1`，两次乘法后分别用 `M` 保留低 53 位。

```text
a = ((x ^ (x >> 30)) × 0xBF58476D1CE4E5B9) & M
b = ((a ^ (a >> 27)) × 0x94D049BB133111EB) & M
结果 = b ^ (b >> 31)
```

以索引 0 为例，`a = 0x0001C1F5519BFB4F`，`b = 0x0001F9EDB14FDE37`，得到 `sigma = 556274253835756`。本例五条曲线的首次置换结果均 ≥ 6 且互不相同，每条执行一次置换即可。

| 曲线索引 | 置换输入 | 最终 sigma |
| ---: | ---: | ---: |
| 0 | 4927450812442801 | 556274253835756 |
| 1 | 4927450812442802 | 5131674460018751 |
| 2 | 4927450812442803 | 1568231036880589 |
| 3 | 4927450812442804 | 8673501323513455 |
| 4 | 4927450812442805 | 5177812345729202 |

## 恢复与 Android

共享 sigma 模块检查整数范围、选择候选和派生曲线 sigma。各后端验证 checkpoint 后提交保存的 sigma 或任务种子，用相同的曲线身份恢复计算。有效保存值优先，缺失的曲线才分配候选。固定值及已验证的保存值遵守各曲线构造的范围。分配过程保留曲线索引，构造退化时由各后端处理原槽位。 [共享选择](../../src/common/stage1/sigma.cpp#L122) · [Checkpoint](CHECKPOINT.md)

Android Stage1 固定使用 OpenCL PARAM3。Android worktodo 从 `-sigma p:S` 读取数字前缀形式，JNI 只取冒号后的数值并转成 `uint32_t`。native 入口对转换后的起点应用 PARAM3 批次检查。缺省时通过 C 入口 `gpu_pick_random_sigma()` 调用同一 GMP 抽样器。该兼容入口在 `C=0` 或 `C=UINT32_MAX` 时返回 2，实际批次仍须通过窗口检查。兼容的 native checkpoint 可以用恢复值覆盖传入起点。 [Android worktodo](../../Android/ECM/app/src/main/java/com/example/ecm/WorktodoLine.kt#L39) · [JNI 解析](../../Android/ECM/app/src/main/cpp/native-lib.cpp#L244) · [C 入口](../../src/common/stage1/sigma.cpp#L171) · [Android 批次检查](../../Android/ECM/app/src/main/cpp/ecm_android_run.cpp#L318) · [OpenCL 恢复](../../src/opencl/stage1/montgomery/engine.cpp#L818)
