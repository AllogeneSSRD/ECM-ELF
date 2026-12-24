# Stage1 检查点格式

恢复行为和备份策略见 [Checkpoint](CHECKPOINT.md)。所有偏移从 0 起算，整数均为无符号小端，长度按字节计。V3 仍使用已有的 identity 匹配和内层算法校验。

## 1. V3 主文件

`ECMS1B3` 加一个 NUL，共 8 字节。文件由共享头、一笔完整快照事务和零到多笔增量事务组成。

| 偏移 | 类型 | 内容 |
|---:|---|---|
| 0 | 8 字节 | magic |
| 8 | u32 | 版本 3 |
| 12 | u32 | 物理记录数 C |
| 16 | u64 | identity 长度 I |
| 24 | u32 | 种子生成方式 |
| 28 | u64 | 初始种子 |
| 36 | I 字节 | identity |
| 36+I | u32 | 从 magic 到 identity 末尾的 CRC32C |

生成方式 0 只使用显式表，种子为 0。1 按种子加曲线编号。2 使用 [53 位排列](../../src/common/stage1/sigma.h)。3 和 4 分别对应拆批任务的连续与排列模式，额外占用物理记录 0 存放共享算术描述。每条真实曲线都保存完整 u64 sigma。拆批曲线 i 位于记录 i+1，其余路径在记录 i。旧档没有生成信息时保留显式表。

### 事务

| 部分 | 字段顺序 | 字节 |
|---|---|---:|
| 事务头 | `TXN3`、u64 代内序号、u32 更新数、u64 更新区长度、u32 头 CRC32C | 28 |
| 每条更新 | u32 物理索引、u64 sigma、u64 长度、载荷、u32 记录 CRC32C | 24 + 载荷 |
| 提交尾 | 同一 u64 代内序号、`END3` | 12 |

两种 CRC 分别覆盖各自从首字节到 CRC 字段之前的内容。记录校验包含索引、sigma 和长度。没有全文件 CRC。CRC32C 使用与下文 V2 相同的参数。

首笔序号为 1，必须含全部记录。后续连续递增，每笔索引严格递增，已确定的 sigma 不可改。读取先验证事务长度和提交尾，再应用更新。首笔不完整、完整事务校验失败或未知尾部均拒绝。识别到未写完的最后一次追加时，采用上一笔完整状态，下次写入重建快照。文件锁与事务提交保障不同进程和线程的写入顺序。

### CPU 曲线记录

每个大整数为 u32 长度加小端无符号字节，零的长度为 0。载荷前 4 字节为类型及编码版本。曲线编号和 sigma 从容器读取。新记录无需再加 FNV 或 Prime95 校验。

| 标记 | 内容 |
|---|---|
| 空 | 仅保留 sigma |
| `MNT1` | u64 进度、u64 总工作量、u32 torsion、u32 长度加 field、X0/Z0/X1/Z1。PRAC 的进度为计划位置 |
| `EDN1` | u32 游标、u32 字典实际项数、u32 标量位数、u64 B1、u64 起始素数、X/Y/Z。使用 CPU NAF 序列，恢复时重建字典 |
| `RES1` | u32 分类、一个结果整数。1 是归一化点，2 是真因子，3 是完成但无点，4 是退化。后两者值为零 |

`RES1` 分类 2 另存 X、Z 两个端点字符串，均为 u32 字节长度和小写十六进制文本。没有端点时两个长度均为零。该分类编号只用于 `RES1`，与下文拆批 NTT 的既有完成记录不同。

[容器编解码](../../src/io/stage1_journal.h) · [整数和完成记录](../../src/io/stage1_records.h) · [提交管理器](../../src/io/stage1_checkpoint.cpp)

## 2. 身份与兼容性

### 2.2 内容身份

外层 identity 为 UTF-8/ASCII 文本，以竖线分隔，按完整字符串比较。不是结构体，也不是文件名摘要。

| 顺序 | 内容 | 当前编码 |
| --- | --- | --- |
| 1 | 实际 N | 小写十六进制，无 `0x` |
| 2 | 曲线构造 | `ed`、`mont0`、`mont2`、`mont3` |
| 3 | B1 | 十进制整数 |
| 4 | 标量约定枚举 | 0=LCM，1=12·LCM；Edwards 以自身固定 48·LCM 解释 |
| 5 | 执行目标 | `cpu` 或 `gpu` |
| CPU 附加 1 | 标量编码身份 | Edwards 写入 `edwards-cpu-v2`，Montgomery 写入现有窗口设置 |
| CPU 附加 2 | 实现枚举 | 0=auto、1=IFMA SIMD、2=GMP scalar、3=GWNUM |
| GPU NTT 附加 | 曲线后端 | Montgomery 为 `ntt-v1`，Edwards 为 `ntt-edwards-v2` |
| GPU 拆批 NTT 追加 | 拆批任务标识 | 在 NTT 身份末尾追加 `ntt-task-v2`，不绑定请求曲线数 |
| GPU NTT 梅森承载追加 | 算术模数 | 在公式身份之后追加 `ntt-carrier-v1` 和原始梅森指数 |
| 其他 GPU Montgomery 附加 | CGBN 算法文本 | 由驱动写入有效的 CGBN 算法 |

一般路径核对曲线数。CPU V3 记录头含生成器和种子时，增加数量沿用原序列，缩减数量时只裁掉新上限以外连续的空尾部。提前分配的 sigma 不算工作进度。已完成或在途载荷即使位于新上限以外也保留，空洞留待原执行器处理。V1、V2 和不带生成器的记录继续检查原数量。固定 sigma 任务要求每条非零已存 sigma 等于请求起点+i，随机任务采用已存种子。拆批 NTT 在逻辑接口提供一条任务记录，从任务载荷恢复起始 sigma、已完成前缀和当前批次，请求曲线数由当前 worktodo 提供。旧 `ntt-task-v1|总曲线数` 身份在其余数学及后端字段一致时作为兼容别名读取，外层与记录校验、记录数及载荷校验仍须通过；后续写入使用当前身份。Edwards NTT 的旧身份 `ntt-v1` 和 `ntt-edwards-naf-v1|窗口` 仍可匹配同一任务。CPU Edwards 也接受包括历史窗口值的旧身份，实际 NAF 窗口从曲线记录恢复。GPU Edwards 从对应载荷恢复适用的窗口、binary/NAF 模式及倍点变体。见 [Stage1 身份构造](../../src/common/stage1/task.cpp#L268)。

设备编号、GPU 型号、驱动版本、D、B2、输出路径不在该外层身份中。不能据此推断任意设备或后端之间均可恢复：内部布局、构建包含的内核和算法约束仍须满足。CPU auto 切换实际实现的情况还受各后端的分块恢复条件约束。

NTT 梅森承载任务的首项 N 仍为余因子，算术快照按承载指数编码，完成记录按余因子验证。修改已知因子或承载指数后需重新核对任务身份。见 [梅森承载](NTT.md#stage1-已知因子与梅森承载)。

## 3. 兼容读取 V2

### 3.1 编码约定

- 所有显式 u32/u64 均为无符号小端整数；偏移从文件首字节 0 开始。
- 字符串和载荷采用“字节长度+原始字节”，不附加 NUL 或换行。
- I 为 identity 字节数，C 为外层记录数，第 i 条载荷长度为 Lᵢ。拆批 NTT 的 C 固定为 1，其余路径的 C 为曲线数。
- GPU 批次载荷置于记录 0，其余记录通常 Lᵢ=0，但仍保存各自 sigma。CPU 通常每条记录保存相应曲线状态。拆批 NTT 的唯一外层记录 sigma 为 0。

### 3.2 文件头与尾

| 偏移 | 字节数 | 字段 | 值/含义 |
| --- | --- | --- | --- |
| 0 | 8 | magic | ASCII `ECMS1B2` 加一个 NUL；完整 8 bytes |
| 8 | 4 | version | 2 |
| 12 | 4 | curves | C |
| 16 | 8 | identity_bytes | I |
| 24 | I | identity | 上节的完整身份 |
| 24+I | 变长 | records | 连续 C 条记录，见下表 |
| 文件长度−4 | 4 | file_crc32c | 此字段之前全部字节的 CRC32C |

### 3.3 单条记录

偏移相对于该记录首字节。

| 偏移 | 字节数 | 字段 | 值/含义 |
| --- | --- | --- | --- |
| 0 | 8 | sigma | 本曲线完整 u64 种子；0 是尚未分配种子的哨兵 |
| 8 | 8 | payload_bytes | Lᵢ |
| 16 | 4 | payload_crc32c | 仅载荷字节的 CRC32C；空载荷为 0 |
| 20 | 4 | flags | 当前必须为 0 |
| 24 | Lᵢ | payload | 后端自己的格式；不进行统一数学解释 |

总长度精确为 **28 + I + 24C + ΣLᵢ bytes**。没有自然对齐填充或额外结束标记。

### 3.4 校验及边界

CRC32C 使用 Castagnoli 多项式，反射形式 `0x82f63b78`，初值和最终异或均为 `0xffffffff`。标准输入 `123456789` 的结果为 `0xe3069283`。外层完整 CRC 覆盖头、identity、各记录头及载荷；记录 CRC 只覆盖对应载荷。

读取先核对完整文件 CRC，再检查版本、长度、最小记录头空间、flags、逐记录 CRC 和无多余尾字节。变长字段读取不得越过剩余输入。外层通过后才比较任务身份、曲线数和固定 sigma。文件整体会先读入主机字符串，不能将“长度检查”理解为零拷贝或无需整文件内存。

来源：[容器管理器](../../src/io/stage1_checkpoint.cpp)、[V2/V1 恢复](../../src/io/stage1_checkpoint.cpp)、[小端原语和 CRC32C](../../src/io/stage1_binary.h)。

## 4. 后端载荷总览

| 路径 | 记录内容 | 标记/版本 | 数值表示与进度 |
| --- | --- | --- | --- |
| CPU Montgomery scalar / SIMD | 兼容读取及独立文件 | `MPA-MONT-CKPT 1` | 普通域；ladder 已处理位数 |
| CPU Edwards scalar / SIMD | 兼容读取及独立文件 | magic `0x1725bcd9`、version 6；或 `ECM_EDWARDS_DONE_V1` | 普通投影坐标；CPU 乘法进度号 |
| CUDA Montgomery ladder | 记录 0 包含整批头和数组 | magic `0x45555047`、version 5 | 切片边界的普通整数；二进制位进度 |
| OpenCL Montgomery PARAM3 | 记录 0 包含整批头和数组 | magic `0x45555047`、version 4 | 设备 Montgomery 域；二进制位进度 |
| CUDA Edwards binary / NAF | 记录 0 包含全部曲线 | `ECMEDB3`／`ECMEDB4`，版本 3／4 | 普通整数，进度为 binary 位或 NAF 列 |
| CUDA thread / OpenCL Edwards | 记录 0 包含全部曲线 | `CUDA_ED_THREAD_V1`／`OCL_ED_NAF_V1` | 设备 Montgomery 域的累加点；NAF 列游标 |
| CUDA resident / PRAC | 记录 0 包含整批驻留状态 | magic `0x31524d444d434545`、version 1 | Montgomery 域；位进度或素数计划位置 |
| CUDA NTT 单批 | 记录 0 包含一批算术状态 | `ECMNTTS1`／`ECMNTTS2`／`ECMNTTE1` | 规范投影坐标；x-only 位游标或 Edwards NAF 列游标 |
| CUDA / OpenCL NTT 拆批任务 | V3 记录 0 保存批次描述和至多一批算术快照，完成结果分条存放。下列标记为重组后的逻辑载荷 | `NTT-TASK-1`／`NTT-TASK-2`／`NTT-TASK-3` | 已处理曲线的结果、当前批大小和容量、嵌套算术快照 |

正常 Stage1 驱动通过 `ecm-batch-record:<i>` 虚拟地址访问记录。这个文本不是磁盘文件路径；载荷写入由 V3 管理器提交。CPU 新记录使用 `MNT1`、`EDN1` 和 `RES1`，见页首。单独调用底层 codec 时存在独立文件接口，不等于驱动会自动扫描这些独立文件。

CUDA thread 和 OpenCL Edwards 使用同一恢复流程。恢复时按原 sigma 重构每个通道。构造退化的通道使用恒等点占位，读取时同时核对 GCD=N 和保存的恒等累加点。[逐曲线 GPU 检查点实现](../../src/common/stage1/edwards/thread_workflow.h)

### 4.1 CUDA ladder V5 / OpenCL V4 的 72-byte 头

两者头字段次序相同，版本及数组语义不同。两种 codec 都直接保存本机头和数组字节。以下偏移对应当前小端 Windows x64，CUDA 的 `size_t`、`time_t` 均为 8 bytes；它不是独立于 ABI 的交换协议。OpenCL 头使用固定宽度字段并断言大小为 72 bytes，但同样没有逐字段做跨端序编码。

| 偏移 | 字节数 | 字段 | 含义 |
| --- | --- | --- | --- |
| 0 | 4 | magic | 数值 `0x45555047`，小端字节 `47 50 55 45` |
| 4 | 4 | version | CUDA=5，OpenCL=4 |
| 8 | 8 | s_partial | 已处理的指数位进度 |
| 16 | 8 | s_num_bits | 总指数位数 |
| 24 | 4 | batches_complete | 已执行切片数，有符号 i32 |
| 28 | 4 | curves | C |
| 32 | 8 | sigma | 批次起点；本批各曲线为 sigma+i |
| 40 | 4 | BITS | 容器位宽 K |
| 44 | 4 | TPI | 每个多精度实例线程数 |
| 48 | 4 | gpu_param | 曲线参数化 |
| 52 | 4 | reserved | 新写入为 0 |
| 56 | 8 | data_size | 设备数组字节数 A |
| 64 | 8 | timestamp | Unix 秒，有符号 64 位 |
| 72 | A | data | 按曲线排列的 u32 limb 数组，低 limb 在前 |
| 72+A | 8 | checksum | 头和 data 原始字节的 FNV 形式校验 |

此处校验初值为 **1469598103934665603**，乘数为 1099511628211，每字节先异或再乘、按 2⁶⁴ 回绕。它与 Edwards 使用的标准 FNV-1a 初值不同。当前两种读取器均要求尾部校验和精确文件长度，不接受仅有头和数组的无校验载荷。

| 路径/param | 每曲线的大整数次序 | A |
| --- | --- | --- |
| CUDA PARAM0/2 | N、a24、xdiff、aX、aZ、bX、bZ | 7CK/8 |
| CUDA PARAM3 | N、aX、aZ、bX、bZ | 5CK/8 |
| OpenCL PARAM3 | N、aX、aZ、bX、bZ | 5CK/8 |

单条大整数占 K/32 个 u32。CUDA ladder 在写回前退出 Montgomery 域；OpenCL 在切片间保持设备域。相同头、相同数组长度均不能据此跨两后端恢复。

CUDA 当前载荷检查版本、精确长度、校验、曲线数、参数化、指数总长/进度及数组几何，并恢复保存的 BITS/TPI；相应内核须存在。原始 V5 自动导入另逐 lane 核对完整 N。保存整个指数不必要：当前任务重新生成相应指数。

来源：[CUDA 头和读写](../../src/cuda/stage1/montgomery/checkpoint.cpp)、[CUDA 恢复布局](../../src/cuda/stage1/montgomery/runtime.cu)、[普通域写回](../../src/cuda/stage1/montgomery/arithmetic.cuh#L1148)、[OpenCL codec](../../src/opencl/stage1/montgomery/checkpoint.cpp)、[OpenCL 状态](../../src/opencl/stage1/montgomery/engine.cpp#L937)。

### 4.2 GPU Edwards V3/V4

这是外层记录 0 的内部偏移，均采用显式小端编码。

| 偏移 | 字节数 | 字段 | 含义 |
| --- | --- | --- | --- |
| 0 | 8 | magic | `ECMEDB3` 或 `ECMEDB4` 加 NUL |
| 8 | 4 | version | 3 或 4，与 magic 对应 |
| 12 | 4 | window | 0=binary；2..12=NAF |
| 16 | 4 | doubling | binary 为 0；NAF 为 4=HWCD、5=2XY |
| 20 | 4 | count | C |
| 24 | 4 | done | binary 已处理位数，或 NAF 已处理列数 |
| 28 | 4 | original_window | V3 为 0，V4 为内存降级前显式请求的窗口 |
| 32 | 8 | B1 | 完整界限 |
| 40 | 8 | scalar_bits | 48·LCM 指数位数 |
| 48 | 8 | scalar_fingerprint | 指数规范二进制编码的 FNV-1a 64 |
| 56 | 变长 | N | 长度前缀大整数，见下文 |
| N 之后 | 变长 | curves | 连续 C 条曲线 |
| 载荷长度−8 | 8 | checksum | 此前所有载荷字节的 FNV-1a 64 |

一个大整数编码为 u32 字节数 q，接 q 个低字节在前的无符号字节。零的 q=0；非零数最后一个字节不得为 0。读取 N、因子和坐标时，以当前 N 的字节数限制单个数的大小。

| 单曲线字段次序 | 编码 | 含义 |
| --- | --- | --- |
| sigma | u64 | 各曲线独立保存，不假设连续 |
| hit | u32，0 或 1 | 构造/计算已发现因子 |
| factor | 长度前缀大整数 | 对应因子，未命中通常为 0 |
| state[0..4] | 5 个长度前缀大整数 | d、基点 Px、Py、Pz、Pt |
| state[5..8] | 4 个长度前缀大整数 | 当前累加点 X、Y、Z、T |

这里两处 FNV 的初值均为 **14695981039346656037**，乘数为 1099511628211。指数指纹覆盖“u32 指数字节数+规范指数字节”；不只是指数数值文本，也不只是位数。完整指数从 B1 重建或由已验证缓存取得，不写入载荷。

恢复验证完整 N、B1、曲线数、指数位数及指纹、进度上界和固定 sigma。程序用 sigma 重构曲线和基点，核对 d 及全部基点状态、构造因子，并验证累加点范围、非全零、XY=ZT 及 Edwards 方程。构造退化通道使用 `hit=0`、`factor=0`、`d=0` 和恒等点。恢复时要求同一 sigma 重构得到退化结果，且累加点仍为恒等点。V4 仅用于显式窗口因内存不足而缩小的批次，满足 `2 ≤ window < original_window ≤ 12`。V3 和 V4 的坐标均为普通整数。恢复时采用保存的窗口，并按 N 选择容器。

大小精确为 **68 + bytes(N) + 52C + Σbytes(fᵢ) + Σbytes(vᵢⱼ)**，j=0..8。外层仍须再加自身开销。NAF 字典、完整指数、GPU 内存布局均不在该公式内。

来源：[载荷编码和恢复](../../src/cuda/stage1/edwards/checkpoint.cpp)、[GPU 驱动和安全边界](../../src/cuda/stage1/edwards/workflow.cpp)。

### 4.3 CPU Montgomery 文本记录 V1

仅用于兼容读取及独立文件。

字段各占一行，形式为字段名等号字段值；大整数为无 `0x` 的十六进制，计数为十进制。

| 次序 | 字段 | 含义 |
| --- | --- | --- |
| 首行 | `MPA-MONT-CKPT 1` | 标记和版本 |
| 公共 | N、B1、TORSION、SBITS | 实际模数、界限、1/12 标量倍数、总指数位数或 PRAC 描述符数量 |
| 公共 | CURVE、SIGMA、FIELD | 零基曲线索引、u64 种子、`mpn`/`ifma` 字段层标签或 `prac-<计划身份>` |
| 公共 | STATUS、BITNUM | `INFLIGHT`/`DONE`；已处理的指数位数或 PRAC 描述符数 |
| INFLIGHT | X0、Z0、X1、Z1 | ladder 相邻双点的普通域坐标。PRAC 用 X0/Z0 保存当前点，X1/Z1 为零。BITNUM=0 可作种子记录 |
| DONE | HIT；FACTOR 或 XOUT | 命中标志及真因子，或归一化末点 |
| 倒数第二行 | CHECKSUM | 16 位十六进制；覆盖此前每个字节，包括换行 |
| 最后一行 | END | 完整性结束标记 |

校验初值采用较短的 1469598103934665603。恢复要求 N/B1/TORSION/SBITS 一致，检查标记、结束行、校验和状态所需数据，上层同时核对曲线索引。标量和 SIMD 使用相同数学记录，实际批处理能否继续还取决于 lane 进度及外层 CPU 实现身份。CPU PRAC 的未完成记录仅在 FIELD 的计划身份匹配时继续，宽度变化导致身份不同时，从头执行未完成曲线。7 档 v1 与 v2 的描述符相同则共用计划身份。

来源：[记录结构](../../src/cpu/stage1/montgomery/checkpoint.h)、[写入](../../src/cpu/stage1/montgomery/checkpoint.cpp)、[读取](../../src/cpu/stage1/montgomery/checkpoint.cpp)。

### 4.4 CPU Edwards 二进制记录和完成记录

未完成记录保留 Prime95 风格 version 6 子格式，但旧批次将它作为单曲线载荷。这不代表整个 `.ckpt` 是 Prime95 存档。公共头如下；double 为当前宿主的 IEEE-754 64 位表示，整数小端。

| 偏移 | 字节数 | 字段 |
| --- | --- | --- |
| 0 | 4 | magic=`0x1725bcd9` |
| 4 | 4 | version=6 |
| 8 | 8 | k，double |
| 16、20、24 | 各 4 | b、n、c（c 为 i32） |
| 28 | 10 | stage，NUL 结尾的 `C{curve}S1` 标签 |
| 38 | 2 | padding，新写入为 0 |
| 40 | 8 | pct_complete，double |
| 48 | 4 | 内层 checksum，见下文 |
| 52 | 4 | curve；此 CPU 回调写 1，外层索引负责区分 lane |
| 56 | 8 | average_B2，写 0 |
| 64 | 4 | state=1 |
| 68 | 8 | sigma |
| 76、84 | 各 8 | B1、B2 |
| 92、96 | 各 4 | sigma_type=0、montg_stage1=0 |
| 100 | 8 | stage1_start_prime，当前回调写 2 |
| 108 | 4 | exp_buffer_size，当前指数位数 |
| 112 | 4 | bitnum，当前 CPU 乘法进度号 |
| 116 | 4 | dict_size=2^(w−2) |
| 120 | 变长 | dict_x、dict_y、e_x、e_y、e_z 五个 giant |

giant 为 u32 limb 数 m，随后 m 个低 limb 在前的 u32；当前写入零也使用至少一个零 limb。大小为 **140 + 4Σmⱼ** bytes。字典只存基点，不存整个预计算字典；累加点为普通投影 X:Y:Z，恢复时重建所需扩展坐标和字典。

内层 checksum 为模 2³² 的加法和：u32 加自身，u64 加高低两个 u32；每个 giant 加两次 limb 数和各 limb。公共头、average_B2、sigma 不计入该内层和，**外层 CRC32C 则覆盖它们**。完整实际 N 由外层 identity 绑定，不能只用子格式 k/b/n/c 标签检查余因子任务。标量和 SIMD 都使用此 codec；SIMD 恢复要求组合到同一批的 lane 进度兼容，否则该 SIMD 批可能重算。

CPU Edwards 的外层任务身份仍使用原请求窗口，部分记录的 `dict_size` 对应实际运行窗口。恢复时按部分记录固定实际窗口，以保持列号语义。若内存无法容纳该窗口，可降低 CPU 并发数，预算仍不足则保留存档并退出。

旧 CPU 曲线处理完成后，对应记录写为 `ECM_EDWARDS_DONE_V1`，依次保存 sigma、返回码、十六进制 factor，以及带双引号和转义的完整文本 save 行。返回码 0 表示无因子，1 表示真因子，3 表示构造退化。退化记录的 factor 为 0，文本行为空，恢复时重新验证该 sigma 的构造确实得到 GCD=N。记录依靠外层 CRC。发布失败或批次停止后可直接使用已完成的结果。

来源：[CPU Edwards codec](../../src/io/prime95_save.cpp)、[CPU 批次执行与完成记录](../../src/cpu/stage1/edwards/workflow.cpp)。Prime95 风格 MIDSTAGE 保留接口另见 [SAVE](SAVE.md#8-保留的二进制-midstage-接口)。

### 4.5 CUDA resident / PRAC

仅在编入实验模块并显式选择时存在，不是默认 ladder 载荷。112-byte 本机结构体头之后是 7CK/8-byte 状态数组。

| 偏移 | 类型 | 字段 |
| --- | --- | --- |
| 0 | u64 | magic=`0x31524d444d434545` |
| 8、16、24、32 | 各 u64 | b1、完整 scalar 的 hash、modulus 的 hash、计划 identity |
| 40、48、56 | 各 u64 | next、total、sigma |
| 64、72 | 各 u64 | bytes、data checksum |
| 80、84、88 | 各 u32 | version=1、algorithm（2=resident ladder，3=PRAC）、domain=1 |
| 92、96、100、104、108 | 各 u32 | bits、tpi、curves、torsion、reserved |
| 112 | bytes 字节 | 7 个大整数/曲线的设备状态，驻留 Montgomery 域 |

next/total 对 ladder 表示位进度，对 PRAC 表示素数计划位置。内层 checksum 仅为 data 的标准 FNV-1a 64，初值14695981039346656037；N/S 的 hash 按低 limb 到高 limb 的 GMP 本机 limb 字节计算，因此不构成跨 ABI 的规范数值摘要。模数、指数和计划身份通过头字段比对，外层 CRC 保护整个载荷。恢复要求版本、算法、域、N/S/计划 hash、B1、总长、BITS/TPI、曲线数及 torsion 等匹配。PRAC window 局部采样不产生完整 Stage1 save 或 checkpoint。

来源：[ResidentCheckpoint 与恢复](../../src/cuda/stage1/montgomery/prac/runtime.cu#L18)、[window 范围](../../src/cuda/stage1/montgomery/prac/prac_window.inl#L70)。

### 4.6 CUDA NTT 单批算术快照

原生 Edwards 用 `ECMNTTE1`，依次保存总列数、NAF 窗口、已处理列数、活跃曲线位图和 X/Y/Z。x-only 用 `ECMNTTS1`（批内至多 32 条真实曲线）或 `ECMNTTS2`（更多曲线），依次保存总位数、已处理位数、活跃曲线位图和阶梯的两对 X/Z。

计数和 32 位 limb 均为小端。位图每 32 条真实曲线用一个字，坐标依次按坐标面、活跃曲线及 limb 排列。恢复时使用同一 sigma 重建曲线和基点，并用快照中的模式及窗口重建标量编码和所需字典，重新核对总位数或列数。游标和点状态对应同一编码的标量前缀。后续没有算术快照的子批使用配置中的窗口。快照中的规范整数坐标允许重新选择兼容的卷积、变换和 Graph 参数。见 [NTT 快照读写](../../src/cuda/stage1/ntt/workflow.cpp#L77)。

### 4.7 NTT 拆批任务载荷

CUDA NTT 的队列任务按工作行的请求量拆批。直接任务超过配置上限或单批预算时也进入拆批调度。恢复时按检查点中的单批或拆批格式继续。调整 `ntt_max_batch` 后，已保存的批次按原宽度完成，后续新批按当前配置和预算选型。尾批默认运行剩余曲线。启用 `ntt_pad_batch` 时，资源和 sigma 范围允许就用新曲线补齐尾批，最多增加本批所选批量减一条。新增曲线与同批其他曲线共用恢复游标，各自保存结果。新分配批次显存不足且尚无算术快照时，调度器可缩小批量后重试；恢复存档中的批次保持原宽度，仍须满足该批次所需资源。[生产批量规则](../usage/STAGE1.md#任务曲线数与设备批量) · [拆批入口](../../src/common/stage1/task.cpp) · [调度与重试](../../src/common/stage1/ntt/batches.cpp)

所有子批使用同一个标准命名的 `.ckpt` 及其轮转备份。例如 Edwards M4423、B1=1024 使用 `.e_s1_m4423_1024.ckpt`。下表是 V2 记录 0 的逻辑格式。V3 记录 0 保存头和 native，完成结果分给各曲线。读取时还原同样的逻辑字节序列交给原校验器。

| 偏移 | 字节数 | 字段 | 内容 |
| --- | ---: | --- | --- |
| 0 | 10 | magic | ASCII `NTT-TASK-1`，无 NUL |
| 10 | 8 | first sigma | 整个任务的起始 sigma |
| 18 | 4 | preferred | 调度选出的目标批量 |
| 22 | 4 | curves | 当前子批的真实曲线数，包含已分配的补齐曲线 |
| 26 | 4 | capacity | 新写入等于 curves。旧档中若更大，恢复只采用原有真实曲线范围 |
| 30 | 4 | completed | 已处理的曲线槽位数（含构造退化），也是当前子批的零基起点 |
| 34 | 8 | native bytes | 当前子批算术快照的字节数 |
| 42 | native bytes | native | 上节的单批算术快照。长度为 0 时该子批从头启动 |
| 42 + native bytes | 变长 | completed results | 按任务顺序存放的已完成结果 |

每条完成记录为 1 字节结果类型、u32 数值长度及相应的无符号小端整数。类型 1 保存真因子及两个 u32 长度前缀的十六进制端点字符串（旧 TASK-1 无端点），类型 2 保存归一化 Stage2 点（Edwards 保存其对应的 Montgomery 坐标 `u`），类型 3 表示算术完成但无可交接点，类型 4 表示 Edwards 构造退化。类型 3 和 4 的数值长度均为 0，类型 4 在恢复时以同一 sigma 重新验证 GCD=N。子批启动前先落盘批次范围和容量，周期写入或正常停止再补入仅含活跃曲线的算术快照。子批验证成功后，一次事务同时提交完成记录并清空当前快照，将 `curves`、`capacity` 和 `native bytes` 置零。下一个子批据此领取新的 sigma 区间。见 [任务载荷编码和验证](../../src/common/stage1/ntt/batches.cpp#L18)、[写入及提交子批](../../src/common/stage1/ntt/batches.cpp#L155)。

任务身份不包含请求量，允许恢复前调整同一 worktodo 行的曲线数。例如已完成 128 条且当前批为 32 条，将请求量改为 100 后仍先恢复并完成当前批，再以实际完成的 160 条发布；改为 600 时则从 160 条起继续规划。若没有当前批且完成前缀已达到新上限，直接发布。启用尾批补齐后额外完成的真实曲线同样保留。发布的 `finished` 和 Stage2 交接范围由实际写入 `.save` 的记录数确定。调整不改变载荷布局或已有曲线的 σ。

#### 示例：每批 32 条，第五批运行中停止

假设前四批已完成，GPU 正在处理任务的第 129–160 条曲线。主文件记录 `completed=128`、`preferred=32`、`curves=32`、`capacity=32`，并保存前 128 条的完成记录。当前批的 sigma 为 `first sigma + 128` 至 `first sigma + 159`。

1. **正常停止。** GPU 到达下一个已同步的检查点边界后，回读当前批活跃曲线的坐标和共同游标，再将快照提交到主文件。例如 Edwards NAF 已安全执行 256 列，快照就记下 `cursor=256`。即使 `checkpoint_interval_seconds=0`，正常停止仍会请求这次写入。如果第五批已经完成验证，则持久化为 `completed=160` 的批间状态。见 [GPU 同步边界](../../src/cuda/stage1/ntt/ladder.cu#L1168)、[停止与周期写入](../../src/cuda/stage1/ntt/workflow.cpp#L552)。
2. **恢复。** 读取并验证有效代，直接采用前 128 条的已完成结果。第 129–160 条沿用保存的批次范围，从第 257 列继续。自动后端规则改动时，匹配的检查点仍可使任务回到原 NTT 路径。如果强制终止，只能使用最后一次成功发布且仍有效的检查点。该代若只有第五批的范围，第五批从头执行，前 128 条仍可直接恢复。见 [自动后端恢复](../../src/application/stage1/normalize.cpp#L716)。
3. **批次发布。** 每个已完成子批的因子按单曲线发布。启用 ECM-ELF 分批交接时，已持久化的子批可以先追加 `.save` 并投递 PART。共享断点记录已处理的曲线数和队列责任，恢复时从该位置继续发布。整条任务完成后才发布 Stage1 的 NF 汇总和最终 `ECMSTAGE2` 行。队列提交完成回执后清理 Stage1 检查点和轮转备份。 [Stage1 结果发布](../../src/common/stage1/task.cpp) [队列回执与清理](../../src/application/stage1/queue.cpp)

恢复时外层或任务载荷损坏可按轮转顺序尝试备份。任务载荷已接受、但嵌套快照未通过算术后端检查时，当前实现报错并保留文件。见 [嵌套 Context](../../src/io/stage1_checkpoint.cpp#L695)。

## 6. 仍可读取的兼容格式

| 来源 | 读取条件与处理 |
| --- | --- |
| 外层 `ECM_STAGE1_BATCH_V1` | 文本头、完整 identity、曲线数，随后各行 sigma/载荷长度及原始载荷；尾部十进制 CHECKSUM。按实际长度读取，载荷可为二进制；FNV 初值为较短的 1469598103934665603。下次写入改用 V3 |
| GPU Edwards `ECM_GPU_EDWARDS_BINARY_V1` | 文本完整 N、完整指数、B1/count/done，随后各曲线 sigma、hit、factor 和9个状态值；尾部十进制 FNV。默认恢复 binary，不将位号解释为 NAF 列 |
| GPU Edwards `ECM_GPU_EDWARDS_NAF_V2` | 同上，在标记后增加 window、doubling；完整指数为十六进制文本。读取时检查精确指数和状态，下一次写入 V3 |
| 独立 CUDA V5 `.ecm_ckpt_<bits>_<N首8hex>_<N尾8hex>.dat` | 仅 CUDA/CGBN 默认 ladder 路径在新批次没有算术载荷时尝试；短 N 的名称可能省略末尾片段。检查长度、原校验、布局/参数、进度、sigma 范围，并逐 lane 检查完整 N；V4 及更早不导入 |
| 独立 Edwards `ed_<旧模式>.save.gpu.ckpt` | 没有当前非空载荷时，尝试默认旧模式及当前 pattern 对应名称和备份；完整恢复验证后转入 V3，保留原文件 |
| 独立 CPU codec 文件 | codec 保留单文件读写能力；正常驱动只读批次记录，不承诺扫描并自动收集旧的每曲线散文件 |

外层 V1 的载荷长度行后、以及每个载荷后各有一个换行；尾校验覆盖尾行前的全部字节。GPU Edwards 旧文本的 FNV 使用标准初值 14695981039346656037。两类文本协议不能仅凭都有 CHECKSUM 就共用同一个校验函数。

原始独立 GPU 来源只读保留。若内部 JSONL 已记录其全部 sigma 完成，则跳过该独立旧档的自动导入。当前非空算术载荷优先，不用独立旧档覆盖它。

来源：[V1 外层读取](../../src/io/stage1_checkpoint.cpp)、[CUDA V5 导入](../../src/cuda/stage1/montgomery/checkpoint.cpp)、[Edwards 旧格式读取](../../src/cuda/stage1/edwards/checkpoint.cpp)、[独立 Edwards 导入](../../src/cuda/stage1/edwards/workflow.cpp)。
