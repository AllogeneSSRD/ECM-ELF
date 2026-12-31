# P−1 Stage 2（GWNUM / Polymult）接入开发规划草稿

> 本文档为开发期规划草稿，用于梳理在现有 ECM-ELF 框架中原生接入 CPU P−1 Stage 2 的整体技术方案、Prime95 双向存档互通协议、模块边界与分阶段 TODO 流程。参考基线为本地 [Prime95 最新源码](../../.refactor/prime95/ecm.cpp) 与当前仓库链接的 [GWNUM / polymult 头文件](../../.refactor/p95v3106b01.source/gwnum/polymult.h)。

## 1. 核心结论与总体路线

**结论**：在现有 `gwnum.dll` 侧车（`gwpoly`）中新增专用的 **RLP-Chirp 多项式多点求值引擎（对标 Prime95 `PM1_STAGE2_POLYMULT`）**，将 `src/io/pm1_saves.*` 升级为完整的 **Prime95 v8 全状态双向读写器**，并**统一使用标准 `Pminus1=` 任务行**同时承载两阶段工作流：配置 `handoff_mode_pm1 = ecm-elf` 时，GPU Stage 1 完成后向 ECM-ELF Stage 2 投递 `Pminus1=`，同时允许 CPU Worker 读取 Stage 1 存档继续完成 P−1 Stage 2。首期**不支持自动 B2 模式**（须提供显式 `B2 > B1` 或非零 `b2_ratio`）。

核心设计取舍如下：

1. **复用已有 `gwnum64.lib` + `polymult64.lib`，不引入新第三方依赖**：经核查，仓库当前链接的 `polymult.h` 已完整提供 `POLYMULT_INVEC1_MONIC_RLP`、`POLYMULT_CIRCULAR`、`POLYMULT_PRE_COMPRESS`、`POLYMULT_NO_UNFFT`、`polymult_preprocess`、`poly_unfft_fft_coefficients`、`polymult_mem_required`、`polymult_safety_margin` 及 `gwnum` 的 `gwsquare2(GWMUL_ADDINCONST)` / `gwmulsub4`，无需升级或更换库即可直接实现 Prime95 同级算法。
2. **专用 RLP-Chirp 引擎，不强塞进 ECM 的 F/G 积树**：ECM `gwpoly`（`src/cpu/stage2/gwpoly.cpp`）做的是无差分结构的 F/G 树 + Newton 逆 + 缩放余数树；而 P−1 在乘法群上具有二阶有限差分结构，只需建一次 RLP 积树 $f(X)$（存储减半），通过 Chirp 缩放 + **单次循环卷积** 批量求值，速度和内存效率远高于 ECM 积树模型。
3. **主路径仅做 `polymult`，不移植 Prime95 复杂的 `pairmap` 配对器**：Prime95 自身注释已明确 `polymult` 使大型 pairing 失去意义（可用缓冲 $\ge 150$ 个 `gwnum` 即切 `polymult`）；极低内存兜底只在后续里程碑按需评估轻量无图 Lucas BSGS，但**读取端完整兼容 Prime95 遗留的 pairing 断点存档**并无缝转为 `polymult` 续算。
4. **原生 Prime95 v8 双向互通**：Stage 1 终点、Stage 2 中途断点（`PM1_STATE_STAGE2`）、GCD 前断点（`PM1_STATE_GCD`）与 Stage 2 完成态（`PM1_STATE_DONE`）全部采用 Prime95 v8 二进制格式。用户可随时在 ECM-ELF 与 Prime95 之间双向复制 `m…` 存档无缝接力，不丢失已算进度。
5. **不破坏现有 ECM / EDS ABI 与架构边界**：在 `gwnum.dll` 新增独立的 `ecm_gw_pm1_*_v1` 导出族；所有纯数学规划与存档 I/O 保留在 `src/common/` 与 `src/io/`，业务编排留在 `src/application/stage2/`。

---

## 2. 现有框架盘点与接入痛点

| 层级 | 现有实现位置 | 现状 | 接入 P−1 Stage 2 的缺口 |
| --- | --- | --- | --- |
| Stage 1 P−1 计算 | [pm1_workflow.cpp](../../src/application/stage1/pm1_workflow.cpp)、[stage1/queue.cpp](../../src/application/stage1/queue.cpp) | CUDA/OpenCL NTT 仅执行梅森数 $M_p$ Stage 1；支持 GpuOwl 断点、B1 增量扩展、写 Prime95 v8 `DONE` 档并投递 `worktodo.add` | `handoff_mode_pm1` 仅有 `off \| prime95`，无法向本地/同队列 ECM-ELF Stage 2 Worker 交接 |
| P−1 存档读写 | [pm1_saves.h](../../src/io/pm1_saves.h)、[pm1_saves.cpp](../../src/io/pm1_saves.cpp) | 仅支持读 `MIDSTAGE(2)`/`DONE(5)` 的 `b1` 与 `residue`；仅写 `DONE(5)`（强制 `C_done=B_done`） | 未解析/保存 `C_done`、`invx`、`gg`、`STAGE2(3)`、`GCD(4)`、`required_missing`、pairing 断点、`.bu` 备份回退与 `MOREINFOJSONDATA` 透传 |
| 队列阶段分类 | [worktodo_selection.h](../../src/io/worktodo_selection.h)、[worktodo.cpp](../../src/io/worktodo.cpp) | `Pminus1=` 一律归为 `WorktodoStage::Stage1` | CPU Worker 遇到 `Pminus1=` 会直接报错 `Pminus1 requires ecm_cuda`；跨机复制 `worktodo.add` 无法被 Stage 2 Worker 消费 |
| CPU Stage 2 侧车 | [gwpoly.h](../../src/cpu/stage2/gwpoly.h)、[gwpoly.cpp](../../src/cpu/stage2/gwpoly.cpp)、[gwpoly_plugin.cpp](../../src/cpu/stage2/gwpoly_plugin.cpp) | 已封装 `gwnum` 初始化、ISA 掩码、`-tune gwnum` FFT 布局、`polymult` 核策略与 FMA3 L2/L3 缓存修复 | 仅暴露 ECM `gwpoly` 与 `eds-gw` 接口，尚无 P−1 规划/执行入口 |
| 结果与 PrimeNet | [results.h](../../include/ecm/io/results.h)、[results.cpp](../../src/io/results.cpp) | 仅格式化 `"worktype":"ECM"` 提交 JSON | 缺少 `"worktype":"P-1"` 的 NF/F JSON 模板及 Prime95 `SEC5` 校验码 |
| 概率计算 | [probability_planner.cpp](../../src/gui/shared/probability_planner.cpp) | 已在 GUI 共享层实现对齐 Prime95 `pm1prob.c` 的 `calculate_pm1` | 如需支持 `B2=0` 自动选最优 $B_2$，可将纯数学核抽至 `src/common/` 供 Stage 2 规划复用 |

---

## 3. 核心算法方案：RLP-Chirp Polymult（参考 Prime95）

算法直接对标 Montgomery–Silverman (1990)、Montgomery–Kruppa (2008) 与 [Prime95 `ecm.cpp` L15360–L16050](../../.refactor/prime95/ecm.cpp#L15360-L16050)，并叠加 ECM-ELF 已验证的 CPU 底层优化。

### 3.1 数学流程总览

给定模数 $M_p = 2^p - 1$（及剔除已知因子后的余因子 $T = M_p / \prod f_i$）、Stage 1 终点余数 $x \equiv 3^{E(B_1)} \pmod{M_p}$、目标区间 $[C_{\text{start}}, B_2]$：

1. **模逆与初始化（Midstage）**
   - 若尚未持有 `invx`，使用 GMP `mpz_gcdext` 计算 $x^{-1}$：
     - 优先对 $M_p$ 求逆（保证对一切 $q \mid M_p$ 均有 $x \cdot x^{-1} \equiv 1 \pmod q$，且 `invx_binary` 与 Prime95 100% 兼容）；
     - 若 $\gcd(x, M_p) > 1$：先计算 $g = \gcd(x, T)$，若 $1 < g < T$ 则直接命中真因子；若 $g = 1$（仅与某个已知因子不互素），则改为对 $T$ 求逆继续（此时不向 Prime95 写依赖全模数逆元的兼容中间态，或经 CRT 修正为 $\bmod M_p$ 可逆代表元）。
   - 若尚未初始化累加器 `gg`：检查 $\gcd(x - 1, T)$（支持类似 Prime95 `Stage1GCD=-1` 的延后开关），未命中则令 $gg \leftarrow x - 1 \pmod{M_p}$。
   - 计算 $V_1 = x + x^{-1} \pmod{M_p}$，并在 `gwhandle` 上设置 `gwsetaddin(&gw, -2)` 供后续 Lucas 运算使用：
     - `luc_dbl(s, d)`: `gwsquare2(h, s, d, GWMUL_FFT_S1 | GWMUL_ADDINCONST | GWMUL_STARTNEXTFFT)`，即 $V_{2k} = V_k^2 - 2$；
     - `luc_add(s1, s2, diff, d)`: `gwmulsub4(h, s1, s2, diff, d, GWMUL_FFT_S12 | GWMUL_STARTNEXTFFT)`，即 $V_{a+b} = V_a V_b - V_{a-b}$。

2. **参数 $D$ 选择、小素数重定位与多档 FFT 长度寻优**
   - 候选 $D$ 严格采用 Prime95 的 `poly_D_data` 表（满足 $6 \mid D,\; D \equiv 2 \pmod 4$，从 $D=30, m=4$ 覆盖到 $D=164{,}894{,}730, m=14{,}100{,}480$，共 88 档），记 $m = \text{numrels} = \varphi(D)/2$，$q_{\min} = \text{first\_missing\_prime}(D)$。
   - **重定位（Relocation）与续算约束**：
     - $B_{2,\text{end}} = \lceil B_2 / D \rceil \cdot D$；
     - 若非续算分段且无 `gap_end` 限制，可将起点上推至 $B_{2,\text{start}} = \lfloor \max(C_{\text{start}}, \lfloor B_{2,\text{end}} / q_{\min} \rfloor) / D \rfloor \cdot D$，令 $[C_{\text{start}}, B_{2,\text{start}}]$ 内的小素数 $p$ 经 $q_{\min}\cdot p$ 在主循环中自动覆盖；
     - **关键不变式**：一旦在 $B_{2,\text{start}} > C_{\text{done}}$ 的计划下写出中途断点，必须记录 `required_missing = q_min`；后续任何重规划都必须跳过满足 $D \bmod \text{required\_missing} == 0$ 的候选 $D$，防止被移位的小素数漏检。
   - **内存与多项式尺寸二分**：
     - 设当前 FFT 长度下可用 `gwnum` 槽数为 $N_{\text{vals}}$（扣除 `x_binary`/`invx_binary`/`gg_binary` 与 3 个工作标量 `diff1, r^2, gg`）；
     - 固定 `poly1_size = m`，在 $[2m,\; \text{max\_safe\_poly2\_size}]$ 区间二分最大 `poly2_size`，满足：
       $$m + \text{poly2\_size} + \left\lfloor \frac{\text{polymult\_mem\_required}(m, \text{poly2\_size}) - \Delta_{\text{compress}}}{\text{array\_gwnum\_size}} + 0.5 \right\rfloor \le N_{\text{vals}}$$
       其中 $\Delta_{\text{compress}}$ 计入 `polymult_preprocess(..., POLYMULT_PRE_COMPRESS)` 约 14% 压缩收益；同时受 `gw_passes_safety_margin(polymult_safety_margin(2m, \text{poly2\_size}))` 安全余量硬约束；
     - 单次循环卷积求值点数 $\text{num\_points} = \text{poly2\_size} - 2m$（需 $\ge 1$），总节数向上取整为 `num_points` 的整数倍（免费延长有效 $B_2$，并在 `gap_end == 0` 时迭代收紧 `B2_start`）。
   - **多档 FFT 长度搜索**（对齐 Prime95 `replan`）：
     - 最小合法 FFT 长度的 `EXTRA_BITS` 往往偏紧，会导致 `max_safe_poly2_size` 被安全余量截断；
     - 向上探测若干档更大 FFT 长度（结合 `-tune gwnum` 已调优的最优 `fft_layouts`），综合 `polymult` 代价与变换代价选总耗时最低的一档（连续 2 次变差即停止）。

3. **步骤 A：构造首一 RLP 积树 $f(X)$（`poly1`）**
   - 仅需生成 $u \in [1, D/4]$ 且 $\gcd(u, D/2) = 1$ 的全部 $V_{2u}$：沿 $1, 5 \pmod 6$ 步进用 `luc_add(..., V_6)` 生成奇数 $i$，凡 $\gcd(i, D)=1$ 再连续 `luc_dbl` 乘 2 的幂直至 $i\cdot 2^k \le D/4$，恰好填满 $m$ 项。
   - 平衡二叉树原地归并：每层配对调用
     `polymult(&pm, &poly1[i*sz], sz, &poly1[(i+1)*sz], sz2, &poly1[i*sz], sz+sz2, MONIC_RLP | NO_UNFFT | (sz==1 ? NEGATE : 0))`，
     每层末尾调用一次 `poly_unfft_fft_coefficients(&pm, poly1, m)` 保持所有核心满载。

4. **步骤 B：Chirp 预缩放与压缩转置**
   - 计算 $r = x^{D/2}$、$r^2 = x^D$、$r^{-1} = (x^{-1})^{D/2}$、$r^{-2}$ 与首项补偿因子 $r^{m^2}$；
   - 按二阶差分顺序将 `poly1[j]` 乘以 $r^{m^2 - j^2}$（$j = 0 \dots m-1$），使缩放后的 $f$ 仍保持首一 RLP；
   - 调用 `polymult_preprocess(&pm, poly1, m, poly2_size, outpoly_size, POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR | POLYMULT_PRE_COMPRESS)` 并释放原 `poly1`，将内存占用压至最低。

5. **步骤 C：巨步主循环（`poly2` 差分 + 循环卷积 + `gg` 归约）**
   - 设 $e = x^{B_{2,\text{start}} + D/2} = r^{(B_{2,\text{start}} + D/2)/(D/2)}$，初始一阶差分 $\text{diff}_1 = e \cdot r^{-(2m-1)}$；
   - 若从断点恢复（`Dsection > 0`），直接把有效起点推进到 $B_{2,\text{start}} + \text{Dsection}\cdot D$ 重算该处 $e$ 与 $\text{diff}_1$（仅需一次 $O(\log B_2)$ 模幂，**无需**把几 GiB 的 `poly2` 存盘！）；
   - 每轮循环：
     1. **补算 `poly2` 新系数**（首轮 `poly2_size - H - 1` 个，后续每轮仅 `num_points` 个）：
        - 支持两种并发模式并自动选型：大 FFT 时由主线程驱动多线程 `gwnum`（保 L3 缓存）；中小 FFT 时由 $H$ 个 helper 线程按步长 $H$ 并行推进（预计算 $r^{2H}$ 与 $r^{2H^2}$）。
     2. **单次循环卷积**：`outpoly_size = polymult_fft_size(poly2_size)`，仅把 `outpoly[2m .. 2m + num_points - 1]` 指向 `poly2[2m ..]`（其余槽位为 `NULL`，`polymult` 自动跳过不写），执行
        `polymult(&pm, poly1, m, poly2, poly2_size, outpoly, outpoly_size, POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR | POLYMULT_NO_UNFFT)`。
     3. **并发归约到 `gg`**：各 helper 线程先按 `polymult_must_unfft` 执行 `gwunfft2`，乘入线程私有 `accumulators[t]`，最后由主线程将各 `accumulators[t]` 乘入全局 `gg`。
     4. **检查舍入误差、推进 `Dsection += num_points`、响应停止/定时存盘**。
     5. **旋转复用指针**：把未被覆写的 `poly2[0 .. 2m-1]` 移至高端，把已消费完毕的 `num_points` 个槽位移回低端供下一轮覆写，**零内存重新分配**。

6. **步骤 D：释放内存与末尾 GMP GCD**
   - 主循环结束后先更新 `C_done = B2_start + Dsection * D`，把 `gg` 转为规范小端二进制并释放 `poly1`、`poly2`、`pmhandle` 与 `gwnum` 缓存；
   - 可在进入长耗时大数 GCD 前写入 `PM1_STATE_GCD` 断点（对 $M_{50\text{M}+}$ 尤为有价值）；
   - 在目标余因子 $T$ 上执行 `mpz_gcd(g, gg, T)`：
     - $g = 1$：无因子（`NF`）；
     - $1 < g < T$：验证 $g \mid T$ 后上报真因子（`F`）；
     - $g = T$：记为 `gcd=target`（全因子同时命中或退化；后续可选支持对小区间回退定位真因子）。
   - 写回最终 `PM1_STATE_DONE`（`B_done = B1, C_done = actual_B2`，保留完整 `x`）。

### 3.2 ECM-ELF 专属优化叠加

- **FMA3 / AVX2 缓存阈值修正**：复用 `0.108.1` 在 `eds_gw_core.inc` 验证通过的 `polymult_default_tuning` L2/L3 字节/double 单位修正与多线程 `mt_ffts_end = UINT64_MAX`（EPYC 7R32 上 `polymult` 提速 **3.48×**）；
- **复用 `-tune gwnum` 与 `-tune cpu_polymult` 档案**：自动应用已测得的最优 `fft_layouts` 与 `strided_writes_end` / `shared_fft` 策略；
- **动态空闲内存护栏**：启动规划前结合 `stage2_cpu_memory_mib` 与宿主机可用物理内存（`src/platform/host_memory.h`）自动封顶，避免像原版那样触发 OS 抖动后靠 `pct_mem_to_use *= 0.99` 反复重规划。

---

## 4. Stage 1 存档读写与 Prime95 双向互通格式规范

本节逐字节对齐 [Prime95 `commonc.c` L4605–L5050](../../.refactor/prime95/commonc.c#L4605-L5050) 与 [`ecm.cpp` L12544–L13150](../../.refactor/prime95/ecm.cpp#L12544-L13150)。

### 4.1 文件命名与备份轮转

- **主文件名**：继续复用 `ecm_pm1::prime95_name(p)`：
  - $p < 10^7$：`m` + 7 位零填充（如 `m0033013`、`m0400381`）
  - $10^7 \le p < 3.5\times 10^7$：`m` + `A..Y` + 后 6 位
  - $3.5\times 10^7 \le p < 6.1\times 10^7$：`m` + 第 1 位 + 字母 + 后 5 位
  - $6.1\times 10^7 \le p < 8\times 10^7$：`m` + 前 2 位 + 字母 + 后 4 位
  - $p \ge 8\times 10^7$：`m` + 十进制 `p`
  - 兼容读取历史上部分工具写出的无字母 `m<p>` 别名（仅作读兜底，写出始终使用 Prime95 标准名）。
- **备份文件（`.bu`, `.bu2`, …）**：
  - 读取主文件校验失败或不存在时，按 Prime95 顺序回退尝试 `<name>.bu`、`<name>.bu2`；
  - 写入新检查点时，先原子写 `<name>.tmp`，再按配置将旧主文件轮转为 `<name>.bu` 后原子替换主文件（受 `ecm_io::FileLock` 保护，绝不产生半截文件）。

### 4.2 二进制布局与校验和精确规则

#### 通用头（固定 52 字节，不计入 `checksum`）

| 偏移 | 长度 | 类型 | 说明 |
| --- | --- | --- | --- |
| `0x00` | 4 | `uint32` | 魔数 `0x317a394b`（`PM1_MAGICNUM`） |
| `0x04` | 4 | `uint32` | 版本号：读支持 `7` / `8`（v4–v6 给出明确升级/不兼容诊断）；写恒为 `8` |
| `0x08` | 8 | `double` | `k`（IEEE-754，`1.0` = `0x3ff0000000000000`） |
| `0x10` | 4 | `uint32` | `b`（梅森数为 `2`） |
| `0x14` | 4 | `uint32` | `n`（指数 `p`） |
| `0x18` | 4 | `int32` | `c`（梅森数为 `-1`） |
| `0x1C` | 10 | `char[10]` | `stage` ASCII 字符串，以 `\0` 补齐（`"S1"` / `"S2"` / `"S5"`） |
| `0x26` | 2 | `uint8[2]` | 填充 `0x00, 0x00` |
| `0x28` | 8 | `double` | `pct_complete`（`[0.0, 1.0]`） |
| `0x30` | 4 | `uint32` | `checksum`（从 `0x34` 到 footer 之前的全部 body 校验和） |

#### 校验和与 `giant` 编码规则（关键细节）

- 普通标量（`uint32`、`int32`、`uint64`）按小端 32-bit 字逐个累加进 `uint32 sum`（`uint64` 拆成低 32 位 + 高 32 位相加）；字节数组（如 pairing 的 `relp_sets` / `pairmap`）按 Prime95 `read_array`/`write_array` 规则逐字节或逐字累加（需在 M0 逐行核对 `commonc.c` 的 `read_array` 校验和实现）。
- **`giant` 双重计长规则**：每个 `giant` 编码为 `uint32 used`（非零最高字长度，无前导零）+ `used` 个小端 `uint32` 字；Prime95 在 `read_giant`/`write_giant` 中会把 `used` **累加两次**（一次在 `write_long(used, &sum)`，一次在 `*sum += used`），再加上全部 `used` 个字的值。

#### Body 全状态矩阵

| `state` 值 | 常量名 | ECM-ELF 读 | ECM-ELF 写 | 状态专属字段（紧随 `state` 后） | 尾部大整数序列 |
| --- | --- | --- | --- | --- | --- |
| `0` | `PM1_STATE_STAGE0` | 识别并拒绝入 S2 | 不写（S1 用 OWL） | `interim_B(u64)`, `max_stage0_prime(u64)`, `stage0_bitnum(u64)` | `have_x`, `x` |
| `1` | `PM1_STATE_STAGE1` | 识别并拒绝入 S2 | 不写（S1 用 ext） | `B_done(u64)`, `interim_B(u64)`, `stage1_prime(u64)` | `have_x`, `x` |
| `2` | `PM1_STATE_MIDSTAGE` | **完整支持** | **完整支持** | `B_done(u64)`, `C_done(u64)` | `have_x`, `x`, `invx`, `have_gg`, `[gg]` |
| `3` | `PM1_STATE_STAGE2` (`POLYMULT=1`) | **完整支持** | **完整支持** | `B_done(u64)`, `C_done(u64)`, `interim_C(u64)`, `stage2_type(u32=1)`, `D(i32)`, `numrels(i32)`, `B2_start(u64)`, `numDsections(u64)`, `Dsection(u64)`, `first_relocatable(u64)`, `last_relocatable(u64)`, `required_missing(i32, v8)` | `have_x`, `[x]`, `invx`, `have_gg`, `[gg]` |
| `3` | `PM1_STATE_STAGE2` (`PAIRING=0`) | **兼容读取并转 polymult** | 不写 | 同上公共段 + `stage2_numvals(i32)`, `totrels(i32)`, `max_pairmap_Dsections(u64)`, `relp(i32)`, `relp_sets[32](i16)`, `pairmap_size(u64)`, `pairmap[pairmap_size]` | `have_x`, `[x]`, `invx`, `have_gg`, `[gg]` |
| `4` | `PM1_STATE_GCD` | **完整支持** | **完整支持** | `B_done(u64)`, `C_done(u64)` | `have_x`, `[x]`, `have_gg`, `[gg]` |
| `5` | `PM1_STATE_DONE` | **完整支持** | **完整支持** | `B_done(u64)`, `C_done(u64)` | `have_x=1`, `x` |

#### 可选尾部 Footer（`MOREINFOJSONDATA`，不计入 `checksum`）

- 布局：`char[16] "MOREINFOJSONDATA"` + `uint32 chunk_size`（`>= 8` 且 `<= 508`）+ `uint32 version (=1)` + `uint32 crc32` + `char[chunk_size - 8]` JSON 文本。
- 规则：读取时保留原始 `more_info_json` 字符串；写出任何新状态时若原存档带有 footer，原样写回，防止丢失第三方/PrimeNet 元数据。

### 4.3 双向续算状态转换与防退化规则

| 场景 | 输入存档状态 | 执行动作 | 输出存档状态 |
| --- | --- | --- | --- |
| Stage 1 完成交接 | `DONE(B1, C_done=B1)` | 计算 `invx`、初始化 `gg=x-1`，进入 `polymult` | 中途写 `STAGE2`；结束写 `DONE(B1, B2_act)` |
| ECM-ELF 接 Prime95 中途断点 | `MIDSTAGE` / `STAGE2(poly)` | 读取 `x, invx, gg, Dsection, required_missing`；若计划参数兼容直接续跑 `Dsection`，若内存变化则按 `C_done = B2_start + Dsection*D` 与 `required_missing` 重规划 | 定时/停止写 `STAGE2`；结束写 `DONE(B1, B2_act)` |
| ECM-ELF 接 Prime95 pairing 断点 | `STAGE2(pairing)` | 丢弃 `pairmap`，按 Prime95 规则折算已确认 `C_done = B2_start + max(0, Dsection - max_relp_set)*D` 与 `first_relocatable`，无缝切换 `polymult` | 写 `STAGE2(poly)` → `DONE` |
| Prime95 接 ECM-ELF 中途断点 | ECM-ELF 写出的 v8 `STAGE2(poly)` | Prime95 `pm1_restore` 验证 checksum、`D ∈ poly_D_data`、`required_missing` 后直接恢复 `Dsection` 与 `gg` | Prime95 正常完成并上报 |
| 增量提高 $B_2$ | `DONE(B1, C_done=B2_old)` 且请求 `B2 > B2_old` | 从 `first_C_start = B2_old` 起只跑 $[B_{2,\text{old}}, B_2]$ | 更新为 `DONE(B1, B2_act)` |
| 增量提高 $B_1$（回到 Stage 1） | `DONE(B1_old, C_done)` 且请求 `B1 > B1_old` | Stage 1 已有扩展路径读取 `x` 推进至 `B1`；写出新 `DONE(B1, C_done=B1)`（重置已覆写旧 $B_2$ 标记，因底数 $x$ 已变） | `DONE(B1, B1)` |
| 请求下界已被覆盖 | `DONE(B1, C_done >= B2)` | 不重算，直接记录已完成并推进队列 | 原存档不变 |

---

## 5. 框架集成：队列、交接、配置、CLI 与 GUI

### 5.1 统一 `Pminus1=` 两阶段队列与交接协议（已确认方案）

不引入新的 `PM1STAGE2=` 任务行前缀，全流程统一使用标准 Prime95 语法 `Pminus1=` 同时处理两阶段：

1. **配置项 `handoff_mode_pm1` 扩展**：
   - 合法值由 `[off | prime95]` 扩展为 `[off | prime95 | ecm-elf]`（默认仍为 `prime95` 保持向后兼容）。
   - 当 `handoff_mode_pm1 = "ecm-elf"`：
     - **GPU Stage 1 侧**：完成 Stage 1 并写出 Prime95 v8 `m…` 存档（落盘在 `<root>/pm1/M<p>-B1-<B1>/m…`，若配置了同步目录则同步写入）后，若未命中真因子（或启用 `stage2_after_factored`），向 ECM-ELF 本地 Stage 2 接收端（复用现有 ECM 同队列目标 Worker 选择规则或接收队列）追加同一条规范化的 **`Pminus1=`** 任务行（若输入 `B2=0` 且 `b2_ratio>0`，先展开为显式 `B1 * b2_ratio`）。
     - **CPU Worker 侧**：当 `handoff_mode_pm1 = "ecm-elf"` 时，允许 CPU Worker（`target = cpu` 或 `ecm stage2`）领取并继续处理 `Pminus1=` 任务，自动查找已有 Stage 1 存档并执行 P−1 Stage 2，不再报 `Pminus1 requires ecm_cuda`。
     - **无自动 B2 模式**：首期不支持 `B2 = 0` 自动选界；若任务行 `B2 == 0` 且有效 `b2_ratio == 0`（或最终目标 `B2 <= B_done`），Stage 2 明确报错并保留原任务行。
2. **Stage 1 / Stage 2 存档目录发现优先级（已确认）**：
   自动查找指定指数 $p$ 的 Prime95 兼容 `m…` 存档（含标准 `prime95_name(p)`、兼容旧别名 `m<p>` 及 `.bu`/`.bu2` 备份回退）时，严格按以下优先级顺序：
   1. 命令行显式 `--pm1-save <path>`（仅直跑模式）；
   2. **优先 `<root>/pm1/M{p}-B1-{*}` 中 `B1` 最大处**：扫描 `<root>/pm1/` 下全部 `M<p>-B1-<bound>` 子目录，按 `bound` 从大到小遍历，优先取最高 `B1` 目录中的有效 Prime95 存档（若最高目录损坏或仅有未完成 S1 断点则记录警告并降序回退）；
   3. **其次根目录或 `<root>/pm1/` 根下**：允许直接从配置/工作根目录（`ecm.toml` 所在目录 / `saves` 根目录）或 `<root>/pm1/` 目录下读取兼容 Prime95 的 `m**` 风格存档（若配置了 `p95_sync_dir` 也作为兼容回退位点）。
   - 校验规则：若发现的最高有效存档 `B_done < task.b1`，明确报错提示需先通过 Stage 1 扩展至 `task.b1`，保留原任务行不损坏存档；若 `B_done > task.b1`，对齐 Prime95 规则沿用存档中更高的 `B_done` 并记录日志；运行中的断点更新与最终完成态就地原子写回选中的存档路径（带 `.bu` 备份轮转）。
3. **跨进程并发安全**：
   - 使用 `ecm_io::ExclusiveLease`（按 `pm1-s2-<p>` 命名）加锁，防止同一台机器上多个 Worker 同时修改同一个 `m…` 存档。

### 5.2 CLI 与配置项设计

- **独立直跑 / 调试 CLI**（扩展 `ecm stage2`）：
  - `ecm stage2 --pm1-save <path/to/m...> --b2 <B2> [--b2-start <B2_start>] [--known <f1,f2>] [--threads N] [--memory-mib M] [--d D] [--dry-run] [--gw-check]`
  - 保留原有 `--config`、`--worker`、`--worktodo`、`--stage2-stop-handle`、`--once` 全部选项；
  - `--dry-run` / `--plan-only` 只做 FFT 长度与 `(D, poly1_size, poly2_size, outpoly_size, B2_start, numDsections, 预计内存)` 规划并输出，不分配大数组。
- **配置项最小化原则**（在 `config/ecm_options.json` 维护并经生成器同步）：
  - 直接复用：`stage2_cpu_threads`、`stage2_cpu_memory_mib`、`b2_ratio`、`p95_sync_dir`、`ckpt_ms`、`cpu_affinity`、`cpu_isa`、`tune_file`、`stage2_after_factored`、`prp_cf_auto`；
  - 扩展枚举：`handoff_mode_pm1` 新增 `ecm-elf`；
  - 拟新增少量专用项（默认即最优）：
    - `pm1_stage2_compress`（`int`，默认 `2`：0=关闭，1=仅转置，2=转置+压缩，与 Prime95 `Poly1Compress` 对齐）；
    - `pm1_stage2_keep_save`（`bool`，默认 `true`：完成后保留最终 `DONE(B1, B2)` 存档供日后增量扩展）。

### 5.3 结果提交与 PrimeNet 兼容

- 在 `src/io/results.cpp` 新增 `pm1_submission_json(...)`：
  - 输出与 Prime95 同构的 JSON（`"status":"NF"|"F"`, `"exponent":p`, `"worktype":"P-1"`, `"b1"`, `"b2"`, `"d"`, `"poly1-size"`, `"poly2-size"`, `"stage2-fft-length"`, `"security-code"`, `"program"`, `"timestamp"`, `"user"`, `"computer"`, `"aid"`, `"known-factors"`）；
  - 实现 Prime95 `SEC5(n, B1, B2)` 校验码函数（需在 M0 从 `.refactor/prime95/` 核对精确定义），并透传存档中携带的 `more_info_json` 字段；
  - 命中真因子且 `prp_cf_auto = true` 时，自动调用现有 `ecm_queue_prpcf` 联动余因子 PRP。

### 5.4 模块与文件布局（遵循 `AGENTS.md` 边界）

```text
src/
├── io/
│   ├── pm1_saves.h / .cpp           # 升级：Prime95 v7/v8 全状态双向读写 + .bu + MOREINFOJSONDATA
│   ├── pm1_assignment.h             # 扩展：识别 PM1STAGE2= 与 Pminus1= 共用解析器
│   ├── worktodo_selection.h / .cpp  # 扩展：PM1STAGE2= 路由至 Stage2；Stage2 消费 Pminus1= 兼容路径
│   └── results.cpp                  # 扩展：P-1 NF/F JSON 格式化与 SEC5
├── common/stage2/
│   ├── pm1_plan.h / .cpp            # 纯规划：poly_D_data、Relocation、required_missing、内存/代价模型
│   └── pm1_prob_core.h              # （按需）与 GUI 共享的 pm1prob / Dickman rho，供 B2=0 最优 B2 使用
├── cpu/stage2/
│   ├── gwpoly.h                     # 扩展：ecm_gw_pm1_* 请求/规划/统计结构与声明
│   ├── pm1_gwpoly.cpp               # 新增（编入 gwnum.dll）：RLP 积树、Chirp、循环卷积、多线程归约
│   ├── gwpoly_plugin.cpp            # 扩展：导出 ecm_gw_pm1_plan_v1 / ecm_gw_pm1_run_v1
│   └── gwpoly_loader.cpp            # 扩展：动态加载 P-1 导出并保持旧 DLL 优雅降级
├── application/stage2/
│   ├── pm1_driver.h / .cpp          # 新增：P-1 Stage 2 读档、GMP invx/GCD、断点回调、结果发布
│   ├── cpu_driver.cpp               # 扩展：接入 --pm1-save 直跑与队列中 PM1STAGE2/Pminus1 分派
│   ├── launch.cpp                   # 扩展：纯 CPU/Stage2 目标下对 PM1STAGE2/Pminus1 的路由识别
│   └── queue.cpp                    # 扩展：P-1 队列领取、独占锁、finished 记账与收尾
└── gui/
    ├── shared/stage2_progress.h     # 扩展：解析 pm1_stage2_progress 进度、D/poly/内存与 ETA
    └── v2 / v3                      # 展示 [P-1 S2] 标签、单次安全停止立即存盘退出
```

> 边界核查要求：每次调整模块边界后必须运行 `test/architecture/test_main_flow_boundaries.py --output <新证据目录>`，且 `tools/build/internal/sources.cmake` 中所有独立构建目标（`Cpu`、`GuiV2`、`GuiV3`、无 CUDA 构建）均需同步验证。

---

## 6. 关键技术风险与前置核查项

| 风险点 | 具体说明 | 缓解与前置核查动作 |
| --- | --- | --- |
| 1. `invx` 与已知因子余因子 $T$ 的互通语义 | 当任务含已知因子列表时，Prime95 是在完整 $M_p$ 上还是在余因子 $T$ 上求 `invx`？若某个已知因子恰好整除 $x$ 会怎样？ | M0 精读 `.refactor/prime95/ecm.cpp` 中 `pm1_modinv` 与 `N` 初始化，并在 M1 用含已知因子的 `M37`/`M400381` 与 Prime95 实机对拍 |
| 2. `read_array`/`write_array` 校验和规则 | Prime95 `STAGE2(pairing)` 含 `int16_t relp_sets[32]` 与变长字节流 `pairmap`，若字节累加方式有 1 字节偏差会导致读 Prime95 pairing 断点校验失败 | M0 精读 `.refactor/prime95/commonc.c` 的 `read_array`，并用真实 Prime95 pairing 存档做单元测试 |
| 3. `Dsection` 边界与 `num_points` 截断 | 若因内存减少重新规划，`numDsections` 向上取整后可能大于原 `interim_C`；`B2_start` 与 `required_missing` 必须保持单调安全覆盖 | 严格对齐 Prime95 `pm1_stage2_impl` 的 `first_relocatable`/`last_relocatable`/`C_done`/`required_missing` 不变式，编写专项小素数覆盖测试 |
| 4. 大 FFT 下的 `gwmul3` 舍入误差 | `polymult` 对 `EXTRA_BITS` 敏感；若某批出现 `maxerr > 0.40` 或 `gw_test_for_error` 触发，绝不能静默产出 `NF` | 每批卷积后强制 `check()`；遇舍入超限自动释放并尝试下一档更大 FFT length 重跑当前未落盘批次，仍失败则报错不产 `NF` |
| 5. 超大 $M_p$ 末尾 GMP GCD 内存峰值 | 对 $p = 50\text{M}\sim 100\text{M}$，GMP `mpz_gcd` 峰值内存可达数百 MiB~数 GiB，若未先释放 `poly1`/`poly2` 极易 OOM | 强制在 `mpz_gcd` 前释放全部 `polymult`/`gwnum` 数组，且在 GCD 前落盘 `PM1_STATE_GCD` |
| 6. 多核 `poly2` / `gg` 伸缩瓶颈 | Prime95 默认 `Stage2ThreadedPhases=1`（单 `gwnum` 多线程）；在 16K–256K FFT、EPYC 48 核下可能线程并行度不足 | 同时实现 `threaded_phases`（主线程多线程 `gwnum`）与 `helper_chains`（$H$ 路并发链）两种模式，在 M4 按 FFT 长度与线程数实测标定切换阈值 |

---

## 7. 分阶段 TODO 实施流程与验收标准

### Phase M0：协议精校与 Prime95 v8 全状态存档器（`src/io/pm1_saves.*`）— ✅ 已完成
- [x] **M0.1** 精读 `.refactor/prime95/commonc.c`（`read_array` 逐字节校验和、`SEC5` 开源定义）与 `ecm.cpp`（`setN` 已知因子剥离、`pm1_modinv`、pairing `Dsection` 折算）并对齐全部规则。
- [x] **M0.2** 重构 `ecm_pm1::Prime95Save` 为全状态结构（`Prime95State::Stage0..Done`、`Prime95Stage2Type::Pairing/Polymult`、`k,b,n,c`, `version`, `stage`, `pct_complete`, `b_done`, `c_done`, `interim_c`, `d`, `numrels`, `b2_start`, `num_d_sections`, `d_section`, `first_relocatable`, `last_relocatable`, `required_missing`, `pairing_max_relp_set`, `x`, `invx`, `gg`, `more_info_json`），保持旧 Stage 1 调用点完全兼容。
- [x] **M0.3** 实现 v7/v8 完整读取（含 pairing 逐字节校验与 `pairing_max_relp_set` 提取、`.bu`/`.bu2` 损坏回退）、v8 原子写入（`MIDSTAGE` / `STAGE2(poly)` / `GCD` / `DONE`，含 `.bu` 轮转与 `MOREINFOJSONDATA` 透传），以及 `discover_prime95_stage2_save` 目录发现（严格按 `/pm1/M{p}-B1-{max}` → 根目录/`saves` → `/pm1/` → `p95_sync_dir` 顺序）。
- [x] **M0.4** 扩充 `test/stage1/pm1_save_formats.cpp` 离线单元测试：覆盖原有 v8 `DONE` fixture、`MIDSTAGE`、`STAGE2(polymult)`、`STAGE2(pairing)` 逐字节校验和与 `pairing_max_relp_set`、`MOREINFOJSONDATA` 往返、损坏主档 `.bu` 自动回退及目录优先级，编译运行通过。

### Phase M1：纯数学规划与 GWNUM RLP-Chirp 核心引擎（`pm1_plan` + `pm1_gw_core.inc`）— ✅ 已完成
- [x] **M1.1** 新建 `src/common/stage2/pm1_plan.h`：内置 Prime95 完整 88 档 `kPolyDTable`、`first_missing_prime_for_d`、`compute_relocated_range`（小素数重定位、`gap_end`、`required_missing` 约束）及 `estimate_pm1_polymult_cost` 内存与耗时代价模型。
- [x] **M1.2** 扩展 `include/ecm/stage2_gw_abi.h`、`src/cpu/stage2/gwpoly.h`、`gwpoly_plugin.cpp`、`gwpoly_loader.cpp`：导出并动态加载 `ecm_gw_pm1_plan_v1` 与 `ecm_gw_pm1_run_v1`（完全保留既有 ECM/EDS ABI）。
- [x] **M1.3** 实现 `src/cpu/stage2/pm1_gw_core.inc`（编入 `gwnum.dll`）：
  - 多档 FFT 长度寻优 + `-tune gwnum` 布局复用 + FMA3/AVX2 `polymult` L2/L3 缓存单位修正（`mt_ffts_end = UINT64_MAX`）；
  - `V_1 = x + x^{-1}` 与 `1,5 mod 6` Lucas 序列生成 $V_{2u}$；
  - 原地平衡 RLP 积树 + `poly_unfft_fft_coefficients`；
  - Chirp 预缩放 + `polymult_preprocess(..., POLYMULT_PRE_COMPRESS)`；
  - 多线程步长-$H$ 巨步 `poly2` 二阶差分 + 循环卷积 `polymult` + `gg` 并发归约 + 指针旋转复用；
  - 舍入误差自检（`maxerr` 检查）与进度/检查点回调钩子。
- [x] **M1.4** 新增 `src/application/stage2/pm1_driver.h/.cpp` 并在 `cpu_driver.cpp` / `launch.cpp` 接入直跑 CLI（`--pm1-save`、`--pm1-compress`、`--pm1-ckpt-seconds`、`--pm1-skip-stage1-gcd`、`--dry-run`）。
- [x] **M1.5** 数学正确性实测验收（`data/experiments/pm1_stage2_m1/verify_pm1_stage2.py`，对 `M400381 B1=500`, `res64=8eb02f6cfcfe4958`）：
  - `--dry-run` 规划、`1T_auto_c2`、`4T_auto_c2`、`4T_D30_c0`、`4T_D210_reloc`（`B2_start=20790` 重定位仍检出 `839`）全部精确命中真因子 `671839319 (stage=2)`，写出标准 Prime95 v8 `DONE`（50,128 字节）；
  - `--known-factor 671839319` 返回 `NF`；
  - 增量 $B_2$ 扩展（`200000 -> 1006470` 及重复运行 `500000 -> already_covered`）全部通过。

### Phase M2：曲线内断点续算与 Prime95 双向无缝接力 — ✅ 代码与本地验收完成（Prime95 实机对拍待有 Prime95 环境补测）
- [x] **M2.1** 在 `pm1_gw_core.inc` 与 `pm1_driver.cpp` 接入定时存盘（`ckpt_ms`）、控制台停止与 Windows Event（`--stage2-stop-handle`）单次安全停止立即落盘（含循环尾与退出前 `flush_checkpoint()`），实时写盘标准 Prime95 v8 `PM1_STATE_STAGE2` 并在末尾 GCD 前落盘 `PM1_STATE_GCD`。
- [x] **M2.2** 实现 `MIDSTAGE`、`STAGE2(polymult)`、`STAGE2(pairing)`、`GCD`、`DONE(C_done < B2)` 五种状态恢复与增量扩展。
- [x] **M2.3** 本地端到端验收通过：中途触发 Windows Event 安全停止写出 150,300 字节 Prime95 v8 `PM1_STATE_STAGE2`（`state=3, s2_type=1, D=210, d_sec=288/8928`），随即以不同内存预算（`64 MiB -> 256 MiB`，`poly2: 336 -> 1505`）续算并精准命中因子 `671839319`。（注：本机未安装 `prime95.exe`/`mprime.exe`，二进制格式已与 `.refactor/prime95` 源码逐字节对齐并过单测，跨进程 Prime95 实机对拍待在安装有 Prime95 的机器上复核。）

### Phase M3：队列系统、交接协议与结果发布 — ✅ 已完成
- [x] **M3.1** 更新 `config/ecm_options.json` 并经生成器同步：`handoff_mode_pm1` 扩展为 `[off|prime95|ecm-elf]` 并标记 `shared_with: ["stage2"]`（同步生成 `ecm_config_generated.h`、`ecm_toml_schema.h`、GUI v2 状态头及中英文本地化键 `field.shared.handoff_mode_pm1`）。
- [x] **M3.2** 扩展 `worktodo_selection.h`、`worktodo.h/.cpp`、`stage1/queue.cpp`：统一使用标准 `Pminus1=` 行，当 `handoff_mode_pm1 = "ecm-elf"` 时，GPU Stage 1 完成后在主线程安全投递标准 `Pminus1=` 至 ECM-ELF 目标 Worker，同时允许 CPU Worker 领取 `Pminus1=` 并按 `/pm1/M{p}-B1-{max}` → 根目录/`saves` → `/pm1/` → `p95_sync_dir` 顺序自动发现存档续算 Stage 2；拒绝 `B2=0` 且 `b2_ratio=0` 的自动 B2 任务并保留原行。
- [x] **M3.3** 在 `src/application/stage2/task.h`、`queue.cpp`、`cpu_driver.cpp`、`launch.cpp` 接入 `ecm stage2` 队列对 `Pminus1=` 的领取、执行、`worktodo.finished.txt` 记账与 `prp_cf_auto` 联动。
- [x] **M3.4** 在 `include/ecm/io/results.h` 与 `src/io/results.cpp` 实现 `Pm1Submission` 与 `pm1_submission_json(...)`（输出 `"worktype":"P-1"` PrimeNet/Prime95 同构 JSON）。
- [x] **M3.5** 验证全绿：`test/architecture/test_main_flow_boundaries.py`（772 文件，0 include cycles，0 public/private 违规）、`test/run.py quick`（8/8 PASS）、`build_local.ps1 -Component Cpu`（74 文件校验通过）与 `build_local.ps1 -Component Cuda`（77 文件校验通过）、队列端到端（主进程 CPU Worker、独立 `ecm stage2` 队列、自动 B2 拒绝与保留），以及真实 GPU→CPU 全链路闭环实测（`data/experiments/pm1_stage2_m1/verify_gpu_to_cpu_loop.py`：GPU Worker #1 完成 `M400381 B1=500` 写盘 `/pm1/M400381-B1-500/m0400381` 并自动交接 `Pminus1=` 至 CPU Worker #2，CPU Worker #2 自动发现存档、跑 Stage 2 命中因子 `671839319` 并写出 `results.json_2.txt`）。

### Phase M4：多核性能优化、大指数与超大 $B_2$ 校准
- [ ] **M4.1** 对比测试 `threaded_phases`（主线程多线程 `gwnum`）与 `helper_chains`（多 helper 并行推进 `poly2` 与 `gg`）在 16K–4M FFT、4T–48T 下的交叉点并固化自动选型阈值。
- [ ] **M4.2** 覆盖典型工况压测并对比 Prime95 同机耗时与内存：
  - 中等指数超大 $B_2$（如 $p \approx 33{,}000\sim 35{,}000,\; B_1 = 20\text{G},\; B_2 = 10^{15}\sim 10^{16}$）；
  - 大指数常规 P−1（如 $M_{19{,}402{,}879},\; B_1=2\text{M},\; B_2=2.58\text{G}$；以及 $M_{100\text{M}}$ 级内存与 GCD 压力测试）。
- [ ] **M4.3** 按需评估并补充（首期不做）：
  - 未来如需要再评估 `B2=0` 自动最优 $B_2$ 选择（复用 `pm1prob`）；
  - 极低内存场景（放不下最小 `polymult`）的轻量无图 Lucas BSGS 兜底；
  - 通用 $K\cdot B^N + C$ 输入放开（去除 `local_exponent` 的仅梅森限制）。

### Phase M5：GUI 适配与正式文档沉淀
- [ ] **M5.1** 定义并输出结构化 `pm1_stage2_progress:` 日志行（进度百分比、`Dsection/numDsections`、当前 $B_2$、FFT 长度、$D$、`poly1×poly2`、内存占用与 ETA）。
- [ ] **M5.2** 适配 GUI v2/v3 状态标签（`P-1 S2`）、任务管理队列识别 `PM1STAGE2=` 与安全停止联动。
- [ ] **M5.3** 同步更新 `docs/architecture/STAGE2.md`、`docs/usage/STAGE2.md`、`docs/performance/STAGE2.md` 及中英文配置参考，完成后提请用户决定本草稿去留。
