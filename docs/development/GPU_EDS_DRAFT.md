# GPU EDS-BGS Stage 2 开发草稿

> 本文档为开发期临时草稿，记录架构设计、模块边界、每轮开发进展、正确性对拍与性能实测；功能稳定后将提炼正式结论至 `docs/architecture/STAGE2.md` 与 `docs/performance/STAGE2.md`，草稿留待用户确认后处理。

## 1. 目标与边界

- **目标后端**：首期聚焦 **CUDA**，复用现有 CUDA Stage 2 的大整数模算术（标量 64-bit limbs + CGBN `coop16`/`coop32` 协作组）、梅森承载旋转归约、Goldilocks 单轴 S4 归约与双轴 NTT（`stage2_two_axis`）。OpenCL 暂不纳入首期。
- **执行模式**：优先实现 **单曲线高并行模式（`C = 1`）**，通过单曲线内大规模拆链（`Ch` 条交错递推链）+ 协作组 + 满载 NTT 吃满消费级 8–12 GiB GPU（RTX 4060 / 4070 Ti）。数据结构与核签名均保留 `curves` 批次维度与 curve-major 步长，为后续小位宽多曲线合批预留扩展点。
- **优先位宽**：首期覆盖 **≤ 16,384 bit**（$W \le 256$ 个 64-bit 字，含普通模数与梅森承载 $M = 2^p - 1$），稍后扩展至 16K–65K bit（Type 20 加权 NTT）。
- **曲线支持**：EDS-BGS 在 Weierstrass 层曲线无关，首期通过主机端统一转换同时支持 **Edwards、Suyama PARAM0、PARAM3**，以 **Edwards** 作为主测与性能基准。
- **正确性合同**：
  - 所有中间原语（`setup`、`psi_single`、`prog`、`IF`/`R_k`、`shift`）以及端到端最终乘积 `EDS product` 与 CPU `eds.c` 逐位一致；
  - 任意批量求逆遇到非单位（$\gcd > 1$）时，不在 GPU 上勉强继续，立即记录并安全回退 CPU 路径完成因子提取与验证；
  - 完整保留 `stage2_checkpoint`、目标环 $N$ 单位性与真因子校验合同。

## 2. 第三方参考与差异化设计

参考 `.refactor/gmp-ecm-gchilders/gpu_eds.cu`（`eds_plan.md` / `edw_eds_integration.md`）并结合 ECM-ELF 特性做以下演进：

| 维度 | `gchilders` GPU EDS | ECM-ELF CUDA EDS 设计 |
|---|---|---|
| 并行粒度 | 多曲线合批（$C = 64 \sim 1000+$） | 单曲线内 $Ch$ 条交错链 + `coop16/32` 协作组，预留 $C > 1$ 维度 |
| 模算术表示 | 32-bit limbs 通用 Montgomery（≤ 12,280 bit） | 复用 64-bit 标量 `4/8/16/32/64/128/256` 档 + `coop16/32`（160/192/224/256 字），原生支持梅森旋转归约 |
| 中间乘积卷积 | 30-bit 多素数 RNS（上限 $2^{18}$） | 梅森承载复用 `stage2_two_axis`（频谱常驻 + 窗口逆变换）；普通模数复用 Goldilocks S4 + `NttFixedSpectrum` |
| 超长 $\varphi(D)$ | Blocked Final Shift（切块频域累加） | 同样采用频域分块中间乘积，同时突破 `two_axis` 的 `max_input_rows = 32768` 限制 |
| Final Shift 块间续接 | 每块重跑粗链 `psi_single`（占 ~10%） | 单曲线尾部状态仅数 MB，直接跨块续接递推，消除后续块 `psi_single` |

## 3. 模块布局规划

- **公共规划与对拍层（CPU / 共享）**：
  - 复用 `src/cpu/stage2/eds.c` 中的数学规划与参考实现，新增 M0 确定性对拍钩子（固定 $D, m_0, m_1$ 与导出 `EDS product`、以及 `psi_single` / `prog` / `R_k` / `shift` 参考接口）。
- **CUDA EDS 独立子目录**：`src/cuda/stage2/eds/`
  - `eds_context.h` / `eds_context.cpp`：模数常量（$N$、$N^{-1} \bmod 2^{64}$、$R \bmod N$、梅森位数）、显存分配与显存模型、Weierstrass 曲线转换接入。
  - `eds_kernels.cuh` / `eds_kernels.cu`：标量 64-bit 原语核（`eds_setup`、`eds_psi`、`eds_rec`、`eds_vop`、`eds_tree`、`eds_scan`），复用 `src/cuda/stage2/device/point.cuh` 与 `point_mersenne.cuh`。
  - `eds_coop_kernels.cu`（M3）：`coop16`/`coop32` 协作版 `eds_rec` / `eds_psi` / `eds_vop` / `eds_tree`（针对 $128 < W \le 256$）。
  - `eds_middle.h` / `eds_middle.cpp`（M2）：中间乘积桥接层，统一封装 `stage2_two_axis`（梅森承载）与 Goldilocks S4（普通模数）的预变换、常驻复用、窗口输出及分块累加。
  - `eds_engine.h` / `eds_engine.cpp`（M2）：`build_home`、`get_home`、`final_shift`、非单位回退与端到端入口。
- **测试探针**：`test/` 或 `tools/bench/` 下独立 CUDA EDS 对拍探针，直接链接生产对象与 CPU `eds.c` 参考核对。

## 4. 里程碑规划

- **M0（规划与对拍钩子）**：完成本草稿；梳理 CPU `eds.c` 参考路径，确认单曲线 `EDS product` 与中间量（`setup` / `psi` / `prog` / `IF` / `shift`）参考接口，验证 1T/4T 一致性。
- **M1（CUDA 基础原语与单步核）**：落地 `src/cuda/stage2/eds/` 标量 64-bit 核（覆盖 4..256 字，支持普通模数与梅森承载），跑通 `setup`、`psi_single`、粗/细交错 `prog`、合并树批量求逆、`R_k` 表，并在 300–16,384 bit 下与 CPU 逐位对拍 0 误差。
- **M2（中间乘积与端到端引擎）**：对接 `stage2_two_axis`（梅森承载）与 Goldilocks S4（普通模数），实现 `ed_shift`、`build_home`、`final_shift`（含 Blocked Middle Product）与非单位回退；端到端 `EDS product` 与 CPU 逐位一致，植入因子测试（Edwards / PARAM0 / PARAM3）100% 命中。
- **M3（性能优化）**：接入 `coop16/32` 协作核、跨块递推续接、算子融合（`q = num*den`、核乘+符号、块输出直接累乘）、动态链数 $Ch$ 调优；在 RTX 4060 / 4070 Ti 上完成 521–16K bit × $B_2 = 10^8\text{–}10^{11}$ 矩阵对标 CUDA 乘积树与 CPU `eds-gw`。
- **M4（生态集成与自动路由）**：接入 `stage2_gpu_backend = auto | poly | eds`、Auto B2 成本模型、`tune.toml` 与双槽队列；完成回归测试与正式文档同步。

---

## 5. 开发日志

### 2026-12-29：M0 + M1 完成与 4060 Laptop 逐位验证

- **M0 完成**：在 `src/cpu/stage2/eds.h` / `src/cpu/stage2/eds.c`（`#ifndef ECM_EDS_GW_CORE`）新增表示无关（`ECM_MOD_MPZ`）的确定性参考接口：`ecm_eds_ref_mont_to_weierstrass`、`ecm_eds_ref_setup`、`ecm_eds_ref_psi`、`ecm_eds_ref_prog`、`ecm_eds_ref_IF`、`ecm_eds_ref_shift`、`ecm_eds_ref_stage2_product`。
- **M1 完成**：实现 `src/cuda/stage2/eds/`：
  - `eds_types.h`、`eds_context.h` / `.cpp`：支持普通模数与梅森承载（$N \mid 2^p-1, p \le 16384$）、预留 `curves` 维度、合并求逆树（单树同求 $s$ 与 $1/s$，目标 $N$ 上做单位性判定）、4 粗链起跑 + 交错细链、并行两趟分块前缀积（$R_k$ 表）。
  - `eds_kernels.cuh` / `.cu`（标量 64-bit 4..256 字）与 `eds_coop_kernels.cuh` / `.cu`（CGBN 协作组 `TPI=4/8/16/32`，`WORDS=8..256`，复用 `Stage2PaddedCoopField`）。
  - 算法增强：采用 `eds.c` 的 **共分母投影递推（7 mul + 1 sqr/项，比 gchilders 少 27%）** 与 **`psi_single` 共享 $S_i, P_i$ 步进（6 sqr + 26 mul/bit）**。
- **M1 实测对拍（GPU 1: RTX 4060 Laptop，SM 8.9，单曲线 4096 项 `prog+inv`）**：
  - 全套 256–16,000 bit（普通模数 + 梅森承载 + 4 曲线合批 + 非单位因子捕获）**100% 逐位一致通过**（[test_cuda_eds_primitives.cpp](../../test/cuda/test_cuda_eds_primitives.cpp)）。
  - CGBN 协作组彻底消除了标量版的局部内存溢出与低占用问题，相对标量版提速最高超 **170×**：

| 目标 | 位宽 | 承载 | 标量 `prog(4096+inv)` | CGBN 协作 `prog(4096+inv)` | 协作 / 标量加速 |
|---|---:|---:|---:|---:|---:|
| `gen_256` | 256 | 0 | 94.93 ms | 99.73 ms | 0.95× |
| `M521` | 521 | 0 / 521 | 316.40 / 166.37 ms | **139.30 / 100.30 ms** | 2.27× / 1.66× |
| `M1279` | 1,279 | 0 / 1,279 | 1,395.39 / 654.13 ms | **270.18 / 192.29 ms** | 5.16× / 3.40× |
| `M3217` | 3,217 | 0 / 3,217 | 8,389.83 / 3,755.65 ms | **443.33 / 287.43 ms** | 18.9× / **13.1×** |
| `M4423` | 4,423 | 0 / 4,423 | 15,680.11 / 6,948.15 ms | **677.78 / 397.53 ms** | 23.1× / **17.5×** |
| `M9689` | 9,689 | 0 / 9,689 | ~194,000 / ~99,000 ms* | **952.49 / 575.15 ms** | ~200× / **~172×** |
| `M11213` | 11,213 | 0 / 11,213 | — | **1,347.57 / 776.06 ms** | — |
| `gen_16000` | 16,000 | 0 | — | **2,261.14 ms** | — |

  > *标量版 `M9689` 由 512 项实测（24.24s / 12.38s）线性推算。后续优化点：拆分 `eds_coop_kernels.cu` 缩短编译时间；预分配求逆树与临时缓冲区消除频繁 `cudaMalloc/cudaFree`；M2 完成后继续在 M3 推进跨块续接与融合。

### 2026-12-29：M2 端到端跑通与逐位对拍通过

- **M2 完成**：
  - 实现 [eds_middle.h](../../src/cuda/stage2/eds/eds_middle.h) / [eds_middle.cpp](../../src/cuda/stage2/eds/eds_middle.cpp)：梅森承载零拷贝直连生产 `stage2_two_axis`（预变换 `d_u` 时乘一次 `raw_one` 统一 Montgomery 输出合同，支持源频谱 `retain` 复用与超长自动 Blocked Middle Product）；极短卷积走 GPU schoolbook。
  - 实现 [eds_engine.h](../../src/cuda/stage2/eds/eds_engine.h) / [eds_engine.cpp](../../src/cuda/stage2/eds/eds_engine.cpp)：完整实现 `gpu_eds_shift`、`gpu_eds_get_home`、`gpu_eds_build_home`、`gpu_eds_stage2_weierstrass` 与 `gpu_eds_stage2_montgomery`（统一接入 Edwards / PARAM0 / PARAM3）。
- **M2 逐位对拍与初测（GPU 1: RTX 4060 Laptop，SM 8.9）**（[test_cuda_eds_e2e.cpp](../../test/cuda/test_cuda_eds_e2e.cpp)）：
  - `gpu_eds_shift`（M521 / M1279 / M4423）与 CPU `ecm_eds_ref_shift` **100% 逐位一致**。
  - 端到端 `EDS product`（M521 / M1279 / M4423）与 CPU `ecm_eds_ref_stage2_product` **100% 逐位一致**。

| 目标 | 承载 | $D$ | $B_2$ | `total` | `setup` | `IF` | `home` | `final` | `ntt` | 对拍 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `M521` | 521 | 2,310 | $10^7$ | 224.6 ms | 0.3 ms | 25.5 ms | 106.8 ms | 90.9 ms | 4 | 逐位一致 |
| `M1279` | 1,279 | 2,310 | $10^7$ | 407.9 ms | 0.4 ms | 46.9 ms | 194.9 ms | 164.7 ms | 4 | 逐位一致 |
| `M4423` | 4,423 | 30,030 | $10^8$ | 3,042.8 ms | 5.3 ms | 662.7 ms | 1,886.9 ms | 485.8 ms | 8 | 逐位一致 |
| `M4423` | 4,423 | 30,030 | $10^9$ | 3,298.0 ms | 1.0 ms | 420.8 ms | 1,869.2 ms | 1,006.2 ms | 9 | 基准 |
| `M9689` | 9,689 | 30,030 | $10^9$ | 4,815.7 ms | 2.0 ms | 614.9 ms | 2,717.3 ms | 1,480.4 ms | 9 | 基准 |

- **M2 瓶颈分析（进入 M3 的核心优化目标）**：
  1. `IF` + `home` + `final` 中 **>85% 耗时集中在 `compute_prog` 与 `batch_invert`**（`stage2_two_axis` 卷积本身极快）：
     - 每次 `compute_prog` / `batch_invert` 都在做大量同步 `cudaMalloc`/`cudaFree`；
     - 4 条粗链串行递归调用 `compute_prog`（触发 4 次独立 `mpz_invert` 主机往返），且 `choose_chain_count` 在单曲线大位宽下把链切得过短（`lc=16`），浪费 25% 前导项并放大粗链开销；
     - 批量求逆树从叶子逐层上行/下行（$\log_2 N$ 层），缺少底部 **16/32 点分段积（`segprod`）**，导致树高、显存带宽和 kernel launch 过多。
  2. M3 将按顺序落地：**① 4 粗链合一 + 合理链长 + 持久化工作区复用** → **② 分段批量求逆（砍 85% 树读写与 4 层 kernel）** → **③ 拆分 CGBN 翻译单元缩短编译 + 跨块递推续接** → 并在 RTX 4060 Laptop 上与生产 CUDA 乘积树和 CPU `eds-gw` 做同输入对标。

### 2026-12-29：M3 Wave 1 & Wave 2 优化实测（RTX 4060 Laptop，GPU 1）

- **Wave 1 优化**：持久化求逆树缓冲区（`d_inv_tree_`）与 `d_ks_buf_` 复用、4 条粗链合并为单次交错递推零拷贝落位 `d_st`、链长按 CGBN TPI（4/8/16/32）调优至 32–64 项。
- **Wave 2 优化**：消除 4 粗链单 SM 欠载（$Ch \le 96$ 直接全 SM 批量 `psi_single`，$>96$ 将 4 条粗链切分为多段并行短粗链）、持久化 `prog` 工作区（`d_prog_num/den/q/st`）、`f=2` 单次 `shift` 跳过冗余频谱 `retain`。
- **梅森承载余因子真因子捕获验证**：`M251 / 503`（`carrier = 251`，$N \neq M$）上 GPU EDS 与 CPU `eds.c` 精确捕获同一真因子 **`54217`**。
- **RTX 4060 Laptop 实测对比**：

| 目标 | $D$ | $B_2$ | M2 初版 | M3 Wave 1 | **M3 Wave 2** | 累计提速 | Wave 2 阶段分解 (`IF / home / final`, `ntt`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `M521` | 2,310 | $10^7$ | 224.6 ms | 105.7 ms | **85.2 ms** | **2.64×** | `7.5 / 62.6 / 13.9 ms` (4) |
| `M1279` | 2,310 | $10^7$ | 407.9 ms | 195.1 ms | **158.7 ms** | **2.57×** | `13.8 / 119.0 / 24.3 ms` (4) |
| `M4423` | 30,030 | $10^8$ | 3,042.8 ms | 1,240.3 ms | **863.2 ms** | **3.52×** | `80.0 / 686.0 / 95.1 ms` (8) |
| `M4423` | 30,030 | $10^9$ | 3,298.0 ms | 1,180.1 ms | **1,018.2 ms** | **3.24×** | `79.5 / 682.0 / 255.1 ms` (9) |
| `M9689` | 30,030 | $10^9$ | 4,815.7 ms | 1,770.3 ms | **1,514.1 ms** | **3.18×** | `121.0 / 1016.6 / 373.7 ms` (9) |
| `M11213` | 30,030 | $10^9$ | — | — | **2,073.3 ms** | — | `162.3 / 1375.0 / 532.4 ms` (9) |
| `M4423` | 46,410 | $10^{10}$ | — | — | **2,049.6 ms** | — | `92.9 / 772.9 / 1181.9 ms` (16) |
| `M9689` | 46,410 | $10^{10}$ | — | — | **3,031.5 ms** | — | `135.7 / 1123.1 / 1770.5 ms` (16) |
| `M11213` | 46,410 | $10^{10}$ | — | — | **4,171.5 ms** | — | `183.4 / 1511.6 / 2474.2 ms` (16) |

- **下一步（M3 Wave 3）**：
  1. 拆分 `eds_coop_kernels.cu` 为多翻译单元并行编译（将编译时间从 ~10 分钟压至 ~1 分钟）；
  2. 批量求逆树底部引入 **16 点分段积（`segprod`）**，削减 4 层 kernel launch 与 ~75% 求逆树显存读写；
  3. Final Shift 跨块递推续接（消灭后续块中全部 `psi_single` 与粗链开销）；
  4. 同卡 RTX 4060 Laptop 上与生产 CUDA 多项式乘积树做同 Edwards 保存点、同 $B_2$ 直接 A/B 对比，并接入普通模数 Goldilocks S4 卷积。

### 2026-12-29：M3 Wave 3–5 剖析、CGBN vs Type 20 交叉点与预批量 `psi` 实测（RTX 4060 Laptop）

- **CGBN 分片并行编译**：将 9 档 CGBN 内核拆分为 `eds_coop_tier_lo.cu`（`8/16/32`）、`mid.cu`（`64/128/160`）、`hi.cu`（`192/224/256`）与 `eds_coop_dispatch.cpp`，并实现 16 点底部 `segprod` 批量求逆。
- **算子级剖析关键发现**：
  - 在 CGBN 协作组下，批量求逆（`inv`）仅占总耗时 **~9%**（`segprod` 收益与二叉树基本持平）；
  - 最大热点是 **`psi_single`（占 42%–58%）**，核心原因有二：① `build_home` 与 `Final Shift` 中存在大量 1–16 点的零散 `compute_psi` 调用，无法填满 24 SM；② `eds_coop_psi_kernel` 活变量较多（31 个 `cgbn_t`），在大位宽存在寄存器压力。
- **Wave 5 优化（预批量 `psi_{-c}` 与 `Final Shift` 预批量起跑点）**：
  - 将 `build_home` 全部 summands 的 `1/psi_{-c}` 合并为 1 次 `compute_psi` + 1 次 `batch_invert`，`home` 阶段再降 **15%–21%**（`M16319` `home` 从 `2,051 ms → 1,621 ms`）：

| 目标 | $D$ | $B_2$ | Wave 2 | **Wave 5** | 较 M2 初版总提速 | Wave 5 算子分解 (`psi / rec / inv`, `ntt`) |
|---|---:|---:|---:|---:|---:|---|
| `M4423` | 30,030 | $10^9$ | 1,018.2 ms | **897.1 ms** | **3.68×** | `480 / 162 / 74 ms` (9) |
| `M9689` | 30,030 | $10^9$ | 1,514.1 ms | **1,375.0 ms** | **3.50×** | `733 / 234 / 125 ms` (9) |
| `M11213` | 30,030 | $10^9$ | 2,073.3 ms | **1,928.5 ms** | — | `994 / 314 / 146 ms` (9) |
| `M4423` | 46,410 | $10^{10}$ | 2,049.6 ms | **1,910.7 ms** | — | `744 / 475 / 196 ms` (16) |
| `M9689` | 46,410 | $10^{10}$ | 3,031.5 ms | **2,846.2 ms** | — | `1092 / 686 / 283 ms` (16) |
| `M11213` | 46,410 | $10^{10}$ | 4,171.5 ms | **3,943.6 ms** | — | `1481 / 922 / 391 ms` (16) |

- **CGBN 协作组 vs Type 20 批乘交叉点实测（RTX 4060 Laptop，[bench_cgbn_vs_type20.cpp](../../test/cuda/bench_cgbn_vs_type20.cpp)，全档位逐位一致）**：

| 目标 | `nw` | 512 对 CGBN / Type 20 | 512 对加速比 | 2048 对 CGBN / Type 20 | 2048 对加速比 |
|---|---:|---:|---:|---:|---:|
| `M4423` | 70 | 0.19 / 0.26 µs/mul | 0.73× | 0.18 / 0.47 µs/mul | 0.38× |
| `M8011` | 126 | 0.20 / 0.23 µs/mul | 0.84× | 0.15 / 0.31 µs/mul | 0.48× |
| **`M9689`** | **152** | **0.27 / 0.23 µs/mul** | **1.16×** | **0.22 / 0.24 µs/mul** | **0.92×** |
| **`M11213`** | **176** | **0.34 / 0.26 µs/mul** | **1.31×** | **0.28 / 0.24 µs/mul** | **1.16×** |
| **`M12511`** | **196** | **0.45 / 0.27 µs/mul** | **1.69×** | **0.37 / 0.25 µs/mul** | **1.48×** |
| **`M14401`** | **226** | **0.58 / 0.32 µs/mul** | **1.79×** | **0.49 / 0.32 µs/mul** | **1.53×** |
| `M16319` | 255 | 0.59 / 0.54 µs/mul | 1.09× | 0.52 / 0.53 µs/mul | 1.00× |

  - **结论**：精确交叉点位于 **~9,689 位（`nw ≈ 152`）**；在 11K–14.4K 位 Type 20 批乘已领先 CGBN **1.16×–1.79×**，扩展至 >16K 位时可直接作为统一大整数批乘后端。

### 2026-12-29：同卡 RTX 4060 Laptop 1v1 对照（CUDA EDS Wave 5 vs 生产 CUDA 多项式乘积树）

在 **GPU 1（RTX 4060 Laptop，8 GiB）**、同 Edwards 曲线、同梅森承载、关闭 B2 凑整（`--b2-round-chain 0`）条件下，与当前生产 `build_local/bin/ecm.exe` 的 CUDA 多项式乘积树（取 `stage2_result.seconds` / `active`）逐格实测对照：

| 目标 | $B_2$ | 生产 CUDA 乘积树（最优自动 $D$） | **CUDA EDS（M3 Wave 5）** | **CUDA EDS 加速比** |
|---|---:|---:|---:|---:|
| `M4423` | $10^9$ | 1.431 s (`D=60060`) | **0.897 s** (`D=30030`) | **1.60×** |
| `M9689` | $10^9$ | 2.179 s (`D=60060`) | **1.375 s** (`D=30030`) | **1.58×** |
| `M11213` | $10^9$ | 2.744 s (`D=60060`) | **1.929 s** (`D=30030`) | **1.42×** |
| `M4423` | $10^{10}$ | 2.742 s (`D=120120`) | **1.911 s** (`D=46410`) | **1.44×** |
| `M9689` | $10^{10}$ | 4.918 s (`D=120120`) | **2.846 s** (`D=46410`) | **1.73×** |
| `M11213` | $10^{10}$ | 6.063 s (`D=120120`) | **3.944 s** (`D=46410`) | **1.54×** |

> 即使尚未做自动 $D$ 选型、`psi_single` 寄存器压缩、Final Shift 跨块续接以及 10K+ 位 Type 20 批乘替换，CUDA EDS 已在 6/6 格全面领先生产 CUDA 多项式乘积树 **1.42×–1.73×**。

---

## 9. M4：生产流程集成与端到端验证（路线 B 完成）

### 9.1 集成改动清单

| 层级 | 文件 | 改动摘要 |
|---|---|---|
| 公共接口 | `src/common/stage2/gpu_engine.h`, `src/common/stage2/types.h`, `include/ecm/stage2/curve_process.h` | 新增 `EcmStage2GpuAlgorithm { Auto, Poly, Eds }` 与 `ecm_gpu_stage2_set_algorithm`，在 `Options` / `CurveProcessRequest` 中透传 |
| CUDA 引擎 | `src/cuda/stage2/options.h/.cpp`, `src/cuda/stage2/engine.cpp` | 新增 `effective_gpu_algorithm()`（支持 `ECM_STAGE2_GPU_ALGORITHM=auto\|poly\|eds` 覆盖）；在 `ecm_gpu_stage2_run` 接入 `run_eds_stage2` 分流、`EcmStage2Metrics` 填充、`handoff` 交接与 `product == 0 mod N` 安全回退 `run_real` |
| CUDA EDS 核心 | `src/cuda/stage2/eds/eds_middle.h/.cpp`, `src/cuda/stage2/eds/eds_engine.h/.cpp` | 补齐普通模数 Goldilocks 1D NTT + S4 设备归约路径（复用 `PolyLayer`/`S4Reduce`/`S4DeviceBatch` + `d_rawB`）；移除 `libecm` 依赖改用纯 GMP 曲线转换；新增无平方因子自动选轮 `select_gpu_eds_wheel_D` 与 `is_valid_eds_wheel_D` |
| 应用层与 CLI | `src/application/stage2/gpu_driver.cpp`, `process.cpp`, `task.cpp`, `gpu_planning.cpp` | 新增 `--gpu-algorithm auto\|poly\|eds` CLI 参数与子进程透传；`portable_measure` 固定走 `Poly`；当 `Eds` 或 `Auto` 命中 CUDA EDS 资格时跳过 `poly` 专属的 4 倍数 `D`/64 倍数 `B2` 规划覆盖 |
| 兼容桩与构建 | `src/opencl/stage2/engine.cpp`, `tools/experiments/cuda/stage2_tree/worker.cu`, `tools/build/internal/sources.cmake` | OpenCL 与实验 worker 补充 `ecm_gpu_stage2_set_algorithm` 桩；将 `src/cuda/stage2/eds/`（含 3 分片 `.cu`）接入 `ECM_STAGE2_ENGINE_SOURCES` 与 `ECM_STAGE2_ARITHMETIC_SOURCES`，删除旧单文件 `eds_coop_kernels.cu` |

### 9.2 `Auto` 默认触发策略

当前 `Auto` 模式在满足以下全部条件时自动路由至 CUDA EDS，否则安全回退至现有多项式乘积树（`tree_gpu_batched`）：
1. 未启用 `--relocation 1` 且非 `tune_child`；
2. 梅森承载 `carrier_exponent > 0` 且 `carrier_exponent <= 16384`；
3. $B_2 \ge 10^9$；
4. `D == 0`（自动选择无平方因子偶数轮）或显式 `D` 为合法 EDS 轮（$D = 2 \times \text{odd squarefree} > 2$）。

显式指定 `--gpu-algorithm eds`（或 `ECM_STAGE2_GPU_ALGORITHM=eds`）时，支持任意算术位宽 $\le 16384$ 的**梅森承载与普通模数**（Edwards / PARAM0 / PARAM3 统一支持）。

### 9.3 普通模数 S4 卷积 + 自动选轮逐位对拍（RTX 4060 Laptop，GPU 1）

通过 `test/cuda/test_cuda_eds_e2e.cpp --device 1` 与 CPU `eds.c` 参考实现逐位对拍，全部 100% 匹配：

| 用例 | 模数类型 | 轮 $D$ | $B_2$ | GPU EDS 耗时 | CPU `eds.c` 耗时 | 对拍结果 |
|---|---|---|---|---:|---:|---|
| 520-bit | 普通模数（S4 1D NTT） | `2310` | $10^7$ | 370.3 ms | 94 ms | **PASS（逐位一致）** |
| 1500-bit | 普通模数（S4 1D NTT） | `0 → 2310`（自动） | $10^7$ | 438.3 ms | 282 ms | **PASS（逐位一致）** |
| 4096-bit | 普通模数（S4 1D NTT） | `2310` | $5 \times 10^7$ | 813.9 ms | 4016 ms | **PASS（逐位一致，4.9×）** |
| `M251/503` | 梅森承载 `carrier=251` | `210` | $5 \times 10^5$ | <1 ms | 15 ms | **PASS（GPU == CPU == 54217）** |

### 9.4 生产 `build_local/cuda/bin/ecm.exe` 端到端验证（RTX 4060 Laptop，GPU 1）

| 场景 | 曲线 / 模数 | 参数 | 实际执行算法 | 单曲线 `seconds` | 进程墙钟 | 结果 |
|---|---|---|---|---:|---:|---|
| `m251_fac` | Edwards / `(2^251-1)/503` | `carrier=251, B2=5e5, D=210, eds` | `eds_gpu` | 0.09–0.17 s | 1.93 s（6 曲线） | **6/6 命中真因子 `54217`** |
| `ord2048_p0` | PARAM0 / `2^2048+981` | `B2=1e8, eds` | `eds_gpu` (`D=4290`) | 0.980 s | 1.46 s | PASS (`bad_factors=0`) |
| `ord2048_p0` | PARAM0 / `2^2048+981` | `B2=1e8, auto` | `tree_gpu_batched` | 0.869 s | 1.49 s | PASS（普通模数正确走 `poly`） |
| `m4423_ed` | Edwards / `2^4423-1` | `carrier=4423, B2=1e9, auto` | `eds_gpu` (`D=14190`) | **1.208 s** | **1.80 s** | PASS（自动触发 EDS，快于 `poly`） |
| `m4423_ed` | Edwards / `2^4423-1` | `carrier=4423, B2=1e9, poly` | `tree_gpu_batched` | 1.385 s | 2.01 s | PASS |
| `m9689_ed` | Edwards / `2^9689-1` | `carrier=9689, B2=1e9, eds` | `eds_gpu` (`D=14190`) | **1.707 s** | **2.21 s** | PASS（**快于 `poly` 1.27×**） |
| `m9689_ed` | Edwards / `2^9689-1` | `carrier=9689, B2=1e9, poly` | `tree_gpu_batched` | 2.170 s | 2.80 s | PASS |

### 9.5 架构与回归验证

- `python -B test/architecture/test_main_flow_boundaries.py --output build_local/test/arch_cuda_eds`：`include_cycles=0`, `public_private_edges=0` 通过。
- `python -B test/run.py quick`：8/8 通过。

### 9.6 路线 A 后续优化观察（进入下一阶段）

1. **自动选轮 `select_gpu_eds_wheel_D` 校准**：在 `M9689, B2=10^9` 上当前自动选出 `D=14190`（`1.59s`），而手选 `D=30030` 仅 `1.42s`（因为 `D=14190` 的 `final` 巨步段翻倍），调准 `select_gpu_eds_wheel_D` 中 `final` 递推权重可立省 ~12%–15%。
2. **Type 20 NTT 批乘接入（不硬编码 10K）**：以 `p >= 9600`（梅森承载且批量足够）作为冷启动先验，保留环境变量/运行时调优覆盖，应对不同 SM 架构与 FFT 长度台阶效应。
3. **`eds_coop_psi_kernel` 寄存器/栈帧压缩 & Final Shift 跨块递推续接**。

---

## 10. M5（路线 A）：吞吐量与开销深度优化实测

本轮针对 RTX 4060 Laptop（GPU 1，SM 8.9）上的真实瓶颈逐项实施并对照验证：

### 10.1 逐项优化与实测结论

| 优化项 | 改动位置 | 实测结论 | 采纳状态 |
|---|---|---|---|
| **Opt 1a：`eds_coop_rec_kernel` 4 寄存器移位** | `eds_coop_kernels.cuh` | 展开 `x[4]` 动态索引为 `x0..x3` 标量寄存器移位，`rec` 稳定提速 ~1%–2% | **已保留** |
| **Opt 1b：`eds_coop_psi_kernel` Shared Memory 滑动窗口** | `eds_coop_kernels.cuh`, `eds_coop_tier_impl.cuh` | 栈帧从 `1616B → 696B`，但寄存器从 `167 → 207` 且 32KB SMEM 限制 Occupancy，导致 `psi` 退化 ~30%（原版 L1 缓存命中 Local Memory 配合低寄存器占用反而更快） | **已回退**（记录反面证据） |
| **Opt 2：`gpu_eds_build_home` 全局预批量 `psi` 合并** | `eds_engine.cpp` | 将整个 Home 构建阶段 ~20–30 次半空载小波次 `compute_psi` 与 `all_neg_c` 合并为 **1 次满载波次**；`home` 暴降 **20%–37%**，`M9689 1e9` `1424 ms → 1108 ms`（**1.28×**） | **已合入** |
| **Opt 3：Final Shift 自适应批量粗链起点生成** | `eds_context.h/.cpp`, `eds_engine.cpp` | 新增 `compute_batched_coarse_starts`（支持 `ch <= 512`），按总块数自适应选择 `seg` 使总粗链数落在 `64..96`，把多块巨步的 `psi_single` 削减 **8×–12×**；`M9689 1e10` `psi` `1124 → 696 ms`（**-38%**），总耗时 `2951 → 2451 ms` | **已合入** |
| **Opt 4：校准 `select_gpu_eds_wheel_D` 成本权重** | `eds_engine.cpp` | `home_work` 权重比从 `42 → 14`，生产 `D=0` 在 `B2=1e9` 自动命中 `D=30030`、在 `B2=1e10` 自动命中 `D=46410` | **已合入** |
| **Opt 5：`batch_invert` 宽位 Type 20 树乘接入** | `eds_context.h/.cpp` | 梅森承载 `p >= 9600`（支持 `ECM_EDS_TYPE20_MIN_BITS` 环境变量覆盖，不硬编码 10K）且 `pairs >= 256` 时复用 `stage2_type20::multiply_baby_pairs` | **已合入** |

### 10.2 路线 A 优化前后内核基准对比（`test_cuda_eds_e2e.exe --device 1`，RTX 4060 Laptop）

| 用例 | 路线 A 前（M3/M4） | **路线 A 后（M5）** | 路线 A 自身提速 | `psi` 降幅 |
|---|---:|---:|---:|---:|
| `M521, D=2310, B2=1e7` | 78.9 ms | **42.3 ms** | **1.87×** | — |
| `M1279, D=2310, B2=1e7` | 140.8 ms | **79.1 ms** | **1.78×** | — |
| `Ordinary 4096b, D=2310, B2=5e7` | 813.9 ms | **658.9 ms** | **1.24×**（vs CPU **6.3×**） | — |
| `M4423, D=30030, B2=1e9` | 949.7 ms | **734.1 ms** | **1.29×** | 503 → **308 ms** (-39%) |
| `M9689, D=30030, B2=1e9` | 1423.8 ms | **1102.2 ms** | **1.29×** | 754 → **455 ms** (-40%) |
| `M11213, D=30030, B2=1e9` | 2011.5 ms | **1551.7 ms** | **1.30×** | 1033 → **624 ms** (-40%) |
| `M4423, D=46410, B2=1e10` | 2002.1 ms | **1638.2 ms** | **1.22×** | 779 → **474 ms** (-39%) |
| `M9689, D=46410, B2=1e10` | 2951.2 ms | **2448.5 ms** | **1.21×** | 1124 → **698 ms** (-38%) |
| `M11213, D=46410, B2=1e10` | 4064.6 ms | **3399.3 ms** | **1.20×** | 1543 → **957 ms** (-38%) |

### 10.3 生产 `build_local/cuda/bin/ecm.exe` 1v1 端到端对照（RTX 4060 Laptop，GPU 1）

| 场景（Edwards 梅森承载） | `auto` 自动选轮 | **`eds_gpu` 引擎耗时** | **`poly` 引擎耗时** | **引擎提速** | **`eds_gpu` 曲线 `seconds`** | **`poly` 曲线 `seconds`** | **端到端曲线提速** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M4423, B2=1e9` | `D=30030` | **0.782 s** | 1.109 s | **1.42×** | **0.979 s** | 1.507 s | **1.54×** |
| `M9689, B2=1e9` | `D=30030` | **1.121 s** | 1.806 s | **1.61×** | **1.311 s** | 2.283 s | **1.74×** |
| `M4423, B2=1e10` | `D=46410` | **1.693 s** | 2.285 s | **1.35×** | **1.832 s** | 2.633 s | **1.44×** |
| `M9689, B2=1e10` | `D=46410` | **2.484 s** | 4.524 s | **1.82×** | **2.614 s** | 5.036 s | **1.93×** |
