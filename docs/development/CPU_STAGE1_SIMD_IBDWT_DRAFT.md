# CPU Stage 1 `SimdIbdwt` 原生 C++ 后端开发草稿

> 临时开发草稿，记录架构规划、开发轮次、模块变更、MSVC 代码生成优化、Windows 实测性能与验证证据。开发完成后按仓库规则提炼至正式文档并提示用户处理草稿（不自动删除）。

## 1. 目标与范围确认

- **目标**：参考第三方 [`zinkkkk/mersenne-avx-ecm`](../reference/MERSENNE_AVX_ECM.md) 的跨曲线 SIMD 批量浮点 IBDWT 算法，在 Windows（兼顾跨平台 C++17）上实现原生 C++ CPU Stage 1 计算后端 **`SimdIbdwt`**，零新增第三方依赖（仅依赖标准 C++17、`<immintrin.h>` 与现有 GMP）。
- **曲线支持**：
  - 首期实现 **Edwards**（无扭曲 $a=+1$: $x^2+y^2=1+dx^2y^2$），完整复用 ECM-ELF 现有的 Atkin–Morain `sigma`（`ecm_edwards::CurveSeed`）与 `EdwardsNafPlan`（$48\,\mathrm{lcm}(1,\dots,B_1)$），确保与 `GmpScalar`、`IfmaSimd`、`Gwnum`、CUDA/OpenCL NTT 产出逐比特一致的末点与相同因子。
  - 底层算术层 `src/cpu/arithmetic/ibdwt/` 与曲线模型解耦，为后续扩展 Montgomery PARAM0 / P−1 预留清晰接口与数据结构（`DwtScalarPlan`、`mul_mod_mersenne_*`、`sqr_mod_mersenne_*`、`SimdIsa` 运行时探测），本轮不实现其他曲线。
- **配置与策略**：
  - `cpu_implementation` 新增关键字 **`simd_ibdwt`**，支持单值与位宽切片策略（如 `simd_ibdwt[:15000], gwnum[15000:], auto[]`）。
  - **`auto` 默认路由** 在完成 Windows 原生同机性能验证后接入。
- **不包含**：不引入 FLINT 3.7-dev / MPFR / Rust，不修改 Stage 2（继续沿用现有 `EDS-GW` / `gwpoly` / `libecm`）。

## 2. 架构与已落地模块

严格遵循 `AGENTS.md` 与 `test/architecture/test_main_flow_boundaries.py` 边界要求：

| 层次 | 路径 | 职责 |
|---|---|---|
| 公共选择与能力契约 | `include/ecm/stage1/selection.h`, `src/common/stage1/selection.cpp`, `src/common/stage1/task.cpp` | `CpuImplementation::SimdIbdwt = 4`、`simd_ibdwt` 与切片解析、`CpuImplementationCapabilities` 能力字段、`auto` 默认路由与 Edwards 检查点跨后端互通 |
| 曲线无关 SIMD IBDWT 算术层 | `src/cpu/arithmetic/ibdwt/{ibdwt_plan.h,ibdwt_plan.cpp,ibdwt_simd_traits.h,ibdwt_kernel_impl.inl,ibdwt_dispatch.h,ibdwt_dispatch.cpp,ibdwt_avx2.cpp,ibdwt_avx512.cpp}` | 平滑长度表（$N=2m\cdot 2^a, m\in\{1,3\}$，跳过慢速 $m=5$）、CPUID+XCR0 运行时探测、AVX2（4 路）/AVX-512（8 路）隔离编译单元、加权前/逆变换、4 带并行平衡进位与舍入误差守卫（`< 0.25`）、环乘/平方与 Edwards 点算术内核 |
| Edwards Stage 1 适配与工作流 | `src/cpu/stage1/edwards/{ibdwt_edwards.h,ibdwt_edwards.cpp,workflow.cpp}`, `src/cpu/stage1/montgomery/workflow.cpp`, `src/cpu/stage1/cpu_runtime.cpp` | `mersenne_arithmetic_bits` 余因子承载（$13\le p\le 65536$，余因子 $p\le \lfloor 1.5\cdot\mathrm{bitlen}(N)\rfloor$）、4 档自动升档舍入恢复、按 4/8 路分批、内存预算、进度条/检查点断点续算与小因子退化标量回退 |
| 配置、CLI 与构建 | `config/ecm_options.json`（及生成器同步的 `src/io/generated/*`、`docs/ECM_TOML_REFERENCE.*.md`、`src/gui/v2/generated/business_options.h`）、`src/application/stage1/arguments.cpp`、`tools/build/internal/sources.cmake`、`CMakeLists.txt` | 配置元数据与英中文档、CLI `--help` 说明、独立 TU `/arch:AVX2` 与 `/arch:AVX512`、`_stage1_identity` 摘要更新 |
| 单元测试 | `test/backend/cpu/cpu_stage1_ibdwt_check.cpp`, `test/stage1/stage1_selection_test.cpp`, `test/CMakeLists.txt` | AVX2/AVX-512 环乘/平方（15 个梅森宽度 61..19937）、18 组 Edwards Stage 1（含余因子与断点续算）对标 GMP 标量、切片策略与 `auto` 路由单测 |

### 关键设计决策

1. **跳过慢速 `ODD_M = 5`**：根据 WSL2 20,000 位实测（见 [MERSENNE_AVX_ECM.md](../reference/MERSENNE_AVX_ECM.md)），`ODD_M = 5`（160/320/640 点）存在明显寄存器溢出与性能断崖。长度表仅保留 `ODD_M ∈ {1, 3}`（$8 \le N \le 262144$）。
2. **余因子承载与退化处理**：算术在完整 $M_p = 2^p - 1$ 上执行；`build_table_simd` 中的 Montgomery 批量求逆、退化判定、最终 $(Z+Y:Z-Y)$ 投影与 GCD 均在目标模数 $N$ 上执行。若批内任意曲线分母在 $N$ 上不可逆（命中极小因子），通过 `BatchStatus::SetupNonUnit` 回退到 `workflow.cpp` 现有 `run_exceptional()` 逐条用标量路径完成，不丢因子。
3. **跨后端检查点互通**：进度回调按 `ED_SOA_PROGRESS_BITS`（16384）导出归一化至 `mod N` 的 `(Rx, Ry, Rz)`，复用 `ecm_edwards_write_stage1` / `ecm_edwards_read_stage1` 格式，并在 `src/common/stage1/task.cpp` 中声明 Edwards `SimdIbdwt` 与 `GmpScalar` / `Gwnum` 检查点互通。
4. **Windows MSVC 跨指令集隔离**：基线代码保持默认编译选项，运行时在 `ibdwt_dispatch.cpp` 通过 `__cpuid`/`__cpuidex` + `_xgetbv(0)` 检查 OS 对 YMM（XCR0[2:1]）和 ZMM（XCR0[7:5]）的支持与 `AVX2+FMA`/`AVX-512F+DQ`；支持诊断环境变量 `ECM_IBDWT_ISA=avx2|avx512`。仅 `ibdwt_avx2.cpp` 使用 `/arch:AVX2`，仅 `ibdwt_avx512.cpp` 使用 `/arch:AVX512`。

## 3. 开发轮次记录

### Round 0（2026-12-23）：需求确认与草稿建档
- 确认范围：仅 Stage 1 `SimdIbdwt`（Edwards + 算术层通用预留）、配置名 `simd_ibdwt`、`auto` 路由置于 Windows 原生性能验证之后。

### Round 1（2026-12-23）：算术层、Edwards 接入、配置生成与端到端对拍
- 实现 `src/cpu/arithmetic/ibdwt/` 与 `src/cpu/stage1/edwards/ibdwt_edwards.{h,cpp}` 并接入 `workflow.cpp`、`selection.cpp`、`cpu_runtime.cpp`、`task.cpp`、`ecm_options.json`、`sources.cmake`、`CMakeLists.txt`。
- 运行 `generate_ecm_config.py`（9 文件）与 `generate_gui_v2_state.py`（`src/gui/v2/generated/business_options.h`）。
- 完整本地构建 `tools/build/build_local.ps1 -Component OpenCl` 零警告通过（263 文件校验）。
- `cpu_stage1_ibdwt_check.exe`、`stage1_selection_test.exe`、`test_main_flow_boundaries.py`、`test/run.py quick`（7/7）、`ecm.exe` 实跑对拍（`M127, M461, M5003, M7001, M14401, M19937` 的 AVX-512/AVX2 与 `scalar` 逐比特一致）及 worktodo 队列余因子切片路由（`M5003/10007 -> simd_ibdwt`、`M12511 -> gwnum`）全部通过。

### Round 2（2026-12-23）：MSVC 汇编剖析与代码生成优化
- **首版瓶颈诊断**：在 Ryzen AI 9 HX 370（Windows 11，平衡电源计划）1P 核（`CPU 0`）初测发现首版 MSVC `simd_ibdwt` 比预期慢约 1.8×–2.5×，且 `ODD_M = 1` 档位上 AVX-512 反而慢于 AVX2。导出 `ibdwt_avx512.asm` 后定位到三处 MSVC 聚合结构体代码生成缺陷：
  1. **128B `struct ComplexV { __m512d re, im; }` 值拷贝栈往返**：MSVC 对每次 `const auto x = ptr[i]` 生成 `vmovups zmm0 -> vmovaps [rbp] -> vmovupd zmmN`，在 `combine_madd_eh` 单次迭代中产生 16 次多余栈往返与存储转发停顿。
  2. **结构体赋值与 `std::array<ComplexV, 4>` 返回值拆分存储**：MSVC 将 `row[j] = y[0]` 降级为 `vmovups ymm` + `vextractf64x4`，使 `fft32` 膨胀至 3,914 行 / `sub rsp, 2600` / 81 次栈访问。
  3. **`fft16` 栈数组安全 cookie 与 `inverse_and_normalize` 跨调用存活寄存器**：`ComplexSlot tmp[16]` 触发 `/GS` 的 `call __security_check_cookie` 与 2,048B 栈流量；`c0..c3, err_re, err_im` 在 FFT 调用前初始化导致 MSVC 保存全部 `xmm6..xmm15` 并反复溢出到栈。
- **优化措施**（`ibdwt_simd_traits.h`、`ibdwt_kernel_impl.inl`）：
  1. 内存布局改为纯对齐 `double` 数组 `ComplexSlot<Traits>`，所有热循环读写通过显式 `_mm512_load_pd`/`_mm512_store_pd`（`_mm256_load_pd`/`_mm256_store_pd`）完成，彻底杜绝聚合拷贝与 `vextractf64x4`（全文 `vextractf64x4 = 0`）。
  2. `radix4` / `radix4_neg3` / `radix3` / `emit_folded` 改用输出引用参数，全部热指针加 `IBDWT_RESTRICT`，`norm_val`/`bnd_step` lambda 改为 `IBDWT_FORCEINLINE` 静态模板函数。
  3. `fft16` 展开为 16 个标量 `ComplexV` 局部变量（消除 `tmp[16]` 与 `__security_check_cookie`），`inverse_and_normalize` 将 `c0..c3, err_re, err_im` 初始化移至子 FFT 调用之后，`OddM = 3` 补充 `pow2_m == 64` 直通分支。
- **汇编与速度收益**：
  - `fft32`: `3914L / stack=81 / rsp=2600` → `2040L / stack=3 / rsp=136`；`prepared_product_into` / `spectral_square`: `stack=0`；`combine_madd_eh`: `stack=64 -> 2`；`inverse_and_normalize<OddM=3, CheckErr=false>`: `stack=1, xmm=0`。
  - 实测速度：`M2539` `3.477 -> 1.809 s/c`（**1.92×**），`M5003` `7.107 -> 4.654–4.825 s/c`（**1.5×**，相对同机 GWNUM 从 1.40× 提升至 **1.74×–1.83×**），`M8191` `14.97 -> 9.62 s/c`（**1.56×**），`M16319` `32.84 -> 20.61 s/c`（**1.59×**），且全部 19 个位宽上 AVX-512 稳定快于 AVX2（`1.14×–1.93×`）。

### Round 3（2026-12-23）：Windows 原生 1P/4P 交叉点矩阵实测

测试环境：AMD Ryzen AI 9 HX 370（Windows 11，平衡电源计划），绑定前 4 个 Zen 5 大核（1P = `CPU 0`，4P = `CPU 0,2,4,6`），`ecm.exe` 本地 OpenCl 产物，启用独立临时指数缓存（`data/experiments/simd_ibdwt_dev/exp_cache`），每点 2 轮中位数，折算至 $B_1 = 1{,}000{,}000$ 的秒/曲线。原始证据：`data/experiments/simd_ibdwt_dev/win_crossover_opt.csv` 与 `win_4p_scaling.csv`。

#### 3.1 单 Zen 5 大核（`CPU 0`）交叉点矩阵（秒/曲线 @ $B_1=10^6$）

| $p$ | FFT | $B_1$ | `simd_ibdwt` AVX-512 (8c) | `simd_ibdwt` AVX2 (4c) | `ifma` (8c) | `gwnum` (2c) | `scalar` (2c) | 胜出 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 127 | 8 | 300,000 | 0.246 | 0.474 | **0.236** | 6.528 | 0.886 | `ifma`（无 IFMA 时 `ibdwt2` 快 `scalar` 1.87×） |
| 251 | 16 | 300,000 | 0.329 | 0.558 | **0.284** | 7.087 | 0.988 | `ifma`（无 IFMA 时 `ibdwt2` 快 `scalar` 1.77×） |
| 521 | 32 | 300,000 | 0.577 | 0.849 | **0.466** | 2.938 | 1.173 | `ifma`（无 IFMA 时 `ibdwt2` 快 `scalar` 1.38×） |
| 919 | 48 | 300,000 | **0.674** | 1.052 | 0.778 | 5.430 | 2.077 | `simd_ibdwt`（1.15× vs `ifma`，8.06× vs `gwnum`） |
| 1279 | 64 | 200,000 | **1.078** | 1.650 | 1.222 | 4.399 | 3.136 | `simd_ibdwt`（1.13× vs `ifma`，4.08× vs `gwnum`） |
| 1789 | 96 | 200,000 | **1.457** | 2.221 | 2.205 | 5.171 | 4.572 | `simd_ibdwt`（1.51× vs `ifma`，3.55× vs `gwnum`） |
| 2539 | 128 | 200,000 | **1.809** | 2.654 | 3.694 | 5.182 | 7.649 | `simd_ibdwt`（2.04× vs `ifma`，2.86× vs `gwnum`） |
| 3001 | 192 | 200,000 | **3.008** | 4.306 | 4.427 | 7.202 | — | `simd_ibdwt`（1.47× vs `ifma`，2.39× vs `gwnum`） |
| 3391 | 192 | 200,000 | **3.151** | 4.192 | 13.960 | 7.903 | — | `simd_ibdwt`（4.43× vs `ifma`，2.51× vs `gwnum`） |
| 4003 | 256 | 100,000 | **4.427** | 5.531 | 8.593 | 8.997 | — | `simd_ibdwt`（1.94× vs `ifma`，2.03× vs `gwnum`） |
| 5003 | 256 | 100,000 | **4.825** | 5.499 | 11.309 | 8.407 | — | `simd_ibdwt`（2.34× vs `ifma`，1.74× vs `gwnum`） |
| 6011 | 384 | 100,000 | **6.596** | 8.680 | 14.575 | 11.154 | — | `simd_ibdwt`（2.21× vs `ifma`，1.69× vs `gwnum`） |
| 7001 | 384 | 100,000 | **7.122** | 9.238 | 18.870 | 10.123 | — | `simd_ibdwt`（2.65× vs `ifma`，1.42× vs `gwnum`） |
| 8191 | 512 | 100,000 | **9.615** | 12.856 | — | 10.024 | — | `simd_ibdwt`（1.04× vs `gwnum`） |
| 9689 | 512 | 100,000 | **9.328** | 12.688 | — | 12.357 | — | `simd_ibdwt`（1.32× vs `gwnum`） |
| 12511 | 768 | 50,000 | **15.788** | 20.753 | — | 19.005 | — | `simd_ibdwt`（1.20× vs `gwnum`） |
| 14401 | 768 | 50,000 | **15.023** | 19.680 | — | 20.752 | — | `simd_ibdwt`（1.38× vs `gwnum`） |
| 16319 | 1024 | 50,000 | **20.614** | 27.189 | — | 21.407 | — | `simd_ibdwt`（1.04× vs `gwnum`） |
| 19937 | 1024 | 50,000 | **20.003** | 26.624 | — | 25.475 | — | `simd_ibdwt`（1.27× vs `gwnum`） |

#### 3.2 4 Zen 5 大核（`CPU 0,2,4,6`）扩展性矩阵（秒/曲线 @ $B_1=10^6$）

| $p$ | FFT | $B_1$ | `4P-32c` AVX-512 | `4P-16c` AVX2 | `4P-8c` GWNUM | `512` vs `gwnum` |
|---:|---:|---:|---:|---:|---:|---:|
| 919 | 48 | 300,000 | **0.199** | 0.326 | 1.438 | **7.21×** |
| 1789 | 96 | 200,000 | **0.468** | 0.576 | 1.318 | **2.82×** |
| 3391 | 192 | 200,000 | **0.931** | 1.323 | 2.275 | **2.44×** |
| 5003 | 256 | 100,000 | **1.506** | 2.256 | 2.663 | **1.77×** |
| 7001 | 384 | 100,000 | **2.279** | 2.833 | 3.349 | **1.47×** |
| 8191 | 512 | 100,000 | **3.077** | 4.687 | 3.714 | **1.21×** |
| 9689 | 512 | 100,000 | **3.363** | 4.266 | 3.831 | **1.14×** |
| 14401 | 768 | 50,000 | **4.754** | 6.991 | 5.979 | **1.26×** |
| 16319 | 1024 | 50,000 | 6.491 | 8.683 | **5.010** | 0.77×（多核 L3 带宽交叉点） |

> 结论：多核环境下若用户本地部署了 `gwnum.dll`，推荐显式切片策略为 `simd_ibdwt[:15000], gwnum[15000:], auto[]`；默认 `auto` 保持不隐式拉起外部 `gwnum.dll` 的既有契约。

### Round 4（2026-12-23）：接入 `auto` 默认路由与最终全量验证

基于 Round 3 实测数据，在 `include/ecm/stage1/selection.h`、`src/common/stage1/selection.cpp`、`src/cpu/stage1/cpu_runtime.cpp` 与 `src/cpu/stage1/edwards/workflow.cpp` 统一接入 `auto` 路由规则（直跑与队列共用同一套 `resolve_cpu_implementation`）：

- 仅当 `curve == Edwards`、`simd_reduction == Auto`、`has_ibdwt_isa == true`、`ibdwt_mersenne_bits != 0` 时纳入 `SimdIbdwt` 候选；Montgomery 与非梅森输入完全保持原有逻辑。
- **宽模数（`modulus_bits > 10240`）**：直接路由至 `SimdIbdwt`（即使单曲线或无 AVX512-IFMA 的 AVX2 处理器也可执行，不再因缺少 IFMA 失败）。
- **固定位宽（`modulus_bits <= 10240`）**：
  - 具备 AVX512-IFMA 时：`modulus_bits >= 768 && curves >= ibdwt_lanes`（AVX-512 为 8 曲线）路由至 `SimdIbdwt`；`< 768` 位保留 `IfmaSimd`（实测 `127..521` 位更快）；不足满批保留 `GmpScalar`。
  - 无 AVX512-IFMA（如 AVX2+FMA 处理器）时：全位宽满足 `curves >= ibdwt_lanes`（AVX2 为 4 曲线）即路由至 `SimdIbdwt`（实测全位宽快于 `GmpScalar` `1.38×–2.88×+`）；不足 4 曲线保留 `GmpScalar`。
- 同步更新 `config/ecm_options.json` 与 `src/application/stage1/arguments.cpp`，并运行 `generate_ecm_config.py` 与 `generate_gui_v2_state.py`。

## 4. 验证证据清单

| 验证项 | 命令 / 产物 | 结果 |
|---|---|---|
| 本地 OpenCl 完整构建 | `tools/build/build_local.ps1 -Component OpenCl` | PASS（263 文件校验，0 警告） |
| 架构边界检查 | `test/architecture/test_main_flow_boundaries.py --output data/experiments/simd_ibdwt_dev/boundaries_final` | PASS（722 文件，`include_cycles=0`, `public_private_edges=0`） |
| 仓库快捷测试套件 | `python -B test/run.py quick` | PASS（7/7：`support.runner`, `architecture.boundaries`, `io.config.metadata`, `io.config.migration`, `io.generated`, `gui.v2.state`, `gui.v2.localization`） |
| 选择与 `auto` 策略原生测试 | `build_local/test/ibdwt_native/stage1_selection_test.exe` | PASS |
| IBDWT 算术与 Stage 1 对拍测试 | `build_local/test/ibdwt_native/cpu_stage1_ibdwt_check.exe` | PASS（AVX2 + AVX-512 共 30 组环算术 + 18 组 Edwards Stage 1 含余因子与断点续算） |
| `ecm.exe` 端到端对拍与 `auto` 路由验证 | `verify_live_parity.py` + `verify_auto_and_live.py` | PASS（`M127/461/5003/7001/14401/19937` AVX-512 & AVX2 与 `scalar` 逐曲线等价；直跑 `auto` 路由、余因子队列 `auto`、`simd_ibdwt[:15000], gwnum[15000:], auto[]` 切片全通过） |
| CLI 合同套件 | `python -B test/run.py application.cli` | PASS（1/1） |
| GWNUM Stage 1 回归测试 | `test/backend/cpu/test_cpu_gwnum_stage1.py --exe build_local/opencl/bin/ecm.exe --output data/experiments/simd_ibdwt_dev/gwnum_reg` | PASS（15/15 场景全部通过，零回归） |

### Round 5（2026-12-23）：核心 7 20K 主图规范基准与正式文档沉淀

- 为 `src/cpu/arithmetic/ibdwt/ibdwt_kernel_impl.inl` 补齐与 `ifma`/`scalar` 一致的 `ECM_EDWARDS_NAF_TIMING=1` 纯主循环计时钩子，并重建本地 OpenCL/CPU 产物（`ecm.exe` SHA-256 前缀 `f9868284f57e`）。
- 新增可复用采集脚本 `tools/bench/stage1/bench_cpu_simd_ibdwt_20k.py` 与 Edwards 主图风格绘图脚本 `tools/bench/stage1/plot_cpu_simd_ibdwt_20k.py`，默认绑定逻辑 CPU 7，完成 35 档 `< 20K` 位（`M61–M19937`）五后端（`simd_ibdwt` AVX-512/AVX2、`ifma`、`gwnum`、`scalar`）各两轮独立进程采集，原始数据归档于 `data/experiments/stage1_cpu_simd_ibdwt_20k_core7/`，图表输出至 `data/figures/stage1_cpu_simd_ibdwt_20k/` 并同步副本到 `docs/performance/attachments/`。
- 现状架构与核心 7 20K 性能基线已正式提炼至 `docs/architecture/STAGE1.md` 与 `docs/performance/STAGE1.md#cpu-simd_ibdwt-20k-单核基准`，本草稿按规范保留待用户决定后续归档或清理。

## 5. 后续可选演进（未纳入本轮）

- 性能优化轮次：以 `docs/performance/STAGE1.md#cpu-simd_ibdwt-20k-单核基准` 为基线，优先针对 `768`/`1024` 点 FFT 台阶下沿（与 `gwnum` 的交叉区间）、更细长度台阶（或更优蝶形/进位内核）以及缓存与字典布局开展优化。
- 其他曲线扩展：`src/cpu/arithmetic/ibdwt/` 已预留曲线无关的 DWT/FFT/进位/环乘平方原语，后续可按需接入 Montgomery PARAM0（ladder / PRAC）或 Stage 1 P−1。
