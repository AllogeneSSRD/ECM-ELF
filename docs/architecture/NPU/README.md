# NPU 技术路线与 XDNA 2 精确整数计算

资料核对日期为 2026-12-03。设备分析针对本机 ASUS TUF Gaming A14 的 Ryzen AI 9 HX 370（Strix Point）。厂商横向比较采用有公开资料的代表型号。文中的硬件规格、算法边界和实验设计分别注明依据。本机原生原型已验证 Montgomery 模乘与 PARAM3 Stage1，以及 16 位和 31 位素数域的正逆 NTT、融合卷积与 CRT 整数乘法。[模乘原型](../../development/NPU_MONTGOMERY_DRAFT.md) · [PARAM3 Stage1 原型](../../development/XDNA_PARAM3_STAGE1_DRAFT.md) · [NTT 原型与实测](../../development/NPU_NTT12289_DRAFT.md)

本机使用率、估算功耗、调度与 tile 事件的实测数据、复现命令及 GUI 接入见 [NPU 性能监控](TELEMETRY.md)。

## 1. 各家 NPU 的技术路线

NPU 通常把大量乘加单元与片上存储和数据搬运引擎组合起来。横向比较重点看**乘加单元如何供数、哪些指令能由开发者编程、哪些中间量能留在片上**。矩阵阵列、向量处理器、显式数据流和专用算子流水线可以出现在同一芯片内。TOPS 需要连同数据类型、稀疏条件、MAC 计数方式和功耗状态阅读。带进位和内存置换的精确整数程序要按实际工作量评估。

| 厂商与代表 | 公开硬件路线 | 擅长方向与开发入口 |
| --- | --- | --- |
| **AMD XDNA 2**，Ryzen AI 9 HX 370 | 源自 Xilinx AI Engine 的二维空间数据流阵列。计算 tile 内有可编程标量和 SIMD 向量处理器，另有内存 tile、可配置流交换和 DMA。程序可显式分配工作和数据路径。 | 高复用矩阵与卷积、流水型信号处理，以及数据形状稳定的自定义整数计算。模型部署用 Ryzen AI 软件栈，自定义 tile 程序可用 IRON、AIE C++、MLIR-AIE 与 XRT。[AMD 架构](https://www.amd.com/en/technologies/xdna.html) · [IRON 编程指南](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/) |
| **Intel NPU 4 / 5**，Core Ultra 200V / Series 3 | Lunar Lake 的 NPU 4 公开为 6 个 NCE tile，共 12 个 SHAVE DSP、约 12k INT8 MAC、9 MB 近计算存储。NCE 用矩阵/DPU 路径承担主体计算，以 DSP 处理激活与其他向量工作。Panther Lake 公布 NPU 5 和最高 50 TOPS，此处的 NCE 数字取自 Lunar Lake。 | PC 摄像头、语音和定形状的端侧模型推理。OpenVINO 的 NPU 插件经编译器处理模型图，实际算子放置和支持精度按目标代际确认。[200V 数据手册 §9](https://cdrdv2-public.intel.com/829568/829568-004.pdf#page=69) · [Series 3 数据手册](https://cdrdv2-public.intel.com/872188/872188-001.pdf#page=18) · [OpenVINO NPU](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) |
| **Qualcomm Hexagon NPU**，Snapdragon 手机与 PC | 从 Hexagon DSP 演进。标量 VLIW 负责控制，HVX 负责向量运算，配合张量或矩阵加速及片上存储。公开的 Hexagon C/C++ 与 HVX 路径可承载自定义算子，张量单元的使用方式随芯片和软件栈变化。 | 端侧视觉、语音、生成式推理和信号处理。模型路径用 Qualcomm AI Engine Direct 等运行库。Qualcomm 与 XNNPACK 的工作展示了将算子实现编译至 Hexagon 的路线。[Hexagon 架构](https://www.qualcomm.com/processors/hexagon) · [XNNPACK on Hexagon](https://www.qualcomm.com/developer/blog/2026/03/bringing-xnnpack-hexagon-npu) |
| **Apple Neural Engine（ANE）**，M4 等 | Apple SoC 的专用神经网络引擎。M4 的公开规格为 16 核，最高 38 TOPS。公开软件入口以 Core ML 模型图和计算单元选择为主。Apple 的工程案例说明张量布局、切分与数据移动会显著影响 ANE 的利用率。 | 图像、音频和 Transformer 推理。开发者可按 Core ML 的约束重排图与张量。公开资料的粒度适合模型映射，底层任意宽整数内核的能力需要另外取证。[M4 规格](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/) · [Apple ANE Transformer 实践](https://machinelearning.apple.com/research/neural-engine-transformers) · [Core ML 计算单元](https://developer.apple.com/documentation/coreml/mlcomputeunits) |
| **Google Tensor TPU / Coral Edge TPU**，Pixel 10 / Coral | Tensor G5 把 TPU 作为手机 SoC 中的专用模块，与 ISP、CPU、GPU 等协同。Coral 则是面向量化图的独立边缘推理芯片，文档公开了编译器约束及 8 位整数量化要求。两者是不同产品。 | Pixel 面向设备端视觉、语音和 Gemini Nano。Coral 擅长合规量化图上的低功耗边缘推理。Google Cloud TPU 另有公开的 MXU 脉动阵列架构，适合大批量训练和推理，其阵列参数不作为 Pixel 的规格依据。[Tensor G5](https://blog.google/products-and-platforms/devices/pixel/tensor-g5-pixel-10/) · [Coral 模型约束](https://coral.ai/docs/edgetpu/models-intro/) · [Cloud TPU 架构](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) |
| **MediaTek NPU 990**，Dimensity 9500 | 公开方案将高性能生成式 NPU 与低功耗常开 NPU 并置。厂商披露了 Transformer 专用处理、模型数据压缩，以及低功耗子系统的存算一体（CIM）路线。 | 高性能单元面向移动生成式模型和图像处理，低功耗单元面向常开推理。CIM 的公开资料不足以建立任意整数操作的性能模型。[Dimensity 9500 NPU](https://www.mediatek.com/dimensity-9500) · [MediaTek 技术摘要](https://www.mediatek.com/hubfs/MediaTek%20Assets/Pdfs/Infographics/D9500%20Infographic-%2019th%20September.pdf) |
| **Samsung Exynos NPU**，Exynos 2600 | 集成在移动 SoC 内的神经网络引擎，公开产品资料主要披露生成式 AI、功耗和延迟方向。可核对的信息以产品层为主，缺少逐 tile 数据与通用整数内核接口依据。 | 面向端侧生成式 AI 和移动视觉。产品页所列游戏超分功能归在 Xclipse GPU 部分，评估时需分别看 GPU 和 NPU。[Exynos 2600 产品资料](https://semiconductor.samsung.com/processor/mobile-processor/exynos-2600/) |
| **NVIDIA DLA**，Jetson Orin 上的推理路径 | 面向神经网络推理的专用算子流水线。公开 NVDLA IP 架构包括卷积缓冲、MAC、累加与后处理。Jetson 实际可部署的算子和精度以对应 TensorRT 版本的清单为准。 | 适合符合约束的卷积、池化和激活子图，将部分推理工作从 GPU 卸载。通用 CUDA 程序和 Tensor Core 属于同机 GPU 的开发路径。[NVDLA 硬件参考](https://nvdla.org/hw/v1/hwarch.html) · [TensorRT DLA 算子限制](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html) |
| **Arm Ethos-U85**，嵌入式 NPU IP | 按 SoC 配置缩放的矩阵 MAC 阵列。公开配置为 128–2,048 MAC 单元，Vela 把量化子图编译为命令流，和主控共享或分配片上内存。 | 低功耗 MCU/边缘视觉、音频和受支持的小型 Transformer。性能依赖实际 MAC 配置、SRAM 模式与可下放的图段。[Ethos-U85 技术概览](https://support.arm.com/compute-ip/ethos-u85) · [Vela 部署流程](https://learn.arm.com/courses/executorch-on-arm/ethos-u-acceleration/prepare-for-ethos-u-deployment/ethos-u-deployment-workflow/) |
| **华为 Ascend**，Atlas A2 公开编程模型 | AI Core 将矩阵 **Cube**、逐元素 **Vector**、负责控制与地址计算的 **Scalar**，以及片上缓冲和 MTE 数据搬运单元结合。各产品的实际核心组合以具体规格为准。 | 训练和推理的矩阵、向量融合。Ascend C 支持按 CopyIn、Compute、CopyOut 等阶段开发算子，使数据布局、分块和流水线可控。[CANN AI Core 基础架构](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md) |
| **Tenstorrent Tensix**，独立 AI 加速器 | 多个带本地存储的 Tensix core 通过 NoC 相连。TT-Metalium 公开 RISC-V 处理器、矩阵/向量单元和数据搬运接口。 | 并行矩阵和自定义数据流算子。它与 XDNA 同样提供研究片上分块、显式搬运和多核融合的入口，具体指令和内存分配方式各自独立。[TT-Metalium](https://tenstorrent.com/en/software/tt-metalium) |

XDNA 2 与 FPGA 的联系来自 Xilinx 的技术谱系。它把预先制造的 AI Engine 核、SRAM 和流交换网络组成空间阵列。部署时可为 tile 加载指令、配置路由和 DMA，在程序层面构造硬件流水线。FPGA 的可编程逻辑则以 LUT、连线等资源实现电路，能按设计改变数据通路本身。两种编程粒度决定了 XDNA 上的任意位宽算术主要靠布局、指令组合和流水线实现。[AMD XDNA 技术沿革](https://www.amd.com/en/newsroom/press-releases/2022-6-9-amd-details-strategy-to-drive-next-phase-of-growth.html) · [AMD XDNA 架构](https://www.amd.com/en/technologies/xdna.html)

## 2. 本机 XDNA 2

### 2.1 实物、编译目标与阵列

本机设备 PCI ID 为 `1022:17F0`，XRT 显示 `NPU Strix`、BDF `[0067:00:01.1]`、`Total Columns: 8`。当前驱动 `32.0.20102.4480`、固件 `1.1.2.64`、系统 XRT `2.21.0`、Windows SDK `2.21.75`。Python `3.13.17`、MLIR-AIE `1.4.5` 与 Peano `22.0.0.2026102001+4f5df13d` 已编译上游 BF16 SAXPY，并返回 `PASS!`。本机原始记录在 `D:\AppData\RyzenAI-Dev\saxpy-validation.log`，设备产物 `final.xclbin`、`insts.bin` 和 tile ELF 在同目录的 `npu-cache` 下。此前 XRT 2.19.0 自带验证的延迟仅用于识别调度成本量级，复用到新驱动或算术内核前需要重新标定。[旧驱动受控原始记录](../../../data/experiments/xdna2_probe_20261203/xrt-validate-035409557.log) · [HX 370 规格](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-9-hx-370.html)

| 层级 | Strix Point 的编程模型 | 对内核设计的含义 |
| --- | --- | --- |
| **计算阵列** | 8 列 × 4 行，共 **32 个** AIE2P 计算 tile。MLIR-AIE 的全阵列目标为 `NPU2`，也有按列收缩的目标。Clang 目标可写作 `aie2p-none-unknown-elf`。 | 每个 tile 可运行独立 `Worker`。同一个程序实际拿到的列数取决于构建目标与分区，运行时应记录它。 |
| **计算 tile 数据存储** | 每 tile **64 KiB**，全阵列名义合计 **2 MiB**。AM027 的 AIE-ML v2 核 IP 为 8 个单端口物理 bank，每个 8 KiB。IRON 对 AIE2P 的放置模型按 4 个 16 KiB 逻辑 bank 处理，每个由两物理 bank 交织。 | FIFO、临时量、常量和栈共享 tile 容量。两路读写同一 bank 时，VLIW 与 DMA 的并行度可能下降。逻辑 bank 放置需用编译报告验证。 |
| **计算 tile 程序存储** | AM027 核 IP 给出每 tile **16 KiB** 指令存储，和数据 SRAM 独立。 | 固定尺寸应适度展开。过度展开蝶形或 CIOS 会增加代码大小，即便数据仍能放入 L1。以 tile ELF 和链接映射为准。 |
| **内存 tile** | 第 1 行，按 NPU2 模型每列 1 个，每个约 **512 KiB**，全阵列名义合计 **4 MiB**。 | 本列的分块缓存、汇聚、重排与中转。按几何位置和 DMA 端口规划数据，局部 SRAM 容量不能视为一块统一堆。 |
| **接口 tile（shim）** | 第 0 行。负责主机 DDR 和阵列之间的 DMA。 | 通过 XRT 缓冲区提交及同步。在主机共享物理内存的情况下，DDR、列间通路和 tile SRAM 的搬运仍然占用带宽。 |

表中 32 核和列布局来自 Strix 产品及 IRON 目标。物理 bank、16 KiB 指令 RAM 与端口参考来自公开的 Versal **AIE-ML v2 核 IP**，应用到 Ryzen AI 时用于指导布局与待测项目。Versal 的 PL、NoC、时钟和板级带宽取决于具体芯片，本文的本机可用带宽仍以实测为准。[AMD XDNA 2 阵列图](https://www.amd.com/content/dam/amd/en/documents/corporate/events/computex-2024-keynote.pdf#page=22) · [IRON 目标与 SRAM](https://xilinx.github.io/mlir-aie/1.4.5/skills/aie-iron-design/references/architecture/) · [核心数据内存与分 bank](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/core_data_memory/) · [AM027 tile 架构](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Tile-Architecture)

### 2.2 tile 指令流水线、阵列流水线和主机流水线

```text
CPU（XRT 提交，复用缓冲区）
  DDR 输入 → shim DMA → 列内存 tile → 计算 tile 本地银行
                                ↘ 多个 Worker 并行
  DDR 输出 ← shim DMA ← 列内存 tile ← 计算 tile 结果
                  邻接 tile 可经流交换或专用 cascade 传递适用数据
```

1. **核内流水线。** AIE-ML v2 将标量地址/循环控制、向量算术、两路加载和一路存储安排到 VLIW 指令束。编译器可把第 `i+1` 轮的读取、第 `i` 轮的乘加及上一轮结果写出交叠。AM027 给出的本地优选端口上限是加载 128 B/周期、存储 64 B/周期，取决于访问对齐、bank 分布及指令组合。以编译器的 initiation interval（II，每隔多少周期启动一轮）、寄存器溢出和 AIE trace 检查能否达到预期。CIOS 进位和 NTT 高层蝶形的依赖会拉长 II。应使用多组独立数据交错来填充空档。[AMD AIE-ML v2 代际比较](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Comparison-of-AIE-Generations) · [UG1603 VLIW 模型](https://docs.amd.com/r/en-US/ug1603-ai-engine-ml-kernel-graph/Overview) · [IRON 内核优化](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4d/)
2. **阵列流水线。** 以 `ObjectFifo` 的 `acquire/release` 建立生产者与消费者关系，依靠锁、流交换和 DMA 描述符同步。常见布置是每列先 `split` 核任务，计算后 `join`。深度为 2 的 FIFO 可让 DMA 送第 `k+1` 块的同时，当前 tile 处理第 `k` 块，有条件时再由独立通道回收第 `k−1` 块。若生产速度低于消费速度会饿核，反过来会背压。两个方向争用同一 bank、通道或 DDR 时，也会削弱重叠。直连 cascade 优先考虑固定邻接关系上的累加器数据，跨列转置先看流路由和内存 tile 的地址生成能力。[IRON 多核数据流](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-2/section-2f/) · [AM027 接口与 cascade](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Interfaces)
3. **主机流水线。** 复用已编译设备程序、XRT context 和输入输出缓冲，向同一次提交装入多个独立任务或一段有依赖的重复计算。在队列支持并且数据互不依赖时，再尝试两个批次交错提交。理想稳态的每块时间接近 `max(t_fill, t_compute, t_drain)`，前提是三个阶段可重叠且共享资源有余量。批首填充、批尾排空、主机打包和同步必须计入端到端时间。[IRON DMA 与运行序列](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-2/section-2d/) · [IRON Trace](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4b/)

### 2.3 数据类型、矩阵形状和标称吞吐

512-bit 是下表所用的向量装载宽度基准。API 可组合多个寄存器。例如已公开的 AIE2P `int32` 乘法向 `acc64` 产生 32 个结果 lane 时，需要两组典型的 16 元素输入向量。**向量 lane 数、矩阵指令的 MAC 数、累加器位宽**是三种不同的口径。[IRON 向量化指南](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4c/) · [AIE-ML v2 Intrinsics 类型](https://download.amd.com/docnav/aiengine/xilinx2025_1/aiengine_ml_v2_intrinsics/intrinsics/group__group__datatype__summary.html)

| 类型 | 典型 512-bit 向量与累加方式 | 对精确整数的意义 |
| --- | --- | --- |
| `int4` / `uint4` | 按 4 bit 打包，512 bit 对应 128 个元素。AIE API 的 XDNA2 类型表列出这两种向量类型，运算形状与稀疏编码按各指令契约核对。 | 可作为小整数点积的后续选项。大整数再拆小一档会增加 limb 数、装箱与进位工作，需按完整算法测。 |
| `int8` / `uint8` | 64 个元素，常用 `acc32`。公开 `int8` 矩阵微内核 `8×8×8` 即 512 个 MAC，需满足具体 `mmul` 指令的符号和布局条件。 | 适合 byte 或 7-bit limb 部分积，以及定常数的小矩阵。比较时计入符号调整、重排、重构和进位。 |
| `int16` / `uint16` | 32 个元素。AIE2P `int16` 矩阵内核使用 `4×4×8`，即 128 个 MAC。宽累加路径可选 `acc64`，具体 `mul/mac/mmul` 形状需查 API 和汇编。 | 15-bit 非负 limb 可直接放入有符号 16 位。16-bit 全范围要验证 unsigned 路径或使用有证明的重编码。单次 16×16 乘积可以落在 32 位无符号表示，多个乘积之和要重新定界。 |
| `int32` / `uint32` | 16 个元素。逐元素 32 位乘 32 位需要到 `acc64` 的路径。核 IP 另有 32 位乘 16 位的混合矩阵乘法模式。 | 适合 31-bit 剩余类和 32-bit limb 分块。要单测高低半字提取、进位和两个 32-bit 向量组成一个 64-bit 表示的成本。 |
| `acc32` / `acc64` | 累加器每元素分别为 32/64 位，公开 AIE-ML v2 类型分别最多有 64/32 个 lane。 | 宽累加器可以保留乘积，后续移位、取低位、取高位及舍入/饱和规则仍要明确。当前设计对通用 `uint64×uint64 → 128` 采用分 limb 路径，并以反汇编和实测验证成本。 |
| BF16 / FP32 | BF16 原生乘加，常用浮点累加器。BF16 矩阵 `4×8×8` 为 256 MAC。FP32 数据可表示，IRON v1.4.5 优化指南记录 AIE2P 的通用向量 FP32 乘法通过多个 BF16 运算组合。 | SAXPY 验证了 BF16 向量和浮点累加流程。要求逐位精确的整型进位与有限域运算使用整型路径。 |
| Block FP16、IEEE FP16、FP8、MX | AMD AIE API 的 XDNA2 行明确列出 `bfp16ebs8` / `bfp16ebs16`，分别由 8 或 16 个 8-bit 元素共用一个 8-bit 指数。该行的 `float16` 与 `mx4/mx6/mx9` 栏为空。公开 Versal AIE-ML v2 核 IP 文档另列有 IEEE FP16、FP8 和 MX 计算模式。 | 共享指数格式面向神经网络近似计算。Strix 上还没有本项目针对 IEEE FP16、FP8 或 Versal MX 指令路径的可用性验证。 |

AIE API 还在 XDNA2 行列出 `cint16` 和 `cint32` 复数整数向量。它们可用于有实部和虚部的信号处理。模数域 NTT 的数据为有限域整数，仍通过精确整数及模约简实现。普通向量、稀疏向量和矩阵 `mmul` 具有各自的合法形状，需对选中的 `T`、符号、累加器和输入布局做编译及边界测试。

[AMD AIE API 各代向量和块类型表](https://download.amd.com/docnav/aiengine/xilinx2025_2/aiengine_api/aie_api/doc/group__group__basic__types.html) · [AIE C++ 类型与矩阵形状](https://xilinx.github.io/mlir-aie/1.4.5/skills/aie-iron-design/references/architecture/) · [AM027 乘法模式](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/Functional-Overview) · [FP32 向量实现说明](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4d/)

AMD 标称 HX 370 的 NPU 峰值为 **50 TOPS**。按 INT8 执行 512 MAC/周期/tile、32 tile、1.5 GHz 示例时钟、一个 MAC 计两次操作估算，峰值约 `512 × 32 × 1.5 × 10⁹ × 2 = 49.152 TOPS`。这是规格量级的算术核对，实际频率、活跃列、矩阵填充率、带宽和温度均会影响吞吐。模乘用 `modmul/s`、NTT 用 `transforms/s` 或 `coefficient/s`，阶段运行最终用 `curves/s` 和实测 `J/curve`。[AMD HX 370 产品规格](https://www.amd.com/en/products/processors/laptop/ryzen/ai-300-series/amd-ryzen-ai-9-hx-370.html) · [AMD 工程师的 XDNA 阵列算力示例](https://archive.fosdem.org/2025/events/attachments/fosdem-2025-6641-mlir-based-data-tiling-and-packing-for-ryzen-ai-npu/slides/237958/iree_xdna_oEq4JGw.pdf#page=3)

### 2.4 对应到本机开发工具

`aie.iron` 描述 Worker、对象 FIFO 和运行序列，MLIR-AIE 负责布局、路由与设备产物，**Peano** 把 AIE C++ 核编译为 tile 指令，**XRT** 加载产物并提交。本机用 `D:\AppData\RyzenAI-Dev\Enter-RyzenAI.ps1` 进入环境。AMD 作者的早期分享将 IRON 展开为 *Interface Representations for hands-ON programming of Fast and Efficient AIE designs*，现行上游指南通常直接写 IRON。[AMD 作者的 KU Leuven 技术分享](https://micas.esat.kuleuven.be/news-events/events/unlocking-the-power-of-spatial-compute-in-the-ryzen-ai-npu) · [MLIR-AIE 编译阶段](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/compilation_stages/)

## 3. 多 limb 大整数乘法

### 3.1 仓库现状与候选顺序

`tools/RyzenAI/` 中的加减脚本在主机 NumPy 处理进位、借位和部分约简。宽乘脚本构造 ONNX 外积，主机按对角归并与进位。ONNX 模乘脚本的部分实现由主机控制 CIOS 内层和归约，实际的算子调度以 ORT 节点放置为准。原生 IRON 模乘原型在一次提交内完成批量 CIOS，进位和约简均由 tile 执行。它支持 16 个 32 位 limb 的标量实现和 35 个 15 位 limb、32 lane 的向量实现。[加减基准说明](../../../tools/RyzenAI/README_ADDSUB.md) · [ONNX 外积](../../../tools/RyzenAI/npu_bignum_mul.py#L189) · [原生 IRON 入口](../../../tools/RyzenAI/iron_mont512.py)

| 候选 | 硬件映射 | 用来判断什么 |
| --- | --- | --- |
| **单 tile 标量乘法 / CIOS** | 一实例用普通 limb 顺序，完整乘积或模乘在 tile 内计算。 | 建立位精确基线，先测乘法、平方、最终规范化的周期和工作区。 |
| **跨实例 SIMD** | 一个 lane 对应一条独立乘法，tile 数据用 `[limb][instance]` 排列。同一轮统一取对齐向量，`lane b` 的进位只依赖同一 lane 的上一 limb。 | 首选优化路线。一般可在同模数的多条曲线之间复制，不需要在不同 tile 间传 carry。对同一条曲线里公式允许并行的有限批次，应另测填充率。 |
| **按输出对角归并的窄矩阵 / 滑动乘加** | 若一侧操作数在批次重复，用其构造 Toeplitz 型小块，另一侧按多个实例组织为矩阵列。试 `int8/int16 mmul` 和可用的 sliding MAC，保持对角和在 tile 内。 | 测乘加吞吐能否抵消布局、零填充和 `acc64` 重构。两侧都独立变化时，小矩阵打包成本可能超过收益。 |
| **分块或改算法** | 位宽增大后，比较 Comba 分块、Karatsuba 或 NTT 卷积；同一应用要求直接模乘时，比较融合 CIOS 与先宽乘再约简。 | 用完整算术和打包时间确定交叉点。数据布局、模数类型和位宽是独立自变量。 |

### 3.2 位宽与进位边界

令基数 `B = 2^w`，`L = ceil(bits/w)`。对无符号输入，普通线性卷积系数 `c[k] = sum_{i+j=k} a[i] * b[j]` 的安全上界为 (U=L(B-1)^2)。首个原型用此保守界可覆盖最高 limb 部分填充的情况。正向传进位时先算 `s = c[k] + carry`，输出 `s mod B`，下一位 `carry = floor(s/B)`。由递推可取 `carry ≤ L(B−1)`，总和上界 `L·B·(B−1)`。矩阵多点累加、平方复用双倍交叉项、负数中心化、CIOS 约简分别重新验界。

| 512 位表示 | limb 数 | 普通卷积最大系数界 | 设计含义 |
| --- | ---: | ---: | --- |
| 7-bit，存在 `int8` | 74 | 1,193,546（21 位） | 正数可直接送有符号 INT8，代价是 limb 更多。 |
| 8-bit，存在 `uint8` | 64 | 4,161,600（22 位） | 普通列可以放入 32 位，需确认无符号乘法路径。 |
| 15-bit，存在 `int16` | 35 | 37,578,670,115（36 位） | 结合 `acc64` 测跨实例 SIMD。可分短段积后拓宽累加，段长须按实际 `acc32` 的符号与进位界求出。 |
| 16-bit，存在 `uint16` | 32 | 137,434,759,200（37 位） | 正好覆盖 512 位，单个满宽结果可能超过 `INT32_MAX`。 |
| 32-bit，存在 `uint32` | 16 | 295,147,905,041,913,872,400（68 位） | 单个部分积可存 64 位，整个对角需要按高低段累加、及时进位或更宽软件表示。 |

纯乘法输出 `2L` 个 limb，模乘输出 `L` 个。将对角归并留在 tile 内，可把主机边界流量从 `O(L²)` 的部分积矩阵压到 `O(L)`。对 512 位 radix `2^15` 的模乘，若每个 tile 一批 32 实例，A/B/结果分别 `35×32×2 B`，三者双缓冲约 **13.1 KiB**。另计模数、栈、CIOS 临时量和对齐。相同模数的曲线可共用常量，编译时可将同时访问的缓冲分配到不同 bank。非同模数的混合批在测过全向量模数布局的成本后再放开。

### 3.3 CIOS 融合与 ECM 语义

对奇数模数 `M`，CIOS 把乘积与 Montgomery 约简按外层 limb 交错进行。用 `M' = −M⁻¹ mod B` 从低 limb 得到校正量，再消去低 limb，最后按边界条件减 `M`。首版将乘积、进位、约简、条件减法和最终写回放在同一 tile。对规范化的一步更新 `s = t_j + a_j b_i + carry`，若各项分别规范在 `[0,B)`，有 `s ≤ B²−1`。加入第二个乘积、跨位未规范项或额外进位时，该界随之改变。实现应写出每一步的上界和 unsigned 提取方式，避免 C++ 有符号溢出与饱和转换。[Koç、Acar、Kaliski 的 CIOS 原论文](https://www.microsoft.com/en-us/research/publication/analyzing-and-comparing-montgomery-multiplication-algorithms/)

CIOS 内部 Montgomery 基数是 `R = B^L`。512 位的 35 个 15-bit limb 给出 `R = 2^525`，而 16 个 32-bit limb 给出 `R = 2^512`。结果以同一 `R` 的参考值比较，或双方均解码到标准域后比较。曲线接口的规范坐标、GCD 和因子必须遵守仓库语义。GPU 或 CPU 的存档格式沿用既有域和编码，NPU 采用自己的 `R` 时需要在边界显式转换。[仓库曲线构造规则](../../../AGENTS.md) · [CPU GMP 参考入口](../../../tools/bench/stage1_gmp_reference.cpp) · [Stage1 与存档语义](../STAGE1.md)

`src/xdna` 中的 PARAM3 Stage1 以同一 `M` 的多条 Montgomery 曲线为批，复用 SIMD CIOS，将倍点和差分加点融合到 tile 内。至 768 位用 32 lane，1,024、1,536、2,048 位容器用 16 lane。各列通过独立的 shim DMA 传输曲线块，主机在段间交接两组 `X:Z`。默认以全阵列 32 tile 执行 1,024 条曲线。Windows `ecm stage1 --hardware npu` 通过 IRON 子进程计算设备段，由宿主完成 GCD、归一化并发布 PARAM3 存档。ECM-ELF 的 Montgomery Stage2 需要 PARAM0，NPU 路线当前在 Stage1 收尾。[运行方式](../../usage/STAGE1.md#amd-xdna-npu-montgomery-param3) · [实现与对拍](../../development/XDNA_PARAM3_STAGE1_DRAFT.md) · [512 位多列吞吐](../../performance/STAGE1.md#xdna-2-param3-多列主循环吞吐)

## 4. NTT 的硬件映射

### 4.1 区分三个问题

| 调研对象 | 计算合同 | 优先级 |
| --- | --- | --- |
| **小素数批量 NTT** | 给定素数 `q` 的有限域内做 NTT、逆 NTT 或卷积，逐元素精确。 | 先用它验证蝶形、根表、融合点乘和多列扩展。可独立于 ECM 生产参数完成。 |
| **大整数的精确线性卷积** | 用一个或多个小素数求卷积，在 carry 前重建真实整数系数，再恢复完整乘积或做整数模约简。 | 已实测单模、双模及三模。继续验证多列并行和 CRT、进位、目标模数约简的联合成本。 |
| **现有 ECM NTT** | CUDA 当前包含 Goldilocks 域，以及 Stage1 的加权或多素数路径，Stage2 有多项式/Kronecker 布局。索引、幂根、系数界、逆变换和原模数归约属于一个合同。 | 先做 Goldilocks 单算子与 NTT tile 对照。大尺寸和跨列、跨 DDR 方案放在可部署的小尺寸路线之后，保留 CUDA 作为对照。 |

[仓库 NTT 架构](../NTT.md) · [Goldilocks 域算术](../../../src/cuda/arithmetic/goldilocks/goldilocks.cuh) · [Stage1 NTT 实测口径](../../performance/STAGE1_MERSENNE_NTT.md) · [Tensor NTT 固定参考](../../reference/TENSOR_NTT_MATH.md)

### 4.2 小域内核和 CRT

16 位原型按 `[系数][批块]` 存放多个独立变换。单个 tile 在 1,024 点以内分组处理 8 条序列，2,048、4,096 和 8,192 点分别处理 4、2、1 条。31 位原型支持最长 4,096 点的标量 Montgomery 和最长 2,048 点的 32 位 SIMD 变换。同列的多个 tile 可并行处理不同批块。正逆接口使用自然序，卷积内部保留位反序频谱。多个素数域的卷积结果由主机做 CRT 和进位重建。[原型入口、容量和计时口径](../../development/NPU_NTT12289_DRAFT.md)

PARAM3 NTT Stage1 原型用同一组曲线和标量比较 16 位双模 SIMD、31 位单模标量、32 位 SIMD 及现有 CIOS。NTT 设备核计算卷积及平方，主机执行每位的批次调度、模数约简和 `X:Z` 交接。[原型与对照](../../development/XDNA_PARAM3_NTT_DRAFT.md)

16k 位梅森模乘原型比较 2,048 点单模、1,024 点非对称双模和 768 点混合基双模，以 4,096 点线性卷积为基线。PARAM3 Stage1 的 768 点图在设备频域融合 `AA`、`BB` 和交叉积和、差。多列段驻留图的每列有两个素数域 worker、一个有符号 CRT 与进位 worker、一个曲线状态 worker。每组双槽将同一批 limb 广播到两个域，由域 worker 加权。每列可交错推进两组独立状态，每次提交最多推进 16 位。采用 radix-4、向量加权、固定旋转因子的 Shoup 归约和双组交错，八列在 `B1=64`、32 条曲线测试中达到 9,799.09 iter/s。[选模和位宽](../../development/XDNA_WEIGHTED16K_DRAFT.md) · [共享双槽布局](../../development/XDNA_PARAM3_NTT_DRAFT.md#共享操作数和双槽驻留) · [Shoup、交错和实测](../../development/XDNA_PARAM3_NTT_DRAFT.md#shoup-固定根和双组交错)

下表数值已核对素性及生成元。取 `ω=g^((q−1)/N) mod q`，验证 `ω^N=1`，且 `N>1` 时 `ω^(N/2)≠1`，逆变换用逆根和 `N⁻¹ mod q`。线性卷积要求零填充到 `N ≥ L_a+L_b−1`。若改做由 twist 实现的负循环卷积，需有相应的 `2N` 阶根。

| 素数 `q` | `q−1` | 一组生成元 `g` | 用途 |
| --- | --- | ---: | --- |
| 12,289 | `3 × 2^12` | 11 | 已实现，最长 4,096 点。 |
| 15,361 | `15 × 2^10` | 7 | 已实现，双模 CRT 的第二个域。 |
| 13,313 | `13 × 2^10` | 3 | 已实现，三模 CRT 的第三个域。 |
| 18,433 | `9 × 2^11` | 5 | 有符号 16 位余数和 32 位蝶形加法，最长 2,048 点。 |
| 40,961 | `5 × 2^13` | 3 | 无符号 16 位余数和显式半字进位，最长 8,192 点。 |
| 2,013,265,921 | `15 × 2^27` | 31 | 31 位参考域，使用 64 位 Montgomery 中间量，当前驻留到 4,096 点。 |

根表与常数尽量存入 tile 或列内存中。在同一 transform 小块内，radix-2 蝶形先算 `t = b·ω mod q`，再算 `u = a+t mod q`、`v = a−t mod q`。比较 Barrett、Montgomery 和固定根乘法的预计算方式，避开逐蝶形的一般除法。对 `q<2^15`，若采用 `R=2^16` 的 unsigned Montgomery，规范输入下 `t + m·q` 的最坏值小于 `2^32`，能以 `uint32` 表示。改用懒约简时要重新验证输入范围，并为每层保留恢复标志。需要覆盖 `0`、`1`、`q−1`、负差补偿、正和跨模与缩放。

若输入按 8-bit digit 拆分，两个 2048 位整数各有 256 个 digit，512 点线性卷积的非负系数界为 `256 × 255² = 16,646,400`。单个 16-bit 小素数无法唯一恢复这些系数。`12289 × 15361 = 188,771,329` 严格大于该界，可按系数从两个模余数 CRT 重建，随后 base-256 进位。一般要求 `P = ∏q_i > U` 才能恢复 `[0,U]`，要从居中区间恢复有符号的 `[-U,U]` 则要求 `P > 2U`。卷积模数与 ECM 的 `M` 各有用途。CRT 后的 carry、梅森折叠或一般模归约仍按目标整数语义执行。

### 4.3 局部融合、向量 lane 和长变换

1. **短变换先完整驻留。** 将同一位置的多个独立 NTT 排成 `[coefficient][batch]`。不同向量 lane 处理相同的根因子和不同输入，便于广播根、对齐加载并减少置换。另用 `[batch][coefficient]` 做单实例多 lane 基线。这一布局需要考虑早期、后期蝶形的 shuffle 和交叉访存。原型应比较两种布局的变换、打包和回读墙钟。
2. **容量按实际工作集计算。** 16-bit、`N=256`、批块 32 的一个系数平面占 16 KiB。输入 A/B 两个平面已有 32 KiB，若两者都双缓冲会用满 64 KiB，尚未计根表、栈与临时量。可先做一平面原位变换，批块降至 8/16，或让根与暂存经内存 tile 分发。对中等卷积尝试复用 A/B 的临时区，将前向、逐点乘、逆向或逆向缩放逐步融合，用实际 map 核对每个 bank。
3. **长变换按子变换分块。** 将 `N=N₁N₂` 拆为批量短 NTT、中间 twiddle 乘和块转置，再做另一轴。尽量让连续多层蝶形留在同一 tile，转置优先评估 DMA 的定步长访问映射到 mem tile，跨列后测拥塞和全局搬运量。若两列之间每层都交换整个数组，传输量随 `log₂N` 上升，FFT 式分块可把搬运集中到少数重排，但增加 twiddle 与缓存要求。先按显式地址映射验证轴顺序和根取法，再尝试 radix-4 或多层融合。[Bailey 分层 FFT](https://ntrs.nasa.gov/citations/19900047338) · [IRON 数据布局变换](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-2/section-2c/)
4. **整卷积衡量数据流。** 对两前一逆、每阶段单独读写 DDR 的 radix-2 理想计账，忽略根表且每次原位 sweep 一读一写，逻辑 traffic 约 `6 × N × log₂(N) × element_bytes`，另计逐点乘。该式用于检查是否值得融合多个 stage。若程序把正变换的频谱留在本地并直接用于逐点乘和逆变换，则以实际的输入、输出、外置中间表和 tile 交换次数重算。这些字节数是逻辑传输模型，需要 trace 或计数器区分片上交换和物理 DDR 流量。

### 4.4 迁移 Goldilocks 的关键成本

Goldilocks `q = 2^64−2^32+1`。令 `x=2^32`，则 `x² ≡ x−1`、`x³ ≡ −1 (mod q)`。把 64 位域元素拆成两个 32 位字，先用四个 32×32 部分乘建立精确的模乘原型。中间交叉和可能达到 65 位，务必记录额外的进位。再试 32→16 或 byte 片的乘加重组，并依据上述同余折叠。不能用 `acc64` 的低 64 位截断代替 `64×64→128`。对根 `1`、`−1` 或可表示为少量移位组合的固定根，可用专用精确归约消掉一部分通用乘法。先用 GMP 和当前 `gl_mul` 路径对照每个域操作。[Goldilocks 归约代码](../../../src/cuda/arithmetic/goldilocks/goldilocks_reduce.cuh) · [稀疏根与宽乘重构推导](../../reference/TENSOR_NTT_MATH.md)

将多个短 DFT 合成矩阵乘可能提高低位乘加单元利用率。`8×8×8` 窄矩阵操作只覆盖 byte 平面，每个原始 Goldilocks 域元素需要多平面重组。完整的小 tile 成本包含布局转换、窄 MAC、宽累加与模归约、写回及后续外层。仓库已有 CUDA Tensor NTT 的精确重构和性能口径可作为对照。对于生产加权梅森卷积，根表、去权、折叠和线性组合系数界共同决定正确性。采用窄域 CRT 时，须重新证明加权和重建满足相同的整数卷积合同。[现有加权 NTT 与系数界](../NTT.md) · [CUDA Tensor NTT 实测](../../performance/NTT_TENSOR.md)

## 5. 验证顺序与继续条件

| 阶段 | 测试与对照 | 继续条件 |
| --- | --- | --- |
| **设备基线** | 复用 XRT 颗粒度一致的缓冲，测暖空提交、host→tile→host 回环、每列 DMA 流量。扫批量 `1/16/64/256/1024` 和活跃 tile 数 `1/4/16/32`，记录实际分区、trace 与功耗模式。 | 能解释固定提交开销、最小有效批量以及多列伸缩。 |
| **原生乘/平方/模乘** | 宽度 `512/1024/2048`，比较标量与跨实例 SIMD。不同 `w` 同时测打包、去包，并单测进位链、高低半字提取。对照 Python/GMP 整数标准域结果，再与现有 CPU、CUDA/OpenCL 的同语义批处理比较。 | 每位正确，无溢出，且在应用批量下有端到端吞吐或能效优势。 |
| **小 NTT 与卷积** | 在已测 `N=256–4096` 同列数据上比较多列布局。分别测 CRT 各域顺序和并行提交、整批重建以及加入目标模数约简后的批量模乘。 | 根与输出顺序可重复，系数满足重建界，同语义和批量下有完整计时。 |
| **Goldilocks 与 ECM 片段** | 域运算先对极值和随机输入，接着比较短 NTT tile。ECM 先用真实批量和固定曲线参数跑一段点更新，然后对照整曲线、保存点与算例因子。 | 固定曲线族、`param`、`sigma`、`B1`（以及涉及 Stage2 的实际 `B2`）保持因子语义和边界。整批或整曲线收益在目标负载上成立后再评估正式后端。 |

正确性样本应包含零、单位元、最大标准余数、奇合数模数、全宽进位链、双精度对角溢出边界、NTT 单点脉冲、常量、随机种子及逆变换归一化。仅用正逆变换往返无法验证根顺序或正逆错误是否恰好抵消。对乘法和卷积分别做独立的逐位参考。

性能采样区分初次编译加载、暖态端到端、提交到完成和 tile 周期。按同批量、同数学边界与同功耗配置对比，记录设备、版本或二进制哈希、采样数、计时边界、p50/p95、有效吞吐、测得的功耗和原始记录路径。重叠时段按整批墙钟计一次。若测试 NPU 与 CPU/GPU 并行，要在同一台设备计合计吞吐与整机功耗，并补测彼此受共享 DDR 和功耗预算影响的程度。实验代码可从 `tools/RyzenAI/` 起步，本机脚本和原始证据分别写入 `tools/build/dev/`、`data/experiments/`，汇总写入 `data/benchmarks/`。[仓库计时与证据规则](../../../AGENTS.md) · [IRON 主机与设备计时](https://xilinx.github.io/mlir-aie/1.4.5/programming_guide/section-4/section-4a/)
