# NVIDIA GPU Family / Chip / SM / CUDA 速查表

按计算能力（CC）查 NVIDIA 微架构、GPU 芯片、代表产品和原生编译目标。产品仅列代表型号，同一商品名的移动版、OEM 或不同批次可能采用不同芯片。2026-12-11 核对 NVIDIA 型号表和工具链文档。[上游速查表](https://jacocheung.github.io/visualization/cheatsheets/nv-gpu-family/) · [NVIDIA 当前 GPU](https://developer.nvidia.com/cuda/gpus) · [NVIDIA 旧款 GPU](https://developer.nvidia.com/cuda/gpus/legacy)

## 先查实际设备和工具链

```powershell
nvidia-smi --query-gpu=name,compute_cap --format=csv
nvcc --version
nvcc --list-gpu-arch
nvcc --list-gpu-code
```

`Family` 是微架构，如 Ada Lovelace。`Chip` 是 GPU 芯片代号，如 AD104。`8.9` 是设备 CC，对应 `compute_89` 虚拟目标和 `sm_89` 原生目标。`nvidia-smi` 页首的 `CUDA Version` 表示驱动支持的 CUDA 版本上限，已安装的工具链版本查 `nvcc --version`。下表的 CUDA 版本表示目标代码生成支持。驱动、运行库、操作系统及 JetPack 版本各有兼容范围。[计算能力查询](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) · [CUDA Toolkit、驱动和架构矩阵](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

## Turing 至 Rubin

| Family | Chip | 代表产品 | CC / 原生目标 | 原生编译支持起点 |
| --- | --- | --- | --- | --- |
| Turing | TU102 | GeForce RTX 2080 Ti、TITAN RTX | 7.5 / `sm_75` | 10.0 |
| Turing | TU104 | RTX 2080、Tesla T4 | 7.5 / `sm_75` | 10.0 |
| Turing | TU106 | RTX 2070、RTX 2060 SUPER | 7.5 / `sm_75` | 10.0 |
| Turing | TU116、TU117 | GTX 1660 Ti、GTX 1650（TU117 版） | 7.5 / `sm_75` | 10.0 |
| Ampere | GA100 | A100、A30 | 8.0 / `sm_80` | 11.0 |
| Ampere | GA102 | RTX 3090、RTX A6000、A40、A10 | 8.6 / `sm_86` | 11.1 |
| Ampere | GA103 | RTX 3080 Ti Laptop GPU | 8.6 / `sm_86` | 11.1 |
| Ampere | GA104 | RTX 3070、RTX A4000 | 8.6 / `sm_86` | 11.1 |
| Ampere | GA106、GA107 | RTX 3060（GA106 版）、RTX 3050 Laptop GPU（GA107 版） | 8.6 / `sm_86` | 11.1 |
| Ampere | GA10B（Orin） | Jetson AGX Orin、Orin NX、Orin Nano | 8.7 / `sm_87` | JetPack 的 CUDA 11.4，通用 NVCC 11.5 |
| Ampere | Orin 平台编译目标 | — | 8.8 / `sm_88` | CUDA 13.0 NVCC 已列出 |
| Ada Lovelace | AD102 | RTX 4090、RTX 6000 Ada、RTX 5000 Ada、L40、L40S | 8.9 / `sm_89` | 11.8 |
| Ada Lovelace | AD103 | RTX 4080、RTX 4080 SUPER | 8.9 / `sm_89` | 11.8 |
| Ada Lovelace | AD104 | RTX 4070 Ti、RTX 4000 SFF Ada、L4 | 8.9 / `sm_89` | 11.8 |
| Ada Lovelace | AD106 | RTX 4060 Ti（AD106 版） | 8.9 / `sm_89` | 11.8 |
| Ada Lovelace | AD107 | RTX 4060（AD107 版）、RTX 2000 Ada | 8.9 / `sm_89` | 11.8 |
| Hopper | GH100 | H100、H200、GH200 中的 Hopper GPU | 9.0 / `sm_90` | 11.8，`sm_90a` 从 12.0 起 |
| Blackwell 数据中心 | GB100 | B200、GB200 中的 Blackwell GPU | 10.0 / `sm_100` | 12.8 |
| Blackwell Ultra | GB110 | B300、GB300 中的 Blackwell Ultra GPU | 10.3 / `sm_103` | 12.9（含 `sm_103a`、`sm_103f`） |
| Blackwell 图形 / 工作站 | GB202 | RTX 5090、RTX PRO 6000 Blackwell、RTX PRO 5000 Blackwell（48 GB） | 12.0 / `sm_120` | 12.8 |
| Blackwell 图形 / 工作站 | GB203 | RTX 5080、RTX 5070 Ti、RTX PRO 4500 Blackwell | 12.0 / `sm_120` | 12.8 |
| Blackwell 图形 / 工作站 | GB205 | RTX 5070 | 12.0 / `sm_120` | 12.8 |
| Blackwell 图形 / 工作站 | GB206 | RTX 5060 Ti、RTX 5060 | 12.0 / `sm_120` | 12.8 |
| Blackwell 图形 / 工作站 | GB207 | RTX 5050 | 12.0 / `sm_120` | 12.8 |
| Blackwell 嵌入式 | GB10B（Thor iGPU） | Jetson T4000、T5000 | 11.0 / `sm_110` | 13.0 使用 `sm_110`，CUDA 12.8–12.9 使用 `sm_101` |
| Blackwell GB10 | GB10 Grace Blackwell Superchip | DGX Spark | 12.1 / `sm_121` | 12.9 |
| Rubin | NVIDIA Rubin GPU | Vera Rubin NVL72 | 10.7 / `sm_107` | 13.4 开发者预览，13.5 正式支持 |

GB200、GB300 和 GH200 是 Superchip 产品名，表中对应的 GPU 芯片为 GB100、GB110 和 GH100。NVIDIA 的型号表将 Jetson Orin 模组列为 CC 8.7，`sm_88` 行记录的是 NVCC 目标。Jetson 部署还需查对应 JetPack 的 CUDA 和驱动组合。[NVIDIA MIG 芯片与产品对照](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html) · [CUDA for Tegra](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-for-tegra-appnote/index.html)

GPU 芯片与产品型号还参考了 Ada 架构白皮书和产品规格资料。[Ada 白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf) · [NVIDIA GPU 型号与芯片汇总](https://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units) · [RTX 5060 与 RTX 5050 芯片对照](https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5050-review)

- **Turing、Ampere、Ada 与 Hopper**。`sm_75`、`sm_86` 和 `sm_89` 的起点可查相应兼容指南和发布说明。Orin 的 JetPack CUDA 11.4 文档已给出 `sm_87`，通用 NVCC 11.5 的选项表也列出该目标。Hopper 的基础目标与 `a` 目标分两版引入。[Turing 指南](https://docs.nvidia.com/cuda/turing-compatibility-guide/) · [CUDA 11.1 发布说明](https://docs.nvidia.com/cuda/archive/11.1.0/cuda-toolkit-release-notes/) · [CUDA for Tegra 11.4](https://docs.nvidia.com/cuda/archive/11.4.4/pdf/CUDA-for-Tegra-AppNote.pdf#page=13) · [NVCC 11.5](https://docs.nvidia.com/cuda/archive/11.5.0/pdf/CUDA_Compiler_Driver_NVCC.pdf#page=41) · [NVCC 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html) · [NVCC 12.0](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-compiler-driver-nvcc/index.html)
- **Blackwell 与 Rubin**。CUDA 12.9 新增 `sm_103`、`sm_103a`、`sm_103f`、`sm_121`。Thor 从 CUDA 13.0 起使用新目标编号。`sm_107` 出现在 CUDA 13.4 的 Rubin 开发者预览中。[NVCC 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-compiler-driver-nvcc/index.html) · [CUDA 12.9 发布说明](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html) · [Thor 目标更名](https://docs.nvidia.com/cuda/archive/13.0.1/cublasdx/release_notes.html) · [NVCC 13.4](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-compiler-driver-nvcc/index.html) · [Rubin 正式支持](https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/)

## Tesla 至 Volta

同一 CC 的旧芯片合并列出。最末 Toolkit 一列给出仍可离线编译该目标的版本或系列，Tegra 设备的实际部署还需使用对应平台软件。[NVIDIA 旧款 GPU](https://developer.nvidia.com/cuda/gpus/legacy) · [NVIDIA 架构生命周期](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

| Family | Chip | 代表产品 | CC / 原生目标 | 早期 CUDA 支持 | 最末 Toolkit |
| --- | --- | --- | --- | --- | --- |
| Tesla | G80 | GeForce 8800 GTX、Tesla C870 | 1.0 / `sm_10` | 1.0 | 6.5 |
| Tesla | G84、G86、G92、G94、G96、G98 | GeForce 8600 GT、8800 GT、9600 GT、9500 GT | 1.1 / `sm_11` | 1.x | 6.5 |
| Tesla | GT215、GT216、GT218 | GeForce GT 240、GT 220、GeForce 210 | 1.2 / `sm_12` | 2.3 | 6.5 |
| Tesla | GT200、GT200b | GeForce GTX 280、GTX 285、Tesla C1060 | 1.3 / `sm_13` | 2.0 | 6.5 |
| Fermi | GF100、GF110 | GTX 480、GTX 580、Tesla M2050 | 2.0 / `sm_20` | 3.0 | 8.0 |
| Fermi | GF104、GF106、GF108、GF114、GF116、GF117、GF119 | GTX 460（GF104 版）、GTS 450、GTX 560 Ti、GT 520 | 2.1 / `sm_21` | 3.x | 8.0 |
| Kepler | GK104、GK106、GK107 | GTX 680、GTX 660、GTX 650 | 3.0 / `sm_30` | 4.2 | 10.2 |
| Kepler | GK20A | Tegra K1、Jetson TK1 | 3.2 / `sm_32` | 6.0 | 10.2 |
| Kepler | GK110、GK110B、GK208 | Tesla K20/K40、GTX 780 Ti、GT 730（GK208 版） | 3.5 / `sm_35` | 5.0 | 11.8 |
| Kepler | GK210 | Tesla K80（双 GPU 板卡） | 3.7 / `sm_37` | 6.5 | 11.8 |
| Maxwell | GM107、GM108 | GTX 750 Ti、GeForce 840M | 5.0 / `sm_50` | 6.0 | 12.x |
| Maxwell | GM200、GM204、GM206 | GTX 980 Ti、GTX 980、GTX 960、Tesla M40 | 5.2 / `sm_52` | 6.5 | 12.x |
| Maxwell | GM20B | Tegra X1、Jetson TX1、Jetson Nano | 5.3 / `sm_53` | 7.0 | 12.x |
| Pascal | GP100 | Tesla P100、Quadro GP100 | 6.0 / `sm_60` | 8.0 | 12.x |
| Pascal | GP102、GP104、GP106、GP107、GP108 | GTX 1080 Ti、GTX 1080、GTX 1060、GTX 1050 Ti、GT 1030 | 6.1 / `sm_61` | 8.0 | 12.x |
| Pascal | GP10B | Tegra X2、Jetson TX2 | 6.2 / `sm_62` | 8.0 | 12.x |
| Volta | GV100 | Tesla V100、TITAN V、Quadro GV100 | 7.0 / `sm_70` | 9.0 | 12.x |
| Volta | Xavier（GV10B / GV11B） | Jetson AGX Xavier、Xavier NX、DRIVE AGX Xavier | 7.2 / `sm_72` | 9.1（PTX 目标），10.0（早期 JetPack） | 12.x |

CUDA 11.0 移除 `sm_30`、`sm_32`。CUDA 12.x 的 NVCC 目标列表从 Maxwell 起。CUDA 13.0 移除 Maxwell、Pascal、Volta 的离线编译和库支持，Turing `sm_75` 是保留的最早目标。[CUDA 11.0 发布说明](https://docs.nvidia.com/cuda/archive/11.0/cuda-toolkit-release-notes/) · [NVCC 12.0](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-compiler-driver-nvcc/index.html) · [CUDA 13.0 发布说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html#deprecated-architectures) · [旧 PTX 目标的引入版本](https://docs.nvidia.com/cuda/archive/10.2/parallel-thread-execution/index.html)

## Tensor Core 代际

| 代际 | 架构与代表产品 | 代表能力 |
| --- | --- | --- |
| 第 1 代 | Volta V100 | FP16 乘法、FP32 累加 |
| 第 2 代 | Turing T4、RTX 20 | 增加 INT8、INT4。GTX 16 的 CC 同为 7.5，其产品配置没有 Tensor Core |
| 第 3 代 | Ampere A100、RTX 30 | TF32、BF16 和 2:4 结构化稀疏。A100 的 GA100 另支持 FP64 Tensor 运算 |
| 第 4 代 | Ada RTX 4090、Hopper H100 | 支持 FP8。Hopper 引入第一代 Transformer Engine |
| 第 5 代 | Blackwell B200、B300、RTX 5090 | 支持 FP4。数据中心 Blackwell 提供第二代 Transformer Engine |
| Rubin | Rubin GPU | 第三代 Transformer Engine，继续支持 NVFP4 |

精度和矩阵指令的可用性以对应 SKU、编译目标及指令要求为准。[Turing 架构](https://developer.nvidia.com/blog/nvidia-turing-architecture-in-depth/) · [Ampere GA100 架构](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/) · [Hopper 架构](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [Blackwell Ultra 架构](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) · [Rubin 架构](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)

## 编译目标与兼容性

- `compute_XX` 选择虚拟架构，作为 `code` 项时保留 PTX。`sm_XX` 作为 `code` 项时保留原生 cubin。驱动在目标设备上加载可用的 cubin，或将保留的 PTX JIT 编译为设备代码。[NVCC 代码生成](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-code-generation)
- 普通桌面和数据中心 cubin 可以在 CC 主版本相同、设备次版本相同或更高时兼容加载。例如 `sm_80` cubin 可用于 8.6 和 8.9。`sm_100` 与 `sm_120` 属于不同 CC 主版本，各自使用原生镜像或合适的普通 PTX。Jetson/Tegra 以具体平台的兼容规则为准。[CUDA 二进制与 PTX 兼容性](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)
- 普通 PTX 可面向同级或更高 CC 进行 JIT，驱动须识别该 PTX ISA。`a` 后缀启用架构专用特性，如 Hopper 的 `sm_90a`，只面向该架构目标。`f` 后缀启用 NVIDIA 定义的家族专用特性，兼容范围受对应家族约束。使用这些目标时可同时保留普通目标作为回退。[Blackwell 兼容指南](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) · [家族专用目标](https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/)

以下命令分别输出 Hopper 原生 cubin 和普通 PTX，将两者打包进同一个 fatbin。若只指定 `code=sm_90`，fatbin 仅含原生镜像。[NVCC 代码生成选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-code-generation)

```powershell
nvcc --fatbin -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 kernel.cu -o kernel.fatbin
```

ECM-ELF 的实际发布镜像和选包规则见[构建与发布](../usage/BUILD.md#gpu-型号与发布包选择)。
