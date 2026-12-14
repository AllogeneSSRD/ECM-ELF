# ECM OpenCL Android 开发文档

Android 应用使用设备厂商的 OpenCL 运行 ECM Stage 1。Edwards NTT 与桌面共用 OpenCL 执行器、调优流程和 Stage 1 文件格式。

## 环境要求

| 项目 | 要求 |
|------|------|
| 构建 | JDK 21、Android SDK 37.0、CMake 3.22.1、ARM64 NDK、Python 3 |
| 资源生成 | Python 3，Windows 默认使用 `python`，其他平台使用 `python3`。可传 `-Pecm.python=<解释器路径>`。 |
| 原生依赖 | `gmp:arm64-android` 和 Khronos OpenCL 头文件。Windows vcpkg 可用 `opencl-headers:x64-windows`，或在 `local.properties` 设置 `ecm.android.opencl.headers` 指向包含 `CL/cl.h` 的目录。 |
| 设备 | **arm64-v8a** 真机，厂商提供 `libOpenCL.so`（常见 Adreno / Mali） |
| minSdk | 31（`uses-native-library` 加载系统 OpenCL） |
| 仓库位置 | 本模块位于 `MPA-OpenCl/Android/ECM`，构建时需能访问上级目录中的 OpenCL 内核与 manifest |

## 基本用法

1. 用 Android Studio 打开 **`Android/ECM`**（不是仓库根目录）。
2. 确认 **`jniLibs/` 内没有** 从手机 `adb pull` 的 `libOpenCL.so`（16 KB 页设备会因对齐错误崩溃）。
3. 连接真机，选择 **arm64-v8a** 构建并 Run。
4. 应用启动后会做一次 **设备探测**，结果显示在 ECM 页的输出区。通过底栏切换到 **Tune**。

命令行构建使用 `gradlew.bat :app:assembleDebug`，APK 位于 `app/build/outputs/apk/debug/app-debug.apk`。GMP 前缀的本地配置见 [GMP 安装说明](docs/DEV_GMP_SETUP.md)。

### Edwards NTT Stage 1

- 在 **Stage 1 engine** 选 **Edwards NTT**，输入 `2^p-1`、B1、曲线数和可选的无前缀 64 位 sigma。Edwards 使用固定的 `48LCM` 标量。固定 sigma 批次使用连续的 sigma。
- **NTT type** 可选 **Automatic**、**0**（Goldilocks 线性）、**1**（Goldilocks 加权）、**20**（加权 CRT）、**71**（PRPLL 3161）、**74**（带误差检查的 PRPLL 323161）。类型有各自的指数范围，PRPLL 路径从约 131 万位起。设备和计划限制由共享执行器检查。
- **Worktodo** 管理应用数据目录的 `worktodo.txt`。可编辑、追加导入或导出。队列预览标出当前任务和实时进度，并显示接下来的任务。运行期间可以编辑后续任务，当前任务在安全停止后可修改。应用顺序执行 Worker #1 的任务，完成后移除该行，格式错误标为 `# ERROR`，执行失败或停止保留当前行。
- 队列读取桌面的 `ECM=`、`ECM2=`、`ECMSTAGE1=` 和 Android 原有的 `echo … | ecm …`。前三种按 Edwards NTT 执行，支持任务行中的已知因子。`ECMSTAGE1=` 从保存文件名读取 B1。无 worker 标题的任务属于 Worker #1。其他 worker 的任务、注释和 Stage 2 行保留供导出。
- 单次运行和队列中的 Edwards NTT 会自动读取同目录 `tune.toml`，用于匹配 NAF、批量和算术计划。运行日志以 `source=cache` 标记档案命中，以 `source=default` 标记使用默认计划。
- **Stop at next safe point** 会在下一个可保存的 NTT 切片边界停下。通过 **Stage 1 files** 导入导出 `.ckpt` 和 `.save`。迁移检查点时保留原文件名，并使用相同的目标、B1、曲线数及 sigma 设置。桌面端将文件放到任务的 `tmp_dir`。
- Edwards 输出使用 `ECM-EDWARDS-AM` 格式。B2 大于 B1、批次没有找到因子且已保存端点时，应用同时写出 `worktodo.stage2.txt`。交接时把 `.save` 放到桌面 Stage 2 的保存目录，并把 `worktodo.stage2.txt` 设为该 worker 的队列。
- type 74 的算术检查或编译失败时，Stage 1 从上一份已验证状态切换到 type 71。HUAWEI FOA-AL00 的 Adreno 驱动在已测 type 74 样例中触发了该回退。

### Tune

底栏的 **Tune** 页运行 Edwards NTT Stage 1 调优，使用桌面的候选计划和 OpenCL 设备事件计时。

- **Type** 下拉框可同时选中 **0、1、20、71、74** 中的多个类型，命令预览用冒号连接它们。
- 选择 **exp**（梅森指数）或 **length**（变换点数）。这两个参数的切换规则与桌面相同。与 **naf** 和 **batch** 一样，它们可使用双滑块粗选，也可输入精确起止值。起止值相同时测量单个值，`length` 输入框接受 `K` 或 `k` 后缀。NAF 自动选窗时略去 `naf`，`batch` 范围按整数逐批尝试。
- **time** 使用桌面单位，`1` 表示每组以 100 毫秒为目标。**repeat** 用两个输入框分别填写粗测和精测组数，对应 `repeat=粗测:精测`。高级选项可设置 `find` 吞吐门槛和设备序号。`force` 用于重新测量已有记录。
- 调优会运行至搜索完成或用户点击 **停止调优**。停止在安全边界生效，已完成的测量会写入档案。输出区原地更新候选测量进度。每个批量完成后，日志保留一行基本参数和吞吐（`iter/s`）。每组搜索结束再汇总最优批量和达到 `find` 门槛的批量。
- 本地 `tune.toml` 与桌面 OpenCL 共用 `[ntt.opencl].matrix` 的格式和解析器。**导入**验证 OpenCL Stage 1 记录后安装整个文件。已有档案时，应用会先询问是否替换。**导出**通过 Android 文件选择器保存整个文件。CUDA、CPU 等区段也随文件保留。型号相同的 GPU 可复用调优记录，应用会检查当前设备支持的计划和内存预算。字段含义见 [OpenCL Tune 格式](../../docs/usage/TUNE.md#opencl-stage1)，存储位置见 [Android 数据存储](docs/DEV_ANDROID_STORAGE.md#5-tunetoml)。

### 界面与诊断

ECM 页可运行分解，查看设备性能及 OpenCL 探测结果。设备探测枚举平台和设备并测试 buffer 读写。界面结构、设置和日志位置见 [Android 界面与设置](docs/DEV_ANDROID_UI.md)。

### OpenCL 编译缓存

Android 默认把编译缓存放在应用数据根的 `opencl_cache/` 下。缓存文件以入口或程序用途开头，保留设备、驱动、编译选项和源码的组合编码。可继续读取同编码的旧文件。示例与规则见 [OpenCL 架构说明](../../docs/architecture/OPENCL.md#montgomery-param3)。支持导出 OpenCL program binary 的驱动可跨进程使用磁盘缓存，同一进程也可复用已编译的程序。

在 ECM 页运行 OpenCL 探测可查看缓存目录。构建及缓存日志可用 `adb logcat -s ECM-OpenCL` 查看。数据位置见 [Android 数据存储](docs/DEV_ANDROID_STORAGE.md#7-opencl-编译缓存)。

## 工程入口

Gradle 的 `generateBench` 在构建目录生成两份手工展开的加减基准。`syncEcmStage1Kernels` 将它们与 `src/opencl/resources`、`kernels/opencl/bench` 和应用自带资源合并到 APK 的 `assets/kernels/opencl/`，同名文件会使构建失败。生产内核只在仓库的 `src/opencl/resources` 维护。修改生产内核后需重新构建 APK。Android 使用设备提供的 `libOpenCL.so`，并在构建时链接 ARM64 GMP。

- `app/src/main/java/com/example/ecm/MainActivity.kt` 处理 Tune 参数、后台调度和文件选择器。
- `app/src/main/res/layout/content_tune.xml` 定义 Tune 页。
- `app/src/main/cpp/ecm_android_ntt.cpp` 接入共享 Edwards NTT Stage 1、调优执行器和档案读写。
- `src/opencl/stage1/ntt/tune.cpp` 维护桌面和 Android 共用的 OpenCL 调优格式及逻辑。路径以仓库根目录为准。

## GPU 占用 / 频率（Adreno）

读取顺序：

1. **sysfs**（`kgsl/gpubusy`、`gpuclk`）优先——Adreno 642 高负载时准确；空闲时可能读不到（显示 `—`）。
2. **系统属性白名单**（仅 `vendor.gpu.freq` 等显式列表，**不**扫描全表，避免 MIUI `persist.sys.computility.gpulevel` 误当占用率）。
3. 当前频率不可读时，尝试显示 **max_gpuclk** 为 `— (max xxx MHz)`。

8 Elite (830) 上 `getprop` 无 `vendor.gpu.freq`，且 sysfs 常被 SELinux 拒绝，占用/频率可能长期为 `—`，属机型限制。

GPU 数据源跟在占用率后面，例如 `GPU 占用: 5 % (sysfs)`。频率有单独来源时，括号内也会标出频率来源。

若仍为 `—`，在电脑上查找本机属性名并反馈或自行加入 `sys_gpu_stats.cpp` 的 `kFreqProps`：

```bash
adb shell getprop | grep -i gpu
adb logcat -s ECM-GPUStats
```

## 相关桌面工具

| 可执行文件 | 作用 |
|------------|------|
| `build/Debug/opencl_ecm_addsub.exe` | 完整 ECM add/sub bench（GMP 校验、ASM、LPT 等） |
| `build/Debug/opencl_ecm_montsqr.exe` | Montgomery mul/sqr bench |
| `build/Debug/ecm.exe` | 完整 ECM stage1 驱动 |

更上层的 Android 总览见 [`../README.md`](../README.md)。
