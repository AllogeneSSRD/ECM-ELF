# Android Edwards NTT 开发草稿

本轮把 Android ARM64 接入仓库的 OpenCL Edwards NTT Stage 1。实现和使用入口见 [Android 开发文档](../../Android/ECM/README.md)。

## 构建与设备

HUAWEI FOA-AL00、Android API 31、ARM64、Qualcomm Adreno OpenCL 2.0。使用 Android Studio 自带 JDK 21、SDK Platform 37、CMake 3.22.1、NDK 28.2.13676358 和 vcpkg 的 ARM64 GMP。基线 APK 真机启动及 OpenCL buffer 读写通过。

## 移植记录

- Android 链接同一套 OpenCL NTT、PRPLL、Stage 1 任务和保存逻辑。APK 包含构建时生成的内核资源，OpenCL 库由手机厂商提供。
- 设备编译器拒绝部分向量下标，并在 PRPLL 的 OpenCL 虚拟头遇到 pragma-once 时崩溃。改用命名分量和嵌入头文件保护宏。加权路径的独立真机探针还复现了 64 位整除错误，修正商后用 GMP 对照了模加、模减和模乘。
- type 71 在默认厂商优化下对单字乘法产生错误结果。关闭该设备的 PRPLL 编译器优化后，随机全宽模乘与 GMP 一致。type 74 的部分内核需要保留优化才能在该驱动链接，算术 guard 保持启用。
- 应用使用显式 tune，后续计算读取设备和内核身份相同的候选结果。文件选择器读入桌面 Stage 1 任务，并提供保存文件与检查点的导入导出。

## 验证记录

- M521、B1=16、sigma=26 和 27。Android type 0、1、20 的端点与独立算术参考一致。Android 发出的检查点由 Windows CUDA 0.80.9 载入，两个已提交端点与 Windows 独立运行的保存文件逐字节相同。
- M521、B1=4096、sigma=26 和 27。把 Windows 在第 130/5929 个 NAF 列保存的检查点交给 Android type 20，恢复后文件与 Windows 独立运行逐字节相同。
- M1310741、B1=2、sigma=26。Android type 71 与 Windows CUDA 的完整保存文件逐字节一致。
- 同一 M1310741 任务从 type 74 开始，首个切片触发误差检查，类型切换为 71 后完成。最终文件与直接运行 type 71、Windows CUDA 的文件逐字节一致。该设备上的 type 74 独立算术路径仍未通过。
- 真机 type 1 显式 tune 保存了 `[opencl.stage1]` 数据，其测量使用 OpenCL 设备事件。
- M251、B1=50、sigma=26。type 0、1、20 都返回因子 `27271151`。Windows CPU Stage 2 使用 Android 导出的 `ECMSTAGE2N` 行语法和 M521 的保存文件，校验并完成两条曲线。
- 本地原始证据在 `data/android-*.log` 与 `data/android-desktop/`。对应代码入口为 Android 的 `ecm_android_ntt.cpp` 和共享的 `src/opencl/stage1/ntt/workflow.cpp`。

## Android 1.2 Tune 页面

- 底栏的 Tune 页接入共享 OpenCL Stage 1 调优入口，设置 NTT 类型、指数、B1、设备、批大小范围、测量预算和 NAF 窗口。应用可逐批测量、重新测量已有记录并在安全边界停止。
- 档案导入通过共享解析器验证 `[opencl.stage1]`，再原子写入原文件字节。导出使用 Android 文件选择器复制整个档案。正式用法见 [Tune](../../Android/ECM/README.md#tune)。
- HUAWEI FOA-AL00 实测展开高级选项、开始调优和停止。停止时输出 `RESULT: STOPPED`，已完成的一条 type 0 记录保存在档案里。通过系统文件选择器导出并重新导入后，页面仍显示一条记录。
- Gradle 成功生成 Debug APK 和仪器测试 APK，JVM 单元测试通过。三项真机仪器测试覆盖桌面档案的逐字节导入、拒绝重复的 OpenCL 记录且保留原档案、type 1 批大小调优、端点校验和跨 NTT 类型恢复。
- 本地证据位于 `data/android-tune-ui-build.log`、`data/android-tune-ui-*.xml` 和 `data/android-tune-ui-exported.toml`。

## Android 1.3 与桌面 OpenCL 矩阵

- OpenCL 切换到 `[ntt.opencl].matrix`，桌面与 Android 共用解析器。采用与 `[ntt].matrix` 一致的表头和行布局，沿用共同字段的语义，保留 OpenCL 执行链与计划选项。
- 本轮直接切换格式。OpenCL 匹配精确指数和 B1，CUDA 及 CPU 保留各自的区段。
- FOA-AL00 上通过桌面格式导入、候选测量与同任务复用、拒绝重复行以及跨 NTT 类型恢复的仪器测试。
- Windows OpenCL 构建成功，Edwards Stage 1 从新矩阵命中计划并完成端点校验。Montgomery、Edwards CRT13 和 P−1（含 CRT12）回归通过。Windows 的共享档案读写器回写实测档案时，两张矩阵内容保持一致。证据位于 `data/experiments/ntt-opencl-win-stage1/` 和 `data/experiments/ntt-opencl-portable-roundtrip-v2/`。

## Android 1.4 Tune 参数和日志

- Tune 表单生成桌面 `-tune` 的参数串，Android 和桌面使用同一个解析器。Type 扩展为多选，`exp` 与 `length` 互斥，`exp`、`length`、`naf` 和 `batch` 各有双滑块和两个整数输入框。
- `time` 使用每组 100 毫秒的单位，粗测和精测组数对应 `repeat=A:B`。总预算仍以秒计。实时日志从批量开始时就显示进度，并随候选测量更新。开始和停止按钮固定在 Tune 页底部。
- FOA-AL00 真机验证了连续多选、两个滑块独立改值、精确输入 128 点、运行中显示命令与批量进度、停止后显示 `RESULT: STOPPED`。四项仪器测试覆盖命令参数、档案、Stage 1 端点与恢复。Windows OpenCL 构建通过，同样拒绝同时指定 `exp` 和 `length`。本地证据位于 `data/experiments/android-tune-controls/` 和 `data/android-tune-controls-build.log`。
