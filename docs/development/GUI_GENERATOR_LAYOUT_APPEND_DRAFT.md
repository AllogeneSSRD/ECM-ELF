# GUI 生成器布局与分段追加开发草稿

## 需求

- 曲线选项改为两列：第一行是推荐曲线数和去重勾选框，第二行是块/SM 和目标显卡。
- 输出选项改为两列：第一行是覆盖 B1 和存档名，第二行是排序下拉框。
- 目标 worktodo 已有 `[Worker #N]` 标签时，新任务加入对应 worker 最后一个分段的末尾。本轮修改暂不提交。

## 实现与依据

- `src/gui/app.cpp` 使用两列选项表。每个输入框占满所在单元格宽度；排序选项来自 `src/gui/worktodo_gen.cpp` 支持的字段，另保留 `n,k,b,c` 组合。
- `src/gui/worktodo_gen.cpp` 用 `src/core/ecm_ini.h` 的 worker 标签规则定位分段。已有标签下只插入新任务，不重复标签；缺失标签在文件末尾补建。
- 目标原内容按字节保留。目标存在分段时先写临时文件、再次核对目标内容，再替换目标文件；无分段时沿用末尾追加。预览与写入之间用大小、修改时间和内容摘要检测变化。

## 验证

- 2026-10-11：先用已有 worker 标签的目标文件复现：旧版在文件末尾重复标签，导致 worker 1 的新任务出现在 worker 2 标签后；两项位置检查失败。
- `ecm_gui` 与 `ecm_gui_gen_test` 构建通过；生成器测试 98/98 通过，涵盖已有标签、重复标签、缺失标签、无标签预览拒绝写入、等长外部改写；GUI 自检 36/36 通过。
- 尚未做生成器面板的人工视觉检查。运行中的 worker 也会重写队列；当前没有跨进程共享锁，写入前再次核对内容与原子替换只能缩小并发冲突窗口，不能完全消除它。

## 后续处理

本草稿保留待用户处理。本轮按用户要求不提交。

## 0.99.0 的 GUI v2 生成器

使用说明见 [Worktodo 生成器](../usage/GUI_V2.md#worktodo-生成器)。本轮实现保留在 [generator.cpp](../../src/ecm/application/gui_v2/views/generator.cpp)、[worktodo_gen.cpp](../../src/ecm/application/gui/worktodo_gen.cpp)、[pm1_assignment.h](../../src/io/pm1_assignment.h) 和 [worktodo_hint.h](../../src/io/worktodo_hint.h)。

- 目标来自当前工作流，排除跳过 Stage1 的 Worker。按最终任务数轮流分配，共享队列归并到同一文件。使用队列锁、文件身份和预览快照，多文件先共同检查后逐个原子发布。写入中途的磁盘故障无法跨文件回滚。
- Pfactor 默认转换，转换时共用本批 B1。B2 留空时已有 Pminus1 保留 B2，转换项用 0。显式覆盖或置零默认删除试除深度。未转换的 Pfactor 只供整批预览和复制。
- 对照本机 `.refactor/prime95/commonc.c` 的任务前缀处理，支持 AID 后或首字段的 `FFT=` 和 `FFT2=`。本机不使用元数据选择变换长度。交接、保存文件改名和 P−1 的 B2 解析保留原字段。
- GUI v2 Release 构建通过。`tools/test/gui/gen_test.cpp` 126 项，`worktodo_sections_test.cpp` 52 项，`p95_worktodo_test.cpp` 36 项，PrimeNet 模拟端与 HTTP 夹具分别 35、86 项通过。另与 `tools/ecm_worktodo/ecm.py` 比对 6 组 ECM 输出，逐字节一致。
- `tools/test/gui_v2/app_test.cpp` 覆盖宽窄布局、均分开关、真实 Worker 列表、不同队列合并、中文路径、拦截过期配置、仅复制和运行中追加。临时记录位于 `build_local/worktodo-0990/` 和复用的 `build_local/primenet-review-0986-{cli,gui}/`。未使用生产队列，未向 PrimeNet 发送数据。

## 0.99.0 的 B2 控件与工作流重载

- [B2 覆写](../usage/GUI_V2.md#b2-覆写)由 ECM 和 P−1 共用。各任务类型单独保留输入，按最终 B1 换算，覆写字段以十进制整数输出。旧版 GUI 和 Python 的原文覆写路径保持兼容。
- [重载工作流配置](../usage/GUI_V2.md#重载工作流配置)允许在运行中核对同步时间。保存前比较磁盘基线，排除 PrimeNet 的同步时间，再合并未保存编辑，持锁后再次核对。人工重载保留生成器输入和仍可用的 Worker 选择。
- Release 生成器测试通过 143 项。GUI v2 状态、应用和完整模拟 Worker 测试通过，包含修改时间变化、首次添加或更新同步时间、同字段冲突、运行中核对与阻止完整重载。日志见 `build_local/worktodo-0990/ratio.log` 和 `build_local/primenet-review-0986-gui/ratio-{state,app,full}.log`。尚未人工检查桌面菜单和弹窗。
