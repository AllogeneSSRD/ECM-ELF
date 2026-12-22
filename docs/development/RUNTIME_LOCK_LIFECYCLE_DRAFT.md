# 运行时文件锁与历史清理验收

当前实现见[文件并发与持久责任](../architecture/OVERVIEW.md#文件并发与持久责任)。基线为 0.100.0 的 `1b23dd3a`，测试对象为本地 0.100.1。Windows 上移除了每个 Stage2 worker 的额外锁和 PRP-CF 的独立结果锁。保留队列及 GUI 各自的共享所有权，未增加集中式全局锁文件。

## 现场与边界

Windows 生产目录首次只读调查记录到 680 个空锁文件，含备份 9 个。当前目录内的 671 个文件中有 617 个 PM1 任务锁、46 个 PRP-CF 锁、4 个旧 Stage2 worker 锁、1 个 PrimeNet 运行锁、2 个队列和 GUI 共享载体及 1 个 Stage1 checkpoint 锁。后续维护工具只读预览得到 668 个候选，另有 3 个受保护。预览没有判断进程占用情况，未在生产目录调用清理或部署程序。

同一份队列允许多个不同 worker 同时持有。按 worker 重复建立另一个 Stage2 排他文件没有增加保护。PRP-CF 写入和维护需根据规范化目录选取相同锁，异地缓存写入同一输出时仍须竞争。若输出是共享平铺目录，按结果名区分任务。

## 回归记录

证据根目录为 `data/experiments/lock_lifecycle/`。以下统计是文件数量及功能检查，未测算时间、吞吐或功耗。两个旧版复现测试均在新增的锁文件断言处停止。新版运行完整用例，并检查了相同的输出目录。

| 范围 | 结果 | 证据 |
| --- | --- | --- |
| Windows Stage2 重叠 PART | 旧版两个消费者退出后有 3 个锁文件。新版运行后只有 1 个队列共享锁。另测输出阻塞时同一 worker 被拒绝，不同 worker 可以推进 | `red_stage2_064159575/concurrent/`、`s2_065235069/concurrent/`、`s2_065235069/publication-lock/duplicate.log` |
| Windows PRP-CF 分离目录 | 相同历史队列从 4 个锁文件降至 1 个。跨缓存根、尾部分隔符、旧锁持有者、清理冲突均有覆盖 | `red_prp_064159575/old queue/`、`prp_065235069/old queue/` |
| 资源生命周期 | Windows 与 WSL Ubuntu 跨进程探针验证分区、全队列、GUI、强制终止、128 次重开、原有锁及非空和硬链接保护 | `win_065227559/`、`linux_build_065328361/checks/` |
| 发布及队列编辑 | 原 GUI 调度夹具拦截点已失效，改到实际的原子写入接口。重测 P95、GUI、结果发布及锁超时 | `shared_native_064625500/`、`deletion_064642014/`、`atomic_065040975/` |
| Stage1 与 Stage2 | CPU Stage1 6 组恢复、Stage1 分批交接、CPU 与 CUDA 和 OpenCL 双向队列恢复、0.99.1 旧直接和队列存档重试 | `stage1_065241887/`、`restart_065241854/`、`cuda_065241854/`、`ocl_065241854/`、`actual_direct_065241971/`、`actual_queue_065241971/` |
| PrimeNet | 36 项离线模拟，包含后台实例互斥、正常退出及终止后的锁文件检查 | `prime_065235069.log` |
| 历史清理 | 预览不修改文件，验证占用、硬链接、非空、备份、非匹配路径和重复执行，POSIX 拒绝应用 | `cleanup_065308114/`、`linux_build_065328361/maintenance/` |

Windows 可通过 `tools/build/test/build_resource_leases.ps1` 显式指定新的 Build 和 Evidence 目录执行跨进程探针。Linux 使用 C++17 编译 `tools/test/resource_lease_probe.cpp` 与 `src/io/files.cpp` 后调用 `tools/test/test_resource_leases.py --probe <程序> --out <新目录>`。历史清理回归入口为 `tools/test/test_runtime_lock_cleanup.py --out <新目录>`。

## 未验证项

- POSIX 实测限 WSL Ubuntu 的锁探针及清理保护。未覆盖不支持 OFD 的旧内核、多机网络文件系统或 Linux 完整应用。
- PM1 覆盖 CUDA 和 OpenCL 编译及共用独占锁探针，未运行生产 PM1 任务。
- 没有对生产目录执行清理。全量升级需先停止共享资源的旧进程。
