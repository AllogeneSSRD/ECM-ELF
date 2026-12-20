# CUDA Stage1 计时与硬件计数器

`profile_stage1.py` 提供两种实验。Type 20 通过生产 Edwards Stage1 对照单流、同步双流和异步双流。P−1 从生产程序取得 Type 71／74 的 PRPLL 计划，再用同一 CUDA context 测一个或两个独立任务。采集器适用于本机 Windows Ada CUDA。离线汇总只需要 Python 和已导出的原始文件。

## 准备

1. 用仓库的本机构建生成 `ecm.exe` 和相邻的 `ecm_cuda.dll`。CLI 默认读取 `build_local/bin/ecm.exe`，也可用 `--exe` 指定其他构建。准备阶段复制程序和 DLL，记录文件 SHA-256、设备 UUID、驱动和测试工具源码的 SHA-256。
2. 安装 Nsight Systems 和 Nsight Compute。工具默认从 NVIDIA 安装目录查找 CLI，也可在采集时用 `--nsys`、`--ncu` 指定 `.exe`。P−1 的 C++ 探针默认用仓库的 CUDA／MSVC 工具链选择器编译。已有对应源码编译的探针时可传 `--probe`。
3. 每项实验使用一个新目录。缺省输出位于 `data/experiments/`。目标 GPU 按 PCI 地址排序，保存的 `experiment.json` 会列出逻辑序号、物理地址和 UUID。测试前确认目标 GPU 的其他负载符合实验条件。工具不调时钟、功耗或生产 worker 状态。

## Type 20 三种调度

```powershell
$tool = 'tools/bench/stage1/cuda_profile/profile_stage1.py'
$run = 'data/experiments/type20-512-ab'
python $tool prepare-type20 --output $run --device 0 --device 1 --p 19937 --length 1024 --batch 512 --b1 4096
python $tool run $run --phase timing --repeats 3 --parallel-devices
```

`--device` 和 `--batch` 可重复。每个设备、批量先用 B1=128 运行一次生产程序，读取实际 CRT 上限、融合位、分派和内存记录。工具将这些字段写进各样本的独立 tune 文件，仅通过 `uses` 固定调度。隔离 tune 行的名义速率只用于选中方案。样本吞吐取正式执行日志的 CUDA 设备计时和实际 NAF 列数。默认 Graph 16、NAF 6、sigma 起点 20260922。batch 1 只运行单流。一次对照固定算术长度和分派，融合或分离由当前指数和长度的生产准入决定。

## P−1 Type 71／74 与同长度对照

```powershell
$tool = 'tools/bench/stage1/cuda_profile/profile_stage1.py'
$run = 'data/experiments/pm1-19m-ab'
python $tool prepare-pm1 --output $run --device 0 --p 19561309 --plan 71 --plan 74 --plan 74:786432 --batch 1 --batch 2
python $tool run $run --phase timing --repeats 3
```

省略计划长度时由生产 worker 选择。`TYPE:LENGTH` 以点数固定长度，可用于同长度对照。生产入口默认用 B1=127 的单任务验证计划，检查 Guard、Gerbicz 和 Prime95 保存点。主循环探针默认用每任务 8,192 步、每 16 步一张 Graph、固定指数位模式 `0xb269` 和 512 步预热。用 `--steps` 调整计时长度，值须为 16 的正整数倍。两路初始余数独立生成，提交交错，使用共同起点和末端汇合的 CUDA event 计时。探针禁用显式 L2 持久化。生产检查、准备、回读和归一化在探针计时之外。探针的 `batch=2` 衡量同一 GPU 上两个独立任务的主循环吞吐。生产 worker 按调优记录选批并处理任务队列，批量配置见 [P−1 调优](../../../../docs/usage/TUNE.md#pm1-stage1-tune)。

## 采集与汇总

Nsight Systems 临时文件写入仓库根目录的 `nsys/run-*/`，退出时清理。正式报告留在实验目录。参见[手动采集与清理规则](../../README_NSYS.md)。

无插桩计时完成后，在管理员 PowerShell 中对同一个实验目录运行以下命令。若本机的 NVIDIA 计数器权限已开放，可直接在当前 PowerShell 采集。

```powershell
python $tool run $run --phase nsys
python $tool run $run --phase ncu
python $tool report $run --html docs/web/stage1-counter-study.html
```

- **Timing** 交错各变体，保存每次设备耗时、输出 SHA-256 和 NVML 采样。时钟、功耗和温度使用利用率至少 80% 的样本。不同 GPU 可用 `--parallel-devices` 并行，同一 GPU 的样本始终串行。工具会把重复数固定到本次实验目录。
- **Systems** 使用 CUDA Graph 节点、CUDA API 和 10 kHz 的 Ada 设备计数器。Type 20 从首个迭代前向截到末个逆向。P−1 按探针的 NVTX 区间截取，再使用区间内首尾 kernel 的边界。GPU 忙时用区间并集。两流重叠百分比以 GPU 忙时为分母。计数器包括设备级 SM Issue、在途 warp、SM/Tensor 活跃、DRAM 读写和 CUDA API 次数。用 SQLite 和 UUID 核对实际设备。
- **Compute** 在另一轮采集逐内核硬件计数和动态 SASS，缓存与时钟控制设为 `none`。Type 20 先完成 Systems，工具从该轨迹提取精确的 CUDA 符号、launch skip、grid 和 block，再选择代表性的前向、融合逆向及乘积逆向。P−1 采集单个稳态 `step1` 的全部 kernel，batch 2 检查两个实际 stream。计数器包含发射、eligible warp、活跃 warp、stall、分支、谓词开启 lane、L2 和 DRAM 字节。Kernel Replay 会串行化内核，延迟及资源归因按单内核解读。双流实际发射和重叠使用 Systems。 [Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) · [Nsight Systems 设备指标说明](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)
- **Report** 离线重读 SQLite、raw CSV 和 SASS CSV，核对样本数、实际设备、选中的内核和对应输出，生成 `summary.json`。可用 `--html` 在 `docs/web/` 生成本地报告，只采集计时的实验用 `--timing-only` 出报告。Type 20 的 SASS 按 CTA 归一，P−1 的 SASS 按每任务的 `step1` 归一。整数类包含整数地址与比较。FP32 lane 只计谓词开启的线程。设备 DRAM 百分比和单内核字节量分别保留。

`--phase all` 可在有计数器权限时顺序执行三个阶段。每次采集都保留应用日志、命令、原报告、导出文件和结果。重复同一命令会复用已完成的样本，未完成的尝试保留并使用新的 `attempt-*` 目录重跑。用 `--timeout` 指定单个应用或 profiler 样本的超时秒数，默认 300。更换二进制、输入、重复数或 profiler 版本时另建实验目录。

计数器缺失、调度回退、终点不一致或剖析窗口不完整会使验证失败，依据相应样本的 `app.log` 和 `profiler.log` 排查。若 Nsight 报告 `rpc Start` 超时或计数器资源占用，确认同设备的其他 profiler 会话已结束，再重跑该阶段。P−1 的 NCU 采集可单独执行。`report` 在样本不足时会标出缺失的配置和阶段。

报告里的 `iter/s` 是全批工作量。比较优化时先看无插桩吞吐，再结合实际发射、重叠和停顿解释瓶颈。不同位宽、B1、Graph、计划形状或检查点策略应视为不同的实验条件。生产配置见 [Type 20 调度配方](../../../../docs/performance/TUNE_NTT_uses.md#crt_dual_stream) 和 [P−1 调优](../../../../docs/usage/TUNE.md#pm1-stage1-tune)。
