# CPU Stage 2 统一性能矩阵测绘指南

本目录维护 CPU Stage 2 的统一采集与绘图工具链，覆盖全位宽 16 档对照、49 格位宽 × $B_2$ 矩阵、版本对比以及 1 / 2 / 4 批次并发矩阵，默认复用原版数据路径与图表文件名，便于在 `git diff` 中逐图核对版本差异。

## 固定路径约定

| 角色 | 固定路径 | 说明 |
|---|---|---|
| 统一采集与调度入口 | `tools/bench/bench_stage2_cpu_matrix.py` | 支持 `--suite full-width \| eds-gw \| batch-concurrency \| all \| none`，自动断点续跑并可选 `--plot --publish` |
| 位宽 × $B_2$ 与并发绘图 | `tools/bench/plot_stage2_eds_gw_matrix.py` | 绘制 `stage2-eds-gw-width-b2-time.png`、`stage2-eds-gw-width-b2-ratio.png` 及 `--batch-concurrency` 双图 |
| 全位宽叠加绘图 | `tools/bench/plot_stage2_cpu_full_width.py` | 叠加历史 GPU/CPU/Prime95 参考与当前 CPU 4T 实测，绘制 `-log` / `-linear` |
| 版本对比热图 | `tools/bench/plot_stage2_cpu_versions.py` | 对比两个版本的 `eds-gw/matrix.json`，绘制 `stage2-cpu-versions-fixed.png` |
| 原始输入保存点 | `data/stage2/0854/inputs/*.save` | 24 份固定 Edwards 保存点（318–499,986 位），所有版本共用 |
| 历史参考基线 | `data/benchmarks/stage2_cpu_0933/` | 0.93.3 冻结对照（含 `full-width-historical-b2/`、`eds-gw/`、`four-way/`、`prime95/`、`rss-budget/`） |
| 当前版本数据目录 | `data/benchmarks/stage2_cpu_<ver>/` | 例如 `data/benchmarks/stage2_cpu_01063/`（含 `samples/*.meta.json`、`matrix.json`、`matrix.csv`、`figures/`） |
| 文档公开图表目录 | `docs/performance/attachments/` | 同名替换原图，便于 `git diff` 逐图审阅 |

## 常用命令

### 1. 运行全套 CPU Stage 2 矩阵并直接出图发布

```powershell
python -B tools/bench/bench_stage2_cpu_matrix.py `
  --exe build_local/cpu/bin/ecm.exe `
  --out data/benchmarks/stage2_cpu_01063 `
  --baseline data/benchmarks/stage2_cpu_0933 `
  --threads 4 --memory-mib 4096 --affinity 0,2,4,6 `
  --suite all --plot --publish
```

### 2. 仅基于已有数据重绘并同名替换图表（不重跑基准）

```powershell
python -B tools/bench/bench_stage2_cpu_matrix.py `
  --out data/benchmarks/stage2_cpu_01063 `
  --baseline data/benchmarks/stage2_cpu_0933 `
  --suite none --plot --publish
```

### 3. 单独调用各原版绘图器

```powershell
# 49 格位宽 × B2 耗时曲线与速度比热图
python -B tools/bench/plot_stage2_eds_gw_matrix.py `
  data/benchmarks/stage2_cpu_01063/eds-gw/matrix.json `
  --out-dir data/benchmarks/stage2_cpu_01063/figures

# 1 / 2 / 4 批次并发耗时曲线与拓扑退化热图
python -B tools/bench/plot_stage2_eds_gw_matrix.py `
  --batch-concurrency data/benchmarks/stage2_cpu_01063/batch-concurrency/matrix.csv `
  --out-dir data/benchmarks/stage2_cpu_01063/figures

# 全位宽 16 档历史叠图
python -B tools/bench/plot_stage2_cpu_full_width.py `
  --overlay data/benchmarks/stage2_cpu_01063/full-width-historical-b2/matrix.csv `
  --out-dir data/benchmarks/stage2_cpu_01063/figures `
  --stem stage2-edwards-cpu-gpu-full-0933-overlay

# 版本对比热图（0.93.3 vs 0.106.3）
python -B tools/bench/plot_stage2_cpu_versions.py `
  data/benchmarks/stage2_cpu_0933/eds-gw/matrix.json `
  data/benchmarks/stage2_cpu_01063/eds-gw/matrix.json `
  --output data/benchmarks/stage2_cpu_01063/figures/stage2-cpu-versions-fixed
```
