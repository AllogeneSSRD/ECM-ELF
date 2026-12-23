# ECM Report Tools

从 [PrimeNet ECM Progress](https://www.mersenne.org/report_ecm/) HTML 报告导入 SQLite，并查询 / 可视化梅森数 ECM 进度。

依赖：Python 3.10+ 标准库；绘图还需 `matplotlib`、`numpy`。

默认数据库：`tools/ecm_report/ecm_progress.db`（可用 `--db` 或环境变量 `ECM_DB` 覆盖；`.db` 不进 git）。

## Mersenne.ca P-1 工作量报告

从仓库根目录运行。前三条命令分别补齐报告、导入和绘图，最后一条启动持续维护。下载和导入使用 Python 标准库，绘图需要 `matplotlib`、`numpy` 和 `Pillow`。

```powershell
python tools/ecm_report/download_pm1.py --keep --once
python tools/ecm_report/import_pm1.py
python tools/ecm_report/plot_pm1.py
python tools/ecm_report/download_pm1.py
```

- `download_pm1.py` 启动时检查一次，随后在每天 UTC 01:00 检查最近 7 个 UTC 日期（含当天）。每天有因子和无因子报告各一份，只补齐缺失或空白的文件。一次请求结束后至少等待 5 秒才发起下一次。下载完成后验证日期、类别和文本结构，再按原字节保存。失败的文件留待下次检查重试。默认目录为脚本旁的 `tools/ecm_report/pm1_reports/`，可用 `--out-dir` 指定。默认目录由 Git 忽略。[Mersenne.ca P-1 报告](https://www.mersenne.ca/factored_counts_report_pm1/)
- Windows 下双击本机脚本 `download_pm1_keep.bat` 可持续维护报告。运行窗口需要保持打开。`--keep --once` 只扫描补齐一次。`--once` 单次刷新当天两份报告，可加 `--date YYYY-MM-DD` 指定日期。持续模式也可用 `--interval HOURS` 按指定小时数重复检查。
- Windows 下双击本机脚本 `import_pm1.bat` 即可导入下载目录内的 P-1 文本，也可直接运行 `import_pm1.py`。`--in-dir` 和 `--db` 可覆盖输入目录和数据库。默认 SQLite 文件为 `data/experiments/pm1_report/pm1_progress.db`，该文件缺失时可使用脚本旁已有的 `pm1_progress.db`。`pm1_reports` 保存来源和文件 SHA-256，`pm1_counts` 按报告日、类别、位宽桶、工作量档保存指数个数，工作量值 0 代表 `no-PM1`。原文相同的文件会跳过，同日期和类别的更正会整份替换。
- `plot_pm1.py` 默认生成最新完整报告日的热度图、最近两个完整报告日的净变化 PNG、最近最多 14 个完整报告日的 GIF。完整报告日含有两类报告。`--plot` 可指定图形；`--from`、`--to` 使用 `YYYY-MM-DD`，给定起始日时，日度差值和动画以该日为基线。日度动画每一帧与首日比较，并共用色标。只有一天数据时默认绘制热度图。输出默认写入脚本旁的 `tools/ecm_report/img/`，可用 `--out-dir` 指定。

横轴为梅森数位宽，单位为百万位，`10M` 桶覆盖位宽 `10,000,000–10,999,999`。`--lo 0 --hi 199` 可放大至前 200 个位宽桶。纵轴为源报告的 P-1 工作量档（GHz-days），保留 `no-PM1` 类别。热度图颜色表示桶内的指数个数；净变化图和动画中，蓝色为净增加，红色为净减少。所有图都用浅灰色（`#e6e6e6`）表示零值。变化量按同一工作量档内的指数计数相减，表示两个快照之间的分布差异。历史报告的分档定义可能不同，计算差值需要选用相同分档的日期。

### 按月下载和绘图

```powershell
python tools/ecm_report/download_pm1.py --monthly --from 2026-01-01 --to last
python tools/ecm_report/import_pm1.py
python tools/ecm_report/plot_pm1.py --plot change --monthly --change-months 2 --from 2026-01-01 --to last
python tools/ecm_report/plot_pm1.py --plot timeline --monthly --from 2026-01-01 --to last
python tools/ecm_report/plot_pm1.py --plot timeline --monthly --cumulative --from 2026-01-01 --to last
```

- `--monthly` 只选择日期范围内的每月 1 日，包含两端。省略 `--from` 时从结束日期所在年份的 1 月 1 日开始。`--to last` 对下载表示当前 UTC 日期，对绘图表示数据库中的最新完整报告日。月度下载结束后退出。
- `--plot snapshots --monthly` 为每个完整月初报告生成一张状态 PNG。`--plot status-timeline --monthly` 将这些状态按日期顺序制成 GIF。每帧显示该月的实际指数计数，同一位宽和日期范围内使用同一个对数色标。
- `--plot change --monthly --change-months 2` 以每个可用月为起点，绘制相隔两个月的比较图，例如 1 月 → 3 月、2 月 → 4 月。各图使用同一色标；`--change-months 1` 可生成相邻月份的 PNG。
- `--plot timeline --monthly` 的 GIF 每帧比较相邻月份，例如 1 月 → 2 月、2 月 → 3 月。各帧使用同一色标。缺失的报告日期会提示，并跳过起点或终点缺失的比较。
- 加上 `--cumulative` 后，GIF 以选定范围内第一个完整月初报告为固定基线，每帧显示当月计数减去基线计数，例如 1 月 → 2 月、1 月 → 3 月。基线月本身不生成帧，所有帧使用同一色标，文件名包含 `monthly_cumulative`。

本机批处理脚本 `plot_pm1_last.bat` 可从默认数据库绘制最新完整报告的 0–100M、100–350M 和 0–1000M 热度图。图片标题显示实际日期，文件名固定以 `_last.png` 结尾，重跑会更新这三个文件。`--hi` 指最后一个桶的下边界，因此绘制到 100M 时使用 `--hi 99`。

本机批处理脚本 `plot_pm1_monthly.bat` 可从默认数据库绘制 0–50M、100–350M 和 0–1000M 三个范围的逐月状态 PNG、逐月状态 GIF 和累计变化 GIF。九条绘图命令默认选择最新完整报告所在年份的月初快照，按位宽范围写入 `tools/ecm_report/img/monthly/` 下的三个子目录。批处理脚本和 `img/` 目录由 Git 忽略。

双击本机脚本 `plot_pm1_monthly_changes.bat`，可重绘 2026 年 0–1000M 的两个月差值图，输出到 `tools/ecm_report/img/2026-monthly/`。

## 历史 Stage2 结果转换

从仓库根目录执行 `rewrite_stage2_results.py`，它只生成本地文件，不发送结果：

```powershell
python tools/ecm_report/rewrite_stage2_results.py `
  --input data/experiments/submission/source.snapshot.jsonl `
  --targets data/experiments/submission/targets.json `
  --ini data/experiments/submission/ecm.snapshot.ini `
  --geometry-logs data/experiments/submission/stage2_screen.log `
  --legacy-version 0.31.0 `
  --output data/experiments/submission/export/results.json.txt `
  --audit data/experiments/submission/export/audit.json
```

`targets.json` 是数组，每项目标包含整数 `exponent`、十六进制字符串 `N_hex`、十进制字符串数组 `known_factors`。必须按实际余因子提供，工具精确验证目标关系；不能仅按 save 文件名推定。无合数见证的目标会停止供复核，格式测试不得上传到服务器。这里的元数据、原始结果、INI、CRC 和审计文件均应保存在 Git 忽略目录。

只处理完整且无错误/无因子的 CUDA Stage2 单曲线回执。相同曲线的重复或较小 B2 结果被去重；剩余相邻源行、递增记录号、相同数学工作与版本的曲线合并。真实完成日期保留。输出不覆盖旧文件，`--audit` 记录全部取舍和源文件身份。实际 d/poly-size 可直接来自完成回执，`--geometry-logs` 也可传多份关联日志；整批参数一致且证据不冲突时，按 `b2 → d → poly-size` 输出，requested_D 不算依据。

Montgomery 不写 Edwards 标记。FFT 使用仓库固化的 Prime95 正容量参考；GPU 多层 NTT 不冒充单一 Stage2 FFT。转换后的 CRC32 按公开 ECM 规范串重算，省略缺少依据的 security-code。`--ini` 按全局/`[Worker #N]` 读取 user/computer，`--worker` 默认 1，空值省略。

CRC 的 16 个槽位、空值与 sigma 规则、UTF-8 编码、反射多项式和十六进制输出方式统一见 [checksum 计算方法](../../docs/usage/ECM_RESULTS.md#checksum-计算方法)。JSON 键顺序不参与计算；版本、参考 FFT 或参与规范串的值改变时，必须重新计算。

缺失或非数字版本使用 `--legacy-version` 的迁移标签，默认来自 `src/core/ecm_program_version.h`；这不会重建缺失的逐条历史二进制版本。已有合法数字版本保持原值；已提交结果保留原文，不因当前版本或字段排版变化而重复申报。结果规范、版本更新规则及实际服务器验收范围见 [ECM 结果输出](../../docs/usage/ECM_RESULTS.md)。回归入口是 `test/stage2/test_stage2_result_rewrite.py`，验证重复覆盖、连续批次、模型标记、实际参数及顺序、目标拒绝和独立按位 CRC；它始终离线运行。

## 内部格式压缩与 checksum 修复副本

`compact_results.py` 从同一目标的一份 Stage1 JSONL、对应 Edwards save、旧 CUDA Stage2 JSONL 及提交文件生成可审阅副本。它验证 sigma 一一对应、save 的实际 N/B1 和已知因子关系，按 save 顺序重排 Stage1，压缩 Stage2 的重复目标字段并将执行信息归入 stage2-engine；原始版本、时间、调优样本和每条内部观察保留。旧构建哈希未知时明确标记 unknown，不借用当前构建身份。

```powershell
python tools/ecm_report/compact_results.py `
  --stage1 data/experiments/results/source/stage1_results.jsonl `
  --save data/experiments/results/source/curves.save `
  --stage2 data/experiments/results/source/stage2_results.jsonl `
  --submission data/experiments/results/source/results.json_2.txt `
  --output data/experiments/results/review
```

输出目录必须不存在。工具不会改写源文件或账本，也不会发送网络请求；提交文件副本按最终字段补算 checksum。`--os`/`--architecture` 说明源运行平台，默认 Windows/x86_64；未知平台不能沿用默认值。它不判断哪些历史行已经提交，已有接受回执的行不可重复申报。

生产日志读取的公共适配入口为 `result_format.normalize_result`，兼容旧/新 CUDA 布局。旧别名 N_hex 仅在内存中从经过整除验证的目标重建；新格式不得再次写回这些大字段。调优导入和主要基准采集器使用该入口。

## 快速流程

```bash
# 0. （可选）定时下载报告 → html/YYYY-MM-DD.html
python download_ecm.py --once          # 测一次
python download_ecm.py                 # 每 2 小时循环

# 1. 导入报告
python import_ecm.py html/2026-07-29.html
# 或批量导入 html\ 下全部文件（建议加 --force 以便非交互覆盖同日）
import_html.bat --force
# 或
python import_ecm.py report.html

# 2. 各 t-level 最小指数
python query_min_exponents.py

# 3. 两日进度差（默认次新 → 最新）
python query_changes.py

# 4. 密排柱状图（默认指数 1–20000）
python plot_ecm.py

# 5. 两日变化图（热度图用 --plot heatmap 或 --plot both）
python plot_changes.py
```

## 数据模型（简要）

| 表 | 作用 |
|---|---|
| `exponents` | 主表：是否分解、**最新** `t_level` / `curves`、最近报告时间 |
| `progress_history` | **稀疏**历史：仅在 `t_level`/`curves` 相对上次快照变化时写入一行 |
| `ecm_report_imports` | 报告日期、原始报告时间和格式。无进度变化的报告也登记日期 |

- `factored_date`：仅在观测到从「无已知因子」迁到「有已知因子」时写入  
- 报告日取自页面 `Current time: YYYY-MM-DD … UTC` → `YYYYMMDD`  
- 某日状态（as-of）= `report_date <= D` 的最近一行；绘图默认读主表即可

---

## `download_ecm.py`

按间隔从 PrimeNet 下载 ECM Progress HTML，保存到 `html/YYYY-MM-DD.html`（日期取自页面 `Current time`；同日覆盖）。

```bash
python download_ecm.py [--lo 1] [--hi 100000] [--interval 2] [--once]
                       [--out-dir PATH] [--timeout 120]
```

| 参数 | 说明 |
|---|---|
| `--lo` / `--hi` | 指数范围（默认 `1`–`100000`），同时用于 `ecmnof_*` 与 `ecm_*` |
| `--interval` | 下载间隔（小时，默认 `2`） |
| `--once` | 只下载一次后退出 |
| `--out-dir` | 输出目录（默认 `tools/ecm_report/html`） |
| `--timeout` | HTTP 超时秒数（默认 `120`） |

请求 URL：

```text
https://www.mersenne.org/report_ecm/?txt=1&ecmnof_lo=LO&ecmnof_hi=HI&ecm_lo=LO&ecm_hi=HI
```

---

## `import_ecm.py`

解析 PrimeNet 的两个梅森数据区，支持纯文本 `<pre>` 和 Wayback 等来源的 HTML 表格。传入目录时按报告内的 UTC 日期顺序导入其中的 `*.html`，同日先处理纯文本报告。仅导入 HTML 表格时，补写空缺日期的历史，沿用已有的最新状态和同日完整报告。每个成功导入的报告日均登记在 `ecm_report_imports`，`progress_history` 只保存有进度变化的行。

```bash
python import_ecm.py <report.html 或目录> [--db PATH] [--force]
python import_ecm.py html/wayback
```

| 参数 | 说明 |
|---|---|
| `html` | PrimeNet ECM Progress HTML 文件或待导入的目录 |
| `--db` | SQLite 路径（默认 `ecm_progress.db`） |
| `--force` | 允许纯文本报告更新已有日期 |

HTML 表格遇到已有日期会自动跳过。纯文本报告导入前会压缩已有的冗余进度行，同日冲突时在 TTY 下询问，非交互环境可用 `--force`。

批量导入可用同目录 `import_html.bat`（按文件名排序处理 `html\*.html`；可用环境变量 `ECM_HTML_DIR` 改目录）：

```bat
import_html.bat --force
import_html.bat --force --db ecm_progress.db
set ECM_HTML_DIR=D:\path\to\html
import_html.bat --force
```

---

## `query_min_exponents.py`

查询主表：每个 `t_level` 下，有因子 / 无因子的**最小指数**。

```bash
python query_min_exponents.py [--db PATH]
```

| 参数 | 说明 |
|---|---|
| `--db` | SQLite 路径 |

输出示例：

```text
Level	Exponents with known factors	Exponents with no known factors
75	N/A	1277
70	1213	1619
...
```

---

## `query_changes.py`

对比两个日期的进度（**as-of 稀疏历史**）：取各日 `report_date <= D` 的最近快照再比较。

```bash
python query_changes.py [--db PATH] [--from YYYYMMDD] [--to YYYYMMDD] [--all]
```

| 参数 | 说明 |
|---|---|
| `--db` | SQLite 路径 |
| `--from` | 起始日；省略时：若也无 `--to` 则为次新历史日，若仅有 `--to` 则为最早 |
| `--to` | 结束日；省略时为最新历史日 |
| `--all` | 额外列出 as-of 未变化的指数 |

默认：历史事件日中的**次新 → 最新**。

输出块：Changed（as-of 差异）、First seen、History events（窗口内实际写入行）、Newly factored。

---

## `plot_ecm.py`

密排柱状图：范围内每个库中指数占 1 像素宽（无空位）；  
纵轴 `y = (t_level - 5) + 5 × min(1, curves / curves_to_test)`（`t_level` 为当前档）。

单图和视频都用柱集合批量绘制，减少密排柱很多时创建绘图对象的开销。

```bash
python plot_ecm.py [--lo 1] [--hi 20000] [--db PATH] [--date YYYYMMDD]
                   [--color factored|level]
                   [--plots separate|merged|overlay|all|known|no_known]
                   [--xtick-gap 1000|auto] [--compress N] [--compress-agg avg|max]
                   [--ymin Y] [--ymax Y] [--fig-height INCHES] [--dpi N] [--vgrid]
                   [--out PATH] [--csv PATH]
```

| 参数 | 说明 |
|---|---|
| `--lo` / `--hi` | 指数范围（默认 `1`–`20000`） |
| `--db` | SQLite 路径 |
| `--date` | 可选 as-of 日（稀疏历史）；省略则用主表最新 |
| `--color` | `factored`（默认，按是否分解分色）或 `level`（按 t-level） |
| `--plots` | 输出哪些图（默认 `separate`）；`merged` 合并；`overlay` 见下；`all` 含 overlay；或 `known` / `no_known` |
| `--xtick-gap` | 横轴刻度：整数间隙（默认 `1000`）；`auto` 为像素均匀刻度 |
| `--compress` | 每像素合并 N 个连续指数（默认 `1`） |
| `--compress-agg` | 压缩桶内聚合：`avg`（默认）或 `max` |
| `--ymin` / `--ymax` | Y 轴起止（默认自动）；例如 `--ymin 40` |
| `--fig-height` | 图高度（英寸，默认见脚本）；**像素高度 ≈ `--fig-height` × `--dpi`** |
| `--dpi` | 输出 DPI（默认 `100`；约 1 柱 = 1 像素宽） |
| `--vgrid` | 在 **x 轴刻度位置**画竖虚线（与 `--xtick-gap` / `auto` 标记一致；默认关闭） |
| `--out` | 输出路径或文件名前缀；多图时自动加后缀 |
| `--csv` | 可选，将摘要表写入 CSV |

### `--plots overlay`

同图叠画，**横轴以 known（有因子）密排为基准**：

1. 每个 no_known 映射到**最近 known 像素**（同像素多个取 **max(y)**）  
2. 先画 known 柱 `[0, y_known]`（前景色）  
3. 仅当 `y_no > y_known` 时，在上方画超出段 `[y_known, y_no]`（后景色）  

### 调整 Y 轴起点 / 图高度（代码位置）

优先用命令行；若要改默认值，编辑 `plot_ecm.py`：

| 想改什么 | CLI | 代码位置 |
|---|---|---|
| Y 轴下限 | `--ymin 40` | `plot_bars()` / `plot_overlay()` 内 `ax.set_ylim(...)` |
| Y 轴上限 | `--ymax 75` | 同上 |
| 图高度（像素） | `--fig-height 8 --dpi 100` → 约 800px 高 | 顶部 `DEFAULT_FIG_HEIGHT` / `DEFAULT_DPI` |
| 图宽度 | （由柱数决定） | `fig_w = max(n / dpi, 4.0)` |

终端同时打印按 `t_level` 的摘要：`count / min_exp / max_exp / known / no_known / mean_progress`。

示例：

```bash
# 默认：两张分离图，刻度每 1000
python plot_ecm.py

# known 为 x 基准的叠画 + x 刻度竖线
python plot_ecm.py --plots overlay --vgrid --xtick-gap 1000

# 压缩用 max + overlay
python plot_ecm.py --plots overlay --compress 4 --compress-agg max

# Y 从 40 起，图高约 800 像素
python plot_ecm.py --plots overlay --ymin 40 --fig-height 8 --dpi 100
```

### 按日期范围生成 ECM 视频

从仓库根目录分别生成画面和编码。日期范围包含首尾，可用 `YYYYMMDD` 或 `YYYY-MM-DD`。下面的例子沿用 overlay 图的绘图参数。

```powershell
python tools/ecm_report/plot_ecm.py --date 20261109..20261208 --plots overlay --xtick-gap 1000 --hi 20000 --vgrid --ymax 75.5
python tools/ecm_report/render_ecm_video.py tools/ecm_report/output/ecm_20261109-20261208_1-20000_factored/overlay --fps 6
```

生成阶段按自然日写入一张 `YYYYMMDD.png`。当天没有新记录时沿用此前的进度，标题仍显示当天日期。是否已有因子沿用单日图的规则，以主表当前分类为准。日期范围内每种图各有一个帧目录，`--plots all` 可生成四种图。默认输出到脚本旁的 `output/ecm_<起止日期>_<指数范围>_<颜色模式>/`，可用 `--out` 指定批次目录。重跑同一批次会覆盖原目录里的同名 PNG，全部帧生成后更新清单。每批画布尺寸固定，Y 轴默认固定为 19.5–75.5，可用 `--ymin`、`--ymax` 覆盖。X 轴延续每日的密排顺序，新增指数时刻度位置可能移动。

加上 `--incremental` 时，生成前扫描每种图的帧目录。请求范围内已有同名 PNG 的日期会跳过，只生成缺失帧。补帧时沿用同一目录内已有画面的像素尺寸。要在原目录追加日期，用 `--out` 指回同一批次目录；要按新绘图参数重绘全部帧，省略 `--incremental`。

编码阶段按帧目录中的 `frames.json` 选择日期。默认在该目录旁输出同名 MP4，可用 `--out` 改路径，用 `--fps` 改播放速度。改帧率时可直接复用已有 PNG。帧生成完毕后重新编码即可更新 MP4。编码需要带 `libx264` 的 FFmpeg，可以放在 PATH 或用 `--ffmpeg PATH` 指定，生成帧的步骤可独立执行。[FFmpeg 文档](https://ffmpeg.org/ffmpeg.html)

编码画质由 `--quality` 控制，切换模式时可直接复用帧目录。

- `sharp` 默认优先保留细线。宽、高分别不超过 1920、1080 像素时，先在 RGB 中用最近邻放大 2 倍，再以 H.264 4:2:0、CRF 12 编码。更大的帧沿用原尺寸并按编码要求补齐奇数边。
- `compact` 以原尺寸和 CRF 18 编码，适合希望保留原先文件大小和尺寸的情况；奇数边补齐一像素。
- `lossless` 用 `libx264rgb` 在源尺寸做 RGB 无损编码。适合逐像素查看或留档，播放时需要播放器支持 RGB H.264。[FFmpeg 编解码器文档](https://ffmpeg.org/ffmpeg-codecs.html#libx264_002c-libx264rgb)

---

## `plot_changes.py`

从稀疏 `progress_history` 还原指定日期的状态。默认只生成最近两个报告日期的变化图；热度图需用 `--plot heatmap` 或 `--plot both` 选择。默认指数范围为 `1–20000`，热度图覆盖全部报告日期。图片默认写入仓库忽略的 `tools/ecm_report/figures/`，可用 `--out-dir` 指定其他目录。

```bash
python tools/ecm_report/plot_changes.py
python tools/ecm_report/plot_changes.py --compress 10 --compress-agg avg
python tools/ecm_report/plot_changes.py --plot both --from 20261001 --to 20261018 --lo 1000 --hi 10000 --range-size 500
python tools/ecm_report/plot_changes.py --plot heatmap --metric progress --out-dir data/figures
python tools/ecm_report/plot_changes.py --plot heatmap --hide-zero --last-days 60
python tools/ecm_report/plot_changes.py --plot both --last-days 60 --compress 10 --range-size 100 --xtick-gap 2000 --vgrid --max-height-px 800 --max-width-px 1200
```

| 参数 | 说明 |
|---|---|
| `--plot change\|progress\|heatmap\|both` | 绘制变化图、热度图或两者；默认 `change`，`progress` 是变化图的兼容别名 |
| `--from` / `--to` | `YYYYMMDD`，可以是未导入报告的日期；进度图按该日期以前的最后记录还原状态，要求前后日期有序；热度图只显示区间内实际导入的报告日期 |
| `--lo` / `--hi` | 指数闭区间，默认 `1–20000` |
| `--range-size` | 热度图每列的指数区间宽度，默认 `1000`；从 `--lo` 开始分组，例如 `100` 会将 `1–20000` 分成 200 列；刻度疏密由 `--xtick-gap` 控制 |
| `--xtick-gap N\|auto` | 两张图共用：整数表示按指数值每 N 标一个刻度（默认 `1000`），`auto` 表示在图上均匀放置刻度并标实际指数；热度图按刻度所属的指数分箱定位 |
| `--vgrid` | 两张图共用：在当前 x 轴刻度位置画竖向虚线，默认关闭 |
| `--compress N` | 只用于变化图：每 N 个连续指数合成一柱，默认 `1`；热度图用 `--range-size` 控制指数分箱 |
| `--compress-agg avg\|max` | 变化图压缩后柱高的聚合方式，默认 `avg`；`max` 使用组内最大进度 |
| `--ymin Y` | 设置变化图的纵轴下限，例如 `--ymin 19.5`；默认根据柱高和首次出现的标记自动选择，包含未完成 t25 的进度 |
| `--last-days` | 可选，选择截至 `--to` 的最近 N 个自然日；变化图取窗口开始前一天的状态作比较基线，热度图显示窗口内的报告日期；与 `--from` 同用时采用较晚的起点 |
| `--max-height-px` / `--height-span-days` | 热度图高度上限默认 800 像素；60 个自然日对应此高度，较短日期跨度按比例缩小，较长跨度保持上限；单日等短跨度保留足够标注空间 |
| `--max-width-px` | 热度图宽度上限，默认 2800 像素，最小 500；细分指数区间时仍逐格保留数据，横轴标签随可用宽度抽稀 |
| `--metric curves\|progress` | 热度图颜色单位，默认 `curves`，可选归一化进度 `progress` |
| `--hide-zero` | 仅用于热度图：增长量为 0 的格子不着色，显示白色背景；全为 0 时省略色标；输出文件名增加 `_hidezero`，默认关闭 |
| `--db` / `--out-dir` / `--dpi` | 数据库路径、图片目录和分辨率；数据库也可用 `ECM_DB` 指定 |

变化图的灰柱是起始日状态，青色是两日间净增长，红色是回退或更正，紫色是结束日首次出现的指数。小幅变化另用顶端标记指出，柱段高度仍表示真实差值。压缩时按结束日指数顺序分组，只用两日均存在的指数计算可比较的柱高；同组首次出现的指数另用紫色三角标记，整组均为首次出现时画紫色柱。组内增长和回退可能在 `avg` 中互相抵消，或被 `max` 遮住；标记仍指出发生过变化的组。纵轴沿用 `plot_ecm.py` 的 t-level 进度刻度。

热度图按报告日期分行，每格累加该区间指数在该日期**相对前次记录的正向变化**。`curves` 将已完成的较低 t-level 所需曲线数与当前档曲线数相加，再计算增量；跨档位也计入。`progress` 改用进度图的纵轴差值。颜色越深，增长越多；首次出现没有前值，不计入增长；回退或更正不抵消正向变化。`--hide-zero` 会将零增长格子留白，不改变统计量。报告日期是数据库观测时间，不代表每条曲线实际提交的时间。纵向像素高度按所选日期跨度自动计算并受到上限约束，日期标签也随高度抽稀；日期数据不合并。脚本在终端输出首次出现和回退事件数。

---

## 环境变量

| 变量 | 说明 |
|---|---|
| `ECM_DB` | 默认数据库路径（各脚本的 `--db` 均可再覆盖） |

## 样例文件

- `example/GIMPS ECM Progress - PrimeNet.html` — 导入用样例报告  
- `html/` — `download_ecm.py` 下载目录（gitignore，按日覆盖）  
- `report.html` — 本地工作用报告（可选）
