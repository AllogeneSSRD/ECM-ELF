# 梅森因子数据集

工具位于 `tools/ecm_dataset/`，默认数据库为该目录的 `ecm_stage2_dataset.sqlite`，不提交 Git。默认路径按脚本位置解析，显式相对路径按工作目录解析。

## 持久数据

只保留 `mersennes` 与 `factors` 两张核心表，当前模型为Montgomery PARAM0：原梅森指数、因子/重数与素性状态，以及每因子的一个 sigma、B1/B2、群阶/点阶及其分解。没有每次扫描、导入或运行的 observations/frontier/history 表。Edwards使用下文独立分析入口，输出带模型身份的JSON/CSV，不写入这两表。

普通 analyze/ingest 保留当前要求的支配替换：新 B1≤旧 B1、新 B2≤旧 B2，且至少一项严格减少。界限相等不替换；失败/未胜出的 sigma 不持久化。所有保存比较使用 lcm，choose12 只是由点阶导出的查看口径。

B2=0 表示该点 Stage1 已足够。成功条件应根据点阶而非仅群阶推导；单素数 Stage2 界限要保留素数幂约束。目录整除检查不等于素性证明。

## 操作入口

| 脚本 | 用途 |
| --- | --- |
| `ecm_dataset.py init/summary/analyze/ingest` | 导入目录、统计、计算阶、导入 Stage2 result |
| `scan_sigma.py` | 按 exponent/sigma 闭区间扫描已有因子 |
| `search_sigma.py` | 从已知因子或生产 result 多核遍历、随机抽样，独立输出 B1/B2 前沿 |
| `prepare_dataset.py` | 批量准备因子和 sigma 的实验候选 |
| `run_production_dataset.py` | 先生成计划，再运行 Stage1/Stage2 正负对照 |
| `export_dataset.py` | 只读导出核心表、CSV 和身份 |
| `migrate_dataset.py` | 将受支持旧 schema 转为当前核心数据 |
| `dataset.py` / `param0_order.gp` | 共享存储、界限、GP 模型和分解 |
| `edwards_order.py` / `edwards_order.gp` | Atkin-Morain Edwards群阶、点阶、分解及48LCM界限，独立输出 |

Python 使用标准库。计算群阶、点阶及拆解因子需要 PARI/GP。显式 `--gp <path/name>` 优先，省略该选项时从 PATH 查找 gp.exe/gp。显式无效路径报错。

## 多核 sigma 搜索

用 [search_sigma.py](../../tools/ecm_dataset/search_sigma.py) 为已知素因子寻找界限更低的曲线。输入生产目录时，工具会重新计算原始 sigma 的数学界限，分别列出评分最低的候选和两项界限均不变差的候选。生产文件和因子数据库保持只读。

在仓库根目录运行。需要 Python 3.10+ 和 PARI/GP，可用 `--gp 路径` 指定程序。以下三条命令可分别运行。

```powershell
python tools/ecm_dataset/search_sigma.py --factor 39752927 --model am --sigma-range 1:10000
python tools/ecm_dataset/search_sigma.py --results .\production --random 1000 --seed 42 --workers 12
python tools/ecm_dataset/search_sigma.py --results .\production\results.json.txt --model param3 --sigma-range 1:100000 --max-b2 0
```

### 输入和抽样

- `--factor` 接收十进制整数。`--results` 接收逐行 JSON 文件或目录。目录只扫描第一层的 `result`、`results` 以及文件名包含 `result` 的 `.txt`、`.jsonl` 和 `.json` 文件。两个选项均可重复、混用。目录中有其他格式的同名文件时直接指定文件。
- [读取器](../../tools/ecm_dataset/sigma_inputs.py) 提取 ECM 命中记录的 `factors`，跳过 NF 和其他工作类型。按 `exponent` 或 `k,b,n,c` 校验扣除 `known-factors` 后的整除关系。`N` 和旧格式 `N_hex` 表示实际模数。`known-factors` 不自动成为搜索目标。输入按算术关系校验，未校验提交校验和。格式或整除异常会报告文件和行号。
- GP 分解复合因子，按不同的素因子 p > 3 和模型分组，同组去重原始 sigma。`--model auto` 对手填因子用 `am`，对文件识别 `Edwards.sigma`、`GMP-ECM-param3.sigma`、顶层 `sigma` 和 `param`。普通 Montgomery 未写 param 时取 0。显式改用其他模型时只对比同模型的原始 sigma。
- `--sigma-range A:B` 包含两端。`--random N` 在每组中无放回抽样 N 次，可叠加区间。省略区间时使用模型的完整搜索范围。AM 为 1…2⁶⁴−1，PARAM0 为 6…2⁶⁴−1，PARAM1/3 为 1…2³²−1，PARAM2 为 2…2³²−1。多模型共用显式区间时须全部合法。相同种子和区间复用同一序列，退化项计入尝试数。每个 sigma 对应的曲线可能重复。

### 读结果

默认结果位于 `data/experiments/sigma_search/<时间戳>/`。`summary.json` 按组列出 `baseline` 与 `search`，`frontier.csv` 给出两组各自的非支配组合、sigma、群阶、点阶、分解和仅 Stage1 所需的最小 B1。大整数请按文本读取。两个界限都相同的记录只留最小 sigma。

| 字段或选项 | 含义 |
| --- | --- |
| `search.best`、`baseline.best` | 满足上限时分数最低的记录，无可用候选时为空。默认分数为 `5000 × B1 + max(B1,B2)`，`--weight` 可调整 5000。这里不使用数据库写入的比例门限 |
| `comparison_baseline` | 优先用 `baseline.best`。原始 sigma 均超限时，保留其中分数最低的作为对照，标记 `eligible=false`。无有效原始点时为空 |
| `score_improved` | 新候选的最低分是否严格低于对照。缺少任一方时为空 |
| `dominant_improvement` | 相对 `comparison_baseline`，B1、B2 均不增加且至少一项减小的最低分候选 |
| `--max-b1`、`--max-b2` | 同时筛选基线和搜索结果。`--max-b2 0` 只选 Stage1 即可消去的点。默认保留超限的前沿记录，标记 `eligible=false` |

[GP 模型](../../tools/ecm_dataset/search_sigma.gp) 在有限域上求群阶和基点阶 r。AM 固定 m=48，Montgomery 默认 m=1，可用 `--lcm 12` 切换。对有效阶 `r / gcd(r,m)` 使用 [bounds](../../tools/ecm_dataset/dataset.py) 计算最小素数幂界限，允许 Stage2 消去一个大于 B1 的剩余素数。退化构造不参与排名。所有入选前沿的点都会复算，逐素因子验证点阶最小性。

这些界限适用于标准单素数 Stage2。没有模拟 Brent–Suyama 扩展、具体后端的参数范围、其他因子的同时命中或整条生产曲线的运行时间。原记录的实际 B1/B2 可能高于其数学下界。最优性仅限给定区间或抽样以及所选评分。

例如 M12277 的因子 59715329，AM 原始最佳 sigma 20260944 的界限为 (19, 31)。遍历 1…10000 后，最低分 sigma 5665 的界限为 (2, 59)，B2 增加。若要求两项都不变差，选 sigma 6165 的 (11, 19)。它和原曲线的群阶同为 59710464，点阶却从 14927616 降到 30096。样本来自 `data/experiments/ada-ntt-20261208/stage1/gl512-timing4/`，结果和 12 条前沿记录的独立 C++ 核对见 `data/experiments/sigma_search/perf-03/production-full/{frontier.csv,cpp-verified.jsonl}`。

### 已有界限时加速

只需要满足两项上限的候选时，可加 `--sieve`。例如要改善上面的 (19, 31)，可以这样运行。

```powershell
python tools/ecm_dataset/search_sigma.py --factor 59715329 --model am --sigma-range 1:10000 --sieve --max-b1 19 --max-b2 31
```

预筛对搜索点先计算 Q = [m × lcm(1…B1 上限)]P。可行的 Q 必为单位元或阶不超过 B2 上限的素数阶点。B2 上限不超过 B1 上限时只需检查单位元。否则用小步大步法检查此区间内是否存在消去 Q 的倍数。横坐标相同允许正负两种符号，合数倍数与末段越界产生的额外候选会在完整求阶时排除。

预筛需要同时指定两项上限。`search.screened` 是跳过完整求阶的尝试数，退化项单列。`search.frontier` 仅保留达标组合，基线始终完整求阶。预筛成本随 B1 和 √B2 增长，上限宽松或素域较小时可能比全量求阶慢。可先取相同区间分别试跑。

### 续跑与性能

`--output` 指定新目录。中断后沿用输入、模型、倍率、区间、抽样数和批大小，添加 `--output 原目录 --resume`。可省略种子，程序从 `checkpoint.sqlite` 恢复。已提交批次复用局部前沿，未提交批次重算。脚本摘要、Python 主次版本或 GP 版本不同时拒绝续跑。进程数和评分权重可调整。全量搜索可修改筛选上限，预筛续跑必须保留 `--sieve` 和原上限。重新发布会覆盖该目录的 CSV 和 JSON。

```powershell
python tools/ecm_dataset/search_sigma.py --factor 39752927 --random 5000 --seed 42 --output data/experiments/sigma_search/am-example
python tools/ecm_dataset/search_sigma.py --factor 39752927 --random 5000 --output data/experiments/sigma_search/am-example --resume --max-b2 0
```

每个工作进程常驻一个单线程 GP。`--workers` 默认为可用逻辑 CPU 数，最多 12，显式指定可增加。`--batch-size` 默认按各因子位宽、总任务数和预筛上限分别选择。`--stack` 默认每进程 64M。`--timeout` 默认每次 GP 请求 300 秒，超时终止本次搜索，可提高限时续跑。大素因子的点计数和群阶分解可能很慢，建议先小批估计。

下表为 AMD Ryzen AI 9 HX 370、Python 3.14.7、PARI/GP 2.17.3 上的 AM 试跑，每格一次，单位为尝试数/秒。计时从准备 GP 到最终前沿复核，含启动、因子处理及检查点写入，排除最后的 CSV/JSON 写入。未测功耗。相同输入在三档进程数下的全量 CSV 逐字节一致，预筛结果与全量前沿的达标子集一致。

| 因子与负载 | B1、B2 上限 | 全量 1 进程 | 全量 12 进程 | 全量 24 进程 | 预筛 12 进程 |
| --- | --- | ---: | ---: | ---: | ---: |
| 28628989695577，遍历 1…8192 | 53、3491 | 1533.0 | 10093.6 | 11680.2 | 17204.4 |
| 3740809188848298874514458320563758983497238991，随机 96 次，种子 20261215 | 5000、1000000 | 3.4 | 21.6 | 24.8 | 193.9 |

按未取整计时，12 进程全量相对单进程分别加速 6.58、6.40 倍。12 进程加预筛后相对同进程全量分别加速 1.70、8.99 倍。第一组仅 sigma 3945 达标，第二组没有达标点。后者只反映全部被筛除的负载。其他机器和长任务未验证。证据在 `data/experiments/sigma_search/perf-03/am{45,152}-{1,12,24,sieve}/`，含 `summary.json`、`frontier.csv` 与记录脚本 SHA-256 的检查点。入口脚本摘要前缀为 `25dc9e41071c55be`。

## Edwards群阶与点阶

[独立入口](../../tools/ecm_dataset/edwards_order.py)接收已知素因子p和完整uint64 sigma，按[共享C++构造](../../src/common/curve/edwards.h)重建Atkin-Morain曲线。GP先证明p素性、排除退化并核对基点，再通过等价Weierstrass模型计算群阶/点阶、完整分解及各因子的素性。Python核对Hasse界、分解乘积与点阶整除关系。数学映射及最小点阶验证见[固定参考](../reference/ECM_EDWARDS_MATH.md#41-在有限素域计算群阶与点阶)。

```powershell
python tools/ecm_dataset/edwards_order.py `
  --prime 3740809188848298874514458320563758983497238991 `
  --sigma 320289107620271 --exponent 10937 `
  --output data/experiments/edwards_order_single

python tools/ecm_dataset/edwards_order.py `
  --fixtures tools/ecm_dataset/fixtures/edwards_mersenne_ca.json `
  --output data/experiments/edwards_order_reference
```

输出目录必须不存在。`--exponent`可选，仅检查p整除 `2^exponent−1`，没有数据库的9999上限；p必须是已知素因子，不能把未分解的复合梅森数作为有限域模数。`--timeout`默认每条曲线120秒，`--stack`默认128M。完整GP脚本可在GP中直接读取后调用 `ecm_edwards_order(p,sigma)`。

每条曲线保留输入脚本、stdout/stderr及摘要；顶层保留GP版本、exe/libpari摘要和脚本/fixture快照，汇总为 `summary.json`、`orders.csv`。`complete`表示所有计算和内部检查完成，外部GO是否匹配单列为 `reported_relation`、`reported_relations` 和 `all_reported_group_orders_match`；不把外部样本差异掩盖成通过。`point_order`是原始基点阶，`order_after_48`为其除以与48的GCD；B1/B2前沿按48LCM口径和单剩余素数推导，B2=0表示仅Stage1即可消去。数学界限不代表运行时整数范围内均可执行。

用户提供的17行mersenne.ca数据在PARI/GP 2.17.3下逐行核对，15行完整群阶一致；原表和配对顺序原样保留在fixture，未将其视作独立下载的站点快照。两处差异为：

- M13883，p=`190998088435897266796075481606147454353399`、sigma=`4674866307349397`：完整群阶是 `190998088435897266796654466340963036240192`，为给定乘积的3倍；分解中应为 `3³`。给定乘积既不满足该p的Hasse界，也不是该初始点的精确阶。
- M15173，sigma=`1038876698`：给定分解精确复现Montgomery PARAM3的群阶 `5347934906960045728053670085517242297419632`。同sigma的Edwards群阶为 `5347934906960045728048506633196338632580320 = 2⁵·5·23·37·39276842736193050294128280208551253177`，不能将该行作为Edwards群阶的正对照。

原始证据为 `data/experiments/edwards_group_order_20261016/reference_03/`，C++构造及独立点阶验证为同根的 `validation_02/`，CLI检查为 `cli_01/`。17组的d和基点坐标全部与实际C++构造一致；24组小素域组合中22组有效并通过独立逐点计数，2组被双方判退化；另验证6种无效输入和5种缺失证据。汇总为 `data/benchmarks/edwards_group_order_20261016/qualification_01/summary.json`，SHA256=`34970b36e80673744736847c3bba4a0f9635e85859afd7a7bc39c29ce731a1f8`，同目录 `orders.csv` 保留17行结果。可使用 `test/build/native/build_edwards_order_probe.ps1` 构建CPU探针，再运行 `test/stage1/test_edwards_group_order.py --reference <完整fixture输出> --probe <探针exe> --output <新证据目录>` 复核。

`edwards_order.py` 专用于指定 sigma 的复核。批量搜索见[多核 sigma 搜索](#多核-sigma-搜索)。生产诊断的适用后端见[群阶模块](../architecture/GROUP_ORDER.md)。这两个独立脚本均不写入 Edwards 数据库或自动执行生产正负对照。

## 扫描策略

本节适用于写入数据库的 `scan_sigma.py`。

扫描参数为 `--exponent-range <first:last>`、`--sigma-range <first:last>`，端点包含，可只传单值。exponent 范围 1…9999，sigma 为 6…2⁶⁴−1。只扫描已入库因子；因子十进制位数可由 min/max 选项限制，每次 GP 调用有 timeout。

扫描脚本提供显式策略，与普通导入的支配规则分开：

- `normal`（扫描默认）：按 5000·B1+max(B1,B2) 严格降低选择；若 B1/B2 没有同时严格降低，还要求 B2<100000·B1。
- `strict`：B1、B2 都严格降低才替换。
- `either`：至少一项严格降低；若不是两项都严格降低，还要求 B2<100000·B1。可能依赖扫描顺序，不保证两项单调。

三种扫描策略首次保存均要求比例上限。日常 analyze/ingest 不使用这些扫描策略，继续采用双项不增且至少一项减小。每次改善立即提交，Ctrl+C 保留已提交数据；没有扫描进度表，重跑被丢弃 sigma 可能再次计算。

## Result 与生产验证

ingest 验证实际 N 整除原梅森数、raw factor 是 proper divisor、算术无 bad factor；拆解 raw composite 后，为 proven prime 分析 sigma。余因子结果需明确原 exponent，不能仅从位宽推断。

生产 runner 先准备 CPU 参考保存点，实际 Stage1 的归一化 X/checksum 必须一致，再执行 Stage2。负对照只要求目标因子不出现，不要求无其他因子。runner 当前限制 GPU1，日志/save/结果/冻结身份写到实验目录，运行完成后另调用 ingest 才更新数据库。

详细参数和调用入口见 [工具 README](../../tools/ecm_dataset/README.md)。实际替换依据为 [store_best](../../tools/ecm_dataset/dataset.py#L168)，评分为 [bound_score](../../tools/ecm_dataset/dataset.py#L162)。
