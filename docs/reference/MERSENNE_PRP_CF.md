# 梅森余因子 PRP-CF

已知一个或多个因子后，可以在完整的梅森数上做一次普通底 3 PRP 的连续平方，再对余因子做一次比较。**同一个指数和底数，只要保留了完整、校验通过的终值，新增已知因子时就能重做末尾比较。** 只有 `res64` 的结果记录通常不够。

Prime95、PrMers 和 Mlucas 都有这条路径。本次核对的 PRPLL 快照提供了连续平方和模除 9，仍按完整梅森数判定。ECM-ELF 的独立程序、缓存和 proof 复核见[本地 PRP-CF 使用说明](../usage/PRP_CF.md)。

## 测的是哪个数

记 $M=2^p-1$，已知因子的乘积为 $F=\prod_i f_i$，**待测余因子**为 $C=M/F$。直接输入 $C$ 作为已知因子会反过来测 $F$。列表只包含部分已知因子时，未列出的部分仍在 $C$ 中。

[GIMPS 术语表](https://www.mersenne.org/various/glossary.php)将这项工作称为 PRP-CF。区分三个编号可以避免把任务发错。

| 字段 | 含义 |
| --- | --- |
| [PrimeNet 工作偏好](https://www.mersenne.org/worktypes/) 160 / 161 | 余因子首测 / 复核 |
| `PRP-3` | 以 3 为底，单看这个字段无法区分普通 PRP 和余因子 PRP |
| `residue-type=5` | 下述余因子判据，复核时还需匹配底数和已知因子 |

输入要求每个 $f_i>1$，$F\mid M$，$1<F<M$。允许正确的重数。仅验证各项分别整除原数会漏掉重复计入，例如 $23\mid M_{11}$，但 $23^2\nmid M_{11}$。若 $C=1$，没有剩余目标。公式只需要精确整除，不要求各项都是已证明的素数。对外登记已知素因子另有语义。

## Type 5 判据

以下取 $\gcd(a,M)=1$。定义两个标准非负余数

$$
V=a^{M-1}\bmod M,\qquad T=a^{F-1}\bmod C.
$$

因为 $C\mid M$，先模 $M$ 再模 $C$ 等于直接模 $C$。于是

$$
\begin{aligned}
V-T &\equiv a^{FC-1}-a^{F-1} \\
    &\equiv a^{F-1}\big((a^F)^{C-1}-1\big) \pmod C.
\end{aligned}
$$

$a^{F-1}$ 在模 $C$ 下可逆，所以

$$
\boxed{V\bmod C=T}\quad\Longleftrightarrow\quad
(a^F)^{C-1}\equiv 1\pmod C.
$$

若 $C$ 是素数，费马小定理保证等式成立。输入、运算及校验均正确时，**不相等可以判合数，相等只表示通过该底的 PRP**。有效的费马底数是 $a^F\bmod C$。直接算 $a^{C-1}\bmod C$ 通过必然推出 Type 5 通过，反过来一般不成立。固定底测试没有多轮随机 Miller–Rabin 的误判概率保证。

例如用合数指数 $p=147$ 做数学边界测试，取 $F=M_{147}/49$。此时 $C=49=7^2$，$3^F\bmod49=31$，$31^{48}\bmod49=1$，而 $3^{48}\bmod49=43$。这是说明两种判据差异的构造样例，不属于 PrimeNet 的素指数任务。

**为什么不选底 2？** 对奇素数 $p$，任一素因子 $q\mid M$ 满足 $\operatorname{ord}_q(2)=p$，故 $q\equiv1\pmod p$。于是 $C\equiv1\pmod p$，且 $2^p\equiv1\pmod C$。底 2 对这里的合数余因子也总会通过。底 3 在奇数 $p$ 时满足 $M\equiv1\pmod 3$，可安全做下面的模除法。偶数指数需另行处理，不能套用逆 9。

### 连续平方和模除 9

以 $X_0=3$ 起步，每步 $X_{i+1}=X_i^2\bmod M$。恰好 $p$ 步后

$$
X_p=3^{2^p}\bmod M=3^{M+1}\bmod M,\qquad
V=X_p\cdot9^{-1}\bmod M.
$$

这里有三个容易混淆的判断。

| 目的 | 判断 |
| --- | --- |
| 完整 $M$ 的普通底 3 PRP | $X_p\equiv9\pmod M$，等价于 $V=1$ |
| 余因子 Type 5 | $V\bmod C=3^{F-1}\bmod C$ |
| 只有原始 $X_p$ 时做独立复核 | $X_p\bmod C=3^{F+1}\bmod C$，由上一式两边乘 9 得到 |

模除 9 不能用截断整除。可用 GMP 求逆，也可连续两次模除 3。每次选 $r=(-x)\bmod3\in\{0,1,2\}$，则 $(x+rM)/3$ 恰好整除且仍在 $[0,M)$。PRPLL 以 32 位字从高到低做这个除法，最高字只有 $p\bmod32$ 位。

平方链的优势是 $2^p\equiv1\pmod M$，高位能回卷，整段没有依赖 $F$ 的乘法位。若 $b=\operatorname{bitlength}(F-1)$，计算 $T$ 的普通二进制法只需 $b-1$ 次平方及 $\operatorname{popcount}(F-1)-1$ 次乘底，另有整除、转换和取模。$b\ll p$ 时适合复用全模数算术。若 $C$ 已很小而只关心本地素性，直接对 $C$ 做素性检测更合适。若必须复现 Type 5 的布尔结论，可在模 $C$ 下直接算有效底的费马式，但这样得不到全模数 $V$。这些是运算量分析，没有设备计时。

## 四份源码的分工

版本固定到本地 `.refactor/` 下的提交。链接指向对应源码，行号均以该提交为准。

| 项目与提交 | 主循环终值的处理 | 能否据此直接判余因子 |
| --- | --- | --- |
| [Prime95 `17537963b3cb`](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/commonb.c#L11845-L11905) | GWNUM 连续平方，校正后对模 $C$ 的两边做比较 | 能 |
| [PRPLL `13f370c57729`](https://github.com/gwoltman/gpuowl/blob/13f370c57729f420675b2fbba8e01a536d398570/src/Gpu.cpp#L3683-L3692) | 先判 `equals9`，再 `doDiv9` 和截取余数 | 该快照只判完整 $M$ |
| [PrMers `aa48ff325645`](https://github.com/cherubrock-seb/PrMers/blob/aa48ff32564597ce6b1f0e48a0b0dabf43c1835a/src/math/Cofactor.cpp#L33-L60) | 主机取回全长整数，GMP 直接在模 $C$ 下算 $T$ | 能 |
| [Mlucas `2312029ea975`](https://github.com/primesearch/Mlucas/blob/2312029ea9759276f1df9f1f8e75b03f88316593/src/Mlucas.c#L3357-L3512) | 计算 $B=3^{F-1}\bmod M$，检查差值能否被 $C$ 整除 | 能 |

### Prime95

- `prime95/primenet.h:257–264` 定义五类余数。`commonc.c:3121–3156` 解析 `PRP=`、`PRPDC=`、底、余数类型和带引号的因子列表。`commonb.c:12036–12056` 优先使用任务指定值，默认底为 3。无因子时把默认 Type 5 转为 Type 1。
- `commonb.c:12058–12122,12508–12542` 的 `prp` 在二次幂优化路径安排连续平方，梅森数的最终校正幂为 $-2$。关闭优化时 Type 5 直接取指数 $M-1$。`13065–13097` 在结果计数处校验、撤销移位并调用 `basemulg`。证明或分块增加的迭代不能改变取值位置。
- `isPRPg` 中变量 `N` 对应这里的 $C$。`mpz_divexact` 从 $M/C$ 恢复 $F$，`exponentiate_mpz` 先在全模数上求 $3^{F-1}$，再把两边分别约到 $C$。比较用副本，所以合数报告的 `res64` 取自 $V$，并非 $V\bmod C$ 或差值。`commonb.c:13538–13546` 在合数分支写余数与类型，`res2048` 还受长度和配置限制。
- `ecm.cpp:1351–1373` 的 `generatePRPWorkUnit` 继承并补充已知因子，清空原任务 ID，设置底 3、类型 5。`12338–12353` 所示 ECM 自动插入分支要求启用 PrimeNet、标准梅森形式、因子字符串至少 21 字符且指数低于 `MaxAutoPRPExponent`（默认 5000000）。这些是这条分支的调度条件，数学判据不依赖它们。

### PRPLL

这里的 PRPLL 对应 `.refactor/gpuowl/`，远端是 `gwoltman/gpuowl`。三个位置共同决定其能力。

1. `src/Worktodo.cpp:141–180` 识别梅森 PRP 行、指数、AID 和两个预处理字段。它没有把后面的底、Type 5 和因子列表放进测试参数。因此带因子的行可能被当成普通 PRP 接收。
2. `src/Gpu.cpp:3564–3572,3683–3692,3738–3788` 在 `kEnd=E` 读完整数据，以 `equals9` 判断完整 $M$，随后用 `doDiv9` 得到 $V$。必要时继续平方到 `kEndEnd` 做块校验。可在模除后保留完整 `words`，等校验成功再做余因子判断。校验失败或回滚必须丢弃该次终值。
3. `src/Task.cpp:179–201` 的 `writeResultPRP` 固定输出余数类型 1。[AutoPrimeNet 支持矩阵](https://download.mersenne.ca/AutoPrimeNet/)也未给 PRPLL 列出 160、161。帮助文本中的 PRP-CF 调优示例不能证明该分支完成了余因子比较。这个判断限于核对的版本。

### PrMers 和 Mlucas

**PrMers** 是将 GPU 终值交给 CPU 的直接参考。`src/io/JsonBuilder.cpp:160–218` 的两个结果入口都先重建整数，以模 $M$ 的逆 9 校正，再根据因子列表调用 `isCofactorPRP` 或比较 1。`src/math/Cofactor.cpp:37–59` 用 `mpz_powm` 计算右端，`JsonBuilder.cpp:635` 选择类型 1 或 5。注意 `validateFactors` 这个函数只逐项检查原数，单独复用它不足以验证乘积。

**Mlucas** 在 `src/Mlucas.c:2546–2562` 先保存完整梅森 PRP 的报告余数，再进入 `Suyama_CF_PRP`。它在模 $M$ 下做差，负值补 $M$，随后精确求 $C$ 并求余。因为 $C\mid M$，补 $M$ 不影响结论。`3508–3510` 以余数的有效字数为零判通过。函数前注释把合数条件也写成了等于零，且括号内的指数多减了 1。上面的推导与实际零余数分支一致，不能照抄这两处注释。

## 本地复算

仓库根目录运行 [Python 参考脚本](../../tools/test/prp_cf_reference.py)，只需 Python 3.8 以上版本。它执行逐次平方、模逆校正、直接模幂和有效底交叉验证，用于小样本。它允许奇合数指数做边界试验，不负责验证 PrimeNet 任务资格。

```powershell
python tools/test/prp_cf_reference.py --self-test
python tools/test/prp_cf_reference.py 29 233
python tools/test/prp_cf_reference.py 29 233 1103
python tools/test/prp_cf_reference.py 109 745988807
python tools/test/prp_cf_reference.py 7331 458072843161
```

| $p$ | 已知因子 | $C$ | $V\bmod C$ | $T$ | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| 11 | 23 | 89 | 34 | 34 | PRP |
| 29 | 233 | 2304167 | 648853 | 2293433 | 合数 |
| 29 | 233、1103 | 2089 | 1263 | 1263 | PRP |
| 109 | 745988807 | 870035986098720987332873 | 679071636562742249124951 | 679071636562742249124951 | PRP |

两行 $M_{29}$ 都有 $X_p=49618850$、$V=65165529$、`res64=0000000003E258D9`。若只检查 $X_p=9$，第二个余因子也会被误判。$M_{109}$ 复现 Mlucas 注释中的完整 $V=91603550890398533251179409971537$。另取 `Mlucas/src/factor_test.h:529–548` 的 $M_{7331}/458072843161$，脚本得到 7293 位余因子、`res64=4093DF30A098C4AB`，Type 5 通过。脚本对 $p>256$ 省略长整数显示，比较仍使用全部位。

下面用同一输入展示两种外部程序的入口。已核对 $2^p\bmod F=1$。该百万位示例仅演示语法，未执行这两个命令。

- Prime95 的独立 `worktodo.txt` 可写 `PRP=1,2,10449497,-1,99,0,3,5,"62696983"`。这里沿用自动任务的 99 和 0，跳过额外试除和 P−1。多个因子放在同一对双引号内，用逗号分隔。
- PrMers 的 [README 示例](https://github.com/cherubrock-seb/PrMers/blob/aa48ff32564597ce6b1f0e48a0b0dabf43c1835a/README.md#L462-L466)为 `./prmers 10449497 -factors 62696983`。不要把上面的 Prime95 行直接交给所查 PRPLL 版本作余因子复核。

## ECM-ELF 接入设计

以下按本仓库 `b1e900ae4914` 的源码分析可复用范围。实际落地范围和验收记录以[本地 PRP-CF 使用说明](../usage/PRP_CF.md)为准。

### 输入与 CPU 基准

1. 独立解析 PRP 任务，保留指数、底数、余数类型、含重数的因子列表和任务 ID。首版可只接标准梅森、奇素数指数、底 3、Type 5，未支持字段明确拒绝。不可静默改成普通 PRP。读 ECM 结果时先核对原指数、已除因子与新因子，避免把当前余因子当作完整 $M$。
2. 参考 `src/io/worktodo.cpp:642–705,723–731` 的 `compute_n_from_fields` 与 `ecm_compute_pm1_target`，依次检查整除、再 `mpz_divexact`，另拒绝因子 1。保留 $M,F,C$。小输入以 `mpz_powm` 独立计算 $V,T$ 为基准。
3. 让后端返回标准区间 $[0,M)$ 的完整 $X_p$ 或 $V$，显式标注是哪一种。主机撤销移位、转换字序并且仅校正一次。若走 GWNUM，可参考 `src/cpu/gwnum/gwnum_plugin.cpp` 的 `gwsetup(1,2,p,-1)` 模数形态和 `gwsquare2` 调用，保留误差检查。现有曲线插件未提供可直接调用的 PRP 任务。

### GPU 复用和校验

| 已有入口 | 建议复用范围 |
| --- | --- |
| `src/opencl/ntt/mersenne.cpp:887–913` | `MersennePlan::square_repeat` 执行连续平方。PRPLL 计划支持批量重复接口，其余路径可逐次调用。type 74 的 guard 单独检查 |
| `src/opencl/stage1/ntt/pm1.cpp:45–91,107–144` | 看原位平方、回读、写入和 guard 失败后的回退方式。纯平方不需构造整张幂表 |
| `src/cuda/stage1/ntt/pm1_prpll.cpp:125–195,304–352` | 使用零位模式的平方、图边界、解码、校验和及规范化回读。非图模式每次只执行一个位步骤 |
| `src/common/stage1/ntt/pm1_replay.h:35–115` | CUDA 和 OpenCL 共用的分块验证、重试和已验证回调，可抽取通用循环 |

最小验证路线可以把二进制指数设为 $2^p$，按低字在前的 32 位字数组只置第 $p$ 位。现有 `replay` 用“已消费的指数位数”计数，最高位 1 已由初值 3 消费，故 **起始 `k=1`，结束 `k=p+1`，实际做 $p$ 次平方**。余下位全是零。只复用算术层，不走 P−1 指数生成、终点判定或 P−1 存档。若改用专门的纯平方循环，可直接以 $i=0\ldots p$ 记录完成的平方数，省去显式指数和窗口扫描。

对每个长度为 $L$ 的子块记 $u_{j+1}=u_j^{2^L}\bmod M$，一组有 $m$ 个子块，$P=\prod_{j=0}^{m-1}u_j\bmod M$。把所有递推式相乘即得 Gerbicz 校验式

$$
u_0P^{2^L}\equiv P u_m\pmod M.
$$

它正是现有 `replay` 里所有指数分块之和为零的情形。最后不齐的块可缩短 $L$ 或单独验证。若采用 PRPLL 的补齐策略，先留存 $X_p$，全块通过才能发布。检查失败从已验证点恢复，重复失败返回计算错误。传输校验、算术 guard、Gerbicz 和最终同余比较各自检查不同环节。

### 保存与验收

- **可复用的计算记录**绑定 $p$、底、已完成平方数、余数语义、标准字序、完整数据和校验信息。只允许在身份匹配且校验通过时复用。**判定记录**另绑定 $F$、因子列表、Type 5 和本次任务。新增因子改变判定记录，不改变全模数平方链。
- 生成本地结果时至少区分输入无效、计算失败、合数、PRP。合数诊断的 `res64` 应对齐完整 $V$ 的低 64 位。仅有截断余数通常无法重建 $V\bmod C$，不能把旧结果文件改个类型就上报。
- 验收时逐位比对小样本的 $X_p,V,V\bmod C,T$。设备计划若不支持小指数，选其支持范围内的已知输入，和独立参考核对。还要测试重复因子、任务变更、块尾、中断续算、回读翻位及校验失败，确认错误不会写成合数。
- [GIMPS 对 PRP proof 的说明](https://www.mersenne.org/various/glossary.php)针对计算过程的核验。即使平方链已验证，还要核对因子及末尾比较。需要严格素性结论时，按目标规模另选[素性证明及证书验证工具](PRIMALITY_PROVING_WINDOWS.md)。Lucas–Lehmer 的梅森素性判据不能直接套在任意余因子上。
