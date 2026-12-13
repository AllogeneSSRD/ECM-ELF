# Edwards ECM：构造、坐标公式、NAF 与 Prime95 格式

固定参考资料。来源：`ECM_EDWARDS_STAGE1.md §§1–5、15.2 的数学部分`。保留数学推导、第三方源码分析及其条件；源码行号针对原文研究的本地副本，第三方上游可能已有变化。本文不声明本仓库当前支持、默认值或性能。涉及实验数字时只按原文条件理解；当前实现见 [架构](../architecture/OVERVIEW.md)，当前计时口径见 [性能](../performance/STAGE2.md)。

## 1. 曲线构造（Atkin-Morain，sigma_type=0）

Prime95 `choose_atkin_morain`（`ecm.cpp:4256`），参考论文 §7（ePrint 2008/016）：

1. 在 Weierstrass 曲线 `T² = S³ − 8S − 32` 上取点 `(12, 40)`。
2. 标量乘 `(s, t) = σ · (12, 40)`（σ 为 uint64）。
3. 归一化 `s = sN/sD`、`t = tN/tD`（tD = sD）。
4. 推导 α、β、d（**等价域运算，避免中间归一化**）：
   - `α = (s−9) / (t+s+16)`
   - `β = 2α(4α+1) / (8α²−1)`
   - `d = (2(2β−1)² − 1) / (2β−1)⁴`
5. 基点 P = (x1, y1)：
   - `x = (2β−1)(4β−3) / (6β−5) = h(2h−1)/(3h−2)`，其中 `h=2β−1`。
   - `y = (2β−1)(t²+50t−2s³+27s²−104) / ((t+3s−2)(t+s+16))`

结果：plain Edwards 曲线 `x²+y² = 1 + d·x²y²`（a=1），Z/2×Z/8 扭子群（16 整除 #E）。

> Prime95 为省逆采用 `sN/sD`、`dN/dD` 形式（`ecm.cpp:4356-4433` 的 `#else` 分支），只做 1 次模逆（`inv(sD·dD)`）。用 `mpz` 实现时可直接按上式归一化（多次 `mpz_invert`），正确性优先。


## 2. 扩展 Edwards 域公式（a=1）

扩展坐标 `(X:Y:Z:T)`，`x=X/Z, y=Y/Z, T=XY/Z`。mod N（合数）。

标准 Edwards 加法律（曲线 `x²+y²=1+dx²y²`，恒等点 `(0,1)`）：
`x3 = (x1y2+x2y1)/(1+dx1x2y1y2)`，`y3 = (y1y2−x1x2)/(1−dx1x2y1y2)`。

- **统一加法**（HWCD08 通用 a 公式，a=1，**9M+1·d**；若乘 d 与一般乘法同价则为 10M）：
  ```
  A = X1·X2;  B = Y1·Y2;  C = d·T1·T2;  D = Z1·Z2
  E = (X1+Y1)(X2+Y2) − A − B
  F = D − C;  G = D + C;  H = B − A        # a=1
  X3 = E·F;  Y3 = G·H;  T3 = E·H;  Z3 = F·G
  ```
- **倍点**（`dbl-2008-hwcd`，a=1，**4M+4S**）：
  ```
  A = X1²; B = Y1²; C = 2Z1²; D = A (=aA, a=1)
  E = (X1+Y1)² − A − B;  G = D+B;  F = G−C;  H = D−B
  X3 = E·F;  Y3 = G·H;  T3 = E·H;  Z3 = F·G
  ```
  （倍点不含 d：用曲线方程 `x²+y²=1+dx²y²` 把 `1+dx²y²` 代成 `x²+y²`，故无需 d。）

> ⚠️ 不要用 `add-2008-hwcd-4`（`C=2T1Z2, D=2T2Z1` 那组）：它给出 `x3=(x1y1+x2y2)/(y1y2−x1x2)`，是**错误**的加法律（会把 `[2]P` 算成曲线外点）。Prime95 的 `ed_add`（`ecm.cpp:2016`）实际用的是 Atnashev eprint 2021/1061 的替代公式（替代坐标 `(XZ,YZ,XY,Z²)`，`x3=(x1y1+x2y2)/(y1y2+x1x2)`），与标准加法律等价（同恒等点 `(0,1)`、同曲线），故 `[s]P` 一致，仅投影缩放不同。limb 实现用标准 9M 公式即可。


### 2.1 Prime95 倍点算法编号与 FFT 条件

**Prime95 的算法 4、5、5a、7 都计算同一个 Edwards 倍点。** 区别主要在 GWNUM 如何安排平方、频域复合乘法、归一化和下一次 FFT 的首轮计算。固定曲线、σ 与 B₁ 时，这些倍点实现得到相同的群元素。`MontgSigma` 控制曲线构造，`MontgStage1` 控制是否改用 Montgomery Stage 1。以下分派依据 Prime95 提交 `1753796` 的 `ed_dbl`，旧版 31.06b01 也采用相同顺序。 [倍点源码](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L2189-L2421) · [Stage 1 配置](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L9520-L9538)

#### 分派顺序与开关

Prime95 按 **5 → 5a → 7 → 4** 逐次判断，使用第一个满足条件的分支。`prime.txt` 中三个 `EdDblAlgo*` 开关的源码默认值均为 `1`，表示允许参与分派。三个开关都设为 `0` 时固定使用算法 4。

| 算法 | 进入条件 | 主要区别 |
|---|---|---|
| **5** | `EdDblAlgo5=1`，`squaresquareadd_safe` 通过。阈值约为 `EXTRA_BITS ≥ 1.3421`。 | 用一次频域复合乘法得到 $G=Y^2+aX^2$。另得 $2aX^2$，在输出乘积中用 $G-2aX^2$ 构成 $H$。减少显式中间量写回，依赖较充足的舍入余量。 |
| **5a** | 5 未选中，`EdDblAlgo5a=1`，`squaremuladd_safe` 通过。阈值约为 `EXTRA_BITS ≥ 0.8150`。 | 预先保存 $mathrm{FFT}(1/2)$，复用归一化后的 $2aX^2$，以 $Y^2+(1/2)(2aX^2)$ 得到 $G$。将两个平方的复合运算改为平方加普通乘积，所需安全余量更小。 |
| **7** | 5 和 5a 均未选中，`EdDblAlgo7=1`，`squareadd_safe` 通过。要求 $a=1$、显式 $Z$，且当前已在替代格式中或下一点允许使用替代格式。 | 连续倍点使用 $(mathrm{FFT}(2X),Y+X,2Z)$。中间步骤可用 `GWMUL_STARTNEXTFFT` 提前启动下一次前向 FFT。进入和退出时要转换表示。 |
| **4** | 其余情况。 | 分别计算 $aX^2$、$Y^2$，再成对求和差 $G,H$。`mul_safe(2,1)` 允许延迟归一化时保留该优化，余量较少时先归一化后继续。可处理标准或 twisted Edwards，也可处理隐式 $Z=1$ 的字典点。 |

`EXTRA_BITS` 是当前 GWNUM FFT 方案的舍入余量。表中的数值由安全宏及其常量展开得到。算法 7 的 `squareadd_safe` 在 `FFT1_is_simple` 为真时要求约 `0.5271`，在其他形状下约为 `0.8150`。原生循环梅森 FFT 满足 `FFT1_is_simple`。`squareadd_safe` 是实际准入条件，源码注释中关于算法 7 余量的描述可结合这个宏理解。 [GWNUM 安全宏](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/gwnum/gwnum.h#L648-L672) · [余量常量](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/gwnum/gwnum.h#L758-L772)

#### 公式和替代坐标

用 Prime95 的符号，`A=aX²`、`B=Y²`、`C=2Z²`、`E=2XY`，然后取 `G=A+B`、`H=B−A`、`F=C−G`。输出为 $(EF,GH,FG,EH)$。这里的 $F$ 与 $H$ 同时取了上节 HWCD 公式的相反数，因此四个坐标只差一个共同尺度。对 $a=1$ 的算法 4，按独立模运算计数，使用 $E=2XY$ 的完整倍点为 `5M+3S`，用 $(X+Y)^2-X^2-Y^2$ 得到 $E$ 的版本为 `4M+4S`。比较 FFT 实现时，还要计入复合运算、归一化、已变换输入和读写。Prime95 的 5 和 5a 也包含 $a\ne1$ 的分支。 [Atnashev–Woltman §4.1](https://opencryptology.org/2021/1061/versions/20240114T061328Z.pdf#page=7) · [Prime95 倍点实现](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L2224-L2417)

算法 7 进入时利用算法 4 的中间量生成替代坐标。连续倍点时由 $Y+X$ 与 $2X$ 直接得到 $2H=2(Y+X)((Y+X)-2X)$，再求 $2G=2H+(2X)^2$、$2E=2(Y+X)^2-2G$ 和 $2F=(2Z)^2-2G$。留在替代格式时输出 $(\mathrm{FFT}(8X_3),4(Y_3+X_3),8Z_3)$，相当于把下一点的投影坐标统一乘以 4 后再编码。退出时输出按统一尺度缩放的标准坐标，并在加点前提供 $T$。 [算法 7 的进入、递推与退出](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L2295-L2384)

NAF 的零列通常只需 $X,Y,Z$，可以省掉 $T$ 的输出乘积。非零列先取得带 $T$ 的倍点结果，再调用同一个 `ed_add` 做字典加减。每个指数块结束时回到标准坐标。源码以 7 的 18 读、12 写和 4 的 15 读、13 写来解释两种数据流，并把 7 的主要收益归于提前启动下一次前向 FFT。整条 Stage 1 的收益还取决于零列连续长度、进入和退出成本、FFT 工作集及建表开销。 [源码读写计数](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L2295-L2297) · [NAF 调用点](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/ecm.cpp#L9705-L9734) · [论文的独立倍点测试 §5.2](https://opencryptology.org/2021/1061/versions/20240114T061328Z.pdf#page=14)

#### 旧算法 6

算法 6 曾由 `EdDblAlgo6` 控制。它先计算 $A=aX^2$，融合求 $G=Y^2+A$，然后延迟归一化地求 $2A=A+A$，供输出阶段使用 $H=G-2A$。旧实现用 `mul_safe(2,0)` 准入。提交 `7da3764` 删除了这条分支并引入 5a 和 7。31.06b01 以及 `1753796` 的 `undoc.txt` 仍列出 `EdDblAlgo6`，也仍把 `EdDblAlgo5` 的默认值写为 `0`。上述分派和默认值以相应版本的 `ed_dbl` 为准。 [算法 6 的原始实现](https://github.com/gwoltman/prime95/commit/092e9421beec3dcb9326403dbb076e2cfa1d09ba) · [移除算法 6 的提交](https://github.com/gwoltman/prime95/commit/7da37641560033ec1df4ae8c75ab017838dfac44) · [随附配置说明](https://github.com/gwoltman/prime95/blob/17537963b3cbdc5722ee6ae775c929a6238474df/prime95/undoc.txt#L384-L393)

论文另有一套编号。论文的 Algorithm 6 是 `ed_add` 所用的加减点公式，其 Algorithm 7 是只用 $(Y:Z)$ 的倍点。查询 Prime95 配置时应按 `ed_dbl` 内的编号解释。 [论文 §4.2–4.3](https://opencryptology.org/2021/1061/versions/20240114T061328Z.pdf#page=10)

### 2.2 用 2-同源计算原 AM 曲线的末点

设 `α` 来自 [Atkin–Morain 构造](#1-曲线构造atkin-morainsigma_type0)。其参数 `d=k²` 有显式平方根。令

$$
H=8\alpha^2+4\alpha+1,\qquad
k=\frac{(8\alpha^2-1)(8\alpha^2+8\alpha+1)}{H^2}.
$$

以下讨论特征为奇数、映射有良好约化的素域，或相关分母在模数环中为单位的情况。对 `E : x²+y²=1+k²x²y²`，以 `(0,−1)` 为核的非恒等点取 2 同源 `φ`。目标可取 `E′ : −x′²+y′²=1+d′x′²y′²`，其中

$$
d'=-\left(\frac{1+k}{1-k}\right)^2=-e^4,\qquad
e=\frac{4\alpha(2\alpha+1)}{4\alpha+1},\qquad
e^2+1=\left(\frac{H}{4\alpha+1}\right)^2.
$$

因此像曲线满足 GKL family (iv) 的参数条件。内部所用的 `E′` 和 `φ(P)` 均由原 AM σ 确定。GKL 的公开辅助曲线及其非挠起点定义了另一套取样映射。 [AM 的平方参数](https://eecm.cr.yp.to/eecm-20111008.pdf) · [GKL 参数条件](../paper/Parametrizations%20for%20Families%20of%20ECM-Friendly%20Curves.pdf)

可在带有有理二挠点的 Weierstrass 模型上验证。曲线 `v²=u³+Au²+Bu` 的 2 同源将 `(u,v)` 映为 `(u+A+B/u, v(1−B/u²))`，目标系数为 `−2A` 和 `A²−4B`。原 AM 取 `A=2(1+k²)`、`B=(1−k²)²`，商曲线得 `−4(1+k²)`、`16k²`。对商曲线按 `u=(1−k)²u′, v=(1−k)³v′` 归一化即得到 `E′` 对应的 Weierstrass 模型。反向再取一次标准 2 同源，然后将坐标分别除以 4 和 8，得到满足 `φ̂φ=[2]` 的对偶同源。 [Edwards 与 Weierstrass 转换](https://www.nist.gov/publications/analogues-velus-formulas-isogenies-alternate-models-elliptic-curves)

对仿射 AM 起点 `(x,y)`，定义

$$
N_x=x(1-k^2y^2),\quad D_x=(1+k)y,\qquad
N_y=1-kx^2,\quad D_y=1+kx^2.
$$

像点的扩展坐标为 `(NₓDᵧ : NᵧDₓ : DₓDᵧ : NₓNᵧ)`，因此这一步可避免仿射求逆。设 `S=48·lcm(1,…,B₁)`。先求 `Q′=[S/2]φ(P)`，再用 `φ̂(Q′)=[S]P` 恢复原曲线末点。只需要恢复 Stage2 所用的原曲线 Montgomery x-only 点时，取 `Q′` 的 `(Y:Z)` 并计算

$$
(X_M:Z_M)=\big((1+k)^2Y^2-(1-k)^2Z^2:\,(1-k^2)(Z^2-Y^2)\big).
$$

若 `Y=Z=0`，可从有效扩展坐标按 `XY=ZT` 取另一张坐标图 `(Y:Z)=(T:X)`。倍点端若省略了 `T`，需要保留恢复该坐标的办法或用原路线复算。原曲线末点相同，因此按该末点判定的 Stage1 命中和按相同曲线交接的 Stage2 覆盖相同。`φ̂` 会把像曲线的一个二挠点送到原曲线的恒等点，因此仅检查 `Q′=O` 会漏掉原曲线末点命中。半标量路径的中间游标也不能按原曲线检查点解释。构造、建表和中间异常时的 GCD 机会依赖坐标及实现；若要求逐 σ 保持现有提前检出行为，需单独保留或对拍这些路径。

完整执行顺序如下。

1. 按原 σ 构造 `(E,P)` 和 Stage2 用的 `a24=1/(1-d)`。从同一 `α` 求 `k`、像曲线系数 `d′` 和 `φ(P)`。
2. 用 `φ(P)` 建奇数倍字典，归一化可用项。对 `S/2` 做窗口 NAF，零列只做投影倍点，非零列补 `T` 后混合加点。检查仿射化分母与零向量，在需要时以原 AM 路线复算。
3. 对最后一点应用对偶同源的 `X_M:Z_M` 公式。对 `Z_M` 做 GCD，成功归一化时用这对坐标及原 AM 的 `a24` 接续 Stage2。完成点的 σ 仍指原 AM 构造。

`a=−1` 的仿射字典可预存 `y_q−x_q`、`y_q+x_q` 和 `2d′x_qy_q`。混合加点先用三次模乘求对应的累加点因子，第四个因子 `2Z` 仅需倍加。三个投影输出各用一次模乘，故混合加点本身为 `6M`。非零列还需从倍点补出 `T`，额外为 `1M+6M`。零列的 2XY 倍点仍为 `4M+3S`。用实际 w8 非零密度 `160094/1442100`，以 `M`、`S` 等权估算，由 **7.8881 降到 7.7771 次模运算/列**，约减少 1.41%。在当前分批数据流的对应调度里，非零列还可各少做一条完整前向与逆向变换；这一计数排除预计算、回退及跨算子复用。 [当前 w8 计数](../architecture/NAF.md#按-naf-列换算算术吞吐) · [a=−1 点加公式](https://iacr.org/archive/pkc2020/12110112/12110112.pdf)

有限域探针使用 101 至 2099 的奇素数及 `σ=1…24`，在通过构造的 6,757 组上按 `B₁=8,32,256` 独立用 Weierstrass 群运算核对同源前后的 20,271 个完整末点和 Montgomery `X:Z`，全部一致。另有 432 个 CRT 合数末点 GCD 对照，623 组独立枚举群阶对照。w8 混合加点子样本有 1,067 条完整运行通过，另记录 63 次字典坐标图异常、56 次混合加点零向量，均归为待回退。异常计数对应探针的小素域条件。待测条件为宽位 CUDA NTT 的整曲线时间、异常复算和检查点恢复。 [探针](../../data/experiments/edwards_isogeny_survey/probe.py) · [核对输出](../../data/experiments/edwards_isogeny_survey/verification.txt)

宽位 CPU 数学对照在完整 `M19937`、`M32749`、`M65521` 上各取 σ=26 和 σ=20260922、`B₁=64`。六组结果的原曲线 Montgomery `X:Z` 投影等价，分母 GCD 与独立原曲线 ladder 一致。在 `M16319, σ=36` 上，两条路径的 `B₁=12` 均得 GCD=1，`B₁=13` 均得真因子 **130553**。PARI 给出该素因子上的 AM 原始点阶为 1820，`1820/gcd(1820,48)=455=5·7·13`，对应同一个最小 Stage1 界限。 [宽位探针](../../data/experiments/edwards_isogeny_survey/probe_wide.py) · [宽位对照](../../data/experiments/edwards_isogeny_survey/verification_wide.txt) · [已知因子复现](../../data/experiments/edwards_isogeny_survey/verification_known_factor.txt)

### 2.3 直接减少变换次数的同曲线公式

Atnashev–Woltman 的 FFT 混合加点在 `a=1` 且字典仿射化时使用 13 次变换，非零列的倍点另需一条逆变换来补 `T`。其公式将 `Xy_q−Yx_q` 与 `Yy_q+Xx_q` 各在频域先组合再逆变换，另一乘积 `Zx_qy_q` 与时间域的 `T` 组合。按照当前 NTT 基线的独立输入／输出变换计数，非零列的附加变换可由 16 次降为 14 次，增加的点乘、系数上界、异常点和访存仍须对照。一般参数 `a` 的公式可能需要额外变换，`a=±1` 的符号操作无需全宽常数乘。 [原论文 §4.2](https://opencryptology.org/2021/1061/versions/20240114T061328Z.pdf) · [原生 NTT 主循环](../../src/ecm/stage1/cuda/ntt/ladder.cu)

有限域对照对 `1000<p<2100`、`σ=1…6` 的选定加点组合计算了 26,280 个有效输出，全部与独立 Weierstrass 加点一致。另有 340 个零向量和 50 个字典非仿射点，实际内核须另走可用公式。 [探针](../../data/experiments/edwards_isogeny_survey/probe_atnashev.py) · [核对输出](../../data/experiments/edwards_isogeny_survey/verification_atnashev.txt)

## 3. NAF 标量乘法

二进制与窗口 NAF 都将标量写成 `S = Σ dᵢ·2ⁱ`。二进制数字为 0 或 1；宽度 w 的 NAF 数字为 0 或正负奇数，满足 `|dᵢ| < 2^(w−1)`，相邻非零位置至少相隔 w 列。一列是一个幂次位置，含零列；列数与非零数字个数是两个不同量。高位带符号重编码及进位会改变总列数，不能把它固定等同于二进制位数，也不能用二进制位数除以 w。

例如 `15 = 8+4+2+1 = 16−1`：二进制有 4 个位置，宽度 2 的 NAF 有 5 列，其中只有 2 列非零。对从恒等点开始、逐列倍点再按数字加点的扫描，NAF 可以用更多列换取更少的加点。更宽窗口还可用最高位的较大奇数数字缩短表示，例如宽度 6 允许数字 15，此标量只需一列，并从字典取 `[15]P`。字典准备有独立成本，列数本身不能代表两种算法的总运算量。

- 指数 `s = 48 · lcm(1..B1)`（`48 = lcm(12,16)`，见 `ecm_calc_exp` 初始 `g=48`；screen.log 实测 B1=1e6 指数长 1442105 bit = ceil(log2(48·lcm(1..1e6)))，与 48·lcm 精确一致）。
- 转 **w-NAF**（有符号、无相邻非零位），标准宽度 w 的 w-NAF 非零密度约 1/(w+1)；字典参数若采用不同窗口编号，须先换算 w。
- **字典**：预计算奇数倍 `3P, 5P, …, (2^(w−1)−1)P`，批量模逆归一化（`dict_normalize`，1 次逆归一化整表）。
- 逐 bit：1 次倍点 +（非零位）1 次加法。
- 命中判定：在非奇异模素数 p 曲线上，`[s]P = 恒等点 (0,1)` ⇔ `ord(P)` 整除 s；s 含额外挠子群乘子时，不可把此条件直接写成 lcm 的 powersmooth 条件。

固定标量、曲线和基点后，各窗口都求同一个群元素。合数模数上的字典归一化还可能提前暴露因子。Prime95 v31.06 build 1 的 `DictionaryMemory` 默认 256 MiB，实际字典项数由指数块成本、GWNUM 缓冲区大小和内存上限共同决定。一次实测曾用 4675 项。该项数没有对应的固定整数窗口。见 [NAF 架构中的 Prime95 对照](../architecture/NAF.md#prime95-对照)。


## 4. 曲线构造 + 标量乘的 stage-1 结果（交叉验证口径）

stage-1 完成后，Edwards 点 `[s]P=(e.x:e.y:e.z)` 转 Montgomery（`ed_to_Montgomery`），得 `(Qx:Qz)`：

- Montgomery ↔ Edwards 双有理映射：`u=(1+y)/(1−y), v=u/x`；Montgomery `A = 2(1+d)/(1−d) = 2(a+d)/(a−d)`（a=1），`B=4/(1−d)`。
- Prime95 存 `Ad4 = (dD−dN)/dD = 4/(A+2)`（见 `choose_atkin_morain` 与 `ed_to_Montgomery`）。

交叉验证：同 σ（如 20260922）、同 N（M347=2³⁴⁷−1）、同 B1=1000000，计算 `[s]P` → `(Qx,Qz)`，与存档 `e0000347` 中的 `Qx_binary`/`Qz_binary` 比对。

> **关键**：`(Qx,Qz)` 的**投影缩放不唯一**。不同加法律（标准 9M vs Atnashev 替代式）产生同仿射点但不同 Z，故原始 `Qx/Qz` 字节不逐位相等；**投影无关的不变量是 `u = Qx/Qz = (1+y)/(1−y)`**（Montgomery x 坐标），以及 `gcd(Qz,N)`（因子判定）。交叉验证以 `u` 一致 + `gcd(Qz,N)` 一致为准。


### 4.1 在有限素域计算群阶与点阶

设 `p>3` 为已证明素数，`d≠0,1`，采用曲线的光滑射影模型。上述映射是同一素域上的双有理等价，因而保持完整曲线群阶和非例外基点的阶。保留 `B=4/(1-d)` 后，令 `X=B·u`、`Y=B²·v`，则

`Y² = X³ + (A·B)X² + B²X`，即PARI模型 `[a1,a2,a3,a4,a6]=[0,A·B,0,B²,0]`。

对一般Edwards曲线，将 `Bv²` 直接改为 `v²` 可能改变二次扭转身份，群阶变为 `2p+2−#E`。本节Atkin-Morain族还有额外性质：令 `h=2β−1`，则 `1-d=(h²-1)²/h⁴`，故 `B=(2h²/(h²-1))²` 在非退化素域上是平方；该族可通过相应平方根缩放v而令B=1。保留B的Weierstrass映射无需另选平方根，也直接保持给定基点身份。同sigma的Suyama PARAM0、PARAM3和Atkin-Morain不定义同一曲线，不能共用其群阶。

PARI的 `ellinit` 接受Weierstrass系数及有限素域；`ellcard` 计算 `#E(F_p)`，`ellorder` 计算基点P的阶。群阶需满足精确Hasse条件 `(#E−p−1)²≤4p`。若候选点阶为m，验证 `[m]P=O`，且对每个不同素因子q验证 `[m/q]P≠O`，可确认其最小性；同时核对 `m | #E` 与分解乘积。模数或曲线退化时不能套用这些结论。

`(0,1)` 对应Weierstrass无穷远点，`(0,-1)` 对应 `(0,0)`；其余映射必须检查分母。直接枚举仿射Edwards方程可能漏掉光滑模型上位于无穷远处的点，不能把这样的枚举数直接当作完整群阶。

Stage1若使用 `48·lcm(1,…,B1)`，应对 `ord(P)/gcd(ord(P),48)` 推导幂光滑界限。群阶整除所用标量是充分条件，具体基点被消去的充要条件是点阶整除该标量；单素数Stage2只额外消去一个剩余素数的一次幂，不能忽略重复素因子。

参考：[PARI有限域椭圆曲线接口](https://pari.math.u-bordeaux.fr/dochtml/html-stable/Elliptic_curves.html)、[Edwards/Montgomery映射](https://www.hyperelliptic.org/tanja/teaching/cryptoI11/exercises/exercise-12.pdf)。本节采用 `v=u/x`、`B=4/(1-d)`；文献中 `v=2u/x`、`B=1/(1-d)` 是等价的坐标缩放。

### 4.2 按梅森因子允许的同余类筛选曲线族

对奇素数指数 `q`，`M_q=2^q−1` 的素因子 `p` 满足 `p≡1 mod 2q` 和 `p≡±1 mod 8`。前者来自 `ordₚ(2)=q`，后者来自 `2` 为模 `p` 二次剩余。例如 `2^((q+1)/2)` 就是模 `M_q` 的 `√2`，而 `√−1` 只在 `p≡1 mod 8` 这一类中存在。涉及 4 挠点或扩域挠点的候选应按两个同余类分别测量。 [梅森分解约束](https://www.mersenne.org/various/math.php) · [利用已知单位根构造 ECM 曲线](https://antsmath.org/ANTSXV/papers/ANTS-XV_morain.pdf)

Barbulescu 等的 Suyama-11 可以写为 `a=−1` 的 twisted Edwards，理论平均群阶估值为 `v₂=11/3`、`v₃=27/16`。这与 AM 主要靠 2 部分的分布有区别。Brier–Clavier `Z/4×Z/4` 子族在 `p≡1 mod 8` 可用完整 4 挠群。探针采用会议论文 §4.2 的正号 `b`，按其坐标尺度化简，并在有理数域核验起点。Brier 的 `v=3` 起点有理阶为 4，且曲线只在 2、3、5 处坏约化，在所有本轮采样素数上均会被 Stage1 消去，须从统计中扣除该构造。其余入表起点的有理阶均为无穷。报告中的 JKL Hessian 优势以 `p≡1 mod 3` 的样本对照了普通 Suyama。对一般宽模数或剩余梅森因子，应把目标同余分布和完整算术成本纳入比较。 [Suyama-11 构造](https://mathweb.ucsd.edu/~kedlaya/ants10/barbulescu/paper.pdf) · [Brier–Clavier §4.2](https://doi.org/10.1007/978-3-642-14518-6_11) · [JKL-ECM §5 及附录](https://doi.org/10.1112/S1461157016000231) · [有理阶核验](../../data/experiments/edwards_isogeny_survey/brier_torsion.txt)

Barbulescu–Shinde 的群阶光滑性评分可用于扩大筛选。其 `a=−1` 候选 `X189d`、`X192i`、`X207n`、`X211m` 与有理 `Z/2×Z/8` 基准具有相同的总体评分，需另测同余条件下的具体点阶。已知因子的剩余搜索还应考虑前几轮 `P−1` 和 ECM 带来的条件分布。 [分类论文](https://doi.org/10.1090/mcom/3697) · [带族标签的 §24.5](https://www.imj-prg.fr/theses/pdf/sudarshan_shinde.pdf)

PARI 2.17.3 对 30、45 位素数分别在 `p≡1` 与 `7 mod 8` 无放回采样，每格 2,048 个素数，随机种子 20261129。AM、GKL IV、Suyama-11 各用参数 2…25，普通 Suyama 取 `σ=104729m+3253`，Brier 取 `v=2…25` 并扣除 `v=3`。各族共用素数和 `48·lcm` 标量，30 位用 `(B₁,B₂)=(256,25600)`，45 位用 `(4096,409600)`。用精确起点阶计算 Stage1 和理想单大素数 Stage1+2 的命中。区间是同一素数内取固定种子均值后，与 AM 作配对的点态 95% 区间。样本模仿模 8 限制，未加入特定 `q` 的 `p≡1 mod 2q` 条件及历史筛选。 [探针](../../data/experiments/edwards_isogeny_survey/probability.py) · [PARI 模型](../../data/experiments/edwards_isogeny_survey/probability.gp) · [统计结果](../../data/experiments/edwards_isogeny_survey/probability.screened.summary.json)

随机种子复测覆盖 30 位、`B₁=128,256` 与 45 位、`B₁=1024,4096`，统一 `B₂=100B₁` 和 `48·lcm`。两轮合并后，AM、Suyama-11 和 GKL IV 各用 **3,840 个不同种子**，每族有 **1,179,520 次试验**。后轮扣除 4 个重复素数。图表同时展示纯 Stage1 的 `D_eff` 和原始命中率。合并 `D_eff` 通过试验次数加权各条件的模型概率后反解。配对区间按轮次和位宽分层，对共享同一批素数和曲线的整批数据重抽样。 [测量方法与命令](../../tools/ecm_prob/README.md#用-pari-比较随机曲线族) · [合并统计](../../data/benchmarks/ecm_prob_pari_20261130_merged/summary.json)

- `p≡7 mod 8` 时，Suyama-11 的 `D_eff` 为 **24.44 对 AM 22.22**，比值 **1.100**，配对 95% 区间 `[1.027,1.174]`。Stage1 命中 **2.064% 对 1.996%**，差值区间 `[+0.019,+0.115]` 个百分点。含理想单大素数 Stage2 时为 **17.379% 对 17.052%**，差 **+0.326** 个百分点，区间 `[+0.204,+0.449]`。30 位两档均观察到正的两阶段差值，45 位两档的差值区间均包含零。
- `p≡1 mod 8` 时，Suyama-11 的 `D_eff` 为 **31.89 对 43.63**，两阶段命中 **18.509% 对 19.907%**。合并两个同余类后，Suyama-11 的 `D_eff` 为 **28.00 对 AM 31.73**，两阶段命中 **17.944% 对 18.480%**。GKL IV 的合并 `D_eff` 为 **32.52**，两阶段命中 **18.498%**，相对 AM 的配对区间含零。
- 较高 B1 的五族对照中，PARAM0 和 PARAM3 在两个同余类合并时的 `D_eff` 为 **21.95、7.21**。`p≡7 mod 8` 这一类中的 PARAM0 两阶段命中为 **19.927%**，同轮 Suyama-11 和 AM 为 **19.853%、19.514%**。这组数据支持按条件比较，尚需目标因子实际分布和整曲线吞吐才能估算生产时间收益。

![五个曲线族的 D_eff、Stage1 与理想 Stage1+2 命中率，按素因子位宽和模 8 同余类分组](attachments/ecm-mersenne-pari-rates.png)

图 1　较高 B1 的五族对照。标记为实测估计，竖线为 95% 区间。横轴的 `both` 合并该位宽下的两种同余类，`Pooled sizes` 合并两个位宽。 [作图参数与命令](../../tools/ecm_prob/README.md#用-pari-比较随机曲线族)

![Suyama-11 和 GKL IV 相对 AM 的命中率差，按四组界限与模 8 同余类分组](attachments/ecm-mersenne-pari-differences.png)

图 2　两轮随机样本合并后相对 AM 的命中率差，单位为百分点。虚线为零差值，蓝灰背景标出 `p≡7 mod 8` 的素因子组。横轴的 `p` 沿用测试记号，指下文的素因子 `f`。 [合并原始统计](../../data/benchmarks/ecm_prob_pari_20261130_merged/summary.json)

### 4.3 梅森指数同余、已知因子偏差与曲线选择

本节用 `p` 表示奇素数指数，用 `f` 表示 `2ᵖ−1` 的素因子。GP2 于 2018-12-19 编辑的帖文给出了 2018-12-01 冻结快照的因子**条数**，并提到 Ehrman（1967）关于指数 `p≡3 mod 4` 的观察及 Wagstaff（1983）的引用。以下使用帖文摘录中的四格汇总。指数样本范围、各类指数总数及发现过程未随摘录提供。

| 指数 `p mod 4` | 因子 `f mod 8` | 全部已知 | `f` 至多 65 位 | `f` 超过 65 位 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 9,846,883 | 9,304,449 | 542,434 |
| 3 | 1 | 9,833,742 | 9,310,151 | 523,591 |
| 1 | 7 | 10,655,959 | 10,119,410 | 536,549 |
| 3 | 7 | 11,565,454 | 11,045,807 | 519,647 |

全部 41,902,038 个因子中，`f≡7 mod 8` 占 **53.0318%**。按指数分组，占比分别为 **51.9731%**（`p≡1 mod 4`）和 **54.0462%**（`p≡3 mod 4`）。后一组多出的 896,354 个已知因子，分解为 `f≡7 mod 8` 多 909,495 个、`f≡1 mod 8` 少 13,141 个。这个快照约 **94.94%** 的因子至多 65 位。该部分的 `f≡7 mod 8` 占 **53.2059%**，超过 65 位的余下 2,122,221 条记录中只占 **49.7684%**。

从 `f=2kp+1` 以及 `f≡±1 mod 8` 可得 `f≡1 mod 8` 要求 `k≡0 mod 4`。`f≡7 mod 8` 在 `p≡1 mod 4` 时要求 `k≡3 mod 4`，在 `p≡3 mod 4` 时要求 `k≡1 mod 4`。因此两类指数最早允许的 `f≡7 mod 8` 候选分别是 `6p+1`、`2p+1`。`p≡3 mod 4` 时，若 `2p+1` 为素数，由 2 为平方剩余及欧拉判别式立即得 `2ᵖ≡1 mod (2p+1)`。`6p+1` 即使为素数仍需检验 `ord_f(2)=p`，例如 `p=13` 时素数 `79` 给出 `2¹³≡55 mod 79`。两个允许的 `k` 剩余类在每四个连续整数中各出现一次。小 `k` 的位置和 `2p+1` 的充分条件可产生有限搜索偏差，快照比例本身无法确定渐近比例。

如果同一暴露条件下每个指数的已知因子数服从参数为 `λ` 的泊松模型，零因子概率为 `e⁻λ`。指数的搜索深度或范围不同时，零因子比例对应 `E[e⁻λ]`。这里只有因子条数，同一指数可以贡献多条；要比较两类指数中至少找到一个因子的概率，需要每类完整的指数计数、搜索覆盖范围和每个指数的因子计数。

**用历史比例重加权 ECM。** 设 `w=P(f≡7 mod 8)`，对每个曲线族将 §4.2 的两种条件命中率组合为 `(1−w)h₁+wh₇`。`D_eff` 用重加权的 Stage1 命中率和各位宽／界限的相同设计权重反解。下面用历史比例作为固定的敏感性分析参数，95% 区间只反映 ECM 随机批次的抽样误差。

| 因子组权重 | `w` | AM `D_eff` | Suyama-11 `D_eff` | GKL IV `D_eff` | 理想 Stage1+2 命中率（AM／Suyama-11／GKL IV） |
| --- | ---: | ---: | ---: | ---: | --- |
| 等权 | 50.000% | 31.73 | 28.00 | 32.52 | 18.480%／17.944%／18.498% |
| 全部历史因子 | 53.032% | 31.09 | 27.78 | 31.91 | 18.393%／17.910%／18.406% |
| 历史因子至多 65 位 | 53.206% | 31.06 | 27.76 | 31.87 | 18.388%／17.908%／18.401% |
| 历史因子超过 65 位 | 49.768% | 31.78 | 28.02 | 32.57 | 18.486%／17.947%／18.505% |

用全部历史因子重加权后，Suyama-11 的两阶段命中率仍比 AM 低 **0.483 个百分点**，配对 95% 区间为 **−0.582 至 −0.386**。即便只用历史 `p≡3 mod 4` 指数的权重 **54.046%**，结果仍为 **17.898% 对 18.364%**。在这批 ECM 样本和固定 `B₁/B₂` 设计下，Suyama-11 的命中率点估计要与 AM 打平，Stage1 需要 `w≈79.4%`，理想 Stage1+2 需要 `w≈81.1%`。因此，仅凭指数 `p mod 4` 和这份历史比例，无法支持按指数类别把 AM 换成 Suyama-11。 [重加权数值、配对区间与计算输入](../../data/experiments/ecm_mersenne_residue_2018/weighted.json)

历史快照受试除深度、因子位宽、此前 P−1／ECM 和发现报告范围影响。当前 ECM 样本按 `f mod 8` 分层，未加入具体指数的 `f≡1 mod 2p` 或残余因子的历史筛选条件。生产选型还需估计该队列剩余目标因子的条件权重，并在相同 `B₁/B₂` 下测整曲线耗时。

## 5. Prime95 存档字节格式（ECM_VERSION=6）

全部 **小端**。实测 `e0000347`（204 字节）如下：

```
偏移    字段            类型        实测(M347) 说明
0x00    magic          u32          0x1725bcd9
0x04    version        u32          6
0x08    k              double       1.0
0x10    b              u32          2
0x14    n              u32          347          (M347 = 2^347 - 1)
0x18    c              i32          -1
0x1c    stage          char[10]     "C1S2"+6×0
0x26    2×pad          byte         0,0
0x28    pct_complete   double       0.0
0x30    checksum       u32          (write_checksum 回填到 offset 48)
0x34    curve          u32          1
0x38    average_B2     u64          0           (不计入 checksum)
0x40    state          u32          2           (ECM_STATE_MIDSTAGE)
0x44    sigma          u64          20260922    (不计入 checksum)
0x4c    B              u64          1000000     (B1)
0x54    C              u64          100000000   (B2)
0x5c    sigma_type     u32          0           (0=Atkin-Morain Edwards)
0x60    montg_stage1   u32          1           (见下方 ⚠️)
-- MIDSTAGE 状态数据 --
0x64    Qx_binary      giant        len=11 + 44B
0x94    Qz flag        i32          1
0x98    Qz_binary      giant        len=11 + 44B
0xc8    gg flag        i32          0
```

**字段读取顺序**（`ecm_restore`，`ecm.cpp:6445-6465` 与 `ecm_save` 一致）：`curve, average_B2, state, sigma, B, C, sigma_type, montg_stage1`。

**giant 编码**（`write_giant`/`commonc.c:4548`）：4 字节 limb 数（u32）+ `len×4` 字节 limb 数组（**32-bit 小端**，即数值 mod N 的标准二进制）。`gwnum` 经 `gwtogiant` 转此格式。

**checksum**（`write_checksum`）：把各 `write_uint32/64`（sum≠NULL 的）与 giant（len+Σlimb）累加（u32 溢出回绕），回填到 **offset 48**（`CHECKSUM_OFFSET`）。`average_B2`、`sigma` 以 `sum=NULL` 写入，不计入。

**footer**（可选）：`"MOREINFOJSONDATA"`(16B) + chunk_size + version=1 + crc32 + JSON，仅当 `morejsoninfo` 非空。

**state 枚举**：`0=STAGE1_INIT, 1=STAGE1, 2=MIDSTAGE, 3=STAGE2, 4=GCD`。
- `STAGE1`（Edwards, montg_stage1=0）：`stage1_start_prime, stage1_exp_buffer_size, stage1_bitnum, NAF_dictionary_size, dict_start.x/y, e.x/e.y/e.z`。
- `MIDSTAGE`（stage1 完成）：`Qx_binary` + 可选 `Qz_binary` + 可选 `gg_binary`。


## radix 2^52 的梅森折叠与对称平方

`N = 2^k−1 ⇒ 2^k ≡ 1`。radix 2^52、`n = ceil(k/52)`、`sh = 52n − k ∈ [0,52)`，于是

```
B^n = 2^(52n) = 2^(k+sh) = 2^sh        2^(52c) = 2^(52(c−n)+sh)  (c ≥ n)
```

即**第 c 列（c ≥ n）折回第 c−n 列、左移 sh 位**：一个移位加一次加法，替代整行 `m_i·N` 归约。
每模乘 madds 从 `n(4n+3)` 降到 `2n²`，且**不需要 Montgomery 常数**（域就是普通域，`one = 1`）。

折叠后必须继续排空超出 k 位的进位，并规范化到 `[0,N)`。仅将读回值再次 mod N 后比较，不能检验原始 limb 的规范性。对称平方只计算上三角和对角项：一般乘积约 `2n²` 个 IFMA low/high 部分积，平方约 `n(n−1)+2n`；这些是该 radix 拆分的算术条数，不是硬件周期数。
