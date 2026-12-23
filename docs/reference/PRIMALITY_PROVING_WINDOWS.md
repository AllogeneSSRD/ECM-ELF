# 素性证明工具与 Windows 部署

Windows 上偶尔证明一个整数，直接用 **PARI/GP**。要研究 fastECPP 实现、保存进度或批量运行，优先用 **WSL2 + CM + PARI/GP**。想手动管理任务、查看或复核 Primo 证书，可以用 **WSLg + Primo**。

本页研究第三方工具。样例证明给定整数的素性，不依赖 ECM-ELF，也没有改动主程序。

| 工具 | 适用任务 | 证据与限制 |
|---|---|---|
| [PARI/GP](https://pari.math.u-bordeaux.fr/download.html) | Windows 原生或 WSL 命令行，生成和验证证书 | 实测 Ubuntu 的 2.15.4。Windows 有官方安装包，[上游 FAQ](https://pari.math.u-bordeaux.fr/faq.html) 推荐并行任务用 WSL |
| [CM 0.4.4](https://www.multiprecision.org/cm/) | 研究 fastECPP 的 C 实现，分阶段运行、续算、导出两种格式 | 实测 WSL 串行版。GPLv3+，可选 MPI，本次未测 MPI |
| [Primo 4.3.3 LX64](https://www.ellipsa.eu/public/primo/primo.html) | 图形界面管理证明和验证 | 官方提供 Linux x86-64 二进制，无命令行版，标称最多 64 个处理器、50,000 十进制位。核对了发行包和 WSLg 环境，未启动 GUI |
| [FLINT ECPP](https://flintlib.org/doc/ecpp/index.html) | C 项目需要在进程内生成证书 | 3.7.0-dev 文档列出 `ecpp_prove` 和 PARI 格式导出，[构建文档](https://flintlib.org/doc/building.html) 提供 Windows CMake 路径。使用前核对目标发行版的头文件与符号，本次未构建 |

## 在本机复核

本机是 Windows x64，构建号 26200，已有 WSL2 发行版 `Ubuntu`，系统为 Ubuntu 24.04.3 x86-64。用 Windows PowerShell 执行下列命令可复核已生成的 CM 证书。最后一行应输出 `1`，同时确认候选数和证书有效性。

```powershell
'c=read("cm127.gp");print(c[1][1]==2^127-1 && primecertisvalid(c))' | wsl.exe -d Ubuntu -- bash -lc 'cd /mnt/d/code/MPA-OpenCl/data/experiments/primality-wsl && source ./env.sh && gp -fq'
```

本机用 `apt-get download` 和 `dpkg-deb -x` 解包依赖，再编译 MPFRCX 和 CM。工具位于 `data/experiments/primality-wsl/build/usr`，未执行系统级安装。进入 WSL 后在实验目录执行 `source ./env.sh` 即可在当前 Bash 会话使用它们。这个前缀含绝对路径，移动仓库后建议重新构建。源码、压缩包和实验目录均由 Git 忽略，新检出请按下文安装。

| 测试 | 结果 | 实验目录中的证据 |
|---|---|---|
| GP 证明 $2^{127}-1$ | 3 步，GP 验证通过。CM 检查器按 PARI 规则接受 | `sample.gp`、`gp127.out`、`gp-check.log`、`ecpp-check.log` |
| CM 证明同一整数 | 4 步，CM 检查通过。GP 返回 `[4,1,1]`，依次为步数、候选数匹配、验证通过 | `cm127.gp`、`cm127.out`、`cm127.check`、`cm127.cross` |
| CM 分两次证明 $10^{100}+267$ | 第一阶段单独生成检查点，第二阶段读入并完成 10 步证明，GP 验证通过 | `n101-phase1.log`、`n101-phase2.log`、`n101.gp*`、`n101.cross` |
| 仅保留 GP 证书第一步 | GP 返回 0，CM 报告 PARI 部分证书有效 | `prefix.gp`、`ecpp-check.log` |
| GP 证书第一步的迹加 1 | GP 返回 0，CM 两套规则均拒绝 | `bad.gp`、`gp-check.log`、`ecpp-check.log` |
| GP 输入 $3(2^{127}-1)$ 和 41 | `primecert` 分别返回 0 和整数 41 | `gp127.cross` |

**自动化不能只看退出码。** CM 0.4.4 的 `src/ecpp-check.c` 在打印完整、部分或无效结论后均执行 `return 0`，表中三种情况均实测为 0。`src/ecpp.c` 也没有把 `cm_ecpp` 的布尔结果传给调用者。对本地生成的完整 GP 格式证书，应另行校验首项整数、`primecertisvalid` 的返回值和读取过程是否成功。超时、缺文件和部分证书都只表示尚未得到完整证明。

## 如何选择和验证证明

### 判定、证明与证书

根据 [PARI 函数手册](https://pari.math.u-bordeaux.fr/dochtml/html/Arithmetic_functions.html)，`ispseudoprime(n)` 适合先筛选。`isprime(n)` 给出确定性结论，按输入选择算法。`primecert(n)` 默认生成可复核的 ECPP 证书，合数返回 0，小于 $2^{64}$ 的素数可直接返回该整数。需要 $N-1$ 证书时可用 `primecert(n,1)`。同样，[FLINT 的 APRCL](https://flintlib.org/doc/aprcl/is_prime.html) 能证明素性，但该接口只返回判定结果。

ECPP 把大整数 $N$ 的证明转为较小整数 $q$ 的证明。以 GP 的一行 $[N,t,s,a,[x,y]]$ 为例，令 $m=N+1-t=sq$，点 $P=(x,y)$ 和 $a$ 可确定曲线常数项 $b$。证明的关键是让 $Q=[s]P$ 在模 $N$ 的每个素因子下都具有足够大的素数阶 $q$。

- 检查 $q>(N^{1/4}+1)^2$，以及 $[q]Q=O$。还要确认 $Q$ 在每个素因子下都不为无穷远点，可检查射影坐标 $Z_Q$ 与 $N$ 互素。
- 在满足相应曲线条件时，若 $N$ 为合数，就有素因子 $p\le\sqrt N$。Hasse 界给出 $\#E(\mathbb F_p)\le(\sqrt p+1)^2\le(N^{1/4}+1)^2$，容不下该阶的点。
- 下一行的 $N$ 必须等于上一行的 $q$，直至末端可直接判定。验证者无需重做生成时的判别式搜索。不同工具可以给出不同的有效链，步数也不能直接换算为速度。

### fastECPP 快在哪里

fastECPP 是一种组织 ECPP 搜索的方法。[Morain 的论文](https://arxiv.org/abs/math/0502097) 在启发式假设下将经典与快速版本的成本分别估计为约 $O((\log N)^5)$ 和 $O((\log N)^4)$。该估计不能用于预测这台电脑的完成时间。

CM 0.4.4 源码位于 `.refactor/prime-proof/cm-0.4.4/`。从 `src/ecpp.c` 进入 `lib/ecpp.c:1751` 的 `cm_ecpp`，主要分两步。

1. **先找下降链。** `ecpp1`（1275 行）逐层记录候选数、判别式、候选曲线阶和下一层的候选素数。对同一层的 $N$，`compute_qroot` 和 `sqrt_d`（599、656 行）先求一批小判别式因子的模平方根，再组合出多个判别式的根。这样能复用昂贵的开方。随后用 Cornacchia 算法求候选阶，`trial_div`（812 行）通过素数连乘积与树形批量 GCD 筛选这些阶。此时尚未为每个候选构造具体曲线。
2. **再构造证明用的曲线和点。** `ecpp2` 与 `cm_ecpp_one_step2`（1631、1551 行）只处理选中的各层，计算类域塔、曲线和点。各层所需参数已确定，可以分别处理。可选 MPI 版本的调度见 `lib/mpi.c`。

PARI 2.15.4 的实现也会复用平方根。见 `.refactor/prime-proof/pari-2.15.4/src/basemath/ecpp.c` 中的 `ecpp_parsqrt`、`D_find_discsqrt` 和 `N_downrun`。`ecpp_step2` 按判别式排序，复用相同判别式的类多项式，再将任务交给工作线程。验证入口为 `primecertisvalid_ecpp_worker` 和 `ecppisvalid_i`（1508、1555 行）。

**证书兼容性有方向。** CM 直接给出阶为 $q$ 的点，GP 允许乘余因子 $s$ 后才得到阶为 $q$ 的点。因此 GP 生成的证书可能只通过 `ecpp-check` 的第二套规则。见 [CM 手册 §4.4](https://www.multiprecision.org/downloads/cm-0.4.4.pdf) 和 `lib/pari.c:1192`。CM 检查器也调用 PARI 库，两边交叉验证可以检查格式和结果，底层算术仍有共同依赖。

Primo 4.3.3 用 Free Pascal 和 Lazarus 构建。发行包的 `primo.html` 描述了判别式表、回溯设置与并发任务，`verifier-f4.txt` 给出 Format 4 的验证规则，允许 $N-1$、$N+1$ 和两种椭圆曲线步骤。官方未随包提供求证源码，无法据此确认内部搜索策略是否与 CM 相同。

## ECPP 哪些步骤适合 GPU

已有开源项目在一批完整证明中测到 GPU 收益。对 CM fastECPP，优先评估多个候选数合并后的模幂和批量证书验证。单个数的下降链必须逐层推进，不能把整条链的运算总数当作 GPU 一次能收到的任务量。

### 已有的 GPU 求证项目

[steleman/gmp-ecpp-cuda](https://github.com/steleman/gmp-ecpp-cuda/tree/0caa70efb11e70f540aaa98ee6fa693889407bff) 是 GPL-3.0 的 Atkin–Morain ECPP 求证器。它以 CPU 控制证明流程，用 CUDA/CGBN 加速候选曲线阶处理中的 ECM 部分，另有基于 GMP 的 CPU 证书检查器。它与 Enge 的 CM 是不同实现，未确认其证书能由 GP 或 Primo 直接读取。

按[作者的完整证明表](https://github.com/steleman/gmp-ecpp-cuda/blob/0caa70efb11e70f540aaa98ee6fa693889407bff/README.md#measured-results)逐行复算，90–180 十进制位输入、每个输入两个种子，共 36 次。RTX PRO 4500 Blackwell、CUDA 13.2、g++ 14.3.1，同机 CPU 版合计 420.65 秒，GPU 辅助版 120.75 秒。总耗时比 **3.48 倍**，单次比值中位数 **2.37 倍**。27 次更快，9 次更慢，最差约 0.57 倍。表内单次时间保留两位小数，复算值与作者汇总有舍入差异。该表未列 CPU 型号和功耗，未在本机复测。不能由此推算千位数、CM 或其他显卡的加速比。

[NVlabs/CGBN](https://github.com/NVlabs/CGBN) 提供定长无符号大整数运算，文档覆盖 32 至 32,768 bit，按 32 bit 递增。它可用于评估批量模幂，单独使用不能生成 ECPP 证书。32,768 bit 约为 9,864 十进制位，实际支持范围还要核对具体算子和中间值。

### 本机 1001 位样例

输入 $10^{1000}+453$，CM 0.4.4 串行版、GMP 6.3.0、PARI 2.15.4、无 FLINT、无 MPI。WSL2、AMD Ryzen AI 9 HX 370，功耗未采集。一次从空检查点启动的 CPU 运行，未使用 GPU。命令为 `ecpp -n '10^1000+453' -f proof.gp -c -v`，GP 另行核对得到 `[79,1,1]`。证据见 `data/experiments/primality-wsl/gpu-study-DPFDF5/` 的 `env.log`、`trace.log`、`proof.gp` 与 `verify.log`，二进制 SHA-256 见 `env.log`。

CM 报告求证约 **42 秒墙钟时间**，两阶段分别约 24、17 秒。计时各自取整，排除了部分检查点写入时间，完整进程还包含自检等开销。下表取第一阶段最后一层的累计计时，按相邻层计数差恢复各层工作量。每层可能经过多轮搜索，实际单批规模还会更小。

| CM 第一阶段计数项 | 累计次数 | 每层中位数 | 每层范围 | 累计 CPU 秒，约 |
|---|---:|---:|---:|---:|
| 模平方根 qroot | 1,083 | 13 | 3–36 | 3 |
| Cornacchia 候选判别式 | 74,788 | 719 | 4–6,139 | 2 |
| 批量试除 trial div | 10,374 | 134 | 8–362 | 11 |
| 候选素性筛选 primality | 3,053 | 27 | 1–240 | 7 |

`lib/ecpp.c:1430–1456` 与 `lib/timer.c` 给出计数和计时边界。即使把模平方根和候选素性筛选合计约 10 秒全部消除，在其他耗时不变、没有传输成本的理想假设下，本例求证加速也只有约 $42/(42-10)=1.31$ 倍。这个估算仅适用于上述单次运行。批量试除在样例中用时最长，CM 这里走的是树形批处理，与上述 CUDA 项目的 ECM 路径不同。

### 适合评估的并行工作

| 工作 | GPU 可能受益的条件 | 限制与验证重点 |
|---|---|---|
| 同层模平方根、候选素性筛选 | 多个独立证明合并，按位宽分组后有足够多的模幂 | 同层平方根可共享模数，候选筛选通常使用不同模数。串行版会提前结束，过大批次会浪费计算 |
| Cornacchia | 同层判别式多，且实测占比大 | 迭代次数不同会造成线程分歧。本机样例次数多、用时短 |
| 第二阶段类多项式求根和点构造 | 下降链完成后，多层可以分别调度 | 多项式次数、模数位宽及耗时差异大，应先与 CPU 多线程或 MPI 比较 |
| 证书验证 | 已有整条链，能并行检查各行的点运算，或一次检查多份证书 | 仍须校验目标数、相邻层衔接与末端素性。生成与验证应独立计时 |

规模改变后，热点可能完全不同。[Enge 的 FastECPP over MPI，第 3 节](https://arxiv.org/pdf/2404.05506#page=5) 记录了 PlaFRIM 上一次 86,453 位 repunit 证明。第一阶段使用 759–2,639 个 CPU 核，约 47% 的 CPU 时间用于求解 Pell 方程，候选素性筛选约 30%，模平方根约 13%，批量试除约 10%。第二阶段约占两阶段 CPU 时间的 6%，其中接近 95% 用于类多项式求根。这是作者的 CPU 时间分布，未提供该次功耗，不能当作 GPU 性能数据。

## 新机器部署

### Windows 原生 PARI/GP

从 [官网下载页](https://pari.math.u-bordeaux.fr/download.html) 选择对应位数的稳定版安装程序，核对页面给出的 SHA-256。启动 GP，在新的可写工作目录逐行运行以下示例。PowerShell 中 `gp` 可能是 `Get-ItemProperty` 的别名，直接从开始菜单启动或使用安装目录中的实际可执行文件路径。

```gp
n=2^127-1;
c=primecert(n);
print(c[1][1]==n && primecertisvalid(c))
write("m127.gp",c)
write("m127.out",primecertexport(c,1))
```

此例假定已知输入大于 $2^{64}$ 且为素数。通用程序应先处理返回 0 或整数的情况。`write` 会追加到已有文件，重复运行要换新文件名。第一份文件用于 GP，第二份为 Primo Format 4。GP 的 `read` 能执行表达式，CM 的 `ecpp-check` 也会调用 `gp_read_file`，这些示例只读取可信文件。

### WSL2 和 CM 串行版

先用 PowerShell 执行 `wsl.exe -l -v`。已有 Ubuntu 且版本列为 2 时直接执行 `wsl.exe -d Ubuntu`。尚未安装时按 [微软 WSL 安装指南](https://learn.microsoft.com/windows/wsl/install) 在管理员 PowerShell 执行 `wsl.exe --install -d Ubuntu`，按提示重启并完成首次用户设置。

以下为 Ubuntu 24.04 的常规安装路径，使用系统开发包和用户目录前缀。本机实测采用上文的隔离前缀。只使用 GP 时仅需安装 `pari-gp`。

```bash
sudo apt update
sudo apt install build-essential curl libgmp-dev libmpfr-dev libmpc-dev \
  libpari-dev pari-gp zlib1g-dev
mkdir -p "$HOME/src/prime-proof"
cd "$HOME/src/prime-proof"
export P="$HOME/.local/prime-proof"
export PATH="$P/bin:$PATH"
export LD_LIBRARY_PATH="$P/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
curl -fSLO https://www.multiprecision.org/downloads/mpfrcx-0.6.3.tar.gz
curl -fSLO https://www.multiprecision.org/downloads/cm-0.4.4.tar.gz
tar -xzf mpfrcx-0.6.3.tar.gz
tar -xzf cm-0.4.4.tar.gz
(cd mpfrcx-0.6.3 && ./configure --prefix="$P" && make -j4 && make install) &&
(cd cm-0.4.4 && ./configure --prefix="$P" --with-mpfrcx="$P" && make -j4 && make install)
```

版本与签名见 [MPFRCX 下载页](https://www.multiprecision.org/mpfrcx/download.html) 和 [CM 下载页](https://www.multiprecision.org/cm/download.html)。CM 需要以 GMP 为算术内核的 PARI，`configure.ac` 还检查 zlib。FLINT 可选，本机未链接。新开终端后重新执行上述三条 `export`。需要多进程时，另装 MPI 实现和开发包，在干净构建目录配置 CM 时加 `--enable-mpi`，得到 `ecpp-mpi`。编译用的 `make -j4` 不会启用 MPI。

### 运行、保存和续算

在新的可写目录内执行。CM 的 `-n` 支持 GP 表达式，对外部输入应只接收已校验的十进制整数。先筛选候选数，不要使用 `-t` 跳过初检。小于 $2^{64}$ 的输入用 GP 直接判定。

```bash
ecpp -n '2^127-1' -f m127.gp -c -v
ecpp-check -f m127.gp
echo 'c=read("m127.gp");print(c[1][1]==2^127-1 && primecertisvalid(c))' | gp -fq
cp m127.gp.primo m127.out
```

`-f` 同时指定 GP 证书文件名和检查点前缀。`-c` 请求自检，`-v` 显示过程。中断后保留 `.cert1`、`.cert2` 并以同一个数及同一前缀重跑。每个候选数使用单独的前缀。也可显式拆成两次调用。

```bash
ecpp -n '10^100+267' -1 -f n101.gp -v
ecpp -n '10^100+267' -2 -f n101.gp -c -v
echo 'c=read("n101.gp");print(c[1][1]==10^100+267 && primecertisvalid(c))' | gp -fq
```

第一阶段只确定下降链。若第一阶段尚未完成，第二阶段可能产出部分证书，仍需补齐。可选的 `CM_ECPP_TMPDIR` 用于保留预计算和部分中间结果，MPI 运行时各进程都应能访问。详细选项见 [CM 手册 §4.3](https://www.multiprecision.org/downloads/cm-0.4.4.pdf)。

### WSLg 和 Primo

[WSLg](https://learn.microsoft.com/windows/wsl/tutorials/gui-apps) 需要 Windows 10 构建 19044 及以上或 Windows 11，并使用 WSL2。本机已确认 `DISPLAY=:0`、X11 套接字和 GTK2 动态库。先阅读 [Primo 使用许可](https://www.ellipsa.eu/public/misc/license.html)。从[产品页](https://www.ellipsa.eu/public/primo/primo.html)点击下载，直接请求文件可能得到 HTML 错误页。用 `7z t` 检查压缩包。本机已核对的包保存在 `.refactor/prime-proof/primo433-official.7z`。

以下命令在 Ubuntu 中执行。新机器按实际下载位置调整 `archive`，缺依赖时可在 Ubuntu 24.04 安装 `7zip` 和 `libgtk2.0-0t64`。

```bash
archive=/mnt/d/code/MPA-OpenCl/.refactor/prime-proof/primo433-official.7z
mkdir -p "$HOME/opt/primo-4.3.3"
cd "$HOME/opt/primo-4.3.3"
7z x "$archive"
chmod +x primo stk4330 stk4331 stk4332 stk4333
printf '[Candidate]\nN=2^127-1\n' > m127.in
./primo
```

按包内 `readme.txt` 和 `primo.html` 操作，保留数据表与可执行文件在同一目录。

1. 在 **Setup** 设置并发任务数。在 **Certification** 选择试除参数，点击 **Build prime table**。
2. 点击 **Load** 选择 `m127.in`。输入文件用 `[Candidate]` 和 `N=` 两行，行首不要缩进。完成后查看 `.out` 证书及 `.wr` 报告，中止后用 `.tmp` 续算。
3. 在 **Verification** 打开 GP 或 CM 导出的 `.out`。CM 生成的 `.primo` 文件可复制为 `.out`。本机备有 `gp127.out` 和 `cm127.out`，尚未在 Primo 中验证。

以上实测覆盖小样例、格式互通、阶段衔接和错误识别，未测长时间中断恢复、MPI 扩展性、Windows 原生版或大数吞吐量。
