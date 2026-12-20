# 用 Elkies 素数确定椭圆曲线群阶

给定素域上的曲线，求群阶可以转化为确定一个短区间内的整数。先求 Frobenius 迹对若干小素数的余数，再将候选区间缩小到可以直接验证的规模。已知基点并非必需，但能减少所需的余数个数。

## 从迹到群阶

令 $E:y^2=x^3+ax+b$，$p>3$ 为素数，曲线非奇异。Frobenius $\pi:(x,y)\mapsto(x^p,y^p)$ 满足 $\pi^2-t\pi+p=0$，且

$$
N=\#E(\mathbb F_p)=p+1-t,\qquad |t|\le\lfloor2\sqrt p\rfloor.
$$

在完整的 Hasse 区间上做小步大步法要存储约 $2p^{1/4}$ 个点。对于 512 bit 的素数，这个规模无法实用。若已知 $N\bmod M$，候选数量降到约 $4\sqrt p/M$。CRT 和区间搜索可以组合使用。[Schoof 的点计数综述](https://numdam.org/item/JTNB_1995__7_1_219_0.pdf)介绍了在小素数模下求迹的方法。

若曲线能转为非奇异 Montgomery 模型 $By^2=x(x^2+Ax+1)$，则 $4\mid N$。二次因子分裂时有完整的有理 2 挠子群。否则 $(A+2)/B$ 和 $(A-2)/B$ 恰有一个是平方，对应 $x=1$ 或 $-1$ 的点倍加到 $(0,0)$。这个结论不能直接用于任意短 Weierstrass 曲线。

## 经模方程寻找核

取奇素数 $\ell\ne p$。若存在 Frobenius 不变的一维 $\ell$ 挠子空间，任选其上的非零点 $Q$ 即有 $\pi Q=[\lambda]Q$，其中 $\lambda\ne0\bmod\ell$。于是

$$
t=\lambda+p/\lambda\pmod\ell.
$$

可以利用低次模方程 $\Phi(u,j)=0$ 搜索核。Atkin 型不变量在对偶同源下保持 $v=u$，canonical 型使用 $v=\ell^{12/\gcd(12,\ell-1)}/u$。这是模函数的类型，和给定曲线上某个素数是否为 Elkies 素数是两件事。见 [Magma 模多项式数据库说明](https://docs.magma-maths.org/ModularArithmeticGeometry/ModularCurves/attribute-2.html)及 [Kohel 数据说明](../../third_party/pari-2.17.3/data/seadata/README)。

先取 $\gcd(\Phi(X,j),X^p-X)$ 求有理根部分，然后找满足 $\Phi(v,J)=0$ 的目标不变量 $J$。可能出现多条分支，需要验证真正的挠点关系。没有得到可验证的根时不产生余数。

### 归一化目标曲线

以下公式使用短 Weierstrass 的 $a,b$ 约定。令 $J'=dJ/dj$，$J''=d^2J/dj^2$，通过两次隐式求导获得。在分母可逆、$j,J$ 均不为 0 或 1728 的光滑分支上，设

$$
D=18jb/a,\quad R=\ell J'D/(18J),\quad
L(x)=2/(3x)+1/(2(x-1728)).
$$

目标系数及核的非零点横坐标之和为

$$
\tilde a=\frac{27R^2J}{4(1728-J)},\quad
\tilde b=R\tilde a,\quad
s_1=\frac{\ell D}{2}\left(J'L(J)-L(j)-\frac{J''}{J'}\right).
$$

求和包括互为负元的两个点。推导可取 $a=-E_4/48,b=E_6/864$，写 $\theta=q\,d/dq$，则 $\theta j=D$，$\theta\log D=E_2/6+D L(j)$。在 $q^\ell$ 端用链式法则相减得到上式的 $s_1=\ell(E_2(q)-\ell E_2(q^\ell))/12$。最后回到原曲线的微分尺度。若更换扭曲或漏掉 $\ell$ 的尺度，目标核未必正确。

### 恢复核并验证符号

归一化同源的横坐标函数在无穷远展开为 $x+\sum_{i\ge1}h_i x^{-i}$。由微分方程递推 $h_i$，再求非零核点横坐标的幂和 $s_i$。初值 $s_0=\ell-1$，$h_1=(a-\tilde a)/5$，$h_2=(b-\tilde b)/7$。所需递推及适用特征见 [Bostan 等人 §4.2，式 16、17](https://arxiv.org/pdf/cs/0609020)。用 Newton 恒等式从 $s_i/2$ 恢复次数 $(\ell-1)/2$ 的首一多项式 $g$。特征需足够大，保证这些递推的分母可逆。

在 $\mathbb F_p[X]/g$ 上验证 $\psi_\ell=0$。因 $\ell\ne p$，奇数阶除法多项式没有重根，也不会含 2 挠点。随后逐一比较 $[k]Q$ 的横坐标与 $X^p$，只需尝试 $1\le k\le(\ell-1)/2$。相等时符号尚未确定。令 $F=X^3+aX+b$，$Y^2=F$，比较 $Y([k]Q)/Y$ 与 $F^{(p-1)/2}$。

当 $\deg g$ 为奇数时，还可只比较范数。两个量之比在每个根处都为 $+1$ 或 $-1$，奇数个符号的乘积至少等于其中一个符号。因此范数确定的符号对应至少一个真正的特征向量，这已足够确定迹余数。首一 $g$ 上的范数由结式给出，$\operatorname{Norm}(F^{(p-1)/2})$ 只需计算 $\operatorname{Norm}(F)$ 的 Legendre 符号。偶数次核不能使用此判据。

## 唯一性与例外

若 Hasse 区间内的候选为 $N_0+kM$，可对已知有理点 $P$ 求 $[k]([M]P)=-[N_0]P$。必须覆盖整个候选区间。若只有一个候选能消去 $P$，它必为真实群阶。若发生重复或多解，继续加入其他余数。只验证某个 $[N]P=O$ 一般无法证明群阶。

对于 $j=0,1728$，常用导数公式出现奇点。若 $a=0,p\equiv2\bmod3$，立方映射为置换。若 $b=0,p\equiv3\bmod4$，二次特征和中的 $x$ 和 $-x$ 抵消。两种情形均有 $t=0$。其余情形可用 Cornacchia 算法求 $p=x^2+dy^2$，$d$ 分别为 3 和 1。由复乘环中的单位得到候选迹 $\pm2x,\pm(x+3y),\pm(x-3y)$ 或 $\pm2x,\pm2y$，仍须区分扭曲及符号。参见 [MIT 18.783 复乘方法讲义](https://math.mit.edu/classes/18.783/2021/LectureNotes21.pdf)。

以上始终假设模数确为素数。群阶确定后，群阶分解、基点阶剥离和 ECM 界限计算仍是独立步骤。
