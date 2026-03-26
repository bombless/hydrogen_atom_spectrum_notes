# 氢原子光谱的薛定谔方程推导笔记

## 0. 如何使用这份 notebook

建议把这份笔记当成“推导 + 检查点”的组合来用：

- Markdown 单元格负责解释符号、思路和公式来源；
- 代码单元格负责在关键位置做一个小计算，确认我们推到的公式数值上是对的；
- 代码都使用普通 Python 语法，所以在 Jupyter 的 Python 内核和 SageMath 内核里都能运行；
- 如果你是第一次看，最省心的方式是从上到下依次执行。

阅读节奏可以这样把握：

1. 先看每一节的物理含义；
2. 再盯住这一节最后得到的公式；
3. 然后运行紧跟着的“检查点”代码，看看数字有没有和推导一致。

## 1. 这份笔记在做什么

这份笔记的目标是：

1. 从**定态薛定谔方程**出发；
2. 在**库仑势**下对氢原子做分离变量；
3. 推出氢原子的离散能级；
4. 再把能级差写成光谱线公式。

这里得到的是氢原子谱的**粗结构**，也就是最经典的 Rydberg 公式对应的那部分结果。

这份推导**没有**包含：

- 电子自旋
- 精细结构
- 超精细结构
- Lamb shift
- 谱线强度与跃迁几率

所以它解释的是“为什么氢原子会有 $1/n^2$ 的离散能级和离散谱线”，而不是实验中全部细小分裂。

## 2. 符号表

下面把整份推导里出现的主要符号先统一说明。

| 符号 | 含义 |
| --- | --- |
| $r,\theta,\phi$ | 球坐标：径向、极角、方位角 |
| $\psi(r,\theta,\phi)$ | 定态波函数 |
| $E$ | 能量本征值 |
| $\mu$ | 电子-质子两体系统的约化质量 |
| $m_e$ | 电子质量 |
| $m_p$ | 质子质量 |
| $\hbar$ | 约化普朗克常数，$\hbar = h/(2\pi)$ |
| $e$ | 元电荷的大小 |
| $\varepsilon_0$ | 真空介电常数 |
| $V(r)$ | 势能函数 |
| $\nabla^2$ | 拉普拉斯算符 |
| $R(r)$ | 波函数的径向部分 |
| $\Theta(\theta)$ | 波函数的极角部分 |
| $\Phi(\phi)$ | 波函数的方位角部分 |
| $Y_l^m(\theta,\phi)$ | 球谐函数 |
| $n$ | 主量子数 |
| $l$ | 轨道角动量量子数 |
| $m$ | 磁量子数 |
| $u(r)$ | 约化径向函数，定义为 $u(r)=rR(r)$ |
| $a_0$ | 玻尔半径，这里用约化质量修正后的形式 |
| $\kappa$ | 束缚态中与能量相关的正参数 |
| $\rho$ | 无量纲径向变量 |
| $n_r$ | 径向量子数 |

其中约化质量定义为

$$ 
\mu = \frac{m_e m_p}{m_e + m_p}.
$$

如果把质子看成无限重，那么常用近似就是 $\mu \approx m_e$。但更精确一点的氢原子公式应当保留 $\mu$。

### 检查点：先把常数和约化质量算出来

这一格先不求能级，只把后面要反复用到的常数和辅助函数准备好。

```python
from math import pi

e = 1.602176634e-19
eps0 = 8.8541878128e-12
h = 6.62607015e-34
hbar = h / (2 * pi)
c = 299792458.0
me = 9.1093837015e-31
mp = 1.67262192369e-27

mu = me * mp / (me + mp)

def bohr_radius(mu_value=mu):
    return 4 * pi * eps0 * hbar**2 / (mu_value * e**2)

def energy_eV(n, mu_value=mu):
    E = -mu_value * e**4 / (8 * eps0**2 * h**2 * n**2)
    return E / e

def wavelength_nm(ni, nf, mu_value=mu):
    delta_E = abs(energy_eV(ni, mu_value) - energy_eV(nf, mu_value)) * e
    return h * c / delta_E * 1e9

print(f"约化质量 mu = {mu:.6e} kg")
print(f"mu / me = {mu / me:.12f}")
```

## 3. 建立物理模型

### 第一步：写出氢原子的定态薛定谔方程

氢原子里，电子受到质子的库仑吸引。势能只与电子到原子的距离 $r$ 有关：

$$
V(r) = -\frac{e^2}{4\pi\varepsilon_0 r}.
$$

于是定态薛定谔方程写成

$$
\left[
-\frac{\hbar^2}{2\mu}\nabla^2 + V(r)
\right]\psi = E\psi,
$$

代入库仑势后得到

$$
\left[
-\frac{\hbar^2}{2\mu}\nabla^2
- \frac{e^2}{4\pi\varepsilon_0 r}
\right]\psi = E\psi.
$$

因为束缚态要求粒子被局限在核附近，所以它对应的能量满足

$$
E < 0.
$$

这件事很重要，因为后面指数衰减和量子化条件都建立在束缚态 $E<0$ 上。

## 4. 为什么要用球坐标

### 第二步：利用球对称性做分离变量

由于势能 $V(r)$ 只依赖于 $r$，系统具有球对称性。因此用球坐标

$$
(r,\theta,\phi)
$$

最自然。

球坐标下的拉普拉斯算符为

$$
\nabla^2 =
\frac{1}{r^2}\frac{\partial}{\partial r}
\left(
r^2\frac{\partial}{\partial r}
\right)
+
\frac{1}{r^2\sin\theta}\frac{\partial}{\partial\theta}
\left(
\sin\theta\frac{\partial}{\partial\theta}
\right)
+
\frac{1}{r^2\sin^2\theta}\frac{\partial^2}{\partial\phi^2}.
$$

可以看出：

- 第一项只管径向变化；
- 后两项只管角向变化。

这就是我们能够做**分离变量**的根本原因。

于是设

$$
\psi(r,\theta,\phi) = R(r)\Theta(\theta)\Phi(\phi).
$$

这里：

- $R(r)$ 描述离核远近的变化；
- $\Theta(\theta)$ 描述极角方向上的变化；
- $\Phi(\phi)$ 描述绕 $z$ 轴转动时的变化。

## 5. 代入后做第一次分离

### 第三步：把方程拆成“角向”和“径向”两部分

把

$$
\psi = R\Theta\Phi
$$

代入方程，并除以 $R\Theta\Phi$，整理后可得

$$
\frac{1}{R}\frac{1}{r^2}\frac{d}{dr}
\left(
r^2\frac{dR}{dr}
\right)
+
\frac{2\mu}{\hbar^2}
\left(
E + \frac{e^2}{4\pi\varepsilon_0 r}
\right)
+
\frac{1}{r^2}
\left[
\frac{1}{\Theta\sin\theta}\frac{d}{d\theta}
\left(
\sin\theta\frac{d\Theta}{d\theta}
\right)
+
\frac{1}{\Phi\sin^2\theta}\frac{d^2\Phi}{d\phi^2}
\right]
= 0.
$$

两边乘以 $r^2$：

$$
\frac{1}{R}\frac{d}{dr}
\left(
r^2\frac{dR}{dr}
\right)
+
\frac{2\mu r^2}{\hbar^2}
\left(
E + \frac{e^2}{4\pi\varepsilon_0 r}
\right)
+
\frac{1}{\Theta\sin\theta}\frac{d}{d\theta}
\left(
\sin\theta\frac{d\Theta}{d\theta}
\right)
+
\frac{1}{\Phi\sin^2\theta}\frac{d^2\Phi}{d\phi^2}
= 0.
$$

现在可以看出：

- 前两项只依赖 $r$；
- 后两项只依赖 $\theta,\phi$。

一个只依赖 $r$ 的函数加上一个只依赖角变量的函数，如果对所有坐标都恒等于零，那么它们必须分别等于同一个常数。传统上把这个分离常数记成

$$
l(l+1).
$$

于是角向方程是

$$
\frac{1}{\Theta\sin\theta}\frac{d}{d\theta}
\left(
\sin\theta\frac{d\Theta}{d\theta}
\right)
+
\frac{1}{\Phi\sin^2\theta}\frac{d^2\Phi}{d\phi^2}
= -l(l+1),
$$

径向方程是

$$
\frac{1}{R}\frac{d}{dr}
\left(
r^2\frac{dR}{dr}
\right)
+
\frac{2\mu r^2}{\hbar^2}
\left(
E + \frac{e^2}{4\pi\varepsilon_0 r}
\right)
= l(l+1).
$$

这个 $l$ 最后会被解释成轨道角动量量子数。

## 6. 角向方程：$m$、$l$ 和球谐函数从哪里来

### 第四步：先解 $\phi$ 方向，再解 $\theta$ 方向

先看角向部分。继续把 $\Theta$ 和 $\Phi$ 分开，会得到

$$
\frac{1}{\Phi}\frac{d^2\Phi}{d\phi^2} = -m^2,
$$

也就是

$$
\frac{d^2\Phi}{d\phi^2} + m^2\Phi = 0.
$$

它的解是

$$
\Phi(\phi) = A e^{im\phi} + B e^{-im\phi}.
$$

但是波函数必须是单值的，也就是说转一整圈以后不能变成另一个值：

$$
\Phi(\phi+2\pi)=\Phi(\phi).
$$

这会强迫

$$
m \in \mathbb{Z},
$$

即 $m$ 必须是整数。

接着看 $\theta$ 方程，可得到

$$
\frac{1}{\sin\theta}\frac{d}{d\theta}
\left(
\sin\theta\frac{d\Theta}{d\theta}
\right)
+
\left[
l(l+1)-\frac{m^2}{\sin^2\theta}
\right]\Theta = 0.
$$

这就是连带勒让德方程。要求在 $\theta=0$ 和 $\theta=\pi$ 附近解是有限的，会得到

$$
l = 0,1,2,\dots
$$

并且

$$
|m| \le l.
$$

最后把 $\Theta(\theta)$ 和 $\Phi(\phi)$ 合并，得到球谐函数

$$
Y_l^m(\theta,\phi)=N_{lm}P_l^m(\cos\theta)e^{im\phi}.
$$

因此总波函数已经有了标准形式

$$
\psi_{nlm}(r,\theta,\phi)=R_{nl}(r)Y_l^m(\theta,\phi).
$$

## 7. 径向方程：真正决定能级的部分

### 第五步：把 $R(r)$ 改写成 $u(r)=rR(r)$

再看径向方程，把它写成标准形式：

$$
\frac{1}{r^2}\frac{d}{dr}
\left(
r^2\frac{dR}{dr}
\right)
+
\left[
\frac{2\mu}{\hbar^2}
\left(
E+\frac{e^2}{4\pi\varepsilon_0 r}
\right)
-\frac{l(l+1)}{r^2}
\right]R = 0.
$$

这个形式里有点麻烦的一项是前面的

$$
\frac{1}{r^2}\frac{d}{dr}\left(r^2\frac{dR}{dr}\right),
$$

它不是普通的一维二阶方程形式。

因此做一个标准替换：

$$
u(r)=rR(r).
$$

这时 $R(r)=u(r)/r$，代回后可把一阶结构消掉，得到

$$
\frac{d^2u}{dr^2}
+
\left[
\frac{2\mu}{\hbar^2}
\left(
E+\frac{e^2}{4\pi\varepsilon_0 r}
\right)
-\frac{l(l+1)}{r^2}
\right]u = 0.
$$

这是最关键的径向方程。

束缚态要求它满足：

- $u(0)=0$，保证原点附近波函数不过于发散；
- $u(r)\to 0$ 当 $r\to\infty$，保证可归一化。

如果角向部分已经单位归一，那么径向归一化就是

$$
\int_0^\infty |u(r)|^2\,dr = 1.
$$

## 8. 引入玻尔半径，整理系数

### 第六步：把常数整理成更好认的形式

定义修正后的玻尔半径

$$
a_0 = \frac{4\pi\varepsilon_0\hbar^2}{\mu e^2}.
$$

这样库仑项系数可以整理成

$$
\frac{2\mu}{\hbar^2}\frac{e^2}{4\pi\varepsilon_0 r}
=\frac{2}{a_0 r}.
$$

于是径向方程化为

$$
\frac{d^2u}{dr^2}
+
\left[
\frac{2\mu E}{\hbar^2}
+\frac{2}{a_0 r}
-\frac{l(l+1)}{r^2}
\right]u = 0.
$$

对束缚态 $E<0$，定义

$$
\kappa=\frac{\sqrt{-2\mu E}}{\hbar},
$$

那么

$$
\frac{2\mu E}{\hbar^2}=-\kappa^2.
$$

方程变成

$$
\frac{d^2u}{dr^2}
+
\left[
-\kappa^2
+\frac{2}{a_0 r}
-\frac{l(l+1)}{r^2}
\right]u = 0.
$$

### 检查点：算出玻尔半径和基态能量

这里第一次把推导结果落到具体数字上。你会看到修正后的玻尔半径非常接近熟悉的 $5.29\times 10^{-11}\,\mathrm{m}$，基态能量非常接近 $-13.6\,\mathrm{eV}$。

```python
a0 = bohr_radius()

print(f"a0 = {a0:.6e} m")
print(f"E_1 = {energy_eV(1):.9f} eV")
print(f"E_2 = {energy_eV(2):.9f} eV")
```

## 9. 先看两端的渐近行为

这一步很重要，因为它告诉我们解应该长什么样。

### 9.1 当 $r \to \infty$

远离原子核时，$1/r$ 和 $1/r^2$ 项都变小，可以近似成

$$
\frac{d^2u}{dr^2}-\kappa^2 u \approx 0.
$$

解是

$$
u(r)\sim e^{\kappa r}
\quad \text{或} \quad
u(r)\sim e^{-\kappa r}.
$$

为了可归一化，不能取发散的 $e^{\kappa r}$，只能保留

$$
u(r)\sim e^{-\kappa r}.
$$

### 9.2 当 $r \to 0$

靠近原点时，规则解的行为是

$$
u(r)\sim r^{l+1}.
$$

所以完整解必须同时包含两种特征：

- 原点附近像 $r^{l+1}$；
- 远处像 $e^{-\kappa r}$ 衰减。

这就是后面试探形式的来源。

## 10. 无量纲化与超几何方程

### 第七步：把方程变成标准的超几何形式

定义无量纲变量

$$
\rho = 2\kappa r.
$$

那么径向方程会化成

$$
\frac{d^2u}{d\rho^2}
+
\left[
-\frac{1}{4}
+\frac{\lambda}{\rho}
-\frac{l(l+1)}{\rho^2}
\right]u = 0,
$$

其中

$$
\lambda = \frac{1}{\kappa a_0}.
$$

根据刚才的渐近行为，我们自然设

$$
u(\rho)=\rho^{l+1}e^{-\rho/2}v(\rho).
$$

这个形式的含义是：

- $\rho^{l+1}$ 负责满足原点附近的规则性；
- $e^{-\rho/2}$ 负责保证无穷远处衰减；
- 剩下的 $v(\rho)$ 再去解决中间的详细结构。

把它代回去，可得到

$$
\rho \frac{d^2v}{d\rho^2}
+
(2l+2-\rho)\frac{dv}{d\rho}
+
(\lambda-l-1)v = 0.
$$

这就是合流超几何方程。

## 11. 量子化为什么会自己冒出来

### 第八步：要求级数截断，于是主量子数出现

这一步是整份推导的核心。

合流超几何方程的一般解，如果不加限制，往往会在大 $\rho$ 处增长得太快，使得原来的波函数不可归一化。

为了让波函数成为合法的束缚态，$v(\rho)$ 不能是无穷级数一路长下去，而必须在某一项**截断为多项式**。

这个截断条件正是

$$
\lambda-l-1 = n_r,
\qquad
n_r=0,1,2,\dots
$$

这里的 $n_r$ 就是径向量子数。

因此

$$
\lambda = n_r + l + 1.
$$

定义主量子数

$$
n = n_r + l + 1,
$$

于是

$$
n = 1,2,3,\dots
$$

并且

$$
\lambda = n.
$$

又因为

$$
\lambda = \frac{1}{\kappa a_0},
$$

所以

$$
\kappa = \frac{1}{na_0}.
$$

再利用

$$
E = -\frac{\hbar^2\kappa^2}{2\mu},
$$

就得到离散能级：

$$
E_n
= -\frac{\hbar^2}{2\mu a_0^2}\frac{1}{n^2}
= -\frac{\mu e^4}{2(4\pi\varepsilon_0)^2\hbar^2}\frac{1}{n^2}.
$$

这就是氢原子的主能级公式。

如果把 $\mu$ 近似为 $m_e$，常写成

$$
E_n \approx -\frac{13.6\ \text{eV}}{n^2}.
$$

所以能级离散，不是额外硬塞进去的，而是由“可归一化”和“在原点有限”这两个边界条件逼出来的。

### 检查点：列出前几个能级

```python
for n in range(1, 6):
    print(f"n={n}: E_n = {energy_eV(n):.9f} eV")
```

## 12. 量子数的取值范围

到这里为止，我们已经得到全部空间量子数的范围：

$$
n = 1,2,3,\dots
$$

$$
l = 0,1,2,\dots,n-1
$$

$$
m = -l,-l+1,\dots,l-1,l.
$$

它们各自表示：

- $n$：能级编号，决定主要能量大小；
- $l$：轨道角动量大小；
- $m$：角动量在某固定轴上的分量编号。

在纯库仑势、非相对论近似里，能量只依赖 $n$，所以同一个 $n$ 下不同 $l,m$ 会简并。

### 检查点：看看前几个 $n$ 允许哪些 $(l,m)$

```python
for n in range(1, 4):
    states = []
    for l in range(n):
        for m in range(-l, l + 1):
            states.append((l, m))
    print(f"n={n}: {states}")
```

## 13. 完整波函数长什么样

最后的定态波函数写成

$$
\psi_{nlm}(r,\theta,\phi)=R_{nl}(r)Y_l^m(\theta,\phi).
$$

其中径向部分可以写成

$$
R_{nl}(r)
=
\sqrt{
\left(
\frac{2}{na_0}
\right)^3
\frac{(n-l-1)!}{2n\,(n+l)!}
}
\,
e^{-\rho/2}
\rho^l
L_{n-l-1}^{2l+1}(\rho),
\qquad
\rho=\frac{2r}{na_0}.
$$

这里$L_{n-l-1}^{2l+1}(\rho)$ 是连带 Laguerre 多项式。

这说明：

- 角向结构由球谐函数决定；
- 径向节点数由 Laguerre 多项式决定；
- 指数因子保证远处衰减。

## 14. 从能级差到谱线公式

### 第九步：把离散能级差换成光子波长

原子从高能级 $n_i$ 跃迁到低能级 $n_f$ 时，会发出一个光子。由能量守恒：

$$
h\nu = E_{n_i} - E_{n_f}.
$$

又因为

$$
\nu = \frac{c}{\lambda},
$$

所以

$$
\frac{hc}{\lambda} = E_{n_i} - E_{n_f}.
$$

代入能级公式后，有

$$
\frac{1}{\lambda}
=
R_H
\left(
\frac{1}{n_f^2} - \frac{1}{n_i^2}
\right),
$$

其中

$$
R_H = \frac{\mu e^4}{8\varepsilon_0^2 h^3 c}.
$$

这就是氢原子的 Rydberg 公式。

如果把约化质量修正去掉，令 $\mu \to m_e$，就会得到常见的 $R_\infty$。

## 15. Balmer 线系例子

Balmer 系对应所有终态是

$$
n_f = 2
$$

的跃迁，因此

$$
\frac{1}{\lambda}
=
R_H
\left(
\frac{1}{2^2} - \frac{1}{n_i^2}
\right),
\qquad
n_i = 3,4,5,\dots
$$

常见几条可见光谱线是：

- $3 \to 2$：H-alpha，约 $656.47\ \text{nm}$
- $4 \to 2$：H-beta，约 $486.27\ \text{nm}$
- $5 \to 2$：H-gamma，约 $434.17\ \text{nm}$

### 检查点：直接算 Balmer 系前几条谱线

```python
for ni in [3, 4, 5, 6]:
    print(f"{ni}->2 : {wavelength_nm(ni, 2):.6f} nm")
```

## 16. 这份推导真正说明了什么

从物理上看，这份推导说明了几件很重要的事：

1. 因为库仑势是球对称的，所以角向和径向可以分开。
2. 角向部分给出球谐函数，也就是熟悉的 $l,m$ 量子数。
3. 径向部分在“原点有限”和“无穷远可归一化”的要求下，不能任意取解。
4. 正是这些边界条件，让超几何级数必须截断，从而逼出整数 $n$。
5. 一旦 $n$ 只能取整数，能量就只能取离散值，谱线自然也是离散的。

所以“谱线为什么一条一条地出现”，答案就在波函数的边界条件里。

## 17. 跃迁选择定则

只靠能量公式，我们知道哪些能级差对应哪些波长；但并不是任意两条能级都能高强度地辐射。

对电偶极跃迁，主要选择定则是：

$$
\Delta l = \pm 1,
\qquad
\Delta m = 0,\pm 1.
$$

因此实际光谱中“能量允许”不等于“跃迁一定强烈可见”。

## 18. 可以在 SageMath 里继续做什么

这份推导做完以后，你很适合继续在 SageMath notebook 里做下面这些实验：

- 数值计算前几个 $E_n$
- 计算 Lyman、Balmer、Paschen 各线系的波长
- 画出 $R_{nl}(r)$ 或 $r^2|R_{nl}(r)|^2$
- 展开连带 Laguerre 多项式
- 比较 $\mu=m_e$ 与 $\mu=m_em_p/(m_e+m_p)$ 的差别
- 进一步加入精细结构修正，看谱线怎样分裂

## 19. 附：把前面的计算合并成一段总代码

如果你不想一格一格执行，也可以直接运行下面这段总代码。它和前面的几个检查点做的是同一件事，只是合并成了一格。

```python
from math import pi

e = 1.602176634e-19
eps0 = 8.8541878128e-12
h = 6.62607015e-34
hbar = h / (2 * pi)
c = 299792458.0
me = 9.1093837015e-31
mp = 1.67262192369e-27

mu = me * mp / (me + mp)

def bohr_radius(mu_value=mu):
    return 4 * pi * eps0 * hbar**2 / (mu_value * e**2)

def energy_eV(n, mu_value=mu):
    E = -mu_value * e**4 / (8 * eps0**2 * h**2 * n**2)
    return E / e

def wavelength_nm(ni, nf, mu_value=mu):
    delta_E = abs(energy_eV(ni, mu_value) - energy_eV(nf, mu_value)) * e
    return h * c / delta_E * 1e9

a0 = bohr_radius()
print(f"a0 = {a0:.6e} m")

for n in range(1, 6):
    print(f"n={n}: E_n = {energy_eV(n):.9f} eV")

for ni in [3, 4, 5, 6]:
    print(f"{ni}->2 : {wavelength_nm(ni, 2):.6f} nm")
```

## 20. 一句话总结

从

$$
\left[
-\frac{\hbar^2}{2\mu}\nabla^2
- \frac{e^2}{4\pi\varepsilon_0 r}
\right]\psi = E\psi
$$

出发，在球坐标里分离变量，角向部分给出球谐函数，径向部分给出 Laguerre 多项式，并在归一化条件下推出

$$
E_n
= -\frac{\mu e^4}{2(4\pi\varepsilon_0)^2\hbar^2}\frac{1}{n^2}.
$$

再由能量守恒得到

$$
\frac{1}{\lambda}
=
R_H
\left(
\frac{1}{n_f^2} - \frac{1}{n_i^2}
\right),
$$

这就是从薛定谔方程走到氢原子光谱公式的完整主线。
