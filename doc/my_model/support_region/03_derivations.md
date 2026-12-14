# 03 · 理论推导

> 前提见 [`01_setup.md`](01_setup.md) 与 [`02_definitions.md`](02_definitions.md)。
> 每条命题都写了证明，或标明了引用。凡未标【推导】的均为【提案】/【待定】。
>
> 记号：$z_i:=\theta(x_i)$，$s_i:=p_I(z_i)$（$x_i\in L_I$），$n=|L_I|$；
> 核 $K$ 满足 $\int K=1$，$K(0)=\sup K$，带宽 $h$。

---

## 3.1 阈值就是覆盖率的参数化

### 命题 1（阈值 ⇔ 覆盖率）【推导】

设 $\tau_I=Q_{1-c_I}(\{s_i\}_{i\in L_I})$（无并列时），则

$$\frac{1}{n}\#\{i\in L_I:\ z_i\in P\}\;=\;c_I .$$

**证明** 由分位数的定义直接得到。∎

> 这说明「分位数阈值」这个方案里，**阈值与覆盖率是同一个量的两种写法**。

---

## 3.2 自匹配偏差：阈值必须用 LOO 密度

### 命题 2（in-sample 阈值偏紧）【推导】

记留一（leave-one-out）密度

$$p_I^{(-i)}(z):=\frac{1}{nh^d}\sum_{j\ne i}K\!\left(\frac{z-z_j}{h}\right).$$

则对每个 $i$

$$s_i \;=\; p_I^{(-i)}(z_i) \;+\; \frac{K(0)}{nh^d}.$$

记 $\Delta:=\dfrac{K(0)}{nh^d}$。它是**与 $i$ 无关的常数**，因此分位数整体平移：

$$\tau_I \;=\; Q_{1-c_I}\big(\{s_i\}\big)
\;=\; Q_{1-c_I}\big(\{s_i^{(-i)}\}\big)+\Delta .$$

而对**未标注**样本 $z$，$p_I(z)$ 没有自项。于是

$$\Pr_{z\sim\mu_I}\big[\,p_I(z)\ge\tau_I\,\big]
\;=\;\Pr\big[\,p_I(z)\ge Q_{1-c_I}(\{s_i^{(-i)}\})+\Delta\,\big]
\;<\; c_I .$$

**结论**：直接用 in-sample 分位数会**把支持域做小**。$n$ 越小（AL 早期）$\Delta$ 越大，偏差越严重。

**实践要求**：阈值应基于 **LOO 密度** $p_I^{(-i)}$ 计算。
（交接文档里写的「$\tau$ 取已标注样本密度分数的分位数」需按此修正。）

---

## 3.3 覆盖 ↔ 紧致 的基本矛盾

### 命题 3（全覆盖 ⇒ 阈值塌缩 ⇒ $P$ 膨胀）【推导】

**(i) 全覆盖的等价条件。**
要求全部标注样本落进 $P$，等价于

$$L_I\subseteq P \;\iff\; \tau_I\le s_{\min}:=\min_{i} s_i .$$

**(ii) 单调性。**
$P(\tau)=\{z:p_I(z)\ge\tau\}$ 关于 $\tau$ 递减：$\tau_1\le\tau_2\Rightarrow P(\tau_1)\supseteq P(\tau_2)$。
故 $V(P)\ge V\big(P(s_{\min})\big)$。

**(iii) 定量：孤立样本会放大 $P$。**
设 $L_I$ 中一个点（或一个很小的子簇）与其余点距离 $\gg h$，则它的 $s_i\approx K(0)/(nh^d)$，于是 $s_{\min}\approx K(0)/(nh^d)$。
取高斯核 $K(u)=e^{-\lVert u\rVert^2/2}/(2\pi)^{d/2}$。设其余 $n'$ 个点聚在一点附近，则在距该簇 $r$ 处

$$p_I(z)\;\approx\;\frac{n'}{n}\,\frac{K(0)}{h^{d}}\,e^{-r^2/(2h^2)}\;=\;\tau_I=\frac{K(0)}{nh^d}$$

两边约去 $K(0)/(nh^d)$，得 $n'e^{-r^2/(2h^2)}=1$，于是

$$\boxed{\;r\;\approx\;h\sqrt{2\ln n'}\;}$$

也就是说 **$P$ 会被撑到半径 $h\sqrt{2\ln n'}$ 的球**——它随簇内样本数 $n'$ 增大而无界增长。

**读法**：只要把 $\tau$ 压到"覆盖全部标注样本"的水平，支持域就会按 $\sqrt{\ln n}$ 的速度膨胀。
**"覆盖全部" 与 "紧致" 在纯密度阈值下不可兼得。**

**待定的三条出路**（均属【待定】，见 `06_open_questions.md` Q5）：

| 方案 | 做法 | 代价 |
|---|---|---|
| A | 放宽：允许 $\le\varepsilon$ 的标注样本落 Th，如实记录比例 | 与"全覆盖"的原始要求不符 |
| B | 换距离：$P=\{z:d_k(z,L_I)\le\tau\}$（k-NN 距离） | 偏离密度估计路线，但天然保证覆盖 |
| C | LOO 密度 + 最小值 | 缓解自匹配，**不根治**膨胀 |

---

## 3.4 $P\cap N$ 的判据

### 命题 4（交叠势的充要条件）【推导】

定义**交叠势**

$$\Phi(\tau_I,\tau_O):=\sup_{z\in Z}\ \min\!\left(\frac{p_I(z)}{\tau_I},\ \frac{p_O(z)}{\tau_O}\right).$$

则

$$\boxed{\;P\cap N\ne\varnothing\ \iff\ \Phi(\tau_I,\tau_O)\ge 1\;}$$

**证明**
$z\in P\cap N$
$\iff p_I(z)\ge\tau_I\ \wedge\ p_O(z)\ge\tau_O$
$\iff \min\big(p_I(z)/\tau_I,\ p_O(z)/\tau_O\big)\ge 1$。
对 $z$ 取上确界。∎

**推论 4.1（可计算的充分条件）**

$$\tau_I\tau_O\;>\;\sup_{z\in Z} p_I(z)\,p_O(z)\quad\Longrightarrow\quad P\cap N=\varnothing .$$

*证明* 若 $z\in P\cap N$，则 $p_I(z)p_O(z)\ge\tau_I\tau_O>\sup_z p_I p_O$，矛盾。∎

---

## 3.5 可行域是一条 Pareto 曲线

### 命题 5（给定 $\tau_O$ 时 $\tau_I$ 的严格下界）【推导】

$$\boxed{\;P\cap N=\varnothing\ \iff\ \tau_I\;>\;M(\tau_O):=\sup_{z\in N(\tau_O)}p_I(z)\;}$$

并且 $M(\tau_O)$ 关于 $\tau_O$ **单调不增**（$\tau_O\uparrow\Rightarrow N\downarrow$）。

**证明**
$P\cap N\ne\varnothing \iff \exists z\in N(\tau_O):p_I(z)\ge\tau_I \iff \tau_I\le M(\tau_O)$。∎

**读法**：这是一条 **coverage ↔ coverage** 的 Pareto 边界。
把命题 1 代入，给定覆盖率目标 $(c_I,c_O)$ 时可行阈值的必要条件是

$$Q_{1-c_I}\big(\{p_I^{(-i)}(z_i)\}\big)\;>\;M\!\Big(Q_{1-c_O}\big(\{p_O^{(-j)}(z_j)\}\big)\Big).$$

### 命题 6（固定 $\theta$ 可能无解 ⇒ 重建的根据）【推导】

若上式对给定 $(c_I,c_O)$ **不成立**，则不存在任何阈值组合能同时满足"覆盖率达标"与"$P\cap N=\varnothing$"。

**推论**：此时唯一的出路是改变 $\theta$ —— 重训投影头，使 $p_I,p_O$ 在特征空间上分开。
**这正是策略 2「重建」的数学根据**（见 [`04_healthiness.md`](04_healthiness.md) §4.4）。

---

## 3.6 支持域能逼近任务分布（渐近一致性）

### 命题 7（KDE 水平集的一致性）【引用 · 标准结果】

设 $z_1,\dots,z_n$ i.i.d. 于分布 $\mu$，密度 $p$；核 $K$ 满足标准条件。若

$$h_n\to 0,\qquad n h_n^{d}\to\infty,$$

则 $\lVert \hat p_n-p\rVert_{1}\to 0$（Devroye–Györfi）。

对水平集边界的连续点 $\tau$，有

$$\mu\big(\{\hat p_n\ge\tau\}\ \triangle\ \{p\ge\tau\}\big)\;\to\;0 .$$

**意义**：这正是【用户】「支持域的一等目标：尽可能接近、逼出任务分布」的渐近表达——
只要 $L_I$ 来自任务分布、带宽按 $h_n\to0,\,nh_n^d\to\infty$ 收缩，**$P$ 收敛到任务分布的水平集**。
（注意这不保证有限 $n$ 下的行为，也不自动满足 $P\cap N=\varnothing$。）

---

## 3.7 阈域 $Th$ 必须被探索

### 命题 8（不查 $Th$ ⇒ 该类永远发现不了）【推导】

设 $Q_t$ 为第 $t$ 轮的查询集，$L_{t+1}=L_t\cup Q_t$，$P_t,N_t$ 只由 $L_t$ 构成。
若某任务相关类的所有样本恒满足 $\theta(D_t)\subseteq Th_t$（$\forall t$），且每轮
$Q_t\subseteq\theta^{-1}(P_t\cup N_t)$，则该类**永远不会被查询到**。

**证明** 该类样本从不进入 $Q_t$ ⇒ $L$ 中永远没有它的样本 ⇒ $P_t,N_t$ 的构建中
没有任何该类的密度贡献 ⇒ $Th_t$ 不会因它而缩小。∎

**推论**：只从 $P\cup N$ 查询是**封闭的**——它无法发现新类。
必须有对 $Th$ 的探索预算。【用户】原话：

> 肯定会考虑到对 Th 保留一些随机探索的预算，尽管设计上我想对于映射后落入 Th 的样本
> 肯定是要更后面考虑的。

### 命题 9（探索预算的充分条件）【推导】

设每轮以概率 $\epsilon_t$ 从 $Th_t$ 中均匀抽取一个样本查询。对任意 $D\subseteq U$，

$$\Pr\big[\text{前 }T\text{ 轮都未抽到 }D\big]
\;\le\;\prod_{t=1}^{T}\left(1-\epsilon_t\,\frac{|D\cap Th_t|}{|Th_t|}\right).$$

若 $\sum_t\epsilon_t=\infty$ 且每轮的命中率有下界（例如 $|D\cap Th_t|/|Th_t|$ 不趋于 0），
则上式 $\to 0$。

**推论**：
- **任何可求和的探索预算**（$\sum_t\epsilon_t<\infty$）都可能永远漏掉某一类；
- 只有 $\sum_t\epsilon_t=\infty$（如 $\epsilon_t\propto 1/t$、$1/\sqrt t$）才能保证"最终发现"。
  这与 $\varepsilon$-greedy 的经典论证同构。

---

## 3.8 方向性补正（「触手怪」）

【用户 · 2026-12-03】

> 假设 InD 簇是一个朝多方向延申的形如触手怪的样子，如果某个方向上几乎不怎么延申，
> 那么这部分的正支持域计算就会获得补正，可能在这个样本欠缺的方向上支持域边界离边界
> 内样本点的距离会更远，而比较饱和的方向边界离边界内样本就会更近。

把它写成一个**单调性要求**：设 $m_i(u)$ 为样本 $z_i$ 沿方向 $u$ 到边界的余量，
$\rho_i(u)$ 为该方向的局部样本密度（以 $u$ 为轴的锥内标注点数／核质量），则要求

$$\rho_i(u)\downarrow\ \Longrightarrow\ m_i(u)\uparrow .$$

### 提案 A（自适应带宽 KDE）【提案】

$$\hat p_I(z)=\frac1n\sum_{i=1}^n h_i^{-d}\,K\!\left(\frac{z-z_i}{h_i}\right),
\qquad h_i=\alpha\,\delta_k(z_i),$$

$\delta_k$ 为到第 $k$ 近邻的距离。此时样本 $i$ 附近水平集半径为

$$r_i=h_i\,\kappa\!\big(\tau n h_i^{d}\big),\qquad \kappa\,(\cdot)=K^{-1}(\cdot),$$

$h_i$ 越大（越稀疏）$r_i$ 越大 ⇒ **稀疏处边界离样本更远**，符合要求。

### 备注（不要用错）【推导】

若改用样本协方差的 Mahalanobis 椭圆

$$z^\top\Sigma^{-1}z\le r^2 ,$$

则**方差大的方向半轴更长**（半轴 $=r\sqrt{\lambda_i}$），这与用户的「补正」方向**相反**
（见 `06_open_questions.md` Q7）。实现时注意不要选错。

> 以上是【提案】，用户的原始要求是定性的；把它形式化为此式只是一种候选。

---

## 3.9 小结：哪些是该框架的核心论断

| 论断 | 出处 | 状态 |
|---|---|---|
| 支持域由 $\theta$ 与 $L$ 决定，与分类器无关 | 用户 | 【定义】 |
| 阈值 = 覆盖率；须用 LOO | 命题 1、2 | 【推导】 |
| 全覆盖 ⇒ 阈值塌缩 ⇒ $P$ 膨胀 $O(\sqrt{\ln n})$ | 命题 3 | 【推导】 |
| $P\cap N=\varnothing \iff \Phi<1$；$\tau_I>M(\tau_O)$ | 命题 4、5 | 【推导】 |
| 固定 $\theta$ 可能无解 ⇒ 需要重建 | 命题 6 | 【推导】 |
| $P$ 渐近逼近任务分布的水平集 | 命题 7 | 标准结果 |
| 不探索 $Th$ ⇒ 新类永远发现不了 | 命题 8 | 【推导】 |
| 探索预算需 $\sum\epsilon_t=\infty$ | 命题 9 | 【推导】 |
| 稀疏方向余量应更大 | 用户 | 【定义】 |
| 自适应带宽可实现方向补正 | 提案 A | 【提案】 |
