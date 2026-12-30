# C｜从两张已知牌推断剩余六张

**我的建议是，学习一个具有固定基数约束的无序集合分布，将组牌规律和实战出牌提供的证据分开建模。**

第一阶段甚至不需要运行 PPO，也不需要模拟器。仅用现有的 900 套牌，就可以验证最核心的假设。第二阶段复用旧轨迹，判断对局历史能提供多少额外信息。最后才验证这些信息能否转化为实际胜率。

我认为这里最值得研究的三个问题是：

1. 仅靠卡牌之间的统计关联，能否预测从未见过的组合？
2. 已知双方交战过程后，能否进一步缩小对手卡组的可能范围？
3. 即使能准确预测，显式提供这种信念，能否让 PPO 更快学会利用它？

三者必须分别验证。尤其是第三个，前两个成立也不能保证它成立。

------

## 一、究竟在推断什么

### 1.1 先理解现有数据意味着什么

根据你提供的数据：

| 卡组池   | 随机亮两张后唯一确定整套的比例 |
| -------- | ------------------------------ |
| Classic6 | 89.88%                         |
| 80 套    | 39.20%                         |
| 900 套   | 4.63%                          |

这意味着 Classic6 上表现非常好的记牌网络，完全可能只学会了识别六个类别。

扩大到 900 套以后，整套识别和逐张预测之间就出现了本质区别。

假设有 20 套卡组都包含已经亮出的两张牌，其中 18 套都有建筑，但是这 18 套又各不相同。

此时模型可能无法准确猜出整套牌，却可以正确给出：

\[ P(\text{有建筑}\mid\text{已亮两张})=90\% \]

这已经可能具有很高的决策价值。

因此，我不会把整套牌 Top-1 准确率作为主要研究目标。

### 1.2 对手隐藏状态的生成过程

设：

| 变量    | 含义                       | 时间特性           |
| ------- | -------------------------- | ------------------ |
| \(D\)   | 对手完整的八张基础卡       | 整局固定           |
| \(K_t\) | 对手当前四张手牌           | 随轮转变化         |
| \(Q_t\) | 对手后续抽牌顺序           | 随出牌变化         |
| \(L_t\) | 对手圣水                   | 恢复与消耗         |
| \(C_t\) | 已提交、尚未执行的指令     | 随延迟变化         |
| \(Z\)   | 对手的出牌策略及其内部记忆 | 可能跨训练阶段变化 |
| \(G\)   | 生成卡组的分布             | 可能随组牌网络变化 |

一个合理的生成假设是：

\[ D\sim P_G(D) \]\[ (K_0,Q_0)\sim P_{\mathrm{init}}(\cdot\mid D) \]\[ A_t^{opp}\sim \pi_Z(\cdot\mid H_t^{opp}) \]\[ S_{t+1}\sim P_{\mathrm{env}}(\cdot\mid S_t,C_t^{self},C_t^{opp}) \]

这里的初始抽牌分布和轮转过程应遵循真实环境规则，无需添加任何战术假设。

对于我方，在提交时刻 \(t\)，可用信息只有：

\[ H_t= \left( O_{\le t-5}^{pub}, A_{<t}^{self,intent} \right) \]

时间单位为 tick。

理想信念是：

\[ b_t=P(D,K_t,Q_t,L_t,C_t,Z\mid H_t) \]

但第一版只解决其中最稳定、监督最清晰的部分：

\[ \boxed{b_t^D=P(D\mid H_t)} \]

### 1.3 带了某张牌和现在能打出某张牌，是不同的问题

例如，我们可能得到以下假想结果。

| 推断目标             | 假想概率 |
| -------------------- | -------- |
| 对手带建筑           | 80%      |
| 建筑当前在手中       | 37%      |
| 建筑在手且资源足够   | 21%      |
| 对手下一拍会提交建筑 | 5%       |

最后一项还受到对手策略的影响。

如果直接监督网络预测对手下一张会出的牌，网络就会同时学习卡组构成、轮转、资源限制和对手战术。这些因素的稳定性差异很大。

因此，我会将完整卡组信念作为独立目标。手牌、轮转、圣水可以后续逐项加入，分别消融。

### 1.4 “对手没有出牌”究竟提供了什么信息

假设我方发起了一次进攻，对方没有使用建筑。

至少存在以下可能：

- 对方根本没有携带建筑。
- 携带了，但是建筑还在抽牌队列中。
- 建筑在手，圣水不足。
- 建筑可用，对手决定保留。
- 对手已经提交建筑，尚未执行。
- 建筑已经执行，但尚未进入我方可见画面。
- 出现了可见事件，但观测编码器没有正确识别。

其中，**只有第一种情况意味着卡组里面没有建筑。**

特别是本项目中，一条刚提交的指令，正常情况下最早需要经过：

\[ 20+5=25\text{ tick}=1.25\text{ s} \]

才能通过其执行产生的公开画面被观察到。具体还取决于执行与观测的边界顺序，以及该动作是否立即产生可见效果。

定义 \(N\) 为某段时间内没有观察到建筑事件，\(B\) 为对手带建筑，则：

\[ \frac{P(B\mid H,N)}{P(\neg B\mid H,N)} = \frac{P(B\mid H)}{P(\neg B\mid H)} \frac{P(N\mid B,H)} {P(N\mid \neg B,H)} \]

举一个纯数学示例。

假设原本有建筑的概率为 80%，带建筑的对手在该情景下有 70% 的概率仍然不会表现出建筑事件，不带建筑则必然没有建筑事件。

那么：

\[ P(B\mid H,N) = \frac{0.8\times0.7} {0.8\times0.7+0.2} \approx73.7\% \]

一次没有观察到建筑，只使概率从 80% 降到了 73.7%。

而且这里的 70% 会随对手策略变化。这个概率应该从训练数据中学习，不能由研究员手写。

### 1.5 哪些量可以辨识

在训练期具有完整卡组标签的前提下，可以学习训练分布支持范围内的：

\[ P(i\in D\mid H_t) \]

以及牌与牌之间的条件联合分布。

但是，模型无权凭公开历史确定以下信息：

- 两套产生完全相同公开历史的卡组，究竟是哪一套。
- 某段静默究竟来自资源不足、主动等待还是指令延迟。
- 尚未产生可见效果的对手指令。
- 一个从未接触过的新组牌网络采用了什么隐藏分布。

尤其是最后一点，它决定了后面的分布反转实验应该怎么设计。

------

# 二、模型设计

## 2.1 三类方案的比较

| 方案                 | 优点                                 | 局限                             | 我的定位       |
| -------------------- | ------------------------------------ | -------------------------------- | -------------- |
| 124 维独立 Sigmoid   | 极便宜，监督直接，能够预测未见组合   | 不保证恰好八张，难以表示联合事件 | 必做基线       |
| 无序集合概率模型     | 能保证数量、无重复，可以计算联合概率 | 训练与推理稍复杂                 | 推荐主方案     |
| 有限卡组库贝叶斯后验 | 已知封闭牌库且生成假设正确时非常强   | 库外卡组概率为零，依赖牌库维护   | 封闭池参考基准 |

### 牌级边际实际上已经是非常强的方案

最简单的做法是输出：

\[ p_i=\sigma(f_\theta(H_t)_i) \]

监督标签：

\[ y_i=\mathbf 1[i\in D] \]

只对未暴露的卡计算 BCE。

这种设计完全有能力学出冰法与建筑之间的关联，因为每张卡的 logit 都可以是整个已知集合的函数。

它的主要问题在于，边际概率没有唯一确定联合分布。

例如，假设有两张建筑 A、B：

\[ P(A)=P(B)=0.5 \]

可能是：

- 每套恰好带其中一张，建筑存在概率 100%。
- 一半卡组同时携带两张，另一半都不带，建筑存在概率 50%。

两种情况的牌级边际完全相同。

这也是我愿意额外测试集合模型的原因。

### 有限库贝叶斯后验

均匀随机揭两张时，设已知集合为 \(E\)，牌库为 \(\mathcal D\)，则：

\[ P(D\mid E)= \frac{ P_G(D)\mathbf 1[E\subseteq D] }{ \sum_{D'\in\mathcal D} P_G(D')\mathbf 1[E\subseteq D'] } \]

均匀抽取整套时，所有符合条件的卡组等概率。

这个基准在封闭牌库、随机揭牌协议下具有非常明确的意义。

实战则需要额外考虑牌被选择出来的概率：

\[ P(D\mid H_t)\propto P_G(D)P(H_t\mid D) \]

仅仅筛选包含已知两张牌的卡组，会遗漏出牌顺序、时间、局面和静默提供的证据。

更重要的是，未来由网络自由组牌时，固定牌库不能作为最终模型的支持集。

------

## 2.2 推荐方案：固定基数集合分布

定义：

- 全部基础卡集合 \(\mathcal C\)，大小为 124。
- 已经通过公开信息确认的对手卡集合 \(E\)。
- 尚未确认的候选集合 \(U=\mathcal C\setminus E\)。
- 真实剩余卡集合 \(R=D\setminus E\)。
- 剩余数量 \(k=8-|E|\)。

当已亮出两张时：

\[ |U|=122,\qquad k=6 \]

需要预测的是：

\[ q_\theta(R\mid H_t),\quad R\subseteq U,\quad |R|=6 \]

候选集合总数为：

\[ \binom{122}{6}=4,042,116,078 \]

约 40 亿种。

好消息是，这个问题完全不需要枚举 40 亿种组合。

### 第一步，最简单的固定数量模型

网络为每张未暴露牌输出一个 logit：

\[ \ell_i=f_\theta(H_t)_i \]

令 \(w_i=\exp(\ell_i)\)，定义：

\[ \boxed{ q(R\mid H_t)= \frac{\prod_{i\in R}w_i} {\displaystyle \sum_{\substack{S\subseteq U\\|S|=k}} \prod_{j\in S}w_j} } \]

这相当于条件 Bernoulli 分布，或者称为 \(n\)-choose-\(k\) 模型。

它天然保证：

- 不重复选牌。
- 已经暴露的牌不会再次占用剩余名额。
- 恰好选择 \(k\) 张。
- 任意未见过的合法组合都能具有正概率。
- 无需指定一个人为的卡牌排列顺序。

这一数学形式及其动态规划推理方法可以参见 Swersky 等人的原文 [Probabilistic n-Choose-k Models for Classification and Ranking](https://www.cs.toronto.edu/~zemel/documents/pnck.pdf?utm_source=chatgpt.com)，第 2 节给出了分布、最大似然和推理算法。[cs.toronto.edu](https://www.cs.toronto.edu/~zemel/documents/pnck.pdf?utm_source=chatgpt.com)

### 第二步，精确计算归一化常数

记：

\[ Z_k(U;w)= \sum_{\substack{S\subseteq U\\|S|=k}} \prod_{i\in S}w_i \]

这是一个初等对称多项式，可以动态规划计算。

```
z = [1, 0, ..., 0]  # 长度 k+1

for i in unknown_cards:
    for j in range(k, 0, -1):
        z[j] = z[j] + w[i] * z[j-1]

return z[k]
```

复杂度：

\[ O(|U|k) \]

亮两张时，每个样本仅需约 \(122\times6=732\) 个递推位置。

实际 PyTorch 实现建议使用 FP32、log 域和 `logaddexp`，避免数值溢出。GPU 上还需要避免大量 Python 循环触发的小 kernel，实际吞吐必须测量。

训练损失直接使用集合负对数似然：

\[ \mathcal L_{\mathrm{set}}= \log Z_k(U;w) -\sum_{i\in R}\ell_i \]

其中有一个非常漂亮的性质：

\[ \frac{\partial\mathcal L_{\mathrm{set}}} {\partial\ell_i} = P(i\in R\mid H_t)-y_i \]

它和普通分类交叉熵的梯度形式非常接近。

每张未暴露牌的边际概率为：

\[ p_i= \frac{w_iZ_{k-1}(U\setminus\{i\};w)} {Z_k(U;w)} \]

并且严格满足：

\[ \boxed{\sum_{i\in U}p_i=k} \]

可以通过前后缀动态规划一次性求出全部边际。

------

## 2.3 单个集合分布还有一个问题

这是我认为值得提前考虑的地方。

当已知信息固定以后，上述单分量分布中的未知牌主要通过名额竞争产生依赖，无法充分表达某些强烈的正向搭配关系。

举一个抽象例子。

已知两张牌以后，实际可能存在两种组合：

\[ 50\%:\{A,B,C,D,E,F\} \]\[ 50\%:\{G,H,I,J,K,L\} \]

单个分布很容易给这十二张牌都分配较高概率，却也给两组之间随意混搭的组合分配过多概率。

因此，我会准备一个自然的升级版本。

### 混合固定基数集合模型

\[ q(R\mid H_t)= \sum_{m=1}^{M} \alpha_m(H_t) \frac{\prod_{i\in R}w_{mi}(H_t)} {Z_k(U;w_m)} \]

建议先比较：

\[ M\in\{1,4,8\} \]

每个分量可以自行学习一种搭配模式，无需人工指定流派，也不要求分量对应真实的人类卡组分类。

这是一个待验证的设计假设。900 套牌的数据规模有限，混合分量完全可能过拟合，因此只有联合预测和校准收益足够时才保留。

------

## 2.4 将组牌先验和实战证据拆开

这是我最希望在项目中保留的结构。

对未来不断变化的组牌网络来说，组牌分布和出牌策略是两种不同的非平稳性。

我建议采用下面的结构。

\#chatgpt-mermaid-_r_31c_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;fill:rgb(252, 252, 252);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_31c_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_31c_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_31c_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_31c_ .error-text{fill:rgb(252, 252, 252);stroke:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_31c_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_31c_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_31c_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_31c_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_31c_ .marker{fill:rgba(253, 253, 253, 0.4980392156862745);stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_31c_ .marker.cross{stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_31c_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;}#chatgpt-mermaid-_r_31c_ p{margin:0;}#chatgpt-mermaid-_r_31c_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .cluster-label text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .cluster-label span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_31c_ .label text,#chatgpt-mermaid-_r_31c_ span{fill:rgb(252, 252, 252);color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .node rect,#chatgpt-mermaid-_r_31c_ .node circle,#chatgpt-mermaid-_r_31c_ .node ellipse,#chatgpt-mermaid-_r_31c_ .node polygon,#chatgpt-mermaid-_r_31c_ .node path{fill:rgb(0, 26, 51);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .rough-node .label text,#chatgpt-mermaid-_r_31c_ .node .label text,#chatgpt-mermaid-_r_31c_ .image-shape .label,#chatgpt-mermaid-_r_31c_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_31c_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .rough-node .label,#chatgpt-mermaid-_r_31c_ .node .label,#chatgpt-mermaid-_r_31c_ .image-shape .label,#chatgpt-mermaid-_r_31c_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_31c_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_31c_ .root .anchor path{fill:rgba(253, 253, 253, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_31c_ .arrowheadPath{fill:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_31c_ .edgePath .path{stroke:rgba(253, 253, 253, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .flowchart-link{stroke:rgba(253, 253, 253, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_31c_ .edgeLabel{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_31c_ .edgeLabel p{background-color:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_31c_ .edgeLabel rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_31c_ .labelBkg{background-color:rgba(17, 17, 17, 0.5);}#chatgpt-mermaid-_r_31c_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(252, 252, 252, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .cluster text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ .cluster span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(252, 252, 252, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_31c_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_31c_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_31c_ .icon-shape,#chatgpt-mermaid-_r_31c_ .image-shape{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_31c_ .icon-shape p,#chatgpt-mermaid-_r_31c_ .image-shape p{background-color:rgba(17, 17, 17, 1);padding:2px;}#chatgpt-mermaid-_r_31c_ .icon-shape .label rect,#chatgpt-mermaid-_r_31c_ .image-shape .label rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_31c_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_31c_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_31c_ .node .neo-node{stroke:rgb(100, 164, 224);}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_31c_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_31c_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_31c_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_31c_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_31c_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node .neo-line path{stroke:rgb(100, 164, 224);filter:none;}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_31c_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_31c_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_31c_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_31c_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_31c_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_31c_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_31c_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_31c_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_31c_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_31c_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_31c_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .node rect,#chatgpt-mermaid-_r_31c_ .node circle,#chatgpt-mermaid-_r_31c_ .node ellipse,#chatgpt-mermaid-_r_31c_ .node polygon,#chatgpt-mermaid-_r_31c_ .node path{fill:rgb(0, 26, 51);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_31c_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_31c_ .mermaid-decision .label-container{fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_31c_ .edgePaths .flowchart-link{stroke:rgba(253, 253, 253, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_31c_ .marker{fill:rgba(253, 253, 253, 0.498);stroke:rgba(253, 253, 253, 0.498);}#chatgpt-mermaid-_r_31c_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}训练期完整卡组样本学习组牌先验 Pφ(D)公开画面与己方点击历史冻结的循环编码器实战证据修正 Δ已确认暴露牌集合固定数量集合后验未暴露牌边际概率联合事件概率策略网络

### 模块 A：组牌先验

首先直接用完整卡组学习：

\[ P_\phi(D)= \sum_{m=1}^{M} \pi_m \frac{\prod_{i\in D}w_{mi}} {Z_8(\mathcal C;w_m)} \]

训练损失：

\[ \mathcal L_{\mathrm{prior}} =-\log P_\phi(D) \]

举例取 \(M=8\)，参数只有：

- 卡牌 logits，形状 `[8,124]`。
- 混合权重 logits，形状 `[8]`。

一共 1000 个标量参数。

各分量之间可以学习不同的牌组构成偏好。单个无条件分量主要只能表达卡牌流行度和名额竞争，因此这里需要测试多个分量。

随机揭牌时，只需对这个分布施加 \(E\subseteq D\) 的条件，即可得到剩余卡组的预测。

### 模块 B：实战证据

冻结原来的 PPO Actor 编码器，通过完整公开前缀重建循环状态。

以下是一个示例维度，假设原 GRU 隐状态为 160 维：

| 张量                           | 维度      |
| ------------------------------ | --------- |
| 冻结 GRU 输出                  | `[B,160]` |
| 已确认暴露牌 Multi-hot         | `[B,124]` |
| 当前时间、距上次确认事件的时间 | `[B,2]`   |
| 拼接特征                       | `[B,286]` |
| MLP 隐层                       | `[B,64]`  |
| 实战修正 logits                | `[B,124]` |

```
h = frozen_actor_history.detach()

x = torch.cat([
    h, exposed_mask, time_features
], dim=-1)

delta = Linear64To124(
    SiLU(Linear286To64(x))
)
```

最后一层初始化为零。

定义实战后验：

\[ \boxed{ q_{\phi,\psi}(D\mid H_t) \propto \mathbf 1[E\subseteq D]\, P_\phi(D) \exp\left( \sum_{i\in D\setminus E}\Delta_i(H_t) \right) } \]

直观理解：

- 组牌先验告诉网络，通常哪些卡会一起出现。
- 实战证据告诉网络，在已经发生的对局中，哪些隐藏卡的可能性应该上调或下调。
- 当 \(\Delta=0\) 时，自然退化为只根据组牌规律和已知牌推断。

这个形式仍然可以精确计算。

令：

\[ c_m= \frac{\pi_m\prod_{i\in E}w_{mi}} {Z_8(\mathcal C;w_m)} \]\[ v_{mi}=w_{mi}\exp(\Delta_i) \]

那么：

\[ q(R\mid H_t)= \frac{ \sum_m c_m\prod_{i\in R}v_{mi} }{ \sum_m c_m Z_k(U;v_m) } \]

整个损失依然是：

\[ \mathcal L_{\mathrm{live}}=-\log q(R_{\mathrm{true}}\mid H_t) \]

我用一个小规模集合的完全枚举核对了这里的归一化、边际和联合事件公式，数值一致。这个检查只验证数学实现，没有使用你们的训练数据。

需要强调，\(\Delta\) 是学习出来的判别式修正，不能声称它已经唯一分离出了真实对手策略似然。

------

## 2.5 如何处理漏检和隐藏牌

我会严格区分三个集合：

\[ E_{\mathrm{pub}},\quad E_{\mathrm{detect}},\quad D \]

分别代表：

- 从截至当前延迟画面的公开历史中能够确认的基础卡。
- 模型实际检测并记录到的卡。
- 对手真实完整卡组。

工程原则如下。

| 情况                         | 处理                       |
| ---------------------------- | -------------------------- |
| 公开画面明确确认某张基础卡   | 加入已知集合，硬约束       |
| 再次看到同一张卡             | 更新时序证据，不重复计数   |
| 疑似卡牌、来源不明确         | 作为软证据                 |
| 召唤物、复制效果             | 无法确认原始牌时不做硬约束 |
| 漏检一张已经打出的牌         | 保持未知，不能标记为不存在 |
| 整局从未使用某张牌           | 仍依据真实完整卡组标签监督 |
| 对手已经提交但尚未公开的指令 | 不得进入已知集合           |

最关键的一条是，**不能用模拟器内部的成功出牌日志直接构建 Actor 的已知牌掩码。**

否则信念模型会悄悄获得更准确的事件时间、隐藏指令结果等特权信息。

如果没有完整卡组标签，也不能把整局没有看到的牌全部当作负样本。那样训练出来的是卡牌被展示的概率，会系统性低估很少使用的牌。

------

## 2.6 面对不断变化的组牌网络

假设旧组牌分布为 \(P_0(D)\)，新分布为 \(P_1(D)\)。

如果出牌行为条件分布保持不变，则：

\[ P_1(D\mid H) \propto P_0(D\mid H) \frac{P_1(D)}{P_0(D)} \]

这说明，在支持集重叠、行为机制稳定的条件下，更新组牌先验就可能完成相当一部分适应。

所以我会优先尝试：

1. 用近期训练期生成的完整卡组更新 \(P_\phi(D)\)。
2. 冻结实战修正网络和 Actor。
3. 检查新分布上的校准。
4. 如果仍然失效，再单独更新实战修正网络。

正式评测时固定已经学到的参数，不使用当前测试对局的隐藏卡组进行更新。

如果组牌网络和出牌网络共同变化，则上面的似然稳定假设可能失效。这个问题需要通过时间外测试判断。

------

# 三、最小离线实验

这是整个方案中我会最先做的部分。

## 3.1 实验 A：只用 900 套牌

完全不需要游戏轨迹。

每套牌枚举全部两张揭示组合：

\[ \binom82=28 \]

总共：

\[ 900\times28=25,200 \]

个条件预测样本。

注意，统计意义上仍然只有 900 套原始卡组，不能把 25,200 当成独立样本数量。

### 数据切分

必须先切卡组，再产生揭牌样本。

| 切分           | 测试目的                         |
| -------------- | -------------------------------- |
| 封闭池随机揭牌 | 验证公式和实现                   |
| 完整卡组留出   | 判断能否迁移到没有见过的八张组合 |
| 相近组合留出   | 判断是否只记住了差一张牌的邻居   |
| 时间外留出     | 判断能否适应新的组牌网络         |

具体建议：

- 按基础卡 ID 排序，规范化完整的八张集合。
- 相同基础集合的所有变体必须进入同一分区。
- 在严格测试中，要求测试卡组与任意训练卡组的最大交集不超过 6 张。
- 额外报告最大交集不超过 5 张的结果。
- 如果相邻卡组形成巨大连通分量，可先选测试组，再剔除跨边界的近邻训练组。
- 单独报告训练集中从未出现过的基础卡数量。

最后一点很重要。迁移到未见组合与迁移到从未见过的新卡，是两个不同难度的问题。纯 ID 嵌入没有可靠依据推断全新卡的搭配偏好。

### 必做的强基准

| 编号 | 模型                             | 检验的能力     |
| ---- | -------------------------------- | -------------- |
| B0   | 所有未知牌统一为 \(6/122\)       | 完全无信息     |
| B1   | 训练集全局卡牌频率，固定剩余数量 | 卡牌流行度     |
| B2   | 平滑的两两共现统计               | 简单搭配规律   |
| B3   | 已知集合输入 MLP，124 维 BCE     | 非线性牌级预测 |
| B4   | 训练牌库近邻平滑分布             | 相似卡组迁移   |
| B5   | 固定基数集合模型                 | 无放回数量约束 |
| B6   | 混合固定基数集合模型             | 联合搭配关系   |
| Ref  | 完整已知牌库后验                 | 封闭池参考     |

其中我尤其建议认真做 B4，避免神经网络只是击败过弱的基线。

可以定义：

\[ P_{\mathrm{kernel}}(D) \propto \sum_{T\in\mathcal D_{\mathrm{train}}} \exp(\lambda |D\cap T|) \]

再对已经揭示的牌进行条件化。

这个模型对与训练卡组相似的组合赋予更高概率，又为从未出现过的组合保留了概率质量。每个训练卡组对应一个固定基数分量，因此可以用前面的动态规划精确计算。

\(\lambda\) 只在验证集上调节。

如果一个复杂神经网络无法击败这个平滑近邻基准，就没有充分理由将其接入 PPO。

------

## 3.2 实验 B：冻结原始 Actor，复用真实轨迹

这个实验用来回答：

> 知道对手亮出了哪些牌以后，真实对局过程还能额外告诉我们多少信息？

每局取第二张不同基础卡首次公开后，我方能够进行决策的第一拍。

记录：

\[ (H_t,E_t,D_{\mathrm{true}}) \]

额外可以测试该时刻之后 1 秒、2 秒仍然只有两张已知牌的样本，用来观察静默提供的信息。不同时间点分开报告，避免混淆幸存样本的选择效应。

对比以下模型：

| 模型 | 输入                             |
| ---- | -------------------------------- |
| A    | 只使用随机揭牌学习的先验         |
| B    | 用真实轨迹训练，只输入已知牌集合 |
| C    | B + 两张牌的出现顺序和时间       |
| D    | B + 冻结 Actor 的循环隐藏状态    |
| E    | B + 单独的小型公开事件 GRU       |

其中最关键的是 **B 与 D 的比较**。

A 与 B 的差异包含真实出牌选择造成的分布偏移。B 与 D 的差异才更接近实战历史所提供的额外预测价值。

如果 D 不好、E 好，说明可能是当前 Actor 没有保留这些信息。

如果 D 和 E 都没有明显击败 B，现阶段就应优先使用便宜的集合条件预测器。

有一个现实限制需要提前说明：如果现有旧轨迹全部来自 Classic6，它们只能验证公开事件提取、时序表示和探针流程，无法证明 900 套牌上的迁移。此时应先冻结现有可兼容全卡池的策略采集短批轨迹，无需马上重训完整 PPO。

------

## 3.3 只评未暴露牌

亮出两张以后，评分范围严格限定为其余 122 张候选牌。

真实标签中：

- 6 个正样本。
- 116 个负样本。

一个全部预测为不存在的分类器，准确率已经达到：

\[ \frac{116}{122}=95.08\% \]

因此普通准确率完全不适合作为主指标。

我会使用以下指标。

### 第一主指标：未暴露牌边际 Log Loss

\[ L_{\mathrm{card}}= -\frac1{|U|} \sum_{i\in U} \left[ y_i\log p_i+ (1-y_i)\log(1-p_i) \right] \]

所有模型都能比较。

### 第二主指标：Brier Score

\[ L_{\mathrm{Brier}}= \frac1{|U|}\sum_{i\in U}(p_i-y_i)^2 \]

配合可靠性图，例如模型预测概率在 60% 至 70% 的卡，实际出现频率是否接近其平均预测概率。

还应按卡牌流行度和预测概率区间分层报告，防止大量低概率负例掩盖重要错误。

### 第三指标：真实剩余集合 NLL

对于能输出完整集合分布的模型：

\[ L_{\mathrm{joint}}=-\log q(R_{\mathrm{true}}\mid H_t) \]

均匀无放回基准的精确损失为：

\[ \log\binom{122}{6}\approx22.12 \]

单位为 nats。

这个指标能够检验模型有没有真正学到剩余牌之间的联合关系。

### 其他诊断指标

- Recall@6，预测概率最高的六张里面实际猜中了几张。
- 数量误差 \(\left|\sum p_i-6\right|\)。
- 建筑等联合事件的 Log Loss 和 Brier。
- 对完整卡组、对手策略版本、揭牌时间、公开事件漏检率的分层表现。

置信区间按完整卡组或相近卡组家族进行配对 bootstrap，真实轨迹额外考虑同局重复采样。

漏检压力测试中，已经通过公开画面亮出、但检测器没有识别的牌，需要单独评分，不能将重新识别这些牌所获得的收益算作剩余隐藏牌推断能力。

------

# 四、冰法与建筑：一个非常有价值的检验

## 4.1 你给的数据实际上能推出什么

设 \(I\) 为携带冰法，\(B\) 为携带至少一张建筑。

根据现有计数：

|        | 有建筑 | 无建筑 | 合计 |
| ------ | ------ | ------ | ---- |
| 有冰法 | 44     | 14     | 58   |
| 无冰法 | 513    | 329    | 842  |
| 合计   | 557    | 343    | 900  |

因此：

\[ P(B)=61.89\% \]\[ P(B\mid I)=75.86\% \]\[ P(B\mid\neg I)=60.93\% \]

所以冰法和建筑在目前的卡组池中确实存在正向统计关联。

但这里有一个很容易忽略的问题。

**均匀揭示冰法和另一张非建筑后，正确概率已经不是 75.86%。**

设一套含冰法的卡组具有 \(b_D\) 张建筑。

那么，在已揭示冰法的条件下，第二张是非建筑的可能选择共有：

\[ 7-b_D \]

因此：

\[ P(B\mid\text{随机揭冰法和非建筑}) = \frac{ \sum_{D:I,B}(7-b_D) }{ \sum_{D:I}(7-b_D) } \]

已知 44 套带建筑的冰法卡组至少有一张建筑，因此：

\[ P(B\mid\text{冰法和随机非建筑}) \le \frac{44\times6} {44\times6+14\times7} \]\[ \boxed{\le72.93\%} \]

如果已知第二张非建筑具体是哪一张，概率还会继续变化。

真实出牌又多了一层行为选择偏差。

这正说明训练和评测时必须区分：

- 携带冰法。
- 随机揭示冰法。
- 随机揭示冰法和另一张非建筑。
- 实战中首先打出冰法和某张非建筑。

它们对应不同的条件分布。

## 4.2 如何从模型中得到建筑概率

设全部建筑卡的集合为 \(\mathcal B\)，并且已知牌中尚未出现建筑。

对于单分量模型：

\[ \boxed{ P(\text{至少有一张建筑}\mid H) = 1-\frac{ Z_k(U\setminus\mathcal B;w) }{ Z_k(U;w) } } \]

混合模型同样可以通过限制归一化集合进行计算。

这里没有给模型任何“冰法应该搭配建筑”的规则。

建筑类型只由研究员在离线诊断时用于汇总概率。模型始终通过基础卡集合监督自行学习搭配。

也不要直接将所有建筑的边际概率相加。那个结果对应的是建筑数量的期望。

------

## 4.3 关联反转实验

这个实验我认为非常重要，因为它可以区分学到了统计规律和形成了僵化偏见。

构造一个新的组牌分布，通过重采样或重要性加权改变四类卡组的比例。

例如，下面是人为设计的目标权重：

|                 | 原分布权重 | 反转分布权重 |
| --------------- | ---------- | ------------ |
| 冰法 + 建筑     | 44         | 23           |
| 冰法 + 无建筑   | 14         | 35           |
| 无冰法 + 建筑   | 513        | 534          |
| 无冰法 + 无建筑 | 329        | 308          |

它保持了两个边际分布：

\[ P(I)=58/900 \]\[ P(B)=557/900 \]

但是：

\[ P_{\mathrm{new}}(B\mid I)=39.66\% \]\[ P_{\mathrm{new}}(B\mid\neg I)=63.42\% \]

关联彻底反转。

这些数字代表实验目标权重，不代表已经有这么多独立的新卡组。

### 分成三个测试阶段

| 阶段 | 允许变化的部分     | 检验目的                       |
| ---- | ------------------ | ------------------------------ |
| R0   | 全部冻结           | 原有偏见在反转后的损害         |
| R1   | 仅更新组牌先验     | 能否低成本适应新分布           |
| R2   | 再更新实战修正网络 | 判断出牌选择机制是否也需要适应 |

具体评分时，对相同公开揭牌组合分别计算预测偏差、实际建筑频率、Log Loss 和 Brier。

优先选择同时存在有建筑和无建筑样本的相同揭牌对，例如冰法加某张确定的非建筑。

如果有条件，还可在同一揭牌对内部，将有建筑的条件权重从 80% 调成 20%，保持这个揭牌对本身的出现频率不变，进一步隔离统计关联变化。

### 不应该错误要求模型零样本识别反转

假设公开历史 \(H\) 完全相同，模型参数也冻结，而后台的隐藏组牌分布发生反转。

任何确定性模型都只能输出相同的：

\[ f_\theta(H) \]

它不可能同时在两个不同的隐藏分布上保持完美校准。

所以 R0 允许性能下降。真正需要考察的是：

- 下降幅度是否大于简单频率基准。
- 获得新分布训练样本后，是否迅速改变预测方向。
- 是否可以只调整组牌先验就恢复校准。
- 更新以后能否迁移到新分布中依然未见过的组合。

还有一个数据量限制。当前只有 14 套冰法且无建筑的卡组，重采样无法凭空制造新的独立信息。若严格留出后某个条件组样本不足，应报告有效样本量和不确定性，必要时使用组牌网络生成额外独立测试组合。

------

# 五、预测准确，是否意味着策略真的利用了信念？

这是整个研究中最关键的一步。

存在三种完全不同的情况：

| 现象                                  | 能得出的结论         |
| ------------------------------------- | -------------------- |
| 冻结 GRU 可以通过探针准确预测对手卡组 | 信息能够从表示中解码 |
| 改变信念向量会改变 Actor 输出         | 策略对信念通道有依赖 |
| 使用准确的信念提高实际胜率            | 信念具有决策价值     |

单纯测辅助任务准确率，只能证明其中一部分。

## 5.1 最小接入方式

我不会一开始就在共享 GRU 上添加新的辅助损失。

因为这样做会同时改变：

- 表征学习。
- 梯度方向。
- 记忆机制。
- 策略可获得的输入。
- 优化过程。

最终很难知道收益来自哪里。

建议先冻结已经训练好的信念模型，把边际概率作为一个明确的输入分支：

\[ b_t=[p_1,\dots,p_{124}] \]

已暴露牌位置置零，已知集合单独提供给两组策略。

例如：

\[ e_t^b=\operatorname{MLP}_{124\to64\to32}(b_t) \]\[ \operatorname{logits} = \operatorname{Head}([h_t,e_t^b]) \]

也可以使用零初始化的残差分支接入原 Policy Head，使新旧策略在初始化时完全相同。

第一轮建议：

- 冻结信念网络。
- 对信念输出使用 `detach()`。
- 冻结原始 Actor 主干。
- 只训练小型策略适配分支。
- 保留原 Critic 和 PPO 配置。
- 不改变胜负奖励。

这样可以低成本判断显式信念是否具有可利用的增量价值。

第一版仅向 Actor 提供边际概率。如果联合集合模型明显改善了联合事件预测，但边际几乎一样，则需要另外验证联合分布的表示是否值得传入 Actor。

------

## 5.2 同一个公开历史下的信念干预实验

取一段真实公开前缀，重放到对手已经亮出两张牌的时刻。

固定以下全部内容：

- 公开历史。
- 己方动作意图历史。
- Actor 循环隐藏状态。
- Actor 权重。
- 依据合法公开信息构造的动作约束。
- 已经确认的对手卡牌。

仅替换策略读取的信念向量。

### 条件 A

完整历史模型预测：

\[ b_A=q(D\mid H_t) \]

### 条件 B

仅依据已经公开的卡牌集合：

\[ b_B=q(D\mid E_t) \]

### 条件 C

只使用全局卡牌频率，并满足剩余数量约束。

比较三种情况下的联合动作分布：

\[ \pi_A,\quad\pi_B,\quad\pi_C \]

使用总变差距离：

\[ \operatorname{TV}(\pi_A,\pi_B) = \frac12\sum_a|\pi_A(a)-\pi_B(a)| \]

动作必须覆盖等待、卡牌、完整落点和技能。还应分别报告出牌概率、选牌和条件落点分布的变化。

如果替换信念后输出几乎完全相同，可以否决策略直接利用该输入通道的假设。

如果输出发生变化，只说明网络对该通道敏感，还需要排除输入分布外破坏造成的影响。因此，最好保证训练中也出现过相应的公开基准信念。

### 更有解释性的建筑信念干预

假设公开历史中已经出现冰法，没有出现建筑。

在不使用该局真实隐藏卡组的情况下，人为对预测分布进行重加权：

\[ q_\delta(R)\propto q(R)\exp\left( \delta\mathbf1[R\cap\mathcal B\ne\varnothing] \right) \]

取：

\[ \delta=+\log2,\quad-\log2 \]

对应将建筑存在的赔率乘以 2 或乘以 0.5。

这样做保留了：

- 已知牌集合。
- 剩余牌数量。
- 有建筑组内部的相对概率。
- 无建筑组内部的相对概率。

然后观察策略动作分布是否改变。

这里不规定模型应该进攻还是防守，也不规定应该使用哪张牌。建筑分类仅用于离线机制诊断。

### 必做的泄漏负对照

在固定相同公开输入的情况下，改变模拟器内部与该历史相容的隐藏卡组，但不改变提供给 Actor 的任何输入。

此时 Actor logits 必须保持一致。

如果发生变化，应立即检查数据泄漏，包括隐藏状态初始化、动作掩码、事件时间、共享 Critic 特征等。

------

## 5.3 如何验证这种改变真的提高胜率

最干净的实验是一次决策干预。

设 \(\tau\) 为对手第二张不同卡首次公开后，我方可以决策的第一拍。

在 \(\tau\) 时刻随机分组：

- A 组使用完整历史信念。
- B 组使用只看已亮牌的信念。

仅这一拍使用不同信念，之后恢复同一个冻结策略，直到游戏结束。

用终局得分：

\[ G\in\{0,0.5,1\} \]

估计：

\[ \Delta V= \mathbb E[G_A-G_B] \]

如果模拟器支持精确复制局面，可以从同一快照进行配对分支。快照必须包含双方循环状态、在途指令和环境随机状态。隐藏状态只供模拟器自然运行，双方 Actor 都不能获得它。

如果不能复制，则在共同策略产生的同一个公开触发条件下随机分组。

这两个实验都不需要研究员判断哪种行为更合理。

### 甚至可以复用旧轨迹初筛

如果旧轨迹保存了完整行为策略概率 \(\mu\)，且候选策略只修改这一拍、之后都恢复旧策略，那么可以估计：

\[ \widehat{\Delta V} = \frac1N\sum_{n=1}^N \frac{ \pi_A(a_n\mid H_n)-\pi_B(a_n\mid H_n) }{ \mu(a_n\mid H_n) } (G_n-c(H_n)) \]

其中 \(c(H_n)\) 是不依赖当前候选动作的基线，可以直接设为零。

这里必须使用实际提交的联合点击意图概率，包含选牌、落点、技能等，不能按最终是否执行成功筛样本。

这个方法只估计单拍干预的价值。由于动作空间大、终局奖励稀疏，方差可能很高，需要报告重要性权重尾部和有效样本量。支持不足时直接转随机分组评测。

------

# 六、在线 PPO 验证与否决条件

## 6.1 单变量实验

在离线结果证明有足够预测价值后，第一组正式在线实验只改变信念信息来源。

| 配置           | Control            | Treatment        |
| -------------- | ------------------ | ---------------- |
| Actor 主干     | 相同               | 相同             |
| 初始化权重     | 相同               | 相同             |
| 信念输入维度   | 124                | 124              |
| 信念适配层     | 相同               | 相同             |
| 信念模型       | 冻结               | 冻结             |
| 信念内容       | 已暴露集合条件预测 | 完整公开历史预测 |
| PPO、Critic    | 相同               | 相同             |
| 自博弈对手采样 | 相同               | 相同             |
| 奖励           | 终局胜负           | 终局胜负         |

这个实验回答的是实战时序推断有没有额外价值。

若还需要验证组牌关联本身的价值，则另做一次单变量对比：

\[ \text{全局频率信念} \quad\text{vs}\quad \text{已暴露集合条件信念} \]

不要同时引入新的记忆网络、辅助梯度协调、轮转监督和更大的 Actor。

评测必须包含：

- 等训练帧数。
- 等实际训练时间。
- 未见过的完整卡组。
- 未见过的相近卡组家族。
- 不同训练阶段的冻结对手策略。
- 组牌分布改变后的对手。

自博弈可能存在非传递性，所以除了直接 A/B 对战，还应对同一批冻结对手分别测胜率。

## 6.2 我会预先设定的否决条件

下面的数值是建议的工程门槛，属于待确定的实验标准，并非已有实验结果。

| 阶段         | 继续条件                                            | 否决条件                     |
| ------------ | --------------------------------------------------- | ---------------------------- |
| 随机揭牌     | 严格留出集优于最强简单基线                          | 只在封闭牌库上有效           |
| 混合集合模型 | 联合 NLL 或重要联合事件校准改善                     | 复杂度提高，预测没有稳定收益 |
| 历史修正     | 实战未暴露牌 Log Loss 相对下降至少 1%，且校准未恶化 | 收益只来自已暴露牌或漏检恢复 |
| 分布反转     | 获得独立新训练样本后能跟随反转                      | 更新先验后仍保持明显错误关联 |
| 策略干预     | 同公开历史下动作分布发生稳定变化                    | 策略忽略信念输入             |
| 策略价值     | 随机干预改善终局得分                                | 只改变动作，没有实际价值     |
| 完整 PPO     | 等墙钟下达到预设的最小实用收益                      | 等帧略有提升，等墙钟持续落后 |

正式 PPO 收益门槛可以先暂定为相同训练时间提升 20 Elo，最终根据你们项目的种子方差和评测成本调整。

所有结论都应带置信区间。若收益置信区间上界仍低于最小实用收益，就淘汰该设计。若区间同时覆盖明显收益和明显损害，则应归为证据不足。

------

# 七、结合你们的算力，我建议的执行顺序

| 优先级 | 实验                                  | 算力安排                  |
| ------ | ------------------------------------- | ------------------------- |
| P0     | 900 套牌，随机揭牌、严格组合留出      | CPU 或 5080               |
| P1     | BCE、平滑近邻、固定基数、混合模型比较 | 5080                      |
| P2     | 旧轨迹冻结 GRU 探针                   | 5080                      |
| P3     | 冰法关联反转、真实出牌校准            | CPU 或 5080               |
| P4     | 冻结 Actor，只训练小型信念适配分支    | 5080 或 5090 短实验       |
| P5     | 同历史干预与冻结对手对战              | 两张卡按实测吞吐安排      |
| P6     | 完整 PPO 单变量验证                   | 每组约 5 个等效 5090 小时 |

在 P0 至 P3 阶段没有必要启动一组完整的五小时训练。

如果最后值得进入 P6，两组正式实验合计约需 10 个等效 5090 小时，尚未计算重复种子和评测开销。

------

## 最后的判断

我目前最看好的假设是：

**在从 Classic6 扩大到全卡池的过程中，最先产生收益的可能是学习组牌分布，而实战中根据对手静默推理隐藏牌的收益需要更加谨慎地验证。**

原因是组牌分布具有几个有利条件：

- 每局开始时就具有完整监督标签。
- 标签整局固定。
- 不受执行失败和观测延迟直接影响。
- 不需要等待终局奖励进行信用分配。
- 可以在完全不运行游戏的情况下独立训练。
- 当组牌网络变化时，可以单独更新。

我也不会预设混合集合模型一定能击败普通 BCE。第一轮最值得做的实验，就是让 **124 维 BCE、平滑近邻、固定基数集合分布** 在严格未见组合上公平竞争。

如果最简单的 BCE 已经获得了绝大部分预测收益，并且 Actor 只需要边际概率，那么保留 BCE 很可能就是最合理的工程决策。

最终目标始终是让策略在相同算力下打得更强。预测剩余六张牌，是为这个目标服务的一种中间能力。