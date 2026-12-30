# D　DeckNet：如何让网络自己组牌，并分离卡组强度和操作水平

## 一、我的核心判断

我建议把整个项目拆成三个相互关联、但更新频率不同的学习问题。

| 模块      | 学习目标                             | 更新频率         |
| --------- | ------------------------------------ | ---------------- |
| DeckNet   | 哪些卡组值得尝试，哪些组合具有竞争力 | 慢               |
| BattleNet | 给定己方卡组，怎样操作才能获胜       | 快               |
| BeliefNet | 根据公开历史推断对手隐藏信息         | 独立控制训练分布 |

**首版冻结 BattleNet，单独训练和评估 DeckNet。** 等确认组牌器确实能发现有价值的新组合，再接入联合自博弈。

否则很容易出现一个正反馈循环。

\#chatgpt-mermaid-_r_37n_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;fill:rgb(252, 252, 252);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_37n_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_37n_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_37n_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_37n_ .error-text{fill:rgb(252, 252, 252);stroke:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_37n_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_37n_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_37n_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_37n_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_37n_ .marker{fill:rgba(253, 253, 253, 0.4980392156862745);stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37n_ .marker.cross{stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37n_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;}#chatgpt-mermaid-_r_37n_ p{margin:0;}#chatgpt-mermaid-_r_37n_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .cluster-label text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .cluster-label span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_37n_ .label text,#chatgpt-mermaid-_r_37n_ span{fill:rgb(252, 252, 252);color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .node rect,#chatgpt-mermaid-_r_37n_ .node circle,#chatgpt-mermaid-_r_37n_ .node ellipse,#chatgpt-mermaid-_r_37n_ .node polygon,#chatgpt-mermaid-_r_37n_ .node path{fill:rgb(0, 26, 51);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .rough-node .label text,#chatgpt-mermaid-_r_37n_ .node .label text,#chatgpt-mermaid-_r_37n_ .image-shape .label,#chatgpt-mermaid-_r_37n_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_37n_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .rough-node .label,#chatgpt-mermaid-_r_37n_ .node .label,#chatgpt-mermaid-_r_37n_ .image-shape .label,#chatgpt-mermaid-_r_37n_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_37n_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_37n_ .root .anchor path{fill:rgba(253, 253, 253, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37n_ .arrowheadPath{fill:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37n_ .edgePath .path{stroke:rgba(253, 253, 253, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .flowchart-link{stroke:rgba(253, 253, 253, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_37n_ .edgeLabel{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_37n_ .edgeLabel p{background-color:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37n_ .edgeLabel rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37n_ .labelBkg{background-color:rgba(17, 17, 17, 0.5);}#chatgpt-mermaid-_r_37n_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(252, 252, 252, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .cluster text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ .cluster span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(252, 252, 252, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_37n_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37n_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_37n_ .icon-shape,#chatgpt-mermaid-_r_37n_ .image-shape{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_37n_ .icon-shape p,#chatgpt-mermaid-_r_37n_ .image-shape p{background-color:rgba(17, 17, 17, 1);padding:2px;}#chatgpt-mermaid-_r_37n_ .icon-shape .label rect,#chatgpt-mermaid-_r_37n_ .image-shape .label rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37n_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_37n_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_37n_ .node .neo-node{stroke:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_37n_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_37n_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_37n_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37n_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_37n_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node .neo-line path{stroke:rgb(100, 164, 224);filter:none;}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_37n_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37n_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_37n_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_37n_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37n_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_37n_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37n_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37n_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37n_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_37n_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_37n_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .node rect,#chatgpt-mermaid-_r_37n_ .node circle,#chatgpt-mermaid-_r_37n_ .node ellipse,#chatgpt-mermaid-_r_37n_ .node polygon,#chatgpt-mermaid-_r_37n_ .node path{fill:rgb(0, 26, 51);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_37n_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_37n_ .mermaid-decision .label-container{fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_37n_ .edgePaths .flowchart-link{stroke:rgba(253, 253, 253, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_37n_ .marker{fill:rgba(253, 253, 253, 0.498);stroke:rgba(253, 253, 253, 0.498);}#chatgpt-mermaid-_r_37n_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}某类卡组初始胜率略高DeckNet 增加其采样概率BattleNet更频繁地练习这类卡组操作水平提高该类卡组胜率进一步上升其他卡组训练机会减少潜在强卡组长期得不到发掘

即使所有卡组在充分训练后一样强，这个循环也可能制造出明显的卡组强弱差异。

这应该是整个项目首先要排除的混淆因素。

### 已知事实、假设和待测量

| 类别     | 内容                                                         |
| -------- | ------------------------------------------------------------ |
| 已知事实 | 有124张基础卡、900套训练卡组、Classic6自博弈体系、保密验证集及七卡近邻排除表 |
| 已知事实 | 不考虑任何过滤时，共有 \(\binom{124}{8}=1,100,899,186,101\) 套卡组 |
| 尚需确认 | 当前驾驶网络是否真正支持124张卡，900套是否都有实际对局轨迹   |
| 研究假设 | 卡牌之间存在可以跨卡组迁移的协同关系                         |
| 研究假设 | 多代驾驶员共同表现良好的卡组，更有可能在驾驶策略更新后保持竞争力 |
| 待测量   | 卡组强度、驾驶适配、对局克制各自造成的方差，以及组牌器对最终实战强度的贡献 |

以下涉及的超参数和预算都是实验建议，没有假定实验已经取得正收益。

------

# 二、DeckNet 究竟应该优化什么？

## 2.1 从双人零和博弈推导

设：

- \(d,e\) 分别为双方卡组。
- \(\pi_i,\pi_j\) 分别为双方驾驶策略。
- \(\xi\) 包含起手、牌序、阵营和其他随机性。
- \(R\in\{0,0.5,1\}\) 分别表示负、和、胜。

定义

\[ M_{ij}(d,e) = \mathbb E_\xi [R(d,\pi_i;e,\pi_j,\xi)]. \]

注意，一套卡组的胜率至少依赖四个变量。

如果把己方驾驶员分布固定为 \(W\)，把历史对手的卡组与驾驶员联合分布固定为 \(H\)，就可以定义

\[ U(d;W,H)= \mathbb E_{\substack{i\sim W\\(e,j)\sim H}} [M_{ij}(d,e)]. \]

这个量有明确的工程意义。

**在当前驾驶能力下，面对指定环境，这套卡组能够兑现多少强度？**

它是首版最值得优化的目标。

------

## 2.2 固定对手分布时，最优解可以是单套卡组

令 DeckNet 输出卡组分布 \(p_\theta(d)\)。

固定 \(W,H\) 后，

\[ J(\theta)=\sum_d p_\theta(d)U(d;W,H). \]

因为目标关于卡组分布是线性的，所以

\[ \max_p J(p)=\max_d U(d;W,H). \]

只要对手分布固定，理论上选择平均收益最高的一套卡组就可以达到最优。

因此，在这个目标下，DeckNet 逐渐集中到一套牌甚至可能完全符合优化目标。

问题出现在对手也会学习的时候。

## 2.3 石头剪刀布式的卡组克制

假设三套卡组之间有如下得分矩阵。

| 己方＼敌方 | A    | B    | C    |
| ---------- | ---- | ---- | ---- |
| A          | 50%  | 100% | 0%   |
| B          | 0%   | 50%  | 100% |
| C          | 100% | 0%   | 50%  |

当前环境中，A、B、C的占比分别为80%、10%、10%。

那么：

| 卡组 | 对当前环境的期望得分 |
| ---- | -------------------- |
| A    | 50%                  |
| B    | 15%                  |
| C    | **85%**              |

C似乎是压倒性的最强卡组。

但如果大家都开始使用C，那么B就有100%的得分。

最终，这个博弈的纳什均衡是

\[ p^*=(1/3,1/3,1/3). \]

均衡中的三套卡组平均得分都只有50%。

这里还有一个很容易忽略的事实。

**在对称零和博弈中，任何卡组分布与自身对战的期望得分都是50%。**

哪怕这个分布极其容易被针对。因此，同版本自博弈胜率无法用于评价组牌器的博弈强度。

## 2.4 我的选择

将三个不同用途的目标分开。

| 使用场景       | 优化目标                         |
| -------------- | -------------------------------- |
| 发现新卡组     | 针对冻结历史混合的近似最佳响应   |
| 长期自博弈训练 | 保留覆盖度的卡组分布             |
| 最终竞争策略   | 已验证卡组构成的受限博弈稳健混合 |

首版重点做第一项。

后续积累了可靠的对局矩阵后，再在有限候选集合上求解

\[ \max_{p\in\Delta(\mathcal D)} \min_{q\in\Delta(\mathcal E)} p^\top Mq. \]

每局双方独立暗抽，DeckNet 可以针对历史环境调整分布，绝不能读取当局敌方卡组。

这个思路与 [PSRO 原论文，NeurIPS 2017](https://arxiv.org/abs/1711.00832?utm_source=chatgpt.com) 的 Algorithm 1 一致。固定对手的策略混合，训练近似最佳响应，加入策略池并更新经验博弈。这里将其应用到开局组牌这一层。[proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2017/file/3323fe11e9595c09af38fe67567a9394-Paper.pdf?utm_source=chatgpt.com#page=1)

有限候选池上的均衡不能证明已经接近124张卡完整博弈的纳什均衡。

------

# 三、DeckNet 如何生成8张牌？

## 3.1 先明确研究空间

| 条件                   | 性质                 | 对结论的影响                               |
| ---------------------- | -------------------- | ------------------------------------------ |
| 恰好8张不同卡          | 题设游戏规则         | 定义合法行动空间                           |
| 仅普通卡形态           | 研究范围限制         | 结论不覆盖其他形态                         |
| 总费用19–41            | 工程过滤条件         | 排除了极端费用策略，可能改变均衡           |
| 最多一个冠军           | 项目过滤条件         | 若并非底层强制规则，就限制了可发现组合     |
| 排除保密组合及七卡近邻 | 数据隔离条件         | 防止验证污染，同时缩小训练空间             |
| 排除900套训练库的近邻  | 建议仅用于新颖性实验 | 测量生成新组合的能力，不宜永久限制最终策略 |

尤其需要注意费用过滤器。

它虽然是工程条件，但已经包含了对合理卡组范围的假设。最终结论应该表述为**给定过滤空间内的自主组牌能力**。

如果900套卡组来自人工构筑，使用它们进行预训练也会引入统计先验，需要单独记录这一点。

------

## 3.2 三种方法比较

| 方法             | 优点                                         | 主要问题                                   | 首版定位   |
| ---------------- | -------------------------------------------- | ------------------------------------------ | ---------- |
| 自回归无放回采样 | 容易表达条件搭配、可直接采样、可计算策略梯度 | 顺序偏差及可行补全                         | **主方案** |
| 无序集合能量模型 | 天然符合卡组结构                             | 全空间归一化困难，通常需要候选池或近似采样 | 后续对照   |
| 局部换牌搜索     | 实现简单，能够利用已有900套组合              | 容易困在已有组合附近                       | 强基线     |

我会选择一个特殊形式的自回归模型。

**逐张生成，但是网络的状态完全由已选卡牌的无序集合决定。**

它兼顾自回归采样的便利性和无序集合的结构。

------

## 3.3 网络结构

设已经选择的卡牌集合为 \(S\)。

每张卡有一个可学习的 embedding，首版建议64维。

\[ h(S)= \operatorname{MLP} \left( \sum_{c\in S}\phi_\theta(c), |S|, \operatorname{cost}(S), \operatorname{champ}(S) \right). \]

每张候选卡的打分为

\[ l_\theta(c,S)= b_c+v_c^\top h(S). \]

其中：

- \(\phi_\theta\) 学习已选卡牌的特征。
- \(v_c\) 学习候选卡牌与当前集合的相容性。
- \(b_c\) 学习卡牌的边际偏好。

首版不需要Transformer，也不需要手写坦克、法术、核心输出等类别。

如果网络先选A再选B，或者先选B再选A，下一步得到的概率分布完全相同。

这并不要求两条生成路径本身具有相同概率。

------

## 3.4 如何保证一定能够选满8张？

仅仅检查当前费用是否超过41是不够的。

例如，已经选了7张牌，剩下的费用空间无法满足下限，这时就会进入死路。

定义合法卡组空间为 \(\Omega\)，再定义

\[ N(S)= \left|\{D\in\Omega:S\subseteq D\}\right|. \]

即包含当前集合 \(S\) 的合法完整卡组数量。

下一张牌的合法条件为

\[ c\notin S,\qquad N(S\cup\{c\})>0. \]

### 实现方式

允许性检查可以分为两层。

1. **结构限制**。用动态规划计算剩余卡数、剩余费用和冠军数量的可行补全数。
2. **排除限制**。由独立过滤器扣除满足结构条件但命中禁表的完整卡组，注意重叠禁项只能扣除一次。

若禁表使精确计数成本过高，首版可以退化为带缓存的可行性搜索，只判断是否存在至少一种补全。

保密过滤器与网络隔离，不提供验证集内容、拒绝原因或基于禁表的奖励。

------

## 3.5 一个特别重要的初始化问题

假设每次都从当前合法的候选卡中均匀选择。

**这种采样通常不会产生均匀的合法卡组分布。**

原因是不同前缀的合法补全数量不同。

如果可以计算 \(N(S)\)，我建议使用

\[ \pi_\theta(c\mid S)= \frac{ N(S\cup\{c\})\exp(l_\theta(c,S)/\tau) }{ \sum_{a\notin S} N(S\cup\{a\})\exp(l_\theta(a,S)/\tau) }. \]

这样当网络所有logit为0时，

\[ \pi_0(c\mid S)= \frac{N(S\cup\{c\})} {(8-|S|)N(S)}. \]

沿着一个完整生成顺序将概率相乘，补全数量会逐项消去。

最终每个合法集合的概率恰好是

\[ P_0(D)=\frac1{|\Omega|}. \]

这给出了一个非常干净的无偏初始化和随机生成基线。

如果采用仅判断可行性的实现，则保留合法mask，并另外使用完整集合拒绝采样构造均匀基线。此时不能宣称零logit的自回归模型也是均匀集合采样。

------

## 3.6 如何计算整套卡组的概率？

这是我认为首版值得认真处理的地方。

同一套8张卡存在

\[ 8!=40320 \]

种生成顺序。

某条路径的概率为

\[ P_\theta(c_1,\ldots,c_8)= \prod_{t=1}^{8} \pi_\theta(c_t\mid S_{t-1}). \]

而完整集合的概率是

\[ P_\theta(D)= \sum_{\sigma\in\operatorname{Perm}(D)} \prod_{t=1}^{8} \pi_\theta(c_{\sigma_t}\mid S_{t-1}). \]

直接枚举40320个排列没有必要。

由于网络只依赖无序集合，可以使用子集动态规划。

\[ F(\varnothing)=1, \]\[ F(S)= \sum_{c\in S} F(S\setminus\{c\}) \pi_\theta(c\mid S\setminus\{c\}). \]

最终

\[ \boxed{P_\theta(D)=F(D)} \]

只需要计算256个子集状态、1024条内部转移。

每个状态的softmax归一化仍要覆盖全部合法候选卡，包括目标集合之外的卡。

建议实际使用 `logsumexp` 实现。

这一递推可以在 [Sequence-to-Set Generative Models，NeurIPS 2022](https://arxiv.org/abs/2209.08801?utm_source=chatgpt.com) 的第4.3节公式（1）中找到，原文讨论了集合生成概率与无序状态表示。这里采用固定集合大小，所以第8张后直接终止。[proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2022/file/6091f2bb355e960600f62566ac0e2862-Paper-Conference.pdf?utm_source=chatgpt.com#page=6)

我另外用一个10选4的小型合成卡池做了穷举核验，共58套合法集合、1392条生成路径。子集递推和逐路径枚举的最大概率误差低于 \(1.4\times10^{-17}\)，零logit下也验证了上述均匀性。这只是数学实现检查，不涉及游戏强度实验。

------

## 3.7 探索和更新

首版建议将探索放在完整卡组层面。

\[ q_\theta(D)= (1-\epsilon)P_\theta(D) +\epsilon U_\Omega(D). \]

其中 \(U_\Omega\) 是均匀合法集合分布。

可以从 \(\epsilon=0.2\) 开始测试。

DeckNet在开局选择一次完整卡组，随后由被冻结的BattleNet负责对战。因此，组牌器的学习问题可以直接视为一个组合动作的Bandit问题。

没有必要把一场1200次决策的游戏展开，对DeckNet做1200步时序信用分配。

### 更新伪代码

```
deck_ref = pretrain_on_900_decks()
deck_net = copy(deck_ref)

drivers = freeze_multiple_checkpoints()
opponents = freeze_historical_mixture()

for iteration in range(num_iterations):

    old = copy(deck_net)

    decks = [
        sample_deck(old, epsilon=0.20)
        for _ in range(batch_size)
    ]

    # 同批候选共享对手与开局条件
    blocks = sample_blocks(opponents)

    scores = []
    for deck in decks:
        score = evaluate_paired(
            deck, drivers, blocks,
            swap_sides=True
        )
        scores.append(score)

    # 其他候选的平均得分作为基线
    advantages = leave_one_out_baseline(scores)

    log_q = exact_set_log_prob(deck_net, decks)

    loss = -(advantages.detach() * log_q).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 使用独立廉价组牌样本检查分布漂移
    if estimate_kl(old, deck_net) > kl_limit:
        rollback_or_reduce_step()
```

这里的 `advantages` 是每套牌得分减去其余候选的平均得分。

第一版每批只做一次小步更新。若要像PPO一样重复使用同一批数据，则使用完整集合概率比

\[ r(D)=\frac{q_\theta(D)}{q_{\mathrm{old}}(D)} \]

进行重要性修正和更新范围限制。

### 如何避免重复和抄库

定义卡组距离

\[ \delta(D,E)=8-|D\cap E|. \]

建议分别管理三个实验空间。

| 空间       | 包含的卡组                    |
| ---------- | ----------------------------- |
| 常规空间   | 所有符合项目过滤器的卡组      |
| 新组合空间 | 与900套训练卡组均至少相差2张  |
| 候选复测池 | 去重，并限制共享7张以上的近邻 |

第一轮新颖性研究在新组合空间里进行。局部换牌基线同样遵守这个限制，可以从随机替换2–4张开始。

还要区分**策略梯度采样**与**候选筛选**。

策略梯度阶段保留真实采样分布。动态去重、拒绝近邻、选择Top-K都会改变采样概率，这些筛选后的结果不能直接当成原策略的无偏梯度样本。

------

# 四、如何分离卡组强度与操作水平？

这是整个方案的核心。

## 4.1 第零阶段，先做不需要新对局的实验

先检查已有轨迹。

针对每个驾驶员快照，统计：

- 每张卡作为己方卡牌的出现局数。
- 出现在手牌中的次数。
- 实际点击尝试次数。
- 每套卡组的训练暴露量。
- 已有的卡组、驾驶员及对手交叉覆盖情况。
- 公共输入、技能和动作头是否能正确处理124张卡。

假如目前只有Classic6的训练轨迹，那么理论上最多覆盖48张不同卡，实际可能更少。

此时，哪怕有900套训练卡组文件，也不能据此推断网络会操作剩余卡牌。

旧轨迹可以完成以下工作。

| 离线实验                        | 能回答的问题               |
| ------------------------------- | -------------------------- |
| 900套集合最大似然预训练         | 能否学习组合分布           |
| 按七卡近邻分组留出，比较集合NLL | 能否迁移共现关系           |
| 与仅学习单卡频率的模型比较      | 是否学到超出边际频率的信息 |
| 已有交叉对局方差分析            | 驾驶差异和对局随机性有多大 |
| 分代统计暴露量与胜率            | 熟练度是否构成明显混淆     |

不能直接把旧轨迹中的卡组替换成另一套，然后沿用原来的胜负标签。

换牌会改变后续手牌、合法动作、驾驶行为和对手反应，原轨迹不能提供这种反事实收益。

**如果确认只有Classic6专用驾驶员，首轮全池实验只能评价冷启动迁移能力。** 要评价通用驾驶条件下的卡组强度，需要先获得具有足够全池暴露的驾驶员。

------

## 4.2 冻结多代驾驶员

建议保存三个来自不同阶段的通用驾驶策略。

\[ \Pi=\{\pi_{\mathrm{early}}, \pi_{\mathrm{mid}}, \pi_{\mathrm{late}}\}. \]

最好包含训练历史有明显差异的快照。如果条件允许，再加入独立随机种子训练的驾驶员。

对同一个候选卡组，分别让这些驾驶员操作。

| 卡组 | Early | Mid  | Late | 平均表现 |
| ---- | ----- | ---- | ---- | -------- |
| A    | 待测  | 待测 | 待测 | 待测     |
| B    | 待测  | 待测 | 待测 | 待测     |
| C    | 待测  | 待测 | 待测 | 待测     |

只让最新驾驶员评价候选，很容易把当前网络的擅长程度当成卡组强度。

跨代结果可以帮助判断：

- 多代普遍表现优秀的卡组。
- 需要较强驾驶能力才能发挥的卡组。
- 随着驾驶能力增强反而失去优势的卡组。
- 对某一特定驾驶员高度适配的卡组。

不过，多代快照仍然可能拥有相同的训练盲区。

------

## 4.3 换边、换驾驶员和同牌镜像必须区分

设两套牌为 \(A,B\)，驾驶员为 \(i,j\)。

| 实验 | 左侧    | 右侧    | 主要测量             |
| ---- | ------- | ------- | -------------------- |
| 1    | \(A,i\) | \(B,j\) | 原始对局             |
| 2    | \(B,j\) | \(A,i\) | 阵营影响             |
| 3    | \(A,j\) | \(B,i\) | 驾驶适配             |
| 4    | \(B,i\) | \(A,j\) | 驾驶交换后的阵营影响 |
| 5    | \(A,i\) | \(A,j\) | 同牌驾驶差异         |
| 6    | \(B,i\) | \(B,j\) | 另一套牌上的驾驶差异 |

每组实验应使用可复现的开局随机性。

- 换边时保持卡组对应的起手和牌序。
- 不同卡组尽可能共享随机排列索引，保持各自正确的边际分布。
- 驾驶员的随机采样流独立管理。
- 每局重置循环状态。
- 重复多个独立开局。

换边能够控制阵营偏差，交换驾驶员才能进一步研究卡组与操作水平之间的关系。

所有驾驶员仍然遵守原来的5 tick观测延迟、20 tick执行延迟，以及相同的公开信息限制。评测过程中不使用特权Critic，也不将点击成功与否直接暴露给Actor。

------

## 4.4 可以实际估计的分解

选择一个参考卡组 \(b\)，将候选卡组 \(d\) 与它进行配对比较。

定义 \(S(d,i;e,j)\) 为给定开局条件下，换边后的平均得分。

\[ D_{ij}(e)= S(d,i;e,j)-S(b,i;e,j). \]

然后计算以下三个量。

### ① 可兑现的平均卡组优势

\[ \Delta_d= \mathbb E_{i,e,j}[D_{ij}(e)]. \]

在相同驾驶员和对手条件下，换成这套牌能提高多少得分。

### ② 驾驶适配差异

\[ A_{d,i}= \mathbb E_{e,j}[D_{ij}(e)]-\Delta_d. \]

如果某套牌只在最新驾驶员上很强，那么这个量会体现出来。

### ③ 相对克制关系

\[ C_{d,e}= \mathbb E_{i,j\mid e}[D_{ij}(e)]-\Delta_d. \]

如果平均优势全部来自某一个敌方卡组，就需要警惕环境过拟合。

剩余部分保留为更高阶交互和对局噪声，不强行解释。

| 现象                              | 更合理的解释                       |
| --------------------------------- | ---------------------------------- |
| \(\Delta_d\) 高，各驾驶员方向一致 | 当前驾驶条件下具有较稳定的牌力优势 |
| \(A_{d,i}\) 很大                  | 对某些驾驶员特别适配               |
| \(C_{d,e}\) 很大                  | 克制关系明显                       |
| 只有熟练驾驶员表现好              | 可能存在操作门槛或训练暴露偏差     |

在5000局量级，我更推荐直接使用这些配对差。全卡组、全驾驶员、全对手的高维交互模型很容易过拟合。

------

## 4.5 能不能测出真正独立于操作的卡组强度？

严格来说，仅靠冻结快照做不到。

考虑一种情况。

- A牌简单，驾驶员练习10万帧就能发挥90%的能力。
- B牌复杂，驾驶员需要1000万帧才能发挥90%的能力。

当前所有驾驶员都只练了100万帧，那么A可能在每一代驾驶员上都占优势。

此时，多代一致也无法证明A的充分训练上限更高。

### 我建议增加一个等量适配实验

从同一个通用驾驶员 \(\pi_0\) 复制两个分支。

\#chatgpt-mermaid-_r_37m_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;fill:rgb(252, 252, 252);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_37m_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_37m_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_37m_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_37m_ .error-text{fill:rgb(252, 252, 252);stroke:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_37m_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_37m_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_37m_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_37m_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_37m_ .marker{fill:rgba(253, 253, 253, 0.4980392156862745);stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37m_ .marker.cross{stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37m_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:16px;}#chatgpt-mermaid-_r_37m_ p{margin:0;}#chatgpt-mermaid-_r_37m_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .cluster-label text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .cluster-label span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_37m_ .label text,#chatgpt-mermaid-_r_37m_ span{fill:rgb(252, 252, 252);color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .node rect,#chatgpt-mermaid-_r_37m_ .node circle,#chatgpt-mermaid-_r_37m_ .node ellipse,#chatgpt-mermaid-_r_37m_ .node polygon,#chatgpt-mermaid-_r_37m_ .node path{fill:rgb(0, 26, 51);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .rough-node .label text,#chatgpt-mermaid-_r_37m_ .node .label text,#chatgpt-mermaid-_r_37m_ .image-shape .label,#chatgpt-mermaid-_r_37m_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_37m_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .rough-node .label,#chatgpt-mermaid-_r_37m_ .node .label,#chatgpt-mermaid-_r_37m_ .image-shape .label,#chatgpt-mermaid-_r_37m_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_37m_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_37m_ .root .anchor path{fill:rgba(253, 253, 253, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37m_ .arrowheadPath{fill:rgba(253, 253, 253, 0.4980392156862745);}#chatgpt-mermaid-_r_37m_ .edgePath .path{stroke:rgba(253, 253, 253, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .flowchart-link{stroke:rgba(253, 253, 253, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_37m_ .edgeLabel{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_37m_ .edgeLabel p{background-color:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37m_ .edgeLabel rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37m_ .labelBkg{background-color:rgba(17, 17, 17, 0.5);}#chatgpt-mermaid-_r_37m_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(252, 252, 252, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .cluster text{fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ .cluster span{color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(252, 252, 252, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_37m_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_37m_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_37m_ .icon-shape,#chatgpt-mermaid-_r_37m_ .image-shape{background-color:rgba(17, 17, 17, 1);text-align:center;}#chatgpt-mermaid-_r_37m_ .icon-shape p,#chatgpt-mermaid-_r_37m_ .image-shape p{background-color:rgba(17, 17, 17, 1);padding:2px;}#chatgpt-mermaid-_r_37m_ .icon-shape .label rect,#chatgpt-mermaid-_r_37m_ .image-shape .label rect{opacity:0.5;background-color:rgba(17, 17, 17, 1);fill:rgba(17, 17, 17, 1);}#chatgpt-mermaid-_r_37m_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_37m_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_37m_ .node .neo-node{stroke:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_37m_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_37m_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_37m_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37m_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_37m_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node .neo-line path{stroke:rgb(100, 164, 224);filter:none;}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_37m_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37m_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_37m_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_37m_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37m_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_37m_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_37m_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37m_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(100, 164, 224);}#chatgpt-mermaid-_r_37m_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_37m_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_37m_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .node rect,#chatgpt-mermaid-_r_37m_ .node circle,#chatgpt-mermaid-_r_37m_ .node ellipse,#chatgpt-mermaid-_r_37m_ .node polygon,#chatgpt-mermaid-_r_37m_ .node path{fill:rgb(0, 26, 51);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_37m_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_37m_ .mermaid-decision .label-container{fill:rgb(17, 17, 17);stroke:rgb(100, 164, 224);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_37m_ .edgePaths .flowchart-link{stroke:rgba(253, 253, 253, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_37m_ .marker{fill:rgba(253, 253, 253, 0.498);stroke:rgba(253, 253, 253, 0.498);}#chatgpt-mermaid-_r_37m_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}相同的通用驾驶员权重分支 A 等帧练习卡组 A分支 B 等帧练习卡组 B分别驾驶 A 和 B 复测分别驾驶 A 和 B 复测比较适配收益与跨牌迁移

两个分支使用相同对手分布、训练帧数、PPO参数和评测开局。

设最终驾驶员为 \(\pi_A,\pi_B\)，可以计算

\[ G_{\mathrm{specialize}}= \frac{ [U(A,\pi_A)-U(A,\pi_B)] + [U(B,\pi_B)-U(B,\pi_A)] }{2}. \]

如果这个量很大，说明专门练习某套牌会显著改变排名，冻结通用驾驶员的评价存在较强熟练度影响。

同时报告各自适配前后的表现。

我建议最终将卡组评价拆为三个指标：

1. **零样本强度**，现有通用驾驶员直接使用。
2. **等预算适配强度**，允许相同训练成本之后使用。
3. **跨驾驶员稳定性**，不同驾驶策略之间的得分变化。

第三项不能替代第二项。有限适配实验同样不能证明已经达到理论操作上限。

------

# 五、首轮实验预算，4992局

下面给出一个可以直接执行的版本，假设已经取得三个能够处理全卡池的冻结驾驶员。

## 5.1 固定实验条件

从允许使用的训练空间中，事先选定10套对手卡组，配合两个冻结敌方驾驶员，形成20个对手条件。

首轮可以等权采样，明确研究的是这个固定混合下的表现。实际历史分布不是等权时，另行报告按历史权重计算的结果。

己方三个冻结驾驶员等权。

准备两个组牌器。

- \(Q_0\)：使用900套预训练，之后冻结。
- \(Q_1\)：从完全相同的权重开始，允许使用对局结果更新。

两者共享合法性过滤、探索率、新颖性限制和网络架构。

这样第一轮严格检验一个变量，即**加入真实对局收益学习有没有价值**。

## 5.2 预算分配

| 阶段                | 对局分配                              | 局数     |
| ------------------- | ------------------------------------- | -------- |
| A．DeckNet更新      | 48套 × 4个对手开局块 × 3驾驶员 × 2边  | 1152     |
| B．等预算候选筛选   | 2组 × 16套 × 6个块 × 3驾驶员 × 2边    | 1152     |
| C．原始生成分布盲测 | 2组 × 100个块 × 3驾驶员 × 2边         | 1200     |
| D．入围卡组独立复测 | 2组 × 100个块 × 3驾驶员 × 2边         | 1200     |
| E．驾驶和镜像诊断   | 8个牌对 × 2开局 × 3己驾 × 3敌驾 × 2边 | 288      |
| **总计**            |                                       | **4992** |

### 阶段A：允许组牌器学习

可以分成4批，每批12套，每批使用新的4个共同对手开局块。

只对 \(Q_1\) 更新。

这里的数据量很小，建议先冻结卡牌embedding或大部分预训练主干，仅调整最后的打分层，并限制更新幅度。

这个阶段主要检验收益信号是否足以指导更新，远不足以宣称学完了全卡池协同关系。

### 阶段B：候选筛选

冻结两个组牌器，各自生成16套符合新颖性标准的卡组。

使用完全相同的对手和开局进行筛选。

每组挑选一套平均成绩最高的卡组进入阶段D。近邻限额和去重方法对两个组牌器完全一致。

### 阶段C：测量整个生成分布

每个独立块都重新从两个组牌器抽取卡组。

20个对手条件各重复5次，共100个块。

测量

\[ \Delta_{\mathrm{generator}} = \mathbb E_{d\sim Q_1}U(d) - \mathbb E_{d\sim Q_0}U(d). \]

这是首轮**主指标**。

### 阶段D：测量发现强卡组的能力

对阶段B选出的两套卡组，使用完全没有参与筛选的新开局复测。

测量

\[ \Delta_{\mathrm{search}}= U(d_1^*)-U(d_0^*). \]

这两个指标可能得出不同结论。

| 结果                         | 解释                             |
| ---------------------------- | -------------------------------- |
| 生成分布提高，入围牌也提高   | 整体生成与搜索均有改善           |
| 生成分布提高，入围牌没有提高 | 提高了平均质量，顶端收益仍待确认 |
| 生成分布下降，入围牌提高     | 可能更适合作为搜索提案器         |
| 两者都下降                   | 当前收益更新方案不值得扩量       |

阶段D只能确认此次筛选出来的两套牌。要证明组牌算法稳定提高了16选1的搜索效果，还需要重复完整的生成和筛选过程。

### 阶段E：驾驶诊断

建议其中4个牌对使用同牌镜像，另外4个使用不同卡组，完成驾驶员的交叉交换。

这个阶段用于诊断明显混淆因素，不能精确估计整个卡池的交互矩阵。

------

## 5.3 统计上能相信多小的提升？

每个块内，先平均驾驶员与换边结果，再计算两组差值

\[ D_k=\bar R_{1,k}-\bar R_{0,k}. \]

主结果为

\[ \hat\Delta=\frac1K\sum_kD_k. \]

在固定对手组成下，按照对手条件分层，对完整开局块进行配对bootstrap。

不能把同一个开局下的换边结果和多个驾驶员结果当成完全独立的样本。

举一个精度估算，假设实际测得块间差值标准差为0.30，100个独立块对应的近似95%区间半宽为

\[ 1.96\frac{0.30}{\sqrt{100}} =5.88\text{ 个百分点}. \]

这个标准差只是演示假设，应优先从旧轨迹或先导对局中估计。

因此，5000局首轮适合筛查明显收益、发现错误和估算后续样本量。对于1–2个百分点的真实差异，很可能无法得到明确结论。

按每局最多约1200次联合决策估算，4992局最多约599万次联合决策。实际墙钟时间应根据冻结推理吞吐量测量。

建议5090和5080都运行冻结批量评测，同一个配对块尽量放在同一张GPU上，避免硬件差异与实验组绑定。

------

# 六、DeckNet 与 BattleNet 怎样共同更新？

## 6.1 使用交替冻结

我不建议首版同时在线更新两个网络。

| 阶段        | DeckNet | BattleNet  | 对手池       |
| ----------- | ------- | ---------- | ------------ |
| 1．发现候选 | 更新    | 冻结       | 冻结         |
| 2．确认候选 | 冻结    | 多代冻结   | 冻结         |
| 3．驾驶训练 | 冻结    | PPO更新    | 固定采样协议 |
| 4．重新标定 | 冻结    | 保存新快照 | 复测锚点卡组 |
| 5．下一轮   | 更新    | 冻结       | 更新历史混合 |

首版可以尝试每100次PPO更新保存一个驾驶员快照，再决定是否启动下一轮组牌实验。100只是调度起点，需要结合实际策略漂移速度调整。

必须保留固定锚点卡组。

因为驾驶策略更新之后，

\[ U_t(d)\neq U_{t+1}(d). \]

不能直接将旧版本卡组胜率与新版本胜率混为同一个标签。

所有对局记录至少保存：

```
deck_a, deck_b
driver_a_version, driver_b_version
deck_generator_version
opening_seed, side
training_exposure
result
sampling_probability
```

旧数据可以用于训练收益预测器、估计方差和发现值得复测的候选。对当前驾驶员的有效性，需要通过跨代校准或实际复测确认。

类似的卡组搜索工作可参考 [Deep Surrogate Assisted MAP-Elites for Automated Hearthstone Deckbuilding](https://arxiv.org/abs/2112.03534?utm_source=chatgpt.com)。原文第4.1.3至4.1.5节使用固定驾驶策略、固定对手集合和重复模拟评价卡组。这表明冻结驾驶策略是一种已有研究采用过的实验控制方式，但该论文的设计本身不能消除跨驾驶员熟练度混淆。[arxiv.org](https://arxiv.org/pdf/2112.03534?utm_source=chatgpt.com)

------

## 6.2 抗塌缩措施

我会优先采用三种简单机制。

### 第一，保留外部探索分布

例如，BattleNet后续训练采用：

| 卡组来源       | 初始占比 |
| -------------- | -------- |
| 900套训练库    | 60%      |
| 随机合法新组合 | 20%      |
| DeckNet生成    | 20%      |

这些比例只是初始实验值。

即使DeckNet完全塌缩，BattleNet仍然保留80%的外部训练来源。

### 第二，限制组牌器的分布漂移

可以沿用你已经熟悉的策略正则化思路。

\[ J_{\mathrm{reg}}= \mathbb E_{d\sim q_\theta}[U(d)] -\beta D_{\mathrm{KL}}(q_\theta\|q_{\mathrm{ref}}). \]

参考分布可以选择冻结预训练版本，也可以在后续实验中使用慢速EMA版本。

但是需要明确，KL正则化会改变原始最佳响应目标。它换取了探索能力和分布稳定性，是否值得保留应该做独立消融。

### 第三，监测真正的集合多样性

至少记录：

- 唯一卡组比例。
- 与900套训练库的最近距离分布。
- 共享7张卡的近邻比例。
- 单卡边际出现频率。
- 卡牌共现矩阵的变化。
- 完整集合的采样熵。
- 固定样本量下的卡牌覆盖率。

尤其不能只看8次自回归动作的熵。

一种极端情况是，模型永远生成相同的8张卡，但随机打乱生成顺序。此时生成路径仍然可以拥有

\[ \log(8!)\approx10.6\ \text{nats} \]

的熵，实际卡组多样性却为零。

------

# 七、怎样避免 DeckNet 教坏猜牌模型？

我认为这个风险非常真实，而且可能比卡组分布塌缩本身更隐蔽。

假设DeckNet逐渐学到A和B经常搭配。

随后，由于它大量生成包含A和B的卡组，BeliefNet学到

\[ P_{\mathrm{train}}(B\mid A)\approx1. \]

这个预测在当前自博弈环境下可能非常准确。

面对外部卡组时，它却可能表现得极度自信且错误。

## 7.1 将三个分布分开管理

\[ P_{\mathrm{deck}} \]

表示当前组牌器生成的分布。

\[ P_{\mathrm{battle}} \]

表示驾驶策略实际训练时遇到的分布。

\[ P_{\mathrm{belief}} \]

表示猜牌模型训练时希望拟合的参考分布。

三者不必相等。

如果希望BeliefNet能够泛化到更加广泛的对手，应为它维护独立的数据来源比例。

例如：

| BeliefNet训练来源  | 初始占比 |
| ------------------ | -------- |
| 固定参考回放       | 50%      |
| 随机合法组合回放   | 25%      |
| 历史及当前生成组合 | 25%      |

不能只收集DeckNet筛选出来的高胜率卡组。

否则猜牌模型同时学习了生成偏差和筛选偏差。

## 7.2 保证双方组牌独立

尤其需要检查以下潜在泄漏：

- 己方卡组是否能够推测敌方卡组来源。
- 是否按照固定配对表安排双方卡组。
- 是否将采样来源、驾驶员版本或随机种子送入Actor。
- 是否让镜像配对成为训练中的高概率事件。

如果每次己方抽到A牌，敌方就更容易抽到B牌，BeliefNet完全可能仅根据己方牌组完成猜测。

这会产生虚假的记牌能力。

镜像和固定交叉配对应该主要用于受控评测，普通训练保持双方独立抽样。

## 7.3 专门建立猜牌回归测试

对同一批冻结公开历史，在首次可靠识别出对手两张不同卡牌时，预测剩余六张。

分别测量：

| 指标                   | 用途                 |
| ---------------------- | -------------------- |
| 未亮卡逐卡Brier Score  | 概率预测误差         |
| 未亮卡逐卡BCE          | 惩罚过度自信         |
| Recall@6               | 剩余六张的命中能力   |
| 稀有卡召回率           | 检查长尾退化         |
| 概率校准误差           | 检查自信程度是否合理 |
| 达到两张公开牌的覆盖率 | 避免样本选择偏差     |

同时增加固定游戏时刻的评估，避免只评价较早亮出两张牌的对局。

所有预测仅使用延迟对齐的公开历史。完整敌方卡组只用于离线监督和评测标签。

还应加入一个非常便宜的基线。

**只根据已经亮出的两张牌，查询训练数据中的条件共现概率。**

如果完整BeliefNet在新组合上无法超过这个基线，就需要检查网络是否主要依赖静态共现关系。

首轮建议冻结BeliefNet。如果它与BattleNet共享编码器，仅冻结预测头还不够，需要同时控制共享表征的漂移，或者保留完全冻结的评测副本。

------

# 八、后续单变量在线验证

在4992局先导实验完成后，我会按以下顺序安排实验。

| 实验 | 对照组            | 实验组             | 唯一主要变量 |
| ---- | ----------------- | ------------------ | ------------ |
| E0   | 单卡频率模型      | 无序集合DeckNet    | 学习共现关系 |
| E1   | 冻结预训练DeckNet | 收益更新DeckNet    | 对局奖励学习 |
| E2   | 随机局部换牌      | DeckNet提案        | 候选生成方式 |
| E3   | 最新驾驶员评分    | 多代驾驶员平均评分 | 评价方式     |
| E4   | 无KL              | 加入参考分布KL     | 分布正则化   |
| E5   | 原有PPO卡组采样   | 替换20%为DeckNet   | 在线训练来源 |
| E6   | 猜牌自然回放采样  | 独立参考分布采样   | 猜牌数据分布 |

E0尽量离线完成，E1–E4尽量使用冻结驾驶员。真正需要投入完整PPO训练预算的是E5及之后的验证。

## 最关键的在线实验 E5

从完全相同的通用驾驶员快照出发。

| 卡组来源         | 对照组 | 实验组 |
| ---------------- | ------ | ------ |
| 固定训练库       | 60%    | 60%    |
| 固定随机合法组合 | 20%    | 20%    |
| 额外随机合法组合 | 20%    | 0%     |
| 冻结DeckNet组合  | 0%     | 20%    |

对手采样协议、辅助任务、PPO参数、网络结构保持一致。若要单独识别己方训练卡组的作用，先只替换学习方的这20%，对手分布保持固定。

先做短程配对试验，确认没有明显退化后，再投入约5个等效5090小时的完整训练。

同时报告等帧和等墙钟表现，包括组牌及筛选成本。

主评测不能只使用DeckNet生成的卡组，应分别覆盖Classic6、固定训练参考池、预留的新组合开发池，以及最终一次性使用的保密验证集。

## 建议预注册的验收与否决条件

以下数值是工程决策起点，需要结合先导方差调整。

| 项目       | 建议验收条件                                            |
| ---------- | ------------------------------------------------------- |
| 冻结组牌器 | 原始生成分布得分提高至少3个百分点，配对95%区间下界大于0 |
| 新颖性     | 在与900套至少相差2张的空间仍能保持优势                  |
| 驾驶稳定性 | 优势没有完全依赖某一个驾驶员或某一个对手                |
| 在线PPO    | 等墙钟外部固定池表现改善，等帧表现没有明显退化          |
| 猜牌退化   | 固定参考池Brier或BCE没有超过预设非劣界                  |
| 数据隔离   | 保密组合及七卡近邻污染为零                              |

以下情况应直接否决对应的扩量决策。

- 优势仅存在于DeckNet自己制造的环境。
- 统一驾驶员训练暴露后优势明显消失。
- 新颖卡组没有收益，主要靠复现训练库。
- 生成池猜牌准确率上升，固定参考池却明显退化。
- 组牌训练和筛选开销抵消了实际PPO收益。

如果置信区间过宽，结论应为证据不足，不能据此宣称方法无效。

------

# 九、最终建议

如果我是这个项目的负责人，我会将第一版限制为以下五项工作。

1. **审计旧轨迹**，确认通用驾驶员的真实卡牌覆盖范围。
2. **训练一个极小的无序前缀DeckNet**，用900套学习共现关系。
3. **使用真实胜负奖励小步更新**，冻结全部驾驶员。
4. **执行4992局配对实验**，同时评价平均生成质量和有限预算搜索质量。
5. **通过后再替换20%的PPO训练卡组来源**，独立检查实战和猜牌泛化。

暂时不引入复杂的卡组价值网络、GFlowNet、大规模进化搜索或完整PSRO系统。

我认为这个方向最值得研究的科学问题是：

> **当驾驶策略仍在学习时，组牌器能否发现那些当前尚未被充分驾驶、但经过同等训练后具有更高竞争力的卡组？**

如果仅根据即时胜率更新DeckNet，它很可能逐渐偏向当前网络容易操作的牌。

一旦能够通过跨驾驶员评价、等预算适配和受控探索，稳定发现具有长期潜力的组合，DeckNet就不仅具有组牌价值，还可能成为一种自动发现高价值训练环境的机制。这对从Classic6扩展到全卡池，可能比单纯提高某套牌的胜率更加重要。