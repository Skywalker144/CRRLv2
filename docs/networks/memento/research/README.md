# Memento 后续研究题

每份题面可以单独交给一个新会话。已发出的 A、B 沿用原题。建议先看 E 和 F，分别决定怎样判断记忆有没有帮助、怎样缩短下一轮实验。C 和 D 可以并行讨论。G、H 对应后续探索与全卡池训练。

| 编号 | 题目 | 已收到的原答或建议文件名 |
|---|---|---|
| A | 记忆与辅助梯度平衡，已发 | [正文](replies/A/Memento-PPO.md) · [参考实现](replies/A/memento_aux.py) · [摘要](replies/B/B.md) |
| B | 动作条件 Dynamics 与 SPR，已发 | [正文](replies/B/Memento_Dynamics.md) · [参考实现](replies/B/memento_dynamics.py) · [摘要](replies/A/A.md) |
| C | [对手只亮两张牌时，如何预测剩下六张](prompts/C-deck-belief.md) | [原答](replies/C.md) |
| D | [让网络自己组牌，如何分离卡组强度和操作水平](prompts/D-decknet.md) | [原答](replies/D.md) |
| E | [记住了对手的牌，策略真的会用吗](prompts/E-memory-use.md) | E-memory-use.md |
| F | [两张不同显卡怎样用最少时间筛出真正更好的改动](prompts/F-experiment-cost.md) | F-experiment-cost.md |
| G | [稀少的法术出手究竟是探索、信用分配还是合理选择](prompts/G-spell-exploration.md) | [原答](replies/G.md) |
| H | [从六套卡组扩到全卡池，应当怎样安排训练分布](prompts/H-open-pool.md) | [原答](replies/H/H.md) · [协议](replies/H/H-driver-protocol.md) · [采样器](replies/H/deck_schedule.py) |
| I | [用最新的模拟器分叉结果复核 Dynamics，设计低成本在线目标](prompts/I-dynamics-review.md) | I-dynamics-review.md |

A、B 两份摘要和配套正文放在交叉的目录中，上表按内容对应，原文件保留。把新回答放入 [replies](replies/README.md) 即可。网页回答是待检验的假设。复核时先看依赖的信息是否可见、对照是否能排除替代解释，再按能否改变下一步决策和验证成本排序。
