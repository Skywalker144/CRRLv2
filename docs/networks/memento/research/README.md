# Memento 研究题与网页原答

九组回答均已收齐。这里保留提出假设时的材料，参考代码未自动接入训练。实际采用的方案看[Memento 数据流](../README.md)，验证结论看[实验记录](../../../experiments/README.md)。

| 编号 | 题目 | 原答与附件 |
|---|---|---|
| A | 记忆与辅助梯度平衡 | [正文](replies/A/Memento-PPO.md) · [参考实现](replies/A/memento_aux.py) · [摘要](replies/B/B.md) |
| B | 动作条件 Dynamics 与 SPR | [正文](replies/B/Memento_Dynamics.md) · [参考实现](replies/B/memento_dynamics.py) · [摘要](replies/A/A.md) |
| C | [对手只亮两张牌时，如何预测剩下六张](prompts/C-deck-belief.md) | [原答](replies/C.md) |
| D | [让网络自己组牌，如何分离卡组强度和操作水平](prompts/D-decknet.md) | [原答](replies/D.md) |
| E | [记住了对手的牌，策略真的会用吗](prompts/E-memory-use.md) | [原答](replies/E/E.md) · [实验设计](replies/E/E-memory-use.md) · [参考实现](replies/E/e_memory_audit.py) |
| F | [两张不同显卡怎样用最少时间筛出真正更好的改动](prompts/F-experiment-cost.md) | [原答](replies/F/F.md) · [协议](replies/F/Classic6-protocol.md) · [参考实现](replies/F/classic6_race.py) |
| G | [稀少的法术出手究竟是探索、信用分配还是合理选择](prompts/G-spell-exploration.md) | [原答](replies/G.md) |
| H | [从六套卡组扩到全卡池，应当怎样安排训练分布](prompts/H-open-pool.md) | [原答](replies/H/H.md) · [协议](replies/H/H-driver-protocol.md) · [采样器](replies/H/deck_schedule.py) |
| I | [用当时的模拟器分叉结果复核 Dynamics，设计低成本在线目标](prompts/I-dynamics-review.md) | [原答](replies/I.md) |

A、B 两份摘要和配套正文放在交叉的目录中，上表按内容对应，原文件保留。把新回答放入 [replies](replies/README.md) 即可。网页回答是待检验的假设。复核时先看依赖的信息是否可见、对照是否能排除替代解释，再按能否改变下一步决策和验证成本排序。
