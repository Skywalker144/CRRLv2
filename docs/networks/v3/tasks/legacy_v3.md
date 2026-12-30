# Legacy v3 · 怎样给高样本效率的 Actor 更好的公开表征？

你是 `legacy_v3` 的独立设计者。先读 [AGENTS.md](../../../../AGENTS.md) 和[共同要求](../README.md)。目标是在保住 Legacy v2 等帧实战和记牌优势的同时，提高单位训练时间的棋力。选择一个首选方案，写入 `docs/networks/v3/designs/legacy_v3.md`。允许从 Astra v2 移植有效机制，也可以提出更简单的方案。

## 需要解释的现象

[Legacy v2](../../../../python/crrlv2/models/legacy_v2/__init__.py) 沿用 strict V4，主要删除了原版三处逐格 MLP。它的 GRU 宽度只有 160，却在约 5 等效小时的[固定轨迹](../../../../data/tmp/night_v2_1227/eval/memory.json)上达到四张全对 61.31%、下一张 55.37%、圣水 MAE 0.685。Astra v2 对应为 48.13%、46.48%、1.386。Legacy v2 在同时间只训练了对方约 71% 的帧数。请分析它的表示、时序和成本如何共同影响这些结果。

需要分别核实三类问题，按实证价值选择主攻点。

| 问题 | 已知事实 | 设计时要回答 |
|---|---|---|
| 己方当前未显示的牌 | [八卡清单](../../../../sim/src/pack_v4_global.hpp)含排序后的身份和资格。[严格队列](../../../../sim/src/pack_v4.hpp)只给一张预告。原版把完整清单压在一个元信息行里。 | 能否像 [Board 的八卡表示](../../../../python/crrlv2/models/board_player.py)一样保留每张牌的身份、静态属性和可见状态？补牌空槽、镜像、显示身份变化和上次点击如何处理？ |
| 两拍之间的公开信息 | V4 快照可能漏掉空地小电。[Board 记录](../../../../sim/src/pack_board.hpp)含可见时长、短时痕迹和区域覆盖，见[验证](../../../../tests/test_board_native.py)。 | 哪些证据可由 V4 历史恢复，哪些必须换输入？怎样区分视觉效果和隐藏的来源卡牌？ |
| 拥挤和截断 | [V4 打包](../../../../sim/src/pack_v4_entities.hpp)保留 6 个塔位，另有 42 个槽供非塔单位、建筑、投射物和区域共享。[32 局统计](../../../../data/tmp/night_v2_1227/occupancy.json)中，非塔对象中位数 4、P99 为 15、最多 23，未触及上限。 | 若扩容，先说明在哪些自博弈场景会有收益，以及空槽、注意力矩阵和冻结推理的成本。机器人样本未覆盖所有拥挤局面。 |

## 互相借鉴的切入点

1. 从 [V4 解码和 Planner](../../../../python/crrlv2/models/apex.py)、[时序棋盘](../../../../python/crrlv2/models/spatial.py)、[记忆写入](../../../../python/crrlv2/models/recurrent_actor.py)追踪公开实体如何接触邻居、局部历史和最终策略。标明预计需要保护的路径及验证方法。对照 [V2 设计](../../v2/designs/legacy_v2.md)。
2. 阅读 [Astra 的八卡与记忆](../../../../python/crrlv2/models/astra_v2/__init__.py)、[对象与空间编码](../../../../python/crrlv2/models/astra_v2/arena.py)、[落点头](../../../../python/crrlv2/models/astra_v2/decision.py)。从身份绑定、按需查询、不同类型记录的计算分配等机制中选值得借用的部分，给出取舍。无需把所有 Board 记录放进完整自注意力。
3. 比较两种可行路径再选一条。保留 V4 时，可只重组现有公开字段并保留动作语义。若改用 Board v2，可研究保留 Legacy 实体与时序优势的轻量适配，标明点击规则、公开信息和计算开销的共同变化，给出能隔离关键变量的最小对照。不得从缺失字段猜出真实牌序或直接拼接两包。

## 交付与验证

给出一张字段来源表，说明公开时点、不可见值、输入形状及去向。跟踪一次出牌从画面、记忆到选牌与落点的全过程，说明设计如何处理牌未显示、攻击弹道与瞬时特效。选择对照时把纯提速、表征变化、动作规则变化分清。若采用新包，写清如何在可见信息匹配时验证差异。

规划等时直打 Legacy v2、等帧记牌和分卡组回归，尤其检查旧优势是否退化。列出预期最昂贵的算子，给出可接受成本和撤回条件。沿用 V4 时参考 [RecurrentActor](../../../../python/crrlv2/models/recurrent_actor.py) 的外层和 [registry](../../../../python/crrlv2/models/registry.py) 的冻结参数接口。采用 Board 时说明与 [BoardPlayer](../../../../python/crrlv2/models/board_player.py) 的分工。获准实现时只写自己的 `python/crrlv2/models/legacy_v3/`、`tests/test_legacy_v3_actor.py`、设计稿及 `data/tmp/legacy_v3/`。
