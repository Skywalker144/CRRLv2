# Memento 的记忆与动作

[后续研究题与网页回答](research/README.md)

[网络索引](../README.md) · [Legacy v3 设计](../v3/designs/legacy_v3.md) · [Memento 实现](../../../python/crrlv2/models/memento/__init__.py) · [验收用例](../../../tests/test_memento.py)

Memento 继承 [Legacy v3 主干](../../../python/crrlv2/models/legacy_v3/__init__.py)，保留公开实体、细网格和相邻画面的变化。自己的点击通过循环记忆进入下一拍，旧的独立点击向量槽关闭。

## 初版 GRU160 与 LSTM160

| 时点 | 数据流 |
|---|---|
| 上一拍采样后 | 保存实际选择的槽位和落点，以及当时的手牌、格子特征。动作意图不包含引擎回执。 |
| 本拍读入 | 用上拍的槽位和位置取回对应特征，得到 128 维动作向量。加上局面和敌方变化 576 维、卡牌与可见指令 176 维、区域摘要 96 维，合计 976 维。 |
| 更新记忆 | 结合上拍状态得到 160 维输出，映射到 192 维后加到每个有效决策向量。LSTM 另保留 160 维细胞状态。 |
| 做决策 | 两层 Planner 还会读取实体和区域。[策略头](../../../python/crrlv2/models/legacy_v3/decision.py)先计算落点评分，再比较等待、手牌和技能。 |
| 训练监督 | 对手牌序等辅助头读取 Planner 全局向量。[Dynamics](../../../python/crrlv2/models/legacy_v3/forecast.py)还读取网格、记忆和采样动作，按[训练目标](../../../python/crrlv2/training/dynamics.py)预测第 6 或第 8 拍的公开棋盘变化。 |

## [Memento v2](../../../python/crrlv2/models/memento/v2.py)

| 模块 | 数据流 |
|---|---|
| 局面摘要 | 4 个可学习查询以 4 头注意力读取 20 个语义位、48 个实体位和 12 个区域。无效语义位和实体位被屏蔽。每个查询得到 192 维向量，合计 768 维。 |
| 记忆写入 | 将局面摘要与初版的 128 维上拍动作向量拼接。单个 GRU 接收 896 维输入和上一拍的 256 维状态。 |
| 记忆读取 | 将 GRU 输出投影为两个 192 维记忆向量，分别归一化，追加到当前 20 个语义位之后。两层 Planner 通过注意力读取记忆，仍能访问实体和区域。 |
| 训练监督 | 对手卡组、对手牌序、对手圣水和己方牌序直接读取归一化后的 GRU 输出。策略和 Actor 价值头继续使用 Planner，Dynamics 仍以采样动作为条件。 |

## 运行入口

两版使用[共同配方](../../../configs/actor_compare/memento.cfg)。设备配置分为 [GRU 5090](../../../configs/actor_compare/memento_gru/rtx5090.cfg)、[GRU 5080](../../../configs/actor_compare/memento_gru/rtx5080.cfg)、[LSTM 5090](../../../configs/actor_compare/memento_lstm/rtx5090.cfg) 和 [LSTM 5080](../../../configs/actor_compare/memento_lstm/rtx5080.cfg)。本地运行、校时和续训信息见[首次 Classic6 实验](../../../data/experiments/20261229_memento_classic6/README.md)。

[原 GRU 系数对照](../../../configs/actor_compare/memento_gru/rtx5080_cycle.cfg)只将对手牌序系数从 0.003 提高到 0.012。[v2 的 5090 配置](../../../configs/actor_compare/memento_v2/rtx5090.cfg)使用相同的 0.012，沿用初版并行参数。v2 的 5080 速度比尚未校准。比较时先看两组初版 GRU，再看同系数下初版与 v2 的差异。后者同时涉及摘要、宽度、记忆读取和辅助头。
