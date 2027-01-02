# Memento 的记忆与动作

[网络索引](../README.md) · [现行协议](../../PROTOCOL.md) · [训练结果](../../experiments/20261230_memento_v3.md) · [研究题与网页回答](research/README.md)

另见 [Entity Memento](ENTITY.md)、[逐字段 Token 字典](ENTITY_TOKENS.md)与[训练记录](../../experiments/20270102_entity_memento.md)。下文说明较早的三版网络。

**为什么要记住自己的点击？** 假设上一拍点了骑士，下一拍看到的手牌仍然可能是点之前的样子。模型知道自己点了什么，却还不知道指令有没有成功。Memento 把自己的操作存进循环记忆，等后续公开画面来确认结果。

## 三版共用的动作路径

1. 策略给出等待、四张手牌、两个技能的分布，以及各手牌的落点分布。采样后保存实际选择的槽位和落点。
2. 下一拍用这个槽位找回**点击当时**的牌或技能特征。出牌时还取回当时的格子特征和坐标。等待只保留动作类别，技能没有落点。把这些信息编码为 128 维动作向量。
3. 把动作向量与当前局面摘要一起送进循环单元。每局重新开始时清空记忆。全程不读取提交成功标记，也没有强制屏蔽刚点过的卡槽。

`Legacy v3` 在[语义输入](../../../python/crrl/models/legacy_v3/cards.py)中另有一个点击位。[Memento 共用实现](../../../python/crrl/models/memento/__init__.py)关闭该位，保留 20 个语义位，包括 1 个全局位、8 张己方卡组、4 张手牌、1 张预告牌、2 个技能和 4 个待执行指令位。无效位用掩码排除。

## 初版 GRU160 与 LSTM160

| 时点 | 数据流 |
|---|---|
| 本拍读入 | 用上拍的槽位和位置取回对应特征，得到 128 维动作向量。加上局面和敌方变化 576 维、卡牌与可见指令 176 维、区域摘要 96 维，合计 976 维。 |
| 更新记忆 | 结合上拍状态得到 160 维输出，映射到 192 维后加到每个有效决策向量。LSTM 另保留 160 维细胞状态。 |
| 做决策 | 两层 Planner 还会读取实体和区域。[策略头](../../../python/crrl/models/legacy_v3/decision.py)先计算落点评分，再比较等待、手牌和技能。 |
| 训练监督 | 对手牌序等辅助头读取 Planner 全局向量。[Dynamics](../../../python/crrl/models/legacy_v3/forecast.py)还读取网格、记忆和采样动作，按[训练目标](../../../python/crrl/training/dynamics.py)预测第 6 或第 8 拍的公开棋盘变化。 |

## Memento v2

```mermaid
flowchart TD
    scene["当前公开局面"] --> tokens["20 个语义位、48 个实体位、12 个区域"]
    tokens --> summary["4 个注意力查询 → 768 维摘要"]
    summary --> memory["GRU256"]
    action["上拍动作 128 维"] --> memory
    prev["上一拍隐状态"] --> memory
    memory --> read["2 个记忆 token"]
    read --> core["两层决策网络"]
    tokens --> core
    scene --> grid["细网格与坐标"]
    grid --> tile["各手牌的落点评分"]
    core --> tile
    tile --> policy["等待、手牌或技能"]
    core --> policy
    core --> value["Actor 价值"]
```

当前画面保留了直达决策网络的细节。GRU 的 256 维限制了跨拍写入的容量，当前局面不需要全部压缩到这 256 维里。下表的 Planner 是[代码](../../../python/crrl/models/memento/v2.py)里的决策层名称，不调用模拟器搜索未来。

| 模块 | 数据流 |
|---|---|
| 局面摘要 | 4 个可学习查询以 4 头注意力读取 20 个语义位、48 个实体位和 12 个区域。无效语义位和实体位被屏蔽。每个查询得到 192 维向量，合计 768 维。 |
| 记忆写入 | 将局面摘要与初版的 128 维上拍动作向量拼接。单个 GRU 接收 896 维输入和上一拍的 256 维状态。 |
| 记忆读取 | 将 GRU 输出投影为两个 192 维记忆向量，分别归一化，追加到当前 20 个语义位之后。两层 Planner 通过注意力读取记忆，仍能访问实体和区域。 |
| 训练监督 | 开启的记牌和算费头直接读取归一化后的 GRU 输出。策略和 Actor 价值头继续使用 Planner。新配方另有动作条件 Dynamics。 |

[监督位置对照](../../experiments/20261230_memento_v2_ab.md)使用 `memento_v2_plan`，将四项记忆监督移到决策层的全局表示。它是 v2 的对照组。

## Memento v3

[v3](../../../python/crrl/models/memento/v3.py)保留单个 GRU256、128 维上拍动作和精细落点路径。变化集中在记忆写入前后的两组注意力层。

| 环节 | v2 | v3 |
|---|---|---|
| 感知 | 细网格包含相邻公开画面差分 | 移除差分。加入位置、可见时长是否已知、时长与部署进度估计 |
| 写入前 | 4 个独立查询从局面读取摘要 | 20 个语义位、48 个实体位、12 个区域和 4 个摘要位共 84 位，一起经过两层自注意力 |
| 写入 | 4×192 维摘要与上拍动作拼接 | 取最后 4 个摘要位，写入尺寸相同 |
| 读出后 | 20 个语义位和 2 个记忆位，还可单独读取实体和区域 | 编码后的前 80 位和 2 个记忆位一起经过两层自注意力 |

可见时长从本席公开追踪到对象开始计算。刚出现与无法确定时长分别编码。部署进度结合可见时长、静态表和部署标记估计。对已经消失的对象，这条路径不会补出它在上一拍中间发生过什么。

## 运行入口

| 版本 | 仓库配置 | 已完成的比较 |
|---|---|---|
| 初版 | [共同配方](../../../configs/actor_compare/memento.cfg) · [GRU](../../../configs/actor_compare/memento_gru/) · [LSTM](../../../configs/actor_compare/memento_lstm/) | [等时和等帧](../../experiments/20261229_memento_classic6.md) |
| v2 | [5090](../../../configs/actor_compare/memento_v2/rtx5090.cfg) · [5080](../../../configs/actor_compare/memento_v2/rtx5080.cfg) · [监督位置](../../../configs/actor_compare/memento_v2_plan/) | [轮转系数](../../experiments/20261230_memento_v2_classic6.md) · [算费与读出](../../experiments/20261230_memento_v2_ab.md) |
| v3 | [5090](../../../configs/actor_compare/memento_v3/rtx5090.cfg) · [5080](../../../configs/actor_compare/memento_v3/rtx5080.cfg) | [三套网络 × 两套配方](../../experiments/20261230_memento_v3.md) |

v2 和 v3 的仓库入口默认使用新配方。5080 配置中的 `equivalent_5090_factor = 0` 表示没有预填通用折算率，各轮用当次校时记录。具体权重以运行目录下的 `config.json` 为准。[初版与 v2 测试](../../../tests/test_memento.py) · [v3 测试](../../../tests/test_memento_v3.py)
