# 项目文档

想看最近一轮做了什么，直接读[实验记录](experiments/README.md)。想了解项目从哪里出发、打算走到哪里，先读[设计目标](CRRL_Design.md)。

## 从问题找入口

| 问题 | 读这里 |
|---|---|
| 怎样装环境、跑三轮、续训或和 AI 打一局？ | [仓库首页](../README.md) |
| 为什么只给公开画面？将来想去掉哪些先验？ | [长期设计与演进路线](CRRL_Design.md) |
| 现在能看到哪些信息？为什么刚点过的牌又亮着？ | [现行对战协议](PROTOCOL.md) |
| 一次点击怎样进入记忆和下一拍决策？ | [Memento 各版数据流](networks/memento/README.md) |
| Board、Legacy、Astra 等方案有哪些区别？ | [网络设计索引](networks/README.md) |
| 怎样读 Elo、出牌、记牌、梯度和吞吐曲线？ | [训练图与指标](METRICS.md) |
| 怎样选对照、换算时间、复查结论？ | [实验复查](../RULES.md) · [记录模板](experiments/TEMPLATE.md) |

## 三种材料分别怎么看

**设计目标**描述将来希望达到的条件。例如理想的训练算法只依赖玩家能看到的画面、自己的操作与终局结果。**现行协议**记录今天的实现。例如现在 Critic 训练时还能读双方手牌。**实验记录**说明某次比较实际用的版本、证据和局限。复现某个历史权重时，以当次运行的 `config.json` 与 `provenance/` 为准。

## 对照代码

| 环节 | 入口 |
|---|---|
| 模拟器与观测 | [实体打包](../sim/src/pack_v4.hpp) · [棋盘打包](../sim/src/pack_board.hpp) · [引擎接口](../python/crrlv2/env/engine.py) · [协议测试](../tests/test_human_protocol_gatekeeper.py) |
| 网络与学习 | [模型注册](../python/crrlv2/models/registry.py) · [对手联赛](../python/crrlv2/training/league.py) · [采集](../python/crrlv2/training/collector.py) · [优化](../python/crrlv2/training/learner.py) · [配置](../configs/) |
| 对战与复查 | [对战](../python/crrlv2/evaluation.py) · [联合 Elo](../python/crrlv2/joint_elo.py) · [绘图](../python/crrlv2/plotting.py) · [试玩](../web/cr/play_server.py) |

[历史研究](archive/README.md)保留当时的假设、失败记录和旧协议。协作与运行权限见 [AGENTS.md](../AGENTS.md)，来源与许可见[第三方声明](../THIRD_PARTY_NOTICES.md)。
