# Actor 网络设计索引

查正在比较的网络，先读 [Memento 各版数据流](memento/README.md)和[六组实测](../experiments/20261230_memento_v3.md)。查早期空间表征，读 [Board 网络](board/README.md)与[棋盘输入](board/INPUT.md)。查代码入口，见[模型注册](../../python/crrl/models/registry.py)。

[Board Memento](board/MEMENTO.md)采用 2+2 个 GridBlock 和 11 个语义节点。第二层 Global 写入 GRU，后两层读取记忆。[首轮训练](../experiments/20270102_board_memento.md)使用现行对战协议，缺费预输入仍是候选规则。

[Entity Memento](memento/ENTITY.md)以当前可见对象为主干，第一层读取上帧对象，第二层更新 GRU，后两层读取一个记忆向量，最后生成落点网格。[Token 字典](memento/ENTITY_TOKENS.md)列出公开字段和生命周期。[首轮实验](../experiments/20270102_entity_memento.md)记录回放、并行调优与长训。

下面按当时的设计轮次整理。`v1/`、`v2/`、`v3/` 是多组网络的三轮设计稿。后来从 Legacy v3 演进出的 Memento 有独立的版本号，均收在 `memento/`。

| 系列 | [第一轮](v1/README.md) | [第二轮](v2/README.md) | [第三轮](v3/README.md) | 后续 |
|---|---|---|---|---|
| Legacy | [原始 GRU](../../python/crrl/models/recurrent_actor.py) | [Legacy v2](v2/designs/legacy_v2.md) | [Legacy v3](v3/designs/legacy_v3.md) | [Memento](memento/README.md) |
| Astra | [Astra](v1/designs/astra.md) | [Astra v2](v2/designs/astra_v2.md) | [Astra v3](v3/designs/astra_v3.md) | |
| Claude | [Claude](v1/designs/claude.md) | [Claude v2](v2/designs/claude_v2.md) | | |
| Gemini | [Gemini](v1/designs/gemini.md) | [Gemini v2](v2/designs/gemini_v2.md) | | |

## 查设计依据

- [Memento 研究题与原答](memento/research/README.md)包含记忆、探索、动力学、实验设计和自主组牌的候选思路。实现情况以[代码](../../python/crrl/models/memento/)为准。
- [第一轮实测](v2/HISTORY.md)是第二轮的设计依据。[第二轮任务](v2/BRIEF.md)与[接口约定](v2/CONTRACT.md)保留了当时的协作分工。
- 网页原稿和本地定稿分开存放。网页提案包括 [Legacy v2](v2/designs/legacy_v2_web.md)、[Astra v3](v3/designs/astra_v3_web.md) 和 [Legacy v3](v3/designs/legacy_v3_web.md)。第三轮原文件 `Astra-v3.md`、`Legacy-v3.md` 各自与同名系列的 `*_web.md` 逐字节相同，归档时各保留一份。

## 阅读历史材料

原目录 `tmp_network`、`network_v2`、`network_v3` 分别归入 `v1`、`v2`、`v3`。各轮的任务、命令、进度和授权描述均为当时记录。复现实验请核对[当前代码](../../python/crrl/models/)、[运行配置](../../configs/actor_compare/)和[复查说明](../../RULES.md)。指向 `data/` 的本机实验产物不会随 Git 同步。
