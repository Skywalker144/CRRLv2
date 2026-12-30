# Actor 网络设计索引

按设计轮次查阅原始任务、网页提案和本地实现说明。横向比较同一系列时，可以从下面的表格直接跳到各版定稿。

| 系列 | [第一轮](v1/README.md) | [第二轮](v2/README.md) | [第三轮](v3/README.md) | 后续 |
|---|---|---|---|---|
| Legacy | [原始 GRU](../../python/crrlv2/models/recurrent_actor.py) | [Legacy v2](v2/designs/legacy_v2.md) | [Legacy v3](v3/designs/legacy_v3.md) | [Memento](memento/README.md) |
| Astra | [Astra](v1/designs/astra.md) | [Astra v2](v2/designs/astra_v2.md) | [Astra v3](v3/designs/astra_v3.md) | |
| Claude | [Claude](v1/designs/claude.md) | [Claude v2](v2/designs/claude_v2.md) | | |
| Gemini | [Gemini](v1/designs/gemini.md) | [Gemini v2](v2/designs/gemini_v2.md) | | |

## 查设计依据

- [早期棋盘网络](../ACTOR.md)记录 Board 系列的公开输入、空间坐标和策略头。[公开棋盘协议](../BOARD.md)说明字段的可见性。
- [第一轮实测](v2/HISTORY.md)是第二轮的设计依据。[第二轮任务](v2/BRIEF.md)与[接口约定](v2/CONTRACT.md)保留了当时的协作分工。
- 网页原稿和本地定稿分开存放。网页提案包括 [Legacy v2](v2/designs/legacy_v2_web.md)、[Astra v3](v3/designs/astra_v3_web.md) 和 [Legacy v3](v3/designs/legacy_v3_web.md)。第三轮原文件 `Astra-v3.md`、`Legacy-v3.md` 各自与同名系列的 `*_web.md` 逐字节相同，归档时各保留一份。

## 阅读历史材料

原目录 `tmp_network`、`network_v2`、`network_v3` 分别归入 `v1`、`v2`、`v3`。各轮的任务、命令、进度和授权描述均为当时记录。复现实验请核对[当前代码](../../python/crrlv2/models/)、[运行配置](../../configs/actor_compare/)和[复查说明](../../RULES.md)。指向 `data/` 的本机实验产物不会随 Git 同步。
