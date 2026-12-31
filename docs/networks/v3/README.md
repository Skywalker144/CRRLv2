# 第三轮网络设计 · 两个独立的 Astra 对话

本轮在本机选出后续算法实验使用的 Actor。双方各交一个首选方案，可以互相借鉴两套 V2 的源码和结果。新方案分别从不同起点出发，各自说明借了什么、保住了什么，以及什么结果会推翻自己的判断。

## 实现入口

两份设计稿保留评审时的状态。两套 V3 已接入训练、快照发布和评测，V2 仍可独立运行。

| 模型 | 实现及单测 | RTX 5090 | RTX 5080 |
|---|---|---|---|
| Astra v3 | [GRU 和有序记忆](../../../python/crrlv2/models/astra_v3/__init__.py) · [测试](../../../tests/test_astra_v3_actor.py) | [配置](../../../configs/actor_compare/astra_v3/rtx5090.cfg) | [配置](../../../configs/actor_compare/astra_v3/rtx5080.cfg) |
| Legacy v3 | [八卡、实体与一拍差分](../../../python/crrlv2/models/legacy_v3/) · [测试](../../../tests/test_legacy_v3_actor.py) | [配置](../../../configs/actor_compare/legacy_v3/rtx5090.cfg) | [配置](../../../configs/actor_compare/legacy_v3/rtx5080.cfg) |

两卡按模型分别测了 Actor、Critic 微批、价值推理批和冻结对手图缓存。对照见[双卡调参](../../../data/tmp/tune_v3_1228/pairs.csv)。[早期校时](../../../data/tmp/tune_v3_1228/calibration.json)使用两卡 u2–u7 的相同轮次，每轮取 `wall_s - commit_s`。5080 的纯训练时间乘以同一模型的 5090 总秒数与 5080 总秒数之比，得到等效 5090 时间。正式训练到中期可用同一快照在 5090 回放重新校时，另留 u750 等帧比较。[双机短测](../../../data/tmp/verify_v3_1228/)只用于检查续训和评测兼容性，里面的快照和对局不进入正式天梯。

[Legacy v2 长程配方对照](../../../configs/actor_compare/legacy_v2/rtx5090_constant.cfg)继承[只改学习率的对照](../../../configs/actor_compare/legacy_v2/rtx5090_constant_lr.cfg)。Actor 预热 50 轮后固定为 1.5e-4，Critic 仍取两倍。条件选牌用合法手牌均匀分布到当前策略的归一化 KL，权重 0.002。选牌熵和 WAIT 熵权重为零，落点归一化熵权重固定为 0.002。与旧 X875 比较时，同为 86,016,000 帧的 u875 可以检验整套改动。两套 V3 的网络对照仍沿用下面的旧配方。

## 网页端设计，本地复核和实现

并行开两个网页对话，每个对话只粘贴对应文件的全文。两份题目都已包含两套 V2 架构、实验数据、真实运行成本、接口与协议，不需要提供仓库、训练权重或另一份题目。先独立作答，避免后写的一份被第一份方案带偏。

| 网页端完整提示词 | 网页原稿回存路径 | 本地复核与定稿 |
|---|---|---|
| [Astra v3](web/astra_v3.md) | `docs/networks/v3/designs/astra_v3_web.md` | `docs/networks/v3/designs/astra_v3.md` |
| [Legacy v3](web/legacy_v3.md) | `docs/networks/v3/designs/legacy_v3_web.md` | `docs/networks/v3/designs/legacy_v3.md` |

网页回答回来后，可以把下面对应的一段连同回答正文发给本地 GPT。也可以先把原稿放在表中路径，直接发对应的一段。

**本地接手 Astra v3**

> 你负责 astra_v3。读 AGENTS.md、docs/networks/v3/README.md 和 docs/networks/v3/tasks/astra_v3.md。网页原稿见 docs/networks/v3/designs/astra_v3_web.md，若我随消息附上原稿且文件尚不存在，请把原稿完整保存到该路径。原稿只作设计参考。按下方的本地复核原则独立评审，重点核对记忆写入、跨拍状态、辅助梯度和部署策略如何使用信息。把首选实现方案、预算和验收写进 docs/networks/v3/designs/astra_v3.md。按我已授权的范围继续。

**本地接手 Legacy v3**

> 你负责 legacy_v3。读 AGENTS.md、docs/networks/v3/README.md 和 docs/networks/v3/tasks/legacy_v3.md。网页原稿见 docs/networks/v3/designs/legacy_v3_web.md，若我随消息附上原稿且文件尚不存在，请把原稿完整保存到该路径。原稿只作设计参考。按下方的本地复核原则独立评审，逐项核对公开字段、V4 与 Board 的点击语义、状态开销和冻结推理。把首选实现方案、预算和验收写进 docs/networks/v3/designs/legacy_v3.md。按我已授权的范围继续。

**本地复核原则**

- 先用真实源码核对假设，给出最强反例。对关键建议逐项写明采纳、修正或拒绝的依据。保留网页原稿，批注和实现记录写在本地稿。
- 本地负责把方案做实。实现授权范围内可以优化投影合并、张量布局、静态索引和临时内存等，用固定输入检查 logits、末状态、梯度和混合精度误差。数学等价仍可能有 BF16 舍入差异。
- 若需改变可用信息、点击规则、记忆更新、梯度路径或损失，写明改变了哪个假设、理由与可拆分的对照。按用户确认的设计实现，不能把这种变化混进等价提速。保留可验证的 V2 对照。

## 备选流程 · 直接交给本地对话独立设计

**对话 A · [Astra v3](tasks/astra_v3.md)**

> 你负责 astra_v3。请读 AGENTS.md、docs/networks/v3/README.md 和 docs/networks/v3/tasks/astra_v3.md，核对两套 V2 的实现，独立设计一版能在相同训练时间内打赢 Astra v2 的网络。把设计直接写入 docs/networks/v3/designs/astra_v3.md。先给出首选方案、成本和验收方法，按当前授权范围交付。

**对话 B · [Legacy v3](tasks/legacy_v3.md)**

> 你负责 legacy_v3。请读 AGENTS.md、docs/networks/v3/README.md 和 docs/networks/v3/tasks/legacy_v3.md，核对两套 V2 的实现，独立设计一版改进 Legacy v2 表征、能保住样本效率并提高等时棋力的网络。把设计直接写入 docs/networks/v3/designs/legacy_v3.md。先给出首选方案、成本和验收方法，按当前授权范围交付。

## 确认设计后的本地实现

两路可以用同一份[设计模板](designs/TEMPLATE.md)。用户选定方案后，可给相应对话发以下实现指令。

> 我同意按这份设计实现你负责的 V3 候选。在题目指定的独立路径写入 Actor 和单测，跑本地 CPU 自测，把结果、未测项和公共接入清单补回自己的设计稿。保留旧模型，不改公共文件、不开训、不提交 Git。

## 共同起点

本机的 [Astra v2](../../../python/crrlv2/models/astra_v2/) 和 [Legacy v2](../../../python/crrlv2/models/legacy_v2/) 已跑完 Classic6 单种子实验。下表为同批开局换边的[独立确认赛](../../../data/tmp/night_v2_1227/confirm/direct.csv)，每行 1,296 对、2,592 局。得分率从 Astra 视角计算，和局计半分。括号是按开局对计算的 95% 区间。

| 比较方法 | Astra v2 | Legacy v2 | Astra 得分率 |
|---|---|---|---|
| 等效 5090 纯训练时间约 5 小时 | A1225，4.958 h，120.42M 帧 | X875，4.998 h，86.02M 帧 | 53.11%（51.23–54.96%） |
| 等有效训练帧 73.728M | A750，2.959 h | X750，4.248 h | 44.44%（42.59–46.26%） |

两者都在等时直接互打中赢过原版 Legacy。Astra 的等时优势集中在有 log-bait 的开局。任一席含该套牌时得分率为 68.94%，两席均无时为 46.14%，见[按开局拆分](../../../data/tmp/night_v2_1227/confirm/deck_presence.csv)。这是现有策略的差异，不能据此给特定卡牌或套牌加规则。

快照和结果在本机 `data/tmp/night_v2_1227/`。Astra 来自 5080，Legacy 来自 5090，时钟见[换算记录](../../../data/tmp/night_v2_1227/eval/schedule.json)。[Astra 训练图](../../../data/tmp/night_v2_1227/mirror/data/astra_v2/plots/)和 [Legacy 训练图](../../../data/tmp/night_v2_1227/lab/data/legacy_v2/plots/)含完整运行尾段。上述等时比较使用指定快照，不能直接取最后一次更新。资料缺失时按表中数据设计，并注明没有复核的部分。

## 共同实验条件

- 遵守 [AGENTS.md](../../../AGENTS.md)、[玩家视角](../../PROTOCOL.md)和[实验复查](../../../RULES.md)。开局快进 80 tick，首拍空白，每 5 tick 决策，观察延迟 5 tick，D20 提交，逐席隔离，逐局重置。上一拍的己方点击只代表意图。沿用所选公开包的字段和点击语义。新增字段、组合两包或更改动作规则单列提案。
- 从随机权重学习。初始 WAIT 偏置为零，不引入人类战术、出牌概率目标、人工记牌器、圣水先验、专家动作或预训练权重。允许用公开规则和几何关系构造表征。对手真实手牌、牌序和圣水只用于已有延迟监督或离线打分，不得进入 Actor。
- 用 [V2 比较配方](../../../configs/board_v2_ablation/old_recipe.cfg)，对照实际 [Astra 配置](../../../data/tmp/night_v2_1227/mirror/data/astra_v2/config.json)和 [Legacy 配置](../../../data/tmp/night_v2_1227/lab/data/legacy_v2/config.json)。Classic6，首个复现种子 642，98,304 帧/轮，BPTT 32，固定 PPO、Critic、辅助损失、联赛、有效批和优化步数。可分别调微批和图缓存。算法建议留给下一阶段。
- Actor 学习率 40 轮线性预热至 1.5e-4，保持至 24M 帧，余弦降到 120M 帧的 1.5e-5 后保持。Critic 为两倍。选牌条件熵 0.006，均匀 KL 和 WAIT 熵均为 0。落点熵从 0.008 分段衰减至 0.0005。EMAgnet 0.01，衰减 0.995。[基线默认值](../../../configs/baseline/ppo.cfg)与此不同。等时时两网所处的学习率阶段可能不同，务必补等帧对照。

## 怎样判断设计有用

1. 各自先对阵自己的 V2，再与另一路优胜者交手。建议沿用约 5 等效小时和 73.728M 帧两个观察点，另看中间快照。预算待定。先看同开局换边直接得分率、按开局对重采样区间和分卡组结果。联合 Elo 仅用同条件真实交手连接，混合公开包沿用独立评测，保留各自点击规则。改包后明确整套策略的比较范围。
2. 以热态整轮时间计成本，含采样、冻结对手、Actor 反向和 Critic。换卡时按每个模型在两卡上相同工作的秒/轮校准。等效 5090 秒数 = 实际训练秒数 × 该模型的 5090 秒/轮 ÷ 实际卡秒/轮。评测、绘图和传输另计。
3. 记牌、算费、行为和吞吐用于解释结果。说明一个能拆开因果的最小对照，以及出现哪种结果会放弃设计。按局统计探针不确定性，开发评测避开留出种子。单个训练种子的区间只反映对局采样波动，入围后建议换种子复核。

## 文件分工和交付

任务卡只指定自己的 `<name>`。开始前检查 `git status --short` 和已有文件。两位作者共读 V2 和公共代码，互不依赖对方的 V3 实现。直接建立自己的设计文件，写清数据流、张量和状态、计算开销、最小消融、风险和接入点。设计阶段按仓库约定先说明方案、预算和验收，核心改动由用户决定。

| 内容 | 各自的写入范围 |
|---|---|
| 网页原稿、设计和自测记录 | `docs/networks/v3/designs/<name>_web.md` 仅用于首次保存原稿，修订写入 `docs/networks/v3/designs/<name>.md` |
| 获准实现后的候选包 | `python/crrlv2/models/<name>/`，入口 `__init__.py` |
| 独立测试和临时产物 | `tests/test_<name>_actor.py`、`data/tmp/<name>/` |

两路共用的注册、状态分派、训练配置、引擎和公共测试由集成者统一处理。保留 V2、来源头、许可证和他人改动。任务卡本身不授权开训、占用 GPU、变更协议或提交 Git。

实现时参考 [BoardPlayer](../../../python/crrlv2/models/board_player.py)、[V4 Actor](../../../python/crrlv2/models/recurrent_actor.py) 和 [ActorOutput](../../../python/crrlv2/models/apex.py)。支持 T=1 和分段重放，返回有限 FP32 动作分数 `[B,T,7]`、落点分数 `[B,T,4,576]` 和已启用的辅助头。训练与无辅助头部署保持主干一致。列出部署参数、辅助参数、每席状态字节数、主要中间张量和 BF16、CUDA Graph 风险。独立测试覆盖空拍、重置、隔离、未来扰动、逐步与分段一致性、镜像、掩码、梯度和辅助开关。CUDA 和端到端验证另列已测与待测项。
