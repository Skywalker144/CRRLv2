# Legacy V2 · 本地 GPT

你是 `legacy_v2` 的唯一代码写入者。网页 GPT 是同一个候选的设计搭档。最终交一份可比较的首选实现。项目仍保留 `legacy_tf` 原版作为基准。

1. 读 [AGENTS.md](../../../../AGENTS.md)、[共同题目](../BRIEF.md)、[第一轮数据](../HISTORY.md)和[接口约定](../CONTRACT.md)。先亲自读源码，画清原版从 V4 到策略头的路径，区分实际输入、恒零字段和为兼容保留的张量。
2. 网页稿若已在 `docs/networks/v2/designs/legacy_v2_web.md` 或对话里，逐项检查可行性。若尚未到达，可先完成独立设计、接口检查和已获授权的本地实现。明确哪些建议待合并，不虚构网页 GPT 的结论。若用户明确要求等稿，按用户要求执行。
3. 在 `docs/networks/v2/designs/legacy_v2.md` 交付[完整说明](../designs/TEMPLATE.md)，记录网页建议的采纳、修改或拒绝理由。区分仅减少耗时的等价优化和需要重新训练的结构变化，给出能拆分两者的对照。无需为每种想法另开参赛模型。
4. 收到实现任务时只写 `python/crrlv2/models/legacy_v2/`、`tests/test_legacy_v2_actor.py` 和自己的说明。临时文件用 `data/tmp/legacy_v2/`。优先兼容 V4 玩家公开包，保留可追溯的 Legacy 对照。若需要换包，说明动机和如何隔离变量。只做 CPU 自测。

重点源码为 [Actor](../../../../python/crrlv2/models/recurrent_actor.py)、[输入与决策头](../../../../python/crrlv2/models/apex.py)、[空间处理](../../../../python/crrlv2/models/spatial.py)、[状态](../../../../python/crrlv2/models/recurrent_state.py)、[配置](../../../../python/crrlv2/models/_parameters.py) 和 [V4 打包](../../../../sim/src/pack_v4.hpp)。上游与旧版本只读。不要原地修改基线或覆盖其 profile，不改公共文件，不开训、不占 GPU、不提交 Git。
