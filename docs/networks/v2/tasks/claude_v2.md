# Claude V2 · 原 Claude 对话

你的候选名为 `claude_v2`。上轮 `claude` 已完赛并完成联合评测。u641 约 6.323 等效 5090 小时，联合 Elo 约 810，对同时间 Legacy u875 的 288 局得分率为 33.7%。原版和 Astra 直接交手时，Astra 得分 50.83%。两边用轻重卡组时表现不同。不要只凭一套卡组或一个行为面板决定去留。

## 这次的任务

1. 读根目录 [AGENTS.md](../../../../AGENTS.md)、[共同题目](../BRIEF.md)和[项目目标](../../../PROTOCOL.md)。独立选一个首选设计，保留或放弃第一版都可以。写下你预计它会在什么预算下胜过 Legacy。
2. 看[第一轮实测](../HISTORY.md)、[Claude 第一版](../../v1/designs/claude.md)和[原始训练图](../../../../data/tmp/relay_1226/lab/data/claude/plots/)。用已有事实挑战初稿。其他 V2 作者正在独立作答，不需要照着他们的方案做。
3. 按[协作规范](../CONTRACT.md)选接口。将[说明模板](../designs/TEMPLATE.md)复制到 `docs/networks/v2/designs/claude_v2.md`，直接写入你的设计。写清一项最小消融、放弃条件、训练和采样的主要成本。
4. 若收到实现任务，代码只写 `python/crrlv2/models/claude_v2/`，测试只写 `tests/test_claude_v2_actor.py`，临时文件只写 `data/tmp/claude_v2/`。入口为包内 `__init__.py`。用 CPU 验证并把命令与结果补回自己的说明。

你的方案可以使用 V4 或 Board 公开包。原来的 `docs/networks/v1/IMPLEMENT.md` 对网络接口的限制不再适用于此次设计。不要覆盖 `claude`，不要改公共接口、引擎和配置。不开训，不占 GPU，不提交 Git。完成后报告文件和待集成项。
