# Legacy v2 的恒定日程、Dynamics 和 PPG

**2026-12-28 至 29 · 已完成**　在这批约 5 h 的 Legacy v2 对照中，恒定配方落后于旧配方。额外预测和分阶段学习也未挽回差距。

| 左方对右方 | 主要变化 | 左方得分率与 95% 区间 |
|---|---|---|
| K873 对 X875 | 学习率改为预热后恒定 1.5e-4，同时改选牌和落点探索 | 35.87%（33.75%–38.12%） |
| D869 对 K873 | PPO 增加早期 Dynamics，权重 0.01 | 42.05%（39.93%–44.13%） |
| P790 对 K873 | 减弱 PPO 辅助监督，每 4 轮加一次 PPG | 41.94%（39.79%–44.10%） |
| PD788 对 P790 | 仅在 PPG 阶段增加早期 Dynamics，权重 0.2 | 44.41%（42.29%–46.56%） |

**适用范围**　P 同时调整了辅助系数和训练阶段。早期预测头与后来[预测第 6、8 拍的动作条件版本](20261229_legacy_v3_dynamics_short.md)不同。K 的学习率和辅助系数也与 Memento 新配方不同。

**复查**　Classic6，种子 642，5090，每行 720 对换边。`data/experiments/20261229_astra_v2_long/results/{timeline,direct}.csv`，PD 在表中记作 Q788。原配置见 `data/experiments/history/` 下各组 `original/config.json`。[配置入口](../../configs/actor_compare/legacy_v2/) · [实验索引](README.md)
