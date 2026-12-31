# Board TF v2 赶上了 Legacy TF 吗？

**2026-12-26 · 已完成**　同样训练约 4.3 h，Board TF v2 在这批棋盘网络中表现更好，仍落后于当时的 Legacy TF。下一轮把输入表征的选择开放给各组。

| 左方对右方 | 等效小时 | 换边对数 | 左方得分率 |
|---|---|---:|---:|
| Legacy TF u600 对 Board TF v2 u525 | 4.24 / 4.28 | 252 | 64.38% |
| Legacy TF u600 对 Board TF v1 Plan A u429 | 4.24 / 4.27 | 180 | 66.94% |
| Board TF v2 u525 对 Board TF v1 Plan A u429 | 4.28 / 4.27 | 180 | 56.11% |
| Legacy TF u600 对 Board CNN u398 | 4.24 / 4.28 | 108 | 79.63% |

只看 Board 系列，两版都用旧配方并取 u350 时，v2 对 v1 得分 57.4%（252 对）。这个对照按轮次取点，v2 多用了约 0.4 h。

**复查**　Classic6，种子 642。等时四行均取 5090，见 `data/tmp/classic6_mixed_1226/{direct,timeline}.csv`。同轮对照的 v1 用 5080，得分见 `data/tmp/ablation_1226/eval/h2h_u350/autoelo/REPORT.md`。混合互打各自沿用已发布的观测包与点击规则，结果包含输入与动作处理的差异。[Board 数据流](../networks/board/README.md) · [实验索引](README.md)
