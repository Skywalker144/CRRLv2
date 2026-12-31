# 初版 Memento 用 GRU160 还是 LSTM160？

**2026-12-29 · 已完成**　这次等时间和等帧数的直接交手都偏向 GRU。下一轮保留 GRU，单独排查两版共有的记牌问题。

| 比较条件 | GRU 对 LSTM | GRU 得分率与 95% 区间 |
|---|---|---|
| 等时，4.51 h 对 4.52 h | M950 对 B1050，216 对 | 59.95%（56.25%–63.66%） |
| 等帧，103.22M 帧 | M1050 对 B1050，144 对 | 56.60%（51.39%–61.46%） |

两项比较共用一份 LSTM 权重。单种子和早期跨卡校时限制了结论，尚不能推断更大宽度或不同配方的结果。

**复查**　Classic6，种子 642，GRU 在 5090、LSTM 在 5080，按各自短测校时。`data/experiments/20261229_memento_classic6/` 下 `runs/gru/`、`runs/lstm/`、`results/calibration.json` 与 `history_lstm_u1050/results/{direct,timeline}.csv`。[初版网络](../networks/memento/README.md) · [实验索引](README.md)
