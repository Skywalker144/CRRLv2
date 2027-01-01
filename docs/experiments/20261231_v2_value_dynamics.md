# 路线 B · 提高 Actor 价值系数能否缩小差距？

**2026-12-31 · A 已完成**　固定 Memento v2，将新配方的 `actor_value_weight` 从 0.0015 提到 0.05，Dynamics 保持 0.04。**A 的价值预测更接近自己的 Critic，但棋力没有稳定提高。** 约 5 小时的三组联合互打中，A 仅领先新配方 4 Elo，仍落后[旧配方](20261230_memento_v3.md) 180 Elo。

## 同预算和等帧互打

V 是新配方，O 是旧配方。约 5 小时取 A1036（5.004 h）、V1050（5.059 h）、O1057（5.004 h）。等帧都取 u900（88,473,600 帧）。两次分别拟合，以各自的 V 为零点。

| 前者对后者 | 约 5 h 得分率（95% 区间） | 等帧得分率（95% 区间） |
|---|---:|---:|
| A 对 V | 52.49%（49.88%–55.09%） | 49.77%（46.06%–53.70%） |
| A 对 O | 24.19%（21.53%–26.74%） | 28.24%（24.54%–31.94%） |
| V 对 O | 27.55%（24.77%–30.32%） | 28.01%（24.31%–31.71%） |

**判读**　约 5 h 时 A 为 +4 Elo（95% 区间 −12 至 +21），O 为 +184。等帧时 A 为 −1，O 为 +162。两次 A 对 V 的得分率区间都覆盖 50%。保留 V 作为新配方对照、O1057 作为五小时棋力对照。[旧配方续训](20261231_memento_v2_old_long.md)另评。

**诊断**　u450–900 每 25 轮采一次，共 19 次。Actor 价值损失的加权梯度范数相对 PPO 策略梯度的中位数，V 为 1.85%，A 为 84.21%，O 为 78.13%。u900 的同一批 8 局机器人轨迹（12,136 个决策点）上，Actor 与自身 Critic 的平均绝对差从 V 的 0.308 降至 A 的 0.175，对手四张手牌全猜对的比例从 61.43% 降至 57.87%。前者衡量两个预测的一致性，无法单独证明决策质量提高。

**怎么比**　Classic6，训练种子 642，D20 与 5 tick 反应延迟。5090 上用标准采样温度和 `bf16_compensated` 换边。约 5 h 从种子 47301 起，每组对阵 432 对，共 2,592 局。等帧从 48301 起，每组 216 对，共 1,296 局。和局计半分，区间按开局对重采样 4,000 次，只反映开局抽样误差。只有一个训练种子，未检验 Dynamics 的独立影响或交互作用。

<details>
<summary>配置、迁移验证与复查路径</summary>

## 实际对照和保留配置

| 组别 | Actor 价值系数 | Dynamics 系数 | 与哪组比 | 状态 |
|---|---:|---:|---|---|
| [对照](../../configs/actor_compare/memento_v2/rtx5090.cfg) | 0.0015 | 0.04 | v2 恒定配方 | 已有 u1050，5.059 h |
| [A](../../configs/memento_v2_value_dynamics/A.cfg) | **0.05** | 0.04 | 对照，单独提高价值系数 | u1036，5.004 h |
| [B](../../configs/memento_v2_value_dynamics/B.cfg) | 0.0015 | **0** | 对照，单独关闭预测 | 本轮不跑 |
| [C](../../configs/memento_v2_value_dynamics/C.cfg) | **0.05** | **0** | B 看价值，A 看关闭预测 | 本轮不跑 |

这里的价值系数是 `actor_value_weight`，Critic 的设置保持不变。C 仍使用新配方的学习率、探索和记牌系数，与完整旧配方有区别。

**可比性**　两台机器都完成了配置检查和多组试算。逐字段对照历史运行的 `config.json`，只有表中两项发生变化。四组 u0 的 77 个公开策略张量都与历史初值逐个相同。历史版本之后增加了跨卡计时、v2 Plan 和 v3 可见时长分支。v2 不开启这些网络分支，PPO 和 Learner 源码与历史版本一致。

**迁移复核**　在 5080 上用历史源码和当前源码分别加载 u1050。取 Classic6 种子 38301 起的 4 局，重放每局前 96 拍的双席公开观测与机器人动作。共 768 个席位决策点，选牌和落点分数、5 个辅助头输出及最后的 9 个状态张量逐值一致。此检查只覆盖这段轨迹的推理，未验证整轮训练能逐步重现。

**预算**　Classic6，种子 642，普通 PPO，零 WAIT 偏置，D20 与 5 tick 反应延迟。5090 从 u0 训练 A，`--equivalent-hours 5`，评测另计。实际 u0 策略文件与对照逐字节一致。目录为 `data/experiments/20261231_v2_value_dynamics/runs/A/`。

**复核配置**　从仓库根目录执行 `bash scripts/run.sh check-config --config configs/memento_v2_value_dynamics/A.cfg`，另两组换成 B、C。`data/experiments/20261231_v2_value_dynamics/checks/` 下的 `plan.json`、`preflight.json`、`v2-parity.log` 分别记录试算、初值和推理核对结果。

**对战记录**　实验目录下的 `results/hours.json` 记录实际等效 5090 纯训练小时，`results/time/joint.json` 与 `results/frames/joint.json` 记录两次拟合和直接对局。各自的 `plan.json` 记录模型摘要和评测参数，`cache_v2/` 保存逐局结果。

**之后再拆**　逐项看算费、对手卡组与轮转、己方轮转。学习率分峰值、预热和衰减，落点熵分强度和衰减，选牌探索分熵或均匀 KL 以及系数。

**复查**　历史 O 和 V 分别在 `data/experiments/20261230_memento_v3/round1/runs/B/` 和 `data/experiments/20261230_memento_v2_classic6/runs/v2/`。从各组 `metrics.jsonl` 的 `learn.aux_grad` 取范数乘当次系数，再除以 `policy_norm`。各比例不能相加。固定轨迹见各组 `probe_metrics.jsonl` 的 u900（种子 37301）。[梯度计算](../../python/crrl/training/learner.py)

</details>

[实验索引](README.md)
