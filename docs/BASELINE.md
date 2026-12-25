# 3M 基线的训练与评测

三套配置都从随机参数开始，共享同一套优化参数，分开拟合 Elo。训练和周期评测使用各自的卡组池。

| 入口 | 双方卡组 |
|---|---|
| [baseline](../configs/baseline/run.cfg) | `full900`，双方各自均匀抽取一套标准训练卡组。900 套合计覆盖 124 张基础卡，启用七卡和八卡排除，不加单卡变异 |
| [baseline_classic6](../configs/baseline_classic6/run.cfg) | 六套经典卡组，训练时 36 种有序组合等概率，镜像概率为 1/6 |
| [baseline_xbow](../configs/baseline_xbow/run.cfg) | `fixed`，双方均用速弩 |

| 训练中使用什么 | 默认 | 范围 |
|---|---|---|
| 人工动作先验 | 否 | 不设置等待偏置，不加控费 KL 或满费惩罚 |
| 特权辅助监督 | 是 | 对手卡组、循环位置、圣水，仅用于损失 |
| 特权 Critic | 是 | 当前双方状态，输出主价值和胜负得分 |
| EMAgnet | 是 | `emagnet_weight = 0.01`，每个有效 PPO epoch 更新一次参考策略 |
| 辅助梯度诊断 | 是 | `aux_grad_every = 25`，每 25 轮抽一个微批 |
| PPG 额外训练阶段 | 否 | `ppg_every = 0` |

**三项人工战术先验保持关闭。** 选牌探索对所有合法手牌一视同仁。学习率、探索正则和训练期真值监督仍是研究变量。强度结论要看相同协议下的换边实战。

## 一轮训练在做什么

1. 采集时固定 Actor 与 Critic。每个 Bank 有 4 个分片，每片 128 个环境，其中一半为当前策略自博弈，另一半对历史策略。双 Bank 交错采 128 拍，每个 Bank 推进 64 拍。每轮最多有 4 × 128 × (128 + 64) = **98,304 个有效学习席决策**。学习席指当前 Actor 控制且用于 PPO 的一方。当前对当前，两边都学。当前对冻结历史，只有当前这一边学。两类对局各占一半时，两类样本之比约为 2∶1。
2. 只用终局胜、和、负对应的 +1、0、−1 作为奖励。从各自 Bank 的尾部估值开始递推，同局在数组中的连接为 i→i+2，终局或无效转移截断。第二席回报和优势取反。
3. Actor 在这一批数据上做一遍联合 PPO。默认分为 8 个宏批，每个宏批最多一步 AdamW。因此 8 步属于同一个 epoch。每段 BPTT 长 32 次决策，约 8 秒，跨段保留记忆、截断梯度。
4. 每轮 PPO 至少成功保留一步时，用最新参数更新一次 EMAgnet 参考策略。若另行开启 PPG 且轮号满足周期，再执行独立辅助阶段。
5. Critic 独立训练一遍，默认 16 个宏批。更新联赛和监控，按计划存盘、评测、绘图。

[采集器](../python/crrlv2/training/collector.py)保存物理席位、当前动作、旧策略的槽位及落点 logp、接受与过期标记、双席状态、同局连接和两路尾值。[训练器](../python/crrlv2/training/trainer.py)只给联赛注册纯策略参数。

## 画面、动作和真值对应哪个时刻

每 tick 50 ms，每 5 tick 决策一次。冻结的[公开字段表](human_protocol.md#严格公开包)可查字段含义。该存档还记录了历史开关，当前实现以 [Observation](../python/crrlv2/env/schema.py) 和[门禁](../tests/test_human_protocol_gatekeeper.py)为准，只接受 Strict Human-S0、D20、5 tick 反应延迟。

| 时刻 | 用途 |
|---|---|
| t−5 | 两席各自的 3712 字公开包，含当时合法槽与落点。同帧的训练真值经 [BeliefDelay](../python/crrlv2/training/auxiliary.py) 独立缓存 |
| t | Actor 根据延迟公开包、己方历史和状态提交意图。Critic 看当前双方特权包。两种价值头都学习当前决策目标 gₜ |
| t+20 | 已接受命令到期，由引擎处理。单位部署可有额外时长 |

训练、评测和网页的引擎都从真实开局走到 tick 80，略过 4 秒、16 个不可能行动的决策，不计入学习帧、折扣步数或模型记忆。开局圣水、卡序、计时器和随机流按物理规则演进。

| 提交 tick | Actor 看到的 tick | 能做什么 |
|---:|---:|---|
| 80 | 空帧 | 首拍只允许 WAIT，不监督对手状态 |
| 85 | 80 | 开局锁定中 |
| 90 | 85 | 网页开始显示，Actor 看到的仍是锁定帧 |
| 95 | 90 | 最早可以提交出牌。若接受，命令在 tick 115 到期 |

换局清除对应席位的上一帧和记忆，其他行继续。旧画面下合法的意图若在当前提交时被拒，记录 `stale_rejected`，保留原意图与概率，环境效果等同等待。不得读取当前信息重新决策。

### 网络边界

[registry](../python/crrlv2/models/registry.py) 提供 `rs_3m_gru` 和 `rs_10m_gru`，GRU 宽度分别为 160 和 384。算法只搬运首维为 B 的状态张量字典。`initial_state(batch_size, device)` 初始化状态，`forward(obs, state, prev_actions, reset_mask, enabled_aux)` 返回原始 logits 和下一状态。

| 档位 | 可发布策略参数 | 四个训练头额外参数 | GRU 宽度 |
|---|---:|---:|---:|
| `rs_3m_gru` | 2,985,109 | 156,672 | 160 |
| `rs_10m_gru` | 11,070,321 | 287,232 | 384 |

两个档位共用 6,916,096 参数的无状态 Critic。占位 Actor 从原生包选取 16 个决策槽（0–14 与 23）和 48 个实体槽（40–87）。被协议屏蔽的事件和对手记录不参与投影或朝向选择。所有对局记忆都保存在各席位的状态里，切换冻结对手时不随模型权重搬动。

策略输出 `action_logits[B,T,7]` 与 `tile_logits[B,T,4,576]`。第一层选 WAIT、四张手牌或两个技能槽，选牌后才选择落点。[策略分布](../python/crrlv2/policy.py)统一做合法掩码、中心化软限幅和 Z-Loss，限幅值分别为 8、10。网络可以读取合法格用于池化。采样、logp、熵、GAE 和所有损失由算法层处理。

## 四个 Actor 辅助头

PPO 默认联合优化下表四项。PPO 和 PPG 各自有权重。某头只有在至少一个启用阶段的权重大于零时才构建。另一阶段关闭该头时也不对它做权重衰减。

| 输出 | PPO 配置与权重 | 标签与归一化 |
|---|---|---|
| `value_logits[...,51]` | `actor_value_weight = 0.02` | 决策拍 gₜ 的 HL-Gauss 分布，与 Critic 主价值共用在线回报目标 |
| `opp_deck_logits[...,124]` | `opp_deck_weight = 0.02` | 每张基础卡是否属于对方卡组。BCE 对 124 张求和除以 8，`opp_deck_pos_weight = 1` |
| `opp_cycle_logits[...,124,5]` | `opp_cycle_weight = 0.03` | 在手、下一张、第 2、第 3、队尾。仅真实套内、槽位有效且唯一的卡参与交叉熵，镜像法术按自身基础卡处理 |
| `opp_elixir_logits[...,21]` | `opp_elixir_weight = 0.02` | 特权包 token 100 的 f[0] 乘 10 恢复连续圣水。分桶中心为 0、0.5、…、10，HL-Gauss 的 σ 为 0.35 |

Actor 只凭延迟公开观测和自身记忆预测回报。对局在采样片段内结束时，目标来自折扣后的终局结果。片段未完赛时，用 Critic 主价值头的尾部估值继续计算回报。Actor 不直接拟合 Critic 当前帧的预测，也不使用 `win_loss` 输出。

网页用卡组概率乘以套内在手概率，对 124 张牌排序取前四。训练日志中的卡组召回率和循环准确率分别衡量两个子任务，不能直接当作实战手牌命中率。

默认每 25 轮在首个有合法非等待选项的微批上，排除辅助头参数，测策略梯度、各辅助损失的梯度范数和两者的余弦相似度。日志里的辅助梯度尚未乘权重。估算单项相对强度时，用该项权重乘其范数，再除以策略梯度范数。单个微批波动大，宜跨多轮看趋势。设 `aux_grad_every = 0` 可关闭。

[HL-Gauss](../python/crrlv2/models/distribution.py) 在每个桶的左右边界间积分，再把有限桶区间内的概率归一化。圣水目标的首尾桶边界为 −0.25 和 10.25 费。网页和日志用桶中心的概率加权平均作为预测费用。

## 回报、Critic 与终局回放

[GAE](../python/crrlv2/training/returns.py) 使用 `gamma = 0.9998`。策略优势取 `gae_lambda_policy = 0.99`。价值目标用 `gae_lambda_value = 1.0`，等于沿当前有效片段递推到终局或尾部估值，裁剪到 [−1, 1]。未结束片段仍依赖尾部估值。

[DualLaneCritic](../python/crrlv2/models/critic.py) 无状态，主价值占 51 桶，中心从 −1.5 到 +1.5，步距 0.06、σ 为 0.045，换席时分布反转。胜负头只输出一个 logit，取两席原始分数差的一半，换席严格变号。

- `critic_main_weight = 1`，学习主价值分布。另加 `critic_win_loss_weight = 0.3` 的 BCE，胜、和、负的标签为 1、0.5、0。
- **所有时刻统一抽样。** [TerminalReplay](../python/crrlv2/training/replay.py) 用训练种子和每局独立的 ID 确定首个采样拍，默认在 0 至 47 之间。之后每 `replay_stride = 48` 拍（12 秒）暂存一次双席特权状态，跨轮保持相位，直到完赛。终局拍按同一规则抽取，没有额外在线 BCE。局中故障或采样链路断开会丢弃该局缓存。断点分别保存已完赛样本和各局暂存帧。续训后仍须等该局正常结束，才可回填结果供 Critic 抽样。
- **主价值用全部来源。** 完赛后回填 `winner × gamma^剩余决策步数` 及未折扣终局得分，按完赛顺序写入容量 12,288 帧的 FIFO 池。前 4,096 帧线性升温至 5%，每轮从池中无放回抽样，最多抽取当前池内数量。只替换 Critic 输入和对应目标，Actor 和 GAE 全程用在线数据。
- **胜负头只用回放。** 默认 `critic_win_loss_self_play_only = true`，按回放原局的对手标记筛选自博弈样本。改为 false 可纳入对历史快照的回放。每个 Critic 宏批的 BCE 总和除以 `max(1, 有效胜负标签数, 0.025 × 有效局面数)`，再乘 0.3。没有标签时此项为零。`replay_mix_frac = 0` 同时关闭回放和胜负监督。仅消融胜负头时把 `critic_win_loss_weight` 设为 0。

## 先验、探索与时钟

三项人工动作先验默认都是 **0**。若做干预，`wait_bias_init` 只影响随机初始化，`elixir_prior_kl_weight` 控制 KL(人工行动分布 ‖ 策略)，`full_elixir_leak_weight` 只在有合法行动、圣水至少 9.5 且行动概率低于目标时惩罚。两种 KL 共用下表，两点之间线性插值。控费 KL 将行动概率均分给合法的非等待槽。满费项只比较等待与行动总概率。

| 圣水 | ≤5 | 7 | 9 | 9.65 | 10 |
|---|---:|---:|---:|---:|---:|
| 可选的人工行动概率 | 0.025 | 0.04 | 0.08 | 0.25 | 0.65 |

| 探索项 | 默认权重 | 含义 |
|---|---:|---|
| `wait_entropy_weight` | 0 | 等待与行动的二元熵，仍记录 `wait_entropy` |
| `card_uniform_kl_weight` | 0.002 | 最小化 KL(合法手牌上的均匀分布 ‖ 条件选牌策略)，除以合法张数的自然对数 |
| `card_entropy_weight` | 0 | 保留归一化选牌熵供对照。复现旧选牌正则时将这一项设为 0.006，选牌均匀 KL 设为 0 |
| `tile_entropy_weight` | 0.002 | 最大化各牌在合法格上的归一化熵，按停止梯度的各牌选择概率加权 |

**怎样读条件选牌概率。** 当前画面有两张合法手牌，策略给 WAIT 90%、火球 2%、骑士 8%。手牌的总概率是 10%，在决定出一张手牌的条件下，火球占 20%，骑士占 80%。均匀参考给两张牌各 50%。参考只用于损失，实际采样仍按原策略。

两种选牌正则只在至少两张手牌合法时生效。使用与采样相同的掩码和限幅，切断 WAIT 和技能 logits 的梯度。每个局面的损失乘以停止梯度的手牌总概率，再按整个宏批内可行动的有效决策数取平均。没有动作频率下限，也没有按牌种汇总后再惩罚。日志 `weighted_card_uniform_kl` 已计入出牌概率，未乘系数。它衡量对均匀分布的偏离，与 PPO 回滚使用的新旧策略 KL 分开。诊断 `card_entropy` 仅含手牌，`non_wait_action_entropy` 另含技能槽。

[日程](../python/crrlv2/training/schedules.py)在前 50 轮线性预热，第 50 轮起 Actor 和 Critic 学习率分别恒定为 0.00015 和 0.0003。默认 `lr_floor = lr_peak`，落点熵中间和末尾倍率都为 1，帧数节点不影响两者。选牌系数也全程恒定。可选控费 KL 仍能从 15M 到 90M 用单段余弦衰减至 `elixir_prior_kl_floor`，默认全程为 0。

`max_hours = 9` 按单次调用计时，`updates = 0` 不设轮数上限，累计总帧上限为 60 亿。训练图的累计 `wall_s` 包括采集、训练和当轮存盘，不含评测和绘图。实际预算还涵盖循环内评测和绘图，进程退出可能因初始化、完成当前轮和收尾略晚。

### 回滚和可选阶段

[联合 PPO](../python/crrlv2/training/ppo.py) 的比率裁剪为 0.2，对数比限幅为 15，Z-Loss 系数 0.001。AdamW 使用 β₁=0.9、β₂=0.99、ε=1e−7、权重衰减 0.0001，梯度范数上限 2。

- 每个 PPO 宏批更新前后都相对采集策略检查 K3。联合、槽位、落点阈值分别为 0.025、0.025、0.090。若超限或非有限，回滚当前步并停止本轮后续 PPO 步，保留先前已接受的步。
- 默认用 `emagnet_weight = 0.01` 加权 KL(EMA ‖ 当前策略)，设为 0 可关闭。每个有成功更新的 PPO epoch 结束后更新一次 EMA，`emagnet_decay = 0.995` 对应约 138 个有效 epoch 的半衰期。
- `ppg_every = 0` 时不创建 PPG 优化器、策略锚点和 PPG 训练图。设为正整数时，每隔指定轮数冻结 PPO 后的动作分布，复用同一批序列与四个辅助头。`ppg_actor_value_weight = 1`，三个 `ppg_opp_*_weight` 各 0.03，动作和落点 KL 权重为 1 和 0.5，Z-Loss 系数 0.001。整阶段结束时检查 KL，超过 0.020 或 0.050 则回滚整个 PPG 阶段。

## 配置和吞吐

用户配置直接填每个环境的决策数 `rollout_steps_per_env = 64`。双 Bank 的内部数组时间长度为 128。独立设置 `ppo_minibatches = 8` 和 `critic_minibatches = 16`。两种训练微批各为 256，键名为 `actor_microbatch_size` 与 `critic_microbatch_size`。采集期间 Critic 使用 `critic_inference_batch_size`。每个 Bank 的工作线程数是 `env_workers_per_bank`。

入口是目录中的 `run.cfg`。`@include` 相对于声明文件解析，按顺序合并，当前文件最后覆盖。以基线为父配置，若只想移除循环监督，可新建 `configs/no_cycle/run.cfg` 并执行 `bash scripts/run.sh check-config --config configs/no_cycle`。

```ini
@include ../baseline/run.cfg

[learner]
opp_cycle_weight = 0
```

若启用了 PPG，还需设置 `ppg_opp_cycle_weight = 0` 才会完全移除该头。

| 配置 | 负责内容 |
|---|---|
| [run](../configs/baseline/run.cfg)、[env](../configs/baseline/env.cfg)、[net](../configs/baseline/net.cfg) | 预算、存盘、公开协议、卡组、模型、BPTT 和 WAIT 初始化 |
| [system](../configs/baseline/system.cfg) | 分片、采集、宏批、微批、预打包和 CUDA Graph |
| [ppo](../configs/baseline/ppo.cfg)、[ppg](../configs/baseline/ppg.cfg) | 回报、优化、监督、熵、回滚、参考策略、可选辅助阶段 |
| [pfsp](../configs/baseline/pfsp.cfg)、[eval](../configs/baseline/eval.cfg) | 训练对手、快照、换边配对、周期评测与天梯 |

[PFSP](../python/crrlv2/training/league.py) 的历史侧有至少三个快照后，每四对中最近两个版本各占一对，一对按 1−平滑得分抽较老版本，一对均匀抽较老版本。后两类各复用 32 对。不足三份时从已有快照均匀抽。估计得分以 8 对五五开为先验，统计保留率 0.99，卡组统计保留率 0.995。每 50 轮加入快照，历史容量 40，里程碑间隔 600 轮。评测天梯单独维护。

**换边排队。** 每个 Bank 的每个分片按自博弈或历史对战、正向或反向分成四个 FIFO。空位优先领取同方向最早等待的对局。没有待领对局时才抽一次开局和对手，把另一场留给相反方向。默认每个方向有 32 个可用位置，单队列上限 `max_pending_pairs_per_queue = 64`。两场共用开局种子和对手版本，快照在最后一份引用释放前不能移除。已安装的对局不会在中途换人。

满队列时丢弃最旧的待领对局，从创建起达到 `max_pair_age_updates = 64` 轮时作废配对。有效 PPO 样本仍保留，作废的配对不更新对手得分。累计 `expired_pairs` 可按来源拆为 `expired_sp_pairs`、`expired_pfsp_pairs`，也可按原因拆为 `expired_age_pairs`、`expired_overflow_pairs`。两种拆法分别求和都等于总数。性能图显示每轮新增数。旧版按行排队的联赛断点不能直接续训，已发布策略仍可用于评测和试玩。

`prepack` 在另一个 Bank 推理时准备公包。`fast_data` 让特权包留在 GPU，按需取回回放样本。`cuda_graphs` 与 `compile` 互斥。冻结对手推理图保留真实批大小，`frozen_graph_rows = 64` 限制单图行数，`frozen_graph_budget_rows = 256` 限制所有缓存形状行数之和。对手变多时结合 `collector` 里的图命中、普通执行次数和 `rollout_s` 排查性能。

## 断点与续训

每轮更新后两个 Bank 都没有待处理的引擎请求。`live-games` 断点在这个边界保存训练状态，启动时从下一拍继续。

- **战场。** [恢复逻辑](../python/crrlv2/training/live.py) 按原始卡组、种子、换边标记及双方实际提交的命令重建每局，保留被拒绝的意图。短局较晚开始，刚重置的行停在 tick 80。重建期间不调用策略、不抽取对手、不写训练样本。逐局引擎哈希和整个 Bank 的当前特权包摘要都必须匹配。
- **记忆。** 直接恢复学习席和冻结对手的状态张量，包括 GRU、空间记忆和动作历史。上一拍的公开观测与延迟监督分开保存，保持 5 tick 反应延迟。刚结束的局仍按正常开局规则清空。
- **联赛和回放。** 保留当前与预排对局、待配对队列、已完成的单边结果、冻结对手引用及采样随机流。未完赛的回放样本继续跟随原来的对局。

冻结的人类协议文档中 `new-games` 描述的是旧版断点行为。新版从 u0 首次开局，非零轮缺少在途状态时拒绝续训。评测与试玩仍可使用原来的发布权重。

## 训练时的 Elo

默认 `elo_ladder = joint`。每 50 轮保留一个定期点，评测环境独立，换边时保持物理席位的发牌与随机流。

| 测什么 | 开局与预算 | 如何使用 |
|---|---|---|
| 启发式对手 | `eval_seed = 7301`，24 对，48 局 | 测实际胜率与得分。可另填 `eval_opponent` 加测冻结对手。机器人不进入 Elo |
| 联合 Elo | `elo_seed = 27301`，合计 48 对，96 局 | 当前模型对上一版 24 对，再各 12 对挑战靠近 0.75u 和 0.5u 的不同版本 |
| 固定轨迹 | `probe_seed = 37301`，8 局，双席计分 | 两边都由同一启发式策略操控，当前模型只观察和预测。各检查点必须复现相同轨迹摘要 |

**怎样确定对手。** 当前版本为 u。按“上一个、0.75u、0.5u”的顺序找距离最近且没选过的版本，距离相同取较新者。跳过同权重和已有直接交手的重复边。预算为 `elo_pairs + 2 × elo_skip_pairs`，不足三个对手时，余量拨给第一个。只有相同权重时复用评分。默认在 u50 对 u0 打 48 对，u100 对 u50、u0 打 36、12 对，u400 通常对 u350、u300、u200 打 24、12、12 对。Classic6 在 Elo 配对里分层覆盖卡组，训练仍按双方独立均匀抽样。

**怎样定级。** [联合拟合](../python/crrlv2/joint_elo.py)把本次运行 u0 的实际权重作为零点。随机初始化的基线从 0 分画起，导入权重的新运行同样从自身 u0 起算。每条实测边加等效 1 胜 1 负的平滑，Bradley–Terry 联合重估全部版本。共同开局按换边对一起重采样 1,000 次，保留各条边间的相关性。95% 阴影表示对局抽样波动，不覆盖重新训练的波动。相同零点并不能消除不同对手分布、牌组克制或样本过少带来的误差。

**跨实验对照。** 在新实验指定 `elo_reference = data/某次已完成的独立运行`，引用包含 `elo/joint.json`、双方策略及原始边的完整目录。仅接受相同协议、温度、卡组池和 Elo 种子的独立运行，引用时锁定摘要。默认每第 4 次测量，优先用距当前轮数最近的外部对手替换远端对手，仍受同一总预算约束。两个初始权重不同时，首点就安排一条连接外部零点的实测边。外部 u0 固定为 0，两个版本序列一起重新拟合。参照目录完整且版本匹配时，强度图叠加本次拟合的 `timeline` 和 `reference_timeline`。两边都有校准才共用等效 5090 时间。参照目录缺失或快照不匹配时只画当前运行。勿把两个独立拟合的累计分数直接相减。轮数相近也不代表计算量相同。

**记录与读图。** `eval_metrics.jsonl` 记录各次对局和当时的评分。`elo/joint.json` 保留最新联合结果，`elo/policies/` 保留评测点，`elo/u*/cache_v2/` 保留每条实测边。旧分数可能随新增比赛修正，`plots/strength.png` 始终采用同一次最新拟合的整条曲线。非周期自然收尾会加测，参与拟合但不画成新的 Elo 点。横轴累计训练秒数，包含存盘，排除评测和绘图。5090 自动取系数 1，其他设备用 `equivalent_5090_factor` 指定本机秒数到 5090 秒数的乘数。未校准或存在缺失时显示实际训练时间或轮次。

设 `probe_games = 0` 单独关闭固定轨迹，`elo_ladder = ""` 关闭 Elo，`eval_every = 0` 关闭全部周期评测。开发用种子区间互斥，且避开留出种子。

### 可选的固定天梯

如需固定锚点，先在同一新协议下收集几份不同的策略，按预估强度递增排列。每个池单独校准，不能沿用旧开局或不同池的天梯。以下示例中的 RUN 指向已发布这些轮次的 Classic6 目录。实际校准在目标机的独立命名 tmux 会话执行。

```bash
RUN=data/example-classic6
LADDER=data/elo/classic6-joint-v1
anchors=("$RUN"/policies/actor_u{000000,000050,000100,000200}.npz)
bash scripts/run.sh calibrate-elo --config configs/baseline_classic6 \
  --work-dir "$LADDER" --seed 17301 --pairs 48 --dry-run "${anchors[@]}"
bash scripts/run.sh calibrate-elo --config configs/baseline_classic6 \
  --work-dir "$LADDER" --seed 17301 --pairs 48 "${anchors[@]}"
```

锚点按预估实力递增排列，至少两份且不少于 `elo_neighbors`，摘要必须不同。相邻锚点各打 48 对换边，四份共 288 局。稀疏 Bradley–Terry 只拟合实际对战，每条边加等效两局五五开平滑。把从 0 开始计数的第 `n//2` 个锚点固定为 1000。协议、规则、权重摘要和逐开局得分绑定天梯 ID，已有 `ladder.json` 的目录拒绝覆盖。

建立天梯后，在新的 `configs/classic6_rated/run.cfg` 中引用该目录。天梯路径按仓库根目录解析。用 `bash scripts/run.sh check-config --config configs/classic6_rated` 检查协议及各锚点摘要。切换天梯会改变训练身份，另开运行目录。跨机使用同一天梯须完整同步校准目录。

```ini
@include ../baseline_classic6/run.cfg

[evaluation]
elo_ladder = data/elo/classic6-joint-v1
```

[固定天梯](../python/crrlv2/global_elo.py)默认每次对两个对手各打 24 对，固定对手得分，只估当前版本。这个刻度与联合 Elo 不互通。
