# CRRLv2 方向 A 研究日志

## 当前状态（2026-12-23 19:18，新会话 / `/compact` 首读）
- **协作模式与主线**：人类主导研究模式；`codex-collab` 默认回落 `gpt-6.3-astra xhigh`、当前生效配置写入 [effort_override.md](file:///home/sky/.gemini/config/skills/codex-collab/effort_override.md)（`max fast`）；后续构想归档于 [docs/NEXT_GOALS.md](docs/NEXT_GOALS.md)。暂时搁置 CR-Kata 外挂对照，双机全投入 Strict Human-S0 单变量与规模实验。
- **最新已验证基线代码**：`origin/main @ c826a74`（含三大底座修复 `d8eb061` + `rs_3m_gru` `3.02M` + `probes.py --pool fixed` + `play_by_card` 分卡诊断 + CUDA Graph 捕获期 GC 保护修复；双机 `source_sha256 = 11b0e566...` 逐字节一致，5090 284 项相关回归 + 5080 19 项专项测试全绿）。
- **精确同硬件与跨卡测速（X-Bow 1v1, `256/256/256`, BPTT32, 0 回滚）**：5090 上 `rs_10m_gru = 26.755s/轮 (11.79 GiB)`、`rs_3m_gru = 21.595s/轮 (10.75 GiB)` → **同卡速度比 `R = 1.2389×`**（`10M@300u ≈ 3M@372u`）；5080 上 `rs_3m_gru = 37.921s/轮 (10.75 GiB)`（5090/5080 硬件比 `1.756×`）。
- **当前在跑正式实验（方案 A：速弩 1v1 `10M vs 3M` 等帧数 + 等墙钟 Scaling Law）**：
  - `sky-5090`：`data/exp_scale_xbow_10m`（`rs_10m_gru`, `300u`, ~2.25h, `eval_every=50`, `--publish-history`）；
  - `sky-5080`：`data/exp_scale_xbow_3m`（`rs_3m_gru`, `375u`, ~4.0h, `eval_every=25`, `--publish-history`）；
  - 统一配方：Strict Human-S0、D20+250ms、速弩 1v1、`256/256/256`、`BPTT32`、`legacy_belief_aux=true` + `belief_label_clock=obs`、`opt_entropy_mode=chain_card` (`0.006`)、`opponent_sampling=balanced`、`sharp_frac=0.0`、单锚点 `reactive-lane-v2`。
- **完成后计划**：用发布快照直接做 **等帧数（`10M@u300 vs 3M@u300`）** 与 **等 5090 墙钟（`10M@u100/200/300 vs 3M@u125/250/375`）** 256 对换边互打 + `fixed xbow` 信念/GRU 清零探针 + 网页试玩，再按结果推进第 2 批（`legacy_belief_aux` 与 `use_action_prior` 消融）。

---

> 以下为历史研究归档记录（含 Stage -1 独立思考、Wave 1–9 与研究重置全过程）。

---

## 0. 启动核查：双机硬件与仓库基态（2026-12-19 22:34）

| 机器 | CPU / RAM | GPU / 显存 | 磁盘余量 | 当前 GPU 占用 | 仓库状态 |
|---|---|---|---|---|---|
| 本机 `sky-5090` | Intel Core Ultra 7 265K (20C) / 62 GiB | RTX 5090 (32,607 MiB) | **92 GiB 可用（94% 已用，高危！）** | 0% (15 MiB Xorg) | `main` ahead 70，含最新 A1 与文档 |
| 副机 `sky-5080` | Intel Core Ultra 7 265K (20C) / 46 GiB | RTX 5080 (16,303 MiB) | 507 GiB 可用（67% 已用） | 0% (16 MiB Xorg) | 代码落后于 5090（停留在 12-18，无 `docs/`），须先同步并重编 C++ 库 |

**运维警示**：本机 `sky-5090` 磁盘仅剩 92 GiB，本周所有实验必须严格控制断点数量、临时缓存与评估快照体积，并定期清理 `data/tmp` 中不再需要的中间产物。

---

## Stage -1 独立思考（未查阅 `docs/RESEARCH_IDEAS.md`）

> **声明**：本节严格在**未打开、未查阅 `docs/RESEARCH_IDEAS.md`** 之前完成，完全基于 `RESEARCH_CHARTER.md`、`human_protocol.md`、`README.md`、`RULES.md`、Exp1 消融报告与仓库源码/日志实测，从第一性原理独立推导。

### 1. 第一性原理诊断：A1 协议下皇室战争的本质结构与现有 RL 的根本瓶颈

在 `D20 (1000ms) + 5-tick 反应延迟 (250ms) + Strict Human-S0 + 零部署外挂 + 零人工主奖励塑形` 条件下，皇室战争不是标准 MDP，而是一个**双延迟、连续空间高精度操作、强隐藏信息、超长视界（180–300s ≈ 720–1200 决策步）的实时双人零和部分可观测博弈（POSG）**。结合 Exp1 数据与源码审读，我认为单帧基线 `a3_human_s0`（1070 Elo，较 `a0_full` 暴跌 224 Elo，且 `hog-cycle` 胜率 12.5%、`xbow` 胜率 10.0%）的崩塌并非单一原因，而是**五个相互耦合的根本瓶颈**：

#### 瓶颈 1：A1 反应延迟导致的「自动作盲区」（文档未显式指出的结构性缺陷）
审读 `human_protocol.md` 与 `python/crrlv2/env/reaction.py` 后发现一个极其致命的事实：
- 在决策时刻 $t$，Actor 看到的观测是上一拍 $t-5$ **提交动作之前**打包的 $o_{t-5}$；
- 因此在时刻 $t$，无记忆 Actor **根本不知道自己 250ms 前（$t-5$）刚刚提交了什么动作 $a_{t-5}$**！在 $o_{t-5}$ 中，自己刚打出的牌依然显示合法、圣水依然未扣、己方待执行命令槽 `tokens 11–14` 中也尚未出现 $a_{t-5}$；
- 后果：单帧策略会频繁重复提交刚打过的同一张牌（直接触发大量 `stale_rejected`），且无法在 250ms 级节奏上打出连招（如冰人+野猪、连弩+电塔、骑士+飞桶），被迫多等 500ms 才能从公包里“看见”自己的上一手。
- **合规解法**：Actor 内部自维护上一拍（及近几拍）己方提交动作 $a_{t-5}, a_{t-10}, \dots$ 作为自身状态的一部分，完全合法且零外挂。

#### 瓶颈 2：时间尺度分离的「双层信息缺失」（微观运动学 vs 宏观手牌/圣水）
Strict Human-S0 剥离了单帧速度、投射物目标与落点、单位仇恨边、攻击/部署倒计时以及全部对手账本。这两种信息缺失的数学性质截然不同：
1. **微观运动学与弹道（0.25s – 2.5s，高维几何连续量）**：单帧无法区分飞桶落塔后/塔前/心机桶、火球砸塔还是砸火枪、单位朝向与部署剩余倒计时。但连续 $K=4\sim 6$ 帧（1.0–1.5s）的坐标差分 $(\Delta x, \Delta y, \Delta z)$ 与 `deploying` 持续拍数在物理上几乎**完全可辨识**弹道落点、抵达时间、移速与仇恨趋势！这类信息只需要短时序对齐（极易学习、无长程梯度消失）。
2. **宏观手牌循环与圣水账本（5s – 300s，离散组合+守恒律状态）**：对手 8 张牌的 FIFO 抽牌队列（打出一张后进队尾，隔 4 张必回手）和圣水守恒（随固定倍速增长、扣减公开牌费、上限 10）是**长程确定性/半确定性动力系统**。实测 `a3_human_s0@296` 的 `ppg_elixir` 交叉熵高达 **2.535**（16 桶均匀分布为 $\ln 16 = 2.773$，几乎等于瞎猜！）；Classic6 下 `ppg_hand = 0.225` 纯属 31/38 张单卡对应唯一卡组的捷径，一到 Core80 必然崩溃。这需要跨整局的长期记忆状态。

#### 瓶颈 3：被 EffectOracle 掩盖的「空间分辨率黑洞」（对既有归因的批判）
Exp1 仅按外挂拆解为 Oracle (-121) / Ghost (-66) / Ledger (-37)，但深入审读 `python/crrlv2/models/apex.py` 发现一个极其关键的架构盲点：
- **Apex 的主干网格只有 16×9（每格 2×2 瓦片，2000mm×2000mm）**！所有实体坐标经三角形核模糊 splat 到 16×9，最后仅靠一次线性上采样 (`up_half`) + 一层 3×3 深度卷积 (`fine_sym_dw`) 映射到 32×18（576 格）；
- 在 `a0_full` 中，Apex 主干根本不需要 1 瓦片精度，因为 `EffectOracle` 在最终 `tile_raw` 层直接注入了 **32×18 逐格精确反事实伤害/拉扯图** 及手工 `ALPHA_PHYS_INIT`；
- 一旦关闭 Oracle，**Apex 在 1 瓦片精度上实质是半盲的**！这精确解释了为什么 `a3_human_s0` 在需要 1 格精确落点的 `hog-cycle`（12.5%，土炮/骷髅黄金拉扯位）和 `xbow`（10.0%，桥头锁塔精确格）上彻底崩盘，而粗落点推进卡组 `golem`（60%）和 `lava-balloon`（70%）反倒称霸。

#### 瓶颈 4：稀疏终局奖励 × 2,304 维动作空间 × 16 秒截断视界的信用分配瓶颈
- 终局胜负（±1）发生在 720–1,200 步后，而每次 Rollout 切片仅 64 决策步（**16 秒**），超过 90% 的轨迹片段不触及终局；
- 当前 Critic 虽然 `online_ev = 0.96–0.97`，但在 $\gamma=0.9998, \lambda=0.99$ 下，$(0.9998\times 0.99)^{64} = 0.52$，极高 EV 很大程度上来自 `v(s_t)` 对 `v(s_{t+64})` 的自洽自举，真实胜负信号向开局/中局的反传依赖仅 5% 的 `TerminalReplay` 与每轮 1 epoch 的 Critic 更新；
- 更致命的是，在没有 Oracle 之后，PPO 仅靠 400 步后的稀疏胜负，对 4×576=2,304 个落点做信用分配极其低效；而现有的 `aux_spatial` 既不以动作 $a_t$ 为条件、又只在 16×9 粗网格上预测、且每 8 轮才做一次 PPG！
- **对特权 Critic 假设的理论审视**：在 POSG 中，单帧特权 Critic $V(s_t)$ 虽然能降低与隐藏信息无关动作的方差，但在信息探索/试探/诈唬动作上存在理论偏差（$V(s_t)$ 不感知己方信息集 $h_t$ 的改善），且对无记忆 Actor 而言，Critic 的高准确度无法替代 Actor 自身对长期与短期的物理表征。

#### 瓶颈 5：系统吞吐、超参调度与博弈稳定性的三重工程/算法浪费（质疑现有基线假设）
从 `metrics.jsonl` 与源码中发现了四个立刻能释放数倍收益的硬伤：
1. **GPU 算力严重闲置（70%–80% 墙钟时间浪费在 Eager 微批）**：5090 跑 `a3_human_s0` 10M 单轮 38.9s 中，Rollout 仅 11.8s，而更新高达 24.9s（PPG 轮更新 47.2s，总计 59.6s！）；18M 更是单轮 46.7s / PPG 轮 77.0s，却只用了 11.4 / 32 GiB 显存！原因包括 `compile=false`、`actor_micro=384` 导致每轮 256+ 次小微批 Python 调度、自定义 `_Project` 与 `F.unfold` im2col 卷积、手工 attention 未用 SDPA/FlashAttention、以及 PPG 轮高达 6 次全量前向；
2. **60 亿帧默认调度完全不适配一周预算**：`schedules.py` 前 150 轮线性 warmup（烧掉短中程一半预算）、`k3_max` 均值仅 `[0.0027, 0.0020, 0.0209]`（仅用掉 KL 信托域的 10%，0 次回滚，严重欠步长）、`beta_prior=0.04` 锁死 60M 帧（~610 轮）、`beta_tile=0.008` 锁死 100M 帧（~1017 轮，导致 `a3@300` 的 `h_tile=0.796` 严重压制精准落点！）、而 `Stage 2`（Sharp 对手 + `adaptive_decks` 弱卡组课程）直到 800M 帧（8,139 轮）才开启——本周全程死代码！
3. **`full_mana_leak_kl` 永不衰减**：`ppo.py` 第 160 行将 `+.06 * leak` 写死为常量，永久禁止了高水平对战中合理的“满费等先手”（尤其是连弩/自闭桶开局）；
4. **单靠前期固定 EMA Magnet 无法解决弱卡组塌陷与 Elo 震荡**：Exp1 中 `a3` 在 u250→u275 暴跌 55 Elo，根源在于缺乏弱原型课程（`hog-cycle`/`xbow` 死亡）+ 强波动单步更新；过早加固定 EMA Magnet 反而拖慢技能爬坡。

---

### 2. 独立提出的 4 条实质差异研究路线

围绕上述五大瓶颈，设计 4 条结构正交、各自配专属机理探针的研究路线（所有路线严格遵守 `human_protocol.md` 与新架构四项门禁）：

#### 路线 1（架构主线）：**双时间尺度 Z2 等变记忆 + 32×18 实体-瓦片直接几何交互网络（Spatio-Temporal Native Actor）**
- **核心思路**：正面击穿瓶颈 1、2、3，使通用网络原生具备微观弹道辨识、自动作记忆、宏观记牌算费与 1 瓦片精确几何定位。
- **关键设计**：
  1. **微观短窗历史 + 自动作反馈（Micro-Temporal Kinematics & Action Echo）**：维护近 $K=4\sim 6$ 拍（1.0–1.5s）公开帧 + 己方刚提交动作 $a_{t-5}, \dots, a_{t-5K}$（含落点坐标）。通过实体/网格级时间差分与短程时序融合，无梯度衰减地直接暴露投射物速度/落点、单位朝向、部署倒计时，并彻底根治 $a_{t-5}$ 导致的重复提交（`stale_rejected`）；
  2. **严格 Z2 等变双分支长程循环记忆（Z2-Equivariant Macro Recurrence）**：将跨整局隐状态拆分为 $h_t = (h_t^{\text{inv}}, h_t^{\text{L}}, h_t^{\text{R}})$，满足镜像变换 $M(h_t^{\text{inv}}) = h_t^{\text{inv}}$、$M(h_t^{\text{L}}, h_t^{\text{R}}) = (h_t^{\text{R}}, h_t^{\text{L}})$。用现有 Z2 半权重原语构建 GRU / Gated Linear Recurrence（或轻量 SSM），训练采用同 Bank 时间轴 `t -> t+2` 的分块截断 BPTT（如 $L=16\sim 32$ 步），`done` 严格逐行清零；
  3. **32×18 细粒度实体-瓦片几何交叉注意力（Fine Entity-to-Tile Cross-Attention）**：绕开 16×9 粗网格瓶颈，让 576 个候选瓦片直接以 Z2 等变相对坐标 $(|x_g-x_e|, y_g-y_e, r_{ge}, \text{lane\_parity})$ 交叉注意 48 个含速度表征的实体 token（576×48×64 仅占原 FLOPs <3%），原生恢复 1 瓦片级拉扯、锁塔与法术溅射精度。
- **三维度纯度**：先测 `(Prior=Yes/No对照, PrivAux=Yes/No对照, PrivCritic=Yes)`。
- **Stage 1 专属机理探针**：
  - ① **记忆清零反事实探针**：推理时清零长程 $h_t$ / 遮蔽短窗帧，测量胜率跌幅、策略 JS 散度与弹道拦截行为变化；
  - ② **跨卡组（Core80）对手圣水/手牌与弹道落点探针**：验证 `ppg_elixir` CE 显著跌破 2.54 基线（目标 <1.8），Core80 手牌预测显著高于单帧基线，投射物落点预测精度大幅跃升；
  - ③ **`stale_rejected` 下降率 & `hog-cycle / xbow` 胜率抬升斜率**。

#### 路线 2（世界模型/自监督表征主线）：**无特权动作条件动力学与自监督「神经物理先知」（Action-Conditional Self-Supervised World Model）**
- **核心思路**：正面击穿瓶颈 4，用纯公开帧流上的**动作条件前向预测**替代外挂式 EffectOracle 与特权辅助标签（目标实现 `训练期特权辅助监督 = No` 甚至反超 `Yes`！）。
- **关键设计**：
  1. **动作条件局部物理结果辅助头（Learned Neural Oracle）**：针对真实选中的动作 $(c_t, x_t, y_t)$ 对应的细粒度瓦片特征 $u(c_t, x_t, y_t)$，在线预测未来公开观测 $o_{t+4}, o_{t+8}, o_{t+16}$ 中的局部战斗变化（如目标邻域敌方总血量变化、未来 32×18/16×9 占格变化、己方下牌存活/推进进展）。**严守红线**：该损失仅作用于表征梯度（不进入策略优势 `adv`，零主奖励塑形），且每轮/高频更新而非 1/8 PPG；
  2. **无特权自监督对手行为预测（Emergent Belief Without Private Labels）**：不喂引擎私有 `opp_hand` / `opp_elx`，改为让循环记忆 $h_t$ 预测**下一段公开时间窗内对手会打出哪张牌及大致时机/边路**。理论上，预测对手下一手牌与时机的最优充分统计量正是对手手牌与圣水后验——从而实现完全通用的自监督信念涌现；
  3. **对照验证**：严格对比 `特权辅助监督 = No（纯公开自监督）` vs `特权辅助监督 = Yes（私有手牌/圣水标签）` 在 Classic6 与 Core80 上的表征质量与 Elo。
- **Stage 1 专属机理探针**：
  - ① **离线 Oracle 相关度探针**：在固定战斗测试集上（仅离线诊断，不进训练），测量 Actor 瓦片 logit 与真实 EffectOracle 伤害/拉扯图的秩相关（Spearman/Top-5 命中率）；
  - ② **动作反事实灵敏度探针**：切换输入动作（空地放火球 vs 砸兵堆），检查动力学预测头的物理响应幅度与非塌缩表征秩；
  - ③ **线性读出探针（Linear Probe）**：冻结自监督 `PrivAux=No` 模型的循环状态 $h_t$，在外部用线性层探测其隐含编码的对手圣水/手牌信息量。

#### 路线 3（算法、系统与博弈范式革新线）：**高吞吐 GPU 引擎 × 预算校准无先验 RL × 对抗式联盟（System + Zero-Prior Game-Theoretic RL）**
- **核心思路**：正面击穿瓶颈 5，为全实验室提供 2.5×–3.5× 吞吐倍增器，同时改造 PPO/PPG/League/先验机制，完成硬性要求的高质量 `人工动作先验 = No` 对照与长程防退化博弈体系。
- **关键设计**：
  1. **系统级吞吐引擎升级**（服务所有路线！）：`torch.compile` 稳定化 + 大微批饱和 5090/5080 显存 + `F.scaled_dot_product_attention` + 消除 im2col 与低效拷贝 + 审计 PPG/KL 复查的冗余前向，目标单轮提速 2.5×+（严格复核固定输入梯度、回滚与续训一致性）；
  2. **预算校准调度与「零人工动作先验（Prior=No）」通用算法**：
     - 彻底移除 `WAIT_BIAS_INIT=2.75`、`mana_prior_7way` 与 `full_mana_leak_kl`，改用**解耦分层策略（Binary WAIT-vs-ACT Gate + Conditional Card + Conditional Tile）**配通用退火熵正则（或按目标 KL 步长自适应调节学习率），验证纯零先验下智能体能否自主学会蓄水下大费牌（石头人/天狗/皮卡）及合理满费等先手；
     - 同步做 `Prior=Yes（但取消/衰减 leak_kl + 加速退火 beta_tile）` 对照，量化人工动作先验在短/中/长程的真实净贡献；
  3. **长视界价值强化 + 周期锚点镜像下降（R-NaD 风格）+ 双机 Exploiter 协同**：
     - 提升 Critic 效用（`critic_epochs=2`、提高 `TerminalReplay` 混合比至 10–15%、探索双视角+信念感知 Critic）；
     - 提前在 u50–u100 启用 `adaptive_decks`（拯救 `hog-cycle`/`xbow`）与适度 `sharp_frac`；
     - 中后期用 5080 周期性针对 5090 主力冠军训练 **Best-Response Exploiter** 并通过 `--inject-exploiter` 回注主联赛，配合周期性刷新锚点的 R-NaD 风格 KL 正则（克服固定 EMA Magnet 拖慢前期学习的问题），直接压低真实可利用度。
- **Stage 1 专属机理探针**：
  - ① **双轴效率曲线**（帧效率 + 墙钟小时效率）与真实显存/吞吐审计；
  - ② **零先验下高费牌（7–8 费）打出频率与圣水泄漏曲线**（检验能否自主涌现蓄水）；
  - ③ **Classic6 `arch_gap` 敛散度**与独立 Best-Response Exploiter 实测胜率（真实可利用度）。

#### 路线 4（20% 高风险高收益原创探索）：**摊销神经反事实推演（Amortized Neural Counterfactual Imagination, ANCI）**
- **核心思路**：不调用任何模拟器、单次神经网络前向完成“先想一步再落子”——在潜空间里直接重构 EffectOracle + PhysGhost 的组合推理能力！
- **原创机制**：
  1. **潜空间物理演进模块（Learned Neural PhysGhost）**：一个轻量共享权重空间-实体更新模块，基于短窗推理出的运动学状态，在潜空间自监督推演 $+1\text{s}$ 与 $+2\text{s}$ 的未来实体/棋盘表示；
  2. **Top-K 候选落点反事实复评（Amortized Neural Counterfactual Rescoring）**：
     - 阶段一（Proposal）：32×18 细粒度头输出初步落点分布，每张合法牌选出 Top-K 候选落点（如 $K=8$，训练时混入若干探索候选防漏解）；
     - 阶段二（Imagination）：将这 $\le 32$ 个假设性“我在此格打出该牌”的动作 token，放入共享权重反事实交叉注意力模块中，与推演出的 $+1\text{s}/+2\text{s}$ 未来实体/塔表征进行多步交互（计算量 <5% FLOPs！），输出精确的残差 logit 修正 $\Delta \ell(c, x, y)$ 与汇总后的选牌/WAIT 价值信号；
     - 严格满足 Z2 等变与零部署模拟器调用红线。
- **为什么高风险/高收益**：风险在于 Top-K 离散选点早期可能存在梯度噪声或选点偏差；收益在于若机理成立，网络将首次具备显式比较“电塔放左 1 格 vs 右 1 格对未来 2 秒野猪路径影响”的通用神经推演能力，有望突破纯反应式策略的天花板！
- **Stage 1 专属机理探针**：
  - ① **复评修正有效率**：对比 Proposal logit 与 Imagination 修正后 logit 在离线 Oracle 最佳格上的 Top-1/Top-5 命中提升；
  - ② **清零残差探针**：推理时置零 $\Delta \ell$，测量对 `hog-cycle`/`xbow` 和法术命中的真实跌幅。

---

### 3. Stage -1 独立优先级预判（阅览参考文档前的锚点记录）

如果完全由我独立拍板，我会按以下顺序推进：
1. **第 0 步（系统与评测地基）**：同步 `sky-5080`，做双机多轮（含 PPG）真实吞吐摸底；立刻落地**不改变数学语义的 GPU 吞吐优化**（目标提速 2×–3×），并封存 A1 零点基线与固定基准池 + Core80 评测脚手架 + 实验级源码快照工具；
2. **第一波并行（Stage 0 → Stage 1）**：5090 攻 **路线 1（双尺度记忆 + 32×18 细粒度几何交互 + 预算校准调度）**，5080 同步攻 **路线 3 的 `Prior=No` 纯净对照** + **路线 2 的动作条件自监督物理头**；
3. **第二波（20% 高风险探索 + 组合集成）**：将路线 1+2+3 中经探针自证有效的组件融合，并在 5080 上开辟独立 20% 预算验证 **路线 4（ANCI 摊销神经反事实推演）**；
4. **第三波（Stage 2 → Stage 3）**：双机过夜中程擂台赛马（Classic6 + Core80 双轴评测），胜出冠军进入 5090 多日长训 + 5080 Exploiter 攻防淬炼 + 反事实消融 + 留出集盲测终评。

---

*Stage -1 独立思考已正式落盘。下一步（Stage -1 第二步）：阅读 `docs/RESEARCH_IDEAS.md`，进行客观对比、批判、吸收与路线定型。*


---

## Stage -1 第二步：对照 `docs/RESEARCH_IDEAS.md` 的批判、吸收与最终研发总纲（2026-12-19 22:45）

### 1. 逐项对照与批判性吸收

| 主题 | `Stage -1` 独立推导 | `RESEARCH_IDEAS.md` 参考思路 | 最终采纳 / 批判 / 升级决策 |
|---|---|---|---|
| **长期记忆与 Z2 等变** | 提出双尺度记忆：微观短窗运动学 + 宏观 Z2 三分支循环状态 $(h^{\text{inv}}, h^{\text{L}}, h^{\text{R}})$ + 自动作回显 $a_{t-5}$ | 提出 Z2 全局+左+右拆分 LSTM/GRU/SSM、残差零初始化、跨 `collect()` 保留整局隐状态、分段 BPTT + burn-in（参考只读 `../CRRL/.../recurrent.py`） | **高度共振，双向融合升级！** ① 吸收残差零初始化（保证 u0 干净对照）与分段 BPTT 工程规范；② **坚持保留我独立发现的两个关键点**：(a) **己方 $a_{t-5}$ 动作回显**（根治 A1 反应延迟下的自动作盲区与 `stale_rejected`）；(b) **置换不变的微观运动学通道**（因为 Strict Human-S0 每拍重排实体槽 `46..87`，单靠全局 GRU 无法提取精确弹道速度，必须用空间网格短窗时序/EMA 或跨帧实体注意力捕捉弹道与部署倒计时）。 |
| **无 Oracle 空间精度** | 诊断 16×9 粗网格瓶颈，提出 32×18 实体-瓦片直接几何交叉注意力 | 同样诊断 16×9 瓶颈，建议直接双线性 splat 到 **32×18 原生全分辨率棋盘 + Z2 对称空洞残差块（dilation 1/2/4）** | **合并对比！** 32×18 原生双线性 splat + Z2 空洞残差块极度规整、利于 `torch.compile` 加速且天然承接短窗帧差分（直接计算 `grid_t - grid_{t-1}` 即可无视实体槽重排提取全场运动学/弹道流！）；在此基础上再评估是否叠加轻量实体-瓦片精细交互。 |
| **自监督世界模型 vs 特权信念监督** | 提出动作条件局部物理结果预测（Neural Oracle）+ 无特权下一张对手牌预测 | 提出 SPR/PBL/RSSM 潜空间自预测，并重点指出双人博弈动作解耦：**`SPR-Self` vs `SPR-Both` vs `SPR-Hybrid`**；以及显式信念升级为 **8 卡识别 + 5 分类循环位置 + 圣水分布** | **强力吸收双项精华！** ① 采纳 **`SPR-Both`（训练期条件化双方动作学纯物理，部署零对手动作）** 与 **`SPR-Self` / 动作条件物理结果预测** 的对照，这是极漂亮的通用世界模型实验；② 采纳 **5 分类循环位置**（`手牌/下一张/队2/队3/刚打出`）作为 `PrivAux=Yes` 的强基准，与 `PrivAux=No`（纯公开自监督）进行严格对照。 |
| **去人工动作先验（`Prior=No`）** | 指出 `WAIT_BIAS_INIT=2.75`、`mana_prior_7way`、`full_mana_leak_kl`（永不衰减！）的局限，提出解耦分层门控 + 通用退火熵正则 | 建议开设独立 `Tier-0` 去先验对照臂 | **完全采纳并提前落地！** 不仅在 Stage 1/2 中设立严格 `Prior=No` 对照臂，同时在 `Prior=Yes` 臂中也测试衰减/取消 `full_mana_leak_kl` 与预算校准调度。 |
| **多智能体收敛与博弈稳定性** | 判断固定 EMA Magnet 在前期拖慢爬坡，提出周期刷新锚点（R-NaD 风格）+ 早期启用 `adaptive_decks`/`sharp_frac` + 5080 Exploiter 攻防 | 建议中长程探索 EMAgnet / R-NaD / MMD 与自适应 PFSP | **完全一致！** Stage 1 优先攻克架构、记忆、吞吐与调度，Stage 2/3 引入 R-NaD 周期磁铁与双机 Exploiter 淬炼。 |
| **高风险原创探索（20%）与系统吞吐** | 独立提出 **系统级 GPU 吞吐加速（2.5×–3.5× 倍增器）**、**预算校准调度** 与 **路线 4：ANCI 摊销神经反事实推演** | 未提及系统吞吐优化、未提及 A1 自动作回显、未提及 Top-K 神经反事实复评 | **保留为本实验室核心差异化优势！** 系统吞吐优化优先在 Stage 0 落地，ANCI 划拨 20% 专属预算在 Stage 1–2 独立验证。 |

### 2. 一周总体研发路线与预算治理

- **总原则**：严格执行四级漏斗（Stage 0 正确性/吞吐 → Stage 1 机理探针/斜率 → Stage 2 双机过夜中程擂台 → Stage 3 多日冠军长训 + 消融 + 留出集盲测），严守三集合评测（固定基准池 / 动态冠军池 / 最终独立留出集 Classic6+Core80），所有正式实验保存独立源码快照、配置、摘要与三维度纯度标签。
- **阶段排程**：
  1. **Phase 0（立即启动，~1–2 小时）**：
     - 同步 `sky-5080` 代码并编译 C++ 双库，核对双机引擎与契约哈希一致；
     - 双机实测 A1 严格协议多轮（10 轮含第 8 轮 PPG）稳态吞吐与显存（`apex_10m` / `apex_6m`）；
     - 同步启用 Codex（`gpt-6.3-astra`, `high`）并行落地：① 实验级源码快照与独立跨池评测（Classic6 + Core80 + 兼容有状态 Actor）；② GPU 训练吞吐加速与数值/回滚/续训验收；
     - 跑出并封存 **A1 零点无记忆基线（Zero-Point Baseline，`apex_10m` A1 300 轮）** 建立固定基准池。
  2. **Phase 1（Stage 0 → Stage 1 机理快筛，Day 1–2）**：
     - **Track 1（空间+微观运动学+自动作回显）**：32×18 原生高分辨率棋盘（Z2 空洞残差）+ 己方 $a_{t-5}$ 动作回显 + 短窗帧流/运动学差分 + 预算校准调度；
     - **Track 2（Z2 长程循环记忆 + 信念/世界模型对照）**：在 Track 1 上接入严格 Z2 等变三分支 GRU/LSTM（分段 BPTT + 跨 collect 隐状态 + 零初始化残差），严格对照 `PrivAux=Yes (5-way cycle + elixir + 8-card)` vs `PrivAux=No (纯公开 SPR-Self / SPR-Both + 下一张对手牌预测)`；
     - **Track 3（纯净零动作先验对照，`Prior=No`）**：在主力架构上彻底移除 `WAIT_BIAS_INIT` / `mana_prior_7way` / `full_mana_leak_kl`，验证纯零先验的探索、蓄水与中程上限；
     - **Track 4（20% 高风险原创探索：ANCI 摊销神经反事实推演）**：潜空间未来演进 + Top-K 候选落点反事实交叉注意复评，按专属机理探针评判。
  3. **Phase 2（Stage 2 双机过夜中程擂台，Day 3–4）**：
     - 将通过机理探针的 2–3 条最强候选（含至少一条 `Prior=No` 与一条 `PrivAux=No` 或混合最优）推至 800–1,200 轮中程（Classic6 + Core80 双轴评测，检验后半段斜率、记忆清零跌幅、`hog-cycle`/`xbow` 恢复度与跨卡组泛化）。
  4. **Phase 3（Stage 3 多日长训 + Exploiter 淬炼 + 反事实消融 + 留出集终评，Day 5–7）**：
     - 5090 集中算力长训最强冠军候选（2,500–5,000+ 轮，启用 R-NaD 周期锚点与自适应卡池/Core80 混合训练）；
     - 5080 并行执行反事实消融（逐一砍掉核心组件核实真实 Elo 贡献）与 Best-Response Exploiter 攻防回注；
     - 最终冻结全部候选后，启用从未触碰的独立留出集（Classic6 + Core80）盲测定级并出具完整研究报告。


---

## Codex（GPT-6.3 Astra）首轮只读审计与分歧裁决（2026-12-19 22:50）

### 1. Codex 纠偏的 5 项关键事实/数学边界（全部采纳并更正）
1. **Exp1 的 `a3_human_s0` 实为 D25（`reaction_delay=0, strict_human_obs=false`），并非正式 A1**：不能把 Exp1 的 1070 Elo 当作 A1 零点基线，也不能直接将 Exp1 的 `hog-cycle`/`xbow` 弱势归因于 A1 反应延迟；必须独立训练并封存正式 A1 Zero-Point 基线。
2. **吞吐优化现实上限（反驳我 Stage -1 的 2.5×–3.5× 乐观预估）**：基于 Exp1 全 300 轮均值（38.01s = Rollout 9.56s + Target 0.82s + PPO 18.02s + Critic 6.82s + 摊销 PPG 2.74s），结合 `data/phase4/acceptance.md` 真机反例（扩大微批 768/1024 反而慢 8.5%，全图 `torch.compile` 相对 L2 误差 1.64e-3 超 1e-4 门槛），Level 1 无损提速合理预期为 **1.10×–1.30×**，Level 1+2 为 **1.25×–1.60×**。同时**新 32×18 网络绝不能复用 `primitives.py` 的显式 `F.unfold` im2col**（96 通道单次 unfold 即占 729 MiB！），须使用原生卷积。
3. **A1 状态重置与循环评测的两大隐蔽陷阱**：
   - **不能用 Actor 收到的 `packed[...,177]==0` 判断重置**（首拍空帧与次拍真实 tick 0 公包的 tick 均为 0），必须由环境生命周期层显式传递 `reset_before`；
   - **`evaluation.py` L347–353 池化评测默认跳过强制 WAIT 席位（跳过 >50% 拍数）**，对有状态循环 Actor 必须改为所有存活席位均更新状态、仅对可行动席位采样。
4. **SPR 因果对齐与纯度标注**：
   - 因为 $X_k = P(S_{k-1})$，故 $X_{k+1}=P(S_k)$ 在 $A_k$ 执行前，因果上 $X_{k+1} \perp A_k \mid S_k$；D20 命令最早于 $k+2$ 见预留、$k+6$（$t+25$）首次执行，故 SPR 预测步长定为 **`h ∈ {2, 6, 12, 20}`**；
   - **`SPR-Both` 使用了对手同拍提交意图，不可标为纯公开 `PrivAux=No`**——后续所有实验表统一升级为 **三维度纯度 + 透明补充列 `OppActionCond`**（严格三维口径下 `SPR-Both` 保守记作 `PrivAux=Yes (opp-action-cond)`）；同时 `PrivAux=No` 的空间目标必须严格从延迟公开包 `packed` 而非 `critic_packed` 构造。
5. **5 分类循环标签修正**：队列第 4 位在开局未出牌时即存在，不能命名为“刚打出”，统一严格定义为 `{HAND, Q1, Q2, Q3, Q4}`（异常/未出现牌加 mask）。

### 2. Neon × Codex 共识推进节拍
- **Wave 1（立刻派发 Codex 落地）**：① 实验级源码快照与双机摘要校验；② 独立跨池评测（`EvalSpec` 支持 Classic6 / Core80 与独立留出集种子隔离 + `stale_rejected` 细粒度诊断）；③ 预算校准调度参数化 + 纯净 `Prior=No`（去 `WAIT_BIAS_INIT` / `mana_prior_7way` / `full_mana_leak_kl`）开关；④ 保留全部既有测试与 14 项 A1 门禁 100% 绿灯。
- **Wave 2（随后派发 Codex 落地）**：统一模型工厂 + `crrlv2_research_policy_v4` 权重格式 + 显式状态接口（`step` / `record_action` / `forward_sequence`）+ 渐进消融架构家族：`A0(Apex)` → `A1(+ActionEcho)` → `A2(+32×18原生网格与Z2空洞残差)` → `A3(+双尺度空间EMA差分运动学)` → `A4(+严格Z2三分支GRU与chunk=16分段BPTT)` + 18 项新架构专属协议门禁测试。
- **Wave 3**：世界模型模块（`PrivAux=No: SPR-Self` vs `SPR-Both` vs `PrivAux=Yes: Deck+5-way Cycle+Elixir`）+ Level 1/2 吞吐优化 + 20% 探索线 **ANCI 摊销神经反事实推演**。

### 3. 双机 A1 10M 稳态校准（实测中）
- **本机 RTX 5090 (`cal_a1_10m_5090`, 10 轮含 u8 PPG，已完成)**：
  - 稳态普通轮 **34.95s**（rollout 9.15s, target 0.81s, PPO 18.09s, Critic 6.84s，2,814 有效学习席/s）；
  - 第 8 轮 PPG **57.36s**（PPG 22.31s，1,714 有效学习席/s）；
  - **8 轮有效稳态均值 = 37.75 s/轮（2,604.1 有效学习席/s），峰值保留显存 = 10.30 GiB**，0 faults，0 rollbacks；
  - `stale_rejected` 双席计数每轮达 **460–894 次**（u1–u10 均值 642 次/轮）。
- **本机 RTX 5090 (`cal_a1_6m_5090`) 与副机 RTX 5080 (`cal_a1_10m_5080`)**：正在运行中，完成后补录。


---

## Phase 0：双机 2×2 稳态吞吐校准表、Wave 1 验收与首批正式实验启动（2026-12-19 23:08）

### 1. 双机 A1 严苛协议稳态吞吐矩阵（10 轮含 u8 PPG，0 faults / 0 rollbacks）

| 机器 | 模型 | 非 PPG 稳态 | PPG 轮 (u8) | 8 轮有效均值 | 有效学习席/s | 峰值保留显存 | 均值双席 `stale` |
|---|---|---:|---:|---:|---:|---:|---:|
| `sky-5090` (RTX 5090 32G) | `apex_10m` | 34.95 s | 57.36 s | **37.75 s** | **2,604.1** | 10.30 GiB | 642 |
| `sky-5090` (RTX 5090 32G) | `apex_6m` | 29.43 s | 46.95 s | **31.62 s** | **3,108.9** | 9.15 GiB | 462 |
| `sky-5080` (RTX 5080 16G) | `apex_10m` | 59.65 s | 98.44 s | **64.50 s** | **1,524.1** | 10.30 GiB | 642 |
| `sky-5080` (RTX 5080 16G) | `apex_6m` | 48.54 s | 77.26 s | **52.13 s** | **1,885.8** | 9.15 GiB | 462 |

**关键洞察**：`apex_6m` 仅比 `apex_10m` 快 19.5%（因 Critic 与 Rollout 占比固定）；`5080` 约等于 `5090` 的 **58.5%** 吞吐，双机合计 **1.585× RTX 5090**。后续 Stage 1/2 架构研发直接以 ~10M 规模为主最划算。

### 2. Wave 1 基础设施验收（来源：Codex `gpt-6.3-astra` high）
- 落地：实验级源码快照 (`snapshot.py`)、跨池 Classic6/Core80 `EvalSpec` 与独立 CLI (`eval_suite.py`, `scripts/eval_pool.py`, 保护留出集种子 `97301/98301`)、预算校准调度参数化、纯净 `Prior=No` 开关（零 `wait_bias` + 禁用 `mana_prior_7way` & `full_mana_leak_kl` + 可选通用门/选项熵）。
- 验收：81 项单测全绿、`scripts/run.sh verify` 误差 0、默认 PPO 18 张量逐位等价、冻结 4 文件零改动。
- 双机核验源码摘要一致：`d35f32b41984534b495722597a4cd8fdb64531fa92e503e9f469e010ef35a526`。

### 3. 首批正式实验启动与事前预测（均自动落盘 `provenance/` 源码快照）

| 实验 ID | 机器 | 配置 / 规模 | 三维度纯度 (`Prior / PrivStateAux / PrivCritic`) + `OppActionCond` | 事前预测（预期机理与曲线） |
|---|---|---|---|---|
| `exp_p0_a0_zero_10m` | `sky-5080` | `apex_10m`, Classic6, 300 轮 (u25 断点), 正式 A1 零点基线 | `Yes / Yes / Yes` + `OppAct=No` | 建立固定基准池锚点。预测 u300 时 `r_stale` 仍高（~5%–15%），`hog-cycle`/`xbow` 明显弱于推进卡组，`ppg_elixir` 接近 ~2.5，Elo 曲线中后期震荡。 |
| `exp_p0_a0_prior_no_10m` | `sky-5090` | `apex_10m`, Classic6, 先跑 50 轮机理探针再续至 300 轮（仅关闭先验，单变量控制） | **`No` / Yes / Yes** + `OppAct=No` | **预测**：前 15–30 轮因 `wait_bias=0` 初始出牌率飙升（~80%），7–8 费大牌难以攒水打出；若纯零和终端梯度有效，u30–u50 内应观察到 `play_rate` 自主回落、`h_gate` 收敛且不发散，进而续跑至 u300 与 `zero_10m` 严格对比。 |


### 4. `exp_p0_a0_prior_no_10m`（`Prior=No`）u50 机理探针实测与事前预测复盘（2026-12-19 23:41）
- **实测曲线（5090，0 faults / 0 rollbacks，峰值保留显存 10.30 GiB）**：
  - `u1 → u25`：`play_rate` 维持 0.60–0.66 高位，`5–6 费`牌出手一度跌至 `2 次/轮`、`7+ 费`跌至 `1 次/轮`，且因无自动作回显叠加高频出牌，`stale_rejected` 高达 3,688–4,243 次/轮；
  - `u32 → u50`（**相变涌现！**）：纯靠终局 ±1 零和胜负，策略在 u32 起自主学会等待与蓄水——`play_rate` 从 `0.609` 一路回落至 **`0.233`**，`h_gate: 0.950 → 0.401`，`h_opt: 0.998 → 0.296`，`5–6 费`牌出手从 `2` 回升至 **`279–336 次/轮`**，`7+ 费`从 `1` 回升至 **`39 次/轮`**，`ev_a = 0.753`、`ev_c = 0.952`，对 u0 胜率达 **67.0%**！
- **偏差复盘**：事前预测完全命中！纯零先验（`Prior=No`）在 A1 严苛协议下不会崩溃，仅比 `Prior=Yes`（5080 u31 时 `play=0.066, 5_6=383, 7p=118`）慢约 25–35 轮完成蓄水起步。后续可继续 `--resume` 推至 u300，完成与 `exp_p0_a0_zero_10m` 的严谨单变量对照。


---

## Wave 2 新架构平台 5090 真机验收与 Stage 0 满尺寸实测（2026-12-19 23:54）

- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #3–#4），源码摘要 `3038d91fa6de5cbb2a7abc1a3572a5395bd34498d8c7e164db2527d142fa3506`，冻结文件零改动。
- **验收全绿**：
  - 48 项新架构专属门禁（覆盖全部 18 类断言，含跨 `collect()`、new-games 断点双分支续训、强制 WAIT 三路状态一致、BPTT 序列/单步一致、多权重防污染、`v4` 白名单与跨池 Classic6/Core80 `eval_suite`）**48 passed (148.32s)**；
  - 既有 75 项回归（14 冻结 A1 门禁 + 6 Wave 1 + 33 training + 5 checkpoint + 13 autoelo + 4 evaluation）**75 passed (286.42s)**；
  - `scripts/run.sh verify` 误差 0；四档 × 双精度 GPU 多拍 `exact_z2=True` 逐位通过。
- **Stage 0 满尺寸实测（RTX 5090, `E=128, T=128`, 98,304 席/轮, `seq_len=16, actor_micro=192, compile=false`）**：

| Profile | 公开参数 | Rollout | PPO (8 步) | PPG (8 步) | Critic (16 步) | 非 PPG 估算 | 8 轮均值估算 | 峰值保留显存 | 故障/回滚 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `apex_10m_echo` | 9.58M | 9.43 s | 22.13 s | 26.99 s | 6.82 s | 39.75 s | **43.12 s** | **8.70 GiB** | 0 / 0 |
| `rs_10m_grid32` | 9.34M | — | — | — | — | — | — | — | — |
| `rs_10m_ema` | 9.35M | — | — | — | — | — | — | — | — |
| `rs_10m_full` | 10.69M | **7.72 s** | 31.82 s | 38.24 s | 6.83 s | 47.72 s | **52.50 s** | **10.20 GiB** | 0 / 0 |

- **核心性能诊断**：`rs_10m_full` 原生 32×18 `F.conv2d`（零 im2col）令 Rollout 反超原版 Apex（7.72s vs 9.15s）且满尺寸 PPG 峰值显存仅 **10.20 GiB**（5090 空余 >22 GiB，5080 余量 5.8 GiB）；但 **82.7% 墙钟耗时（43.4s/轮）全卡在 `actor_micro=192` 的 Eager 反向与复查（PPG 轮高达 2,560 次微小微批调度）**！立即启动深度性能剖析与系统加速，为后续整周期研发吃满复利。


---

## Turn A：深度性能剖析与复合复利系统优化验收（2026-12-20 00:42）

- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #5），源码摘要 `c1f0994f9b157f64698b7718388262ea9ed7d89b76e2bdc2b1c58f22f8b8c39a`，冻结文件零改动。
- **核心 Profiler 发现**：原始 `rs_10m_full` 在 RTX 5090 上 PPO/PPG 阶段 GPU 忙时仅 **57.7%**（192 帧微批多达 5,976 次 CUDA 活动，严重受 kernel 发射开销限制）；Critic 则因高级索引反向（14.45ms/步）与数据搬运受限。
- **落地组合优化（全部默认关闭开关控制，向后兼容）**：
  1. `cuda_graphs = true`（`training/graphs.py`：微批前向+损失+反向及无梯度打分图重放，学习率/优化器/KL/回滚留在图外）；
  2. `fast_data = true`（Target 双向搬运从 3.90 GB 压缩至 **65 MB，60×**；PPG 轮从 4.04 GB 压缩至 433 MB）；
  3. `fast_embedding = true`（`F.embedding` 替代索引查表，Critic 单步 1.368× 提速，前向误差 0.0、梯度误差 `4.8e-9`）；
  4. `prepack = true` + `value_micro = 256`（130 拍 Critic 估值批处理，输出逐位一致）；
  5. 5090 最优微批 `256/256`（峰值 12.68 GiB），5080 16G 候选微批 `192/256`（5090 实测峰值 11.21 GiB，待 5080 实机复核）。
- **满尺寸 8 轮实测对照（RTX 5090, `rs_10m_full`, Classic6, A1, 98,304 席/轮, u8 含完整 PPG）**：

| 指标 | 原始 Wave 2 | 高速模式 (`256/256`) | 提速 / 精度 |
|---|---:|---:|---:|
| 非 PPG 稳态 (u2–7) | 47.03 s | **24.30 s** | **1.94×** |
| PPG 轮 (u8) | 87.43 s | **41.17 s** | **2.12×** |
| **8 轮有效均值** | **51.19 s** | **26.13 s** | **1.959× (3,762 有效席/s)** |
| GPU 忙时 (PPO / PPG) | 57.8% / 57.5% | **99.95% / 99.96%** | 算力彻底跑满 |
| 峰值保留显存 | 10.21 GiB | **12.68 GiB** | +2.47 GiB |
| 前向误差 (policy/value) | — | **0.0 / 0.0** | 逐位精确 |
| 梯度相对 L2 (PPO/PPG/Critic) | — | **2.93e-5 / 2.47e-5 / 3.24e-6** | 全远优于 1e-4 门槛 |
| 全量回归与验证 | — | **139 passed** + `verify` `diff_bits=0` | 双分支续训 SHA-256 逐位一致 |

- **5090 单卡并发度实测裁决**：单臂独占（3,104 席/s，含高密 PPG）> 双臂并行聚合（2,927 席/s，0.943×），因高速模式已将 GPU 忙时填满至 99.95%。**决策：5090 与 5080 均采用单卡单臂独占排程。**
- **战略收益**：单卡 5090 现日产 **3.25 亿有效学习席（~3,300 轮/天）**，300 轮 Stage 1 仅需 **2.18 小时**，1,000 轮过夜 Stage 2 仅需 **7.25 小时**！


---

## Stage 1 首批架构实验启动与事前预测（2026-12-20 00:45）

| 实验 ID | 机器 | 架构 / 规模 | 纯度 (`Prior / PrivStateAux / PrivCritic` + `OppAct`) | 事前预测（预期机理） |
|---|---|---|---|---|
| `exp_s1_a4_rs_full_10m` | `sky-5090` | `rs_10m_full` (10.69M, 高速 256/256, 同基线调度/seed 642, 先跑 50 轮验长稳态再续至 300 轮) | `Yes / Yes (legacy PPG) / Yes` + `OppAct=No` | ① 自动作回显唤醒后 `stale_rejected` 较 `A0_zero`（~435–640/轮）显著下降（预测降幅 >40–60%）；② 32×18 原生网格 + 双尺度 EMA 改善高操作卡组与 `aux_spatial`；③ Z2 三分支 GRU 令 `ppg_elixir` 明显跌破单帧 ~2.53 平台；④ 50 轮（含 6 次 PPG）保持 0 回滚、显存稳态 ≤ 13.5 GiB。 |


### Stage 1 探针：`exp_s1_a4_rs_full_10m` u50 体检（2026-12-20 01:06）
- **运行表现**：50 轮总计仅 **22 分 05 秒**（稳态非 PPG **24.5s**、PPG **40.8s**），峰值保留显存 **13.91 GiB**，**0 faults / 0 nonfinite / 0 rollbacks**。
- **策略与机制信号（u50）**：
  - `ev_a = 0.815`、`ev_c = 0.942`、`normal_score` 对 u0 达 **71.8%**、`arch_gap = 0.634`（明显优于 `Prior=No@50` 的 `0.889`）；
  - 零初始化残差唤醒核验：受 AdamW 梯度归一化保护，无鞍点卡死——`gru/planner` 范数升至 `0.334`、`echo/decision` 升至 `0.148`、`gru/inv/x` 相对权重变化达 **8.89%**（超过 `grid32/d1/conv` 的 3.60%）；
  - u48 仅经历 6 次低 LR warmup 期的 `legacy` PPG（`elixir` 权重仅 0.04），因此 `ppg_elixir` 仍为 `2.783`；待后续续训至 u300 及启用 Wave 3 的 `belief_v2` / `spr_self` 后检验真实记牌算费跃升。


---

## Wave 3 世界模型、升级信念与机理探针 5090 真机验收（2026-12-20 01:23）

- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #6–#7），冻结文件零改动。
- **全量验收**：**165 / 165 passed**（Wave 3 32 项 + Wave 2 48 项 + 高速 10 项 + 核心/冻结 75 项）+ `verify` `diff_bits=0` + `hybrid` 双分支续训 SHA-256 逐位一致 + 四模式零部署辅助参数泄露。
- **四模式满尺寸基准（5090, `rs_10m_full`, 高速 `192/256`, `ppg_every=2` 测试）**：

| 模式 | `PrivStateAux` | `OppAct` | 非 PPG (u1) | PPG (u2) | 峰值保留显存 | 故障/回滚 |
|---|---|---|---:|---:|---:|---|
| `spr_self` | **No** | **No** | 22.48 s | 43.00 s | 11.34 GiB | 0 / 0 |
| `spr_both` | No | **Yes** | 22.48 s | 43.04 s | 11.33 GiB | 0 / 0 |
| `belief_v2` | Yes | No | 22.47 s | 42.62 s | 11.20 GiB | 0 / 0 |
| `hybrid` | Yes | No | 22.47 s | 43.54 s | **11.54 GiB** | 0 / 0 |

- **首个真实 u50 机理探针发现（`exp_s1_a4_rs_full_10m@50` vs `exp_p0_a0_prior_no_10m@50`）**：
  1. **清晰的功能自发分化**：清零宏观 GRU 主要影响 `WAIT` 概率（Core80 `1.054 pp`）与选牌 JS（`5.00e-4`）；清零微观空间 EMA 主要影响条件落点 JS（**`8.85e-4`**，超越 GRU），对 `WAIT` 几乎无扰动（`0.026 pp`）；周期清零对照在 Classic6 和 Core80 均测得正常版 9–7 领先（56.25%）。
  2. **Core80 跨卡组隐状态信念涌现（重大正向信号！）**：仅在 Classic6 训 50 轮后，在完全未见的 Core80 开局上线性探针测得 **`Full GRU` 的 8 卡 Recall@8 达 37.41%（`Apex Planner` 8.80% 的 4.25 倍，`Full Planner` 17.50% 的 2.14 倍）、Hand AP 达 28.49%（Apex 的 3.27 倍）**！但圣水估计 NLL 尚逊于公开时间基线（4.11 vs 2.58），待 `belief_v2`/`spr_self` 中程验证。
  3. **关键警示（Offline EffectOracle 探针）**：`rs_10m_full@50` 在 Core80 法术落点上与离线 Oracle 相关度为负（Spearman **-0.153**，Top-1 仅 2.07%），原因在于 u50 仅用无动作条件的 `legacy` 16×9 占位辅助且落点头仍是浅点积；这直接凸显了 **Wave 3（动作条件 `SPR-Self` + 公开局部可见生命变化）** 与 **Wave 4（20% 原创探索 `ANCI` 摊销神经反事实推演）** 的高研究价值！


### Stage 1 探针启动：`exp_s1_w3_spr_self_10m`（纯公开自监督世界模型，2026-12-20 01:24）
- **配置与纯度**：`rs_10m_full`, 高速 `192/256`, `aux_mode = spr_self`, `actor_value_distill = false`, Classic6, seed 642；纯度 **`Prior=Yes / PrivStateAux=No / PrivCritic=Yes` + `OppAct=No`（且零 Actor 价值蒸馏）**；先跑 50 轮机理探针再续至 300 轮。
- **事前预测**：① 潜空间 SPR 余弦损失与公开未来占格/可见血量变化损失应稳定下降且无表征塌缩；② 与同 u50 的 `legacy` `rs_10m_full@50` 相比，在 Offline EffectOracle 探针上的法术/建筑落点相关度应明显改善（扭转 -0.153 负相关），且 Core80 线性信念探针在完全无特权辅助标签下应维持较高的 GRU 牌组解码率。


### Stage 1 探针：`exp_s1_w3_spr_self_10m`（纯公开 `SPR-Self`）u50 突破性实测（2026-12-20 01:48）
- **运行表现**：50 轮 22 分 42 秒（稳态非 PPG **25.0–25.7s**、PPG **42.6s**，峰值 **12.67 GiB**，**0 故障 / 0 回滚**）。
- **与同 u50、同骨架 `legacy` PPG (`exp_s1_a4_rs_full_10m`) 关键指标对照**：
  - `spr` 潜空间前向余弦损失单调下降：`1.929 → 1.516 → 1.320 → 1.148 → 1.073 → 1.008`；纯公开占格 `pub_spatial` 降至 **`0.410`**（远优于 legacy u48 的 `0.629`）；
  - 策略收敛速度全面领先：`normal_score` 对 u0 达 **`81.2%`**（vs legacy `71.8%`，**+9.4 pp**），`h_opt = 0.404`（vs `0.513`），`h_chosen = 0.889`（vs `0.935`），`arch_gap = 0.607`（vs `0.634`）；
  - **严格科学留注**：与 legacy 相比同时关闭了 `actor_value_distill=False`（去除了 PPO 中 `.08*value` 梯度对策略梯度的淹没效应，可见 `k3_max` 落点步长增至 `0.0114` vs `0.0038`），因此需通过同为 `actor_value_distill=False` 的 `belief_v2` 对照臂把“去价值蒸馏”与“SPR-Self 自监督”的贡献拆开归因！
- 真实 GPU 机理探针（Offline Oracle + Core80 线性信念）正由 Codex 在 Wave 4 验收中同步跑出。


---

## Wave 4（ANCI 原创架构 + R-NaD + A1 Exploiter）5090 真机验收与 `SPR-Self@u50` 探针复核（2026-12-20 02:06）

- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #8–#9），冻结文件零改动。
- **全量验收**：**203 / 203 passed**（Wave 4 28 项 + Wave 3/2/高速/冻结 A1 与核心回归 175 项）+ `verify` `diff_bits=0` + ANCI+R-NaD 双分支续训 SHA-256 逐位一致；ANCI 强制历史规范化后完全对称平局、正常与镜像误差均为 **0.0**。
- **ANCI 满尺寸基准（5090, `E=128, T=128`, 高速 `192/256`, `ppg_every=2`, 11.31M 公开参数）**：

| 模型 | 非 PPG (u1) | PPG (u2) | 两轮均速 | 峰值保留显存 | 故障/回滚 |
|---|---:|---:|---:|---:|---|
| `anci_10m_full` | 25.14 s | 48.64 s | 2,665 席/s | **11.52 GiB** | 0 / 0 |
| `anci_10m_spr_self` | 25.08 s | 49.09 s | 2,651 席/s | **11.69 GiB** | 0 / 0 |

- **`SPR-Self@u50` vs `Legacy Full@u50` 机理探针（含同轨迹固定双模型复核）**：
  1. **Offline EffectOracle 法术相关度显著改善**：Classic6 Spearman `-0.232 → -0.176`（**+0.0566**, `p=0.031`），Core80 `-0.153 → -0.102`（**+0.0506**, `p=0.016`）；同轨迹固定复核双池同向为正（Classic6 `+0.053/+0.060`，Core80 `+0.038/+0.023`）。但两池绝对值仍为负，证明浅点积落点头仍是物理精度瓶颈——**直接验证了投入 20% 预算攻关 `ANCI` 的必要性！**
  2. **反向发现（GRU 显式卡组解码分化）**：Core80 线性探针下，无私有标签的 `SPR-Self@u50` GRU 8 卡 Recall@8 为 **26.98%**，低于有私有手牌监督的 `Legacy@u50`（**37.41%**；同轨迹复核 `29.57% vs 37.41%`），但在 20s 回手准确率上 `SPR-Self` 略优（81.2% vs 78.2%）。由此导出清晰假设：**`Hybrid`（`belief_v2` + `SPR-Self`）与 `ANCI + SPR-Self / Hybrid` 有望同时兼具高卡组解码与强物理落点！**
  3. **动作先验留注**：u50 `SPR-Self` 的 `r_stale` 为 8.98%（Classic6）/ 8.18%（Core80），高于 Legacy（6.08% / 6.84%），因策略分布更集中导致连续意图略增，待 u300 观察回显权重充分成熟后的稳态表现。

### Stage 1 原创探索启动：`exp_s1_w4_anci_spr_10m`（20% 探索份额，2026-12-20 02:08）
- **配置与纯度**：`anci_10m_full` (11.31M), 高速 `192/256`, `aux_mode = spr_self`, `actor_value_distill = false`, Classic6, seed 642；纯度 **`Prior=Yes / PrivStateAux=No / PrivCritic=Yes` + `OppAct=No`（且零 Actor 价值蒸馏）**；先跑 50 轮机理探针再续至 300 轮。
- **事前预测**：① 相比同条件 `rs_10m_spr_self@u50`（法术 Spearman `-0.176 / -0.102`），Top-12 候选 × 48 实体连续几何交叉注意力复评应在 u50–u300 更快将法术与建筑 Offline EffectOracle 相关度推向显著正值；② `anci_residual` 残差清零探针应呈现正向 Oracle Top-5 与胜率增益；③ 50 轮稳态显存 ≤ 13.5 GiB、0 回滚。


---

## Wave 5（状态模型 CUDA-Graph 评测加速 + 信用分配/Critic-Ghost 消融旋钮 + Arena 聚合器）5090 验收与 `ANCI-SPR@u50` 机理深度复盘（2026-12-20 03:54）

- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #10–#11），冻结文件 **145/145 SHA-256 逐位一致**，零 Git 提交。
- **全量真机验收**：**388 / 388 passed**（含 45 项 Wave 5 专测 + 1 项配对 Oracle 回归 + 全仓回归）+ `bash scripts/run.sh verify` **`diff_bits = 0`** + CUDA 参考误差 `0.0` + 确定性双分支续训 SHA-256 逐位一致 + KL/NaN/Inf 回滚全部通过。
- **C++ 引擎轻量扩展**：放开 Privileged V4（无 Oracle）的 Critic Ghost 视野至精确 `0..120` 拍（原 `0/20/60/80/120` 750 步逐位一致，`sim/abi.txt` 未改动，strict public V4 强制 `H=0`）；**备忘：同步 `sky-5080` 时须同步重编 C++ 双库**。

### 1. `play_pooled` 状态模型 CUDA-Graph 评测加速（RTX 5090, BF16 compensated, 16 对 × 2 池 = 192 局）
- **合并墙钟**：`232.77s → 152.06s`（**1.531× 提速**，其中 Echo×Full/ANCI 达 **1.63×–1.66×**，GPU forwards/s `93.41 → 142.99`），峰值显存仅 `0.758 GiB`。
- **逐动作数值等价性**：**0 / 244,252 动作差异，192 / 192 对局记录逐位一致**。已设为默认开启，长期吃复利。

### 2. `exp_s1_w4_anci_spr_10m@u50` 实测与事前预测复盘（重大机理发现！）
- **训练指标（50 轮，25m 35s，0 故障 / 0 回滚，峰值保留显存 `15.69 GiB`）**：
  - 相对同种子、同 `SPR-Self` 损失的 `rs_10m_full@u50`，u48 物理世界模型指标**全线单调占优**：`spr` **`0.9515`** vs `1.0081`，`pub_spatial` **`0.3507`** vs `0.4097`（**-14.4%**），`visible_hp_delta` **`0.0938`** vs `0.1052`（**-10.8%**），PPG 策略漂移 `kd` **`0.0003`** vs `0.0009`，`arch_gap = 0.600`（三臂最低），`normal_score = 76.53%`。
  - **5080 显存发现**：50 轮长程峰值保留显存 `15.69 GiB`（超过 2 轮短测 `11.69 GiB`），故 `anci_10m_*` 固定部署于 5090（32 GiB），5080（16 GiB）主跑 `rs_10m_*` / `apex_10m_*`。
- **同轨迹配对 Offline EffectOracle 法术落点探针（相同延迟观测与提交历史，含强制 WAIT）**：

| 卡池 | 手牌样本数 | Legacy RS Full | RS Full + SPR-Self | **ANCI + SPR-Self** | Δ vs Legacy | 95% 配对 Bootstrap CI |
|---|---:|---:|---:|---:|---:|---|
| Classic6 | 1,373 | −0.24145 | −0.19752 | **+0.04993** | **+0.29138** | `[+0.24987, +0.33058]` |
| Core80（零样本） | 1,335 | −0.15882 | −0.14808 | **+0.07770** | **+0.23652** | `[+0.20564, +0.26449]` |

- **事前预测 vs 实际偏差的硬核机理拆解（`anci_residual` 探针立大功！）**：
  - **预测① 命中**：法术落点 Offline EffectOracle 相关度在仅 u50 就从强烈负相关直接反转为双池显著正相关（Classic6 `+0.050`、Core80 `+0.078`）！
  - **预测② 出现关键机制偏差**：关闭 Top-12 反事实残差头后，`Full − Proposal` 法术 Spearman 差值仅 `+5.2e-6 / +7.1e-6`，残差 L2 范数 `1.86 / 1.80`、落点 argmax 翻转率 `0.95% / 0.85%`、选牌翻转率 `0%`（但 Core80 Full vs Proposal 对抗胜率已达 `56.25%`）。这说明 u50 的 **`+0.24 ~ +0.29` 法术物理精度跃升几乎全部来自“2 步共享权重潜实体演化器 (`anci_entity_evolver`) 连接 `SPR-Self` 后对主干实体/棋盘表征的重塑”**，而零初始化的直接 Top-K 残差头在 u50 才刚苏醒（需观察 u300 成熟后的真实贡献）！
  - **反向规律确认（短程 BPTT 记忆瓶颈）**：Core80 隐状态线性探针下，无特权标签的 `ANCI-SPR@u50` 8 卡 Recall@8 为 **21.25%**（Hand AP 22.97%，Elixir MAE 1.654），低于 `SPR-Self@u50`（26.98%）与 `Legacy@u50`（37.41%）。根因在于对手 4 张牌循环周期长达 15–35 秒（30–70 决策步），而 `chunk_len = 16` BPTT 仅覆盖 4–8 秒且稠密 GRU 逐拍覆写旧记忆。
- **u50 真实快照 Arena 联调（312 局非缓存图加速对局，仅供参考趋势，绝不作淘汰依据）**：
  - Classic6 Elo：`ANCI-SPR` **1080.3** (66.7%) > `SPR-Self` 1019.6 (54.2%) > `RS Full` 960.1 (41.7%) > `Apex Prior-No` 940.0 (37.5%)；
  - Core80 零样本 Elo：`SPR-Self` **1062.0** (62.5%) > `ANCI-SPR` 1031.4 (56.3%) = `RS Full` 1031.4 (56.3%) > `Apex Prior-No` 875.3 (25.0%)；`ANCI-SPR` 与 `SPR-Self` 直接交手在双池均打成 **8–8 平手**。

### 3. 通宵 Stage-1（u300）主力队列启动与 Wave 6 原创架构派发（2026-12-20 03:54）
- **`sky-5090` 通宵顺序队列已启动**（Wrapper PID `2021881`，已验证 `exp_s1_a4_rs_full_10m` 在 u50 无缝 `--resume`，GPU 100%，11.45 GiB）：
  1. `exp_s1_a4_rs_full_10m`（u50 → u300，约 1h49m）
  2. `exp_s1_w3_spr_self_10m`（u50 → u300，约 1h51m）
  3. `exp_s1_w4_anci_spr_10m`（u50 → u300，约 2h05m）
- **Wave 6 原创构想派发至 `codex-xhigh`（严格纯 CPU 实现+单测，零 5090 显存争用；利用重置前剩余 13% `xhigh + fast` 额度）**：
  - **来源**：Neon 第一性原理诊断（针对上述 25 秒牌序循环 vs 16 步 BPTT 瓶颈）。
  - **方案**：通用、零领域 Hack、严格 Strict Human-S0 且 Z2 镜像等变的**多时间尺度门控 DeltaNet 联想矩阵记忆**（`models/associative_memory.py`，8 头 = 4 组左右镜像配对 × 32×32 FP32 状态，半衰期初始化覆盖 ~4s / 15s / 45s / 180s，单位化实体键 + 自稳定 Delta Rule 更新 + 零初始化读出门控），注册新架构 `rs_10m_mem` 与 `anci_10m_mem` 并补齐 `mem` 清零探针与 `mem` 线性信念探针。
  - **事前预测**：① 合成 60 步长程测试中，慢时间尺度头应能在 59 步干扰写入后仍高保真检出第 0 步写入键值且范数严格有界；② 在 Stage 2 纯公开 `SPR-Self`（`PrivStateAux=No`）条件下，`anci_10m_mem` 应在 Core80 线性卡组解码 Recall@8 上显著缩小甚至抹平与有特权监督 `belief_v2` 的差距，同时保留 `ANCI` 的 `+0.25~+0.30` 物理法术优势。


### Wave 6（Z2 多时间尺度门控 DeltaNet 联想矩阵记忆）纯 CPU 交付与数学纠偏（2026-12-20 04:14）
- **来源**：Neon 第一性原理构想 → Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #12, 18m 50s，严格零 GPU 接触）实现与 CPU 验收；同步源码指纹 `aafcfac8484b1dd9c7b9134228846e3ecf7063edfe9d7c5678f572856fa67008`，145/145 冻结文件未改。
- **架构规格**：
  - `rs_10m_mem`（11.15M 公开参数，+460,804，每席 32 KiB FP32 状态 `[8, 32, 32]`）；
  - `anci_10m_mem`（11.77M 公开参数，+460,804，每席 32 KiB FP32 状态）；
  - 原 5 个状态架构在参考样例上的布局、参数、输出与状态哈希 100% 不变；4 个已有 u50 断点身份均兼容续训。
- **纯 CPU 验收**：**313 / 313 passed**（含 60 项 Wave 6 专测 + 159 项 Wave 1–5 回归 + 93 项核心回归 + 1 项快照单测）；精确多步 Z2 对称（含 ANCI 平局截断）、64 步逐拍 vs 四段 16 步块零误差、强制 WAIT 一致性、KL/非有限值回滚与确定性双分支断点全部通过。
- **合成长程保持测试与 Neon × Codex 数学纠偏**：
  - **Codex 纠偏记录**：我在任务书中粗估 250ms 决策节拍下 $\lambda \in \{0.90, 0.97, 0.99, 0.997\}$ 对应 ~4s / 15s / 45s / 180s 半衰期；Codex 精确换算指出 250ms/步下真实半衰期为 **1.64s / 5.69s / 17.24s / 57.68s**（第 60 步 = 15s 信号保留率为 `0.20% / 16.58% / 55.27% / 83.76%`，512 次随机重叠干扰写入压力测试下慢头组仍保留 **50.35%**，500 步 Frobenius 范数严格有界 ≤ **7.763**）。同时 Codex 提醒：虽然前向矩阵可跨块无损传递信息，但 16 步截断 BPTT 仍在块边界截断梯度，实际是否显著提升学得的卡组召回率须以真实训练与 Core80 线性探针实证裁决（必要时后续可对照 `seq_len = 32`）。
- **待 GPU 验收项**：待 `sky-5080` 完成 `A0_zero` 同步或 `sky-5090` 通宵队列完成后补跑全量 GPU 回归、`verify`、CUDA-Graph 等价性与 2 轮满尺寸显存/吞吐基准。


### 固定基准池锚点封存：`exp_p0_a0_zero_10m`（Official A1 Zero-Point Baseline, u300 完成，2026-12-20 04:33）
- **运行表现（`sky-5080`，优化前原始 64.92s/轮基线）**：300 轮总耗时 **5.41 小时**，**0 故障 / 0 回滚**（ppo/ppg/critic/nonfinite 均为 0）；
- **终态指标（u300）**：`normal_score = 0.6594`，`arch_gap = 0.5908`，`critic_ev = 0.9668`，`h_gate/opt/tile/chosen = [0.2228, 0.6705, 0.7366, 0.6967]`；
- **纯度标签**：`Prior=Yes / PrivStateAux=Yes [legacy PPG] / OppAct=No / PrivCritic=Yes / ValDistill=Yes`；
- **归档**：共 13 个里程碑策略（`u000000`–`u000300`）+ `metrics.jsonl` + `provenance/` 已双机镜像封存于 `data/exp_p0_a0_zero_10m/`，正式作为后续全周期 Stage 1/2/3 的固定基准池锚点。


### 双机源码同步、Wave 6 的 5080 真机 GPU 验收与 5080 通宵 Stage-1 队列启动（2026-12-20 04:42）
- **双机源码一致核验**：同步 Wave 1–6 至 `sky-5080` 并重编 C++ 双库（`Verified 46 + 47 exports`），双机 `source_sha256` 逐位一致为 `aafcfac8484b1dd9c7b9134228846e3ecf7063edfe9d7c5678f572856fa67008`。
- **`sky-5080`（RTX 5080 16 GiB）真机 GPU 验收与高速 16G 校准**：
  - `bash scripts/run.sh verify`：`diff_bits = 0`，CUDA `max_abs = [0.0, 0.0]`；
  - `test_wave6_associative_memory.py`（60/60）+ `test_human_protocol_gatekeeper.py`（14/14）= **74 / 74 全部通过**；
  - 满尺寸 2 轮（`E=128, T=128`, 高速 `192/256`, `ppg_every=2`）实测：
    - `rs_10m_hybrid`：u1 `39.34s` / u2 PPG `73.02s`，峰值保留显存 **`11.54 GiB` / 16.0 GiB**，0 故障 / 0 回滚（比优化前无状态 `apex_10m` 64.9s/轮还快 ~1.38×！）；
    - Wave 6 `rs_10m_mem_spr_self`：u1 `40.80s` / u2 PPG `75.96s`（仅多 3.7%），峰值保留显存 **`11.66 GiB` / 16.0 GiB**，0 故障 / 0 回滚。
- **`sky-5080` 通宵 Stage-1（u300）四臂顺序队列已启动**（Wrapper PID `3625777`，`exp_s1_w3_hybrid_10m` 已输出 `ready`，全部 Classic6 / seed 642 / A1 / 高速 `192/256`）：
  1. `exp_s1_w3_hybrid_10m`（`rs_10m_full`, `Hybrid = belief_v2 + SPR-Self`, `ValDistill=No`, `Prior=Yes / PrivStateAux=Yes / OppAct=No / PrivCritic=Yes`）；
  2. `exp_s1_w6_rs_mem_spr_10m`（Wave 6 `rs_10m_mem`, 纯公开 `SPR-Self`, `ValDistill=No`, `Prior=Yes / PrivStateAux=No / OppAct=No / PrivCritic=Yes`）；
  3. `exp_s1_w3_belief_v2_10m`（`rs_10m_full`, `belief_v2`, `ValDistill=No`）；
  4. `exp_s1_a1_echo_10m`（`apex_10m_echo`, 最小因果对照）。
- **事前预测**：
  - `exp_s1_w3_hybrid_10m@u300` 应同时兼具 `Legacy` 的高 Core80 线性卡组解码（Recall@8 ≥ 35%）与 `SPR-Self` 的正向法术 Offline EffectOracle 增益，在 Classic6 与 Core80 双池 Arena 均显著领先 `A0_zero` 与 `Legacy RS Full`；
  - `exp_s1_w6_rs_mem_spr_10m@u300` 与 `exp_s1_w3_spr_self_10m@u300` 构成严格单变量对照（仅增 Z2 多时间尺度 DeltaNet 矩阵记忆），预测其 `mem` 线性探针在纯公开无特权辅助下可显著提升 Core80 卡组召回率（相对 `SPR-Self` 27% 明显抬升），且 `mem` 清零探针将测得正向对局胜率贡献。


### 系统级隐患根治：PyTorch 2.12 CUDA Graph 32 流回绕 cuBLAS Workspace 悬空指针（2026-12-20 05:20）
- **故障现象**：`exp_s1_a4_rs_full_10m` 在 5090 顺利推进至 u176（0 回滚/0 故障，u175 断点安全落盘）后，于 **u177**（续训后第 16 次 PPG 切回 PPO 重捕训练图之后）在 `self.graphs.evaluate()` → `self.inference.replay()` 触发 `CUDA error: an illegal memory access was encountered`（无硬件 Xid 错误）。
- **深度根因（Codex `xhigh + fast`, Turn #13）**：PyTorch 2.12 销毁 `CUDAGraph` 时按 `capture_stream` 释放整条流上的 cuBLAS workspace；而 `torch.cuda.Stream()` 底层在 32 条原生流上轮询分配。第 16 轮 PPG 切换恰为第 32 次图捕获，流句柄回绕撞上了常驻 `self.inference` 推理图的捕获流，释放旧训练图时直接清掉了存活推理图引用的 cuBLAS workspace！若不根治，双机所有 300+ 轮 `cuda_graphs = true` 长训均会在第 16 个 PPG 边界必崩。
- **彻底修复**：新增 [cuda_graph.py](file:///home/sky/RL/CRRLv2/python/crrlv2/cuda_graph.py) 原生 `cudaStream_t` 独占弱引用租借池，同步接入 [graphs.py](file:///home/sky/RL/CRRLv2/python/crrlv2/training/graphs.py) 与 [evaluation.py](file:///home/sky/RL/CRRLv2/python/crrlv2/evaluation.py)；新增 35 次跨流重捕回归单测，**119/119 项回归全绿**，`verify` `diff_bits = 0`，隔离克隆 `u175` 在正常与 `CUDA_LAUNCH_BLOCKING=1` 模式下均稳定通过 u177–u180 且逐位同哈希，峰值显存零增加（192/256 Legacy `11.82 GiB` / Hybrid `11.84 GiB`）。
- **双机无缝热更新与续训**：优雅 `SIGTERM` 落盘暂停 `sky-5080` 的 `exp_s1_w3_hybrid_10m`（零损失停于 u48），双机同步补丁核验同源指纹 **`27ab7fecc232214c912fb42f087731a8952d534935f6cfec9e3c45bed33c2bf4`**，双机现已满载续训：`sky-5090`（`rs_full` u175→300 → `spr_self` → `anci_spr_self`），`sky-5080`（`hybrid` u48→300 → `rs_mem_spr` → `belief_v2` → `echo`）。


### 早间 Stage-1 长程进展与关键曲线洞察（2026-12-20 08:15）
- **CUDA Graph 补丁长程稳定性实证**：`exp_s1_a4_rs_full_10m` 从 u175 续训连续无故障跑满至 **u475**（注：`--resume` 的 `updates = 300` 语义为“额外续训 300 轮”，故自动保留完整 `actor_u000300.npz` 同尺快照的同时额外获得了 u300→u475 后期斜率数据！），累计穿越 **37 次以上 PPG 阶段切换、0 崩溃、0 引擎故障、0 nonfinite/ppg/critic 回滚**（仅 8 次正常 PPO KL 回滚），u300 `ev_c = 0.966`、`h_chosen = 0.815`，u472 `hand` 辅助损失降至 `0.189`。
- **`exp_s1_w3_hybrid_10m`（`sky-5080`, `rs_10m_full + belief_v2 + SPR-Self`, `ValDistill=No`）惊艳中期实测（u261/348）**：
  - 全程 **261 轮 0 任何回滚（ppo=0, ppg=0, critic=0, nonfinite=0）、0 故障**，显存稳定 `14.14 GiB / 16.30 GiB`；
  - 世界模型与显式信念双向强劲收敛：`spr` `1.756 → 0.0619`、`pub_spatial` `0.602 → 0.197`、`visible_hp_delta` `0.366 → 0.0262`、`event_ce` `8.615 → 5.350`（公开事件/占格/血量同步大降，初步排除表征塌缩，待 u300 探针严格复核）、5 路牌序位置 `cycle_acc` 达 **`50.09%`**、`recall_at_8` **`42.64%`**、全 8 卡完全猜中率 `deck_exact` **`4.23%`**；
  - 策略清晰度领先同阶段：`h_chosen` 收敛至 `0.627–0.676`（明显锐于 Legacy `0.815`），`arch_gap = 0.553–0.579`（低于 `A0_zero` `0.591` 与 Legacy `0.616`），`ev_c = 0.973`。
- **`exp_s1_w3_spr_self_10m`（`sky-5090`, 纯公开 `PrivStateAux=No`）健康推进至 u102/350**（0 回滚/0 故障，`spr 1.929 → 0.610`，`pub_spatial 0.883 → 0.297`，`visible_hp_delta 0.327 → 0.051`，`ev_c = 0.976`）。


### Stage-1 陆续完赛与 Wave 6 DeltaNet 首个真实单变量信号（2026-12-20 10:15）
- **`exp_s1_w3_hybrid_10m`（`sky-5080`）圆满收官（u348，09:26 完成，全部策略与指标已拉回本机镜像）**：
  - 全程 **348 轮 0 任何回滚（ppo=0, ppg=0, critic=0, nonfinite=0）、0 故障**；
  - 终态（u344 PPG / u300–u348）：`deck_exact` 升至 **`6.02%`**，`recall_at_8 = 45.61%`，`cycle_acc = 49.74%`，`event_ce 8.615 → 4.471`，`pub_spatial 0.602 → 0.188`，`visible_hp_delta 0.366 → 0.0267`，`spr 1.756 → 0.0552`，u300 `h_chosen = 0.604`、`ev_c = 0.975`。
- **`exp_s1_w3_spr_self_10m`（`sky-5090`, 纯公开 `PrivStateAux=No`）冲线收官中（u342/350，已落盘 `actor_u000300.npz`）**：
  - 0 故障 / 0 nonfinite / 0 critic 回滚（仅 5 次 PPO + 1 次 PPG 正常 KL 拒绝）；无任何私有标签下 `event_ce` 同样从 `8.305` 大降至 **`4.634`**，`pub_spatial = 0.190`，`visible_hp_delta = 0.0449`，`spr = 0.0748`，`ev_c = 0.973`。
- **Wave 6 `exp_s1_w6_rs_mem_spr_10m`（`sky-5080`, Z2 多时间尺度 DeltaNet 联想矩阵记忆 + 纯公开 `SPR-Self`，现 u58/300，0 回滚/0 故障）**：
  - 与严格单变量对照 `exp_s1_w3_spr_self_10m`（同种子 642、同 `SPR-Self`）在 u48/u56 横向对比：**`pub_spatial` 降 12.3%（`0.359` vs `0.410`），`visible_hp_delta` 降 8.4%（`0.0857` vs `0.0936`），`spr` 更低（`0.929` vs `0.949`），`arch_gap` 降至 `0.569`（全臂 u50 期最低）**——DeltaNet 联想矩阵记忆在真实训练早期即展现出显著的公开动力学预测增益，静待 u300 完赛后通过 `mem` 线性信念探针与 `mem` 清零对抗检验其核心假设！


---

## Stage-1（u300 同尺）5 臂联合 Arena 与机理探针大考裁决（2026-12-20 13:27）

- **评测规格**（[REPORT.md](file:///home/sky/RL/CRRLv2/data/stage1_u300_arena/REPORT.md)，`seed=7301`，64 对/配对 = 2,560 局 + 全 5 项机理探针 12 开局/池，CUDA-Graph 加速仅耗时 **20m 15s**，全部严格 300 轮 / 29.49M 帧同尺）：

| 臂名 | 架构 | `ValDistill` | `aux_mode` | `PrivStateAux` | **Classic6 Elo (95% CI)** | **Core80 零样本 Elo (95% CI)** | **Core80 vs `A0_zero`** | `r_stale` (C6/C80) | Spell Top-1 / ρ (C6 \| C80) | Core80 线性 Recall@8 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`A4_rs_full`** | `rs_10m_full` | **Yes** | `legacy` | Yes | **1034.5** (1017–1054) | **1036.6 (#1)** (1018–1056) | **53.91% (69–59)** | **5.08% / 4.92%** | 6.8% / +0.24 \| 5.3% / +0.30 | 17.06% |
| `A0_zero` | `apex_10m` | **Yes** | `legacy` | Yes | **1036.7** (1016–1057) | 1015.0 (#2) (998–1031) | 50.00% | 8.38% / 7.87% | 4.1% / +0.21 \| 2.5% / +0.23 | 14.80% |
| **`W4_anci_spr`** | `anci_10m_full` | **No** | `spr_self` | **No** | **1029.0** (1012–1048) | 996.8 (#3) (977–1015) | 46.09% (59–69) | **4.56% / 4.49% (最优)** | **19.9% / +0.27 \| 20.4% / +0.32 (5–8×!)** | 16.10% |
| `W3_spr_self` | `rs_10m_full` | **No** | `spr_self` | **No** | 1001.6 (#4) (982–1020) | 979.6 (#4) (963–997) | 45.31% (58–70) | 5.68% / 5.33% | 6.0% / −0.14 \| 4.3% / −0.15 | **25.91% (最高!)** |
| `W3_hybrid` | `rs_10m_full` | **No** | `hybrid` | Yes | **898.3 (#5 崩盘)** | **972.0 (#5)** | 43.75% (56–72) | **7.76% / 7.28% (探针 10.4%)** | 6.6% / +0.01 \| 3.6% / +0.03 | 21.08% |

### 事前预测 vs 实测偏差复盘与四大硬核发现
1. **重大预测纠偏（`W3_hybrid` 假阳性崩盘）**：事前我因 `W3_hybrid` 训练损失极低（`deck_exact=6.0%`、`spr=0.055`、`0 回滚`）预测其双池夺冠，但真实对弈跌落 **−138 Elo（Classic6 898.3，对 `A0_zero` 仅 31.25%）**！机理探针一眼锁死根因：
   - **关闭 `actor_value_distill`（`ValDistill=No`）导致全部 3 个 Wave 3/4 臂在 Core80 上系统性亏损 ~35–55 Elo**（失去稠密 Critic 价值蒸馏 `EV_A = 0.910` 后，`GRU Tile JS` 从 `A4_rs_full` 的 `0.0685` 暴跌至 `W3_spr_self` 的 `0.0114` 与 `W3_hybrid` 的 `0.00227`，降幅 **6×–30×**；`Echo Tile JS` 降幅 **8×–72×**！）；
   - 更糟的是，`W3_hybrid` 在无 `ValDistill` 护航下叠加高权重 `belief_v2 (1.0)` + `SPR`，导致主干被 Classic6 卡组分类过拟合劫持、落点熵过早坍缩（`h_chosen = 0.604`）、`r_stale` 反弹至 `10.40%`（比无状态 `A0_zero` 的 `8.73%` 还差！）。
2. **`A4_rs_full`（`rs_10m_full`, `ValDistill=Yes`）登顶 Stage-1 现有总冠军**：
   - 在完全未见的 **Core80 零样本测试**上力压全部对手夺得 **#1（1036.6，+21.6 Elo 领先 `A0_zero`，对 `A0_zero` 69–59 = 53.91%，跨池迁移零衰减 `+2.2 Elo` vs `A0_zero` 的 `−21.6 Elo`）**，Classic6 与 `A0_zero` 并列第一，`r_stale` 较 `A0_zero` 近乎腰斩（`8.38% → 5.08%`）。
3. **20% 原创探索 `W4_anci_spr`（`anci_10m_full`）证实巨大纯架构红利（哪怕在 `ValDistill=No` + `PrivStateAux=No` 双重束缚下！）**：
   - 与严格同配置单变量对照 `W3_spr_self` 相比，**Classic6 净胜 +27.4 Elo（71–57 = 55.47%）、Core80 净胜 +17.2 Elo（68–60 = 53.12%）**；
   - **Offline EffectOracle 法术落点 Top-1 飙升 5×–8×（Classic6 `19.90%` / Core80 `20.39%` vs `A0_zero` `4.05% / 2.54%`）**；
   - **全场最低 `r_stale`（`4.56% / 4.49%`）**；u300 时 `ANCI` 反事实残差已真正苏醒（`tile_flip_rate = 9.15% / 8.50%`，**Core80 Full vs Proposal 残差对抗胜率 `54.17%` (+8.3% gap)**，Classic6 记忆清零对抗胜率 `54.17%` 全场唯一为正！）。
4. **纯公开 `SPR-Self` 证明抗过拟合迁移优势**：u300 时有私有手牌监督的 `A4_rs_full` Core80 线性 Recall@8 从 u50 的 37.4% 退化至 `17.06%`（记忆 Classic6 模板），而纯公开 `W3_spr_self` 保持全场最高 **`25.91%`**（且建筑 Top-1 高达 `55.86% / 52.40%`）。
5. **Classic6 自博弈矩阵暴露核心瓶颈**：所有 5 臂在 300 轮时 `hog-cycle` 与 `xbow` 胜率仍极低而 `pekka-bridge` 统治全局（旧 6B 调度下 `adaptive_decks` 与 `sharp_frac` 在 300 轮从未启动且前 150 轮全在 LR warmup！），印证了 Stage-2 必须切换 **预算校准调度 + 早期自适应卡组平衡**。
6. **核心合成假说（Stage-2 主攻方向）**：将已验证的三项最大正向增益合体——**`ANCI` 架构（+27 Elo + 8× 法术精准度） + `ValDistill = Yes`（+35–55 Elo 稠密价值主干塑造与 6× GRU/Echo 激活） + 纯公开 `SPR-Self`（零特权状态过拟合 + 建筑/单位与跨卡组表征）**，待 10 分钟后 Wave 6 `exp_s1_w6_rs_mem_spr_10m@u300` 完赛并入 6 臂总榜后，决定是否叠加 Wave 6 DeltaNet 矩阵记忆（`anci_10m_mem`）！


### Stage-1 最终 6 臂总榜（含 Wave 6 DeltaNet）与 u300→u350/u475 后期斜率终裁（2026-12-20 13:57）
1. **后期斜率反转证实“慢热高天花板 vs 早期过拟合回撤”**（[stage1_slope_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage1_slope_arena/REPORT.md)，32 对/配对）：
   - 纯公开 `SPR-Self`（`spr_u300 → spr_u350`，仅增 50 轮）：Classic6 暴涨 **`+59.0 Elo`（`962.2 → 1021.2`）**，Core80 暴涨 **`+50.0 Elo`（`962.1 → 1012.1`，对 `A0_zero` 56.25%）**；
   - 原创 `ANCI + SPR-Self`（`anci_u300 → anci_u350`）：Classic6 夺得 **全场第一（`1024.2`，对 `A0_zero` 54.69%，`r_stale` 降至 `3.94%` / Core80 `3.66%`）**；
   - 反观 `Legacy RS Full`（`rs_full_u300 → rs_full_u475`）：Classic6 停滞（`1001.5 → 997.0`），Core80 零样本回撤 **`−36.5 Elo`（`1041.0 → 1004.5`）**，`r_stale` 反弹（`4.82% → 6.14%`），证实无 `R-NaD` / 无 `adaptive_decks` 的特权手牌监督在长程会发生 Classic6 过拟合与自博弈漂移。
2. **Wave 6 原创探索 `W6_rs_mem_spr`（`rs_10m_mem`, Z2 多时间尺度 DeltaNet 联想矩阵记忆）6 臂总榜与探针双面裁决**（[stage1_u300_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage1_u300_arena/REPORT.md)，300 轮全程 **0 回滚/0 故障**，`arch_gap = 0.571` 全场最低）：
   - **机理状态探针大获全胜**：在零特权辅助（`PrivStateAux=No`）下，`Matrix` 状态在未见 Core80 线性探针跑出 **全场最高 Recall@8 (`26.83%`)、最高 Hand AP (`23.73%`)、全场最佳 Elixir MAE (`1.897`，超越所有其他 5 臂！)**、**Core80 最低 `r_stale` (`4.44%`)**、最高法术/建筑 Spearman（`+0.326 / +0.365`）与正向 Matrix 清零对抗（Core80 `54.17%`）！
   - **但对弈 Elo 落败（Classic6 `915.1` / Core80 `932.5`）且机理精确锁定瓶颈**：`Matrix JS` 仅 **`1.22e-6 ~ 2.21e-6`**（零初始化读出投影在无 `ValDistill` 的稀疏 PPO 梯度下几乎未打开），同时拖慢了主干 GRU/Echo 收敛（`GRU Tile JS` 降至 `0.00546`）。**决策**：暂不带病合入 Stage-2 主力冲冠线，留待后续专门验证“非零 LayerScale 读出 + `ValDistill=Yes`”解锁其已验证的 26.8% / 1.897 记忆金矿！
3. **漏斗剪枝**：基于 `W3_hybrid`（`belief_v2 + ValDistill=No`）崩盘 −138 Elo 的实证，果断提前终止 `sky-5080` 上刚启动 15 分钟的 `exp_s1_w3_belief_v2_10m`（省下 3.5 小时 5080 算力），双机全部切入 **Stage-2（900 轮中程擂台，2×2 严控消融矩阵）**！

---

## Stage-2（900 轮中程擂台，2×2 严控冠军竞速矩阵）设计与启动（2026-12-20 14:00）
- **共享 Stage-2 配方**（[recipe_rnad_v1.cfg](file:///home/sky/RL/CRRLv2/configs/stage2/recipe_rnad_v1.cfg)）：`warmup_updates=40`，`schedule_frames=120M`，`prior_decay=15M→90M`，`tile_decay=15M→90M`，`leak_weight=0.03`，`adaptive_decks=true` + `sharp_frac=0.35`（8M 起启，专治 `hog-cycle/xbow` 坍缩），**`[magnet] mode=rnad, alpha=0.01, refresh_updates=50`**（专治 `rs_full_u475` 漂移回撤），`replay_mix_frac=0.12`，`critic_epochs=2`，`checkpoint_every=50`。
- **双机 2×2 严控四臂矩阵（全部 Classic6, seed 642, 900 轮, `--publish-history` 自动保留 u300/u600/u900 曲线）**：
  1. **`S2-1`（`sky-5090` 首跑）**：`exp_s2_anci_spr_vd_rnad_10m` — `anci_10m_full` + `SPR-Self` + **`ValDistill=Yes`** + `R-NaD`（纯度：`Prior=Yes[衰减] / PrivStateAux=No / OppAct=No / PrivCritic=Yes / ValDistill=Yes`）；
  2. **`S2-2`（`sky-5080` 首跑）**：`exp_s2_rs_spr_vd_rnad_10m` — `rs_10m_full` + 完全相同配方（严格单变量检验 900 轮尺度下 `ANCI` vs `RS Full` 与 Stage-2 配方相对 `A4_rs_full` 的净增益）；
  3. **`S2-3`（`sky-5090` 续跑）**：`exp_s2_anci_prior_no_rnad_10m` — 与 `S2-1` 完全相同但 **`use_action_prior=false, leak_weight=0, gate/opt_entropy=0.002`**（纯度：**`Prior=No / PrivStateAux=No / OppAct=No / PrivCritic=Yes / ValDistill=Yes`**，完成宪章强制零先验大尺对照并冲击零先验天花板！）；
  4. **`S2-4`（`sky-5080` 续跑）**：`exp_s2_rs_legacy_vd_rnad_10m` — 与 `S2-2` 完全相同但 `aux_mode=legacy`（严格单变量检验在 `ValDistill=Yes + R-NaD` 下 `SPR-Self` vs `Legacy` 的 900 轮终极对决）。
- **事前预测**：① 补回 `ValDistill=Yes` + `warmup=40` + `adaptive_decks` + `R-NaD` 后，`S2-1` 与 `S2-2` 仅在 **u300** 即应大幅超越 Stage-1 全部 6 臂（Classic6 与 Core80 双池对 `A0_zero@u300` 胜率 >60%，`arch_gap` 从 `0.60–0.67` 压低至 `<0.45`）；② 到 **u600–u900**，`S2-1`（`ANCI`）在双池均应维持正斜率零回撤，显著超越 `S2-2`（`RS Full`）并保持 20%+ 法术 Top-1 优势；③ `S2-3`（纯零先验 `Prior=No`）在 900 轮末段应追近甚至局部超越 `Prior=Yes` 基线。


---

## Stage-2（900 轮中程擂台）总决赛裁决、多里程碑斜率与 Stage-3 冲冠蓝图（2026-12-21 14:00）

### 1. 6 臂总决赛 Arena 与全套机理探针（[stage2_u900_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage2_u900_arena/REPORT.md)，64 对/配对 = 3,840 局 + 12 开局/池探针）
双机累计零故障跑满 `S2-1`（900u, 11.50h, 5090）、`S2-2`（900u, 16.55h, 5080, **全程 0 回滚**）、`S2-3`（纯零先验 `Prior=No`, 900u, 11.55h, 5090），全部较官方 A1 零点基线实现 **+158 ~ +301 Elo 历史性跃升**：

| 臂名 | 架构与配方 | 纯度 (`Prior/PrivAux/ValDistill`) | **Classic6 Elo (vs `A0_zero` WR)** | **Core80 零样本 Elo (vs `A0_zero` WR)** | `r_stale` (C6/C80) | Core80 记忆对抗 / Recall@8 / 圣水 MAE | 法术 Top-1 / ρ (C80) |
|---|---|---|---:|---:|---:|---|---:|
| **`S2-2`** | `rs_10m_full + SPR + VD + R-NaD` | `Yes[衰] / No / Yes` | **1189.4 (+301.0 / 89.06%)** | **1134.0 (+225.1 / 78.12%)** | **6.86% / 6.84%** | 54.17% / 22.30% / 2.262 | 1.95% / +0.188 |
| **`S2-1`** | `anci_10m_full + SPR + VD + R-NaD` | `Yes[衰] / No / Yes` | **1136.0 (+247.6 / 80.47%)** | **1116.8 (+207.9 / 75.00%)** | 8.00% / 8.09% (探针 10.6%) | **70.83% / 25.08% / 1.869 (最优!)** | **26.86% / +0.493 (14×!)** |
| **`S2-3`** | `anci_10m_full` **纯零先验** | **`No / No / Yes`** | **1046.6 (+158.2 / 65.62%)** | **1044.7 (+135.8 / 69.53%)** | 14.73% / 13.03% | 54.17% / 13.11% / 2.650 | 19.76% / +0.203 |
| `A0_zero` | `apex_10m` 官方零点（u300） | `Yes / Yes / Yes` | 888.4 (基准) | 908.9 (基准) | 8.09% / 7.96% | — / 14.80% / 1.912 | 2.54% / +0.227 |

- **重大纯零先验成果（`S2-3`）**：零动作先验 + 零特权状态辅助 + 零满水惩罚下，完全从终局 ±1 奖励自发学会攒费打 7+ 费核心（`7p` 出牌 u50 `13` → u449 `168` → u900 `133`），暴打官方 `A0_zero` **+158.2 Elo（Classic6 65.6% / Core80 69.5%）**，甚至在 Classic6 正面逼平 `S2-1`（64–64）！

### 2. 10 点多里程碑成长曲线（[stage2_growth_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage2_growth_arena/REPORT.md)，`u300 → u600 → u900`，24 对/配对）
- **后段加速暴涨（远未触顶！）**：
  - `S2-2`（`RS Full`）：Classic6 `893.7 → 956.2 (+62.5) → 1222.2 (+266.0!!)`；Core80 `939.8 → 983.1 (+43.3) → 1183.0 (+199.9!!)`；
  - `S2-1`（`ANCI`）：Classic6 `912.8 → 992.9 (+80.1) → 1201.5 (+208.6!!)`；Core80 **`933.7 → 933.7 (+0.0，恰逢 u501–u650 回滚风暴停滞！) → 1148.6 (+214.9!!，风暴平息后增速反超 S2-2！)`**；
- **`SPR-Self` vs `Legacy`（同 `ValDistill=Yes + R-NaD` 严格单变量对照 @ u300）**：纯公开 `S2-2@u300`（`PrivStateAux=No`）在未见 **Core80 上以 `+32.2 Elo` 显著领先有特权辅助的 `S2-4@u300`（`939.8` vs `907.6`）**，Classic6 持平（`893.7` vs `904.9`），证实零特权公开世界模型泛化更强（待 `S2-4` 今晚完成 u900 复核终局）。

### 3. Neon × Codex（`xhigh + fast`, Turn #14）深度归因与五项关键纠偏
Codex 对全部 2,700 轮日志、缓存对局与 u900 断点进行了只读审计（[stage3_audit_reply.md](file:///home/sky/RL/CRRLv2/data/tmp/stage3_audit_reply.md)），纠正并精准定位了五个决定 Stage-3 架构的事实：
1. **`S2-1` 全部 39 次 PPO 回滚均为条件落点 KL 越界（`k3[2] > 0.090`，峰值 `0.311` vs `S2-2` `0.062`）**，30/39 集中在 u501–u650（17/27 轮于 u541–u567 拒绝），与 `S2-1` Core80 在 `u300→u600` 的零增长完全吻合！根因为 `anci.py` 离散 Top-12 硬截断在 12/13 名互换时产生 $O(d_i)$ 跳变（`anci/tile` RMS 从 u100 到 u900 增长 15.5×）。
2. **共同对手 49 胜差距的 90%（44/49 胜）集中在两套卡组**：`Hog`（−19 胜）与 `X-Bow`（−25 胜），其中 `X-Bow vs Lava` 仅 `4/20` vs `S2-2` `16/20`；而双池直接交手 `S2-1` 132–124（51.56%，95% CI `[47.3%, 55.9%]`）为统计均势。
3. **`ANCI` 的 14× 法术 Oracle 优势主要来自训练后的提案主干表征本身**（Proposal 单独即达 `29.98% / 27.80%` Top-1，Full 略降 `−0.9~−1.4 pp` 但残差对抗 Core80 达 `58.33%`），说明 ANCI 训练重塑了几何表征，而显式残差学到了超越瞬时 Oracle 的策略性微调。
4. **`adaptive_decks` 存在对称交换稀释 Bug**：重放 u900 断点 `arch_stat` 证实，虽 `Hog` 首选权重 32.4%，经两侧对称平衡后实际学习席份额仅从 `16.67%` 增至 **`17.7%`**（仅 +1 pp），15 组无序对局概率被压缩在 `5.70%–7.99%`。
5. **`r_stale` 的 95.8% 是同槽位立刻重复出牌**；`W6` DeltaNet 矩阵读出 `Card JS` 比 GRU 小 2,330×（单查+先写后读+零初始化瓶颈），**采纳 Codex 建议将 DeltaNet 移出 Stage-3 主力预算**。

### 4. Stage-3 冲冠引擎（Wave 7）与双机部署计划
已由 Codex（Turn #15）落地并完成 346/346 纯 CPU 验收（正跑 5090 GPU 验收），核心升级直击上述全部根因：
- **`anci_v2_10m`**（11.36M）：Top-13 平滑步进门控（$C^1$ 连续边界 + ±1.5 有界落点残差 + 全分布卡牌池化）+ 零初始化纯公开动作历史交互头 + `k3_pre / k3_post` 与 Top-12 换手遥测 + `anci_lr_mult`；
- **直接无序对局课程（`matchup_curriculum = direct`）**：实测 12,000 次抽样将 `Hog–Pekka`（11.81%）、`X-Bow–Golem`（11.62%）、`X-Bow–Lava`（11.52%）真正拉升至 10–13%（上限 15%）；
- **事务化 Champion × Rolling Best-Response 协同进化**：5080 专用 70/20/10 BR 训练模式 + 5090 跨 `--resume` 事务化 `opponent_manifest` 外部对手动态摄入；
- **双机排期**：① 5090 跑 **Stage-3 旗舰 `exp_s3_anci_v2_champ_10m`（3,000 轮，~38h，`lr_scale=0.75`，`schedule=295M`，直接对局课程 + `R-NaD` + `opponent_manifest`）**；② 5080 待今晚 `S2-4`（Legacy 900u）收官后同步 Wave 7，先跑 **Critic-Ghost 反事实消融（`H=60` vs `H=0` 同初始化 300 轮）**，随后持续轮训针对 5090 冠军的 **Rolling Best-Response Exploiters** 并经 256 对独立验收入池注入 5090 冠军联赛！


### Wave 7（Stage-3 `anci_v2_10m` + 直接对局课程 + BR 协同进化）5090 真机 GPU 验收与 Stage-3 启动（2026-12-21 14:19）
- **来源**：Codex（`gpt-6.3-astra`, `xhigh + fast`, Turn #15–#16），零源码修复一次全绿；新源码指纹 `093ea1e337308cb57380c819b04c0327baece474e3b7eda424d7960727d3410e`。
- **真机验收**：**131 / 131 GPU 测试全过**（Wave 7 29 项 + fast_training / Wave 4 / Wave 5 / 冻结 A1 门禁 102 项）+ `verify` **`diff_bits = 0`** + 145/145 冻结文件 SHA-256 不变 + 确定性 BR 双分支续训断点与策略哈希逐位一致。
- **满尺寸 2 轮基准（5090, `E=128, T=128`, 高速 `192/256`, `ppg_every=2`）**：
  - Champion `anci_v2_10m`：u1 `33.01s / 11.59 GiB`、u2 PPG `58.64s / 11.86 GiB`（Top-12 换手率 `1.90% / 3.30%`，0 故障 / 0 回滚，峰值联合 K3 仅占阈值 `2.51%`）；
  - BR `anci_v2_10m`：u1 `29.24s / 11.23 GiB`、u2 PPG `48.31s / 11.51 GiB`（71,680 有效学习席/轮，0 故障 / 0 回滚）。
- **`S2_1_anci_u900` 残差倍率扫描（双池 128 局）**：`1.0` 全额残差胜过全部缩减档（对 `0.0` 51.6%、对 `0.25` 53.1%、对 `0.50` 56.25%），Stage-3 保留默认倍率 `1.0`。
- **Stage-3 旗舰长训正式启动（`sky-5090`）**：`exp_s3_anci_v2_champ_10m`（`anci_v2_10m`, 3,000 轮, `schedule=295M`, `lr_scale=0.75`, 直接无序对局课程 `direct`, `SPR-Self`, `ValDistill=Yes`, `R-NaD`, 开启 `opponent_manifest = data/exp_s3_anci_v2_champ_10m/admissions.json` 在线摄入 5080 滚动 Exploiter）。
  - **事前预测**：① 穿过历史不稳定窗口（u500–u650）时，PPO 回滚率应从 Stage-2 `S2-1` 的 `39/900 (4.3%)` 降至 **`< 1%`**，条件落点 `k3_max` p95 `< 0.060`；② `Hog` 与 `X-Bow` 弱势卡组胜率在直接无序对局课程下显著抬升，`arch_gap` 进一步压低至 `< 0.40`；③ `r_stale` 在零初始化动作历史交互头作用下从 `8.0–10.6%` 压回 **`< 6.5%`**；④ 至 u900 / u1500 / u3000 全面超越 `S2-2`（1189 Elo）并冲击 Classic6 & Core80 绝对实力天花板！


---

## Stage-2 `S2-4@u900` 终极定案与 Stage-3 `S3-1@u500/600/650` 体检与机理深审（2026-12-22 00:25）

### 1. Stage-2 补全：`S2-4` (`Legacy`, `PrivStateAux=Yes`) vs `S2-2` (`SPR-Self`, `PrivStateAux=No`) 900u 终极裁决
`sky-5080` 上 `S2-4`（`exp_s2_rs_legacy_vd_rnad_10m`，900u，16.43h，3 次回滚）于 2026-12-21 23:01 零故障完工。在 64 对双池 + 16 开局全探针实测（[stage2_s24_verdict/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage2_s24_verdict/REPORT.md)）中，结果呈现清晰双面性：

| 臂名（900u） | `PrivStateAux` | Classic6 BT Elo (vs `A0_zero` / H2H) | Core80 BT Elo (vs `A0_zero` / Δ Elo) | `r_stale` (C6/C80) | Spell Top-1 (C6/C80) | Hidden Recall@8 / Hand AP |
|---|---|---|---|---|---|---|
| `S2_1_anci` (`anci_10m_full`) | **No** (`spr_self`) | **1080.8** (80.47% / 73-1-54 vs S2-4) | 1045.4 (75.00% / −35.4) | 8.47% / 8.16% | **29.09% / 26.03%** | **30.88% / 25.33%** |
| `S2_2_spr` (`rs_10m_full`) | **No** (`spr_self`) | **1080.0** (**89.06%** / 66-0-62 vs S2-4) | 1049.7 (78.12% / −30.3) | **6.85% / 6.76%** | 3.26% / 2.78% | 29.69% / 24.61% |
| `S2_4_legacy` (`rs_10m_full`) | **Yes** (`legacy`) | 1049.2 (82.03%) | **1065.7** (**80.47%** / **+16.4**) | 12.33% / 12.30% | 10.95% / 9.47% | 26.11% / 16.94% |
| `A0_zero` (`apex_10m`, u300) | Yes (`legacy`) | 790.0 | 839.3 (+49.3) | 8.30% / 8.13% | 4.23% / 2.42% | 25.33% / 22.94% |

- **偏差复盘与诚实结论**：事前预测纯公开 `SPR-Self` 在双池全面压制 `Legacy`。实证显示：① 在 Classic6 同分布主战场，纯公开 `S2_2_spr` 与 `S2_1_anci` 确以 **+30.8 / +31.6 Elo** 胜出，且 `r_stale` 近乎减半（`6.85%` vs `12.33%`）、线性隐藏信念显著更强（`Hand AP 24.61% / 25.33%` vs `16.94%`）；② 但在 Core80 零样本泛化池，`S2_4_legacy` 靠特权空间/血量 PPG 辅助反超 `S2_2_spr` **+16.0 Elo**（`+16.4 Δ` vs `−30.3 Δ`）、Spell Top-1 达 `3.4×`（尽管 `S2_4` 自身法术率也同样跌至 `0.94–2.02%`）。这提示我们在纯公开架构中需重点补强泛化与选牌多样性，而非仅靠 `SPR-Self` 单项。

### 2. Stage-3 `S3-1` (`exp_s3_anci_v2_champ_10m`) u550 法术骤降根因深审（Codex `xhigh fast` CPU 控制干预）
用户于 u500 旁观预警 `Mixed spells = 0.7%`、`h_opt = 0.152`（u550 进一步探底至 `0.41%` / `0.156`，`h_chosen = 0.799`）。我们与 Codex（Turn #17，纯只读 CPU 同轨迹干预）联合定位出三重耦合机理：
1. **低圣水激进出牌 × 先验衰减正反馈**：7 路先验 KL 精确分解为 $D_{\mathrm{KL}}(\mathrm{Bern}(p(m))\Vert\mathrm{Bern}(a)) + p(m)\,D_{\mathrm{KL}}(U_n\Vert q)$，`m < 5` 时 $p(m) = 0.025$。`S3-1` 在 u501–550 将 **73.9% 自由决策与 62.4% 出牌** 压进 `< 5` 费区（`S2-1` 为 51.9% / 33.0%），把有效选牌先验权重压缩至 **`1.18e-5`**；
2. **`anci_v2` 满分布卡牌池化的 3.4× 法术衰减不对称**：在相同公共轨迹上实测，法术平均合法格 `453.9`（非法术 `196.1`），导致未归一化的 $M_c = \sum_{i\in\mathrm{Top12}} P_{\mathrm{full}}(i) g_i$ 在法术侧仅 **`0.163`**（非法术 **`0.550`**），卡牌反事实残差 L2 范数被系统性压低 **3.94 倍（`0.594` vs `2.340`）**；
3. **排除了两项次要担忧**：`Expired = 732`（u500）与 `Rollout_s = 14.3s` 介于 `S2-1`/`S2-2` 之间，属健康吞吐；`anci_v2` 权重范数平稳且截至 **u759** 仅 **11 次 PPO 回滚**（同期 `S2-1` 已 38+ 次）。

### 3. Stage-3 `S3-1@u500/600/650` 无打断 5080 实测体检（[stage3_u600_checkup/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage3_u600_checkup/REPORT.md)、[stage3_u600_temp1/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage3_u600_temp1/REPORT.md)、[s3drv](file:///home/sky/RL/CRRLv2/data/stage3_u600_oracle_s3drv/probes.md)、[s2drv](file:///home/sky/RL/CRRLv2/data/stage3_u600_oracle_s2drv/probes.md)）
同步 Wave 7 至 `sky-5080`（双机 `source_sha256 = 093ea1e337308cb57380c819b04c0327baece474e3b7eda424d7960727d3410e`，`verify diff_bits=0`，29/29 Wave 7 GPU 测试全过）后，零打断 5090 完成全套 32 对双池 + 原温 `(1,1,1)` + 互换主驾 `--oracle-peer` 体检：

| 臂名 | Classic6 (Std) | **Core80 Zero-Shot (Std)** | Classic6 `(1,1,1)` 原温 | Paired Spell Spearman (`S3drv / S2drv`) | Classic6 / Core80 Spell Top-1 |
|---|---|---|---|---|---|
| **`S3_1_u650`** (`anci_v2`) | **1033.5** (#1, 55.7%) | **1050.6** (#1, **+17.1 Δ**, **+96.5 vs S2-1**) | **1065.1** (#1, 61.7%) | 0.193 / 0.198 (Core80 0.230 / 0.214) | 12.68% / 9.00% |
| **`S3_1_u600`** (`anci_v2`) | **1030.4** (#2, 55.2%, 全胜) | 1021.4 (#3, +67.3 vs S2-1) | — | — / 0.135 (Core80 — / 0.155) | 10.12% / 10.14% |
| `S3_1_u500` (`anci_v2`) | 1003.1 (#4) | 1016.8 (#4, +13.7 Δ) | — | — | 12.67% / 16.32% |
| `S2_1_u600` (`anci`) | 1018.3 (#3) | 954.1 (#6, −64.2 Δ) | 1028.0 (#2) | 0.377 / 0.349 (Core80 0.388 / 0.368) | 25.85% / 27.45% |
| `S2_3_u600` (`Prior=No`, `opt=0.002`) | 991.0 (#5) | **1038.3** (#2, **+47.3 Δ**) | 1012.9 (#3) | **0.487 / 0.478** (Core80 **0.481 / 0.494**) | **26.12% / 22.27%** |
| `S2_2_u600` (`rs_spr`) | 983.4 (#6) | 974.1 (#5) | 965.6 (#4) | — | 4.08% / 3.95% |
| `A0_zero` (`u300`) | 940.4 (#7) | 944.8 (#7) | 928.3 (#5) | — | 4.23% / 2.42% |

- **核心裁决**：
  1. **坚决保留 `S3-1` 继续冲 3,000 轮**：`S3_1_u650` 在标准温 Classic6、Core80 零样本（**领先 `S2-1@u600` 高达 +96.5 Elo，H2H 43–21！**）及 `(1,1,1)` 原温三榜全部 **#1**，且截至 **u759** 正进入加速爬坡（`h_opt` `0.132 → 0.201`、`hog-cycle WR` `30.3% → 43.2%`、`xbow WR` `31.5% → 36.6%`、Spell Spearman 50 轮内 `0.135 → 0.198`，仅 11 次回滚）。
  2. **同时锁定巨大增量上限**：同轨迹配对探针证实 `S2_3_u600` 凭借纯通用 `opt_entropy_beta = 0.002` 把 Spell Spearman 拉到 **`0.487 / 0.494`**、Core80 Zero-Shot 高居 **#2 (`1038.3`, `+47.3 Δ`)**。
  3. **三线并行部署**：
     - **`sky-5090`**：`S3-1` 零打断直冲 u3000，并在线挂载 `admissions.json` 等待 5080 BR Exploiter 热注入；
     - **`sky-5080`**：连跑 ① **`exp_s3_br_r1_10m`**（从 `S3-1@u750` 热启 200u、纯 Best-Response + `opt_entropy_beta=0.0015` 专打 `S3-1@u750`，筛验合格后原子热注入 5090 冠军联赛）→ ② **`exp_s3_anci_v2_optent_10m`**（严格单变量加 `opt_entropy_beta=0.0015` 跑 600u 对标 `S3-1@u600`）；
     - **`codex-max`（升级至 `gpt-6.3-astra max fast`）**：研发 **Wave 8 (`anci_loop_10m`)** —— 基于独立候选分支的 **Looped Counterfactual Thinking Core × 4 概率对手反制模态 × 软归一化 ANCI 池化 ($\epsilon=0.10$) × 按 update 统一采样的可变思考深度 `L ∈ {1..4}`**，并内置同冻结权重 **`L = 1, 2, 4, 6, 8` Test-Time Compute Scaling** 评测链路与完整 A1/Z2/CUDA-Graph 门禁测试。


---

## Wave 8 GPU 验收、`BR-R1` 破防实证与 `S3-1@u950` 停训复盘（2026-12-22 04:10）

### 1. Wave 8（`anci_v2n_10m` + `anci_loop_10m`）RTX 5080 真机 GPU 验收全绿
- **来源**：`codex-max`（`gpt-6.3-astra max fast`, 15m 41s 一次完成）落地，经双机 `source_sha256` 对齐后在 `sky-5080` 完成真机验收：
  - `scripts/run.sh verify`：**`diff_bits = 0`**，CPU/CUDA `max_abs = [0.0, 0.0]`；
  - `tests/test_wave8_anci_loop.py`：**47 / 47 passed**（36 CPU + 11 CUDA，含双分支续训逐位一致 `74cc2434...`、多深度 `L=1..8` Z2 精确对称、静态 4 圈 masked CUDA Graph 与动态展开零误差等价、同权重 `#L=k` Arena 缓存隔离）；
  - `tests/test_wave7_stage3_coevolution.py` + 冻结 `test_human_protocol_gatekeeper.py`：**43 / 43 passed**，0 冻结文件改动，9/9 既有 layout 哈希与 `S3-1@u750` 96 步推理逐位不变。
- **RTX 5080 满尺寸 2 轮基准（`anci_loop_10m`, `actor_micro=128`, 98,304 席/轮, 静态 4 圈 masked CUDA Graph）**：
  - `u1`：`58.72s`（rollout `15.17s` / ppo `28.56s` / critic `14.94s`），`alloc 7.99 GiB / reserved 10.10 GiB`，`loops = 2`，0 回滚 / 0 故障；
  - `u2`：`67.33s`，`alloc 8.12 GiB / reserved 11.04 GiB`（较 `13.5 GiB` 目标富裕 2.5 GiB，单轮吞吐与 `rs_10m_full` 的 `66.2s` 几乎持平！）。
- **RTX 5090 满尺寸 2 轮基准（`anci_loop_10m`, `actor_micro=192`, 98,304 席/轮）与全量复核**：47 / 47 GPU 测试全过（138.2s）；`u1`：`34.91s / 11.95 GiB`，`u2`：`40.05s / 12.41 GiB`（0 回滚 / 0 故障）。

### 2. Round-1 Rolling BR Exploiter (`exp_s3_br_r1_10m`) 独立筛验：成功击穿 `S3-1@u750`
- 在 `sky-5080` 从 `S3-1@u750` 热启 200u（`2.95h`, 峰值 `12.28 GiB`, `opt_entropy_beta = 0.0015`, 纯 `mode = none` Best-Response，目标 70% `u750` / 20% `{u500, u650}` / 10% self）：
  - 仅加通用 `opt_entropy_beta = 0.0015` 就在 200 轮内把坍缩的法术率从 **`1.13%` 救回 `5.06%`**（`h_opt` `0.195 → 0.336`）；
  - **256 对 Classic6 筛验**（[stage3_br_r1_screen_c6/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage3_br_r1_screen_c6/REPORT.md)）：**`BR_r1_u200` `291–221` 击败 `S3-1@u750`（`56.84%` WR, `+47.6 Elo`, 95% CI 完全不重叠）**；
  - **64 对 Core80 零样本筛验**（[stage3_br_r1_screen_c80/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage3_br_r1_screen_c80/REPORT.md)）：**`BR_r1_u200` `82–46` 碾压 `S3-1@u750`（`64.06%` WR, `+98.8 Elo`，全 8 类套牌通吃）**！

### 3. `S3-1@u950` 里程碑实测与果断止损复盘（[stage3_u950_milestone/REPORT.md](file:///home/sky/RL/CRRLv2/data/stage3_u950_milestone/REPORT.md)，32 对双池）
| 臂名 | Classic6 BT Elo (vs `A0_zero`) | Core80 BT Elo (vs `A0_zero`) | 关键说明 |
|---|---|---|---|
| **`S2_1_u900`** (`anci`, `sched=120M`, `tile=90M`) | **1119.8** (82.81%) | **1060.0** (73.44%) | Stage-2 冠军 |
| **`S2_2_u900`** (`rs_spr`, `sched=120M`, `tile=90M`) | **1089.5** (**87.50%**) | **1074.5** (79.69%) | Stage-2 冠军 |
| `S2_4_u900` (`rs_legacy`, `sched=120M`, `tile=90M`) | 1086.1 (82.81%) | 1069.7 (**82.81%**) | Legacy 对照 |
| `S3_1_u750` (`anci_v2`, `sched=295M`, `tile=180M`) | 985.6 (87.50%) | 975.3 (64.06%) | `r_stale = 6.07% / 4.98%`（历史头有效！） |
| `BR_r1_u200` (专打 `u750`) | 980.7 (75.00%) | 959.6 (56.25%) | 2.95h 击穿 `u750` |
| **`S3_1_u950`** (`anci_v2`, `sched=295M`, `tile=180M`) | **940.2** (**−45.4 回撤**, 62.50%) | **980.0** (59.38%) | **落后 `S2_1_u900` −179.6 Elo！** |
| `A0_zero` (`u300`) | 798.2 | 880.8 | 官方零点基线 |

- **根因裁决与止损**：`S3-1` 的 `anci_v2` 历史头确实把 `r_stale` 压低至 `4.98%–6.07%`（全场最优），早期在 u650 亦领先 `S2-1@u600` +96.5 Elo；但其在 **u750→u950 发生 −45.4 Elo 实质性退化**（对 `A0_zero` 从 87.5% 跌至 62.5%，`xbow` 跌至 25.0%，累计 PPO 回滚在 u650→u982 暴增至 33 次）。归因完全闭合：① `opt_entropy_beta = 0.0` + 未归一化 `anci_v2` 卡牌池化（3.4× 法术衰减）使其长期锁死在 `0.77–1.44%` 戒法术态；② `schedule_frames = 295M` + `tile_decay_end = 180M` 使 u600–u1000 学习率僵在近峰值 `1.1e-4` 无法余弦退火、落点熵收敛过慢。
- **决策**：于 **u1032** 优雅 `SIGTERM` 终止 `S3-1`（完整保留 `data/exp_s3_anci_v2_champ_10m/` 全部快照、日志与 provenance，省下 26+ 小时无效 5090 算力），先在 **900u 标准尺（`schedule_frames=120M, tile_decay_end=90M, opt_entropy_beta=0.0015, lr_scale=0.75`）** 跑赢 `S2-1/S2-2@u900` 再放量至 3,000u！

### 4. Wave 8 双机 900u 严格对照冲冠启动（5090 `anci_loop_10m` vs 5080 `anci_v2n_10m`）
两机使用**完全一致的 900u 修复配方**（`schedule_frames=120M, tile_decay_end=90M, opt_entropy_beta=0.0015, lr_scale=0.75, direct, SPR-Self, ValDistill=Yes, R-NaD, seed=642`），形成**严格单变量对照**：
- **`sky-5090`**：`exp_w8_anci_loop_5090_10m`（`anci_loop_10m`, 11.57M, 900u, `think_loops_mode = curriculum`：`u1-100:2 → u101-300:{2,3} → u301+:{1,2,3,4}`）—— 主力突破臂；
- **`sky-5080`**：`exp_w8_anci_v2n_900_10m`（`anci_v2n_10m`, 11.36M, 900u, 同参非循环对照臂，精确分离“软归一化池化 + 选牌熵”与“Looped Thinking Core × 4 对手反制模态”的净贡献）。
- **事前预测**：① 两臂全程 `Mixed spells` 均稳居 **8–18%**、`h_opt` 稳居 **0.30–0.45**（彻底终结法术灭绝），`xbow/hog` 胜率较 `S3-1` 大幅抬升；② u900 双臂在 Classic6 与 Core80 均显著超越 `S2_1_u900` 与 `S2_2_u900`；③ 对冻结的 `exp_w8_anci_loop_5090_10m@u900` 权重做 **`#L=1, #L=2, #L=4, #L=6, #L=8` Test-Time Compute Scaling** 实测，验证深度递增是否带来超越同熵温度对照的真实 Elo 与 Spell Oracle 爬升。


---

## Wave 8 `anci_loop_10m@u900` 实证复盘与 Wave 9（Inkling 式主干循环 `rs_loop_10m` + 衰减选牌熵）5090 验收启动（2026-12-22 19:45）

### 1. Wave 8 `anci_loop_10m@u900` 64 对双池 Test-Time Compute Scaling 实测与因果干预解剖
`exp_w8_anci_loop_5090_10m`（`anci_loop_10m`, 900u, 12.96h, 峰值 `15.55 GiB`）创下全项目最高稳定性纪录：**全周期仅 1 次 PPO 回滚（u116，此后 u117–u900 连续 784 轮 0 回滚）、0 故障、`mb0_k3 <= 3.5e-11`**，且 `xbow` 内部胜率首破 `53.9%`、`Mixed spells = 5.72%`。但在 64 对双池标准温（[wave8_loop_scaling_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave8_loop_scaling_arena/REPORT.md)）与 `(1,1,1)` 原温（[wave8_loop_temp1_arena/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave8_loop_temp1_arena/REPORT.md)）及机理探针（[wave8_loop_probes_L4/probes.json](file:///home/sky/RL/CRRLv2/data/wave8_loop_probes_L4/probes.json)）中，暴露出明确的反证结论：
- **标准温 64 对双池**：`Loop_L1..L8` 落在 Classic6 `1006.7–1014.3` / Core80 `999.1–1002.2`（对 `A0_zero` +258 Elo、对 `S3-1@u950` +68 Elo，但仍落后 `S2_1_u900` `1089.6 / 1044.5` 与 `S2_2_u900` `1052.0 / 1077.7`），且 **`L=1, 2, 4, 6, 8` 互打基本打平**（直面 `L8 vs L1 = 62–66` 双池均为 `48.44%`，配对重拟合 `L8−L1` 95% CI 全部跨零）；原温 `(1,1,1)` 亦同（`S2_1_u900 = 1113.7 / 1081.8` vs `Loop = 1005–1019 / 1001–1015`）。
- **Codex 逐路径因果屏蔽硬证据（同轨迹 172 自由决策）**：
  - 屏蔽 4 模态条件对手反制（退回先验）：策略 KL 仅 **`1.40e-11`**（整块移除仅 `1.02e-8`），证明 4 模态模块近乎休眠；
  - 屏蔽候选→实体跨注意：`S2-1@900` KL 达 **`6.94e-4`**（`V2N@700` `6.04e-5`），而 `Loop@900` 仅 **`3.90e-7`**（弱 1,780×！）；
  - 整块移除 ANCI 残差 KL 为 **`5.67e-3`**，但 `L2→L4` 增量 KL 仅 **`3.67e-7`**（相差 **10,480×**！），说明输出头直接从含成型 Planner 与格特征的初始 $q_0$ 抄近路，99.99% 残差在第 1 圈即完成；
  - 初始 Top-12 对法术 Oracle 最优格召回率仅 **`10.29%`**（`S2-1` 为 `58.73%`），且 `ValDistill` 完全绕过循环、`SPR-Self` 却强依赖变深度 `E^L`（norm `8.997`）。
- **同期 5080 非循环对照臂 `V2N@u700` 抽测**（[wave8_v2n_u700_check/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave8_v2n_u700_check/REPORT.md)）：虽测出极高即时 Oracle（Unit Top-1 `25.0%`、Bldg `62.9%`），但在 32 对双池仅 `844.4 / 869.8 Elo`（`17–47` 负于 `Loop@900`），实锤①不能以即时 Oracle 替代真实对局选型；② `lr_scale = 0.75` + 恒定 `opt_entropy_beta = 0.0015` 将收敛整体拖慢约 200–250 轮并使 u900 `h_opt` 滞留在 `0.425`（`S2-1` 为 `0.204`）。`V2N` 将在 5080 跑满 u900（预计 ~22:35）以完成严格闭环。

### 2. Wave 9（Inkling 式主干循环 `rs_loop_10m` + 衰减选牌熵 `recipe_w9_v1`）设计与 5090 真机验收
借鉴 Thinking Machines Lab **Inkling 2 Mini（Looped Transformer）** 的“Prelude → 主干循环 Core → Coda + 零初始化跨圈消息门控 + Prelude 锚定”思想，由 `codex-max`（`gpt-6.3-astra max fast`, Turn #3）实现并在 RTX 5090 一次通过全套真机验收：
- **架构 `rs_loop_10m`**（`10,529,289` 公开参数，含 SPR-Self `10,919,177`）：
  - **Prelude（每拍 1 次）**：实体编码 ×3 + 空间 EMA/CNN + GRU + Echo + Planner Block 0，一次算完 76 路公共记忆 K/V；
  - **Shared Primary Core × `L`（直接取代 Planner Block 1，彻底杜绝旁路绕过）**：36 token（24 Planner + 12 粗网格 `4×3`，宽 `352`，4×88 头，`SwiGLU 640`），含 Pre-RMSNorm、归一化残差分支、Per-head QK-RMSNorm 与 `12×48` Z2 不变粗格→实体几何偏置；
  - **Inkling 跨圈消息门控（Rank-32，`±0.5` 有界）**：第 1 圈全功率执行，$l \ge 2$ 时 $X_l = X_0 + g_l \odot N(Y_{l-1})$，仅 `W_up = 0`（`W_down` 正常初始化），确保 u0 全深度严格等价且 u1 起 `∇W_up` 非零（实测 `0.738`）、u2 起 `∇W_down` 非零（`0.0127`）平滑开启；
  - **全棋盘稠密 Coda（移除 Top-12 与 smoothstep）**：对称 8×6 块上采样回 32×18（与水平镜像精确交换）驱动全部 576 格连续 FiLM；`P^L` 统一驱动 7 路动作、`history/*`、`ValDistill` 与 `SPR-Self`；
  - **配方升级（`recipe_w9_v1`）**：3 元动态 CUDA Graph `betas = [beta_prior, beta_tile, beta_opt]` 实现余弦衰减 `opt_entropy_beta`（u1–350 稳在 `0.0015` 护法术 → u350–850 退火至 `0.00025` 释放末段锐化）。
- **RTX 5090 真机验收全绿**：
  - `verify`：`diff_bits = 0`，145/145 冻结文件 SHA-256 不变，13/13 既有 profile 布局与输出逐位不变；
  - 全量 GPU 单测：**130 / 130 passed**（Wave 9 40 项含 11 CUDA + Wave 8 47 + Wave 7 29 + 冻结 A1 门禁 14），双分支续训逐位一致（`checkpoint 178bb935...` / `policy 74531462...`）；
  - **满尺寸 8 轮含 PPG 真机基准（`W9-B L3`, `192/256/256`, 98,304 席/轮）**：正常轮均 **`38.40s`**、u8 PPG **`62.27s`**，综合均 **`41.38s/轮`（`2,375.5 seats/s`）**，峰值显存仅 **`13.254 GiB`**，`mb0_k3 <= 6.3e-16`，0 回滚 / 0 故障，且 **8 轮后 `‖W_up‖₂` 已真实打开至 `0.0329`**！（5080 微批 `128/192/192` 含 PPG 峰值仅 `10.77 / 11.44 GiB`，富裕 >4.8 GiB！）
- **双机严控对照部署与事前预测**：
  - **`sky-5090` 立即启动 `W9-B`**（`exp_w9_rs_loop_l3_5090_10m`, `rs_loop_10m`, 固定 `L=3`, 衰减选牌熵 `0.0015→0.00025`, `lr_scale=0.75`, 900u，预计 ~10.4h）；
  - **`sky-5080` 待 `V2N@u900` 收官（~22:35）后**，先完结 Wave 8 `V2N@u900` 64 对决战并顺手给 `W9-B@u150/u200` 做跨圈消息门控体检，随后立刻开跑严格匹配对照 **`W9-D`**（`exp_w9_rs_loop_l1_5080_10m`, 固定 `L=1`, 900u）；
  - **事前预测**：① 衰减选牌熵将在保住早期法术（u200–350 `>10%`）的同时，在 u850–900 把 `h_opt` 顺利压回 `0.22–0.30`、收复 Wave 8 恒定选牌熵的末段锐化损失；② `W9-B (L=3)` 的跨圈消息门控将显著打开（消息清零干预 KL `>> 1e-4`，不再像 Wave 8 退化到 `1e-7`），并在 900u 尺度超越同配方 `W9-D (L=1)` 以及挑战 `S2-1/S2-2@u900` 冠军线！

---

## Wave 8 收官裁决（`V2N@u900`）与 Wave 9 `sky-5080` 真机验收 + `W9-B@u200` 跨圈消息早期实测（2026-12-22 23:20）

### 1. Wave 8 收官 64 对双池决战（`V2N@u900` vs `Loop@u900_L4` vs `S2_1` vs `S2_2`）
`exp_w8_anci_v2n_900_10m`（`anci_v2n_10m`, RTX 5080, 900u, `18.39h`, 峰值 `13.56 GiB`, **仅 5 次 PPO 回滚 / 0 故障**）在 u700→u900 后段大幅反攻（`arch_gap 0.640 → 0.463`、`xbow 0.515 → 0.596`、`hog-cycle 0.275 → 0.443`、`h_opt 0.584 → 0.325`、`Mixed spells = 5.10%`）。在 `sky-5080`（`source_sha256 = 71f45806130e...` 与 `sky-5090` 严格一致）完成的 64 对双池标准温 Arena + 16 局探针（[wave8_v2n_u900_final/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave8_v2n_u900_final/REPORT.md)）中：

| Arm | Profile (Purity: Prior=Yes, PrivStateAux=No, PrivCritic=Yes, ValDistill=Yes, SPR-Self) | Classic6 BT Elo (95% CI) | Core80 BT Elo (95% CI) | Δ Elo | vs A0_zero (C6 / C80) | Spell Top-1 (C6/C80) | Unit Top-1 (C6/C80) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`S2_1_u900`** | `anci_10m_full` (`lr_scale=1.0`, `opt_ent=0`, 39 rb) | **1095.2** (1074.6–1117.7) | 1059.1 (1039.4–1077.3) | -36.1 | 80.5% / 75.0% | **29.1% / 26.0%** | 14.3% / 12.5% |
| **`S2_2_u900`** | `rs_10m_full` (`lr_scale=1.0`, `opt_ent=0`, 0 rb) | **1092.7** (1070.7–1113.7) | **1074.0** (1052.8–1093.7) | -18.7 | **89.1% / 78.1%** | 3.3% / 2.8% | 6.3% / 6.1% |
| **`Loop_u900_L4`** | `anci_loop_10m L=4` (`lr_scale=0.75`, const `0.0015`, 1 rb) | 1024.6 (1005.5–1044.7) | 998.1 (979.8–1015.9) | -26.5 | 83.6% / 70.3% | 2.8% / 3.0% | 5.5% / 4.5% |
| **`V2N_u900`** | `anci_v2n_10m` (`lr_scale=0.75`, const `0.0015`, 5 rb) | 1022.3 (999.0–1042.0) | 1018.3 (999.7–1037.2) | **-4.0** | 85.9% / 75.8% | 11.3% / 9.5% | **16.9% / 20.4%** |
| **`A0_zero`** | `apex_10m` u300 (`PrivStateAux=Yes`, Legacy) | 765.2 (735.0–792.4) | 850.5 (828.2–870.7) | +85.3 | — | 4.2% / 2.4% | 5.6% / 4.7% |

- **Wave 8 最终定案与归因**：
  1. **不以 u700 误杀的纪律完全正确**：`V2N` 从 u700（`844.4 / 869.8`）到 u900 暴涨约 **+178 / +148 Elo**，Core80 反超 `Loop_u900_L4` **+20.2 Elo**（`Δ Elo` 仅 `-4.0` 为全阵容最小零样本衰减），并全面验证软归一化 ANCI 恢复了法术 Top-1（`11.3% / 9.5%`）与全阵容 #1 单位落点（`16.9% / 20.4%`）。
  2. **但 Wave 8 两条臂共同落后 Stage-2 冠军线 `-70 Elo`（C6）/ `-55~-76 Elo`（C80）**：二者唯一共同配方差异正是 **`lr_scale = 0.75` + 恒定不衰减 `opt_entropy_beta = 0.0015`**，导致 u900 末段选牌熵（`0.325–0.425`）与落点熵（`0.672–0.71`）仍显著高于 `S2-1/S2-2`（`0.204–0.211` / `0.56–0.59`）。这直接印证了 Wave 9 率先改用**余弦衰减 `opt_entropy_beta (0.0015 → 0.00025)`** 并在 `W9-C` 预留 `lr_scale = 1.0` 对照的判断！

### 2. Wave 9 `sky-5080` 真机验收 & `W9-B@u200` 跨圈消息门控早期机理实测
- **RTX 5080 真机验收全绿**（[run_5080_w9_handoff.log](file:///home/sky/RL/CRRLv2/data/tmp/run_5080_w9_handoff.log)）：`verify` `diff_bits = 0`，`tests/test_wave9_rs_loop.py` **40/40 passed（103.17s）**，双机 `source_sha256 = 71f45806130e69c462a31a1ae9b16fa64158f4730930e50f48d2928f79e05007` 逐字节一致。
- **`W9-B`（5090 实时至 `u278/900`）与 `W9-B@u200` 跨圈消息探针**（[wave9_w9b_u200_probe/probes.md](file:///home/sky/RL/CRRLv2/data/wave9_w9b_u200_probe/probes.md)）：
  - **门控权重 `loop/gate_up` 单调平滑打开**：`u0: 0.0000 → u50: 0.2008 → u100: 0.3185 → u150: 0.3968 → u200: 0.4593 → u250: 0.5173`（`gate_down` 同步 `2.8440 → 3.0249`），至今 `u278` 保持 **0 回滚 / 0 故障**、峰值 `15.05 GiB`、`Mixed spells = 10.61%`、`evA = 0.920`。
  - **仅第 200 轮即已远超 Wave 8 第 900 轮的跨圈因果效应（事前预测②初步命中！）**：
    - `1→2` 深度跃迁：标准温条件落点 KL 达 **`9.28e-4`（C6）/ `8.24e-4`（C80）**（Wave 8 `Loop@u900` 仅 `~1e-6`，放大约 **200–800×**！），**已翻转 `5.67%`（C6）/ `5.23%`（C80）的落点 argmax**；
    - 跨圈消息清零干预（`loop_messages`）：标准温条件落点 KL **`7.95e-4` / `6.91e-4`**、落点 argmax 翻转 **`5.38%` / `4.92%`**，且 24 局换位消息对决在仅 u200 即测得 **`54.17%`（13–11, C6）/ `50.0%`（12–12, C80）**；
    - 门控饱和度仅 **`4.4%`（`0%` 通道饱和，`gate_abs = 0.022`）**，高阶增量 `relative_delta` 按压缩映射规律从 Pass 2 `5.72%` → Pass 3 `0.69%` → Pass 4 `0.13%` 衰减——随着 `gate_up` 在 u250→u900 持续打开，2→3 与 3→4 圈的高阶推演增量预计将按 $|g|^2, |g|^3$ 进一步放大，静待明早 `W9-B@u900` 终检！
- **下一立即动作**：在空闲的 `sky-5080` 启动严格匹配对照组 **`W9-D`**（`configs/exp_w9_rs_loop_l1_5080_10m`, `rs_loop_10m` 固定 `L=1`, 同余弦衰减 `opt_entropy_beta`, 900u, `--publish-history`），与 `sky-5090` 的 **`W9-B`（`L=3`）** 形成零混淆单变量闭环对照！

---

## Wave 9 `W9-B@u900` 终评留档与研究重置（2026-12-23 10:05）

- **`W9-B`（`rs_loop_10m`, 固定 `L=3`, 900u, RTX 5090, `12.254h`, 峰值 `15.39 GiB`, 0 回滚 / 0 故障）最终 64 对双池成绩**：
  - **标准温 10 臂**（[wave9_w9b_u900_arena64/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave9_w9b_u900_arena64/REPORT.md)）：
    - Classic6：`S2_1 = 1094.5`、`S2_2 = 1089.5`、`S2_4 = 1055.0`、`V2N = 1016.7`；**`W9B_L1..L6` 全部打平在 `996.9–1000.3`**（`L1 1000.3` / `L3 999.2` / `L4 997.5` / `L2,L6 996.9`；`L1→L3` 改变了 25% 对局结果但净胜 `−2` 局，`95% CI [-26.0, +26.1]`）；
    - Core80 零样本：`S2_4 = 1061.3`、`S2_2 = 1048.5`、`S2_1 = 1043.5`；**`W9B_L1 (1017.5) > L2 (1002.1) > L3/L4 (998.3) > L6 (992.8)`**，加深循环反令零样本单调退化 **`-24.7 Elo`**。
  - **原温 `(1,1,1)` 8 臂**（[wave9_w9b_u900_temp1/REPORT.md](file:///home/sky/RL/CRRLv2/data/wave9_w9b_u900_temp1/REPORT.md)）：
    - Classic6：`S2_1 = 1117.2`、`S2_2 = 1095.1`、`W9B_L1 = 1018.8 > L6 1005.2 > L4 1000.9 > L3 1000.2 > L2 995.2`；
    - Core80：`S2_1 = 1091.5`、`S2_2 = 1071.1`、`W9B_L1..L6 = 996.6–1009.8`（全深度打平）。
  - **机制与配方审计结论**（[wave9_w9b_u900_probes/probes.md](file:///home/sky/RL/CRRLv2/data/wave9_w9b_u900_probes/probes.md)、[codex_w10_full_reply.md](file:///home/sky/RL/CRRLv2/data/tmp/codex_w10_full_reply.md)）：`W9-B` 跨圈门控虽真实打开（`gate_up 0.931`，`1→2` 条件落点 KL `0.013`），但无动作条件演化与单步改进监督，未能产生净战力收益；同时 Codex 证实无代码回归，Wave 8/9 普遍落后 `S2_1/S2_2` 70–95 Elo 主因系 `lr_scale=0.75`（等价仅训到 `S2-2@u575`）+ 非加权 `opt_entropy_beta=0.0015` + `direct` 课程与陈旧 PFSP 叠加。
- **副机与方向重置**：`sky-5080` 上 `W9-D` 已优雅 `SIGTERM` 暂停于 `u566`（0 回滚，断点保留）；封存 SPR / ANCI / Looped / DeltaNet / R-NaD，转入“人类定大方向 + 奥卡姆剃刀极简基线（Base Arm 1 & Base Arm 2）”路线，待人类拍板后启动。

---

## 研究重置基建落地与双机真机验收：`rs_10m_gru` + BPTT32 + 网页严格试玩 + 双锚点评测 + 性能优化（2026-12-23 11:40）

按人类拍板方案（“物理充分 + 合理不臃肿 + 严格单变量”），由 `codex-max`（`gpt-6.3-astra max fast`）落地全部四项交付并在 RTX 5090 一次通过全量回归（**661 / 661 passed**，含 19 项新增单测、`verify diff_bits = 0`、`46 + 47` 导出零 ABI 漂移、145/145 冻结文件不变、14/14 既有 profile 逐位不变）：

1. **合理记忆主干 `rs_10m_gru` + Seat-Sharded BPTT32/64**：
   - 在 `rs_10m_ema`（原生 32×18 网格 + `Spatial EMA` 恢复无速度帧运动 + `ActionEcho`）上仅加 **1 个 384 维不变 GRU**（公开参数 **`11,140,781`**，取消左右 `h_l/h_r` 拆分），输入为 `rms(dec[:,0])` + 敌方非塔实体与敌方部署中实体（`f16`）各自 `masked sum / sqrt(N)` 池化，零初始化 `gru/planner`；新增 `legacy_belief_aux` 单开关供后续单变量消融；
   - 按席位分层分片实现 **`seq_len = 32 / 64`**（8s / 16s BPTT），保持精确 8 步 PPO、12,288 席/宏步、98,304 席/轮与静态 CUDA Graph 形状，双分支续训逐位一致；同步升级 Core80 信念探针支持 96 局（64 训 / 32 验 + 开局级 bootstrap CI）。
2. **单真源网页人眼试玩（`sim/web_snapshot.cpp` + `web/cr/play_server.py`）**：
   - 在既有网页专用符号 `crsim_web_snapshot` 内复用原生严格打包（与 `VecEnv` 180 拍 D20/D25 逐字一致，16 局 79,060 tick 回放回归全绿，零冻结 ABI 改动）；支持 `--policy [NAME=]PATH.npz` 加载任意 `v1–v4` 有状态/250ms 延迟模型，`--port 0` 真机烟测官方 `u8100` 与 `S2_2@u900` 双全绿。
3. **向量化确定性响应式分路 Heuristic Bot + `eval_every = 100` 双绝对锚点绘图**：
   - 向量化后 48 席批处理由 `4.064 ms → 0.472 ms`（**8.61×**，19,200 决策逐位一致）；48 局评测实测 Base Arm 1 仅 **`10.80s`**（u8 `8–40`）、Base Arm 2 仅 **`6.70s`**（u8 `4–44`）+ `A0_zero@u300` **`13.56s`**（u8 `3–45`），双锚点曲线自动绘入 `plots/evaluation.png`。
4. **全链路性能剖析与 RTX 5090 真机提速实测（0 数值漂移）**：
   - **AutoElo / Arena 评测提速**：合并双 Bank 小批循环前向（Classic6 前向由 `9,891 → 7,900`、Core80 `9,807 → 8,012`），32 对三臂实测 Classic6 **`65.28s → 52.47s`（1.244×，`2.94 → 3.66 games/s`）**、Core80 **`63.69s → 52.35s`（1.217×，`3.01 → 3.67 games/s`）**，510,594 席决策与 384 局结果逐位一致；
   - **双基础 Arm 8 轮含 PPG 真机基准（0 故障 / 0 回滚）**：
     - **Base Arm 1**（`configs/exp_base1_kata_250ms_10m`, `apex_10m`, D20+250ms, Oracle+Ghost+Ledger, CUDA Graph）：稳态 `30.29s`、u8 PPG `52.03s`、均 **`32.69s/轮`（`3,007 seats/s`）**、峰值 `19.46 GiB`、`mb0_k3 = 0`（300u 预计 **~2.75h** on 5090）；
     - **Base Arm 2**（`configs/exp_base2_human_gru_10m`, `rs_10m_gru`, D20+250ms, Strict-S0, BPTT32, CUDA Graph, 5080 微批 `128/192/192`）：稳态 `27.03s`、u8 PPG `47.69s`、均 **`29.72s/轮`（`3,307 seats/s`）**，较 eager（`64.87s/轮`）提速 **`2.182×`**，峰值仅 **`10.56 GiB`**（u8 权重与 eager 0 差异；300u 预计 **~4.2–4.8h** on 5080）。

---

## `reactive-lane-v2`、旧版 300u 双 Base 复盘、三项底座修复与 `Base2@u300` 双口径探针（2026-12-23 17:05）

### 1. 纯公包强启发式标尺 `reactive-lane-v2`（`52286e8`）
- 严格基于原生 Strict Human-S0 公包（校验 `w[:,178] & (1<<20)`、过滤不可见单位 `f22`、零 Oracle/Ghost/Ledger、显式按对局清零），双开发种子（`7301 + 8811`, 96 局/行, Bot 视角）胜率：对 `reactive-lane-v1` **92.7% C6 / 88.5% C80**，对 4 个历史 RL 均胜率由 **`14.1% (108/768) → 51.7% (397/768)`**，`stale_rejected` 由 `394 → 1`（`0.005%`），48 局评测均耗 **`8.05s`**。严格仅作训练外盲测标尺，严禁进入训练 PFSP 池。

### 2. 旧版（修复前）Base Arm 1 & Base Arm 2 300u 实测留档
- **Base Arm 1**（`data/exp_base1_kata_250ms_10m`, RTX 5090, `apex_10m`, D20+250ms, `strict_human_obs=false` + Oracle/Ghost/Ledger, `legacy_belief_aux=true`, `use_action_prior=true`, `opt_entropy_beta=0`, `opponent_sampling=legacy`）：
  - 300u / 29.49M 帧，`2.86h`，峰值保留显存 `22.98 GiB`，总回滚 `ppo=3 / critic=0 / ppg=0 / nonfinite=0`；
  - 对 `reactive-lane-v2`：`u50 33.3% (16-32) → u100 20.8% (10-38) → u200 52.1% (25-23) → u300 50.0% (24-24)`，`stale = 204`；
  - `u300` 行为与指标：`spell_share_mixed = 8.38%`、`h_opt = 0.331`、`h_chosen = 0.707`、`evA = 0.911`、`evC = 0.950`；分卡组胜率失衡（`pekka-bridge 0.869` vs `hog-cycle 0.306`）；u296 PPG `hand = 0.2335 / elixir = 2.5577`。
- **Base Arm 2**（`data/exp_base2_human_gru_10m`, RTX 5080, `rs_10m_gru` BPTT32, D20+250ms, `strict_human_obs=true`, `legacy_belief_aux=true`, `use_action_prior=true`, `opt_entropy_beta=0`, `opponent_sampling=legacy`）：
  - 300u / 29.49M 帧，`3.99h`，峰值保留显存 `12.18 GiB`，总回滚 **`0/0/0/0`**；
  - 对 `A0_zero@u300`：`u50 22.9% → u100 33.3% → u200 41.7% → u300 52.1% (25-23)`；对 `reactive-lane-v2`：`u50 12.5% → u100 18.8% → u200 25.0% → u300 37.5% (18-30)`，`stale = 60`；
  - `u300` 行为与指标：**`spell_share_mixed = 2.11%`**（早崩于 u0→u40）、`h_opt = 0.322`、`h_chosen = 0.758`、`evA = 0.912`、`evC = 0.968`；分卡组 `pekka-bridge 0.913` vs `hog-cycle 0.338` / `xbow 0.474`；u296 PPG `hand = 0.2159 / elixir = 2.5538`。
- **网页试玩偏弱的四重实测归因**：① 300u = 29.5M 帧（不足 CR-Kata 6B 的 0.5%）摊到 Classic6 的 30 组有序对局，每组对局不足 1M 帧；② `sharp_start_frames = 800M` 全程 0 Sharp 局；③ `adaptive_decks = false` 致快节奏操作卡组欠训；④ `Base2` 缺解耦手牌熵致法术早崩、`Base1` 无 ActionEcho 致 `stale = 204`。

### 3. 三项底座修复落地与真机验收（`d8eb061`, `source_sha256 = 9579130f...`）
1. **Fix 1（`belief_label_clock = obs` + 双口径探针）**：C++ 引擎实证 D20 提交仅预扣 `100.f2`、执行才扣 `100.f0/f30` 与换牌；新增每 Bank 6B/席 `BeliefDelay` 队列对齐 `obs_tick`、`done|fault` 与 `new-games` 清零、独立 `BELIEF` 分母；探针同时报告 `obs_truth` 与严格公开证据子集 `visible_only`（处理空法术不可区分反例）。
2. **Fix 2（`opt_entropy_mode = chain_card`）**：基于 `out.act_raw`（detach WAIT/技能）与 `tile_weights` 计算纯 4 手牌链式条件熵，对 `WAIT`/`wait_bias`/技能严格零梯度，CUDA Graph 逐位一致。
3. **Fix 3（`opponent_sampling = balanced`）**：50% 最新 SP + 50% 冻结按 4×12.5% 确定性配额（最新、次新、`(1-p)^2+p(1-p)=1-p` 历史、均匀历史）+ 32 对硬上限移除粘滞锁（13 快照 35% Sharp 实测最新 2 快照新对由 `0/512 → 256/512`、吞吐无退化）。
4. **验收**：Codex 全仓 **687/687 passed** + RTX 5090 满尺寸 8u（Base1 `+0.04%` / Base2 `-0.81%`）+ 双分支续训逐位一致 + `verify diff_bits=0`；Gemini 独立复验 **37/37 passed**；同步 `sky-5080` 校验 `source_sha256` 逐字节一致。

### 4. `Base2@u300` 新双口径 96 开局 Core80 探针实测（[probes.md](file:///home/sky/RL/CRRLv2/data/tmp/base2_u300_probes/probes.md)）
- **记牌能力（Core80 零样本，64 训 / 32 验 = 48,308 验证行）**：
  - `visible_only` 严格已见后离开棋盘的记忆召回 **`hidden.recall_remembered = 59.82%`**（79,335 样本）远超 `planner = 27.94%`；
  - `obs_truth`：`hidden.recall_seen = 61.11%`、`recall_at_8 = 50.76% [46.1%, 55.0%]`、`hand_ap = 0.3689 [0.3255, 0.4081]`、`hand_f1 = 0.3350`（均显著高于 `planner`：`30.50% / 28.72% / 0.2648 / 0.2249`）。
- **算费能力**：
  - `obs_truth` 圣水 MAE：`marginal 1.724`、`public_time 1.692 [1.646, 1.740]` → **`planner 1.443 [1.386, 1.499]`**（95% CI 不重叠、严格跑赢时间基线）、`hidden 1.582 [1.495, 1.668]`；但线性探针 16 桶离散 NLL（`planner 2.588` / `hidden 2.947`）仍略逊于 `public_time 2.540`；
  - `visible_only` 开局前 110 tick（1,408 行）：`hidden.elixir_mae = 0.074`（对比 `public_time 0.547` / `planner 0.500`）。
- **关键反例与保留结论（严防过度解读）**：
  1. **旧版仍开了 `legacy_belief_aux = true`**：本次只证明 `rs_10m_gru + BPTT32` 架构具备记牌算费容量，**尚未**证明关闭特权监督（`legacy_belief_aux = false`）后能否自然涌现；
  2. **u300 期 GRU 尚未真正驱动胜率**：192 局 Core80 `macro` 周期清零对照仅 **`50.52% vs 49.48%`**（`97-95`, `score_drop = 0.0052`），`macro.top1_agree = 99.96%`；
  3. **20s/30s 回手准确率未超多数类基线**：20s `accuracy = 78.1%`（`hand_rate = 20.0%`，恒预测 0 为 `80.0%`）；30s `accuracy = 74.0%`（`hand_rate = 24.7%`，恒预测 0 为 `75.3%`）；
  4. **法术落点退化**：`oracle.spell.top1 = 3.68%`（随机 `3.66%`），`option_mass = 5.24`（对比单位 `326.79`），印证须启用 `chain_card` 条件手牌熵。

### 5. 三方协作与文档系统精简升级
- 全局 `codex-collab` Skill 升级三道隔离 + `codex_tmux.py` 修复 `request_id → turn_id` 精确绑定；仓内精简 `AGENTS.md`（22 行）、`docs/RESEARCH_CHARTER.md`（23 行，补齐路线项 4 `sub-step delay`/多牌时机与项 5 逐步去先验/日程）、标注旧自主模式文档归档头，并在本文档顶部建立 `<= 20` 行「当前状态」防压缩失忆。

---

## `rs_3m_gru` 落地、双机速度校准与方案 A（速弩 1v1 `10M vs 3M`）启动（2026-12-23 19:18）

- **战略定调**：经人类与 Gemini/Codex 盲审一致确认，暂时搁置 CR-Kata 外挂对照，双机全投入 Strict Human-S0，先在速弩 1v1 上按**等帧数 + 等 5090 墙钟**双口径实测 `rs_10m_gru (11.14M)` vs `rs_3m_gru (3.02M)` Scaling Law，并新建 [docs/NEXT_GOALS.md](docs/NEXT_GOALS.md) 记录后续研究构想（含反事实双方停手物理辅助任务、正弦周期熵、`FirstLight-Zero` 借鉴项等）。
- **代码交付与验收（`c826a74`，`source_sha256 = 11b0e566...`）**：
  - 新增 `rs_3m_gru`（`d=192, ent_L=2, plan_L=2, grid32=64, gru=160, c_tile=16`，部署 `3,023,549` / 含辅助头 `3,089,469`），15/15 既有 profile 布局与输出 0 漂移；
  - `probes.py` 新增 `--pool fixed --deck <deck>` 支持固定卡组 8 选 4 手牌循环探针与 `macro` 清零对决；`health.py` / `trainer.py` 新增轻量 `actions.play_by_card` 分卡出牌与出牌圣水统计；
  - 同步定位并修复 `cuda_graph.py` 捕获期间 Python GC 回收旧图导致 capture invalidation 的隐藏缺陷；
  - 验收：5090 284/284 相关回归全绿 + `verify diff_bits=0` + Gemini 独立复跑 19/19 passed + `sky-5080` 19/19 passed。
- **双机 8 轮精确测速（速弩 1v1, `256/256/256`, BPTT32, `ppg_every=8`, 0 回滚 / 0 故障）**：
  - `sky-5090`：`rs_10m_gru = 26.755s/轮 (3,674.2 sps, 11.79 GiB)`，`rs_3m_gru = 21.595s/轮 (4,552.1 sps, 10.75 GiB)` → **同卡速度比 `R = 1.238931×`**（反转测试顺序两次 u8 权重逐位一致、耗时差 `<= 0.12%`）；
  - `sky-5080`：`rs_3m_gru = 37.921s/轮 (2,592.3 sps, 10.75 GiB, mb0_k3 <= 6.1e-14)` → 5090/5080 硬件速度比 `1.756×`；
  - **等墙钟精确对齐**：`10M@u100/u200/u300` 对应 `3M@u123.9/u247.8/u371.7`，精准落入 `3M` 每 25u 发布的 `u125/u250/u375`（误差 `< 0.9%`），同时 `u300 vs u300` 覆盖严格等帧数对比。
- **双机启动配置（三维度纯度：`人工动作先验=Yes / 特权记牌算费监督=Yes(obs时钟) / 特权Critic=Yes`）**：
  - `sky-5090`：[configs/exp_scale_xbow_10m/run.cfg](configs/exp_scale_xbow_10m/run.cfg) → `data/exp_scale_xbow_10m`（`300u`, `eval_every=50`, 预计 ~2.25h）；
  - `sky-5080`：[configs/exp_scale_xbow_3m/run.cfg](configs/exp_scale_xbow_3m/run.cfg) → `data/exp_scale_xbow_3m`（`375u`, `eval_every=25`, 预计 ~4.0h）。
