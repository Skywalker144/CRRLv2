# CRRLv2 · 方向 A

方向 A 的[研究目标](docs/RESEARCH_CHARTER.md)定义了从零自博弈、零人类战术先验和 250 ms 反应延迟的边界。[研究备忘](docs/NEXT_GOALS.md)记录待验证的想法，[研究日志](docs/research_log.md)保留历次实验和证据。

单卡自博弈研究环境，包含 C++17 模拟、公开观测、Apex 与 DualLane Critic、双 Bank 采集、Joint PPO、PPG、配对 PFSP 联赛、评测和人机网页。当前部署基线为 CR-Kata-v2 u8100，19,590,225 参数。来源和许可见 [第三方声明](THIRD_PARTY_NOTICES.md)，研究约定见 [RULES.md](RULES.md)。

## 运行

在 Linux x86-64-v3 上使用 Conda 环境 `pytorch`，包含 Python 3.10、NumPy、SciPy、Matplotlib、PyTorch 2.12.0+cu132、GCC 15.2、pytest 和 Playwright Chromium。构建还需要 Bash、flock 和 GNU binutils。验收使用 RTX 5090，CUDA 模式不会降级。

```bash
bash scripts/build.sh --force
bash scripts/run.sh verify
bash scripts/run.sh match
bash scripts/run.sh tournament
bash scripts/run.sh benchmark
bash scripts/run.sh rollout --pool classic6
bash scripts/run.sh rollout --pool core80
bash scripts/run.sh web --port 0
conda run --no-capture-output -n pytorch python -m pytest -q -s
```

构建脚本优先寻找 Conda GCC 15+，无参数时按编译器、选项与源码摘要复用双库。主库只导出 46 个原始符号，网页库仅多一个 `crsim_web_snapshot`，用于渲染、原生 Strict-S0 公包和开局时配置 D25。脚本使用的引擎表随源码保留。官方资源已在本机就位。全新检出时，按 [上游发布页](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.0.0) 准备以下忽略文件。

- `data/official_weights/` 放入 `actor_u008100.npz`、同名 JSON 清单、`static_tab_v4.npy` 和 `card_desc_v4.npy`。清单取自固定上游提交的 `weights/`。
- `data/reference/apex18m_torch.py` 为同一提交的 `runtime/apex18m_torch.py` 原件，仅用于 verify 和测试。先验证源码 SHA-256 再运行。正常推理、评测与网页均使用本地包。

对弈服务默认使用官方 u8100。可重复传入 `--policy [名称=]文件.npz`，每个文件须有同名清单。服务器按所选策略设置指令与反应延迟，渲染数据和策略公包分开获取。换局时重置历史，延迟出牌被拒绝时保留原意图，不重采样。

```bash
bash scripts/run.sh web --port 0 --policy Official=data/official_weights/actor_u008100.npz --policy "GRU=$POLICY"
```

## 模块与接口

| 路径 | 职责 |
|---|---|
| `sim/` | 原始引擎、表、ctypes 绑定与独立快照扩展 |
| `python/crrlv2/env/` | 单局与向量环境、公开契约、H1/H2-Card 编解码、卡池、坐标 |
| `python/crrlv2/models/apex_deploy.py` | 独立的 CPU FP32、CUDA compensated BF16 部署参考 |
| `python/crrlv2/models/` | 可训练 Actor、特权 Critic、Z2 算子、分布、镜像与官方权重转换 |
| `python/crrlv2/training/` | 物理席位 RNG、采集、联赛、GAE、终局回放、三优化器学习器、健康监控和断点 |
| `configs/`、`python/crrlv2/{profiles,config,provenance}.py` | 配置继承、几何约束和运行身份 |
| `python/crrlv2/evaluation.py`、`solvers.py` | 同开局交换策略、胜率矩阵、Bradley–Terry Elo、Nash LP 和 PRD |
| `python/crrlv2/{experiment,autoelo,publication,plotting}.py` | 按 GPU 调度实验、联合定级、公开策略快照和离线 PNG |
| `web/cr/` | 本机单局共享竞技场、实时画布与离线 HTML 回放 |
| `tests/` | 真机对照、逐 tick 重放、坐标与引擎裁决、求解器、浏览器交互 |

单席公开包为 uint32[3712]，H1 为 uint32[4,576,4]。H2-Card 按四个逻辑分片上的可出手牌压缩。在自视角下普通牌的横向镜像为 17−x，偶宽建筑为 18−x，后者禁用第 0 行和第 0 列。世界镜像为 18000−x。地面单位部署时引擎可在格心基础上继续执行吸附。

## 模型与采集

当前训练基线同时启用 5 tick 反应延迟与 Strict Human-S0。见 [A1 时序、字段表和门禁](docs/human_protocol.md) 与 [双开关冒烟配置](configs/human_s0_smoke/run.cfg)。历史部署模型按随附清单选择协议。

从根目录以 `PYTHONPATH=python` 运行 Python。以下示例使用 32 个常驻环境，每局决策 32 次。CLI 默认使用完整尺寸，支持同一组卡池与排除开关。

```python
from crrlv2.models import ApexActor, DualLaneCritic
from crrlv2.models.export import export_actor
from crrlv2.training import Collector, RolloutConfig

actor = ApexActor.from_npz().cuda()
critic = DualLaneCritic(seed=8100).cuda()
cfg = RolloutConfig(envs_per_chip=4, ticks=64, pool="classic6")
with Collector(actor, critic, cfg) as collector:
    batch = collector.collect()
    print(collector.metrics)
out = actor(batch.packed[0, -1, :cfg.learners], batch.oracle[0, -1])
export_actor("data/models/actor.npz", actor, update=8100)
```

官方 `apex_18m` 使用 512 维 Transformer、256 个粗网格通道和 32 个落点通道。研究尺寸 `apex_6m` 和 `apex_10m` 分别取 (288, 128, 24) 和 (352, 192, 24)，深度与头数不变。训练态返回三项 AUX 和 z-loss，部署包只包含官方 18M 的半权重布局与静态表。官方包没有 AUX 和 Critic 权重，二者按上游初始化器独立生成。

- `bf16_train` 为默认训练与采集模式，参数为 FP32，投影和卷积按 BF16 舍入输入和反向梯度并用 FP32 累加。
- `fp32_reference` 关闭 TF32。对照部署版时将两个前向放在 `primitives.precision("fp32_reference")` 上下文内，让 cuDNN 使用相同设置。
- `bf16_compensated` 用于部署对照，复现指定线性层的高低位补偿。使用 `torch.no_grad()` 推理。
- 默认按部署顺序归约。需要逐位镜像时传入 `exact_z2=True`，在 GPU 上按公开包与 Oracle 的字典序选择规范方向，只运行一次网络，再把 Tile 和空间 AUX 翻回原方向。完全对称输入对镜像输出取平均。`return_features=True` 返回网络内部方向的中间特征，默认关闭。

每个 Bank 包含四个逻辑分片，每片 E 个环境，E 须为 4 的倍数。每个分片先排 E 个逻辑第一席，再排 E/2 个自博弈第二席和 E/2 个冻结第二席。默认 E=128、T=128，两个 Bank 交错，每局 64 次决策。每次 `collect()` 冻结一份当前策略与价值网络。默认冻结对手为构造采集器时的 Actor，可通过 `opponents={id: model}`、`selector(bank, chip, pair_index, pair_id)` 和 `temperatures={id: temperature}` 按配对指定对手与条件温度。模型 ID 在采集器生命周期内对应固定权重。使用上下文管理器释放原生线程和缓存。

| 字段 | 形状或语义 |
|---|---|
| `packed`、`masks` | [4,T,2E,3712] 的 int32 原始位，掩码为第 104 至 176 字的视图 |
| `oracle` | [4,T,3E/2,4,576,4]，仅存学习席 |
| `both_actions`、`actions`、`old_logp` | 双席动作、学习席动作视图、学习席的槽位与条件落点 logp，末维均为 2 |
| `critic_packed` | 当前双席特权包，两个研究开关均关闭时与 `packed` 共享存储 |
| `accepted`、`stale_rejected` | 引擎原始裁决、延迟观测下合法但提交被拒的席位 |
| `valid`、`transition_mask`、`free` | 双席均接受或过期拒绝且无故障、有效且未终局的 t→t+2 连接、学习席有效且有非 WAIT 动作 |
| `first_side`、`opponent_slots`、`pair_id`、`episode_id`、`decision_index` | [4,T,E]，对手 ID 为 −1 表示自博弈，局号为 2×配对号加换边序号 |
| `rewards`、`short_rewards`、`v`、`vs` | 逻辑第一席的零和终局奖励、短期奖励与两项冻结估值，第二席取反 |
| `tail_packed`、`tail_v`、`tail_vs` | 时间轴长度为 2，按 Bank 顺序保存下一拍的观测和估值 |

默认 H2-Card，每个非空容量桶首次使用时将 CUDA 展开结果与 H1 全量逐字节核对。传 `--oracle-mode 1` 切至 H1。学习席以 5% 概率整席按 H=0 打包，冻结席和 `--evaluation` 关闭 Drop。CLI 的 `seconds` 从采集快照与分配开始，到两路尾值与一致性检查结束。另报 `collection_seconds`，截止到两路模拟器排空与数据入缓冲区。两者都不含模型加载和环境初建。峰值按 PyTorch CUDA 分配器统计。

## 单卡训练

当前入口是 [configs/baseline](configs/baseline/run.cfg)。暂用 10M GRU、固定速弩镜像局、Strict Human-S0。每轮最多 98,304 个有效学习席决策。每个分片一半环境自博弈，一半由 PFSP 选取历史对手。默认不训练或引入 Exploiter。

| 文件 | 主要设置 |
|---|---|
| [run.cfg](configs/baseline/run.cfg) | 组合其余文件，设置种子、预算、断点和绘图 |
| [env.cfg](configs/baseline/env.cfg) | 卡组、排除规则、公开观测、两种延迟与 Critic 视野 |
| [net.cfg](configs/baseline/net.cfg) | 模型、BPTT 长度与随机初始化的等待偏置 |
| [system.cfg](configs/baseline/system.cfg) | 采集规模、宏批、微批、预打包与 CUDA Graph |
| [ppo.cfg](configs/baseline/ppo.cfg) | 学习率、PPO、Critic、回报、先验、熵与参考策略 |
| [ppg.cfg](configs/baseline/ppg.cfg) | PPG 周期、锚点、蒸馏、手牌、圣水与扩展任务 |
| [pfsp.cfg](configs/baseline/pfsp.cfg) | 快照、对手采样、换边队列和卡组自适应 |
| [eval.cfg](configs/baseline/eval.cfg) | 训练中评测的对手、开局、温度和频次 |

先用 `bash scripts/run.sh check-config --config configs/baseline` 检查合并结果。默认 300 轮，训练须另行确认。两台机器都在独立命名的 `tmux` 会话内开跑，先查显卡并按 [AGENTS.md](AGENTS.md) 登记实际 PID、目录与日志。每次新实验使用独立目录，冻结的 `data/baseline_v1_classic6/` 只读。

### 怎样只改一项

配置入口为目录或其中的 `run.cfg`。相对路径按声明文件所在位置解析。多个 `@include` 依次合并，当前文件优先。例如在 `configs/no_hand/run.cfg` 中只关闭手牌监督，其余设置沿用基线。

```ini
@include ../baseline/run.cfg

[learner]
opp_hand_weight = 0
```

| 想研究的问题 | 对应设置 |
|---|---|
| 初始策略是否偏好等待 | `wait_bias_init` 只影响随机或共享随机初始化。导入权重时保留学到的偏置 |
| 分圣水的出牌倾向 | `mana_prior_kl_weight` 对应起点，`mana_prior_kl_floor` 对应终点，区间外保持端点值 |
| 高圣水时的额外损失 | `full_elixir_leak_weight` 独立生效。与 Critic 的 `short_leak_weight` 分开 |
| 私有真值的贡献 | `opp_hand_weight`、`opp_elixir_weight` 分别控制 legacy 辅助头。基线用 `obs` 对齐延迟观测 |
| 价值蒸馏的贡献 | `ppo_value_weight`、`ppg_value_weight` 分别作用于两个阶段 |

各损失权重设为 0 即关闭该项。移除全部三项动作先验时，同时把等待偏置、控费 KL 和满费损失设为 0。独立做消融时只改待测项。关闭动作先验仍保留训练期辅助任务和特权 Critic，报告时分别标注。

控费 KL 的时钟是本轮开始前的累计有效席帧数。在 15M 到 90M 帧之间用一条余弦从 0.04 降到 0，52.5M 帧时为 0.02。落点熵有独立的两段对数线性衰减。选牌熵和预热使用轮数。策略优势只取终局胜负，短期塔血、皇冠和溢费仅供 Critic 使用。

### 续训和监测

- 每次新实验显式指定 `--run-dir`。命令行 `--updates` 和 `--max-hours` 限制这次调用的追加预算，先到者为准。中断请求在本轮结束时保存原子断点。
- `--resume` 严格校验完整生效配置、初始化来源、引擎契约、算法和 PyTorch 版本。恢复权重、三组优化器、随机数、时钟、回放与联赛，重开未结束的对局。新格式不续接旧训练断点。历史结果以原运行的 `provenance/` 为准，已发布的 NPZ 和同名 JSON 仍可加载。
- Plan A 和两组 Classic6 对照的历史配置已随原运行存档。仓内同名入口使用新日程。Classic6 的 Strict 对照移除了已退役的 A0_zero 锚点。启发式对手只用于评测，若还指定 `eval_opponent` 则同开局评估两者。
- PPO 对每个宏批复核更新前后 KL，PPG 对整轮复核，Critic 有独立事务。未通过检查的更新回滚。`emagnet_fwd` 只在 PPO 步通过后滑动更新参考策略，`rnad` 在指定轮数刷新。两者默认关闭。
- `metrics.jsonl` 记录逐轮指标，`health.json` 汇总最近至多 16 轮，`eval_metrics.jsonl` 记录换边对局。训练耗时不含评测和绘图，评测保存并恢复随机流。辅助任务的异常见 `eval_errors.jsonl`。

### 吞吐与显存

- `[train] fast_data` 让当前 Critic 输入留在 GPU。主机只取计算标签和回放抽样所需的数据。回放补丁写入独立副本。
- `[train] cuda_graphs` 在 Apex 和有状态 A1 Actor 上捕获固定形状的损失与反向、锚点及 KL 复查前向。它与 `compile` 互斥。各宏批的分母、调度系数、初始状态和标签在重放前更新，优化器与事务在图外执行。
- `[train] fast_embedding` 使用 PyTorch 的嵌入查表反向。它和微批大小都可能影响浮点累加顺序。做逐位复现时固定配置、硬件和软件版本。
- `[rollout] prepack` 在另一个 Bank 推理期间准备 Strict 公包。`value_micro` 按行拆分单拍估值。`frozen_graph_rows` 限制冻结对手推理图的最大行数，首个符合条件的形状会被缓存，异形批走 eager。

速弩基线启用以上优化。记录 `metrics.jsonl` 中整轮 `learner_sps` 和 `peak_reserved_gib` 时要覆盖 PPG 轮以及回放开始混入后的轮次。

### 辅助任务与离线探针

下表列出各模式可用的监督信息。是否参与优化还取决于相应损失权重。

| `[learner] aux_mode` | 私有状态标签 | 对手动作条件 | 学习目标 |
| --- | --- | --- | --- |
| `legacy`（默认） | 有 | 无 | 保持原 PPG，默认允许价值蒸馏 |
| `belief_v2` | 有 | 无 | 对手八卡、手牌及四个队列位置、16 桶圣水，保留 WDL、塔血变化和空间监督 |
| `spr_self` | 无 | 无 | 自身意图条件的未来公包潜向量、占格、可见生命存量变化和敌方出现事件 |
| `spr_both` | 无 | 有 | 增加对手同拍提交意图，按延迟手牌几何旋转 180° |
| `hybrid` | 有 | 无 | `belief_v2` 与 `spr_self` |

四种新模式可用于有状态 A1。默认 `aux_phase=ppg`，改为 `ppo` 后新增损失由 `ppo_aux_weight` 缩放，PPG 锚点和 KL 复查保留。
`spr_weight`、`pub_spatial_weight`、`pub_hp_weight` 和 `belief_v2_weight` 默认依次为 0.25、0.20、0.10、1.0。
潜向量预测使用同 Bank 的 2、6、12、20 拍，允许跨 16 拍 BPTT 段，截断于换局、断链和 rollout 尾部。
目标编码器只读取单帧延迟公包，使用共享 ID 表及两层投影的 EMA，默认 `spr_ema_decay=0.99`。
每批目标在更新前冻结，编码器随优化事务回滚并写入断点。v4 发布仅保留策略白名单。
占格和可见生命存量变化使用 4、8 拍，单位为千点 HP（含护盾）。变化量包含移动、显隐等因素。
出现事件比较未来第 1、2 拍可见单位和投射物的类别与边路计数，无法识别等量同时进出。

```bash
conda run -n pytorch python scripts/run_probes.py "$POLICY" --work-dir data/tmp/probe_dev \
    --pool fixed --deck xbow --seed 7301 --openings 96 --stride 8 --steps 1200 --duel-every 16 --duel-part macro
```

`POLICY` 指向已发布的 A1 v3 或 v4 NPZ，旁边需有同名 JSON。输出 `probes.json` 与 `probes.md`。
默认不运行额外胜率对照。设置 `--duel-every` 后，同一开局交换干预席位各打一局，可仅清零 `macro`、`micro` 或 `echo`。
独立的单步反事实只干预本拍输入状态。Oracle 参考图按消费帧时间戳对齐，平坦图单列，绝不输入策略。
Core80 线性探针按开局拆分训练和验证，两席成组，按训练集统计量标准化。开局数至少 24 时固定拟合结果，对验证开局整组重采样 2,000 次，报告 95% 区间。96 个开局分为 64 个训练开局和 32 个验证开局。已见分层只在离线计分时使用延迟的事件账本。
手牌回归以离手时刻为起点，10、20、30 秒后判断是否在手。JSON 按基础卡 ID 细分。
拒绝包含 97301 或 98301 的整个种子范围。小样本仅用于检查链路，请同时查看各项分母和干预适用性。

### 信用分配、Critic Ghost 与开发评测

`[learner]` 的 `gae_lambda_policy` 和 `gae_lambda_value` 默认均为 0.99，范围为 0 到 1。
前者控制策略优势，后者控制长短价值目标。`replay_mix_frac` 默认 0.05，范围为 0 到 0.5。
终局回放仅替换 Critic 样本，前 4096 个样本线性升温，设为 0 可关闭替换。

`[rollout]` 的 `critic_ghost_horizon` 默认为 60，Strict Human-S0 可取 0 到 120 的整数 tick。
设为 0 时 `PrivCritic=NoGhost` 仍使用当前私有状态。预测期短于 20 tick 时首个物理快照截到末拍，
短于 30 tick 时关闭技能预测。跨机同步后请用 `bash scripts/build.sh` 重建引擎以支持完整范围。
公开包独立打包，始终关闭 Ghost。共享单包的旧配置只接受默认值。

Arena 可直接接收带清单的 A1 NPZ。目录默认取最新发布版，搜索 `policies/`、`actors/`、`history/` 和
`pure_actor/`。新格式可将同轮原生断点导出到输出目录的 `exported/`。
`--benchmark` 指定固定参照，可直接用单独轮次的 NPZ。`--mode benchmark` 只打参照对局，
`both` 在完整循环赛中复用参照对局。结果见 `REPORT.md` 和 `report.json`，
`eval/` 与 `probes/` 保留按权重和评测设置区分的缓存，`--force` 强制重算。
探针使用标准温度和补偿 BF16，`scripts/run_probes.py --probes` 可选择子集。

有状态池化评测默认以固定 48 行捕获 CUDA Graph，保留强制 WAIT 拍的记忆更新。
用 `--no-recurrent-cuda-graphs` 或 AutoElo 的 `[evaluation] recurrent_cuda_graphs = false` 切回独立缓存的 eager 路径。
基准计时包含加载、预热和捕获，检查每个存活席位的动作、完整终局记录和配对开局。
开发工具拒绝与留出种子重叠的区间。最终冻结后仅 `python -m crrlv2.eval_suite` 支持
`--allow-final-holdout-freeze`，结果 JSON 显式标记 `holdout_evaluation=true`。

## 多臂实验与 AutoElo

```bash
bash scripts/run.sh experiment --config configs/exp_smoke --work-dir data/example_exp --dry-run
bash scripts/run.sh experiment --config configs/exp_smoke --work-dir data/example_exp
bash scripts/run.sh autoelo --work-dir data/example_exp --config configs/exp_smoke/eval.cfg --dry-run
bash scripts/run.sh autoelo --work-dir data/example_exp
bash scripts/run.sh plot data/example_exp/autoelo
```

`exp.cfg` 在 `[experiment]` 设置每臂总预算 `updates` 或 `max_hours`、`shared_init` 与逗号分隔的 `gpus`，每个槽位串行运行一臂。单卡用 0。`[arms]` 按名称指向训练配置。`[evaluation] config = eval.cfg` 启用收尾评测。干跑只解析计划。实际执行通过 `.lock` 独占目录，保存 `plan.json`、`status.json`、`logs/` 与 `runs/`。用同一实验命令恢复，按已存档进度扣除累计训练秒数和轮次，跳过已完成的臂。

同一模型尺寸的臂共享一份经过 SHA-256 核对的 Actor 和 Critic 初值，要求种子一致。跨尺寸按几何分组独立初始化。`initialization/` 保存初值及回执，`runs/<arm>/policies/` 保留 u0 和各断点的公开参数。6M 和 10M 使用独立研究格式，部署接口仍要求官方 18M 契约。

AutoElo 按 `stride` 抽取存档，保留首尾，以 `neighbors` 连接臂内相邻样本。臂间按 `match_by = update` 或 `elapsed` 双向选最近样本。`final_cross = true` 补齐终局对阵。所有已赛边联合拟合 Bradley–Terry，缺赛边不计先验。时间轴为每臂累计训练秒数。相同权重、契约与配对设置复用经校验的逐局缓存。查看 `autoelo/results.json`、`REPORT.md`、`plots/elo.png` 和 `plots/population.png`。后者包含终局交叉得分、Nash 与 PRD 权重。

## 对战与基准

```bash
bash scripts/run.sh match --pool fixed --deck xbow --pairs 4 --seed 8100 --entrants standard sharp
bash scripts/run.sh tournament --pool mixed900 --exclude7 --exclude8 --entrants standard sharp greedy 1,0.7,0.8
bash scripts/run.sh match --entrants standard standard@data/other/actor.npz --output data/comparison
```

其他权重须使用相同部署契约并附同名 JSON 清单。STANDARD、SHARP 分别使用 (1, 0.5, 0.5)、(1, 0.25, 0.25)。GREEDY 保留 WAIT 概率，条件选牌和落点取最大。自定义温度首项固定为 1。每个物理席位独立使用 SplitMix64。配对内两局仅交换策略，默认每组合一对，结果覆盖写入 `data/<命令>/results.{json,md}`。可用 `--output` 分开保存。Elo 以 1000 为中心，采用两局对称先验。小样本只适合检查流程。

`fixed` 默认 3.0 速弩，`classic6` 抽取两套不同经典牌。两者默认关闭排除，速弩命中七卡排除集。`core80`、`full900`、`mixed900` 默认开启排除，使用 Standard 形态。混合池按 30% 核心、60% 全量、10% 全量单卡变异取样，无法合法变异时保留原牌。使用 `--[no-]exclude7`、`--[no-]exclude8` 分别控制。

网页默认仅监听 `127.0.0.1:8790`，可用 `--port 0` 自动分配端口。选择红蓝席位、采样和双方卡组后重开。HTTP 自选卡组用八个不同的基础卡名组成数组。冠军在场时可用技能按钮，动态圣水费用取自公开手牌。对手只读取公开包。

`verify` 比对表、权重、真实对局输出、双席隐藏扰动和压缩 Oracle。完整 pytest 还会针对固定轨迹摘要重采样 16 局，逐 tick 比较两个动态库，并以真实网页操作复核决策。测试需数分钟。基准使用 128 环境、20 线程、H1、60 tick 预测与 5 tick 决策，分别测 C++ 调用、含传输的前向和含批量采样与模拟的端到端吞吐。端到端以 8,976 seat-decisions/s 的 90% 为门槛。
