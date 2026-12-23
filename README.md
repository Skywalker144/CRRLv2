# CRRLv2 · Phase 4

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
bash scripts/run.sh web --port 8790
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

研究配置可独立启用 5 tick 反应延迟与 Strict Human-S0。见 [A1 时序、字段表和门禁](docs/human_protocol.md) 与 [双开关冒烟配置](configs/human_s0_smoke/run.cfg)。默认沿用现有 D20 或 D25 协议。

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

首次运行选择仓库内的新目录。以下命令按顺序执行一次短测试，再从上次保存位置追加一次更新。

```bash
bash scripts/run.sh check-config --config configs/smoke
bash scripts/run.sh run --config configs/smoke --run-dir data/example --updates 1
bash scripts/run.sh run --config configs/smoke --run-dir data/example --resume --updates 1
```

### Classic6 长训

`configs/baseline_v1_classic6` 从零开始。以下是正式启动和重启命令，验收与调参请显式指定独立目录。

```bash
bash scripts/run.sh check-config --config configs/baseline_v1_classic6
bash scripts/run.sh run --config configs/baseline_v1_classic6
bash scripts/run.sh run --config configs/baseline_v1_classic6 --resume
```

训练配置接受目录或单个文件。每个 `@include` 相对声明文件解析，按出现顺序合并，当前文件优先。默认输出到 `data/<相对 configs 的配置路径>`，省去末尾的 `run.cfg` 或 `exp.cfg`。使用外部配置必须显式传入仓库内的 `--run-dir` 或 `--work-dir`。训练的 `[run] updates` 和 `max_hours` 默认 0，表示无该项限制。命令行正数预算按本次调用追加，同时设置时以先到者为准。总上限为 60 亿有效学习席。Ctrl-C 或 SIGTERM 请求在当前更新结束时保存原子断点。再次启动时沿用同一训练配置，临时修改过的评测间隔也须保留。

以下命令用独立目录缩短首次评测等待时间。正式目录保留给长训。

```bash
bash scripts/run.sh run --config configs/baseline_v1_classic6 --run-dir data/example20 --updates 20 --eval-every 20
bash scripts/run.sh run --config configs/baseline_v1_classic6 --run-dir data/example20 --resume --updates 2 --eval-every 20
bash scripts/run.sh plot data/example20
```

| 配置 | 正式基线 | 18M 验收 | 快速测试 |
|---|---:|---:|---:|
| 每片环境 × 拍数 | 128 × 128 | 128 × 128 | 4 × 48 |
| 每轮学习席 | 98,304 | 98,304 | 1,152 |
| 历史快照间隔 | 50 | 16 | 2 |
| PPG 间隔 | 自动 8 或 16 | 自动 8 或 16 | 2 |
| 断点间隔 | 50 | 8 | 1 |
| 纯 Actor 导出间隔 | 100 | 32 | 关闭 |
| 评测间隔 | 100 | 100 | 关闭 |

- 默认从零初始化。新实验可用 `--weights data/official_weights/actor_u008100.npz` 初始化 18M 公开参数，AUX 和 Critic 独立初始化，优化器和进度从零开始。可重复传入 `--inject-exploiter FILE.npz` 注入冻结对手，缺少的 AUX 补零。两种导入均检查部署契约、同名 JSON 和摘要。
- `--resume` 绑定完整生效配置、初始化来源摘要、数据和引擎契约、算法及 PyTorch 版本。恢复参数、三组 AdamW 状态、调度、随机数、采样时钟、已完赛回放和联赛。按照上游 new-games 语义重建两路开局，丢弃半局、未完成配对和未入池的临时样本。断点在 `checkpoints/`，在首次采集前即提交 u0。保留最近两代、校验过的上一代指针及独立冻结池副本。两份指针均失效时按轮次倒序验证索引。恢复会核对当轮导出，从断点的 records 记录修复缺失的训练指标，补齐 JSONL 行尾。正常结束额外保存末轮。超出恢复进度的日志保存在 `*.orphan-*`。
- 每轮一半自博弈、一半冻结策略。默认从 8 亿有效学习席开始启用 35% Sharp 候选，条件温度 0.5，网页 Sharp 仍为 0.25。此阶段累计至少 200 对 PFSP 后，每次发牌有 50% 机会自适应抽取。Classic6 用六套牌的固定序号映射原型，自适应匹配排除空原型和重复卡组，固定卡组模式允许镜像。默认每槽最多排队 8 腿，配对满 64 轮作废，已安装的腿继续持有对手引用直到结束。可在 `[league]` 设置 `max_pending_pairs_per_slot`、`max_pair_age_updates`，通过 `max_fifo_len`、`pending_pairs`、`oldest_pair_age` 和 `expired_pairs` 观察。每 600 轮的历史快照标记里程碑，受 40 个历史槽与在用保护约束。8 是满池时对未占用里程碑的淘汰阈值。另有 8 个 Exploiter 槽。
- `macro_ticks` 取 16、32、64 时，满尺寸每轮分别最多 8、4、2 步 PPO，以及 16、8、4 步 Critic。全强制 WAIT 的 PPO 批次跳过。每个有信号的 PPO 候选都先检查更新前 k3，通过后再复查更新后 k3，两者均合格才提交并推进随机流和 EMA。可配 `lr_scale` 为 1、0.5、0.25。各项有效分母先跨四片和整个宏批次求和，再分微批反传。PPO 候选、整轮 PPG 和整轮 Critic 各有独立回滚边界。
- `[magnet]` 默认 `mode = none`，不分配 EMA。设为 `emagnet_fwd` 时，以冻结 EMA 对动作和条件落点计算前向 KL，`alpha` 控制权重，`decay` 控制每个已提交 PPO 步后的 EMA 更新。EMA 随断点保存，部署导出只保留公开 Actor。
- `metrics.jsonl` 逐轮记录训练和联赛数据，`health.json` 包含最近至多 16 轮健康统计。计时从采集开始，包含尾估值、动作统计、GAE、标签、回放、优化及当轮快照、存档和导出，截止于写本轮日志之前。学习席吞吐用有效学习席数，双席吞吐用两倍环境决策数。满费 WAIT 统计按可行动且圣水至少 9.65 的席位计算，防漏水损失起点为 9.5。

### 配置与监测

- `baseline_v1` 提供 18M 公共设置。`baseline_v1_core80` 和 `baseline_v1_mixed900` 启用七卡与八卡排除。`baseline_v1_xbow` 使用固定速弩，关闭两项排除。`apex_6m_xbow`、`apex_10m_xbow` 继承其规则。`acceptance_18m` 为 Classic6 的高频存档配置，`smoke` 为 Classic6 小批次测试。
- `[train] compile = false` 保留 eager。开启后仅编译参与梯度计算的 Actor 与 Critic 前向及其反向。采集、锚点、KL 复查和优化器仍使用 eager。编译在 RTX 5090 上有热态收益，固定输入的输出与梯度相对误差未全部通过 1e-4 门槛，科研对照应独立建目录。微批只拆分计算，宏批分母、更新次数与 Oracle 不变。
- `[evaluation]` 设置 `eval_every`、`eval_pairs`、`eval_opponent`、`eval_temperature`、`eval_seed`。Classic6 每 100 轮复用当轮 `pure_actor/` 快照，遇到非导出轮次则在评测结束后清理临时快照，按 7301 起的 24 个开局、标准温度换边对战冻结 u8100。对手需提供纯 Actor NPZ 和同名 JSON。评测使用独立环境，恢复 Python、NumPy、Torch CPU/CUDA 随机状态。每次把策略摘要、逐局记录、配对得分及耗时写入 `eval_metrics.jsonl`。胜率只计胜局，配对得分按每局和棋半分取均值。
- `[logging] auto_plot = true` 在评测、快照与存档后更新 `plots/training.png`、`health.png`，有评测时增加 `evaluation.png`。漏水率按引擎实际损失圣水的有效学习席占比统计。评测和绘图计时独立于训练吞吐。评测和绘图错误写入 `eval_errors.jsonl`，训练继续，失败的评测不计分。
- 正式配置在 `[run]` 设 `export_every = 100`、`max_pure_actors = 24`、`export_milestone_every = 600`。保留最近 24 份及全部 600 轮里程碑的 NPZ 与配套 JSON。留存上限为 0 时全部保留。实验单独发布到 `policies/`，不受纯 Actor 留存规则影响。

### 250 ms 基线与固定对手

- `configs/exp_base1_kata_250ms_10m` 在 D20 下延迟一拍使用 Oracle、PhysGhost 和账本。`configs/exp_base2_human_gru_10m` 使用 Strict-S0、空间 EMA、动作回显和单个 384 维 GRU。两组均为 Classic6，300 轮，每 100 轮对每个固定对手测试 24 对开局。
- `[learner] seq_len = 32` 或 `64` 时按席位划分长序列。在标准 128 拍采集、16 拍宏批下，每次更新仍有 8 个宏批，每批 12,288 帧。同局两个学习席与换边配对在同一宏批。微批须容纳整数条序列并整除宏批。`legacy_belief_aux = false` 只关闭 legacy PPG 的手牌与圣水两项。
- `[evaluation] eval_heuristic = true` 启用固定反应式对手，输入只来自延迟严格公包和公开卡表。保留 `eval_opponent` 可同时对战历史策略，设为 `""` 则只对战脚本。开启时两场评测共用开局，均用 Arena 的物理席位计数采样器，原有单冻结对手配置沿用旧采样器。双对手时 `eval_metrics.jsonl` 每轮一行，主记录为冻结对手，`heuristic` 为脚本对手，`total_seconds` 含两场评测。`plots/evaluation.png` 分列两条胜率曲线。

### Wave 2 高速训练

`configs/wave2_fast/rs_10m_full.cfg` 使用 Actor 和 Critic 各 256 帧的微批。
`rs_10m_full_16g.cfg` 和 `apex_10m_echo.cfg` 使用 192/256。三者继承原训练预算和 PPG 频率。
使用独立运行目录。恢复时沿用原配置，图和半局状态随 new-games 重新建立。

- `[train] fast_data` 让当前 Critic 输入留在 GPU。主机只取计算标签和回放抽样所需的数据。回放补丁写入独立副本。
- `[train] cuda_graphs` 在 Apex 和有状态 A1 Actor 上捕获固定形状的损失与反向、锚点及 KL 复查前向。它与 `compile` 互斥。各宏批的分母、调度系数、初始状态和标签在重放前更新，优化器与事务在图外执行。
- `[train] fast_embedding` 使用 PyTorch 的嵌入查表反向。它和微批大小都可能影响浮点累加顺序。做逐位复现时固定配置、硬件和软件版本。
- `[rollout] prepack` 在另一个 Bank 推理期间准备 Strict 公包。`value_micro` 按行拆分单拍估值。`frozen_graph_rows` 限制冻结对手推理图的最大行数，首个符合条件的形状会被缓存，异形批走 eager。

以上开关均默认关闭，行数设为 0 表示关闭。记录 `metrics.jsonl` 中整轮 `learner_sps` 和 `peak_reserved_gib` 时要覆盖 PPG 轮以及回放开始混入后的轮次。

### Wave 3 辅助任务与离线探针

`configs/wave3/rs_10m_*.cfg` 继承 Wave 2 高速 Full，使用 192/256 微批。
四臂均显式设置 `actor_value_distill=false`，禁用 PPO 和 PPG 对 Critic 长期目标的蒸馏。
主策略优势仍使用同一个特权 Critic 和终局零和奖励。下表描述训练期辅助任务可用的信息。

| `[learner] aux_mode` | 私有状态标签 | 对手动作条件 | 学习目标 |
| --- | --- | --- | --- |
| `legacy`（默认） | 有 | 无 | 保持原 PPG，默认允许价值蒸馏 |
| `belief_v2` | 有 | 无 | 对手八卡、手牌及四个队列位置、16 桶圣水，保留 WDL、塔血变化和空间监督 |
| `spr_self` | 无 | 无 | 自身意图条件的未来公包潜向量、占格、可见生命存量变化和敌方出现事件 |
| `spr_both` | 无 | 有 | 增加对手同拍提交意图，按延迟手牌几何旋转 180° |
| `hybrid` | 有 | 无 | `belief_v2` 与 `spr_self` |

四种新模式可用于有状态 A1。默认 `aux_phase=ppg`，改为 `ppo` 后新增损失按 0.1 倍施加，PPG 锚点和 KL 复查保留。
`spr_weight`、`pub_spatial_weight`、`pub_hp_weight` 和 `belief_v2_weight` 默认依次为 0.25、0.20、0.10、1.0。
潜向量预测使用同 Bank 的 2、6、12、20 拍，允许跨 16 拍 BPTT 段，截断于换局、断链和 rollout 尾部。
目标编码器只读取单帧延迟公包，使用共享 ID 表及两层投影的 EMA，默认 `spr_ema_decay=0.99`。
每批目标在更新前冻结，编码器随优化事务回滚并写入断点。v4 发布仅保留策略白名单。
占格和可见生命存量变化使用 4、8 拍，单位为千点 HP（含护盾）。变化量包含移动、显隐等因素。
出现事件比较未来第 1、2 拍可见单位和投射物的类别与边路计数，无法识别等量同时进出。

```bash
bash scripts/run.sh check-config --config configs/wave3/rs_10m_spr_self.cfg
conda run -n pytorch python scripts/run_probes.py "$POLICY" --work-dir data/tmp/probe_dev \
    --pool both --seed 7301 --openings 12 --stride 8 --steps 1200 --duel-every 16 --duel-part all
```

`POLICY` 指向已发布的 A1 v3 或 v4 NPZ，旁边需有同名 JSON。输出 `probes.json` 与 `probes.md`。
默认不运行额外胜率对照。设置 `--duel-every` 后，同一开局交换干预席位各打一局，可仅清零 `macro`、`micro` 或 `echo`。
独立的单步反事实只干预本拍输入状态。Oracle 参考图按消费帧时间戳对齐，平坦图单列，绝不输入策略。
Core80 线性探针按开局拆分训练和验证，两席成组，按训练集统计量标准化。开局数至少 24 时固定拟合结果，对验证开局整组重采样 2,000 次，报告 95% 区间。96 个开局分为 64 个训练开局和 32 个验证开局。已见分层只在离线计分时使用延迟的事件账本。
手牌回归以离手时刻为起点，10、20、30 秒后判断是否在手。JSON 按基础卡 ID 细分。
拒绝包含 97301 或 98301 的整个种子范围。小样本仅用于检查链路，请同时查看各项分母和干预适用性。

### Wave 4 候选落点复评、周期参考策略与冻结对手

`configs/wave4/anci_10m_full.cfg` 从高速 Full 继承训练设置，微批为 192/256。
`anci_10m_spr_self.cfg` 使用纯公开辅助目标并关闭价值蒸馏。
`anci_10m_rnad.cfg` 保留原 PPG，启用周期参考策略。三者都使用 A1 协议和相同的 v4 公开布局。

ANCI 使用共享权重做两步潜空间实体演进，每张牌最多复评 12 个合法候选。
两层几何交叉注意力接收公包实体坐标、网格回读、循环摘要、卡牌和落点表征。
两条输出投影初值为零，落点修正在软截断前写入，卡牌修正在选牌和 WAIT 比较前写入。
Top-K 截止处分数并列时，普通浮点等变性不足以保证选中相同的镜像格。
ANCI 的训练、采集和评测始终采用历史规范化，对称历史的输出同时做镜像平均。
逐位核对冷启动时请对 Full 同样设置 `exact_z2=True`。
实体演进步数没有预设的物理时间含义，推理不调用模拟器或 Oracle。

`scripts/run_probes.py` 自动为 ANCI 输出 `anci_residual`。
在固定的完整策略轨迹上关闭两条残差，报告动作分布变化和同帧 Oracle 指标差值。
另为每个开局增加两局换边对战，关闭残差的一方使用自己的完整记忆。
差值均按完整策略减仅提议头计算。原有 `--duel-every` 独立控制记忆清零对照。

`[magnet] mode = rnad` 对参考策略到当前策略的前向 KL 使用 `alpha` 权重。
每完成 `refresh_updates` 轮（默认 50），按本轮所有事务结束后的 Actor 原位覆盖参考参数。
参考参数和周期随断点恢复，该模式忽略 `decay`。
这里仅实现 R-NaD 的周期参考策略机制，奖励、优势和 PPO 更新继续沿用本仓实现。

```bash
bash scripts/run.sh check-config --config configs/wave4/anci_10m_rnad.cfg
bash scripts/run.sh run --config configs/wave4/anci_10m_rnad.cfg \
    --run-dir data/anci_hardening --weights "$CHAMPION" --inject-exploiter "$RESPONSE"
```

新运行可重复传入 `--inject-exploiter`。A1 训练接受同架构同观测的 v3 无状态或 v4 有状态研究策略。
每份 NPZ 都须附同名 JSON。v3 以完整参数白名单和逐张量校验确认布局，v4 另校验布局摘要及状态契约。
冻结对手缺少的训练专用头统一补零。指定 `--weights` 会从公开权重开始新的训练，优化器与进度重新初始化。
`--resume` 按原断点恢复已有联赛，不接受新增注入。

### Wave 5 信用分配、Critic Ghost 与开发评测

`[learner]` 的 `gae_lambda_policy` 和 `gae_lambda_value` 默认均为 0.99，范围为 0 到 1。
前者控制策略优势，后者控制长短价值目标。`replay_mix_frac` 默认 0.05，范围为 0 到 0.5。
终局回放仅替换 Critic 样本，前 4096 个样本线性升温，设为 0 可关闭替换。

`[rollout]` 的 `critic_ghost_horizon` 默认为 60，Strict Human-S0 可取 0 到 120 的整数 tick。
设为 0 时 `PrivCritic=NoGhost` 仍使用当前私有状态。预测期短于 20 tick 时首个物理快照截到末拍，
短于 30 tick 时关闭技能预测。跨机同步后请用 `bash scripts/build.sh` 重建引擎以支持完整范围。
公开包独立打包，始终关闭 Ghost。共享单包的旧配置只接受默认值。

```bash
conda run --no-capture-output -n pytorch python scripts/arena_report.py \
  --runs spr=data/exp_s1_w3_spr_self_10m anci=data/exp_s1_w4_anci_spr_10m \
  --benchmark legacy=data/exp_s1_a4_rs_full_10m --update 50 --pairs 32 \
  --pools classic6 core80 --with-probes --probe-games 16 --out-dir data/tmp/arena_u50
conda run --no-capture-output -n pytorch python scripts/benchmark_recurrent.py \
  data/exp_s1_w3_spr_self_10m/policies/actor_u000050.npz \
  data/exp_s1_w4_anci_spr_10m/policies/actor_u000050.npz --pairs 16 --out-dir data/tmp/bench_u50
```

Arena 可直接接收带清单的 A1 NPZ。目录默认取最新发布版，搜索 `policies/`、`actors/`、`history/` 和
`pure_actor/`。找不到指定版本时可将同轮原生断点导出到输出目录的 `exported/`。
`--benchmark` 指定固定参照，可直接用单独轮次的 NPZ。`--mode benchmark` 只打参照对局，
`both` 在完整循环赛中复用参照对局。结果见 `REPORT.md` 和 `report.json`，
`eval/` 与 `probes/` 保留按权重和评测设置区分的缓存，`--force` 强制重算。
探针使用标准温度和补偿 BF16，`scripts/run_probes.py --probes` 可选择子集。

有状态池化评测默认以固定 48 行捕获 CUDA Graph，保留强制 WAIT 拍的记忆更新。
用 `--no-recurrent-cuda-graphs` 或 AutoElo 的 `[evaluation] recurrent_cuda_graphs = false` 切回独立缓存的 eager 路径。
基准计时包含加载、预热和捕获，检查每个存活席位的动作、完整终局记录和配对开局。
开发工具拒绝与留出种子重叠的区间。最终冻结后仅 `python -m crrlv2.eval_suite` 支持
`--allow-final-holdout-freeze`，结果 JSON 显式标记 `holdout_evaluation=true`。

### Wave 6 多时间尺度联想记忆

`configs/wave6/` 提供 `rs_10m_mem_spr_self.cfg`、`anci_10m_mem_spr_self.cfg` 和
`anci_10m_mem_hybrid.cfg`。无矩阵的 ANCI Hybrid 对照为 `configs/exp_s1_w4_anci_hybrid_10m/run.cfg`。
前两臂仅用公开辅助目标，Hybrid 额外使用训练期信念标签，四者均关闭价值蒸馏。

每席的 `mem` 为 8×32×32 个 FP32 数，镜像交换相邻头。两种新模型均使用历史规范方向。
初始化时读出投影为零，比较父模型时同样指定 `exact_z2=True`。首轮反传先训练读出，再向读写网络传递梯度。
初始保留率为 0.90、0.97、0.99、0.997。每拍 250 ms，无同方向干扰时对应半衰期约
1.64、5.69、17.24、57.68 秒。矩阵可跨分段保留，梯度仍在 16 拍边界截断。每局重新置零。

`scripts/run_probes.py` 的 `memory_zeroing` 分列矩阵干预效果。启用 `--duel-every 16`
时额外测量仅清零矩阵的换边对局，指定 `--duel-part mem` 可单独跑这组对照。
Core80 的 `linear_belief.mem` 用原始矩阵的 8192 个分量做岭回归，与 GRU 和 Planner 共用开局划分。
解码精度表示信息可读性，策略是否使用记忆还需对照清零探针。

## 多臂实验与 AutoElo

```bash
bash scripts/run.sh experiment --config configs/exp_apex_scale_xbow --dry-run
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
