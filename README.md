# CRRLv2 · 方向 A

从随机初始化开始，靠对局胜负和自博弈学习《皇室战争》。当前单卡基线用 3M GRU、双 Bank 采集和联合 PPO。训练不加人工出牌偏置或控费惩罚，**仍使用训练期特权 Critic 和对手真值监督**。实战只有延迟 250 ms 的公开画面、己方动作历史与模型记忆。

[研究目标](docs/RESEARCH_CHARTER.md) · [基线与超参](docs/BASELINE.md) · [训练图解读](docs/TRAINING_METRICS.md) · [开放问题](docs/OPEN_PROBLEMS.md) · [研究备忘](docs/NEXT_GOALS.md) · [实验记录](docs/research_log.md) · [研究规范](RULES.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

## 构建和检查

从仓库根目录执行。运行环境为 Linux x86-64-v3、Conda `pytorch`、Python 3.10、NumPy、SciPy、Matplotlib、PyTorch、pytest 和 Playwright Chromium。构建 C++17 引擎需要 GCC 15+、Bash、flock 和 GNU binutils。CUDA 验收在 RTX 5090 上进行。

```bash
bash scripts/build.sh
bash scripts/run.sh check-config --config configs/baseline
bash scripts/run.sh check-config --config configs/baseline_classic6
bash scripts/run.sh check-config --config configs/baseline_xbow
bash scripts/run.sh check-config --config configs/smoke
```

构建脚本检查源码和编译参数摘要，可用 `--force` 强制重建。训练库导出 [46 个固定符号](sim/abi.txt)，网页库多一个 `crsim_web_snapshot`。全新检出时按[上游发布页](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.0.0)和[文件摘要](python/crrlv2/env/schema.py)准备只读的 `data/official_weights/`。运行使用 `static_tab_v4.npy`、`card_desc_v4.npy`，发布物完整性测试另核对 `actor_u008100.npz` 和同名 JSON。上游 Actor 不参与训练、互打或试玩。

## 运行与续训

先查 `nvidia-smi`，按 [AGENTS.md](AGENTS.md) 在目标机用独立命名的 `tmux` 会话运行训练和长评测。每次新实验选独立目录，日志写在仓库内，实际进程 PID、主机、会话和路径登记到 `data/tmp/active_jobs.md`。人类决定长训和资源预算。

以下为短程工程验收示例。先在终端中进入会话。

```bash
nvidia-smi
tmux new-session -s crrlv2-smoke
```

在会话中执行。首次运行训练两轮，下一条命令从原子断点再追加一轮。

```bash
RUN=data/tmp/joint-smoke
mkdir -p "$RUN"
bash scripts/run.sh run --config configs/smoke --run-dir "$RUN" --updates 2 --publish-history > "$RUN/train.log" 2>&1
bash scripts/run.sh run --config configs/smoke --run-dir "$RUN" --updates 1 --resume >> "$RUN/train.log" 2>&1
bash scripts/run.sh plot "$RUN"
```

- 三套正式配置共享 3M 配方，按卡组池分别定级。默认 [baseline](configs/baseline/run.cfg) 从 900 套标准训练卡组独立均匀抽取，覆盖 124 张基础卡。[baseline_classic6](configs/baseline_classic6/run.cfg) 使用六套经典卡组，[baseline_xbow](configs/baseline_xbow/run.cfg) 固定速弩镜像。
- 每次调用默认最多 9 小时，`updates = 0` 解除轮数限制。每轮最多 98,304 个学习席决策。[smoke](configs/smoke/run.cfg)、`human_s0_smoke` 和 `exp_smoke` 仅用于小规模训练、协议门禁和多臂流程验收。
- `--updates` 与 `--max-hours` 只限制本次追加预算，先到者生效。`--resume --max-hours 0` 可取消这次续训的墙钟限制，轮数和总帧数上限仍有效。收到 SIGINT 或 SIGTERM 后尽量完成当前轮再保存。只向已登记的训练主进程发送信号。
- `--resume` 校验生效配置、来源、引擎、算法和 PyTorch 身份。除模型、优化器与随机流外，还恢复双 Bank 中的未完对局、双方记忆、延迟观测与标签、换边配对和在途回放。每局重建后校验引擎状态，核对失败即停止。跨机续训还要核对 `provenance/` 里的源码摘要。
- 旧版 `new-games` 断点没有保存未完对局，不能在新版中连续续训。既有发布权重可继续用于评测与试玩。存档内容见[基线说明](docs/BASELINE.md#断点与续训)。
- `--weights <策略.npz>` 只为同布局的新实验导入公开参数，保留原等待偏置。辅助头、Critic 和优化器独立初始化。当前只接受新版断点和 `crrlv2_policy_v5`，旧实验按各自存档复查。

| 输出 | 内容 |
|---|---|
| `config.json`、`provenance/` | 运行身份、配置、环境和源码归档 |
| `checkpoints/` | 可续训的两代原子断点及冻结对手池 |
| `policies/`、`analysis_heads/` | 默认发布 u0 和每个存盘点的纯策略、已启用的分析头，分别带同名 JSON。可用 `--no-publish-history` 关闭 |
| `metrics.jsonl`、`health.json` | 逐轮指标和最近至多 16 轮的健康检查 |
| `eval_metrics.jsonl`、`eval_errors.jsonl` | 换边成绩、耗时及可选评测或绘图错误 |
| `probe_metrics.jsonl`、`elo/joint.json` | 固定轨迹分析、跨版本联合 Elo 和置信区间 |
| `plots/` | 强度、行为、对手预测、价值、优化、性能六张图 |

## 试玩

在本机 VSCode 终端启动，使用命令输出的回环地址。以下路径对应上面的两轮冒烟权重，仅用于检查功能。可重复传入 `--policy [名称=]路径.npz` 切换对手。

```bash
bash scripts/run.sh web --port 0 --policy "Classic6=data/tmp/joint-smoke/policies/actor_u000002.npz"
```

引擎快进前 80 tick，AI 从空帧接手。网页从 tick 90 显示，AI 最早在 tick 95 提交出牌。按 `Z` 或点击“回溯 5 秒”回退并暂停，空格继续。回溯后保留当时已提交的引擎指令，清空尚未提交的网页操作。离线回放只导出当前分支的玩家画面。

手牌排序用“属于卡组的概率 × 套内在手概率”，不按玩家真实卡组过滤。圣水取 21 个档位的期望。AI 折扣得分由 Actor 的 `(1+V)/2` 换算，未经胜率校准。网页读取同轮分析头并核验摘要。卡组头和循环头都启用时才显示手牌，缺少圣水或价值头时显示空值。落点热力图来自策略本身，表示在打出手牌这一条件下的落点分布。

## 配对评测与 Elo

`match` 接收两份策略，`tournament` 可接收更多。每个开局打两局，保留物理席位的发牌和随机流，交换策略。默认 `standard` 保留 WAIT 概率，非等待动作与落点温度均为 0.5。`sharp` 取 0.25，`greedy` 在非等待条件下取最大值。以下示例只检查同一轮次链路上的换边和归档。

```bash
P=data/tmp/joint-smoke/policies
bash scripts/run.sh match --pool classic6 --pairs 4 --seed 8100 \
  --entrants "standard@$P/actor_u000000.npz" "standard@$P/actor_u000002.npz" \
  --output data/tmp/joint-smoke-match
```

- `fixed` 默认速弩镜像。`classic6` 独立均匀抽取双方卡组，允许镜像。`core80`、`full900`、`mixed900` 在独立对战命令中默认启用七卡和八卡排除。混合池每席按 30% 核心、60% 全量、10% 全量单卡变异抽样。
- 正式基线每 50 轮对战 `reactive-lane-v2`。默认同步做联合 Elo 和固定轨迹探针。以 u0 为零点，与上一版及较早版本换边实测，每次重新拟合整条曲线。见[规则和跨实验对照](docs/BASELINE.md#训练时的-elo)。严禁跨天梯、卡组池或协议直接比较分数。
- 多臂实验先执行 `--dry-run`，检查每臂预算、GPU 槽位和共享初始化组。同模型布局、同种子可以共用初值。离线 AutoElo 只用实际对战边拟合，可按更新轮数或训练时间选邻居。独立 NPZ 默认按 Core80 定级，其他卡组池须在评测配置中明确指定。

```bash
bash scripts/run.sh experiment --config configs/exp_smoke --work-dir data/tmp/joint-exp --dry-run
bash scripts/run.sh experiment --config configs/exp_smoke --work-dir data/tmp/joint-exp
bash scripts/run.sh autoelo --work-dir data/tmp/joint-exp --dry-run
```

## 代码与验收

| 路径 | 职责 |
|---|---|
| [env](python/crrlv2/env) | 公共包、D20、反应延迟与卡组采样 |
| [models](python/crrlv2/models) | 两档 GRU Actor、无状态 DualLaneCritic、参数与发布布局 |
| [policy.py](python/crrlv2/policy.py) | 共享的合法动作掩码、中心化限幅与 Z-Loss |
| [training](python/crrlv2/training) | 采集、标签对齐、GAE、联赛、优化、回滚和续训 |
| [evaluation.py](python/crrlv2/evaluation.py)、[global_elo.py](python/crrlv2/global_elo.py)、[autoelo.py](python/crrlv2/autoelo.py) | 真实互打、固定天梯和离线联合定级 |
| [web/cr](web/cr) | 试玩、回溯和独立分析视图 |

协议改动先跑门禁。完整回归需空闲 CUDA 设备和真实引擎，协议、数值与网页用例均包含在内。

```bash
TMPDIR="$PWD/data/tmp" conda run --no-capture-output -n pytorch python -m pytest -q -s tests/test_human_protocol_gatekeeper.py
TMPDIR="$PWD/data/tmp" conda run --no-capture-output -n pytorch python -m pytest -q -s
```
