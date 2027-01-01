# CRRL

从随机权重开始，通过自博弈训练能在玩家视角下对战的《皇室战争》AI。

[设计目标](docs/CRRL_Design.md) · [实验记录](docs/experiments/README.md) · [文档导航](docs/README.md) · [三轮短测](#用三轮训练跑通流程) · [本地试玩](#本地试玩)

**两套模型记牌一样准，为什么棋力差这么多？** 在 [Classic6 六组对照](docs/experiments/20261230_memento_v3.md)中，Memento v2 两套配方在固定轨迹上猜中对手全部四张手牌的比例都约为 71%，直接交手时旧配方却拿到 73.41% 的得分。我们用约 5 个等效 RTX 5090 训练小时筛选方案。更长训练能达到什么水平、能否战胜熟练玩家，还得分别验证。

## 一局对战怎样变成训练数据

1. [引擎](sim/src/pack_v4.hpp)为双方分别生成[玩家画面](docs/PROTOCOL.md)。以 [Memento v2](docs/networks/memento/README.md) 为例，每 250 ms 读取一份延迟画面，把当前局面摘要和自己上一次的点击写进 GRU。策略选择等待、手牌或技能，选了手牌再选落点。
2. [训练联赛](python/crrl/training/league.py)把一半对局分给当前策略自博弈，另一半用于挑战历史版本。两组环境交错推进。只有当前策略控制的一方提供 PPO 样本。
3. [Critic](python/crrl/models/critic.py)在训练时看到双方的完整手牌和队列，为未结束的片段估值。[PPO](python/crrl/training/ppo.py)用终局胜负和估值计算出的优势更新策略。各配方另选价值、记牌、算费和局面预测任务。实战只加载独立发布的策略，网页可另读分析头展示预测。

**选配置时先确认网络和配方。** [全卡组](configs/baseline)、[Classic6](configs/baseline_classic6) 和 [速弩](configs/baseline_xbow) 的默认基线仍是 `legacy_tf`。[Memento v2 默认配置](configs/actor_compare/memento_v2/run.cfg)使用恒定配方。复查旧配方 u1057 请看[当次设置](docs/experiments/20261230_memento_v3.md#两套配方差在哪)和运行目录的 `config.json`。其他网络见[设计索引](docs/networks/README.md)。

## 环境与资源

- **系统与编译** Linux x86-64-v3，GCC 15+（构建 C++17 引擎），Bash，flock，GNU binutils。
- **Python 环境** Conda `pytorch`，Python 3.10，PyTorch，NumPy，SciPy，Matplotlib，pytest，Playwright Chromium。
- **显卡与预算** 单张 CUDA 显卡，当前使用 RTX 5090 和 5080。GRU 基线单次默认上限 9 小时，下面的 `configs/smoke` 每个分片只开 4 个环境，共 32 局，适合先跑通流程。
- **静态数据** 全新检出仓库后，按 [CR-Kata-v2 v1.0.0 发布页](https://github.com/chen-006/CR-Kata-v2/releases/tag/v1.0.0) 和 [schema.py](python/crrl/env/schema.py) 中的摘要准备只读目录 `data/official_weights/`。模型读取 `static_tab_v4.npy`，机器人和网页还读取 `card_desc_v4.npy`，完整性测试另需 `actor_u008100.npz` 及其同名 JSON，上游 Actor 不参与训练、评测或试玩。

从仓库根目录执行。`scripts/run.sh` 自动使用 Conda 的 `pytorch` 环境。构建脚本会核对源码与编译参数摘要，需要强制重建时传入 `--force`。

Python 包为 [`crrl`](python/crrl/)。旧实验脚本仍可通过 [`crrlv2` 兼容入口](python/crrlv2.py)导入同一份代码。历史策略、分析头和断点沿用原格式标识，复查时请从当前仓库根目录解析相对路径。

```bash
bash scripts/build.sh
bash scripts/run.sh check-config --config configs/smoke
```

## 用三轮训练跑通流程

先查 GPU，在目标机独立的 tmux 会话里做短测。下面使用 [Classic6 烟测配置](configs/smoke/run.cfg)，每轮存盘，关闭 EMAgnet、周期评测和自动绘图。先在终端执行第一组命令。

```bash
nvidia-smi
tmux new-session -s crrl-smoke
```

然后在会话里执行。每次新实验使用独立目录，复制打印出的路径供试玩或评测使用。第一条训练命令从头跑到 u2，第二条从断点追加一轮到 u3。

```bash
mkdir -p data/tmp
RUN=$(mktemp -d "$PWD/data/tmp/smoke.XXXXXXXX")
echo "$RUN"
bash scripts/run.sh run --config configs/smoke --run-dir "$RUN" --updates 2 --publish-history > "$RUN/train.log" 2>&1
bash scripts/run.sh run --config configs/smoke --run-dir "$RUN" --updates 1 --resume >> "$RUN/train.log" 2>&1
bash scripts/run.sh plot "$RUN"
```

训练进度见 `train.log`。`config.json` 和 `provenance/` 记录这次运行的配置、环境和源码，`checkpoints/` 保存可续训断点。`metrics.jsonl`、`health.json` 和 `plots/` 用于复查训练。烟测没有周期比赛，强度图缺少实战数据是正常的。

续训时 `--updates` 和 `--max-hours` 指本次追加预算。训练器保存未完对局、记忆和联赛进度。改了训练配方请开新目录，旧策略仍可用于对战。

## 找到实验和训练图

在[实验目录](docs/experiments/README.md)按问题找结论、对照和本机路径。简短记录随 Git 保存，原始对局、模型和图片留在 `data/`。图表含义见[指标说明](docs/METRICS.md)。

正式实验统一放在 `data/experiments/`。单独运行 `configs/baseline_classic6` 时，默认写到 `data/experiments/baseline_classic6/runs/main/`。多组对照放在同一实验目录，训练数据分布在 `runs/<组名>/`，共享的安排、日志与互打结果分别见 `plan.json`、`logs/` 和 `autoelo/`。配置文件在 `configs/` 下的相对层级会保留。

同一配置做多次独立实验时，用 `--run-dir data/experiments/<日期_实验名>/runs/<组名>` 或多组的 `--work-dir data/experiments/<日期_实验名>` 明确区分。显式路径始终优先。早期用默认目录开的单组实验，如果新目录不存在，`--resume` 仍会查找旧的 `data/<配置名>/`。以前用自定义路径开的实验请继续指定原路径。短测、缓存和临时验证留在 `data/tmp/`。部分历史运行仍然保存在这里，清理前先核对本机的 `data/experiments/README.md`。

日常看 `plots/overview.png`，单卡使用率看 `plots/spells.png`。默认基线每 25 轮存盘并出图，每 50 轮评测。组内运行、自动绘图和评测可以分别检查实际 `config.json`。以下命令支持重画一组、一次重画多组，或把新图另存到其他目录。不会发起比赛或训练。

```bash
bash scripts/run.sh plot "$RUN"
bash scripts/run.sh plot data/experiments/baseline_classic6
bash scripts/run.sh plot "$RUN" --output-dir data/tmp/plot_preview
```

## 比较两个版本

沿用上面的 `RUN`，做 4 对同开局换边对局来检查流程。正式比较见[评测方法](RULES.md#比较棋力)。

```bash
P="${RUN:?请先设置烟测运行目录}/policies"
bash scripts/run.sh match --pool classic6 --pairs 4 --seed 8100 \
  --entrants "standard@$P/actor_u000000.npz" "standard@$P/actor_u000002.npz" \
  --output "$RUN/match-u0-u2"
```

## 本地试玩

在本机 VSCode 终端把 `RUN` 设为上面打印的目录。使用命令输出的回环地址。这个 u3 只用于检查功能。

```bash
bash scripts/run.sh web --port 0 --policy "Classic6=${RUN:?请先设置烟测运行目录}/policies/actor_u000003.npz"
```

可重复传入 `--policy 名称=路径.npz` 切换对手。按 `Z` 回溯 5 秒并暂停，按空格继续。回溯保留当时已提交的引擎指令，清空尚未提交的网页操作。离线回放只导出当前分支的玩家画面。

网页用 `policies/` 中的策略对战，另读同轮 `analysis_heads/` 展示预测。手牌按“属于卡组的概率 × 套内在手概率”排序，圣水取 21 桶期望。AI 折扣得分由 Actor 的 `(1+V)/2` 换算，未经胜率校准。落点热力图来自策略本身。没有对应的分析头时，相关预测留空。

[协作约定](AGENTS.md) · [实验复查与测试](RULES.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
