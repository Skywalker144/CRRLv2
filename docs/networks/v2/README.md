# Classic6 第二轮 Actor 设计

目标是确定后续算法实验要用的网络。**四个新方案，加一个冻结的比较基准。** 第一轮训练和联合评测已经结束，旧模型和旧实验目录保留。第二轮已完成模型接入，当前短测只用于校准并行参数。

| 名称 | 负责人 | 任务 | 交付说明 |
|---|---|---|---|
| `legacy_tf` | 集成负责人 | 原始 `rs_3m_gru`，只作比较 | [原基线](../../../configs/baseline_classic6/run.cfg) |
| `legacy_v2` | 网页 GPT 设计与评审，本地 GPT 整合并写代码 | [从 Legacy 演进](tasks/legacy_v2.md) | `designs/legacy_v2.md` |
| `astra_v2` | 新 Codex 对话 | [独立开放设计](tasks/astra_v2.md) | `designs/astra_v2.md` |
| `claude_v2` | 原 Claude 对话 | [独立开放设计](tasks/claude_v2.md) | `designs/claude_v2.md` |
| `gemini_v2` | 原 Gemini 对话 | [独立开放设计](tasks/gemini_v2.md) | `designs/gemini_v2.md` |

网页 GPT 与本地 GPT 共做一个方案。不单开 `gpt_v2`。版本名标识负责人，开放组可以放弃自己的第一版路线。若旧对话还在等第一轮调试或开训，接到本轮任务后从这里继续，无需重跑。

## 选择配置

[configs/actor_compare](../../../configs/actor_compare/) 下每个同名目录的 `run.cfg` 都继承 Classic6 共同配方。只指定目录会加载这个默认文件。按卡调优时，显式指定文件，例如 `--config configs/actor_compare/astra_v2/rtx5090.cfg` 或 `--config configs/actor_compare/astra_v2/rtx5080.cfg`。这两个文件只调整微批和冻结对手的 CUDA Graph 缓存。模型每轮仍使用 98,304 个学习席决策，BPTT 长度为 32。

同一条训练的断点续训会[核对完整配置](../../../python/crrlv2/provenance.py)。两卡独立开局可各用自己的配置。若跨卡接力，从第一段起就要选两卡都能运行的同一份配置，并用该配置分别测两卡整轮速度。

## 设计阶段的原始任务

网页 GPT 用[单文件材料](../../../data/tmp/round2_1227/legacy_v2_web.txt)，附上下面这句。文件包含任务、上轮数据、接口摘要和有来源说明的代码。只上传这一个文件即可，不需要权重、训练日志或 SSH。

```text
请按附件开头的任务，与本地 GPT 合作设计 legacy_v2。你先独立交付一份可下载的 legacy_v2_web.md，写明首选方案、具体改动、成本、反例和最小消融。你没有本地仓库写权限，不需要另设计 gpt_v2。
```

把网页稿放到 `docs/networks/v2/designs/legacy_v2_web.md`，也可直接贴进本地对话。下面四段分别发给对应的本地对话。它们授权各自在专属目录里设计、实现候选 Actor 和做 CPU 测试。若只想先比较设计稿，改用这一句并替换 `<name>`。

```text
在 /home/sky/RL/CRRLv2 阅读 AGENTS.md 和 docs/networks/v2/tasks/<name>.md。请直接把设计稿写进 docs/networks/v2/designs/<name>.md。这轮只写设计，暂不实现或运行实验。
```

**本地 GPT · Legacy V2**

```text
在 /home/sky/RL/CRRLv2 阅读 AGENTS.md 和 docs/networks/v2/tasks/legacy_v2.md。请设计并实现 legacy_v2，整合网页 GPT 的意见。只写你负责的文件，做 CPU 自测，保留原基线，不改共享代码、协议，不开训或提交。
```

**新 Codex · Astra V2**

```text
在 /home/sky/RL/CRRLv2 阅读 AGENTS.md 和 docs/networks/v2/tasks/astra_v2.md。请独立设计并实现 astra_v2，可以从头设计。只写你负责的文件，做 CPU 自测，不改共享代码、协议，不开训或提交。
```

**Claude · Claude V2**

```text
上一轮 claude 已完成训练和联合评测。在 /home/sky/RL/CRRLv2 阅读 AGENTS.md 和 docs/networks/v2/tasks/claude_v2.md。请独立设计并实现 claude_v2，可以从头设计。只写你负责的文件，做 CPU 自测，不改共享代码、协议，不开训或提交。
```

**Gemini · Gemini V2**

```text
上一轮 gemini 已完成训练和联合评测。在 /home/sky/RL/CRRLv2 阅读 AGENTS.md 和 docs/networks/v2/tasks/gemini_v2.md。请独立设计并实现 gemini_v2，可以从头设计。只写你负责的文件，做 CPU 自测，不改共享代码、协议，不开训或提交。
```

## 共同材料

1. [开放题与评价方法](BRIEF.md)说明优化目标、可选项和公平比较。
2. [第一轮实测](HISTORY.md)列出完成状态、同时间与同帧数对照、原始记录和已知局限。
3. [实现与并行协作规范](CONTRACT.md)说明可写路径、两种输入、状态、策略输出、自测和集成分工。旧版 [IMPLEMENT.md](../v1/IMPLEMENT.md) 仅供考古。
4. [交付模板](designs/TEMPLATE.md)供每人复制到自己名下。第一轮设计稿与其他人的目录只读。
5. [网页 GPT 任务原文](tasks/legacy_web.md)可独立查看。发给网页端请用上面的单文件，避免它依赖本机路径。

## 在 VSCode 里试玩上一轮

在 5090 的 VSCode 终端运行。默认对手为 Astra。两个 Legacy 快照分别用于对照相近帧数和相近算力。打开终端打印的回环地址，模型菜单切换对手。尽量固定种子、双方卡组、座位和采样方式，换模型后重开。按 `Z` 回溯五秒并暂停，空格继续。试玩只提供观察线索。

```bash
cd /home/sky/RL/CRRLv2
bash scripts/run.sh web --port 0 \
  --policy "Astra-u748=data/tmp/relay_1226/lab/data/astra/policies/actor_u000748.npz" \
  --policy "Legacy-u750=data/exp_3m_classic6_joint_9h_20261224/policies/actor_u000750.npz" \
  --policy "Legacy-u875=data/exp_3m_classic6_joint_9h_20261224/policies/actor_u000875.npz"
```
