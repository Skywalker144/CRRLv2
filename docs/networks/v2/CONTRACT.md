# 第二轮实现与协作规范

本轮以仓库 [AGENTS.md](../../../AGENTS.md) 和用户当前指令为准。设计阶段可以自由选择网络结构。收到“设计并实现”任务的本地作者可以直接在自己的隔离目录实现候选和单测。只收到设计任务时交 Markdown 即可。公共注册、训练和改对战协议不在这些任务内。

## 1. 四名本地作者各有一块目录

`<name>` 只能取任务卡指定的 `legacy_v2`、`astra_v2`、`claude_v2`、`gemini_v2`。任务开始先看 `git status --short` 和自己路径是否已有内容。继续自己的版本，保留他人的改动。

| 内容 | 可写位置 |
|---|---|
| 首选设计及实现记录 | `docs/networks/v2/designs/<name>.md` |
| PyTorch 候选包 | `python/crrlv2/models/<name>/`，入口为包内 `__init__.py` |
| 独立测试 | `tests/test_<name>_actor.py` |
| 临时文件与本地测试产物 | `data/tmp/<name>/`，不入 Git |

网页 GPT 的提案单独保存在 `docs/networks/v2/designs/legacy_v2_web.md`，由用户提供，本地 GPT 只读。四个实现之间不要相互 import。可复用已有公共代码，保留来源、原始文件头和许可。不要在共享文件里给自己加分支，也不要把补丁写进其他候选目录。没有明确授权不执行 Git 暂存、提交、切分支、重置或全仓格式化。

本轮用 CPU 做私有单测，避免多个对话争用机器和撞上网页试玩。不要在导入模块时占 GPU、自动训练、联网或启动服务。需要 GPU 的实测列在交付中统一安排。

## 2. 选择适合方案的输入

**第二轮已接入。** [registry.py](../../../python/crrlv2/models/registry.py) 和 [recurrent_state.py](../../../python/crrlv2/models/recurrent_state.py) 将 `astra_v2`、`claude_v2`、`gemini_v2` 注册为 Board v2 变体，`legacy_v2` 保留独立的 V4 入口和参数布局。`legacy_tf` 仍映射到 `rs_3m_gru`。以下是原始交付接口。

### 方案 A · 复用 Board 公开解码

入口导出 `STATE` 和 `Actor`。按 [BoardPlayer.forward](../../../python/crrlv2/models/board_player.py) 的 core 调用方式和 [BoardFrames](../../../python/crrlv2/models/board_input.py) 工作。可直接读取单位、过程、痕迹、区域和语义记录。不要求使用栅格、固定记忆形式或第一版的注意力结构。

```python
# 接口示意，维度由你选择
STATE = {"h": ([192], torch.float32)}

class Actor(nn.Module):
    def __init__(self, enabled_aux=()): ...
    def forward(self, obs, state, reset_before, enabled_aux=()): ...
    # -> ActorOutput, next_state
```

- 输入已对齐规范方向，第一维是按批再按时间展开的 `B*T`。重置掩码是 `[B,T]`。每个 STATE 项只写单席形状及 dtype，采用当前支持的 FP32、BF16、int32、bool。状态输入输出都是按批组织的字典，键、形状和 dtype 保持一致。公共层持有 `echo` 与 `orientation`。
- `obs.hand` 指向八张基础牌的行，缺失为 −1。按显示槽还原输出，使用 `obs.tile_mask()`、`obs.skills` 等有效掩码。上一拍点击的同槽同牌已由公共层排除。空帧以 `obs.valid[:, :8].any(1)` 为可见标志。不要二次翻转或再屏蔽一个时间步。
- 只启用传入的辅助头。参数放在 `self.aux` 的子模块中，保持无头部署构造与有头构造的主干初始化一致。例子见 [Astra v1 的接口](../../../python/crrlv2/models/astra/__init__.py)。

### 方案 B · 直接使用 V4 玩家公开包

建议 `legacy_v2` 从这里开始，其他三组同样可选。保留 [RecurrentActor](../../../python/crrlv2/models/recurrent_actor.py) 的外层时序边界即可，不强制继承其网络。入口导出 `Actor`，显式提供 `initial_state(batch_size, device)`，列出状态形状与类型，建议提供相同的 `STATE` 描述。

```python
class Actor(nn.Module):
    def __init__(self, *, seed=0, mode=BF16, wait_bias_init=0., enabled_aux=()): ...
    def initial_state(self, batch_size, device): ...
    def forward(self, obs, state, prev_actions, reset_mask, enabled_aux=()): ...
    # -> ActorOutput, next_state
```

- `obs` 是本席已延迟的 strict V4 玩家包 `[B,T,3712]`，int32 或 uint32。与 [sanitize_public_obs](../../../python/crrlv2/models/symmetry.py) 一样检查公开标记并剔除保留字段。按现有 V4 规则处理规范方向、翻转复原和空帧，最终返回物理槽序及物理坐标。参考 [recurrent_symmetry.py](../../../python/crrlv2/models/recurrent_symmetry.py)。不要从 Board 解码中猜 V4 的字节含义。
- `prev_actions` 是 `[B,T,7]`，依次为槽位、格点、公开 ID、费用、形态、偶数占地、是否有提交记录。它记录自己的意图，含 WAIT，绝不代表引擎接受。重置拍屏蔽旧动作。复用公共动作回写时须容纳 `echo`、`orientation` 和自己的状态，说明各自由谁初始化和更新。沿用原版 V4 的合法性与点击语义。
- 复用原版参数布局可沿用 `self.p` 和 `expand_weight`。若选择普通子模块，写清导出键、静态表和冻结推理需要的转换，由集成人接适配器。现有 V4 冻结分支会访问 `model.p`，请勿把普通模块误标为已经兼容。

### 其他表征

只要来自本席同一时刻已有的合法公开信息，新的内部编码、稀疏表示或自定义解码均可提出。声明它属于哪种公开包，给出逐字段来源和单测夹具。若必须新增观测、拼接两包、改变实体截断、点击掩码或指令时序，先写出必要性与等价性检验，等待用户决定。其余模块可先用合成输入做形状和因果测试。禁止在候选里偷偷改引擎、奖励或真人对战协议。

## 3. 所有方案的输出与训练语义

| 输出 | 形状与约定 |
|---|---|
| `action_logits` | `[B,T,7]`，WAIT、四张显示手牌、两个技能 |
| `tile_logits` | `[B,T,4,576]`，每张手牌在 32×18 格的原始分数，格号 `18*y+x` |
| `value_logits` | `[B,T,51]`，训练用 Actor 价值 |
| `opp_deck_logits` | `[B,T,124]` |
| `opp_cycle_logits` | `[B,T,124,5]` |
| `opp_elixir_logits` | `[B,T,21]` |
| `self_cycle_logits` | 可选兼容 `[B,T,6]`，本次旧配方权重为 0 |

返回 [ActorOutput](../../../python/crrlv2/models/apex.py) 与下一状态。按需从扁平结果调用 `.reshape(B,T)`。未启用的头返回 None。策略输出为有限 FP32 原始 logits。合法性、居中软限幅、外部归一化和抽样由[公共策略层](../../../python/crrlv2/policy.py)与对应包装器完成。可在网络内部用合法选项做信息汇总。普通格与偶数建筑落点的锚点不同，参看[坐标实现](../../../python/crrlv2/env/coordinates.py)。

同一玩家每拍仅依赖已延迟的公开输入、此前本席的动作与过去状态。重置在读入该拍之前生效。空观测只能 WAIT，不能污染下一局记忆。禁止就地修改传入状态、跨 batch 共享记忆或用未来帧计算归一化量。训练按 BPTT 32，推理 T=1，支持分段重放。不能访问特权 Critic、未来模拟结果、真实对手费用、牌序标签或即时回执。

可训练权重保留 FP32 主副本。常量可用非持久 buffer，说明导出后如何重建。考虑 GPU BF16 和 CUDA Graph。避免依赖输入值的 Python 分支、动态筛行、CUDA 到 CPU 同步、前向内 `.item()`、随机 dropout 和跨调用隐式缓存。对称性、手牌重排、重叠写入的确定性均需给出预期及检验方法。旧版暴露槽位的行为可作为对照保留，需说明原因。

## 4. 怎么验证、怎样交接

从仓库根目录运行。下面以 Astra 为例，另三组将 name 换成自己的标识。用本地包直接导入模型，测试自带最小输入生成，不要求 profile 已注册。若当前仓库测试环境有额外要求，记录实际命令与报错。

```bash
name=astra_v2
mkdir -p "data/tmp/$name"
PYTHONPATH=python:. TMPDIR="$PWD/data/tmp/$name" OMP_NUM_THREADS=1 \
  conda run -n pytorch python -B -m pytest -q -p no:cacheprovider "tests/test_${name}_actor.py"
```

- 作者自测覆盖真实或最小合成公开输入、空帧和重置、整段与逐步输出及末状态、分段续接、未来帧扰动、两席隔离、合法格与有限梯度、辅助头开关及参数/状态统计。检查换槽与镜像时要一起变换历史动作和掩码，解释任何有意保留的差异。
- 在说明文件中列出已测、未测、需要改动的共享接入点和最小消融。缺少公共接入时交付独立可导入的内核与测试。不要宣称已通过端到端验证。
- 集成负责人串行处理 registry、状态、配置、布局摘要、旧快照兼容、导出和网页。核验现有协议门禁、CPU 与 CUDA 数值、BF16 梯度、采样和冻结图、续训、实际显存与整轮吞吐。集成与开训遵守用户授权和仓库约定。
