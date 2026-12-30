# 四个 Actor 并行实现的共同提示词

请直接实现你自己设计的 PyTorch Actor 并做短测试。仓库为 `/home/sky/RL/CRRLv2`，遵守 AGENTS.md。今晚由用户统一安排训练。现在只实现、检查和说明，不开训、不改对战协议、不提交 Git。

## 只写自己负责的文件

| 负责人 | NAME（也是 profile） |
|---|---|
| Codex | astra |
| Gemini | gemini |
| Claude | claude |
| 用户自设计方案 | sky（暂留） |

请用表中自己的 NAME 替换下面所有 `<name>`。方案的展示名可以自取。

- 模型只写 `python/crrlv2/models/<name>/`，入口固定为该包的 `__init__.py`。可以在包内拆文件。
- 测试只写 `tests/test_<name>_actor.py`。设计说明用 `docs/networks/v1/designs/<name>.md`。临时输出只用 `data/tmp/<name>/`。
- 其余位置只读。不要改 `models/__init__.py`、注册表、状态管理、公共解码、训练器、配置、公共测试或其他人的文件。不要执行全仓格式化、重置、切分支、暂存、清理。若已开始在别处实现，请只把自己的新代码放入约定目录，告知用户是否存在冲突。
- 共享适配、注册、配置、导出与端到端检查由 Codex 集中处理。遇到接口不足，把原因和所需字段写在自己说明里，不自行改公共文件。不要互相依赖实现。不要同时占用 GPU，默认用 CPU 做小张量的功能测试。

## 唯一的代码接口

包级导出 `STATE` 和 `Actor`。以下写法仅示意接口，记忆内容和维度由你设计。

```python
import torch
from torch import nn
from ..apex import ActorOutput
from ..board_input import BoardFrames

STATE = {"h": ([256], torch.float32), "ready": ([], torch.bool)}

class Actor(nn.Module):
    def __init__(self, enabled_aux=()):
        super().__init__()
        # 先建部署主干。仅为启用的辅助任务建立 self.aux = nn.ModuleDict(...)
    def forward(self, obs: BoardFrames, state, reset_before, enabled_aux=()):
        # reset_before: [B,T] bool, obs 各张量首维 N=B*T，按 b*T+t 排列
        # state 仅含 STATE 中的键，各张量 [B,*shape]，初值全零
        # act: [N,7]，tile: [N,4,576]，aux 各字段也以 N 开头
        return ActorOutput(act.float(), tile.float(), **aux).reshape(B,T), next_state
```

1. `STATE` 每项是去掉批维的 shape 列表及 dtype。仅用 torch.float32、torch.bfloat16、torch.int32、torch.bool。不要声明 `echo` 或 `orientation`。输出状态只含相同的键，传入状态不可就地修改。无状态用空字典。每个物理席位独立，reset 在该拍计算前清空。空帧用 `obs.valid[:, :8].any(-1)` 判断是否有画面，空帧只允许 WAIT，不写记忆。推理一步与整段重放必须一致。
2. 输入定义看 `python/crrlv2/models/board_input.py` 的 BoardFrames 和 `board_player.py` 的 decode。公共层提供与 board_tf_v2 同规格的 33 维组成属性、区域与覆盖、spell、上一拍点击、可见命令、有效牌掩码和规范化方向。只用这些公开输入。D20、5 tick、上一拍同槽同牌排除由公共层处理。禁止读取任何私有真值、从未来帧提取特征、手写对手出牌判定或牌序算法。
3. 输出原始有限 logits，顺序为 WAIT、四个当前手牌槽、两个技能。tile 用规范视角当前手牌槽顺序。合法格用 `obs.tile_mask()`，普通格中心为 (2y+1,2x+1)，偶数建筑交点为 (2y,2x)，后者排除第 0 行与第 0 列。不要重复翻转、二次限幅或采样。公共层负责映回物理视角、完全对称历史的概率混合、掩码、centered_soft_cap、PPO 和采样。若采用独立行动门，请说明七个 raw logits 如何合成及限幅的影响。保持卡组与手牌换槽等变，不加入槽号特征。
4. 辅助头所有参数放在 `self.aux.<任务名>.*`。构造只建 enabled_aux 中的头，forward 只计算本次 enabled_aux 子集，未启用返回 None。字段以 `_logits` 结尾，形状分别为 `value [N,51]`、`opp_deck [N,124]`、`opp_cycle [N,124,5]`、`opp_elixir [N,21]`。另兼容可选 `self_cycle [N,6]`，可复用 board_actor.CycleHead。无头构造的部署参数名、形状、初值必须与同种子有头构造一致。辅助预测不输入策略。所有可训练参数 FP32，常量用 nonpersistent buffer。不要依赖训练后变化的 buffer。
5. 从随机权重开始，零人为 WAIT 偏置、无人类动作数据、无手写战术、无额外奖励。共同对照为 `configs/board_v2_ablation/old_recipe.cfg`。仅设计 Actor，不改 PPO、Critic 和监督配方。部署参数约 3M 是参考，报告实际数量和每席状态字节。支持 PyTorch BF16 autocast、训练 T=32 和推理 T=1，前向禁止 `.item()`、CPU 同步、动态筛行、随机 dropout 或跨局缓存。
6. 用 `conda run -n pytorch python -B`。公共注册就绪前可直接从 `crrlv2.models.<name>` 导入 Actor 与 STATE，以 `BoardPlayer('board_tf_v2').decode` 取得公开帧或自己构造小样本。至少验证单步/分段一致、段内 reset、全空和无合法落点、换槽、辅助头、有限梯度。结束回复只需列出自己的文件、参数量、测试结果、遗留问题。不执行长测或训练。

## 联调记录

公共注册已就绪。新进程自动发现上述包的 `__init__.py`，可用 `registry.build('<name>', seed=642, enabled_aux=...)` 运行完整适配器。四个入口均为 `configs/actor_compare/<name>/run.cfg`。公共层负责执行 GPU 回归，个人目录继续独立开发。

四组配置继承同一份 Classic6 旧配方。实现交付后若要换人改同一文件，先确认原作者已交接。用户已授权 Codex 接手 Gemini 的 `spatial.py` 精度修复。四个逐记录 MLP 使用 FP32，保留其余混合精度路径。5090 上 T=32 的最大落点 logp 偏差由 0.03656 降至 0.00814，T=8 检查也已通过。原有 0.02 容差不变。

共用 [联调测试](../../../tests/test_actor_compare.py) 会检查已安装的各个包，覆盖配置、部署和训练权重一致性、32 拍重放、状态存取、PPO 与辅助任务的 CUDA Graph 梯度。只反传，不更新参数。新增方案可先做 CPU 侧契约检查。

```bash
conda run -n pytorch python -B -m pytest -q tests/test_actor_compare.py -m 'not cuda'
```
