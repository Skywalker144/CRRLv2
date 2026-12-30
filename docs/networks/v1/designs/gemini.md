# NEON (`profile = gemini`) Actor 设计说明

## 1. 设计目标与核心诊断

本方案面向 **Board v2 公开延迟协议（D20 + 250ms 反应延迟 + 零人类动作先验 + 零手写规则 + `old_recipe.cfg` 同配方对照）**，针对前期 `board_tf` / `board_tf_v2` 相对 `legacy_tf` 的四个实证瓶颈做第一性原理重构：

1. **吞吐与表征冗余**：`board_tf_v2` 将 `65×37` 展开为 `144` 个 Patch（`160` token，注意力矩阵 `160² = 25,600`），而 `NEON` 用精确 $Z_2$ 对称的多尺度 ConvNeXt 金字塔压缩到 `9×5 = 45` 个棋盘 token（总 `63` token，`63² = 3,969`，注意力计算降为约 1/6.5），实测单帧计算量仅 **126.21M MACs**。
2. **拥挤格借位抖动（Cell-Borrowing Jitter）**：原版 `65×37` 网格在多单位重叠时触发邻格借位，同时又把有符号借位偏移 `(dx, dy)` 喂入 MLP。`NEON` 先按 `x_half = col + 2*dx, y_half = row + 2*dy` 还原精确连续半格坐标（并将原借位偏移清零），再用 FP32 双线性 splat 绘入 `65×37×48` 画布，消除拥挤抖动与重叠混叠。
3. **零规则记牌算费瓶颈**：`board_tf_v2` 的 LSTM 在 `opp_deck` 达到 98% 时，`opp_cycle` 和 `opp_elixir` 仍落后 `legacy_tf`。`NEON` **不手写** `deploying` 或 `age <= 5/600` 判定，而是：
   - 对全部可见实体/移动特效/区域/近期痕迹（5 层共享 `entity_emb` + 可学习层偏置）按连续 `x_half` 划分 `(own_L, own_R, opp_L, opp_R)` 四个通道做精确 FP32 累加得到 `u_t ∈ R^128` 及其帧间精确差分 `Δu_t = u_t - u_{t-1}`（不变实体在差分中严格抵消为 `0`，新出场/瞬发法术/阵亡自然呈现干净尖峰），再以平滑奇函数 `asinh` 压缩抑制人海卡幅值爆炸；
   - 在 `33×19` 特征层维护 24 通道多尺度空间 EMA 差分（`prev / fast(0.65) / slow(0.92)`）；
   - 将 **Chrono-Init FP32 单层 GRU（`D=384`，更新门偏置按对数均匀时间常数 $\tau \in [2, 512]$ tick 初始化）** 放在联合 Transformer **之前**，输出 2 个 Belief Token 参与全局交互，同时直接向 `opp_deck / opp_cycle / opp_elixir` 辅助头供特征（无 192 维瓶颈压缩）。
4. **法术探索萎缩、偶数建筑交点偏移与 `WAIT` 梯度断链**：
   - U-Net 解码器在 `33×19` 中心网格上分设双相读出：普通格用 `2×2, s=1, p=0` 对称跨越 `(2y+1, 2x+1)` 得 `32×18`；偶数建筑交点直接对内点 `[1:32, 1:18]` 做 `1×1`（精确对准 `(2y, 2x)`，左侧与顶部各补 1 格 0 还原 `32×18`，严格排除第 0 行与第 0 列，且中心列 `x=9` 精确对齐 `x_half=18`）；
   - 落点头采用可微 `r_c = Σ π(tile|c) · local_c`（**不 detach**，使 `WAIT` 帧的策略梯度也能反传回落点头与空间解码器）和零基线质量统计 `s_bar_c = (LogSumExp(U_c) - log|M_c|) / 8`（法术 `576` 格与部队 `~220` 格在初始化时均为 `0`，无面积偏置）；
   - 采用**零人为偏置两阶段门控（Zero-Bias Two-Stage Gate）**合成 7 维有限 raw logits，消除标准 7 分类在合法牌数 `K ∈ {1..6}` 变化时的 `1/(K+1)` 稀释。

---

## 2. 模块结构与张量流

代码位于 `python/crrlv2/models/gemini/`：
- [`__init__.py`](../../../../python/crrlv2/models/gemini/__init__.py)：导出 `STATE` 与 `Actor`，负责部署主干与 `self.aux` 顺序装配及数据流编排。
- [`spatial.py`](../../../../python/crrlv2/models/gemini/spatial.py)：连续双线性 splat、`65×37 → 33×19 → 17×10 → 9×5` 精确 $Z_2$ 对称 ConvNeXt 编码器、多尺度 EMA 扫描、FiLM 对称 U-Net 解码器与双相读出，以及兼容 BF16 autocast 融合内核的 `RMSNorm`。
- [`memory.py`](../../../../python/crrlv2/models/gemini/memory.py)：16 语义 token 编码、零规则分路纯类型集合差分 `u_t / Δu_t`、4-Query 空间池化与 Chrono-Init FP32 GRU（`D=384`）。
- [`policy_head.py`](../../../../python/crrlv2/models/gemini/policy_head.py)：63-token 全场联合 Transformer（2 层，`d=192`，6 头，QK-Norm，SwiGLU `384`）与 FiLM 落点 + 两阶段门控动作头。

数据流概览：

```text
BoardFrames (public delayed canonical view)
  ├─ 1. Continuous Bilinear Splat -> X_65 [N, 48, 65, 37]
  │       (12 gnd + 12 air + 6 mov + 6 area + 4 trace + 5 maps + 3 click/skill/pending)
  │     └─ Conv(k=3,s=2,p=1) -> 33×19 (48ch)
  │        + Multi-Scale EMA Diff (24ch -> 72ch -> +48ch residual)
  │        + ConvNeXt(5×5) -> S_33 [N, 48, 33, 19]
  │        └─ Conv(k=3,s=2,p=1) + 2×ConvNeXt(5×5) -> S_17 [N, 96, 17, 10]
  │           └─ Conv(k=(3,2),s=2,p=(1,0)) + 2D pos -> Board [N, 45, 192]
  ├─ 2. SemanticEncoder -> 16 tokens [N, 16, 192] (deck 0..7 canonicalized by card_id)
  ├─ 3. ChronoMemory (BEFORE Transformer)
  │       [4Q spatial(256), asinh(u_t)(128), asinh(Δu_t)(128), glob(192),
  │        own_act(192), held_pool(192), preview_pool(192)] (1280 -> 256)
  │     └─ FP32 Chrono-Init GRU (D=384, tau in [2, 512]) -> h_gru [N, 384] + 2 Belief [N, 2, 192]
  ├─ 4. JointTransformer (2 layers, 63 tokens: 45 board + 16 semantic + 2 belief)
  │     └─ un-canonicalize deck cards + 0.5×identity residual -> context [N, 192]
  ├─ 5. SpatialDecoder (FiLM U-Net: 9×5 -> 17×10 -> 33×19)
  │     ├─ odd_read: Conv(k=2,s=1,p=0) -> [N, 576, 32]
  │     └─ even_read: Conv(k=1) on [1:32, 1:18] + pad(1,0,1,0) -> [N, 576, 32]
  ├─ 6. TwoStagePolicyHead
  │     ├─ FiLM(384->96) + scaled dot + zero-init symmetric home_half -> tile_logits [N, 4, 576]
  │     ├─ Differentiable r_c [32] + zero-baseline s_bar_c [1] -> card/skill scores b [N, 6]
  │     └─ FP32 wait_head -> gate = u_act - b_wait -> 7 finite raw logits [N, 7]
  └─ 7. self.aux (constructed LAST, only enabled_aux)
        value: [glob', h_gru] -> [N, 51]
        opp_deck / opp_cycle / opp_elixir: h_gru -> [N, 124] / [N, 124, 5] / [N, 21]
        self_cycle: CycleHead(obs, cards, context) -> [N, 6]
```

---

## 3. 参数量、计算量与每席状态字节

所有数值均通过 `conda run -n pytorch python -B` 实测得到：

| 指标 | 实测值 |
|---|---:|
| 部署参数量（`deploy_count`，不含 `self.aux`） | **3,039,063**（3.039M） |
| 全 5 个辅助头参数量（`self.aux.*`） | 373,233 |
| 部署态持久化非参数 buffer | **0**（仅 1 个 non-persistent buffer `semantic.roles`） |
| 单帧计算量（`B=1, T=1` 实测 MACs） | **126.21M MACs** |
| 核心 `STATE` 每席字节数 | **92,337 B**（90.17 KiB） |
| 含公共 `echo + orientation` 每席总字节数 | **92,369 B**（90.20 KiB） |
| `registry.layout_digest('gemini')` | `2729969f456123f2de022d9223597b7ce6ea0be5b7efa0cbd9bb28e5834c26dd` |

模块部署参数明细：
- `entity_emb`: 49,152
- `spatial`: 285,860
- `semantic`: 45,728
- `memory`: 1,265,760
- `transformer`: 738,368
- `context_proj`: 110,784
- `decoder`: 240,304
- `policy`: 303,107

`STATE` 字典明细（不含 `echo` / `orientation`，且避开 `g_prev` 以完全兼容公共 `mirror_state` 的规范视角分支）：

| 键 | Shape（去批维） | Dtype | 字节/席 | 说明 |
|---|---|---|---:|---|
| `h` | `[384]` | `torch.float32` | 1,536 | Chrono-Init GRU 隐状态 |
| `u_prev` | `[128]` | `torch.float32` | 512 | 上一有效帧分路类型集合和 |
| `ema_prev` | `[24, 33, 19]` | `torch.bfloat16` | 30,096 | 上一有效帧 `33×19` 特征 |
| `ema_fast` | `[24, 33, 19]` | `torch.bfloat16` | 30,096 | 快 EMA（0.65/0.35）特征 |
| `ema_slow` | `[24, 33, 19]` | `torch.bfloat16` | 30,096 | 慢 EMA（0.92/0.08）特征 |
| `ready` | `[]` | `torch.bool` | 1 | 当前局是否已见过至少 1 帧有效画面 |

注：`_ema_scan` 在 FP32 中做差分和 EMA 更新后，每步显式 `.to(torch.bfloat16)` 写回状态，从而保证推理单步（`T=1`）与训练整段（`T=32`）每步舍入行为完全一致；空帧（`~obs.valid[:, :8].any(-1)`）不更新任何状态项，`reset_before` 在该拍计算前清零全部状态。

---

## 4. 两阶段门控如何合成 7 维 raw logits 及限幅影响

记合法非等待选项集合为 $A \subseteq \{1,\dots,6\}$，合法数量 $K = |A|$，各选项原始条件打分为 $b_i$（对 4 张手牌先按 `card_id` 规范排序再做归约，保证 24 种换槽与 8 卡乱序 bit-exact 等变）：

1. 当 $K > 0$ 时（全在 FP32 中计算）：
   - 条件选项对数概率：$\log p(i \mid \text{ACT}) = b_i - \operatorname{LogSumExp}_{j \in A}(b_j)$；
   - 零基线行动效用：$u_{\text{act}} = \operatorname{LogSumExp}_{j \in A}(b_j) - \log K$（初始化时与 $K$ 无关，$u_{\text{act}} \approx 0$）；
   - 等待评分：$b_{\text{wait}}$ 由 `[context, h_gru, mean_legal_opt_h, max_legal_opt_h, public_econ_14]` 经 FP32 MLP 输出，最后一层零偏置、极小权重初值（`std=0.01`，保证初始 $b_{\text{wait}} \approx 0$ 且首步全参数有非零有限梯度）；
   - 行动门：$g = u_{\text{act}} - b_{\text{wait}}$；
   - 合成 7 维有限 raw logits：
     $$\text{act}_0 = 0, \qquad \text{act}_i = \begin{cases} g + \log p(i \mid \text{ACT}), & i \in A \\ 0, & i \notin A \end{cases}$$
2. 当 $K = 0$（空帧或全牌不可出且无技能）时，输出全零有限向量 `[0, 0, 0, 0, 0, 0, 0]`，公共层将非法项掩码为 `-1e9`。

**代数性质与公共 `centered_soft_cap(ACTION_CAP=8.0, zloss_thresh=6.0)` 的影响实测**：
- 限幅前精确满足 $P(\text{WAIT}) = 1 - \sigma(g)$、$P(i \mid \text{ACT}) = \operatorname{softmax}_A(b)_i$。
- 实测经公共 `centered_soft_cap` 后：
  - 初始化 $g = 0$（均匀 $p_{\text{opt}}$）：$K=1,2,4,6$ 对应的限幅后 $P(\text{WAIT})$ 分别为 **`0.5000 / 0.4999 / 0.4982 / 0.4953`**，`zloss_act = 0.000`；
  - 常规博弈区间 $g \in [-3, +3]$（$P(\text{WAIT}) \in [4.7\%, 95.3\%]$）：全部 $K \in \{1,2,4,6\}$ 下 `zloss_act = 0.000`，限幅偏移 $\le 0.017$；
  - 极端长尾情形（例如 $K=4, g=0$ 且某张牌条件概率压低至 $p_4 = 10^{-4}, \log p_4 = -9.21$）：均值下移会触发温和 `zloss_act = 2.011`，将 $p_4$ 轻托至 $1.8 \times 10^{-4}$、$P(\text{WAIT})$ 微调为 `0.4839`——与普通 7 分类 logits 的 `zloss` 保护语义完全一致，反而有助于防止低频法术过早彻底归零。

---

## 5. 验证结果与注意事项

运行命令（纯 CPU）：
`PYTHONPATH=python conda run --no-capture-output -n pytorch python -B -m pytest -v tests/test_gemini_actor.py`

**全部 10 项测试通过（10 passed in 3.87s）**：
1. `test_state_schema_params_and_buffers`：`STATE` 协议、92,337 B/席、3,039,063 部署参数、全 FP32 主参数、零持久化部署 buffer、零 Dropout/BatchNorm、`registry.build('gemini')` 与 `mirror_state` 兼容。
2. `test_aux_head_isolation_and_weight_parity`：同种子 `enabled_aux=()` 与全 5 辅助头部署参数名/形状/初值 bit-exact 一致；`forward` 仅算请求子集且其余返回 `None`；扰动辅助头权重对策略 logits 零影响。
3. `test_step_vs_chunk_equivalence_and_state_immutability`：`T=1` 逐拍推理与 `T=12` 整段（含段内 reset 与开局空帧）输出及状态一致，且输入 `state` 未被就地修改。
4. `test_mid_chunk_reset_isolation_and_gradient_causality`：段内 `reset_before` 后输出/状态与前局完全解耦（`torch.equal`），且梯度无跨局与未来帧泄漏。
5. `test_blank_frames_preserve_memory_and_zero_legal_edge_case`：连续空帧不改写记忆且输出全零有限 logits；空帧上 `reset` 清零记忆；`K=0` 且 `areas=None, spell=None` 无 NaN。
6. `test_zero_prior_wait_invariance_across_legal_counts`：随机初始化下 $K \in \{1, 2, 4, 6\}$ 时 $P(\text{WAIT})$ 均稳定在 `0.50` 邻域（`[0.44, 0.56]`）。
7. `test_slot_and_deck_permutation_equivariance`：24 种手牌换槽 × 8 卡乱序下动作 logits、落点 logits、全部 5 个辅助头和全部 6 个状态键均为 bit-exact 等变/不变（`torch.equal`）。
8. `test_board_player_z2_reflection_and_threat_response`：通过 `BoardPlayer('gemini')` 对真实延迟引擎包做 $Z_2$ 镜像对照，`act`、`mirror_tiles(tile)`、辅助头和状态全部 `torch.equal`，且敌方露牌（野猪 vs 火枪）立即产生显著条件选牌差异。
9. `test_finite_gradients_fp32_bf16_and_t32_smoke`：含 `K=0` 帧的 FP32 全量反传、完整 `T=32`（含段内 reset）反传、`WAIT` 侧损失反传至落点/EMA/记忆关键参数全非零有限，以及 CPU BF16 autocast `T=32` 前反向通过（关闭 `mkldnn` 规避本机 CPU 无原生 AVX512-BF16 conv 反向的平台限制）。
10. `test_borrowing_jitter_invariance_and_even_home_prior`：模拟拥挤格借位 `±1` 列同时保持真实坐标不变，画布与分路类型集合误差 `< 1e-6`；奇偶建筑共享 `home_half` 满足精确镜像对称。

另已验证 CPU 上 `publish` / `policy` / `load_heads` / `parameter_map` 往返一致，且 `evaluation.packet_protocol(['gemini', 'board_tf_v2']) == {'actor_input': 'board-public-v1'}`。

### 遗留事项 / 接入备注
- **CUDA Graph / GPU BF16 实机验收**：按当前协议未占用 GPU，尚未在 RTX 5090/5080 上运行 `ActorGraphs` 与 `torch.use_deterministic_algorithms(True)` GPU 梯度核验；代码中未含 `.item()`、CPU 同步或动态筛行，可由 Codex 在公共接入与 GPU 冒烟阶段统一验收。
- **可选 `self_cycle` 辅助头**：复用 `board_actor.CycleHead`，仅在 `enabled_aux` 显式包含 `'self_cycle'` 时构造（`old_recipe.cfg` 默认不启用）。
