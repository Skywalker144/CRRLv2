# gemini_v2 · 面向 Board 公开包的实体几何-紧凑 32×18 栅格双流与零循环运动记忆 Actor（NEON-V2）

> 一句话总结：**放弃第一版 `65×37` 纯 CNN、中线分裂 `Δu_t`、冻结式 Chrono-Init 和不可拆梯度两阶段门，改为直接对 `BoardFrames` 的 56 个战场对象做 2 层成对相对几何注意力 + 零 Python 循环 `32×18` 多尺度占用差分与双向回读 + 零规则门控 FP32 GRU + 截断落点证据的 7 路成对 `ComparisonHead`；预计凭借更高的等帧实体/记牌效率与更低计算/状态开销，在 4.0–6.3 等效 5090 小时内追平并在 6.3 h（~85–95M 帧）稳定反超 Legacy；若等时间 6.3 h 仍低于 Legacy ≥30 Elo 或 `opp_cycle < 78%` / 满费溢费仍 > 1.0 费/分钟，即放弃本路线。**

## 首选方案

### 1. 第一轮复盘与核心假设

第一轮实测（`HISTORY.md` 与 `timeline.csv`）揭示了三个互不混淆的事实：
1. **Board 公开包本身在等帧效率上并不落后于 V4**：在 15M–63M 等有效帧区间，Board 方案已能追平甚至明显领先 Legacy（63M 帧时 `K=810`、`A=745`、`G=691` 对比 `L=674`）。Legacy 在 6.3 h 以 **907 Elo** 胜出，关键在于两项叠加：① 吞吐高（**13.67M 帧/h** vs Gemini v1 **10.58M 帧/h**），同时间多训约 19M 帧并提前进入 `lr_schedule_frames=120M` / `tile_decay_end=90M` 的后程锐化期；② 第一轮 `gemini` 自身在 35M 帧后出现明显棋力平台（6.33 h 仅 705 Elo，对 L875 得分率 24.65%）。
2. **`gemini` 第一版的三个具体结构性失误**（来自 `data/tmp/relay_1226/lab/data/gemini/plots/` 对比 Legacy）：
   - **空间与实体失真**：先画 `65×37` 画布再经 3 级下采样压成 `9×5` 粗网格，抹掉了单单位血量/部署状态/精确成对距离与射程关系；同时 `65×37` 卷积与 3 个 32 步 Python 循环把 5090 等效 PPO 拖慢到 ~17.65 s（Legacy 12.09 s）。
   - **可微 `s_bar_c` 引发 `WAIT` 帧反锐化与满费消极**：第一版把未 detach 的 `s_bar_c = LogSumExp(tile) - log|M|` 送进两阶段门控的标量 `wait_score` 对比。由于 95.7% 拍都是 `WAIT`，增大 `P(WAIT)` 的梯度会通过 Jensen 不等式把 `tile_logits` 往均匀分布压平，导致 `All tiles` 熵停在 **85.3%**（Legacy 72.2%）、`At 9.65+` 出手率仅 **6.3%**（Legacy 19.2%）、每分钟溢费飙升至 **1.75 费**（Legacy 0.248 费）。
   - **记忆输入噪杂且门控冻结**：`u_t/Δu_t` 用 `x_half < 18` 硬分左右路，任何单位跨过中线就会同时触发一负一正的假“新单位出场”尖峰；叠加无实体属性、Chrono-Init（$\tau \in [2, 512]$ 在 `BPTT=32` 下冻结近半更新门），导致 `opp_cycle` 仅 **71.8%**、`opp_elixir MAE` **0.748**（Legacy 160 维 GRU 达到 **85.1%** 与 **0.334**）。
3. **本版核心假设与超越 Legacy 的预算预期**：
   - 采用 **方案 A（`BoardFrames` 公开解码）**，保留 Board 包相比 V4 的真实公开信息优势（无 42 实体硬截断的全局占用/追踪、移动投射物、AoE 覆盖、5 tick 瞬发法术 `traces`、33 维组成属性、同槽点击去重 0.9% 拒单率、24 路换槽/8 卡乱序精确等变），但**完全不画 `65×37` CNN**，直接以 **56 个连续坐标战场对象** 为中心做 2 层成对相对几何注意力，再通过紧凑 `32×18`（48 通道、3 层空洞深度可分离卷积 + 零循环无反传 `occupancy` 多尺度 EMA）完成空间上下文回读与双相落点，最后由 256 维零偏置 FP32 GRU + 2 层 16×70 战术 Planner + 截断证据的 7 路 `ComparisonHead` 决策。
   - **预计在什么预算下胜过 Legacy**：CPU 实测 `gemini_v2` 核心仅 **90.28M MACs/帧**（比 `gemini` v1 少 28.5%），单步小批推理与 `T=32` 前反向均快于 `gemini` v1 与 `legacy_tf` 参考实现；预计在 5090 调优并行/微批（`actor_microbatch_size=512`）后整轮吞吐接近或超过 Legacy（目标 **13.5–15.0M 帧/h**）。结合实体-Board 混合表征的等帧优势，预计在 **3.5–4.5 等效 5090 小时（~50–65M 帧）** 追平 Legacy，在 **6.3 等效 5090 小时（~85–95M 帧）** 稳定反超 Legacy（目标对等时间 L875 得分率 **> 53%**，联合 Elo 净胜 **+25 至 +60**）。
   - **可能输给 Legacy 的场景**：① `BoardPlayer.decode` 每拍构建 `cover [N, 2405, 32]` 与 `_density` 在后期 1,500+ 次小批冻结对手推理时的固定开销，可能抵消核心网络加速，使 5090 实际吞吐仍慢于 Legacy 5–10%；② 若 Classic6 极端混战中同时出现 >44 个活体单位（如双倍圣水石头人暗夜女巫对天狗），对象注意力截断在 44 单位（仅保留空间占用与多集统计）可能略损局部细节；③ 零规则门控池化在前期 100u 内对敌方新部署单位的抓取速度可能略慢于 Legacy 显式 `deploying > 0` 掩码。

### 2. 相对第一版的保留、删除与新增

- **保留**：Scheme A `BoardFrames` 公开接口、连续半格坐标还原与借位偏移 `(dx, dy)` 清零（消除拥挤格抖动）、16 语义编码（33 维组成 + 8 卡 `card_id` 规范排序 + 0.5 卡牌身份残差）、零人为 `wait_bias`、零持久化部署 buffer、BF16 融合友好的 `RMSNorm`、`self.aux` 末位隔离构造。
- **删除**：整个 `65×37 → 33×19 → 17×10 → 9×5 → U-Net` 密集卷积金字塔；32 步 Python 循环的 `_ema_scan` 与 `_type_delta_scan`；`scatter_add_` 原子写入；`x < 18` 中线硬分割的 4 桶 `u_t`；冻结长周期的 Chrono-Init（`tau ∈ [2, 512]`）；未 detach `s_bar_c` 的 `TwoStagePolicyHead`。
- **新增**：
  1. `ObjectEncoder`：直接从 `BoardFrames` 抽取 **56 个连续坐标对象**（44 单位塔优先规范排序 + 8 移动投射物/潜地 + 4 AoE 区域），做 2 层 6 头 QK-Norm **成对相对几何偏置注意力**（7 维 $Z_2$ 不变距离/纵向差/同路/近身特征），并将全部 140 条 5-tick 痕迹编码汇总。
  2. `SpatialLattice`：零 Python 循环的向量化 `causal_ema_scan`（在 `torch.no_grad()` 内对 `obs.occupancy [32, 18, 8]` 做 `prev / fast(0.5) / slow(0.875)` 精确差分）、确定性稠密 `bmm` 双线性 splat（无原子操作）、3 层 `C=48` 空洞深度可分离卷积（`d=1, 2, 4`）与对象双向回读 + `4×3` 粗区域 + 奇偶双相落点特征。
  3. `EntityEventMemory`：零手写规则的 2 通道计数保持门控对象池化 + 无中线跳变的 2 阵营类型多集向量化 1 步差分 `Δu_t` + 单一零偏置 256 维 FP32 GRU。
  4. `TacticalPlanner + ComparisonPolicyHead`：2 层 `16×70` 交叉注意力规划器 + `tiles.detach()` 落点证据 + 规范排序的 FP32 7 路成对 `ComparisonHead`。
- **最值得单独验证的单项变化**：在相同 `32×18` 空间栅格、记忆、Planner 与 `ComparisonHead` 下，**开启 vs 关闭 2 层成对相对几何对象自注意力**（检验“先实体几何推理、再空间回读”是否直接决定等帧 Elo 与记牌算费上限）。

### 3. 放弃条件

满足以下任一实测反例即放弃本方案并转向下一路线：
1. **吞吐失败**：在 5090 校准微批与图缓存后，成熟期整轮耗时仍 > 30.5 s/update（等效吞吐 < 11.6M 帧/h，慢于 Legacy ≥15%），说明 `BoardPlayer.decode` + 对象注意力组合无法赢回帧数劣势；
2. **等帧棋力失败**：在 ~45M 帧（u450）时，对等帧 Legacy L450 的 288 局换边得分率 < 47%，或在 6.3 等效 5090 小时对同时间 L875 得分率 < 47%（落后 ≥25 Elo）；
3. **记忆或行为退化**：到 u450 仍出现 `opp_cycle < 78%` 或 `opp_elixir MAE > 0.50`，或 `At 9.65+` 出手率仍 < 10% / 溢费 > 1.0 费/分钟。

---

## 从观测到下一拍

```text
BoardPlayer (公共延迟包 t-5, D20, 5-tick, 同槽去重, 规范方向 direction ∈ {-1,0,+1})
  │  BoardFrames (扁平 N = B*T, 规范视角)
  ├──► ObjectEncoder (objects.py)
  │      units[96] ─(塔优先规范排序)─► 44 单位 ┐
  │      effects[96] ────────────────►  8 投射物├─► 56 对象 [N,56,192] + 连续坐标 xy [N,56,2]
  │      areas[32] ──────────────────►  4 区域   ┘     └─► 2层 Pairwise-Geometry Attention (7->12偏置, 6头)
  │      traces[140] ──► 前32条 splat [N,32,32] + 全140条 asinh 和 trace_sum [N,32]
  │      全对象(96+96+32+140) ──► 无中线阵营类型多集 u_t [N,64] (own 32 + opp 32)
  │
  ├──► SemanticEncoder (memory.py)
  │      16 语义行 [N,16,192] (8卡按 card_id 规范排序; 8:全局 9:上次点击 10-11:技能 12-15:待执行命令)
  │
  ├──► SpatialLattice (lattice.py, 32×18, C=48)
  │      occupancy[N,32,18,8] + STATE(occ_prev/fast/slow, ready)
  │        ──(no_grad 零循环 bmm causal_ema_scan)──► motion [N,32,32,18] + occ_next
  │      bmm 双线性 splat(56对象->24, 7命令->12, 32痕迹->8) + maps[3] + static_geo[12]
  │        ──► 91->48 ──► 3×DilatedDWBlock(d=1,2,4) ──► G_32 [N,48,32,18]
  │        ├─► bmm 回读 ──► obj_enriched [N,56,192]
  │        ├─► avg_pool(8,6) ──► coarse [N,12,192]
  │        └─► odd_tile [N,576,32] & even_pool_2d(even_tile) [N,576,32] ──► cells [N,2,576,32]
  │
  ├──► EntityEventMemory (memory.py, 唯一循环)
  │      u_t + STATE(u_prev, ready) ──(零循环 bmm)──► Δu_t [N,64] + u_prev_next, ready_next
  │      [glob, own_act, held_pool, preview_pool, 2通道门控对象池(256), trace_sum, asinh(u_t), asinh(Δu_t)]
  │        (1184 -> 256) ──► FP32 GRU(D=256, 零偏置) + STATE(h) ──► h_gru [N,256] + h_next
  │        ├─► mem_write [N,192] (+到有效语义行)
  │        └─► belief [N,2,192]
  │
  ├──► TacticalPlanner (planner.py)
  │      dec[16] ──► 2层 Self-Attn(16×16) + Cross-Attn(16 × [56对象+12粗区+2信念=70]) + SwiGLU(320)
  │      恢复8卡原序 + 0.5×卡牌身份残差 ──► cards_out[8], glob_out, skills_out
  │      context = SiLU(Linear([glob_out, h_gru])) [N,192]
  │
  ├──► ComparisonPolicyHead (planner.py)
  │      FiLM([hand_card, context]) × cells(odd/even) + 对称 home_half ──► tile_logits [N,4,576]
  │      tiles.detach() ──► 落点证据(32->192) + Z2对称质量统计(8->192, 零初值)
  │      手牌按 card_id 规范排序 ──► FP32 wait_tok [N,192] + 7路 (tok7, tok7-mean7) 对比
  │      恢复显示手牌槽序 ──► action_logits [N,7] (有限 FP32, 无人工 WAIT 偏置)
  │
  └──► self.aux (仅构造 enabled_aux, 均不回流策略)
         value[N,51], opp_deck[N,124], opp_cycle[N,124,5], opp_elixir[N,21] ◄── [glob_out, h_gru] (448)
         self_cycle[N,6] (可选复用 CycleHead) ◄── (obs, cards_out, context)
```

- **时间对齐与延迟**：输入全部来自 `BoardPlayer` 提供的 `t-5` 公开画面与 `prev_actions`（仅含己方提交意图，不含引擎回执）。`reset_before[b, t]` 在第 `t` 拍计算前同时清零 `h`、`u_prev`、`occ_prev/fast/slow` 与 `ready`。
- **空帧与不可选动作**：以 `visible = obs.valid[:, :8].any(1)` 判断画面有效性。空帧（`~visible`）严禁改写 `h`、`u_prev`、`occ_*` 与 `ready`；对象/语义自注意力在全无效行时保护单个零值键位避免 `softmax(-inf)` NaN；零合法选项（`K=0`）时 `max_opt` 与 `mean_opt` 严格置零，输出全有限 FP32 logits，最终掩码、居中软限幅与采样交由公共 `policy.py` 完成。
- **对称与换槽**：输入已由 `BoardPlayer` 规范化至 `direction >= 0`，网络内部不二次翻转；所有 8 卡池化与 4 手牌归约先按 `card_id` 规范排序再复原，保证 24 路手牌换槽 × 8 卡乱序 bit-exact 等变，与 `BoardPlayer` 包装配合保证 $Z_2$ 镜像 bit-exact 等变。
- **可见性与点击依赖**：完全复用现有 Board v2 公开包与点击规则（含同槽同牌去重），**不改变**任何引擎、协议、可见性或奖励。

---

## 代价

| 项目 | 数值或估计 | 测量方法与限制 |
|---|---|---|
| 部署参数 / 训练期额外参数 | **3,022,070**（3.022M）/ `old_recipe` 4 辅助头 **366,384**（含 `self_cycle` 共 **415,665**） | Python 实测（`named_parameters()`，全 FP32，0 持久化部署 buffer） |
| 每席状态字节，含包装层 | 核心 `STATE` **56,577 B**（55.25 KiB）；含 `echo`（28 B）+ `orientation`（4 B）共 **56,609 B**（55.28 KiB） | 精确解析统计：`h[256] fp32` 1024 B + `u_prev[64] fp32` 256 B + `occ_{prev,fast,slow}[32,18,8] fp32` 3×18432 B + `ready[] bool` 1 B |
| 活跃策略单步 / 冻结对手小批 | 核心单帧 **90.28M MACs**；CPU 2 线程 `T=1, B=16` 推理 **27.52 ms**（对比 `gemini` v1 37.21 ms、`legacy_tf` 含解码 31.55 ms）；GPU 实机耗时 **未测** | CPU 实测（不含 `BoardPlayer.decode`）；GPU 小批冻结推理受 `BoardPlayer.decode` 固定开销与 `frozen_graph_rows` 命中率影响，待 5090 实测 |
| T=32 反传的主要中间张量 | `N=256 (B=8,T=32)` 约 **248.1 MB**（`N=512` 约 **496.1 MB**）；CPU 2 线程 `T=32, B=2` 前反向 **316.43 ms**（`gemini` v1 411.56 ms、`legacy_tf` 445.69 ms） | 精确张量估算：最大项为 `lattice_grid` 84.9 MB、`tile_local` 37.8 MB、`obj_blocks` 36.7 MB、`pair_f/bias` 41.8 MB、`occ_motion(no_grad)` 18.9 MB、`w_obj` 16.5 MB、`planner` 10.5 MB、`gru` 1.1 MB |
| CUDA Graph、BF16 与确定性风险 | 无 `.item()`、无 CPU 同步、无动态筛行、无 `scatter_add_` 原子操作、无 Dropout/BN；仅 1 个 32 步循环（FP32 GRU）；`RMSNorm` 显式匹配激活 dtype 无 BF16 降级警告；**GPU CUDA Graph 与确定性反传未测** | 风险点：① `ObjectEncoder` 中 `u_key.argsort(dim=1, stable=True)` 需在 CUDA Graph 捕获与 `torch.use_deterministic_algorithms(True)` 下复验；② `F.scaled_dot_product_attention` 带 float `attn_mask [N,6,56,56]` 在 5090 上的内核调度与反传确定性需实机确认；③ `BoardPlayer.decode` 仍是小批冻结推理的主要潜在拖慢项 |

---

## 最小对照

所有对照均固定 Classic6、`configs/board_v2_ablation/old_recipe.cfg`（种子 642、BPTT 32、每轮 98,304 有效帧、零 WAIT 偏置、零圣水 KL、零溢费惩罚、相同 Critic 与 4 个辅助头、相同联赛采样与评测协议），各自校准 5090 合法微批与图缓存（不改变有效批与更新步数）：

1. **主对照（`gemini_v2` vs `legacy_tf`）**：
   - **等时间节点**：3.0 h、4.25 h、6.3 h（等效 5090 纯训练时间），各取最邻近快照直接 144 对换边（288 局）互打，并挂入同一张联合 Elo 图。
   - **等帧节点**：45M 帧（~u458）、73.5M 帧（~u748）、86.0M 帧（~u875），同上直接 144 对换边互打。
   - **判定**：若 `gemini_v2` 在 45M/73.5M 等帧得分率 > 52% 且 6.3 h 等时间得分率 > 53%（且 `opp_cycle > 82%`、`opp_elixir MAE < 0.45`、溢费 < 0.8 费/分钟），支持本设计；触发上文任一放弃条件则推翻。
2. **最小单变量内部消融（`gemini_v2` vs `gemini_v2_no_obj_attn`）**：
   - 仅将 `ObjectEncoder` 的 2 层 `ObjectBlock` 替换为直通（其余 `32×18` 空间栅格、对象回读、零循环运动、FP32 GRU、Planner、ComparisonHead 和超参完全不变），在 3.0 h 等时间与 45M 等帧节点互打 144 对并对比 `opp_cycle / opp_elixir` 探针。
   - 若关闭对象成对注意力后等帧棋力下降 ≥25 Elo 或记牌算费明显退化，证实“实体几何先于空间栅格”为核心正收益来源；若两者等帧持平且无对象注意力版显著更快，则应精简对象层以换取更高吞吐。

---

## 交接

- **实际写入路径**：
  - 设计文档：[network_v2/designs/gemini_v2.md](file:///home/sky/RL/CRRLv2/network_v2/designs/gemini_v2.md)
  - 候选包：
    - [python/crrlv2/models/gemini_v2/__init__.py](file:///home/sky/RL/CRRLv2/python/crrlv2/models/gemini_v2/__init__.py)（入口导出 `STATE`、`Actor`）
    - [python/crrlv2/models/gemini_v2/objects.py](file:///home/sky/RL/CRRLv2/python/crrlv2/models/gemini_v2/objects.py)
    - [python/crrlv2/models/gemini_v2/lattice.py](file:///home/sky/RL/CRRLv2/python/crrlv2/models/gemini_v2/lattice.py)
    - [python/crrlv2/models/gemini_v2/memory.py](file:///home/sky/RL/CRRLv2/python/crrlv2/models/gemini_v2/memory.py)
    - [python/crrlv2/models/gemini_v2/planner.py](file:///home/sky/RL/CRRLv2/python/crrlv2/models/gemini_v2/planner.py)
  - 独立测试：[tests/test_gemini_v2_actor.py](file:///home/sky/RL/CRRLv2/tests/test_gemini_v2_actor.py)
  - 临时目录：`data/tmp/gemini_v2/`
- **接口、状态、辅助头与导出**：
  - 输入类型：**方案 A（`BoardFrames`）**，可直接由 `BoardPlayer` 包装，无需修改解码字段；
  - `STATE`：`{'h': ([256], float32), 'u_prev': ([64], float32), 'occ_prev': ([32, 18, 8], float32), 'occ_fast': ([32, 18, 8], float32), 'occ_slow': ([32, 18, 8], float32), 'ready': ([], bool)}`（已避开 `'g_prev'`，完全兼容公共 `mirror_state`）；
  - 辅助头：全部位于 `self.aux.<name>.*`，支持 `value`、`opp_deck`、`opp_cycle`、`opp_elixir` 与可选 `self_cycle`（复用 `CycleHead`）；无头与有头构造同种子部署权重 bit-exact 一致；
  - 权重导出：全部部署参数为标准 PyTorch FP32 `nn.Parameter`，`state_dict()` 不含任何部署期非参数 buffer；3 个常量 buffer（`lattice.static_geo`、`objects.obj_roles`、`semantic.roles`）均设 `persistent=False`，导入实例化时自动确定性重建。
- **实际执行的 CPU 测试命令与结果**：
  ```bash
  name=gemini_v2
  mkdir -p "data/tmp/$name"
  PYTHONPATH=python:. TMPDIR="$PWD/data/tmp/$name" OMP_NUM_THREADS=1 \
    conda run --no-capture-output -n pytorch python -B -m pytest -v -p no:cacheprovider "tests/test_${name}_actor.py"
  ```
  结果：**9 passed, 1 warning in 4.14s**（warning 仅为禁用 `mkldnn` 测试 CPU BF16 反向时 PyTorch 的 Intel GPU TF32 提示）。已验证：
  - `STATE` 规范、3,022,070 部署参数、56,577 B/席、零持久化部署 buffer、最小合成 `BoardFrames` 前向；
  - `causal_ema_scan` 随机 `reset`/`visible` 序列与逐步参考实现一致（`atol=1e-5`）；
  - 辅助头开关隔离、同种子无头/有头权重 bit-exact 一致、扰动辅助头不影响策略；
  - `T=1` 逐步 vs `T=12` 整段（含段内 reset）与 `[0:5]+[5:12]` 分段续接一致、输入状态不可变；
  - 段内 reset 隔离、未来帧扰动零影响、反传因果隔离、双席批隔离；
  - 连续空帧保记忆与空帧 reset 清零、`K=0` 且 `areas=None, spell=None` 有限输出；
  - 24 路手牌换槽 × 8 卡乱序 bit-exact 等变；经规范包装器连同镜像 `prev_actions` 与掩码的 $Z_2$ 水平镜像 bit-exact 等变及敌方露牌响应；
  - 拥挤格 `±1` 列借位坐标不变性（`atol=1e-5`）与 `torch.use_deterministic_algorithms(True)` CPU 确定性；
  - FP32（含 `K=0` 与全 5 辅助头）及 CPU BF16 autocast `T=32`（含段内 reset）全参数有限梯度。
- **未测项与共享接入待办**：
  - **未测项**：GPU（RTX 5090 / 5080）实际吞吐、峰值显存、CUDA BF16 确定性梯度、`ActorGraphs` 捕获（含 `argsort(stable=True)` 与 float `attn_mask` SDPA）、冻结对手小批图命中率、端到端发布/网页/续训与实际训练棋力。
  - **共享层待接入项**（交集成负责人串行处理，本轮未改公共文件）：
    1. 将 `'gemini_v2'` 加入 `python/crrlv2/models/recurrent_state.py` 的 `VARIANTS` 列表（`BoardPlayer`、`registry`、`state_schema`、`zero_state` 均按 `VARIANTS` 自动接管）；
    2. 为 `gemini_v2` 新增 5090 / 5080 并行与微批配置（建议先测 `actor_microbatch_size=512`、`frozen_graph_rows=256`、`frozen_graph_budget_rows=1024`）；
    3. 跑全仓协议门禁与 GPU CUDA Graph / 续训 / 导出冒烟验证，确认后由用户决定开训。
