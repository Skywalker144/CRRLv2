# CRRLv2 工作约定

- 人类拥有研究方向、资源预算与长训开跑的最终决定权。讨论或提问（如“为什么”）默认要求解释与证据，绝不自动升级为改代码或开训。
- 当前任务的明确限制优先于任何历史授权。同一改动范围只允许一个主要写入者，禁止双模型并发改同一文件。
- 涉及代码、超参或指标时，查阅源码或原始记录核实。不得臆测缺失的事实或授权，严禁跨独立评测池或协议混比 Elo。
- 默认使用 Conda `pytorch`，非交互 Python 命令用 `conda run -n pytorch python`，统一经 `scripts/build.sh` 与 `scripts/run.sh` 执行。按任务按需查阅 [README.md](README.md)、[RULES.md](RULES.md) 与 [docs/RESEARCH_CHARTER.md](docs/RESEARCH_CHARTER.md)。
- 上游、旧实验仓库（如 `../CRRL/`）及冻结裁判区（`sim/abi.txt`、`docs/human_protocol.md`、`python/crrlv2/env/reaction.py`、`data/official_weights/`、`data/reference/`、`data/baseline_v1_classic6/`）均为只读。
- `tests/test_human_protocol_gatekeeper.py` 随当前训练接口维护。不得放宽 Strict Human-S0、D20、5 tick 反应延迟、双席隔离及延迟监督校验。
- 所有生成文件放在仓库内；不得影响既有进程（开卡前必查 `nvidia-smi`，只管理 `data/tmp/active_jobs.md` 登记的精确 PID，严禁 `pkill`/`killall`）；网页验收使用 `--port 0`，人类试玩仅提供 `--port 0` 命令由用户在 VSCode 终端自行启动。
- 双机新开训练和长时间评测均在目标机器的独立命名 `tmux` 会话中运行，日志写入仓库内。在 `data/tmp/active_jobs.md` 登记主机、会话名、实际进程 PID、运行目录和日志路径，结束后更新状态。
- 保留引擎源码头、许可证、来源记录与独立测试基准；调整动作、精度、对战或渲染后须用真实引擎、GPU 与对应验收测试复核，不得以 CPU 替代 CUDA 验收。

## 实验与回归

- 测试、验收、剖析与新实验均须指定独立 `--run-dir` 或 `--work-dir`，保留 `data/baseline_v1_classic6` 给正式长训。
- 修改训练配置后逐个执行 `bash scripts/run.sh check-config --config <配置>`；多臂实验先执行 `--dry-run` 核对预算、槽位与共享组。
- 涉及编译、缓存、微批或核心训练逻辑变更时，核对固定输入与梯度、KL/非有限值回滚和双分支续训。全量回归使用 `conda run --no-capture-output -n pytorch python -m pytest -q -s`，如实记录真实显存、有效席吞吐与评测耗时。

## Git 分工

- 暂存、提交和推送由人类自行安排。主控和协作 Agent 均不执行 `git add`、`git commit` 或 `git push`，不改动暂存区。交付时说明改动和验证结果。
- Agent 严禁执行 `git tag`、`git push --force`、`rebase`、`--amend`、`reset --hard`、`checkout --`、`git clean` 或任何覆盖、清理工作区的操作。
- `data/`、权重断点、`*.npz`、`*.pt`、`*.log`、`*.tar.gz` 等实验产物不纳入版本控制。
