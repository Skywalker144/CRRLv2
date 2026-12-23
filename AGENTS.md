# CRRLv2 工作约定

- 人类拥有研究方向、资源预算与长训开跑的最终决定权。讨论或提问（如“为什么”）默认要求解释与证据，绝不自动升级为改代码或开训。
- 当前任务的明确限制优先于任何历史授权。同一改动范围只允许一个主要写入者，禁止双模型并发改同一文件。
- 新会话或上下文压缩后，必须先读 [docs/research_log.md](docs/research_log.md) 顶部「当前状态」恢复进展，涉及代码、超参或指标时现场读源核实；缺失的事实或授权禁止脑补，严禁跨独立评测池/协议混比 Elo。
- 默认使用 Conda `pytorch`，非交互 Python 命令用 `conda run -n pytorch python`，统一经 `scripts/build.sh` 与 `scripts/run.sh` 执行。按任务按需查阅 [README.md](README.md)、[RULES.md](RULES.md) 与 [docs/RESEARCH_CHARTER.md](docs/RESEARCH_CHARTER.md)。
- 上游、旧实验仓库（如 `../CRRL/`）及冻结裁判区（`sim/abi.txt`、`docs/human_protocol.md`、`python/crrlv2/env/reaction.py`、`tests/test_human_protocol_gatekeeper.py`、`data/official_weights/`、`data/reference/`、`data/baseline_v1_classic6/`）均为只读。
- 所有生成文件放在仓库内；不得影响既有进程（开卡前必查 `nvidia-smi`，只管理 `data/tmp/active_jobs.md` 登记的精确 PID，严禁 `pkill`/`killall`）；网页验收使用 `--port 0`。
- 保留引擎源码头、许可证、来源记录与独立测试基准；调整动作、精度、对战或渲染后须用真实引擎、GPU 与对应验收测试复核，不得以 CPU 替代 CUDA 验收。

## 实验与回归

- 测试、验收、剖析与新实验均须指定独立 `--run-dir` 或 `--work-dir`，保留 `data/baseline_v1_classic6` 给正式长训。
- 修改训练配置后逐个执行 `bash scripts/run.sh check-config --config <配置>`；多臂实验先执行 `--dry-run` 核对预算、槽位与共享组。
- 涉及编译、缓存、微批或核心训练逻辑变更时，核对固定输入与梯度、KL/非有限值回滚和双分支续训。全量回归使用 `conda run --no-capture-output -n pytorch python -m pytest -q -s`，如实记录真实显存、有效席吞吐与评测耗时。

## Git 提交与推送护栏

- 提交与推送由主控 Agent 在验收通过的里程碑且协作 Codex 空闲时串行执行；协作 Codex 不直接执行 `git commit` / `git push`。
- 已授权在 `main`（或仅改指针、不扰动工作区的研究分支）提交并推送。严禁 `git tag`、`git push --force`、`rebase`、`--amend`、`reset --hard`、`checkout --`、`git clean` 或任何覆盖/清理工作区的操作。
- 提交信息对齐 `git log -n 20 --oneline`：英文单句、首字母大写、末尾不加句号；每日硬上限 `<= 60` 条（提交前查 `git log --since="00:00" --oneline | wc -l`），单里程碑 1–5 条。
- 仅显式 `git add` 源码、测试、正式配置与 `docs/`，严禁 `git add -A` 及提交 `data/`、权重断点、`*.npz`、`*.pt`、`*.log`、`*.tar.gz`、`data/tmp/`；提交前必查 `git diff --cached --stat`。
