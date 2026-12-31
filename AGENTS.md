# CRRLv2 协作约定

## 人类决定研究方向

- 讨论和提问只核实资料、分析与解释。修改核心架构、改变对战协议或启动预计超过 1 小时的训练，先说明方案、预算和验收方法，等人类拍板。当前任务的限制优先于历史授权。
- 同一文件同一时间只由一方写入。涉及实现、超参和结果时核对源码、配置或原始记录。交付说明验证范围和遗留问题。
- 按用户授权提交或推送，保留无关改动和已有暂存内容。实验产物留在 `data/`，不纳入 Git。每轮研究按[短模板](docs/experiments/TEMPLATE.md)记录问题、对照与结论，并更新[实验索引](docs/experiments/README.md)。

## 运行与验证

- 默认使用 Conda `pytorch`。构建和运行走 `scripts/build.sh`、`scripts/run.sh`，其他 Python 命令用 `conda run -n pytorch python`。生成文件放在仓库内。按需查[使用说明](README.md)和[实验复查](RULES.md)。
- 开卡前查 `nvidia-smi`。两台机器上的训练和长评测使用目标机独立命名的 `tmux` 会话。将主机、会话、实际主进程 PID、运行目录和日志路径记入 `data/tmp/active_jobs.md`，结束时更新。只管理已登记的精确 PID，禁止 `pkill`、`killall`。
- 网页验收用 `--port 0`。人类试玩只提供带 `--port 0` 的命令，由用户自行在 VSCode 终端启动。
- 上游和旧仓库、`sim/abi.txt`、`python/crrlv2/env/reaction.py`、`data/official_weights/`、`data/reference/` 和 `data/baseline_v1_classic6/` 只读。保留许可证、源码头、来源记录和独立测试基准。
- 维护[协议门禁](tests/test_human_protocol_gatekeeper.py)时保留公开观测、D20、5 tick 反应延迟、双席隔离与延迟监督校验。开发评测避开留出种子，不跨独立天梯比较 Elo。
