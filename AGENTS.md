# CRRLv2 工作约定

- 从仓库根目录阅读 [README.md](README.md) 和 [RULES.md](RULES.md)。所有生成文件放在仓库内。
- 默认使用 Conda `pytorch`，非交互 Python 命令用 `conda run -n pytorch python`。统一从 `scripts/build.sh` 和 `scripts/run.sh` 进入。
- 上游、旧实验仓库及外部原型均为只读。不得影响既有进程，网页验收用 `--port 0`。
- 保留引擎源码头、许可证、来源记录和独立测试基准。调整动作、精度、对战或渲染后，用真实引擎、GPU 和对应验收测试复核。
- 普通沙箱看不到 CUDA 时按用户全局指令核实主机设备。不得用 CPU 结果替代 CUDA 验收。

## 实验与回归

- 正式 Classic6 使用 `configs/baseline_v1_classic6`。测试、验收、剖析分别指定独立 `--run-dir` 或 `--work-dir`，保留 `data/baseline_v1_classic6` 给正式长训。
- 修改训练配置后逐个执行 `bash scripts/run.sh check-config --config <配置>`，实验先用 `bash scripts/run.sh experiment --config <配置> --dry-run` 核对预算、槽位与共享组。
- 涉及编译、缓存或微批变更时，核对固定输入与梯度、KL/非有限值回滚和双分支续训。全量回归使用 `conda run --no-capture-output -n pytorch python -m pytest -q -s`。记录真实显存、有效席吞吐和单列评测耗时。

## Git 提交与推送护栏

- 已授权在 `main`（或仅改指针、不扰动工作区的研究分支）自主执行 `git commit` 与 `git push`。严禁 `git tag`、`git push --force`、`rebase`、`--amend`、`reset --hard`、`checkout --`、`git clean` 或任何覆盖/清理工作区的操作。
- 风格须对齐 `git log -n 20 --oneline`：英文单句、首字母大写、末尾不加句号。每日提交硬上限 `<= 60` 条（提交前查 `git log --since="00:00" --oneline | wc -l`），单里程碑常规控制在 1–5 条。
- 仅在验收通过的里程碑（新架构/优化过单测与真机验收、重要 Bug 修复验收、Stage 1/2 结论写入 `docs/research_log.md`）且 `codex-xhigh` 空闲时串行提交；常规巡检、半截草稿与 `data/tmp/active_jobs.md` 不提交。
- 仅显式 `git add` 源码、测试、正式配置与 `docs/`，严禁 `git add -A` 及提交 `data/`、权重断点、`*.npz`、`*.pt`、`*.log`、`*.tar.gz`、`data/tmp/`；提交前必查 `git diff --cached --stat`。继续保留实验级 `provenance/` 快照与双机 `source_sha256` 核验。
