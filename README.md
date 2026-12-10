# QuantumDrifting

| 项目 | 研究问题 | 入口 |
|---|---|---|
| NativeDrifting · 当前主线 | 能否利用目标与模型的量子态副本，直接在寄存器上实现漂移，并得到可重复制备的生成器？ | [项目与接续命令](NativeDrifting/README.md) · [已有结果](NativeDrifting/EVIDENCE.md) · [模型定义](NativeDrifting/MODEL.md) |
| DriftingforQuantum · 经典方法与前期探索 | 经典漂移在量子任务上何时有效，重叠估计与物理读出有哪些边界？ | [项目入口](DriftingforQuantum/README.md) · [研究历史](DriftingforQuantum/research/HISTORY.md) |

两条线各自有工作卡和检查点。原始实验记录按签名保存在产生它们的项目中。另有[布洛赫球漂移投影示意](output/visualizations/bloch-drift-projection.html)。

## Git 维护

两条研究线共用根目录的 `main` 分支。每次实验形成结论时，把代码、协议、工作卡、账本、支撑结论的收据或汇总表，以及正文引用的图表和报告放进同一次提交。原生路线保留逐单元收据和签名所需的离线输入。Git 按原始字节保存文件，以便换机器后仍能核验签名。

经典路线的 `conditional-*`、`mechanism-*`、`tail-*` 和 `unravel-*` 实验保留各签名目录顶层的协议、结果表和报告。实例子目录中的训练轨迹、模型权重和采样中间数据，以及 `copy-stage1-*` 的压缩测量记录留在本机。若要从中间状态续跑这些旧实验，迁移时需另行复制对应目录。具体规则见 [.gitignore](.gitignore)。

四基准核验直接使用仓库中的离线输入。若需从 QASM 重建 VQE 输入，将[上游数据集](https://github.com/Qulacs-Osaka/VQE-generated-dataset)检出到 `NativeDrifting/runs/NATIVE-005/sources/vqe-upstream/`，使用 [provenance.json](NativeDrifting/runs/NATIVE-005/sources/provenance.json) 中的 `vqe_revision`。

日常在项目根目录运行 `git status --short` 查看变化，用 `git add -- <路径>` 选择相关文件，运行 `git diff --cached --stat` 核对范围，再用 `git commit` 和 `git push` 同步。新实验产生大量文件时，先按用途更新忽略规则。
