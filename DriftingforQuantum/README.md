# DriftingforQuantum · 经典漂移解决量子任务

本目录保留经典漂移、量子任务、前期重叠测量探索及相应原始实验记录。量子原生模型已在相邻的 [NativeDrifting](../NativeDrifting/README.md) 独立接续。[两条线的结果与证据](../NativeDrifting/EVIDENCE.md) · [本项目按阶段整理的历史](research/HISTORY.md)

**当前交接。** ISING-002 的 16 个正式哈密顿量均已产出偏重和均衡两种条件收据；各条件均为 16/16 通过预设判据。正式结果支持预配准后漂移仍可使峰间质量越过双支空间上限。吸引和排斥的归因留待单独开卡。BELL-003 旁支有部分归因收据，未见最终报告。若要复核，先读已有记录。[正式结果](ensembles/results/ising-span-707fc956bec6/report.md) · [归因作业设计](research/notes/BELL-003-run.md)

从本目录运行下面的命令可查看本线状态。

~~~powershell
python -B -X utf8 research/loop.py resume
python -B -X utf8 research/loop.py check
~~~

**更名后的复现路径。** 旧记录中的 `NotDecided/quantum_drifting/` 映射到本目录，其余相对路径相同。旧结果 JSON 中的 archive 字段记录当时的位置。11 月 30 日[总览稿](overview/项目总览稿.md)和[随数据发布的 PDF](output/pdf/量子漂移项目总览.pdf)属于当时的归档版。BELL-004 的设计原文参与预检签名；其中历史启动行在当前布局可写成下面这样。其已完成的预检与停止理由见[预检报告](research/notes/BELL-004-preflight-results.md)。

~~~powershell
python -B -X utf8 -u ensembles/bell_motion_anchors.py all
~~~

其余常用目录为 `results/`（比特串）、`attraction/`（逐样本吸排与迁移）、`ensembles/`（系综、重叠、Bell 与 Ising）和 `pulse_screen/`（门脉冲筛选）。[续研流程](research/README.md)
