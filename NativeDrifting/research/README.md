# 用 Codex 和文件系统做研究

这个项目以卡为研究单位，以实验单元为恢复单位。交接工具是从经典项目移植的 Python 标准库程序。新聊天只需读最新一条检查点和当前卡。跨实验比较再查[历史](HISTORY.md)与[已有结果](../EVIDENCE.md)。

| 想知道什么 | 去哪里 |
|---|---|
| 当前主问题、决定和下一步 | `python -B -X utf8 research/loop.py resume`；或打开 `ledger/` 编号最大的 JSON |
| 哪个预测会失败、该用多少预算 | `cards/<卡号>.md`；登记后正文按 SHA-256 封存 |
| 怎么运行，数据是否独立 | `protocols/<卡号>.json`，保存 split、入口、依赖文件、种子/单元、阈值与单元超时 |
| 哪些单元已结束，是否可复现 | `runs/<卡号>/<签名>/` 下的 manifest、逐单元收据及 summary |
| 为什么继续、停止或换线 | `python -B -X utf8 research/loop.py log --limit 5`；关闭的结果写进[历史](HISTORY.md)，备选放[候选方向](IDEAS.md) |

## 从假设到下一张卡

1. **恢复。** 运行 `resume`。若是 running，先对照运行目录、进程和收据；没有活跃进程时再用同一命令续跑。若是 closed 类状态，先读 outcome，再决定是否打开下一张卡。
2. **登记。** 复制[卡模板](cards/TEMPLATE.md)，写出可证伪的预言、同信息基线、训练与评分数据权限、预定阈值和预算。结论用同一独立源内的配对比较。登记新的假设或修改阈值时另开卡。开发与确认分别登记，独立确认在选择完成后运行。
3. **执行。** 在项目根启动 `python -B -X utf8 research/run.py NATIVE-001` 可复现第一卡。新的实验入口从 stdin 读 settings 和 cell，向 stdout 输出一个含 metrics 的 JSON，诊断可写 stderr；协议列出所有会影响结果的本地依赖和软件包。运行器用它们、工作卡、入口和自身的摘要计算签名。每单元单独进程、按超时终止，失败单元保留给下一次重试。成功与未达科学阈值的单元都会留收据。长作业拆为可恢复的小单元，另行执行卡上的总资源上限。
4. **核验。** `python -B -X utf8 research/run.py NATIVE-001 --verify` 逐个检查签名、摘要、指标和汇总。加 `--replay` 会重新计算并与已存结果逐项比对，适用于锁定种子和同一数值环境。确认集协议设 split 为 confirm，执行须显式加 `--confirm`。解读结果时区分解析、开发、独立确认及实机证据。
5. **结案或续研。** 用下面的草稿机制保存。通过门槛才推进相应结论；失败、信息不足和预算耗尽均可结案。每次收束后再运行 `check` 和 `resume`。报告引用签名目录，保留负结果与成本。

~~~powershell
python -B -X utf8 research/loop.py draft checkpoint research/handoff-local.json
~~~

由 Codex 编辑草稿的 summary、why、next 和 1–4 个本地证据路径，再运行下列命令。下一次用新的草稿名。保存采用连续编号和原子发布；过期草稿会被拒绝，重读最新交接后合并仍有效的信息。

~~~powershell
python -B -X utf8 research/loop.py save research/handoff-local.json
python -B -X utf8 research/loop.py check
~~~

普通检查点可置 ready、running、blocked。结案用 `draft close`，选 supported、unsupported、inconclusive、stopped 或 completed；同一主问题下用 `draft open` 开新卡，改变主问题才用 `draft pivot`。Codex 在当前聊天内执行循环，结束时文件保留进展。

## 主要结果归档

每轮主要对照实验使用 `results/<卡号>/` 独立归档。该目录保存总结 PDF、可单独使用的矢量线路图和预览图、从正式汇总重建这些文件的脚本。对应的协议、数据划分、原始收据与机器汇总继续由各自的签名目录管理。

1. **核验来源。** 运行该卡的 verify 入口，检查程序和数据签名、正式单元计数、逐条收据及重算汇总。记录卡号、split、签名与汇总路径。开发估时、确认任务、额外机制对照分别计数。
2. **固定主要比较。** 从封存协议提取学习对象、源的重放权限、基线、共享初值、样本划分、训练及评分预算、学习率、带宽、批次、主指标方向、实用门槛与区间方法。报告写清哪些是模拟测量、哪些用态矢真值评分或在设备实测。
3. **把实现画成线路。** 对照实际训练分支，标清输入寄存器、测量基、随机选源、后选择与拒绝、读数到经典更新的因子，以及推理时如何制备输出。报告和单独导出图共用同一份绘图代码。
4. **从正式汇总生成结果表。** 按任务展示所有受比方法、配对数、初始参照和主要预算。按未舍入数值、指标方向和列出的比较范围自动加黑最优项，精确并列时共同加黑；初始值、真值、置信区间单独标识。同步列出配对区间及门槛判断、达标分母与未达标处理、实际逻辑资源和有物理意义的诊断。正文说明未决结果及适用边界。
5. **发布与复核。** 重建 PDF 后逐页渲染，检查表头、粗体、中文字体、线路门标和分页；抽取 PDF 文字，与机器汇总核对关键数字。在项目 README、证据表和研究历史挂上归档链接。若结论改变默认模型，再核对模型入口和说明，并用正常训练、保存、推理路径作复验。

本轮可从 NativeDrifting 根运行以下两行。第一行使用实验原有的 Python、NumPy 和 SciPy 环境；第二行使用带 ReportLab 的 Python，系统需提供 Poppler 的 `pdftoppm` 与 Windows 等线字体。

~~~powershell
python -B -X utf8 research/four_benchmarks.py verify
python -B -X utf8 results/NATIVE-005/build_report.py
~~~

[本轮总结 PDF](../results/NATIVE-005/four-benchmarks.pdf) · [线路图](../results/NATIVE-005/direct-readout.pdf) · [报告与线路构建代码](../results/NATIVE-005/build_report.py)
