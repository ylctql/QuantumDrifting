# NativeDrifting · 量子原生漂移模型

**[按主题查找实验](实验文档/README.md)** · [证据表](EVIDENCE.md) · [研究时间线](research/HISTORY.md)

默认生成器采用**直接测量重叠差**。在冻结查询下，分别从目标源和模型参考源筛选锚点，测带符号的切向分量并更新学生的制备电路。推理时抽一个潜标签即可一次制备量子态。当前实现是有限副本模拟器。[模型与线路](MODEL.md) · [四基准确认报告](results/NATIVE-005/four-benchmarks.pdf)

可重放无序多体态实验中，物理拟合在 24 个条件下的平均教师调用数均最低。复杂无序任务上，QDM 通过率为 10.58%，稠密 OT 为 27.80%，物理拟合为 99.70%。[实验报告](results/NATIVE-013/disorder-results.pdf) · [六种方法的学习曲线与逐条件图集](results/NATIVE-013/learning-curves.pdf)

共享随机线路的七法开发比较中，262,144 次总测量时指数核 MMD 平均误差 0.25098，QDM 0.25381。六类任务双方各领先三类，未达到预设的胜出条件。QDM 在连续相位和四比特连续 Ising 上最低。旧 OT 从中途同时降低学习率并加入学生自匹配后，终点误差降低 19%。[七法总表](results/NATIVE-024/scores.png) · [完整报告](results/NATIVE-024/results.pdf) · [测量线路](results/NATIVE-024/circuit.pdf)

此前 020 的旧配置中，OT 在低预算下平均误差更低，约 13 万次时两法接近，从 196,608 次至最高档，QDM 在各档的平均误差均更低。024 对齐调参后，最低预算下的排序发生变化。原先的交叉位置依赖具体配置。[核心曲线](results/NATIVE-020/curve.png) · [逐档结果与开销](results/NATIVE-020/results.pdf) · [共享线路](results/NATIVE-020/circuit.pdf)

共享 QDM 的测量标度实验中，首轮开销落在理论范围内。固定误差 0.10 时，7 比特只有 8/24 组达标，10、12 比特却全部达标。事后发现换成另一位教师也能在大尺寸通过评分，达标总成本的增长规律仍未确定。[核心图](results/NATIVE-023/scaling.png) · [成本与预测](results/NATIVE-023/forecast.png) · [完整报告](results/NATIVE-023/results.pdf) · [测量线路](results/NATIVE-023/circuit.pdf)

对同一两层 Ising 任务，后续按比特数比较时推荐以同尺寸错配教师的平均差异为单位。新评分 T 在 432 对新教师上保留 431 组正确复本，完全错配时无一通过。此分数衡量相对分布差异，固定物理误差需另验。[核心图](results/NATIVE-025/metric.png) · [推导和用法](实验文档/测量标度与评分校准/校准分数T的推导与适用范围.md) · [报告](results/NATIVE-025/results.pdf)

## 训练默认模型

在本目录运行下列示例，可用大圆开发源训练并保存生成器。需要 NumPy 和 SciPy。

~~~powershell
python -B -X utf8 model.py --task circle --seed 0 --output circle-generator.npz
~~~

自有可重放纯态源可通过 `--input states.npy` 替换 `--task circle`，每行为一个归一化态矢。Python 调用 `from model import fit`，执行 `g = fit(states, seed=0)` 后用 `g.prepare(z)` 按标签制备，或用 `g.sample(count, rng)` 抽样。保存文件的 `unitaries[z, :, 0]` 是该标签的输出态，`paid` 为入选更新的资源账，`executed` 另含跨预算批次。每次训练使用新的输出文件名。

## 给定候选态时训练比例

训练前已有一组候选纯态时，可用 `fit(states, support=candidates, seed=0)` 固定这些态，只估计各分支出现的概率。命令行通过 `--support candidates.npy` 传入，每行一个候选态。此模式默认共用 96,000 份目标与模型副本的预算，可用 `--copy-budget` 设置。两种模型均可用 `Generator.load(path)` 载入并直接抽样，`g.probabilities` 给出各分支的概率。[位置与概率的主要结果](results/NATIVE-007/position-and-mass.pdf) · [训练与推理线路](results/NATIVE-007/training-and-inference.pdf)

## 研究入口

- **NATIVE-022 · [每门两个参数的固定噪声投影](results/NATIVE-022/results.pdf)**。160 条新训练已核验。高预算下 P 在六类中两类优于 H，总体误差高 0.00744，保留 H。低预算下只改变更新尺度的 T 在十项上均优于 S。[两档成绩表](results/NATIVE-022/scores.png) · [线路图](results/NATIVE-022/circuit.pdf) · [预登记卡](实验文档/重复编码与参数效率/双参数门的三路噪声固定投影.md) · [运行入口](research/reupload_projection.py)

- **NATIVE-021 · [A、D、S、H、R 和短 H 分别做了什么](MODEL.md#native-021-的五种方案)**。A 和 D 的每个门都能混合三路输入，S 和 H 的每个门只取一路，R 每层额外加入 Y 旋转。短 H 是 H 提前停下的记录。120 条新增训练已核验。两档平均误差均以 D 最低，H 用 A4 一半的参数，高预算误差比 A4 高 0.0094。减少共有门更新能否解释 R 与 A 一半以上的差距仍未决。[六页报告（第 2 页为方案说明）](results/NATIVE-021/results.pdf) · [十项结果表](results/NATIVE-021/scores.png) · [线路图](results/NATIVE-021/circuit.pdf) · [预登记卡](实验文档/重复编码与参数效率/重复编码中输入维数与更新次数的影响.md)

- 重复编码与方案 A 的跨任务初筛覆盖六族十项随机过程。对齐 A4 实际读数后，六族等权误差为 0.3296，A4 为 0.2927。[研究规划](实验文档/重复编码与参数效率/重复编码的通用线路设计与跨任务初筛.md) · [五页报告](results/NATIVE-019/cross-benchmark.pdf) · [通用线路图](results/NATIVE-019/graph-circuit.pdf) · [模型](experiments/graph_reupload.py)

- C2 双比特 Ising 结构诊断。原编码下非局部指标 J 的跨度最多约 0.0612。让首个奇偶旋转随输入变化能放宽这一限制，相同读数下未改善训练误差。保留原双比特默认实现。[六页报告](results/NATIVE-018/c2-structure.pdf) · [矢量线路图](results/NATIVE-018/c2-circuit.svg) · [推导和复核](实验文档/C2线路结构与实现/C2非局部上界与斜率独立性推导.md) · [构建脚本](results/NATIVE-018/build_report.py)

- C2 随机过程生成器的[固定 CX 实现](c2_hardware.py)支持训练、原参数重放和 Qiskit 线路导出。双比特默认用 2 个固定 CX，所有角度都绑定在单比特门上。[等价推导、线路及用法](实验文档/C2线路结构与实现/固定CX的等价推导与线路导出.md) · [OpenQASM 示例](research/notes/NATIVE-017-example.qasm)

- 线路蒸馏现有单幺正和可重放线路系综两个对照。8 个开发教师、72 次训练已经核验，下一卡独立调参与验证已就绪。在本目录运行 `python -B -X utf8 research/distillation_compare.py run`，可按条件续跑。[已有工作与强基线](实验文档/量子线路蒸馏/量子线路蒸馏的文献与公平基线.md) · [开发预检](实验文档/量子线路蒸馏/浅线路蒸馏的开发预检与预算核对.md) · [独立验证方案](实验文档/量子线路蒸馏/线路蒸馏的独立调参与开发验证.md)

- 三项外部基准的 347 个独立确认实例已完成。六比特三簇、双比特相位环上，联合更新相对只移动的平均收益小于 0.01。四自旋 XXZ 上观察到改善，幅度是否超过 0.01 仍未决。运行 `python -B -X utf8 research/run_external_benchmarks.py` 可复核收据并重建报告。[正式结果表](results/NATIVE-007/结果.md) · [协议](实验文档/分支位置与概率学习/三簇、相位环与XXZ的分支概率验证.md) · [报告与线路图](results/NATIVE-007/)
- [生成比例与量子态位置的四项确认实验](results/NATIVE-006/branch-mass-results.pdf)比较只移动、只调比例及两者都调。已知双态位置时只调比例更准；公开 XX/ZZ 噪声上的额外收益低于预设门槛。
- 阅读[已有结果与证据](EVIDENCE.md)，了解哪些结论可用于新模型，哪些只适用于经典训练。
- 阅读[模型定义和数据访问](MODEL.md)，区分精确场、期望量子通道、有限副本实现和推理接口。
- 进入本目录运行下面两行，恢复工作卡并检查账本。需要 Python 3.9+；数值实验另需 NumPy。

~~~powershell
python -B -X utf8 research/loop.py resume
python -B -X utf8 research/loop.py check
~~~

新聊天可以直接说 **“在 NativeDrifting 读 AGENTS.md，恢复当前工作卡，在卡内预算内推进到下一个能判断结果的节点，并保存交接。”** 卡、判据和逐轮决策均保存在本地。[研究流程](research/README.md) · [经典任务项目](../DriftingforQuantum/README.md)
