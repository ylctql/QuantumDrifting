# NativeDrifting · 量子原生漂移模型

默认生成器采用**直接测量重叠差**。在冻结查询下，分别从目标源和模型参考源筛选锚点，测带符号的切向分量并更新学生的制备电路。推理时抽一个潜标签即可一次制备量子态。当前实现是有限副本模拟器。[模型与线路](MODEL.md) · [四基准确认报告](results/NATIVE-005/four-benchmarks.pdf)

## 训练默认模型

在本目录运行下列示例，可用大圆开发源训练并保存生成器。需要 NumPy 和 SciPy。

~~~powershell
python -B -X utf8 model.py --task circle --seed 0 --output circle-generator.npz
~~~

自有可重放纯态源可通过 `--input states.npy` 替换 `--task circle`，每行为一个归一化态矢。Python 调用 `from model import fit`，执行 `g = fit(states, seed=0)` 后用 `g.prepare(z)` 按标签制备，或用 `g.sample(count, rng)` 抽样。保存文件的 `unitaries[z, :, 0]` 是该标签的输出态，`paid` 为入选更新的资源账，`executed` 另含跨预算批次。每次训练使用新的输出文件名。

## 研究入口

- 阅读[已有结果与证据](EVIDENCE.md)，了解哪些结论可用于新模型，哪些只适用于经典训练。
- 阅读[模型定义和数据访问](MODEL.md)，区分精确场、期望量子通道、有限副本实现和推理接口。
- 进入本目录运行下面两行，恢复工作卡并检查账本。需要 Python 3.9+；数值实验另需 NumPy。

~~~powershell
python -B -X utf8 research/loop.py resume
python -B -X utf8 research/loop.py check
~~~

新聊天可以直接说 **“在 NativeDrifting 读 AGENTS.md，恢复当前工作卡，在卡内预算内推进到下一个能判断结果的节点，并保存交接。”** 卡、判据和逐轮决策均保存在本地。[研究流程](research/README.md) · [经典任务项目](../DriftingforQuantum/README.md)
