# 固定CX的等价推导与线路导出

[C2线路结构与实现](../README.md#c2线路结构与实现) · [NATIVE-017 主文档](C2固定CX分解与门级等价性.md)

[新入口](../../c2_hardware.py)用固定 CX 和可调单比特门执行 C2。双比特默认 compact，保留原完整参数化的 12 个训练量，也能载入精简版。已知相位族仍可用单比特两参数线路。旧模拟器和 016 验证入口不变。

## 两种门表

| 双比特学生执行一次 | 固定 CX | 单比特旋转 | 完整版训练参数 | 逻辑移位位置 |
|---|---:|---:|---:|---:|
| compact，合并中间三段 | 2 | 16 | 12 | 10 |
| direct，逐个分解 ZZ | 4 | 14 | 12 | 10 |

数字均按门表计，未路由、未合并相邻单比特门。compact 通过固定公式重算六个单比特角，没有增加可训练权重。若更看重角度绑定简单、希望每个原 ZZ 角直接对应一个单比特旋转，使用 direct。两种门表都对每个样本实现相同的理想过程。硬件若支持可调原生 ZZ，应比较目标设备编译后的纠缠门数、时长和误差。[IBM 原生分数门说明](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/fractional-gates)

默认排布从左至右执行，两个 CX 始终为逻辑位 0 控制、逻辑位 1 为目标。为与项目矩阵的张量积顺序一致，导出 Qiskit 时分别使用 q[1] 和 q[0]。

~~~text
0 ─ Z(κu₀) ─ X(a₀) ─ Z(b₀) ─ Y(r₀) ─ ● ─ X(p) ─ ● ─ Y(l₀) ─ X(c₀) ─ Z(d₀+s₀u₀)
1 ─ Z(κu₁) ─ X(a₁) ─ Z(b₁) ─ Y(r₁) ─ ⊕ ─ Z(q) ─ ⊕ ─ Y(l₁) ─ X(c₁) ─ Z(d₁+s₁u₁)
~~~

X、Y、Z 表示旋转。上图中的 r、l、p、q 均由原参数和本次噪声决定。

## 为什么等价

令 C 为 CX，\(x_i=\kappa u_i\)，g、h 是按执行顺序排列的两个原 ZZ 角。由 \(C(I\otimes Z)C=Z\otimes Z\) 可得直接分解 \(R_{ZZ}(g)=C(I\otimes R_Z(g))C\)。[标准 ZZ 分解](https://docs.pennylane.ai/en/stable/code/api/pennylane.IsingZZ.html)

紧凑分解利用本线路的结构。记 \(Y(x)=R_Y(x_0)\otimes R_Y(x_1)\)，中间段为

\[
 M=R_{ZZ}(h)Y(x)R_{ZZ}(g).
\]

用 \(R_X(\pi/2)^{\otimes 2}\) 作共轭，Y 变成 Z，ZZ 变成 YY。YY 在偶子空间 \((00,11)\) 表示为 −X，在奇子空间 \((01,10)\) 表示为 X。因此分别计算

\[
 V_e=R_X(-h)R_Z(x_0+x_1)R_X(-g),\qquad
 V_o=R_X(h)R_Z(x_0-x_1)R_X(g).
\]

各写为 \(V_j=R_Z(L_j)R_X(T_j)R_Z(R_j)\)。设 \(a=\arg V_{00}, b=\arg(iV_{01})\)，可取
\(L=-a-b,\ T=2\operatorname{atan2}(|V_{01}|,|V_{00}|), R=-a+b\)。
若有元素为零，可任取该元素的相位。这一分解保留两个子块各自的符号。

取 \(l=((L_e+L_o)/2,(L_e-L_o)/2)\)，r 同理取 R 的半和与半差，\(p=(T_o+T_e)/2,\ q=(T_o-T_e)/2\)。利用 \(C(X\otimes I)C=X\otimes X\)，得到

\[
 \boxed{M=Y(l)\ C[R_X(p)\otimes R_Z(q)]C\ Y(r)}.
\]

上式是对完整中段的恒等变换，只适用于此处的双比特结构。单独把原来的 g、h 设成常数会缩小原参数族。有关一般双比特综合可参见 [Vidal 与 Dawson](https://arxiv.org/abs/quant-ph/0307177)。

## 训练与调用

训练时对原逻辑角做 ±π/2 移位，再重新计算全部受影响的单比特角。不要分别对六个编译角做独立优化。末端偏置 d 和斜率 s 继续共用一次物理移位所得的逐样本梯度。新入口的 train 使用有限读数模拟器。circuit、template 和 bindings 可导出固定线路，未提交硬件作业。

在 NativeDrifting 根目录运行下列 Python 片段。训练及矩阵模拟用 NumPy 和 SciPy，导出和独立核验另用 Qiskit。

~~~python
from c2_hardware import C2

model = C2.from_receipt("runs/NATIVE-016/8acd6560772ab79f/c5-t000-r0-full.json")
u = [0.2, -0.4]
qc = model.circuit(u)
query_inverse = model.circuit(u, inverse=True)
positive = model.circuit(u, position=model.groups.index(("g0",)), sign=1)
template = model.template()
angles = model.bindings([u, [-0.1, 0.7]])
assert template.assign_parameters(angles[0]) == qc
~~~

[已绑定的 OpenQASM 3 示例](../../research/notes/NATIVE-017-example.qasm)对应上述第一条线路，无测量。使用 C2.from_receipt 的 mode="direct" 可选择四 CX 版本。train 的参数沿用 016，另接受 mode，返回值可以序列化为 JSON 后用 C2.from_training 恢复。以原 016 的样本和调用账为条件，完整臂的学生逻辑 CX 从 48,787,196 变为 24,393,598。计入教师与 Bell 的逻辑 CX，总计从 164,016,908 变为 139,623,310，约降 14.87%。此为重算，未对真机时长、噪声或训练分数作测量。

## 核验边界

[核验协议](C2固定CX分解与门级等价性.md)在旧 96 个模型上对照两种实现，另测退化角和 8 次协议外短训练。正向矩阵最大逐元差为 1.01×10⁻¹⁵，23,040 个移位矩阵的最大差为 8.05×10⁻¹⁶，Bell 参数移位梯度最大差为 6.67×10⁻¹⁶。独立 Qiskit 矩阵最大差为 6.69×10⁻¹⁶。一次核验的短训练共 65,536 次模拟读数。可用 python -B -X utf8 research/run.py NATIVE-017 --verify 核对收据，改为 --replay 会重做核验。[签名收据](../../runs/NATIVE-017/d8be26d3c65e1f16/cell-fixed-cx.json)
