# 距离负指数核与对数比漂移

对于纯态投影 \(X=|x\rangle\langle x|\)，沿用吸引–排斥基线的特征
\(\Phi(X)=(X,\sqrt{0.15/L}\,m(X))\)。向量 \(m\) 是原来的 \(L\) 个 Pauli 期望。特征距离 \(D(X,Y)=\|\Phi(X)-\Phi(Y)\|_2\) 同时包含投影矩阵的 Hilbert–Schmidt 距离和观测量的欧氏距离。它对全局相位不敏感。由于特征含完整投影，它在纯态射影空间上是单射。

将带宽写成 \(b=\tau s>0\)，其中 \(s\) 是同一批次内冻结的公共距离尺度。定义
\[
k(X,Y)=e^{-D(X,Y)/b},\quad
h_R(X)=\int k(X,Y)dR_\epsilon(Y),\quad
V(X)=\nabla_{\rm FS}\log[h_P(X)/h_Q(X)] .
\]
这里 \(R_\epsilon=(1-\epsilon)R+\epsilon H\)，\(H\) 是 Haar 概率分布，实验取 \(\epsilon=0.08\)。训练以同一组独立 Haar 探针估计两边的公共项。对同一点的距离尖点取零次梯度。

**总体零点。** 对任何在求空间梯度时固定的公共 \(b>0\)，均有
\[
\mathbb E_{Q_\epsilon}\|V(X)\|^2=0\quad\Longleftrightarrow\quad P=Q.
\]
理由如下。核在紧的纯态空间上正且 Lipschitz，所以对数核均值也 Lipschitz。若平均平方漂移为零，它的对数比的弱梯度 Haar 几乎处处为零。连通性推出 \(h_P=c\,h_Q\)。令 \(\nu=\Phi_\#(P_\epsilon-cQ_\epsilon)\)。将核均值的等式对这个有符号测度积分，即得其平方核范数为零。欧氏径向 Laplace 核的傅里叶谱在所有频率上严格为正，因此可区分有限有符号测度，故 \(\nu=0\)。由特征单射及概率总质量得 \(c=1\) 和 \(P=Q\)。反方向由相同核均值及一致的次梯度约定直接得到。这一论证不要求附加的 Pauli 特征具有酉不变性。

**优化上的差别。** 在欧氏特征坐标下，对 Laplace 核求导时，来自锚点 \(y\) 的项与 \(k(x,y)(y-x)/\|y-x\|\) 成正比，再将其拉回纯态切空间。原吸引–排斥模型用核加权的位移，另有行列归一化。即使采用同一个距离核，两个更新方向也可以不同。训练用有限批次，神经网络梯度为零不构成总体匹配证据。

**形状对照。** 同温度下，平方距离对照使用 \(\exp[-(D/s)^2/(2\tau)]\)。在典型距离 \(D=s\) 处，两种核的对数对于 \(D\) 的斜率相等。其余特征、距离标定、探针、训练数据、初始化、学习率、步数与评分均配对。纯态步长单独记录，以区分换核和缩短更新距离的作用。

核对有限有符号测度的可辨识性可见 [Sriperumbudur 等的核嵌入结果](https://www.jmlr.org/papers/volume12/sriperumbudur11a/sriperumbudur11a.pdf)。非高斯核的漂移方向可参见 [Kernel-Gradient Drifting Models](https://arxiv.org/html/2605.10727)。
