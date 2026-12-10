# 多尺度纯态漂移的零点

设 \(X,Y\) 是 \(d\) 维空间中的秩一纯态投影，\(P,Q\) 是纯态系综，\(H\) 是射影空间上的 Haar 均匀概率测度。实验取 \(d=256\)，用无迹 Pauli 观测量 \(O_j\) 构成特征 \(m_j(X)=\operatorname{Tr}(O_jX)\)，共有 \(L\) 项。

对每个正尺度 \(g_s\) 使用核

\[
k_s(X,Y)=e^{g_s(\operatorname{Tr}(XY)-1)}
+\alpha\left(1+\frac1L\sum_j m_j(X)m_j(Y)\right).
\]

令 \(c_s=\int k_s(X,Y)dH(X)\)。这个数与 \(Y\) 无关，因为保真度项是酉不变的，且无迹观测量在 Haar 分布上的均值为零。代码用 \(c_s=e^{-g_s}{}_1F_1(1;d;g_s)+\alpha\) 计算它。

训练中的三个 \(g_s\) 分别为原中心值的 \(1/4,1,4\) 倍。对 \(R=P,Q\)，令 \(R_\epsilon=(1-\epsilon)R+\epsilon H\)，其中 \(\epsilon=0.08\)，并记

\[
h_{R,s}(X)=\int k_s(X,Y)/c_s\,dR_\epsilon(Y).
\]

先算各尺度的 \(v_s=\nabla_{\mathrm{FS}}\log(h_{P,s}/h_{Q,s})\)。给其分配权重 \(a_s\propto(0.05^2+\mathbb E_{Q_\epsilon}\|v_s\|^2)^{-1/2}\)，归一化使权重之和为一。小批训练以查询点的样本均值估计这个期望。每一步的所有查询点共用同一组正权重，计算空间梯度时冻结权重。最终单个漂移为

\[
h_R=\sum_s a_s h_{R,s},\qquad V=\nabla_{\mathrm{FS}}\log(h_P/h_Q).
\]

**命题**　对总体分布，\(\mathbb E_{X\sim Q_\epsilon}\|V(X)\|^2=0\iff P=Q\)。

当 \(P=Q\) 时，两边的核均值相等。反过来，\(Q_\epsilon\) 有全支撑，\(V\) 连续，因此平均平方范数为零推出 \(V\) 处处为零。射影空间连通且 \(h_P,h_Q>0\)，所以二者成常数比例。两者对 \(H\) 的积分都为一，故 \(h_P=h_Q\)。

令 \(K=\sum_s a_sk_s/c_s\)。对这对固定的系综，权重在空间上是常数。由于 \(\|X-Y\|_{\mathrm{HS}}^2=2(1-\operatorname{Tr}(XY))\)，每个指数项是投影空间上能区分概率分布的高斯核。局部特征项是正半定核，所有高斯项的系数均为正。对有符号测度 \(P_\epsilon-Q_\epsilon\) 计算 \(K\) 的平方核距离，所得为各核平方距离的非负加权和。上一步的核均值相同使这个和为零，因此高斯核距离也为零，推出 \(P_\epsilon=Q_\epsilon\)。两边扣除共同的 \(\epsilon H\) 后得到 \(P=Q\)。

这个结论描述总体场。有限测量、有限批次以及生成器梯度为零，都不能单独证明两个真实系综已经相同。实验借鉴吸引–排斥模型对各尺度分别平衡强度的做法，在构造共同正核后再取一次对数比梯度。

关于射影空间上高斯核的可辨识性，见[纯态系综分布指标的命题 21](https://arxiv.org/html/2605.03573)。关于核梯度漂移，见[Kernel-Gradient Drifting Models](https://arxiv.org/html/2605.10727)。多温度训练的出处见[原论文附录 A.6](https://arxiv.org/html/2602.04770)。
