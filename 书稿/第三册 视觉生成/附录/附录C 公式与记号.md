# 附录 C 公式与记号

## 常用记号

| 记号 | 含义 |
| --- | --- |
| \(x_0,z_0\) | 干净图像或归一化latent |
| \(x_t,z_t\) | 对应时间的随机状态 |
| \(\epsilon,\xi\) | 高斯噪声，具体用途由公式定义 |
| \(a_t,b_t\) | 信号与噪声系数 |
| \(\beta_t\) | DDPM前向一步噪声方差 |
| \(\alpha_t,\bar\alpha_t\) | \(1-\beta_t\)及其累乘 |
| \(c,C\) | 条件及其编码特征 |
| \(M,V\) | 未知与可见位置集合；编辑掩码按第11章另作约定 |
| \(\operatorname{sg}\) | 停止梯度 |
| NFE | 网络或向量场求值次数，比较时明确条件分支计数方式 |

## 预测换算

对 \(x_t=a_tx_0+b_t\epsilon\)，有

\[
\widehat x_0=(x_t-b_t\widehat\epsilon)/a_t.
\]

当 \(a_t^2+b_t^2=1\)，且 \(v=a_t\epsilon-b_tx_0\) 时，

\[
\widehat x_0=a_tx_t-b_t\widehat v,\qquad
\widehat\epsilon=b_tx_t+a_t\widehat v.
\]

该换算在第4章说明，不能直接用于任意流路径的速度。包含除法的端点需要采用模型约定的极限或特殊处理。

## 章节入口

概率与VAE见第1、3章；DDPM后验与权重见第4章；分数见第8章、Flow Matching见第9章；CFG见第7章；离散后验见第15章；平均速度、一致性与分布梯度见第29—31章。
