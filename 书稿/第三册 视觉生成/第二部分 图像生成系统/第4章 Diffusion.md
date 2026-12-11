# 第 4 章 Diffusion

给一张图不断加入高斯噪声，细节会逐渐被淹没，图像最终接近随机噪声。扩散模型学习逐步去噪的规则，生成时从随机噪声出发，在不同噪声水平上反复预测和更新，逐步形成图像。

DDPM把这一想法写成了可训练的概率模型。训练时，原图和加噪规则提供噪声预测的监督；生成时，网络的预测被转换成反向更新。训练只需随机选择一个时间步做一次预测，生成则沿着时间步序列多次调用同一个网络。

## 4.1 前向加噪

将干净图像记为 \(x_0\)，前向链中的中间状态记为 \(x_1,\ldots,x_T\)。每一步定义为

\[
q(x_t\mid x_{t-1})=
\mathcal N\!\left(\sqrt{1-\beta_t}\,x_{t-1},\beta_tI\right),
\qquad 0<\beta_t<1.
\]

\(\beta_t\) 是这一步新增噪声的方差。采样写成

\[
x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t,
\qquad\epsilon_t\sim\mathcal N(0,I).
\]

信号在衰减，噪声在增加。如果只把噪声加到原图上、始终保留原图系数为1，就会得到另一种加噪过程。这里选择的缩放使信号与噪声的相对关系便于计算，并具有保持标准高斯分布的性质。

定义

\[
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s,
\qquad\bar\alpha_0=1.
\]

展开两步可以得到

\[
x_t=\sqrt{\alpha_t\alpha_{t-1}}x_{t-2}
+\sqrt{\alpha_t\beta_{t-1}}\epsilon_{t-1}
+\sqrt{\beta_t}\epsilon_t.
\]

两项噪声相互独立，其方差相加：

\[
\alpha_t\beta_{t-1}+\beta_t
=\alpha_t(1-\alpha_{t-1})+(1-\alpha_t)
=1-\alpha_t\alpha_{t-1}.
\]

继续展开便得到任意时间的条件边缘分布：

\[
q(x_t\mid x_0)=
\mathcal N\!\left(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I\right).
\]

因此无需逐步执行前向链，可以直接计算

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,
\qquad\epsilon\sim\mathcal N(0,I).
\]

这里的 \(\epsilon\) 表示多步噪声合并后的等效扰动。它无需等于某一次递推中抽到的噪声，只需具有推导所得的分布。

给定 \(x_0\) 时，原图是固定信号，条件分布是高斯；把不同原图混合后，\(x_t\) 的整体分布通常仍然不是单个高斯。随着 \(\bar\alpha_t\) 趋近零，信号系数逐渐消失，终端分布才接近标准高斯。这一性质来自信号衰减与高斯扰动，不需要借助中心极限定理解释。

## 4.2 Noise Schedule

Noise schedule指预先设定的噪声强度变化规则。在本章的DDPM中，它具体就是一组 \(\beta_1,\ldots,\beta_T\)：第 \(t\) 个数 \(\beta_t\) 规定这一步新增噪声的方差。选定这组数后，\(\alpha_t\) 与 \(\bar\alpha_t\) 也随之确定，因此每一步保留多少原图信号、累计混入多少噪声，都可以算出来。

记 \(a_t=\sqrt{\bar\alpha_t}\)、\(b_t=\sqrt{1-\bar\alpha_t}\)，则 \(a_t^2+b_t^2=1\)。若图像各维的尺度已经适当归一化，信噪比可用

\[
\mathrm{SNR}(t)=\frac{a_t^2}{b_t^2}
=\frac{\bar\alpha_t}{1-\bar\alpha_t}
\]

描述。低噪声状态保留较多原图信息，高噪声状态中则有更多图像与当前观测相容。网络在不同时间承担的恢复任务因此不同。

线性 noise schedule 让一步方差从 \(\beta_{\min}\) 线性增长到 \(\beta_{\max}\)。即使 \(\beta_t\) 线性变化，累计信号系数 \(\bar\alpha_t\) 也不是线性的，因为它是多个 \(\alpha_t\) 的乘积。

另一种方式是先规定平滑的累计信号曲线，再反推一步方差。余弦 noise schedule 常以归一化时间 \(\tau=t/T\) 定义

\[
F(\tau)=\cos^2\!\left(\frac{\tau+s}{1+s}\frac\pi2\right),
\qquad \bar\alpha(\tau)=\frac{F(\tau)}{F(0)},
\]

再令 \(\beta_t=1-\bar\alpha(t/T)/\bar\alpha((t-1)/T)\)。实际实现通常限制最后几步的方差，避免一步完全抹掉信号；限制后以实际方差累乘得到的系数为准。

图像预处理同样影响真实信噪比。若训练图像按某个范围归一化，换成尺度大得多的输入，却保留相同的 noise schedule，信号与噪声的相对幅度就会变化。第5章进入latent后还要处理相应的表示尺度。

Noise schedule规定每个时间对应的加噪分布；推理时间步序列（inference timesteps）则决定生成时实际在哪些时间调用模型。例如，训练可以定义1000个加噪时间步，DDIM推理只选其中50个；每个选中时间对应的信号与噪声系数，仍从原 noise schedule中读取。第4.10节会说明怎样跨过中间时间步执行更新。

## 4.3 反向分布

从 \(x_T\) 开始生成，需要逐步使用 \(q(x_{t-1}\mid x_t)\)。这个分布隐含了真实数据分布，通常不能直接计算。

DDPM采用可学习高斯模型

\[
p_\theta(x_{t-1}\mid x_t)=
\mathcal N\!\left(\mu_\theta(x_t,t),\sigma_t^2I\right).
\]

当步长足够小并满足适当条件时，局部高斯转移可以近似反向过程。有限步长下，真实反向分布不必严格是单个高斯。网络的作用是学习相应的反向参数。

训练还知道原图 \(x_0\)，于是可以计算

\[
q(x_{t-1}\mid x_t,x_0).
\]

这两个条件分布需要分开。训练后验额外知道原图，推理时的反向模型只读取当前状态和时间。真实反向分布可以形式化为

\[
q(x_{t-1}\mid x_t)=\int
q(x_{t-1}\mid x_t,x_0)q(x_0\mid x_t)\,\mathrm dx_0.
\]

即使每个给定原图的后验是高斯，混合后的分布也可能更复杂。训练网络时，我们利用已知原图构造可计算目标，让网络学习没有原图时应该给出的预测。

## 4.4 高斯后验

根据贝叶斯公式和前向链结构，

\[
q(x_{t-1}\mid x_t,x_0)
\propto q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0).
\]

令 \(y=x_{t-1}\)，对数密度中与 \(y\) 有关的部分为

\[
-\frac{\|x_t-\sqrt{\alpha_t}y\|^2}{2\beta_t}
-\frac{\|y-\sqrt{\bar\alpha_{t-1}}x_0\|^2}
{2(1-\bar\alpha_{t-1})}.
\]

两项都是关于 \(y\) 的二次函数。收集二次项，得到后验精度

\[
\widetilde\beta_t^{-1}
=\frac{\alpha_t}{\beta_t}
+\frac1{1-\bar\alpha_{t-1}},
\]

从而

\[
\widetilde\beta_t=
\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
\]

再收集一次项，乘以后验方差，得到均值

\[
\widetilde\mu_t(x_t,x_0)=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0
+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.
\]

因此训练后验可以解析写成

\[
q(x_{t-1}\mid x_t,x_0)=
\mathcal N(\widetilde\mu_t,\widetilde\beta_tI).
\]

这组公式适用于中间步骤。\(t=1\) 时，给定原图的后验退化到 \(x_0\)，最终重建项要按观测模型单独定义。实现采样时，最后一步通常直接输出模型均值。

## 4.5 噪声预测

前向公式可以反解原图：

\[
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}
{\sqrt{\bar\alpha_t}}.
\]

把它代入后验均值，整理得到

\[
\widetilde\mu_t=
\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
\]

现在后验均值只缺少其中的噪声。DDPM让网络预测 \(\widehat\epsilon=\epsilon_\theta(x_t,t)\)，再使用同一换算定义反向模型均值：

\[
\mu_\theta(x_t,t)=
\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)\right).
\]

这就是噪声预测与生成更新之间的桥梁。网络输出的张量还不是下一张图，采样器必须按路径系数把它转换为反向均值，再得到下一状态。

训练时真实噪声已知，可以直接监督网络。生成时没有指定的原图，也无法知道某个“真实噪声图层”。对平方回归，最优预测是 \(\mathbb E[\epsilon\mid x_t,t]\)，即当前状态下噪声的条件估计。

同一个 \(x_t\) 可能由多张原图加噪得到，所以单次估计无需恢复某次采样使用的确切噪声。生成依靠整条反向过程逐步形成符合数据分布的样本。

## 4.6 训练目标

模型的联合分布为

\[
p_\theta(x_{0:T})=p(x_T)
\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t).
\]

沿用第3章的变分思路，对给定图像使用前向路径分布，可以得到

\[
\log p_\theta(x_0)\ge
\mathbb E_{q(x_{1:T}\mid x_0)}
\left[\log p_\theta(x_{0:T})-
\log q(x_{1:T}\mid x_0)\right].
\]

将前向路径改写为

\[
q(x_{1:T}\mid x_0)=q(x_T\mid x_0)
\prod_{t=2}^{T}q(x_{t-1}\mid x_t,x_0),
\]

按同一变量整理各项，负下界分为

\[
\begin{aligned}
\mathcal L_{\mathrm{VLB}}(x_0)
={}&\mathrm{KL}(q(x_T\mid x_0)\|p(x_T))\\
&+\sum_{t=2}^{T}\mathbb E_{q(x_t\mid x_0)}
\mathrm{KL}\bigl(q(x_{t-1}\mid x_t,x_0)
\|p_\theta(x_{t-1}\mid x_t)\bigr)\\
&-\mathbb E_{q(x_1\mid x_0)}\log p_\theta(x_0\mid x_1).
\end{aligned}
\]

终端项使加噪分布接近起始先验，中间项学习反向转移，最后一项对应数据端重建。训练再对真实图像取平均。

在模型方差固定时，中间高斯KL中与均值有关的部分是

\[
\frac1{2\sigma_t^2}
\|\widetilde\mu_t-\mu_\theta\|_2^2.
\]

代入噪声均值表达式，得到

\[
\frac{\beta_t^2}
{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}
\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2,
\]

加上与均值参数无关的项。概率目标因此转化为带时间权重的噪声回归。

常用的简化目标为

\[
\mathcal L_{\mathrm{simple}}=
\mathbb E_{x_0,t,\epsilon}
\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2.
\]

它去掉了上面的特定时间权重，改变不同噪声水平的相对贡献，因此不与原始变分目标逐项相等。简化后的每次训练只需要真实图像、一个随机时间和一份随机噪声，优化过程很直接。

## 4.7 训练循环

先设定 noise schedule，并预计算 \(\alpha_t\) 与 \(\bar\alpha_t\)。每个批量随机抽取图像，对每张图独立抽取 \(t\in\{1,\ldots,T\}\)，再按闭式加噪公式构造输入。

下面约定系数数组包含索引0，\(\bar\alpha_0=1\)，索引1至T对应真实加噪步骤：

```python
def diffusion_loss(model, images, alpha_bar):
    batch = images.shape[0]
    total_steps = len(alpha_bar) - 1
    t = torch.randint(1, total_steps + 1, (batch,), device=images.device)
    noise = torch.randn_like(images)
    shape = (batch,) + (1,) * (images.ndim - 1)
    signal = alpha_bar[t].sqrt().reshape(shape)
    sigma = (1.0 - alpha_bar[t]).sqrt().reshape(shape)
    noisy = signal * images + sigma * noise
    prediction = model(noisy, t)
    return (prediction - noise).square().mean()
```

代码中的时间向量长度等于批量大小，信号与噪声系数沿通道和空间广播。系数与图像应放在兼容的设备上。模型怎样把时间转换为特征，在第6章展开。

一次训练迭代不需要先生成一张图，也不需要反向执行全部T步。不同时间的训练任务由随机采样覆盖，网络参数在这些任务之间共享。时间水平很多，不意味着每个时间各训练一个独立网络。

反向传播更新的是网络参数。加噪规则和随机噪声提供监督，通常不是这一阶段需要优化的变量。图像若采用固定预处理范围，训练和后续推理应保持同一数值约定。

## 4.8 DDPM采样

生成从 \(x_T\sim\mathcal N(0,I)\) 开始。网络预测噪声后，按第4.5节计算均值，再从反向高斯抽样：

\[
x_{t-1}=\mu_\theta(x_t,t)+\sigma_t\xi_t,
\qquad\xi_t\sim\mathcal N(0,I).
\]

基础实现可以在中间步骤使用 \(\sigma_t^2=\widetilde\beta_t\)，也存在使用其他固定方差或学习方差的模型。这里先固定方差，把生成过程完整走通。

```python
@torch.no_grad()
def sample_ddpm(model, shape, beta, alpha, alpha_bar, device):
    x = torch.randn(shape, device=device)
    batch = shape[0]
    total_steps = len(beta) - 1
    for step in range(total_steps, 0, -1):
        t = torch.full((batch,), step, device=device, dtype=torch.long)
        eps_hat = model(x, t)
        mean = (
            x - beta[step] * eps_hat / (1.0 - alpha_bar[step]).sqrt()
        ) / alpha[step].sqrt()
        if step > 1:
            variance = beta[step] * (1.0 - alpha_bar[step - 1]) / (
                1.0 - alpha_bar[step]
            )
            x = mean + variance.sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x
```

网络每次收到的是刚刚更新的状态。生成到后期，输入已经包含前面形成的结构；训练中对应时间的输入则由真实数据加噪得到。模型误差可能使这两个状态分布存在偏离。

初始噪声和每一步新增的 \(\xi_t\) 是不同随机变量。重复实验若要控制完整随机路径，需要控制整套随机数使用，而不只是保存第一张噪声。反向链生成新样本，不要求重走某张训练图像曾经经过的前向噪声路径。

标准相邻步采样按训练索引逐步返回。若只删掉中间索引，却继续使用相邻转移的 \(\beta_t\)，计算并未自动变成正确的跨步采样。下面的DDIM会显式使用两个端点的系数。

## 4.9 预测形式

噪声预测是反向模型的一种参数化。统一写

\[
x_t=a_tx_0+b_t\epsilon,
\qquad a_t^2+b_t^2=1.
\]

网络也可以预测干净样本 \(\widehat x_0\)，或者定义

\[
v=a_t\epsilon-b_tx_0.
\]

将状态与v写成两个线性方程，得到

\[
x_0=a_tx_t-b_tv,
\qquad\epsilon=b_tx_t+a_tv.
\]

若网络输出 \(\widehat v\)，便可直接换回 \(\widehat x_0\) 和 \(\widehat\epsilon\)。噪声预测则使用

\[
\widehat x_0=(x_t-b_t\widehat\epsilon)/a_t.
\]

这些关系要求使用同一路径与同一组系数。代数上可以换算，不意味着不同预测目标在相同权重下具有完全相同的优化行为。第28章会讨论目标与权重的关系。

本节的v是一种扩散参数化；第9章Flow Matching直接回归路径速度，定义不同。模型输出形状可以相同，但数值含义必须由训练目标确定。

如果某个公式在零信号或零噪声端点含有除法，需要按相应端点定义处理。常用的 noise schedule 使采样起点仍保留很小的非零信号系数，不能将任意含零系数的配置直接代入所有换算。

## 4.10 DDIM

DDIM在兼容的训练目标上改变生成更新，使模型可以使用更稀疏的推理时间步序列。设当前索引为 \(t\)，下一个为 \(s<t\)。先预测 \(\widehat\epsilon\)，估计 \(\widehat x_0\)，再定义

\[
\sigma_{t\to s}(\eta)=\eta
\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}
\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.
\]

更新为

\[
x_s=\sqrt{\bar\alpha_s}\widehat x_0
+\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\widehat\epsilon
+\sigma_{t\to s}\xi.
\]

第一项给出新状态中的信号估计，第二项保留相应噪声方向，第三项提供可调的新增随机性。\(\eta=0\) 时，给定当前状态后的更新是确定的；初始噪声仍使整个生成过程能够产生不同样本。

这个表达式不是把预测噪声直接从图中减掉。状态改变的同时，信号与噪声系数也按新时间重新组织。由此可以直接从t走向s，而不必逐个经过中间训练索引。

```python
def ddim_step(x, eps_hat, alpha_bar_t, alpha_bar_s, eta, noise):
    x0_hat = (x - (1.0 - alpha_bar_t).sqrt() * eps_hat) / alpha_bar_t.sqrt()
    sigma2 = eta ** 2 * (1.0 - alpha_bar_s) / (1.0 - alpha_bar_t)
    sigma2 = sigma2 * (1.0 - alpha_bar_t / alpha_bar_s)
    direction = (1.0 - alpha_bar_s - sigma2).clamp_min(0.0).sqrt()
    return alpha_bar_s.sqrt() * x0_hat + direction * eps_hat + sigma2.sqrt() * noise
```

代码使用与训练一致的方差保持 noise schedule，当前 \(a_t\) 需非零。限制浮点舍入产生的微小负值，不能用来修复错误的时间顺序或不相容系数。

采用DDIM不需要重新训练一个完全不同的噪声预测器，但较大跨步仍会增加生成近似误差。推理时间步序列、随机强度与调用次数构成一套采样配置，不能仅凭“使用DDIM”确定最终速度和质量。

## 4.11 时间与网络

同一份网络参数处理所有噪声水平，需要时间输入区分任务。图像与时间共同决定当前预测应该表达什么；外部类别和文字则进一步规定生成内容。

在基础无条件模型中，可以将网络视作

\[
\epsilon_\theta:(x_t,t)\longmapsto\widehat\epsilon,
\]

其输出与图像形状一致。U-Net和DiT都可以实现这种映射，网络内部一层的计算不等于采样链的一步。第6章只补充生成特有的时间与条件注入，不重新讲通用卷积和注意力。

Noise schedule将时间对应到噪声强度，时间嵌入将这个时间送入网络，推理时间步序列则决定实际调用哪些时间。三者配合工作，但职责不同。

## 4.12 完整过程

至此，训练与生成已经闭合。训练从真实图像构造一个随机时间的带噪状态，学习噪声预测；生成从噪声开始，反复预测并执行相应更新。

| 环节 | 训练 | 生成 |
| --- | --- | --- |
| 起点 | 真实图像 | 高斯噪声 |
| 当前状态 | 由闭式加噪构造 | 由上一轮更新得到 |
| 网络输入 | 当前状态与时间 | 当前状态与时间 |
| 网络目标 | 已知噪声或约定预测目标 | 不提供目标，只使用预测 |
| 更新对象 | 网络参数 | 生成状态 |
| 主要循环 | 数据批量与优化步骤 | 从高噪声到数据端的时间步序列 |

下一章沿用同一个训练目标与反向更新，将图像状态换成VAE编码后的latent。像素空间扩散与latent扩散因此具有直接的计算联系。

## 延伸阅读

- Ho et al. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Song et al. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- Nichol and Dhariwal. [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672).
