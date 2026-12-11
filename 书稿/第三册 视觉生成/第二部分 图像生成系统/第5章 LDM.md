# 第 5 章 LDM

高分辨率图像包含大量像素，扩散采样又需要反复运行生成网络，直接在像素空间去噪会消耗大量计算。LDM（Latent Diffusion Model）将这个反复执行的过程放进较小的latent网格中，生成完成后再解码成图像。

VAE为扩散提供一套紧凑的图像表示。扩散网络学习这些表示的分布，解码器负责将生成的表示还原为像素。LDM的画质因此既取决于扩散模型，也取决于自编码器能够保留和恢复哪些信息。

## 5.1 两个模型

LDM包含一个自编码器和一个扩散模型，两者承担不同任务。编码器建立图像的紧凑表示，解码器从表示重建图像；扩散模型学习这些表示在数据集上的分布。

记图像为 \(x\)，编码器定义后验 \(q_\phi(z_{\mathrm{raw}}\mid x)\)。对于第3章的对角高斯VAE，编码器输出均值与对数方差：

\[
(\mu_\phi(x),\ell_\phi(x))=E_\phi(x),
\qquad
z_{\mathrm{raw}}=\mu_\phi(x)+\exp\!\left(\tfrac12\ell_\phi(x)\right)\odot\xi,
\quad\xi\sim\mathcal N(0,I).
\]

解码器给出图像重建 \(\widehat x=D_\psi(z_{\mathrm{raw}})\)。这里直接把解码器的图像输出记为 \(D_\psi\)，若它定义了像素分布，通常使用其均值作为输出图像。

把训练集中的图像都编码后，可以得到聚合的latent分布：

\[
q_Z(z)=\int q_\phi(z\mid x)p_{\mathrm{data}}(x)\,\mathrm dx.
\]

VAE的KL项鼓励编码分布靠近指定先验，但有限容量、重建目标和正则权重共同作用，并不保证 \(q_Z\) 就是精确的标准高斯。直接抽取标准高斯交给解码器，可能进入自编码器很少见到的区域。LDM增加扩散模型，学习如何从简单噪声生成符合实际编码分布的latent。

因此，自编码器回答“这张图怎样表示”，扩散模型回答“数据集里合理的表示怎样生成”。两者都涉及随机变量，但VAE的后验采样与扩散反向链是不同计算。

## 5.2 图像与网格

设输入图像张量为

\[
x\in\mathbb R^{B\times3\times H\times W}.
\]

编码器在空间上压缩 \(f\) 倍，输出 \(C_z\) 个通道，则

\[
z_{\mathrm{raw}}\in
\mathbb R^{B\times C_z\times H_z\times W_z},
\qquad H_z=H/f,\quad W_z=W/f.
\]

例如取 \(H=W=512,f=8,C_z=4\)，一张图变成 \(4\times64\times64\) 的latent。空间位置数从262144变成4096，减少64倍；总标量数从786432变成16384，减少48倍。这两个比值描述不同对象，也都不等于整条系统的实际加速比。

生成网络每次调用都处理这个较小的网格。对于在空间位置间建立关系的模块，网格缩小尤其重要；实际成本还受隐藏通道、网络深度、注意力布局以及分辨率变化影响。VAE编码在训练时执行，纯文生图推理只需要最后解码一次，因此压缩带来的收益会在多次生成网络调用中累积。

latent仍有二维空间组织。某个位置对应原图中的一片感受区域，但通道通常没有“红、绿、蓝”那样固定的可视含义。不能逐通道把latent当作低分辨率RGB图解释。生成网络输出与latent形状一致，意味着它在这套表示坐标中进行回归。

连续latent也可以送入Transformer。网络将网格整理为序列，再在输出端恢复网格；这个内部排列不把连续值变成离散码本编号。第6章使用统一接口讨论不同骨干。

## 5.3 训练分工

典型LDM分两阶段训练。

第一阶段训练自编码器，优化重建质量与表示的正则性。第3章已经讨论了重建项和KL项。在面向图像生成的自编码器中，还可以加入感知损失或判别器损失，以改善纹理与视觉质量。这里的判别器服务于重建训练，并不替代第二阶段的扩散模型。

第二阶段冻结自编码器，编码真实图像，再用得到的latent训练生成网络。此时不再要求扩散损失经过解码器返回像素空间。以噪声回归为例，梯度路径是

\[
\epsilon_\theta(z_t,t)
\longrightarrow \mathcal L_{\mathrm{diff}}
\longrightarrow \theta,
\]

而编码器、解码器参数保持不变。这样，生成网络面对的目标分布在训练期间相对稳定。

冻结自编码器不意味着latent不含随机性。若每次都从 \(q_\phi(z\mid x)\) 重新采样，同一张图仍可产生略有不同的表示；随后还会独立采样扩散噪声。前一种随机性来自VAE后验，后一种随机性定义扩散训练任务。

也可以用后验均值作为训练表示。这相当于改变了编码数据分布，不能把“用均值”和“从后验采样”视为完全相同的实现。采用何种方式应与模型训练方案一致。

两阶段方案容易组织，并不是理论上唯一允许的方案。联合训练需要同时处理表示变化和生成目标变化，超出了本章所建立的基本LDM。

### 表示与先验

还可以从生成模型的角度把两阶段关系写清。设扩散模型在归一化坐标中定义密度 \(p_\theta(z_0)\)，解码器定义条件分布 \(p_\psi(x\mid z_{\mathrm{raw}})\)，那么组合模型的图像分布为

\[
p_{\theta,\psi}(x)=\int
p_\psi(x\mid z_0/s+m)p_\theta(z_0)\,\mathrm dz_0.
\]

若解码器只作为确定性映射使用，则可从推前分布理解同一流程：先由扩散生成latent，再将其映射到图像。两种写法都说明，扩散学习的是解码器之前的表示分布，并不是在像素空间补做一次VAE损失。

这也解释了为什么第一阶段要兼顾重建与表示组织。若编码几乎记住每张图，却把相似图像分散到难以建模的区域，第二阶段的分布学习会更困难；若正则过强、压缩过度，表示又可能丢失细节。自编码器的好坏不能只由一个重建均方误差判断，表示是否便于生成同样重要。

在基本两阶段训练中，第二阶段并不需要重新把 \(q_Z\) 压成标准高斯。扩散已经提供了从高斯到编码数据分布的学习过程。把所有latent进一步强制成独立标准高斯，可能改变重建与生成之间的平衡，需要作为额外训练设计讨论。


## 5.4 数值尺度

第4章写下 \(z_t=a_tz_0+b_t\epsilon\) 时，噪声通常使用单位方差。如果真实latent的数值尺度很大或很小，同一个 \(a_t,b_t\) 就对应不同的实际信噪比。

例如某一维数据方差为 \(v\)，噪声方差为1，则该维的信噪比为

\[
\operatorname{SNR}_t=
\frac{a_t^2v}{b_t^2}.
\]

仅看 \(a_t^2/b_t^2\) 会漏掉数据尺度。LDM常在原始编码与扩散状态之间加入固定变换：

\[
z_0=s(z_{\mathrm{raw}}-m).
\]

\(s\) 是缩放，\(m\) 是偏移；也可以使用逐通道的参数。它们属于生成模型的表示约定，不是VAE必然具有的通用常数。解码前需要逆变换：

\[
\widehat z_{\mathrm{raw}}=\widehat z_0/s+m,
\qquad
\widehat x=D_\psi(\widehat z_{\mathrm{raw}}).
\]

若 \(s\) 按编码数据的标准差设定，目标是让表示在所选统计口径下具有合适的尺度，并不意味着每张图或每个通道都被强制标准化。逐样本减均值、除标准差会移除原本携带的图像信息，和使用固定训练统计量不是一回事。

遗漏缩放时，网络接收到的形状完全可以正确，却处在错误的噪声水平上。重复逆变换则会让解码器输入偏离它的训练范围。这类错误来自坐标不一致，不能通过增加采样步数弥补。

## 5.5 Latent加噪

从本节开始，\(z_0\) 专指经过尺度变换、交给扩散模型的数据。沿用第4章的定义：

\[
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{j=1}^{t}\alpha_j,
\qquad a_t=\sqrt{\bar\alpha_t},\quad b_t=\sqrt{1-\bar\alpha_t}.
\]

前向链和任意时间的采样分别为

\[
q(z_t\mid z_{t-1})=
\mathcal N(\sqrt{\alpha_t}z_{t-1},\beta_tI),
\]

\[
z_t=a_tz_0+b_t\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
\]

噪声与latent具有相同的通道数和空间尺寸。这里没有对像素图加噪，也没有把加噪图再编码。一般而言，非线性编码器不满足

\[
E(a_tx+b_t\epsilon_x)=a_tE(x)+b_t\epsilon_z.
\]

因此“像素加噪后编码”和“编码后在latent加噪”定义了不同任务。LDM采用后者。

训练网络预测该次采样的 \(\epsilon\)：

\[
\mathcal L_{\mathrm{LDM}}=
\mathbb E_{x,z_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(z_t,t)\|_2^2\right].
\]

如果加入文字条件 \(C\)，只需把网络写为 \(\epsilon_\theta(z_t,t,C)\)。条件不会改变本节的高斯加噪公式，它改变的是网络需要学习的条件预测函数。第7章会说明配对监督和CFG。

## 5.6 一次训练

下面以最简单的噪声预测实现一次损失计算。约定 `vae.encode` 返回均值和对数方差，`vae.decode` 返回图像；具体库的分布对象可以在外层转换为这个接口。时间系数使用第4章的长度为 \(T+1\) 的数组，索引0对应干净数据。

```python
import torch

def extract(values, t, state):
    shape = (t.shape[0],) + (1,) * (state.ndim - 1)
    return values[t].reshape(shape).to(state.dtype)

def encode_latent(vae, images, scale, shift=0.0):
    with torch.no_grad():
        mean, logvar = vae.encode(images)
        z_raw = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return scale * (z_raw - shift)

def ldm_loss(denoiser, vae, images, alpha_bar, scale, shift=0.0):
    z0 = encode_latent(vae, images, scale, shift)
    total_steps = len(alpha_bar) - 1
    t = torch.randint(1, total_steps + 1, (z0.shape[0],), device=z0.device)
    noise = torch.randn_like(z0)
    at = extract(alpha_bar.sqrt(), t, z0)
    bt = extract((1 - alpha_bar).sqrt(), t, z0)
    zt = at * z0 + bt * noise
    prediction = denoiser(zt, t)
    return (prediction - noise).square().mean()
```

`alpha_bar` 与latent处在同一设备。`extract` 为每个样本取出不同的时间系数，整理为 \(B\times1\times1\times1\)，随后沿通道和空间广播。噪声不能只采一个标量再广播到整张图，否则加噪协方差不再是单位阵。

每次训练通常只抽一个时间，不需要从 \(T\) 一路反推到0，也不需要解码预测结果再比较RGB图。一次前向就能对共享的网络参数产生梯度。训练完成后，重复调用这个网络才构成生成过程。

若训练表示预先缓存，缓存可以保存后验参数、一次采样结果或后验均值。保存后验参数仍可在每轮重新采样；保存一次结果则固定了这层随机性。图像增强发生在编码前，预计算也会固定相应的裁剪、翻转和分辨率。缓存是计算安排，应保持预期的数据分布。

## 5.7 反向生成

生成从 \(z_T\sim\mathcal N(0,I)\) 开始。DDPM的均值公式原样迁移到latent：

\[
\mu_\theta(z_t,t)=
\frac1{\sqrt{\alpha_t}}
\left[z_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(z_t,t)\right].
\]

采用后验方差时，更新为

\[
z_{t-1}=\mu_\theta(z_t,t)+
\sqrt{\widetilde\beta_t}\eta,
\qquad
\widetilde\beta_t=
\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.
\]

当 \(t=1\) 时输出均值，不再额外采样终点噪声。若采用DDIM，则先恢复

\[
\widehat z_0=
\frac{z_t-\sqrt{1-\bar\alpha_t}\widehat\epsilon_t}
{\sqrt{\bar\alpha_t}},
\]

再按第4章的任意 \(t\to s\) 公式更新。加噪系数仍然来自模型训练时的noise schedule，改变空间不要求发明另一套DDPM或DDIM。

全部反向更新完成后才执行

\[
z_T\longrightarrow z_{t_1}\longrightarrow\cdots
\longrightarrow\widehat z_0
\longrightarrow\widehat z_{\mathrm{raw}}
\longrightarrow\widehat x.
\]

每一步解码一张图可以用于观察中间状态，但通常不参与采样更新。将 \(z_t\) 直接解码得到的图，也不等于网络预测的干净图：前者仍含当前噪声，后者需要先计算 \(\widehat z_0\)。

## 5.8 重建与生成

自编码器重建和LDM生成提供两种不同的观察路径：

\[
x\xrightarrow{E}z_{\mathrm{raw}}
\xrightarrow{D}\widehat x_{\mathrm{rec}},
\]

\[
z_T\xrightarrow{\text{扩散反向链}}\widehat z_0
\xrightarrow{\text{逆缩放、解码}}\widehat x_{\mathrm{gen}}.
\]

前者检查表示能保留多少原图信息，后者还受到生成模型分布学习与采样误差的影响。若往返重建已无法稳定保留一行小字，后续生成网络就不能仅凭“把latent预测得更准”恢复所有原始笔画。解码器可能依据学到的先验补出细节，这属于重建分布的行为，不等于编码保存了这些精确信息。

![自编码器重建比较](figures/ch10-ldm-reconstruction.png)

*图5-1 LDM论文中的自编码器重建比较。不同列还涉及表示和训练配置的差异，不能只用空间压缩倍率解释全部画质变化。*

这也说明LDM并没有消除高分辨率生成的所有困难。它减少了反向链处理的空间规模，同时把部分视觉细节的表达交给自编码器。扩大latent网格、增加通道或改善自编码器，都可能改变表示质量和生成成本，需要作为整个系统共同考虑。

## 5.9 组件关系

现在已经可以明确LDM的计算分工：训练数据经过VAE进入latent坐标，扩散网络在该坐标预测噪声，DDPM或DDIM依据预测更新状态，最后由VAE解码器输出图像。

这个关系并不限定扩散网络必须是某个骨干。U-Net和Transformer都可以接收同样的 \((z_t,t)\)，输出同形状预测；也不要求训练时与推理时使用完全相同的更新步数。骨干决定函数怎样实现，采样方法决定函数怎样被多次调用，两者服务于同一个学习目标。

但自编码器不能随意替换。即使两个VAE输出相同尺寸，它们也可能采用不同的通道语义、数值尺度和数据预处理。扩散模型学到的是特定坐标中的分布，替换表示通常需要重新训练或专门适配。

下一章沿着一次网络调用展开：输入怎样表示当前状态，时间怎样进入每个计算块，文字条件又怎样影响空间特征。它们补齐的是生成网络的实现细节，不会改变本章已经建立的LDM流程。

## 延伸阅读

- Rombach et al. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).
- Kingma and Welling. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
