# 第 7 章 Pipeline

文生图系统接收文字描述，从随机噪声开始生成图像。文字被编码为条件特征，在采样过程中反复供生成网络读取；网络每次给出预测，调度器据此更新latent，最终由VAE解码为图像。这个完整流程称为Pipeline。

文字对生成的影响来自图文配对训练。模型学习描述与画面之间的对应关系，推理时再使用这些关系作出条件预测。CFG通过组合有条件和无条件预测，进一步调整文字条件的影响强度，改变生成结果与描述的贴合程度。

## 7.1 条件生成

无条件模型学习整体图像分布 \(p(x)\)。文生图希望根据描述 \(c\) 生成图像，即学习 \(p(x\mid c)\)。同一句描述仍可以对应多张图，因此文字条件不会消除生成的随机性。

对配对样本 \((x,c)\)，先编码图像得到 \(z_0\)，再构造 \(z_t=a_tz_0+b_t\epsilon\)。条件噪声回归的目标是

\[
\mathcal L_{\mathrm{cond}}=
\mathbb E_{x,c,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(z_t,t,C(c))\|_2^2\right],
\]

其中 \(C(c)\) 是文本编码器产生的特征。相对于第5章，变的是网络多读了一份条件，加噪过程仍然相同。

网络看不到训练原图 \(z_0\)，但损失由它与噪声共同构造。对于给定的 \((z_t,t,c)\)，均方误差的最优预测是条件平均

\[
\epsilon_\theta^*(z_t,t,C(c))=
\mathbb E[\epsilon\mid z_t,t,c].
\]

如果只训练不带条件的网络，最优预测则是 \(\mathbb E[\epsilon\mid z_t,t]\)。两者的区别是对原图来源的判断是否受到描述约束，不是把文字当作额外噪声加进latent。

描述质量决定条件监督的含义。若图中有多个对象，而文字只提一个，网络就不能从该样本获得其余对象的明确文字对应。条件模型学习的是训练图文对中的统计关系，并没有预先获得一句提示对应的唯一正确图像。

## 7.2 文字编码

一段文字先经分词器变成token编号，再经过文本编码器：

\[
c\xrightarrow{\text{tokenizer}}(u_1,\ldots,u_L)
\xrightarrow{\text{text encoder}}C.
\]

\(C\in\mathbb R^{B\times L\times D_c}\) 保留序列特征，部分系统还使用汇总向量。CLIP文本编码器、T5等可以承担这项工作，但它们的分词、特征空间、长度限制和训练方式不同。生成网络要用配套的文字表示训练。

CLIP在这里主要提供文字特征，并不意味着每个采样步骤都需要计算图文相似度，再反向传播相似度损失。基本文生图Pipeline在推理前编码文字，随后由生成网络读取这些特征。专门使用外部相似度梯度的引导是另一种设计。

文字在整条采样链中通常保持不变，因此文本编码器只需执行一次。相同的 \(C\) 被各个时间的生成网络调用复用；网络内部的查询来自不同 \(z_t\)，所以读取结果仍会随生成进度改变。

空字符串也会经分词器和编码器得到特征 \(C_\varnothing\)，其中可以包含起止标记等信息。它通常不等于全零张量。CFG训练和推理必须使用同一种空条件表示。

本章代码统一约定 `text_encoder(captions)` 在内部完成分词与特征提取，返回条件张量。实际库也可以把分词器单独暴露，流程关系相同。

## 7.3 分类器引导

在解释CFG之前，先看引导的概率形式。对于噪声状态 \(z_t\) 和类别 \(c\)，贝叶斯公式给出

\[
\log p_t(z_t\mid c)
=\log p_t(z_t)+\log p_t(c\mid z_t)-\log p(c).
\]

对 \(z_t\) 求梯度，得到

\[
\nabla_{z_t}\log p_t(z_t\mid c)
=\nabla_{z_t}\log p_t(z_t)
+\nabla_{z_t}\log p_t(c\mid z_t).
\]

第一项是无条件分数，第二项使状态朝更符合类别的方向变化。分类器引导用一个能识别带噪状态的分类器提供第二项，并用强度 \(w\) 调整其影响。

高斯加噪下，噪声预测与分数的关系是

\[
s_\theta(z_t,t)=-\frac{\epsilon_\theta(z_t,t)}{b_t}.
\]

第8章将完整推导这个关系，这里先用于说明符号。因此引导后的噪声预测可写为

\[
\widehat\epsilon=
\epsilon_\theta(z_t,t)
-wb_t\nabla_{z_t}\log p_\phi(c\mid z_t,t).
\]

分类器要对当前带噪状态工作，普通干净图像分类器未必适用。计算的梯度是对输入状态的梯度，推理时不需要更新分类器参数。文生图常用的CFG会用同一个生成网络的两次预测构造引导，从而省去这个独立分类器。

## 7.4 条件丢弃

Classifier-Free Guidance（CFG）需要网络同时学会有条件和无条件预测。训练时，以概率 \(p_{\mathrm{drop}}\) 把真实文字条件替换为空条件：

\[
\widetilde c=
\begin{cases}
\varnothing,&\text{概率 }p_{\mathrm{drop}},\\
c,&\text{其余情况}.
\end{cases}
\]

然后训练同一个目标

\[
\mathbb E\left[
\|\epsilon-\epsilon_\theta(z_t,t,C(\widetilde c))\|_2^2
\right].
\]

丢弃发生在条件上，不是把图像、时间或噪声标签一起删除。网络有时必须只凭状态与时间做预测，有时又可以利用文字，从而建立两种能力。

条件丢弃也不同于网络内部普通dropout：前者明确改变监督任务中的可见条件，后者通常作为特征随机正则。若模型训练时从未学过空条件分支，推理时输入空文字并不自动得到可靠的无条件预测。

某些系统采用多个条件源，可能分别丢弃文字、图像或其他条件。本章先保留单一文字条件，把图像控制与多条件组合留到第三部分。

## 7.5 CFG组合

推理时，在同一状态和同一时间计算

\[
\epsilon_u=\epsilon_\theta(z_t,t,C_\varnothing),
\qquad
\epsilon_c=\epsilon_\theta(z_t,t,C(c)).
\]

采用本书的强度约定，CFG预测为

\[
\widehat\epsilon=
\epsilon_u+w(\epsilon_c-\epsilon_u).
\]

\(w=0\) 使用无条件预测，\(w=1\) 使用普通条件预测，\(w>1\) 沿条件相对于无条件的差异进一步外推。有些文献把额外放大的部分记为权重，写成 \((1+\omega)\epsilon_c-\omega\epsilon_u\)，对应这里的 \(w=1+\omega\)。数值大小必须结合约定理解。

在分数完全准确的理想情况下，同样的线性组合给出

\[
\widehat s=s_u+w(s_c-s_u)
=\nabla_z\log\left[p_t(z)^{1-w}p_t(z\mid c)^w\right].
\]

对每个固定时间，这可以理解为对条件分布作强化。但当 \(w\ne1\) 时，逐时刻组合出的分数一般不能直接保证整条生成过程精确采样某个简单的终端幂分布。CFG是有明确方向含义的引导方法，不能把这一局部密度表达机械当作完整生成分布的证明。

CFG不直接更新状态。它先形成新的预测，再由DDPM、DDIM等更新公式消费。改变骨干通常不影响这个外部组合；换成另一种预测目标时，必须在其匹配的参数化中使用引导。

```python
def guided_noise(denoiser, z, t, cond, empty, guidance):
    if guidance == 1.0:
        return denoiser(z, t, cond)
    if guidance == 0.0:
        return denoiser(z, t, empty)
    uncond_prediction = denoiser(z, t, empty)
    cond_prediction = denoiser(z, t, cond)
    return uncond_prediction + guidance * (cond_prediction - uncond_prediction)
```

可以把两份状态、时间和条件拼成两倍batch，用一次函数调用完成两份预测。此时函数调用次数下降，实际处理的样本量仍然约为两份。较大的 \(w\) 也会放大两分支的预测差异及其误差，可能带来过饱和、细节失真和多样性下降，不是越大越好。

负面提示常被放入原本空条件的位置。组合形式相似，但这时基准分支也带有内容，已不是严格的无条件分数。先理解空条件CFG，再理解负面提示，才能分清训练能力和推理使用方式。

## 7.6 调度器

前面已经讲过DDPM和DDIM，本节只明确它们在Pipeline中的职责。Scheduler通常保存训练噪声系数、选择推理时间网格，并把模型预测转换成下一状态。它不是另一套生成网络，也不通过文字判断应当画什么。

训练时的noise schedule给出 \(\beta_t\)、\(\bar\alpha_t\)，定义“时间 \(t\) 对应什么分布”。推理时间网格给出实际要访问的 \(t_K>\cdots>t_1>t_0=0\)。更新算法规定使用这些点上的预测怎样计算 \(z_{t_{k-1}}\)。这三项在软件中可能属于同一个对象，概念上仍应区分。

例如训练定义1000个噪声时间，DDIM推理选择其中50个点，依然从原noise schedule读取 \(\bar\alpha_t\)。不能把50重新解释为训练总步数，并直接给模型输入 \(50,49,\ldots,1\)，否则覆盖的是另一段噪声范围。

本章采用第4章的确定性DDIM更新。给定 \(t>s\)，先计算

\[
\widehat z_0=
\frac{z_t-\sqrt{1-\bar\alpha_t}\widehat\epsilon_t}
{\sqrt{\bar\alpha_t}},
\]

再计算

\[
z_s=\sqrt{\bar\alpha_s}\widehat z_0
+\sqrt{1-\bar\alpha_s}\widehat\epsilon_t.
\]

当 \(s=0\) 时，\(\bar\alpha_0=1\)，更新得到预测的干净latent。这里重复公式是为了明确调度器实际执行什么，不再展开其概率推导。

```python
def ddim_update(z, predicted_noise, t, s, alpha_bar):
    at = alpha_bar[t].sqrt()
    bt = (1 - alpha_bar[t]).sqrt()
    clean = (z - bt * predicted_noise) / at
    return alpha_bar[s].sqrt() * clean + (1 - alpha_bar[s]).sqrt() * predicted_noise
```

部分模型还要求在送入网络前缩放当前状态。此时调度器需要同时提供匹配的输入变换，更新仍作用于它所定义的原状态。不能只保留一个通用 `step` 名称，就忽略模型训练坐标与更新坐标之间的关系。

## 7.7 条件训练

将前述计算接成一次条件LDM训练。为突出主要数据流，假定VAE与文本编码器冻结，生成网络预测噪声；文本编码器已经封装分词，输入为字符串列表，输出固定长度的特征张量。

```python
import torch

def train_loss(denoiser, vae, text_encoder, images, captions,
               alpha_bar, scale, shift=0.0, drop_probability=0.1):
    batch_size = images.shape[0]
    device = images.device
    with torch.no_grad():
        mean, logvar = vae.encode(images)
        z_raw = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        z0 = scale * (z_raw - shift)
        cond = text_encoder(captions)
        empty = text_encoder([""] * batch_size)
        drop = torch.rand(batch_size, device=device) < drop_probability
        mask = drop.reshape(batch_size, *([1] * (cond.ndim - 1)))
        used_cond = torch.where(mask, empty, cond)

    total_steps = len(alpha_bar) - 1
    t = torch.randint(1, total_steps + 1, (batch_size,), device=device)
    noise = torch.randn_like(z0)
    shape = (batch_size,) + (1,) * (z0.ndim - 1)
    at = alpha_bar[t].sqrt().reshape(shape).to(z0.dtype)
    bt = (1 - alpha_bar[t]).sqrt().reshape(shape).to(z0.dtype)
    zt = at * z0 + bt * noise
    predicted_noise = denoiser(zt, t, used_cond)
    return (predicted_noise - noise).square().mean()
```

外层训练程序负责调用 `loss.backward()` 和优化器。优化器只接收计划训练的参数。冻结模块除禁用梯度外，还应设成合适的评估模式，避免其中的随机层或运行统计量在训练中变化。

训练一次只需在随机时间上调用一次生成网络，没有DDIM循环，也不用同时计算有条件与无条件预测。两种能力通过不同样本的条件丢弃共同学习；CFG的外推发生在推理阶段。

如果需要更新文本编码器，就不能把相应前向放在 `no_grad` 内，条件缓存也需要重新考虑。本章的冻结方案建立基本流程，后面的适配与训练章节再讨论参数更新范围。

## 7.8 完整生成

推理先准备配套模块与配置，再执行文字编码、噪声初始化、多步预测、状态更新和VAE解码。以下函数接收初始latent噪声 `initial_noise`，使随机起点由调用方明确控制。

```python
@torch.no_grad()
def generate(denoiser, vae, text_encoder, captions, initial_noise,
             alpha_bar, time_grid, scale, shift=0.0, guidance=7.5):
    z = initial_noise.clone()
    cond = text_encoder(captions)
    empty = text_encoder([""] * len(captions))
    for t_value, s_value in zip(time_grid[:-1], time_grid[1:]):
        t = int(t_value)
        s = int(s_value)
        time_batch = torch.full(
            (z.shape[0],), t, device=z.device, dtype=torch.long
        )
        predicted_noise = guided_noise(
            denoiser, z, time_batch, cond, empty, guidance
        )
        z = ddim_update(z, predicted_noise, t, s, alpha_bar)
    return vae.decode(z / scale + shift)
```

调用前把模块设为评估模式。`time_grid` 使用原训练索引，严格递减并以0结束，例如 \([1000,980,\ldots,20,0]\)。初始噪声张量的形状为 \(B\times C_z\times H_z\times W_z\)，其设备与dtype应与模型相容。训练时的noise schedule的终端需要足够接近噪声分布，才能与标准高斯初始化匹配。

如果换成随机DDIM，需要在更新中加入第4章的 \(\sigma_{t\to s}\) 项；若换成基本DDPM，则使用相邻训练时间的反向更新。改变更新公式即可复用文字编码、生成网络和解码步骤，但仍需核对预测类型。

解码器输出通常还需要映射到显示范围。若自编码器训练图像预处理为 \([-1,1]\)，则可用 \((x+1)/2\) 转换，再截取到 \([0,1]\)。这个后处理作用于图像，不应在每次latent更新后把latent截成RGB范围。

完整推理的数据流因此是

\[
c\longrightarrow C(c),\qquad
z_T\xrightarrow[\text{状态更新}]{\text{条件网络、CFG、多次调用}}
\widehat z_0\xrightarrow{\text{逆缩放、VAE解码}}\widehat x.
\]

一个Pipeline至此已经闭合。后续章节不会要求先学完所有连续理论，才能使用这套扩散文生图系统。

## 7.9 图生图

图生图复用同一组模块，但把随机初始状态改成源图加噪后的状态。先编码源图 \(x_{\mathrm{src}}\) 得到 \(z_{\mathrm{src}}\)，选择起始时间 \(t_*\)，计算

\[
z_{t_*}=\sqrt{\bar\alpha_{t_*}}z_{\mathrm{src}}
+\sqrt{1-\bar\alpha_{t_*}}\epsilon.
\]

然后从 \(t_*\) 沿选定网格生成到0。网络读取目标文字条件，可以在保留部分源图结构的同时改变内容。较低的起始噪声通常保留更多原图信息；较高的起始噪声给生成模型更多重建空间。这是分布和信息量上的趋势，不是严格单调的视觉相似度定律。

软件中的 `strength` 常用于选择起始时间或截取推理网格，但它未必等于 \(\beta_t\)、噪声标准差或某个统一比例。理解底层对应的 \(t_*\) 和 \(\bar\alpha_{t_*}\)，才知道实际保留了多少信号。

对这条基本路线，源图来自加噪初始化，文字来自条件分支。源图不需要经过文本编码器，也不必在每一步重新编码。后面做指令编辑时，也可以让网络每步都额外读取源图条件，那属于另一种条件设计。

从源图加噪后重新生成，不等于先找到一条精确重建源图的反向轨迹。需要沿特定轨迹编辑时，通常还要研究反演。局部重绘还需要明确哪些区域可以修改、怎样保持其他区域；空间控制需要引入边缘、深度、姿态等条件。它们分别在第10、11章展开。

### 接入源图

图生图只需把完整生成函数中的初始化替换掉，随后调用同样的循环。以固定方差保持noise schedule为例，源图起点可以写为

```python
@torch.no_grad()
def image_start(vae, source_images, start_time, alpha_bar, scale, shift=0.0):
    mean, logvar = vae.encode(source_images)
    raw = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
    clean = scale * (raw - shift)
    signal = alpha_bar[start_time].sqrt()
    sigma = (1 - alpha_bar[start_time]).sqrt()
    return signal * clean + sigma * torch.randn_like(clean)
```

这里返回的是 \(z_{t_*}\)，不是标准高斯。后续网格第一项必须为 `start_time`，不能重新从训练最大时间开始，也不能先把这个状态再作为一张干净图加第二次噪声。第7.8节生成函数接收外部初始状态，正好可以承接这一结果。

对源图更严格的保持，还要区分编码采样、扩散加噪和生成更新各自引入的变化。即使起始时间为0，VAE往返重建也可能改变像素；当起始时间大于0时，去噪回归与条件提示会进一步改变结果。因此图生图流程本身不承诺逐像素保持，局部区域的保持需要显式机制。

多张源图也不能仅靠把编码结果求平均，就自然得到有明确角色的参考生成。平均latent是一种状态混合，持续读取多图条件则需要模型理解各图的角色与对应关系，后者涉及条件注入和配对训练。这里先建立一张源图作为初始化的基本路线。


## 7.10 计算分工

一个有 \(K\) 个更新区间的确定性DDIM循环，普通条件生成需要约 \(K\) 次网络预测。使用标准CFG且两分支都计算时，预测工作量约为 \(2K\) 份。两分支合并batch改变执行组织，并没有消除无条件分支的计算。

文字编码在循环前执行，解码在循环后执行。增加采样步数主要增加生成网络成本，而不会等比例增加这些固定开销。提高分辨率则会改变latent网格，影响每次预测的计算与显存。

误差也沿模块分布：自编码器限制表示和重建，文字配对决定条件学习，生成网络存在预测误差，离散更新又引入数值近似。增加步数只能针对其中一部分，不能解决所有画质问题。第8章将解释连续时间下的采样与求解，第9章再用直接速度回归建立Flow Matching。

本章对应代码还整理在[生成系统.py](../代码/生成系统.py)中。它提供调度、目标转换、CFG与采样函数，接收已有的VAE、文字编码器和生成网络；权重训练与具体骨干由调用方提供。

## 延伸阅读

- Rombach et al. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).
- Ho and Salimans. [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Dhariwal and Nichol. [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233).
- Meng et al. [SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations](https://arxiv.org/abs/2108.01073).
