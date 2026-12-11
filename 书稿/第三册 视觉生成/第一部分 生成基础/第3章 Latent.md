# 第 3 章 Latent

在latent diffusion中，图像并不直接进入扩散网络。训练时，VAE编码器先把图像变成latent，生成网络学习这些表示的分布；生成时，生成网络从噪声得到latent，VAE解码器再把它变成图像。VAE负责图像与latent之间的转换，是整套系统中的表示模型。

不过，VAE本身也是一种生成方法。理解它，不能只记住“编码、压缩、解码”三个步骤，还需要理解：latent怎样参与定义图像的概率分布，这个模型怎样学习，以及编码器在学习过程中承担什么作用。

本章从生成模型出发，先建立latent与图像的概率关系，再逐步得到变分下界、编码器和VAE的训练方法。这样，网络结构中的每一个部分都有对应的数学来源。

## 3.1 Latent模型

一张图像可以表示成向量 \(x\in\mathbb R^{D_x}\)，其中包含全部像素值。图像生成希望学习数据分布 \(p_{\mathrm{data}}(x)\)：训练完成后，从模型中抽样，就能得到与训练数据具有相似统计规律的新图像。

直接为所有像素的联合分布写出一个灵活、容易学习的公式并不简单。Latent variable model采取间接的做法：引入未直接观测的变量 \(z\)，先描述 \(z\) 的分布，再描述给定 \(z\) 时图像怎样分布。

这里的latent指未直接观测的变量。数据集中有图像，却没有给出每张图对应的 \(z\)。模型要自行学会如何通过这些变量组织图像分布。\(z\) 可以携带形状、位置、纹理等信息，但我们通常不会预先指定某一维一定对应某个语义属性。

两部分概率关系分别写为

\[
p(z),\qquad p_\theta(x\mid z).
\]

\(p(z)\) 是先验，规定怎样选取latent；\(p_\theta(x\mid z)\) 是条件分布，规定选定latent后可能产生哪些观测。\(\theta\) 是生成模型需要学习的参数。两者相乘，得到图像与latent的联合分布：

\[
p_\theta(x,z)=p_\theta(x\mid z)p(z).
\]

若只关心图像，就要把所有可能的latent汇总起来：

\[
p_\theta(x)=\int p_\theta(x\mid z)p(z)\,\mathrm dz.
\]

这个积分称为边缘化。它对不同 \(z\) 下的条件密度加权，得到整体图像密度。即使先验与每个条件分布都很简单，混合后的 \(p_\theta(x)\) 也可以很复杂。

### 从混合分布理解

高斯混合是同一思想的一个直接形式。此时latent为离散编号 \(z\in\{1,\ldots,K\}\)，先按概率 \(\pi_k\) 选择一个分量，再从该分量的高斯分布采样：

\[
p(z=k)=\pi_k,\qquad
p(x\mid z=k)=\mathcal N(x;\mu_k,\sigma_k^2).
\]

因为latent离散，边缘化变成求和：

\[
p(x)=\sum_{k=1}^{K}\pi_k\mathcal N(x;\mu_k,\sigma_k^2),
\qquad\sum_k\pi_k=1.
\]

单个高斯只有一个峰，多个分量的加权和却可以有多个峰。latent在这里记录的是分量编号，帮助我们用简单的局部分布组成复杂的整体分布。

![先验与混合密度](figures/ch03-mixture.svg)

*图3-1 左图是选择分量的先验概率，右图的虚线是各分量对密度的加权贡献，实线是相加后的数据密度。相加的是概率密度，采样时仍先选一个分量，再从该分量取样。*

VAE所采用的生成模型把这个思想进一步推广：latent不再只是有限个编号，而是连续向量；条件分布的参数也不再逐个存储，而是由神经网络根据 \(z\) 计算。

## 3.2 非线性生成

取连续latent \(z\in\mathbb R^{D_z}\)，先验通常设为标准高斯：

\[
p(z)=\mathcal N(z;0,I).
\]

再用网络 \(f_\theta(z)\) 输出图像分布的均值。先采用最基本的固定方差高斯模型：

\[
p_\theta(x\mid z)=
\mathcal N\!\left(x;f_\theta(z),\sigma_x^2I\right).
\]

这里有两个不同的维度：\(z\) 有 \(D_z\) 个元素，网络输出 \(f_\theta(z)\) 则有 \(D_x\) 个元素，与图像一致。\(\sigma_x^2\) 描述给定latent后仍未被解释的观测变化。为了先集中讨论生成网络怎样学习，本章将它视为已知的正数。

对固定 \(z\)，这是一个以 \(f_\theta(z)\) 为中心的高斯。改变 \(z\)，网络便给出不同中心。整个数据分布是

\[
p_\theta(x)=\int
\mathcal N\!\left(x;f_\theta(z),\sigma_x^2I\right)
\mathcal N(z;0,I)\,\mathrm dz.
\]

它可以理解为连续的高斯混合：不同latent对应不同分量，先验决定这些分量的权重。神经网络的非线性让分量中心在图像空间中形成复杂的组织方式。

条件分布采用独立同方差的像素噪声，不代表最终生成图像的所有像素独立。像素共享同一个 \(z\)，网络也共同计算所有输出；把 \(z\) 积分掉后，不同像素之间可以形成丰富的依赖。

### 怎样生成

这个模型已经定义了完整的采样过程：

\[
z^*\sim\mathcal N(0,I),\qquad
\xi\sim\mathcal N(0,I),\qquad
x^*=f_\theta(z^*)+\sigma_x\xi.
\]

第一次抽样选择latent，第二次抽样根据条件分布形成图像。重复这个过程，得到的样本就服从模型定义的 \(p_\theta(x)\)。

实际展示时常直接使用均值图像 \(f_\theta(z^*)\)，省去最后一层观测噪声。这样得到的是均值输出的分布，与严格按照上述概率模型抽样有所区别。先把两步分清，后面才能解释普通VAE生成图像的模糊与噪声问题。

注意，目前还没有编码器。我们先定义了一个从latent到图像的生成模型，它的采样只需要先验与生成网络。编码器将在解决训练问题时出现。

## 3.3 似然训练

给定训练集 \(\{x^{(i)}\}_{i=1}^{N}\)，希望模型在真实图像附近分配较高密度，可以使用最大似然训练：

\[
\theta^*=\arg\max_\theta
\sum_{i=1}^{N}\log p_\theta(x^{(i)}).
\]

先看其中一张图 \(x\)。代入刚才的生成模型，目标为

\[
\log p_\theta(x)=
\log\int p_\theta(x\mid z)p(z)\,\mathrm dz.
\]

如果给定 \(z\)，网络能够计算 \(f_\theta(z)\)，从而计算 \(p_\theta(x\mid z)\)。困难在于我们只观测到了图像，没有观测到它的latent，必须汇总所有 \(z\) 的贡献。对于一般非线性网络，这个高维积分没有容易求出的解析表达。

从模型生成一张图却不需要这个积分：抽一个 \(z\) 并执行网络就够了。**容易采样与容易计算一张指定图像的似然，是两种不同的能力。**

原则上，也能从先验抽取很多 \(z^{(s)}\)，近似计算

\[
p_\theta(x)\approx
\frac1S\sum_{s=1}^{S}p_\theta(x\mid z^{(s)}),
\qquad z^{(s)}\sim p(z).
\]

但对一张指定的高维图像，大多数随机latent产生的均值图像与它并不相符，对应密度很低。真正重要的贡献可能集中在很少的latent区域，直接从先验采样要花费大量计算才能找到这些区域。再对估计结果取对数，还会引入额外的估计偏差。

我们需要一个更适合优化的目标：既与图像似然有关，又能把计算集中在能够解释当前图像的latent附近。变分下界提供了这条路线。

## 3.4 似然下界

暂时引入一个辅助分布 \(q(z)\)。它是我们可以选择的分布，先不规定由哪个网络计算。对当前图像，选取在所需区域为正的 \(q\)，在积分中乘除同一个量：

\[
\begin{aligned}
\log p_\theta(x)
&=\log\int p_\theta(x,z)\,\mathrm dz\\
&=\log\int q(z)\frac{p_\theta(x,z)}{q(z)}\,\mathrm dz\\
&=\log\mathbb E_{q(z)}
\left[\frac{p_\theta(x,z)}{q(z)}\right].
\end{aligned}
\]

这个改写还没有近似。它只是把原积分写成了在 \(q\) 下的期望；分母 \(q(z)\) 补偿了采样分布的改变。

### Jensen不等式

对数是凹函数，满足

\[
\log\mathbb E[Y]\ge\mathbb E[\log Y],\qquad Y>0.
\]

它比较两种运算顺序：先求平均再取对数，结果大于等于先取对数再平均。可以从对数曲线位于任一点切线下方看出这一点：令 \(a=\mathbb E[Y]\)，则

\[
\log Y\le\log a+\frac{Y-a}{a}.
\]

两侧取期望，最后一项为零，就得到上述不等式。

将 \(Y=p_\theta(x,z)/q(z)\) 代入，便得到

\[
\log p_\theta(x)\ge
\mathbb E_{q(z)}
\left[\log\frac{p_\theta(x,z)}{q(z)}\right].
\]

右侧称为证据下界，Evidence Lower Bound，简称ELBO：

\[
\mathcal E(x;\theta,q)=
\mathbb E_{q(z)}
\left[\log p_\theta(x,z)-\log q(z)\right].
\]

“证据”是边缘似然 \(p_\theta(x)\) 在贝叶斯推断中的名称。ELBO给出了它的对数的下界。

### 下界怎样优化

原目标是积分外的对数；ELBO将对数移到期望内部。给定一个从 \(q\) 抽到的 \(z\)，联合密度与辅助密度都可计算，因而可以用采样近似这个期望。

辅助分布的选择也会影响下界。对于固定生成模型，不同的 \(q\) 对应不同松紧的ELBO；一个贴近真实似然的下界，比一个离真实似然很远的下界更有用。因此，我们不仅要更新生成网络，还需要学会选择合适的 \(q\)。

![真实似然与不同辅助分布的下界](figures/ch03-elbo.svg)

*图3-2 在 \(z\sim\mathcal N(0,1)\)、\(x\mid z\sim\mathcal N(z+b,0.36)\) 的模型中，固定观测 \(x=1.2\)，横轴改变生成模型的平移参数 \(b\)。不同颜色对应不同的固定辅助分布。每条下界都在真实似然下方，但贴近它的位置不同。*

这里有两种参数作用：固定生成模型、改变 \(q\)，是在改善对同一模型的推断；固定 \(q\)、改变生成网络，则是在改变模型。两者共同优化ELBO，但仅仅改进 \(q\) 并不会改变生成模型自身的似然。

## 3.5 下界与后验

怎样选择辅助分布，需要先理解后验。先验 \(p(z)\) 描述尚未看到图像时怎样抽取latent；观察到图像 \(x\) 后，我们更关心哪些latent能够解释它，对应后验

\[
p_\theta(z\mid x)=
\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}.
\]

分子包含两种判断：该latent是否容易生成当前图像，以及它本身在先验中是否常见。分母将这些贡献归一化，使后验成为一个合法分布。

后验不是解码器的反函数。多个latent可能产生相近的图像，同一张图像因此可能有多种latent解释。即使先验与条件分布都是高斯，经过非线性网络后，后验也可以出现复杂相关性或多个峰。

### 下界差多少

把联合密度改写成 \(p_\theta(x,z)=p_\theta(z\mid x)p_\theta(x)\)，代入ELBO：

\[
\begin{aligned}
\mathcal E(x;\theta,q)
&=\mathbb E_q
\left[\log p_\theta(z\mid x)+\log p_\theta(x)-\log q(z)\right]\\
&=\log p_\theta(x)
-\mathbb E_q\left[\log\frac{q(z)}{p_\theta(z\mid x)}\right]\\
&=\log p_\theta(x)
-\mathrm{KL}\!\left(q(z)\|p_\theta(z\mid x)\right).
\end{aligned}
\]

第二步将与 \(z\) 无关的图像似然提出期望。最后一项是两个分布的KL散度，始终非负，所以这个表达也再次证明了下界关系。

更重要的是，它说明了下界的松紧由什么决定：**辅助分布越接近当前图像的真实后验，ELBO与真实对数似然之间的差就越小。** 当二者一致时，KL为零，下界取等号。

因此，\(q\) 的任务不是随意输出一份“编码噪声”，而是近似回答：在当前生成模型下，这张图可能由哪些latent产生。

若后验能够直接求出，我们就可以选择最紧的下界。但计算后验又需要难以求出的 \(p_\theta(x)\)。接下来采用一个表达能力有限、却容易计算的分布族来近似它，这就是变分近似。

## 3.6 变分近似

最常用的选择是对角高斯：

\[
q_\phi(z\mid x)=
\mathcal N\!\left(
z;\mu_\phi(x),\operatorname{diag}(\sigma_\phi^2(x))
\right).
\]

这里的 \(\mu_\phi(x)\)、\(\sigma_\phi(x)\) 由另一个网络根据图像计算。我们希望不同图像得到不同的近似后验，同时共享同一套推断方法，于是用一组网络参数 \(\phi\) 处理全部训练图像。

这个网络就是编码器。它到这里才出现，是因为生成模型训练需要近似后验。它将图像映射到一份分布的参数，而不是把真实后验直接解析算出来。

生成网络从 \(z\) 产生图像分布的参数，称为解码器。下面继续用 \(f_\theta\) 表示解码器，用 \(E_\phi\) 表示编码器。

### 均值与方差

编码器需要为每个latent维度输出均值和方差。实现时常输出均值 \(\mu\) 与对数方差 \(\ell\)：

\[
(\mu,\ell)=E_\phi(x),\qquad
\ell_j=\log\sigma_j^2,\qquad
\sigma_j=\exp(\ell_j/2).
\]

对数方差可以取任意实数，经过指数运算后得到正方差。采样时乘的是标准差 \(\exp(\ell/2)\)，不是方差 \(\exp(\ell)\)。

均值给出这张图的编码中心，方差表示近似后验在各方向允许多大变化。对于重建效果相近的多个latent，编码器可以用分布表达这种不确定性，而不必把每张图硬编码成唯一一点。

对角高斯能够独立调整各维尺度，却不能直接表示旋转后的相关高斯，也不能同时描述相隔很远的多个峰。变分近似因此会留下表达误差。

![真实后验与单高斯近似](figures/ch03-posterior.svg)

*图3-3 在 \(x\mid z\sim\mathcal N(z^2,0.25^2)\)、观测 \(x=1\) 的模型中，正负两侧的latent都能解释观测，真实后验有两个峰。右侧单高斯仅示意近似分布族的限制，并不代表精确最优参数。*

“变分”指在选定的分布族中调整参数，寻找适合当前推断任务的分布。这里不是为每张图单独运行一次优化，而是训练编码器，直接预测其近似后验参数。这称为摊销推断：学习一次，之后为新图像执行一次前向，就能得到近似分布。

### 为什么叫自编码器

训练时，从图像计算后验参数，从后验采样latent，再由解码器预测图像：

\[
x\xrightarrow{E_\phi}(\mu,\sigma)
\xrightarrow{\text{采样}}z
\xrightarrow{f_\theta}\widehat x.
\]

计算路径表现为编码后再解码，因此叫自编码器。但它的训练目标来自概率模型的似然下界，并不只是一个重建误差。

普通AE直接计算 \(z=E_\phi(x)\)，学习如何重建输入；基础VAE则先定义可采样的生成模型，再学习一个近似后验来帮助训练。普通AE的重建路径本身没有规定latent先验，从标准高斯随意取样并不一定产生有效编码。

## 3.7 VAE目标

已经有了编码器给出的 \(q_\phi(z\mid x)\)，现在将ELBO改写成适合计算的形式。分解联合密度：

\[
\begin{aligned}
\mathcal E(x;\theta,\phi)
&=\mathbb E_{q_\phi}
\left[\log p_\theta(x\mid z)+\log p(z)-\log q_\phi(z\mid x)\right]\\
&=\mathbb E_{q_\phi(z\mid x)}\log p_\theta(x\mid z)
-\mathrm{KL}\!\left(q_\phi(z\mid x)\|p(z)\right).
\end{aligned}
\]

最大化它，等价于最小化负ELBO：

\[
\mathcal L_{\mathrm{VAE}}(x)=
\underbrace{\mathbb E_{q_\phi(z\mid x)}
[-\log p_\theta(x\mid z)]}_{\mathcal L_{\mathrm{rec}}}
+\underbrace{\mathrm{KL}\!\left(q_\phi(z\mid x)\|p(z)\right)}_{\mathcal L_{\mathrm{KL}}}.
\]

第一项衡量由编码latent解释输入图像的效果，通常叫重建项；第二项衡量编码后验相对先验的偏离。编码器和解码器共同优化这个目标。

### 重建项

对于本章的固定方差高斯解码器，有

\[
-\log p_\theta(x\mid z)=
\frac{D_x}{2}\log(2\pi\sigma_x^2)
+\frac1{2\sigma_x^2}\|x-f_\theta(z)\|_2^2.
\]

固定观测方差后，第一项与网络参数无关，优化剩余项就是最小化带系数的平方误差。因此MSE来自对图像条件分布的高斯假设，不是任意加上的经验损失。

若换成二值观测模型，解码器输出每个像素为1的概率 \(\rho_j(z)\)，使用伯努利分布，就会得到二元交叉熵：

\[
-\log p_\theta(x\mid z)=
-\sum_j[x_j\log\rho_j(z)+(1-x_j)\log(1-\rho_j(z))].
\]

网络输出什么、使用什么损失，由选择的观测分布联系起来。下面仍采用高斯观测，保持训练目标一致。

### 高斯KL

对角高斯后验与标准高斯先验的KL可以解析计算，无需对这一项再采样。先看一维：

\[
q(z)=\mathcal N(\mu,\sigma^2),\qquad p(z)=\mathcal N(0,1).
\]

对数密度之差为

\[
\log q(z)-\log p(z)=
-\log\sigma-\frac{(z-\mu)^2}{2\sigma^2}+\frac{z^2}{2}.
\]

在 \(q\) 下，\(\mathbb E[(z-\mu)^2]=\sigma^2\)、\(\mathbb E[z^2]=\mu^2+\sigma^2\)。取期望得到

\[
\mathrm{KL}(q\|p)=
\frac12(\mu^2+\sigma^2-1-\log\sigma^2).
\]

各维求和，得到实际使用的形式：

\[
\mathcal L_{\mathrm{KL}}(x)=
\frac12\sum_{j=1}^{D_z}
(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2)
=\frac12\sum_j(\mu_j^2+e^{\ell_j}-1-\ell_j).
\]

它在 \(\mu=0,\sigma=1\) 时为零。均值偏离原点、方差过大或过小，都会增加代价。尤其当 \(\sigma\to0\) 时，\(-\log\sigma^2\) 会增长，因此KL并不是要求每张图的后验收缩成原点。

### 两种KL

前后推导中出现了两种不同的比较：

| KL | 含义 | 用途 |
| --- | --- | --- |
| \(\mathrm{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))\) | 近似后验与真实后验的差异 | 解释下界与真实似然的间隔 |
| \(\mathrm{KL}(q_\phi(z\mid x)\|p(z))\) | 近似后验与已知先验的差异 | 构成可计算的训练目标 |

我们没有直接计算第一项，而是通过等价改写，优化由重建项和第二项组成的ELBO。真实后验仍然难算，整个方法并未假定已经知道它。

### 两项怎样配合

若只优化重建，编码器倾向于为不同输入保留足够信息，解码器也只需处理这些编码会到达的区域。若只优化KL，所有输入都可以输出同一个标准高斯，latent便不再区分图像。

完整目标同时要求latent能够解释输入，又限制编码分布相对先验的偏离。例如，某一维均值变化如果有助于表达图像差别，就可能值得支付一定的KL代价；若该维几乎不改善重建，将它留在先验附近通常更划算。

有时会使用 \(\mathcal L_{\mathrm{rec}}+\beta\mathcal L_{\mathrm{KL}}\) 调节这种权衡。\(\beta=1\) 对应这里给出的标准负ELBO；更改权重会更改训练目标。重建项的观测方差、求和或平均方式，也会影响两项的实际比例。

## 3.8 重参数化

重建项仍是对后验的期望：

\[
\mathcal L_{\mathrm{rec}}=
\mathbb E_{z\sim q_\phi(z\mid x)}
[-\log p_\theta(x\mid z)].
\]

可以从后验采样来估计这个期望。但后验由编码器参数 \(\phi\) 决定，训练又需要知道改变 \(\phi\) 会怎样改变期望。如果把抽到的 \(z\) 当作与编码器无关的常量，重建误差就只能更新解码器，无法教编码器怎样产生更好的分布。

高斯分布允许把采样改写成

\[
\epsilon\sim\mathcal N(0,I),\qquad
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon.
\]

随机性来自参数无关的标准高斯，参数依赖则由后面的乘法与加法表达。两种写法产生完全相同的采样分布，但后一种把梯度路径明确写了出来。

相应地，重建期望成为

\[
\mathbb E_{\epsilon\sim\mathcal N(0,I)}
\left[-\log p_\theta\!\left(
x\mid\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon
\right)\right].
\]

在允许交换梯度与期望的条件下，可以对固定分布中的样本执行普通链式求导，再对梯度取平均。这就是重参数化技巧。

### 梯度怎样回来

若编码器输出对数方差 \(\ell\)，则每一维有

\[
z_j=\mu_j+e^{\ell_j/2}\epsilon_j,
\qquad
\frac{\partial z_j}{\partial\mu_j}=1,
\qquad
\frac{\partial z_j}{\partial\ell_j}
=\frac12e^{\ell_j/2}\epsilon_j.
\]

对一次抽样，记重建损失为 \(r\)，则

\[
\frac{\partial r}{\partial\mu_j}=
\frac{\partial r}{\partial z_j},
\qquad
\frac{\partial r}{\partial\ell_j}=
\frac{\partial r}{\partial z_j}
\frac12e^{\ell_j/2}\epsilon_j.
\]

解码器传回的梯度因此能够更新后验的均值和方差。KL项还有直接梯度：

\[
\frac{\partial\mathcal L_{\mathrm{KL}}}{\partial\mu_j}=\mu_j,
\qquad
\frac{\partial\mathcal L_{\mathrm{KL}}}{\partial\ell_j}=
\frac12(e^{\ell_j}-1).
\]

两部分梯度合在一起，经编码器继续反传到 \(\phi\)。采样没有被取消，也不需要对随机数发生器求导；需要求导的是抽样结果对分布参数的依赖。

![VAE生成与训练的不同路径](figures/ch03-architecture.svg)

*图3-4 生成只需要先验和解码器；训练增加编码器，用重参数化得到latent，并共同优化重建项与KL项。编码器是推断网络，解码器属于生成模型。*

## 3.9 训练与生成

一次训练先用编码器计算后验参数，再采样latent，执行解码器并计算两项损失。对于重建期望，可以采用蒙特卡洛估计：

\[
\mathcal L_{\mathrm{rec}}(x)\approx
\frac1S\sum_{s=1}^{S}
[-\log p_\theta(x\mid z^{(s)})],
\quad z^{(s)}\sim q_\phi(z\mid x).
\]

基础实现常对每张图只抽一个样本，再在不同图像和不同训练迭代间平均。增加 \(S\) 可以降低这部分估计的方差，但也增加解码成本。KL仍使用解析公式。

下界关系针对完整的期望成立。一次随机样本计算出的ELBO估计值可能上下波动，不必在每次抽样时都小于真实对数似然。

### 一次训练

下面约定编码器返回均值与对数方差，解码器返回图像均值。`images` 的形状可以是向量或图像张量；均值和对数方差则具有相同的latent形状。

```python
import torch


def vae_objective(encoder, decoder, images, observation_variance=1.0):
    mean, logvar = encoder(images)
    std = torch.exp(0.5 * logvar)
    noise = torch.randn_like(std)
    latent = mean + std * noise
    reconstruction = decoder(latent)

    rec_per_sample = (
        (images - reconstruction).square().flatten(1).sum(1)
        / (2.0 * observation_variance)
    )
    kl_per_sample = 0.5 * (
        mean.square() + logvar.exp() - 1.0 - logvar
    ).flatten(1).sum(1)
    loss = (rec_per_sample + kl_per_sample).mean()
    return loss, rec_per_sample.mean(), kl_per_sample.mean()
```

代码省略固定高斯观测的常数项。两种损失都先对单个样本的元素求和，再对batch求平均，与前面的概率目标对应。编码器和解码器的参数交给同一个优化器，外层执行清梯度、前向、反向和参数更新。

解码器参数 \(\theta\) 通过重建项学习怎样形成图像；编码器参数 \(\phi\) 同时接收重建项与KL项的梯度。两组参数都在最大化同一个ELBO，只是承担不同任务。

### 重建输入

重建一张已有图像，latent来自这张图的近似后验：

\[
x\xrightarrow{E_\phi}q_\phi(z\mid x)
\xrightarrow{\text{采样或取均值}}z
\xrightarrow{f_\theta}\widehat x.
\]

取均值 \(z=\mu_\phi(x)\) 时，给定网络状态后的重建是确定的；从后验重新采样时，同一输入可以产生略有差异的重建。对复杂解码器，均值latent的解码也不必等于全部采样重建的均值，因为非线性函数一般不与期望交换。

### 生成新图

生成没有待编码的输入，latent直接来自先验：

```python
with torch.no_grad():
    z = torch.randn(batch_size, *latent_shape, device=device)
    mean_image = decoder(z)
    sampled_image = mean_image + observation_std * torch.randn_like(mean_image)
```

`latent_shape` 对应解码器接收的表示形状。`mean_image` 是通常展示的均值结果，`sampled_image` 才包含本章高斯观测模型的最后一次采样。

编码器帮助训练生成模型，也帮助重建和处理已有图像；从先验生成新图时，编码器不需要执行。这是生成模型与推断网络之间的分工。

## 3.10 图像Latent

前面为便于推导将latent写成向量。图像VAE常保留二维空间结构：输入为 \(B\times3\times H\times W\)，编码器输出两张 \(B\times C_z\times H_z\times W_z\) 的网格，分别表示均值和对数方差。重参数化在每个位置和通道上执行，得到同形状的latent。

若空间压缩倍率为 \(f\)，则 \(H_z=H/f,W_z=W/f\)。例如 \(f=8,C_z=4\) 时，512×512的图像对应4×64×64的表示。latent通道是模型学到的特征，不再具有RGB通道那样预先指定的含义。

对角高斯表示的是给定图像后各latent元素的条件独立假设。不同图像对应不同的均值与方差，将它们放在整个数据集上观察时，latent元素仍可能相关。KL先验也不会自动使某一维对应姿态、另一维对应颜色。

### 编码后的分布

编码一张图得到 \(q_\phi(z\mid x)\)，编码整个数据分布得到聚合后验：

\[
q_Z(z)=\int q_\phi(z\mid x)p_{\mathrm{data}}(x)\,\mathrm dx.
\]

在有限训练集上，它是所有图像后验的混合：

\[
q_Z(z)\approx\frac1N\sum_{i=1}^{N}q_\phi(z\mid x^{(i)}).
\]

即使每张图的后验都采用对角高斯，混合后的 \(q_Z\) 仍可以具有多个峰和复杂相关性。解码器训练时接收的latent来自这个分布；直接生成时接收的却来自 \(p(z)\)。两者是否接近，会影响先验采样的效果。

KL项推动二者协调，同时也约束每张图携带的信息。实际模型需要在重建与先验约束之间寻找平衡，因此不能仅从“先验设为标准高斯”推断所有训练latent已经精确服从标准高斯。

### 表示的使用

学到编码与解码后，可以编码真实图像，在latent中做插值或其他变换，再解码观察结果。它提供了处理图像的一套中间坐标，但任意坐标移动不一定对应单一、稳定的语义修改。更精确的图像编辑还需要条件与生成模型的共同作用。

在latent diffusion中，我们更关心VAE能否保留图像结构与细节，再让另一个生成模型学习这些编码的分布。现代图像自编码器还可以使用感知或对抗重建目标，帮助改善视觉细节；使用这些目标时，完整训练目标需要按实际设计理解，不能全部当作本章固定高斯负ELBO的同一形式。

第5章将具体解释VAE与扩散怎样结合，包括两阶段训练、尺度变换和latent生成循环。这里先完成VAE本身的概率解释。

## 3.11 生成局限

基础VAE已经可以从简单先验出发生成图像，但还存在几处影响画质的因素。

首先是表示与先验的权衡。更强的先验约束会限制输入信息；更弱的约束有利于重建，却可能让聚合后验与先验存在差异。若两者不匹配，随机先验样本可能进入解码器训练不足的区域。于是，重建已知图像清楚，并不自动意味着直接生成也同样清楚。

其次是近似推断的限制。单个对角高斯只能近似真实后验的一部分形状，ELBO与真实似然之间因此可能保持间隔。改善编码分布、使用层次结构或更丰富的先验，都是增强VAE的方向。

最后是基础观测模型。固定方差高斯对应平方重建误差，当latent不足以确定某些纹理时，同一编码下可能存在多种合理外观。对平方误差而言，最优均值预测满足

\[
\arg\min_a\mathbb E[\|X-a\|^2\mid z]
=\mathbb E[X\mid z].
\]

因此，解码器可能平均尚未确定的细节，使边缘和纹理变得平滑。再给均值图叠加独立高斯噪声，只是补上观测模型规定的随机性，并不能自动恢复真实纹理中的结构关系。

这些是基础设定的局限，不意味着所有VAE都只能生成模糊图像。更丰富的层次表示、先验与解码分布能够改善结果。本书接下来选择另一条主线：学习一个逐步生成的模型，让状态从简单噪声逐渐形成数据。

下一章先在图像空间中讲扩散：规定前向加噪过程，再学习反向生成。之后再将它放进VAE学到的latent中。这样，VAE负责可重建的图像表示，扩散模型负责学习这些表示怎样生成，两者组成latent图像生成系统。

## 延伸阅读

- Simon J. D. Prince. [Understanding Deep Learning](../../../../UnderstandingDeepLearning_02_09_26_C.pdf)，第17章，尤其是17.1—17.7节。本章参考其从概率模型、训练困难到变分推断的组织方式，图示与表述重新编写。
- Kingma and Welling. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114).
- Kingma and Welling. [An Introduction to Variational Autoencoders](https://arxiv.org/abs/1906.02691).
- Rombach et al. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752).
