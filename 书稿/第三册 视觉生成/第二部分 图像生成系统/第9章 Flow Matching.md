# 第 9 章 Flow Matching

Flow Matching直接学习一个随时间变化的速度场，用它将噪声分布变换为数据分布。网络预测当前状态的变化速度，生成时由ODE求解器沿这个场推进，逐步得到图像或latent。

最直接的训练方法是在真实数据与随机噪声之间构造线性插值，从路径的时间导数得到速度目标。一次训练只需采样路径上的一个时间点，生成时再沿学到的场积分。路径怎样选择、端点怎样配对，会改变网络学到的运动方式，也影响少步采样的难度。

## 9.1 线性路径

沿用前面章节的时间方向：\(t=0\) 为数据，\(t=1\) 为噪声，生成从1积分到0。先从数据分布取 \(x_0\)，独立采样 \(\epsilon\sim\mathcal N(0,I)\)，构造

\[
x_t=(1-t)x_0+t\epsilon.
\]

固定这对端点，对时间求导，得到路径速度

\[
u_t=\frac{\mathrm dx_t}{\mathrm dt}=\epsilon-x_0.
\]

它是关于“时间增大”的导数。推理时 \(\Delta t<0\)，所以状态的实际位移为 \(\Delta t\,u_t\)，方向自然朝向数据端。若采用噪声为0、数据为1的另一种时间约定，路径和速度符号都要相应改变。

这条路径不同于第4章的方差保持路径。这里的信号与噪声系数满足 \(a_t+b_t=1\)，一般不满足 \(a_t^2+b_t^2=1\)。当数据与噪声独立、均值为零且协方差都是 \(I\) 时，

\[
\operatorname{Cov}(x_t)=\bigl[(1-t)^2+t^2\bigr]I.
\]

中点方差为 \(I/2\)，而不是 \(I\)。把线性流路径直接代入DDPM的 \(\bar\alpha_t\) 更新，会混淆两种不同的路径定义。

对于固定端点，速度与时间无关，整条条件路径是匀速直线。但训练网络不会拿到这对完整端点；它只看当前状态和时间，下一节将明确这个差别。

## 9.2 速度回归

用网络 \(v_\theta(x_t,t)\) 预测速度，损失为

\[
\mathcal L_{\mathrm{CFM}}=
\mathbb E_{x_0,\epsilon,t}
\left[\|v_\theta(x_t,t)-(\epsilon-x_0)\|_2^2\right].
\]

CFM表示条件流匹配。这里的“条件”首先指构造路径所依据的端点，不等同于文字条件。后面加入文字时，需要同时区分端点条件与生成内容条件。

训练时 \(x_0\) 和 \(\epsilon\) 已知，所以目标可以直接计算。随机抽取一个 \(t\)，只做一次网络预测就能计算损失。并不需要让网络从噪声出发生成一整张图，再把整条求解轨迹反向传播。

```python
import torch

def flow_loss(velocity_model, clean):
    batch_size = clean.shape[0]
    time = torch.rand(batch_size, device=clean.device)
    shape = (batch_size,) + (1,) * (clean.ndim - 1)
    t = time.reshape(shape)
    noise = torch.randn_like(clean)
    state = (1 - t) * clean + t * noise
    target = noise - clean
    prediction = velocity_model(state, time)
    return (prediction - target).square().mean()
```

网络可以使用第6章的骨干和时间嵌入。输入时间现在是连续的 \([0,1]\) 标签，若实现约定先乘一个固定尺度，应在训练和推理两端使用同样的映射。

均匀时间是一个基本选择，也可以改变时间采样分布或加入正权重。这会改变有限模型对各阶段误差的资源分配。若权重只依赖时间且严格为正，理想的逐点条件均值最优解不变，但实际训练行为仍可能不同。

## 9.3 边缘速度

网络没有看到 \(x_0\) 与 \(\epsilon\)，因此无法为每个输入还原训练时抽到的那对端点。相同的中间状态可能由多种端点组合产生，每种组合的目标 \(\epsilon-x_0\) 又可能不同。

平方误差回归的最优解是条件期望：

\[
v^*(x,t)=\mathbb E[\epsilon-x_0\mid x_t=x].
\]

这个期望对所有能够产生当前位置的端点对取平均，并按给定 \(x_t=x\) 后的后验概率加权。不是先把数据集中的所有速度无条件平均成一个常数。

可以从误差分解直接证明。记随机目标 \(U=\epsilon-x_0\)，条件均值为 \(m(x,t)\)，则

\[
\begin{aligned}
\mathbb E[\|v-U\|^2\mid x,t]
&=\mathbb E[\|v-m+m-U\|^2\mid x,t]\\
&=\|v-m\|^2+\mathbb E[\|U-m\|^2\mid x,t].
\end{aligned}
\]

交叉项为零，因为 \(\mathbb E[m-U\mid x,t]=0\)。第二项与网络预测无关，第一项在 \(v=m\) 时最小。这与第8章从条件分数回归得到边缘分数的结构相似。

每对端点的条件路径是直线，但边缘速度随位置、时间变化，积分轨迹一般可以弯曲。生成样本没有义务沿某条训练直线行走，也没有义务到达训练时与其初始噪声随机配对的那张图。

## 9.4 分布输运

还需要证明：对条件速度取平均，为什么依然可以得到正确的分布演化？这个结论来自流量叠加，而不是“平均方向看起来合理”。

记端点对为 \(\eta=(x_0,\epsilon)\)，联合分布为 \(\pi(\eta)\)。条件路径在时间 \(t\) 的位置为 \(\psi_t(\eta)\)，速度为 \(u_t(\eta)=\partial_t\psi_t(\eta)\)。对于任意光滑、紧支撑测试函数 \(\varphi\)，链式法则给出

\[
\frac{\mathrm d}{\mathrm dt}
\mathbb E_\eta[\varphi(\psi_t(\eta))]
=\mathbb E_\eta[
\nabla\varphi(x_t)^\top u_t(\eta)].
\]

对 \(x_t\) 使用条件期望：

\[
\mathbb E_\eta[
\nabla\varphi(x_t)^\top u_t(\eta)]
=\int p_t(x)\nabla\varphi(x)^\top v^*(x,t)\,\mathrm dx.
\]

在边界项消失的条件下，分部积分得到

\[
\int\varphi(x)\partial_t p_t(x)\,\mathrm dx
=-\int\varphi(x)\nabla\cdot[p_t(x)v^*(x,t)]\,\mathrm dx.
\]

由于对测试函数都成立，有弱形式的连续性方程

\[
\partial_t p_t=-\nabla\cdot(p_tv^*).
\]

因此，边缘速度正是能够实现所选分布路径的一个输运场。若场与密度满足适当正则性、ODE解和密度演化具有相应唯一性，那么从 \(p_1\) 沿该场反向积分，就得到 \(p_0\)。实际网络拟合误差和数值误差会使生成分布偏离理想结果。

这种写法不要求每对端点单独具有普通光滑密度；确定性插值的条件分布可能是Dirac质量，使用测试函数仍可讨论其整体流量。若直接使用密度形式，也可写成

\[
p_t(x)v^*(x,t)=
\int p_t(x\mid\eta)u_t(x\mid\eta)\pi(\eta)\,\mathrm d\eta.
\]

它明确表达“边缘密度乘边缘速度”等于所有条件流量的叠加。需要平均的是速度，权重则来自当前位置的条件来源概率。

## 9.5 生成更新

推理时没有目标图像，先抽取 \(X_1\sim\mathcal N(0,I)\)，再求解

\[
\frac{\mathrm dX_t}{\mathrm dt}=v_\theta(X_t,t),
\qquad t:1\to0.
\]

大写 \(X_t\) 表示生成轨迹，区别于训练时直接构造的插值状态 \(x_t\)。对于时间网格 \(1=t_K>\cdots>t_0=0\)，Euler更新为

\[
X_{t_{k-1}}=X_{t_k}+
(t_{k-1}-t_k)v_\theta(X_{t_k},t_k).
\]

括号内是负步长。网络输出速度，必须乘实际时间差；它不是下一状态，也不是“本次要减掉的噪声”。每次更新后都要在新的状态重新求速度。

```python
@torch.no_grad()
def flow_sample(velocity_model, initial_noise, time_grid):
    state = initial_noise.clone()
    for current, following in zip(time_grid[:-1], time_grid[1:]):
        time = torch.full(
            (state.shape[0],), float(current), device=state.device
        )
        velocity = velocity_model(state, time)
        state = state + (float(following) - float(current)) * velocity
    return state
```

Heun同样可用：先由当前速度预测终点，再在预测终点计算下一时间的速度，最后平均两者。它比Euler多一次评估，具体精度与成本沿用第8章分析。

ODE在适当唯一性条件下对给定起点是确定的；随机初始噪声仍提供生成多样性。若系统另加随机路径更新，那需要单独说明其采样构造，不能在ODE更新中任意插入噪声就视为原方法。

## 9.6 路径选择

线性路径是最直接的选择，Flow Matching并不只包含这一种路径。更一般地，可以写

\[
x_t=a_tx_0+b_t\epsilon,
\qquad u_t=\dot a_tx_0+\dot b_t\epsilon.
\]

其中端点应满足所需的数据与先验边界。条件速度来自路径对时间的导数，而不是根据路径外观猜测。对独立高斯噪声，这也定义一族高斯条件路径。

为看清与分数的联系，记

\[
m_0(x,t)=\mathbb E[x_0\mid x_t=x],
\qquad m_\epsilon(x,t)=\mathbb E[\epsilon\mid x_t=x].
\]

有

\[
x=a_tm_0+b_tm_\epsilon,
\qquad
v^*=\dot a_tm_0+\dot b_tm_\epsilon.
\]

在 \(a_t\ne0\) 处消去 \(m_0\)：

\[
v^*(x,t)=\frac{\dot a_t}{a_t}x
+\left(\dot b_t-\frac{\dot a_tb_t}{a_t}\right)m_\epsilon(x,t).
\]

由高斯条件分数关系 \(s_t=-m_\epsilon/b_t\)，进一步得到

\[
v^*(x,t)=\frac{\dot a_t}{a_t}x
-\left(\dot b_tb_t-\frac{\dot a_tb_t^2}{a_t}\right)s_t(x).
\]

这解释了为什么适当选择的高斯流路径能与扩散概率流建立联系。两者可以使用相同边缘路径，也可以采用不同路径；训练权重、时间采样与参数化还会改变具体优化问题。不能把所有流匹配简单等同于把扩散损失改个名称。

对于本章线性路径，\(a_t=1-t,b_t=t\)，所以

\[
v^*(x,t)=\frac{-x+m_\epsilon(x,t)}{1-t}
=\frac{-x-ts_t(x)}{1-t},\qquad t<1.
\]

这个转换在噪声端写法含有分母，直接预测速度可以避免推理中显式执行这一除法。但网络能否准确覆盖端点，仍由训练和所选路径决定。

### 速度与去噪

线性路径还给出两个特别实用的恒等式。对固定端点有

\[
x_0=x_t-tu_t,
\qquad
\epsilon=x_t+(1-t)u_t.
\]

将 \(u_t=\epsilon-x_0\) 代入即可验证。网络输出边缘速度时，同样可以得到相应的条件均值：

\[
\widehat x_0=x_t-tv_\theta(x_t,t),
\qquad
\widehat\epsilon=x_t+(1-t)v_\theta(x_t,t).
\]

在理想最优场下，它们分别等于 \(\mathbb E[x_0\mid x_t]\) 与 \(\mathbb E[\epsilon\mid x_t]\)。这使速度预测也能用于观察当前状态对应的干净图估计，而不需要借用扩散方差保持路径中的换算。

但 \(\widehat x_0\) 仍是固定时间的条件均值。直接在高噪声时间计算一次它，通常不等于完成了分布采样。在线性路径的噪声端，若端点独立，数据的条件均值可能只剩整体或条件类别的平均，而不能表达所有图像的多样性。ODE通过连续改变状态与条件来源，才组织出完整输运。

假设速度预测误差为 \(\delta v\)，上述两种恢复量的误差满足

\[
\delta x_0=-t\,\delta v,
\qquad
\delta\epsilon=(1-t)\,\delta v.
\]

因此，在不同时间直接比较数据、噪声和速度的均方误差，会隐含不同的时间权重。代数上能换算目标，不代表保持同一数值权重就得到相同的训练问题。这与第4章不同扩散参数化之间的关系相呼应，也是第28章进一步讨论目标权重的基础。

最后，Euler从 \(t\) 一步走到0时恰好得到 \(x_t-tv_\theta(x_t,t)\)。这个形式与干净数据估计相同，但一步准确性仍要求该段场能被当前速度充分代表；仅凭等式形式，不能推导普通流模型已经具备高质量的一步生成能力。


## 9.7 耦合

路径不仅由系数决定，还由端点怎样配对决定。耦合 \(\pi(x_0,\epsilon)\) 是数据与噪声的联合分布，要求两个边缘分别等于目标数据分布与先验分布。满足边缘约束的联合分布不止一种。

独立耦合写成

\[
\pi(x_0,\epsilon)=p_{\mathrm{data}}(x_0)p_{\mathrm{prior}}(\epsilon).
\]

分别随机采样图像和噪声即可实现，不需要额外匹配。条件路径可能在中间区域产生不同方向的监督，网络学到它们的后验平均。这个现象影响速度场的复杂程度，但不意味着独立耦合在理论上不能输运正确分布。

另一条路线是依据代价选择配对。例如在一个batch中寻找排列 \(\rho\)，尽量减小

\[
\sum_i\|x_0^{(i)}-\epsilon^{(\rho(i))}\|_2^2.
\]

排列保留了该batch两端样本的经验边缘，改变对应关系。它可以作为近似最优传输的训练构造，但单batch匹配不等于求得整个总体分布的精确最优耦合；结果受batch大小、距离定义和采样影响。

在latent中，欧氏距离还是表示坐标中的距离，未必与人类感知或主体身份差异一致。用较短路径组织监督并不直接保证更高的语义质量。

一旦端点不再独立，本节之前通过独立高斯扰动得到的条件高斯分数公式就不能不加检查地照搬。连续性方程与条件速度回归仍适用，但 \(p_t(x\mid x_0)\) 可能已不是原来的高斯。

## 9.8 Rectified Flow

Rectified Flow以线性端点插值和速度回归为核心，与前面的线性条件流匹配有紧密联系。最初就可以用独立的数据、噪声配对训练基础模型，并不要求先有另一个已经训练好的教师。

“每对端点的训练路径是直线”与“学到的ODE轨迹是直线”是不同陈述。网络学习边缘速度，沿生成轨迹看到的条件来源分布会变化，因此实际积分路径可以弯曲。Rectified Flow进一步研究怎样改善耦合与输运，Reflow是其中的重要操作。

设已经训练出一个流模型，从噪声 \(\epsilon\) 积分到数据端，得到映射

\[
\widetilde x_0=\Phi_{1\to0}^{\mathrm{old}}(\epsilon).
\]

旧模型把每个噪声与其生成结果对应起来，形成新的耦合。再用这对端点构造

\[
\widetilde x_t=(1-t)\widetilde x_0+t\epsilon,
\]

训练新模型

\[
\mathcal L_{\mathrm{reflow}}=
\mathbb E\left[
\|v_{\theta'}(\widetilde x_t,t)
-(\epsilon-\widetilde x_0)\|_2^2
\right].
\]

这就是一轮Reflow。旧模型生成端点时冻结参数，采集配对后，新模型仍采用一次随机时间的回归。训练新模型不需要把梯度穿过旧模型的整条积分过程。

Reflow改变监督端点的对应关系，目标是让输运更容易由简单路径近似。在相应理想条件下可分析边缘保持与传输代价，但实际新模型是否得到更直、更易积分的轨迹，仍取决于旧模型质量、端点生成精度和新模型拟合。

若旧模型的输出分布已经偏离真实数据，新配对的数据端来自旧模型生成分布，不能自动视为真实数据分布。多轮Reflow也不会无条件地修复所有生成错误。

## 9.9 少步生成

一条几何上笔直的轨迹，仍可以沿时间忽快忽慢。Euler一步近似使用初始速度乘以整个时间区间，要想准确，需要沿途速度变化足够小；只讨论几何弯曲程度还不够。

沿轨迹 \(\dot X_t=v(X_t,t)\) 求导，得到加速度

\[
\ddot X_t=
\partial_t v(X_t,t)+J_xv(X_t,t)v(X_t,t).
\]

它正是第8章Euler局部误差中出现的高阶项。接近匀速直线意味着这项较小，因而适合少步近似；实际模型还需要考虑端点误差和条件引导后的场变化。

Reflow通过改变训练配对与场影响轨迹；高阶求解器在既定场上减少数值误差；蒸馏则让学生学习教师的多步映射或其他目标。这三者作用于不同环节，可以组合，但不能把“使用Flow Matching”直接等同于“天然一步生成”。

本章只建立Reflow的基本知识。少步蒸馏、一致性和DMD等训练方法在第七部分展开，不提前塞进最小图像生成系统。具体模型的少步能力要看训练版本和配置，而不是只看它属于扩散还是流。

## 9.10 图像系统

现在把状态换成第5章的latent \(z_0=s(z_{\mathrm{raw}}-m)\)，加入第7章的文本特征 \(C(c)\)。条件流训练写成

\[
z_t=(1-t)z_0+t\epsilon,
\qquad
\mathcal L=\mathbb E\|v_\theta(z_t,t,C(c))-(\epsilon-z_0)\|_2^2.
\]

VAE和文字编码器仍可冻结，条件丢弃仍可使用。下面以相同接口完成一次训练损失：

```python
def conditional_flow_loss(model, vae, text_encoder, images, captions,
                          scale, shift=0.0, drop_probability=0.1):
    batch_size = images.shape[0]
    with torch.no_grad():
        mean, logvar = vae.encode(images)
        raw = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
        clean = scale * (raw - shift)
        cond = text_encoder(captions)
        empty = text_encoder([""] * batch_size)
        drop = torch.rand(batch_size, device=clean.device) < drop_probability
        mask = drop.reshape(batch_size, *([1] * (cond.ndim - 1)))
        cond = torch.where(mask, empty, cond)

    time = torch.rand(batch_size, device=clean.device)
    t = time.reshape(batch_size, *([1] * (clean.ndim - 1)))
    noise = torch.randn_like(clean)
    state = (1 - t) * clean + t * noise
    prediction = model(state, time, cond)
    return (prediction - (noise - clean)).square().mean()
```

生成时使用条件速度。若模型训练过空条件分支，可用

\[
\widehat v=v_u+w(v_c-v_u)
\]

形成引导场，再执行ODE更新。这个组合直接作用于速度，不需要先把速度当噪声送入DDPM。

```python
@torch.no_grad()
def generate_flow(model, vae, text_encoder, captions, initial_noise,
                  time_grid, scale, shift=0.0, guidance=1.0):
    state = initial_noise.clone()
    cond = text_encoder(captions)
    empty = text_encoder([""] * len(captions))
    for current, following in zip(time_grid[:-1], time_grid[1:]):
        time = torch.full((state.shape[0],), float(current), device=state.device)
        vc = model(state, time, cond)
        if guidance == 1.0:
            velocity = vc
        else:
            vu = model(state, time, empty)
            velocity = vu + guidance * (vc - vu)
        state = state + (float(following) - float(current)) * velocity
    return vae.decode(state / scale + shift)
```

此处时间网格从1递减到0。文本编码在循环前完成，VAE解码在循环后完成，与第7章相同。若改用Heun，两次速度评估都应使用对应时间、当前或预测状态以及相同的条件引导规则。

有些模型把引导强度作为额外网络条件，通过专门训练减少外部两分支计算。那需要模型本身支持，不能把普通CFG函数的两次调用直接删去。相关适配与蒸馏在后面讨论。

| 环节 | 第7章的扩散Pipeline | 本章的线性流Pipeline |
|---|---|---|
| 图像表示 | VAE编码与固定尺度变换 | 复用相同表示流程 |
| 训练中间状态 | \(a_tz_0+b_t\epsilon\)，使用noise schedule | \((1-t)z_0+t\epsilon\) |
| 网络目标 | 噪声，或配套的数据、\(v\) 参数化 | 路径速度 \(\epsilon-z_0\) |
| 时间输入 | 配套的扩散时间标签 | 配套的连续流时间标签 |
| 引导 | 组合匹配参数化的预测 | 组合速度预测 |
| 更新 | DDPM、DDIM或匹配的连续求解 | 求解速度ODE |
| 输出 | 逆尺度变换与VAE解码 | 复用相同解码流程 |

复用组件不等于复用一个未经重新训练的噪声预测检查点。网络权重学习的是指定路径与目标；若希望把某个扩散网络严格转换为速度场，需要使用第8章或本章的匹配换算，而不是直接替换采样函数。

## 9.11 可逆与似然

Flow Matching中的“Flow”与归一化流有联系。传统离散归一化流通常通过可逆层组织变换，并用Jacobian行列式计算密度。连续归一化流则通过ODE定义变换，其密度沿轨迹满足

\[
\frac{\mathrm d}{\mathrm dt}\log p_t(X_t)
=-\nabla_x\cdot v(X_t,t).
\]

Flow Matching提供了一种训练连续速度场的方法：用路径回归代替训练时反复积分并计算似然。骨干每一层不要求可逆，基础训练损失也不需要显式计算上述散度。

在ODE存在唯一、能够双向延拓等条件成立的区间内，完整流映射具有可逆性。它来自轨迹的唯一性，不来自每个网络层单独可逆。有限步数值积分一般不保证精确往返，VAE的有损编码与解码也不因latent流可逆就自动可逆。

如果要评估连续流的似然，仍需要沿路径求解状态与密度变化，并处理散度计算等成本。训练不使用似然，不意味着模型在数学上与密度变换完全无关；也不意味着采样代码已经完成了精确似然计算。

## 9.12 方法关系

至此可以把第二部分的知识放在同一张系统图中理解。Diffusion给出加噪、回归与反向更新，LDM选择生成所在的表示，U-Net或DiT实现预测函数，文字条件与CFG影响生成内容，调度器或ODE求解器组织多次预测，VAE解码器负责输出图像。

Flow Matching改变的是连续路径的构造与速度的学习方式，不需要把前面学过的表示和条件组件全部推翻。第8章已经说明，扩散也可以导出速度ODE；本章又说明，适当高斯路径的速度与分数可以换算。方法之间存在联系，同时各自的训练定义仍需讲清。

第三部分接着讨论图像控制、编辑和主体适配。第四部分再介绍自回归、MaskGIT、MAR及统一模型，展示表示、位置预测与连续生成的不同组合。关注模型训练与采样成本时，可以继续阅读第七部分。

## 延伸阅读

- Lipman et al. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
- Liu et al. [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003).
- Albergo and Vanden-Eijnden. [Building Normalizing Flows with Stochastic Interpolants](https://arxiv.org/abs/2209.15571).
