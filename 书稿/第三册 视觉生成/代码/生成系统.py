"""第4—9章的数值组件。需要PyTorch；模型、编码器与权重由调用方提供。

扩散系数数组包含索引0：beta[0]=0，alpha_bar[0]=1。
连续流时间统一采用数据0、噪声1，采样网格严格递减。
"""
import math
import torch


def vp_schedule(total_steps, kind="linear", device=None, dtype=torch.float32):
    """线性日程沿用1000步时1e-4到0.02；余弦按累计信号比构造。"""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if kind == "linear":
        beta = torch.linspace(1e-4, 0.02, total_steps, device=device, dtype=dtype)
    elif kind == "cosine":
        times = torch.arange(total_steps + 1, device=device, dtype=torch.float64)
        cumulative = torch.cos((times / total_steps + 0.008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(0, 0.999).to(dtype)
    else:
        raise ValueError("unknown schedule")
    beta = torch.cat([beta.new_zeros(1), beta])
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(0)


def extract(values, time, state):
    shape = (time.shape[0],) + (1,) * (state.ndim - 1)
    return values[time].reshape(shape).to(state.dtype)


def q_sample(clean, noise, time, alpha_bar):
    signal = extract(alpha_bar.sqrt(), time, clean)
    sigma = extract((1 - alpha_bar).sqrt(), time, clean)
    return signal * clean + sigma * noise


def prediction_to_pair(state, prediction, alpha_bar_t, prediction_type="epsilon"):
    """返回(clean, epsilon)。时间系数应为标量或已能广播的张量。"""
    signal = alpha_bar_t.sqrt()
    sigma = (1 - alpha_bar_t).sqrt()
    if prediction_type == "epsilon":
        return (state - sigma * prediction) / signal, prediction
    if prediction_type == "sample":
        return prediction, (state - signal * prediction) / sigma
    if prediction_type == "v_prediction":
        return signal * state - sigma * prediction, sigma * state + signal * prediction
    raise ValueError("unknown prediction type")


def ddpm_step(state, epsilon, time, beta, alpha, alpha_bar, noise=None):
    """相邻时间更新，固定后验方差，time必须在1..T。"""
    if not 1 <= time < len(beta):
        raise ValueError("invalid DDPM time")
    mean = (state - beta[time] * epsilon / (1 - alpha_bar[time]).sqrt()) / alpha[time].sqrt()
    if time == 1:
        return mean
    variance = beta[time] * (1 - alpha_bar[time - 1]) / (1 - alpha_bar[time])
    if noise is None:
        noise = torch.randn_like(state)
    return mean + variance.sqrt() * noise


def ddim_step(state, epsilon, time, next_time, alpha_bar, eta=0.0, noise=None):
    if not 0 <= next_time < time < len(alpha_bar):
        raise ValueError("DDIM requires 0 <= next_time < time <= T")
    if not 0 <= eta <= 1:
        raise ValueError("this implementation uses eta in [0, 1]")
    current, following = alpha_bar[time], alpha_bar[next_time]
    clean = (state - (1 - current).sqrt() * epsilon) / current.sqrt()
    variance = eta ** 2 * (1 - following) / (1 - current) * (1 - current / following)
    result = following.sqrt() * clean + (1 - following - variance).clamp_min(0).sqrt() * epsilon
    if eta != 0 and next_time != 0:
        if noise is None:
            noise = torch.randn_like(state)
        result = result + variance.sqrt() * noise
    return result


def discrete_grid(total_steps, updates):
    """返回updates+1个索引，包括噪声起点和数据端0。"""
    if not 1 <= updates <= total_steps:
        raise ValueError("updates must be in 1..total_steps")
    return torch.linspace(total_steps, 0, updates + 1).round().long().tolist()


def guided_prediction(model, state, time, cond, empty, guidance=1.0):
    if guidance == 1.0:
        return model(state, time, cond)
    if guidance == 0.0:
        return model(state, time, empty)
    uncond = model(state, time, empty)
    return uncond + guidance * (model(state, time, cond) - uncond)


def _decreasing_grid(grid):
    values = [float(value) for value in grid]
    if len(values) < 2 or not all(a > b for a, b in zip(values[:-1], values[1:])):
        raise ValueError("time grid must be strictly decreasing")
    return values


@torch.no_grad()
def sample_diffusion(model, initial_noise, alpha_bar, grid, cond, empty,
                     guidance=1.0, prediction_type="epsilon", eta=0.0):
    values = _decreasing_grid(grid)
    if values[-1] != 0 or values[0] >= len(alpha_bar) or any(v != int(v) for v in values):
        raise ValueError("invalid diffusion grid")
    state = initial_noise.clone()
    for current, following in zip(values[:-1], values[1:]):
        current, following = int(current), int(following)
        time = torch.full((state.shape[0],), current, device=state.device, dtype=torch.long)
        prediction = guided_prediction(model, state, time, cond, empty, guidance)
        _, epsilon = prediction_to_pair(state, prediction, alpha_bar[current], prediction_type)
        state = ddim_step(state, epsilon, current, following, alpha_bar, eta)
    return state


def euler_step(field, state, time, next_time):
    return state + (next_time - time) * field(state, time)


def heun_step(field, state, time, next_time):
    step = next_time - time
    start = field(state, time)
    proposal = state + step * start
    end = field(proposal, next_time)
    return state + 0.5 * step * (start + end)


@torch.no_grad()
def sample_flow(model, initial_noise, grid, cond, empty, guidance=1.0, method="euler"):
    values = _decreasing_grid(grid)
    if values[0] != 1 or values[-1] != 0:
        raise ValueError("flow grid must start at 1 and end at 0")
    if method not in ("euler", "heun"):
        raise ValueError("unknown ODE method")

    def field(state, scalar_time):
        time = torch.full((state.shape[0],), scalar_time, device=state.device)
        return guided_prediction(model, state, time, cond, empty, guidance)

    state = initial_noise.clone()
    update = euler_step if method == "euler" else heun_step
    for current, following in zip(values[:-1], values[1:]):
        state = update(field, state, current, following)
    return state


def conditional_loss(model, clean, cond, empty, *, mode, alpha_bar=None,
                     drop_probability=0.1, time=None, noise=None):
    """clean已完成VAE编码和尺度变换；不在此函数中冻结model。"""
    if not 0 <= drop_probability <= 1:
        raise ValueError("invalid drop probability")
    batch_size = clean.shape[0]
    mask = (torch.rand(batch_size, device=clean.device) < drop_probability)
    mask = mask.reshape(batch_size, *([1] * (cond.ndim - 1)))
    condition = torch.where(mask, empty, cond)
    if noise is None:
        noise = torch.randn_like(clean)
    if mode == "diffusion":
        if alpha_bar is None:
            raise ValueError("diffusion requires alpha_bar")
        if time is None:
            time = torch.randint(1, len(alpha_bar), (batch_size,), device=clean.device)
        state = q_sample(clean, noise, time, alpha_bar)
        target = noise
    elif mode == "flow":
        if time is None:
            time = torch.rand(batch_size, device=clean.device)
        t = time.reshape(batch_size, *([1] * (clean.ndim - 1)))
        state = (1 - t) * clean + t * noise
        target = noise - clean
    else:
        raise ValueError("unknown training mode")
    return (model(state, time, condition) - target).square().mean()


@torch.no_grad()
def encode_latent(vae, images, scale, shift=0.0, sample=True):
    mean, logvar = vae.encode(images)
    raw = mean + (0.5 * logvar).exp() * torch.randn_like(mean) if sample else mean
    return scale * (raw - shift)


@torch.no_grad()
def decode_latent(vae, state, scale, shift=0.0):
    return vae.decode(state / scale + shift)
