"""书稿中的基础算子；只使用 CPU 也可验证，不包含模型训练或预训练权重。"""

import torch
from torch import Tensor


def vp_from_v(x: Tensor, v: Tensor, a: Tensor, b: Tensor):
    """要求 a²+b²=1；v 是扩散 v 参数化，而非一般流速度。"""
    return a * x - b * v, b * x + a * v


def ddpm_step(
    x: Tensor,
    eps: Tensor,
    alpha: Tensor,
    beta: Tensor,
    alpha_bar: Tensor,
    variance: Tensor,
    noise: Tensor,
    final: bool = False,
) -> Tensor:
    mean = (x - beta / (1 - alpha_bar).sqrt() * eps) / alpha.sqrt()
    return mean if final else mean + variance.sqrt() * noise


def ddim_step(
    x: Tensor,
    eps: Tensor,
    alpha_bar_t: Tensor,
    alpha_bar_s: Tensor,
    eta: float,
    noise: Tensor,
) -> Tensor:
    """从较大训练索引 t 走向较小索引 s；当前 alpha_bar_t 必须为正。"""
    x0 = (x - (1 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt()
    sigma2 = eta**2 * (1 - alpha_bar_s) / (1 - alpha_bar_t)
    sigma2 = sigma2 * (1 - alpha_bar_t / alpha_bar_s)
    direction = (1 - alpha_bar_s - sigma2).clamp_min(0).sqrt()
    return alpha_bar_s.sqrt() * x0 + direction * eps + sigma2.sqrt() * noise


def euler_step(field, x: Tensor, t: float, t_next: float) -> Tensor:
    return x + (t_next - t) * field(x, t)


def heun_step(field, x: Tensor, t: float, t_next: float) -> Tensor:
    h = t_next - t
    first = field(x, t)
    proposal = x + h * first
    second = field(proposal, t_next)
    return x + 0.5 * h * (first + second)


def patchify(z: Tensor, ph: int = 2, pw: int = 2) -> Tensor:
    b, c, h, w = z.shape
    if ph <= 0 or pw <= 0 or h % ph or w % pw:
        raise ValueError("patch dimensions must divide the spatial dimensions")
    z = z.reshape(b, c, h // ph, ph, w // pw, pw)
    return z.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // ph) * (w // pw), c * ph * pw)


def unpatchify(tokens: Tensor, channels: int, height: int, width: int, ph: int = 2, pw: int = 2) -> Tensor:
    b, length, features = tokens.shape
    if ph <= 0 or pw <= 0 or height % ph or width % pw:
        raise ValueError("patch dimensions must divide the spatial dimensions")
    if length != (height // ph) * (width // pw) or features != channels * ph * pw:
        raise ValueError("token shape does not match the requested grid")
    z = tokens.reshape(b, height // ph, width // pw, channels, ph, pw)
    return z.permute(0, 3, 1, 4, 2, 5).reshape(b, channels, height, width)


def causal_mask(length: int, device=None) -> Tensor:
    """加性注意力掩码：未来位置为负无穷，其余为零。"""
    return torch.full((length, length), float("-inf"), device=device).triu(1)


def masked_cross_entropy(logits: Tensor, labels: Tensor, unknown: Tensor) -> Tensor:
    if unknown.dtype != torch.bool or unknown.shape != labels.shape:
        raise ValueError("unknown must be a boolean mask matching labels")
    if not bool(unknown.any()):
        raise ValueError("at least one target position is required")
    return torch.nn.functional.cross_entropy(logits[unknown], labels[unknown])


def sample_with_probability(logits: Tensor, temperature: float = 1.0, generator=None):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probabilities = (logits / temperature).softmax(-1)
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    sampled = torch.multinomial(flat, 1, generator=generator)
    confidence = flat.gather(1, sampled)
    return sampled.reshape(logits.shape[:-1]), confidence.reshape(logits.shape[:-1])
