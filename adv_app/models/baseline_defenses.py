"""
Baseline adversarial defenses for comparison against MimicDiffusion.

These are the cheap, classical "input transformation" defenses commonly used
as sanity baselines in the robustness literature -- Guo et al. (2018) and
Xu et al. (2018). They operate purely in pixel space and do not require a
learned generative prior. If diffusion-based purification meaningfully beats
them, the diffusion approach is doing real work.

Each function takes a batch of *normalised* CIFAR-100 tensors (the same
tensor format the classifier consumes) and returns the same shape after
applying the defense in raw [0,1] pixel space, then re-normalising.
"""
from __future__ import annotations

import io
import torch
import torch.nn.functional as F
from PIL import Image

from models.classifier import CIFAR100_MEAN, CIFAR100_STD


# --- normalise <-> pixel-space helpers --------------------------------------

def _denorm(x: torch.Tensor) -> torch.Tensor:
    """Normalised tensor -> [0,1] pixel-space tensor."""
    mean = torch.tensor(CIFAR100_MEAN, device=x.device).view(1, 3, 1, 1)
    std  = torch.tensor(CIFAR100_STD,  device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def _renorm(x: torch.Tensor) -> torch.Tensor:
    """[0,1] pixel-space -> normalised tensor."""
    mean = torch.tensor(CIFAR100_MEAN, device=x.device).view(1, 3, 1, 1)
    std  = torch.tensor(CIFAR100_STD,  device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# --- defenses ---------------------------------------------------------------

def gaussian_blur_defense(x: torch.Tensor, sigma: float = 1.0, k: int = 5) -> torch.Tensor:
    """Low-pass filter the adversarial perturbation away. sigma=1.0, k=5 are
    typical mild settings; raising sigma destroys clean-image detail."""
    p = _denorm(x)
    coords = torch.arange(k, device=x.device).float() - (k - 1) / 2
    g  = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g  = (g / g.sum()).view(1, 1, k)
    g2 = (g.view(1, 1, k, 1) * g.view(1, 1, 1, k))
    g2 = g2.expand(3, 1, k, k).contiguous()           # depthwise kernel
    p  = F.conv2d(p, g2, padding=k // 2, groups=3)
    return _renorm(p.clamp(0.0, 1.0))


def bit_depth_reduce(x: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Quantise pixel intensities to `bits` per channel. Erases the small,
    pixel-level perturbations that L_inf attacks rely on (Xu et al. 2018)."""
    p = _denorm(x)
    levels = (1 << bits) - 1
    p = torch.round(p * levels) / levels
    return _renorm(p)


def jpeg_compress_defense(x: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """JPEG re-encode at the given quality. Lossy block-DCT compression
    destroys high-frequency adversarial signal (Guo et al. 2018)."""
    p = _denorm(x).detach().cpu()
    out = torch.empty_like(p)
    for i in range(p.shape[0]):
        img = (p[i].permute(1, 2, 0).numpy() * 255.0).astype("uint8")
        pil = Image.fromarray(img)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        rec = Image.open(buf).convert("RGB")
        t = torch.tensor(list(rec.getdata()), dtype=torch.float32).view(32, 32, 3) / 255.0
        out[i] = t.permute(2, 0, 1)
    return _renorm(out.to(x.device))


BASELINES = {
    "Gaussian blur (sigma=1)":   lambda x: gaussian_blur_defense(x, sigma=1.0),
    "Bit-depth reduce (3 bits)": lambda x: bit_depth_reduce(x, bits=3),
    "JPEG re-encode (q=75)":     lambda x: jpeg_compress_defense(x, quality=75),
}
