"""Content-cancelling spectral descriptors.

The obstacle in blind MTF estimation is that the observed spectrum is the
*product* of the scene spectrum and the lens MTF:

    log |I_obs(f)| = log |I_scene(f)| + log MTF(f)

so a soft patch of sky and a sharp patch behind a bad lens look alike.  Two
normalisations attack that, and both are cheap and exact enough to be worth
doing in closed form rather than hoping a network discovers them:

1.  **Anchor subtraction.**  Subtracting the log-spectrum at a low reference
    frequency removes the scene's overall energy scale (and any per-channel
    gain), leaving the *shape* of the roll-off.  Natural-image spectra are close
    to ``1/f^a`` with a narrow spread of ``a``, so what remains is dominated by
    the MTF.

2.  **Chromatic ratio.**  R, G and B see the *same* scene through *different*
    MTFs.  Therefore

        log|I_R(f)| - log|I_G(f)| = log MTF_R(f) - log MTF_G(f)

    *exactly*, with the scene cancelling -- no natural-image assumption at all.
    This is the strongest scene-independent aberration cue available in a single
    RGB frame, and it is what makes chromatic and off-axis aberration separable
    from ordinary defocus.

Everything here is differentiable and runs on the training device.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch
import torch.nn.functional as F

from .config import FeatureConfig


# --------------------------------------------------------------------------- #
# polar frequency binning
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=16)
def _polar_bins(
    size: int, n_rho: int, n_theta: int
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Flat bin index and per-bin normaliser for an ``size x size`` FFT plane.

    Frequencies are in cycles/pixel; only ``|f| <= 0.5`` (up to Nyquist) is kept,
    and orientation is folded onto ``[0, pi)`` because a real signal's spectrum
    is conjugate-symmetric.
    """
    freq = torch.fft.fftshift(torch.fft.fftfreq(size))
    fy = freq.view(-1, 1).expand(size, size)
    fx = freq.view(1, -1).expand(size, size)
    rho = torch.sqrt(fy**2 + fx**2)
    theta = torch.atan2(fy, fx) % math.pi

    rho_idx = torch.clamp((rho / 0.5 * n_rho).long(), 0, n_rho - 1)
    theta_idx = torch.clamp((theta / math.pi * n_theta).long(), 0, n_theta - 1)
    flat = rho_idx * n_theta + theta_idx

    # Drop DC and anything past Nyquist so the bins carry only usable evidence.
    valid = (rho > 1e-8) & (rho <= 0.5)
    flat = torch.where(valid, flat, torch.full_like(flat, n_rho * n_theta))

    n_bins = n_rho * n_theta
    counts = torch.zeros(n_bins + 1)
    counts.scatter_add_(0, flat.reshape(-1), torch.ones(size * size))
    return flat.reshape(-1), counts.clamp_min(1.0), n_bins


@lru_cache(maxsize=16)
def _hann2d(size: int) -> torch.Tensor:
    w = torch.hann_window(size, periodic=False)
    return (w.view(-1, 1) * w.view(1, -1)).unsqueeze(0).unsqueeze(0)


def polar_log_spectrum(patches: torch.Tensor, cfg: FeatureConfig) -> torch.Tensor:
    """Polar-binned log power spectrum.

    Args:
        patches: ``[B, C, P, P]`` in [0, 1].
    Returns:
        ``[B, C, n_rho, n_theta]``.
    """
    b, c, ph, pw = patches.shape
    if ph != pw:
        raise ValueError(f"patches must be square, got {ph}x{pw}")
    x = patches - patches.mean(dim=(-2, -1), keepdim=True)
    if cfg.window:
        x = x * _hann2d(ph).to(x.device, x.dtype)

    spec = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
    power = spec.real**2 + spec.imag**2
    logp = torch.log(power + cfg.eps)

    flat, counts, n_bins = _polar_bins(ph, cfg.n_rho, cfg.n_theta)
    flat = flat.to(x.device)
    counts = counts.to(x.device, logp.dtype)

    flatp = logp.reshape(b * c, ph * pw)
    acc = torch.zeros(b * c, n_bins + 1, device=x.device, dtype=logp.dtype)
    acc.scatter_add_(1, flat.unsqueeze(0).expand(b * c, -1), flatp)
    acc = acc / counts.unsqueeze(0)
    return acc[:, :n_bins].reshape(b, c, cfg.n_rho, cfg.n_theta)


# --------------------------------------------------------------------------- #
# descriptor
# --------------------------------------------------------------------------- #
def spectral_descriptor(patches: torch.Tensor, cfg: FeatureConfig) -> torch.Tensor:
    """Scene-cancelling spectral descriptor of a batch of RGB patches.

    Args:
        patches: ``[B, 3, P, P]`` in [0, 1].
    Returns:
        ``[B, D]`` with ``D = descriptor_dim(cfg)``.
    """
    spec = polar_log_spectrum(patches, cfg)  # [B, 3, n_rho, n_theta]
    anchor = cfg.anchor_bin if cfg.normalise_anchor else None

    def anchored(x: torch.Tensor) -> torch.Tensor:
        if anchor is None:
            return x
        idx = min(max(anchor, 0), x.shape[-2] - 1)
        return x - x[..., idx : idx + 1, :]

    lum = anchored(spec.mean(dim=1))  # [B, n_rho, n_theta]
    parts = [lum.flatten(1)]

    if cfg.use_chroma_ratio:
        # Exact scene cancellation: only the MTF ratio survives.
        rg = anchored(spec[:, 0] - spec[:, 1])
        bg = anchored(spec[:, 2] - spec[:, 1])
        parts.extend([rg.flatten(1), bg.flatten(1)])

    # Scalar context so the aggregator can discount evidence-poor patches.
    grad = gradient_energy(patches)
    stats = torch.stack(
        [
            torch.log(grad + cfg.eps),
            patches.mean(dim=(1, 2, 3)),
            patches.std(dim=(1, 2, 3)),
            spec.mean(dim=(1, 2, 3)),
        ],
        dim=1,
    )
    parts.append(stats)
    return torch.cat(parts, dim=1)


def descriptor_dim(cfg: FeatureConfig) -> int:
    per_map = cfg.n_rho * cfg.n_theta
    n_maps = 1 + (2 if cfg.use_chroma_ratio else 0)
    return n_maps * per_map + 4


def gradient_energy(patches: torch.Tensor) -> torch.Tensor:
    """Mean absolute finite-difference energy of each patch (``[B]``)."""
    grey = patches.mean(dim=1, keepdim=True)
    dx = (grey[..., :, 1:] - grey[..., :, :-1]).abs().mean(dim=(1, 2, 3))
    dy = (grey[..., 1:, :] - grey[..., :-1, :]).abs().mean(dim=(1, 2, 3))
    return 0.5 * (dx + dy)


def gradient_energy_map(image: torch.Tensor, block: int) -> torch.Tensor:
    """Per-block gradient energy of a ``[3, H, W]`` image, for patch selection."""
    grey = image.mean(dim=0, keepdim=True).unsqueeze(0)
    dx = F.pad((grey[..., :, 1:] - grey[..., :, :-1]).abs(), (0, 1))
    dy = F.pad((grey[..., 1:, :] - grey[..., :-1, :]).abs(), (0, 0, 0, 1))
    energy = 0.5 * (dx + dy)
    return F.avg_pool2d(energy, kernel_size=block, stride=block)[0, 0]


__all__ = [
    "polar_log_spectrum",
    "spectral_descriptor",
    "descriptor_dim",
    "gradient_energy",
    "gradient_energy_map",
]
