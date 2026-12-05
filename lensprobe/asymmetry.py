"""Planted-defect experiment: can the estimator detect a decentred element?

The application claim is that a single photograph can flag an asymmetric camera
module.  The AODLibpro designs are all rotationally symmetric by construction, so
that claim cannot be validated on the released data as-is -- there are no
defective modules in it.

What *can* be done exactly is to plant a known defect and see whether it is
recovered.  Cascading a second blur onto an already-aberrated image is exact in
the frequency domain:

    MTF_total(f) = MTF_lens(f) . MTF_extra(f)

so an extra Gaussian of width ``s(r, phi)`` gives a perturbed ground-truth table
in closed form -- multiply the SFR dims by ``exp(-2 pi^2 s^2 f^2)`` and combine
the widths in quadrature.  No simulator, no lens redesign, and it works on the
real released renders rather than only on the synthetic fixture.

The planted field is

    s(r, phi) = amplitude . r^2 . (1 + cos(k (phi - phase))) / 2

with ``k = 1`` for a decentre-like defect (one side of the frame soft) and
``k = 2`` for a tilt/astigmatism-like one (two opposite corners soft).  It
vanishes on axis, which is what a real assembly error does.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from .metrics import azimuthal_orders, mtf50
from .polar import polar_of
from .synth import FWHM_PER_SIGMA, blur_with_sigma_map


def defect_sigma(
    r: np.ndarray, phi: np.ndarray, amplitude: float, order: int, phase: float
) -> np.ndarray:
    """Extra PSF width (pixels) produced by the planted defect."""
    lobe = 0.5 * (1.0 + np.cos(order * (phi - phase)))
    return float(amplitude) * (r**2) * lobe


def perturb_table(
    table: torch.Tensor,
    n_sfr: int,
    amplitude: float,
    order: int = 1,
    phase: float = 0.0,
) -> torch.Tensor:
    """Ground-truth table of the same lens plus the planted defect.

    Exact: MTFs multiply under cascaded blur and Gaussian widths add in
    quadrature, so no approximation enters the label.
    """
    n_field, n_angle = table.shape[0], table.shape[1]
    r = np.linspace(0.0, 1.0, n_field)
    phi = (np.arange(n_angle) + 0.5) * (2.0 * math.pi / n_angle)
    rr, pp = np.meshgrid(r, phi, indexing="ij")
    sigma = defect_sigma(rr, pp, amplitude, order, phase)  # [F, A]

    freqs = np.linspace(0.0, 0.5, n_sfr)
    extra_mtf = np.exp(-2.0 * (math.pi**2) * (sigma[..., None] ** 2) * (freqs**2))

    out = table.clone()
    out[..., :n_sfr] = out[..., :n_sfr] * torch.from_numpy(extra_mtf).float()
    if table.shape[-1] > n_sfr:
        base = out[..., n_sfr:] / FWHM_PER_SIGMA
        extra = torch.from_numpy(sigma).float().unsqueeze(-1)
        out[..., n_sfr:] = torch.sqrt(base**2 + extra**2) * FWHM_PER_SIGMA
    return out


def perturb_image(
    image: torch.Tensor,
    amplitude: float,
    order: int = 1,
    phase: float = 0.0,
    n_levels: int = 10,
) -> torch.Tensor:
    """Apply the same planted defect to a ``[3, H, W]`` image in [0, 1]."""
    _, h, w = image.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r, ang_deg = polar_of(yy, xx, h, w)
    sigma = defect_sigma(r, np.deg2rad(ang_deg), amplitude, order, phase)
    sigma_map = np.repeat(sigma[None], 3, axis=0)
    blurred = blur_with_sigma_map(
        image.permute(1, 2, 0).numpy(), sigma_map, n_levels=n_levels
    )
    return torch.from_numpy(blurred).permute(2, 0, 1).contiguous()


def asymmetry_score(
    table: torch.Tensor,
    n_sfr: int,
    outer_from: float = 0.6,
    orders: Sequence[int] = (1, 2),
) -> float:
    """Scalar defect statistic: outer-field azimuthal amplitude, relative.

    The same quantity the optical health report shows, reduced to one number so a
    detection ROC can be computed against it.

    ``orders`` must name orders the data can carry.  On the released tables
    orders 1 and 2 are identically zero, so scoring them returns 0.0000 for every
    lens -- including deliberately defective ones -- and the ROC becomes noise.
    Pass ``cfg.loss.asymmetry_orders`` (``[4, 8]`` for this release).
    """
    m = mtf50(table[..., :n_sfr])
    orders = azimuthal_orders(m, orders=tuple(orders))
    outer = slice(int(outer_from * m.shape[0]), m.shape[0])
    corner = float(m.mean(dim=-1)[-1])
    return float(orders[outer].mean()) / max(corner, 1e-4)


def roc_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """AUC via the Mann-Whitney statistic (ties counted as half)."""
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    equal = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * equal) / (pos.size * neg.size))


def detection_rate(positive: np.ndarray, negative: np.ndarray, fpr: float = 0.05) -> float:
    """True-positive rate at the threshold that gives ``fpr`` on the controls."""
    pos = np.asarray(positive, dtype=np.float64)
    neg = np.asarray(negative, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    threshold = float(np.quantile(neg, 1.0 - fpr))
    return float((pos > threshold).mean())


__all__ = [
    "defect_sigma",
    "perturb_table",
    "perturb_image",
    "asymmetry_score",
    "roc_auc",
    "detection_rate",
]
