"""Metrology metrics.

Restoration papers report PSNR.  This project reports the numbers an optical
engineer would ask for, because the claim being tested is "the estimate is a
*measurement*", not "the pixels look nicer":

``mtf50_mae``
    Absolute error of the 50 % contrast frequency, in cycles/pixel.  This is the
    single number lens datasheets are written in.
``field_rho``
    Spearman correlation between the predicted and true centre-to-corner MTF50
    profile.  Answers "does it get the *shape* of the field right" independently
    of any global scale error -- the question that decides whether a module is
    flagged as tilted.
``asym_mae``
    Error of the first- and second-order azimuthal Fourier amplitudes of the
    MTF50 field.  Order 1 is what a decentred element produces, order 2 is
    astigmatism-like; these are the rotational-symmetry violations that
    manufacturing defects show up as.
``retrieval``
    Nearest-neighbour identification of the lens among a gallery.  Tests whether
    the estimate is a usable *fingerprint*, not just a plausible-looking table.
``coverage``
    Fraction of entries whose true value falls inside the predicted +/- k sigma.
    A calibrated estimator reports 68 % at 1 sigma; anything else means the
    confidence is decoration.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# MTF summaries
# --------------------------------------------------------------------------- #
def sfr_frequencies(n_sfr: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Frequency axis of the SFR dims, in cycles/pixel over ``[0, 0.5]``."""
    return torch.linspace(0.0, 0.5, n_sfr, device=device, dtype=dtype)


def mtf50(curves: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Frequency at which the MTF first drops below ``threshold``.

    Linear interpolation between the bracketing samples; curves that never fall
    below the threshold saturate at Nyquist.  ``curves`` is ``[..., n_sfr]`` and
    the result is ``[...]`` in cycles/pixel.
    """
    n = curves.shape[-1]
    freqs = sfr_frequencies(n, curves.device, curves.dtype)
    below = curves < threshold
    any_below = below.any(dim=-1)
    first = torch.argmax(below.to(torch.int8), dim=-1).clamp(min=1)

    idx = first.unsqueeze(-1)
    hi = torch.gather(curves, -1, idx).squeeze(-1)
    lo = torch.gather(curves, -1, (idx - 1)).squeeze(-1)
    f_hi = freqs[first]
    f_lo = freqs[first - 1]
    denom = (lo - hi).abs().clamp_min(1e-8)
    frac = ((lo - threshold) / denom).clamp(0.0, 1.0)
    interp = f_lo + frac * (f_hi - f_lo)
    return torch.where(any_below, interp, torch.full_like(interp, float(freqs[-1])))


def soft_mtf50(curves: torch.Tensor, tau: float = 0.02, threshold: float = 0.5) -> torch.Tensor:
    """Differentiable MTF50: the measure of ``{f : MTF(f) > threshold}``.

    For a monotone curve this equals the crossing frequency exactly, and it
    stays well behaved (and gradient-carrying) when the prediction wobbles.
    """
    n = curves.shape[-1]
    freqs = sfr_frequencies(n, curves.device, curves.dtype)
    step = float(freqs[1] - freqs[0]) if n > 1 else 0.5
    return torch.sigmoid((curves - threshold) / tau).sum(dim=-1) * step


def azimuthal_orders(field_map: torch.Tensor, orders: Sequence[int] = (1, 2)) -> torch.Tensor:
    """Amplitude of azimuthal Fourier orders of a ``[..., F, A]`` field map.

    Returns ``[..., F, len(orders)]``.  Order 0 (the rotationally symmetric
    part) is deliberately excluded: it is the nominal design, while the higher
    orders are the symmetry breaking that signals a defect.
    """
    a = field_map.shape[-1]
    angles = torch.arange(a, device=field_map.device, dtype=field_map.dtype) * (2 * math.pi / a)
    out = []
    for k in orders:
        cos = (field_map * torch.cos(k * angles)).mean(dim=-1)
        sin = (field_map * torch.sin(k * angles)).mean(dim=-1)
        out.append(2.0 * torch.sqrt(cos**2 + sin**2))
    return torch.stack(out, dim=-1)


# --------------------------------------------------------------------------- #
# correlation helpers
# --------------------------------------------------------------------------- #
def _rank(x: torch.Tensor) -> torch.Tensor:
    """Average ranks along the last axis (ties get the mean rank)."""
    order = torch.argsort(x, dim=-1)
    ranks = torch.empty_like(order, dtype=x.dtype)
    arange = torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    ranks.scatter_(-1, order, arange.expand_as(x))
    return ranks


def pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    num = (a * b).sum(dim=-1)
    den = (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
    return num / den


def spearman(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return pearson(_rank(a), _rank(b))


# --------------------------------------------------------------------------- #
# table metrics
# --------------------------------------------------------------------------- #
def table_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    n_sfr: int,
    sigma: Optional[torch.Tensor] = None,
    asym_orders: Sequence[int] = (1, 2),
) -> Dict[str, float]:
    """Full metrology report for a batch of ``[B, F, A, C]`` tables.

    ``asym_orders`` must name azimuthal orders the *data* can actually carry.
    The released tables are exactly 180-degree periodic, so orders 1 and 2 are
    identically zero there and scoring them would report a constant 0.00000 --
    a dead metric that looks like a perfect one.  Pass
    ``cfg.loss.asymmetry_orders`` (which `configs/blindcac_v2.yaml` sets to
    ``[4, 8]`` on the strength of `lensprobe probe`).
    """
    pred = pred.float()
    gt = gt.float()
    sfr_p, sfr_g = pred[..., :n_sfr], gt[..., :n_sfr]
    fwhm_p, fwhm_g = pred[..., n_sfr:], gt[..., n_sfr:]

    out: Dict[str, float] = {
        "sfr_mae": (sfr_p - sfr_g).abs().mean().item(),
        "sfr_rmse": torch.sqrt(((sfr_p - sfr_g) ** 2).mean()).item(),
    }
    if fwhm_g.shape[-1] > 0:
        out["fwhm_mae_px"] = (fwhm_p - fwhm_g).abs().mean().item()
        out["fwhm_rel"] = (
            ((fwhm_p - fwhm_g).abs() / fwhm_g.abs().clamp_min(1e-3)).mean().item()
        )

    m_p = mtf50(sfr_p)  # [B, F, A]
    m_g = mtf50(sfr_g)
    out["mtf50_mae"] = (m_p - m_g).abs().mean().item()
    out["mtf50_rel"] = ((m_p - m_g).abs() / m_g.clamp_min(1e-4)).mean().item()

    # centre-to-corner profile (azimuth-averaged)
    prof_p = m_p.mean(dim=-1)
    prof_g = m_g.mean(dim=-1)
    out["field_rho"] = spearman(prof_p, prof_g).mean().item()
    out["field_mae"] = (prof_p - prof_g).abs().mean().item()
    # corner is where aberration bites; report it on its own
    out["corner_mtf50_mae"] = (prof_p[..., -1] - prof_g[..., -1]).abs().mean().item()
    out["center_mtf50_mae"] = (prof_p[..., 0] - prof_g[..., 0]).abs().mean().item()

    asym_p = azimuthal_orders(m_p, asym_orders)
    asym_g = azimuthal_orders(m_g, asym_orders)
    out["asym_mae"] = (asym_p - asym_g).abs().mean().item()
    out["asym_orders"] = float(asym_g.abs().mean())  # scale, so a dead metric is visible
    out["asym_rho"] = spearman(
        asym_p.flatten(1), asym_g.flatten(1)
    ).mean().item()

    if sigma is not None:
        err = (m_p - m_g).abs()
        s = sigma.float().clamp_min(1e-8)
        if s.shape != err.shape:
            s = s.reshape(err.shape[0], err.shape[1], -1).expand_as(err)
        out["coverage_1sigma"] = (err <= s).float().mean().item()
        out["coverage_2sigma"] = (err <= 2 * s).float().mean().item()
        out["unc_rho"] = spearman(
            err.flatten(1), s.flatten(1)
        ).mean().item()
    return out


def retrieval_metrics(
    pred: torch.Tensor,
    gallery: torch.Tensor,
    gallery_names: Sequence[str],
    true_names: Sequence[str],
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Nearest-neighbour lens identification in standardised table space.

    Devices are normalised here on purpose.  Callers legitimately hold the
    predictions on CPU (accumulated across batches) and the gallery on the
    training device, and ``torch.cdist`` would raise on the mismatch -- a crash
    that only shows up on a GPU box, at the first validation, hours into a run.

    This is the reference implementation and needs ``pred`` for every image at once:
    for more than a few hundred images use :class:`RetrievalAccumulator`, which
    gives the same answer without holding the predictions (see its docstring for
    what holding them cost).
    """
    p = pred.reshape(pred.shape[0], -1).float()
    g = gallery.reshape(gallery.shape[0], -1).float().to(p.device)
    p = (p - p.mean()) / p.std().clamp_min(1e-8)
    g = (g - g.mean()) / g.std().clamp_min(1e-8)
    dist = torch.cdist(p, g)
    order = torch.argsort(dist, dim=1)

    name_to_col = {name: i for i, name in enumerate(gallery_names)}
    targets = torch.tensor(
        [name_to_col.get(n, -1) for n in true_names], device=order.device, dtype=torch.long
    )
    valid = targets >= 0
    if not valid.any():
        return {f"recall@{k}": float("nan") for k in ks}
    hit_pos = (order[valid] == targets[valid, None]).float().argmax(dim=1)
    out = {f"recall@{k}": (hit_pos < k).float().mean().item() for k in ks}
    out["median_rank"] = float(hit_pos.median().item()) + 1.0
    return out


class RetrievalAccumulator:
    """``retrieval_metrics`` without keeping the predictions.

    Identification standardises the predictions by their *global* mean and standard
    deviation, which are only known after the last batch.  The obvious way to cope
    is what ``retrieval_metrics`` expects: keep every predicted table, concatenate,
    standardise.  A table is 430 KB, so a 4,800-image evaluation holds 2 GB of
    predictions, a second 2 GB for the concatenation and two more for the
    standardisation temporaries -- measured at about 2.2 MB per image, ~10 GB at
    that size -- which is more than a 12.7 GB Colab runtime has once CUDA and the
    data loaders take their share.  The kernel is killed and the notebook reports
    "kernel crashed", hours after the work that mattered was done.

    The distance to each gallery table needs only three things per image: the sum
    and the squared norm of the prediction, and its dot product with every gallery
    table.  Those are kept (``N x (G + 2)`` numbers, a few MB), and the global
    standardisation is applied algebraically at the end:

        || (p - mu)/s - g ||^2
            = (||p||^2 - 2 mu sum(p) + D mu^2) / s^2  -  2 (p.g - mu sum(g)) / s  +  ||g||^2

    which is the same quantity ``retrieval_metrics`` ranks by, so the two agree
    (``tests/test_metrics_retrieval.py`` checks it).  Accumulation is in float64:
    the terms are large and nearly cancel, and the batch is small.
    """

    def __init__(self, gallery: torch.Tensor, gallery_names: Sequence[str], ks: Sequence[int] = (1, 5, 10)):
        g = gallery.detach().cpu().reshape(gallery.shape[0], -1).double()
        self.g = (g - g.mean()) / g.std().clamp_min(1e-8)
        self.g_sum = self.g.sum(dim=1)
        self.g_sq = (self.g**2).sum(dim=1)
        self.column = {name: i for i, name in enumerate(gallery_names)}
        self.ks = tuple(ks)
        self._sum = 0.0
        self._sumsq = 0.0
        self._count = 0
        self._dim = 0
        self._s1: list = []
        self._s2: list = []
        self._dots: list = []
        self._true: list = []

    def __len__(self) -> int:
        return len(self._true)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, true_names: Sequence[str]) -> None:
        """Fold in one batch of predicted tables ``[B, ...]`` and the lens each came from."""
        p = pred.detach().cpu().reshape(pred.shape[0], -1).double()
        s1, s2 = p.sum(dim=1), (p * p).sum(dim=1)
        self._sum += float(s1.sum())
        self._sumsq += float(s2.sum())
        self._count += p.numel()
        self._dim = p.shape[1]
        self._s1.append(s1)
        self._s2.append(s2)
        self._dots.append(p @ self.g.T)
        self._true.extend(true_names)

    def compute(self) -> Dict[str, float]:
        if not self._true:
            return {f"recall@{k}": float("nan") for k in self.ks}
        mu = self._sum / self._count
        var = (self._sumsq - self._sum**2 / self._count) / max(self._count - 1, 1)
        s = max(math.sqrt(max(var, 0.0)), 1e-8)
        s1, s2, dots = torch.cat(self._s1), torch.cat(self._s2), torch.cat(self._dots)
        dist2 = (
            ((s2 - 2.0 * mu * s1 + self._dim * mu * mu) / (s * s))[:, None]
            - 2.0 * (dots - mu * self.g_sum[None, :]) / s
            + self.g_sq[None, :]
        )
        order = torch.argsort(dist2, dim=1)
        targets = torch.tensor([self.column.get(n, -1) for n in self._true], dtype=torch.long)
        valid = targets >= 0
        if not valid.any():
            return {f"recall@{k}": float("nan") for k in self.ks}
        hit_pos = (order[valid] == targets[valid, None]).float().argmax(dim=1)
        out = {f"recall@{k}": (hit_pos < k).float().mean().item() for k in self.ks}
        out["median_rank"] = float(hit_pos.median().item()) + 1.0
        return out


# --------------------------------------------------------------------------- #
# image metrics (for the restoration arm)
# --------------------------------------------------------------------------- #
def psnr(pred: torch.Tensor, gt: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    mse = ((pred - gt) ** 2).flatten(1).mean(dim=1).clamp_min(1e-12)
    return 10.0 * torch.log10((max_val**2) / mse)


def _gauss_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window = g[:, None] @ g[None, :]
    return window.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, gt: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    c = pred.shape[1]
    win = _gauss_window(window, sigma, c, pred.device, pred.dtype)
    pad = window // 2
    mu1 = F.conv2d(pred, win, padding=pad, groups=c)
    mu2 = F.conv2d(gt, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1**2, mu2**2, mu1 * mu2
    s1 = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq
    s2 = F.conv2d(gt * gt, win, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(pred * gt, win, padding=pad, groups=c) - mu12
    c1, c2 = 0.01**2, 0.03**2
    smap = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return smap.flatten(1).mean(dim=1)


class MetricAccumulator:
    """Running mean of a dict of scalars, weighted by batch size."""

    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, float] = {}

    def update(self, values: Dict[str, float], weight: float = 1.0) -> None:
        for key, value in values.items():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            self.totals[key] = self.totals.get(key, 0.0) + float(value) * weight
            self.counts[key] = self.counts.get(key, 0.0) + weight

    def mean(self) -> Dict[str, float]:
        return {k: self.totals[k] / max(self.counts[k], 1e-9) for k in self.totals}


__all__ = [
    "sfr_frequencies",
    "mtf50",
    "soft_mtf50",
    "azimuthal_orders",
    "spearman",
    "pearson",
    "table_metrics",
    "retrieval_metrics",
    "RetrievalAccumulator",
    "psnr",
    "ssim",
    "MetricAccumulator",
]
